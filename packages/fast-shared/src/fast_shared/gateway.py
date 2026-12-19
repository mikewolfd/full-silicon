"""Unified single-port multi-model gateway daemon & `full-silicon` CLI.

Serves all installed Full Silicon chat/VLM/MoE and embedding models on a single port across:
  - OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`)
  - OpenAI Responses API (`/v1/responses`, `/v1/responses/{id}`)
  - Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`)
  - Native Batch APIs (OpenAI `/v1/files` + `/v1/batches`, Anthropic `/v1/messages/batches`)
  - Ollama REST API (`/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`,
    `/api/generate`, `/api/embed`, `/api/embeddings`)

Parent process stays pure-Python / zero-MLX (~45 MiB idle): every model runs inside its own
killable `SubprocessIdleEngineManager` worker coordinated by `UmaBudgetCoordinator` (LRU eviction
within macOS safe wired-memory bounds) + `FastWorkerQuiescenceGuard` (prevents mid-benchmark
respawns) + optional `FastWorkerBatchExecutor` (routes async batch chunks through `fast-worker`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import importlib.util
import json
import math
import os
from pathlib import Path
import plistlib
import re
import signal
import struct
import subprocess
import sys
import threading
from typing import Any, Callable, Literal
import urllib.error
import urllib.request

from fast_shared.hw_check import host_phys_memory_bytes
from fast_shared.idle_evict import CapacityExhaustedError, SubprocessIdleEngineManager
from fast_shared.paths import resolve_home_dir
from fast_shared.rolling_server import RollingOpenAIChatAdapter
from fast_shared.runtime_lessons import recommended_safe_wired_limit_bytes
from fast_shared.server import DEFAULT_MAX_BODY_BYTES, UnifiedOpenAIServer
from fast_shared.worker_bridge import (
    BatchChunkTarget,
    BatchExecutorMode,
    FastWorkerBatchExecutor,
    FastWorkerQuiescenceGuard,
)
from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

ModelKind = Literal["chat", "embedding"]
OLLAMA_DEFAULT_PORT = 11434
DEFAULT_GATEWAY_PORT = 8080
DEFAULT_IDLE_UNLOAD_SEC = 300.0
DEFAULT_QWEN4_APPROX_RAM_GB = 22.0
_GIB = float(1024**3)
_QWEN4_FACTORIES: frozenset[str] = frozenset({
    "fast_qwen4.engine:FastQwen4Engine",
    "fast_qwen4:FastQwen4Engine",
})
_QWEN4_PRESET_REPOS: dict[str, str] = {
    "oq3e": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
    "oq4e": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "oq6e": "mlx-community/Qwen4-35B-A3B-oQ6e-mtp",
    "oq8e": "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
}
_QWEN4_REPO_PRESETS: dict[str, str] = {repo.lower(): key for key, repo in _QWEN4_PRESET_REPOS.items()}
_QWEN4_PRESET_APPROX_RAM_GB: dict[str, float] = {
    "oq3e": 17.3,
    "oq4e": DEFAULT_QWEN4_APPROX_RAM_GB,
    "oq6e": 28.6,
    "oq8e": 36.2,
}
_QWEN4_HOT_FORMAT_BPW: dict[str, float] = {
    "affine_q4_g64": 4.5,
    "q4_g64": 4.5,
    "affine_q4": 4.5,
    "q4": 4.5,
    "mxfp4": 4.25,
    "xort3_g128": 3.125,
    "xort3": 3.125,
    "xort3_l12": 3.125,
    "xort3_g128_v1": 3.125,
    "none": 2.25,
    "": 2.25,
    "uniform": 2.25,
    "uniform_xort": 2.25,
    "xort": 2.25,
}
_QWEN4_XORT3_HOT_FORMATS: frozenset[str] = frozenset({"xort3_g128", "xort3", "xort3_l12", "xort3_g128_v1"})
_QWEN4_UNIFORM_HOT_FORMATS: frozenset[str] = frozenset({"none", "", "uniform", "uniform_xort", "xort"})
_QWEN4_COLD_XORT_BPW = 2.25
_QWEN4_REF_TRUNK_BYTES = int(1.785 * _GIB)
_QWEN4_REF_TRUNK_UNITS = 40 * 2048 * 2048
_QWEN4_REF_PLE_BYTES = int(11.92 * _GIB)
_QWEN4_REF_VISION_BYTES = int(0.83 * _GIB)
_QWEN4_REF_MTP_BYTES = int(0.48 * _GIB)
_QWEN4_OVERHEAD_STANDARD_GIB = 1.5
_QWEN4_OVERHEAD_LOW_MEM_GIB = 0.9
_QWEN4_PLE_CANONICAL_RAM_GB: tuple[int, ...] = (8, 16, 24, 36, 48, 64, 96, 128, 192, 256, 512)
_QWEN4_PLE_RESIDENT_RESERVE_BYTES: int = 4_000_000_000
_QWEN4_PLE_MAX_UMA_FRACTION: float = 0.78
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_MIN_HEADER_ESTIMATE_BYTES = 64 * 1024 * 1024
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_SPLIT_SHARD_RE = re.compile(r".+-\d+-of-\d+\.safetensors")
_HF_REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")
_OVERLAY_CODEC_SUFFIXES: dict[str, tuple[str, ...]] = {
    "xort": (".packed", ".meta", ".bias"),
    "l5": (".fused", ".bias", ".rht_sign_bits"),
    "e8": (".codes", ".scales", ".biases", ".bias", ".weight", ".meta"),
}
_BASE_DENSE_WEIGHT_SUFFIXES: frozenset[str] = frozenset({"weight", "scales", "biases", "weight_scale_inv"})


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for one model hosted by `UnifiedModelGateway`."""

    model_id: str
    kind: ModelKind
    package: str
    factory: str
    factory_kwargs: dict[str, Any] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    approx_ram_gb: float = 4.0
    uses_gpu: bool = True
    family: str = "full-silicon"
    parameter_size: str = "unknown"
    quantization_level: str = "MLX"
    context_length: int = 32768
    embedding_length: int = 0
    capabilities: tuple[str, ...] = ()
    owned_by: str = "local"
    extra_key: str = "fast_chat"
    default_whitespace_flexible: bool | None = None
    package_dir_name: str = ""
    home_env_var: str = ""
    local_weight_relpaths: tuple[str, ...] = ()
    hf_repos: tuple[str, ...] = ()
    batch_profile: str = "gpu"
    batch_require: dict[str, Any] | None = None
    setup_hint: str = ""
    approx_ram_gb_auto: bool = False

    def worker_template(self) -> Any | None:
        from .batch_templates import template_for_factory

        return template_for_factory(self.factory)

    def all_aliases(self) -> tuple[str, ...]:
        out: list[str] = [self.model_id]
        if ":" not in self.model_id:
            out.append(f"{self.model_id}:latest")
        for a in self.aliases:
            if a and a not in out:
                out.append(a)
        return tuple(out)

    def to_ollama_metadata(self) -> dict[str, Any]:
        caps = list(self.capabilities) if self.capabilities else (
            ["embedding"] if self.kind == "embedding" else ["completion"]
        )
        return {
            "ollama_name": self.model_id if ":" in self.model_id else f"{self.model_id}:latest",
            "family": self.family,
            "families": [self.family],
            "parameter_size": self.parameter_size,
            "quantization_level": self.quantization_level,
            "approx_ram_gb": float(self.approx_ram_gb),
            "size_bytes": int(float(self.approx_ram_gb) * (1024**3)),
            "context_length": int(self.context_length),
            "embedding_length": int(self.embedding_length),
            "capabilities": caps,
        }


BUILTIN_MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="bge-small",
        kind="embedding",
        package="fast_bge_small",
        factory="fast_bge_small.engine:FastBgeSmall",
        factory_kwargs={"default_mode": "hetero", "warmup": False, "auto_prebuilt": True, "local_files_only": True},
        aliases=(
            "fast-bge-small",
            "BAAI/bge-small-en-v1.5",
            "mlx-community/bge-small-en-v1.5-bf16",
        ),
        approx_ram_gb=0.45,
        uses_gpu=True,
        family="bert",
        parameter_size="33M",
        quantization_level="F16",
        context_length=512,
        embedding_length=384,
        capabilities=("embedding",),
        owned_by="BAAI",
        package_dir_name="fast-bge-small",
        home_env_var="FAST_BGE_SMALL_HOME",
        local_weight_relpaths=("artifacts/weights/bge_small_f16.npz",),
        hf_repos=("mikewolfd/bge-small-en-v1.5-coreml-ane",),
        setup_hint="bge-small setup-weights",
    ),
    ModelSpec(
        model_id="embeddinggemma-2",
        kind="embedding",
        package="fast_embeddinggemma_2",
        factory="fast_embeddinggemma_2.engine:FastEmbeddingGemma2",
        factory_kwargs={"default_mode": "hetero", "warmup": False, "auto_prebuilt": True, "local_files_only": True},
        aliases=(
            "emb2",
            "fast-embeddinggemma-2",
            "google/embeddinggemma-2",
            "mlx-community/embeddinggemma-2-bf16",
        ),
        approx_ram_gb=1.20,
        uses_gpu=True,
        family="gemma",
        parameter_size="300M",
        quantization_level="W8A16",
        context_length=2048,
        embedding_length=768,
        capabilities=("embedding",),
        owned_by="google",
        package_dir_name="fast-embeddinggemma-2",
        home_env_var="FAST_EMBEDDINGGEMMA2_HOME",
        local_weight_relpaths=("artifacts/weights/embeddinggemma_2_f16.npz", "artifacts/weights/model_f16.npz"),
        hf_repos=("mikewolfd/embeddinggemma-2-coreml-ane",),
        setup_hint="embeddinggemma-2 setup-weights",
    ),
    ModelSpec(
        model_id="pplx",
        kind="embedding",
        package="fast_pplx",
        factory="fast_pplx.engine:FastPplx",
        factory_kwargs={"mode": "auto", "auto_prebuilt": True, "local_files_only": True},
        aliases=(
            "fast-pplx",
            "pplx-embed",
            "pplx-embed-v2-context-0.6b",
            "perplexity-ai/pplx-embed-v2-context-0.6b",
        ),
        approx_ram_gb=2.40,
        uses_gpu=True,
        family="pplx",
        parameter_size="0.6B",
        quantization_level="F16",
        context_length=32768,
        embedding_length=1024,
        capabilities=("embedding",),
        owned_by="perplexity-ai",
        package_dir_name="fast-pplx",
        home_env_var="FAST_PPLX_HOME",
        local_weight_relpaths=(
            "artifacts/weights/pplx_0_6b_f16.npz",
            "artifacts/weights/model/config.json",
        ),
        hf_repos=("mikewolfd/pplx-embed-v2-context-0.6b-coreml-ane",),
        setup_hint="fast-pplx setup-weights",
    ),
    ModelSpec(
        model_id="gemma4",
        kind="chat",
        package="fast_gemma4",
        factory="fast_gemma4.engine:FastGemma4Engine",
        factory_kwargs={"local_files_only": True, "warmup": False},
        aliases=(
            "fast-gemma4",
            "gemma-4-e2b",
            "gemma4-e2b",
            "google/gemma-4-E2B-it",
            "lmstudio-community/gemma-4-E2B-it-MLX-4bit",
        ),
        approx_ram_gb=4.50,
        uses_gpu=True,
        family="gemma4",
        parameter_size="2B",
        quantization_level="Q4_0",
        context_length=32768,
        capabilities=("completion", "vision", "thinking"),
        owned_by="google",
        extra_key="fast_gemma4",
        default_whitespace_flexible=None,
        package_dir_name="fast-gemma4",
        home_env_var="FAST_GEMMA4_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("lmstudio-community/gemma-4-E2B-it-MLX-4bit",),
        setup_hint="gemma4 setup-weights",
    ),
    ModelSpec(
        model_id="qwen3",
        kind="chat",
        package="fast_qwen3",
        factory="fast_qwen3.engine:FastQwen3Engine",
        # Materialize lazy MLX weights on their owning thread before request threads use them.
        factory_kwargs={"local_files_only": True, "warmup": True},
        aliases=(
            "fast-qwen3",
            "qwen3.5",
            "qwen3.5-4b",
            "mlx-community/Qwen3.5-4B-OptiQ-4bit",
        ),
        approx_ram_gb=3.50,
        uses_gpu=True,
        family="qwen3",
        parameter_size="4B",
        quantization_level="Q4_0",
        context_length=32768,
        capabilities=("completion", "vision", "thinking", "insert"),
        owned_by="qwen",
        extra_key="fast_qwen3",
        default_whitespace_flexible=None,
        package_dir_name="fast-qwen3",
        home_env_var="FAST_QWEN3_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("mlx-community/Qwen3.5-4B-OptiQ-4bit",),
        setup_hint="fast-qwen3 setup-weights",
    ),
    ModelSpec(
        model_id="qwen4",
        kind="chat",
        package="fast_qwen4",
        factory="fast_qwen4.engine:FastQwen4Engine",
        factory_kwargs={"local_files_only": True, "fp32_router": True},
        aliases=(
            "fast-qwen4",
            "qwen4-35b",
            "qwen4-35b-a3b",
            "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        ),
        approx_ram_gb=DEFAULT_QWEN4_APPROX_RAM_GB,
        uses_gpu=True,
        family="qwen4",
        parameter_size="35B",
        quantization_level="Q4_0",
        context_length=32768,
        capabilities=("completion", "tools", "thinking"),
        owned_by="qwen",
        extra_key="fast_qwen4",
        default_whitespace_flexible=None,
        package_dir_name="fast-qwen4",
        home_env_var="FAST_QWEN4_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("mlx-community/Qwen4-35B-A3B-oQ4e-mtp",),
        setup_hint="python scripts/setup_all.py --only qwen4",
        approx_ram_gb_auto=True,
    ),
    ModelSpec(
        model_id="gpt-oss",
        kind="chat",
        package="fast_gpt_oss",
        factory="fast_gpt_oss.engine:FastGptOssEngine",
        factory_kwargs={"local_files_only": True, "warmup": False},
        aliases=(
            "fast-gpt-oss",
            "gpt-oss-20b",
            "openai/gpt-oss-20b",
            "mlx-community/gpt-oss-20b-MXFP4-Q8",
            "mlx-community/gpt-oss-20b-MXFP4-Q4",
        ),
        approx_ram_gb=13.0,
        uses_gpu=True,
        family="gpt-oss",
        parameter_size="20B",
        quantization_level="MXFP4",
        context_length=32768,
        capabilities=("completion", "thinking"),
        owned_by="openai",
        extra_key="fast_gpt_oss",
        default_whitespace_flexible=True,
        package_dir_name="fast-gpt-oss",
        home_env_var="FAST_GPT_OSS_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("mlx-community/gpt-oss-20b-MXFP4-Q8", "mlx-community/gpt-oss-20b-MXFP4-Q4"),
        setup_hint="gpt-oss setup-weights",
    ),
)


@dataclass(frozen=True)
class ModelProbeStatus:
    spec: ModelSpec
    package_installed: bool
    weights_ready: bool
    reason: str

    @property
    def available(self) -> bool:
        return self.package_installed and self.weights_ready


def _hf_hub_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key, suffix in (
        ("HF_HUB_CACHE", ()),
        ("HUGGINGFACE_HUB_CACHE", ()),
        ("HF_HOME", ("hub",)),
    ):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            p = Path(raw).expanduser()
            for part in suffix:
                p = p / part
            if p not in roots:
                roots.append(p)
    default_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if default_hub not in roots:
        roots.append(default_hub)
    return roots


def _find_hf_snapshot(repo_id: str) -> Path | None:
    """Return a locally cached HF snapshot directory for `repo_id`, preferring `refs/main` and weights."""
    slug = "models--" + repo_id.replace("/", "--")
    fallback: Path | None = None
    for hub in _hf_hub_cache_roots():
        repo_dir = hub / slug
        snaps_dir = repo_dir / "snapshots"
        if not snaps_dir.is_dir():
            continue
        main_snap: Path | None = None
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                rev = ref_main.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                rev = ""
            if rev and "/" not in rev and "\\" not in rev and rev not in (".", ".."):
                cand_main = snaps_dir / rev
                if cand_main.is_dir():
                    main_snap = cand_main
        try:
            ordered = list(reversed(sorted(p for p in snaps_dir.iterdir() if p.is_dir() and p != main_snap)))
        except OSError:
            continue
        snaps = ([main_snap] if main_snap is not None else []) + ordered
        for snap in snaps:
            try:
                has_weight = False
                for child in snap.iterdir():
                    if (
                        (child.suffix in (".safetensors", ".npz") and child.is_file())
                        or (child.name.endswith(".mlmodelc") and child.exists())
                    ):
                        has_weight = True
                        break
                if has_weight or (snap / "weights").exists() or (snap / "ane_models").exists():
                    return snap
                if fallback is None and (snap / "config.json").is_file():
                    fallback = snap
            except OSError:
                continue
    return fallback


def _has_hf_snapshot(repo_id: str) -> bool:
    return _find_hf_snapshot(repo_id) is not None


def _is_qwen4_factory(factory: str | None) -> bool:
    return isinstance(factory, str) and factory.strip() in _QWEN4_FACTORIES


def _apply_qwen4_factory_defaults(factory: str, factory_kwargs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Default `fp32_router=True` strictly for `FastQwen4Engine`, preserving explicit caller overrides."""
    fkw = dict(factory_kwargs or {})
    if _is_qwen4_factory(factory) and fkw.get("fp32_router") is None:
        fkw["fp32_router"] = True
    return fkw


def _pos_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _safe_rel_safetensors(root: Path, rel_name: Any) -> Path | None:
    if not isinstance(rel_name, str) or not rel_name:
        return None
    rel = Path(rel_name)
    if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
        return None
    return root / rel


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int, int] | None:
    """Read only the JSON header and stat size of a `.safetensors` file (pure stdlib, zero payload read)."""
    try:
        file_size = path.stat().st_size
        if file_size < 8:
            return None
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                return None
            hdr_len = int(struct.unpack("<Q", prefix)[0])
            if hdr_len <= 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or (8 + hdr_len) > file_size:
                return None
            hdr = json.loads(stream.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            return None
        return hdr, hdr_len, file_size
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


def _load_qwen4_config(model_dir: Path) -> dict[str, Any] | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    tc = raw.get("text_config")
    if isinstance(tc, Mapping):
        merged = {**raw, **tc}
        # Preserve top-level quantization/pack tables if `text_config` contains an empty dict.
        for key in ("quantization", "quantization_config", "omx_xort", "bitwoven_lm_head"):
            if not merged.get(key) and raw.get(key):
                merged[key] = raw[key]
        return merged
    return dict(raw)


def _is_qwen4_modeb_omx(cfg: Mapping[str, Any]) -> bool:
    omx = cfg.get("omx_xort")
    if not isinstance(omx, Mapping):
        return False
    hot_fmt = str(omx.get("hot_format") or "").strip().lower()
    if hot_fmt not in _QWEN4_XORT3_HOT_FORMATS:
        return False
    n_hot = omx.get("n_hot_per_layer")
    num_experts = _pos_int(cfg.get("num_experts")) or 0
    if isinstance(n_hot, list) and n_hot and num_experts > 0:
        if any(isinstance(v, bool) or not isinstance(v, int) for v in n_hot):
            return False
        return any(v < num_experts for v in n_hot)
    return True


def _qwen4_ple_two_cap_bytes(
    host_ram_gib: float | None = None,
    *,
    max_uma_fraction: float = _QWEN4_PLE_MAX_UMA_FRACTION,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
) -> int:
    """Pure-stdlib Two-Cap ceiling matching `fast_qwen4.ple.ple_two_cap_bytes()[0]` (zero MLX)."""
    explicit_host = host_ram_gib is not None
    if not explicit_host:
        host_bytes = host_phys_memory_bytes() or 0
        ram = (host_bytes / _GIB) if host_bytes > 0 else 48.0
    else:
        if isinstance(host_ram_gib, bool):
            raise ValueError(f"host_ram_gib must be a number, not bool; got {host_ram_gib!r}")
        ram = float(host_ram_gib)
        if not math.isfinite(ram) or ram <= 0.0:
            raise ValueError(f"host_ram_gib must be finite and positive; got {host_ram_gib!r}")
    if isinstance(max_uma_fraction, bool):
        raise ValueError(f"max_uma_fraction must be a number, not bool; got {max_uma_fraction!r}")
    frac = float(max_uma_fraction)
    if not math.isfinite(frac) or not (0.0 < frac <= 1.0):
        raise ValueError(f"max_uma_fraction must be in (0, 1]; got {max_uma_fraction!r}")

    bps = int(round(frac * 10_000.0))
    snapped: int | None = None
    for bucket in _QWEN4_PLE_CANONICAL_RAM_GB:
        if abs(ram - float(bucket)) <= 0.5:
            snapped = bucket
            break
    if snapped is not None:
        gib_bytes = snapped << 30
        if snapped <= 24:
            wired_cap = (gib_bytes * 72) // 100
        elif snapped >= 48:
            wired_cap = (gib_bytes * 75) // 100
        else:
            wired_cap = (gib_bytes * (552 + snapped)) // 800
        decimal_cap = (snapped * 1_000_000_000 * bps) // 10_000
    else:
        gib_bytes = int(ram * float(1 << 30))
        curve = (
            0.72
            if ram <= 24.0
            else (0.75 if ram >= 48.0 else 0.72 + 0.03 * (ram - 24.0) / 24.0)
        )
        wired_cap = int(gib_bytes * curve)
        decimal_cap = (int(round(ram * 1_000_000_000.0)) * bps) // 10_000

    eff_respect_env = (not explicit_host) if respect_env is None else bool(respect_env)
    if eff_respect_env:
        env_wl = safe_wired_limit_bytes_from_env()
        if env_wl is not None and env_wl > 0:
            wired_cap = min(wired_cap, env_wl)
    if wired_limit_bytes is not None:
        if isinstance(wired_limit_bytes, bool):
            raise ValueError(f"wired_limit_bytes must be an integer, not bool; got {wired_limit_bytes!r}")
        wl = int(wired_limit_bytes)
        if wl < 0:
            raise ValueError(f"wired_limit_bytes must be non-negative; got {wired_limit_bytes!r}")
        if wl > 0:
            wired_cap = min(wired_cap, wl)
    return min(wired_cap, decimal_cap)


def _resolve_qwen4_ple_mmap(
    ple_opt: Any,
    *,
    profile: str = "interactive",
    host_ram_gib: float | None = None,
    weights_bytes: int | None = None,
    ple_bytes: int | None = None,
    mtp_bytes: int = 0,
    reserve_bytes: int = _QWEN4_PLE_RESIDENT_RESERVE_BYTES,
    planned_kv_bytes: int = 0,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
) -> bool:
    """Resolve Qwen4 PLE mmap policy matching `fast_qwen4.ple.should_use_ple_mmap` (`fs-k096`, zero MLX)."""
    if host_ram_gib is not None:
        if isinstance(host_ram_gib, bool):
            raise ValueError(f"host_ram_gib must be a number, not bool; got {host_ram_gib!r}")
        ram_checked = float(host_ram_gib)
        if not math.isfinite(ram_checked) or ram_checked <= 0.0:
            raise ValueError(f"host_ram_gib must be finite and positive; got {host_ram_gib!r}")
    if ple_opt is False or ple_opt == "off":
        return False
    if ple_opt is True or ple_opt == "on":
        return True
    if ple_opt != "auto":
        # Non-bool/unknown values (e.g. `ple_mmap=0`) fail safe to mmap rather than resident.
        return True
    explicit_host = host_ram_gib is not None
    if not explicit_host:
        host_bytes = host_phys_memory_bytes() or 0
        ram = (host_bytes / _GIB) if host_bytes > 0 else 48.0
    else:
        ram = ram_checked
    if weights_bytes is None or ple_bytes is None:
        return (profile == "interactive") or (ram < 64.0)
    if ram < 47.5:
        return True
    eff_respect_env = (not explicit_host) if respect_env is None else bool(respect_env)
    cap = _qwen4_ple_two_cap_bytes(
        ram,
        wired_limit_bytes=wired_limit_bytes,
        respect_env=eff_respect_env,
    )
    total_required = (
        max(0, int(weights_bytes))
        + max(0, int(mtp_bytes))
        + max(0, int(ple_bytes))
        + max(0, int(planned_kv_bytes))
        + max(0, int(reserve_bytes))
    )
    return total_required > cap


def _qwen4_non_ple_residency_flags(
    cfg: Mapping[str, Any],
    factory_kwargs: Mapping[str, Any],
) -> tuple[bool, bool, bool, bool, bool, bool, Mapping[str, Any] | None]:
    """Return `(load_vision, load_mtp_eager, mmap_emb, resident_head, hi4_resident, low_mem, bw_cfg)`."""
    load_vision = bool(factory_kwargs.get("load_vision", False))
    load_mtp_eager = factory_kwargs.get("load_mtp") is True
    raw_mmap_emb = factory_kwargs.get("mmap_embeddings")
    mmap_emb = bool(raw_mmap_emb) if raw_mmap_emb is not None else bool(cfg.get("mmap_embeddings", False))
    cold_head = bool(factory_kwargs.get("cold_head", True))
    raw_bw = cfg.get("bitwoven_lm_head")
    bw_cfg = raw_bw if (cold_head and isinstance(raw_bw, Mapping) and raw_bw) else None
    raw_res_head = factory_kwargs.get("resident_lm_head")
    if raw_res_head is not None:
        resident_head = bool(raw_res_head)
    elif not cold_head:
        resident_head = True
    elif cfg.get("cold_head_resident") is not None:
        resident_head = bool(cfg.get("cold_head_resident"))
    else:
        resident_head = bw_cfg is None
    if bw_cfg is not None:
        raw_hi4 = factory_kwargs.get("cold_head_hi4_resident")
        hi4_resident = bool(raw_hi4) if raw_hi4 is not None else bool(bw_cfg.get("hi4_resident", False))
    else:
        hi4_resident = False
    low_mem = (not resident_head) or mmap_emb or _is_qwen4_modeb_omx(cfg)
    return load_vision, load_mtp_eager, mmap_emb, resident_head, hi4_resident, low_mem, bw_cfg


def _qwen4_residency_flags(
    cfg: Mapping[str, Any],
    factory_kwargs: Mapping[str, Any],
    *,
    weights_bytes: int | None = None,
    ple_bytes: int | None = None,
    mtp_bytes: int | None = None,
    host_ram_gib: float | None = None,
    overlay: _Qwen4OverlayInfo | None = None,
    respect_env: bool | None = None,
) -> tuple[bool, bool, bool, bool, bool, bool, bool, Mapping[str, Any] | None]:
    """Return `(load_vision, load_mtp_eager, ple_mmap, mmap_emb, resident_head, hi4_resident, low_mem, bw_cfg)`."""
    (
        load_vision,
        load_mtp_eager,
        mmap_emb,
        resident_head,
        hi4_resident,
        low_mem,
        bw_cfg,
    ) = _qwen4_non_ple_residency_flags(cfg, factory_kwargs)

    ple_opt = factory_kwargs.get("ple_mmap", "auto")
    profile = str(factory_kwargs.get("profile", "interactive") or "interactive").strip().lower()

    eff_weights = weights_bytes
    eff_ple = ple_bytes
    eff_mtp = mtp_bytes
    if ple_opt == "auto" and (eff_weights is None or eff_ple is None):
        eff_overlay = overlay if overlay is not None else _load_qwen4_overlay_info(factory_kwargs)
        comp = _estimate_qwen4_components_from_config(
            cfg,
            load_vision=load_vision,
            mmap_emb=mmap_emb,
            resident_head=resident_head,
            hi4_resident=hi4_resident,
            bw_cfg=bw_cfg,
            overlay=eff_overlay,
        )
        if comp is not None:
            cfg_w, cfg_p, cfg_m = comp
            if eff_weights is None:
                eff_weights = cfg_w
            if eff_ple is None:
                eff_ple = cfg_p
            if eff_mtp is None:
                eff_mtp = cfg_m

    raw_res_mtp = factory_kwargs.get("reserve_mtp_budget")
    eff_reserve_mtp = (
        (factory_kwargs.get("load_mtp", "auto") is not False)
        if raw_res_mtp is None
        else bool(raw_res_mtp)
    )
    ple_mtp_budget = (
        int(eff_mtp)
        if (eff_mtp is not None and (eff_reserve_mtp or load_mtp_eager))
        else 0
    )
    raw_reserve = factory_kwargs.get("ple_reserve_bytes")
    eff_reserve = (
        int(raw_reserve)
        if (
            raw_reserve is not None
            and not isinstance(raw_reserve, bool)
            and isinstance(raw_reserve, int)
            and raw_reserve >= 0
        )
        else _QWEN4_PLE_RESIDENT_RESERVE_BYTES
    )
    raw_kv = factory_kwargs.get("ple_planned_kv_bytes")
    eff_kv = (
        int(raw_kv)
        if (
            raw_kv is not None
            and not isinstance(raw_kv, bool)
            and isinstance(raw_kv, int)
            and raw_kv >= 0
        )
        else 0
    )
    raw_wl = factory_kwargs.get("wired_limit_bytes")
    eff_wl = (
        int(raw_wl)
        if (
            raw_wl is not None
            and not isinstance(raw_wl, bool)
            and isinstance(raw_wl, int)
            and raw_wl > 0
        )
        else None
    )
    eff_ple_mmap = _resolve_qwen4_ple_mmap(
        ple_opt,
        profile=profile,
        host_ram_gib=host_ram_gib,
        weights_bytes=eff_weights,
        ple_bytes=eff_ple,
        mtp_bytes=ple_mtp_budget,
        reserve_bytes=eff_reserve,
        planned_kv_bytes=eff_kv,
        wired_limit_bytes=eff_wl,
        respect_env=respect_env,
    )
    return load_vision, load_mtp_eager, eff_ple_mmap, mmap_emb, resident_head, hi4_resident, low_mem, bw_cfg


@dataclass(frozen=True)
class _Qwen4OverlayInfo:
    replaced_moe_layers: frozenset[int]
    replaced_dense_stems: Mapping[int, frozenset[str]]
    replaced_dense_bias_stems: Mapping[int, frozenset[str]]
    moe_overlay_bytes: int
    dense_overlay_bytes: int
    other_overlay_bytes: int
    seen_paths: frozenset[Path]

    @property
    def total_bytes(self) -> int:
        return self.moe_overlay_bytes + self.dense_overlay_bytes + self.other_overlay_bytes


def _is_excluded_path(
    path: Path,
    root: Path,
    excluded_rel: frozenset[Path] | set[Path],
    excluded_resolved: frozenset[Path] | set[Path],
) -> bool:
    try:
        if path.relative_to(root) in excluded_rel:
            return True
    except ValueError:
        pass
    try:
        if path.resolve(strict=False) in excluded_resolved:
            return True
    except OSError:
        pass
    return False


def _load_qwen4_overlay_info(factory_kwargs: Mapping[str, Any]) -> _Qwen4OverlayInfo:
    """Inspect configured `e8_dir`/`l5_dir`/`xort_dir` layer headers without double-counting files."""
    replaced_moe: set[int] = set()
    dense_stems: dict[int, set[str]] = {}
    dense_bias_stems: dict[int, set[str]] = {}
    seen_paths: set[Path] = set()
    parsed_cache: dict[Path, tuple[dict[str, Any], int, int] | None] = {}
    moe_bytes = 0
    dense_bytes = 0
    other_bytes = 0

    for codec in ("e8", "l5", "xort"):
        raw_dir = factory_kwargs.get(f"{codec}_dir")
        if not raw_dir:
            continue
        root = Path(str(raw_dir)).expanduser()
        manifest_path = root / f"{codec}_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            continue
        if not isinstance(manifest, Mapping):
            continue
        layer_files = manifest.get("layer_files")
        if not isinstance(layer_files, Mapping):
            continue
        suffixes = _OVERLAY_CODEC_SUFFIXES[codec]
        for raw_li, rel_name in layer_files.items():
            if isinstance(raw_li, bool):
                continue
            try:
                li = int(raw_li)
            except (TypeError, ValueError):
                continue
            if li < 0:
                continue
            lp = _safe_rel_safetensors(root, rel_name)
            if lp is None:
                continue
            try:
                rp = lp.resolve(strict=True)
            except OSError:
                continue
            first_visit = rp not in seen_paths
            if first_visit:
                parsed = _read_safetensors_header(lp)
                parsed_cache[rp] = parsed
                if parsed is None:
                    continue
                seen_paths.add(rp)
            else:
                parsed = parsed_cache.get(rp)
                if parsed is None:
                    continue

            hdr, hdr_len, file_size = parsed
            data_limit = file_size - 8 - hdr_len
            file_intervals: list[tuple[int, int, str]] = []
            layer_moe = False
            layer_dense: set[str] = set()
            layer_dense_bias: set[str] = set()
            valid_file = True
            for raw_k, meta in hdr.items():
                if raw_k == "__metadata__" or not isinstance(meta, Mapping):
                    continue
                offsets = meta.get("data_offsets")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets)
                ):
                    valid_file = False
                    break
                lo, hi = offsets
                if lo < 0 or hi < lo or hi > data_limit:
                    valid_file = False
                    break
                norm_k = raw_k
                if norm_k.startswith("language_model."):
                    norm_k = norm_k[len("language_model.") :]
                if norm_k.startswith("model."):
                    norm_k = norm_k[len("model.") :]
                match = _LAYER_IDX_RE.match(norm_k)
                if match is None:
                    if first_visit:
                        file_intervals.append((lo, hi, "other"))
                    continue
                key_li = int(match.group(1))
                tail = norm_k[match.end() :]
                matched_suf = next((suf for suf in suffixes if tail.endswith(suf)), None)
                stem = tail[: -len(matched_suf)] if matched_suf is not None else tail
                is_moe_key = stem.startswith(("mlp.switch_mlp.", "mlp.experts."))
                if first_visit:
                    bucket = "moe" if is_moe_key else ("dense" if matched_suf is not None else "other")
                    file_intervals.append((lo, hi, bucket))
                if key_li != li:
                    continue
                if is_moe_key:
                    if (
                        stem == "mlp.switch_mlp.gate_up_proj"
                        or (codec == "l5" and stem.startswith("mlp.switch_mlp.") and matched_suf == ".fused")
                        or (codec == "e8" and stem.startswith("mlp.switch_mlp."))
                    ):
                        layer_moe = True
                elif matched_suf == ".bias":
                    layer_dense_bias.add(stem)
                elif matched_suf is not None and codec in ("xort", "l5"):
                    layer_dense.add(stem)

            if not valid_file:
                parsed_cache[rp] = None
                continue
            if layer_moe:
                replaced_moe.add(li)
            if layer_dense:
                dense_stems.setdefault(li, set()).update(layer_dense)
            if layer_dense_bias:
                dense_bias_stems.setdefault(li, set()).update(layer_dense_bias)

            if first_visit:
                file_intervals.sort(key=lambda item: (item[0], item[1]))
                prev_hi = 0
                f_moe = 0
                f_dense = 0
                f_other = 0
                for lo, hi, bucket in file_intervals:
                    eff_lo = max(lo, prev_hi)
                    if hi <= eff_lo:
                        continue
                    sz = hi - eff_lo
                    prev_hi = hi
                    if bucket == "moe":
                        f_moe += sz
                    elif bucket == "dense":
                        f_dense += sz
                    else:
                        f_other += sz
                moe_bytes += f_moe
                dense_bytes += f_dense
                other_bytes += f_other

    return _Qwen4OverlayInfo(
        replaced_moe_layers=frozenset(replaced_moe),
        replaced_dense_stems={li: frozenset(stems) for li, stems in dense_stems.items()},
        replaced_dense_bias_stems={li: frozenset(stems) for li, stems in dense_bias_stems.items()},
        moe_overlay_bytes=moe_bytes,
        dense_overlay_bytes=dense_bytes,
        other_overlay_bytes=other_bytes,
        seen_paths=frozenset(seen_paths),
    )


def _estimate_qwen4_components_from_headers(
    model_dir: Path,
    *,
    load_vision: bool,
    mmap_emb: bool,
    resident_head: bool,
    hi4_resident: bool,
    bw_cfg: Mapping[str, Any] | None,
    overlay: _Qwen4OverlayInfo,
) -> tuple[int, int, int] | None:
    """Return `(non_ple_no_mtp_bytes, ple_bytes, mtp_bytes)` from `.safetensors` headers, or `None`."""
    excluded_rel: set[Path] = set()
    excluded_resolved: set[Path] = set(overlay.seen_paths)
    hi4_path: Path | None = None
    if bw_cfg is not None:
        for key in ("hi4_file", "lo4_file"):
            raw_rel = bw_cfg.get(key)
            cand = _safe_rel_safetensors(model_dir, raw_rel)
            if cand is not None:
                excluded_rel.add(Path(str(raw_rel)))
                try:
                    excluded_resolved.add(cand.resolve(strict=False))
                except OSError:
                    pass
                if key == "hi4_file":
                    hi4_path = cand

    idx_path = model_dir / "model.safetensors.index.json"
    shard_paths: list[Path] = []
    if not idx_path.is_file():
        candidates = sorted(model_dir.glob("*.safetensors.index.json"))
        if candidates:
            idx_path = candidates[0]
    if idx_path.is_file():
        try:
            idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return None
        wmap = idx_doc.get("weight_map") if isinstance(idx_doc, Mapping) else None
        if not isinstance(wmap, Mapping) or not wmap or not all(isinstance(v, str) for v in wmap.values()):
            return None
        for shard_name in sorted(set(wmap.values())):
            sp = _safe_rel_safetensors(model_dir, shard_name)
            if sp is None:
                return None
            if not _is_excluded_path(sp, model_dir, excluded_rel, excluded_resolved):
                shard_paths.append(sp)
    else:
        try:
            shard_paths = sorted(
                p for p in model_dir.glob("*.safetensors")
                if not _is_excluded_path(p, model_dir, excluded_rel, excluded_resolved)
            )
        except OSError:
            return None
        if len(shard_paths) != 1 or _SPLIT_SHARD_RE.fullmatch(shard_paths[0].name):
            return None

    if not shard_paths:
        return None

    total_payload = 0
    base_bytes = 0
    ple_bytes = 0
    mtp_bytes = 0
    ple_shards: dict[str, dict[str, str]] = {}
    ple_non_q4 = False
    seen_tensors: set[str] = set()
    for sp in shard_paths:
        parsed = _read_safetensors_header(sp)
        if parsed is None:
            return None
        hdr, hdr_len, file_size = parsed
        data_limit = file_size - 8 - hdr_len
        shard_entries: list[tuple[int, int, str]] = []
        for name, meta in hdr.items():
            if name == "__metadata__" or not isinstance(meta, Mapping):
                continue
            if name in seen_tensors:
                continue
            seen_tensors.add(name)
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets)
            ):
                return None
            lo, hi = offsets
            if lo < 0 or hi < lo or hi > data_limit:
                return None
            category = "base"
            if "vision_tower" in name or "visual" in name or "vision_model." in name:
                category = "base" if load_vision else "skip"
            elif ".ple.ple_embedding." in name or "per_layer" in name:
                category = "ple"
                dtype_str = str(meta.get("dtype") or "").strip().upper()
                ple_stem, ple_dot, ple_suf = name.rpartition(".")
                if ple_dot and ple_suf in ("weight", "scales", "biases"):
                    ple_shards.setdefault(ple_stem, {})[ple_suf] = dtype_str
                elif not (ple_dot and ple_suf == "weight_scale"):
                    ple_non_q4 = True
            elif name.startswith("mtp.") or ".mtp." in name:
                category = "mtp"
            elif "embed_tokens" in name:
                category = "skip" if mmap_emb else "base"
            elif "lm_head" in name:
                category = "base" if resident_head else "skip"
            else:
                match = _LAYER_IDX_RE.search(name)
                if match is not None:
                    li = int(match.group(1))
                    field = name[match.end() :]
                    if li in overlay.replaced_moe_layers and field.startswith(("mlp.switch_mlp.", "mlp.experts.")):
                        category = "skip"
                    else:
                        dense_for_li = overlay.replaced_dense_stems.get(li)
                        if dense_for_li:
                            base_stem, dot, suf = field.rpartition(".")
                            if dot and suf in _BASE_DENSE_WEIGHT_SUFFIXES and base_stem in dense_for_li:
                                category = "skip"
                            elif dot and suf == "bias" and base_stem in overlay.replaced_dense_bias_stems.get(li, ()):
                                category = "skip"
            shard_entries.append((lo, hi, category))

        shard_entries.sort(key=lambda item: (item[0], item[1]))
        prev_hi = 0
        shard_total = 0
        shard_base = 0
        shard_ple = 0
        shard_mtp = 0
        for lo, hi, category in shard_entries:
            if lo < prev_hi:
                return None
            sz = hi - lo
            prev_hi = hi
            shard_total += sz
            if category == "base":
                shard_base += sz
            elif category == "ple":
                shard_ple += sz
            elif category == "mtp":
                shard_mtp += sz
        total_payload += min(shard_total, data_limit)
        base_bytes += min(shard_base, data_limit)
        ple_bytes += min(shard_ple, data_limit)
        mtp_bytes += min(shard_mtp, data_limit)

    if (not resident_head) and hi4_resident:
        if hi4_path is None or not hi4_path.is_file():
            return None
        try:
            hi4_sz = hi4_path.stat().st_size
        except OSError:
            return None
        base_bytes += hi4_sz
        total_payload += hi4_sz

    if total_payload < _MIN_HEADER_ESTIMATE_BYTES:
        return None
    # Runtime `_checkpoint.py` promotes PLE to `DeviceResidentShardedPLE` ONLY for native affine
    # Q4 shards (`weight` as `U32` with matching `BF16` `scales` & `biases`); BF16/FP8/non-Q4 PLE
    # tables stay disk-backed even when `ple_mmap="off"` or on 64+ GB hosts.
    if ple_bytes > 0:
        ple_all_q4 = (
            (not ple_non_q4)
            and bool(ple_shards)
            and all(
                set(parts.keys()) == {"weight", "scales", "biases"}
                and parts.get("weight") == "U32"
                and parts.get("scales") == "BF16"
                and parts.get("biases") == "BF16"
                for parts in ple_shards.values()
            )
        )
        if not ple_all_q4:
            ple_bytes = 0
    return base_bytes + overlay.total_bytes, ple_bytes, mtp_bytes


def _estimate_qwen4_from_headers(
    model_dir: Path,
    *,
    load_vision: bool,
    load_mtp_eager: bool,
    ple_mmap: bool,
    mmap_emb: bool,
    resident_head: bool,
    hi4_resident: bool,
    bw_cfg: Mapping[str, Any] | None,
    overlay: _Qwen4OverlayInfo,
) -> int | None:
    """Sum resident Qwen4 payload bytes from `.safetensors` headers, or `None` if shards are incomplete."""
    comp = _estimate_qwen4_components_from_headers(
        model_dir,
        load_vision=load_vision,
        mmap_emb=mmap_emb,
        resident_head=resident_head,
        hi4_resident=hi4_resident,
        bw_cfg=bw_cfg,
        overlay=overlay,
    )
    if comp is None:
        return None
    base_bytes, ple_bytes, mtp_bytes = comp
    return base_bytes + (mtp_bytes if load_mtp_eager else 0) + (0 if ple_mmap else ple_bytes)


def _estimate_qwen4_components_from_config(
    cfg: Mapping[str, Any],
    *,
    load_vision: bool,
    mmap_emb: bool,
    resident_head: bool,
    hi4_resident: bool,
    bw_cfg: Mapping[str, Any] | None,
    overlay: _Qwen4OverlayInfo,
) -> tuple[int, int, int] | None:
    """Estimate `(non_ple_no_mtp_bytes, ple_bytes, mtp_bytes)` analytically from `config.json`."""
    num_layers = _pos_int(cfg.get("num_hidden_layers"))
    hidden_size = _pos_int(cfg.get("hidden_size"))
    num_experts = _pos_int(cfg.get("num_experts"))
    moe_inter = _pos_int(cfg.get("moe_intermediate_size"))
    if num_layers is None or hidden_size is None or num_experts is None or moe_inter is None:
        return None
    vocab_size = _pos_int(cfg.get("vocab_size")) or 248320
    params_per_expert = 3 * hidden_size * moe_inter
    trunk_scale = (num_layers * hidden_size * hidden_size) / float(_QWEN4_REF_TRUNK_UNITS)

    omx = cfg.get("omx_xort")
    if isinstance(omx, Mapping) and omx:
        hot_fmt = str(omx.get("hot_format") or "none").strip().lower()
        hot_bpw = _QWEN4_HOT_FORMAT_BPW.get(hot_fmt)
        if hot_bpw is None:
            return None
        n_hot = omx.get("n_hot_per_layer")
        if isinstance(n_hot, list) and len(n_hot) == num_layers and all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= num_experts for v in n_hot
        ):
            total_hot = sum(n_hot)
        elif hot_fmt in _QWEN4_UNIFORM_HOT_FORMATS:
            total_hot = 0
        else:
            return None
        total_cold = (num_layers * num_experts) - total_hot
        expert_bytes = int((total_hot * hot_bpw + total_cold * _QWEN4_COLD_XORT_BPW) * params_per_expert / 8.0)
        cascaded = omx.get("cascaded_repack")
        raw_trunk = cascaded.get("trunk_bytes") if isinstance(cascaded, Mapping) else None
        trunk_bytes = _pos_int(raw_trunk) or int(_QWEN4_REF_TRUNK_BYTES * trunk_scale)
        embed_bpw = 8.5
        head_bpw = 6.5
    else:
        qcfg = cfg.get("quantization") or cfg.get("quantization_config")
        qmap = qcfg if isinstance(qcfg, Mapping) else {}
        bits = _pos_int(qmap.get("bits"))
        if bits in (2, 3, 4, 5, 6, 8):
            gs = _pos_int(qmap.get("group_size")) or 64
            bpw = float(bits) + (32.0 / float(gs))
        elif str(qmap.get("quant_method") or "").strip().lower() == "fp8":
            bpw = 8.0
        elif str(cfg.get("torch_dtype") or cfg.get("dtype") or "").strip().lower() in (
            "bfloat16",
            "float16",
            "bf16",
            "fp16",
        ):
            bpw = 16.0
        else:
            return None
        expert_bytes = int(num_layers * num_experts * params_per_expert * bpw / 8.0)
        trunk_bpw_scale = (bpw / 4.5) if bpw > 8.5 else 1.0
        trunk_bytes = int(_QWEN4_REF_TRUNK_BYTES * trunk_scale * trunk_bpw_scale)
        embed_bpw = max(bpw, 8.5)
        head_bpw = max(bpw, 6.5)

    if overlay.replaced_moe_layers:
        replaced_cnt = sum(1 for li in overlay.replaced_moe_layers if 0 <= li < num_layers)
        if replaced_cnt > 0:
            expert_bytes = int(expert_bytes * (1.0 - (replaced_cnt / float(num_layers)))) + overlay.moe_overlay_bytes
    elif overlay.moe_overlay_bytes > 0:
        expert_bytes += overlay.moe_overlay_bytes

    # Dense overlays replace existing trunk linear weights in place; avoid double-counting them
    # when base shard headers are unavailable while staying conservative (never under-estimating).
    if overlay.replaced_dense_stems and overlay.dense_overlay_bytes > 0:
        trunk_bytes = max(trunk_bytes, overlay.dense_overlay_bytes)
    if overlay.other_overlay_bytes > 0:
        trunk_bytes += overlay.other_overlay_bytes

    embed_bytes = 0 if mmap_emb else int(vocab_size * hidden_size * embed_bpw / 8.0)
    if resident_head:
        head_bytes = int(vocab_size * hidden_size * head_bpw / 8.0)
    elif bw_cfg is not None and hi4_resident:
        head_bytes = int(vocab_size * hidden_size * 4.5 / 8.0)
    else:
        head_bytes = 0

    vision_bytes = 0
    if load_vision and isinstance(cfg.get("vision_config"), Mapping) and cfg["vision_config"]:
        if not bool(cfg.get("language_model_only", False)):
            vision_bytes = _QWEN4_REF_VISION_BYTES

    ple_bytes = 0
    ple_ids = cfg.get("ple_layer_ids")
    if isinstance(ple_ids, list) and ple_ids:
        n_ple = len(ple_ids)
        ngram_base = _pos_int(cfg.get("ngram_vocab_size_base"))
        ple_dim = _pos_int(cfg.get("ple_embed_dim"))
        if ngram_base is not None and ple_dim is not None:
            # 4-bit g=32 n-gram PLE tables with BF16 scales/biases (~5.0 bpw).
            ple_bytes = int(n_ple * ngram_base * ple_dim * (5.0 / 8.0))
        else:
            ple_bytes = n_ple * _QWEN4_REF_PLE_BYTES

    mtp_bytes = 0
    if cfg.get("mtp") or _pos_int(cfg.get("mtp_num_hidden_layers")):
        n_mtp = _pos_int(cfg.get("mtp_num_hidden_layers")) or 1
        mtp_bytes = n_mtp * _QWEN4_REF_MTP_BYTES

    return expert_bytes + trunk_bytes + embed_bytes + head_bytes + vision_bytes, ple_bytes, mtp_bytes


def _estimate_qwen4_from_config(
    cfg: Mapping[str, Any],
    *,
    load_vision: bool,
    load_mtp_eager: bool,
    ple_mmap: bool,
    mmap_emb: bool,
    resident_head: bool,
    hi4_resident: bool,
    bw_cfg: Mapping[str, Any] | None,
    overlay: _Qwen4OverlayInfo,
) -> int | None:
    """Estimate resident Qwen4 weight bytes analytically from `config.json` when shards are absent."""
    comp = _estimate_qwen4_components_from_config(
        cfg,
        load_vision=load_vision,
        mmap_emb=mmap_emb,
        resident_head=resident_head,
        hi4_resident=hi4_resident,
        bw_cfg=bw_cfg,
        overlay=overlay,
    )
    if comp is None:
        return None
    base_bytes, ple_bytes, mtp_bytes = comp
    return base_bytes + (mtp_bytes if load_mtp_eager else 0) + (0 if ple_mmap else ple_bytes)


def _estimate_qwen4_dir_approx_ram_gb(model_dir: Path, factory_kwargs: Mapping[str, Any]) -> float | None:
    cfg = _load_qwen4_config(model_dir)
    if cfg is None:
        return None
    (
        load_vision,
        load_mtp_eager,
        mmap_emb,
        resident_head,
        hi4_resident,
        low_mem,
        bw_cfg,
    ) = _qwen4_non_ple_residency_flags(cfg, factory_kwargs)
    overlay = _load_qwen4_overlay_info(factory_kwargs)
    components = _estimate_qwen4_components_from_headers(
        model_dir,
        load_vision=load_vision,
        mmap_emb=mmap_emb,
        resident_head=resident_head,
        hi4_resident=hi4_resident,
        bw_cfg=bw_cfg,
        overlay=overlay,
    )
    if components is None:
        components = _estimate_qwen4_components_from_config(
            cfg,
            load_vision=load_vision,
            mmap_emb=mmap_emb,
            resident_head=resident_head,
            hi4_resident=hi4_resident,
            bw_cfg=bw_cfg,
            overlay=overlay,
        )
    if components is None:
        return None
    base_bytes, ple_bytes, mtp_bytes = components
    (
        _,
        _,
        ple_mmap,
        _,
        _,
        _,
        _,
        _,
    ) = _qwen4_residency_flags(
        cfg,
        factory_kwargs,
        weights_bytes=base_bytes,
        ple_bytes=ple_bytes,
        mtp_bytes=mtp_bytes,
        overlay=overlay,
    )
    resident_bytes = base_bytes + (mtp_bytes if load_mtp_eager else 0) + (0 if ple_mmap else ple_bytes)
    overhead = _QWEN4_OVERHEAD_LOW_MEM_GIB if low_mem else _QWEN4_OVERHEAD_STANDARD_GIB
    return max(0.5, round((resident_bytes / _GIB) + overhead, 2))


def _resolve_qwen4_explicit_ref(raw: Any) -> tuple[Path | None, str | None, str | None]:
    """Resolve a Qwen4 path, preset alias, or `org/repo` into `(local_dir, source, preset_key)`."""
    if isinstance(raw, Path):
        cand = raw.expanduser()
        if cand.exists():
            return (cand if cand.is_dir() else cand.parent), "local", None
        return None, None, None
    raw_str = str(raw).strip() if raw is not None else ""
    if not raw_str:
        return None, None, None
    cand = Path(raw_str).expanduser()
    if cand.exists():
        return (cand if cand.is_dir() else cand.parent), "local", None
    preset_key = raw_str.lower()
    if preset_key in _QWEN4_REPO_PRESETS:
        preset_key = _QWEN4_REPO_PRESETS[preset_key]
    if preset_key in _QWEN4_PRESET_REPOS:
        snap = _find_hf_snapshot(_QWEN4_PRESET_REPOS[preset_key])
        if snap is not None:
            return snap, "hf", preset_key
        return None, None, preset_key
    if _HF_REPO_RE.fullmatch(raw_str):
        snap = _find_hf_snapshot(raw_str)
        if snap is not None:
            return snap, "hf", None
    return None, None, None


def estimate_qwen4_approx_ram_gb(
    factory_kwargs: Mapping[str, Any] | None = None,
    *,
    model_dir: str | Path | None = None,
    home_env_var: str = "FAST_QWEN4_HOME",
    package_dir_name: str = "fast-qwen4",
    local_weight_relpaths: Sequence[str] = ("artifacts/hf_model/config.json",),
    hf_repos: Sequence[str] = ("mlx-community/Qwen4-35B-A3B-oQ4e-mtp",),
    default: float = DEFAULT_QWEN4_APPROX_RAM_GB,
) -> float:
    """Estimate Qwen4-35B-A3B resident RAM in GiB from pack metadata/headers without importing MLX."""
    fkw = dict(factory_kwargs or {})
    explicit = model_dir if model_dir is not None else fkw.get("model_dir")
    if explicit is None:
        env_raw = (os.environ.get("FAST_QWEN4_MODEL_DIR") or "").strip()
        if env_raw:
            explicit = env_raw

    if explicit is not None:
        explicit_str = str(explicit).strip() if not isinstance(explicit, Path) else str(explicit)
        if explicit_str:
            resolved_dir, _, preset_key = _resolve_qwen4_explicit_ref(explicit)
            if resolved_dir is not None:
                est = _estimate_qwen4_dir_approx_ram_gb(resolved_dir, fkw)
                if est is not None:
                    return est
            if preset_key is not None:
                return float(_QWEN4_PRESET_APPROX_RAM_GB[preset_key])
            return float(default)

    if package_dir_name:
        pkg_dir = _package_origin_dir("fast_qwen4")
        if pkg_dir is not None:
            try:
                home = resolve_home_dir(
                    pkg_dir / "__init__.py",
                    env_var=(home_env_var or "FAST_QWEN4_HOME"),
                    cache_name=package_dir_name,
                    depth_up=3,
                    home=fkw.get("home"),
                    marker_dirs=("artifacts",),
                )
                for rel in local_weight_relpaths:
                    rel_path = home / rel
                    if rel_path.exists():
                        est = _estimate_qwen4_dir_approx_ram_gb(
                            rel_path if rel_path.is_dir() else rel_path.parent,
                            fkw,
                        )
                        if est is not None:
                            return est
            except Exception:
                pass

    for repo_id in hf_repos:
        snap = _find_hf_snapshot(repo_id)
        if snap is not None:
            est = _estimate_qwen4_dir_approx_ram_gb(snap, fkw)
            if est is not None:
                return est
    return float(default)


def _resolve_qwen4_spec(
    spec: ModelSpec,
    *,
    model_dir: str | Path | None = None,
    fkw: Mapping[str, Any] | None = None,
) -> ModelSpec:
    """Refine `approx_ram_gb` for auto-sized Qwen4 specs (preserving explicit overrides like 22.0)."""
    if not _is_qwen4_factory(spec.factory) or not spec.approx_ram_gb_auto:
        return spec
    eff_fkw = spec.factory_kwargs if fkw is None else fkw
    est = estimate_qwen4_approx_ram_gb(
        eff_fkw,
        model_dir=model_dir,
        home_env_var=spec.home_env_var or "FAST_QWEN4_HOME",
        package_dir_name=spec.package_dir_name or "fast-qwen4",
        local_weight_relpaths=spec.local_weight_relpaths or ("artifacts/hf_model/config.json",),
        hf_repos=spec.hf_repos or (),
        default=DEFAULT_QWEN4_APPROX_RAM_GB,
    )
    return replace(spec, approx_ram_gb=est) if est != spec.approx_ram_gb else spec


def _package_origin_dir(package_name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(package_name)
    except Exception:
        return None
    if spec is None:
        return None
    locs = getattr(spec, "submodule_search_locations", None)
    if locs:
        return Path(next(iter(locs))).resolve()
    if spec.origin:
        return Path(spec.origin).resolve().parent
    return None


def probe_model_spec(spec: ModelSpec) -> ModelProbeStatus:
    """Check whether `spec`'s package and local weight artifacts exist WITHOUT importing MLX."""
    pkg_dir = _package_origin_dir(spec.package)
    if pkg_dir is None:
        return ModelProbeStatus(
            spec=spec,
            package_installed=False,
            weights_ready=False,
            reason=f"package `{spec.package}` not installed",
        )

    # Custom explicit model_dir in factory_kwargs
    explicit_model_dir = spec.factory_kwargs.get("model_dir")
    if explicit_model_dir:
        if _is_qwen4_factory(spec.factory):
            explicit_str = str(explicit_model_dir).strip() if not isinstance(explicit_model_dir, Path) else str(explicit_model_dir)
            if explicit_str:
                resolved_dir, source, _ = _resolve_qwen4_explicit_ref(explicit_model_dir)
                if resolved_dir is not None:
                    reason = "custom model_dir ready" if source == "local" else "HF hub cache ready"
                    return ModelProbeStatus(
                        spec=_resolve_qwen4_spec(spec, model_dir=explicit_model_dir),
                        package_installed=True,
                        weights_ready=True,
                        reason=reason,
                    )
                return ModelProbeStatus(
                    spec=_resolve_qwen4_spec(spec, model_dir=explicit_model_dir),
                    package_installed=True,
                    weights_ready=False,
                    reason="configured model_dir does not exist",
                )
        else:
            p = Path(str(explicit_model_dir)).expanduser()
            if p.exists():
                return ModelProbeStatus(spec=spec, package_installed=True, weights_ready=True, reason="custom model_dir ready")
            return ModelProbeStatus(
                spec=spec,
                package_installed=True,
                weights_ready=False,
                reason="configured model_dir does not exist",
            )

    if _is_qwen4_factory(spec.factory):
        env_model_dir = (os.environ.get("FAST_QWEN4_MODEL_DIR") or "").strip()
        if env_model_dir:
            resolved_dir, source, _ = _resolve_qwen4_explicit_ref(env_model_dir)
            if resolved_dir is not None:
                reason = "local model_dir ready" if source == "local" else "HF hub cache ready"
                return ModelProbeStatus(
                    spec=_resolve_qwen4_spec(spec, model_dir=env_model_dir),
                    package_installed=True,
                    weights_ready=True,
                    reason=reason,
                )
            return ModelProbeStatus(
                spec=_resolve_qwen4_spec(spec, model_dir=env_model_dir),
                package_installed=True,
                weights_ready=False,
                reason="configured FAST_QWEN4_MODEL_DIR is not staged locally",
            )

    # Check package artifacts home (worktree-aware, pure stdlib)
    if spec.package_dir_name:
        try:
            home = resolve_home_dir(
                pkg_dir / "__init__.py",
                env_var=(spec.home_env_var or f"FAST_{spec.model_id.upper().replace('-', '_')}_HOME"),
                cache_name=spec.package_dir_name,
                depth_up=3,
                marker_dirs=("artifacts",),
            )
            for rel in spec.local_weight_relpaths:
                rel_p = home / rel
                if rel_p.exists():
                    resolved = _resolve_qwen4_spec(spec, model_dir=(rel_p if rel_p.is_dir() else rel_p.parent))
                    return ModelProbeStatus(
                        spec=resolved,
                        package_installed=True,
                        weights_ready=True,
                        reason="local artifacts ready",
                    )
            # Also check artifacts/weights/*.npz or *.safetensors generically
            wdir = home / "artifacts" / "weights"
            if wdir.is_dir():
                for child in wdir.iterdir():
                    if child.suffix in (".npz", ".safetensors"):
                        return ModelProbeStatus(
                            spec=_resolve_qwen4_spec(spec),
                            package_installed=True,
                            weights_ready=True,
                            reason="local artifacts/weights ready",
                        )
        except Exception:
            pass

    for repo_id in spec.hf_repos:
        snap = _find_hf_snapshot(repo_id)
        if snap is not None:
            return ModelProbeStatus(
                spec=_resolve_qwen4_spec(spec, model_dir=snap),
                package_installed=True,
                weights_ready=True,
                reason="HF hub cache ready",
            )

    return ModelProbeStatus(
        spec=spec,
        package_installed=True,
        weights_ready=False,
        reason=f"weights not staged locally (run `{spec.setup_hint or 'scripts/setup_all.py'}`)",
    )


def load_custom_model_specs(config_path: str | Path) -> list[ModelSpec]:
    """Load additional `ModelSpec` entries from a JSON config file (`{\"models\": [...]}` or list)."""
    raw = json.loads(Path(config_path).expanduser().read_text(encoding="utf-8"))
    entries = raw.get("models") if isinstance(raw, Mapping) else raw
    if not isinstance(entries, list):
        raise ValueError("Custom model config must be a JSON list or object with a `models` list")
    specs: list[ModelSpec] = []
    for idx, row in enumerate(entries):
        if not isinstance(row, Mapping):
            raise ValueError(f"Model config entry #{idx} must be an object")
        mid = str(row.get("model_id") or row.get("id") or "").strip()
        kind = str(row.get("kind") or "chat").strip().lower()
        factory = str(row.get("factory") or "").strip()
        if not mid or kind not in ("chat", "embedding") or ":" not in factory:
            raise ValueError(
                f"Model config entry #{idx} requires `model_id`, `kind` (chat|embedding), and `factory` (module:qualname)"
            )
        pkg = str(row.get("package") or factory.split(":", 1)[0].split(".", 1)[0])
        fkw = _apply_qwen4_factory_defaults(factory, row.get("factory_kwargs"))
        raw_ram = row.get("approx_ram_gb")
        approx_ram_auto = False
        if raw_ram is not None:
            approx_ram = float(raw_ram)
        elif _is_qwen4_factory(factory):
            approx_ram_auto = True
            approx_ram = estimate_qwen4_approx_ram_gb(
                fkw,
                hf_repos=tuple(str(r) for r in (row.get("hf_repos") or ())),
                default=DEFAULT_QWEN4_APPROX_RAM_GB,
            )
        else:
            approx_ram = 4.0
        specs.append(
            ModelSpec(
                model_id=mid,
                kind=kind,  # type: ignore[arg-type]
                package=pkg,
                factory=factory,
                factory_kwargs=fkw,
                aliases=tuple(str(a) for a in (row.get("aliases") or ())),
                approx_ram_gb=approx_ram,
                uses_gpu=bool(row.get("uses_gpu", True)),
                family=str(row.get("family") or "full-silicon"),
                parameter_size=str(row.get("parameter_size") or "unknown"),
                quantization_level=str(row.get("quantization_level") or "MLX"),
                context_length=int(row.get("context_length", 32768 if kind == "chat" else 512)),
                embedding_length=int(row.get("embedding_length", 0)),
                capabilities=tuple(str(c) for c in (row.get("capabilities") or ())),
                owned_by=str(row.get("owned_by") or "local"),
                extra_key=str(row.get("extra_key") or "fast_chat"),
                batch_profile=str(row.get("batch_profile") or "gpu"),
                batch_require=(dict(row["batch_require"]) if isinstance(row.get("batch_require"), Mapping) else None),
                approx_ram_gb_auto=approx_ram_auto,
            )
        )
    return specs


def discover_catalog(
    *,
    specs: Sequence[ModelSpec] = BUILTIN_MODEL_CATALOG,
    selected_models: Sequence[str] | None = None,
    include_unavailable: bool = False,
) -> list[ModelProbeStatus]:
    """Probe `specs` and optionally filter by requested model IDs/aliases and availability."""
    probed = [probe_model_spec(s) for s in specs]
    if selected_models:
        wanted = {m.strip().lower() for m in selected_models if m.strip()}
        filtered: list[ModelProbeStatus] = []
        for st in probed:
            names = {a.lower() for a in st.spec.all_aliases()}
            if names & wanted:
                filtered.append(st)
        probed = filtered
    if not include_unavailable:
        probed = [st for st in probed if st.available]
    return probed


class UmaBudgetCoordinator:
    """Coordinates multiple lazy `SubprocessIdleEngineManager` workers inside a safe UMA ceiling.

    Lock ordering invariant (deadlock-free):
      `UmaBudgetCoordinator._budget_lock` -> `SubprocessIdleEngineManager._cv` (only via non-blocking
      `status()` and `evict_now(wait_if_busy=False)`). Managers release `_cv` before invoking
      `before_spawn_hook`.
    """

    def __init__(
        self,
        *,
        max_uma_bytes: int | None = None,
        max_loaded_models: int | None = None,
        quiescence_guard: FastWorkerQuiescenceGuard | None = None,
    ) -> None:
        if max_uma_bytes is not None:
            self.max_uma_bytes: int = max(256 * 1024 * 1024, int(max_uma_bytes))
        else:
            host_bytes = host_phys_memory_bytes()
            if host_bytes and host_bytes > 0:
                rec = recommended_safe_wired_limit_bytes(host_bytes, host_bytes)
                self.max_uma_bytes = int(rec) if rec > 0 else int(host_bytes * 0.72)
            else:
                self.max_uma_bytes = int(16 * (1024**3))
        self.max_loaded_models: int | None = (
            max(1, int(max_loaded_models)) if max_loaded_models is not None else None
        )
        self.quiescence_guard = quiescence_guard
        self._budget_lock = threading.Lock()
        self._specs: dict[str, ModelSpec] = {}
        self._managers: dict[str, Any] = {}
        self._admitted_spawns: set[str] = set()
        self.lru_evictions_total: int = 0

    def register(self, spec: ModelSpec, manager: Any) -> None:
        with self._budget_lock:
            self._specs[spec.model_id] = spec
            self._managers[spec.model_id] = manager

    @staticmethod
    def _estimate_loaded_bytes(spec: ModelSpec, status: Mapping[str, Any]) -> int:
        wmem = status.get("worker_mem")
        if isinstance(wmem, Mapping):
            pf_mb = wmem.get("phys_footprint_mb") or wmem.get("rss_mb")
            if isinstance(pf_mb, (int, float)) and pf_mb > 0:
                return int(float(pf_mb) * 1024 * 1024)
        return int(max(0.1, float(spec.approx_ram_gb)) * (1024**3))

    def make_before_spawn_hook(self, model_id: str) -> Callable[[Any], None]:
        def _hook(_mgr: Any) -> None:
            self.prepare_for_spawn(model_id)

        return _hook

    def make_after_spawn_hook(self, model_id: str) -> Callable[[Any, bool], None]:
        def _hook(_mgr: Any, _succeeded: bool) -> None:
            self.release_spawn(model_id)

        return _hook

    def release_spawn(self, target_model_id: str) -> None:
        with self._budget_lock:
            self._admitted_spawns.discard(target_model_id)

    def allow_batch_residency(self) -> bool:
        """Keep interactive GPU models on the fresh batch scheduling path."""
        with self._budget_lock:
            return all(
                mid not in self._admitted_spawns and manager.status().get("state") == "UNLOADED"
                for mid, manager in self._managers.items() if self._specs[mid].uses_gpu
            )

    def _resident_usage(self, target: str | None = None) -> tuple[int, int, list[tuple[float, str, Any]], bool]:
        """Count reserved, loaded and stopping models until their processes exit."""
        loaded_bytes = loaded_count = 0
        idle = []
        stopping = False
        for mid, mgr in self._managers.items():
            if mid == target:
                continue
            st = mgr.status()
            state = str(st.get("state") or "UNLOADED").upper()
            retiring = state == "EVICTING" or st.get("reaping_pid") is not None
            if not retiring and state != "READY" and mid not in self._admitted_spawns:
                continue
            stopping |= retiring
            spec = self._specs[mid]
            footprint = self._estimate_loaded_bytes(spec, st)
            if retiring:
                # The last sample may precede allocations made by an in-flight call.
                footprint = max(footprint, int(spec.approx_ram_gb * 1024**3))
            loaded_bytes += footprint
            loaded_count += 1
            if not retiring and state == "READY" and int(st.get("active_requests") or 0) == 0:
                idle.append((float(st.get("last_activity_epoch") or 0.0), mid, mgr))
        return loaded_bytes, loaded_count, idle, stopping
    def ensure_headroom_for_external_gb(self, needed_gb: float, *, exclude_model_id: str | None = None) -> None:
        """Evict LRU idle resident models before submitting a local GPU `fast-worker` batch job."""
        needed_bytes = int(max(0.1, float(needed_gb)) * (1024**3))
        with self._budget_lock:
            while True:
                loaded_bytes, _, idle_victims, stopping = self._resident_usage()
                if (loaded_bytes + needed_bytes) <= self.max_uma_bytes:
                    return
                if not idle_victims:
                    if stopping:
                        raise CapacityExhaustedError("Waiting for a worker to release memory")
                    return
                idle_victims.sort(key=lambda t: t[0])
                _, _, victim_mgr = idle_victims[0]
                if victim_mgr.evict_now(wait_if_busy=False):
                    self.lru_evictions_total += 1
                else:
                    _, _, _, stopping = self._resident_usage()
                    if stopping:
                        raise CapacityExhaustedError("Waiting for a worker to release memory")
                    return

    def prepare_for_spawn(self, target_model_id: str) -> None:
        """Check `fast-worker` quiescence guard and evict LRU idle models until UMA budget fits."""
        spec = self._specs.get(target_model_id)
        if spec is None:
            return
        if self.quiescence_guard is not None:
            self.quiescence_guard.assert_spawn_allowed(target_model_id, uses_gpu=spec.uses_gpu)

        needed_bytes = int(max(0.1, float(spec.approx_ram_gb)) * (1024**3))

        with self._budget_lock:
            while True:
                loaded_bytes, loaded_count, idle_victims, _ = self._resident_usage(target_model_id)

                over_uma = (loaded_count > 0) and ((loaded_bytes + needed_bytes) > self.max_uma_bytes)
                over_slots = (self.max_loaded_models is not None) and ((loaded_count + 1) > self.max_loaded_models)
                if not over_uma and not over_slots:
                    self._admitted_spawns.add(target_model_id)
                    return

                if not idle_victims:
                    used_gb = round(loaded_bytes / (1024**3), 2)
                    need_gb = round(needed_bytes / (1024**3), 2)
                    cap_gb = round(self.max_uma_bytes / (1024**3), 2)
                    raise CapacityExhaustedError(
                        f"Cannot load `{target_model_id}` (~{need_gb} GiB): "
                        f"{loaded_count} active model(s) currently hold ~{used_gb} GiB / {cap_gb} GiB budget "
                        "with no idle model available to evict.",
                        retry_after_sec=5,
                        status_code=429,
                    )

                idle_victims.sort(key=lambda t: t[0])
                _, victim_id, victim_mgr = idle_victims[0]
                evicted = bool(victim_mgr.evict_now(wait_if_busy=False))
                if evicted:
                    self.lru_evictions_total += 1
                else:
                    # Victim became busy concurrently; retry loop to pick next idle victim or fail closed
                    if len(idle_victims) == 1:
                        raise CapacityExhaustedError(
                            f"Cannot load `{target_model_id}`: idle eviction of `{victim_id}` contended with active request.",
                            retry_after_sec=3,
                            status_code=429,
                        )


class UnifiedModelGateway:
    """Single-port multi-model lazy daemon unifying OpenAI, Anthropic, Responses, Batches, and Ollama."""

    def __init__(
        self,
        specs: Sequence[ModelSpec],
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_GATEWAY_PORT,
        idle_unload_sec: float | None = DEFAULT_IDLE_UNLOAD_SEC,
        max_uma_bytes: int | None = None,
        max_loaded_models: int | None = None,
        preload_models: Sequence[str] = (),
        allow_downloads: bool = False,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        batch_storage_dir: str | Path | None = None,
        batch_job_views: bool = False,
        batch_concurrency: int = 1,
        batch_chunks_per_job: int = 1,
        batch_chunk_size: int = 32,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        enable_anthropic: bool = True,
        enable_responses: bool = True,
        enable_batches: bool = True,
        enable_ollama: bool = True,
        batch_executor: BatchExecutorMode = "auto",
        batch_resident: bool = False,
        batch_cache_token_file: str | None = None,
        batch_approved_node: str | None = None,
        batch_trust_coordinator: bool = False,
        fast_worker_url: str | None = None,
        fast_worker_token_file: str | Path | None = None,
        fast_worker_state_dir: str | Path | None = None,
        respect_fast_worker_quiescence: bool = True,
        block_on_any_gpu_job: bool = False,
        quiescence_guard: FastWorkerQuiescenceGuard | None = None,
        fast_worker_executor: FastWorkerBatchExecutor | None = None,
        include_agx_telemetry: bool = True,
        python_executable: str | None = None,
        default_chat_model: str | None = None,
        default_embedding_model: str | None = None,
        cors_allowed_origins: Sequence[str] | None = None,
    ) -> None:
        if not specs:
            raise ValueError("UnifiedModelGateway requires at least one ModelSpec")

        self.specs: list[ModelSpec] = list(specs)
        if isinstance(fast_worker_executor, FastWorkerBatchExecutor) and (
                fast_worker_executor.approved_node or fast_worker_executor.cache_scope):
            raise ValueError("Configure private batch options on the gateway")
        status_reader = None
        if batch_approved_node:
            from .batch_placement import connect, validate_origin
            validate_origin(fast_worker_url or "")

            def status_reader():
                client = connect(fast_worker_url.rstrip("/"), fast_worker_token_file, fast_worker_state_dir)
                return client.status().to_dict()

        self.quiescence_guard = (
            quiescence_guard
            if quiescence_guard is not None
            else FastWorkerQuiescenceGuard(
                enabled=respect_fast_worker_quiescence,
                coordinator_url=fast_worker_url,
                token_file=fast_worker_token_file,
                state_dir=fast_worker_state_dir,
                block_on_any_gpu_job=block_on_any_gpu_job,
                yield_idle_resident=batch_resident,
                status_reader=status_reader,
            )
        )
        self.coordinator = UmaBudgetCoordinator(
            max_uma_bytes=max_uma_bytes,
            max_loaded_models=max_loaded_models,
            quiescence_guard=self.quiescence_guard,
        )
        if batch_resident and not respect_fast_worker_quiescence:
            raise ValueError("--batch-resident requires the fast-worker guard")
        if batch_resident and host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("--batch-resident requires a private loopback gateway")
        if batch_resident and (not batch_storage_dir or batch_executor != "fast-worker"):
            raise ValueError("--batch-resident requires --batch-storage-dir and --batch-executor fast-worker")
        if bool(batch_approved_node) != batch_trust_coordinator:
            raise ValueError("Placement requires both --batch-approved-node and --batch-trust-coordinator")
        if batch_cache_token_file or batch_approved_node:
            if (batch_resident or not respect_fast_worker_quiescence or not batch_storage_dir
                    or batch_executor != "fast-worker" or fast_worker_executor is not None
                    or host not in ("127.0.0.1", "::1", "localhost")):
                raise ValueError("Private batch options require a guarded loopback gateway, durable "
                                 "storage and fresh fast-worker jobs")
            if batch_approved_node and (batch_cache_token_file or allow_downloads
                                        or batch_chunks_per_job != 1 or batch_concurrency != 1):
                raise ValueError("Placement requires one offline, uncached chunk at a time")
            if batch_cache_token_file and any(spec.factory_kwargs.get("prefix_disk_dir") is not None for spec in self.specs):
                raise ValueError("Batch cache requires gateway-managed disk settings")
            if batch_cache_token_file and prefix_disk_dir:
                disk = Path(prefix_disk_dir).expanduser().resolve()
                storage = Path(batch_storage_dir).expanduser().resolve()
                if storage.is_relative_to(disk) or disk.is_relative_to(storage):
                    raise ValueError("Interactive and batch storage must be disjoint")
        self.fast_worker_executor = (
            fast_worker_executor
            if fast_worker_executor is not None
            else FastWorkerBatchExecutor(
                mode=batch_executor,
                resident=batch_resident,
                cache_token_file=batch_cache_token_file,
                approved_node=batch_approved_node,
                trust_coordinator=batch_trust_coordinator,
                allow_resident=self.coordinator.allow_batch_residency,
                coordinator_url=fast_worker_url,
                token_file=fast_worker_token_file,
                state_dir=fast_worker_state_dir,
                python_executable=python_executable,
                before_local_submit_hook=lambda mid, gb: self.coordinator.ensure_headroom_for_external_gb(gb, exclude_model_id=mid),
            )
        )

        self.managers: dict[str, SubprocessIdleEngineManager] = {}
        self.chat_adapters: dict[str, RollingOpenAIChatAdapter] = {}
        self.embedding_engines: dict[str, SubprocessIdleEngineManager] = {}
        self.model_aliases: dict[str, str] = {}
        self.model_metadata: dict[str, dict[str, Any]] = {}
        self.model_batch_targets: dict[str, BatchChunkTarget] = {}

        preload_set = {m.strip().lower() for m in preload_models if m.strip()}
        eff_idle = (float(idle_unload_sec) if (idle_unload_sec is not None and float(idle_unload_sec) > 0.0) else None)

        resolved_specs: list[ModelSpec] = []
        for raw_spec in self.specs:
            fkw = _apply_qwen4_factory_defaults(raw_spec.factory, raw_spec.factory_kwargs)
            if allow_downloads:
                if "local_files_only" in fkw:
                    fkw["local_files_only"] = False
                if "auto_prebuilt" in fkw:
                    fkw["auto_prebuilt"] = True

            spec = _resolve_qwen4_spec(raw_spec, fkw=fkw)
            if fkw != spec.factory_kwargs:
                spec = replace(spec, factory_kwargs=dict(fkw))
            resolved_specs.append(spec)

            sub_disk_dir: str | None = None
            if prefix_disk_dir is not None and spec.kind == "chat":
                root_disk = Path(prefix_disk_dir).expanduser().resolve()
                safe_sub = re.sub(r"[^A-Za-z0-9._-]", "_", spec.model_id).strip("._") or "model"
                cand_disk = (root_disk / safe_sub).resolve()
                if not cand_disk.is_relative_to(root_disk):
                    raise ValueError(f"Unsafe prefix_disk_dir subdir for model_id={spec.model_id!r}")
                sub_disk_dir = str(cand_disk)
                if _is_qwen4_factory(spec.factory):
                    # Qwen4 creates its rolling prefix trees lazily, after worker startup.
                    fkw.update(prefix_disk_dir=sub_disk_dir, prefix_disk_budget_mb=prefix_disk_budget_mb)

            mgr = SubprocessIdleEngineManager(
                spec.factory,
                factory_kwargs=fkw,
                idle_unload_sec=eff_idle,
                model_name=spec.model_id,
                dim=(spec.embedding_length if spec.embedding_length > 0 else None),
                max_dim=(spec.embedding_length if spec.embedding_length > 0 else None),
                max_seq_len=spec.context_length,
                preload=False,
                env={"FAST_BATCH_DURABLE": "1"} if batch_storage_dir else None,
                python_executable=python_executable,
                # Qwen3.5 uses its native batch grammar for buffered streams.
                # Qwen4's native stream also handles reasoning and tool parsing.
                use_rolling_in_worker=spec.kind == "chat" and spec.package not in ("fast_qwen3", "fast_qwen4"),
                prefix_disk_dir=sub_disk_dir,
                prefix_disk_budget_mb=prefix_disk_budget_mb,
                before_spawn_hook=self.coordinator.make_before_spawn_hook(spec.model_id),
                after_spawn_hook=self.coordinator.make_after_spawn_hook(spec.model_id),
                supports_multimodal=("vision" in spec.capabilities),
            )
            mgr.supports_infill = "insert" in spec.capabilities
            self.coordinator.register(spec, mgr)
            self.managers[spec.model_id] = mgr
            self.model_metadata[spec.model_id] = spec.to_ollama_metadata()
            self.model_batch_targets[spec.model_id] = BatchChunkTarget(
                factory=spec.factory,
                factory_kwargs=fkw,
                approx_ram_gb=spec.approx_ram_gb,
                profile=spec.batch_profile,
                require=spec.batch_require,
            )
            for alias in spec.all_aliases():
                self.model_aliases[alias] = spec.model_id
                self.model_aliases[alias.lower()] = spec.model_id

            if spec.kind == "chat":
                self.chat_adapters[spec.model_id] = RollingOpenAIChatAdapter(
                    mgr,
                    model_name=spec.model_id,
                    owned_by=spec.owned_by,
                    extra_key=spec.extra_key,
                    default_whitespace_flexible=spec.default_whitespace_flexible,
                    include_agx_telemetry=include_agx_telemetry,
                )
            else:
                self.embedding_engines[spec.model_id] = mgr

        self.specs = resolved_specs

        self.server = UnifiedOpenAIServer(
            embedding_engines=self.embedding_engines,
            chat_engines=self.chat_adapters,
            default_embedding_model=default_embedding_model,
            default_chat_model=default_chat_model,
            host=host,
            port=port,
            max_body_bytes=max_body_bytes,
            # Zero MLX in parent daemon: wired/cache limits live strictly inside child workers.
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
            include_agx_telemetry=include_agx_telemetry,
            enable_anthropic=enable_anthropic,
            enable_responses=enable_responses,
            enable_batches=enable_batches,
            enable_ollama=enable_ollama,
            model_aliases=self.model_aliases,
            model_metadata=self.model_metadata,
            batch_storage_dir=batch_storage_dir,
            batch_job_views=batch_job_views,
            batch_concurrency=batch_concurrency,
            batch_chunks_per_job=batch_chunks_per_job,
            batch_chunk_size=batch_chunk_size,
            fast_worker_executor=self.fast_worker_executor,
            model_batch_targets=self.model_batch_targets,
            cors_allowed_origins=cors_allowed_origins,
        )

        # Optional eager preloads (run through UMA coordinator cleanly)
        for spec in self.specs:
            if {a.lower() for a in spec.all_aliases()} & preload_set:
                self.managers[spec.model_id].ensure_loaded()

    @property
    def host(self) -> str:
        return self.server.host

    @property
    def port(self) -> int:
        return self.server.port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> UnifiedModelGateway:
        self.server.start()
        return self

    def serve_forever(self) -> None:
        self.server.serve_forever()

    def close(self) -> None:
        try:
            self.server.close()
        finally:
            for adapter in self.chat_adapters.values():
                try:
                    adapter.close()
                except Exception:
                    pass
            for mgr in self.managers.values():
                try:
                    mgr.close()
                except Exception:
                    pass

    def __enter__(self) -> UnifiedModelGateway:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI (`full-silicon serve|models|ps|evict` and `full-silicon-serve`)
# ---------------------------------------------------------------------------


def _http_client_json(
    url: str,
    *,
    method: str = "GET",
    body: Mapping[str, Any] | None = None,
    timeout_sec: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json", "User-Agent": "full-silicon-cli/0.1"}
    if raw is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=raw, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), (dict(data) if isinstance(data, Mapping) else {})
    except urllib.error.HTTPError as exc:
        try:
            data = json.loads(exc.read().decode("utf-8"))
        except Exception:
            data = {"error": str(exc)}
        return int(exc.code), (dict(data) if isinstance(data, Mapping) else {"error": str(data)})


def _cmd_models(args: argparse.Namespace) -> int:
    specs: list[ModelSpec] = list(BUILTIN_MODEL_CATALOG)
    if getattr(args, "config", None):
        specs.extend(load_custom_model_specs(args.config))
    statuses = discover_catalog(specs=specs, include_unavailable=True)
    if args.json:
        rows = [
            {
                "model_id": st.spec.model_id,
                "kind": st.spec.kind,
                "available": st.available,
                "package_installed": st.package_installed,
                "weights_ready": st.weights_ready,
                "approx_ram_gb": st.spec.approx_ram_gb,
                "aliases": list(st.spec.all_aliases()),
                "reason": st.reason,
                "setup_hint": st.spec.setup_hint,
            }
            for st in statuses
        ]
        print(json.dumps({"models": rows}, indent=2))
        return 0

    print(f"{'MODEL':<18} {'KIND':<10} {'STATUS':<12} {'RAM':<8} DETAILS")
    for st in statuses:
        badge = "ready" if st.available else ("missing" if st.package_installed else "uninstalled")
        ram = f"~{st.spec.approx_ram_gb:.1f}GB"
        print(f"{st.spec.model_id:<18} {st.spec.kind:<10} {badge:<12} {ram:<8} {st.reason}")
    return 0


def _cmd_ps(args: argparse.Namespace) -> int:
    port = OLLAMA_DEFAULT_PORT if args.ollama_port else int(args.port)
    base = (args.url or f"http://{args.host}:{port}").rstrip("/")
    try:
        st_code, payload = _http_client_json(f"{base}/api/ps", method="GET")
    except Exception as exc:
        print(f"Error connecting to {base}: {exc}", file=sys.stderr)
        return 1
    if st_code != 200:
        print(json.dumps(payload, indent=2), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    models = payload.get("models") or []
    if not models:
        print(f"No models currently loaded on {base}.")
        return 0
    print(f"{'NAME':<24} {'VRAM':<10} {'CTX':<8} EXPIRES")
    for m in models:
        vram_gb = float(m.get("size_vram", 0) or 0) / (1024**3)
        print(f"{str(m.get('name', '')):<24} {vram_gb:>6.2f} GB  {int(m.get('context_length', 0)):<8} {m.get('expires_at', '')}")
    return 0


def _cmd_evict(args: argparse.Namespace) -> int:
    port = OLLAMA_DEFAULT_PORT if args.ollama_port else int(args.port)
    base = (args.url or f"http://{args.host}:{port}").rstrip("/")
    body: dict[str, Any] = {"model": args.model} if args.model else {}
    try:
        st_code, payload = _http_client_json(f"{base}/v1/lifecycle/evict", method="POST", body=body)
    except Exception as exc:
        print(f"Error connecting to {base}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2))
    return 0 if st_code == 200 else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    specs: list[ModelSpec] = list(BUILTIN_MODEL_CATALOG)
    if getattr(args, "config", None):
        specs.extend(load_custom_model_specs(args.config))
    selected = [m.strip() for m in args.models.split(",") if m.strip()] if getattr(args, "models", None) else None
    statuses = discover_catalog(
        specs=specs,
        selected_models=selected,
        include_unavailable=bool(getattr(args, "allow_downloads", False)),
    )
    if not statuses:
        print(
            "No locally staged Full Silicon models found. Run `full-silicon models` to see status "
            "or `scripts/setup_all.py` to stage weights (or pass `--allow-downloads`).",
            file=sys.stderr,
        )
        return 2

    port = OLLAMA_DEFAULT_PORT if getattr(args, "ollama_port", False) else int(args.port)
    max_uma_bytes = (
        int(float(args.max_loaded_gb) * (1024**3))
        if getattr(args, "max_loaded_gb", None) is not None
        else None
    )
    preload = [m.strip() for m in args.preload.split(",") if m.strip()] if getattr(args, "preload", None) else []

    cors_origins: tuple[str, ...] | None
    if getattr(args, "no_cors", False):
        cors_origins = ()
    elif getattr(args, "cors_origin", None):
        cors_origins = tuple(str(x) for x in args.cors_origin)
    else:
        cors_origins = None

    gw = UnifiedModelGateway(
        [st.spec for st in statuses],
        host=args.host,
        port=port,
        idle_unload_sec=args.idle_unload_sec,
        max_uma_bytes=max_uma_bytes,
        max_loaded_models=args.max_loaded_models,
        preload_models=preload,
        allow_downloads=bool(args.allow_downloads),
        prefix_disk_dir=args.prefix_disk_dir,
        prefix_disk_budget_mb=args.prefix_disk_budget_mb,
        batch_storage_dir=args.batch_storage_dir,
        batch_job_views=args.batch_job_views,
        batch_concurrency=args.batch_concurrency,
        batch_chunks_per_job=args.batch_chunks_per_job,
        batch_chunk_size=args.batch_chunk_size,
        enable_anthropic=(not args.no_anthropic),
        enable_responses=(not args.no_responses),
        enable_batches=(not args.no_batches),
        enable_ollama=(not args.no_ollama),
        batch_executor=args.batch_executor,
        batch_resident=getattr(args, "batch_resident", False),
        batch_cache_token_file=getattr(args, "batch_cache_token_file", None),
        batch_approved_node=getattr(args, "batch_approved_node", None),
        batch_trust_coordinator=getattr(args, "batch_trust_coordinator", False),
        fast_worker_url=args.fast_worker_url,
        fast_worker_token_file=args.fast_worker_token_file,
        fast_worker_state_dir=args.fast_worker_state_dir,
        respect_fast_worker_quiescence=(not args.no_fast_worker_guard),
        block_on_any_gpu_job=bool(args.block_on_any_gpu_job),
        cors_allowed_origins=cors_origins,
    )

    chat_ids = list(gw.chat_adapters.keys())
    emb_ids = list(gw.embedding_engines.keys())
    budget_gb = gw.coordinator.max_uma_bytes / (1024**3)
    protocols = [
        p
        for p, on in (
            ("openai", True),
            ("responses", not args.no_responses),
            ("anthropic", not args.no_anthropic),
            ("batches", not args.no_batches),
            ("ollama", not args.no_ollama),
        )
        if on
    ]
    print(
        f"Full Silicon unified server listening on {gw.url}\n"
        f"  protocols:      {', '.join(protocols)}\n"
        f"  chat models:    {', '.join(chat_ids) or '(none)'}\n"
        f"  embed models:   {', '.join(emb_ids) or '(none)'}\n"
        f"  uma budget:     {budget_gb:.1f} GiB (idle_unload_sec={args.idle_unload_sec:g})\n"
        f"  fast-worker:    batch_executor={args.batch_executor}, quiescence_guard={not args.no_fast_worker_guard}",
        flush=True,
    )

    prev_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True

    try:
        gw.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        gw.close()
    return 0


def _add_serve_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT, help="Bind port (default: 8080)")
    p.add_argument("--ollama-port", action="store_true", help="Bind standard Ollama port 11434")
    p.add_argument("--models", default=None, help="Comma-separated model IDs/aliases to serve (default: all ready)")
    p.add_argument("--config", default=None, help="Optional JSON file defining extra ModelSpec entries")
    p.add_argument("--preload", default=None, help="Comma-separated model IDs to warm eagerly at startup")
    p.add_argument(
        "--idle-unload-sec",
        type=float,
        default=DEFAULT_IDLE_UNLOAD_SEC,
        help="Auto-evict idle model subprocesses after N seconds (default: 300; 0 disables)",
    )
    p.add_argument("--max-loaded-gb", type=float, default=None, help="Override cross-model UMA ceiling in GiB")
    p.add_argument("--max-loaded-models", type=int, default=None, help="Optional max simultaneously loaded models")
    p.add_argument("--allow-downloads", action="store_true", help="Allow lazy workers to fetch missing HF weights")
    p.add_argument("--prefix-disk-dir", default=None, help="Optional L2 PrefixDiskStore root directory")
    p.add_argument("--prefix-disk-budget-mb", type=int, default=2048, help="Per-model PrefixDiskStore budget in MiB")
    p.add_argument("--batch-cache-token-file",
                   help="Enable private batch prefix reuse with a bearer token for prefix-cache-capable models")
    p.add_argument("--batch-approved-node",
                   help="Pin durable batches for built-in model templates to this installed, verified node")
    p.add_argument("--batch-trust-coordinator", action="store_true",
                   help="Authorize prompt transfer to the coordinator and trust all its bearer holders")
    p.add_argument("--batch-resident", action="store_true",
                   help="Allow an opted-in local fast-worker agent to reuse vetted models between durable jobs")
    p.add_argument("--batch-job-views", action="store_true", help="Enable private loopback batch job pages")
    p.add_argument("--batch-concurrency", type=int, choices=(1, 2), default=1, help="Maximum active durable batches")
    p.add_argument("--batch-chunks-per-job", type=int, choices=(1, 2, 4), default=1,
                   help="Maximum compatible chunks per local worker job")
    p.add_argument("--batch-chunk-size", type=int, default=32, help="Generation prompts per chunk (1-32)")
    p.add_argument("--batch-storage-dir", default=None, help="Optional persistent directory for /v1/files & batches")
    p.add_argument(
        "--batch-executor",
        choices=("auto", "fast-worker", "local"),
        default="auto",
        help="Async batch execution backend: auto (use running fast-worker if available), fast-worker, or local",
    )
    p.add_argument("--fast-worker-url", default=None, help="Optional fast-worker coordinator URL")
    p.add_argument("--fast-worker-token-file", default=None, help="Optional fast-worker bearer token file")
    p.add_argument("--fast-worker-state-dir", default=None, help="Optional fast-worker state directory")
    p.add_argument(
        "--no-fast-worker-guard",
        action="store_true",
        help="Disable read-only guard blocking GPU spawns during strict fast-worker benchmarks",
    )
    p.add_argument(
        "--block-on-any-gpu-job",
        action="store_true",
        help="Also block GPU model spawns while any non-strict fast-worker GPU job is active",
    )
    p.add_argument("--no-ollama", action="store_true", help="Disable Ollama /api/* endpoints")
    p.add_argument("--no-anthropic", action="store_true", help="Disable Anthropic /v1/messages endpoints")
    p.add_argument("--no-responses", action="store_true", help="Disable OpenAI /v1/responses endpoints")
    p.add_argument("--no-batches", action="store_true", help="Disable OpenAI /v1/batches & Anthropic batch endpoints")
    p.add_argument(
        "--cors-origin",
        action="append",
        default=None,
        help="Explicit CORS allowed origin (repeatable; '*' allows any origin; default allows loopback + local apps)",
    )
    p.add_argument("--no-cors", action="store_true", help="Disable CORS headers completely")


DEFAULT_LAUNCHD_LABEL = "com.full-silicon.gateway"
_SAFE_LAUNCHD_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _validate_launchd_label(label: str) -> str:
    clean = str(label or "").strip()
    if not clean or clean in (".", "..") or ".." in clean or not _SAFE_LAUNCHD_LABEL_RE.match(clean):
        raise ValueError(f"Invalid launchd label: {label!r}")
    return clean


def default_gateway_state_dir() -> Path:
    xdg = (os.environ.get("XDG_STATE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "state")
    return base / "full-silicon"


def default_launchd_plist_path(label: str = DEFAULT_LAUNCHD_LABEL) -> Path:
    safe_label = _validate_launchd_label(label)
    return Path.home() / "Library" / "LaunchAgents" / f"{safe_label}.plist"


def render_gateway_launchd_plist(
    *,
    program_args: Sequence[str],
    state_dir: Path,
    label: str = DEFAULT_LAUNCHD_LABEL,
    working_dir: Path | None = None,
) -> bytes:
    """Render a valid macOS LaunchAgent XML plist for `full-silicon serve`."""
    log_path = str(state_dir / "gateway.log")
    env_vars: dict[str, str] = {
        "TMPDIR": "/private/tmp",
        "NO_PROXY": "127.0.0.1,localhost",
        "PYTHONUNBUFFERED": "1",
    }
    cur_path = os.environ.get("PATH")
    if cur_path:
        env_vars["PATH"] = cur_path
    plist_obj: dict[str, Any] = {
        "Label": str(label),
        "ProgramArguments": [str(a) for a in program_args],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": log_path,
        "StandardErrorPath": log_path,
        "EnvironmentVariables": env_vars,
    }
    if working_dir is not None:
        plist_obj["WorkingDirectory"] = str(working_dir)
    return plistlib.dumps(plist_obj, fmt=plistlib.FMT_XML, sort_keys=True)


def _cmd_install_service(args: argparse.Namespace) -> int:
    label = _validate_launchd_label(str(args.label or DEFAULT_LAUNCHD_LABEL))
    state_dir = (
        Path(args.state_dir).expanduser().resolve()
        if getattr(args, "state_dir", None)
        else default_gateway_state_dir()
    )
    plist_target = (
        Path(args.output).expanduser().resolve()
        if getattr(args, "output", None)
        else default_launchd_plist_path(label)
    )

    if getattr(args, "uninstall", False):
        if sys.platform == "darwin":
            uid = os.getuid()
            subprocess.run(
                ["launchctl", "bootout", f"gui/{uid}/{label}"],
                capture_output=True,
                text=True,
                check=False,
            )
        if plist_target.exists():
            plist_target.unlink()
            print(f"Removed LaunchAgent plist: {plist_target}")
        else:
            print(f"No plist found at {plist_target}")
        return 0

    # Keep symlinked `.venv/bin/python` intact — NEVER call realpath(), which strips pyvenv.cfg!
    python_exe = os.path.abspath(sys.executable)
    prog_args: list[str] = [python_exe, "-m", "fast_shared.gateway", "serve", "--host", str(args.host)]
    if getattr(args, "ollama_port", False):
        prog_args.append("--ollama-port")
    else:
        prog_args.extend(["--port", str(args.port)])
    if getattr(args, "models", None):
        prog_args.extend(["--models", str(args.models)])
    if getattr(args, "config", None):
        prog_args.extend(["--config", str(Path(args.config).expanduser().resolve())])
    if getattr(args, "preload", None):
        prog_args.extend(["--preload", str(args.preload)])
    prog_args.extend(["--idle-unload-sec", str(args.idle_unload_sec)])
    if getattr(args, "max_loaded_gb", None) is not None:
        prog_args.extend(["--max-loaded-gb", str(args.max_loaded_gb)])
    if getattr(args, "max_loaded_models", None) is not None:
        prog_args.extend(["--max-loaded-models", str(args.max_loaded_models)])
    if getattr(args, "allow_downloads", False):
        prog_args.append("--allow-downloads")
    if getattr(args, "prefix_disk_dir", None):
        prog_args.extend(["--prefix-disk-dir", str(Path(args.prefix_disk_dir).expanduser().resolve())])
        prog_args.extend(["--prefix-disk-budget-mb", str(args.prefix_disk_budget_mb)])
    if getattr(args, "batch_storage_dir", None):
        prog_args.extend(["--batch-storage-dir", str(Path(args.batch_storage_dir).expanduser().resolve())])
    if getattr(args, "batch_job_views", False):
        prog_args.append("--batch-job-views")
    for opt in ("batch_concurrency", "batch_chunks_per_job", "batch_chunk_size"):
        if getattr(args, opt, None) is not None:
            prog_args.extend(["--" + opt.replace("_", "-"), str(getattr(args, opt))])
    prog_args.extend(["--batch-executor", str(args.batch_executor)])
    if getattr(args, "batch_resident", False):
        prog_args.append("--batch-resident")
    if getattr(args, "batch_cache_token_file", None):
        prog_args.extend(["--batch-cache-token-file", str(Path(args.batch_cache_token_file).expanduser().absolute())])
    if getattr(args, "batch_approved_node", None):
        prog_args.extend(["--batch-approved-node", args.batch_approved_node])
    if getattr(args, "batch_trust_coordinator", False):
        prog_args.append("--batch-trust-coordinator")
    if getattr(args, "fast_worker_url", None):
        prog_args.extend(["--fast-worker-url", str(args.fast_worker_url)])
    if getattr(args, "fast_worker_token_file", None):
        prog_args.extend(["--fast-worker-token-file", str(Path(args.fast_worker_token_file).expanduser().resolve())])
    if getattr(args, "fast_worker_state_dir", None):
        prog_args.extend(["--fast-worker-state-dir", str(Path(args.fast_worker_state_dir).expanduser().resolve())])
    if getattr(args, "no_fast_worker_guard", False):
        prog_args.append("--no-fast-worker-guard")
    if getattr(args, "block_on_any_gpu_job", False):
        prog_args.append("--block-on-any-gpu-job")
    if getattr(args, "no_ollama", False):
        prog_args.append("--no-ollama")
    if getattr(args, "no_anthropic", False):
        prog_args.append("--no-anthropic")
    if getattr(args, "no_responses", False):
        prog_args.append("--no-responses")
    if getattr(args, "no_batches", False):
        prog_args.append("--no-batches")
    if getattr(args, "no_cors", False):
        prog_args.append("--no-cors")
    else:
        for orig in getattr(args, "cors_origin", None) or ():
            prog_args.extend(["--cors-origin", str(orig)])

    plist_bytes = render_gateway_launchd_plist(
        program_args=prog_args,
        state_dir=state_dir,
        label=label,
        working_dir=Path.cwd(),
    )

    should_write = bool(args.output or args.install or args.load)
    if not should_write:
        sys.stdout.write(plist_bytes.decode("utf-8"))
        return 0

    state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    plist_target.parent.mkdir(parents=True, exist_ok=True)
    tmp = plist_target.with_suffix(plist_target.suffix + ".tmp")
    tmp.write_bytes(plist_bytes)
    os.chmod(tmp, 0o644)
    os.replace(tmp, plist_target)
    print(f"Wrote LaunchAgent plist: {plist_target}")

    if getattr(args, "load", False):
        if sys.platform != "darwin":
            print("Error: --load is only supported on macOS launchd", file=sys.stderr)
            return 1
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{label}"], capture_output=True, text=True, check=False)
        res = subprocess.run(
            ["launchctl", "bootstrap", f"gui/{uid}", str(plist_target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"Error: launchctl bootstrap failed ({res.returncode}): {res.stderr.strip()}", file=sys.stderr)
            return 1
        print(f"Loaded LaunchAgent: gui/{uid}/{label}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="full-silicon",
        description="Full Silicon unified multi-model server (OpenAI, Responses, Anthropic, Batches, Ollama)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Start the unified multi-model HTTP server")
    _add_serve_args(p_srv)
    p_srv.set_defaults(func=_cmd_serve)

    p_models = sub.add_parser("models", aliases=["list"], help="List discovered local models and readiness")
    p_models.add_argument("--config", default=None, help="Optional JSON file defining extra ModelSpec entries")
    p_models.add_argument("--json", action="store_true", help="Output JSON")
    p_models.set_defaults(func=_cmd_models)

    p_ps = sub.add_parser("ps", help="Show currently loaded models on a running gateway")
    p_ps.add_argument("--url", default=None)
    p_ps.add_argument("--host", default="127.0.0.1")
    p_ps.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    p_ps.add_argument("--ollama-port", action="store_true")
    p_ps.add_argument("--json", action="store_true")
    p_ps.set_defaults(func=_cmd_ps)

    p_evict = sub.add_parser("evict", help="Evict loaded model subprocess(es) to reclaim UMA immediately")
    p_evict.add_argument("--model", default=None, help="Optional model ID/alias (default: evict all)")
    p_evict.add_argument("--url", default=None)
    p_evict.add_argument("--host", default="127.0.0.1")
    p_evict.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    p_evict.add_argument("--ollama-port", action="store_true")
    p_evict.set_defaults(func=_cmd_evict)

    p_inst = sub.add_parser("install-service", help="Generate or install a macOS launchd LaunchAgent for full-silicon serve")
    _add_serve_args(p_inst)
    p_inst.add_argument("--label", default=DEFAULT_LAUNCHD_LABEL, help=f"launchd label (default: {DEFAULT_LAUNCHD_LABEL})")
    p_inst.add_argument("--state-dir", default=None, help="Directory for gateway.log (default: $HOME/.local/state/full-silicon)")
    p_inst.add_argument("--output", default=None, help="Write plist to explicit path (instead of stdout)")
    p_inst.add_argument("--install", action="store_true", help="Write plist into $HOME/Library/LaunchAgents")
    p_inst.add_argument("--load", action="store_true", help="Write plist and load via launchctl bootstrap")
    p_inst.add_argument("--uninstall", action="store_true", help="Unload and delete installed LaunchAgent plist")
    p_inst.set_defaults(func=_cmd_install_service)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def main_serve(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="full-silicon-serve",
        description="Start the Full Silicon unified multi-model HTTP server",
    )
    _add_serve_args(parser)
    args = parser.parse_args(argv)
    return int(_cmd_serve(args))


__all__ = [
    "BUILTIN_MODEL_CATALOG",
    "DEFAULT_GATEWAY_PORT",
    "DEFAULT_IDLE_UNLOAD_SEC",
    "DEFAULT_LAUNCHD_LABEL",
    "DEFAULT_QWEN4_APPROX_RAM_GB",
    "ModelKind",
    "ModelProbeStatus",
    "ModelSpec",
    "OLLAMA_DEFAULT_PORT",
    "UmaBudgetCoordinator",
    "UnifiedModelGateway",
    "build_parser",
    "default_gateway_state_dir",
    "default_launchd_plist_path",
    "discover_catalog",
    "estimate_qwen4_approx_ram_gb",
    "load_custom_model_specs",
    "main",
    "main_serve",
    "probe_model_spec",
    "render_gateway_launchd_plist",
]


if __name__ == "__main__":
    raise SystemExit(main())
