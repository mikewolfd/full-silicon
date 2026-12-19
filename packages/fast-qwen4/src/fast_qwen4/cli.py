"""CLI entrypoints for fast-qwen4 (`generate|chat|extract-parquet|extract-jsonl|serve|bench|pack-mixed`)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

from .chat import Qwen4ChatEncoder, resolve_thinking_controls
from .paths import resolve_paths

_VALID_ROLES = frozenset((*Qwen4ChatEncoder.SUPPORTED_ROLES, "developer"))


def _min_int(low: int):
    def _parse(raw: str) -> int:
        val = int(raw)
        if val < low:
            raise argparse.ArgumentTypeError(f"must be >= {low}, got {val}")
        return val

    return _parse


def _parse_prefix_disk_budget_mb(raw: str) -> int | str:
    norm = str(raw).strip().lower()
    if norm == "auto":
        return "auto"
    try:
        val = int(norm)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"must be 'auto' or an integer >= 0, got {raw!r}"
        ) from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be 'auto' or >= 0, got {val}")
    return val


def _resolve_cli_prefix_disk_budget_mb(args: argparse.Namespace) -> int:
    from .paths import resolve_prefix_disk_budget_mb

    raw = getattr(args, "prefix_disk_budget_mb", "auto")
    try:
        return resolve_prefix_disk_budget_mb(raw)
    except ValueError as exc:
        raise ValueError(f"--prefix-disk-budget-mb: {exc}") from exc


def _parse_nonneg_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {raw!r}")
    return val


def _add_prefix_disk_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prefix-disk-dir",
        default=None,
        help="Opt-in F_NOCACHE L2 SSD directory for persistent PrefixTree QSA+GDN+PLE cache (default: off)",
    )
    parser.add_argument(
        "--prefix-disk-budget-mb",
        type=_parse_prefix_disk_budget_mb,
        default="auto",
        help=(
            "Maximum SSD prefix cache size in MiB. The default 'auto' uses 4096 on hosts with "
            "up to 24 GiB of memory and 8192 on larger hosts. Set 0 to disable writes."
        ),
    )
    parser.add_argument(
        "--prefix-disk-min-tokens",
        type=_min_int(1024),
        default=2048,
        help="Minimum prefix tokens required before L2 SSD spill (>=1024, default: 2048)",
    )
    parser.add_argument(
        "--prefix-disk-admission-min-hits",
        type=_min_int(2),
        default=2,
        help="Minimum sightings before unpinned L2 SSD write-wear admission (>=2, default: 2)",
    )
    parser.add_argument(
        "--prefix-disk-pin-sessions",
        action="store_true",
        help="Pin session prefixes for 1st-turn L2 SSD persistence",
    )
    parser.add_argument(
        "--prefix-disk-snapshot-codec",
        default="auto",
        choices=("auto", "statetier_vint8", "none"),
        help="Resting .pfxs GDN snapshot compression codec (auto->none lossless, opt-in statetier_vint8, none)",
    )
    parser.add_argument(
        "--prompt-cache-tail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save 1 evict-first chunk-aligned near-tail prefix checkpoint (default: on; --no-prompt-cache-tail to disable)",
    )


def _format_prefix_disk_status(args: argparse.Namespace) -> str:
    if not getattr(args, "prefix_disk_dir", None):
        return "off"
    snap_codec = str(getattr(args, "prefix_disk_snapshot_codec", "auto"))
    codec_part = "" if snap_codec == "auto" else f",snapshot_codec={snap_codec}"
    return (
        f"on(budget_mb={_resolve_cli_prefix_disk_budget_mb(args)},"
        f"min_tokens={int(getattr(args, 'prefix_disk_min_tokens', 2048))},"
        f"admission_min_hits={int(getattr(args, 'prefix_disk_admission_min_hits', 2))},"
        f"pin_sessions={bool(getattr(args, 'prefix_disk_pin_sessions', False))}"
        f"{codec_part})"
    )


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help="Local checkpoint directory, preset (oQ4e, oQ3e, oQ6e, oQ8e), or Hugging Face repo",
    )
    parser.add_argument(
        "--ple-path",
        default=None,
        help="Optional row-packed PLE file, upstream shard, or shard directory",
    )
    parser.add_argument(
        "--ple-hot-seed",
        default=None,
        help="Optional QW4HOT03 pre-seeded hot PLE sidecar file or directory (auto-discovers ple_hot_seed_l{layer}.qw4hot in model dir by default)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading a missing checkpoint snapshot from Hugging Face",
    )
    parser.add_argument(
        "--ple-mmap",
        choices=("auto", "on", "off"),
        default="auto",
        help="Memory-map policy for PLE tables (default: auto)",
    )
    parser.add_argument(
        "--ple-nocache",
        choices=("auto", "on", "off"),
        default="auto",
        help="Darwin F_NOCACHE policy for PLE reads: auto (on <=36GB UMA, off >=48GB), on, or off",
    )
    parser.add_argument(
        "--vocab-profile",
        choices=("full", "ascii_128k", "latin_141k"),
        default="full",
        help="Output vocabulary profile: full (default multilingual 248,077 rows), ascii_128k (opt-in 128,190 rows ~213.3 MB Q6_g64 + 0 MB lazy ColdLMHead), or latin_141k (opt-in 140,586 rows ~233.9 MB Q6_g64 + 0 MB lazy ColdLMHead)",
    )
    parser.add_argument(
        "--mtp",
        choices=("auto", "on", "off"),
        default="auto",
        help="Lightning MTP policy at B=1 (default: auto; never engages at B>=2)",
    )
    parser.add_argument(
        "--gdn-state-mode",
        choices=("auto", "fp32", "int8_blk32", "int8_ef4"),
        default="auto",
        help="Live GDN recurrent state precision (default: auto -> fp32)",
    )
    parser.add_argument(
        "--gdn-chunkwise-wy",
        choices=("auto", "on", "off"),
        default="auto",
        help="Chunkwise WY Metal matrix-engine GDN prefill (default: auto; 'on' enables T>=128 unmasked prefill)",
    )
    parser.add_argument(
        "--cold-expert-offload",
        default="auto",
        help=(
            "Unified-memory MoE offload ratio: auto, off, or float in [0.0, 1.0] "
            "(<= 0.75 on non-oMX checkpoints; 0.76..1.0 pure/low-slab streaming on oMX-XORT)"
        ),
    )
    parser.add_argument(
        "--cold-expert-cache-slots",
        type=_min_int(0),
        default=None,
        help="Optional per-layer resident cold-expert cache slot cap for oMX-XORT offload (>= 0; 0 = pure streaming)",
    )
    parser.add_argument(
        "--cold-expert-eviction-policy",
        choices=("decaying_lfu", "lru"),
        default=None,
        help="Cold-expert slab eviction policy (default: decaying_lfu; choices: decaying_lfu, lru)",
    )
    parser.add_argument(
        "--kv-mode",
        choices=("auto", "bf16", "q8", "q4_quarot"),
        default="auto",
        help="QSA KV cache precision: auto (default: bf16 <=8K, q4_quarot on long-context/heavy-batch), bf16, q8 (2x smaller), or q4_quarot (4x smaller)",
    )
    parser.add_argument(
        "--indexer-mode",
        choices=("auto", "bf16", "rb2_112_32b", "composed_jensen_32b"),
        default="auto",
        help="QSA Lightning Indexer cache mode: auto (default: rb2_112_32b at B=1 L>=8192, bf16 <8192/B>=2), bf16, rb2_112_32b, or composed_jensen_32b",
    )
    parser.add_argument(
        "--fp32-router",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use FP32 expert routing and combination instead of the reference BF16 profile",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="Bitwise-reproducible replay mode (fixed MTP verify window, fixed prefill chunk size, FP32 router, single-backend MoE dispatch; fs-mkl6)",
    )
    parser.add_argument(
        "--l5-dir",
        default=None,
        help="Optional L5 fused-g64 quantized MoE/dense directory for zero-spike direct loading (fs-4egx)",
    )
    parser.add_argument(
        "--l5-backend",
        choices=("auto", "nax", "simdgroup"),
        default="auto",
        help="L5 Metal kernel backend (default: auto)",
    )
    parser.add_argument(
        "--e8-dir",
        default=None,
        help="Optional E8-2b/3b quantized MoE directory for zero-spike direct loading (fs-4egx)",
    )
    parser.add_argument(
        "--e8-backend",
        choices=("auto", "nax", "simdgroup"),
        default="auto",
        help="E8 Metal kernel backend (default: auto)",
    )
    parser.add_argument(
        "--xort-dir",
        default=None,
        help="Optional 2.25 bpw XOR-Trellis quantized directory (fs-9srx)",
    )
    parser.add_argument(
        "--proud-basis",
        default=None,
        help="Optional proud_basis.npz anti-forgetting subspace adapter with reversible batch merge (fs-bdfx)",
    )
    _add_prefix_disk_args(parser)


def _add_generation_args(
    parser: argparse.ArgumentParser,
    *,
    default_answer_tokens: int,
) -> None:
    parser.add_argument(
        "--json-schema",
        default=None,
        help="Path to a UTF-8 JSON Schema file for constrained JSON generation",
    )
    parser.add_argument(
        "--unordered-object-keys",
        action="store_true",
        default=False,
        help="Opt-in unordered JSON object key order when constrained by --json-schema (default: schema order)",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("off", "low", "high", "xhigh"),
        default=None,
        help="Qwen4 reasoning effort (omitted -> no-think unless --thinking-budget-tokens > 0)",
    )
    parser.add_argument(
        "--thinking-budget-tokens",
        type=int,
        default=None,
        help="Maximum Pass-1 thinking tokens before forcing </think>",
    )
    parser.add_argument(
        "--answer-max-tokens",
        type=int,
        default=None,
        help=f"Maximum answer tokens (default: {default_answer_tokens})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 greedy)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling probability mass (default: 1.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for stochastic sampling",
    )
    parser.add_argument(
        "--self-consistency-samples",
        type=int,
        default=1,
        help="Test-time self-consistency majority-vote sample count (>1 enables voting, fs-3mre)",
    )
    parser.add_argument(
        "--self-consistency-adaptive",
        action="store_true",
        help="Enable adaptive 2->k escalation in self-consistency voting",
    )


_PLE_CANONICAL_RAM_GB = (8, 16, 24, 36, 48, 64, 96, 128, 192, 256, 512)
_PLE_DEFAULT_TABLE_BYTES = 12_800_000_000
_PLE_RESIDENT_RESERVE_BYTES = 1_000_000_000
_PLE_MAX_UMA_FRACTION = 0.78


def _resolve_env_wired_limit_bytes() -> int | None:
    """Parse positive `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` from env (pure stdlib, zero MLX)."""
    try:
        from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

        return safe_wired_limit_bytes_from_env()
    except Exception:
        raw = os.environ.get("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES")
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text:
            return None
        try:
            val = int(text, 10)
        except ValueError:
            return None
        return val if val > 0 else None


def _cli_two_cap_bytes(
    host_ram_gib: float | None = None,
    max_uma_fraction: float = _PLE_MAX_UMA_FRACTION,
    *,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
) -> int:
    """Pure-Python Two-Cap ceiling `min(wiredPolicyBytes, decimalBucketCap)` (zero MLX import)."""
    explicit_host = host_ram_gib is not None
    if not explicit_host:
        from fast_shared.hw_check import host_phys_memory_gib

        ram = float(host_phys_memory_gib(default=48.0))
    else:
        if isinstance(host_ram_gib, bool):
            raise ValueError(f"host_ram_gib must be a number, not bool; got {host_ram_gib!r}")
        ram = float(host_ram_gib)
    if not math.isfinite(ram) or ram <= 0.0:
        raise ValueError(f"host_ram_gib must be finite and positive, got {host_ram_gib!r}")
    if isinstance(max_uma_fraction, bool):
        raise ValueError(
            f"max_uma_fraction must be a number, not bool; got {max_uma_fraction!r}"
        )
    frac = float(max_uma_fraction)
    if not math.isfinite(frac) or not (0.0 < frac <= 1.0):
        raise ValueError(f"max_uma_fraction must be in (0, 1]; got {max_uma_fraction!r}")
    bps = int(round(frac * 10_000.0))
    snapped: int | None = None
    for bucket in _PLE_CANONICAL_RAM_GB:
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
        env_wl = _resolve_env_wired_limit_bytes()
        if env_wl is not None and env_wl > 0:
            wired_cap = min(wired_cap, env_wl)
    if wired_limit_bytes is not None:
        if isinstance(wired_limit_bytes, bool):
            raise ValueError(
                f"wired_limit_bytes must be an integer, not bool; got {wired_limit_bytes!r}"
            )
        wl = int(wired_limit_bytes)
        if wl < 0:
            raise ValueError(
                f"wired_limit_bytes must be non-negative; got {wired_limit_bytes!r}"
            )
        if wl > 0:
            wired_cap = min(wired_cap, wl)
    return min(wired_cap, decimal_cap)


def _safetensors_ple_tensor_bytes(path: Path) -> tuple[int, bool]:
    """Sum `hi - lo` strictly for `.ngram_embedding.` tensors from a safetensors header (zero MLX)."""
    try:
        file_size = int(path.stat().st_size)
        if file_size <= 8:
            return 0, False
        with open(path, "rb") as fp:
            raw_len = fp.read(8)
            if len(raw_len) != 8:
                return 0, False
            (hdr_len,) = struct.unpack("<Q", raw_len)
            if not (0 < hdr_len <= min(file_size - 8, 100_000_000)):
                return 0, False
            raw_hdr = fp.read(hdr_len)
            if len(raw_hdr) != hdr_len:
                return 0, False
        header = json.loads(raw_hdr.decode("utf-8"))
        if not isinstance(header, dict):
            return 0, False
    except (OSError, ValueError, TypeError, struct.error, UnicodeDecodeError):
        return 0, False

    total = 0
    found = False
    for key, info in header.items():
        if key == "__metadata__" or ".ngram_embedding." not in str(key):
            continue
        if not isinstance(info, dict):
            continue
        offsets = info.get("data_offsets")
        if (
            isinstance(offsets, (list, tuple))
            and len(offsets) == 2
            and isinstance(offsets[0], int)
            and not isinstance(offsets[0], bool)
            and isinstance(offsets[1], int)
            and not isinstance(offsets[1], bool)
        ):
            lo, hi = offsets[0], offsets[1]
            if 0 <= lo <= hi:
                total += hi - lo
                found = True
    return total, found


def _measure_ple_override_bytes(eff_ple: str) -> int | None:
    try:
        path = Path(eff_ple).expanduser()
        if path.is_file():
            if path.suffix == ".safetensors":
                total, found = _safetensors_ple_tensor_bytes(path)
                return total if found else None
            return int(path.stat().st_size)
        if path.is_dir():
            shards: list[Path] | None = None
            index_path = path / "model.safetensors.index.json"
            if index_path.is_file():
                try:
                    loaded = json.loads(index_path.read_text(encoding="utf-8"))
                    weight_map = loaded.get("weight_map") if isinstance(loaded, dict) else None
                    if isinstance(weight_map, dict):
                        matched_names = sorted(
                            {
                                str(fname)
                                for k, fname in weight_map.items()
                                if ".ngram_embedding." in str(k)
                            }
                        )
                        cand_shards: list[Path] = []
                        valid_index = True
                        for fname in matched_names:
                            rel = Path(fname)
                            if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
                                valid_index = False
                                break
                            p = path / rel
                            if p.is_file():
                                cand_shards.append(p)
                            else:
                                valid_index = False
                                break
                        if valid_index and cand_shards:
                            shards = cand_shards
                except (OSError, ValueError, TypeError):
                    shards = None
            if shards is None:
                shards = sorted(p for p in path.glob("*.safetensors") if p.is_file())
            if not shards:
                return None
            total = 0
            found_any = False
            for shard in shards:
                s_bytes, s_found = _safetensors_ple_tensor_bytes(shard)
                if s_found:
                    total += s_bytes
                    found_any = True
            return total if found_any else None
    except OSError:
        return None
    return None


def _validate_ple_mmap_off_budget(
    eff_ple: str | None,
    *,
    host_ram_gib: float | None = None,
    ple_bytes: int | None = None,
    weights_bytes: int = 0,
    mtp_bytes: int = 0,
    reserve_bytes: int = _PLE_RESIDENT_RESERVE_BYTES,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
    force: bool = False,
) -> None:
    """Fail closed when `--ple-mmap off` obviously cannot fit the host Two-Cap UMA budget."""
    if force or os.environ.get("FAST_QWEN4_FORCE_PLE_RESIDENT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return
    explicit_host = host_ram_gib is not None
    if not explicit_host:
        from fast_shared.hw_check import host_phys_memory_gib

        ram = float(host_phys_memory_gib(default=48.0))
    else:
        if isinstance(host_ram_gib, bool):
            raise ValueError(f"host_ram_gib must be a number, not bool; got {host_ram_gib!r}")
        ram = float(host_ram_gib)
    eff_respect_env = (not explicit_host) if respect_env is None else bool(respect_env)
    cap = _cli_two_cap_bytes(
        ram,
        wired_limit_bytes=wired_limit_bytes,
        respect_env=eff_respect_env,
    )
    measured = (
        int(ple_bytes)
        if ple_bytes is not None
        else (_measure_ple_override_bytes(eff_ple) if eff_ple is not None else None)
    )
    eff_ple_bytes = _PLE_DEFAULT_TABLE_BYTES if measured is None else measured
    total = int(weights_bytes) + int(mtp_bytes) + int(eff_ple_bytes)
    usable = cap - int(reserve_bytes)
    if total > usable:
        raise ValueError(
            f"--ple-mmap off cannot fit resident PLE under Two-Cap UMA budget "
            f"(required={total / 1e9:.2f} GB > usable={usable / 1e9:.2f} GB "
            f"[cap={cap / 1e9:.2f} GB - reserve={reserve_bytes / 1e9:.2f} GB] "
            f"on {ram:.1f} GiB host; use --ple-mmap on/auto or set FAST_QWEN4_FORCE_PLE_RESIDENT=1)"
        )


def _validate_common_args(args: argparse.Namespace) -> None:
    eff_ple = (
        args.ple_path
        if args.ple_path is not None
        else os.environ.get("FAST_QWEN4_PLE_PATH")
    )
    if eff_ple == "":
        eff_ple = None
    if args.ple_mmap == "off":
        _validate_ple_mmap_off_budget(
            eff_ple,
            host_ram_gib=getattr(args, "host_ram_gib", None),
            ple_bytes=getattr(args, "ple_bytes", None),
            weights_bytes=int(getattr(args, "weights_bytes", 0) or 0),
            mtp_bytes=int(getattr(args, "mtp_bytes", 0) or 0),
            force=bool(getattr(args, "force_ple_resident", False)),
        )
    offload = str(getattr(args, "cold_expert_offload", "auto")).strip().lower()
    if offload not in ("auto", "off", "none", "false"):
        try:
            ratio = float(offload)
        except ValueError as exc:
            raise ValueError(
                f"--cold-expert-offload must be auto, off, or a float in [0.0, 1.0], got {args.cold_expert_offload!r}"
            ) from exc
        if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            raise ValueError(
                f"--cold-expert-offload must be in [0.0, 1.0], got {args.cold_expert_offload!r}"
            )
    cache_slots = getattr(args, "cold_expert_cache_slots", None)
    if cache_slots is not None:
        if isinstance(cache_slots, bool) or not isinstance(cache_slots, int) or cache_slots < 0:
            raise ValueError(
                f"--cold-expert-cache-slots must be an integer >= 0, got {cache_slots!r}"
            )
    ev_policy = getattr(args, "cold_expert_eviction_policy", None)
    if ev_policy is not None and ev_policy not in ("decaying_lfu", "lru"):
        raise ValueError(
            f"--cold-expert-eviction-policy must be 'decaying_lfu' or 'lru', got {ev_policy!r}"
        )
    if hasattr(args, "batch_size") and args.batch_size < 1:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if hasattr(args, "shard_rows") and args.shard_rows < 1:
        raise ValueError(f"--shard-rows must be positive, got {args.shard_rows}")
    if hasattr(args, "coalesce_ms"):
        if not math.isfinite(args.coalesce_ms) or args.coalesce_ms < 0.0:
            raise ValueError(
                f"--coalesce-ms must be finite and non-negative, got {args.coalesce_ms}"
            )
    if hasattr(args, "port") and not (0 <= args.port <= 65535):
        raise ValueError(f"--port must be in 0..65535, got {args.port}")
    if getattr(args, "prefix_disk_dir", None):
        budget_mb = _resolve_cli_prefix_disk_budget_mb(args)
        min_tok = int(getattr(args, "prefix_disk_min_tokens", 2048))
        min_hits = int(getattr(args, "prefix_disk_admission_min_hits", 2))
        if budget_mb < 0:
            raise ValueError(f"--prefix-disk-budget-mb must be >= 0, got {budget_mb}")
        if min_tok < 1024:
            raise ValueError(f"--prefix-disk-min-tokens must be >= 1024, got {min_tok}")
        if min_hits < 2:
            raise ValueError(f"--prefix-disk-admission-min-hits must be >= 2, got {min_hits}")
        snap_codec = str(getattr(args, "prefix_disk_snapshot_codec", "auto")).strip().lower()
        if snap_codec not in ("auto", "statetier_vint8", "none"):
            raise ValueError(
                f"--prefix-disk-snapshot-codec must be 'auto', 'statetier_vint8', or 'none', got {snap_codec!r}"
            )


def _load_schema_file(path_str: str | None) -> dict[str, Any] | None:
    if path_str is None:
        return None
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"JSON schema file not found: {path}")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read JSON schema file {path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"JSON schema file {path} must contain a JSON object")
    return loaded


def _load_messages_file(path_str: str) -> list[dict[str, Any]]:
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"Messages file not found: {path}")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read messages file {path}: {exc}") from exc
    if not isinstance(loaded, list) or not loaded:
        raise ValueError(f"Messages file {path} must contain a non-empty JSON array")
    messages: list[dict[str, Any]] = []
    for idx, msg in enumerate(loaded):
        if not isinstance(msg, dict):
            raise ValueError(f"Message at index {idx} must be a JSON object")
        role = msg.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise ValueError(f"Unsupported role at message index {idx}: {role!r}")
        messages.append(msg)
    return messages


def _validate_generation_args(
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, bool, str, int | None, int]:
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError(f"--temperature must be finite and >= 0, got {args.temperature}")
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}")
    eff_enable, eff_effort, eff_think_budget, eff_answer_max = resolve_thinking_controls(
        enable_thinking=None,
        reasoning_effort=args.reasoning_effort,
        thinking_budget_tokens=args.thinking_budget_tokens,
        answer_max_tokens=args.answer_max_tokens,
        max_tokens=args.default_answer_tokens,
        require_positive_answer=True,
    )
    schema = _load_schema_file(args.json_schema)
    return schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max


def _speculative_flag(mtp: str) -> bool | None:
    if mtp == "auto":
        return None
    return mtp == "on"


def _effective_gdn_mode(mode: str) -> str:
    return "fp32" if mode == "auto" else mode


def _engine_kwargs(
    args: argparse.Namespace, *, profile: str, load_vision: bool = False
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model_dir": str(args.model) if args.model is not None else None,
        "local_files_only": not bool(args.download),
        "vocab_out": args.vocab_profile,
        "ple_path": str(args.ple_path) if args.ple_path is not None else None,
        "ple_mmap": args.ple_mmap,
        "profile": profile,
        "load_mtp": "auto" if args.mtp == "auto" else (args.mtp == "on"),
        "gdn_state_mode": _effective_gdn_mode(args.gdn_state_mode),
    }
    if load_vision:
        kwargs["load_vision"] = True
    ple_nocache = getattr(args, "ple_nocache", "auto")
    if ple_nocache != "auto":
        kwargs["ple_nocache"] = ple_nocache
    gdn_chunkwise_wy = getattr(args, "gdn_chunkwise_wy", "auto")
    if gdn_chunkwise_wy != "auto":
        kwargs["gdn_chunkwise_wy"] = gdn_chunkwise_wy
    offload = getattr(args, "cold_expert_offload", "auto")
    if offload != "auto":
        kwargs["cold_expert_offload_ratio"] = offload
    cache_slots = getattr(args, "cold_expert_cache_slots", None)
    if cache_slots is not None:
        kwargs["cold_expert_cache_slots"] = int(cache_slots)
    ev_policy = getattr(args, "cold_expert_eviction_policy", None)
    if ev_policy is not None:
        kwargs["cold_expert_eviction_policy"] = str(ev_policy)
    kv_mode = getattr(args, "kv_mode", "auto")
    if kv_mode != "auto":
        kwargs["kv_mode"] = kv_mode
    indexer_mode = getattr(args, "indexer_mode", "auto")
    if indexer_mode != "auto":
        kwargs["indexer_mode"] = indexer_mode
    if getattr(args, "fp32_router", None) is not None:
        kwargs["fp32_router"] = args.fp32_router
    if getattr(args, "proud_basis", None):
        kwargs["proud_basis"] = str(args.proud_basis)
    if getattr(args, "l5_dir", None):
        kwargs["l5_dir"] = str(args.l5_dir)
        kwargs["l5_backend"] = str(getattr(args, "l5_backend", "auto"))
    if getattr(args, "e8_dir", None):
        kwargs["e8_dir"] = str(args.e8_dir)
        kwargs["e8_backend"] = str(getattr(args, "e8_backend", "auto"))
    if getattr(args, "ple_hot_seed", None):
        kwargs["ple_hot_seed_path"] = str(args.ple_hot_seed)
    if getattr(args, "xort_dir", None):
        kwargs["xort_dir"] = str(args.xort_dir)
    if getattr(args, "prefix_disk_dir", None):
        kwargs["prefix_disk_dir"] = str(args.prefix_disk_dir)
        kwargs["prefix_disk_budget_mb"] = _resolve_cli_prefix_disk_budget_mb(args)
        kwargs["prefix_disk_min_tokens"] = int(getattr(args, "prefix_disk_min_tokens", 2048))
        kwargs["prefix_disk_admission_min_hits"] = int(
            getattr(args, "prefix_disk_admission_min_hits", 2)
        )
        kwargs["prefix_disk_pin_sessions"] = bool(
            getattr(args, "prefix_disk_pin_sessions", False)
        )
        kwargs["prefix_disk_snapshot_codec"] = str(
            getattr(args, "prefix_disk_snapshot_codec", "auto")
        )
    if getattr(args, "prompt_cache_tail", True) is False:
        kwargs["prompt_cache_tail"] = False
    if bool(getattr(args, "deterministic", False)):
        kwargs["deterministic"] = True
    return kwargs


def _make_engine(args: argparse.Namespace, *, profile: str, load_vision: bool = False):
    from .engine import FastQwen4Engine

    return FastQwen4Engine(
        **_engine_kwargs(args, profile=profile, load_vision=load_vision)
    )


def _thinking_extra_kwargs(
    args: argparse.Namespace,
    *,
    eff_enable: bool,
    eff_effort: str,
    eff_think_budget: int | None,
    eff_answer_max: int,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if eff_enable:
        extra["enable_thinking"] = True
        extra["reasoning_effort"] = eff_effort
        extra["thinking_budget_tokens"] = eff_think_budget
        extra["answer_max_tokens"] = eff_answer_max
    else:
        if args.reasoning_effort is not None:
            extra["reasoning_effort"] = eff_effort
        if args.thinking_budget_tokens is not None:
            extra["thinking_budget_tokens"] = args.thinking_budget_tokens
        if args.answer_max_tokens is not None:
            extra["answer_max_tokens"] = eff_answer_max
    if args.top_p != 1.0:
        extra["top_p"] = args.top_p
    if args.seed is not None:
        extra["seed"] = args.seed
    if bool(getattr(args, "unordered_object_keys", False)):
        extra["unordered_object_keys"] = True
    return extra


def _emit_item(item: Any, *, as_json: bool) -> None:
    if as_json:
        payload: dict[str, Any] = {
            "text": item.text,
            "reasoning": getattr(item, "reasoning", None),
            "parsed": getattr(item, "parsed", None),
            "prompt_tokens": int(getattr(item, "prompt_tokens", 0)),
            "completion_tokens": int(getattr(item, "completion_tokens", 0)),
            "thinking_tokens": int(getattr(item, "thinking_tokens", 0)),
            "answer_tokens": int(getattr(item, "answer_tokens", 0)),
            "protocol_tokens": int(getattr(item, "protocol_tokens", 0)),
            "valid_json": bool(getattr(item, "valid_json", False)),
            "valid_schema": bool(getattr(item, "valid_schema", False)),
            "finish_reason": item.finish_reason,
        }
        tool_calls = getattr(item, "tool_calls", None)
        if tool_calls:
            payload["tool_calls"] = tool_calls
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(item.text)


def _cmd_resolve_paths(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    paths = resolve_paths()
    try:
        ple = paths.resolve_ple_path(args.ple_path)
        model = paths.resolve_model_dir(args.model, local_files_only=not args.download)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {"model_dir": str(model), "ple_path": str(ple) if ple is not None else None}
        )
    )
    return 0


def _cmd_generate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    eng = _make_engine(args, profile="interactive")
    try:
        spec = _speculative_flag(args.mtp)
        sc_k = int(getattr(args, "self_consistency_samples", 1) or 1)
        if sc_k > 1:
            from fast_shared.self_consistency import generate_self_consistent

            extra = _thinking_extra_kwargs(
                args,
                eff_enable=eff_enable,
                eff_effort=eff_effort,
                eff_think_budget=eff_think_budget,
                eff_answer_max=eff_answer_max,
            )
            sc_res = generate_self_consistent(
                eng,
                [args.prompt],
                k=sc_k,
                adaptive=bool(getattr(args, "self_consistency_adaptive", False)),
                temperature=float(args.temperature) if float(args.temperature) > 0.0 else 0.6,
                max_tokens=eff_answer_max,
                json_schema=schema,
                **extra,
            )
            item = sc_res.items[0]
        elif eff_enable:
            uok_kw: dict[str, Any] = (
                {"unordered_object_keys": True}
                if bool(getattr(args, "unordered_object_keys", False))
                else {}
            )
            item = eng.chat(
                [{"role": "user", "content": args.prompt}],
                json_schema=schema,
                max_tokens=eff_answer_max,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                speculative=spec,
                enable_thinking=True,
                reasoning_effort=eff_effort,
                thinking_budget_tokens=eff_think_budget,
                answer_max_tokens=eff_answer_max,
                **uok_kw,
            )
        else:
            uok_kw = (
                {"unordered_object_keys": True}
                if bool(getattr(args, "unordered_object_keys", False))
                else {}
            )
            item = eng.generate(
                args.prompt,
                json_schema=schema,
                max_tokens=eff_answer_max,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                speculative=spec,
                **uok_kw,
            )
        _emit_item(item, as_json=bool(args.json))
    finally:
        eng.close()
    return 0


def _cmd_chat(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
        if (args.prompt is None) == (args.messages is None):
            raise ValueError("Provide exactly one of PROMPT or --messages FILE")
        if args.messages is not None:
            messages = _load_messages_file(args.messages)
        else:
            messages = [{"role": "user", "content": args.prompt}]
        if args.system is not None:
            if not messages or messages[0].get("role") not in ("system", "developer"):
                messages = [{"role": "system", "content": args.system}, *messages]
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    eng = _make_engine(args, profile="interactive")
    try:
        uok_kw: dict[str, Any] = (
            {"unordered_object_keys": True}
            if bool(getattr(args, "unordered_object_keys", False))
            else {}
        )
        item = eng.chat(
            messages,
            json_schema=schema,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            speculative=_speculative_flag(args.mtp),
            enable_thinking=eff_enable,
            reasoning_effort=eff_effort,
            thinking_budget_tokens=eff_think_budget,
            answer_max_tokens=eff_answer_max,
            **uok_kw,
        )
        _emit_item(item, as_json=bool(args.json))
    finally:
        eng.close()
    return 0


def _cmd_extract_parquet(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
        keep_cols = (
            [c.strip() for c in args.keep_cols.split(",") if c.strip()]
            if args.keep_cols
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))

    from .pipeline import extract_parquet

    eng = _make_engine(args, profile="batch")
    try:
        extra = _thinking_extra_kwargs(
            args,
            eff_enable=eff_enable,
            eff_effort=eff_effort,
            eff_think_budget=eff_think_budget,
            eff_answer_max=eff_answer_max,
        )
        summary = extract_parquet(
            eng,
            args.input,
            args.output,
            system_prompt=args.system,
            json_schema=schema,
            text_col=args.text_col,
            keep_cols=keep_cols,
            drop_text_col=bool(args.drop_text_col),
            gpu_batch_size=args.batch_size,
            shard_rows=args.shard_rows,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            speculative=_speculative_flag(args.mtp),
            resume=bool(args.resume),
            **extra,
        )
        print(
            json.dumps(
                {
                    "docs_processed": summary.docs_processed,
                    "valid_json": summary.valid_json,
                    "valid_schema": summary.valid_schema,
                    "prompt_tokens": summary.prompt_tokens,
                    "completion_tokens": summary.completion_tokens,
                    "elapsed_sec": round(summary.elapsed_sec, 3),
                    "docs_per_sec": round(summary.docs_per_sec, 2),
                    "decode_tok_s": round(summary.decode_tok_s, 1),
                    "output_path": str(summary.output_path),
                },
                indent=2,
            )
        )
    finally:
        eng.close()
    return 0


def _cmd_extract_jsonl(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    from .pipeline import extract_jsonl

    eng = _make_engine(args, profile="batch")
    try:
        extra = _thinking_extra_kwargs(
            args,
            eff_enable=eff_enable,
            eff_effort=eff_effort,
            eff_think_budget=eff_think_budget,
            eff_answer_max=eff_answer_max,
        )
        stats = extract_jsonl(
            eng,
            args.input,
            args.output,
            system_prompt=args.system,
            json_schema=schema,
            text_key=args.text_key,
            batch_size=args.batch_size,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            speculative=_speculative_flag(args.mtp),
            **extra,
        )
        print(json.dumps(stats, indent=2))
    finally:
        eng.close()
    return 0


def _build_serve_server(
    args: argparse.Namespace,
    eng: Any,
    *,
    is_subprocess_idle: bool = False,
) -> Any:
    det = bool(
        getattr(args, "deterministic", False)
        or getattr(eng, "deterministic", False)
        or any(
            isinstance(fk, Mapping) and fk.get("deterministic", False)
            for fk in (
                getattr(eng, "factory_kwargs", None),
                getattr(eng, "_factory_kwargs", None),
            )
        )
    )
    eff_coalesce = 0.0 if det else float(getattr(args, "coalesce_ms", 0.0))
    eff_max_batch = 1 if det else int(args.batch_size)
    eff_max_streams = 1 if det else getattr(args, "max_concurrent_streams", None)
    if getattr(args, "rolling_sse", False):
        from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter

        adapter = RollingOpenAIChatAdapter(
            eng,
            model_name=args.model_name or getattr(eng, "model_name", "fast-qwen4"),
            owned_by="qwen",
            extra_key="fast_qwen4",
            coalesce_ms=eff_coalesce,
            max_batch_size=eff_max_batch,
            max_concurrent_streams=eff_max_streams,
            default_whitespace_flexible=None,
        )
        server_kw: dict[str, Any] = {}
        if is_subprocess_idle:
            server_kw["mlx_cache_limit_mb"] = None
            server_kw["use_wired_limit"] = False
        return RollingChatHTTPServer(
            adapter,
            host=args.host,
            port=args.port,
            **server_kw,
        )
    from .server import FastQwen4Server

    return FastQwen4Server(
        eng,
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        max_batch_size=eff_max_batch,
        coalesce_ms=eff_coalesce,
    )


def _cmd_serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    idle_sec = getattr(args, "idle_unload_sec", None)
    use_subproc_idle = idle_sec is not None and float(idle_sec) > 0.0
    det = bool(getattr(args, "deterministic", False))
    if use_subproc_idle:
        from fast_shared.idle_evict import SubprocessIdleEngineManager

        idle_kw: dict[str, Any] = {
            "factory_kwargs": _engine_kwargs(args, profile="interactive"),
            "idle_unload_sec": float(idle_sec),
            "model_name": args.model_name or "fast-qwen4",
        }
        if det:
            idle_kw["max_concurrent_streams"] = 1
        elif getattr(args, "max_concurrent_streams", None) is not None:
            idle_kw["max_concurrent_streams"] = int(args.max_concurrent_streams)
        if getattr(args, "prefix_disk_dir", None):
            idle_kw["prefix_disk_dir"] = str(args.prefix_disk_dir)
            idle_kw["prefix_disk_budget_mb"] = _resolve_cli_prefix_disk_budget_mb(args)
        eng: Any = SubprocessIdleEngineManager(
            "fast_qwen4.engine:FastQwen4Engine",
            **idle_kw,
        )
    else:
        eng = _make_engine(args, profile="interactive")
    srv: Any | None = None
    try:
        srv = _build_serve_server(args, eng, is_subprocess_idle=use_subproc_idle)
        try:
            print(
                f"Serving fast-qwen4 ({srv.adapter.model_name}) on http://{srv.host}:{srv.port} "
                f"(idle_unload_sec={idle_sec}, rolling_sse={bool(getattr(args, 'rolling_sse', False))}, "
                f"prefix_disk={_format_prefix_disk_status(args)})",
                flush=True,
            )
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(srv, "stop"):
                srv.stop()
            else:
                srv.close()
    finally:
        eng.close()
    return 0


def _cmd_bench(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    profile = "batch" if args.batch_size > 1 else "interactive"
    eng = _make_engine(args, profile=profile)
    try:
        prompts = [
            f"Summarize key entities and dates in passage #{i}: Alpha Corp filed notice on 2026-03-14."
            for i in range(args.batch_size)
        ]
        extra = _thinking_extra_kwargs(
            args,
            eff_enable=eff_enable,
            eff_effort=eff_effort,
            eff_think_budget=eff_think_budget,
            eff_answer_max=eff_answer_max,
        )
        t0 = time.perf_counter()
        res = eng.generate_batch(
            prompts,
            system_prompt="Extract structured fields as JSON." if schema is not None else None,
            json_schema=schema,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            batch_size=args.batch_size,
            speculative=_speculative_flag(args.mtp),
            **extra,
        )
        dt = time.perf_counter() - t0
        print(
            json.dumps(
                {
                    "model": getattr(eng, "model_name", "fast-qwen4"),
                    "batch_size": args.batch_size,
                    "elapsed_sec": round(dt, 4),
                    "effective_settings": {
                        "profile": profile,
                        "vocab_profile": args.vocab_profile,
                        "ple_mmap": args.ple_mmap,
                        "requested_mtp": args.mtp,
                        "effective_mtp_loaded": getattr(
                            getattr(eng, "model", None), "mtp", None
                        )
                        is not None,
                        "requested_gdn_state_mode": args.gdn_state_mode,
                        "effective_gdn_state_mode": _effective_gdn_mode(
                            args.gdn_state_mode
                        ),
                        "reasoning_effort": eff_effort,
                        "thinking_budget_tokens": eff_think_budget,
                        "answer_max_tokens": eff_answer_max,
                        "structured": schema is not None,
                    },
                    "valid_json": sum(1 for x in res.items if getattr(x, "valid_json", False)),
                    "valid_schema": sum(1 for x in res.items if getattr(x, "valid_schema", False)),
                    "stats": res.stats,
                },
                indent=2,
            )
        )
    finally:
        eng.close()
    return 0


def _parse_force_full_layers(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned in ("", "none", "off"):
        return []
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"--force-full-layers must be comma-separated layer ints or 'none', got {raw!r}"
            ) from exc
        if val < 0:
            raise ValueError(f"--force-full-layers contains negative index {val}")
        out.append(val)
    return out


def _cmd_pack_mixed(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        if not math.isfinite(args.target_bits) or not (3.0 <= args.target_bits <= 4.0):
            raise ValueError(
                f"--target-bits must be in [3.0, 4.0], got {args.target_bits}"
            )
        if not math.isfinite(args.pi_gamma) or args.pi_gamma < 0.0:
            raise ValueError(
                f"--pi-gamma must be finite and >= 0, got {args.pi_gamma}"
            )
        if not math.isfinite(args.rtaq_reserve_frac) or not (
            0.0 <= args.rtaq_reserve_frac <= 1.0
        ):
            raise ValueError(
                f"--rtaq-reserve-frac must be in [0.0, 1.0], got {args.rtaq_reserve_frac}"
            )
        if not math.isfinite(args.max_shard_gb) or args.max_shard_gb <= 0.0:
            raise ValueError(
                f"--max-shard-gb must be finite and > 0, got {args.max_shard_gb}"
            )
        if args.calibration is not None and args.calibrate:
            raise ValueError("Pass either --calibration FILE or --calibrate, not both")
        if args.calibrate and args.no_calibrate:
            raise ValueError("Pass either --calibrate or --no-calibrate, not both")
        if args.calibration is not None and args.no_calibrate:
            raise ValueError("Cannot combine --calibration FILE with --no-calibrate")
        force_full = _parse_force_full_layers(args.force_full_layers)
        if args.model is not None and (Path(args.model).expanduser() / "config.json").is_file():
            source_dir = Path(args.model).expanduser().resolve()
        else:
            paths = resolve_paths()
            source_dir = paths.resolve_model_dir(
                args.model, local_files_only=not bool(args.download)
            )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    from fast_shared.bench import InsufficientUmaHeadroomError
    from .pack_invariants import PackInvariantsError
    from .packager import pack_mixed_bit_checkpoint

    eff_run_cal = (
        False
        if (args.calibration is not None or args.no_calibrate)
        else True
    )
    try:
        report = pack_mixed_bit_checkpoint(
            source_dir,
            args.output,
            target_avg_bits=float(args.target_bits),
            calibration_path=args.calibration,
            run_calibration=eff_run_cal,
            budget_regime=args.budget_regime,
            pi_gamma=float(args.pi_gamma),
            impute_unvisited=args.impute_unvisited,
            force_full_layers=force_full,
            rtaq_reserve_frac=float(args.rtaq_reserve_frac),
            allow_quantized_router=bool(args.allow_quantized_router),
            strip_vision=bool(args.strip_vision),
            max_shard_bytes=max(1, int(round(float(args.max_shard_gb) * (1024**3)))),
            verify_routing=not bool(args.no_verify_routing),
            device=args.device,
            lock_path=args.lock_path,
            min_free_mem_gib=args.min_free_mem_gib,
        )
    except InsufficientUmaHeadroomError as exc:
        print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    except PackInvariantsError as exc:
        print(f"PACK INVARIANTS FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_pack_omx(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        n_hot_arg: int | list[int] | None = None
        if args.n_hot is not None:
            raw_nh = str(args.n_hot).strip()
            if "," in raw_nh:
                n_hot_arg = [int(tok.strip()) for tok in raw_nh.split(",") if tok.strip()]
            else:
                n_hot_arg = int(raw_nh)
        l5_trunk_codec = getattr(args, "l5_trunk_codec", None)
        l5_trunk_dir = getattr(args, "l5_trunk_dir", None)
        l5_trunk_input_transform = str(getattr(args, "l5_trunk_input_transform", "fwht64"))
        l5_trunk_stems_raw = getattr(args, "l5_trunk_stems", None)
        if l5_trunk_codec is None and (l5_trunk_dir is not None or l5_trunk_stems_raw is not None):
            raise ValueError(
                "--l5-trunk-dir and --l5-trunk-stems require --l5-trunk-codec l5_d8_g128_4bpw or l5_d8_g128_3bpw"
            )
        l5_trunk_stems_arg: list[str] | None = None
        if l5_trunk_stems_raw is not None:
            l5_trunk_stems_arg = [tok.strip() for tok in str(l5_trunk_stems_raw).split(",") if tok.strip()]
            if not l5_trunk_stems_arg:
                raise ValueError("--l5-trunk-stems must contain at least one stem name")

        hessian_path = getattr(args, "hessian_map", None)
        ldlq_direction = getattr(args, "ldlq_direction", None)
        hessian_damp_frac = getattr(args, "hessian_damp_frac", None)
        hessian_min_tokens_mult = getattr(args, "hessian_min_tokens_mult", None)
        if hessian_damp_frac is not None:
            if not math.isfinite(float(hessian_damp_frac)) or float(hessian_damp_frac) < 0.0:
                raise ValueError(
                    f"--hessian-damp-frac must be finite and >= 0, got {hessian_damp_frac!r}"
                )
        if hessian_min_tokens_mult is not None:
            if not math.isfinite(float(hessian_min_tokens_mult)) or float(hessian_min_tokens_mult) <= 0.0:
                raise ValueError(
                    f"--hessian-min-tokens-mult must be finite and > 0, got {hessian_min_tokens_mult!r}"
                )
        from fast_shared.moe_xort_mixed_metal import (
            _validate_cold_depth,
            normalize_cold_codec,
        )

        cold_codec = normalize_cold_codec(getattr(args, "cold_codec", "xort_g128"))
        if (
            hessian_path is not None
            or ldlq_direction is not None
            or hessian_damp_frac is not None
            or hessian_min_tokens_mult is not None
        ) and str(args.hot_format) != "xort3_g128" and l5_trunk_codec is None and cold_codec == "xort_g128":
            raise ValueError(
                "--hessian-map, --ldlq-direction, --hessian-damp-frac, and --hessian-min-tokens-mult require "
                "--hot-format xort3_g128, --cold-codec e8cw_1500_ufp8/xort1_l8_ufp8, or "
                "--l5-trunk-codec l5_d8_g128_4bpw/l5_d8_g128_3bpw"
            )
        hessian_map = None
        if hessian_path is not None:
            raw_hp = Path(hessian_path).expanduser()
            if raw_hp.suffix.lower() not in (".safetensors", ".npz"):
                raise ValueError(
                    f"Unsupported --hessian-map extension {raw_hp.suffix!r}; expected '.safetensors' or '.npz'"
                )
            hp_chk = raw_hp.resolve()
            if not hp_chk.is_file():
                raise FileNotFoundError(f"Hessian map file not found: {hp_chk}")
            hessian_map = _load_hessian_map(hessian_path, allow_count_keys=True)

        raw_xort_L = getattr(args, "xort_L", None)
        if raw_xort_L is None and cold_codec == "xort_g128":
            raw_xort_L = 12
        eff_xort_L = _validate_cold_depth(
            cold_codec,
            raw_xort_L,
            field_name="--xort-L",
            allow_none=True,
        )
        cold_h_diag = getattr(args, "cold_h_diag", None)
        cold_eden_beta = float(getattr(args, "cold_eden_beta", 0.0))
        if not math.isfinite(cold_eden_beta) or cold_eden_beta < 0.0 or cold_eden_beta > 1.0:
            raise ValueError(
                f"--cold-eden-beta must be finite and in [0.0, 1.0] (R-steal-b125 cap beta <= 1.0), "
                f"got {cold_eden_beta!r}"
            )
        if cold_codec != "xort_g128":
            if cold_eden_beta > 0.0:
                raise ValueError(
                    f"--cold-eden-beta={cold_eden_beta!r} is only supported with --cold-codec xort_g128 "
                    f"(sub-2b codec {cold_codec!r} already bakes exact-RMS beta=1.0 at pack time)"
                )
            if cold_h_diag is not None:
                raise ValueError(
                    f"--cold-h-diag is only supported with --cold-codec xort_g128 "
                    f"(sub-2b codec {cold_codec!r} uses FWHT-128 isotropic pre-rotation)"
                )
        if cold_h_diag is not None:
            raw_chd = Path(cold_h_diag).expanduser()
            if raw_chd.suffix.lower() not in (".safetensors", ".npz"):
                raise ValueError(
                    f"Unsupported --cold-h-diag extension {raw_chd.suffix!r}; expected '.safetensors' or '.npz'"
                )
            chd_chk = raw_chd.resolve()
            if not chd_chk.is_file():
                raise FileNotFoundError(f"Cold h_diag file not found: {chd_chk}")

        lm_head_mode = str(getattr(args, "lm_head_mode", "auto"))
        vocab_profile = str(getattr(args, "vocab_profile", "full"))
        bitwoven_lm_head = bool(getattr(args, "bitwoven_lm_head", False))
        bitwoven_hi4_resident = bool(getattr(args, "bitwoven_hi4_resident", True))
        allow_lossy_lm_head_repack = bool(getattr(args, "allow_lossy_lm_head_repack", False))
        mmap_embeddings_default = bool(getattr(args, "mmap_embeddings_default", False))
        use_rushton_trunk = bool(getattr(args, "use_rushton_trunk", False))
        trunk_target_bpw = getattr(args, "trunk_target_bpw", None)
        stream_bf16_lm_head = getattr(args, "stream_bf16_lm_head", None)
        if bitwoven_lm_head and lm_head_mode not in ("auto", "bitwoven"):
            raise ValueError(
                f"--bitwoven-lm-head conflicts with --lm-head-mode {lm_head_mode!r}; "
                "use --lm-head-mode bitwoven or omit --bitwoven-lm-head"
            )
        if stream_bf16_lm_head is True and args.bf16_expert_source is None:
            raise ValueError("--stream-bf16-lm-head requires --bf16-expert-source")
        if trunk_target_bpw is not None:
            if not math.isfinite(float(trunk_target_bpw)) or float(trunk_target_bpw) <= 0.0:
                raise ValueError(
                    f"--trunk-target-bpw must be finite and > 0, got {trunk_target_bpw!r}"
                )

        base_str = str(args.base_model)
        if (Path(base_str).expanduser() / "config.json").is_file():
            source_dir = Path(base_str).expanduser().resolve()
        else:
            paths = resolve_paths()
            source_dir = paths.resolve_model_dir(base_str, local_files_only=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    from fast_shared.bench import InsufficientUmaHeadroomError
    from fast_shared.hessian_calibrator import DEFAULT_HESSIAN_DAMP_FRAC
    from .pack_invariants import PackInvariantsError
    from .packager import pack_omx_xort_checkpoint

    try:
        report = pack_omx_xort_checkpoint(
            source_dir,
            args.output,
            hot_format=str(args.hot_format),
            cold_codec=cold_codec,
            xort_L=int(eff_xort_L),
            n_hot=n_hot_arg,
            bf16_expert_source=args.bf16_expert_source,
            stream_hf_shards=bool(args.stream_hf_shards),
            bf16_revision=str(args.bf16_revision),
            temp_parent=args.temp_parent,
            hot_from_base=args.hot_from_base,
            stream_bf16_lm_head=stream_bf16_lm_head,
            resume=bool(args.resume),
            calibration_path=args.calibration,
            expert_chunk=int(args.expert_chunk),
            allow_lossy_hot_repack=bool(args.allow_lossy_hot_repack),
            allow_lossy_cold_repack=bool(args.allow_lossy_cold_repack),
            strip_vision=bool(args.strip_vision),
            strip_mtp=bool(args.strip_mtp),
            strip_ple=bool(args.strip_ple),
            device=str(args.device),
            lock_path=args.lock_path,
            min_free_mem_gib=args.min_free_mem_gib,
            bitwoven_lm_head=bitwoven_lm_head,
            bitwoven_hi4_resident=bitwoven_hi4_resident,
            lm_head_mode=lm_head_mode,
            vocab_profile=vocab_profile,
            allow_lossy_lm_head_repack=allow_lossy_lm_head_repack,
            mmap_embeddings_default=mmap_embeddings_default,
            use_rushton_trunk=use_rushton_trunk,
            trunk_target_bpw=(None if trunk_target_bpw is None else float(trunk_target_bpw)),
            hessian_map=hessian_map,
            ldlq_direction=("auto" if ldlq_direction is None else str(ldlq_direction)),
            hessian_damp_frac=(
                DEFAULT_HESSIAN_DAMP_FRAC if hessian_damp_frac is None else float(hessian_damp_frac)
            ),
            hessian_min_tokens_mult=(
                2.0 if hessian_min_tokens_mult is None else float(hessian_min_tokens_mult)
            ),
            l5_trunk_codec=l5_trunk_codec,
            l5_trunk_dir=l5_trunk_dir,
            l5_trunk_input_transform=l5_trunk_input_transform,
            l5_trunk_stems=l5_trunk_stems_arg,
            cold_h_diag=cold_h_diag,
            cold_eden_beta=cold_eden_beta,
        )
    except InsufficientUmaHeadroomError as exc:
        print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    except PackInvariantsError as exc:
        print(f"PACK INVARIANTS FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_patch_cold_meta(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        beta = float(args.beta)
        if not math.isfinite(beta) or beta <= 0.0 or beta > 1.0:
            raise ValueError(
                f"--beta must be finite and in (0.0, 1.0] (R-steal-b125 cap beta <= 1.0), got {args.beta!r}"
            )
        dead_floor_frac = float(getattr(args, "dead_floor_frac", 0.10))
        if not math.isfinite(dead_floor_frac) or dead_floor_frac < 0.0:
            raise ValueError(
                f"--dead-floor-frac must be finite and >= 0.0, got {args.dead_floor_frac!r}"
            )
        max_scale_mult = float(getattr(args, "max_scale_mult", 2.0))
        if not math.isfinite(max_scale_mult) or max_scale_mult < 1.0:
            raise ValueError(
                f"--max-scale-mult must be finite and >= 1.0, got {args.max_scale_mult!r}"
            )
        cold_h_diag = getattr(args, "cold_h_diag", None)
        if cold_h_diag is not None:
            raw_chd = Path(cold_h_diag).expanduser()
            if raw_chd.suffix.lower() not in (".safetensors", ".npz"):
                raise ValueError(
                    f"Unsupported --cold-h-diag extension {raw_chd.suffix!r}; expected '.safetensors' or '.npz'"
                )
            chd_chk = raw_chd.resolve()
            if not chd_chk.is_file():
                raise FileNotFoundError(f"Cold h_diag file not found: {chd_chk}")
        layers_arg: list[int] | None = None
        if getattr(args, "layers", None) is not None:
            layers_arg = [int(tok.strip()) for tok in str(args.layers).split(",") if tok.strip()]
            if not layers_arg:
                raise ValueError("--layers must contain at least one layer index")
        packed_dir = Path(args.packed_dir).expanduser().resolve()
        if not (packed_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing config.json in --packed-dir: {packed_dir}")
        out_dir = getattr(args, "output", None)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    from .packager import patch_omx_cold_xort2_meta_exact_rms

    res = patch_omx_cold_xort2_meta_exact_rms(
        packed_dir,
        args.bf16_source,
        beta=beta,
        cold_h_diag=cold_h_diag,
        stream_hf_shards=bool(args.stream_hf_shards),
        bf16_revision=str(args.bf16_revision),
        temp_parent=args.temp_parent,
        expert_chunk=int(args.expert_chunk),
        dead_floor_frac=dead_floor_frac,
        max_scale_mult=max_scale_mult,
        layers=layers_arg,
        in_place=(out_dir is None),
        output_dir=out_dir,
        force=bool(getattr(args, "force", False)),
    )
    print(json.dumps(res, indent=2))
    return 0


def _load_hessian_map(path: str | Path, *, allow_count_keys: bool = True) -> dict[str, Any]:
    from fast_shared.hessian_calibrator import load_hessian_map_file

    return load_hessian_map_file(path, allow_aux_keys=bool(allow_count_keys))


def _filter_dense_hessian_map_for_pack_lattice(
    raw_map: dict[str, Any],
    *,
    min_tokens_mult: float,
) -> dict[str, Any]:
    """Validate and rank-gate 2D Hessians from a calibrator map while preserving original dtypes."""
    from fast_shared.hessian_calibrator import filter_dense_hessian_map_for_pack_lattice

    return filter_dense_hessian_map_for_pack_lattice(raw_map, min_tokens_mult=min_tokens_mult)


def _cmd_pack_lattice(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import numpy as np
    from fast_shared.bench import (
        InsufficientUmaHeadroomError,
        optional_locked_swap_window,
    )
    from fast_shared.hessian_calibrator import (
        DEFAULT_HESSIAN_DAMP_FRAC,
        DEFAULT_HESSIAN_MIN_TOKENS_MULT,
    )

    try:
        _validate_common_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    hessian_path = getattr(args, "hessian_map", None)
    ldlq_direction = getattr(args, "ldlq_direction", None)
    hessian_damp_frac = getattr(args, "hessian_damp_frac", None)
    hessian_min_tokens_mult = getattr(args, "hessian_min_tokens_mult", None)
    xort_codec = str(getattr(args, "xort_codec", "xort_g128"))
    if hessian_damp_frac is not None:
        if not math.isfinite(float(hessian_damp_frac)) or float(hessian_damp_frac) < 0.0:
            parser.error(
                f"--hessian-damp-frac must be finite and >= 0, got {hessian_damp_frac!r}"
            )
    if hessian_min_tokens_mult is not None:
        if (
            not math.isfinite(float(hessian_min_tokens_mult))
            or float(hessian_min_tokens_mult) <= 0.0
        ):
            parser.error(
                f"--hessian-min-tokens-mult must be finite and > 0, got {hessian_min_tokens_mult!r}"
            )
    has_hessian_opts = (
        hessian_path is not None
        or ldlq_direction is not None
        or hessian_damp_frac is not None
        or hessian_min_tokens_mult is not None
    )
    if args.format == "e8" and has_hessian_opts:
        parser.error(
            "--hessian-map, --ldlq-direction, --hessian-damp-frac, and --hessian-min-tokens-mult "
            "are not supported with --format e8"
        )
    if args.format == "xort" and xort_codec == "xort_g128" and has_hessian_opts:
        parser.error(
            f"--hessian-map, --ldlq-direction, --hessian-damp-frac, and --hessian-min-tokens-mult "
            f"require --xort-codec xort3_g128, e8cw_1500_ufp8, or xort1_l8_ufp8 (got {xort_codec!r})"
        )
    if args.format == "xort" and xort_codec in ("e8cw_1500_ufp8", "xort1_l8_ufp8") and getattr(args, "h_diag_npz", None):
        parser.error(
            f"--h-diag-npz is not supported for sub-2b --xort-codec {xort_codec!r}; "
            "use --xort-codec xort_g128 or xort3_g128 for diagonal Hessian weighting"
        )
    if args.format == "l5" and str(args.l5_codec) == "l5_box_g64" and has_hessian_opts:
        parser.error(
            "--hessian-map, --ldlq-direction, --hessian-damp-frac, and --hessian-min-tokens-mult "
            "require --l5-codec l5_d8_g128_4bpw or l5_d8_g128_3bpw"
        )
    if hessian_path is not None:
        raw_hp = Path(hessian_path).expanduser()
        if raw_hp.suffix.lower() not in (".safetensors", ".npz"):
            parser.error(
                f"Unsupported --hessian-map extension {raw_hp.suffix!r}; expected '.safetensors' or '.npz'"
            )
        hp_chk = raw_hp.resolve()
        if not hp_chk.is_file():
            parser.error(f"Hessian map file not found: {hp_chk}")

    eff_damp_frac = (
        DEFAULT_HESSIAN_DAMP_FRAC if hessian_damp_frac is None else float(hessian_damp_frac)
    )
    eff_min_tokens_mult = (
        DEFAULT_HESSIAN_MIN_TOKENS_MULT
        if hessian_min_tokens_mult is None
        else float(hessian_min_tokens_mult)
    )

    try:
        with optional_locked_swap_window(
            args.lock_path,
            label="fast_qwen4_pack_lattice",
            min_free_mem_gib=args.min_free_mem_gib,
        ) as lock_info:
            eng = _make_engine(args, profile="interactive")
            try:
                h_diag_map = None
                if getattr(args, "h_diag_npz", None):
                    with np.load(str(args.h_diag_npz), allow_pickle=False) as z:
                        h_diag_map = {str(k): np.asarray(z[k], dtype=np.float32) for k in z.files}
                hessian_map = None
                if hessian_path is not None:
                    raw_hmap = _load_hessian_map(hessian_path, allow_count_keys=True)
                    hessian_map = _filter_dense_hessian_map_for_pack_lattice(
                        raw_hmap, min_tokens_mult=eff_min_tokens_mult
                    )
                out_dir = Path(args.output).expanduser().resolve()
                if args.format == "e8":
                    from fast_shared.e8_lattice import save_e8_model_dir

                    man = save_e8_model_dir(
                        eng.model,
                        out_dir,
                        bits=int(args.e8_bits),
                        compand_mode=str(args.compand_mode),
                        h_diag_map=h_diag_map,
                        use_esg=bool(args.use_esg),
                    )
                    payload: dict[str, Any] = {
                        "format": "e8",
                        "root": str(man.root),
                        "bits": man.bits,
                        "compand_mode": man.compand_mode,
                        "layers": len(man.layer_files),
                    }
                elif args.format == "xort":
                    from fast_shared.xort_io import save_xort_model_dir

                    man = save_xort_model_dir(
                        eng.model,
                        out_dir,
                        codec=xort_codec,
                        h_diag_map=h_diag_map,
                        hessian_map=hessian_map,
                        damp_frac=eff_damp_frac,
                        ldlq_direction=ldlq_direction,
                    )
                    payload = {
                        "format": "xort",
                        "codec": getattr(man, "codec", xort_codec),
                        "root": str(man.root),
                        "layers": len(man.layer_files),
                    }
                    if ldlq_direction is not None:
                        payload["ldlq_direction"] = ldlq_direction
                    if hessian_path is not None or hessian_damp_frac is not None:
                        payload["hessian_damp_frac"] = eff_damp_frac
                    if hessian_path is not None or hessian_min_tokens_mult is not None:
                        payload["hessian_min_tokens_mult"] = eff_min_tokens_mult
                else:
                    from fast_shared.l5_io import save_l5_model_dir

                    man = save_l5_model_dir(
                        eng.model,
                        out_dir,
                        codec=str(args.l5_codec),
                        box_bits=int(args.box_bits),
                        input_transform=str(args.input_transform),
                        dual_grid="auto" if args.dual_grid is None else bool(args.dual_grid),
                        h_diag_map=h_diag_map,
                        adaptive_fwht_gate=bool(args.adaptive_fwht_gate),
                        use_esg=bool(args.use_esg),
                        hessian_map=hessian_map,
                        damp_frac=eff_damp_frac,
                        ldlq_direction=ldlq_direction,
                    )
                    payload = {
                        "format": "l5",
                        "codec": getattr(man, "codec", str(args.l5_codec)),
                        "root": str(man.root),
                        "box_bits": man.box_bits,
                        "dual_grid": man.dual_grid,
                        "input_transform": man.input_transform,
                        "layers": len(man.layer_files),
                    }
                    if ldlq_direction is not None:
                        payload["ldlq_direction"] = ldlq_direction
                    if hessian_path is not None or hessian_damp_frac is not None:
                        payload["hessian_damp_frac"] = eff_damp_frac
                    if hessian_path is not None or hessian_min_tokens_mult is not None:
                        payload["hessian_min_tokens_mult"] = eff_min_tokens_mult
                if lock_info is not None:
                    payload["lock_telemetry"] = lock_info.finalize()
                print(json.dumps(payload, indent=2))
            finally:
                eng.close()
    except InsufficientUmaHeadroomError as exc:
        print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_build_ple_hot_seed(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    import numpy as np

    from ._checkpoint import _canonical, _index
    from .model import Qwen4Config
    from .paths import resolve_ple_path
    from .ple import (
        PLE_HOT_SEED_HEADER_BYTES,
        PLE_HOT_SEED_MAX_FILE_BYTES,
        DiskBackedShardedEmbedding,
        NGramHasher,
        build_ple_hot_seed_sidecar,
        collect_hot_ple_row_ids,
        ple_hot_seed_filename,
    )

    if args.hot_ids is not None:
        if (
            getattr(args, "max_tokens_per_domain", None) is not None
            or bool(getattr(args, "no_chat_templates", False))
            or bool(getattr(args, "no_strip_bfcl_wrappers", False))
        ):
            parser.error(
                "--max-tokens-per-domain, --no-chat-templates, and --no-strip-bfcl-wrappers "
                "require --corpus-dir"
            )
    elif bool(getattr(args, "hottest_first", False)):
        parser.error("--hottest-first can only be used with --hot-ids")

    try:
        if args.model is not None:
            cand_dir = Path(args.model).expanduser()
            if cand_dir.is_dir() and (cand_dir / "config.json").is_file():
                model_dir = cand_dir.resolve()
            else:
                model_dir = resolve_paths().resolve_model_dir(
                    args.model, local_files_only=not bool(args.download)
                )
        else:
            model_dir = resolve_paths().resolve_model_dir(
                None, local_files_only=not bool(args.download)
            )
    except (FileNotFoundError, OSError) as exc:
        parser.error(str(exc))

    config = Qwen4Config.from_model_dir(model_dir)
    if not config.ple_layer_ids:
        parser.error(f"Checkpoint {model_dir} has no configured PLE layers")
    if args.layer_idx is None:
        ordinal = 0
        layer_idx = int(config.ple_layer_ids[0]) - 1
    else:
        layer_idx = int(args.layer_idx)
        target_id = layer_idx + 1
        if target_id not in config.ple_layer_ids:
            parser.error(
                f"layer_idx={layer_idx} not in configured PLE layers {[lid - 1 for lid in config.ple_layer_ids]}"
            )
        ordinal = config.ple_layer_ids.index(target_id)

    hasher = NGramHasher(
        vocab_size=config.vocab_size,
        ngram_size=config.ngram_size,
        heads_per_ngram=config.heads_per_ngram,
        vocab_size_base=config.ngram_vocab_size_base,
        ple_layer_index=ordinal,
        eos_token_id=config.eos_id,
        vocab_divisor=config.make_ngram_vocab_size_divisible_by,
    )
    width, rem = divmod(config.ple_embed_dim, hasher.ngram_heads)
    if not width or rem:
        parser.error("PLE embedding width must divide evenly across N-gram heads")

    if args.hot_ids is not None:
        hot_ids_path = Path(args.hot_ids)
        if not hot_ids_path.is_file():
            parser.error(f"Hot row IDs file not found: {hot_ids_path}")
        try:
            loaded_ids = np.load(hot_ids_path, allow_pickle=False)
            try:
                if isinstance(loaded_ids, np.lib.npyio.NpzFile):
                    parser.error(
                        f"--hot-ids must be a 1D .npy array, not a .npz archive: {hot_ids_path}"
                    )
                ids = np.asarray(loaded_ids)
            finally:
                close_loaded = getattr(loaded_ids, "close", None)
                if callable(close_loaded):
                    close_loaded()
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"Failed to load hot row IDs from {hot_ids_path}: {exc}")
        if ids.ndim != 1:
            parser.error(f"--hot-ids array must be 1D; got shape {ids.shape}")
        if bool(getattr(args, "hottest_first", False)):
            ids = ids[::-1].copy()
        source_mode = "hot_ids"
    else:
        from .tokenizer import Qwen4Tokenizer

        try:
            tokenizer = Qwen4Tokenizer(model_dir)
            ids = collect_hot_ple_row_ids(
                args.corpus_dir,
                tokenizer,
                hasher,
                max_rows=int(args.max_rows),
                max_tokens_per_domain=args.max_tokens_per_domain,
                include_chat_templates=not bool(args.no_chat_templates),
                strip_bfcl_wrappers=not bool(args.no_strip_bfcl_wrappers),
                return_coldest_first=True,
            )
        except (ValueError, TypeError, OSError, ImportError) as exc:
            parser.error(str(exc))
        source_mode = "corpus_dir"

    index = _index(model_dir)
    prefix = f"layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
    names = [
        (key, path)
        for key, path in index.items()
        if _canonical(key).startswith(prefix + ".")
    ]
    raw_prefix = (
        names[0][0].split(".ngram_embedding.", 1)[0] + ".ngram_embedding"
        if names
        else prefix
    )
    sources: Any = sorted({path for _, path in names})
    sidecar = None
    override = resolve_ple_path(args.ple_path)
    if override is not None:
        if override.is_dir() or override.suffix == ".safetensors":
            sources, raw_prefix = override, prefix
        else:
            sidecar = override

    out_path = (
        Path(args.output)
        if args.output is not None
        else (model_dir / ple_hot_seed_filename(layer_idx))
    )
    try:
        with DiskBackedShardedEmbedding(
            sources,
            prefix=raw_prefix,
            use_mmap=True,
            nocache=True,
            sidecar=sidecar,
            workers=4,
            hasher=hasher,
            row_width=width,
            scale_quantized=False,
            max_entries=0,
        ) as table:
            written = build_ple_hot_seed_sidecar(
                table,
                ids,
                out_path,
                layer_idx=layer_idx,
                block_rows=int(args.block_rows),
                max_rows=int(args.max_rows),
            )
            file_bytes = int(written.stat().st_size)
            record_bytes = 4 + int(table.row_stride)
            num_rows = (file_bytes - PLE_HOT_SEED_HEADER_BYTES) // record_bytes
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "output": str(written),
                "source": source_mode,
                "layer_idx": layer_idx,
                "num_rows": num_rows,
                "block_rows": int(args.block_rows),
                "header_bytes": PLE_HOT_SEED_HEADER_BYTES,
                "file_bytes": file_bytes,
                "strictly_le_22_02_mb": file_bytes <= PLE_HOT_SEED_MAX_FILE_BYTES,
            },
            indent=2,
        )
    )
    return 0


def _resolve_verify_model_arg(raw: str) -> tuple[Path, bool]:
    """Resolve a `verify-invariants` model arg offline without importing MLX.

    Returns `(path, from_preset_or_hf)`. Existing local paths and non-HF paths are
    returned directly (without requiring tokenizer assets); named presets (e.g.
    `oq4e`) and `org/repo` HF repo IDs resolve from local caches with
    `local_files_only=True`.
    """
    from .paths import _HF_REPO, _PRESET_ALIASES

    text = str(raw).strip()
    if not text:
        raise ValueError("Model path or preset must be non-empty")
    candidate = Path(text).expanduser()
    is_preset_or_hf = (
        not candidate.exists()
        and not candidate.is_symlink()
        and not text.startswith((".", "/", "~"))
        and (text.lower() in _PRESET_ALIASES or bool(_HF_REPO.fullmatch(text)))
    )
    if not is_preset_or_hf:
        return candidate, False
    resolved = resolve_paths().resolve_model_dir(text, local_files_only=True)
    return resolved, True


def _cmd_verify_invariants(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .pack_invariants import verify_qwen4_pack_invariants

    subsystems: tuple[str, ...] | None = None
    if getattr(args, "expected_modified_subsystems", None) is not None:
        raw_subs = [
            s.strip()
            for s in str(args.expected_modified_subsystems).split(",")
            if s.strip()
        ]
        if not raw_subs:
            parser.error("--expected-modified-subsystems must contain at least one subsystem name")
        subsystems = tuple(raw_subs)

    try:
        model_path, model_from_hf = _resolve_verify_model_arg(args.model)
        base_path: Path | None = None
        base_from_hf = False
        if args.base_model is not None:
            base_path, base_from_hf = _resolve_verify_model_arg(args.base_model)
        sec_path: Path | None = None
        sec_from_hf = False
        if args.secondary_base_model is not None:
            sec_path, sec_from_hf = _resolve_verify_model_arg(args.secondary_base_model)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    eff_allow_symlinks = (
        model_from_hf if args.allow_symlinks is None else bool(args.allow_symlinks)
    )
    all_bases_from_hf = (
        base_path is not None
        and base_from_hf
        and (sec_path is None or sec_from_hf)
    )
    eff_allow_base_symlinks = (
        all_bases_from_hf
        if args.allow_base_symlinks is None
        else bool(args.allow_base_symlinks)
    )

    try:
        report = verify_qwen4_pack_invariants(
            model_path,
            min_mtp_hc_bits=int(args.min_mtp_hc_bits),
            require_mtp=bool(args.require_mtp),
            base_dir=base_path,
            secondary_base_dir=sec_path,
            allow_stale_mtp=bool(args.allow_stale_mtp),
            expected_modified_subsystems=subsystems,
            ple_sidecar_path=args.ple_sidecar,
            l5_dir=args.l5_dir,
            xort_dir=args.xort_dir,
            declared_resident_bytes=args.declared_resident_bytes,
            declared_mmap_bytes=args.declared_mmap_bytes,
            declared_total_bytes=args.declared_total_bytes,
            byte_tolerance=int(args.byte_tolerance),
            allow_symlinks=eff_allow_symlinks,
            allow_base_symlinks=eff_allow_base_symlinks,
            raise_on_failure=False,
        )
    except (ValueError, OSError) as exc:
        msg = str(exc)
        if "symlink" in msg.lower():
            in_base = "(in base_dir)" in msg or "(in secondary_base_dir)" in msg
            has_base = base_path is not None or sec_path is not None
            if in_base and not eff_allow_base_symlinks:
                msg = f"{msg} (pass --allow-base-symlinks for HuggingFace Hub snapshot caches)"
            elif not in_base and not eff_allow_symlinks:
                msg = f"{msg} (pass --allow-symlinks for HuggingFace Hub snapshot caches)"
            elif has_base and not eff_allow_base_symlinks:
                msg = f"{msg} (pass --allow-base-symlinks for HuggingFace Hub snapshot caches)"
        parser.error(msg)

    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.passed else 1


def _cmd_ocr(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from PIL import Image
    from .vision import QWEN4_OCR_PROMPT

    try:
        _validate_common_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    prompt = args.prompt or QWEN4_OCR_PROMPT
    results_out: list[dict[str, Any]] = []
    with _make_engine(args, profile="interactive", load_vision=True) as eng:
        for img_path in args.images:
            pil_img = Image.open(img_path).convert("RGB")
            gen = eng.ocr_image(
                pil_img,
                prompt=prompt,
                max_tokens=int(args.max_tokens),
                max_pixels=int(args.max_pixels),
                speculative=_speculative_flag(args.mtp),
            )
            results_out.append(
                {
                    "image": str(img_path),
                    "text": gen.text,
                    "prompt_tokens": int(getattr(gen, "prompt_tokens", 0)),
                    "completion_tokens": int(getattr(gen, "completion_tokens", 0)),
                    "finish_reason": getattr(gen, "finish_reason", "stop"),
                }
            )
    if args.output:
        Path(args.output).write_text(
            json.dumps(results_out, indent=2, ensure_ascii=False)
            if args.json
            else "\n\n---\n\n".join(r["text"] for r in results_out),
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(results_out, indent=2, ensure_ascii=False))
    else:
        print("\n\n---\n\n".join(r["text"] for r in results_out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fast-qwen4",
        description="Apple Silicon native Qwen4-Exp inference CLI (or bare path resolver when called without a subcommand).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local checkpoint directory, preset, or Hugging Face repo (bare path inspection)",
    )
    parser.add_argument(
        "--ple-path",
        default=None,
        help="Optional row-packed PLE file, shard, or shard directory (bare path inspection)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow a Hugging Face download (bare path inspection)",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_gen = sub.add_parser("generate", help="Generate from a single prompt")
    _add_common_model_args(p_gen)
    p_gen.add_argument("prompt")
    _add_generation_args(p_gen, default_answer_tokens=512)
    p_gen.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_gen.set_defaults(func=_cmd_generate, default_answer_tokens=512)

    p_chat = sub.add_parser("chat", help="Run chat generation from PROMPT or --messages FILE")
    _add_common_model_args(p_chat)
    p_chat.add_argument("prompt", nargs="?", default=None)
    p_chat.add_argument(
        "--messages",
        default=None,
        help="Path to a UTF-8 JSON file containing a message array",
    )
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    _add_generation_args(p_chat, default_answer_tokens=512)
    p_chat.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_chat.set_defaults(func=_cmd_chat, default_answer_tokens=512)

    p_pq = sub.add_parser(
        "extract-parquet",
        help="Stream-extract structured JSON from Parquet input(s)",
    )
    _add_common_model_args(p_pq)
    p_pq.add_argument("--input", required=True)
    p_pq.add_argument("--output", required=True)
    p_pq.add_argument("--system", default="Extract structured JSON.")
    p_pq.add_argument("--text-col", default=None)
    p_pq.add_argument("--keep-cols", default=None)
    p_pq.add_argument("--drop-text-col", action="store_true")
    p_pq.add_argument("--resume", action="store_true")
    p_pq.add_argument("--shard-rows", type=int, default=4096)
    p_pq.add_argument("--batch-size", type=int, default=8)
    _add_generation_args(p_pq, default_answer_tokens=512)
    p_pq.set_defaults(func=_cmd_extract_parquet, default_answer_tokens=512)

    p_jl = sub.add_parser(
        "extract-jsonl",
        help="Batch-extract structured JSON from JSON/JSONL into JSONL",
    )
    _add_common_model_args(p_jl)
    p_jl.add_argument("--input", required=True)
    p_jl.add_argument("--output", required=True)
    p_jl.add_argument("--system", default="Extract structured JSON.")
    p_jl.add_argument("--text-key", default="text")
    p_jl.add_argument("--batch-size", type=int, default=8)
    _add_generation_args(p_jl, default_answer_tokens=512)
    p_jl.set_defaults(func=_cmd_extract_jsonl, default_answer_tokens=512)

    p_srv = sub.add_parser("serve", help="Run the OpenAI-compatible HTTP server")
    _add_common_model_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--model-name", default=None)
    p_srv.add_argument("--batch-size", type=int, default=8)
    p_srv.add_argument("--coalesce-ms", type=float, default=0.0)
    p_srv.add_argument(
        "--idle-unload-sec",
        type=float,
        default=None,
        help="Run engine in an isolated worker subprocess and auto-unload after N idle seconds (reclaims ~98.8%% UMA RAM)",
    )
    p_srv.add_argument(
        "--rolling-sse",
        action="store_true",
        help="Enable continuous-batching rolling SSE dispatcher with SALT 2-4 stream MoE/GDN admission control (HTTP 429 Retry-After) & RadixFlow state-ready traversal",
    )
    p_srv.add_argument(
        "--max-concurrent-streams",
        type=_min_int(1),
        default=None,
        help="Optional max concurrent rolling SSE streams (clamped safely by SALT 256E MoE/GDN UMA ceilings)",
    )
    p_srv.set_defaults(func=_cmd_serve)

    p_bn = sub.add_parser(
        "bench",
        help="Run a synthetic smoke batch benchmark through generate_batch",
    )
    _add_common_model_args(p_bn)
    p_bn.add_argument("--batch-size", type=int, default=1)
    _add_generation_args(p_bn, default_answer_tokens=64)
    p_bn.set_defaults(func=_cmd_bench, default_answer_tokens=64)

    p_pm = sub.add_parser(
        "pack-mixed",
        help="Stream-pack an offline-permuted [hot Q4_g64 | cold Q3_g64] oQ3.25e checkpoint",
    )
    p_pm.add_argument(
        "--model",
        default=None,
        help="Source checkpoint directory, preset (e.g. oQ4e), or Hugging Face repo",
    )
    p_pm.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading a missing source checkpoint snapshot from Hugging Face",
    )
    p_pm.add_argument(
        "--output",
        required=True,
        help="Output directory for the packed mixed-bit checkpoint",
    )
    p_pm.add_argument(
        "--target-bits",
        type=float,
        default=3.25,
        help="Target average MoE expert bit-width in [3.0, 4.0] (default: 3.25)",
    )
    p_pm.add_argument(
        "--calibration",
        default=None,
        help="Optional calibration JSON containing traffic_counts, expert_distortion, and optional rtaq_mask",
    )
    p_pm.add_argument(
        "--calibrate",
        action="store_true",
        help="Explicitly run built-in 5-domain Zipf traffic + </think> RTAQ + shard distortion calibration (default when --calibration is omitted)",
    )
    p_pm.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip default 5-domain calibration and use shard-distortion-only decode_read allocation",
    )
    p_pm.add_argument(
        "--budget-regime",
        choices=("storage", "decode_read"),
        default="storage",
        help="DuoRate allocation regime: storage (pi-weighted, default) or decode_read (uniform pi)",
    )
    p_pm.add_argument(
        "--pi-gamma",
        type=float,
        default=0.5,
        help="Zipf routing frequency exponent (default: 0.5 dampened ProQuant/NatScale; 1.0=pure Zipf KKT)",
    )
    p_pm.add_argument(
        "--impute-unvisited",
        choices=("median", "zero"),
        default="median",
        help="Unvisited expert traffic imputation (default: median per DuoRate p.156)",
    )
    p_pm.add_argument(
        "--force-full-layers",
        default=None,
        help="Comma-separated layer indices locked to 100%% Q4 (default: 24,25 when L>=26; pass 'none' to disable)",
    )
    p_pm.add_argument(
        "--rtaq-reserve-frac",
        type=float,
        default=0.02,
        help="Fraction of expert slots reserved for </think>-termination experts when RTAQ scores exist (default: 0.02)",
    )
    p_pm.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.0,
        help="Maximum output safetensors shard size in GiB (default: 4.0)",
    )
    p_pm.add_argument(
        "--strip-vision",
        action="store_true",
        help="Drop visual/vision_tower tensors to emit a smaller text-only checkpoint",
    )
    p_pm.add_argument(
        "--allow-quantized-router",
        action="store_true",
        help="Explicitly override the mlp.gate >= BF16 router precision guard",
    )
    p_pm.add_argument(
        "--no-verify-routing",
        action="store_true",
        help="Skip per-layer router permutation bit-invariance verification",
    )
    p_pm.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Device for offline distortion/quantization math (default: cpu)",
    )
    p_pm.add_argument(
        "--lock-path",
        default=None,
        help="Optional exclusive flock path wrapped with post-lock swap telemetry (fs-7c1l)",
    )
    p_pm.add_argument(
        "--min-free-mem-gib",
        type=_parse_nonneg_float,
        default=None,
        help="Optional pre-load minimum available host UMA memory in GiB required before loading weights (0 disables)",
    )
    p_pm.set_defaults(func=_cmd_pack_mixed)

    p_po = sub.add_parser(
        "pack-omx",
        help="Stream-pack a Qwen4 oMX-Q4X2 / oMX-XORT32 / uniform-xort checkpoint with optional BF16 expert streaming",
    )
    p_po.add_argument(
        "--base-model",
        "--source",
        dest="base_model",
        required=True,
        help="Base checkpoint directory or preset (e.g. oQ4e-mtp) supplying non-expert trunk/PLE/embed/lm_head/routers",
    )
    p_po.add_argument("--output", required=True, help="Output directory for the packed oMX checkpoint")
    p_po.add_argument(
        "--bf16-expert-source",
        default=None,
        help="Local dense BF16 directory or HF repo ID supplying BF16 expert shards (and optional lm_head)",
    )
    p_po.add_argument(
        "--stream-hf-shards",
        action="store_true",
        help="Stream BF16 expert shards directly via DirectHttpShardStreamer (one shard at a time, 0 B $HF_HOME leak)",
    )
    p_po.add_argument("--bf16-revision", default="main", help="HF revision for --bf16-expert-source (default: main)")
    p_po.add_argument(
        "--hot-format",
        choices=("none", "affine_q4_g64", "xort3_g128"),
        default="affine_q4_g64",
        help="Hot-expert codec (default: affine_q4_g64)",
    )
    p_po.add_argument(
        "--cold-codec",
        choices=("xort_g128", "e8cw_1500_ufp8", "xort1_l8_ufp8"),
        default="xort_g128",
        help="Cold-expert codec (xort_g128 2.25bpw default, e8cw_1500_ufp8 1.5625bpw L=0, xort1_l8_ufp8 1.125bpw L=8)",
    )
    p_po.add_argument(
        "--xort-L",
        type=int,
        choices=(0, 8, 12, 14, 16),
        default=None,
        help="Cold trellis constraint length (default: 12 for xort_g128, 0 for e8cw_1500_ufp8, 8 for xort1_l8_ufp8)",
    )
    p_po.add_argument(
        "--n-hot",
        default=None,
        help="Hot expert count per layer (single int or comma-separated list of length num_hidden_layers)",
    )
    p_po.add_argument(
        "--hot-from-base",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Slice hot experts verbatim from --base-model (default: True for bit-exact Q4_g64, False for xort3_g128)",
    )
    p_po.add_argument(
        "--stream-bf16-lm-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fetch dense BF16 lm_head.weight from --bf16-expert-source for direct zero-double-quant packing (auto-enabled when needed for 16 GB wired Q4_g64; pass --no-stream-bf16-lm-head to disable)",
    )
    p_po.add_argument(
        "--lm-head-mode",
        choices=("auto", "wired_q4_g64", "wired_q6_g64", "wired_q8_g64", "bf16", "bitwoven", "passthrough"),
        default="auto",
        help="Output lm_head format (auto: wired_q4_g64 for 16 GB modeb full, wired_q6_g64 for opt-in ascii_128k/latin_141k, bf16/passthrough otherwise; bitwoven for 8 GB Pure-SSD/Hybrid opt-in)",
    )
    p_po.add_argument(
        "--vocab-profile",
        choices=("full", "ascii_128k", "latin_141k"),
        default="full",
        help="Target output vocabulary profile (default: full multilingual; opt-in ascii_128k/latin_141k selects wired_q6_g64 backed by full V_act=248,077 in aux_lm_head.safetensors + 0 MB lazy ColdLMHead)",
    )
    p_po.add_argument(
        "--bitwoven-lm-head",
        action="store_true",
        default=False,
        help="Explicit opt-in alias for --lm-head-mode bitwoven (Q8_g64 -> hi4/lo4)",
    )
    p_po.add_argument(
        "--bitwoven-hi4-resident",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep hi4 resident for bitwoven lm_head (pass --no-bitwoven-hi4-resident for 8 GB Pure-SSD)",
    )
    p_po.add_argument(
        "--allow-lossy-lm-head-repack",
        action="store_true",
        default=False,
        help="Explicitly allow lossy quantized lm_head repack (e.g. Q6->Q4) without BF16 source (ablation only)",
    )
    p_po.add_argument(
        "--mmap-embeddings-default",
        action="store_true",
        default=False,
        help="Stamp mmap_embeddings=True in config.json (0 MB wired embed_tokens for 8/16 GB residency packs)",
    )
    p_po.add_argument(
        "--use-rushton-trunk",
        action="store_true",
        default=False,
        help="Enable protected Rushton mixed-bit dense trunk compression for 16 GB residency packs",
    )
    p_po.add_argument(
        "--trunk-target-bpw",
        type=float,
        default=None,
        help="Optional target dense trunk bits/weight (e.g. 4.5, 6.5, 8.5) for protected trunk compression",
    )
    p_po.add_argument("--calibration", default=None, help="Optional calibration JSON path")
    p_po.add_argument("--resume", action="store_true", help="Resume an interrupted pack_manifest.json run (fail-closed)")
    p_po.add_argument(
        "--allow-lossy-hot-repack",
        action="store_true",
        help="Explicitly allow lossy hot-expert repack from a quantized base checkpoint",
    )
    p_po.add_argument(
        "--allow-lossy-cold-repack",
        action="store_true",
        help="Explicitly allow lossy quantized -> xort2 cold-expert repack without BF16 source (Wave 0B override)",
    )
    p_po.add_argument("--strip-vision", action="store_true", help="Drop visual/vision_tower/vision_model tensors")
    p_po.add_argument("--strip-mtp", action="store_true", help="Drop mtp.* tensors")
    p_po.add_argument("--strip-ple", action="store_true", help="Drop .ple.ple_embedding.* tensors (reuse via --ple-path)")
    p_po.add_argument("--expert-chunk", type=_min_int(1), default=8, help="Experts encoded per bounded-RAM chunk (default: 8)")
    p_po.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="Device for offline encoding (default: cpu)")
    p_po.add_argument("--lock-path", default=None, help="Optional exclusive flock path")
    p_po.add_argument("--min-free-mem-gib", type=_parse_nonneg_float, default=None, help="Optional minimum free UMA GiB")
    p_po.add_argument("--temp-parent", default=None, help="Optional parent directory for ephemeral streamed shards")
    p_po.add_argument(
        "--hessian-map",
        default=None,
        help="Optional .safetensors or .npz mapping projection stems to 2D (K, K) or 3D (E, K, K) Hessians H (plus optional n_tokens / expert_counts) for xort3_g128 / l5_d8 Block-LDLQ(128)",
    )
    p_po.add_argument(
        "--ldlq-direction",
        choices=("auto", "bwd", "fwd"),
        default=None,
        help="Block-LDLQ(128) Cholesky sweep direction (auto, bwd, fwd; default: auto)",
    )
    p_po.add_argument(
        "--hessian-damp-frac",
        type=float,
        default=None,
        help="Block-LDLQ(128) alive-only ridge damping fraction of mean(diag(H)) (default: 0.10)",
    )
    p_po.add_argument(
        "--hessian-min-tokens-mult",
        type=float,
        default=None,
        help="Minimum calibration token multiple of K required before inverting H / H_e (default: 2.0 -> N >= 2*K)",
    )
    p_po.add_argument(
        "--l5-trunk-codec",
        choices=("l5_d8_g128_4bpw", "l5_d8_g128_3bpw"),
        default=None,
        help="Optional dense trunk L5 D_8 codec emitting an l5_manifest.json (kind='dense') overlay",
    )
    p_po.add_argument(
        "--l5-trunk-dir",
        default=None,
        help="Optional output directory for the dense L5 D_8 trunk overlay (default: <output>/l5_trunk)",
    )
    p_po.add_argument(
        "--l5-trunk-input-transform",
        choices=("fwht64", "fwht128", "rht4096", "none"),
        default="fwht64",
        help="Input transform for dense L5 D_8 trunk packing (default: fwht64)",
    )
    p_po.add_argument(
        "--l5-trunk-stems",
        default=None,
        help="Optional comma-separated canonical dense trunk stems to pack with --l5-trunk-codec (default: auto-select unpinned K%%128==0 stems)",
    )
    p_po.add_argument(
        "--cold-h-diag",
        default=None,
        help="Opt-in .npz/.safetensors diagonal or Hessian map for cold xort2_g128 experts (extracts diagonal with dead_floor_frac=0.10; never 2D H inversion on xort2; default: OFF)",
    )
    p_po.add_argument(
        "--cold-eden-beta",
        type=float,
        default=0.0,
        help="Opt-in cold xort2_g128 exact-RMS meta scale recalibration exponent in [0.0, 1.0] (strictly excludes xort3_g128; default: 0.0 OFF)",
    )
    p_po.set_defaults(func=_cmd_pack_omx)

    p_pcm = sub.add_parser(
        "patch-cold-meta",
        help="Zero-Viterbi exact-RMS meta scale patch for cold xort2_g128 experts in an existing oMX pack (fs-rw9e)",
    )
    p_pcm.add_argument("--packed-dir", required=True, help="Existing omx_xort_v1 packed checkpoint directory")
    p_pcm.add_argument("--bf16-source", required=True, help="Local BF16 source directory or HF repo ID (with --stream-hf-shards)")
    p_pcm.add_argument("--beta", type=float, default=1.0, help="Exact-RMS scale recalibration exponent in (0.0, 1.0] (default: 1.0)")
    p_pcm.add_argument("--cold-h-diag", default=None, help="Optional .npz/.safetensors diagonal or Hessian map (extracts diagonal with dead_floor_frac=0.10)")
    p_pcm.add_argument("--stream-hf-shards", action="store_true", help="Stream BF16 shards one at a time from --bf16-source")
    p_pcm.add_argument("--bf16-revision", default="main", help="HF git revision for --stream-hf-shards (default: main)")
    p_pcm.add_argument("--temp-parent", default=None, help="Optional parent directory for ephemeral streamed shards")
    p_pcm.add_argument("--expert-chunk", type=_min_int(1), default=8, help="Cold experts patched per bounded-RAM chunk (default: 8)")
    p_pcm.add_argument("--layers", default=None, help="Optional comma-separated layer indices to patch (default: all cold layers)")
    p_pcm.add_argument("--output", default=None, help="Optional separate output directory (default: patch in-place atomically)")
    p_pcm.add_argument("--dead-floor-frac", type=float, default=0.10, help="Dead-channel floor fraction for diagonal H weighting (default: 0.10)")
    p_pcm.add_argument("--max-scale-mult", type=float, default=2.0, help="Maximum per-group exact-RMS scale multiplier >= 1.0 (default: 2.0)")
    p_pcm.add_argument("--force", action="store_true", default=False, help="Overwrite existing exact-RMS patch even when parameters differ")
    p_pcm.set_defaults(func=_cmd_patch_cold_meta)

    p_pl = sub.add_parser(
        "pack-lattice",
        help="Pack Qwen4 MoE/dense layers into L5-R4/R5, E8-2b (wc1_c default)/3b, or XOR-Trellis safetensors",
    )
    _add_common_model_args(p_pl)
    p_pl.add_argument("--format", choices=("l5", "e8", "xort"), default="l5")
    p_pl.add_argument(
        "--l5-codec",
        choices=("l5_box_g64", "l5_d8_g128_4bpw", "l5_d8_g128_3bpw"),
        default="l5_box_g64",
        help="L5 lattice codec (l5_box_g64 default, l5_d8_g128_4bpw 4.0bpw D_8, l5_d8_g128_3bpw 3.0bpw D_8)",
    )
    p_pl.add_argument(
        "--xort-codec",
        choices=("xort_g128", "xort3_g128", "e8cw_1500_ufp8", "xort1_l8_ufp8"),
        default="xort_g128",
        help=(
            "XOR-Trellis / sub-2b codec when --format xort "
            "(xort_g128 2.25bpw default, xort3_g128 3.25bpw dense, e8cw_1500_ufp8 1.5625bpw, xort1_l8_ufp8 1.125bpw)"
        ),
    )
    p_pl.add_argument("--output", required=True, help="Output directory for packed weights + manifest")
    p_pl.add_argument("--box-bits", type=int, choices=(3, 4, 5), default=4, help="L5 box bits (4=R4 3.0bpw, 5=R5 4.0bpw)")
    p_pl.add_argument("--e8-bits", type=int, choices=(2, 3), default=2, help="E8 bit-width (2=wc1_c default, 3=E8-3b)")
    p_pl.add_argument("--compand-mode", choices=("auto", "wc1_c", "none"), default="auto", help="E8 companding mode (auto -> wc1_c for symmetric E8-2b)")
    p_pl.add_argument("--input-transform", choices=("fwht64", "fwht128", "rht4096", "none"), default="fwht64")
    p_pl.add_argument(
        "--dual-grid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable L5 dual-grid companding (default: enabled for R4/R5, disabled for R3; pass --no-dual-grid to disable)",
    )
    p_pl.add_argument("--h-diag-npz", default=None, help="Optional .npz mapping projection stems to diagonal H_ii curvature")
    p_pl.add_argument(
        "--hessian-map",
        default=None,
        help="Optional .safetensors or .npz mapping projection stems to full (K, K) Hessians H for Block-LDLQ(128)",
    )
    p_pl.add_argument(
        "--ldlq-direction",
        choices=("bwd", "fwd", "auto"),
        default=None,
        help="Optional Block-LDLQ(128) sweep direction override (bwd, fwd, auto; default: codec default)",
    )
    p_pl.add_argument(
        "--hessian-damp-frac",
        type=float,
        default=None,
        help="Block-LDLQ(128) alive-only ridge damping fraction of mean(diag(H)) (default: 0.10)",
    )
    p_pl.add_argument(
        "--hessian-min-tokens-mult",
        type=float,
        default=None,
        help="Minimum calibration token multiple of K required before inverting H (default: 2.0 -> N >= 2*K)",
    )
    p_pl.add_argument("--adaptive-fwht-gate", action="store_true", help="Auto-select zero-FWHT weighted CVP vs FWHT64 per projection")
    p_pl.add_argument("--use-esg", action="store_true", help="Apply SwiGLU ESG_d channel permutation when down_proj H_ii is given")
    p_pl.add_argument(
        "--lock-path",
        default=None,
        help="Optional exclusive flock path wrapped with post-lock swap telemetry (fs-7c1l)",
    )
    p_pl.add_argument(
        "--min-free-mem-gib",
        type=_parse_nonneg_float,
        default=None,
        help="Optional pre-load minimum available host UMA memory in GiB required before loading weights (0 disables)",
    )
    p_pl.set_defaults(func=_cmd_pack_lattice)

    p_bhs = sub.add_parser(
        "build-ple-hot-seed",
        help="Build a 16 KiB-aligned QW4HOT03 hot PLE boot sidecar (<= 22.02 MB strict, fs-l9sl)",
    )
    p_bhs.add_argument("--model", default=None, help="Local checkpoint directory or preset")
    p_bhs.add_argument("--download", action="store_true", help="Allow downloading missing model snapshot")
    p_bhs.add_argument("--ple-path", default=None, help="Optional PLE shard/sidecar override")
    bhs_src = p_bhs.add_mutually_exclusive_group(required=True)
    bhs_src.add_argument(
        "--hot-ids",
        default=None,
        help="Path to 1D NumPy .npy array of hot PLE row IDs (coldest-to-hottest by default)",
    )
    bhs_src.add_argument(
        "--corpus-dir",
        action="append",
        default=None,
        help="Corpus file or directory to stream-calibrate hot PLE row IDs (repeatable; mutually exclusive with --hot-ids)",
    )
    p_bhs.add_argument(
        "--hottest-first",
        action="store_true",
        help="Reverse --hot-ids input order when supplied hottest-to-coldest",
    )
    p_bhs.add_argument(
        "--max-tokens-per-domain",
        type=_min_int(1),
        default=None,
        help="Optional per-domain token cap when calibrating from --corpus-dir",
    )
    p_bhs.add_argument(
        "--no-chat-templates",
        action="store_true",
        help="Exclude Qwen4 chat/think/tool delimiter templates during --corpus-dir calibration",
    )
    p_bhs.add_argument(
        "--no-strip-bfcl-wrappers",
        action="store_true",
        help="Tokenize raw JSON/JSONL lines instead of stripping BFCL harness wrappers during --corpus-dir calibration",
    )
    p_bhs.add_argument(
        "--output",
        default=None,
        help="Output QW4HOT03 path (default: <model_dir>/ple_hot_seed_l{layer_idx}.qw4hot)",
    )
    p_bhs.add_argument("--layer-idx", type=_min_int(0), default=None, help="Target 0-based PLE layer index")
    p_bhs.add_argument("--block-rows", type=_min_int(1), default=8192, help="Rows per 16 KiB-aligned block (default: 8192)")
    p_bhs.add_argument("--max-rows", type=_min_int(1), default=261_947, help="Maximum hot rows to pack (default: 261947 -> <= 22.02 MB)")
    p_bhs.set_defaults(func=_cmd_build_ple_hot_seed)

    p_vi = sub.add_parser(
        "verify-invariants",
        help="Zero-GPU pure-CPU structural-invariant verifier for Qwen4 checkpoints (fs-l9sl)",
    )
    p_vi.add_argument(
        "--model",
        required=True,
        help="Checkpoint directory, preset (e.g. oQ4e, oQ3e), or cached Hugging Face repo ID to verify",
    )
    p_vi.add_argument(
        "--base-model",
        default=None,
        help="Optional base checkpoint directory, preset, or cached HF repo ID for MTP lineage & edit-mask checks",
    )
    p_vi.add_argument(
        "--secondary-base-model",
        default=None,
        help="Optional secondary base checkpoint directory, preset, or cached HF repo ID for naive blend detection",
    )
    p_vi.add_argument("--min-mtp-hc-bits", type=_min_int(1), default=8, help="Minimum MTP hyper-connection precision in bits (default: 8)")
    p_vi.add_argument("--require-mtp", action="store_true", help="Fail closed if checkpoint has no mtp.* tensors")
    p_vi.add_argument("--allow-stale-mtp", action="store_true", help="Allow unmodified base MTP weights even when trunk weights changed")
    p_vi.add_argument("--expected-modified-subsystems", default=None, help="Comma-separated subsystems required to differ vs --base-model (e.g. moe,attn)")
    p_vi.add_argument("--ple-sidecar", default=None, help="Optional external PLE sidecar path for byte accounting")
    p_vi.add_argument("--l5-dir", default=None, help="Optional L5 overlay directory")
    p_vi.add_argument("--xort-dir", default=None, help="Optional XORT overlay directory")
    p_vi.add_argument("--declared-resident-bytes", type=_min_int(0), default=None, help="Optional declared resident GPU byte count")
    p_vi.add_argument("--declared-mmap-bytes", type=_min_int(0), default=None, help="Optional declared CPU-mmap byte count")
    p_vi.add_argument("--declared-total-bytes", type=_min_int(0), default=None, help="Optional declared total payload byte count")
    p_vi.add_argument("--byte-tolerance", type=_min_int(0), default=0, help="Allowed byte accounting tolerance (default: 0)")
    p_vi.add_argument(
        "--allow-symlinks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Permit symlinked shards inside --model (auto-enabled when --model resolves from a preset/HF repo ID unless --no-allow-symlinks is passed)",
    )
    p_vi.add_argument(
        "--allow-base-symlinks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Permit symlinked shards inside --base-model / --secondary-base-model (auto-enabled when resolved from a preset/HF repo ID unless --no-allow-base-symlinks is passed)",
    )
    p_vi.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report (default output format)",
    )
    p_vi.set_defaults(func=_cmd_verify_invariants)

    p_ocr = sub.add_parser("ocr", help="Run Qwen4-35B-A3B 27L VLM OCR on one or more document images (fs-xtav)")
    _add_common_model_args(p_ocr)
    p_ocr.add_argument("images", nargs="+", help="Input image path(s)")
    p_ocr.add_argument("--prompt", default=None, help="Optional custom VLM OCR instruction prompt")
    p_ocr.add_argument("--max-tokens", type=int, default=2048)
    p_ocr.add_argument("--max-pixels", type=int, default=2_097_152)
    p_ocr.add_argument("--output", default=None, help="Optional output file path")
    p_ocr.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ocr.set_defaults(func=_cmd_ocr)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return _cmd_resolve_paths(args, parser)
    return int(args.func(args, parser))


if __name__ == "__main__":
    raise SystemExit(main())
