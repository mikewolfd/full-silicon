"""Pure-CPU regression tests for Lane BZ (`fs-ceit` A+B, `fs-o0x6` B, `fs-1sg9` A#3+C#4).

Covers (100% pure-CPU under `FAST_SILICON_CPU_ONLY=1`, 0 GPU locks):
1. `fs-ceit` Part A (`gateway.py`): `_qwen4_residency_flags` & `_estimate_qwen4_dir_approx_ram_gb`
   parity with `fast_qwen4.ple.should_use_ple_mmap("auto", ...)` across 16/24/36/48/64 GB hosts,
   compact (`modea_112h`) vs dense (`oQ4e-mtp`), interactive vs throughput profiles,
   `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, and zero-MLX bare import.
2. `fs-ceit` Part B (`fast_qwen4/cli.py`): `_cli_two_cap_bytes` & `_validate_ple_mmap_off_budget`
   honoring `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` when `host_ram_gib is None` while keeping the
   explicit `--ple-mmap off` `1.0 GB` reserve so `oQ4e-mtp` fits 48 GB Macs per O-06.
3. `fs-o0x6` Part B #1 (`rolling_server.py`): `Qwen4RollingSlotBackend` concurrent wave preserving
   co-waiting peers' session tags and `cache_control` pins on already-present `(False, pub_key, 0)`.
4. `fs-o0x6` Part B #2 (`rolling_server.py`): `Gemma4RollingSlotBackend.prefill_slots` &
   `GptOssRollingSlotBackend.prefill_slots` cleaning up `self._slots` and GPT-OSS `private_cache`
   on `BaseException` (0 zombie slots).
5. `fs-o0x6` Part B #3 & #4 (`idle_evict.py`, `anthropic_api.py`): multi-tree shared
   `PrefixDiskStore` live RAM-pin protection in both real `SubprocessIdleEngineManager` worker IPC
   and in-process `_release_unconsumed_disk_pre_pins`, plus malformed non-Mapping / string RPC
   fail-closed handling in `pin_session` & `unpin_if_unconsumed`.
6. `fs-o0x6` Part B #5 & #6 (`runtime_lessons.py`): `EngineMemoryLifecycle.close()` full governor
   tier/cooldown reset on re-entry and `_scale_held_b_slots` preserve-slots upscaling fix.
7. `fs-1sg9` Part A #3 (`rolling_server.py`): `Gemma4RollingSlotBackend._resolve_prefix_into_slots`
   `was_pinned` tracking + unconsumed pre-pin rollback on `cb_open`, unadmitted miss, and
   `extend_prefix_kv` `BaseException` while preserving pre-existing pins and intact disk chains.
8. `fs-1sg9` Part C #4 (`kev_mlx.py`): `KevMlxBackend.__init__` closing `EngineMemoryLifecycle` on
   `KeyboardInterrupt`, and `_prefill_state_with_prefix_tree` gating writes on `circuit_breaker_open`
   and `profile="off"` even on partial hits (`pos > 0`).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import types
from types import SimpleNamespace
from typing import Any
import weakref

import numpy as np
import pytest

from fast_shared import gateway as gw
from fast_shared.anthropic_api import (
    _pre_pin_tree_first_chunk,
    _release_unconsumed_disk_pre_pins,
)
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree, ROOT_KEY, chain_key
from fast_shared.rolling_server import (
    Gemma4RollingSlotBackend,
    GptOssRollingSlotBackend,
    PreparedStreamRequest,
    Qwen4RollingSlotBackend,
)
from fast_shared.runtime_lessons import (
    EngineMemoryLifecycle,
    HostMemorySnapshot,
    LiveMemoryGovernor,
    _scale_held_b_slots,
)


_GIB = 1024**3


def _qwen4_base_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "architectures": ["Qwen4ForConditionalGeneration"],
        "model_type": "qwen4",
        "quantization": {"bits": 4, "group_size": 64},
        "text_config": {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_experts": 256,
            "moe_intermediate_size": 512,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "mtp_num_hidden_layers": 1,
        },
    }
    cfg.update(overrides)
    return cfg


def _modea_112h_config() -> dict[str, Any]:
    return _qwen4_base_config(
        omx_xort={
            "format": "omx_xort_v1",
            "xort_L": 12,
            "hot_format": "affine_q4_g64",
            "n_hot_per_layer": [112] * 40,
        },
    )


def _write_sparse_safetensors(
    path: Path,
    tensors: dict[str, int],
    *,
    dtypes: dict[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, nbytes in tensors.items():
        dt = (dtypes or {}).get(name, "U8")
        header[name] = {
            "dtype": dt,
            "shape": [nbytes],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(hdr_bytes)))
        stream.write(hdr_bytes)
        stream.truncate(8 + len(hdr_bytes) + offset)


def _make_snapshot(
    *,
    host_gib: float = 48.0,
    avail_gb: float = 32.0,
    phys_gb: float = 4.0,
    pressure: str = "normal",
    swap_used_mib: float = 0.0,
) -> HostMemorySnapshot:
    host_b = int(host_gib * _GIB)
    avail_b = int(avail_gb * 1_000_000_000)
    phys_b = int(phys_gb * 1_000_000_000)
    pcode = 1 if pressure == "normal" else (2 if pressure == "warning" else 4)
    return HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_b,
        available_bytes=avail_b,
        healthy_bytes=avail_b,
        phys_footprint_bytes=phys_b,
        compressed_bytes=0,
        file_backed_bytes=avail_b // 2,
        inactive_bytes=avail_b // 4,
        file_cache_minimum_bytes=1 << 30,
        free_pages=avail_b // 16384,
        speculative_pages=0,
        external_pages=(avail_b // 2) // 16384,
        purgeable_pages=0,
        internal_pages=phys_b // 16384,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure,  # type: ignore[arg-type]
        pressure_code=pcode,
        uma_fraction=phys_b / float(host_b),
        host_headroom_fraction=avail_b / float(host_b),
        source="mach_host_statistics64",
        swap_used_mib=swap_used_mib,
    )


# ---------------------------------------------------------------------------
# Worker fixture helper for real SubprocessIdleEngineManager multi-tree IPC
# ---------------------------------------------------------------------------


class _SharedDiskMultiTreeWorkerEngine:
    """Pure-CPU dummy engine exposing TWO PrefixTrees sharing ONE PrefixDiskStore."""

    def __init__(self, *, disk_dir: str, chunk_tokens: int = 4) -> None:
        self.disk_store = PrefixDiskStore(
            disk_dir,
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            admission_min_hits=2,
            pin_session=False,
        )
        self.prefix_tree = PrefixTree(
            byte_budget=16 << 20,
            chunk_tokens=chunk_tokens,
            disk_store=self.disk_store,
            admission_min_hits=1,
        )
        self.tree_b = PrefixTree(
            byte_budget=16 << 20,
            chunk_tokens=chunk_tokens,
            disk_store=self.disk_store,
            admission_min_hits=1,
        )
        self._rolling_cache = {"secondary": SimpleNamespace(prefix_tree=self.tree_b)}

        # Seed key_ram_pinned ONLY in tree_b (live RAM pin, NOT spilled to disk -> has_intact_chain=False)
        toks_ram = [10, 11, 12, 13]
        k_ram = self.tree_b.insert(
            parent=None,
            tokens=toks_ram,
            depth=1,
            chunk=np.zeros((2, 2), dtype=np.float32),
            session_id="sess-b",
        )
        assert k_ram is not None
        outcome = self.tree_b.pin_key(
            k_ram,
            cache_control={"type": "ephemeral", "ttl": "1h"},
            session_id="sess-b",
        )
        assert outcome.admitted is True
        self.disk_store.pin_session(k_ram, pinned=True)

        # Seed key_orphan disk-pinned ONLY (NO RAM pin in either tree, NO intact disk chain)
        toks_orph = [20, 21, 22, 23]
        self.orphan_key = chain_key(ROOT_KEY, toks_orph)
        self.disk_store.pin_session(self.orphan_key, pinned=True)

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        return SimpleNamespace(
            items=[SimpleNamespace(text="ok", token_ids=[1], finish_reason="stop", prompt_tokens=1)],
            stats={},
        )

    def close(self) -> None:
        self.disk_store.close()


# ===========================================================================
# 1. `fs-ceit` Part A: gateway.py PLE residency sync with `fs-k096`
# ===========================================================================


def test_fs_ceit_gateway_ple_residency_parity_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gateway.py` agrees with `fast_qwen4.ple.should_use_ple_mmap` across hosts, packs & profiles."""
    from fast_qwen4 import ple as ple_mod

    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # 1. Config-only checkpoints: compact `modea_112h` vs dense `oQ4e-mtp`
    modea_dir = tmp_path / "modea_112h"
    modea_dir.mkdir()
    modea_cfg = _modea_112h_config()
    (modea_dir / "config.json").write_text(json.dumps(modea_cfg), encoding="utf-8")

    oq4e_dir = tmp_path / "oq4e_mtp"
    oq4e_dir.mkdir()
    oq4e_cfg = _qwen4_base_config()
    (oq4e_dir / "config.json").write_text(json.dumps(oq4e_cfg), encoding="utf-8")

    # 2. Header-backed sparse-safetensors checkpoints matching real byte sizes (Q4_g32 PLE triplet)
    modea_hdr_dir = tmp_path / "modea_112h_hdr"
    modea_hdr_dir.mkdir()
    (modea_hdr_dir / "config.json").write_text(json.dumps(modea_cfg), encoding="utf-8")
    _write_sparse_safetensors(
        modea_hdr_dir / "model.safetensors",
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": 15_920_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": 10_240_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": 1_280_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": 1_280_000_000,
            "mtp.layers.0.mlp.weight": 510_000_000,
        },
        dtypes={
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": "U32",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": "BF16",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": "BF16",
        },
    )

    oq4e_hdr_dir = tmp_path / "oq4e_hdr"
    oq4e_hdr_dir.mkdir()
    (oq4e_hdr_dir / "config.json").write_text(json.dumps(oq4e_cfg), encoding="utf-8")
    _write_sparse_safetensors(
        oq4e_hdr_dir / "model.safetensors",
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": 21_010_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": 10_240_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": 1_280_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": 1_280_000_000,
            "mtp.layers.0.mlp.weight": 510_000_000,
        },
        dtypes={
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": "U32",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": "BF16",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": "BF16",
        },
    )

    cases = [
        ("modea_cfg", modea_dir, modea_cfg, None),
        ("oq4e_cfg", oq4e_dir, oq4e_cfg, None),
        ("modea_hdr", modea_hdr_dir, modea_cfg, (15_920_000_000, 12_800_000_000, 510_000_000)),
        ("oq4e_hdr", oq4e_hdr_dir, oq4e_cfg, (21_010_000_000, 12_800_000_000, 510_000_000)),
    ]

    for host_gb in (16, 24, 36, 48, 64):
        monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda _g=host_gb: int(_g * _GIB))
        monkeypatch.setattr(ple_mod, "host_phys_memory_gib", lambda default=48.0, _g=host_gb: float(_g))
        for profile in ("interactive", "throughput"):
            for label, ckpt_dir, cfg, explicit_comp in cases:
                fkw = {"profile": profile}
                if explicit_comp is None:
                    loaded_cfg = gw._load_qwen4_config(ckpt_dir)
                    assert loaded_cfg is not None
                    (lv, _, me, rh, h4, _, bw) = gw._qwen4_non_ple_residency_flags(loaded_cfg, fkw)
                    comp = gw._estimate_qwen4_components_from_config(
                        loaded_cfg,
                        load_vision=lv,
                        mmap_emb=me,
                        resident_head=rh,
                        hi4_resident=h4,
                        bw_cfg=bw,
                        overlay=gw._load_qwen4_overlay_info(fkw),
                    )
                    assert comp is not None
                    w_b, p_b, m_b = comp
                else:
                    w_b, p_b, m_b = explicit_comp

                expected_mmap = ple_mod.should_use_ple_mmap(
                    "auto",
                    profile,
                    weights_bytes=w_b,
                    ple_bytes=p_b,
                    mtp_bytes=m_b,
                    check_live_uma=False,
                )
                gw_flags = gw._qwen4_residency_flags(
                    gw._load_qwen4_config(ckpt_dir) or cfg,
                    fkw,
                    weights_bytes=w_b,
                    ple_bytes=p_b,
                    mtp_bytes=m_b,
                )
                assert gw_flags[2] is expected_mmap, (
                    f"flag drift on host={host_gb}GB profile={profile} case={label}"
                )

                est_auto = gw._estimate_qwen4_dir_approx_ram_gb(ckpt_dir, fkw)
                est_expected = gw._estimate_qwen4_dir_approx_ram_gb(
                    ckpt_dir, {**fkw, "ple_mmap": expected_mmap}
                )
                assert est_auto is not None and est_expected is not None
                assert est_auto == est_expected, (
                    f"RAM drift on host={host_gb}GB profile={profile} case={label}: "
                    f"auto={est_auto} vs expected={est_expected}"
                )

    # Specific `fs-ceit` receipt assertions:
    # (a) 48 GB + compact modea_112h -> resident PLE (~28.22 GiB vs 16.30 GiB mmap, +11.92 GiB)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: int(48 * _GIB))
    est_48_modea_auto = gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"profile": "interactive"})
    est_48_modea_mmap = gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"profile": "interactive", "ple_mmap": "on"})
    est_48_modea_res = gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"profile": "interactive", "ple_mmap": "off"})
    assert est_48_modea_auto == est_48_modea_res
    assert est_48_modea_auto is not None and est_48_modea_mmap is not None
    assert (est_48_modea_auto - est_48_modea_mmap) == pytest.approx(11.92, abs=0.05)

    # (b) 48 GB + FAST_WORKER_SAFE_WIRED_LIMIT_BYTES=20GB -> flips compact modea_112h back to mmap!
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", "20000000000")
    est_48_capped = gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"profile": "interactive"})
    assert est_48_capped == est_48_modea_mmap

    # (c) 64 GB + interactive + oQ4e-mtp (without tighter worker cap) -> resident PLE!
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: int(64 * _GIB))
    est_64_oq4e_auto = gw._estimate_qwen4_dir_approx_ram_gb(oq4e_hdr_dir, {"profile": "interactive"})
    est_64_oq4e_res = gw._estimate_qwen4_dir_approx_ram_gb(oq4e_hdr_dir, {"profile": "interactive", "ple_mmap": False})
    assert est_64_oq4e_auto == est_64_oq4e_res

    # (d) Explicit `ple_mmap="on"/True` and `"off"/False` + non-bool `ple_mmap=0` deterministic checks
    assert gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"ple_mmap": "on"}) == est_48_modea_mmap
    assert gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"ple_mmap": True}) == est_48_modea_mmap
    assert gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"ple_mmap": "off"}) == est_48_modea_res
    assert gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"ple_mmap": False}) == est_48_modea_res
    assert gw._estimate_qwen4_dir_approx_ram_gb(modea_hdr_dir, {"ple_mmap": 0}) == est_48_modea_mmap

    # (e) Zero MLX / fast_qwen4 eager import in a fresh subprocess
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in sorted((repo_root / "packages").glob("*/src")))
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env.pop("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", None)
    code = (
        "import sys; from fast_shared import gateway; "
        f"est = gateway.estimate_qwen4_approx_ram_gb({{'model_dir': {str(modea_hdr_dir)!r}}}); "
        "assert est > 15.0; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules and 'fast_qwen4' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr


# ===========================================================================
# 2. `fs-ceit` Part B: fast_qwen4.cli honors FAST_WORKER_SAFE_WIRED_LIMIT_BYTES
# ===========================================================================


def test_fs_ceit_cli_ple_mmap_off_honors_worker_wired_limit_and_1gb_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_cli_two_cap_bytes` & `_validate_ple_mmap_off_budget` honor env cap while keeping 1.0 GB reserve."""
    from fast_qwen4 import cli as cli_mod
    from fast_qwen4 import ple as ple_mod
    from fast_shared import hw_check as hw_mod

    assert cli_mod._PLE_RESIDENT_RESERVE_BYTES == 1_000_000_000

    monkeypatch.setattr(hw_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)
    monkeypatch.setattr(ple_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)
    monkeypatch.delenv("FAST_QWEN4_FORCE_PLE_RESIDENT", raising=False)
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # (a) 48 GB host, no worker cap: matches ple_two_cap_bytes() and admits oQ4e-mtp (34.32 + 1.0 <= 37.44 GB)
    assert cli_mod._cli_two_cap_bytes() == ple_mod.ple_two_cap_bytes()[0] == 37_440_000_000
    cli_mod._validate_ple_mmap_off_budget(
        None,
        host_ram_gib=None,
        weights_bytes=21_010_000_000,
        mtp_bytes=510_000_000,
        ple_bytes=12_800_000_000,
    )

    # (b) 48 GB host, FAST_WORKER_SAFE_WIRED_LIMIT_BYTES=20 GB: rejects 15.92 + 12.80 + 1.0 > 20.00 GB!
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", "20000000000")
    assert cli_mod._cli_two_cap_bytes() == ple_mod.ple_two_cap_bytes()[0] == 20_000_000_000
    with pytest.raises(ValueError, match="Two-Cap"):
        cli_mod._validate_ple_mmap_off_budget(
            None,
            host_ram_gib=None,
            weights_bytes=15_920_000_000,
            ple_bytes=12_800_000_000,
        )

    # Explicit force=True bypasses the guard cleanly
    cli_mod._validate_ple_mmap_off_budget(
        None,
        host_ram_gib=None,
        weights_bytes=15_920_000_000,
        ple_bytes=12_800_000_000,
        force=True,
    )

    # Explicit synthetic host_ram_gib=48.0 ignores env cap unless respect_env=True (matching ple_two_cap_bytes)
    assert cli_mod._cli_two_cap_bytes(48.0) == ple_mod.ple_two_cap_bytes(48.0)[0] == 37_440_000_000
    assert cli_mod._cli_two_cap_bytes(48.0, respect_env=True) == 20_000_000_000
    cli_mod._validate_ple_mmap_off_budget(
        None,
        host_ram_gib=48.0,
        weights_bytes=15_920_000_000,
        ple_bytes=12_800_000_000,
    )
    with pytest.raises(ValueError, match="Two-Cap"):
        cli_mod._validate_ple_mmap_off_budget(
            None,
            host_ram_gib=48.0,
            weights_bytes=15_920_000_000,
            ple_bytes=12_800_000_000,
            respect_env=True,
        )

    # (c) Zero eager MLX import on `fast_qwen4.cli`
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in sorted((repo_root / "packages").glob("*/src")))
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["FAST_WORKER_SAFE_WIRED_LIMIT_BYTES"] = "20000000000"
    code = (
        "import sys, fast_qwen4.cli as c; "
        "assert c._cli_two_cap_bytes() == 20_000_000_000; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr


# ===========================================================================
# 3. `fs-o0x6` Part B #1: Qwen4RollingSlotBackend concurrent wave peer tags/pins
# ===========================================================================


def test_fs_o0x6_qwen4_rolling_concurrent_wave_preserves_peer_session_tags_and_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When concurrent wave already published `k1` (`ok_pub=False, pub_key=k1`), peer tags & pins survive."""
    ptree = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, admission_min_hits=1)
    shared_toks = [101, 102, 103, 104, 105]
    k1 = chain_key(ROOT_KEY, shared_toks[:4])

    class _FakeMx:
        int32 = np.int32

        @staticmethod
        def array(x: Any, dtype: Any = None) -> np.ndarray:
            return np.asarray(x, dtype=dtype or np.int32)

        @staticmethod
        def eval(*_args: Any) -> None:
            return None

        @staticmethod
        def contiguous(arr: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(arr)

        @staticmethod
        def concatenate(arrs: list[np.ndarray], axis: int = 0) -> np.ndarray:
            return np.concatenate(arrs, axis=axis)

    class _FakeModel:
        supports_prefix_cache = True

        def forward_streams(
            self,
            toks: np.ndarray,
            _cache: Any,
            *,
            slot_ids: Any = None,
            valid_lengths: Any = None,
            **_kw: Any,
        ) -> np.ndarray:
            b, t = toks.shape
            return np.zeros((b, t, 4), dtype=np.float32)

    class _FakeEngine:
        supports_prefix_cache = True
        prefix_tree = ptree
        prefix_disk_store = None
        model = _FakeModel()

    class _FakeCache:
        _is_numpy_mock = False
        qsa = None

        def reset_slots(self, _sids: Any) -> None:
            return None

    # Fake `fast_qwen4.rolling` hook simulating concurrent wave `sess-C` publishing `k1` mid-prefill
    # so `publish_qwen4_prefix_snapshot` tags Slot 0 (`sess-A`) and returns `(False, k1, 0)`.
    def _fake_publish(
        _model: Any,
        _cache: Any,
        _sid: int,
        _row_c: Any,
        *,
        prefix_tree: PrefixTree,
        tokens: list[int],
        target_len: int,
        session_id: str | None = None,
        **_kw: Any,
    ) -> tuple[bool, str | None, int]:
        # Simulate concurrent `sess-C` winning the publish race first:
        ins_k = prefix_tree.insert(
            parent=None,
            tokens=tokens[:4],
            depth=1,
            chunk=np.zeros((2, 2), dtype=np.float32),
            session_id="sess-C",
        )
        assert ins_k == k1
        prefix_tree.attach_snapshot(k1, {"s": np.zeros((1,), dtype=np.float32)})
        if session_id is not None:
            prefix_tree.tag_key_session(k1, session_id)
        return False, k1, 0

    fake_rolling_mod = types.ModuleType("fast_qwen4.rolling")
    fake_rolling_mod.matches_qwen4_prefix_snapshot_format = lambda *_a, **_kw: True  # type: ignore[attr-defined]
    fake_rolling_mod.publish_qwen4_prefix_snapshot = _fake_publish  # type: ignore[attr-defined]
    fake_rolling_mod.restore_qwen4_prefix_snapshot = lambda *_a, **_kw: None  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=_FakeMx))
    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMx)
    monkeypatch.setitem(sys.modules, "fast_qwen4.rolling", fake_rolling_mod)

    backend = object.__new__(Qwen4RollingSlotBackend)
    backend.engine = _FakeEngine()
    backend.model = backend.engine.model
    backend._use_prefix_tree = True
    backend._prefix_tree = ptree
    backend._slots = {}
    backend.prefix_hits_total = 0
    backend.prefix_misses_total = 0
    backend.prefix_reused_tokens_total = 0
    backend.prefix_published_total = 0
    backend.prefix_inserted_chunks_total = 0
    backend.prefix_publish_rejected_total = 0
    backend._can_use_prefix_tree = lambda _c: True  # type: ignore[method-assign]
    backend._reset_cache_slots = lambda _sids: None  # type: ignore[method-assign]
    backend._resolve_prefill_chunk_size = lambda _ml: 4  # type: ignore[method-assign]
    backend._ensure_sparse_wave = lambda *_a, **_kw: False  # type: ignore[method-assign]
    backend._forward_streams_accepts_sparse_already_mapped = lambda: False  # type: ignore[method-assign]

    req_a = PreparedStreamRequest(
        prompt_ids=list(shared_toks),
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        seed=1,
        prompt_tokens=len(shared_toks),
        extra={"session_id": "sess-A"},
    )
    req_b = PreparedStreamRequest(
        prompt_ids=list(shared_toks),
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        seed=2,
        prompt_tokens=len(shared_toks),
        extra={"session_id": "sess-B", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
    )
    backend._slots[0] = SimpleNamespace(reused_tokens=0)
    backend._slots[1] = SimpleNamespace(reused_tokens=0)

    consumed: set[str] = set()
    backend._run_qwen4_prefill_wave(
        _FakeCache(),
        [(0, req_a), (1, req_b)],
        [0, 1],
        wave_added_pins=[],
        consumed_fkeys=consumed,
    )

    assert k1 in consumed
    assert backend.prefix_published_total == 0
    assert backend.prefix_inserted_chunks_total == 0
    assert backend.prefix_publish_rejected_total == 0
    assert k1 in ptree.pinned_keys
    assert "sess-B" in ptree._nodes[k1].sessions

    # Releasing sess-C and sess-A with evict=True MUST keep k1 alive for active peer sess-B!
    ptree.release_session("sess-C", evict=True)
    ptree.release_session("sess-A", evict=True)
    assert k1 in ptree._nodes
    assert k1 in ptree.pinned_keys

    # Conversely, an actual publish rejection `(False, None, 0)` increments rejected counter & skips peers
    ptree2 = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, admission_min_hits=1)
    backend._prefix_tree = ptree2
    backend.engine.prefix_tree = ptree2
    fake_rolling_mod.publish_qwen4_prefix_snapshot = lambda *_a, **_kw: (False, None, 0)  # type: ignore[attr-defined]
    consumed2: set[str] = set()
    backend._run_qwen4_prefill_wave(
        _FakeCache(),
        [(0, req_a), (1, req_b)],
        [0, 1],
        wave_added_pins=[],
        consumed_fkeys=consumed2,
    )
    assert backend.prefix_publish_rejected_total == 1
    assert k1 not in consumed2
    assert ptree2.pinned_keys == ()


# ===========================================================================
# 4. `fs-o0x6` Part B #2: Gemma4 & GPT-OSS prefill_slots zombie/cache rollback
# ===========================================================================


def test_fs_o0x6_gemma4_and_gptoss_prefill_slots_rollback_zombies_and_private_cache() -> None:
    """Failed `prefill_slots` leaves 0 zombie `_slots` and releases partial GPT-OSS `private_cache`."""
    # (a) Gemma4RollingSlotBackend.prefill_slots failure (RuntimeError and KeyboardInterrupt)
    for exc_cls in (RuntimeError, KeyboardInterrupt):
        g_backend = object.__new__(Gemma4RollingSlotBackend)
        g_backend._slots = {}
        g_backend._decode_ids = lambda ids: ""  # type: ignore[method-assign]
        g_backend._ensure_slot_cache = lambda _n: {"layers": [{"v": np.zeros((2, 16, 4), dtype=np.float32)}]}  # type: ignore[method-assign]
        g_backend._resolve_prefix_into_slots = lambda _a, _c: ({}, {})  # type: ignore[method-assign]

        def _boom_gemma(*_a: Any, _exc: type[BaseException] = exc_cls, **_kw: Any) -> Any:
            raise _exc("gemma prefill boom")

        g_backend.model = SimpleNamespace(prefill_slots_lazy_lg=_boom_gemma)
        reqs = [
            (0, PreparedStreamRequest([1, 2, 3], 4, 0.0, 1.0, 1, 3)),
            (1, PreparedStreamRequest([4, 5, 6], 4, 0.0, 1.0, 2, 3)),
        ]
        with pytest.raises(exc_cls, match="gemma prefill boom"):
            g_backend.prefill_slots(reqs)
        assert g_backend._slots == {}

    # (b) GptOssRollingSlotBackend.prefill_slots: slot 0 succeeds, slot 1 fails -> 0 zombies & cache freed!
    class _TrackedCache:
        def __init__(self, slot_tag: int) -> None:
            self.slot_tag = slot_tag
            self.closed = False

        def close(self) -> None:
            self.closed = True

    for exc_cls in (MemoryError, KeyboardInterrupt):
        created_caches: list[_TrackedCache] = []
        weak_refs: list[weakref.ref[_TrackedCache]] = []
        call_n = [0]

        def _make_cache(_n: int) -> _TrackedCache:
            c = _TrackedCache(len(created_caches))
            created_caches.append(c)
            weak_refs.append(weakref.ref(c))
            return c

        def _forward_b1(_suf: list[int], _pc: Any, _exc: type[BaseException] = exc_cls) -> np.ndarray:
            call_n[0] += 1
            if call_n[0] == 2:
                raise _exc("gptoss slot1 boom")
            return np.zeros((1, 8), dtype=np.float32)

        gpt_backend = object.__new__(GptOssRollingSlotBackend)
        gpt_backend._slots = {}
        gpt_backend._batch_cache = None
        gpt_backend._batch_slot_ids = []
        gpt_backend._use_prefix_tree = False
        gpt_backend._cap = 64
        gpt_backend.engine = SimpleNamespace(supports_prefix_cache=False, prefix_tree=None)
        gpt_backend.model = SimpleNamespace(supports_prefix_cache=False, make_b1_cache=_make_cache)
        gpt_backend._decode_ids = lambda ids: ""  # type: ignore[method-assign]
        gpt_backend._call_forward_b1 = _forward_b1  # type: ignore[method-assign]
        gpt_backend._sample_single = lambda *_a, **_kw: SimpleNamespace(done=False)  # type: ignore[method-assign]

        reqs = [
            (0, PreparedStreamRequest([1, 2, 3], 4, 0.0, 1.0, 1, 3)),
            (1, PreparedStreamRequest([4, 5, 6], 4, 0.0, 1.0, 2, 3)),
        ]
        with pytest.raises(exc_cls, match="gptoss slot1 boom"):
            gpt_backend.prefill_slots(reqs)

        assert gpt_backend._slots == {}
        assert len(created_caches) == 2
        assert all(c.closed for c in created_caches)
        created_caches.clear()
        gc.collect()
        assert all(ref() is None for ref in weak_refs)


# ===========================================================================
# 5. `fs-o0x6` Part B #3 & #4: shared PrefixDiskStore unpin & malformed RPC
# ===========================================================================


def test_fs_o0x6_shared_disk_store_multi_tree_worker_and_inproc_unpin(tmp_path: Path) -> None:
    """Multi-tree shared `PrefixDiskStore` preserves sibling RAM pins in-process AND over real worker IPC."""
    # (a) In-process `_release_unconsumed_disk_pre_pins` + `_pre_pin_tree_first_chunk`
    inproc_dir = tmp_path / "inproc_disk"
    ds = PrefixDiskStore(
        inproc_dir,
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        tree_a = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1)
        tree_b = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1)

        toks = [1, 2, 3, 4]
        fk = chain_key(ROOT_KEY, toks)

        # Simulate pre-pin across both trees sharing `ds` when unpinned initially:
        added_pins: list[tuple[Any, str]] = []
        _pre_pin_tree_first_chunk(tree_a, fk, added_pins)
        _pre_pin_tree_first_chunk(tree_b, fk, added_pins)
        assert len(added_pins) == 2
        assert ds.is_pinned(fk) is True

        # Now `tree_b` inserts and RAM-pins `fk` (NOT spilled to disk -> has_intact_chain == False)
        ins_k = tree_b.insert(
            parent=None,
            tokens=toks,
            depth=1,
            chunk=np.zeros((2, 2), dtype=np.float32),
            session_id="sess-b",
        )
        assert ins_k == fk
        assert tree_b.pin_key(fk, cache_control={"type": "ephemeral"}, session_id="sess-b").admitted is True
        assert ds.has_intact_chain_for_first_chunk(fk) is False

        # Releasing pre-pins with BOTH trees (or with only tree_a + sibling_trees) MUST preserve disk pin!
        _release_unconsumed_disk_pre_pins(added_pins)
        assert ds.is_pinned(fk) is True
        _release_unconsumed_disk_pre_pins([(tree_a, fk)], sibling_trees=[tree_a, tree_b])
        assert ds.is_pinned(fk) is True

        # Once `tree_b` drops its RAM pin, releasing pre-pins cleanly unpins `ds`!
        tree_b.clear()
        ds.pin_session(fk, pinned=True)
        _release_unconsumed_disk_pre_pins([(tree_a, fk), (tree_b, fk)])
        assert ds.is_pinned(fk) is False
    finally:
        ds.close()

    # (b) Real SubprocessIdleEngineManager worker IPC with 2 PrefixTrees sharing 1 PrefixDiskStore
    worker_disk = tmp_path / "worker_disk"
    fk_ram = chain_key(ROOT_KEY, [10, 11, 12, 13])
    fk_orphan = chain_key(ROOT_KEY, [20, 21, 22, 23])

    test_dir = str(Path(__file__).resolve().parent)
    prev_pp = os.environ.get("PYTHONPATH", "")
    worker_pp = f"{test_dir}{os.pathsep}{prev_pp}" if prev_pp else test_dir
    mgr = SubprocessIdleEngineManager(
        f"{__name__}:_SharedDiskMultiTreeWorkerEngine",
        factory_kwargs={"disk_dir": str(worker_disk), "chunk_tokens": 4},
        idle_unload_sec=60.0,
        startup_timeout_sec=30.0,
        env={"PYTHONPATH": worker_pp},
    )
    try:
        # Force live worker startup via one lightweight generate_batch call
        mgr.generate_batch([[{"role": "user", "content": "hi"}]])

        st_before = mgr.disk_pin_state(fk_ram)
        assert st_before is not None
        assert st_before["is_pinned"] is True
        assert st_before["has_intact_chain"] is False
        assert st_before["has_disk_store"] is True

        # `tree_a` has no RAM pin, but `tree_b` shares `ds` and holds a live RAM pin -> MUST NOT unpin!
        assert mgr.unpin_if_unconsumed(fk_ram) is False
        st_after = mgr.disk_pin_state(fk_ram)
        assert st_after is not None and st_after["is_pinned"] is True

        # Unconsumed orphan pin (no RAM pin in either tree, no intact chain) -> cleanly unpinned!
        st_orph_before = mgr.disk_pin_state(fk_orphan)
        assert st_orph_before is not None and st_orph_before["is_pinned"] is True
        assert mgr.unpin_if_unconsumed(fk_orphan) is True
        st_orph_after = mgr.disk_pin_state(fk_orphan)
        assert st_orph_after is not None and st_orph_after["is_pinned"] is False
    finally:
        mgr.close()


def test_fs_o0x6_subprocess_manager_malformed_rpc_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`pin_session` & `unpin_if_unconsumed` fail closed on non-Mapping & non-bool RPC responses."""
    mgr = SubprocessIdleEngineManager("builtins:object", idle_unload_sec=60.0)
    try:
        fake_handle = object()
        monkeypatch.setattr(mgr, "_acquire_live_worker_lease_if_ready", lambda **_kw: fake_handle)
        monkeypatch.setattr(mgr, "_release_worker_lease", lambda *_a, **_kw: None)

        # (a) Non-Mapping responses must NOT raise AttributeError or poison `_has_disk_store_hint`
        for bad_res in (None, "bad", ["list"], 123):
            monkeypatch.setattr(mgr, "_run_rpc_on_handle", lambda *_a, _r=bad_res, **_kw: _r)
            assert mgr.pin_session("k1", pinned=True) is False
            assert mgr.unpin_if_unconsumed("k1") is False
            assert mgr._has_disk_store_hint is None

        # (b) String `"false"` must NOT coerce `bool("false") -> True`!
        monkeypatch.setattr(
            mgr,
            "_run_rpc_on_handle",
            lambda *_a, **_kw: {"has_disk_store": "false", "pinned": "false", "unpinned": "false"},
        )
        assert mgr.pin_session("k1", pinned=True) is False
        assert mgr.unpin_if_unconsumed("k1") is False
        assert mgr._has_disk_store_hint is None

        # (c) Valid bool fields update `_has_disk_store_hint` and return bool cleanly
        monkeypatch.setattr(
            mgr,
            "_run_rpc_on_handle",
            lambda *_a, **_kw: {"has_disk_store": True, "pinned": True, "unpinned": True},
        )
        assert mgr.pin_session("k1", pinned=True) is True
        assert mgr._has_disk_store_hint is True
        assert mgr.unpin_if_unconsumed("k1") is True

        monkeypatch.setattr(
            mgr,
            "_run_rpc_on_handle",
            lambda *_a, **_kw: {"has_disk_store": False, "pinned": False, "unpinned": False},
        )
        assert mgr.pin_session("k1", pinned=False) is False
        assert mgr._has_disk_store_hint is False
        assert mgr.unpin_if_unconsumed("k1") is False
    finally:
        mgr.close()


# ===========================================================================
# 6. `fs-o0x6` Part B #5 & #6: EngineMemoryLifecycle.close() & _scale_held_b_slots
# ===========================================================================


def test_fs_o0x6_lifecycle_close_resets_governor_tier_and_scale_held_b_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`EngineMemoryLifecycle.close()` resets all governor throttle state; `_scale_held_b_slots` preserves slots."""
    from fast_shared import bench as bench_mod
    from fast_shared import embeddings as emb_mod

    monkeypatch.setattr(emb_mod, "set_mlx_cache_limit", lambda mb, **_kw: int(mb) << 20)
    monkeypatch.setattr(bench_mod, "clear_mlx_arena", lambda *_a, **_kw: None)

    shed_calls_1: list[int] = []
    shed_calls_2: list[int] = []

    fake_mx_state = {"cache": 512 << 20, "clears": 0}

    class _FakeMx:
        @staticmethod
        def set_cache_limit(val: int) -> int:
            prev = fake_mx_state["cache"]
            fake_mx_state["cache"] = int(val)
            return prev

        @staticmethod
        def clear_cache() -> None:
            fake_mx_state["clears"] += 1

    lc = EngineMemoryLifecycle(
        cache_limit_bytes=256 << 20,
        apply_wired_limit=False,
        mx_mod=_FakeMx,
    )
    lc.enter()
    lc.register_shed_callback(lambda: shed_calls_1.append(1))

    # Drive lifecycle into critical tier (sets _active_tier, _last_shed_applied_tier, cooldown timers, etc.)
    snap_crit = _make_snapshot(host_gib=48.0, avail_gb=1.0, phys_gb=40.0, pressure="critical")
    ad_crit = lc.adapt(8, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_crit)
    assert ad_crit.throttle_tier == "critical"
    assert ad_crit.b_slots == 2
    assert shed_calls_1 == [1]
    assert lc.governor._last_shed_applied_tier == "critical"

    # Close MUST reset all governor tier / cooldown / hysteresis state cleanly!
    lc.close()
    gov = lc.governor
    assert gov._active_tier == "none"
    assert gov._last_adaptation is None
    assert gov._clean_streak == 0
    assert gov._last_applied_tier == "none"
    assert gov._last_shed_applied_tier == "none"
    assert gov._last_snapshot is None
    assert gov._last_poll_mono == -1e9
    assert gov._last_applied_poll_epoch == -1
    assert gov._last_shed_mono == -1e9
    assert gov._last_clear_mono == -1e9

    # Re-enter: first clean adapt(8) MUST start cleanly at ('none', 8, 'healthy')!
    lc.enter()
    lc.register_shed_callback(lambda: shed_calls_2.append(1))
    snap_healthy = _make_snapshot(host_gib=48.0, avail_gb=32.0, phys_gb=4.0, pressure="normal")
    ad_clean = lc.adapt(8, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_healthy)
    assert (ad_clean.throttle_tier, ad_clean.b_slots, ad_clean.reason) == ("none", 8, "healthy")

    # Next critical pressure MUST NOT be suppressed by stale `_last_shed_applied_tier='critical'` or cooldown!
    ad_crit2 = lc.adapt(8, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_crit)
    assert ad_crit2.throttle_tier == "critical"
    assert shed_calls_2 == [1]
    lc.close()

    # `_scale_held_b_slots`: preserve-slots hold at b0=16 after b0=4 must NOT clamp down to 4!
    assert _scale_held_b_slots(16, 1, "mild", 4, "hysteresis_hold:os_warning_trim_cache_preserve_slots") == 16
    assert _scale_held_b_slots(16, 1, "mild", 4, "os_warning_trim_cache_preserve_slots") == 16
    assert (
        _scale_held_b_slots(
            8, 1, "mild", 16, "hysteresis_hold:hysteresis_hold:os_warning_trim_cache_preserve_slots"
        )
        == 8
    )
    # Non-preserve mild, warn, and critical clamps remain intact
    assert _scale_held_b_slots(8, 1, "mild", 12, "approaching_uma_or_filecache_min") == 6
    assert _scale_held_b_slots(8, 1, "mild", 12, "hysteresis_hold:approaching_uma_or_filecache_min") == 6
    assert _scale_held_b_slots(16, 1, "mild", 4, "hysteresis_hold:approaching_uma_or_filecache_min") == 4
    assert _scale_held_b_slots(16, 1, "warn", 4, "hysteresis_hold:two_cap_ceiling_exceeded") == 4
    assert _scale_held_b_slots(16, 1, "critical", 4, "hysteresis_hold:critical_pressure_or_uma_ceiling") == 4


# ===========================================================================
# 7. `fs-1sg9` Part A #3: Gemma4RollingSlotBackend pre-pin rollback
# ===========================================================================


def test_fs_1sg9_gemma4_rolling_pre_pin_rollback_and_preservation(tmp_path: Path) -> None:
    """Gemma4 `_resolve_prefix_into_slots` rolls back unconsumed pre-pins while preserving prior/intact pins."""
    ds = PrefixDiskStore(
        tmp_path / "gemma_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        ptree = PrefixTree(
            byte_budget=16 << 20,
            chunk_tokens=4,
            disk_store=ds,
            admission_min_hits=1,
            circuit_breaker_min_lookups=2,
            min_hit_rate=0.5,
        )

        def _make_backend(extend_fn: Any) -> Gemma4RollingSlotBackend:
            be = object.__new__(Gemma4RollingSlotBackend)
            be.engine = SimpleNamespace(
                supports_prefix_cache=True,
                prefix_tree=ptree,
                prefix_disk_store=ds,
            )
            be._use_prefix_tree = True
            be.model = SimpleNamespace(
                supports_prefix_cache=True,
                first_kv_shared=1,
                _prefill_early14_slot_groups=lambda *_a, **_kw: None,
                extend_prefix_kv=extend_fn,
            )
            be._scatter_pkv_into_slot = lambda *_a, **_kw: None  # type: ignore[method-assign]
            be._build_pkv_from_chunks = lambda chunks, reused, _nl: {"l_sys": reused}  # type: ignore[method-assign]
            be.prefix_hits_total = 0
            be.prefix_misses_total = 0
            be.prefix_reused_tokens_total = 0
            be.prefix_inserted_chunks_total = 0
            return be

        dummy_cache = {"layers": [{"k": np.zeros((1, 16, 4), dtype=np.float32), "v": np.zeros((1, 16, 4), dtype=np.float32)}]}

        # (a) circuit_breaker_open on cold miss -> newly added pre-pin rolled back!
        for i in range(4):
            ptree.record(ptree.match([900 + i, 901, 902, 903], limit=4), restored=False)
        assert ptree.circuit_breaker_open is True

        toks_cb = [11, 12, 13, 14, 15]
        fk_cb = chain_key(ROOT_KEY, toks_cb[:4])
        req_cb = PreparedStreamRequest(toks_cb, 4, 0.0, 1.0, 1, len(toks_cb), extra={"pin_session": True})
        be_cb = _make_backend(lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not extend")))
        be_cb._resolve_prefix_into_slots([(0, req_cb)], dummy_cache)
        assert ds.is_pinned(fk_cb) is False

        # (b) Pre-existing pin on cb_open -> preserved (`was_pinned=True`)!
        toks_pre = [21, 22, 23, 24, 25]
        fk_pre = chain_key(ROOT_KEY, toks_pre[:4])
        ds.pin_session(fk_pre, pinned=True)
        req_pre = PreparedStreamRequest(toks_pre, 4, 0.0, 1.0, 1, len(toks_pre), extra={"pin_session": True})
        be_cb._resolve_prefix_into_slots([(0, req_pre)], dummy_cache)
        assert ds.is_pinned(fk_pre) is True

        # Reset circuit breaker for extend OOM & happy-path checks
        ptree.reset_circuit_breaker()
        assert ptree.circuit_breaker_open is False

        # (c) `extend_prefix_kv` raises MemoryError / KeyboardInterrupt -> newly added pre-pin rolled back!
        for idx, exc_cls in enumerate((MemoryError, KeyboardInterrupt)):
            toks_oom = [30 + idx * 10, 31, 32, 33, 34]
            fk_oom = chain_key(ROOT_KEY, toks_oom[:4])
            req_oom = PreparedStreamRequest(
                toks_oom, 4, 0.0, 1.0, 1, len(toks_oom), extra={"pin_session": True}
            )

            def _raise_extend(*_a: Any, _exc: type[BaseException] = exc_cls, **_kw: Any) -> Any:
                raise _exc("extend boom")

            be_oom = _make_backend(_raise_extend)
            with pytest.raises(exc_cls, match="extend boom"):
                be_oom._resolve_prefix_into_slots([(0, req_oom)], dummy_cache)
            assert ds.is_pinned(fk_oom) is False

        # (c2) Unadmitted cold miss (e.g., admit_prefix returns False) -> newly added pre-pin rolled back!
        ptree.reset_circuit_breaker()
        toks_unadm = [61, 62, 63, 64, 65]
        fk_unadm = chain_key(ROOT_KEY, toks_unadm[:4])
        req_unadm = PreparedStreamRequest(
            toks_unadm, 4, 0.0, 1.0, 1, len(toks_unadm), extra={"pin_session": True}
        )
        orig_admit = ptree.admit_prefix
        ptree.admit_prefix = lambda *_a, **_kw: False  # type: ignore[method-assign]
        try:
            be_cb._resolve_prefix_into_slots([(0, req_unadm)], dummy_cache)
        finally:
            ptree.admit_prefix = orig_admit  # type: ignore[method-assign]
        assert ds.is_pinned(fk_unadm) is False

        # (d) Happy path: `extend_prefix_kv` publishes chunk -> pre-pin is consumed and preserved!
        ptree.reset_circuit_breaker()
        toks_ok = [71, 72, 73, 74, 75]
        fk_ok = chain_key(ROOT_KEY, toks_ok[:4])
        req_ok = PreparedStreamRequest(toks_ok, 4, 0.0, 1.0, 1, len(toks_ok), extra={"pin_session": True})

        def _ok_extend(ids: list[int], *, on_chunk: Any, chunk_sz: int, **_kw: Any) -> dict[str, Any]:
            k_arr = [np.zeros((len(ids), 2), dtype=np.float32)]
            v_arr = [np.zeros((len(ids), 2), dtype=np.float32)]
            on_chunk(0, chunk_sz, k_arr, v_arr)
            return {"l_sys": len(ids)}

        be_ok = _make_backend(_ok_extend)
        be_ok._resolve_prefix_into_slots([(0, req_ok)], dummy_cache)
        assert ds.is_pinned(fk_ok) is True
        assert ptree.node_count >= 1

        # (e) Intact disk chain preservation: even if `extend_prefix_kv` raises after spilling an
        #     intact chain on disk, rollback MUST NOT destroy the intact disk pin!
        toks_intact = list(range(8000, 9025))
        fk_intact = chain_key(ROOT_KEY, toks_intact[:1024])
        assert ds.put(
            chain_key=fk_intact,
            parent_chain_key="root",
            first_chunk_key=fk_intact,
            start_depth=1,
            end_depth=1,
            chunk_tokens=1024,
            tokens=[toks_intact[:1024]],
            chunks=[(np.zeros((4, 2), dtype=np.float32),)],
            pin_session=True,
        )
        assert ds.has_intact_chain_for_first_chunk(fk_intact) is True
        ds.pin_session(fk_intact, pinned=False)
        assert ds.is_pinned(fk_intact) is False

        # Simulate cold RAM miss (bypassing disk promote) where extend raises after pin added:
        ptree_no_load = PrefixTree(byte_budget=16 << 20, chunk_tokens=1024, disk_store=None, admission_min_hits=1)
        be_intact = _make_backend(lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("oom after intact")))
        be_intact.engine.prefix_tree = ptree_no_load
        req_intact = PreparedStreamRequest(
            toks_intact, 4, 0.0, 1.0, 1, len(toks_intact), extra={"pin_session": True}
        )
        with pytest.raises(MemoryError, match="oom after intact"):
            be_intact._resolve_prefix_into_slots([(0, req_intact)], dummy_cache)
        assert ds.is_pinned(fk_intact) is True
    finally:
        ds.close()


# ===========================================================================
# 8. `fs-1sg9` Part C #4: KevMlxBackend KI cleanup & partial-hit CB/off gate
# ===========================================================================


def test_fs_1sg9_kev_mlx_init_keyboard_interrupt_and_partial_hit_cb_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`KevMlxBackend.__init__` closes lifecycle on `KeyboardInterrupt`; partial hits honor CB & `profile='off'`."""
    from fast_decision_models import kev_mlx as kev_mod
    from fast_shared import runtime_lessons as rt_mod

    # (a) `__init__` KeyboardInterrupt during weight load MUST close `EngineMemoryLifecycle`!
    kev_dir = tmp_path / "kev_hf"
    kev_dir.mkdir()
    (kev_dir / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": 1024, "vocab_size": 128, "eos_token_id": 0}}),
        encoding="utf-8",
    )
    (kev_dir / "head.safetensors").write_bytes(b"placeholder")
    (kev_dir / "model.safetensors").write_bytes(b"placeholder")
    tok_file = kev_dir / "tokenizer.json"
    tok_file.write_text("{}", encoding="utf-8")

    lifecycle_events: list[str] = []

    class _SpyLifecycle:
        def __init__(self, **_kw: Any) -> None:
            self.governor = SimpleNamespace()
            self.reclaimer = SimpleNamespace()
            self.prev_wired_limit_bytes = 999
            self.prev_cache_limit_bytes = 888
            self._mx_mod = None

        def enter(self) -> "_SpyLifecycle":
            lifecycle_events.append("enter")
            return self

        def register_shed_callback(self, _cb: Any) -> None:
            lifecycle_events.append("reg_shed")

        def close(self) -> None:
            lifecycle_events.append("close")

    class _FakeMxLoadKI:
        float32 = np.float32
        int32 = np.int32

        @staticmethod
        def device_info() -> dict[str, int]:
            return {"memory_size": 48 << 30, "max_recommended_working_set_size": 36 << 30}

        @staticmethod
        def load(_p: str) -> Any:
            raise KeyboardInterrupt("user cancelled weight load")

    class _FakeTok:
        @classmethod
        def from_file(cls, _p: str) -> "_FakeTok":
            return cls()

        def no_truncation(self) -> None:
            return None

        def no_padding(self) -> None:
            return None

    monkeypatch.setattr(rt_mod, "EngineMemoryLifecycle", _SpyLifecycle)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=_FakeMxLoadKI))
    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMxLoadKI)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_FakeTok))
    monkeypatch.setattr(kev_mod, "_resolve_original_kev_tokenizer_file", lambda *_a, **_kw: tok_file)
    monkeypatch.setattr(kev_mod, "resolve_kev_special_ids", lambda *_a, **_kw: [1, 2, 3])

    with pytest.raises(KeyboardInterrupt, match="user cancelled weight load"):
        kev_mod.KevMlxBackend(kev_dir=kev_dir, local_files_only=True)
    assert lifecycle_events == ["enter", "reg_shed", "close"]

    # (b) `_prefill_state_with_prefix_tree` MUST gate writes on `circuit_breaker_open` & `profile='off'`
    #     even when `pos > 0` (partial hit)!
    class _FakeMxPrefill:
        int32 = np.int32

        @staticmethod
        def array(x: Any, dtype: Any = None) -> np.ndarray:
            return np.asarray(x, dtype=dtype or np.int32)

        @staticmethod
        def contiguous(arr: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(arr)

        @staticmethod
        def concatenate(arrs: list[np.ndarray], axis: int = 0) -> np.ndarray:
            return np.concatenate(arrs, axis=axis)

        @staticmethod
        def eval(*_args: Any) -> None:
            return None

    class _DummyKvLayer:
        def __init__(self) -> None:
            self.keys: np.ndarray | None = None
            self.values: np.ndarray | None = None
            self.offset: int = 0

    class _DummyBackbone:
        def make_cache(self) -> list[_DummyKvLayer]:
            return [_DummyKvLayer()]

        def __call__(self, toks: np.ndarray, cache: list[_DummyKvLayer], *, write_state: bool = True) -> np.ndarray:
            n = int(toks.shape[1])
            new_k = np.ones((1, 2, n, 4), dtype=np.float32)
            new_v = np.ones((1, 2, n, 4), dtype=np.float32)
            layer = cache[0]
            if layer.keys is None:
                layer.keys = new_k
                layer.values = new_v
            else:
                layer.keys = np.concatenate([layer.keys, new_k], axis=2)
                layer.values = np.concatenate([layer.values, new_v], axis=2)
            layer.offset += n
            return np.zeros((1, n, 4), dtype=np.float32)

    ptree = PrefixTree(
        byte_budget=16 << 20,
        chunk_tokens=4,
        admission_min_hits=1,
        circuit_breaker_min_lookups=2,
        min_hit_rate=0.5,
    )
    chunk0_toks = [1, 2, 3, 4]
    k0 = ptree.insert(
        parent=None,
        tokens=chunk0_toks,
        depth=1,
        chunk=((np.ones((1, 2, 4, 4), dtype=np.float32),), (np.ones((1, 2, 4, 4), dtype=np.float32),)),
    )
    assert k0 is not None
    assert ptree.attach_snapshot(k0, ((), ())) is True
    assert ptree.node_count == 1

    # Trip circuit breaker (several misses so hit rate stays < 0.5 even after 1 partial hit)
    for i in range(6):
        ptree.record(ptree.match([500 + i, 501, 502, 503], limit=4), restored=False)
    assert ptree.circuit_breaker_open is True

    kev = object.__new__(kev_mod.KevMlxBackend)
    kev._mx = _FakeMxPrefill
    kev.prefix_tree = ptree
    kev.backbone = _DummyBackbone()
    kev._full_layer_indices = [0]
    kev._linear_layer_indices = []
    kev.prefix_snapshot_stride = 1
    kev.compress_gdn_prefix_int8 = False
    kev.profile = "auto"

    state_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    # Partial hit (`pos == 4 > 0`) with `circuit_breaker_open == True`: MUST write 0 new nodes!
    c_cb = kev._prefill_state_with_prefix_tree(state_ids)
    assert c_cb[0].offset == len(state_ids)
    assert ptree.node_count == 1

    # Reset circuit breaker, set `profile = "off"`: partial hit MUST STILL write 0 new nodes!
    ptree.reset_circuit_breaker()
    assert ptree.circuit_breaker_open is False
    kev.profile = "off"
    c_off = kev._prefill_state_with_prefix_tree(state_ids)
    assert c_off[0].offset == len(state_ids)
    assert ptree.node_count == 1

    # With `profile = "auto"` and healthy circuit breaker: partial hit publishes chunks 1 & 2!
    kev.profile = "auto"
    c_ok = kev._prefill_state_with_prefix_tree(state_ids)
    assert c_ok[0].offset == len(state_ids)
    assert ptree.node_count == 3


# ===========================================================================
# 9. Blind-Review Follow-Up Regressions (Warnings 1-2, Observation 3, Nit 4)
# ===========================================================================


class _ExpiredPinMultiTreeWorkerEngine:
    """Worker fixture with an unpruned expired RAM pin on `tree_a` and an empty `tree_b` sharing `ds`."""

    def __init__(self, *, disk_dir: str, order: str = "ab") -> None:
        self.disk_store = PrefixDiskStore(
            disk_dir,
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            admission_min_hits=2,
            pin_session=False,
        )
        now_box = [100.0]
        self.tree_a = PrefixTree(
            byte_budget=16 << 20,
            chunk_tokens=4,
            disk_store=self.disk_store,
            admission_min_hits=1,
            now_fn=lambda: now_box[0],
        )
        self.tree_b = PrefixTree(
            byte_budget=16 << 20,
            chunk_tokens=4,
            disk_store=self.disk_store,
            admission_min_hits=1,
            now_fn=lambda: now_box[0],
        )
        toks = [41, 42, 43, 44]
        k1 = self.tree_a.insert(
            parent=None,
            tokens=toks,
            depth=1,
            chunk=np.zeros((2, 2), dtype=np.float32),
            session_id="sess-exp",
        )
        assert k1 is not None
        assert self.tree_a.pin_key(k1, ttl_seconds=10.0, session_id="sess-exp").admitted is True
        self.disk_store.pin_session(k1, pinned=True)
        # Advance clock past expiry WITHOUT pruning `_pinned_entries` on `tree_a`!
        now_box[0] = 200.0
        if order == "ab":
            self.prefix_tree = self.tree_a
            self._rolling_cache = {"other": SimpleNamespace(prefix_tree=self.tree_b)}
        else:
            self.prefix_tree = self.tree_b
            self._rolling_cache = {"other": SimpleNamespace(prefix_tree=self.tree_a)}

    def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
        return SimpleNamespace(
            items=[SimpleNamespace(text="ok", token_ids=[1], finish_reason="stop", prompt_tokens=1)],
            stats={},
        )

    def close(self) -> None:
        self.disk_store.close()


def test_review_warning1_expired_pin_order_independence_and_non_reentrant_lock_fallback(
    tmp_path: Path,
) -> None:
    """[Warning 1] Unpruned expired RAM pins unpin order-independently & non-reentrant Lock fallback never deadlocks."""
    # (a) In-process `_release_unconsumed_disk_pre_pins`: expired pin on `tree_a` + empty `tree_b`
    #     must unpin cleanly in BOTH `[(tree_a, fk), (tree_b, fk)]` AND `[(tree_b, fk), (tree_a, fk)]`!
    ds = PrefixDiskStore(
        tmp_path / "exp_inproc",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        now_box = [100.0]
        tree_a = PrefixTree(
            byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1, now_fn=lambda: now_box[0]
        )
        tree_b = PrefixTree(
            byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1, now_fn=lambda: now_box[0]
        )
        toks = [41, 42, 43, 44]
        fk = tree_a.insert(
            parent=None, tokens=toks, depth=1, chunk=np.zeros((2, 2), dtype=np.float32), session_id="s1"
        )
        assert fk is not None
        assert tree_a.pin_key(fk, ttl_seconds=10.0, session_id="s1").admitted is True
        now_box[0] = 200.0  # expired, NOT pruned in `tree_a._pinned_entries`!
        assert fk in tree_a._pinned_entries

        for pair_order in ([(tree_a, fk), (tree_b, fk)], [(tree_b, fk), (tree_a, fk)]):
            ds.pin_session(fk, pinned=True)
            assert ds.is_pinned(fk) is True
            _release_unconsumed_disk_pre_pins(pair_order)
            assert ds.is_pinned(fk) is False
    finally:
        ds.close()

    # (b) Real `SubprocessIdleEngineManager` worker IPC in BOTH tree discovery orders (`ab` & `ba`)
    fk_w = chain_key(ROOT_KEY, [41, 42, 43, 44])
    test_dir = str(Path(__file__).resolve().parent)
    prev_pp = os.environ.get("PYTHONPATH", "")
    worker_pp = f"{test_dir}{os.pathsep}{prev_pp}" if prev_pp else test_dir
    for order in ("ab", "ba"):
        mgr = SubprocessIdleEngineManager(
            f"{__name__}:_ExpiredPinMultiTreeWorkerEngine",
            factory_kwargs={"disk_dir": str(tmp_path / f"worker_exp_{order}"), "order": order},
            idle_unload_sec=60.0,
            startup_timeout_sec=30.0,
            env={"PYTHONPATH": worker_pp},
        )
        try:
            mgr.generate_batch([[{"role": "user", "content": "hi"}]])
            st0 = mgr.disk_pin_state(fk_w)
            assert st0 is not None and st0["is_pinned"] is True
            assert mgr.unpin_if_unconsumed(fk_w) is True
            st1 = mgr.disk_pin_state(fk_w)
            assert st1 is not None and st1["is_pinned"] is False
        finally:
            mgr.close()

    # (c) Custom non-reentrant `threading.Lock()` mock tree whose `disk_store` lacks `pin_session`:
    #     fallback calls `tree.pin_session(fk, pinned=False)` AFTER releasing `tree._lock` (zero deadlock!).
    class _NoPinDiskStore:
        def has_intact_chain_for_first_chunk(self, _fk: str) -> bool:
            return False

    class _NonReentrantTree:
        def __init__(self, ds_obj: Any) -> None:
            self.disk_store = ds_obj
            self._lock = threading.Lock()
            self._pinned_entries: dict[str, Any] = {}
            self.unpinned_keys: list[str] = []

        def pin_session(self, key: str, *, pinned: bool = True) -> bool:
            with self._lock:
                if not pinned:
                    self.unpinned_keys.append(key)
                return True

    mock_ds = _NoPinDiskStore()
    mock_tree = _NonReentrantTree(mock_ds)
    _release_unconsumed_disk_pre_pins([(mock_tree, "fk_non_reentrant")])
    assert mock_tree.unpinned_keys == ["fk_non_reentrant"]


def test_review_warning2_gateway_non_q4_bf16_fp8_ple_stays_disk_backed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[Warning 2] Non-Q4 (`BF16`/`FP8`/incomplete) PLE stays disk-backed even on 64 GB interactive hosts."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 64 * _GIB)

    base_15gb = 15_000_000_000
    ple_bf16_25_6gb = 25_600_000_000
    expected_base_gib = round((base_15gb / _GIB) + gw._QWEN4_OVERHEAD_STANDARD_GIB, 2)  # ~15.47 GiB

    # (a) BF16 PLE on 64 GB interactive host -> stays disk-backed in BOTH `auto` AND explicit `off`!
    bf16_dir = tmp_path / "bf16_ple"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(json.dumps(_modea_112h_config()), encoding="utf-8")
    _write_sparse_safetensors(
        bf16_dir / "model.safetensors",
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": base_15gb,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": ple_bf16_25_6gb,
        },
        dtypes={
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": "BF16",
        },
    )
    est_bf16_auto = gw._estimate_qwen4_dir_approx_ram_gb(bf16_dir, {"profile": "interactive"})
    est_bf16_off = gw._estimate_qwen4_dir_approx_ram_gb(bf16_dir, {"profile": "interactive", "ple_mmap": "off"})
    assert est_bf16_auto == pytest.approx(expected_base_gib, abs=0.05)
    assert est_bf16_off == pytest.approx(expected_base_gib, abs=0.05)

    # (b) FP8 PLE (`F8_E4M3`) and incomplete Q4 (`U32` without `.biases`) also stay disk-backed!
    fp8_dir = tmp_path / "fp8_ple"
    fp8_dir.mkdir()
    (fp8_dir / "config.json").write_text(json.dumps(_modea_112h_config()), encoding="utf-8")
    _write_sparse_safetensors(
        fp8_dir / "model.safetensors",
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": base_15gb,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": 12_800_000_000,
        },
        dtypes={
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": "F8_E4M3",
        },
    )
    assert gw._estimate_qwen4_dir_approx_ram_gb(fp8_dir, {"profile": "interactive"}) == pytest.approx(
        expected_base_gib, abs=0.05
    )

    # (c) Native Q4 (`U32` weight + `BF16` scales + `BF16` biases) promotes resident on 64 GB interactive!
    q4_dir = tmp_path / "q4_ple"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(json.dumps(_modea_112h_config()), encoding="utf-8")
    _write_sparse_safetensors(
        q4_dir / "model.safetensors",
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": base_15gb,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": 10_240_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": 1_280_000_000,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": 1_280_000_000,
        },
        dtypes={
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": "U32",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": "BF16",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": "BF16",
        },
    )
    est_q4_auto = gw._estimate_qwen4_dir_approx_ram_gb(q4_dir, {"profile": "interactive"})
    expected_q4_res = round(((base_15gb + 12_800_000_000) / _GIB) + gw._QWEN4_OVERHEAD_STANDARD_GIB, 2)
    assert est_q4_auto == pytest.approx(expected_q4_res, abs=0.05)


def test_review_obs3_shared_injected_governor_survives_sibling_lifecycle_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[Observation 3] Closing a lifecycle with an injected shared `governor=` must NOT wipe its throttle state."""
    from fast_shared import bench as bench_mod
    from fast_shared import embeddings as emb_mod

    monkeypatch.setattr(emb_mod, "set_mlx_cache_limit", lambda mb, **_kw: int(mb) << 20)
    monkeypatch.setattr(bench_mod, "clear_mlx_arena", lambda *_a, **_kw: None)

    shared_gov = LiveMemoryGovernor(poll_interval_sec=0.0, clean_polls_to_relax=2)
    lc1 = EngineMemoryLifecycle(cache_limit_bytes=256 << 20, apply_wired_limit=False, governor=shared_gov, mx_mod=None)
    lc2 = EngineMemoryLifecycle(cache_limit_bytes=256 << 20, apply_wired_limit=False, governor=shared_gov, mx_mod=None)
    assert lc1._owns_governor is False
    assert lc2._owns_governor is False

    cb1_calls: list[int] = []
    cb2_calls: list[int] = []
    lc1.enter()
    lc2.enter()
    lc1.register_shed_callback(lambda: cb1_calls.append(1))
    lc2.register_shed_callback(lambda: cb2_calls.append(1))

    snap_crit = _make_snapshot(host_gib=48.0, avail_gb=1.0, phys_gb=40.0, pressure="critical")
    ad1 = lc1.adapt(8, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_crit)
    assert ad1.throttle_tier == "critical"
    assert cb1_calls == [1] and cb2_calls == [1]

    # Closing `lc1` unregisters `cb1`, but MUST preserve `shared_gov`'s active critical hold for `lc2`!
    lc1.close()
    assert shared_gov._active_tier == "critical"
    assert shared_gov._last_adaptation is not None
    assert shared_gov._last_shed_applied_tier == "critical"
    snap_healthy = _make_snapshot(host_gib=48.0, avail_gb=32.0, phys_gb=4.0, pressure="normal")
    ad2 = lc2.adapt(8, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_healthy)
    assert ad2.throttle_tier == "critical"
    assert ad2.reason.startswith("hysteresis_hold:")
    lc2.close()


def test_review_nit4_bool_host_ram_reject_and_rolling_expired_pin_rollback(tmp_path: Path) -> None:
    """[Nit 4] `_resolve_qwen4_ple_mmap` rejects bool `host_ram_gib`; `_rollback_qwen4_wave_pins` ignores expired pins."""
    for bad_ram in (True, False):
        with pytest.raises(ValueError, match="not bool"):
            gw._resolve_qwen4_ple_mmap("auto", host_ram_gib=bad_ram)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="not bool"):
            gw._resolve_qwen4_ple_mmap("off", host_ram_gib=bad_ram)  # type: ignore[arg-type]

    ds = PrefixDiskStore(
        tmp_path / "nit4_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        now_box = [100.0]
        ptree = PrefixTree(
            byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1, now_fn=lambda: now_box[0]
        )
        fk = ptree.insert(
            parent=None, tokens=[91, 92, 93, 94], depth=1, chunk=np.zeros((2, 2), dtype=np.float32), session_id="s1"
        )
        assert fk is not None
        assert ptree.pin_key(fk, ttl_seconds=10.0, session_id="s1").admitted is True
        ds.pin_session(fk, pinned=True)

        # While unexpired (now=105 < 110): `_rollback_qwen4_wave_pins` MUST preserve disk pin!
        now_box[0] = 105.0
        Qwen4RollingSlotBackend._rollback_qwen4_wave_pins([(ptree, ds, fk)])
        assert ds.is_pinned(fk) is True

        # Once expired (now=120 >= 110, unpruned in `_pinned_entries`): MUST unpin cleanly!
        now_box[0] = 120.0
        assert fk in ptree._pinned_entries
        Qwen4RollingSlotBackend._rollback_qwen4_wave_pins([(ptree, ds, fk)])
        assert ds.is_pinned(fk) is False
    finally:
        ds.close()
