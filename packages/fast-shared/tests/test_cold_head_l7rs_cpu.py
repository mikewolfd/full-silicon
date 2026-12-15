"""Pure-CPU unit tests for fs-l7rs Part A (Darwin F_NOCACHE 16KiB pread, 4T ExpertOffloadPool,
DecayingLFU) and Part B (exact Q8_g64 -> hi4+lo4 vertical bit-weaving, ceil_f16 adversarial
zero-false-prune bound, and <5 us runtime union-fraction fail-closed gate).
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import threading
import time

import mlx.core as mx
import numpy as np
import pytest

import fast_shared
from fast_qwen4.expert_offload import ExpertOffloadPool
from fast_shared import cold_head as _cold_head_mod
from fast_shared.cold_head import (
    BITWOVEN_DEFAULT_UNION_GATE_MAX_FRAC,
    BitWovenQ8ColdLMHead,
    ColdLMHead,
    SafeTensorMMap,
    _DARWIN_F_NOCACHE,
    _DARWIN_NOCACHE_ALIGN,
    _DARWIN_NOCACHE_MAX_CHUNK,
    _round_f32_to_bf16_f32,
    ceil_f16_norms,
    pack_q8_g64_to_hi4_lo4,
    reweave_hi4_lo4_to_q8_mx,
    reweave_hi4_lo4_to_q8_np,
    save_q8_g64_bitwoven_safetensors,
    should_use_sparse_lo4,
)
from fast_shared.mesc_pruner import _fp16_ceil

_DARWIN_F_RDADVISE = 44


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _write_raw_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    *,
    nocache_write: bool = False,
) -> int:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    cur = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cur, cur + len(payload)],
        }
        chunks.append(payload)
        cur += len(payload)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if nocache_write and sys.platform == "darwin":
            fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
        os.write(fd, struct.pack("<Q", len(hdr)))
        os.write(fd, hdr)
        for ch in chunks:
            os.write(fd, ch)
        os.fsync(fd)
    finally:
        os.close(fd)
    return 8 + len(hdr)


def _mincore_resident_bytes_darwin(path: Path) -> int:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.mincore.restype = ctypes.c_int
    sz = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, sz, access=mmap.ACCESS_READ)
        try:
            n_pages = (sz + _DARWIN_NOCACHE_ALIGN - 1) // _DARWIN_NOCACHE_ALIGN
            vec = (ctypes.c_char * n_pages)()
            arr_mm = np.frombuffer(mm, dtype=np.uint8)
            rc = libc.mincore(ctypes.c_void_p(int(arr_mm.ctypes.data)), sz, vec)
            del arr_mm
            assert rc == 0
            return int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1)) * _DARWIN_NOCACHE_ALIGN
        finally:
            mm.close()
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Part A: SafeTensorMMap / ColdLMHead F_NOCACHE 16 KiB aligned pread
# ---------------------------------------------------------------------------


def test_safetensor_mmap_nocache_defaults_and_aligned_pread_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(101)
    # File size intentionally > 2 MiB and NOT a multiple of 16 KiB (tests multi-chunk + EOF tail!)
    n_bytes = (2 << 20) + 17319
    raw_blob = rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes()
    st_path = tmp_path / "unaligned_big.safetensors"
    data_off = _write_raw_safetensors(st_path, {"blob": ("U8", (n_bytes,), raw_blob)})
    assert data_off % _DARWIN_NOCACHE_ALIGN != 0
    full_file = st_path.read_bytes()
    file_size = len(full_file)
    assert file_size % _DARWIN_NOCACHE_ALIGN != 0

    # Spy on fcntl to guarantee F_RDADVISE is NEVER paired with F_NOCACHE!
    fcntl_ops: list[tuple[int, int]] = []
    real_fcntl = fcntl.fcntl

    def _spy_fcntl(fd, cmd, arg=0):
        fcntl_ops.append((int(cmd), int(arg) if isinstance(arg, int) else -1))
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr(fcntl, "fcntl", _spy_fcntl)

    # 1) Default when nocache=True MUST be use_mmap=False (no mmap mapping!)
    with SafeTensorMMap(st_path, nocache=True) as sf_nc:
        assert sf_nc.use_mmap is False
        assert sf_nc._map is None
        if sys.platform == "darwin":
            assert sf_nc.nocache is True
            assert all(cmd != _DARWIN_F_RDADVISE for cmd, _ in fcntl_ops)
            assert any(cmd == _DARWIN_F_NOCACHE and arg == 1 for cmd, arg in fcntl_ops)

        # Verify exact byte parity across unaligned offsets, cross-page boundaries, >1 MiB spans, EOF tail, & 0-len
        probes = [
            (0, 0),
            (0, 8),
            (1, 37),
            (data_off, 123),
            (_DARWIN_NOCACHE_ALIGN - 7, 19),
            (_DARWIN_NOCACHE_ALIGN, _DARWIN_NOCACHE_ALIGN),
            (_DARWIN_NOCACHE_ALIGN * 2 - 513, _DARWIN_NOCACHE_ALIGN * 3 + 1111),
            (data_off + 17, (1 << 20) + 77777),
            (file_size - 4099, 4099),
            (file_size - 1, 1),
            (file_size, 0),
        ]
        for off, sz in probes:
            got = sf_nc.read(off, sz)
            assert got == full_file[off : off + sz], f"Mismatch at off={off}, sz={sz}"
            dst = bytearray(sz)
            sf_nc.read_into(off, sz, memoryview(dst))
            assert bytes(dst) == full_file[off : off + sz]

        with pytest.raises(ValueError, match="outside file"):
            sf_nc.read(file_size - 4, 8)
        with pytest.raises(ValueError, match="outside file"):
            sf_nc.read(-1, 4)

    # 2) Monkeypatch os.pread to verify 16 KiB offset/length alignment & <= 1 MiB chunking on fallback path!
    pread_calls: list[tuple[int, int]] = []
    real_pread = os.pread

    def _spy_pread(fd: int, size: int, offset: int) -> bytes:
        pread_calls.append((offset, size))
        return real_pread(fd, size, offset)

    monkeypatch.setattr(os, "pread", _spy_pread)
    with SafeTensorMMap(st_path, nocache=True) as sf_spy:
        pread_calls.clear()
        got = sf_spy.read(data_off + 333, (1 << 20) + 50000)
        assert got == full_file[data_off + 333 : data_off + 333 + (1 << 20) + 50000]
        got_eof = sf_spy.read(file_size - 999, 999)
        assert got_eof == full_file[file_size - 999 :]
        assert len(pread_calls) >= 3
        for off, sz in pread_calls:
            assert off % _DARWIN_NOCACHE_ALIGN == 0, f"Unaligned pread offset {off}"
            assert sz <= _DARWIN_NOCACHE_MAX_CHUNK, f"pread chunk {sz} exceeds 1 MiB cap"
            assert (sz % _DARWIN_NOCACHE_ALIGN == 0) or (off + sz == file_size)

    # 3) Explicit nocache=False keeps use_mmap=True default
    with SafeTensorMMap(st_path, nocache=False) as sf_mm:
        assert sf_mm.use_mmap is True
        assert sf_mm._map is not None
        assert sf_mm.read(data_off, 256) == raw_blob[:256]


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin UBC mincore check")
def test_cold_lm_head_default_nocache_zero_ubc_bloat_darwin(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    # > 4 MiB tensor ensures multi-MiB page-aligned libc.pread path runs with 0 UBC bloat
    vocab, hidden = 2048, 1024
    w_f16 = (rng.standard_normal((vocab, hidden)) * 0.1).astype(np.float16)
    st_path = tmp_path / "cold_head_ubc.safetensors"
    _write_raw_safetensors(
        st_path,
        {"lm_head.weight": ("F16", (vocab, hidden), w_f16.tobytes(order="C"))},
        nocache_write=True,
    )
    ubc0 = _mincore_resident_bytes_darwin(st_path)
    assert ubc0 == 0

    with ColdLMHead({"weight": (st_path, "lm_head.weight")}, vocab) as ch:
        assert ch.nocache is True
        assert ch.use_mmap is False
        assert all(t.file._map is None and t.file.nocache for t in ch._tensors.values())
        sub = ch.rows(slice(0, vocab))
        mx.eval(sub.weight)
        np.testing.assert_array_equal(np.asarray(sub.weight, dtype=np.float16), w_f16)

    ubc1 = _mincore_resident_bytes_darwin(st_path)
    assert ubc1 == 0, f"Expected 0 UBC bloat on Darwin F_NOCACHE read, got {ubc1} B"


# ---------------------------------------------------------------------------
# Part A: DecayingLFU Eviction & 4T ExpertOffloadPool Bit-Exact Parity
# ---------------------------------------------------------------------------


def test_decaying_lfu_eviction_scan_resistance_and_phase_adaptation(tmp_path: Path) -> None:
    num_experts, slab_cap = 64, 16
    st_path = tmp_path / "evict_tiny.safetensors"
    mx.save_safetensors(
        str(st_path),
        {
            "gu.weight": mx.arange(num_experts * 8, dtype=mx.uint32).reshape(num_experts, 4, 2),
            "dn.weight": mx.arange(num_experts * 4, dtype=mx.uint32).reshape(num_experts, 2, 2),
        },
    )

    class _DummyProj(dict):
        spec = None

    class _DummySwitch:
        def __init__(self):
            self.gate_up_proj = _DummyProj()
            self.down_proj = _DummyProj()

    # 1) Deterministic scan-resistance check: hot experts {0..7} hit repeatedly, then a burst
    # of cold experts {16..31} arrives; DecayingLFU MUST keep hot {0..7} resident while LRU evicts them!
    def _run_pol(policy: str, trace: list[np.ndarray], *, decay: float = 0.995, interval: int = 1):
        pool = ExpertOffloadPool(
            use_mmap=False,
            nocache=True,
            io_workers=1,
            eviction_policy=policy,
            lfu_decay=decay,
            lfu_decay_interval=interval,
        )
        sw = _DummySwitch()
        try:
            store = pool.register_layer(
                0,
                num_experts=num_experts,
                slab_capacity=slab_cap,
                gate_up_mode="fused_stacked",
                gate_up_sources={"weight": (st_path, "gu.weight")},
                down_mode="stacked",
                down_sources={"weight": (st_path, "dn.weight")},
            )
            store.allocate_and_bind_slab(sw)
            for step in trace:
                slots, ov = store.ensure_experts(step)
                assert ov is None
                # Pin invariant: every requested expert MUST be resident right after ensure_experts
                assert np.all(slots >= 0)
            resident_set = {e for e in range(num_experts) if store.slot_of[e] >= 0}
            return pool.experts_loaded, pool.evictions, resident_set
        finally:
            pool.close()

    # Warm hot set {0..7} 10x, inject 16 one-shot cold experts {16..31}, then re-query hot {0..7}
    scan_trace = (
        [np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)] * 10
        + [np.array([[16 + i, 17 + i, 18 + i, 19 + i]], dtype=np.int32) for i in range(0, 16, 4)]
        + [np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)]
    )
    lru_loads, _, lru_res = _run_pol("lru", scan_trace)
    dlfu_loads, _, dlfu_res = _run_pol("decaying_lfu", scan_trace)
    assert set(range(8)).issubset(dlfu_res)
    assert dlfu_loads < lru_loads, f"DecayingLFU ({dlfu_loads}) should beat LRU ({lru_loads}) on scan burst"

    # 2) Zipf + scan-burst trace: DecayingLFU strictly reduces total cold misses vs LRU
    rng = np.random.default_rng(2026)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = ranks ** -1.35
    probs /= probs.sum()
    zipf_trace = [
        (rng.choice(num_experts, 4, replace=False) if i % 8 == 7 else rng.choice(num_experts, 4, replace=False, p=probs)).astype(np.int32).reshape(1, 4)
        for i in range(600)
    ]
    z_lru, _, _ = _run_pol("lru", zipf_trace)
    z_dlfu, _, _ = _run_pol("decaying_lfu", zipf_trace)
    assert z_dlfu < z_lru, f"Expected DecayingLFU ({z_dlfu}) < LRU ({z_lru}) on Zipf+bursts"

    # 3) Phase-shift adaptation: with decay enabled, old phase-A experts eventually yield to phase-B hot experts!
    phase_trace = (
        [np.array([[0, 1, 2, 3]], dtype=np.int32)] * 30
        + [np.array([[32, 33, 34, 35], [36, 37, 38, 39], [40, 41, 42, 43], [44, 45, 46, 47]], dtype=np.int32)] * 120
    )
    _, _, phase_res = _run_pol("decaying_lfu", phase_trace, decay=0.95, interval=1)
    assert set(range(32, 48)) == phase_res


def test_expert_offload_pool_4t_thread_safe_bit_exact_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    num_experts, slab_cap = 32, 12
    # Realistic split_stacked 9-tensor layout (with weight > 64 KiB to exercise large + bundled small 4T tasks!)
    # Shape [32, 256, 64] uint32 -> 64 KiB per expert per weight tensor!
    tensors: dict[str, mx.array] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        tensors[f"{proj}.weight"] = mx.array(rng.integers(0, 1 << 30, size=(num_experts, 256, 64), dtype=np.uint32))
        tensors[f"{proj}.scales"] = mx.array(rng.standard_normal((num_experts, 256, 4)).astype(np.float32), dtype=mx.bfloat16)
        tensors[f"{proj}.biases"] = mx.array(rng.standard_normal((num_experts, 256, 4)).astype(np.float32), dtype=mx.bfloat16)
    st_path = tmp_path / "experts_4t.safetensors"
    mx.save_safetensors(str(st_path), tensors)

    class _DummyProj(dict):
        spec = None

    class _DummySwitch:
        def __init__(self):
            self.gate_up_proj = _DummyProj()
            self.down_proj = _DummyProj()

    gu_src = {
        "gate_proj": {f: (st_path, f"gate_proj.{f}") for f in ("weight", "scales", "biases")},
        "up_proj": {f: (st_path, f"up_proj.{f}") for f in ("weight", "scales", "biases")},
    }
    dn_src = {f: (st_path, f"down_proj.{f}") for f in ("weight", "scales", "biases")}
    spec = {"group_size": 64, "bits": 4, "mode": "affine"}

    pool_ref = ExpertOffloadPool(use_mmap=True, nocache=False, io_workers=1, eviction_policy="lru")
    pool_4t = ExpertOffloadPool()  # defaults: nocache=True, use_mmap=False, io_workers=4, decaying_lfu
    assert pool_4t.nocache is True and pool_4t.use_mmap is False
    assert pool_4t.io_workers == 4 and pool_4t.eviction_policy == "decaying_lfu"

    sw_ref, sw_4t = _DummySwitch(), _DummySwitch()
    try:
        st_ref = pool_ref.register_layer(
            0, num_experts=num_experts, slab_capacity=slab_cap,
            gate_up_mode="split_stacked", gate_up_sources=gu_src,
            down_mode="stacked", down_sources=dn_src, gate_up_spec=spec, down_spec=spec,
        )
        st_4t = pool_4t.register_layer(
            0, num_experts=num_experts, slab_capacity=slab_cap,
            gate_up_mode="split_stacked", gate_up_sources=gu_src,
            down_mode="stacked", down_sources=dn_src, gate_up_spec=spec, down_spec=spec,
        )
        st_ref.allocate_and_bind_slab(sw_ref)
        st_4t.allocate_and_bind_slab(sw_4t)

        # Exercise single-expert (M=1), multi-expert (M=8), and eviction batches concurrently!
        batches = [
            np.array([[3]], dtype=np.int32),
            np.array([[0, 5, 11, 17, 23, 29, 2, 8]], dtype=np.int32),
            np.array([[1, 4, 7, 10, 13, 16, 19, 22]], dtype=np.int32),
            np.array([[25, 26, 27, 28, 30, 31]], dtype=np.int32),
        ]
        for batch in batches:
            s_ref, ov_ref = st_ref.ensure_experts(batch)
            s_4t, ov_4t = st_4t.ensure_experts(batch)
            assert ov_ref is None and ov_4t is None
            for eid, sl_r, sl_4 in zip(batch.reshape(-1), s_ref.reshape(-1), s_4t.reshape(-1)):
                for fld in ("weight", "scales", "biases"):
                    gu_r = np.asarray(sw_ref.gate_up_proj[fld][int(sl_r)].view(mx.uint16) if fld != "weight" else sw_ref.gate_up_proj[fld][int(sl_r)])
                    gu_4 = np.asarray(sw_4t.gate_up_proj[fld][int(sl_4)].view(mx.uint16) if fld != "weight" else sw_4t.gate_up_proj[fld][int(sl_4)])
                    dn_r = np.asarray(sw_ref.down_proj[fld][int(sl_r)].view(mx.uint16) if fld != "weight" else sw_ref.down_proj[fld][int(sl_r)])
                    dn_4 = np.asarray(sw_4t.down_proj[fld][int(sl_4)].view(mx.uint16) if fld != "weight" else sw_4t.down_proj[fld][int(sl_4)])
                    np.testing.assert_array_equal(gu_4, gu_r)
                    np.testing.assert_array_equal(dn_4, dn_r)

        stats = pool_4t.stats()
        assert stats["mode"] == "unified_memory_lru_slab"
        assert stats["io_workers"] == 4 and stats["nocache"] is True
        assert stats["eviction_policy"] == "decaying_lfu"
    finally:
        pool_ref.close()
        pool_4t.close()
        assert pool_4t._io_pool is None


# ---------------------------------------------------------------------------
# Part B: ceil_f16 100K Adversarial Guard, Q8 -> hi4+lo4 Exact Parity, <5 us Gate
# ---------------------------------------------------------------------------


def test_ceil_f16_100k_adversarial_zero_false_prunes_vs_round_to_nearest() -> None:
    rng = np.random.default_rng(20261214)
    n_vec, dim = 100_000, 64
    r = rng.standard_normal((n_vec, dim)).astype(np.float64) * rng.uniform(0.01, 2.0, size=(n_vec, 1))
    r_l2 = np.linalg.norm(r, axis=1)

    # Worst-case adversary: x aligned exactly with r (saturates Cauchy-Schwarz equality!)
    x = (r / r_l2[:, None]).astype(np.float32)
    r_f32 = r.astype(np.float32)
    x_norm = np.linalg.norm(x, axis=1)
    true_dot = np.abs(np.sum(r_f32 * x, axis=1, dtype=np.float32))

    # Round-to-nearest np.float16 underestimates ~50% of norms and causes >30K adversarial false prunes!
    rtn_f16 = r_l2.astype(np.float16).astype(np.float32)
    rtn_under = int(np.sum(rtn_f16 < r_l2))
    rtn_violations = int(np.sum(true_dot > x_norm * rtn_f16))
    assert rtn_under > 40_000
    assert rtn_violations > 30_000

    # Mandatory upward-rounded ceil_f16 (reusing mesc_pruner._fp16_ceil) + (1 + 1e-3) FP32 dot margin: 0/100K!
    ceil_raw = _fp16_ceil(r_l2)
    ceil_guarded = ceil_f16_norms(r_l2)
    np.testing.assert_array_equal(ceil_raw, ceil_guarded)
    ceil_f32 = ceil_guarded.astype(np.float32)
    assert int(np.sum(ceil_f32 < r_l2)) == 0
    assert int(np.sum(true_dot > np.float32(1.001) * x_norm * ceil_f32)) == 0

    # Edge values: 0, tiny subnormal (< 5.96e-8), overflow (> 65504), NaN, +inf -> sound upper bounds!
    edges = np.array([0.0, 1e-12, 1.0 + 1e-7, 70000.0, np.nan, np.inf], dtype=np.float64)
    edge_c = ceil_f16_norms(edges)
    assert float(edge_c[0]) == 0.0
    assert float(edge_c[1]) > 1e-12
    assert float(edge_c[2]) >= 1.0 + 1e-7
    assert np.isposinf(edge_c[3]) and np.isposinf(edge_c[4]) and np.isposinf(edge_c[5])


def test_pack_reweave_bit_exact_and_tied_embedding_guardrail(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    vocab, dim = 256, 256
    w_bf16 = mx.array(rng.standard_normal((vocab, dim)).astype(np.float32) * 0.12, dtype=mx.bfloat16)
    qw, qs, qb = mx.quantize(w_bf16, group_size=64, bits=8, mode="affine")
    mx.eval(qw, qs, qb)

    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb)
    w_orig = np.asarray(qw, dtype=np.uint32)
    rw_np = reweave_hi4_lo4_to_q8_np(packed["w_hi4"], packed["w_lo4"])
    rw_mx = reweave_hi4_lo4_to_q8_mx(mx.array(packed["w_hi4"]), mx.array(packed["w_lo4"]))
    mx.eval(rw_mx)
    np.testing.assert_array_equal(rw_np, w_orig)
    np.testing.assert_array_equal(np.asarray(rw_mx, dtype=np.uint32), w_orig)

    # Midpoint-centered residual norms must be strictly tighter than uncentered (lo4 in [0..15] vs [-7.5..7.5])
    q8_u8 = w_orig.view(np.uint8).reshape(vocab, dim)
    lo4 = (q8_u8 & np.uint8(0x0F)).reshape(vocab, dim // 64, 64).astype(np.float64)
    s_f64 = np.asarray(qs.astype(mx.float32), dtype=np.float64)[:, :, None]
    uncentered_norms = np.linalg.norm((lo4 * s_f64).reshape(vocab, dim), axis=1)
    assert float(np.mean(packed["r_norm_ceil_f16"].astype(np.float64))) < float(np.mean(uncentered_norms)) / 1.5

    # Wave-3 guardrail: tied_embeddings=True MUST reject resident hi4/lo4 duplication!
    hi_p = tmp_path / "hi4.safetensors"
    lo_p = tmp_path / "lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)
    with pytest.raises(ValueError, match="tied-embedding"):
        BitWovenQ8ColdLMHead(hi_p, lo_p, hi4_resident=True, lo4_resident=False, tied_embeddings=True)
    with pytest.raises(ValueError, match="tied-embedding"):
        BitWovenQ8ColdLMHead(hi_p, lo_p, hi4_resident=True, lo4_resident=True, tied_embeddings=True)
    # SSD-only ColdLMHead (hi4_resident=False, lo4_resident=False) is allowed even with tied_embeddings=True
    with BitWovenQ8ColdLMHead(hi_p, lo_p, hi4_resident=False, lo4_resident=False, tied_embeddings=True) as bw:
        assert bw.wired_bytes == vocab * 2


def test_bitwoven_exact_top1_top50_parity_and_sub_5us_union_gate_across_batches(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    vocab, dim = 2048, 256

    # Build structured synthetic Q8_g64 head with skewed active English/JSON slice [0..128)
    # and cold multilingual rows [128..2048) so B=1..16 skewed batches open the <=0.35 union gate
    # while diffuse polyglot batches exceed 0.35 and fail closed!
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.08
    # Embed distinct directional clusters for first 128 tokens so skewed queries have sharp margins
    anchors = rng.standard_normal((16, dim)).astype(np.float32)
    anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
    for j in range(128):
        w_np[j] = anchors[j % 16] * 0.75 + rng.standard_normal(dim).astype(np.float32) * 0.03

    w_bf16 = mx.array(w_np, dtype=mx.bfloat16)
    qw, qs, qb = mx.quantize(w_bf16, group_size=64, bits=8, mode="affine")
    mx.eval(qw, qs, qb)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb)

    hi_p = tmp_path / "hi4_gate.safetensors"
    lo_p = tmp_path / "lo4_gate.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    # 1) Direct unit check of < 5 us union-fraction gate boundary & latency
    assert should_use_sparse_lo4(0, vocab) is True
    assert should_use_sparse_lo4(int(vocab * 0.35), vocab) is True
    assert should_use_sparse_lo4(int(vocab * 0.35) + 2, vocab) is False
    assert should_use_sparse_lo4(vocab, vocab) is False
    assert should_use_sparse_lo4(-1, vocab) is False
    assert should_use_sparse_lo4(10, 0) is False
    t0 = time.perf_counter_ns()
    for i in range(10_000):
        _ = should_use_sparse_lo4(i % vocab, vocab, max_union_frac=BITWOVEN_DEFAULT_UNION_GATE_MAX_FRAC)
    avg_gate_us = (time.perf_counter_ns() - t0) / 10_000 / 1e3
    assert avg_gate_us < 5.0, f"Runtime union gate too slow: {avg_gate_us:.3f} us"

    # Skewed English-like queries (sharp margin -> low |S_union(B)|/V even at B=16!)
    x_skew = np.stack([anchors[b % 16] * 3.0 + rng.standard_normal(dim).astype(np.float32) * 0.05 for b in range(16)])
    # Diffuse polyglot-like weak-margin queries (flat logits -> high |S_union(B)|/V -> fail closed!)
    x_diffuse = rng.standard_normal((16, dim)).astype(np.float32) * 0.15

    # Exact FP32 Q8_g64 reference logits
    qs_f32 = qs.astype(mx.float32)
    qb_f32 = qb.astype(mx.float32)

    def _ref_topk(x_arr: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        y = mx.quantized_matmul(
            mx.array(x_arr, dtype=mx.float32), qw, qs_f32, qb_f32,
            transpose=True, group_size=64, bits=8, mode="affine",
        )
        mx.eval(y)
        return BitWovenQ8ColdLMHead._select_topk_from_scores(np.asarray(y, dtype=np.float32), None, k)

    for hi_res, lo_res in [(False, False), (True, False), (True, True)]:
        with BitWovenQ8ColdLMHead(
            hi_p, lo_p, vocab, hi4_resident=hi_res, lo4_resident=lo_res, tied_embeddings=False, tile_rows=512
        ) as bw:
            for B in (1, 2, 4, 8, 16):
                # Skewed Top-1: MUST prune > 75%, open gate (used_sparse_lo4=True), 0 flips, gate < 5 us!
                xs = mx.array(x_skew[:B], dtype=mx.float32)
                ids_s1, vals_s1 = bw.topk_exact(xs, top_k=1)
                ref_i1, ref_v1 = _ref_topk(x_skew[:B], 1)
                np.testing.assert_array_equal(np.asarray(ids_s1), ref_i1)
                np.testing.assert_allclose(np.asarray(vals_s1), ref_v1, rtol=0.0, atol=1e-5)
                assert bw.last_stats["used_sparse_lo4"] is True
                assert bw.last_stats["union_frac"] <= 0.35
                assert bw.last_stats["pruned_pct"] >= 75.0

                # Skewed Top-50: 0 flips!
                ids_s50, vals_s50 = bw.topk_exact(xs, top_k=50)
                ref_i50, ref_v50 = _ref_topk(x_skew[:B], 50)
                np.testing.assert_array_equal(np.asarray(ids_s50), ref_i50)
                np.testing.assert_allclose(np.asarray(vals_s50), ref_v50, rtol=0.0, atol=1e-5)

                # Diffuse/polyglot Top-1 & Top-50: 0 flips, and B=16 diffuse fails closed cleanly!
                xd = mx.array(x_diffuse[:B], dtype=mx.float32)
                ids_d1, _ = bw.topk_exact(xd, top_k=1)
                ref_di1, _ = _ref_topk(x_diffuse[:B], 1)
                np.testing.assert_array_equal(np.asarray(ids_d1), ref_di1)
                if B == 16:
                    assert bw.last_stats["union_frac"] > 0.35
                    assert bw.last_stats["used_sparse_lo4"] is False

                ids_d50, _ = bw.topk_exact(xd, top_k=50)
                ref_di50, _ = _ref_topk(x_diffuse[:B], 50)
                np.testing.assert_array_equal(np.asarray(ids_d50), ref_di50)
                if B >= 4:
                    assert bw.last_stats["used_sparse_lo4"] is False


def test_bitwoven_streaming_failclosed_small_tiles_large_sparse_and_f16_overflow(tmp_path: Path) -> None:
    rng = np.random.default_rng(606)
    vocab, dim = 1024, 128

    # 1) F16 scales/biases including adversarial row with F16 scale > 4094 (overflows s_hi4 = 16*s -> +inf!)
    w_f16 = mx.array(rng.standard_normal((vocab, dim)).astype(np.float32) * 0.1, dtype=mx.float16)
    qw, qs, qb = mx.quantize(w_f16, group_size=64, bits=8, mode="affine")
    mx.eval(qw, qs, qb)
    qs_np = np.asarray(qs, dtype=np.float16).copy()
    qs_np[77, 0] = np.float16(5000.0)  # 5000 * 16 = 80000 -> F16 +inf in s_hi4, MUST still recover exact finite Q8!
    qs_adv = mx.array(qs_np, dtype=mx.float16)

    packed = pack_q8_g64_to_hi4_lo4(qw, qs_adv, qb, scale_kind="F16")
    assert np.isposinf(packed["r_norm_ceil_f16"][77])

    hi_p = tmp_path / "hi4_f16.safetensors"
    lo_p = tmp_path / "lo4_f16.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    x_np = rng.standard_normal((4, dim)).astype(np.float32) * 0.2
    x_mx = mx.array(x_np, dtype=mx.float32)
    y_ref = mx.quantized_matmul(
        x_mx, qw, qs_adv.astype(mx.float32), qb.astype(mx.float32),
        transpose=True, group_size=64, bits=8, mode="affine",
    )
    mx.eval(y_ref)
    ref_np = np.asarray(y_ref, dtype=np.float32)
    ref_i1, ref_v1 = BitWovenQ8ColdLMHead._select_topk_from_scores(ref_np, None, 1)
    ref_i50, ref_v50 = BitWovenQ8ColdLMHead._select_topk_from_scores(ref_np, None, 50)

    # Small tile_rows=32 < top_k=50 exercises early-tile streaming tau_running=None & F16 overflow exact recovery
    for hi_res in (False, True):
        with BitWovenQ8ColdLMHead(
            hi_p, lo_p, vocab, hi4_resident=hi_res, lo4_resident=False, tile_rows=32, union_gate_max_frac=0.0
        ) as bw_fc:
            ids50, vals50 = bw_fc.topk_exact(x_mx, top_k=50)
            np.testing.assert_array_equal(np.asarray(ids50), ref_i50)
            np.testing.assert_allclose(np.asarray(vals50), ref_v50, rtol=0.0, atol=1e-3)
            # 1D input squeeze path
            id1_1d, val1_1d = bw_fc.topk_exact(x_mx[0], top_k=1)
            assert id1_1d.ndim == 1 and id1_1d.shape == (1,)
            np.testing.assert_array_equal(np.asarray(id1_1d), ref_i1[0])
            np.testing.assert_allclose(np.asarray(val1_1d), ref_v1[0], rtol=0.0, atol=1e-3)

    # Exercise hi4_resident=False large-sparse (> 512 union rows) delta path
    with BitWovenQ8ColdLMHead(
        hi_p, lo_p, vocab, hi4_resident=False, lo4_resident=False, tile_rows=256,
        union_gate_max_frac=1.0, page_amp_max_frac=10.0,
    ) as bw_ls:
        ids50_ls, vals50_ls = bw_ls.topk_exact(x_mx, top_k=50)
        assert bw_ls.last_stats["n_union"] > 512
        assert bw_ls.last_stats["used_sparse_lo4"] is True
        np.testing.assert_array_equal(np.asarray(ids50_ls), ref_i50)
        np.testing.assert_allclose(np.asarray(vals50_ls), ref_v50, rtol=0.0, atol=1e-3)


def test_pread_partial_chunks_and_eintr_retry_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(707)
    blob = rng.integers(0, 256, size=40000, dtype=np.uint8).tobytes()
    st_path = tmp_path / "partial_eintr.safetensors"
    data_off = _write_raw_safetensors(st_path, {"blob": ("U8", (len(blob),), blob)})
    full_file = st_path.read_bytes()

    # 1) Partial os.pread returning <= 113 bytes per call
    real_pread = os.pread
    partial_calls = 0

    def _partial_pread(fd: int, size: int, offset: int) -> bytes:
        nonlocal partial_calls
        partial_calls += 1
        return real_pread(fd, min(size, 113), offset)

    monkeypatch.setattr(os, "pread", _partial_pread)
    with SafeTensorMMap(st_path, nocache=True) as sf:
        got = sf.read(data_off + 77, 1500)
        assert got == full_file[data_off + 77 : data_off + 77 + 1500]
        assert partial_calls >= 10
    monkeypatch.undo()

    # 2) Darwin libc.pread EINTR + partial read retry loop
    if sys.platform == "darwin" and _cold_head_mod._DARWIN_LIBC_PREAD is not None:
        real_libc_pread = _cold_head_mod._DARWIN_LIBC_PREAD
        state = {"eintr_left": 2, "calls": 0}

        def _flaky_libc_pread(fd, buf_ptr, size, offset):
            state["calls"] += 1
            if state["eintr_left"] > 0:
                state["eintr_left"] -= 1
                ctypes.set_errno(errno.EINTR)
                return -1
            return real_libc_pread(fd, buf_ptr, min(int(size), 4096), offset)

        monkeypatch.setattr(_cold_head_mod, "_DARWIN_LIBC_PREAD", _flaky_libc_pread)
        with SafeTensorMMap(st_path, nocache=True) as sf2:
            got2 = sf2.read(data_off + 19, 10000)
            assert got2 == full_file[data_off + 19 : data_off + 19 + 10000]
            assert state["eintr_left"] == 0 and state["calls"] >= 5


def test_expert_offload_pool_mmap_flags_and_4t_exception_slot_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Explicit use_mmap=True honored; use_mmap=True + nocache=True rejected cleanly
    with ExpertOffloadPool() as p_def:
        assert p_def.use_mmap is False and p_def.nocache is True
    with ExpertOffloadPool(use_mmap=True) as p_mm:
        assert p_mm.use_mmap is True and p_mm.nocache is False
    with ExpertOffloadPool(use_mmap=False) as p_nc:
        assert p_nc.use_mmap is False and p_nc.nocache is True
    with ExpertOffloadPool(nocache=False) as p_c:
        assert p_c.use_mmap is True and p_c.nocache is False
    with pytest.raises(ValueError, match="Cannot combine use_mmap=True with nocache=True"):
        ExpertOffloadPool(use_mmap=True, nocache=True)

    # 2) 4T exception safety: sibling tasks complete before unwind, no slot leak, subsequent load succeeds
    rng = np.random.default_rng(808)
    num_experts, slab_cap = 16, 4
    st_path = tmp_path / "err_4t.safetensors"
    tensors = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        tensors[f"{proj}.weight"] = mx.array(rng.integers(0, 1 << 20, size=(num_experts, 64, 32), dtype=np.uint32))
        tensors[f"{proj}.scales"] = mx.array(rng.standard_normal((num_experts, 64, 2)).astype(np.float32), dtype=mx.bfloat16)
        tensors[f"{proj}.biases"] = mx.array(rng.standard_normal((num_experts, 64, 2)).astype(np.float32), dtype=mx.bfloat16)
    mx.save_safetensors(str(st_path), tensors)

    class _DummyProj(dict):
        spec = None

    class _DummySwitch:
        def __init__(self):
            self.gate_up_proj = _DummyProj()
            self.down_proj = _DummyProj()

    gu_src = {
        "gate_proj": {f: (st_path, f"gate_proj.{f}") for f in ("weight", "scales", "biases")},
        "up_proj": {f: (st_path, f"up_proj.{f}") for f in ("weight", "scales", "biases")},
    }
    dn_src = {f: (st_path, f"down_proj.{f}") for f in ("weight", "scales", "biases")}
    spec = {"group_size": 64, "bits": 4, "mode": "affine"}

    with ExpertOffloadPool(use_mmap=False, nocache=True, io_workers=4) as pool:
        sw = _DummySwitch()
        store = pool.register_layer(
            0, num_experts=num_experts, slab_capacity=slab_cap,
            gate_up_mode="split_stacked", gate_up_sources=gu_src,
            down_mode="stacked", down_sources=dn_src, gate_up_spec=spec, down_spec=spec,
        )
        store.allocate_and_bind_slab(sw)
        # Fill slab completely with {0, 1, 2, 3}
        s0, ov0 = store.ensure_experts(np.array([[0, 1, 2, 3]], dtype=np.int32))
        assert ov0 is None and np.all(s0 >= 0)

        # Inject a failure in one 4T worker while a sibling task sleeps briefly
        real_run = store._run_read_batch
        sibling_done = threading.Event()
        call_idx = {"n": 0}
        lock = threading.Lock()

        def _failing_batch(ops):
            with lock:
                idx = call_idx["n"]
                call_idx["n"] += 1
            if idx == 0:
                raise OSError("injected NVMe read error")
            time.sleep(0.02)
            real_run(ops)
            sibling_done.set()

        monkeypatch.setattr(store, "_run_read_batch", _failing_batch)
        with pytest.raises(OSError, match="injected NVMe read error"):
            store.ensure_experts(np.array([[4, 5]], dtype=np.int32))
        # W5 invariant 1: sibling thread finished BEFORE exception unwound!
        assert sibling_done.is_set()
        # W5 invariant 2: failed experts NOT marked resident, NO slab slot leaked!
        assert store.slot_of[4] == -1 and store.slot_of[5] == -1
        total_accounted = len(store._lru) + len(store._free_slots) + (slab_cap - store._next_free_slot)
        assert total_accounted == slab_cap
        assert len(store._free_slots) == 2

        # W5 invariant 3: subsequent ensure_experts reuses freed slots cleanly and succeeds!
        monkeypatch.undo()
        s1, ov1 = store.ensure_experts(np.array([[4, 5, 6, 7]], dtype=np.int32))
        assert ov1 is None and np.all(s1 >= 0)
        assert len(store._lru) == slab_cap and len(store._free_slots) == 0


def test_bitwoven_bf16_counterexample_nan_inf_b0_and_page_amp_seq_filter(tmp_path: Path) -> None:
    # 1) BLOCKER 1: Reviewer's exact GPU BF16 counterexample + large |y_hi| slack bound
    y_hi = mx.array([[0.0, 2048.0, -2048.0]], dtype=mx.float32)
    x_norm = mx.array([[8.0]], dtype=mx.float32)
    r_norm = mx.array([16.078125, 0.0, 1.0], dtype=mx.float32)
    eps_bf16 = BitWovenQ8ColdLMHead._compute_eps(None, y_hi, x_norm, r_norm, use_fp32=False)
    eps_fp32 = BitWovenQ8ColdLMHead._compute_eps(None, y_hi, x_norm, r_norm, use_fp32=True)
    mx.eval(eps_bf16, eps_fp32)
    # Counterexample: y_hi=0, r_norm=16.078125, x_norm=8.0 -> true y_q8_bf16=129.0 MUST be <= eps_bf16[0, 0]
    y_q8_bf16 = float(_round_f32_to_bf16_f32(np.array([8.0 * 16.078125], dtype=np.float32))[0])
    assert y_q8_bf16 == 129.0
    assert float(eps_bf16[0, 0].item()) >= y_q8_bf16
    # Large |y_hi|=2048 with r_norm=0: BF16 2-ULP bound = 2048 * 2/255 = 16.063 <= eps_bf16[0, 1]
    assert float(eps_bf16[0, 1].item()) >= 2048.0 * (2.0 / 255.0)
    # FP32 also carries non-zero |y_hi| ULP slack when r_norm=0
    assert float(eps_fp32[0, 1].item()) > 0.1

    # 2) BLOCKER 2: _select_topk_from_scores NaN / +inf / -inf crash-free deterministic ordering
    scores = np.array(
        [
            [np.nan, 3.0, np.nan, 5.0, np.nan, -np.inf, np.inf, 3.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    ids5, vals5 = BitWovenQ8ColdLMHead._select_topk_from_scores(scores, None, 5)
    assert ids5.shape == (2, 5)
    # Row 0: +inf (6), 5.0 (3), 3.0 tie -> lowest id first (1 then 7), -inf (5)
    assert ids5[0].tolist() == [6, 3, 1, 7, 5]
    # Row 1: all NaN -> lowest IDs deterministically without ValueError!
    assert ids5[1].tolist() == [0, 1, 2, 3, 4]
    assert np.all(np.isnan(vals5[1]))
    ids1, _ = BitWovenQ8ColdLMHead._select_topk_from_scores(scores, None, 1)
    assert ids1[:, 0].tolist() == [6, 0]

    # 3) BLOCKER 4 (page_amp_fallback keeps union_ids via seq_filtered_union) + W8 (B=0, bad shape, zero-norm, negative scale)
    rng = np.random.default_rng(909)
    vocab, dim = 1024, 128
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.08
    anchor = rng.standard_normal(dim).astype(np.float32)
    anchor /= np.linalg.norm(anchor)
    for j in range(16):
        w_np[j] = anchor * 0.9 + rng.standard_normal(dim).astype(np.float32) * 0.02
    qw, qs, qb = mx.quantize(mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine")
    mx.eval(qw, qs, qb)
    # Inject a negative scale on row 5 to verify negative scales never break exactness!
    qs_f32_np = np.asarray(qs.astype(mx.float32), dtype=np.float32).copy()
    qs_f32_np[5, 0] = -abs(qs_f32_np[5, 0]) - 1e-3
    qs_neg = mx.array(qs_f32_np, dtype=mx.bfloat16)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs_neg, qb)
    hi_p = tmp_path / "hi4_edge.safetensors"
    lo_p = tmp_path / "lo4_edge.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    # Corrupt shape validation in __init__ (W8)
    bad_lo_p = tmp_path / "lo4_bad.safetensors"
    _write_raw_safetensors(
        bad_lo_p,
        {
            "lm_head.w_lo4": ("U32", (vocab, 1), np.zeros((vocab, 1), dtype=np.uint32).tobytes()),
            "lm_head.scales": ("BF16", (vocab, 2), np.zeros((vocab, 2), dtype=np.uint16).tobytes()),
            "lm_head.biases": ("BF16", (vocab, 2), np.zeros((vocab, 2), dtype=np.uint16).tobytes()),
        },
    )
    with pytest.raises(ValueError, match="Invalid lm_head.w_lo4"):
        BitWovenQ8ColdLMHead(hi_p, bad_lo_p)

    x_skew = mx.array(np.stack([anchor * 3.0, np.zeros(dim, dtype=np.float32)]), dtype=mx.float32)
    y_ref = mx.quantized_matmul(
        x_skew, qw, qs_neg.astype(mx.float32), qb.astype(mx.float32),
        transpose=True, group_size=64, bits=8, mode="affine",
    )
    mx.eval(y_ref)
    ref_i1, ref_v1 = BitWovenQ8ColdLMHead._select_topk_from_scores(np.asarray(y_ref, dtype=np.float32), None, 1)

    # Force page_amp_fallback via tiny page_amp_max_frac=0.0001 while union gate stays open (<= 0.35)!
    for hi_res in (False, True):
        with BitWovenQ8ColdLMHead(
            hi_p, lo_p, vocab, hi4_resident=hi_res, lo4_resident=False,
            tile_rows=256, page_amp_max_frac=0.0001,
        ) as bw:
            # W8: B=0 empty batch returns empty cleanly without disk I/O
            e_ids, e_vals = bw.topk_exact(mx.zeros((0, dim), dtype=mx.float32), top_k=5)
            assert e_ids.shape == (0, 5) and e_vals.shape == (0, 5)
            assert bw.last_stats["lo4_bytes_read"] == 0
            # W8: mismatched hidden dim raises ValueError
            with pytest.raises(ValueError, match="Expected hidden"):
                bw.topk_exact(mx.zeros((1, dim + 8), dtype=mx.float32), top_k=1)
            # BLOCKER 4: page_amp_fallback keeps union_ids via seq_filtered_union & skips empty tiles!
            ids_f, vals_f = bw.topk_exact(x_skew[:1], top_k=1)
            np.testing.assert_array_equal(np.asarray(ids_f), ref_i1[:1])
            np.testing.assert_allclose(np.asarray(vals_f), ref_v1[:1], rtol=0.0, atol=1e-5)
            assert bw.last_stats["page_amp_fallback"] is True
            assert bw.last_stats["used_sparse_lo4"] is True
            assert bw.last_stats["lo4_io_mode"] == "seq_filtered_union"
            assert bw.last_stats["lo4_bytes_read"] < bw.last_stats["lo4_bytes_full"]
            # Zero-norm input (x=0) exactness
            ids_z, vals_z = bw.topk_exact(x_skew[1:2], top_k=1)
            np.testing.assert_array_equal(np.asarray(ids_z), ref_i1[1:2])
            np.testing.assert_allclose(np.asarray(vals_z), ref_v1[1:2], rtol=0.0, atol=1e-5)

    # Exercise hi4_resident=True large-union (> 4096 rows) delta path (avoids large CPU byte-shuffle)
    v_big, d_big = 5120, 64
    w_big = mx.array(rng.standard_normal((v_big, d_big)).astype(np.float32) * 0.05, dtype=mx.bfloat16)
    qw_b, qs_b, qb_b = mx.quantize(w_big, group_size=64, bits=8, mode="affine")
    mx.eval(qw_b, qs_b, qb_b)
    packed_b = pack_q8_g64_to_hi4_lo4(qw_b, qs_b, qb_b)
    hi_pb = tmp_path / "hi4_big.safetensors"
    lo_pb = tmp_path / "lo4_big.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_pb, lo_pb, packed_b)
    x_big = mx.array(rng.standard_normal((16, d_big)).astype(np.float32) * 0.1, dtype=mx.float32)
    y_big_ref = mx.quantized_matmul(
        x_big, qw_b, qs_b.astype(mx.float32), qb_b.astype(mx.float32),
        transpose=True, group_size=64, bits=8, mode="affine",
    )
    mx.eval(y_big_ref)
    ref_b50, _ = BitWovenQ8ColdLMHead._select_topk_from_scores(np.asarray(y_big_ref, dtype=np.float32), None, 50)
    with BitWovenQ8ColdLMHead(
        hi_pb, lo_pb, v_big, hi4_resident=True, lo4_resident=False,
        tile_rows=2048, union_gate_max_frac=1.0, page_amp_max_frac=0.0001,
    ) as bw_big:
        ids_b50, _ = bw_big.topk_exact(x_big, top_k=50)
        assert bw_big.last_stats["n_union"] > 4096
        assert bw_big.last_stats["lo4_io_mode"] == "seq_filtered_union"
        np.testing.assert_array_equal(np.asarray(ids_b50), ref_b50)

    # NIT 10: verify Part B symbols are lazily exported from fast_shared top-level package
    for sym in (
        "BitWovenQ8ColdLMHead",
        "ceil_f16_norms",
        "pack_q8_g64_to_hi4_lo4",
        "reweave_hi4_lo4_to_q8_np",
        "reweave_hi4_lo4_to_q8_mx",
        "save_q8_g64_bitwoven_safetensors",
        "should_use_sparse_lo4",
    ):
        assert hasattr(fast_shared, sym), f"Missing lazy export fast_shared.{sym}"


