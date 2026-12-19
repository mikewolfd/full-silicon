"""Metal 4 Placement Sparse hardware parity & isolated `phys_footprint` tests for Qwen4 QSA (`fs-kbvx`).

Verifies on Apple Silicon Metal 4 (`MTLSparsePageSize16`, both `MTL_DEBUG_LAYER=0` and `1`):
  1. Synthetic 10L Qwen4 QSA (`n_kv=2, hd=256, n_heads=16, index_head_dim=128, ratio=4`)
     0.0 ULP bitwise GPU parity vs dense `BatchQSAKVCache` across `bf16`, `q8`, and `q4_quarot`
     (`bf16_window=False` and `True`), exercising:
       - `append` (uniform T>1, ragged same-start, ragged diff-start, T=1 decode),
       - `append_b1` + `_flush_hot_to_quant` + `_call_fast_b1` (`sparse_gather_sdpa_4d_th_qsa_blocks[_batched]_metal`),
       - `indexed_prefill` (`T>1` sparse prefill with `comp > block_topk`, zero read-kernel edits),
       - `restore_slot` and `_snapshot_slot(..., borrow=True)` safe CPU readback after close,
       - `alias_prefix_from_slot` + GPU CoW isolation (`0.0 ULP` untouched source slot),
       - 10L multi-layer `ensure_qwen4_sparse_pages`, `reset_qwen4_sparse_slots`, and `close_qwen4_sparse_cache`,
       - `pool.allocated_phys_pages == 0` and `live_sparse_array_count() == 0` after teardown.
  2. Isolated subprocess `phys_footprint` cut (`10L, B=8, cap=8192, n_kv=2, hd=256, bf16`,
     skewed active lengths `[512, 128, 64, 32, 0, 0, 0, 0]`) verifying `>= 80%` RAM cut.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.sparse_kv import (
    SparseKvPagePool,
    live_sparse_array_count,
    probe_sparse_kv_capabilities,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Qwen4SparseAttention,
    close_qwen4_sparse_cache,
    collect_qwen4_sparse_kv_stats,
    ensure_qwen4_sparse_pages,
    reset_qwen4_sparse_slots,
)

pytestmark = pytest.mark.gpu_ane


@pytest.fixture(scope="module")
def _require_sparse_gpu():
    if os.environ.get("FAST_SILICON_CPU_ONLY", "").strip() in ("1", "true", "yes"):
        pytest.skip("FAST_SILICON_CPU_ONLY=1")
    caps = probe_sparse_kv_capabilities()
    if not caps.available:
        pytest.skip(f"Metal 4 Placement Sparse unavailable: {caps.reason}")
    return caps


def _assert_zero_ulp_gpu(a: mx.array, b: mx.array) -> None:
    mx.eval(a, b)  # guard: allow-eval
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (mx.bfloat16, mx.float16):
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item(), (
            f"Non-zero ULP mismatch for {a.dtype}: max_abs="
            f"{float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())}"
        )
    else:
        assert mx.array_equal(a, b).item()


@pytest.mark.parametrize(
    ("kv_mode", "bf16_window"),
    [
        ("bf16", False),
        ("q8", False),
        ("q8", True),
        ("q4_quarot", False),
        ("q4_quarot", True),
    ],
)
def test_qsa_10l_gpu_zero_ulp_parity_all_write_and_read_kernels(
    _require_sparse_gpu, kv_mode: str, bf16_window: bool
) -> None:
    mx.random.seed(2026)
    n_layers = 10
    b_slots, cap = 4, 256
    n_heads, n_kv, hd = 16, 2, 256
    idx_heads, idx_d, ratio, topk = 4, 128, 4, 16
    hidden = 512

    # Shared attention weights across 10 synthetic QSA layers (exercises real Metal read kernels).
    attn = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=hd,
        index_heads=idx_heads,
        index_head_dim=idx_d,
        block_topk=topk,
        compress_ratio=ratio,
    )
    attn.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(attn.parameters())  # guard: allow-eval

    dense_layers = [
        BatchQSAKVCache(
            b_slots,
            cap,
            n_kv,
            hd,
            idx_d,
            compress_ratio=ratio,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=8,
            n_hot=32,
            layer_idx=li,
        )
        for li in range(n_layers)
    ]

    with SparseKvPagePool(budget_bytes=128 << 20, slab_pages=128) as pool:
        sparse_layers = [
            BatchQSAKVCache(
                b_slots,
                cap,
                n_kv,
                hd,
                idx_d,
                compress_ratio=ratio,
                kv_mode=kv_mode,
                group_size=64,
                bf16_window=bf16_window,
                n_sinks=8,
                n_hot=32,
                layer_idx=li,
                sparse_pool=pool,
            )
            for li in range(n_layers)
        ]
        sparse_wrap = SimpleNamespace(layers=sparse_layers)
        try:
            # 1) Ragged prefill exceeding block_topk (80 tokens > 16*4=64) across slots (0, 2)
            #    Exercises ragged scatter_prefill + sparse QSA `indexed_prefill` / dense paths!
            x_pf = (mx.random.normal((2, 80, hidden)) * 0.1).astype(mx.bfloat16)
            mx.eval(x_pf)  # guard: allow-eval
            ensure_qwen4_sparse_pages(sparse_wrap, (0, 2), (0, 0), (80, 72))
            for li in range(n_layers):
                yd = attn(x_pf, cache=dense_layers[li], slot_ids=(0, 2), valid_lengths=(80, 72))
                ys = attn(x_pf, cache=sparse_layers[li], slot_ids=(0, 2), valid_lengths=(80, 72))
                _assert_zero_ulp_gpu(yd, ys)

            # Slots 1 and 3 remain completely unmapped across all 10 layers!
            for li in range(n_layers):
                assert sparse_layers[li]._sparse is not None
                assert sparse_layers[li]._sparse.slot_mapped_pages(1) == (0, 0)
                assert sparse_layers[li]._sparse.slot_mapped_pages(3) == (0, 0)

            # 2) Multi-token T=12 sparse append with differing starts (80 vs 72) -> exercises
            #    scatter_decode(s_len=12) + `indexed_prefill` read kernels on GPU!
            x_mid = (mx.random.normal((2, 12, hidden)) * 0.1).astype(mx.bfloat16)
            mx.eval(x_mid)  # guard: allow-eval
            ensure_qwen4_sparse_pages(sparse_wrap, (0, 2), (80, 72), 12)
            for li in range(n_layers):
                yd = attn(x_mid, cache=dense_layers[li], slot_ids=(0, 2))
                ys = attn(x_mid, cache=sparse_layers[li], slot_ids=(0, 2))
                _assert_zero_ulp_gpu(yd, ys)

            # 3) T=1 batched sparse decode steps -> exercises `sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal`
            for step in range(4):
                x_dec = (mx.random.normal((2, 1, hidden)) * 0.1).astype(mx.bfloat16)
                mx.eval(x_dec)  # guard: allow-eval
                ensure_qwen4_sparse_pages(sparse_wrap, (0, 2), (92 + step, 84 + step), 1)
                for li in range(n_layers):
                    yd = attn(x_dec, cache=dense_layers[li], slot_ids=(0, 2))
                    ys = attn(x_dec, cache=sparse_layers[li], slot_ids=(0, 2))
                    _assert_zero_ulp_gpu(yd, ys)

            # 4) Snapshot (with borrow=True!) -> reset slot 0 -> restore into slot 1 -> decode parity
            snaps_d = [dense_layers[li].snapshot_slot(0) for li in range(n_layers)]
            snaps_s = [
                sparse_layers[li]._snapshot_slot(0, stop=None, materialize=True, borrow=True)
                for li in range(n_layers)
            ]
            reset_qwen4_sparse_slots(sparse_wrap, (0,), force_unmap=True)
            for li in range(n_layers):
                sparse_layers[li].reset_slots((0,), _skip_sparse=True)
                assert sparse_layers[li]._sparse.slot_mapped_pages(0) == (0, 0)
                dense_layers[li].restore_slot(1, snaps_d[li], indexer=attn.indexer)
                sparse_layers[li].restore_slot(1, snaps_s[li], indexer=attn.indexer)

            # Verify detached snapshot arrays are readable on CPU cleanly (PrefixDiskStore safety)
            first_k = snaps_s[0].k[0] if isinstance(snaps_s[0].k, tuple) else snaps_s[0].k
            arr_cpu = np.asarray(first_k.view(mx.uint16) if first_k.dtype == mx.bfloat16 else first_k)
            assert arr_cpu.shape[1] == 96

            x_post = (mx.random.normal((1, 1, hidden)) * 0.1).astype(mx.bfloat16)
            mx.eval(x_post)  # guard: allow-eval
            for li in range(n_layers):
                yd = attn(x_post, cache=dense_layers[li], slot_ids=(1,))
                ys = attn(x_post, cache=sparse_layers[li], slot_ids=(1,))
                _assert_zero_ulp_gpu(yd, ys)

            # 5) Check telemetry stats before teardown
            st = collect_qwen4_sparse_kv_stats(sparse_wrap, pool, mode=True)
            assert st["active"] is True and st["qsa_layers"] == n_layers
            assert st["physical_mapped_bytes"] < st["virtual_reserved_bytes"]
        finally:
            close_qwen4_sparse_cache(sparse_wrap)
            mx.synchronize()
            gc.collect()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qsa_b1_fast_path_and_hot_seal_gpu_zero_ulp_parity(
    _require_sparse_gpu, kv_mode: str
) -> None:
    mx.random.seed(909)
    n_heads, n_kv, hd = 16, 2, 256
    idx_heads, idx_d, ratio, topk = 4, 128, 4, 16
    hidden = 512

    attn = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=hd,
        index_heads=idx_heads,
        index_head_dim=idx_d,
        block_topk=topk,
        compress_ratio=ratio,
    )
    attn.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(attn.parameters())  # guard: allow-eval

    bf16_win = kv_mode != "bf16"
    dense = QSAKVCache(
        160, n_kv, hd, idx_d, compress_ratio=ratio, kv_mode=kv_mode, group_size=64, bf16_window=bf16_win, n_sinks=8, n_hot=16
    )
    with SparseKvPagePool(budget_bytes=32 << 20, slab_pages=64) as pool:
        sparse = QSAKVCache(
            160,
            n_kv,
            hd,
            idx_d,
            compress_ratio=ratio,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_win,
            n_sinks=8,
            n_hot=16,
            sparse_pool=pool,
        )
        try:
            # Prefill 68 tokens (> 16*4=64 so decode enters sparse block gather), then run 24 fast_b1 steps
            # (crossing n_hot=16 to trigger _flush_hot_to_quant on Metal GPU!).
            x_pf = (mx.random.normal((1, 68, hidden)) * 0.1).astype(mx.bfloat16)
            mx.eval(x_pf)  # guard: allow-eval
            _assert_zero_ulp_gpu(attn(x_pf, cache=dense), attn(x_pf, cache=sparse))
            for _ in range(24):
                x1 = (mx.random.normal((1, 1, hidden)) * 0.1).astype(mx.bfloat16)
                mx.eval(x1)  # guard: allow-eval
                yd = attn(x1, cache=dense, fast_b1=True)
                ys = attn(x1, cache=sparse, fast_b1=True)
                _assert_zero_ulp_gpu(yd, ys)
        finally:
            sparse.close()
            mx.synchronize()
            gc.collect()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_qsa_gpu_alias_and_cow_isolation(_require_sparse_gpu, kv_mode: str) -> None:
    mx.random.seed(77)
    n_kv, hd, idx_d = 2, 256, 128
    # bf16 tpp=16 (16 KiB page); q4_quarot w tpp=64, s/b tpp=1024 -> lcm=1024.
    prefix_len = 32 if kv_mode == "bf16" else 1024
    cap = prefix_len + 64
    with SparseKvPagePool(budget_bytes=64 << 20, slab_pages=64) as pool:
        cache = BatchQSAKVCache(
            3,
            cap,
            n_kv,
            hd,
            idx_d,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=(kv_mode == "q4_quarot"),
            sparse_pool=pool,
        )
        try:
            k_pre = (mx.random.normal((1, prefix_len, n_kv, hd)) * 0.2).astype(mx.bfloat16)
            v_pre = (mx.random.normal((1, prefix_len, n_kv, hd)) * 0.2).astype(mx.bfloat16)
            ik_pre = (mx.random.normal((1, prefix_len, idx_d)) * 0.2).astype(mx.bfloat16)
            cache.append(k_pre, v_pre, ik_pre, slot_ids=(0,))
            k0_orig, v0_orig = cache.dequantize_slot_kv((0,), prefix_len)
            mx.eval(k0_orig, v0_orig)  # guard: allow-eval

            pages_before = pool.allocated_phys_pages
            assert cache.alias_prefix_from_slot(0, 1, prefix_len) == prefix_len
            assert pool.allocated_phys_pages == pages_before
            k1_al, v1_al = cache.dequantize_slot_kv((1,), prefix_len)
            _assert_zero_ulp_gpu(k0_orig, k1_al)
            _assert_zero_ulp_gpu(v0_orig, v1_al)

            # Trim 4 tokens on slot 1 and overwrite -> triggers real Metal GPU CoW!
            cows0 = pool.cow_copies_total
            cache.trim(4, slot_ids=(1,))
            k_div = (mx.random.normal((1, 8, n_kv, hd)) * 0.5).astype(mx.bfloat16)
            v_div = (mx.random.normal((1, 8, n_kv, hd)) * 0.5).astype(mx.bfloat16)
            ik_div = (mx.random.normal((1, 8, idx_d)) * 0.5).astype(mx.bfloat16)
            cache.append(k_div, v_div, ik_div, slot_ids=(1,))
            assert pool.cow_copies_total > cows0

            k0_after, v0_after = cache.dequantize_slot_kv((0,), prefix_len)
            _assert_zero_ulp_gpu(k0_orig, k0_after)
            _assert_zero_ulp_gpu(v0_orig, v0_after)

            # Export & attach into slot 2
            chunk = cache.export_prefix_pages(0, 0, prefix_len)
            assert cache.attach_aliased_prefix_pages(2, chunk, start_tok=0) == prefix_len
            cache.offsets[2] = prefix_len
            cache._hot_sealed_end[2] = prefix_len
            k_planes = cache.k_buf if isinstance(cache.k_buf, tuple) else (cache.k_buf,)
            v_planes = cache.v_buf if isinstance(cache.v_buf, tuple) else (cache.v_buf,)
            for kp, vp in zip(k_planes, v_planes):
                _assert_zero_ulp_gpu(kp[0, :prefix_len], kp[2, :prefix_len])
                _assert_zero_ulp_gpu(vp[0, :prefix_len], vp[2, :prefix_len])
            if not cache.has_bf16_window:
                k2_att, v2_att = cache.dequantize_slot_kv((2,), prefix_len)
                _assert_zero_ulp_gpu(k0_orig, k2_att)
                _assert_zero_ulp_gpu(v0_orig, v2_att)
            chunk.release()
        finally:
            cache.close()
            mx.synchronize()
            gc.collect()
        assert pool.allocated_phys_pages == 0


def _run_isolated_footprint_probe(mode: str) -> dict[str, float]:
    script = r"""
import gc, json, sys
import mlx.core as mx
from fast_shared.bench import probe_task_vm_info
from fast_shared.sparse_kv import SparseKvPagePool, live_sparse_array_count
from fast_qwen4.qsa import BatchQSAKVCache, close_qwen4_sparse_cache

mode = sys.argv[1]
n_layers, b_slots, cap, n_kv, hd, idx_d = 10, 8, 8192, 2, 256, 128
skew_lens = [512, 128, 64, 32, 0, 0, 0, 0]

# Warm up MLX Metal runtime cleanly before baseline measurement.
mx.eval(mx.zeros((16,), dtype=mx.bfloat16))
mx.synchronize()
gc.collect()
base_fp = int(probe_task_vm_info()["phys_footprint_bytes"])

pool = SparseKvPagePool(budget_bytes=256 << 20, slab_pages=1024) if mode == "sparse" else None
caches = [
    BatchQSAKVCache(
        b_slots, cap, n_kv, hd, idx_d,
        kv_mode="bf16", index_tail_ring=32, layer_idx=li,
        sparse_pool=pool,
    )
    for li in range(n_layers)
]
# Populate skewed active slots (4 active, 4 idle) and materialize all live KV tensors.
k_max = mx.ones((1, 512, n_kv, hd), dtype=mx.bfloat16)
v_max = mx.ones((1, 512, n_kv, hd), dtype=mx.bfloat16)
ik_max = mx.ones((1, 512, idx_d), dtype=mx.bfloat16)
mx.eval(k_max, v_max, ik_max)
for s, ln in enumerate(skew_lens):
    if ln <= 0:
        continue
    ks, vs, iks = k_max[:, :ln], v_max[:, :ln], ik_max[:, :ln]
    for c in caches:
        c.append(ks, vs, iks, slot_ids=(s,))
mx.eval(*[c.k_buf for c in caches], *[c.v_buf for c in caches])
mx.synchronize()

peak_fp = int(probe_task_vm_info()["phys_footprint_bytes"])
alloc_kv_b = sum(c.allocated_kv_nbytes() for c in caches)
virt_kv_b = sum(c.virtual_kv_nbytes for c in caches)
pool_phys_b = int(pool.stats()["physical_mapped_bytes"]) if pool is not None else 0
pool_heap_b = int(pool.stats()["allocated_heap_bytes"]) if pool is not None else 0

if pool is not None:
    close_qwen4_sparse_cache(caches, owned_pool=pool)
del caches, k_max, v_max, ik_max
mx.synchronize()
gc.collect()
live_after = int(live_sparse_array_count())

print(json.dumps({
    "mode": mode,
    "base_mib": round(base_fp / (1 << 20), 2),
    "peak_mib": round(peak_fp / (1 << 20), 2),
    "delta_mib": round((peak_fp - base_fp) / (1 << 20), 2),
    "allocated_kv_mib": round(alloc_kv_b / (1 << 20), 2),
    "virtual_kv_mib": round(virt_kv_b / (1 << 20), 2),
    "pool_phys_mib": round(pool_phys_b / (1 << 20), 2),
    "pool_heap_mib": round(pool_heap_b / (1 << 20), 2),
    "live_sparse_arrays_after_close": live_after,
}))
"""
    env = dict(os.environ)
    env.pop("FAST_SILICON_CPU_ONLY", None)
    proc = subprocess.Popen(
        [sys.executable, "-c", script, mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=120)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
        raise
    assert proc.returncode == 0, f"Footprint probe ({mode}) failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    last_line = [ln for ln in out.strip().splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def test_qsa_10l_isolated_phys_footprint_cut(_require_sparse_gpu) -> None:
    dense_r = _run_isolated_footprint_probe("dense")
    sparse_r = _run_isolated_footprint_probe("sparse")
    cut_pct = (1.0 - sparse_r["delta_mib"] / dense_r["delta_mib"]) * 100.0 if dense_r["delta_mib"] > 0 else 0.0
    print(
        f"\n[fs-kbvx 10L B=8 cap=8192 phys_footprint] "
        f"dense_delta={dense_r['delta_mib']:.1f} MiB "
        f"sparse_delta={sparse_r['delta_mib']:.1f} MiB "
        f"cut={cut_pct:.1f}% "
        f"(pool_phys={sparse_r['pool_phys_mib']:.1f} MiB, pool_heap={sparse_r['pool_heap_mib']:.1f} MiB, "
        f"live_after={sparse_r['live_sparse_arrays_after_close']})"
    )
    assert sparse_r["live_sparse_arrays_after_close"] == 0
    assert dense_r["delta_mib"] > 900.0, f"Expected ~1.3 GiB dense 10L KV delta, got {dense_r}"
    assert cut_pct >= 80.0, f"Expected >= 80% phys_footprint cut, got {cut_pct:.1f}% ({dense_r} vs {sparse_r})"
