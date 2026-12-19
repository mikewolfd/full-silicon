"""Pure-CPU regression tests for `fs-opa7`: O(N^2) division-free Tree-WY & `const_device` fixes."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import re

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.gdn_kernels as gdn_k
from fast_shared import spill_guard as sg
from fast_shared.gdn_kernels import (
    ReplaySsmRingBuffer,
    gdn_replay_ssm_flush,
    gdn_tree_wy_verify,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _sequential_tree_ref_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    s0: np.ndarray | None,
    parents: np.ndarray,
) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Exact FP64 sequential GDN recurrence along arbitrary tree parent pointers `[B, N]`."""
    b_sz, n_len, hk, dk = q.shape
    hv, dv = v.shape[2], v.shape[3]
    rep = hv // hk
    qf = np.repeat(q, rep, axis=2).astype(np.float64)
    kf = np.repeat(k, rep, axis=2).astype(np.float64)
    vf = v.astype(np.float64)
    gf = g.astype(np.float64)
    bf = beta.astype(np.float64)
    p2d = np.broadcast_to(np.asarray(parents, dtype=np.int32), (b_sz, n_len))

    out = np.empty((b_sz, n_len, hv, dv), dtype=np.float64)
    all_states: list[list[np.ndarray]] = []
    for b in range(b_sz):
        s_init = (
            np.zeros((hv, dv, dk), dtype=np.float64)
            if s0 is None
            else s0[b].astype(np.float64, copy=True)
        )
        b_states: list[np.ndarray] = []
        for t in range(n_len):
            pt = int(p2d[b, t])
            s_prev = s_init if (pt < 0 or pt >= t) else b_states[pt]
            st = s_prev * gf[b, t][:, None, None]
            kv_mem = np.matmul(st, kf[b, t][:, :, None])[..., 0]
            delta = (vf[b, t] - kv_mem) * bf[b, t][:, None]
            st = st + delta[:, :, None] * kf[b, t][:, None, :]
            out[b, t] = np.matmul(st, qf[b, t][:, :, None])[..., 0]
            b_states.append(st)
        all_states.append(b_states)
    return out, all_states


def _make_depth8_tree() -> list[int]:
    """Shared root (node 0) with three depth-8 branches (25 nodes total)."""
    parents = [-1]
    for _ in range(3):
        prev = 0
        for _ in range(8):
            parents.append(prev)
            prev = len(parents) - 1
    return parents


def _make_unit_keys(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    *,
    collinear_cos: float | None = None,
) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    if collinear_cos is not None:
        base = rng.standard_normal((shape[0], 1, shape[2], shape[3])).astype(np.float32)
        base /= np.maximum(np.linalg.norm(base, axis=-1, keepdims=True), 1e-8)
        noise = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        w = float(np.sqrt(max(0.0, 1.0 - collinear_cos**2)))
        x = collinear_cos * base + w * noise
    norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return (x / norms).astype(np.float32)


@pytest.mark.parametrize("n_len", [1, 2, 3, 4, 7, 8, 13, 16, 25, 32])
def test_invert_unit_lower_tri_block_doubling_cpu(n_len: int) -> None:
    """Block-doubling `_invert_unit_lower_tri` matches `(I + L)^{-1}` for arbitrary `N`."""
    rng = np.random.default_rng(700 + n_len)
    l_np = np.tril(rng.standard_normal((2, 3, n_len, n_len)).astype(np.float32) * 0.15, k=-1)
    inv_mx = gdn_k._invert_unit_lower_tri(mx.array(l_np))
    mx.eval(inv_mx)
    inv_np = np.asarray(inv_mx)
    m_np = np.eye(n_len, dtype=np.float32)[None, None, :, :] + l_np
    prod = np.matmul(m_np, inv_np)
    eye = np.broadcast_to(np.eye(n_len, dtype=np.float32), prod.shape)
    assert float(np.max(np.abs(prod - eye))) <= 1e-5


def test_tree_wy_select_max_n_buckets_cpu() -> None:
    """`_select_tree_wy_max_n` rounds to `{8, 16, 32}` compact TG-SRAM buckets."""
    for n in range(1, 9):
        assert gdn_k._select_tree_wy_max_n(n) == 8
    for n in range(9, 17):
        assert gdn_k._select_tree_wy_max_n(n) == 16
    for n in range(17, 33):
        assert gdn_k._select_tree_wy_max_n(n) == 32
    assert gdn_k._select_tree_wy_max_n(33) == 32


@pytest.mark.parametrize(
    "case_name,parents,g_mode",
    [
        ("chain_n8_g0_mid", [-1] + list(range(7)), "mid_zero"),
        ("chain_n16_g0_root", [-1] + list(range(15)), "root_zero"),
        ("chain_n32_g0_multi", [-1] + list(range(31)), "multi_zero"),
        ("chain_n16_g0_all", [-1] + list(range(15)), "all_zero"),
        ("depth8_tree_normal", _make_depth8_tree(), "normal"),
        ("depth8_tree_g0_sentinels", _make_depth8_tree(), "depth8_zero"),
        ("depth8_tree_extreme_1e-6", _make_depth8_tree(), "extreme"),
    ],
)
def test_tree_wy_division_free_g0_and_depth8_sentinels_cpu(
    case_name: str,
    parents: list[int],
    g_mode: str,
) -> None:
    """Mandatory `g=0.0` & depth-8 tree sentinels hit `<= 1e-5` FP32 parity with zero NaNs."""
    rng = np.random.default_rng(sum(ord(c) for c in case_name))
    b_sz, n_len, hk, hv, dk, dv = 2, len(parents), 2, 4, 32, 32
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.4
    beta_np = rng.uniform(0.1, 0.9, size=(b_sz, n_len, hv)).astype(np.float32)
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.25

    g_np = rng.uniform(0.3, 0.99, size=(b_sz, n_len, hv)).astype(np.float32)
    if g_mode == "mid_zero":
        g_np[:, n_len // 2, :] = 0.0
    elif g_mode == "root_zero":
        g_np[:, 0, :] = 0.0
    elif g_mode == "multi_zero":
        g_np[:, 0, :] = 0.0
        g_np[:, 7, :] = 0.0
        g_np[:, 19, :] = 0.0
        g_np[:, 31, :] = 0.0
    elif g_mode == "all_zero":
        g_np[...] = 0.0
    elif g_mode == "depth8_zero":
        g_np[:, 0, :] = 0.0
        g_np[:, 4, :] = 0.0
        g_np[:, 12, :] = 0.0
        g_np[:, 24, :] = 0.0
    elif g_mode == "extreme":
        g_np[:, ::3, :] = 1e-6
        g_np[:, 1::3, :] = 0.9999
        g_np[:, 5, :] = 0.0

    p_arr = np.asarray(parents, dtype=np.int32)
    y_ref, _ = _sequential_tree_ref_f64(q_np, k_np, v_np, g_np, beta_np, s0_np, p_arr)

    s0_mx = mx.array(s0_np)
    s0_before = np.array(np.asarray(s0_mx), copy=True)
    y_wy, vt_wy = gdn_tree_wy_verify(
        mx.array(q_np),
        mx.array(k_np),
        mx.array(v_np),
        mx.array(g_np),
        mx.array(beta_np),
        s0_mx,
        p_arr,
        state_mode="fp32",
        exact_order=False,
    )
    mx.eval(y_wy, vt_wy, s0_mx)

    # Deferred commit invariant: S_0 MUST stay bit-identically untouched!
    np.testing.assert_array_equal(np.asarray(s0_mx), s0_before)
    assert bool(mx.all(mx.isfinite(y_wy)))
    assert bool(mx.all(mx.isfinite(vt_wy)))
    err = float(np.max(np.abs(np.asarray(y_wy) - y_ref)))
    assert err <= 1e-5, f"{case_name}: err={err:.3e} > 1e-5"


@pytest.mark.parametrize("collinear_cos", [0.99, 1.0])
def test_tree_wy_collinear_beta1_depth8_cpu(collinear_cos: float) -> None:
    """Collinear keys (`cos=0.99/1.0`) with `beta=1.0` stay stable (`<= 1e-5`) on depth-8 trees."""
    rng = np.random.default_rng(808 if collinear_cos < 1.0 else 809)
    parents = _make_depth8_tree()
    b_sz, n_len, hk, hv, dk, dv = 1, len(parents), 2, 4, 32, 32
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk), collinear_cos=collinear_cos) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk), collinear_cos=collinear_cos)
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.3
    g_np = rng.uniform(0.5, 0.99, size=(b_sz, n_len, hv)).astype(np.float32)
    g_np[:, 3, :] = 0.0
    beta_np = np.ones((b_sz, n_len, hv), dtype=np.float32)
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.15

    y_ref, _ = _sequential_tree_ref_f64(q_np, k_np, v_np, g_np, beta_np, s0_np, np.asarray(parents))
    y_wy, vt_wy = gdn_tree_wy_verify(
        mx.array(q_np),
        mx.array(k_np),
        mx.array(v_np),
        mx.array(g_np),
        mx.array(beta_np),
        mx.array(s0_np),
        parents,
        state_mode="fp32",
        exact_order=False,
    )
    mx.eval(y_wy, vt_wy)
    assert bool(mx.all(mx.isfinite(y_wy))) and bool(mx.all(mx.isfinite(vt_wy)))
    assert float(np.max(np.abs(np.asarray(y_wy) - y_ref))) <= 1e-5


def test_tree_wy_nan_padded_ragged_ring_deferred_commit_cpu() -> None:
    """NaN-padded ragged `ring_k`/`ring_v_tilde` beyond `ring_lengths` cannot poison verify, and `S_0` stays read-only."""
    rng = np.random.default_rng(911)
    b_sz, m_cap, n_len, hk, hv, dk, dv = 2, 10, 8, 2, 4, 32, 32
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.2
    rk_np = _make_unit_keys(rng, (b_sz, m_cap, hk, dk))
    rv_np = rng.standard_normal((b_sz, m_cap, hv, dv)).astype(np.float32) * 0.25
    rg_np = rng.uniform(0.7, 0.98, size=(b_sz, m_cap, hv)).astype(np.float32)
    rlg_np = np.log(rg_np).astype(np.float32)

    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.3
    g_np = rng.uniform(0.6, 0.99, size=(b_sz, n_len, hv)).astype(np.float32)
    g_np[:, 3, :] = 0.0
    beta_np = rng.uniform(0.1, 0.8, size=(b_sz, n_len, hv)).astype(np.float32)
    parents = np.array([-1, 0, 1, 2, -1, 4, 5, 6], dtype=np.int32)

    r_lens = np.array([6, 0], dtype=np.int32)

    # Inject NaNs into padded tail positions beyond per-slot ring_lengths.
    rk_nan = rk_np.copy()
    rv_nan = rv_np.copy()
    rlg_nan = rlg_np.copy()
    rk_nan[0, 6:] = np.nan
    rv_nan[0, 6:] = np.nan
    rlg_nan[0, 6:] = np.nan
    rk_nan[1, :] = np.nan
    rv_nan[1, :] = np.nan
    rlg_nan[1, :] = np.nan

    s0_mx = mx.array(s0_np)
    s0_before = np.array(np.asarray(s0_mx), copy=True)

    # Materialize expected state after valid ring entries via gdn_replay_ssm_flush.
    st_mat = gdn_replay_ssm_flush(
        mx.array(np.where(np.isnan(rk_nan), 0.0, rk_nan)),
        mx.array(np.where(np.isnan(rv_nan), 0.0, rv_nan)),
        None,
        None,
        s0_mx,
        valid_lengths=mx.array(r_lens),
        state_mode="fp32",
        exact_order=False,
        is_v_tilde=True,
        log_g_ring=mx.array(np.where(np.isnan(rlg_nan), 0.0, rlg_nan)),
    )
    mx.eval(st_mat)
    y_ref, _ = _sequential_tree_ref_f64(q_np, k_np, v_np, g_np, beta_np, np.asarray(st_mat), parents)

    y_wy, vt_wy = gdn_tree_wy_verify(
        mx.array(q_np),
        mx.array(k_np),
        mx.array(v_np),
        mx.array(g_np),
        mx.array(beta_np),
        s0_mx,
        parents,
        state_mode="fp32",
        exact_order=False,
        ring_k=mx.array(rk_nan),
        ring_v_tilde=mx.array(rv_nan),
        ring_log_g=mx.array(rlg_nan),
        ring_lengths=mx.array(r_lens),
    )
    mx.eval(y_wy, vt_wy, s0_mx)

    np.testing.assert_array_equal(np.asarray(s0_mx), s0_before)
    assert bool(mx.all(mx.isfinite(y_wy))) and bool(mx.all(mx.isfinite(vt_wy)))
    assert float(np.max(np.abs(np.asarray(y_wy) - y_ref))) <= 1e-5

    # Also test ReplaySsmRingBuffer deferred workflow with quantized int8_ef4 & int8_blk32 states.
    def _raw_bits(arr: mx.array) -> np.ndarray:
        return np.array(np.asarray(arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr), copy=True)

    for st_mode, q_fn in (("int8_blk32", quantize_gdn_state_blk32), ("int8_ef4", quantize_gdn_state_ef4)):
        st_q = q_fn(s0_mx)
        mx.eval(*st_q)
        st_q_before = [_raw_bits(p) for p in st_q]
        ring = ReplaySsmRingBuffer(window_size=16)
        ring.append_ragged(
            mx.array(rk_np[:, :6]),
            mx.array(rv_np[:, :6]),
            valid_lengths=[6, 0],
            log_g=mx.array(rlg_np[:, :6]),
        )
        y_q, vt_q = gdn_tree_wy_verify(
            mx.array(q_np),
            mx.array(k_np),
            mx.array(v_np),
            mx.array(g_np),
            mx.array(beta_np),
            st_q,
            parents,
            state_mode=st_mode,
            exact_order=False,
            ring_buffer=ring,
        )
        mx.eval(y_q, vt_q, *st_q)
        assert bool(mx.all(mx.isfinite(y_q))) and bool(mx.all(mx.isfinite(vt_q)))
        assert ring.length == 6  # Deferred commit: verify never flushes ring!
        for p_after, p_before in zip(st_q, st_q_before):
            np.testing.assert_array_equal(_raw_bits(p_after), p_before)

    # Verify centered odd 1.00/15 bound (<= 1/30 * sc) and nib==0 zero-init sentinel parity in tree verify.
    c_ef, s_ef, e_ef = quantize_gdn_state_ef4(s0_mx)
    deq_ef = gdn_k.dequantize_gdn_state_ef4(c_ef, s_ef, e_ef)
    mx.eval(c_ef, s_ef, e_ef, deq_ef)
    sc_el = np.repeat(np.asarray(s_ef.astype(mx.float32)), 32, axis=-1)
    assert np.all(np.abs(np.asarray(deq_ef) - np.asarray(s0_mx)) <= (1.0 / 30.0) * sc_el + 1e-6)
    ring_i8 = ReplaySsmRingBuffer(window_size=16)
    ring_i8.append_ragged(mx.array(rk_np[:, :6]), mx.array(rv_np[:, :6]), valid_lengths=[6, 0], log_g=mx.array(rlg_np[:, :6]))
    y_i8, vt_i8 = gdn_tree_wy_verify(
        mx.array(q_np), mx.array(k_np), mx.array(v_np), mx.array(g_np), mx.array(beta_np),
        (c_ef, s_ef), parents, state_mode="int8_blk32", exact_order=False, ring_buffer=ring_i8,
    )
    y_sent, vt_sent = gdn_tree_wy_verify(
        mx.array(q_np), mx.array(k_np), mx.array(v_np), mx.array(g_np), mx.array(beta_np),
        (c_ef, s_ef, mx.zeros_like(e_ef)), parents, state_mode="int8_ef4", exact_order=False, ring_buffer=ring_i8,
    )
    mx.eval(y_i8, vt_i8, y_sent, vt_sent)
    np.testing.assert_array_equal(_raw_bits(y_sent), _raw_bits(y_i8))
    np.testing.assert_array_equal(_raw_bits(vt_sent), _raw_bits(vt_i8))


def test_fallback_no_mx_stack_loop_and_no_hardcoded_const_device_cpu() -> None:
    """Verify fallback eliminated `O(N^3)` `mx.stack` loops and `gdn_kernels.py` uses overloaded state loads."""
    # 1. AST check on `_gdn_tree_wy_verify_fallback`: zero `mx.stack(...)` calls inside any loop.
    fb_src = inspect.getsource(gdn_k._gdn_tree_wy_verify_fallback)
    tree = ast.parse(fb_src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "stack"
                ):
                    pytest.fail("Found mx.stack inside loop in _gdn_tree_wy_verify_fallback")

    # 2. Check `_GDN_STATE_LOAD_HEADER` defines paired `device` + `constant` overloads,
    #    and `_STATE_IO_DENSE_LOAD` uses `_gdn_load_f4(...)` without hardcoded `const device` casts.
    hdr = gdn_k._GDN_STATE_LOAD_HEADER
    assert "const device float*" in hdr and "const constant float*" in hdr
    assert "const device int8_t*" in hdr and "const constant int8_t*" in hdr
    assert "_gdn_load_f4(" in gdn_k._STATE_IO_DENSE_LOAD
    assert "const device" not in gdn_k._STATE_IO_DENSE_LOAD

    # 3. Ensure NO raw `const device` pointer casts remain outside `_GDN_STATE_LOAD_HEADER`.
    mod_src = inspect.getsource(gdn_k)
    mod_no_hdr = mod_src.replace(hdr, "")
    raw_casts = re.findall(r"reinterpret_cast<\s*const\s+device\b", mod_no_hdr)
    assert raw_casts == [], f"Unexpected hardcoded const device casts outside helper header: {raw_casts}"


@pytest.mark.skipif(
    not sg.detect_host_metal_info().available,
    reason="Offline xcrun metal toolchain unavailable",
)
def test_opa7_spill_guard_const_device_and_tg_sram_budget_cpu() -> None:
    """Offline Mach-O audit: 0 B spill, 0 const_device violations, TG-SRAM <= 16,384 B across all opa7 kernels."""
    repo_root = Path(__file__).resolve().parents[3]
    host_info = sg.detect_host_metal_info()

    # 1. All 14 registered `fast_shared.gdn_kernels` specs (incl. all 4 Part B dense kernels).
    specs = sg.collect_repo_kernels(repo_root, modules=["fast_shared.gdn_kernels"])
    assert len(specs) >= 4
    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=host_info)
    by_label = {r.key: r for r in results}
    for req in (
        "fast_shared.gdn_kernels::gdn_dec_shared_dense_eo0",
        "fast_shared.gdn_kernels::gdn_dec_shared_dense_eo1",
        "fast_shared.gdn_kernels::gdn_slot_dense",
        "fast_shared.gdn_kernels::gdn_tree_wy_verify_dense",
    ):
        assert req in by_label, f"Missing registered spec {req}"
    for r in results:
        assert r.status == "ok", f"{r.key}: {r.status} {r.compile_error or r.const_device_error}"
        assert r.spill_bytes == 0, f"{r.key}: spill={r.spill_bytes} B"
        assert not r.const_device_violation, f"{r.key}: const_device violation ({r.const_device_error})"
        if "tree_wy" in r.key:
            assert (r.tg_sram_bytes or 0) <= 16384, (
                f"{r.key}: tg={r.tg_sram_bytes} B > 16384 B"
            )

    # 2. Extended audit covering new hoisted prep/verify (MAX_N=8,16,32, ring=0,1) & single-launch small8.
    ov = {
        "q": "const device bfloat16_t*",
        "k": "const device bfloat16_t*",
        "v": "const device bfloat16_t*",
        "g": "const device float*",
        "beta": "const device float*",
        "parent_ids": "const device int*",
        "N_arr": "const device int*",
        "M_cap_arr": "const device int*",
        "in_Ab": "const device float*",
        "in_QK_g": "const device float*",
        "in_head": "const device float*",
        "in_u": "const device float*",
        "in_w": "const device float*",
        "in_tail": "const device float*",
        "in_chunk_decay": "const device float*",
        "out_Ab": "device float*",
        "out_QK_g": "device float*",
        "out_head": "device float*",
        "out_u": "device float*",
        "out_w": "device float*",
        "out_tail": "device float*",
        "out_chunk_decay": "device float*",
        "ring_k": "const device bfloat16_t*",
        "ring_v_tilde": "const device float*",
        "ring_log_g": "const device float*",
        "ring_lens": "const device int*",
        "state_in": "const device float*",
        "state_codes_in": "const device int8_t*",
        "state_scales_in": "const device bfloat16_t*",
        "state_ef_in": "const device ushort*",
        "y": "device bfloat16_t*",
        "v_tilde": "device float*",
    }
    ext_specs: list[sg.KernelSpec] = []
    for max_n in (8, 16, 32):
        for has_ring in (False, True):
            ctx = sg._CollectorCtx(repo_root, "fast-shared", "fast_shared.gdn_kernels")
            ctx.capture_one(
                f"tree_wy_prep_n{max_n}_r{int(has_ring)}",
                gdn_k,
                lambda hr=has_ring: (
                    gdn_k._get_gdn_tree_wy_prep_kernel.cache_clear(),
                    gdn_k._get_gdn_tree_wy_prep_kernel(has_ring=hr),
                )[1],
                hot_path="Tree-WY prep",
                t_metal="bfloat16_t",
                template_defs={
                    "InT": "bfloat16_t",
                    "Dk": "128",
                    "Hk": "16",
                    "Hv": "32",
                    "MAX_N": str(max_n),
                },
                buf_overrides=ov,
            )
            ext_specs.extend(ctx.specs)
    for st, hs in (("dense", False), ("dense", True), ("i8", True), ("i8_ef4", True)):
        ctx_v = sg._CollectorCtx(repo_root, "fast-shared", "fast_shared.gdn_kernels")
        ctx_v.capture_one(
            f"tree_wy_verify_{st}_s{int(hs)}_r1_n32",
            gdn_k,
            lambda s=st, h=hs: (
                gdn_k._get_gdn_tree_wy_verify_kernel.cache_clear(),
                gdn_k._get_gdn_tree_wy_verify_kernel(state=s, has_state=h, has_ring=True),
            )[1],
            hot_path="Tree-WY verify",
            t_metal="bfloat16_t",
            template_defs={
                "InT": "bfloat16_t",
                "StT": "float",
                "Dk": "128",
                "Dv": "128",
                "Hk": "16",
                "Hv": "32",
                "MAX_N": "32",
                "TG_DV": "32",
            },
            buf_overrides=ov,
        )
        ext_specs.extend(ctx_v.specs)

        ctx_s8 = sg._CollectorCtx(repo_root, "fast-shared", "fast_shared.gdn_kernels")
        ctx_s8.capture_one(
            f"tree_wy_small8_{st}_s{int(hs)}",
            gdn_k,
            lambda s=st, h=hs: (
                gdn_k._get_gdn_tree_wy_verify_small8_kernel.cache_clear(),
                gdn_k._get_gdn_tree_wy_verify_small8_kernel(state=s, has_state=h),
            )[1],
            hot_path="Tree-WY small8",
            t_metal="bfloat16_t",
            template_defs={
                "InT": "bfloat16_t",
                "StT": "float",
                "Dk": "128",
                "Dv": "128",
                "Hk": "16",
                "Hv": "32",
            },
            buf_overrides=ov,
        )
        ext_specs.extend(ctx_s8.specs)

    ext_results = sg.audit_kernel_specs(ext_specs, max_workers=4, host_info=host_info)
    gdn_k._get_gdn_tree_wy_prep_kernel.cache_clear()
    gdn_k._get_gdn_tree_wy_verify_kernel.cache_clear()
    gdn_k._get_gdn_tree_wy_verify_small8_kernel.cache_clear()
    for r in ext_results:
        assert r.status == "ok", f"{r.key}: {r.status} {r.compile_error or r.const_device_error}"
        assert r.spill_bytes == 0, f"{r.key}: spill={r.spill_bytes} B"
        assert not r.const_device_violation, f"{r.key}: const_device violation ({r.const_device_error})"
        assert (r.tg_sram_bytes or 0) <= 16384, (
            f"{r.key}: tg={r.tg_sram_bytes} B > 16384 B"
        )


def test_int8_ef4_metal_template_constants_and_fp32_step_parity_cpu() -> None:
    """Verify Metal template sources embed exact 1.00/15 centered-odd constants matching float32(1/15)."""
    assert gdn_k.GDN_EF4_DECAY == 1.0
    assert gdn_k._EF4_DENOM == 15.0
    assert "15.0f" in gdn_k._EF4_CODES_FROM_ST
    assert "14.0f" not in gdn_k._EF4_CODES_FROM_ST
    step_lit = f"{gdn_k._EF4_STEP:.9g}f"
    load_src, store_src, _, _ = gdn_k._gdn_state_io("i8_ef4", suffix="_in", row="size_t(n)")
    assert f"constexpr float kEfStep = {step_lit};" in load_src
    assert "15.0f" in store_src and "14.0f" not in store_src
    assert np.float32(float(f"{gdn_k._EF4_STEP:.9g}")) == np.float32(1.0) / np.float32(15.0)
