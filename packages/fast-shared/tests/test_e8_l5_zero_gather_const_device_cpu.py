"""Pure-CPU regression tests for fs-l55r (Wave A1 Stream A1-6):
- Zero-gather epilogue scatter-store & hoisted single shared tile_meta on E8 & L5 SwitchGLU
- Unbounded multi-TG upper_bound e8_build_sorted_tiles (no E <= 1024 cap)
- Dense Apple9 E8 bypass (zero e8_build_sorted_tiles calls)
- l5_fused_swiglu_min_rows=128 & Part B kill invariant (grouped_min_tokens == 8)
- Pure-CPU AGX Mach-O Field-14 zero-spill & zero-const_device verification for all 19 E8/L5
  const_device fixes plus all newly added multi-TG, dense Apple9, and scatter-store kernels.
"""

from __future__ import annotations

import os
from typing import Any, Iterator

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.e8_lattice as e8_mod
import fast_shared.l5_metal as l5_mod
from fast_shared import spill_guard as sg


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _capture_spec(
    key: str,
    factory: Any,
    *,
    t_metal: str = "bfloat16_t",
    buf_overrides: dict[str, str] | None = None,
    min_gpu_generation: str | None = None,
    requires_metal4: bool = False,
) -> sg.KernelAuditSpec:
    captured: dict[str, Any] = {}
    orig_mk = mx.fast.metal_kernel

    def _spy_mk(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return orig_mk(**kwargs)

    # Clear relevant caches so factory reconstructs metal_kernel metadata
    e8_mod._FWHT_KERNELS.clear()
    e8_mod._SWIGLU_FWHT_KERNELS.clear()
    e8_mod._E8_ENC_KERNEL = None
    e8_mod._TILE_BUILDER_KERNELS.clear()
    e8_mod._TILE_BUILDER_COUNT_MT_KERNEL = None
    e8_mod._TILE_BUILDER_EMIT_MT_KERNEL = None
    e8_mod._SPARSE_KERNEL_CACHE.clear()
    e8_mod._MMA_KERNEL_CACHE.clear()
    e8_mod._NAX_MPP_KERNEL_CACHE.clear()
    e8_mod._NAX_TILE_KERNEL_CACHE.clear()
    l5_mod._RHT_KERNELS.clear()
    l5_mod._SPARSE_GRP_KERNELS.clear()
    l5_mod._SPARSE_GRP_LUT_KERNELS.clear()
    l5_mod._MMA_KERNELS.clear()
    l5_mod._NAX_MPP_KERNELS.clear()
    l5_mod._NAX_TILE_KERNELS.clear()

    mx.fast.metal_kernel = _spy_mk
    try:
        factory()
    finally:
        mx.fast.metal_kernel = orig_mk

    assert "source" in captured and "input_names" in captured
    return sg.KernelAuditSpec(
        key=key,
        package="fast-shared",
        module="test_e8_l5_zero_gather_const_device_cpu",
        label=key,
        header=str(captured.get("header", "")),
        source=str(captured["source"]),
        input_names=tuple(captured["input_names"]),
        output_names=tuple(captured["output_names"]),
        t_metal=t_metal,
        buf_overrides=dict(buf_overrides or {}),
        min_gpu_generation=min_gpu_generation,
        requires_metal4=requires_metal4,
    )


# ---------------------------------------------------------------------------
# 1. Defaults & Part B Kill Invariant
# ---------------------------------------------------------------------------


def test_defaults_and_part_b_kill_invariants() -> None:
    """Verify l5_fused_swiglu_min_rows=128 and Part B kill (grouped_min_tokens remains 8)."""
    assert l5_mod.DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS == 128
    assert e8_mod.DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS == 256
    assert e8_mod.DEFAULT_E8_GROUPED_MIN_TOKENS == 8
    assert l5_mod.DEFAULT_L5_GROUPED_MIN_TOKENS == 8


# ---------------------------------------------------------------------------
# 2. Multi-TG `e8_build_sorted_tiles` Without `E <= 1024` Cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_experts", [1, 256, 257, 1024, 1025, 2048, 4096])
@pytest.mark.parametrize("b_tile", [2, 4, 16])
def test_e8_build_sorted_tiles_unbounded_experts_cpu_and_mt_dispatch(
    num_experts: int,
    b_tile: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify e8_build_sorted_tiles handles E > 1024 cleanly and routes E > 256 to 2-pass multi-TG."""
    rng = np.random.default_rng(20261211 + num_experts + b_tile)
    m_tasks = 96
    rhs_np = np.sort(rng.integers(0, num_experts, size=m_tasks, dtype=np.uint32))
    rhs = mx.array(rhs_np, dtype=mx.uint32)
    meta, cnt, max_tiles = e8_mod.e8_build_sorted_tiles(rhs, num_experts=num_experts, b_tile=b_tile)
    mx.eval(meta, cnt)  # guard: allow-eval
    n_tiles = int(np.asarray(cnt)[0])
    assert n_tiles <= max_tiles
    meta_np = np.asarray(meta)[:n_tiles]
    # Reconstruct sorted expert sequence from tiles and assert exact match
    rebuilt: list[int] = []
    pos = 0
    for e_id, st, ln in meta_np:
        assert int(st) == pos and 1 <= int(ln) <= b_tile
        rebuilt.extend([int(e_id)] * int(ln))
        pos += int(ln)
    assert pos == m_tasks
    assert np.array_equal(np.asarray(rebuilt, dtype=np.uint32), rhs_np)

    # Verify GPU dispatch selects 1-pass (E <= 256) vs 2-pass multi-TG (E > 256)
    calls: list[str] = []
    monkeypatch.setattr(e8_mod, "_metal_active", lambda: True)

    def _spy_1pass(cap: int = 256) -> Any:
        calls.append(f"single:{cap}")

        def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], **_kw: Any) -> Any:
            return tuple(mx.zeros(s, dtype=d) for s, d in zip(output_shapes, output_dtypes))

        return _run

    def _spy_mt(tag: str) -> Any:
        def _getter() -> Any:
            calls.append(tag)

            def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], **_kw: Any) -> Any:
                return tuple(mx.zeros(s, dtype=d) for s, d in zip(output_shapes, output_dtypes))

            return _run

        return _getter

    monkeypatch.setattr(e8_mod, "_get_tile_builder_kernel", _spy_1pass)
    monkeypatch.setattr(e8_mod, "_get_tile_builder_count_mt_kernel", _spy_mt("mt_count"))
    monkeypatch.setattr(e8_mod, "_get_tile_builder_emit_mt_kernel", _spy_mt("mt_emit"))
    e8_mod.e8_build_sorted_tiles(rhs, num_experts=num_experts, b_tile=b_tile)
    if num_experts <= 256:
        assert calls == ["single:256"]
    else:
        assert calls == ["mt_count", "mt_emit"]


# ---------------------------------------------------------------------------
# 3. Single Shared `tile_meta`, Single `mx.argsort`, & Epilogue Scatter
# ---------------------------------------------------------------------------


def test_shared_tile_meta_single_argsort_and_epilogue_scatter_e8_and_l5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SwitchGLU adapters hoist 1 shared tile_meta, run 1 argsort, and scatter down_proj."""
    # A) CPU exactness & validation of `out_order` scatter-store
    rng = np.random.default_rng(7711)
    e_dim, n_dim, k_dim, m_tok, top_k = 8, 64, 64, 6, 2
    w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.15).astype(np.float32)
    c3, s3 = e8_mod.quantize_e8_block(w_np, bits=3, symmetric=True, alpha_grid=(1.75,))
    c2, s2 = e8_mod.quantize_e8_block(w_np, bits=2, symmetric=True, compand_mode="wc1_c", alpha_grid=(0.95,))
    cl2 = e8_mod.pack_e8_2b_cl1152_mx(c2, s2)
    f4 = l5_mod.quantize_l5_layer_weights(
        w_np, box_bits=4, encoder_mode="fast", input_transform="none", dual_grid=True, alpha_grid=(3.50,)
    )
    assert isinstance(f4, mx.array)
    x = mx.array((rng.standard_normal((m_tok, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    exp = mx.array(
        np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(m_tok)], axis=0),
        dtype=mx.uint32,
    )
    flat_e = exp.reshape(-1)
    order = mx.argsort(flat_e).astype(mx.uint32)
    rhs_s = flat_e[order].astype(mx.uint32)
    lhs_s = (order // top_k).astype(mx.uint32)
    mx.eval(c3, s3, cl2, f4, x, exp, order, rhs_s, lhs_s)  # guard: allow-eval

    y_e8_scat = e8_mod.gather_qmm_e8_grouped(
        x, c3, s3, lhs_s, rhs_s, bits=3, sorted_indices=True, out_order=order
    ).reshape(m_tok, top_k, n_dim)
    y_e8_ref = e8_mod.gather_qmm_e8(x, c3, s3, exp, bits=3)
    y_cl_scat = e8_mod.gather_qmm_e8_cl1152_grouped(
        x, cl2, lhs_s, rhs_s, n_dim=n_dim, compand_mode="wc1_c", sorted_indices=True, out_order=order
    ).reshape(m_tok, top_k, n_dim)
    y_cl_ref = e8_mod.gather_qmm_e8_cl1152(x, cl2, exp, n_dim=n_dim, compand_mode="wc1_c")
    y_l5_scat = l5_mod.gather_qmm_l5_grouped(
        x, f4, lhs_s, rhs_s, box_bits=4, dual_grid=True, sorted_indices=True, out_order=order
    ).reshape(m_tok, top_k, n_dim)
    y_l5_ref = l5_mod.gather_qmm_l5(x, f4, exp, box_bits=4, dual_grid=True)
    mx.eval(y_e8_scat, y_e8_ref, y_cl_scat, y_cl_ref, y_l5_scat, y_l5_ref)  # guard: allow-eval
    assert np.array_equal(np.asarray(y_e8_scat.view(mx.uint16)), np.asarray(y_e8_ref.view(mx.uint16)))
    assert np.array_equal(np.asarray(y_cl_scat.view(mx.uint16)), np.asarray(y_cl_ref.view(mx.uint16)))
    assert np.array_equal(np.asarray(y_l5_scat.view(mx.uint16)), np.asarray(y_l5_ref.view(mx.uint16)))

    with pytest.raises(ValueError, match="out_order requires sorted_indices=True"):
        e8_mod.gather_qmm_e8_grouped(x, c3, s3, None, exp, bits=3, sorted_indices=False, out_order=order)
    with pytest.raises(ValueError, match="out_order requires sorted_indices=True"):
        l5_mod.gather_qmm_l5_grouped(x, f4, None, exp, box_bits=4, sorted_indices=False, out_order=order)

    # B) Mocked GPU SwitchGLU dispatch: 1 argsort, 1 tile_meta, scatter on down_proj only!
    real_argsort = mx.argsort
    argsort_calls: list[int] = []
    tile_calls: list[int] = []
    e8_scat_flags: list[bool] = []
    l5_scat_flags: list[bool] = []

    def _cnt_argsort(arr: mx.array, *a: Any, **kw: Any) -> mx.array:
        argsort_calls.append(int(arr.size))
        return real_argsort(arr, *a, **kw)

    def _spy_tiles(_rhs: mx.array, *, num_experts: int, b_tile: int) -> Any:
        del num_experts
        tile_calls.append(int(b_tile))
        return mx.zeros((1, 3), dtype=mx.uint32), mx.ones((1,), dtype=mx.uint32), 1

    def _dummy_kern(flag_log: list[bool]) -> Any:
        def _getter(*_a: Any, **kw: Any) -> Any:
            flag_log.append(bool(kw.get("use_out_scatter", False)))

            def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], **_k: Any) -> Any:
                return (mx.zeros(output_shapes[0], dtype=output_dtypes[0]),)

            return _run

        return _getter

    monkeypatch.setattr(mx, "argsort", _cnt_argsort)
    monkeypatch.setattr(e8_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(e8_mod, "resolve_e8_grouped_backend", lambda _b, _dt: "simdgroup")
    monkeypatch.setattr(e8_mod, "e8_build_sorted_tiles", _spy_tiles)
    monkeypatch.setattr(e8_mod, "_get_sparse_grouped_kernel", _dummy_kern(e8_scat_flags))
    monkeypatch.setattr(e8_mod, "_get_mma_grouped_kernel", _dummy_kern(e8_scat_flags))
    monkeypatch.setattr(l5_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "simdgroup")
    monkeypatch.setattr(l5_mod, "e8_build_sorted_tiles", _spy_tiles)
    monkeypatch.setattr(l5_mod, "_get_l5_sparse_grouped_lut_kernel", _dummy_kern(l5_scat_flags))
    monkeypatch.setattr(l5_mod, "_get_l5_mma_kernel", _dummy_kern(l5_scat_flags))

    # E=128, B=32, k=8 -> avg=2.0 -> grouped bt4 on both E8 and L5
    c3_gu = mx.zeros((128, 128, 6), dtype=mx.uint32)
    s3_gu = mx.ones((128, 128, 1), dtype=mx.float16)
    c3_dn = mx.zeros((128, 64, 6), dtype=mx.uint32)
    s3_dn = mx.ones((128, 64, 1), dtype=mx.float16)
    ad_e8 = e8_mod.FastE8SwitchGLUAdapter(
        e8_mod.E8ExpertProjection(c3_gu, s3_gu, bits=3, input_transform="none", backend="auto"),
        e8_mod.E8ExpertProjection(c3_dn, s3_dn, bits=3, input_transform="none", backend="auto"),
    )
    x32 = mx.zeros((32, 64), dtype=mx.bfloat16)
    e32 = mx.zeros((32, 8), dtype=mx.uint32)
    y_e8 = ad_e8(x32, e32)
    assert y_e8.shape == (32, 8, 64)
    assert argsort_calls == [256]
    assert tile_calls == [4]
    assert e8_scat_flags == [False, True]

    argsort_calls.clear()
    tile_calls.clear()
    f4_gu = mx.zeros((128, 128, 6), dtype=mx.uint32)
    f4_dn = mx.zeros((128, 64, 6), dtype=mx.uint32)
    ad_l5 = l5_mod.FastL5SwitchGLUAdapter(
        l5_mod.L5ExpertProjection(f4_gu, box_bits=4, dual_grid=True, input_transform="none", backend="auto"),
        l5_mod.L5ExpertProjection(f4_dn, box_bits=4, dual_grid=True, input_transform="none", backend="auto"),
    )
    y_l5 = ad_l5(x32, e32)
    assert y_l5.shape == (32, 8, 64)
    assert argsort_calls == [256]
    assert tile_calls == [4]
    assert l5_scat_flags == [False, True]


# ---------------------------------------------------------------------------
# 4. Dense Apple9 E8 Bypass (Zero `e8_build_sorted_tiles` Calls)
# ---------------------------------------------------------------------------


def test_dense_apple9_e8_bypasses_tile_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify dense E=1 E8 (`qmm_e8`, `qmm_e8_cl1152`, `gather_qmm_e8_grouped`) skips tile builder on Apple9."""
    monkeypatch.setattr(e8_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(e8_mod, "resolve_e8_grouped_backend", lambda _b, _dt: "simdgroup")

    def _forbid_tiles(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Dense Apple9 E8 must NOT invoke e8_build_sorted_tiles!")

    seen_modes: list[str] = []

    def _spy_kern(*_a: Any, **kw: Any) -> Any:
        seen_modes.append(str(kw.get("mode_kind", "grouped")))

        def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], **_k: Any) -> Any:
            return (mx.zeros(output_shapes[0], dtype=output_dtypes[0]),)

        return _run

    monkeypatch.setattr(e8_mod, "e8_build_sorted_tiles", _forbid_tiles)
    monkeypatch.setattr(e8_mod, "_get_sparse_grouped_kernel", _spy_kern)
    monkeypatch.setattr(e8_mod, "_get_mma_grouped_kernel", _spy_kern)

    c3 = mx.zeros((1, 64, 6), dtype=mx.uint32)
    s3 = mx.ones((1, 64, 1), dtype=mx.float16)
    c2 = mx.zeros((1, 64, 4), dtype=mx.uint32)
    s2 = mx.ones((1, 64, 1), dtype=mx.float16)
    cl2 = e8_mod.pack_e8_2b_cl1152_mx(c2, s2)
    for m_rows in (2, 4, 16, 64):
        xd = mx.zeros((m_rows, 64), dtype=mx.bfloat16)
        r0 = mx.zeros((m_rows,), dtype=mx.uint32)
        assert e8_mod.qmm_e8(xd, c3, s3, bits=3).shape == (m_rows, 64)
        assert e8_mod.qmm_e8_cl1152(xd, cl2, n_dim=64).shape == (m_rows, 64)
        assert e8_mod.gather_qmm_e8_grouped(xd, c3, s3, None, r0, bits=3, sorted_indices=False).shape == (m_rows, 64)
    assert seen_modes and all(m == "dense" for m in seen_modes)


# ---------------------------------------------------------------------------
# 5. Pure-CPU Mach-O Audit: All 19 `const_device` Fixes + New Kernels (0 B Spill)
# ---------------------------------------------------------------------------


def test_all_19_const_device_fixes_and_new_kernels_zero_spill_macho_audit() -> None:
    """Audit all 17 Apple9 / 19 Apple10 const_device fixes + multi-TG/dense/scatter kernels on CPU."""
    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework CPU compiler unavailable on this platform")

    gen_str = str(host_info.gpu_generation or "")
    gen_num = int(gen_str[5:]) if gen_str.startswith("apple") and gen_str[5:].isdigit() else 0

    e8_ov = {
        "codes": "const device uint*",
        "scales": "const device half*",
        "cl_fused": "const device uint*",
    }
    specs: list[sg.KernelAuditSpec] = [
        # Part C: E8 const_device fixes
        _capture_spec(
            "e8_fwht64_bf16",
            lambda: e8_mod._get_fwht64_kernel(mx.bfloat16, mx.bfloat16),
            t_metal="bfloat16_t",
            buf_overrides={"x": "const device bfloat16_t*", "signs": "const device int8_t*", "out": "device bfloat16_t*"},
        ),
        _capture_spec(
            "e8_swiglu_fwht64_bf16",
            lambda: e8_mod._get_swiglu_fwht64_kernel(mx.bfloat16, mx.bfloat16, False),
            t_metal="bfloat16_t",
            buf_overrides={"gate": "const device bfloat16_t*", "up": "const device bfloat16_t*", "signs": "const device int8_t*", "out": "device bfloat16_t*"},
        ),
        _capture_spec(
            "e8_enc_3b_g64",
            lambda: e8_mod._get_e8_enc_kernel(),
            t_metal="float",
            buf_overrides={"w": "const device float*", "codes": "device uint*", "scales": "device half*"},
        ),
        # Part C: L5 const_device fixes
        _capture_spec(
            "rht64_bf16",
            lambda: l5_mod._get_rht_kernel(64, mx.bfloat16, mx.bfloat16, True),
            t_metal="bfloat16_t",
            buf_overrides={"x": "const device bfloat16_t*", "sign_bits": "const device uint*", "out": "device bfloat16_t*"},
        ),
        _capture_spec(
            "rht4096_bf16",
            lambda: l5_mod._get_rht_kernel(4096, mx.bfloat16, mx.bfloat16, True),
            t_metal="bfloat16_t",
            buf_overrides={"x": "const device bfloat16_t*", "sign_bits": "const device uint*", "out": "device bfloat16_t*"},
        ),
        # Part A: Multi-TG tile builder
        _capture_spec("e8_tile_builder_cap256", lambda: e8_mod._get_tile_builder_kernel(256), t_metal="uint"),
        _capture_spec("e8_tile_builder_count_mt", lambda: e8_mod._get_tile_builder_count_mt_kernel(), t_metal="uint"),
        _capture_spec("e8_tile_builder_emit_mt", lambda: e8_mod._get_tile_builder_emit_mt_kernel(), t_metal="uint"),
        # Part A: Dense Apple9 E8 bypass
        _capture_spec(
            "e8_dense_reg_bt4_3b_bf16",
            lambda: e8_mod._get_sparse_grouped_kernel(4, 3, 16, True, False, mode_kind="dense"),
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        ),
        _capture_spec(
            "e8_dense_mma_bm32_3b_bf16",
            lambda: e8_mod._get_mma_grouped_kernel(32, 64, 3, True, mx.bfloat16, False, mode_kind="dense"),
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        ),
        # Part A: E8 & L5 epilogue scatter kernels
        _capture_spec(
            "e8_sparse_grp_bt4_3b_scat_bf16",
            lambda: e8_mod._get_sparse_grouped_kernel(4, 3, 16, True, False, use_out_scatter=True),
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        ),
        _capture_spec(
            "e8_sparse_grp_bt4_cl1_wc1c_scat_bf16",
            lambda: e8_mod._get_sparse_grouped_kernel(4, 2, 16, True, False, cl1152=True, compand_mode="wc1_c", use_out_scatter=True),
            t_metal="bfloat16_t",
            buf_overrides=e8_ov,
        ),
        _capture_spec(
            "l5_sparse_grp_lut_bt4_r4_dg1_scat_bf16",
            lambda: l5_mod._get_l5_sparse_grouped_lut_kernel(4, 4, True, True, False, dual_grid=True, use_out_scatter=True),
            t_metal="bfloat16_t",
        ),
        _capture_spec(
            "l5_sparse_grp_reg_bt4_r4_dg1_scat_f32",
            lambda: l5_mod._get_l5_sparse_grouped_kernel(4, 4, 8, 2, True, True, False, dual_grid=True, use_out_scatter=True),
            t_metal="float",
        ),
    ]

    # E8 & L5 MMA (Part C const_device fixes + Part A scatter)
    for bm in (16, 32):
        for bits, cl in ((3, False), (2, True)):
            for scat in (False, True):
                specs.append(
                    _capture_spec(
                        f"e8_mma_grp_bm{bm}_{bits}b_cl{int(cl)}_scat{int(scat)}_bf16",
                        lambda bm=bm, bits=bits, cl=cl, scat=scat: e8_mod._get_mma_grouped_kernel(
                            bm, 64, bits, True, mx.bfloat16, True, cl1152=cl, use_out_scatter=scat
                        ),
                        t_metal="bfloat16_t",
                        buf_overrides=e8_ov,
                    )
                )
        for mk in ("dense", "grouped"):
            for r in (4, 5):
                specs.append(
                    _capture_spec(
                        f"l5_mma_{mk}_bm{bm}_r{r}_dg1_bf16",
                        lambda mk=mk, bm=bm, r=r: l5_mod._get_l5_mma_kernel(
                            mk, bm, 64, r, True, True, mx.bfloat16, mk == "grouped", True
                        ),
                        t_metal="bfloat16_t",
                    )
                )
        specs.append(
            _capture_spec(
                f"l5_mma_grouped_bm{bm}_r4_dg1_scat_bf16",
                lambda bm=bm: l5_mod._get_l5_mma_kernel(
                    "grouped", bm, 64, 4, True, True, mx.bfloat16, False, dual_grid=True, use_out_scatter=True
                ),
                t_metal="bfloat16_t",
            )
        )

    # Apple10 MPP const_device fixes + NAXTile grouped scatter
    if gen_num >= 10:
        specs.extend([
            _capture_spec(
                "e8_nax_mpp_bm64_3b_bf16",
                lambda: e8_mod._get_e8_nax_mpp_kernel(bm=64, bn=64, num_sgs=4, bits=3, symmetric=True, dtype=mx.bfloat16),
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
                min_gpu_generation="apple10",
                requires_metal4=True,
            ),
            _capture_spec(
                "l5_nax_mpp_dense_bm64_r4_bf16",
                lambda: l5_mod._get_l5_nax_mpp_kernel(
                    bm=64, bn=64, num_sgs=4, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True
                ),
                t_metal="bfloat16_t",
                min_gpu_generation="apple10",
                requires_metal4=True,
            ),
            _capture_spec(
                "e8_naxtile_grp_bm16_3b_scat_bf16",
                lambda: e8_mod._get_e8_naxtile_kernel(
                    mode_kind="grouped", bm=16, bn=64, wm=1, wn=2, sk=32, bits=3, symmetric=True,
                    dtype=mx.bfloat16, use_explicit_lhs=False, use_out_scatter=True,
                ),
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
                min_gpu_generation="apple10",
                requires_metal4=True,
            ),
            _capture_spec(
                "l5_naxtile_grp_bm16_r4_dg1_scat_bf16",
                lambda: l5_mod._get_l5_naxtile_kernel(
                    mode_kind="grouped", bm=16, bn=64, wm=1, wn=2, sk=32, box_bits=4,
                    symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True, use_out_scatter=True,
                ),
                t_metal="bfloat16_t",
                min_gpu_generation="apple10",
                requires_metal4=True,
            ),
        ])

    results = sg.audit_kernel_specs(specs, max_workers=min(6, os.cpu_count() or 2), host_info=host_info)
    failures: list[str] = []
    for res in results:
        if res.status != "ok":
            failures.append(f"{res.key}: status={res.status} err={res.compile_error}")
            continue
        if (res.spill_bytes or 0) != 0:
            failures.append(f"{res.key}: spill={res.spill_bytes} B != 0 B")
        if res.const_device_violation:
            failures.append(f"{res.key}: const_device violation ({res.const_device_error})")
        if res.key in ("e8_nax_mpp_bm64_3b_bf16", "l5_nax_mpp_dense_bm64_r4_bf16"):
            assert res.tg_sram_bytes == 9216, f"{res.key} hot device path TG SRAM regressed: {res.tg_sram_bytes} B"
    assert not failures, "fs-l55r Mach-O audit failures:\n  " + "\n  ".join(failures)
