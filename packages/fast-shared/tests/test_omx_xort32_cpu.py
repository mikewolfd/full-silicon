"""Pure-CPU tests for `fs-6h8e` (`oMX-XORT32` v2, `resolve_prefill_dequant_min_m`, single-sync hoist, `OmxXortSwitchGLUAdapter`)."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_shared import moe_xort_mixed_metal as omx
from fast_shared.xort3_metal import XORT3_G128_PACKED_WORDS, pack_xort3_g128_np
from fast_shared.xor_trellis_metal import XORT_GROUP_SIZE, pack_xort_g128_np
from fast_shared.xort_io import (
    OmxXortSwitchGLUAdapter,
    XORT_CODEC_XORT2,
    XORT_CODEC_XORT3,
    XortLayerManifest,
    _build_xort_switch_glu_from_tensors,
)


def _rand_xort2(
    rng: np.random.Generator, e: int, n: int, k: int, *, L: int = 12, scale: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    ng = (k + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    codes = rng.integers(0, 4, size=(e, n, ng, XORT_GROUP_SIZE), dtype=np.uint8)
    bnd = rng.integers(0, 1 << (L - 2), size=(e, n, ng), dtype=np.uint32)
    sc = (rng.uniform(0.5, 1.5, size=(e, n, ng)) * scale).astype(np.float16)
    return pack_xort_g128_np(codes, bnd, sc, L=L)


def _rand_xort3(
    rng: np.random.Generator, e: int, n: int, k: int, *, scale: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    ng = (k + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    codes = rng.integers(0, 8, size=(e, n, ng, XORT_GROUP_SIZE), dtype=np.uint8)
    bnd = rng.integers(0, 1 << 10, size=(e, n, ng), dtype=np.uint32)
    sc = (rng.uniform(0.5, 1.5, size=(e, n, ng)) * scale).astype(np.float16)
    return pack_xort3_g128_np(codes, bnd, sc)


def test_zero_eager_mlx_import_for_moe_xort_mixed_metal_cpu() -> None:
    """Importing `fast_shared.moe_xort_mixed_metal` MUST NOT eagerly import `mlx`."""
    code = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "import fast_shared.moe_xort_mixed_metal as m; "
        "assert 'xort3_g128' in m.VALID_HOT_FORMATS; "
        "assert m.resolve_prefill_dequant_min_m(None, e_cold=208, top_k=8, n_hot=48) >= 200; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    assert "OK" in res.stdout


def test_normalize_validate_and_metadata_cpu() -> None:
    for alias in ("xort3_g128", "xort3", "xort3_l12", "xort3_g128_v1", "XORT3"):
        assert omx.normalize_hot_format(alias) == "xort3_g128"
    assert omx.normalize_hot_format(None) == "none"
    with pytest.raises(ValueError, match="Unsupported hot_format"):
        omx.normalize_hot_format("xort4")

    # Shared metadata validator
    assert omx.validate_omx_xort_metadata({}, num_layers=2, num_experts=8) is None
    raw = {
        "omx_xort": {
            "format": "omx_xort_v1",
            "xort_L": 12,
            "hot_format": "xort3",
            "gu_layout": "split",
            "n_hot_per_layer": [2, 8],
        }
    }
    meta = omx.validate_omx_xort_metadata(raw, num_layers=2, num_experts=8, default_act="swiglu")
    assert meta is not None
    assert meta["hot_format"] == "xort3_g128"
    assert meta["act"] == "swiglu"
    assert meta["n_hot_per_layer"] == [2, 8]

    for bad in (
        {"format": "bad_fmt", "xort_L": 12, "hot_format": "none", "gu_layout": "split", "n_hot_per_layer": [0, 0]},
        {"format": "omx_xort_v1", "xort_L": 10, "hot_format": "none", "gu_layout": "split", "n_hot_per_layer": [0, 0]},
        {"format": "omx_xort_v1", "xort_L": 12, "hot_format": "none", "gu_layout": "split", "n_hot_per_layer": [1, 0]},
        {"format": "omx_xort_v1", "xort_L": 12, "hot_format": "xort3_g128", "gu_layout": "split", "n_hot_per_layer": [0]},
        {"format": "omx_xort_v1", "xort_L": 12, "hot_format": "xort3_g128", "gu_layout": "split", "n_hot_per_layer": [9, 0]},
        {"format": "omx_xort_v1", "xort_L": 12, "hot_format": "xort3_g128", "gu_layout": "split", "n_hot_per_layer": [-1, 0]},
    ):
        with pytest.raises(ValueError):
            omx.validate_omx_xort_metadata({"omx_xort": bad}, num_layers=2, num_experts=8)

    # _validate_hot_tensors rejects b_hot != None and wrong shapes for xort3_g128
    rng = np.random.default_rng(7)
    wp, wm = _rand_xort3(rng, 2, 16, 128)
    wp_m, wm_m = mx.array(wp, dtype=mx.uint32), mx.array(wm, dtype=mx.uint32)
    omx._validate_hot_tensors(mx, "xort3_g128", 2, 16, 128, wp_m, wm_m, None)
    with pytest.raises(ValueError, match="bias|b_hot"):
        omx._validate_hot_tensors(mx, "xort3_g128", 2, 16, 128, wp_m, wm_m, mx.zeros((2, 16, 1), dtype=mx.float16))
    with pytest.raises(ValueError):
        omx._validate_hot_tensors(mx, "xort3_g128", 2, 16, 128, wp_m[:, :, :-1], wm_m, None)

    # has_cold=False rejected for non-xort3_g128
    class _StubMx:
        class fast:
            @staticmethod
            def metal_kernel(**kw: Any) -> dict[str, Any]:
                return kw

    for bad_hf in ("none", "mxfp4", "affine_q4_g64"):
        with pytest.raises(ValueError, match="has_cold"):
            omx._get_omx_xort_qmv_kernel(
                _StubMx(), L=12, hot_format=bad_hf, k_lanes=8, rn=2, tg_simds=2, k_mod64=True, has_bias=False, dtype_tag="bf16_f16", has_cold=False
            )


def test_resolve_prefill_dequant_min_m_cpu() -> None:
    assert omx.DEFAULT_FUSED_GU_MAX_M == 64
    assert omx.DEFAULT_PREFILL_DEQUANT_MIN_M == 16
    assert omx.DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT == 8
    assert omx.DEFAULT_MIXED_PREFILL_MIN_TOKS_PER_EXPERT == 16
    assert omx.DEFAULT_PREFILL_DEQUANT_MAX_BYTES == 256 * 1024 * 1024
    assert omx.DEFAULT_MIXED_PREFILL_DEQUANT_MAX_BYTES == 128 * 1024 * 1024
    assert omx.DEFAULT_XORT3_PREFILL_DEQUANT_MAX_BYTES == 64 * 1024 * 1024

    # Explicit overrides preserved verbatim (clamped >= 1)
    assert omx.resolve_prefill_dequant_min_m(1, e_cold=208, top_k=8, n_hot=48, hot_format="xort3_g128") == 1
    assert omx.resolve_prefill_dequant_min_m(0, e_cold=208, top_k=8, n_hot=48, hot_format="affine_q4_g64") == 1
    assert omx.resolve_prefill_dequant_min_m(32, e_cold=32, top_k=4, n_hot=0) == 32
    assert omx.resolve_prefill_dequant_min_m(512, e_cold=144, top_k=8, n_hot=112, hot_format="affine_q4_g64") == 512

    # Uniform none / GPT-OSS preserved
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=0, top_k=8, n_hot=256) == 16
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=208, top_k=8, n_hot=48) == 256
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=32, top_k=4, n_hot=0) == 64

    # Native mx.gather_qmm hot formats (affine_q4_g64 / mxfp4, n_hot > 0) avoid ec-cancel trap
    for hf in ("affine_q4_g64", "mxfp4"):
        for n_hot in (32, 48, 112, 256):
            assert (
                omx.resolve_prefill_dequant_min_m(None, e_cold=256 - n_hot, top_k=8, n_hot=n_hot, hot_format=hf) == 16
            )
        # n_hot=0 falls back to cold XORT crossover
        assert omx.resolve_prefill_dequant_min_m(None, e_cold=256, top_k=8, n_hot=0, hot_format=hf) == 256

    # xort3_g128 (mixed and uniform) keeps the scaled crossover so M < 256 avoids scratch inflation
    for n_hot in (32, 48, 112, 256):
        assert (
            omx.resolve_prefill_dequant_min_m(None, e_cold=256 - n_hot, top_k=8, n_hot=n_hot, hot_format="xort3_g128")
            == 256
        )
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=0, top_k=4, n_hot=32, hot_format="xort3_g128") == 64

    # min_toks_per_expert and dequant_max_bytes format defaults + explicit overrides + validation
    assert omx.resolve_prefill_min_toks_per_expert(None, hot_format="none", n_hot=0) == 8
    assert omx.resolve_prefill_min_toks_per_expert(None, hot_format="affine_q4_g64", n_hot=112) == 16
    assert omx.resolve_prefill_min_toks_per_expert(None, hot_format="mxfp4", n_hot=32) == 16
    assert omx.resolve_prefill_min_toks_per_expert(None, hot_format="xort3_g128", n_hot=32) == 16
    assert omx.resolve_prefill_min_toks_per_expert(10**6, hot_format="xort3_g128", n_hot=32) == 10**6
    assert omx.resolve_prefill_min_toks_per_expert(0, hot_format="xort3_g128", n_hot=32) == 1
    with pytest.raises(ValueError, match="prefill_min_toks_per_expert"):
        omx.resolve_prefill_min_toks_per_expert(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefill_min_toks_per_expert"):
        omx.validate_prefill_min_toks_per_expert(np.bool_(True))
    with pytest.raises(ValueError, match="n_hot"):
        omx.resolve_prefill_min_toks_per_expert(None, hot_format="xort3_g128", n_hot=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_hot"):
        omx.resolve_prefill_dequant_max_bytes(None, hot_format="xort3_g128", n_hot=np.bool_(True))  # type: ignore[arg-type]

    assert omx.resolve_prefill_dequant_max_bytes(None, hot_format="none", n_hot=0) == 256 * 1024 * 1024
    assert omx.resolve_prefill_dequant_max_bytes(None, hot_format="affine_q4_g64", n_hot=112) == 128 * 1024 * 1024
    assert omx.resolve_prefill_dequant_max_bytes(None, hot_format="mxfp4", n_hot=32) == 128 * 1024 * 1024
    assert omx.resolve_prefill_dequant_max_bytes(None, hot_format="xort3_g128", n_hot=32) == 64 * 1024 * 1024
    assert omx.resolve_prefill_dequant_max_bytes(32 * 1024 * 1024, hot_format="xort3_g128", n_hot=32) == 32 * 1024 * 1024
    with pytest.raises(ValueError, match="prefill_dequant_max_bytes"):
        omx.resolve_prefill_dequant_max_bytes(np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        omx.resolve_prefill_dequant_max_bytes(omx.HARD_MAX_PREFILL_DEQUANT_BYTES + 1)


@pytest.mark.parametrize(("n_hot", "e_cold"), [(3, 3), (4, 0)])
@pytest.mark.parametrize(("k_dim", "i_dim"), [(192, 64), (100, 32)])
@pytest.mark.parametrize("layout", ["split", "interleaved"])
@pytest.mark.parametrize("act", ["clamped_swiglu", "swiglu", "geglu"])
@pytest.mark.parametrize("in_dtype", [mx.bfloat16, mx.float32])
def test_xort32_cpu_fallback_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
    n_hot: int,
    e_cold: int,
    k_dim: int,
    i_dim: int,
    layout: str,
    act: str,
    in_dtype: mx.Dtype,
) -> None:
    """Verify exact/tight CPU fallback parity for mixed and uniform `xort3_g128` across K=192/100, layouts, acts, dtypes."""
    monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: False)
    rng = np.random.default_rng(500 + n_hot * 11 + e_cold * 7 + k_dim)
    num_experts = n_hot + e_cold
    gu_wh_np, gu_sh_np = _rand_xort3(rng, n_hot, 2 * i_dim, k_dim, scale=0.02)
    dn_wh_np, dn_sh_np = _rand_xort3(rng, n_hot, k_dim, i_dim, scale=0.02)
    gu_xp_np = gu_xm_np = dn_xp_np = dn_xm_np = None
    gu_xp = gu_xm = dn_xp = dn_xm = None
    if e_cold > 0:
        gu_xp_np, gu_xm_np = _rand_xort2(rng, e_cold, 2 * i_dim, k_dim, L=12, scale=0.015)
        dn_xp_np, dn_xm_np = _rand_xort2(rng, e_cold, k_dim, i_dim, L=12, scale=0.015)
        gu_xp, gu_xm = mx.array(gu_xp_np), mx.array(gu_xm_np)
        dn_xp, dn_xm = mx.array(dn_xp_np), mx.array(dn_xm_np)

    x_mx = mx.array((rng.standard_normal((3, k_dim)) * 0.2).astype(np.float32), dtype=in_dtype)
    mx.eval(x_mx)
    x_ref = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)
    eids_np = np.array([[0, num_experts - 1], [min(1, n_hot - 1), num_experts - 2], [0, 1]], dtype=np.int32)
    scores_np = rng.dirichlet([1.0, 1.0], size=3).astype(np.float32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_mx,
        mx.array(eids_np.astype(np.uint32)),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="xort3_g128",
        L=12,
        act=act,
        gu_layout=layout,
        gu_w_hot=mx.array(gu_wh_np),
        gu_s_hot=mx.array(gu_sh_np),
        gu_xort_packed=gu_xp,
        gu_xort_meta=gu_xm,
        dn_w_hot=mx.array(dn_wh_np),
        dn_s_hot=mx.array(dn_sh_np),
        dn_xort_packed=dn_xp,
        dn_xort_meta=dn_xm,
        scores=mx.array(scores_np, dtype=mx.float32),
        prefill_dequant_min_m=16,
    )
    mx.eval(out_mx)
    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="xort3_g128",
        L=12,
        act=act,
        gu_layout=layout,
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        scores=scores_np,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)
    # Note: passing `scores=` combines to BF16 (`_combine_expert_outputs_f32_to_bf16`), so tolerance is <= 2e-3.
    assert float(np.max(np.abs(got_np - ref_np))) <= 2e-3
    if in_dtype == mx.float32:
        # Without `scores=`, FP32 output stays exact FP32 (<= 1e-5 vs FP32 NumPy reference).
        out_raw = omx.moe_xort_mixed_switch_glu(
            x_mx,
            mx.array(eids_np.astype(np.uint32)),
            k_dim=k_dim,
            interm_dim=i_dim,
            n_hot=n_hot,
            hot_format="xort3_g128",
            L=12,
            act=act,
            gu_layout=layout,
            gu_w_hot=mx.array(gu_wh_np),
            gu_s_hot=mx.array(gu_sh_np),
            gu_xort_packed=gu_xp,
            gu_xort_meta=gu_xm,
            dn_w_hot=mx.array(dn_wh_np),
            dn_s_hot=mx.array(dn_sh_np),
            dn_xort_packed=dn_xp,
            dn_xort_meta=dn_xm,
            scores=None,
            prefill_dequant_min_m=16,
        )
        mx.eval(out_raw)
        ref_raw = omx.reference_omx_xort_moe_np(
            x_ref,
            eids_np,
            k_dim=k_dim,
            interm_dim=i_dim,
            n_hot=n_hot,
            hot_format="xort3_g128",
            L=12,
            act=act,
            gu_layout=layout,
            gu_w_hot=gu_wh_np,
            gu_s_hot=gu_sh_np,
            gu_xort_packed=gu_xp_np,
            gu_xort_meta=gu_xm_np,
            dn_w_hot=dn_wh_np,
            dn_s_hot=dn_sh_np,
            dn_xort_packed=dn_xp_np,
            dn_xort_meta=dn_xm_np,
            scores=None,
        )
        assert float(np.max(np.abs(np.asarray(out_raw, dtype=np.float32) - ref_raw))) <= 1e-5


def test_single_host_sync_hoist_and_chunked_xort3_prefill_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hoisted `rhs_s` cuts host syncs to 1 across gu+dn and `_xort3_chunked_active_prefill` stays bounded."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(707)
        k_dim, i_dim, n_hot, e_cold = 128, 64, 8, 8
        gu_wh_np, gu_sh_np = _rand_xort3(rng, n_hot, 2 * i_dim, k_dim, scale=0.015)
        dn_wh_np, dn_sh_np = _rand_xort3(rng, n_hot, k_dim, i_dim, scale=0.015)
        gu_xp_np, gu_xm_np = _rand_xort2(rng, e_cold, 2 * i_dim, k_dim, L=12, scale=0.01)
        dn_xp_np, dn_xm_np = _rand_xort2(rng, e_cold, k_dim, i_dim, L=12, scale=0.01)

        # 1. Verify _xort3_chunked_active_prefill stays strictly within tight budget and never dequants all E
        deq_calls: list[int] = []
        orig_deq_np = omx.dequantize_xort3_g128_np

        def _spy_deq_np(p: np.ndarray, m: np.ndarray, **kw: Any) -> np.ndarray:
            deq_calls.append(int(p.shape[0]))
            return orig_deq_np(p, m, **kw)

        monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: False)
        monkeypatch.setattr(omx, "dequantize_xort3_g128_np", _spy_deq_np)
        x_mx = mx.array((rng.standard_normal((16, k_dim)) * 0.1).astype(np.float32), dtype=mx.float32)
        lhs = mx.array(np.repeat(np.arange(16, dtype=np.uint32), 2))
        rhs = mx.array(np.tile(np.arange(n_hot, dtype=np.uint32), 4))
        order = mx.argsort(rhs)
        lhs_s, rhs_s = lhs[order], rhs[order]
        mx.eval(x_mx, lhs_s, rhs_s)
        one_expert_bytes = (2 * i_dim) * k_dim * 4
        out_c = omx._xort3_chunked_active_prefill(
            mx,
            x_mx,
            mx.array(gu_wh_np),
            mx.array(gu_sh_np),
            lhs_s,
            rhs_s,
            n_dim=2 * i_dim,
            k_dim=k_dim,
            max_dequant_bytes=2 * one_expert_bytes,
        )
        mx.eval(out_c)
        assert len(deq_calls) >= 4
        assert max(deq_calls) <= 2

        # 2. Verify hoisted single host-sync in moe_xort_mixed_switch_glu when prefill path runs
        seen_is_windowed: list[bool | None] = []
        seen_cold_np_present: list[bool] = []
        orig_cold_pre = omx._cold_xort_chunked_active_prefill

        def _spy_cold_pre(*args: Any, **kwargs: Any) -> mx.array:
            seen_is_windowed.append(kwargs.get("_is_windowed"))
            seen_cold_np_present.append(kwargs.get("_cold_rhs_np") is not None)
            # Run without Metal kernels by computing zero-stub with right shape (testing hoist wiring)
            lhs_i = args[4]
            n_dim_v = int(kwargs["n_dim"])
            return mx.zeros((int(lhs_i.shape[0]), n_dim_v), dtype=args[1].dtype)

        def _spy_hot_qmm(*args: Any, **kwargs: Any) -> mx.array:
            lhs_i = args[2]
            n_dim_v = int(kwargs["n_dim"])
            return mx.zeros((int(lhs_i.shape[0]), n_dim_v), dtype=args[1].dtype)

        def _spy_qmv_metal(*args: Any, **kwargs: Any) -> mx.array:
            lhs_i = args[2]
            return mx.zeros((int(lhs_i.shape[0]), int(kwargs["n_dim"])), dtype=args[1].dtype)

        mx_asarray_count = 0
        orig_asarray = omx.np.asarray

        def _counting_asarray(a: Any, *args: Any, **kwargs: Any) -> np.ndarray:
            nonlocal mx_asarray_count
            if isinstance(a, mx.array):
                mx_asarray_count += 1
            return orig_asarray(a, *args, **kwargs)

        monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: True)
        monkeypatch.setattr(omx, "_cold_xort_chunked_active_prefill", _spy_cold_pre)
        monkeypatch.setattr(omx, "_hot_gather_qmm_sorted", _spy_hot_qmm)
        monkeypatch.setattr(omx, "_launch_omx_qmv_metal", _spy_qmv_metal)
        monkeypatch.setattr(omx.np, "asarray", _counting_asarray)

        x_bf = mx.zeros((16, k_dim), dtype=mx.bfloat16)
        eids = mx.array(np.array([[0, 8], [1, 8]] * 8, dtype=np.uint32))
        _ = omx.moe_xort_mixed_switch_glu(
            x_bf,
            eids,
            k_dim=k_dim,
            interm_dim=i_dim,
            n_hot=n_hot,
            hot_format="xort3_g128",
            L=12,
            gu_w_hot=mx.array(gu_wh_np),
            gu_s_hot=mx.array(gu_sh_np),
            gu_xort_packed=mx.array(gu_xp_np),
            gu_xort_meta=mx.array(gu_xm_np),
            dn_w_hot=mx.array(dn_wh_np),
            dn_s_hot=mx.array(dn_sh_np),
            dn_xort_packed=mx.array(dn_xp_np),
            dn_xort_meta=mx.array(dn_xm_np),
            prefill_dequant_min_m=16,
            prefill_min_toks_per_expert=2,
        )
        assert mx_asarray_count == 1, f"Expected single host sync hoist, got {mx_asarray_count}"
        assert seen_cold_np_present == [True, True]
        assert seen_is_windowed == [False, False]
    finally:
        mx.set_default_device(prev)


def test_omx_xort_switch_glu_adapter_and_xort_io_loader_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify `OmxXortSwitchGLUAdapter` parameters, `forward_sorted`, `exact` invariance, and `xort_io` dispatch."""
    monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: False)
    rng = np.random.default_rng(919)
    e, k_dim, i_dim = 4, 128, 64
    gu_p, gu_m = _rand_xort3(rng, e, 2 * i_dim, k_dim, scale=0.02)
    dn_p, dn_m = _rand_xort3(rng, e, k_dim, i_dim, scale=0.02)

    pfx = "layers.0.mlp.switch_mlp"
    tensors = {
        f"{pfx}.gate_up_proj.packed": mx.array(gu_p, dtype=mx.uint32),
        f"{pfx}.gate_up_proj.meta": mx.array(gu_m, dtype=mx.uint32),
        f"{pfx}.down_proj.packed": mx.array(dn_p, dtype=mx.uint32),
        f"{pfx}.down_proj.meta": mx.array(dn_m, dtype=mx.uint32),
    }

    k_dims = {f"{pfx}.gate_up_proj": k_dim, f"{pfx}.down_proj": i_dim}
    # kind="moe" and kind="mixed" return OmxXortSwitchGLUAdapter
    for kind in ("moe", "mixed"):
        man = XortLayerManifest(root=tmp_path, kind=kind, L=12, codec=XORT_CODEC_XORT3, k_dims=k_dims)
        mod = _build_xort_switch_glu_from_tensors(tensors, 0, manifest=man, act="swiglu")
        assert isinstance(mod, OmxXortSwitchGLUAdapter)
        assert mod._offload is None
        assert mod.is_omx_xort is True
        assert mod.num_experts == e and mod.n_hot == e and mod.hot_format == "xort3_g128"
        flat_params = dict(tree_flatten(mod.parameters()))
        assert len(flat_params) == 4

    # Verify as_weights() invalidates its cached wrapper when a tensor is replaced (e.g. nn.Module.update / zero probe)
    w_before = mod.as_weights()
    assert mod.as_weights() is w_before
    new_gu = mx.zeros_like(mod["gu_w_hot"])
    mod["gu_w_hot"] = new_gu
    w_after = mod.as_weights()
    assert w_after is not w_before and w_after.gu_w_hot is new_gu
    mod["gu_w_hot"] = mx.array(gu_p, dtype=mx.uint32)

    # kind="dense" still rejected fail-closed (preserves test_xort3_metal_cpu:665 contract)
    man_dense = XortLayerManifest(root=tmp_path, kind="dense", L=12, codec=XORT_CODEC_XORT3)
    with pytest.raises(ValueError, match="xort3_g128 is not supported for MoE"):
        _build_xort_switch_glu_from_tensors(tensors, 0, manifest=man_dense)

    # Mismatched gate_up/down codecs rejected
    man_mix_codec = XortLayerManifest(
        root=tmp_path,
        kind="moe",
        L=12,
        codec=XORT_CODEC_XORT2,
        codecs={f"{pfx}.gate_up_proj": XORT_CODEC_XORT3, f"{pfx}.down_proj": XORT_CODEC_XORT2},
    )
    with pytest.raises(ValueError, match="Mixed gate_up/down"):
        _build_xort_switch_glu_from_tensors(tensors, 0, manifest=man_mix_codec)

    # Forward consistency: __call__, exact=True, singleton=True, forward_sorted, empty
    x = mx.array((rng.standard_normal((3, k_dim)) * 0.2).astype(np.float32), dtype=mx.float32)
    eids = mx.array([[0, 2], [1, 3], [2, 0]], dtype=mx.uint32)
    scores = mx.array([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]], dtype=mx.float32)
    mx.eval(x, eids, scores)

    y_raw = mod(x, eids)
    y_exact = mod(x, eids, exact=True)
    y_sing = mod(x, eids, singleton=True)
    y_sorted, inv = mod.forward_sorted(x, eids)
    y_weighted = mod(x, eids, scores)
    mx.eval(y_raw, y_exact, y_sing, y_sorted, inv, y_weighted)

    assert tuple(y_raw.shape) == (3, 2, k_dim)
    assert tuple(y_sorted.shape) == (6, 1, k_dim)
    assert tuple(y_weighted.shape) == (3, k_dim)
    np.testing.assert_allclose(np.asarray(y_exact), np.asarray(y_raw), atol=1e-6)
    np.testing.assert_allclose(np.asarray(y_sing), np.asarray(y_raw), atol=1e-6)
    np.testing.assert_allclose(np.asarray(y_sorted[inv]).reshape(3, 2, k_dim), np.asarray(y_raw), atol=1e-6)
    expected_w = np.sum(np.asarray(y_raw) * np.asarray(scores)[:, :, None], axis=1)
    np.testing.assert_allclose(np.asarray(y_weighted), expected_w, atol=1e-6)

    y_empty = mod(mx.zeros((0, k_dim), dtype=mx.float32), mx.zeros((0, 2), dtype=mx.uint32))
    assert tuple(y_empty.shape) == (0, 2, k_dim)
    ys_empty, inv_empty = mod.forward_sorted(mx.zeros((0, k_dim), dtype=mx.float32), mx.zeros((0, 2), dtype=mx.uint32))
    assert tuple(ys_empty.shape) == (0, 1, k_dim) and tuple(inv_empty.shape) == (0,)


def test_metal_source_invariants_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect generated Metal source for `pal_tg[1024]`, unconditional barrier, `has_cold=False`, `ulong` 6-bit routes, and header reuse."""
    captured: dict[str, dict[str, Any]] = {}

    class _FakeFast:
        @staticmethod
        def metal_kernel(**kwargs: Any) -> dict[str, Any]:
            captured[str(kwargs["name"])] = kwargs
            return kwargs

    class _FakeMx:
        fast = _FakeFast()

    monkeypatch.setattr(omx, "_OMX_QMV_KERNELS", {})
    k_mix = omx._get_omx_xort_qmv_kernel(
        _FakeMx(), L=12, hot_format="xort3_g128", k_lanes=8, rn=2, tg_simds=2, k_mod64=True, has_bias=False, dtype_tag="bf16_f16", has_cold=True
    )
    k_uni = omx._get_omx_xort_qmv_kernel(
        _FakeMx(), L=12, hot_format="xort3_g128", k_lanes=8, rn=2, tg_simds=2, k_mod64=True, has_bias=False, dtype_tag="bf16_f16", has_cold=False
    )
    k_routes = omx._get_decode_routes_kernel(_FakeMx())

    assert "threadgroup half2 pal_tg[1024];" in k_mix["source"]
    assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in k_mix["source"]
    assert "xort3_u64_l12" in k_mix["header"]
    assert "PAL32_SP" not in k_mix["source"]
    assert "packed" in k_mix["input_names"] and "pal_dev" in k_mix["input_names"]
    assert "packed" not in k_uni["input_names"] and "meta" not in k_uni["input_names"] and "pal_dev" not in k_uni["input_names"]
    assert "ulong" in k_routes["source"]
    assert "<< 24" in k_routes["source"]
    assert "6u *" in k_routes["source"] or "* 6u" in k_routes["source"] or "6 *" in k_routes["source"] or "* 6" in k_routes["source"]
    assert XORT3_G128_PACKED_WORDS == 12


def test_bounded_lru_caches_evict_lru_and_stay_bounded_cpu() -> None:
    """Verify `_PARAMS_CACHE` (512) and `_LHS_REPEAT_CACHE` (128) use LRU eviction instead of sticking full."""
    prev = mx.default_device()
    saved_params = OrderedDict(omx._PARAMS_CACHE)
    saved_lhs = OrderedDict(omx._LHS_REPEAT_CACHE)
    mx.set_default_device(mx.cpu)
    try:
        assert isinstance(omx._PARAMS_CACHE, OrderedDict)
        assert isinstance(omx._LHS_REPEAT_CACHE, OrderedDict)
        omx._PARAMS_CACHE.clear()
        omx._LHS_REPEAT_CACHE.clear()

        for i in range(omx._PARAMS_CACHE_MAX):
            omx._get_u32_params(mx, 2048, 2048, i, i % 27)
        assert len(omx._PARAMS_CACHE) == omx._PARAMS_CACHE_MAX
        # Touch entry 0 so entry 1 becomes least recently used.
        hot0 = omx._get_u32_params(mx, 2048, 2048, 0, 0)
        new_arr = omx._get_u32_params(mx, 2048, 2048, 9999, 26)
        assert len(omx._PARAMS_CACHE) == omx._PARAMS_CACHE_MAX
        assert (2048, 2048, 0, 0) in omx._PARAMS_CACHE
        assert (2048, 2048, 1, 1) not in omx._PARAMS_CACHE
        assert (2048, 2048, 9999, 26) in omx._PARAMS_CACHE
        assert omx._get_u32_params(mx, 2048, 2048, 0, 0) is hot0
        assert omx._get_u32_params(mx, 2048, 2048, 9999, 26) is new_arr

        for i in range(1, omx._LHS_REPEAT_CACHE_MAX + 1):
            omx._get_lhs_repeat(mx, i, 4)
        assert len(omx._LHS_REPEAT_CACHE) == omx._LHS_REPEAT_CACHE_MAX
        lhs1 = omx._get_lhs_repeat(mx, 1, 4)
        lhs_new = omx._get_lhs_repeat(mx, omx._LHS_REPEAT_CACHE_MAX + 5, 8)
        assert len(omx._LHS_REPEAT_CACHE) == omx._LHS_REPEAT_CACHE_MAX
        assert (1, 4) in omx._LHS_REPEAT_CACHE
        assert (2, 4) not in omx._LHS_REPEAT_CACHE
        assert (omx._LHS_REPEAT_CACHE_MAX + 5, 8) in omx._LHS_REPEAT_CACHE
        assert omx._get_lhs_repeat(mx, 1, 4) is lhs1
        assert omx._get_lhs_repeat(mx, omx._LHS_REPEAT_CACHE_MAX + 5, 8) is lhs_new

        # Verify mx.array / mx.eval execute outside the cache locks and concurrent re-insert refreshes MRU order.
        omx._PARAMS_CACHE.clear()
        omx._LHS_REPEAT_CACHE.clear()
        k0 = (77, 1, 0, 0)
        k1 = (77, 1, 1, 0)
        injected = {"done": False}

        class _LockCheckMx:
            uint32 = mx.uint32

            @staticmethod
            def array(vals: Any, dtype: Any = None) -> mx.array:
                assert not omx._PARAMS_CACHE_LOCK.locked()
                return mx.array(vals, dtype=dtype)

            @staticmethod
            def arange(n: int, dtype: Any = None) -> mx.array:
                assert not omx._LHS_REPEAT_CACHE_LOCK.locked()
                return mx.arange(n, dtype=dtype)

            @staticmethod
            def repeat(a: mx.array, r: int) -> mx.array:
                assert not omx._LHS_REPEAT_CACHE_LOCK.locked()
                return mx.repeat(a, r)

            @staticmethod
            def eval(*args: Any) -> None:
                assert not omx._PARAMS_CACHE_LOCK.locked()
                assert not omx._LHS_REPEAT_CACHE_LOCK.locked()
                mx.eval(*args)
                # Simulate another thread inserting k0 at oldest slot before filling remaining slots while we missed.
                if not injected["done"] and args and tuple(int(v) for v in np.asarray(args[0]).tolist()) == k0:
                    injected["done"] = True
                    with omx._PARAMS_CACHE_LOCK:
                        omx._PARAMS_CACHE[k0] = mx.array(list(k0), dtype=mx.uint32)
                        for j in range(1, omx._PARAMS_CACHE_MAX):
                            omx._PARAMS_CACHE[(77, 1, j, 0)] = mx.array([77, 1, j, 0], dtype=mx.uint32)

        _ = omx._get_u32_params(_LockCheckMx, *k0)
        assert injected["done"] is True
        assert next(iter(omx._PARAMS_CACHE)) == k1, "Re-insert must move k0 to MRU tail"
        _ = omx._get_u32_params(_LockCheckMx, 77, 1, 99999, 0)
        assert k0 in omx._PARAMS_CACHE and k1 not in omx._PARAMS_CACHE
        assert len(omx._PARAMS_CACHE) == omx._PARAMS_CACHE_MAX
        _ = omx._get_lhs_repeat(_LockCheckMx, 3, 2)

        # Concurrent multi-thread hammer across > max_size keys for both caches.
        omx._PARAMS_CACHE.clear()
        omx._LHS_REPEAT_CACHE.clear()
        barrier = threading.Barrier(6)

        def _worker(tid: int) -> None:
            barrier.wait(timeout=5.0)
            for j in range(220):
                p = omx._get_u32_params(mx, 1024, tid, j, j % 27)
                assert p.shape == (4,)
                l_arr = omx._get_lhs_repeat(mx, (j % 180) + 1, 2)
                assert l_arr.shape == (((j % 180) + 1) * 2,)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_worker, t) for t in range(6)]
            for f in futs:
                f.result()
        assert len(omx._PARAMS_CACHE) <= omx._PARAMS_CACHE_MAX
        assert len(omx._LHS_REPEAT_CACHE) <= omx._LHS_REPEAT_CACHE_MAX
    finally:
        omx._PARAMS_CACHE.clear()
        omx._PARAMS_CACHE.update(saved_params)
        omx._LHS_REPEAT_CACHE.clear()
        omx._LHS_REPEAT_CACHE.update(saved_lhs)
        mx.set_default_device(prev)


def test_shared_dequant_scratch_budget_active_experts_and_xort3_sparse_filter_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 4-phase shared scratch budget, unconditional `active_experts`, sparse `xort3` QMV filter, and adapter wiring."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(1337)
        k_dim, i_dim, n_hot, e_cold = 128, 64, 4, 4
        gu_wh_np, gu_sh_np = _rand_xort3(rng, n_hot, 2 * i_dim, k_dim, scale=0.015)
        dn_wh_np, dn_sh_np = _rand_xort3(rng, n_hot, k_dim, i_dim, scale=0.015)
        gu_xp_np, gu_xm_np = _rand_xort2(rng, e_cold, 2 * i_dim, k_dim, L=12, scale=0.01)
        dn_xp_np, dn_xm_np = _rand_xort2(rng, e_cold, k_dim, i_dim, L=12, scale=0.01)

        gu_wh, gu_sh = mx.array(gu_wh_np), mx.array(gu_sh_np)
        dn_wh, dn_sh = mx.array(dn_wh_np), mx.array(dn_sh_np)
        gu_xp, gu_xm = mx.array(gu_xp_np), mx.array(gu_xm_np)
        dn_xp, dn_xm = mx.array(dn_xp_np), mx.array(dn_xm_np)
        mx.eval(gu_wh, gu_sh, dn_wh, dn_sh, gu_xp, gu_xm, dn_xp, dn_xm)

        # Single-expert BF16 sizes: gu = 128*128*2 = 32 KiB, dn = 128*64*2 = 16 KiB.
        # Choose budget = 96 KiB so each individual phase fits (<= 2*32=64 KiB for gu, 2*16=32 KiB for dn),
        # yet summing all 4 phases (64 + 64 + 32 + 32 = 192 KiB) would overflow without shared pre-flush!
        gu_bpe = (2 * i_dim) * k_dim * 2
        budget_bytes = 3 * gu_bpe  # 96 KiB

        # Track live lazy chunks by exact array identity (strong refs kept until flushed so ids cannot recycle).
        live_by_id: dict[int, tuple[mx.array, int]] = {}
        untagged_alloc_bytes = 0
        peak_live = 0
        eval_calls = 0
        cold_active_flags: list[tuple[int, int]] = []  # (packed.shape[0], active_experts.size)
        xort3_deq_e_counts: list[int] = []
        sparse_qmv_calls: list[tuple[str, int]] = []

        orig_eval = mx.eval
        orig_gather_mm = mx.gather_mm
        orig_record = omx._DequantScratchBudget.record

        def _reset_tracker() -> None:
            nonlocal untagged_alloc_bytes, peak_live, eval_calls
            live_by_id.clear()
            untagged_alloc_bytes = 0
            peak_live = 0
            eval_calls = 0

        def _cpu_gather_mm(a: mx.array, b: mx.array, **kwargs: Any) -> mx.array:
            # MLX CPU gather_mm only supports float32; cast for simulated-Metal BF16 test.
            out_dt = a.dtype
            res = orig_gather_mm(a.astype(mx.float32), b.astype(mx.float32), **kwargs)
            return res if res.dtype == out_dt else res.astype(out_dt)

        def _spy_eval(*args: Any, **kwargs: Any) -> Any:
            nonlocal eval_calls
            hit = False
            for a in args:
                if isinstance(a, mx.array) and id(a) in live_by_id:
                    live_by_id.pop(id(a))
                    hit = True
            if hit:
                eval_calls += 1
            return orig_eval(*args, **kwargs)

        def _spy_record(self_b: Any, mx_mod: Any, out: Any, chunk_bytes: int) -> None:
            nonlocal untagged_alloc_bytes
            cb = int(chunk_bytes)
            untagged_alloc_bytes -= cb
            assert untagged_alloc_bytes >= 0
            live_by_id[id(out)] = (out, cb)
            orig_record(self_b, mx_mod, out, cb)

        def _record_alloc(n_bytes: int) -> None:
            nonlocal untagged_alloc_bytes, peak_live
            untagged_alloc_bytes += int(n_bytes)
            cur = untagged_alloc_bytes + sum(b for _, b in live_by_id.values())
            if cur > peak_live:
                peak_live = cur

        def _fake_deq_xort2(
            packed: Any, meta: Any, *, K: int, L: int = 12, dtype: Any | None = None, active_experts: Any | None = None
        ) -> mx.array:
            assert active_experts is not None, "Expected active_experts instead of eager cold_packed[eids_mx] copy"
            cold_active_flags.append((int(packed.shape[0]), int(active_experts.size)))
            n_out = int(packed.shape[1])
            eb = 4 if dtype == mx.float32 else 2
            _record_alloc(int(active_experts.size) * n_out * int(K) * eb)
            return mx.zeros((int(active_experts.size), n_out, int(K)), dtype=dtype or mx.bfloat16)

        def _fake_deq_xort3(packed: Any, meta: Any, *, K: int, dtype: Any | None = None) -> mx.array:
            e_sub = int(packed.shape[0])
            n_out = int(packed.shape[1])
            eb = 4 if dtype == mx.float32 else 2
            xort3_deq_e_counts.append(e_sub)
            _record_alloc(e_sub * n_out * int(K) * eb)
            return mx.zeros((e_sub, n_out, int(K)), dtype=dtype or mx.bfloat16)

        def _fake_qmv(_mx: Any, x_2d: Any, lhs: Any, rhs: Any, **kwargs: Any) -> mx.array:
            sparse_qmv_calls.append((str(kwargs["hot_format"]), int(rhs.size)))
            return mx.zeros((int(lhs.size), int(kwargs["n_dim"])), dtype=x_2d.dtype)

        monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: True)
        monkeypatch.setattr(omx, "dequantize_xor_trellis_metal", _fake_deq_xort2)
        monkeypatch.setattr(omx, "dequantize_xort3_metal", _fake_deq_xort3)
        monkeypatch.setattr(omx, "_launch_omx_qmv_metal", _fake_qmv)
        monkeypatch.setattr(omx._DequantScratchBudget, "record", _spy_record)
        monkeypatch.setattr(mx, "gather_mm", _cpu_gather_mm)
        monkeypatch.setattr(mx, "eval", _spy_eval)

        # Hot experts 0, 1 get 4 tokens each (dense >= 4); cold experts 4, 5 get 4 tokens each (dense >= 4).
        # Also route hot expert 2 once (sparse < 4) to verify _xort3_chunked_active_prefill filters it to QMV!
        rows = [[0, 4], [0, 4], [0, 4], [0, 4], [1, 5], [1, 5], [1, 5], [1, 5], [2, 6]]
        x_bf = mx.zeros((len(rows), k_dim), dtype=mx.bfloat16)
        eids = mx.array(np.array(rows, dtype=np.uint32))
        orig_eval(x_bf, eids)

        adapter = OmxXortSwitchGLUAdapter(
            k_dim=k_dim,
            interm_dim=i_dim,
            num_experts=n_hot + e_cold,
            n_hot=n_hot,
            hot_format="xort3_g128",
            gu_w_hot=gu_wh,
            gu_s_hot=gu_sh,
            gu_xort_packed=gu_xp,
            gu_xort_meta=gu_xm,
            dn_w_hot=dn_wh,
            dn_s_hot=dn_sh,
            dn_xort_packed=dn_xp,
            dn_xort_meta=dn_xm,
            prefill_dequant_min_m=4,
            prefill_min_toks_per_expert=4,
            prefill_dequant_max_bytes=budget_bytes,
        )
        out = adapter(x_bf, eids)
        assert tuple(out.shape) == (len(rows), 2, k_dim)
        # Every cold call passed full E_cold=4 tensor + active_experts subset (size 2).
        assert cold_active_flags == [(e_cold, 2), (e_cold, 2)]
        # Only dense hot experts {0, 1} were dequantized (expert 2 went to zero-dequant QMV).
        assert xort3_deq_e_counts == [2, 2]
        assert sparse_qmv_calls == [
            ("xort3_g128", 1),
            ("none", 1),
            ("xort3_g128", 1),
            ("none", 1),
        ]
        # Peak live lazy dequant bytes across all 4 phases stayed <= 96 KiB (not 192 KiB!),
        # AND the trailing partial dn_cold chunk (32 KiB) was flushed on exit (P1 fix).
        assert peak_live <= budget_bytes, f"Peak live {peak_live} B exceeded shared budget {budget_bytes} B"
        assert eval_calls >= 2
        assert live_by_id == {} and untagged_alloc_bytes == 0

        # Standalone moe_xort_mixed_qmv (both cold and uniform xort3) flushes trailing partial chunk on exit.
        rows3 = mx.array(np.array([[0, 1], [0, 1], [2, 2]], dtype=np.uint32))  # 3 experts -> 64 + 32 KiB
        x3 = mx.zeros((3, k_dim), dtype=mx.bfloat16)
        orig_eval(rows3, x3)
        _reset_tracker()
        _ = omx.moe_xort_mixed_qmv(
            x3,
            rows3,
            k_dim=k_dim,
            n_dim=2 * i_dim,
            n_hot=0,
            hot_format="none",
            L=12,
            xort_packed=gu_xp,
            xort_meta=gu_xm,
            prefill_dequant_min_m=1,
            prefill_min_toks_per_expert=2,
            prefill_dequant_max_bytes=2 * gu_bpe,  # 64 KiB
        )
        assert peak_live == 2 * gu_bpe and live_by_id == {} and untagged_alloc_bytes == 0

        _reset_tracker()
        _ = omx.moe_xort_mixed_qmv(
            x3,
            rows3,
            k_dim=k_dim,
            n_dim=2 * i_dim,
            n_hot=n_hot,
            hot_format="xort3_g128",
            L=12,
            w_hot=gu_wh,
            s_hot=gu_sh,
            prefill_dequant_min_m=1,
            prefill_min_toks_per_expert=2,
            prefill_dequant_max_bytes=2 * gu_bpe,  # 64 KiB
        )
        assert peak_live == 2 * gu_bpe and live_by_id == {} and untagged_alloc_bytes == 0

        # Single-chunk > max_bytes (1 expert = 32 KiB, budget = 16 KiB) flushes every expert so they never overlap.
        _reset_tracker()
        _ = omx.moe_xort_mixed_qmv(
            x3,
            rows3,
            k_dim=k_dim,
            n_dim=2 * i_dim,
            n_hot=n_hot,
            hot_format="xort3_g128",
            L=12,
            w_hot=gu_wh,
            s_hot=gu_sh,
            prefill_dequant_min_m=1,
            prefill_min_toks_per_expert=2,
            prefill_dequant_max_bytes=gu_bpe // 2,  # 16 KiB < 32 KiB single expert
        )
        assert peak_live == gu_bpe and eval_calls == 3 and live_by_id == {} and untagged_alloc_bytes == 0

        # Also verify FP32 input keeps xort3 on decoupled dequant (no sparse QMV call).
        sparse_qmv_calls.clear()
        xort3_deq_e_counts.clear()
        _reset_tracker()
        _ = adapter(x_bf.astype(mx.float32), eids)
        assert all(fmt != "xort3_g128" for fmt, _ in sparse_qmv_calls)
        assert sum(xort3_deq_e_counts) >= 6  # experts {0, 1, 2} for gu and dn
        assert live_by_id == {}

        # Verify large budget (total 192 KiB < 512 KiB) performs 0 premature eval flushes.
        _reset_tracker()
        w_obj = adapter.as_weights()
        _ = w_obj(x_bf, eids, prefill_dequant_min_m=4, prefill_min_toks_per_expert=4, prefill_dequant_max_bytes=512 * 1024)
        assert eval_calls == 0
        assert peak_live == 192 * 1024
        assert sum(b for _, b in live_by_id.values()) == 192 * 1024

        # Verify uniform xort3_g128 (e_cold=0) also shares budget across gu + dn (64 + 32 = 96 > 64 KiB -> flushes).
        _reset_tracker()
        u_rows = [[0, 1]] * 4
        u_x = mx.zeros((4, k_dim), dtype=mx.bfloat16)
        u_e = mx.array(np.array(u_rows, dtype=np.uint32))
        orig_eval(u_x, u_e)
        ad_uni = OmxXortSwitchGLUAdapter(
            k_dim=k_dim,
            interm_dim=i_dim,
            num_experts=n_hot,
            n_hot=n_hot,
            hot_format="xort3_g128",
            gu_w_hot=gu_wh,
            gu_s_hot=gu_sh,
            dn_w_hot=dn_wh,
            dn_s_hot=dn_sh,
            prefill_dequant_min_m=4,
            prefill_min_toks_per_expert=4,
            prefill_dequant_max_bytes=2 * gu_bpe,  # 64 KiB
        )
        _ = ad_uni(u_x, u_e)
        assert peak_live <= 2 * gu_bpe
        assert eval_calls >= 1 and live_by_id == {}

        # Verify interleaved sparse + dense xort3 scatter reassembly, e0>0 contiguous slices,
        # all-sparse early return, and multi-chunk interleaved scatter (max_chunk_e=1).
        tagged_deq_calls = 0

        def _tagged_deq_xort3(packed: Any, meta: Any, *, K: int, dtype: Any | None = None) -> mx.array:
            nonlocal tagged_deq_calls
            tagged_deq_calls += 1
            # packed[i, 0, 0] holds sentinel expert id encoded below.
            e_sub, n_out = int(packed.shape[0]), int(packed.shape[1])
            vals = np.asarray(packed[:, 0, 0], dtype=np.float32)[:, None, None]
            w = np.zeros((e_sub, n_out, int(K)), dtype=np.float32)
            w[:, :, 0:1] = vals
            return mx.array(w, dtype=dtype or mx.float32)

        def _tagged_qmv(_mx: Any, x_2d: Any, lhs: Any, rhs: Any, **kwargs: Any) -> mx.array:
            r_np = np.asarray(rhs, dtype=np.float32) + 100.0
            out = np.broadcast_to(r_np[:, None], (len(r_np), int(kwargs["n_dim"]))).copy()
            return mx.array(out, dtype=x_2d.dtype)

        class _SliceSpyArray:
            def __init__(self, inner: mx.array, keys: list[Any]) -> None:
                self._inner = inner
                self._keys = keys
                self.shape = inner.shape
                self.size = inner.size
                self.dtype = inner.dtype
                self.ndim = inner.ndim

            def __getitem__(self, key: Any) -> mx.array:
                self._keys.append(key)
                return self._inner[key]

        monkeypatch.setattr(omx, "dequantize_xort3_metal", _tagged_deq_xort3)
        monkeypatch.setattr(omx, "_launch_omx_qmv_metal", _tagged_qmv)
        monkeypatch.setattr(omx._DequantScratchBudget, "record", orig_record)
        tag_p_np = gu_wh_np.copy()
        for ei in range(n_hot):
            tag_p_np[ei, 0, 0] = ei + 10
        tag_p_mx = mx.array(tag_p_np)
        orig_eval(tag_p_mx)
        rhs_sorted = mx.array([0, 1, 1, 2, 3, 3], dtype=mx.uint32)
        lhs_sorted = mx.arange(6, dtype=mx.uint32)
        x_ones = mx.ones((6, k_dim), dtype=mx.bfloat16)
        orig_eval(rhs_sorted, lhs_sorted, x_ones)
        for cap_b, exp_calls in ((512 * 1024, 1), (gu_bpe, 2)):
            tagged_deq_calls = 0
            y_mix = omx._xort3_chunked_active_prefill(
                mx, x_ones, tag_p_mx, gu_sh, lhs_sorted, rhs_sorted,
                n_dim=2 * i_dim, k_dim=k_dim, max_dequant_bytes=cap_b, min_toks_per_expert=2,
            )
            orig_eval(y_mix)
            assert tagged_deq_calls == exp_calls
            assert np.asarray(y_mix[:, 0].astype(mx.float32)).tolist() == [100.0, 11.0, 11.0, 102.0, 13.0, 13.0]

        # e0 > 0 contiguous slice [1, 2] -> slice(1, 3), and singleton [3] -> slice(3, 4) (zero-copy view, not gather).
        for rhs_vals, exp_slice, exp_out in (
            ([1, 1, 2, 2], slice(1, 3), [11.0, 11.0, 12.0, 12.0]),
            ([3, 3], slice(3, 4), [13.0, 13.0]),
        ):
            keys: list[Any] = []
            r_m = mx.array(rhs_vals, dtype=mx.uint32)
            l_m = mx.arange(len(rhs_vals), dtype=mx.uint32)
            orig_eval(r_m, l_m)
            y_sl = omx._xort3_chunked_active_prefill(
                mx, x_ones[: len(rhs_vals)], _SliceSpyArray(tag_p_mx, keys), gu_sh, l_m, r_m,
                n_dim=2 * i_dim, k_dim=k_dim, max_dequant_bytes=512 * 1024, min_toks_per_expert=2,
            )
            orig_eval(y_sl)
            assert keys == [exp_slice]
            assert np.asarray(y_sl[:, 0].astype(mx.float32)).tolist() == exp_out

        # All-sparse xort3_g128 early return -> 0 dequant calls, all routed via QMV.
        tagged_deq_calls = 0
        r_sp = mx.array([0, 1, 2, 3], dtype=mx.uint32)
        l_sp = mx.arange(4, dtype=mx.uint32)
        orig_eval(r_sp, l_sp)
        y_sp = omx._xort3_chunked_active_prefill(
            mx, x_ones[:4], tag_p_mx, gu_sh, l_sp, r_sp,
            n_dim=2 * i_dim, k_dim=k_dim, max_dequant_bytes=512 * 1024, min_toks_per_expert=2,
        )
        orig_eval(y_sp)
        assert tagged_deq_calls == 0
        assert np.asarray(y_sp[:, 0].astype(mx.float32)).tolist() == [100.0, 101.0, 102.0, 103.0]

        # Verify adapter format-aware default prefill_dequant_max_bytes when None is passed.
        ad_x3 = OmxXortSwitchGLUAdapter(
            k_dim=k_dim, interm_dim=i_dim, num_experts=n_hot + e_cold, n_hot=n_hot, hot_format="xort3_g128"
        )
        ad_q4 = OmxXortSwitchGLUAdapter(
            k_dim=k_dim, interm_dim=i_dim, num_experts=n_hot + e_cold, n_hot=n_hot, hot_format="affine_q4_g64"
        )
        ad_no = OmxXortSwitchGLUAdapter(
            k_dim=k_dim, interm_dim=i_dim, num_experts=e_cold, n_hot=0, hot_format="none"
        )
        assert ad_x3.prefill_dequant_max_bytes == 64 * 1024 * 1024
        assert ad_q4.prefill_dequant_max_bytes == 128 * 1024 * 1024
        assert ad_no.prefill_dequant_max_bytes == 256 * 1024 * 1024
    finally:
        mx.set_default_device(prev)


def test_omx_adapter_exact_single_launch_and_zero_ulp_parity_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `exact=True` collapses to 1 Metal launch (`0.0 ULP` vs per-row loop) and preserves safe fallbacks."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(2026)
        k_dim, i_dim, n_hot, e_cold, top_k = 128, 64, 4, 4, 4
        gu_wh_np, gu_sh_np = _rand_xort3(rng, n_hot, 2 * i_dim, k_dim, scale=0.02)
        dn_wh_np, dn_sh_np = _rand_xort3(rng, n_hot, k_dim, i_dim, scale=0.02)
        gu_xp_np, gu_xm_np = _rand_xort2(rng, e_cold, 2 * i_dim, k_dim, L=12, scale=0.015)
        dn_xp_np, dn_xm_np = _rand_xort2(rng, e_cold, k_dim, i_dim, L=12, scale=0.015)

        adapter = OmxXortSwitchGLUAdapter(
            k_dim=k_dim,
            interm_dim=i_dim,
            num_experts=n_hot + e_cold,
            n_hot=n_hot,
            hot_format="xort3_g128",
            act="swiglu",
            gu_w_hot=mx.array(gu_wh_np),
            gu_s_hot=mx.array(gu_sh_np),
            gu_xort_packed=mx.array(gu_xp_np),
            gu_xort_meta=mx.array(gu_xm_np),
            dn_w_hot=mx.array(dn_wh_np),
            dn_s_hot=mx.array(dn_sh_np),
            dn_xort_packed=mx.array(dn_xp_np),
            dn_xort_meta=mx.array(dn_xm_np),
            group_decode_tasks=True,
        )

        # Deterministic per-task CPU model matching independent grid.y Metal QMV execution.
        def _stub_fused_gu(_mx: Any, x_2d: Any, lhs: Any, rhs: Any, **kw: Any) -> mx.array:
            x_np = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)
            l_np = np.asarray(lhs, dtype=np.int64)
            r_np = np.asarray(rhs, dtype=np.int64)
            out = np.empty((len(r_np), int(kw["interm_dim"])), dtype=np.float32)
            for ti, (tok, eid) in enumerate(zip(l_np, r_np)):
                out[ti] = np.tanh(x_np[tok, : int(kw["interm_dim"])] * (0.25 + 0.1 * eid))
            return mx.array(out, dtype=x_2d.dtype)

        def _stub_qmv(_mx: Any, x_2d: Any, lhs: Any, rhs: Any, **kw: Any) -> mx.array:
            assert kw.get("decode_routes") is None, "exact=True must never pass decode_routes"
            x_np = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)
            l_np = np.asarray(lhs, dtype=np.int64)
            r_np = np.asarray(rhs, dtype=np.int64)
            n_out = int(kw["n_dim"])
            out = np.empty((len(r_np), n_out), dtype=np.float32)
            for ti, (tok, eid) in enumerate(zip(l_np, r_np)):
                v = x_np[tok]
                out[ti] = np.concatenate([v, -0.5 * v])[:n_out] * (0.3 + 0.05 * eid)
            return mx.array(out, dtype=x_2d.dtype)

        # 1. Simulated Metal: single launch + exact 0.0 ULP vs per-row loop across B in {1, 2, 4, 8, 20}
        # (B=20, top_k=4 -> m_tasks=80 > DEFAULT_FUSED_GU_MAX_M=64 verifies fused_gu_max_m scales to m_tasks).
        monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: True)
        monkeypatch.setattr(omx, "_launch_omx_fused_gu_act_metal", _stub_fused_gu)
        monkeypatch.setattr(omx, "_launch_omx_qmv_metal", _stub_qmv)

        seen_calls: list[dict[str, Any]] = []
        orig_switch = omx.moe_xort_mixed_switch_glu

        def _spy_switch(*args: Any, **kwargs: Any) -> mx.array:
            seen_calls.append(dict(kwargs))
            return orig_switch(*args, **kwargs)

        monkeypatch.setattr(omx, "moe_xort_mixed_switch_glu", _spy_switch)
        for b_sz in (1, 2, 4, 8, 20):
            # Skewed Zipf-like colliding routing + non-uniform softmax scores
            eids_np = np.tile(np.array([[0, 1, 4, 5], [0, 4, 1, 2]], dtype=np.uint32), ((b_sz + 1) // 2, 1))[:b_sz]
            logits = rng.standard_normal((b_sz, top_k)).astype(np.float32) * 2.0
            scores_np = np.exp(logits - logits.max(axis=-1, keepdims=True))
            scores_np /= scores_np.sum(axis=-1, keepdims=True)
            x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
            eids_mx = mx.array(eids_np)
            scores_mx = mx.array(scores_np, dtype=mx.float32)
            mx.eval(x_bf, eids_mx, scores_mx)

            seen_calls.clear()
            y_single = adapter(x_bf, eids_mx, scores=scores_mx, exact=True)
            mx.eval(y_single)
            assert len(seen_calls) == 1, f"B={b_sz}: expected 1 launch, got {len(seen_calls)}"
            assert seen_calls[0]["group_decode_tasks"] is False
            assert seen_calls[0]["prefill_dequant_min_m"] == b_sz + 1
            assert seen_calls[0]["fused_gu_max_m"] == max(64, b_sz * top_k)

            seen_calls.clear()
            y_sing = adapter(x_bf, eids_mx, scores=scores_mx, exact=True, singleton=True)
            mx.eval(y_sing)
            assert len(seen_calls) == b_sz
            np.testing.assert_array_equal(
                np.asarray(y_single.view(mx.uint16)), np.asarray(y_sing.view(mx.uint16))
            )

        # FP32 xort3_g128 and pure-hot affine_q4_g64 stay on per-row loop for exact=True.
        x_f32 = mx.zeros((4, k_dim), dtype=mx.float32)
        e4 = mx.array([[0, 1, 4, 5]] * 4, dtype=mx.uint32)
        seen_calls.clear()
        monkeypatch.setattr(
            omx, "moe_xort_mixed_switch_glu", lambda *a, **kw: (seen_calls.append(kw) or mx.zeros((1, 4, k_dim)))
        )
        _ = adapter(x_f32, e4, exact=True)
        assert len(seen_calls) == 4

        ad_pure_q4 = OmxXortSwitchGLUAdapter(
            k_dim=k_dim, interm_dim=i_dim, num_experts=n_hot, n_hot=n_hot, hot_format="affine_q4_g64"
        )
        seen_calls.clear()
        _ = ad_pure_q4(mx.zeros((4, k_dim), dtype=mx.bfloat16), e4, exact=True)
        assert len(seen_calls) == 4

        # num_experts > n_hot WITHOUT loaded cold tensors (or meta=None, or E_cold=0) falls back to per-row loop.
        for bad_cold_kw in (
            {},
            {"gu_xort_packed": mx.zeros((e_cold, 2 * i_dim, 8), dtype=mx.uint32), "gu_xort_meta": None},
            {
                "gu_xort_packed": mx.zeros((0, 2 * i_dim, 8), dtype=mx.uint32),
                "gu_xort_meta": mx.zeros((0, 2 * i_dim, 1), dtype=mx.uint32),
            },
        ):
            ad_no_cold = OmxXortSwitchGLUAdapter(
                k_dim=k_dim, interm_dim=i_dim, num_experts=n_hot + e_cold, n_hot=n_hot,
                hot_format="affine_q4_g64", **bad_cold_kw,
            )
            assert not omx.can_single_launch_exact_omx(mx, weights=ad_no_cold.as_weights(), x_dtype=mx.bfloat16, m_tasks=16)
            seen_calls.clear()
            _ = ad_no_cold(mx.zeros((4, k_dim), dtype=mx.bfloat16), e4, exact=True)
            assert len(seen_calls) == 4

        # Uniform xort3_g128 (no cold tensors) IS eligible; m_tasks > 65535 and singleton=True, exact=False are NOT.
        ad_uni_x3 = OmxXortSwitchGLUAdapter(
            k_dim=k_dim, interm_dim=i_dim, num_experts=n_hot, n_hot=n_hot, hot_format="xort3_g128"
        )
        assert omx.can_single_launch_exact_omx(mx, weights=ad_uni_x3.as_weights(), x_dtype=mx.bfloat16, m_tasks=65535)
        assert not omx.can_single_launch_exact_omx(mx, weights=ad_uni_x3.as_weights(), x_dtype=mx.bfloat16, m_tasks=65536)
        assert not omx.can_single_launch_exact_omx(mx, weights=ad_uni_x3.as_weights(), x_dtype=mx.bfloat16, m_tasks=0)

        seen_calls.clear()
        monkeypatch.setattr(
            omx, "moe_xort_mixed_switch_glu", lambda *a, **kw: (seen_calls.append(kw) or mx.zeros((1, int(a[1].shape[1]), k_dim)))
        )
        _ = adapter(mx.zeros((2, k_dim), dtype=mx.bfloat16), mx.zeros((2, 32768), dtype=mx.uint32), exact=True)
        assert len(seen_calls) == 2

        seen_calls.clear()
        _ = adapter(mx.zeros((4, k_dim), dtype=mx.bfloat16), e4, exact=False, singleton=True)
        assert len(seen_calls) == 4 and all(c["group_decode_tasks"] is False for c in seen_calls)

        # bool / np.bool_ rejected for n_hot and fused_gu_max_m.
        monkeypatch.setattr(omx, "moe_xort_mixed_switch_glu", orig_switch)
        for bad_b in (True, np.bool_(True)):
            with pytest.raises(ValueError, match="n_hot"):
                omx.moe_xort_mixed_switch_glu(mx.zeros((1, k_dim)), mx.zeros((1, 1), dtype=mx.uint32), k_dim=k_dim, interm_dim=i_dim, n_hot=bad_b)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="fused_gu_max_m"):
                omx.moe_xort_mixed_switch_glu(mx.zeros((1, k_dim)), mx.zeros((1, 1), dtype=mx.uint32), k_dim=k_dim, interm_dim=i_dim, fused_gu_max_m=bad_b)  # type: ignore[arg-type]

        # 2. CPU fallback: exact=True stays per-row and matches B=1 loop bit-for-bit across B in {1, 2, 4, 8}.
        monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: False)
        monkeypatch.setattr(omx, "moe_xort_mixed_switch_glu", orig_switch)
        for b_sz in (1, 2, 4, 8):
            eids_np = np.array([[0, 0 if i % 2 == 0 else 1, 4, 5] for i in range(b_sz)], dtype=np.uint32)
            x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
            scores_np = rng.dirichlet(np.ones(top_k), size=b_sz).astype(np.float32)
            mx.eval(x_bf)
            y_ex = adapter(x_bf, mx.array(eids_np), scores=mx.array(scores_np), exact=True)
            rows_ref = [
                adapter(x_bf[t : t + 1], mx.array(eids_np[t : t + 1]), scores=mx.array(scores_np[t : t + 1]), exact=True)
                for t in range(b_sz)
            ]
            y_ref = mx.concatenate(rows_ref, axis=0)
            mx.eval(y_ex, y_ref)
            np.testing.assert_array_equal(np.asarray(y_ex.view(mx.uint16)), np.asarray(y_ref.view(mx.uint16)))
    finally:
        mx.set_default_device(prev)
