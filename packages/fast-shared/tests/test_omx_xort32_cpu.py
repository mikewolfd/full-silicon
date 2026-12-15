"""Pure-CPU tests for `fs-6h8e` (`oMX-XORT32` v2, `resolve_prefill_dequant_min_m`, single-sync hoist, `OmxXortSwitchGLUAdapter`)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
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
    assert omx.DEFAULT_PREFILL_DEQUANT_MIN_M == 16
    assert omx.resolve_prefill_dequant_min_m(1, e_cold=208, top_k=8, n_hot=48) == 1
    assert omx.resolve_prefill_dequant_min_m(0, e_cold=208, top_k=8, n_hot=48) == 1
    assert omx.resolve_prefill_dequant_min_m(32, e_cold=32, top_k=4, n_hot=0) == 32
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=0, top_k=8, n_hot=256) == 16
    # Qwen4: 256E, k=8, n_hot=48 -> e_cold=208, p_cold=208/256, ceil(8*208 / (8 * 208/256)) = 256
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=208, top_k=8, n_hot=48) == 256
    # GPT-OSS: 32E, k=4, n_hot=0 -> ceil(8*32 / 4) = 64
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=32, top_k=4, n_hot=0) == 64
    # Uniform xort3_g128 (e_cold=0) scales by n_hot instead of dropping to 16 at B=16
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=0, top_k=4, n_hot=32, hot_format="xort3_g128") == 64
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=0, top_k=8, n_hot=256, hot_format="xort3_g128") == 256
    assert omx.resolve_prefill_dequant_min_m(None, e_cold=0, top_k=8, n_hot=256, hot_format="affine_q4_g64") == 16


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
