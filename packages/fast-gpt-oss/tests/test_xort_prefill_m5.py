"""Check fused XORT prefill against the existing packed expert path."""

import os

import numpy as np
import pytest


@pytest.mark.parametrize("tokens", [25, 208])
def test_uniform_xort_prefill_matches_reference(tokens):
    if os.environ.get("FAST_SILICON_CPU_ONLY") == "1":
        pytest.skip("M5 hardware required")
    mx = pytest.importorskip("mlx.core")
    from fast_gpt_oss.kernels import KernelSpec, build_kernels
    from fast_gpt_oss.model import FastGptOssModel, _detect_m5_nax_moe
    from fast_shared.moe_xort_mixed_metal import OmxXortMoEWeights

    if not _detect_m5_nax_moe(mx) or mx.default_device() != mx.gpu:
        pytest.skip("M5 hardware required")

    # Each matrix row ends halfway through a 128-weight encoding group.
    width, experts = 192, 32
    rng = np.random.default_rng(41)

    def weights(rows):
        codes = rng.integers(0, 2**32, (experts, rows, 16), dtype=np.uint32)
        tail = rng.integers(0, 1024, (experts, rows, 2), dtype=np.uint32)
        scale = rng.uniform(0.009, 0.031, tail.shape).astype(np.float16)
        metadata = (scale.view(np.uint16).astype(np.uint32) << 16) | tail
        return mx.array(codes), mx.array(metadata)

    gu, gu_meta = weights(2 * width)
    dn, dn_meta = weights(width)
    moe = OmxXortMoEWeights(
        width,
        width,
        experts,
        L=12,
        gu_xort_packed=gu,
        gu_xort_meta=gu_meta,
        dn_xort_packed=dn,
        dn_xort_meta=dn_meta,
        gu_bias=mx.array(rng.normal(size=(experts, width * 2))).astype(mx.bfloat16),
        dn_bias=mx.array(rng.normal(size=(experts, width))).astype(mx.bfloat16),
    )
    model = FastGptOssModel.__new__(FastGptOssModel)
    model.H = model.d_ff = width
    model.num_local_experts = experts
    model._kernels = build_kernels(
        KernelSpec(hidden_size=width, intermediate_size=width, uniform_xort_l12=True),
        include_apple10_nax=True,
    )
    x = mx.array(rng.normal(size=(tokens, width))).astype(mx.float16)
    h = mx.array(rng.normal(size=(tokens, width))).astype(mx.bfloat16)
    # Combines partially used tiles with experts that span several full tiles.
    routes = np.array(
        [rng.choice(experts, 4, replace=False) for _ in range(tokens)], dtype=np.uint32
    )
    routes[: tokens // 2] = [1, 4, 14, 27]
    ids = mx.array(routes)
    scores = mx.softmax(
        mx.array(rng.normal(size=(tokens, 4))).astype(mx.float32), axis=-1
    )
    ref = moe(x, ids, scores, residual=h).astype(mx.float32)
    got = model._moe_nax_tile(
        x,
        h,
        ids,
        scores,
        {"omx_moe": moe, "gu_bias": moe.gu_bias, "dn_bias": moe.dn_bias},
    ).astype(mx.float32)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=0.012, atol=0.008)
