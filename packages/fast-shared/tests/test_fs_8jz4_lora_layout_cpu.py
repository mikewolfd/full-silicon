"""Pure-CPU tests for fs-8jz4 row-major LoRA `A` & contiguous `(r, out)` `B` layouts."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from fast_shared.kv_quant import SpecBucketedLinearGroup  # noqa: E402


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _bf16_byte_strides(arr: mx.array) -> tuple[int, ...]:
    mx.eval(arr)
    u16 = arr.view(mx.uint16)
    mx.eval(u16)
    return tuple(memoryview(u16).strides)


def _bf16_max_ulp(a: mx.array, b: mx.array) -> int:
    au = np.asarray(a.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
    bu = np.asarray(b.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
    ai = np.where((au & 0x8000) != 0, 0x8000 - (au.astype(np.int32) & 0x7FFF), 0x8000 + au.astype(np.int32))
    bi = np.where((bu & 0x8000) != 0, 0x8000 - (bu.astype(np.int32) & 0x7FFF), 0x8000 + bu.astype(np.int32))
    return int(np.max(np.abs(ai - bi)))


def _make_qlinear(in_dims: int, out_dims: int, bits: int = 4) -> nn.QuantizedLinear:
    w = (mx.random.normal((out_dims, in_dims)) * 0.04).astype(mx.bfloat16)
    lin = nn.Linear(in_dims, out_dims, bias=False)
    lin.weight = w
    return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits)


def test_spec_bucketed_lora_row_major_layout_strides_and_parity() -> None:
    """`SpecBucketedLinearGroup` stores stacked `A` row-major `(R, in)` and `B` contiguous `(r, out)`."""
    mx.random.seed(8041)
    in_dims = 128
    out_g, out_u = 256, 192
    l_g = _make_qlinear(in_dims, out_g, bits=4)
    l_u = _make_qlinear(in_dims, out_u, bits=8)
    grp = SpecBucketedLinearGroup([("gate", l_g), ("up", l_u)], enable_fusion=True)

    # Pass a deliberately non-contiguous transposed `la_u` to verify `set_lora_slices` materializes row-major `(R, in)`.
    la_g = (mx.random.normal((8, in_dims)) * 0.05).astype(mx.bfloat16)
    lb_g = (mx.random.normal((out_g, 8)) * 0.05).astype(mx.bfloat16)
    la_u_col = mx.contiguous((mx.random.normal((in_dims, 4)) * 0.05).astype(mx.bfloat16))
    la_u = la_u_col.T  # shape (4, in_dims), non-contiguous!
    lb_u = (mx.random.normal((out_u, 4)) * 0.05).astype(mx.bfloat16)

    grp.set_lora_slices([("gate", la_g, lb_g, 2.0), ("up", la_u, lb_u, 1.5)])

    assert grp._lora_stacked_A is not None
    assert grp._lora_stacked_A_T is not None
    assert grp._lora_stacked_A.shape == (12, in_dims)
    assert grp._lora_stacked_A_T.shape == (in_dims, 12)
    # Canonical row-major `(R_total, in)` -> stride 2 bytes along `in`, `2 * in_dims` along `R_total`.
    assert _bf16_byte_strides(grp._lora_stacked_A) == (2 * in_dims, 2)
    # Zero-copy transposed view `(in, R_total)` -> stride 2 bytes along `in` (dim 0).
    assert _bf16_byte_strides(grp._lora_stacked_A_T) == (2, 2 * in_dims)
    # Each `B` stays contiguous `(r, out)` -> stride 2 bytes along `out` (dim 1).
    assert len(grp._lora_meta) == 2
    assert grp._lora_meta[0][3].shape == (8, out_g)
    assert _bf16_byte_strides(grp._lora_meta[0][3]) == (2 * out_g, 2)
    assert grp._lora_meta[1][3].shape == (4, out_u)
    assert _bf16_byte_strides(grp._lora_meta[1][3]) == (2 * out_u, 2)

    # Parity across B in {1, 2, 4, 8, 16}
    for b_sz in (1, 2, 4, 8, 16):
        x = (mx.random.normal((b_sz, 1, in_dims)) * 0.3).astype(mx.bfloat16)
        out = grp(x)
        ref_g = l_g(x) + (mx.matmul(mx.matmul(x, la_g.T), lb_g.T) * 2.0).astype(mx.bfloat16)
        ref_u = l_u(x) + (mx.matmul(mx.matmul(x, la_u.T), lb_u.T) * 1.5).astype(mx.bfloat16)
        mx.eval(out["gate"], out["up"], ref_g, ref_u)
        assert _bf16_max_ulp(out["gate"], ref_g) <= 1
        assert _bf16_max_ulp(out["up"], ref_u) <= 1


def test_spec_bucketed_lora_zero_rank_clear_hotswap_and_validation() -> None:
    """Verify zero-rank, partial zero-rank, clear, hot-swap isolation, and rank/ndim validation."""
    mx.random.seed(8042)
    in_dims, out_dims = 64, 128
    l_g = _make_qlinear(in_dims, out_dims, bits=4)
    l_u = _make_qlinear(in_dims, out_dims, bits=4)
    grp = SpecBucketedLinearGroup([("gate", l_g), ("up", l_u)], enable_fusion=True)

    x = (mx.random.normal((2, 3, in_dims)) * 0.25).astype(mx.bfloat16)
    base_out = grp(x)
    mx.eval(base_out["gate"], base_out["up"])

    # 1. All-zero-rank LoRA -> treated as no-op (no empty stacked matmul)
    z_a = mx.zeros((0, in_dims), dtype=mx.bfloat16)
    z_b = mx.zeros((out_dims, 0), dtype=mx.bfloat16)
    grp.set_lora_slices([("gate", z_a, z_b, 2.0), ("up", z_a, z_b, 2.0)])
    assert grp._lora_stacked_A is None
    assert grp._lora_stacked_A_T is None
    assert grp._lora_meta == []
    out_z = grp(x)
    mx.eval(out_z["gate"], out_z["up"])
    assert float(mx.max(mx.abs(out_z["gate"].astype(mx.float32) - base_out["gate"].astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(out_z["up"].astype(mx.float32) - base_out["up"].astype(mx.float32))).item()) == 0.0

    # 2. Partial zero-rank: only `up` has rank 8
    la1 = (mx.random.normal((8, in_dims)) * 0.05).astype(mx.bfloat16)
    lb1 = (mx.random.normal((out_dims, 8)) * 0.05).astype(mx.bfloat16)
    grp.set_lora_slices([("gate", z_a, z_b, 2.0), ("up", la1, lb1, 1.25)])
    assert grp._lora_stacked_A is not None and grp._lora_stacked_A.shape == (8, in_dims)
    out_p = grp(x)
    ref_u1 = base_out["up"] + (mx.matmul(mx.matmul(x, la1.T), lb1.T) * 1.25).astype(mx.bfloat16)
    mx.eval(out_p["gate"], out_p["up"], ref_u1)
    assert float(mx.max(mx.abs(out_p["gate"].astype(mx.float32) - base_out["gate"].astype(mx.float32))).item()) == 0.0
    assert _bf16_max_ulp(out_p["up"], ref_u1) <= 1

    # 3. Hot-swap to Adapter 2 on `gate` only -> old `up` adapter MUST be evicted
    la2 = (mx.random.normal((4, in_dims)) * 0.06).astype(mx.bfloat16)
    lb2 = (mx.random.normal((out_dims, 4)) * 0.06).astype(mx.bfloat16)
    grp.set_lora_slices([("gate", la2, lb2, 3.0)])
    assert grp._lora_stacked_A is not None and grp._lora_stacked_A.shape == (4, in_dims)
    out_2 = grp(x)
    ref_g2 = base_out["gate"] + (mx.matmul(mx.matmul(x, la2.T), lb2.T) * 3.0).astype(mx.bfloat16)
    mx.eval(out_2["gate"], out_2["up"], ref_g2)
    assert _bf16_max_ulp(out_2["gate"], ref_g2) <= 1
    assert float(mx.max(mx.abs(out_2["up"].astype(mx.float32) - base_out["up"].astype(mx.float32))).item()) == 0.0

    # 4. clear_lora restores exact 0.0 base output
    grp.clear_lora()
    assert grp._lora_stacked_A is None and grp._lora_stacked_A_T is None
    out_clr = grp(x)
    mx.eval(out_clr["gate"], out_clr["up"])
    assert float(mx.max(mx.abs(out_clr["gate"].astype(mx.float32) - base_out["gate"].astype(mx.float32))).item()) == 0.0

    # 5. Unknown target and malformed rank/ndim inputs fail closed (including zero-rank mismatch before r==0 skip)
    with pytest.raises(KeyError):
        grp.set_lora_slices([("unknown", la1, lb1, 1.0)])
    with pytest.raises(ValueError, match="matching rank"):
        grp.set_lora_slices([("gate", z_a, lb1, 1.0)])  # (0, in) vs (out, 8)
    with pytest.raises(ValueError, match="matching rank"):
        grp.set_lora_slices([("gate", la1, lb2, 1.0)])  # (8, in) vs (out, 4)
    with pytest.raises(ValueError, match="2D LoRA tensors"):
        grp.set_lora_slices([("gate", la1.reshape(1, 8, in_dims), lb1, 1.0)])
