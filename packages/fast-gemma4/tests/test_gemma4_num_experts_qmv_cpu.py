"""Pure-CPU spy tests for `fs-8ik9` (`Gemma4SwitchGLU` forwarding `num_experts` to `supports_moe_qmv_metal`)."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest

from fast_gemma4 import model as gemma4_model
from fast_shared import moe_qmv_metal


def _make_q4_g64_proj(num_experts: int, out_dim: int, in_dim: int) -> gemma4_model._SwitchProj:
    z_u32 = mx.zeros((1, 1, 1), dtype=mx.uint32)
    z_bf16 = mx.zeros((1, 1, 1), dtype=mx.bfloat16)
    return gemma4_model._SwitchProj(
        weight=mx.broadcast_to(z_u32, (num_experts, out_dim, in_dim // 8)),
        scales=mx.broadcast_to(z_bf16, (num_experts, out_dim, in_dim // 64)),
        biases=mx.broadcast_to(z_bf16, (num_experts, out_dim, in_dim // 64)),
        group_size=64,
        bits=4,
        mode="affine",
    )


def test_gemma4_switch_glu_forwards_num_experts_128_to_both_sites_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both `supports_moe_qmv_metal` sites in `Gemma4SwitchGLU.__call__` pass `num_experts=128`."""
    num_experts = 128
    in_dim = 64
    interm_dim = 64
    glu = gemma4_model.Gemma4SwitchGLU(
        _make_q4_g64_proj(num_experts, 2 * interm_dim, in_dim),
        _make_q4_g64_proj(num_experts, in_dim, interm_dim),
    )
    assert glu._num_experts == num_experts

    seen_supports: list[dict[str, Any]] = []
    qmv_calls: list[int] = []

    def _spy_supports(**kwargs: Any) -> bool:
        seen_supports.append(dict(kwargs))
        return True

    def _fake_qmv(x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        experts = args[6]
        qmv_calls.append(int(experts.size))
        return mx.zeros((*experts.shape, int(x.shape[-1])), dtype=x.dtype)

    monkeypatch.setattr(gemma4_model, "supports_moe_qmv_metal", _spy_supports)
    monkeypatch.setattr(gemma4_model, "moe_qmv_uniform_switch_glu", _fake_qmv)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_MOE_QMV_B1", raising=False)

    # M = 33 * 8 = 264 tasks (exceeds 128E * 2.0 pure-bt4 and 256 legacy unsorted limits)
    b_sz, k_top = 33, 8
    x = mx.zeros((b_sz, in_dim), dtype=mx.bfloat16)
    indices = mx.zeros((b_sz, k_top), dtype=mx.uint32)
    weights = mx.full((b_sz, k_top), 1.0 / float(k_top), dtype=mx.bfloat16)
    out = glu(x, indices, weights)
    assert tuple(out.shape) == (b_sz, in_dim)
    assert qmv_calls == [264]
    assert len(seen_supports) == 2
    assert seen_supports[0]["num_experts"] == 128
    assert seen_supports[1]["num_experts"] == 128
    assert seen_supports[0]["k_dim"] == in_dim and seen_supports[0]["n_dim"] == 2 * interm_dim
    assert seen_supports[1]["k_dim"] == interm_dim and seen_supports[1]["n_dim"] == in_dim
    assert seen_supports[0]["m_tasks"] == 264 and seen_supports[1]["m_tasks"] == 264


@pytest.mark.parametrize(
    ("disable_zipf", "disable_bt4", "m_tasks", "expected"),
    [
        # 128E, M=264 -> M/E = 2.0625: allowed under Zipf-Split (<= 4.0), blocked under pure bt4 (<= 2.0) and unsorted (<= 1.0)
        ("0", "0", 264, True),
        ("1", "0", 264, False),
        ("1", "0", 256, True),
        ("0", "1", 264, False),
        ("0", "1", 128, True),
        ("0", "1", 136, False),
    ],
)
def test_gemma4_128e_m264_collision_gate_with_real_supports_cpu(
    monkeypatch: pytest.MonkeyPatch,
    disable_zipf: str,
    disable_bt4: str,
    m_tasks: int,
    expected: bool,
) -> None:
    """Verify `128E` at `M=264` passes/fails per the real `E`-aware collision gate (vs `None` which would bypass `M/E`)."""
    monkeypatch.setattr(moe_qmv_metal, "_metal_active", lambda: True)
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", disable_zipf)
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_BT4", disable_bt4)
    got = moe_qmv_metal.supports_moe_qmv_metal(
        bits=4,
        group_size=64,
        k_dim=2048,
        n_dim=1024,
        m_tasks=m_tasks,
        dtype=mx.bfloat16,
        num_experts=128,
    )
    assert got is expected
