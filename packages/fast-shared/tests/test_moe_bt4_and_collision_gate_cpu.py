"""Pure-CPU unit, collision-gate, AST zero-sync, MSL codegen & offline spill-guard tests for `fs-zku3`."""
from __future__ import annotations

import ast
import inspect
import textwrap

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared import moe_qmv_metal as mqm
from fast_shared.moe_qmv_metal import (
    DEFAULT_MOE_QMV_BT4_MAX_AVG,
    DEFAULT_MOE_QMV_FUSED_MAX_M,
    DEFAULT_MOE_QMV_MAX_M,
    DEFAULT_MOE_QMV_UNSORTED_MAX_AVG,
    DEFAULT_MOE_QMV_UNSORTED_MAX_M,
    DEFAULT_MOE_QMV_ZIPF_SPLIT_MAX_AVG,
    DEFAULT_MOE_ZIPF_SPLIT_MIN_M,
    DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN,
    moe_qmv_mixed_switch_glu,
    moe_qmv_uniform_switch_glu,
    supports_moe_qmv_metal,
)


def test_supports_moe_qmv_metal_e_aware_collision_gate_128e_vs_256e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `E`-aware `M/E` collision gate protects 128E Gemma-4, low-E models, and 256E fallback safety."""
    monkeypatch.setattr(mqm, "_metal_active", lambda: True)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_BT4", raising=False)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", raising=False)

    assert DEFAULT_MOE_QMV_FUSED_MAX_M == 16
    assert DEFAULT_MOE_QMV_UNSORTED_MAX_M == 256
    assert DEFAULT_MOE_QMV_MAX_M == 512
    assert DEFAULT_MOE_QMV_UNSORTED_MAX_AVG == 1.0
    assert DEFAULT_MOE_QMV_BT4_MAX_AVG == 2.0
    assert DEFAULT_MOE_QMV_ZIPF_SPLIT_MAX_AVG == 4.0

    # M <= 16 stays on existing fused QMV regardless of E (even tiny E=8 or bt4 disabled).
    for e_cnt in (8, 16, 32, 128, 256):
        for allow_bt4 in (True, False):
            assert supports_moe_qmv_metal(
                bits=(4, 3), group_size=64, k_dim=2048, n_dim=1024, m_tasks=8,
                num_experts=e_cnt, allow_bt4=allow_bt4,
            )
            assert supports_moe_qmv_metal(
                bits=4, group_size=64, k_dim=2816, n_dim=1408, m_tasks=16,
                num_experts=e_cnt, allow_bt4=allow_bt4,
            )

    # Default (bt4 + Zipf-Split enabled): M/E <= 4.0 up to M=512.
    # 256E Qwen4: B=4..64 (M=32..512) allowed; M=513 rejected.
    for m_tasks in (32, 40, 128, 256, 384, 512):
        assert supports_moe_qmv_metal(
            bits=(4, 3), group_size=64, k_dim=2048, n_dim=1024, m_tasks=m_tasks, num_experts=256
        )
    assert not supports_moe_qmv_metal(
        bits=(4, 3), group_size=64, k_dim=2048, n_dim=1024, m_tasks=513, num_experts=256
    )

    # 128E Gemma-4: B=4..64 (M=32..512, M/E <= 4.0) allowed; M=520 rejected.
    for m_tasks in (32, 40, 128, 256, 384, 512):
        assert supports_moe_qmv_metal(
            bits=4, group_size=64, k_dim=2816, n_dim=1408, m_tasks=m_tasks, num_experts=128
        )
    assert not supports_moe_qmv_metal(
        bits=4, group_size=64, k_dim=2816, n_dim=1408, m_tasks=520, num_experts=128
    )

    # Low-E collision protection: saturated 16E / 32E / 64E batches route to native mx.gather_qmm.
    assert supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=256, num_experts=64)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=264, num_experts=64)
    assert supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=128, num_experts=32)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=136, num_experts=32)
    assert supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=64, num_experts=16)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=72, num_experts=16)

    # Pure bt4 (Zipf-Split disabled via env or kwarg): tightens M/E ceiling to 2.0.
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", "1")
    assert supports_moe_qmv_metal(bits=4, k_dim=2816, n_dim=1408, m_tasks=256, num_experts=128)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2816, n_dim=1408, m_tasks=264, num_experts=128)
    assert supports_moe_qmv_metal(bits=(4, 3), k_dim=2048, n_dim=1024, m_tasks=512, num_experts=256)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", raising=False)
    assert not supports_moe_qmv_metal(
        bits=4, k_dim=2816, n_dim=1408, m_tasks=264, num_experts=128, allow_zipf_split=False
    )

    # Unsorted fallback (FAST_SILICON_DISABLE_MOE_BT4=1): protects 128E at M>128 AND preserves 256E M<=256.
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_BT4", "1")
    assert supports_moe_qmv_metal(bits=4, k_dim=2816, n_dim=1408, m_tasks=128, num_experts=128)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2816, n_dim=1408, m_tasks=136, num_experts=128)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2816, n_dim=1408, m_tasks=256, num_experts=128)
    assert supports_moe_qmv_metal(bits=(4, 3), k_dim=2048, n_dim=1024, m_tasks=256, num_experts=256)
    assert not supports_moe_qmv_metal(bits=(4, 3), k_dim=2048, n_dim=1024, m_tasks=264, num_experts=256)
    # Legacy callers omitting num_experts also respect unsorted cap of 256 when bt4 disabled.
    assert supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=256)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=264)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_BT4", raising=False)

    # Explicit max_avg_per_expert override and invalid num_experts <= 0.
    assert supports_moe_qmv_metal(
        bits=4, k_dim=2048, n_dim=1024, m_tasks=256, num_experts=128, max_avg_per_expert=2.0
    )
    assert not supports_moe_qmv_metal(
        bits=4, k_dim=2048, n_dim=1024, m_tasks=256, num_experts=128, max_avg_per_expert=1.5
    )
    assert not supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=8, num_experts=0)
    assert not supports_moe_qmv_metal(bits=4, k_dim=2048, n_dim=1024, m_tasks=8, num_experts=-4)


def test_should_use_zipf_split_dispatch_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Part A (`bt4`) vs Part B (Zipf-Split `BK=64`) handoff across 256E Qwen4 and 128E Gemma-4."""
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_BT4", raising=False)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", raising=False)

    assert DEFAULT_MOE_ZIPF_SPLIT_MIN_M == 256
    assert DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN == 9

    # 256E Qwen4: M <= 256 uses 0 B-SRAM Part A bt4; M > 256 (B=48, B=64) uses Part B Zipf-Split.
    for m_tasks in (32, 40, 128, 256):
        assert not mqm._should_use_zipf_split(m_tasks=m_tasks, num_experts=256, k_dim=2048, interm_dim=512)
    for m_tasks in (384, 512):
        assert mqm._should_use_zipf_split(m_tasks=m_tasks, num_experts=256, k_dim=2048, interm_dim=512)

    # 128E Gemma-4: M < 256 uses Part A bt4; M >= 256 (M/E >= 2.0: B=32, 48, 64) uses Part B Zipf-Split.
    for m_tasks in (32, 40, 128, 192):
        assert not mqm._should_use_zipf_split(m_tasks=m_tasks, num_experts=128, k_dim=2816, interm_dim=704)
    for m_tasks in (256, 384, 512):
        assert mqm._should_use_zipf_split(m_tasks=m_tasks, num_experts=128, k_dim=2816, interm_dim=704)

    # Env disable flags cleanly opt out of Part B.
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", "1")
    assert not mqm._should_use_zipf_split(m_tasks=512, num_experts=256, k_dim=2048, interm_dim=512)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", raising=False)

    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_BT4", "1")
    assert not mqm._should_use_zipf_split(m_tasks=512, num_experts=256, k_dim=2048, interm_dim=512)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_BT4", raising=False)

    # Guard against unsupported interm_dim % 16 != 0 or M > 1024.
    assert not mqm._should_use_zipf_split(m_tasks=512, num_experts=256, k_dim=2048, interm_dim=520)
    assert not mqm._should_use_zipf_split(m_tasks=1032, num_experts=256, k_dim=2048, interm_dim=512)


def test_bt4_sort_pad_size_and_max_tiles_invariants() -> None:
    """Verify bitonic sort power-of-2 padding and exact upper-bound tile counts for bt4 & Zipf-Split."""
    assert mqm._bt4_sort_pad_size(1) == 64
    assert mqm._bt4_sort_pad_size(32) == 64
    assert mqm._bt4_sort_pad_size(64) == 64
    assert mqm._bt4_sort_pad_size(65) == 128
    assert mqm._bt4_sort_pad_size(128) == 128
    assert mqm._bt4_sort_pad_size(129) == 256
    assert mqm._bt4_sort_pad_size(256) == 256
    assert mqm._bt4_sort_pad_size(257) == 512
    assert mqm._bt4_sort_pad_size(512) == 512
    assert mqm._bt4_sort_pad_size(513) == 1024
    assert mqm._bt4_sort_pad_size(1024) == 1024

    assert mqm._bt4_max_tiles(0, 256) == 0

    def adaptive_tiles(tot: int, mma_min: int = DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN) -> int:
        if tot <= 0:
            return 0
        if tot >= mma_min:
            q, r = divmod(tot, 16)
            return (q + 1) if r >= mma_min else (q + (r + 3) // 4)
        return (tot + 3) // 4

    # Verify adaptive_tiles(tot) <= bt4_tiles(tot) for all tot in 0..512.
    for tot in range(0, 513):
        assert adaptive_tiles(tot) <= (tot + 3) // 4

    # Verify _bt4_max_tiles bounds all-unique, all-same, and random Zipf histograms.
    rng = np.random.default_rng(7)
    for e_cnt in (1, 8, 16, 128, 256):
        for m_tasks in (1, 16, 32, 40, 128, 256, 384, 512):
            cap = mqm._bt4_max_tiles(m_tasks, e_cnt, b_tile=4)
            # All-same (single expert gets all M tasks)
            assert (m_tasks + 3) // 4 <= cap
            assert adaptive_tiles(m_tasks) <= cap
            # Max distinct experts (k = min(M, E), each gets 1 except one gets M - k + 1)
            k = min(m_tasks, e_cnt)
            worst_bt4 = (k - 1) + ((m_tasks - k + 1) + 3) // 4
            assert worst_bt4 <= cap
            # Random Zipf draw
            probs = 1.0 / (np.arange(1, e_cnt + 1, dtype=np.float64) ** 1.15)
            probs /= probs.sum()
            counts = np.bincount(rng.choice(e_cnt, size=m_tasks, p=probs), minlength=e_cnt)
            nt_bt4 = int(sum((int(c) + 3) // 4 for c in counts if c > 0))
            nt_adapt = int(sum(adaptive_tiles(int(c)) for c in counts if c > 0))
            assert nt_adapt <= nt_bt4 <= cap


def test_zero_host_sync_ast_audit_all_bt4_and_zipf_paths() -> None:
    """Statically verify zero GPU->CPU sync calls inside uniform/mixed/bt4/Zipf-Split dispatch paths."""
    forbidden = {"item", "tolist", "asarray", "eval", "synchronize"}
    fns = [
        moe_qmv_uniform_switch_glu,
        moe_qmv_mixed_switch_glu,
        mqm._run_bt4_sort_tiles,
        mqm._moe_grouped_uniform_switch_glu,
        mqm._moe_grouped_mixed_switch_glu,
    ]
    for fn in fns:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        found = [
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in forbidden
        ]
        assert not found, f"Unexpected host sync calls inside {fn.__name__}: {found}"


def test_msl_codegen_invariants_and_zero_const_device_casts() -> None:
    """Verify generated MSL for all new Part A & Part B kernels obeys const_device and shape invariants."""
    for n_pad in (64, 128, 256, 512, 1024):
        for mm in (9, mqm.DEFAULT_MOE_BT4_ONLY_MMA_MIN):
            src, ins, outs = mqm._bt4_sort_tile_source(n_pad, mma_min=mm)
            assert ins == ["expert_ids", "params"]
            assert outs == ["order", "tile_meta", "tile_count"]
            assert "(const device" not in src
            assert f"constexpr uint N_PAD = {n_pad}u;" in src
            assert f"constexpr uint MMA_MIN = {mm}u;" in src
    assert mqm.DEFAULT_MOE_BT4_ONLY_MMA_MIN > 1024

    for k_dim, i_dim, act in [(2048, 512, "silu"), (2816, 704, "geglu")]:
        for bits in (4, 3, (4, 3)):
            gu_src, gu_ins, gu_tile = mqm._bt4_gate_up_act_source(k_dim, i_dim, bits, act=act, lhs_div=8)
            dn_src, dn_ins, dn_tile = mqm._bt4_down_scatter_source(i_dim, k_dim, bits)
            pgu_src, pgu_ins, pgu_tile = mqm._zipf_split_bk64_source(
                k_dim, 0, bits, is_gu_fused=True, interm_dim=i_dim, act=act, lhs_div=8
            )
            pdn_src, pdn_ins, pdn_tile = mqm._zipf_split_bk64_source(
                i_dim, k_dim, bits, is_gu_fused=False, lhs_div=1, scatter_out=True
            )
            assert gu_tile == 8 and dn_tile == 32
            assert pgu_tile == 16 and pdn_tile == 32
            for src in (gu_src, dn_src, pgu_src, pdn_src):
                assert "(const device" not in src
                assert "tile_meta" in src and "order" in src and "tile_count" in src
            assert "simdgroup_matrix" not in gu_src and "simdgroup_matrix" not in dn_src
            assert "threadgroup " not in dn_src  # 0 B TG-SRAM down!
            assert "simdgroup_matrix<float, 8, 8>" in pgu_src
            assert "simdgroup_matrix<float, 8, 8>" in pdn_src
            if isinstance(bits, tuple):
                for ins in (gu_ins, dn_ins, pgu_ins, pdn_ins):
                    assert "n_hot_buf" in ins
            else:
                for ins in (gu_ins, dn_ins, pgu_ins, pdn_ins):
                    assert "n_hot_buf" not in ins


def _fp32_switch_glu_ref(
    x: mx.array,
    gu4,
    gu3,
    dn4,
    dn3,
    experts: mx.array,
    *,
    n_hot: int,
    k_dim: int,
    interm_dim: int,
    act: str,
) -> mx.array:
    x_np = np.asarray(x.astype(mx.float32))
    e_np = np.asarray(experts)
    gu4_f = np.asarray(mx.dequantize(*gu4, group_size=64, bits=4, mode="affine").astype(mx.float32)) if gu4 else None
    gu3_f = np.asarray(mx.dequantize(*gu3, group_size=64, bits=3, mode="affine").astype(mx.float32)) if gu3 else None
    dn4_f = np.asarray(mx.dequantize(*dn4, group_size=64, bits=4, mode="affine").astype(mx.float32)) if dn4 else None
    dn3_f = np.asarray(mx.dequantize(*dn3, group_size=64, bits=3, mode="affine").astype(mx.float32)) if dn3 else None

    batch, top_k = e_np.shape
    out = np.zeros((batch, top_k, k_dim), dtype=np.float32)
    for b in range(batch):
        xb = x_np[b]
        for k in range(top_k):
            eid = int(e_np[b, k])
            if eid < n_hot:
                w_gu, w_dn = gu4_f[eid], dn4_f[eid]
            else:
                w_gu, w_dn = gu3_f[eid - n_hot], dn3_f[eid - n_hot]
            gu = w_gu @ xb
            g, u = gu[:interm_dim], gu[interm_dim:]
            g_mx, u_mx = mx.array(g, dtype=mx.float32), mx.array(u, dtype=mx.float32)
            mid_mx = nn.silu(g_mx) * u_mx if act == "silu" else nn.gelu_approx(g_mx) * u_mx
            out[b, k] = w_dn @ np.asarray(mid_mx)
    return mx.array(out, dtype=mx.bfloat16)


@pytest.mark.parametrize("act", ["silu", "geglu"])
@pytest.mark.parametrize("n_hot", [0, 3, 6])
def test_pure_cpu_fallback_parity_and_empty_batch(act: str, n_hot: int) -> None:
    """Verify `moe_qmv_mixed_switch_glu` CPU fallback matches FP32 dequant oracle across uniform/mixed/empty."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(100 + n_hot + (0 if act == "silu" else 17))
        e_cnt, k_dim, i_dim, batch, top_k = 6, 64, 64, 4, 2
        w_gu = mx.array((rng.standard_normal((e_cnt, 2 * i_dim, k_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        w_dn = mx.array((rng.standard_normal((e_cnt, k_dim, i_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        gu4 = mx.quantize(w_gu[:n_hot], group_size=64, bits=4, mode="affine") if n_hot > 0 else None
        gu3 = mx.quantize(w_gu[n_hot:], group_size=64, bits=3, mode="affine") if n_hot < e_cnt else None
        dn4 = mx.quantize(w_dn[:n_hot], group_size=64, bits=4, mode="affine") if n_hot > 0 else None
        dn3 = mx.quantize(w_dn[n_hot:], group_size=64, bits=3, mode="affine") if n_hot < e_cnt else None

        x = mx.array((rng.standard_normal((batch, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        experts = mx.array(
            np.stack([rng.choice(e_cnt, size=top_k, replace=False) for _ in range(batch)], axis=0),
            dtype=mx.uint32,
        )
        got = moe_qmv_mixed_switch_glu(
            x,
            *(gu4 if gu4 else (None, None, None)),
            *(gu3 if gu3 else (None, None, None)),
            *(dn4 if dn4 else (None, None, None)),
            *(dn3 if dn3 else (None, None, None)),
            experts,
            n_hot=n_hot,
            k_dim=k_dim,
            interm_dim=i_dim,
            act=act,
        )
        ref = _fp32_switch_glu_ref(
            x, gu4, gu3, dn4, dn3, experts, n_hot=n_hot, k_dim=k_dim, interm_dim=i_dim, act=act
        )
        mx.eval(got, ref)
        max_d = float(np.max(np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref.astype(mx.float32)))))
        assert got.shape == (batch, top_k, k_dim)
        assert got.dtype == mx.bfloat16
        assert max_d <= 1e-3, f"CPU fallback max_d={max_d:.6f} > 1e-3"

        # Empty batch (M=0)
        empty = moe_qmv_mixed_switch_glu(
            mx.zeros((0, k_dim), dtype=mx.bfloat16),
            *(gu4 if gu4 else (None, None, None)),
            *(gu3 if gu3 else (None, None, None)),
            *(dn4 if dn4 else (None, None, None)),
            *(dn3 if dn3 else (None, None, None)),
            mx.zeros((0, top_k), dtype=mx.uint32),
            n_hot=n_hot,
            k_dim=k_dim,
            interm_dim=i_dim,
            act=act,
        )
        mx.eval(empty)
        assert empty.shape == (0, top_k, k_dim)
        assert empty.dtype == mx.bfloat16
    finally:
        mx.set_default_device(prev_dev)


def test_metal_compiler_zero_spill_audit_all_zku3_kernels() -> None:
    """Pure-CPU offline Metal compiler audit verifying 0 B spill, 0 const_device, <=32 KiB SRAM on all new kernels."""
    from fast_shared import spill_guard as sg

    info = sg.detect_host_metal_info()
    if not info.available:
        pytest.skip("Host offline Metal compiler unavailable (non-macOS CI)")

    ov_st = {
        "expert_ids": "const device uint*",
        "params": "const device uint*",
        "order": "device uint*",
        "tile_meta": "device uint*",
        "tile_count": "device uint*",
    }
    ov_q = {
        "x": "const device bfloat16_t*",
        "w_q4": "const device uint*",
        "s_q4": "const device bfloat16_t*",
        "b_q4": "const device bfloat16_t*",
        "w_q3": "const device uint*",
        "s_q3": "const device bfloat16_t*",
        "b_q3": "const device bfloat16_t*",
        "order": "const device uint*",
        "tile_meta": "const device uint*",
        "tile_count": "const device uint*",
        "n_hot_buf": "const device uint*",
        "out": "device bfloat16_t*",
    }
    specs: list[sg.KernelAuditSpec] = []
    for n_pad in (64, 256, 512, 1024):
        src, ins, outs = mqm._bt4_sort_tile_source(n_pad, mma_min=DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN)
        specs.append(
            sg.KernelAuditSpec(
                key=f"sort_tile_p{n_pad}",
                package="fast-shared",
                module="fast_shared.moe_qmv_metal",
                label=f"sort_tile_p{n_pad}",
                header=mqm._MOE_QMV_HEADER,
                source=src,
                input_names=tuple(ins),
                output_names=tuple(outs),
                t_metal="uint",
                buf_overrides=ov_st,
            )
        )
    for tag, k_dim, i_dim, act in [("qwen4", 2048, 512, "silu"), ("gemma4", 2816, 704, "geglu")]:
        for btag, bits in [("q4", 4), ("q3", 3), ("mix", (4, 3))]:
            gu_s, gu_i, _ = mqm._bt4_gate_up_act_source(k_dim, i_dim, bits, act=act, lhs_div=8)
            dn_s, dn_i, _ = mqm._bt4_down_scatter_source(i_dim, k_dim, bits)
            pgu_s, pgu_i, _ = mqm._zipf_split_bk64_source(
                k_dim, 0, bits, is_gu_fused=True, interm_dim=i_dim, act=act, lhs_div=8
            )
            pdn_s, pdn_i, _ = mqm._zipf_split_bk64_source(
                i_dim, k_dim, bits, is_gu_fused=False, lhs_div=1, scatter_out=True
            )
            for key, src, ins in [
                (f"bt4_gu_{tag}_{btag}", gu_s, gu_i),
                (f"bt4_dn_{tag}_{btag}", dn_s, dn_i),
                (f"zsplit_gu_{tag}_{btag}", pgu_s, pgu_i),
                (f"zsplit_dn_{tag}_{btag}", pdn_s, pdn_i),
            ]:
                specs.append(
                    sg.KernelAuditSpec(
                        key=key,
                        package="fast-shared",
                        module="fast_shared.moe_qmv_metal",
                        label=key,
                        header=mqm._MOE_QMV_HEADER,
                        source=src,
                        input_names=tuple(ins),
                        output_names=("out",),
                        t_metal="bfloat16_t",
                        buf_overrides=ov_q,
                    )
                )

    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=info)
    failures = [
        f"{r.key}: status={r.status} spill={r.spill_bytes} tg={r.tg_sram_bytes} cd={r.const_device_violation} err={r.compile_error}"
        for r in results
        if r.status != "ok"
        or (r.spill_bytes or 0) > 0
        or r.const_device_violation
        or (r.tg_sram_bytes or 0) > 32768
        or (r.max_threads or 0) < 128
    ]
    assert not failures, "Spill-guard violations:\n" + "\n".join(failures)
