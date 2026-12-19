"""Live Metal GPU parity, spill_guard audit, and Part A site end-to-end tests for `rope_q064` (`fs-dzjf`)."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fast_shared.rope_q064 import (
    ROPE_Q064_MSL_HEADER,
    _cos_sin_metal_kernel,
    build_ntk_rope_q064_table,
    build_rope_q064_table,
    build_standard_rope_q064_table,
    build_yarn_freqs_f64,
    build_yarn_rope_q064_table,
    rope_q064_cos_sin,
    rope_q064_cos_sin_cpu,
)

_PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164")
_TWO_PI_DEC = Decimal(2) * _PI_DEC


def _gpu_available() -> bool:
    if (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    ):
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def _ulp_diff_f32(a_f32: np.ndarray, ref_f64: np.ndarray) -> np.ndarray:
    a = np.asarray(a_f32, dtype=np.float32)
    r = np.asarray(ref_f64, dtype=np.float64).astype(np.float32)
    ia = a.view(np.int32).astype(np.int64)
    ir = r.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -2147483648 - ia, ia)
    ir = np.where(ir < 0, -2147483648 - ir, ir)
    return np.abs(ia - ir)


def _exact_decimal_oracle_cos_sin(
    positions: np.ndarray,
    inv_freq_f64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pos_flat = np.asarray(positions).reshape(-1)
    n_pos = len(pos_flat)
    half = len(inv_freq_f64)
    c_ex = np.empty((n_pos, half), dtype=np.float64)
    s_ex = np.empty((n_pos, half), dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec = 68
        inv_dec = [Decimal.from_float(float(f)) for f in inv_freq_f64]
        one = Decimal(1)
        quarter = Decimal("0.25")
        eighth = Decimal("0.125")
        half_d = Decimal("0.5")
        for pi, p in enumerate(pos_flat):
            p_dec = Decimal(int(p))
            for fi, fd in enumerate(inv_dec):
                if fd == 0:
                    c_ex[pi, fi] = 1.0
                    s_ex[pi, fi] = 0.0
                    continue
                turns = (p_dec * fd / _TWO_PI_DEC) % one
                if turns < 0:
                    turns += one
                q = int((turns + eighth) * Decimal(4)) & 3
                rem_turns = turns - Decimal(q) * quarter
                if rem_turns >= half_d:
                    rem_turns -= one
                elif rem_turns < -half_d:
                    rem_turns += one
                ang = float(rem_turns * _TWO_PI_DEC)
                c0 = math.cos(ang)
                s0 = math.sin(ang)
                if q == 0:
                    c_ex[pi, fi], s_ex[pi, fi] = c0, s0
                elif q == 1:
                    c_ex[pi, fi], s_ex[pi, fi] = -s0, c0
                elif q == 2:
                    c_ex[pi, fi], s_ex[pi, fi] = -c0, -s0
                else:
                    c_ex[pi, fi], s_ex[pi, fi] = s0, -c0
    return c_ex.reshape(tuple(positions.shape) + (half,)), s_ex.reshape(tuple(positions.shape) + (half,))


def _exact_oracle_from_prod_u64(prod_u64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    two_pi = 2.0 * math.pi
    scale = two_pi / float(1 << 64)
    with np.errstate(over="ignore"):
        biased = prod_u64 + np.uint64(1 << 61)
        quad = (biased >> np.uint64(62)) & np.uint64(3)
        rem = (biased & np.uint64((1 << 62) - 1)).astype(np.int64) - np.int64(1 << 61)
    ang = rem.astype(np.float64) * scale
    c0 = np.cos(ang)
    s0 = np.sin(ang)
    c_ex = np.where(quad == 0, c0, np.where(quad == 1, -s0, np.where(quad == 2, -c0, s0)))
    s_ex = np.where(quad == 0, s0, np.where(quad == 1, c0, np.where(quad == 2, -s0, -c0)))
    return c_ex, s_ex


def test_rope_q064_and_migrated_kernels_spill_guard_zero_spill() -> None:
    """Offline Mach-O Field-14 spill & const_device audit across rope_q064 + all Part A Metal kernels."""
    from fast_shared import spill_guard as sg

    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework CPU compiler unavailable on this host")

    specs: list[sg.KernelAuditSpec] = []

    # 1. Shared rope_q064.py kernels (bcast/perfreq x i32/u64 x float/bfloat16_t/half)
    for per_freq in (False, True):
        for use_u64 in (False, True):
            recs = sg._capture_kernels(lambda pf=per_freq, u64=use_u64: _cos_sin_metal_kernel.__wrapped__(pf, u64))
            assert len(recs) == 1
            rec = recs[0]
            pos_t = "const device ulong*" if use_u64 else "const device int*"
            for out_t in ("float", "bfloat16_t", "half"):
                specs.append(
                    sg.KernelAuditSpec(
                        key=f"rope_q064::{rec['name']}_{out_t}",
                        package="fast-shared",
                        module="fast_shared.rope_q064",
                        label=f"{rec['name']}_{out_t}",
                        header=rec["header"],
                        source=rec["source"],
                        input_names=tuple(rec["input_names"]),
                        output_names=tuple(rec["output_names"]),
                        t_metal=out_t,
                        template_defs={"ACT": out_t},
                        buf_overrides={
                            "pos_flat": pos_t,
                            "w_u32": "const device uint*",
                            "c_out": f"device {out_t}*",
                            "s_out": f"device {out_t}*",
                        },
                        check_const_device=True,
                        hot_path="Shared zero-SFU Q0.64 RoPE",
                    )
                )

    # 2. Migrated fast-qwen4/qsa.py (`qwen4_mrope`), fast-qwen4/_decode_kernels.py (`qsa_prep`),
    #    and fast-gpt-oss/kernels.py (`yarn_rope_split_b`) via canonical spill_guard collectors!
    repo_root = Path(__file__).resolve().parents[3]
    ctx_qsa = sg._CollectorCtx(package="fast-qwen4", module="fast_qwen4.qsa", repo_root=repo_root)
    sg._collect_fast_qwen4_qsa(ctx_qsa)
    specs.extend(ctx_qsa.specs)

    ctx_q4d = sg._CollectorCtx(package="fast-qwen4", module="fast_qwen4._decode_kernels", repo_root=repo_root)
    sg._collect_fast_qwen4_decode_kernels(ctx_q4d)
    qsa_prep_specs = [s for s in ctx_q4d.specs if s.label == "q4_b1_qsa_prep"]
    assert len(qsa_prep_specs) == 1
    specs.extend(qsa_prep_specs)

    ctx_goss = sg._CollectorCtx(package="fast-gpt-oss", module="fast_gpt_oss.kernels", repo_root=repo_root)
    sg._collect_fast_gpt_oss_kernels(ctx_goss)
    yarn_specs = [s for s in ctx_goss.specs if s.label == "yarn_rope_split_b"]
    assert len(yarn_specs) == 1
    specs.extend(yarn_specs)

    results = sg.audit_kernel_specs(specs, max_workers=6, host_info=host_info)
    assert len(results) == len(specs)
    for res in results:
        assert res.status == "ok", f"{res.key} status={res.status} err={res.compile_error}"
        assert res.compile_ok, f"{res.key} compile failed: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, (
            f"{res.key} const_device_violation: {res.const_device_error}"
        )


@pytest.mark.skipif(not _gpu_available(), reason="Requires live Metal GPU")
def test_rope_q064_metal_gpu_i32_u64_and_cardinal_oracle_parity() -> None:
    """Live Metal GPU FP64 oracle parity for i32, u64, negative int32, schedules, and cardinals."""
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        pos_i32 = np.array(
            [-2_147_483_648, -1_048_575, -131_072, -17, -1, 0, 1, 17, 4_096, 131_072, 262_144, 524_288, 1_048_575, 1_048_576],
            dtype=np.int32,
        )
        pos_u64_1m = np.array([0, 1, 17, 4_096, 131_072, 262_144, 524_288, 1_048_575, 1_048_576], dtype=np.uint64)
        pos_i64_1m = np.array([-1_048_576, -131_072, -17, -1, 0, 131_072, 1_048_576], dtype=np.int64)
        pos_u64_huge = np.array([(1 << 31) + 12345, (1 << 35) + 99991], dtype=np.uint64)
        pos_i64_huge = np.array([-((1 << 33) + 7), (1 << 33) + 7], dtype=np.int64)

        _, yarn_inv, _ = build_yarn_freqs_f64(dims=64, base=150000.0, factor=32.0, orig_ctx=4096)
        _, _, yarn_w32, _ = build_yarn_rope_q064_table(dims=64, base=150000.0, factor=32.0, orig_ctx=4096)
        ntk_inv, _, ntk_w32 = build_ntk_rope_q064_table(128, 10_000.0, ntk_alpha=8.0, scale_factor=2.0)

        schedules = [
            ("theta_10k_d64", *build_standard_rope_q064_table(64, 10_000.0)[::2]),
            ("theta_150k_d64", *build_standard_rope_q064_table(64, 150_000.0)[::2]),
            ("theta_1m_d128", *build_standard_rope_q064_table(128, 1_000_000.0)[::2]),
            ("theta_10m_d256", *build_standard_rope_q064_table(256, 10_000_000.0)[::2]),
            ("gptoss_yarn_d64", yarn_inv, yarn_w32),
            ("ntk_d128", ntk_inv, ntk_w32),
        ]

        worst_i32_abs, worst_i32_ulp = 0.0, 0
        worst_u64_abs, worst_u64_ulp = 0.0, 0
        worst_huge_abs, worst_huge_prod_ulp = 0.0, 0

        for name, inv_f64, w32_np in schedules:
            w32_mx = mx.array(w32_np, dtype=mx.uint32)
            w64_np = w32_np[0::2].astype(np.uint64) | (w32_np[1::2].astype(np.uint64) << np.uint64(32))

            # i32 path
            c_i32, s_i32 = rope_q064_cos_sin(mx.array(pos_i32, dtype=mx.int32), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
            mx.eval(c_i32, s_i32)
            c_i32_np = np.array(c_i32, copy=False)
            s_i32_np = np.array(s_i32, copy=False)
            c_ex, s_ex = _exact_decimal_oracle_cos_sin(pos_i32, inv_f64)
            abs_err = float(max(np.max(np.abs(c_i32_np.astype(np.float64) - c_ex)), np.max(np.abs(s_i32_np.astype(np.float64) - s_ex))))
            ulp_err = int(max(np.max(_ulp_diff_f32(c_i32_np, c_ex)), np.max(_ulp_diff_f32(s_i32_np, s_ex))))
            worst_i32_abs = max(worst_i32_abs, abs_err)
            worst_i32_ulp = max(worst_i32_ulp, ulp_err)
            assert abs_err <= 1e-7, f"{name} i32 max_abs={abs_err:.4e} > 1e-7"
            assert ulp_err <= 2, f"{name} i32 max_ulp={ulp_err} > 2"

            # CPU (u64 Horner) vs Metal GPU i32 <= 2 ULP agreement (and <= 1 ULP vs Metal GPU u64 below)
            c_cpu, s_cpu = rope_q064_cos_sin_cpu(pos_i32, w32_np, out_dtype=np.float32)
            assert int(max(np.max(_ulp_diff_f32(c_i32_np, c_cpu)), np.max(_ulp_diff_f32(s_i32_np, s_cpu)))) <= 2

            # u64 / i64 path across [-1M, +1M]: <= 1e-7 and <= 1 ULP vs exact Decimal oracle!
            for p_arr in (pos_u64_1m, pos_i64_1m):
                dt = mx.uint64 if p_arr.dtype == np.uint64 else mx.int64
                c_u, s_u = rope_q064_cos_sin(mx.array(p_arr, dtype=dt), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
                mx.eval(c_u, s_u)
                c_u_np = np.array(c_u, copy=False)
                s_u_np = np.array(s_u, copy=False)
                cu_ex, su_ex = _exact_decimal_oracle_cos_sin(p_arr, inv_f64)
                u_abs = float(max(np.max(np.abs(c_u_np.astype(np.float64) - cu_ex)), np.max(np.abs(s_u_np.astype(np.float64) - su_ex))))
                u_ulp = int(max(np.max(_ulp_diff_f32(c_u_np, cu_ex)), np.max(_ulp_diff_f32(s_u_np, su_ex))))
                worst_u64_abs = max(worst_u64_abs, u_abs)
                worst_u64_ulp = max(worst_u64_ulp, u_ulp)
                assert u_abs <= 1e-7, f"{name} u64 max_abs={u_abs:.4e} > 1e-7"
                assert u_ulp <= 1, f"{name} u64 max_ulp={u_ulp} > 1"
                c_u_cpu, s_u_cpu = rope_q064_cos_sin_cpu(p_arr, w32_np, out_dtype=np.float32)
                assert int(max(np.max(_ulp_diff_f32(c_u_np, c_u_cpu)), np.max(_ulp_diff_f32(s_u_np, s_u_cpu)))) <= 1

            # 64-bit positions > 2^31 (up to 34B tokens): <= 1e-7 vs Decimal oracle & <= 1 ULP vs exact Q0.64 phase!
            for p_arr in (pos_u64_huge, pos_i64_huge):
                dt = mx.uint64 if p_arr.dtype == np.uint64 else mx.int64
                c_h, s_h = rope_q064_cos_sin(mx.array(p_arr, dtype=dt), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
                mx.eval(c_h, s_h)
                c_h_np = np.array(c_h, copy=False)
                s_h_np = np.array(s_h, copy=False)
                ch_ex, sh_ex = _exact_decimal_oracle_cos_sin(p_arr, inv_f64)
                h_abs = float(max(np.max(np.abs(c_h_np.astype(np.float64) - ch_ex)), np.max(np.abs(s_h_np.astype(np.float64) - sh_ex))))
                with np.errstate(over="ignore"):
                    p_u64_h = p_arr if p_arr.dtype == np.uint64 else p_arr.astype(np.uint64)
                    prod_h = p_u64_h[:, None] * w64_np[None, :]
                ch_prod, sh_prod = _exact_oracle_from_prod_u64(prod_h)
                h_prod_ulp = int(max(np.max(_ulp_diff_f32(c_h_np, ch_prod)), np.max(_ulp_diff_f32(s_h_np, sh_prod))))
                worst_huge_abs = max(worst_huge_abs, h_abs)
                worst_huge_prod_ulp = max(worst_huge_prod_ulp, h_prod_ulp)
                assert h_abs <= 1e-7, f"{name} u64>2^31 max_abs={h_abs:.4e} > 1e-7"
                assert h_prod_ulp <= 1, f"{name} u64>2^31 prod_ulp={h_prod_ulp} > 1"
                c_h_cpu, s_h_cpu = rope_q064_cos_sin_cpu(p_arr, w32_np, out_dtype=np.float32)
                assert int(max(np.max(_ulp_diff_f32(c_h_np, c_h_cpu)), np.max(_ulp_diff_f32(s_h_np, s_h_cpu)))) <= 1

        # Adversarial cardinal stress test on live Metal GPU (+/-100 Q0.64 ULP around 0, pi/2, pi, 3pi/2)
        offs = np.arange(-100, 101, dtype=np.int64)
        prods = np.concatenate([np.uint64(b) + offs.astype(np.uint64) for b in (0, 1 << 62, 1 << 63, 3 << 62)])
        p_u32 = np.empty((2 * len(prods),), dtype=np.uint32)
        p_u32[0::2] = (prods & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        p_u32[1::2] = (prods >> np.uint64(32)).astype(np.uint32)
        worst_card_abs, worst_card_ulp = 0.0, 0
        # Pass pos=1 so prod = 1 * w_u64 == prods identically on BOTH i32 and u64 Metal kernels!
        for pos_one in (mx.array([1], dtype=mx.int32), mx.array([1], dtype=mx.uint64)):
            cc, sc = rope_q064_cos_sin(pos_one, mx.array(p_u32, dtype=mx.uint32), out_dtype=mx.float32)  # guard: allow-fp32
            mx.eval(cc, sc)
            c_ex, s_ex = _exact_oracle_from_prod_u64(prods)
            c_got = np.array(cc[0], copy=False)
            s_got = np.array(sc[0], copy=False)
            card_abs = float(max(np.max(np.abs(c_got.astype(np.float64) - c_ex)), np.max(np.abs(s_got.astype(np.float64) - s_ex))))
            card_ulp = int(max(np.max(_ulp_diff_f32(c_got, c_ex)), np.max(_ulp_diff_f32(s_got, s_ex))))
            worst_card_abs = max(worst_card_abs, card_abs)
            worst_card_ulp = max(worst_card_ulp, card_ulp)
            assert card_abs <= 1e-15, f"GPU cardinals ({pos_one.dtype}) max_abs={card_abs:.4e} > 1e-15"
            assert card_ulp == 0, f"GPU cardinals ({pos_one.dtype}) max_ulp={card_ulp} != 0"

        print(
            f"[rope_q064_metal_parity] i32_max_abs={worst_i32_abs:.4e} i32_max_ulp={worst_i32_ulp} "
            f"u64_max_abs={worst_u64_abs:.4e} u64_max_ulp={worst_u64_ulp} "
            f"card_max_abs={worst_card_abs:.4e} card_max_ulp={worst_card_ulp}"
        )
        assert worst_i32_abs <= 1e-7 and worst_i32_ulp <= 2
        assert worst_u64_abs <= 1e-7 and worst_u64_ulp <= 1
    finally:
        mx.set_default_device(prev)


@pytest.mark.skipif(not _gpu_available(), reason="Requires live Metal GPU")
def test_part_a_all_five_migrated_sites_end_to_end_gpu_parity() -> None:
    """End-to-end GPU parity for fast-gpt-oss, fast-qwen4, fast-qwen3, qwen35_vision, and kev_mlx at 0..1M."""
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(20261217)
        pos_long = np.array([0, 131_072, 262_144, 1_048_576], dtype=np.int32)

        # ------------------------------------------------------------------
        # Site 1: fast-qwen4 (Qwen4RotaryEmbedding + qsa_prep_b1 bit-exact)
        # ------------------------------------------------------------------
        from fast_qwen4 import _decode_kernels as q4d, qsa
        from fast_qwen4.hc import Qwen4RMSNorm

        rot = qsa.Qwen4RotaryEmbedding(64, theta=10_000_000.0)
        inv_q4 = 1.0 / (10_000_000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
        x_q4_np = rng.normal(scale=0.5, size=(1, 2, len(pos_long), 128)).astype(np.float32)
        y_q4 = rot(mx.array(x_q4_np), mx.array(pos_long, dtype=mx.int32))
        mx.eval(y_q4)
        c_ex4, s_ex4 = _exact_decimal_oracle_cos_sin(pos_long, inv_q4)
        x64 = x_q4_np.astype(np.float64)
        want_q4 = np.concatenate(
            [
                x64[..., :32] * c_ex4[None, None] - x64[..., 32:64] * s_ex4[None, None],
                x64[..., 32:64] * c_ex4[None, None] + x64[..., :32] * s_ex4[None, None],
                x64[..., 64:],
            ],
            axis=-1,
        )
        q4_err = float(np.max(np.abs(np.array(y_q4, dtype=np.float64) - want_q4)))
        assert q4_err <= 1e-6, f"fast-qwen4 Qwen4RotaryEmbedding 0..1M err={q4_err:.4e}"

        # Bit-exact qsa_prep_b1 vs Qwen4RotaryEmbedding at 0, 128K, 256K, 1M
        t_len = len(pos_long)
        q_gate = mx.array(rng.normal(scale=0.3, size=(1, t_len, 16 * 512)), dtype=mx.bfloat16)
        k_raw = mx.array(rng.normal(scale=0.3, size=(1, t_len, 2 * 256)), dtype=mx.bfloat16)
        q_norm = Qwen4RMSNorm(256, eps=1e-6)
        k_norm = Qwen4RMSNorm(256, eps=1e-6)
        q_norm.weight = mx.array(rng.normal(scale=0.3, size=(256,)), dtype=mx.bfloat16)
        k_norm.weight = mx.array(rng.normal(scale=0.3, size=(256,)), dtype=mx.bfloat16)
        q_got, _, k_got = q4d.qsa_prep_b1(
            q_gate, k_raw, q_norm.scale, k_norm.scale, rot._phase_inc_u32, mx.array(pos_long, dtype=mx.int32), 1e-6
        )
        q_raw, _ = mx.split(q_gate.reshape(1, t_len, 16, 512), 2, axis=-1)
        q_ref = rot(q_norm(q_raw).transpose(0, 2, 1, 3), mx.array(pos_long[None, :], dtype=mx.int32))
        k_ref = rot(k_norm(k_raw.reshape(1, t_len, 2, 256)).transpose(0, 2, 1, 3), mx.array(pos_long[None, :], dtype=mx.int32)).transpose(0, 2, 1, 3)
        mx.eval(q_got, k_got, q_ref, k_ref)
        np.testing.assert_array_equal(np.array(q_got.view(mx.uint16)), np.array(q_ref.view(mx.uint16)))
        np.testing.assert_array_equal(np.array(k_got.view(mx.uint16)), np.array(k_ref.view(mx.uint16)))

        # ------------------------------------------------------------------
        # Site 2: fast-gpt-oss (`yarn_rope_split_b` with YaRN mscale at 0..1M)
        # ------------------------------------------------------------------
        from fast_gpt_oss.kernels import KernelSpec, build_kernels
        from fast_gpt_oss.model import make_yarn_rope_q064

        n_q, n_kv, hd = 16, 2, 64
        qkv_dim = (n_q + 2 * n_kv) * hd
        kspec = KernelSpec(
            hidden_size=256,
            intermediate_size=256,
            num_attention_heads=n_q,
            num_key_value_heads=n_kv,
            head_dim=hd,
            sliding_window=128,
        )
        kerns = build_kernels(kspec, include_apple10_nax=False)
        _, yarn_w32_mx, mscale = make_yarn_rope_q064(dims=hd, base=150000.0, factor=32.0, orig_ctx=4096)
        _, yarn_inv_f64, mscale_ref = build_yarn_freqs_f64(dims=hd, base=150000.0, factor=32.0, orig_ctx=4096)
        assert mscale == pytest.approx(mscale_ref, rel=1e-12)

        b_sz = len(pos_long)
        qkv_np = rng.normal(scale=0.5, size=(b_sz, qkv_dim)).astype(np.float16)
        q_goss, k_goss, v_goss = kerns["yarn_rope_split_b"](
            inputs=[
                mx.array(qkv_np, dtype=mx.float16),
                mx.array(pos_long, dtype=mx.int32),
                yarn_w32_mx,
                mx.array([mscale], dtype=mx.float32),  # guard: allow-fp32
            ],
            grid=((n_q + n_kv) * 32, b_sz, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(b_sz, n_q, hd), (b_sz, n_kv, 1, hd), (b_sz, n_kv, 1, hd)],
            output_dtypes=[mx.float16, mx.float16, mx.float16],
        )
        mx.eval(q_goss, k_goss, v_goss)
        c_y, s_y = _exact_decimal_oracle_cos_sin(pos_long, yarn_inv_f64)
        q_in64 = qkv_np[:, : n_q * hd].reshape(b_sz, n_q, hd).astype(np.float64) * mscale_ref
        k_in64 = qkv_np[:, n_q * hd : (n_q + n_kv) * hd].reshape(b_sz, n_kv, hd).astype(np.float64) * mscale_ref
        v_in16 = qkv_np[:, (n_q + n_kv) * hd :].reshape(b_sz, n_kv, 1, hd)
        q_want = np.concatenate(
            [q_in64[..., :32] * c_y[:, None] - q_in64[..., 32:] * s_y[:, None], q_in64[..., :32] * s_y[:, None] + q_in64[..., 32:] * c_y[:, None]],
            axis=-1,
        ).astype(np.float16)
        k_want = np.concatenate(
            [k_in64[..., :32] * c_y[:, None] - k_in64[..., 32:] * s_y[:, None], k_in64[..., :32] * s_y[:, None] + k_in64[..., 32:] * c_y[:, None]],
            axis=-1,
        ).astype(np.float16)[:, :, None, :]
        # FP16 rounding tolerance <= 1e-3 even at pos=1,048,576 (raw FP32 drifted > 2e-2!)
        assert float(np.max(np.abs(np.array(q_goss, dtype=np.float32) - q_want.astype(np.float32)))) <= 1e-3
        assert float(np.max(np.abs(np.array(k_goss, dtype=np.float32) - k_want.astype(np.float32)))) <= 1e-3
        np.testing.assert_array_equal(np.array(v_goss), v_in16)

        # ------------------------------------------------------------------
        # Site 3: fast-qwen3 (`FastQwen3Model.precompute_rope_trig`)
        # ------------------------------------------------------------------
        from fast_qwen3.model import FastQwen3Model

        q3_stub = FastQwen3Model.__new__(FastQwen3Model)
        q3_stub.cfg = SimpleNamespace(rot_dims=64, rope_theta=10_000_000.0)
        q3_stub._inv_freq = mx.array(inv_q4.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        c_q3, s_q3 = q3_stub.precompute_rope_trig(mx.array(pos_long[None, :], dtype=mx.int32))
        mx.eval(c_q3, s_q3)
        assert c_q3.shape == (1, 1, t_len, 32) and c_q3.dtype == mx.bfloat16
        c_bf_ref = np.array(mx.array(c_ex4.astype(np.float32), dtype=mx.bfloat16).astype(mx.float32))  # guard: allow-fp32
        s_bf_ref = np.array(mx.array(s_ex4.astype(np.float32), dtype=mx.bfloat16).astype(mx.float32))  # guard: allow-fp32
        np.testing.assert_array_equal(np.array(c_q3[0, 0].astype(mx.float32)), c_bf_ref)  # guard: allow-fp32
        np.testing.assert_array_equal(np.array(s_q3[0, 0].astype(mx.float32)), s_bf_ref)  # guard: allow-fp32

        # ------------------------------------------------------------------
        # Site 4: qwen35_vision (`precompute_mrope_trig` int32 + fractional)
        # ------------------------------------------------------------------
        from fast_shared.qwen35_vision import compute_mrope_position_selector, precompute_mrope_trig

        pos_3d = np.stack([pos_long[None, :], (pos_long + 1)[None, :], (pos_long + 2)[None, :]], axis=0)
        c_vis, s_vis = precompute_mrope_trig(
            mx.array(pos_3d, dtype=mx.int32), rot_dims=64, rope_theta=10_000_000.0, dtype=mx.float32  # guard: allow-fp32
        )
        mx.eval(c_vis, s_vis)
        assert c_vis.shape == (1, 1, t_len, 32)
        sel = np.array(compute_mrope_position_selector((11, 11, 10), 32), dtype=np.int32)
        sel_pos = pos_3d[sel].transpose(1, 2, 0)
        _, _, w32_q4 = build_standard_rope_q064_table(64, 10_000_000.0, exact_decimal=True)
        c_vis_cpu, s_vis_cpu = rope_q064_cos_sin_cpu(sel_pos, w32_q4, per_freq=True)
        assert float(np.max(np.abs(np.array(c_vis[:, 0]) - c_vis_cpu))) <= 1e-7
        assert float(np.max(np.abs(np.array(s_vis[:, 0]) - s_vis_cpu))) <= 1e-7

        # Fractional float32 fallback preserved on GPU
        pos_frac = np.array([[[2.0, 6.5]], [[2.0, 11.5]], [[2.0, 16.5]]], dtype=np.float32)
        c_fr, s_fr = precompute_mrope_trig(mx.array(pos_frac), rot_dims=64, rope_theta=10_000_000.0, dtype=mx.float16)
        mx.eval(c_fr, s_fr)
        assert c_fr.shape == (1, 1, 2, 32) and bool(mx.all(mx.isfinite(c_fr)).item())

        # ------------------------------------------------------------------
        # Site 5: kev_mlx (`_precompute_partial_rope_trig_q064`)
        # ------------------------------------------------------------------
        from fast_decision_models.kev_mlx import _precompute_partial_rope_trig_q064

        c_kev, s_kev = _precompute_partial_rope_trig_q064(
            mx, mx.array(pos_long[None, :], dtype=mx.int32), mx.array(w32_q4, dtype=mx.uint32), q3_stub._inv_freq
        )
        mx.eval(c_kev, s_kev)
        assert c_kev.shape == (1, 1, t_len, 32) and c_kev.dtype == mx.bfloat16
        np.testing.assert_array_equal(np.array(c_kev.view(mx.uint16)), np.array(c_q3.view(mx.uint16)))
        np.testing.assert_array_equal(np.array(s_kev.view(mx.uint16)), np.array(s_q3.view(mx.uint16)))
    finally:
        mx.set_default_device(prev)


@pytest.mark.skipif(not _gpu_available(), reason="Requires live Metal GPU")
def test_rope_q064_metal_cpu_stream_fallback_negative_stride_and_simd_tg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GPU-default stream safety (`FAST_SILICON_CPU_ONLY=1/true` + `mx.float64`), negative-strided
    NumPy mixed inputs on GPU, and non-32-aligned small-grid SIMD threadgroup rounding."""
    import mlx.core as mx
    import fast_shared.rope_q064 as rq

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        inv_f64, _, w32_np = build_standard_rope_q064_table(64, 1_000_000.0, exact_decimal=True)
        w32_mx = mx.array(w32_np, dtype=mx.uint32)
        pos_2d = np.array([[0, 17, 131_072, 1_048_576], [-13, 1, 262_144, 524_288]], dtype=np.int32)
        pos_mx = mx.array(pos_2d, dtype=mx.int32)
        c_ex, s_ex = _exact_decimal_oracle_cos_sin(pos_2d, inv_f64)

        # 1. With default_device == mx.gpu, out_dtype=mx.float64 routes cleanly to mx.stream(mx.cpu)
        c_f64, s_f64 = rope_q064_cos_sin(pos_mx, w32_mx, out_dtype=mx.float64)
        c_f64_empty, s_f64_empty = rope_q064_cos_sin(mx.zeros((2, 0), dtype=mx.int32), w32_mx, out_dtype=mx.float64)
        mx.eval(c_f64, s_f64, c_f64_empty, s_f64_empty)
        assert c_f64.dtype == mx.float64 and s_f64.dtype == mx.float64
        assert c_f64_empty.shape == (2, 0, 32) and c_f64_empty.dtype == mx.float64
        assert float(max(np.max(np.abs(np.array(c_f64) - c_ex)), np.max(np.abs(np.array(s_f64) - s_ex)))) <= 1e-7

        # 2. With default_device == mx.gpu, FAST_SILICON_CPU_ONLY="1" and "true" keep ALL ops on mx.cpu
        def _forbid_metal(*_a, **_kw):
            raise AssertionError("Metal kernel must not run when FAST_SILICON_CPU_ONLY is truthy")

        for flag in ("1", "true"):
            with monkeypatch.context() as mp:
                mp.setenv("FAST_SILICON_CPU_ONLY", flag)
                mp.setattr(rq, "_cos_sin_metal_kernel", _forbid_metal)
                c_c, s_c = rope_q064_cos_sin(pos_mx, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
                c_c64, s_c64 = rope_q064_cos_sin(pos_mx, w32_mx, out_dtype=mx.float64)
                mx.eval(c_c, s_c, c_c64, s_c64)
                assert c_c64.dtype == mx.float64
                assert float(max(np.max(np.abs(np.array(c_c, dtype=np.float64) - c_ex)), np.max(np.abs(np.array(s_c, dtype=np.float64) - s_ex)))) <= 1e-7

        # 3. Negative-strided NumPy pos mixed with MLX w_u32 on live Metal GPU (zero DLPack crash)
        pos_ns = pos_2d[::-1, ::2]
        assert not pos_ns.flags["C_CONTIGUOUS"]
        c_ns, s_ns = rope_q064_cos_sin(pos_ns, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
        c_cont, s_cont = rope_q064_cos_sin(mx.array(np.ascontiguousarray(pos_ns)), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c_ns, s_ns, c_cont, s_cont)
        np.testing.assert_array_equal(np.array(c_ns), np.array(c_cont))
        np.testing.assert_array_equal(np.array(s_ns), np.array(s_cont))

        # 4. Non-32-aligned small totals (1, 3, 17, 33, 65) with 32-lane SIMD-rounded Metal threadgroup
        for rot_d in (2, 6, 34):
            inv_s, _, w32_s = build_standard_rope_q064_table(rot_d, 1_000_000.0, exact_decimal=True)
            for n_p in (1, 3):
                p_s = np.arange(n_p, dtype=np.int32) * 131_072 + 1
                cs, ss = rope_q064_cos_sin(mx.array(p_s), mx.array(w32_s, dtype=mx.uint32), out_dtype=mx.float32)  # guard: allow-fp32
                mx.eval(cs, ss)
                cs_ex, ss_ex = _exact_decimal_oracle_cos_sin(p_s, inv_s)
                assert float(max(np.max(np.abs(np.array(cs, dtype=np.float64) - cs_ex)), np.max(np.abs(np.array(ss, dtype=np.float64) - ss_ex)))) <= 1e-7

        # 5. 0-D NumPy/Python pos mixed with MLX w_u32 on live Metal GPU preserves rank (half,) and rejects per_freq=True
        c0_cpu, s0_cpu = rope_q064_cos_sin_cpu(np.int32(131_072), w32_np, out_dtype=np.float32)
        for pos_0d in (np.int32(131_072), 131_072, mx.array(131_072, dtype=mx.int32)):
            c0_g, s0_g = rope_q064_cos_sin(pos_0d, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
            mx.eval(c0_g, s0_g)
            assert c0_g.shape == (32,) and s0_g.shape == (32,)
            np.testing.assert_allclose(np.array(c0_g), c0_cpu, atol=1e-7, rtol=0.0)
            np.testing.assert_allclose(np.array(s0_g), s0_cpu, atol=1e-7, rtol=0.0)

        _, _, w32_1 = build_standard_rope_q064_table(2, 1_000_000.0, exact_decimal=True)
        with pytest.raises(ValueError, match=r"got \(\)"):
            rope_q064_cos_sin(np.int32(7), mx.array(w32_1, dtype=mx.uint32), per_freq=True, out_dtype=mx.float32)  # guard: allow-fp32
        with pytest.raises(ValueError, match=r"shape=\(\)"):
            rope_q064_cos_sin(mx.array([7], dtype=mx.int32), np.uint32(0), out_dtype=mx.float32)  # guard: allow-fp32
    finally:
        mx.set_default_device(prev)
