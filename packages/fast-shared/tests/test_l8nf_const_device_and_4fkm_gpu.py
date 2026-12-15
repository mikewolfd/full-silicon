"""Hardware GPU smoke & parity regression tests for fs-l8nf (<= 4 KiB const_device & BGE Part C) and metal_mpp_int8."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import importlib
import os
from typing import Iterator

import mlx.core as mx
import numpy as np
import pytest


@contextmanager
def _gpu_validation_lock(lock_path: str = "/tmp/m4_gpu_validation.lock") -> Iterator[None]:
    if os.environ.get("M4_GPU_LOCK_HELD") == "1" or os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1":
        yield
        return
    with open(lock_path, "w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def test_xort_qmv_b1_small_buffer_k1536_k2048_and_viterbi_gpu() -> None:
    import fast_shared.xor_trellis_metal as xort

    rng = np.random.default_rng(123)
    with _gpu_validation_lock():
        mx.set_default_device(mx.gpu)
        for K in (128, 1536, 2048):
            N = 64
            w_np = rng.normal(scale=0.05, size=(N, K)).astype(np.float32)
            packed_mx, meta_mx = xort.quantize_xor_trellis_weights(w_np, L=14, n_alpha=1)
            mx.eval(packed_mx, meta_mx)
            w_ref = xort.dequantize_xor_trellis_np(np.asarray(packed_mx), np.asarray(meta_mx), K=K, L=14)
            p_mx = mx.array(packed_mx, dtype=mx.uint32)
            m_mx = mx.array(meta_mx, dtype=mx.uint32)
            for dt in (mx.bfloat16, mx.float16):
                x_mx = mx.array(rng.normal(scale=0.2, size=(1, K)).astype(np.float32), dtype=dt)
                mx.eval(x_mx, p_mx, m_mx)
                ref = (np.asarray(x_mx.astype(mx.float32)) @ w_ref.T).astype(np.float32)
                tol = 2e-2 if dt == mx.bfloat16 else 5e-3
                for lut in ("dev_h2", "tg_h2"):
                    y = xort.qmm_xor_trellis(x_mx, p_mx, m_mx, K=K, L=14, lut_mode=lut)
                    mx.eval(y)
                    err = float(np.max(np.abs(np.asarray(y.astype(mx.float32)) - ref)))
                    assert err <= tol, f"xort QMV K={K} dt={dt} lut={lut} err={err}"
                p3 = mx.stack([p_mx, p_mx], axis=0)
                m3 = mx.stack([m_mx, m_mx], axis=0)
                idx = mx.array([0], dtype=mx.uint32)
                mx.eval(p3, m3, idx)  # guard: allow-eval
                yg = xort.gather_qmm_xor_trellis(x_mx, p3, m3, idx, K=K, L=14, lhs_indices=idx, lut_mode="dev_h2")
                mx.eval(yg)
                assert float(np.max(np.abs(np.asarray(yg.astype(mx.float32)) - ref))) <= tol

        w_v = rng.normal(scale=0.5, size=(2, 128)).astype(np.float32)
        om_v = np.ones((2, 128), dtype=np.float32)
        for L in (12, 14):
            rec_g_mx, _, _ = xort.viterbi_encode_xor_trellis_gpu(w_v, om_v, L=L)
            mx.eval(rec_g_mx)
            rec_g = np.asarray(rec_g_mx, dtype=np.float32)
            rec_c, _, _ = xort.viterbi_encode_xor_trellis_np(w_v, om_v, L=L)
            assert rec_g.shape == rec_c.shape and np.all(np.isfinite(rec_g))
            assert float(np.mean((rec_g - w_v) ** 2)) <= float(np.mean((rec_c - w_v) ** 2)) * 1.05 + 1e-5


def test_shared_mpp_bf16_weighted_cvp_roofline_small_buffers_gpu() -> None:
    import fast_shared.metal_mpp_bf16 as mppb
    import fast_shared.roofline as rf
    import fast_shared.weighted_cvp as wcvp

    rng = np.random.default_rng(77)
    with _gpu_validation_lock():
        mx.set_default_device(mx.gpu)
        # weighted_cvp e8_{2b,3b} small buffer (<= 4 KiB)
        for bits in (2, 3):
            w_e = mx.array(rng.normal(scale=0.1, size=(2, 64)).astype(np.float32), dtype=mx.float32)
            om_e = mx.ones((64,), dtype=mx.float32)
            mx.eval(w_e, om_e)
            codes, scales = wcvp.quantize_e8_weighted_cvp(w_e, om_e, bits=bits, use_gpu=True)
            mx.eval(codes, scales)
            assert codes.shape[0] == 2 and np.all(np.isfinite(np.asarray(scales.astype(mx.float32))))

        # roofline probe_mpp_64x64_{fp16,bf16} small (<= 4 KiB) + device buffers
        for dt_str, dt in (("float16", mx.float16), ("bfloat16", mx.bfloat16)):
            k_rf = rf._build_mpp_64x64(dt_str)
            for M, K, N in ((32, 32, 32), (64, 64, 64)):
                a = mx.array(rng.normal(scale=0.1, size=(M, K)).astype(np.float32), dtype=dt)
                b = mx.array(rng.normal(scale=0.1, size=(N, K)).astype(np.float32), dtype=dt)
                dims = mx.array([M, K, N], dtype=mx.uint32)
                mx.eval(a, b, dims)
                out = k_rf(
                    inputs=[a, b, dims],
                    output_shapes=[(M, N)],
                    output_dtypes=[dt],
                    grid=(((N + 63) // 64) * 128, (M + 63) // 64, 1),
                    threadgroup=(128, 1, 1),
                )[0]
                ref = (a.astype(mx.float32) @ b.astype(mx.float32).T).astype(dt)
                mx.eval(out, ref)
                assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 1e-2

        # metal_mpp_bf16 linear + geglu small (<= 4 KiB) + device buffers
        for M, K, H in ((32, 32, 32), (64, 64, 64), (128, 128, 128)):
            a = mx.array(rng.normal(scale=0.1, size=(M, K)).astype(np.float32), dtype=mx.bfloat16)
            wg = mx.array(rng.normal(scale=0.1, size=(H, K)).astype(np.float32), dtype=mx.bfloat16)
            wu = mx.array(rng.normal(scale=0.1, size=(H, K)).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(a, wg, wu)
            y_lin = mppb.mpp_linear_bf16(a, wg, min_m=1)
            ref_lin = (a.astype(mx.float32) @ wg.astype(mx.float32).T).astype(mx.bfloat16)
            y_gg = mppb.mpp_fused_geglu_bf16(a, wg, wu, min_m=1)
            gf = a.astype(mx.float32) @ wg.astype(mx.float32).T
            uf = a.astype(mx.float32) @ wu.astype(mx.float32).T
            ref_gg = (
                0.5 * gf * (1.0 + mx.tanh(0.7978845608 * gf * (1.0 + 0.044715 * gf * gf))) * uf
            ).astype(mx.bfloat16)
            mx.eval(y_lin, ref_lin, y_gg, ref_gg)
            assert float(mx.max(mx.abs(y_lin.astype(mx.float32) - ref_lin.astype(mx.float32))).item()) <= 2e-2
            assert float(mx.max(mx.abs(y_gg.astype(mx.float32) - ref_gg.astype(mx.float32))).item()) <= 2e-2


def test_encoders_small_buffers_and_bge_fa32_mpp_parity_gpu() -> None:
    import fast_bge_small.gpu as bge
    import fast_embeddinggemma_2.gpu as emb2
    import fast_pplx.gpu as pplx

    if getattr(bge, "_EMBED_LN_KERNEL", None) is None:
        bge = importlib.reload(bge)
    if getattr(emb2, "_QKNORM_ROPE_256_BHLD", None) is None:
        emb2 = importlib.reload(emb2)

    rng = np.random.default_rng(99)
    with _gpu_validation_lock():
        mx.set_default_device(mx.gpu)

        # fast-bge-small: 6 kernels (<= 4 KiB inputs)
        tok_ids = mx.array([0, 1], dtype=mx.int32)
        pos_ids = mx.array([0, 1], dtype=mx.int32)
        w_wt = mx.array(rng.normal(scale=0.1, size=(4, 384)).astype(np.float32), dtype=mx.float16)
        w_pos = mx.array(rng.normal(scale=0.1, size=(4, 384)).astype(np.float32), dtype=mx.float16)
        w_ln = mx.ones((384,), dtype=mx.float16)
        b_ln = mx.zeros((384,), dtype=mx.float16)
        mx.eval(tok_ids, pos_ids, w_wt, w_pos, w_ln, b_ln)
        y_emb = bge._EMBED_LN_KERNEL(
            inputs=[tok_ids, pos_ids, w_wt, w_pos, w_ln, b_ln],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2, 384)],
            output_dtypes=[mx.float16],
        )[0]
        y_ln = bge._LN_KERNEL(
            inputs=[y_emb, w_ln, b_ln],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2, 384)],
            output_dtypes=[mx.float16],
        )[0]
        y_fln = bge._FINAL_LN_L2_KERNEL(  # guard: allow-fp32
            inputs=[y_emb[:1], w_ln, b_ln],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, 384)],
            output_dtypes=[mx.float32],
        )[0]
        qkv_sm = mx.array(rng.normal(scale=0.1, size=(1, 1152)).astype(np.float32), dtype=mx.float16)
        tiles_sm = mx.array([0, 1, 0, 1], dtype=mx.int32)
        y_fa = bge._FA32_KERNEL(
            inputs=[qkv_sm, tiles_sm],
            grid=(128, 1, 12),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 384)],
            output_dtypes=[mx.float16],
        )[0]
        q_cls = mx.array(rng.normal(scale=0.1, size=(1, 384)).astype(np.float32), dtype=mx.float16)
        kv_cls = mx.array(rng.normal(scale=0.1, size=(2, 768)).astype(np.float32), dtype=mx.float16)
        doc_b = mx.array([0, 2], dtype=mx.int32)
        y_cls = bge._CLS_ATTN_KERNEL(
            inputs=[q_cls, kv_cls, doc_b],
            grid=(128, 1, 12),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 384)],
            output_dtypes=[mx.float16],
        )[0]
        mx.eval(y_emb, y_ln, y_fln, y_fa, y_cls)
        assert abs(float(np.linalg.norm(np.asarray(y_fln[0]))) - 1.0) < 1e-3
        assert np.all(np.isfinite(np.asarray(y_fa.astype(mx.float32))))
        assert np.all(np.isfinite(np.asarray(y_cls.astype(mx.float32))))

        if bge._FA32_MPP_32x64_KERNEL is not None:
            # Small <= 4 KiB buffer + multi-sequence varlen parity <= 1e-3
            y_fampp_sm = bge._FA32_MPP_32x64_KERNEL(
                inputs=[qkv_sm, tiles_sm],
                grid=(128, 1, 12),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 384)],
                output_dtypes=[mx.float16],
            )[0]
            seq_lens = [193, 65, 37]
            tot = sum(seq_lens)
            tlist: list[int] = []
            off = 0
            for sl in seq_lens:
                for qs in range(0, sl, 32):
                    tlist.extend([off + qs, off + min(sl, qs + 32), off, off + sl])
                off += sl
            qkv_v = mx.array(rng.normal(scale=0.2, size=(tot, 1152)).astype(np.float32), dtype=mx.float16)
            tiles_v = mx.array(tlist, dtype=mx.int32)
            y_mpp_v = bge._FA32_MPP_32x64_KERNEL(
                inputs=[qkv_v, tiles_v],
                grid=(128, len(tlist) // 4, 12),
                threadgroup=(128, 1, 1),
                output_shapes=[(tot, 384)],
                output_dtypes=[mx.float16],
            )[0]
            y_sg_v = bge._FA32_KERNEL(
                inputs=[qkv_v, tiles_v],
                grid=(128, len(tlist) // 4, 12),
                threadgroup=(128, 1, 1),
                output_shapes=[(tot, 384)],
                output_dtypes=[mx.float16],
            )[0]
            mx.eval(y_fampp_sm, y_mpp_v, y_sg_v)
            assert float(mx.max(mx.abs(y_fampp_sm.astype(mx.float32) - y_fa.astype(mx.float32))).item()) <= 1e-3
            assert float(mx.max(mx.abs(y_mpp_v.astype(mx.float32) - y_sg_v.astype(mx.float32))).item()) <= 1e-3

        # fast-embeddinggemma-2: 7 non-MPP kernels (<= 4 KiB inputs)
        qkv256 = mx.array(rng.normal(scale=0.1, size=(1, 2048)).astype(np.float32), dtype=mx.float16)
        wq256, wk256 = mx.ones((256,), dtype=mx.float16), mx.ones((256,), dtype=mx.float16)
        c256, s256 = mx.ones((1, 1, 128), dtype=mx.float16), mx.zeros((1, 1, 128), dtype=mx.float16)
        q1, k1, v1 = emb2._QKNORM_ROPE_256_BHLD(
            inputs=[qkv256, wq256, wk256, c256, s256],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 4, 1, 256), (1, 2, 1, 256), (1, 2, 1, 256)],
            output_dtypes=[mx.float16, mx.float16, mx.float16],
        )
        qkv512 = mx.array(rng.normal(scale=0.1, size=(1, 3072)).astype(np.float32), dtype=mx.float16)
        wq512, wk512 = mx.ones((512,), dtype=mx.float16), mx.ones((512,), dtype=mx.float16)
        c512, s512 = mx.ones((1, 1, 256), dtype=mx.float16), mx.zeros((1, 1, 256), dtype=mx.float16)
        q2, k2, v2 = emb2._QKNORM_ROPE_512_BHLD(
            inputs=[qkv512, wq512, wk512, c512, s512],
            grid=(192, 1, 1),
            threadgroup=(192, 1, 1),
            output_shapes=[(1, 4, 1, 512), (1, 1, 1, 512), (1, 1, 1, 512)],
            output_dtypes=[mx.float16, mx.float16, mx.float16],
        )
        h512 = mx.array(rng.normal(scale=0.1, size=(2, 512)).astype(np.float32), dtype=mx.float16)
        sub512 = mx.array(rng.normal(scale=0.1, size=(2, 512)).astype(np.float32), dtype=mx.float16)
        sc1 = mx.array([0.5], dtype=mx.float16)
        yr1, yn1 = emb2._FUSED_RES_RMS_KERN(
            inputs=[h512, sub512, wq512, wk512],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2, 512), (2, 512)],
            output_dtypes=[mx.float16, mx.float16],
        )
        yr2 = emb2._FUSED_RES_ADD_KERN(
            inputs=[h512, sub512, wq512],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2, 512)],
            output_dtypes=[mx.float16],
        )[0]
        yr3, yn3 = emb2._FUSED_RES_RMS_SC_KERN(
            inputs=[h512, sub512, wq512, sc1, wk512],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2, 512), (2, 512)],
            output_dtypes=[mx.float16, mx.float16],
        )
        yr4 = emb2._FUSED_RES_ADD_SC_KERN(
            inputs=[h512, sub512, wq512, sc1],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2, 512)],
            output_dtypes=[mx.float16],
        )[0]
        mp = emb2.mean_pool_segments(h512, [0], [2])
        mx.eval(q1, k1, v1, q2, k2, v2, yr1, yn1, yr2, yr3, yn3, yr4, mp)
        assert float(mx.max(mx.abs(mp - mx.mean(h512.astype(mx.float32), axis=0, keepdims=True))).item()) < 1e-4

        # fast-pplx: pplx_qkv_norm_rope B=1, L=1 (<= 4 KiB Wq/Wk/C/S_sin/Eps/Dims)
        k_pplx = pplx._get_pplx_qkv_norm_rope_kernel()
        for dt in (mx.float16, mx.bfloat16, mx.float32):
            qkv_p = mx.array(rng.normal(scale=0.1, size=(1, 5120)).astype(np.float32), dtype=dt)
            wq_p, wk_p = mx.ones((256,), dtype=mx.float32), mx.ones((256,), dtype=mx.float32)
            c_p, s_p = mx.ones((1, 32), dtype=dt), mx.zeros((1, 32), dtype=dt)
            eps_p, dims_p = mx.array([1e-6], dtype=mx.float32), mx.array([1, 1], dtype=mx.int32)
            q_o, k_o, v_o, g_o = k_pplx(
                inputs=[qkv_p, wq_p, wk_p, c_p, s_p, eps_p, dims_p],
                template=[("T", dt)],
                grid=(384, 1, 1),
                threadgroup=(384, 1, 1),
                output_shapes=[(1, 8, 1, 256), (1, 2, 1, 256), (1, 2, 1, 256), (1, 2048)],
                output_dtypes=[dt, dt, dt, dt],
            )
            mx.eval(q_o, k_o, v_o, g_o)
            assert np.all(np.isfinite(np.asarray(q_o.astype(mx.float32))))


def test_metal_mpp_int8_small_and_unaligned_buffers_gpu() -> None:
    from fast_shared.hw_check import supports_apple10_nax
    import fast_shared.metal_mpp_int8 as mppi

    rng = np.random.default_rng(55)
    with _gpu_validation_lock():
        mx.set_default_device(mx.gpu)
        # Small <= 4 KiB activation quantize works on both Apple9 and Apple10
        for dt in (mx.bfloat16, mx.float16):
            x_sm = mx.array(rng.normal(scale=0.3, size=(4, 64)).astype(np.float32), dtype=dt)
            xq, xm = mppi.quantize_activations_i8_k64(x_sm)
            mx.eval(xq, xm)
            assert xq.shape == (4, 64) and xq.dtype == mx.int8
            assert xm.shape == (1, 4, 2) and xm.dtype == mx.uint32

        if not supports_apple10_nax():
            return

        # Apple10: test <= 4 KiB constant-promoted x_q AND aligned/unaligned device x_q for inline & packed W4/W8
        for bits in (4, 8):
            for K, N, ms in ((64, 64, (4, 33, 64)), (256, 128, (8, 65, 96, 128))):
                w = mx.array(rng.normal(scale=0.05, size=(N, K)).astype(np.float32), dtype=mx.bfloat16)
                wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
                bias = mx.array(rng.normal(scale=0.05, size=(N,)).astype(np.float32), dtype=mx.bfloat16)
                pw_in = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=False)
                pw_pk = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=True)
                mx.eval(wq, sq, bq, bias, pw_in[0], pw_in[1], pw_pk[0], pw_pk[1])
                for M in ms:
                    x = mx.array(rng.normal(scale=0.3, size=(M, K)).astype(np.float32), dtype=mx.bfloat16)
                    mx.eval(x)
                    ref = (
                        mx.quantized_matmul(x, wq, scales=sq, biases=bq, transpose=True, group_size=64, bits=bits, mode="affine")
                        + bias
                    )
                    out_in = mppi.mpp_quantized_linear(x, wq, sq, bq, bits=bits, bias=bias, packed_weights=pw_in)
                    out_pk = mppi.mpp_quantized_linear(x, wq, sq, bq, bits=bits, bias=bias, packed_weights=pw_pk)
                    mx.eval(ref, out_in, out_pk)
                    # Inline and packed must match identically
                    assert float(mx.max(mx.abs(out_in.astype(mx.float32) - out_pk.astype(mx.float32))).item()) == 0.0
                    # And closely match MLX reference
                    r_np = np.asarray(ref.astype(mx.float32))
                    o_np = np.asarray(out_in.astype(mx.float32))
                    cos = float(np.sum(r_np * o_np) / (np.linalg.norm(r_np) * np.linalg.norm(o_np) + 1e-12))
                    assert cos > 0.999, f"bits={bits} M={M} K={K} N={N} cos={cos}"
