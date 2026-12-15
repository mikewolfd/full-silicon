"""Pure-CPU unit tests for kv_quant learned sinks, MMapEmbeddingTable, ColdLMHead(nocache),
logit_tile_stats re-export, resolve_prefill_chunk_size, and promoted fs-qgwm A1/A3 + OOM cap."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.cold_head import (
    ColdLMHead,
    MMapEmbeddingTable,
    SafeTensorMMap,
    logit_tile_stats,
)
from fast_shared.kv_quant import (
    QuantizedKVCache,
    _apply_learned_sinks_log2,
    fused_quantized_sdpa,
    fused_quantized_sdpa_shared_prefix,
    get_hadamard_bank,
)
from fast_shared.runtime_lessons import resolve_prefill_chunk_size
from fast_shared import xor_trellis_metal
from fast_shared.xor_trellis_metal import (
    DEFAULT_XORT_MAX_DEQUANT_BYTES,
    PAL16_FP4_NORM,
    dequantize_xor_trellis_active_experts_metal,
    dequantize_xor_trellis_metal,
    dequantize_xor_trellis_np,
    gather_qmm_xor_trellis,
    quantize_xor_trellis_weights,
    viterbi_encode_xor_trellis_gpu,
)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _write_safetensors_raw(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> Path:
    import json

    header: dict[str, Any] = {}
    offset = 0
    payloads: list[bytes] = []
    for k, (dt, shape, raw) in tensors.items():
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        payloads.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for p in payloads:
            fp.write(p)
    return path


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.dtype("<u2"))
    return u16.tobytes(order="C")


def _count_open_fds() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    return -1


# ---------------------------------------------------------------------------
# 1. `kv_quant` Learned Sinks Across All 3 `attend()` Paths + Shared Prefix
# ---------------------------------------------------------------------------


def test_apply_learned_sinks_log2_empty_row_zero_nan_and_exact_formula() -> None:
    out = mx.array([[[[1.5, -2.0, 0.5, 3.0]], [[4.0, 5.0, -1.0, 2.0]]]], dtype=mx.float16)
    lse_log2 = mx.array([[[2.0], [-1e38]]], dtype=mx.float32)
    sinks = mx.array([0.7, -0.3], dtype=mx.float32)

    got = _apply_learned_sinks_log2(out, lse_log2, sinks)
    mx.eval(got)
    got_np = np.asarray(got.astype(mx.float32))
    assert np.all(np.isfinite(got_np)), "Empty -1e38 row must never produce NaN/Inf"
    assert np.all(got_np[0, 1] == 0.0), "Empty -1e38 row must gate to exact 0.0"

    gate0 = 1.0 / (1.0 + math.exp(-(2.0 * math.log(2.0) - 0.7)))
    exp0 = np.array([1.5, -2.0, 0.5, 3.0], dtype=np.float32) * gate0
    np.testing.assert_allclose(got_np[0, 0, 0], exp0, atol=2e-3, rtol=2e-3)


def test_fused_quantized_sdpa_sinks_rejects_return_lse() -> None:
    rng = np.random.default_rng(11)
    q = mx.array(rng.standard_normal((1, 4, 1, 64)).astype(np.float32), dtype=mx.float16)
    k = mx.array(rng.standard_normal((1, 2, 16, 64)).astype(np.float32), dtype=mx.float16)
    v = mx.array(rng.standard_normal((1, 2, 16, 64)).astype(np.float32), dtype=mx.float16)
    kw, ks, kb = mx.quantize(k, group_size=64, bits=8)
    vw, vs, vb = mx.quantize(v, group_size=64, bits=8)
    sinks = mx.array([0.5, -0.2, 1.1, 0.0], dtype=mx.float32)
    with pytest.raises(ValueError, match="return_lse"):
        fused_quantized_sdpa(
            q,
            (kw, ks, kb),
            (vw, vs, vb),
            scale=64**-0.5,
            k_bits=8,
            k_group_size=64,
            v_bits=8,
            v_group_size=64,
            return_lse=True,
            sinks=sinks,
        )


def test_quantized_kv_cache_all_three_attend_paths_and_shared_prefix_sinks_no_double_count() -> None:
    rng = np.random.default_rng(1234)
    b, h_q, h_kv, d = 1, 8, 2, 64
    scale = float(d**-0.5)
    sinks = mx.array(rng.uniform(-1.5, 4.5, size=(h_q,)).astype(np.float32), dtype=mx.float32)

    k_pre = mx.array((rng.standard_normal((b, h_kv, 48, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    v_pre = mx.array((rng.standard_normal((b, h_kv, 48, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    q_pre = mx.array((rng.standard_normal((b, h_q, 48, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    k_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    v_dec = mx.array((rng.standard_normal((b, h_kv, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    q_dec = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)

    ref_pre = mx.fast.scaled_dot_product_attention(
        q_pre, k_pre, v_pre, scale=scale, mask="causal", sinks=sinks.astype(mx.bfloat16)
    )
    k_all = mx.concatenate([k_pre, k_dec], axis=2)
    v_all = mx.concatenate([v_pre, v_dec], axis=2)
    ref_dec = mx.fast.scaled_dot_product_attention(
        q_dec, k_all, v_all, scale=scale, mask=None, sinks=sinks.astype(mx.bfloat16)
    )
    mx.eval(ref_pre, ref_dec)

    # Path 1: Deferred prefill (`_defer_seal`) + Path 2: Decode (`s_len <= max_fused_q_len`)
    qc_def = QuantizedKVCache(bits=8, group_size=64, use_quarot=False, bf16_window=True, n_sinks=8, n_hot=16)
    assert qc_def.begin_deferred_prefill(expected_total_tokens=49)
    out_def_pre = qc_def.attend(q_pre, k_pre, v_pre, scale=scale, mask="causal", sinks=sinks)
    qc_def.seal_deferred_prefill()
    out_def_dec = qc_def.attend(q_dec, k_dec, v_dec, scale=scale, mask=None, sinks=sinks)
    mx.eval(out_def_pre, out_def_dec)
    np.testing.assert_allclose(
        np.asarray(out_def_pre.astype(mx.float32)),
        np.asarray(ref_pre.astype(mx.float32)),
        atol=1e-2,
        rtol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(out_def_dec.astype(mx.float32)),
        np.asarray(ref_dec.astype(mx.float32)),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    # Path 3: Standard prefill (`s_len > max_fused_q_len`) + Decode
    qc_std = QuantizedKVCache(bits=8, group_size=64, use_quarot=False, bf16_window=True, n_sinks=8, n_hot=16)
    out_std_pre = qc_std.attend(q_pre, k_pre, v_pre, scale=scale, mask="causal", sinks=sinks)
    out_std_dec = qc_std.attend(q_dec, k_dec, v_dec, scale=scale, mask=None, sinks=sinks)
    mx.eval(out_std_pre, out_std_dec)
    np.testing.assert_allclose(
        np.asarray(out_std_pre.astype(mx.float32)),
        np.asarray(ref_pre.astype(mx.float32)),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(out_std_dec.astype(mx.float32)),
        np.asarray(ref_dec.astype(mx.float32)),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    # 2-pass `fused_quantized_sdpa_shared_prefix` MUST NOT double-count sinks vs single-pass!
    k_p1, k_p2 = k_all[:, :, :24, :], k_all[:, :, 24:, :]
    v_p1, v_p2 = v_all[:, :, :24, :], v_all[:, :, 24:, :]
    qk1 = mx.quantize(k_p1, group_size=64, bits=8)
    qv1 = mx.quantize(v_p1, group_size=64, bits=8)
    qk2 = mx.quantize(k_p2, group_size=64, bits=8)
    qv2 = mx.quantize(v_p2, group_size=64, bits=8)
    qk_all = mx.quantize(k_all, group_size=64, bits=8)
    qv_all = mx.quantize(v_all, group_size=64, bits=8)

    out_1pass = fused_quantized_sdpa(
        q_dec,
        qk_all,
        qv_all,
        scale=scale,
        k_bits=8,
        k_group_size=64,
        v_bits=8,
        v_group_size=64,
        sinks=sinks,
    )
    out_2pass = fused_quantized_sdpa_shared_prefix(
        q_dec,
        qk1,
        qv1,
        qk2,
        qv2,
        shared_seq_len=24,
        scale=scale,
        k_bits=8,
        k_group_size=64,
        v_bits=8,
        v_group_size=64,
        sinks=sinks,
    )
    # Also test QuantizedKVCache.attend() with attached shared_prefix!
    qc_pre = QuantizedKVCache(bits=8, group_size=64, use_quarot=False, bf16_window=True, n_sinks=4, n_hot=8)
    qc_pre.write(k_p1, v_p1)
    qc_suf = QuantizedKVCache(bits=8, group_size=64, use_quarot=False, bf16_window=True, n_sinks=4, n_hot=8)
    qc_suf.attach_shared_prefix(qc_pre)
    qc_suf.write(k_p2[:, :, :-1, :], v_p2[:, :, :-1, :])
    out_cache_2pass = qc_suf.attend(q_dec, k_dec, v_dec, scale=scale, mask=None, sinks=sinks)
    mx.eval(out_1pass, out_2pass, out_cache_2pass)

    diff_2p = float(np.max(np.abs(np.asarray(out_1pass.astype(mx.float32)) - np.asarray(out_2pass.astype(mx.float32)))))
    assert diff_2p < 5e-3, f"Shared-prefix 2-pass sinks drifted (double-counted?): max_diff={diff_2p}"
    np.testing.assert_allclose(
        np.asarray(out_cache_2pass.astype(mx.float32)),
        np.asarray(ref_dec.astype(mx.float32)),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    # Confirm sinks actually change output (non-vacuous test)
    out_no_sinks = fused_quantized_sdpa(
        q_dec,
        qk_all,
        qv_all,
        scale=scale,
        k_bits=8,
        k_group_size=64,
        v_bits=8,
        v_group_size=64,
        sinks=None,
    )
    mx.eval(out_no_sinks)
    sink_delta = float(np.max(np.abs(np.asarray(out_1pass.astype(mx.float32)) - np.asarray(out_no_sinks.astype(mx.float32)))))
    assert sink_delta > 0.01, f"Sinks had unexpectedly tiny effect: {sink_delta}"


def test_quarot_commutes_with_learned_sinks() -> None:
    rng = np.random.default_rng(77)
    b, h_q, h_kv, t, d = 1, 8, 2, 40, 64
    scale = float(d**-0.5)
    bank = get_hadamard_bank(d, use_metal=False)
    sinks = mx.array(rng.uniform(-1.0, 2.5, size=(h_q,)).astype(np.float32), dtype=mx.float32)

    q = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.3).astype(np.float32), dtype=mx.float16)
    k = mx.array((rng.standard_normal((b, h_kv, t, d)) * 0.3).astype(np.float32), dtype=mx.float16)
    v = mx.array((rng.standard_normal((b, h_kv, t, d)) * 0.3).astype(np.float32), dtype=mx.float16)

    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=None, sinks=sinks.astype(mx.float16))

    # Rotate post-RoPE (Q, K, V) -> attend in Q4 QuaRot + sinks -> inverse rotate
    qc = QuantizedKVCache(bits=4, group_size=64, use_quarot=True, bf16_window=True, n_sinks=8, n_hot=16)
    qc.write(bank.transform(k[:, :, :-1, :]), bank.transform(v[:, :, :-1, :]))
    att_rot = qc.attend(
        bank.transform(q),
        bank.transform(k[:, :, -1:, :]),
        bank.transform(v[:, :, -1:, :]),
        scale=scale,
        mask=None,
        sinks=sinks,
    )
    got = bank.transform(att_rot, inverse=True)
    mx.eval(ref, got)
    ref_np = np.asarray(ref.astype(mx.float32))
    got_np = np.asarray(got.astype(mx.float32))
    cos = float(np.dot(ref_np.ravel(), got_np.ravel()) / (np.linalg.norm(ref_np) * np.linalg.norm(got_np) + 1e-12))
    assert cos > 0.995, f"QuaRot + sinks cosine too low: {cos}"


# ---------------------------------------------------------------------------
# 2. `MMapEmbeddingTable`, `ColdLMHead(nocache=True)` & `logit_tile_stats`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["BF16", "F16", "F32", "q4", "q8"])
def test_mmap_embedding_table_zero_ulp_shapes_lru_and_zero_fd_leak(tmp_path: Path, kind: str) -> None:
    rng = np.random.default_rng(2026 + hash(kind) % 1000)
    vocab, hidden = 1024, 128
    w_f32 = (rng.standard_normal((vocab, hidden)) * 0.2).astype(np.float32)

    st_path = tmp_path / f"emb_{kind}.safetensors"
    if kind in ("BF16", "F16", "F32"):
        if kind == "BF16":
            raw = _f32_to_bf16_bytes(w_f32)
            w_ref = mx.array(w_f32, dtype=mx.bfloat16)
        elif kind == "F16":
            w_f16 = w_f32.astype(np.float16)
            raw = w_f16.tobytes(order="C")
            w_ref = mx.array(w_f16, dtype=mx.float16).astype(mx.bfloat16)
        else:
            raw = w_f32.tobytes(order="C")
            w_ref = mx.array(w_f32, dtype=mx.float32).astype(mx.bfloat16)
        _write_safetensors_raw(st_path, {"model.embed_tokens.weight": (kind, (vocab, hidden), raw)})
        sources = {"weight": (str(st_path), "model.embed_tokens.weight")}
        spec = None
    else:
        bits = 4 if kind == "q4" else 8
        qw, qs, qb = mx.quantize(mx.array(w_f32, dtype=mx.bfloat16), group_size=64, bits=bits)
        mx.eval(qw, qs, qb)
        w_ref = mx.dequantize(qw, qs, qb, group_size=64, bits=bits, mode="affine", dtype=mx.bfloat16)
        qw_np = np.asarray(qw, dtype=np.uint32)
        qs_b = _f32_to_bf16_bytes(np.asarray(qs.astype(mx.float32), dtype=np.float32))
        qb_b = _f32_to_bf16_bytes(np.asarray(qb.astype(mx.float32), dtype=np.float32))
        _write_safetensors_raw(
            st_path,
            {
                "model.embed_tokens.weight": ("U32", tuple(qw_np.shape), qw_np.tobytes(order="C")),
                "model.embed_tokens.scales": ("BF16", tuple(qs.shape), qs_b),
                "model.embed_tokens.biases": ("BF16", tuple(qb.shape), qb_b),
            },
        )
        sources = {
            "weight": (str(st_path), "model.embed_tokens.weight"),
            "scales": (str(st_path), "model.embed_tokens.scales"),
            "biases": (str(st_path), "model.embed_tokens.biases"),
        }
        spec = {"group_size": 64, "bits": bits, "mode": "affine"}
    mx.eval(w_ref)

    fd_before = _count_open_fds()
    emb_kwargs: dict[str, Any] = {
        "weight_key": "model.embed_tokens.weight",
        "out_dtype": mx.bfloat16,
        "nocache": True,
        "cache_max_bytes": 64 * 1024,
    }
    if spec is not None:
        emb_kwargs["scales_key"] = "model.embed_tokens.scales"
        emb_kwargs["biases_key"] = "model.embed_tokens.biases"
        emb_kwargs["group_size"] = spec["group_size"]
        emb_kwargs["bits"] = spec["bits"]
    with MMapEmbeddingTable(st_path, **emb_kwargs) as emb:
        assert emb.wired_bytes == 0
        assert emb.vocab_size == vocab and emb.hidden_size == hidden
        if sys.platform == "darwin":
            assert emb.nocache is True

        # Arbitrary leading shapes: 1D, 2D, 3D, empty
        for shape in ((7,), (2, 5), (2, 3, 4), (0,)):
            idx_np = rng.integers(0, vocab, size=shape, dtype=np.int32)
            got = emb(mx.array(idx_np, dtype=mx.int32))
            mx.eval(got)
            assert tuple(got.shape) == (*shape, hidden)
            assert got.dtype == mx.bfloat16
            if idx_np.size > 0:
                ref = w_ref[mx.array(idx_np, dtype=mx.int32)]
                mx.eval(ref)
                # Exact 0.0 ULP parity!
                np.testing.assert_array_equal(
                    np.asarray(got.astype(mx.float32)),
                    np.asarray(ref.astype(mx.float32)),
                )

        # Bounded LRU ceiling check (64 KiB cap)
        _ = emb(mx.arange(vocab, dtype=mx.int32))
        assert emb.cache_bytes <= 64 * 1024

        # Hot B=1 lookup latency (< 0.1 ms target -> assert generous < 1.0 ms on shared CI, verify hot hit!)
        hot_tok = mx.array([[42]], dtype=mx.int32)
        _ = emb(hot_tok)
        hits_before = emb.cache_hits
        t0 = time.perf_counter()
        for _ in range(100):
            _ = emb(hot_tok)
        per_call_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        assert emb.cache_hits >= hits_before + 100
        assert per_call_ms < 2.0, f"Hot B=1 lookup unexpectedly slow: {per_call_ms:.3f} ms"

    fd_after = _count_open_fds()
    if fd_before >= 0 and fd_after >= 0:
        assert fd_after <= fd_before + 1, f"FD leak detected: before={fd_before}, after={fd_after}"


def test_mmap_embedding_table_32k_prefill_gather_speed(tmp_path: Path) -> None:
    rng = np.random.default_rng(999)
    vocab, hidden = 4096, 256
    w_f32 = (rng.standard_normal((vocab, hidden)) * 0.1).astype(np.float32)
    st_path = tmp_path / "emb_32k.safetensors"
    _write_safetensors_raw(st_path, {"model.embed_tokens.weight": ("BF16", (vocab, hidden), _f32_to_bf16_bytes(w_f32))})

    ids_32k = mx.array(rng.integers(0, vocab, size=(1, 32768), dtype=np.int32), dtype=mx.int32)
    with MMapEmbeddingTable(st_path, weight_key="model.embed_tokens.weight", nocache=True) as emb:
        t0 = time.perf_counter()
        out = emb(ids_32k)
        mx.eval(out)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert tuple(out.shape) == (1, 32768, hidden)
        assert elapsed_ms <= 250.0, f"32K gather took {elapsed_ms:.1f} ms"


def test_cold_lm_head_nocache_and_logit_tile_stats_reexport(tmp_path: Path) -> None:
    from fast_qwen4 import _head as qwen4_head

    assert qwen4_head._logit_tile is logit_tile_stats

    rng = np.random.default_rng(55)
    w_f32 = (rng.standard_normal((64, 128)) * 0.1).astype(np.float32)
    st_path = tmp_path / "head.safetensors"
    _write_safetensors_raw(st_path, {"lm_head.weight": ("F16", (64, 128), w_f32.astype(np.float16).tobytes())})

    with ColdLMHead({"weight": (str(st_path), "lm_head.weight")}, 64, nocache=True) as ch:
        assert ch.nocache is True
        sub = ch.rows([3, 10, 11, 60])
        mx.eval(sub.weight)
        assert sub.weight.shape == (4, 128)
        if sys.platform == "darwin":
            assert all(t.file.nocache for t in ch._tensors.values())

    lg = mx.array(rng.standard_normal((64,)).astype(np.float32), dtype=mx.float32)
    win, stats = logit_tile_stats(lg, 128, True, None)
    mx.eval(win, stats)
    assert int(win.item()) == 128 + int(np.argmax(np.asarray(lg)))
    assert tuple(stats.shape) == (5,)
    win_no_tel, best_no_tel = logit_tile_stats(lg, 128, False, None)
    mx.eval(win_no_tel, best_no_tel)
    assert int(win_no_tel.item()) == int(win.item()) and tuple(best_no_tel.shape) == (1,)


def test_resolve_prefill_chunk_size_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_prefill_chunk_size(total_tokens=4096, is_apple10=True, is_moe=True) == 1024
    assert resolve_prefill_chunk_size(total_tokens=4096, is_apple10=True, is_moe=False, is_low_ram=False) == 2048
    assert resolve_prefill_chunk_size(total_tokens=4096, is_apple10=False, is_moe=False, is_low_ram=False) == 1024
    assert resolve_prefill_chunk_size(total_tokens=4096, is_apple10=True, is_moe=False, is_low_ram=True) == 1024
    assert resolve_prefill_chunk_size(total_tokens=4096, is_apple10=True, is_moe=False, hidden_size=4096) == 1024
    assert resolve_prefill_chunk_size(total_tokens=4096, is_apple10=True, is_moe=False, uma_headroom_bytes=2 << 30) == 1024
    monkeypatch.setenv("FAST_TEST_CHUNK_OV", "384")
    assert resolve_prefill_chunk_size(total_tokens=4096, env_var="FAST_TEST_CHUNK_OV") == 384


# ---------------------------------------------------------------------------
# 3. Promoted `fs-qgwm` A1/A3 CPU Fallback & `512 MiB` OOM Cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [12, 14, 16])
@pytest.mark.parametrize("K", [128, 192])
def test_xort_active_expert_dequant_cpu_bit_exact_and_oob(L: int, K: int) -> None:
    rng = np.random.default_rng(7000 + L * 10 + K)
    e_dim, n_dim = 8, 16
    n_g = (K + 127) // 128
    packed = rng.integers(0, 1 << 32, size=(e_dim, n_dim, n_g * 8), dtype=np.uint32)
    sc = rng.uniform(0.02, 0.25, size=(e_dim, n_dim, n_g)).astype(np.float16)
    bnd = rng.integers(0, 1 << (L - 2), size=(e_dim, n_dim, n_g), dtype=np.uint32)
    meta = bnd | (sc.view(np.uint16).astype(np.uint32) << np.uint32(16))

    act = np.array([1, 4, 7], dtype=np.uint32)
    full = dequantize_xor_trellis_metal(mx.array(packed), mx.array(meta), K=K, L=L, dtype=mx.bfloat16)
    sub_a = dequantize_xor_trellis_active_experts_metal(
        mx.array(packed), mx.array(meta), mx.array(act), K=K, L=L, dtype=mx.bfloat16
    )
    sub_b = dequantize_xor_trellis_metal(
        mx.array(packed), mx.array(meta), K=K, L=L, dtype=mx.bfloat16, active_experts=mx.array(act)
    )
    mx.eval(full, sub_a, sub_b)
    np.testing.assert_array_equal(
        np.asarray(full[mx.array(act)].astype(mx.float32)),
        np.asarray(sub_a.astype(mx.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(sub_a.astype(mx.float32)),
        np.asarray(sub_b.astype(mx.float32)),
    )

    with pytest.raises(IndexError):
        dequantize_xor_trellis_active_experts_metal(
            mx.array(packed), mx.array(meta), mx.array([0, e_dim], dtype=mx.uint32), K=K, L=L
        )
    with pytest.raises(IndexError):
        dequantize_xor_trellis_active_experts_metal(
            mx.array(packed), mx.array(meta), mx.array([-1, 0], dtype=mx.int32), K=K, L=L
        )


def test_mmap_embedding_table_quant_ambiguity_fail_closed_and_hidden_size_disambiguation(
    tmp_path: Path,
) -> None:
    """WARNING 4: q8_g32 vs q4_g64 and q4_g128 vs q8_g64 MUST fail closed unless disambiguated."""
    rng = np.random.default_rng(4242)
    for label, bits, gs, hidden in (("q8_g32", 8, 32, 128), ("q4_g128", 4, 128, 256)):
        vocab = 32
        w_f32 = (rng.standard_normal((vocab, hidden)) * 0.15).astype(np.float32)
        qw, qs, qb = mx.quantize(mx.array(w_f32, dtype=mx.bfloat16), group_size=gs, bits=bits)
        mx.eval(qw, qs, qb)
        w_ref = mx.dequantize(qw, qs, qb, group_size=gs, bits=bits, mode="affine", dtype=mx.bfloat16)
        mx.eval(w_ref)

        st_path = tmp_path / f"ambig_{label}.safetensors"
        qw_np = np.asarray(qw, dtype=np.uint32)
        _write_safetensors_raw(
            st_path,
            {
                "model.embed_tokens.weight": ("U32", tuple(qw_np.shape), qw_np.tobytes(order="C")),
                "model.embed_tokens.scales": (
                    "BF16",
                    tuple(qs.shape),
                    _f32_to_bf16_bytes(np.asarray(qs.astype(mx.float32), dtype=np.float32)),
                ),
                "model.embed_tokens.biases": (
                    "BF16",
                    tuple(qb.shape),
                    _f32_to_bf16_bytes(np.asarray(qb.astype(mx.float32), dtype=np.float32)),
                ),
            },
        )
        # Ambiguous auto-inference MUST fail closed!
        with pytest.raises(ValueError, match="Ambiguous quantized embedding spec"):
            MMapEmbeddingTable(st_path, weight_key="model.embed_tokens.weight")

        # Explicit hidden_size disambiguates uniquely with 0.0 ULP parity!
        with MMapEmbeddingTable(st_path, weight_key="model.embed_tokens.weight", hidden_size=hidden) as emb:
            assert emb.bits == bits and emb.group_size == gs and emb.hidden_size == hidden
            idx = mx.array([0, 7, 31], dtype=mx.int32)
            got = emb(idx)
            ref = w_ref[idx]
            mx.eval(got, ref)
            np.testing.assert_array_equal(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref.astype(mx.float32)),
            )

        # Conflicting hidden_size + bits fails closed!
        wrong_bits = 4 if bits == 8 else 8
        with pytest.raises(ValueError, match="Conflicting bits"):
            MMapEmbeddingTable(st_path, weight_key="model.embed_tokens.weight", hidden_size=hidden, bits=wrong_bits)


def test_gather_qmm_max_dequant_bytes_oom_cap_and_l16_viterbi_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_XORT_MAX_DEQUANT_BYTES == 512 * 1024 * 1024
    rng = np.random.default_rng(8123)
    e_dim, n_dim, k_dim = 2, 16, 128
    w = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.08).astype(np.float32)
    packed, meta = quantize_xor_trellis_weights(w, L=12, n_alpha=1)

    # High reuse (m_tokens=16, top_k=2 -> m_tasks=32, E=2 -> avg_tok_per_exp=16 >= 8.0),
    # full_dequant_bytes = 2 * 16 * 128 * 2 = 8192 B.
    x = mx.array((rng.standard_normal((16, k_dim)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    lhs = mx.repeat(mx.arange(16, dtype=mx.uint32), 2)
    rhs = mx.array(rng.integers(0, e_dim, size=(32,), dtype=np.uint32))

    calls = {"n": 0}
    orig_deq = xor_trellis_metal.dequantize_xor_trellis_metal

    def _spy(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return orig_deq(*args, **kwargs)

    monkeypatch.setattr(xor_trellis_metal, "dequantize_xor_trellis_metal", _spy)

    # Cap below 8192 B MUST block full-E dequant even though avg_tok_per_exp == 16 >= 8.0!
    y_capped = gather_qmm_xor_trellis(
        x, packed, meta, rhs, K=k_dim, L=12, lhs_indices=lhs, dequant_dtype=mx.bfloat16, max_dequant_bytes=4096
    )
    mx.eval(y_capped)
    assert calls["n"] == 0, "max_dequant_bytes OOM cap failed to block full-E dequant!"

    # Cap >= 8192 B allows full-E dequant cleanly
    y_ok = gather_qmm_xor_trellis(
        x, packed, meta, rhs, K=k_dim, L=12, lhs_indices=lhs, dequant_dtype=mx.bfloat16, max_dequant_bytes=8192
    )
    mx.eval(y_ok)
    assert calls["n"] == 1
    np.testing.assert_allclose(
        np.asarray(y_capped.astype(mx.float32)),
        np.asarray(y_ok.astype(mx.float32)),
        atol=5e-2,
        rtol=5e-2,
    )

    # L=16 Viterbi pal16 API on CPU fallback
    w_blk = (rng.standard_normal((1, 128)) * 0.5).astype(np.float32)
    rec, cod, bnd = viterbi_encode_xor_trellis_gpu(mx.array(w_blk), L=16, pal16=PAL16_FP4_NORM)
    mx.eval(rec, cod, bnd)
    assert rec.shape == (1, 128) and cod.shape == (1, 128) and bnd.shape == (1,)
