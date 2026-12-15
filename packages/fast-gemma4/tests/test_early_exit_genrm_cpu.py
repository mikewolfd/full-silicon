"""Pure-CPU unit tests for `fs-sl07`:
- Strict KV-shared architecture gating (`EarlyExit14` on Gemma-4-E2B, `Early23` on Gemma-4-E4B;
  explicitly fenced out on Gemma-4-26B/31B with 0 KV-shared layers and Qwen3.5-4B hybrid GDN).
- Prompt/suffix boundary handling & `swa_cap >= l_sys + 16` guard (zero SWA ring wraparound).
- Algebraic exactness of `Q=1 keep_from_col=L-1` single-pass readout and shared-prefix EarlyExit
  scoring on synthetic tiny KV-shared transformer weights (both E2B-like `dw_mlp=True, n_kv=1` and
  E4B-like `dw_mlp=False, n_kv=2`, plus non-KV-shared bypass), strictly on `mx.cpu`.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_gemma4.model as model_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.model import (
    EARLY_EXIT_SWA_BOUNDARY_SLACK,
    EarlyExitSpec,
    FastGemma4Model,
    UnsupportedEarlyExitArchitectureError,
    _build_rope_inv_freq,
    _slice_kv_from_qkv,
    _slice_q_from_qkv,
    assert_supports_kv_shared_early_exit,
    compute_safe_early_exit_swa_cap,
    inspect_kv_shared_early_exit,
    validate_early_exit_swa_cap,
)


@pytest.fixture(autouse=True)
def _pin_mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Pure-CPU Reference Replacements for Metal Kernels (zero GPU dispatch)
# ---------------------------------------------------------------------------


def _apply_rope_cpu(x: mx.array, inv_freq: mx.array, positions: mx.array) -> mx.array:
    d_half = int(inv_freq.shape[0])
    x_f = x.astype(mx.float32)
    pos_f = positions.astype(mx.float32)
    if pos_f.ndim == 1:
        freqs = pos_f[None, :, None, None] * inv_freq[None, None, None, :]
    else:
        freqs = pos_f[:, :, None, None] * inv_freq[None, None, None, :]
    cos_t = mx.cos(freqs)
    sin_t = mx.sin(freqs)
    x1 = x_f[..., :d_half]
    x2 = x_f[..., d_half:]
    y1 = x1 * cos_t - x2 * sin_t
    y2 = x2 * cos_t + x1 * sin_t
    return mx.concatenate([y1, y2], axis=-1).astype(x.dtype)


def _ref_qkv_packed_norm_rope(
    qkv_raw: mx.array,
    w_qn: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    offset: mx.array | int,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
    n_kv: int | None = None,
    k_eq_v: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    b_sz, l_q, total_d = (int(v) for v in qkv_raw.shape)
    d = int(w_qn.shape[0])
    n_q_i = int(n_q)
    n_kv_i = int(n_kv) if n_kv is not None else (total_d - n_q_i * d) // (2 * d)
    is_keqv = (total_d == (n_q_i + n_kv_i) * d) if k_eq_v is None else bool(k_eq_v)
    q_end = n_q_i * d
    k_end = q_end + n_kv_i * d
    q = qkv_raw[:, :, :q_end].reshape(b_sz, l_q, n_q_i, d)
    k = qkv_raw[:, :, q_end:k_end].reshape(b_sz, l_q, n_kv_i, d)
    v = k if is_keqv else qkv_raw[:, :, k_end:].reshape(b_sz, l_q, n_kv_i, d)
    q_n = mx.fast.rms_norm(q, w_qn, eps)
    k_n = mx.fast.rms_norm(k, w_kn, eps)
    v_n = mx.fast.rms_norm(v, mx.ones((d,), dtype=v.dtype), eps)
    s0 = offset if isinstance(offset, int) else int(np.asarray(offset).reshape(-1)[0])
    pos = mx.arange(s0, s0 + l_q, dtype=mx.int32)
    return _apply_rope_cpu(q_n, inv_freq, pos), _apply_rope_cpu(k_n, inv_freq, pos), v_n


def _ref_qkv_packed_norm_rope_ragged(
    qkv_raw: mx.array,
    w_qn: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
    n_kv: int | None = None,
    k_eq_v: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    b_sz, l_q, total_d = (int(v) for v in qkv_raw.shape)
    d = int(w_qn.shape[0])
    n_q_i = int(n_q)
    n_kv_i = int(n_kv) if n_kv is not None else (total_d - n_q_i * d) // (2 * d)
    is_keqv = (total_d == (n_q_i + n_kv_i) * d) if k_eq_v is None else bool(k_eq_v)
    q_end = n_q_i * d
    k_end = q_end + n_kv_i * d
    q = qkv_raw[:, :, :q_end].reshape(b_sz, l_q, n_q_i, d)
    k = qkv_raw[:, :, q_end:k_end].reshape(b_sz, l_q, n_kv_i, d)
    v = k if is_keqv else qkv_raw[:, :, k_end:].reshape(b_sz, l_q, n_kv_i, d)
    q_n = mx.fast.rms_norm(q, w_qn, eps)
    k_n = mx.fast.rms_norm(k, w_kn, eps)
    v_n = mx.fast.rms_norm(v, mx.ones((d,), dtype=v.dtype), eps)
    pos = off_b[:, None] + mx.arange(l_q, dtype=mx.int32)[None, :]
    return _apply_rope_cpu(q_n, inv_freq, pos), _apply_rope_cpu(k_n, inv_freq, pos), v_n


def _ref_kv_only_norm_rope_ragged(
    kv_raw: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float = 1e-6,
    *,
    n_kv: int = 1,
    k_eq_v: bool | None = None,
) -> tuple[mx.array, mx.array]:
    b_sz, l_q, total_d = (int(v) for v in kv_raw.shape)
    d = int(w_kn.shape[0])
    n_kv_i = int(n_kv)
    is_keqv = (total_d == n_kv_i * d) if k_eq_v is None else bool(k_eq_v)
    k_end = n_kv_i * d
    k = kv_raw[:, :, :k_end].reshape(b_sz, l_q, n_kv_i, d)
    v = k if is_keqv else kv_raw[:, :, k_end:].reshape(b_sz, l_q, n_kv_i, d)
    k_n = mx.fast.rms_norm(k, w_kn, eps)
    v_n = mx.fast.rms_norm(v, mx.ones((d,), dtype=v.dtype), eps)
    pos = off_b[:, None] + mx.arange(l_q, dtype=mx.int32)[None, :]
    return _apply_rope_cpu(k_n, inv_freq, pos), v_n


def _ref_q_norm_rope_ragged(
    q_raw: mx.array,
    w_qn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
) -> mx.array:
    b_sz, l_q, _ = (int(v) for v in q_raw.shape)
    d = int(w_qn.shape[0])
    q_n = mx.fast.rms_norm(q_raw.reshape(b_sz, l_q, int(n_q), d), w_qn, eps)
    pos = off_b[:, None] + mx.arange(l_q, dtype=mx.int32)[None, :]
    return _apply_rope_cpu(q_n, inv_freq, pos)


def _ref_geglu_split(gu: mx.array) -> mx.array:
    half = int(gu.shape[-1]) // 2
    g = gu[..., :half].astype(mx.float32)
    u = gu[..., half:].astype(mx.float32)
    gelu = 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
    return (gelu * u).astype(gu.dtype)


def _ref_ple_geglu_indexed(gate: mx.array, pli: mx.array, layer_idx_mx: mx.array) -> mx.array:
    idx = int(np.asarray(layer_idx_mx).reshape(-1)[0])
    g = gate.astype(mx.float32)
    p = pli[:, :, idx, :].astype(mx.float32)
    gelu = 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
    return (gelu * p).astype(gate.dtype)


def _ref_norm_add_norm(
    h: mx.array,
    x: mx.array,
    w_post: mx.array,
    w_next: mx.array,
    eps: float = 1e-6,
    layer_scalar: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    h_new = h + mx.fast.rms_norm(x, w_post, eps)
    if layer_scalar is not None:
        h_new = h_new * layer_scalar
    return h_new, mx.fast.rms_norm(h_new, w_next, eps)


def _ref_res_rms_norm(
    h: mx.array,
    x: mx.array,
    w_post: mx.array,
    eps: float = 1e-6,
) -> mx.array:
    return h + mx.fast.rms_norm(x, w_post, eps)


def _ref_sdpa_prefix_ragged(
    q: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    k_doc: mx.array,
    v_doc: mx.array,
    off_b: mx.array,
    *,
    window_size: int = 0,
    doc_ring_cap: int = 0,
    meta: mx.array | None = None,
    **_kw: Any,
) -> mx.array:
    b_sz, l_q, n_q, d = (int(v) for v in q.shape)
    l_sys = int(meta[0].item()) if meta is not None else int(k_sys.shape[0])
    cap = int(k_doc.shape[1])
    offs = [int(v) for v in np.asarray(off_b).tolist()]
    outs: list[mx.array] = []
    for b in range(b_sz):
        off = offs[b]
        t_end = off + l_q
        t_start = max(0, off - window_size + 1) if window_size > 0 else 0
        ks_parts: list[mx.array] = []
        vs_parts: list[mx.array] = []
        if t_start < l_sys:
            ks_parts.append(k_sys[t_start:l_sys].transpose(1, 0, 2)[None])
            vs_parts.append(v_sys[t_start:l_sys].transpose(1, 0, 2)[None])
        p_lo = max(0, t_start - l_sys)
        p_hi = t_end - l_sys
        if p_hi > p_lo:
            if doc_ring_cap > 0:
                idx = mx.arange(p_lo, p_hi, dtype=mx.int32) & (cap - 1)
                kd = k_doc[b, idx].transpose(1, 0, 2)[None]
                vd = v_doc[b, idx].transpose(1, 0, 2)[None]
            else:
                kd = k_doc[b, p_lo:p_hi].transpose(1, 0, 2)[None]
                vd = v_doc[b, p_lo:p_hi].transpose(1, 0, 2)[None]
            ks_parts.append(kd)
            vs_parts.append(vd)
        kf = ks_parts[0] if len(ks_parts) == 1 else mx.concatenate(ks_parts, axis=2)
        vf = vs_parts[0] if len(vs_parts) == 1 else mx.concatenate(vs_parts, axis=2)
        q_b = q[b : b + 1].transpose(0, 2, 1, 3)
        att_b = mx.fast.scaled_dot_product_attention(q_b, kf, vf, scale=1.0, mask=None)
        outs.append(att_b.transpose(0, 2, 1, 3).reshape(1, l_q, n_q * d))
    return mx.concatenate(outs, axis=0)


@contextlib.contextmanager
def _cpu_patched_kernels():
    saved: dict[str, Any] = {}
    patches = {
        "fused_qkv_packed_norm_rope": _ref_qkv_packed_norm_rope,
        "fused_qkv_packed_norm_rope_ragged": _ref_qkv_packed_norm_rope_ragged,
        "fused_kv_only_norm_rope_ragged": _ref_kv_only_norm_rope_ragged,
        "fused_q_norm_rope_ragged": _ref_q_norm_rope_ragged,
        "fused_geglu_split": _ref_geglu_split,
        "fused_ple_geglu_indexed": _ref_ple_geglu_indexed,
        "fused_norm_add_norm": _ref_norm_add_norm,
        "fused_res_rms_norm": _ref_res_rms_norm,
        "mqa8_sdpa_prefix_ragged": _ref_sdpa_prefix_ragged,
    }
    for name, fn in patches.items():
        saved[name] = getattr(model_mod, name)
        setattr(model_mod, name, fn)
    try:
        yield
    finally:
        for name, orig in saved.items():
            setattr(model_mod, name, orig)


def _build_tiny_gemma4_model(
    *,
    seed: int = 20261214,
    num_kv_shared: int = 2,
    use_double_wide_mlp: bool = True,
    n_q_heads: int = 4,
    n_kv_heads: int = 1,
    vocab_size: int = 64,
    hidden_size: int = 32,
    ple_dim: int = 8,
    window_size: int = 16,
    act_dtype: mx.Dtype = mx.float32,
) -> FastGemma4Model:
    """Build a tiny deterministic FastGemma4Model (KV-shared E2B/E4B-like OR non-KV-shared 26B/31B-like)."""
    rng = np.random.default_rng(seed)

    def _lin(in_f: int, out_f: int) -> nn.Linear:
        mod = nn.Linear(in_f, out_f, bias=False)
        mod.weight = mx.array(
            (rng.standard_normal((out_f, in_f)) * (0.25 / np.sqrt(in_f))).astype(np.float32),
            dtype=act_dtype,
        )
        return mod

    def _norm(dim: int) -> mx.array:
        return mx.array((1.0 + 0.05 * rng.standard_normal((dim,))).astype(np.float32), dtype=act_dtype)

    swa_hd = 8
    full_hd = 16
    m = FastGemma4Model.__new__(FastGemma4Model)
    m.model_type = "gemma4_text"
    m.act_dtype = act_dtype
    m.eps = 1e-6
    m.softcap = 30.0
    m.use_mpp = False
    m._mpp_bf16_supported = False
    m._mpp_apple10_int8_enabled = False
    m.use_fused_softcap_argmax = False
    m.kv_i8 = False
    m.kv_i8_mode = "explicit"
    m.vec4_reduce = False
    m.vocab_size = vocab_size
    m.hidden_size = hidden_size
    m.intermediate_size = hidden_size * 2
    m.use_double_wide_mlp = bool(use_double_wide_mlp)
    m.ple_dim = ple_dim
    m.window_size = window_size
    m.n_q_heads = n_q_heads
    m.n_kv_heads = n_kv_heads
    m.swa_head_dim = swa_hd
    m.full_head_dim = full_hd

    if num_kv_shared > 0:
        m.num_layers = 5
        m.num_kv_shared = 2
        m.first_kv_shared = 3  # L0=SWA, L1=SWA, L2=FULL (split_idx=2), L3=SWA(shared->1), L4=FULL(shared->2)
        layer_specs = [
            (False, False, 0, swa_hd),
            (False, False, 1, swa_hd),
            (True, False, 2, full_hd),
            (False, True, 1, swa_hd),
            (True, True, 2, full_hd),
        ]
    else:
        m.num_layers = 4
        m.num_kv_shared = 0
        m.first_kv_shared = 4  # Non-KV-shared (26B/31B-like)
        layer_specs = [
            (False, False, 0, swa_hd),
            (False, False, 1, swa_hd),
            (True, False, 2, full_hd),
            (False, False, 3, swa_hd),
        ]

    m._n_early_pli_layers = max(0, m.first_kv_shared - 1)
    m._etpl_14_groups = 0
    m._etpl_14_wcols = 0
    m._ple_mmap_i8 = None
    m._ple_mmap_scales = None
    m.remapper = None
    m.new_to_old = np.arange(vocab_size, dtype=np.int32)
    m.old_to_new = np.arange(vocab_size, dtype=np.int32)
    m._layer_idx_mx = [mx.array([i], dtype=mx.int32) for i in range(m.num_layers)]

    emb = nn.Embedding(vocab_size, hidden_size)
    emb.weight = mx.array((rng.standard_normal((vocab_size, hidden_size)) * 0.25).astype(np.float32), dtype=act_dtype)
    m.embed_tokens = emb
    m.embed_scale = mx.array(hidden_size**0.5, dtype=act_dtype)
    m.final_norm_w = _norm(hidden_size)
    m.lm_head = _lin(hidden_size, vocab_size)
    m._full_lm_head = m.lm_head
    m.w_lm_bf16_pad = None

    if ple_dim > 0:
        tot_ple = m.num_layers * ple_dim
        etpl = nn.Embedding(vocab_size, tot_ple)
        etpl.weight = mx.array((rng.standard_normal((vocab_size, tot_ple)) * 0.2).astype(np.float32), dtype=act_dtype)
        m.embed_tokens_per_layer = etpl
        m.embed_tokens_per_layer_scale = mx.array(ple_dim**0.5, dtype=act_dtype)
        pmp = _lin(hidden_size, tot_ple)
        m.per_layer_model_projection = pmp
        m.per_layer_projection_scale = mx.array(hidden_size**-0.5, dtype=act_dtype)
        m.per_layer_projection_norm_w = _norm(ple_dim)
        m.per_layer_input_scale = mx.array(2.0**-0.5, dtype=act_dtype)
        n_early_dim = m._n_early_pli_layers * ple_dim
        pli14 = nn.Linear(hidden_size, n_early_dim, bias=False)
        pli14.weight = pmp.weight[:n_early_dim]
        m.pli_proj_14 = pli14
    else:
        m.embed_tokens_per_layer = None
        m.per_layer_model_projection = None
        m.pli_proj_14 = None

    inv_swa = _build_rope_inv_freq({"head_dim": swa_hd}, is_full=False)
    inv_full = _build_rope_inv_freq(
        {
            "global_head_dim": full_hd,
            "rope_parameters": {"full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25}},
        },
        is_full=True,
    )

    m.layer_types = ["full_attention" if sp[0] else "sliding_attention" for sp in layer_specs]
    m.swa_layers = [i for i in range(m.first_kv_shared) if not layer_specs[i][0]]
    m.full_layers = [i for i in range(m.first_kv_shared) if layer_specs[i][0]]

    w_ins = [_norm(hidden_size) for _ in range(m.num_layers)]
    layers: list[dict[str, Any]] = []
    for i, (is_full, is_shared, prev_kv, hd) in enumerate(layer_specs):
        q_dim = n_q_heads * hd
        kv_dim = 2 * n_kv_heads * hd
        qkv_proj = None if is_shared else _lin(hidden_size, q_dim + kv_dim)
        q_proj = _lin(hidden_size, q_dim) if is_shared else None
        kv_proj_only = _slice_kv_from_qkv(qkv_proj, q_dim) if (i == m.first_kv_shared - 1 and qkv_proj is not None) else None
        q_proj_split = _slice_q_from_qkv(qkv_proj, q_dim) if (i == m.first_kv_shared - 1 and qkv_proj is not None) else None
        eff_interm = m.intermediate_size * (2 if (is_shared and use_double_wide_mlp) else 1)
        layers.append(
            {
                "is_full": is_full,
                "is_shared": is_shared,
                "prev_kv": prev_kv,
                "head_dim": hd,
                "n_q_heads": n_q_heads,
                "n_kv_heads": n_kv_heads,
                "k_eq_v": False,
                "qkv_proj": qkv_proj,
                "q_proj": q_proj,
                "kv_proj_only": kv_proj_only,
                "q_proj_split": q_proj_split,
                "o_proj": _lin(q_dim, hidden_size),
                "gate_up_proj": _lin(hidden_size, eff_interm * 2),
                "down_proj": _lin(eff_interm, hidden_size),
                "ple_gate": _lin(hidden_size, ple_dim) if ple_dim > 0 else None,
                "ple_proj": _lin(ple_dim, hidden_size) if ple_dim > 0 else None,
                "w_post_ple": _norm(hidden_size) if ple_dim > 0 else None,
                "w_in": w_ins[i],
                "w_qn": _norm(hd),
                "w_kn": None if is_shared else _norm(hd),
                "w_post_attn": _norm(hidden_size),
                "w_pre_ff": _norm(hidden_size),
                "w_post_ff": _norm(hidden_size),
                "w_next_norm": w_ins[i + 1] if i + 1 < m.num_layers else m.final_norm_w,
                "layer_scalar": mx.array([0.95], dtype=act_dtype),
                "inv_freq": inv_full if is_full else inv_swa,
            }
        )
    m.layers = layers
    mx.eval(m.embed_tokens.weight, m.lm_head.weight, m.final_norm_w)
    return m


# ---------------------------------------------------------------------------
# 1. KV-Shared Architecture Gating Tests
# ---------------------------------------------------------------------------


def test_arch_gate_enables_only_kv_shared_gemma4_e2b_and_e4b(tmp_path: Path) -> None:
    e2b_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 35,
            "num_kv_shared_layers": 20,
            "use_double_wide_mlp": True,
            "layer_types": (["sliding_attention"] * 4 + ["full_attention"]) * 7,
        },
    }
    spec_e2b = inspect_kv_shared_early_exit(e2b_cfg, model_name="Gemma-4-E2B")
    assert isinstance(spec_e2b, EarlyExitSpec)
    assert spec_e2b.eligible is True
    assert spec_e2b.mode == "EarlyExit14"
    assert spec_e2b.exit_layer == 14
    assert spec_e2b.first_kv_shared == 15
    assert spec_e2b.num_layers == 35
    assert spec_e2b.num_kv_shared == 20
    assert spec_e2b.use_double_wide_mlp is True
    assert spec_e2b.est_prefix_ffn_speedup == pytest.approx(55.0 / 15.0, rel=1e-3)

    e4b_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 42,
            "num_kv_shared_layers": 18,
            "use_double_wide_mlp": False,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 7,
        },
    }
    spec_e4b = assert_supports_kv_shared_early_exit(e4b_cfg, model_name="Gemma-4-E4B")
    assert spec_e4b.eligible is True
    assert spec_e4b.mode == "Early23"
    assert spec_e4b.exit_layer == 23
    assert spec_e4b.first_kv_shared == 24
    assert spec_e4b.num_layers == 42
    assert spec_e4b.num_kv_shared == 18
    assert spec_e4b.use_double_wide_mlp is False
    assert spec_e4b.est_prefix_ffn_speedup == pytest.approx(1.75, rel=1e-4)

    # Also supports directory / config.json path loading
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(e4b_cfg), encoding="utf-8")
    assert inspect_kv_shared_early_exit(tmp_path).mode == "Early23"
    assert inspect_kv_shared_early_exit(cfg_file).exit_layer == 23


def test_arch_gate_rejects_gemma4_26b_31b_and_qwen35_hybrid_gdn() -> None:
    # Gemma-4-26B-A4B (0 KV-shared layers)
    cfg_26b = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 30,
            "num_kv_shared_layers": 0,
            "num_experts": 128,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
        },
    }
    spec_26b = inspect_kv_shared_early_exit(cfg_26b, model_name="Gemma-4-26B-A4B")
    assert spec_26b.eligible is False
    assert spec_26b.mode == "disabled"
    assert spec_26b.exit_layer is None
    with pytest.raises(UnsupportedEarlyExitArchitectureError, match="num_kv_shared_layers=0"):
        assert_supports_kv_shared_early_exit(cfg_26b, model_name="Gemma-4-26B-A4B")

    # Gemma-4-31B-Dense (0 KV-shared layers)
    cfg_31b = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 48,
            "num_kv_shared_layers": 0,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 8,
        },
    }
    spec_31b = inspect_kv_shared_early_exit(cfg_31b, model_name="Gemma-4-31B-Dense")
    assert spec_31b.eligible is False
    assert spec_31b.mode == "disabled"
    with pytest.raises(UnsupportedEarlyExitArchitectureError):
        assert_supports_kv_shared_early_exit(cfg_31b, model_name="Gemma-4-31B-Dense")

    # Qwen3.5-4B hybrid GDN (24 linear_attention + 8 full_attention, 0 KV-shared)
    q35_cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "num_hidden_layers": 32,
            "num_kv_shared_layers": 0,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        },
    }
    spec_q35 = inspect_kv_shared_early_exit(q35_cfg, model_name="Qwen3.5-4B")
    assert spec_q35.eligible is False
    assert spec_q35.mode == "disabled"
    assert len(spec_q35.incompatible_layers) == 24
    with pytest.raises(UnsupportedEarlyExitArchitectureError, match="recurrent/linear"):
        assert_supports_kv_shared_early_exit(q35_cfg, model_name="Qwen3.5-4B")

    # Adversarial hybrid config claiming num_kv_shared_layers > 0 MUST STILL be rejected
    bogus_hybrid = {
        "model_type": "gemma4",
        "text_config": {
            "num_hidden_layers": 32,
            "num_kv_shared_layers": 12,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        },
    }
    assert inspect_kv_shared_early_exit(bogus_hybrid).eligible is False

    # Pure-attention Qwen3 (non-Gemma4, 0 KV-shared)
    q3_cfg = {"model_type": "qwen3", "num_hidden_layers": 28, "num_kv_shared_layers": 0}
    assert inspect_kv_shared_early_exit(q3_cfg, model_name="Qwen3-4B").eligible is False

    # Missing model_type MUST fail closed on arbitrary config dicts & SimpleNamespace objects
    missing_mt_dict = {
        "num_hidden_layers": 35,
        "num_kv_shared_layers": 20,
        "layer_types": (["sliding_attention"] * 4 + ["full_attention"]) * 7,
    }
    spec_missing_dict = inspect_kv_shared_early_exit(missing_mt_dict, model_name="MissingMT")
    assert spec_missing_dict.eligible is False
    assert spec_missing_dict.mode == "disabled"
    with pytest.raises(UnsupportedEarlyExitArchitectureError, match="missing or not in allowed"):
        assert_supports_kv_shared_early_exit(missing_mt_dict, model_name="MissingMT")

    missing_mt_ns = SimpleNamespace(num_layers=35, num_kv_shared=20, first_kv_shared=15)
    assert inspect_kv_shared_early_exit(missing_mt_ns, model_name="MissingMTNS").eligible is False

    # Actual FastGemma4Model instance tolerates empty model_type, rejects foreign model_type & bad split layer
    tiny = _build_tiny_gemma4_model(seed=515, num_kv_shared=2, use_double_wide_mlp=True, window_size=16)
    tiny.model_type = ""
    assert inspect_kv_shared_early_exit(tiny).eligible is True
    tiny.model_type = "qwen3"
    assert inspect_kv_shared_early_exit(tiny).eligible is False
    tiny.model_type = "gemma4_text"
    tiny.layers[tiny.first_kv_shared - 1]["is_shared"] = True
    spec_bad_split = inspect_kv_shared_early_exit(tiny)
    assert spec_bad_split.eligible is False
    assert "is_shared=True" in spec_bad_split.reason


# ---------------------------------------------------------------------------
# 2. Prompt/Suffix Boundary & `swa_cap >= l_sys + 16` Wraparound Guard Tests
# ---------------------------------------------------------------------------


def test_swa_cap_boundary_guard_prevents_ring_wraparound() -> None:
    assert EARLY_EXIT_SWA_BOUNDARY_SLACK == 16

    # Exact power-of-2 & boundary transitions for window_size=512
    assert compute_safe_early_exit_swa_cap(512, l_sys=0, suffix_len=0) == 512
    assert compute_safe_early_exit_swa_cap(512, l_sys=496, suffix_len=32) == 512  # 496 + 16 == 512
    assert compute_safe_early_exit_swa_cap(512, l_sys=497, suffix_len=32) == 1024  # 497 + 16 == 513 -> 1024!
    assert compute_safe_early_exit_swa_cap(512, l_sys=1024, suffix_len=64) == 2048  # 1024 + 16 == 1040 -> 2048
    assert compute_safe_early_exit_swa_cap(512, l_sys=2048, suffix_len=64) == 4096  # 2048 + 16 == 2064 -> 4096
    assert compute_safe_early_exit_swa_cap(512, l_sys=0, suffix_len=1024) == 2048  # Q=1 L=1024 -> 2048

    # Validation checks
    assert validate_early_exit_swa_cap(1024, window_size=512, l_sys=497, suffix_len=64) == 1024
    with pytest.raises(ValueError, match="power of 2"):
        validate_early_exit_swa_cap(768, window_size=512, l_sys=256)
    with pytest.raises(ValueError, match="window_size"):
        validate_early_exit_swa_cap(256, window_size=512, l_sys=0)
    with pytest.raises(ValueError, match="l_sys \\+ 16"):
        validate_early_exit_swa_cap(512, window_size=512, l_sys=497)
    with pytest.raises(ValueError, match="suffix_len"):
        validate_early_exit_swa_cap(512, window_size=512, l_sys=100, suffix_len=600)


# ---------------------------------------------------------------------------
# 3. Algebraic Exactness on Synthetic Tiny KV-Shared Weights (CPU, Zero GPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant,dw_mlp,n_kv", [("e2b_like", True, 1), ("e4b_like", False, 2)])
@pytest.mark.parametrize("seq_len,chunk_sz", [(1, None), (12, None), (28, None), (28, 16)])
def test_q1_keep_from_col_single_pass_algebraic_exactness_cpu(
    variant: str,
    dw_mlp: bool,
    n_kv: int,
    seq_len: int,
    chunk_sz: int | None,
) -> None:
    """Prove `Q=1 keep_from_col=L-1` matches full-layer forward pass algebraically & skips upper layers on 0..L-2."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(
            seed=2026 + seq_len + n_kv,
            num_kv_shared=2,
            use_double_wide_mlp=dw_mlp,
            n_q_heads=4,
            n_kv_heads=n_kv,
            window_size=16,
            act_dtype=mx.float32,
        )
        assert model.early_exit_spec.eligible is True
        rng = np.random.default_rng(100 + seq_len + n_kv)
        seq = rng.integers(1, model.vocab_size, size=(seq_len,)).tolist()
        cand_ids = [2, 9, 17, 41, 59]

        # Spy on KV-shared upper layer q_proj token lengths + SWA cache cap
        shared_q_lens: list[int] = []
        orig_q_projs = {}
        for idx in range(model.first_kv_shared, model.num_layers):
            orig_mod = model.layers[idx]["q_proj"]
            orig_q_projs[idx] = orig_mod

            def _make_spy(mod_ref: Any):
                def _wrapped(x: mx.array) -> mx.array:
                    shared_q_lens.append(int(x.shape[1]))
                    return mod_ref(x)

                return _wrapped

            model.layers[idx]["q_proj"] = _make_spy(orig_mod)

        seen_swa_caps: list[int] = []
        orig_make_cache = model.make_batch_cache

        def _spy_make_cache(*args: Any, **kwargs: Any):
            seen_swa_caps.append(int(kwargs.get("swa_ring_cap", args[3] if len(args) > 3 else 0)))
            return orig_make_cache(*args, **kwargs)

        model.make_batch_cache = _spy_make_cache  # type: ignore[method-assign]
        try:
            h_ee, lg_ee = model.forward_single_pass_readout(
                seq,
                use_early_exit="require",
                return_logits=True,
                return_hidden=True,
                chunk_sz=chunk_sz,
            )
            # Every single call into KV-shared upper layers MUST have seen ONLY 1 token (col L-1)!
            assert shared_q_lens == [1] * model.num_kv_shared, (
                f"{variant} L={seq_len}: upper KV-shared layers saw {shared_q_lens}, expected [1]*{model.num_kv_shared}"
            )
            assert all(cap >= max(model.window_size, seq_len + 16) for cap in seen_swa_caps)

            # Candidate O(K) slicing must bypass _apply_lm_head and match full logits at 0.0 diff!
            lm_calls: list[int] = []
            orig_lm = model._apply_lm_head

            def _spy_lm(x_in: mx.array, apply_softcap: bool = True) -> mx.array:
                lm_calls.append(1)
                return orig_lm(x_in, apply_softcap=apply_softcap)

            model._apply_lm_head = _spy_lm  # type: ignore[method-assign]
            try:
                lg_cand = model.forward_single_pass_readout(
                    seq,
                    candidate_ids=cand_ids,
                    use_early_exit="require",
                    chunk_sz=chunk_sz,
                )
            finally:
                model._apply_lm_head = orig_lm  # type: ignore[method-assign]
            assert lm_calls == []
        finally:
            model.make_batch_cache = orig_make_cache  # type: ignore[method-assign]
            for idx, orig_mod in orig_q_projs.items():
                model.layers[idx]["q_proj"] = orig_mod

        # Full-layer ground truth (NO EarlyExit!)
        h_ref, lg_ref = model.forward_single_pass_readout(
            seq,
            use_early_exit="off",
            return_logits=True,
            return_hidden=True,
            chunk_sz=None,
        )
        mx.eval(h_ee, lg_ee, lg_cand, h_ref, lg_ref)
        h_diff = float(mx.max(mx.abs(h_ee - h_ref)).item())
        lg_diff = float(mx.max(mx.abs(lg_ee - lg_ref)).item())
        cand_ref = mx.take(lg_ref, mx.array(cand_ids, dtype=mx.int32), axis=-1)
        cand_diff = float(mx.max(mx.abs(lg_cand - cand_ref)).item())

        assert h_diff <= 1e-4, f"{variant} L={seq_len} chunk={chunk_sz}: hidden diff={h_diff}"
        assert lg_diff <= 1e-4, f"{variant} L={seq_len} chunk={chunk_sz}: logit diff={lg_diff}"
        assert cand_diff <= 1e-4, f"{variant} L={seq_len} chunk={chunk_sz}: cand logit diff={cand_diff}"


@pytest.mark.parametrize("dw_mlp,n_kv", [(True, 1), (False, 2)])
def test_shared_prefix_early_exit_exact_parity_and_boundary_handling_cpu(dw_mlp: bool, n_kv: int) -> None:
    """Verify shared-prefix EarlyExit matches TRUE full-layer shared-prefix AND no-share, with `swa_cap >= l_sys + 16`."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(
            seed=9001 + n_kv,
            num_kv_shared=2,
            use_double_wide_mlp=dw_mlp,
            n_q_heads=4,
            n_kv_heads=n_kv,
            window_size=16,
            act_dtype=mx.float32,
        )
        rng = np.random.default_rng(77 + n_kv)
        # Prefix longer than window_size (l_sys=24 > window_size=16) -> requires swa_cap >= 40 -> 64!
        prefix_ids = rng.integers(1, model.vocab_size, size=(24,)).tolist()
        suffix_list = [
            rng.integers(1, model.vocab_size, size=(1,)).tolist(),
            rng.integers(1, model.vocab_size, size=(7,)).tolist(),
            rng.integers(1, model.vocab_size, size=(19,)).tolist(),
            rng.integers(1, model.vocab_size, size=(22,)).tolist(),
        ]
        cand_ids = [3, 11, 25, 48]

        seen_swa_caps: list[tuple[int, int]] = []
        orig_make_cache = model.make_batch_cache

        def _spy_make_cache(*args: Any, **kwargs: Any):
            bs = int(kwargs.get("batch_size", args[1] if len(args) > 1 else 0))
            cap = int(kwargs.get("swa_ring_cap", args[3] if len(args) > 3 else 0))
            seen_swa_caps.append((bs, cap))
            return orig_make_cache(*args, **kwargs)

        model.make_batch_cache = _spy_make_cache  # type: ignore[method-assign]
        try:
            lg_ee, pkv = model.score_shared_prefix_early_exit(
                prefix_ids,
                suffix_list,
                candidate_ids=cand_ids,
                use_early_exit="require",
                return_prefix_kv=True,
                chunk_sz=16,
            )
            # Reusing pkv must produce bit-exact identical logits
            lg_ee_reuse = model.score_shared_prefix_early_exit(
                prefix_ids,
                suffix_list,
                candidate_ids=cand_ids,
                prefix_kv=pkv,
                use_early_exit="require",
                chunk_sz=16,
            )
            # TRUE full-layer shared-prefix baseline (allocates p_cache at B=1 with prefix_swa_cap >= l_sys + 16)
            lg_full_shared = model.score_shared_prefix_early_exit(
                prefix_ids,
                suffix_list,
                candidate_ids=cand_ids,
                use_early_exit="off",
                chunk_sz=16,
            )
        finally:
            model.make_batch_cache = orig_make_cache  # type: ignore[method-assign]

        max_s = max(len(s) for s in suffix_list)
        expected_p_cap = compute_safe_early_exit_swa_cap(model.window_size, l_sys=len(prefix_ids), suffix_len=0)
        expected_s_cap = compute_safe_early_exit_swa_cap(model.window_size, l_sys=0, suffix_len=max_s)
        p_caps = [cap for bs, cap in seen_swa_caps if bs == 1]
        b_caps = [cap for bs, cap in seen_swa_caps if bs == len(suffix_list)]
        assert p_caps and all(cap == expected_p_cap and cap >= len(prefix_ids) + 16 for cap in p_caps)
        assert b_caps and all(cap == expected_s_cap and cap >= max(model.window_size, max_s + 16) for cap in b_caps)
        # Independent no-share full-layer baseline
        lg_noshare = mx.concatenate(
            [
                model.forward_single_pass_readout(
                    prefix_ids + suf,
                    candidate_ids=cand_ids,
                    use_early_exit="off",
                    chunk_sz=None,
                )
                for suf in suffix_list
            ],
            axis=0,
        )
        mx.eval(lg_ee, lg_ee_reuse, lg_full_shared, lg_noshare)
        assert float(mx.max(mx.abs(lg_ee - lg_ee_reuse)).item()) == 0.0
        assert float(mx.max(mx.abs(lg_ee - lg_full_shared)).item()) <= 1e-4
        assert float(mx.max(mx.abs(lg_ee - lg_noshare)).item()) <= 1e-4

        # Prompt/suffix boundary: empty suffix shifts 1 boundary token from prefix preserving exact logits!
        lg_empty_suf = model.score_shared_prefix_early_exit(
            prefix_ids + suffix_list[0],
            [[], suffix_list[1]],
            candidate_ids=cand_ids,
            use_early_exit="require",
            chunk_sz=16,
        )
        lg_ref_pair = mx.concatenate(
            [
                model.forward_single_pass_readout(prefix_ids + suffix_list[0], candidate_ids=cand_ids, use_early_exit="off", chunk_sz=None),
                model.forward_single_pass_readout(prefix_ids + suffix_list[0] + suffix_list[1], candidate_ids=cand_ids, use_early_exit="off", chunk_sz=None),
            ],
            axis=0,
        )
        mx.eval(lg_empty_suf, lg_ref_pair)
        assert float(mx.max(mx.abs(lg_empty_suf - lg_ref_pair)).item()) <= 1e-4

        with pytest.raises(ValueError, match="at least 1 token"):
            model.score_shared_prefix_early_exit([], [[]], use_early_exit="require")
        with pytest.raises(ValueError, match="at least 1 token"):
            model.score_shared_prefix_early_exit(prefix_ids, [[]], prefix_kv=pkv, use_early_exit="require")


def test_non_kv_shared_gemma4_rejects_require_and_bypasses_cleanly_in_auto_cpu() -> None:
    """Non-KV-shared Gemma-4 (26B/31B-like, num_kv_shared=0) MUST fail closed on require and bypass cleanly on auto."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(seed=404, num_kv_shared=0, use_double_wide_mlp=False, window_size=16)
        assert model.early_exit_spec.eligible is False
        assert model.early_exit_spec.mode == "disabled"

        seq = [1, 4, 7, 12, 19, 25, 33, 40]
        with pytest.raises(UnsupportedEarlyExitArchitectureError):
            model.forward_single_pass_readout(seq, use_early_exit="require")
        with pytest.raises(UnsupportedEarlyExitArchitectureError):
            model.score_shared_prefix_early_exit(seq[:4], [seq[4:]], use_early_exit="require")

        # In auto mode, cleanly runs full layers matching use_early_exit="off" bit-for-bit
        lg_auto = model.forward_single_pass_readout(seq, candidate_ids=[2, 5, 9], use_early_exit="auto", chunk_sz=None)
        lg_off = model.forward_single_pass_readout(seq, candidate_ids=[2, 5, 9], use_early_exit="off", chunk_sz=None)
        mx.eval(lg_auto, lg_off)
        assert float(mx.max(mx.abs(lg_auto - lg_off)).item()) == 0.0

        lg_sp_auto = model.score_shared_prefix_early_exit(
            seq[:4], [seq[4:], [2, 3]], candidate_ids=[2, 5, 9], use_early_exit="auto"
        )
        lg_sp_off = model.score_shared_prefix_early_exit(
            seq[:4], [seq[4:], [2, 3]], candidate_ids=[2, 5, 9], use_early_exit="off"
        )
        mx.eval(lg_sp_auto, lg_sp_off)
        assert float(mx.max(mx.abs(lg_sp_auto - lg_sp_off)).item()) == 0.0


def test_engine_score_next_token_logprobs_and_single_pass_readout_cpu() -> None:
    """Verify FastGemma4Engine.score_next_token_logprobs & score_single_pass_readout end-to-end on CPU."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(seed=1337, num_kv_shared=2, use_double_wide_mlp=True, window_size=16)
        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = model
        eng._gpu_lock = threading.Lock()
        eng.tokenizer = SimpleNamespace(
            bos_token_id=2,
            encode=lambda text, add_special_tokens=False: [1 + (ord(c) % 60) for c in str(text)[:8]] or [2],
        )

        assert eng.early_exit_spec.eligible is True
        prefix = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50, 53]
        full_seqs = [
            prefix + [3, 6, 9],
            prefix + [4, 7, 10, 13],
            prefix + [12],
            prefix + [15, 18, 21, 24, 27],
        ]
        cand_groups = [[10, 11], [20, 21]]

        # Batch Q=4 (batch_size=2 exercises cross-wave prefix KV caching!)
        probs_ee = eng.score_next_token_logprobs(full_seqs, cand_groups, batch_size=2, use_early_exit="require")
        probs_off = eng.score_next_token_logprobs(full_seqs, cand_groups, batch_size=2, use_early_exit="off")
        # Singleton Q=1 exercises forward_single_pass_readout (keep_from_col=L-1)
        probs_q1 = eng.score_next_token_logprobs([full_seqs[0]], cand_groups, batch_size=1, use_early_exit="require")

        assert len(probs_ee) == 4
        for row_ee, row_off in zip(probs_ee, probs_off, strict=True):
            assert sum(row_ee) == pytest.approx(1.0, abs=1e-9)
            assert np.allclose(row_ee, row_off, atol=1e-4)
        assert np.allclose(probs_q1[0], probs_off[0], atol=1e-4)

        # Explicit shared-prefix questions API
        sp_res = eng.score_shared_prefix_questions(
            prefix,
            [[3, 6, 9], [4, 7, 10, 13]],
            option_token_groups=cand_groups,
            batch_size=2,
            use_early_exit="require",
        )
        assert sp_res["early_exit"].eligible is True
        assert sp_res["prefix_len"] == len(prefix)
        assert sp_res["swa_cap"] >= len(prefix) + 16
        assert np.allclose(sp_res["probs"], probs_off[:2], atol=1e-4)

        # Direct Q=1 single-pass readout helper (for LocalLLMClassifier / suffix-trie / prefill router)
        sp_lg = eng.score_single_pass_readout(full_seqs[1], candidate_ids=[10, 11, 20, 21], use_early_exit="require")
        ref_lg = eng.score_single_pass_readout(full_seqs[1], candidate_ids=[10, 11, 20, 21], use_early_exit="off")
        mx.eval(sp_lg, ref_lg)
        assert float(mx.max(mx.abs(sp_lg - ref_lg)).item()) <= 1e-4


@pytest.mark.parametrize("dw_mlp,n_kv", [(True, 1), (False, 2)])
def test_decoupled_b_cache_swa_ring_cap_long_prefix_exact_parity_cpu(dw_mlp: bool, n_kv: int) -> None:
    """Prove `b_cache` private `swa_ring_cap < l_sys` (`l_sys=128, max_s=22, win=32 -> p_cap=256, b_cap=64`) is exact."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(
            seed=202615 + n_kv,
            num_kv_shared=2,
            use_double_wide_mlp=dw_mlp,
            n_q_heads=4,
            n_kv_heads=n_kv,
            window_size=32,
            act_dtype=mx.float32,
        )
        rng = np.random.default_rng(128 + n_kv)
        prefix_ids = rng.integers(1, model.vocab_size, size=(128,)).tolist()
        suffix_list = [
            rng.integers(1, model.vocab_size, size=(1,)).tolist(),
            rng.integers(1, model.vocab_size, size=(9,)).tolist(),
            rng.integers(1, model.vocab_size, size=(17,)).tolist(),
            rng.integers(1, model.vocab_size, size=(22,)).tolist(),
        ]
        cand_ids = [2, 11, 27, 51]

        seen_caps: list[tuple[int, int]] = []
        orig_make_cache = model.make_batch_cache

        def _spy_make_cache(*args: Any, **kwargs: Any):
            bs = int(kwargs.get("batch_size", args[1] if len(args) > 1 else 0))
            cap = int(kwargs.get("swa_ring_cap", args[3] if len(args) > 3 else 0))
            seen_caps.append((bs, cap))
            return orig_make_cache(*args, **kwargs)

        model.make_batch_cache = _spy_make_cache  # type: ignore[method-assign]
        try:
            lg_ee = model.score_shared_prefix_early_exit(
                prefix_ids,
                suffix_list,
                candidate_ids=cand_ids,
                use_early_exit="require",
                chunk_sz=16,
            )
            lg_off_shared = model.score_shared_prefix_early_exit(
                prefix_ids,
                suffix_list,
                candidate_ids=cand_ids,
                use_early_exit="off",
                chunk_sz=16,
            )
        finally:
            model.make_batch_cache = orig_make_cache  # type: ignore[method-assign]

        # p_cache (B=1) MUST stay at 256 (>= 128+16); b_cache (B=4) MUST decouple to 64 (< l_sys=128)!
        assert (4, 64) in seen_caps
        assert (1, 256) in seen_caps

        lg_noshare = mx.concatenate(
            [
                model.forward_single_pass_readout(
                    prefix_ids + s,
                    candidate_ids=cand_ids,
                    use_early_exit="off",
                    chunk_sz=None,
                )
                for s in suffix_list
            ],
            axis=0,
        )
        mx.eval(lg_ee, lg_off_shared, lg_noshare)
        assert float(mx.max(mx.abs(lg_ee - lg_off_shared)).item()) <= 1e-4
        assert float(mx.max(mx.abs(lg_ee - lg_noshare)).item()) <= 1e-4

        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = model
        eng._gpu_lock = threading.Lock()
        eng.tokenizer = SimpleNamespace(bos_token_id=2)
        sp_res = eng.score_shared_prefix_questions(
            prefix_ids,
            suffix_list,
            candidate_ids=cand_ids,
            batch_size=2,
            use_early_exit="require",
        )
        assert sp_res["swa_cap"] == 256
        assert sp_res["prefix_swa_cap"] == 256
        assert sp_res["suffix_swa_cap"] == 64
        assert np.allclose(sp_res["logits"], np.asarray(lg_noshare, dtype=np.float32), atol=1e-4)


def test_multi_wave_empty_suffix_and_prefix_kv_l_sys_validation_cpu() -> None:
    """Verify multi-wave empty-suffix normalization (Wave 0, Wave 1, singleton Wave 2) & `prefix_kv` l_sys validation."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(seed=4242, num_kv_shared=2, use_double_wide_mlp=True, window_size=16)
        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = model
        eng._gpu_lock = threading.Lock()
        eng.tokenizer = SimpleNamespace(bos_token_id=2)

        rng = np.random.default_rng(4242)
        prefix_ids = rng.integers(1, model.vocab_size, size=(18,)).tolist()
        cand_groups = [[5, 6], [15, 16]]
        cand_ids = [5, 6, 15, 16]

        cases = [
            # Empty in Wave 0
            [[], [3, 6], [9, 12, 15], [21]],
            # Empty in Wave 1 (previously crashed when Wave 0 already cached full prefix_kv!)
            [[3, 6], [9, 12], [], [21, 24]],
            # Empty in trailing singleton Wave 2
            [[3, 6], [9, 12], [15], [18, 21], []],
        ]
        for suf_case in cases:
            sp_res = eng.score_shared_prefix_questions(
                prefix_ids,
                suf_case,
                option_token_groups=cand_groups,
                batch_size=2,
                use_early_exit="require",
            )
            assert sp_res["prefix_len"] == len(prefix_ids) - 1
            ref_lg = mx.concatenate(
                [
                    model.forward_single_pass_readout(
                        prefix_ids + s,
                        candidate_ids=cand_ids,
                        use_early_exit="off",
                        chunk_sz=None,
                    )
                    for s in suf_case
                ],
                axis=0,
            )
            mx.eval(ref_lg)
            assert np.allclose(sp_res["logits"], np.asarray(ref_lg, dtype=np.float32), atol=1e-4)

        # prefix_kv l_sys mismatch MUST fail closed when non-empty prefix_ids does not match prefix_kv["l_sys"]
        _, pkv = model.score_shared_prefix_early_exit(
            prefix_ids,
            [[3, 6]],
            candidate_ids=cand_ids,
            use_early_exit="require",
            return_prefix_kv=True,
        )
        with pytest.raises(ValueError, match="prefix_ids length"):
            model.score_shared_prefix_early_exit(
                prefix_ids[:-1],
                [[3, 6]],
                candidate_ids=cand_ids,
                prefix_kv=pkv,
                use_early_exit="require",
            )
        with pytest.raises(ValueError, match="non-negative"):
            bad_neg = {**pkv, "l_sys": -1}
            model.score_shared_prefix_early_exit([], [[3, 6]], prefix_kv=bad_neg, use_early_exit="require")
        with pytest.raises(ValueError, match="layer count"):
            bad_v = {**pkv, "v_sys": pkv["v_sys"][:-1]}
            model.score_shared_prefix_early_exit([], [[3, 6]], prefix_kv=bad_v, use_early_exit="require")

        # Empty prefix_ids with valid prefix_kv succeeds and matches exact-length prefix_ids bit-for-bit
        lg_empty_p = model.score_shared_prefix_early_exit(
            [], [[3, 6]], candidate_ids=cand_ids, prefix_kv=pkv, use_early_exit="require"
        )
        lg_match_p = model.score_shared_prefix_early_exit(
            prefix_ids, [[3, 6]], candidate_ids=cand_ids, prefix_kv=pkv, use_early_exit="require"
        )
        mx.eval(lg_empty_p, lg_match_p)
        assert float(mx.max(mx.abs(lg_empty_p - lg_match_p)).item()) == 0.0


def test_prefill_suffix_batch_forwards_chunk_sz_and_executes_multichunk_cpu() -> None:
    """Verify `chunk_sz` is forwarded through `prefill_suffix_batch` and actually runs multi-chunk under `eff_early=True`."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(seed=31337, num_kv_shared=2, use_double_wide_mlp=True, window_size=16)
        rng = np.random.default_rng(31337)
        prefix_ids = rng.integers(1, model.vocab_size, size=(20,)).tolist()
        suffix_list = [
            rng.integers(1, model.vocab_size, size=(22,)).tolist(),
            rng.integers(1, model.vocab_size, size=(19,)).tolist(),
        ]
        cand_ids = [1, 7, 19, 44]

        seen_chunk_szs: list[int] = []
        l0_qkv_lens: list[int] = []
        orig_early_group = model._prefill_early14_group
        orig_l0_qkv = model.layers[0]["qkv_proj"]

        def _spy_early_group(*args: Any, **kwargs: Any):
            seen_chunk_szs.append(int(kwargs.get("chunk_sz", -1)))
            return orig_early_group(*args, **kwargs)

        def _spy_l0_qkv(x: mx.array) -> mx.array:
            l0_qkv_lens.append(int(x.shape[1]))
            return orig_l0_qkv(x)

        model._prefill_early14_group = _spy_early_group  # type: ignore[method-assign]
        try:
            pkv = model.prefill_prefix(prefix_ids, chunk_sz=16)
            model.layers[0]["qkv_proj"] = _spy_l0_qkv
            lg_chunked = model.score_shared_prefix_early_exit(
                prefix_ids,
                suffix_list,
                candidate_ids=cand_ids,
                prefix_kv=pkv,
                use_early_exit="require",
                chunk_sz=16,
            )
        finally:
            model._prefill_early14_group = orig_early_group  # type: ignore[method-assign]
            model.layers[0]["qkv_proj"] = orig_l0_qkv

        assert seen_chunk_szs == [16]
        # max_s=22 with chunk_sz=16 MUST split into >= 2 chunks (16 + 6 or 16 + 5 + 1) — never a single 22-token call!
        assert len(l0_qkv_lens) >= 2
        assert max(l0_qkv_lens) <= 16

        lg_ref = model.score_shared_prefix_early_exit(
            prefix_ids,
            suffix_list,
            candidate_ids=cand_ids,
            prefix_kv=pkv,
            use_early_exit="require",
            chunk_sz=256,
        )
        mx.eval(lg_chunked, lg_ref)
        assert float(mx.max(mx.abs(lg_chunked - lg_ref)).item()) <= 1e-4


def test_engine_multi_wave_prefix_kv_cache_reuse_including_trailing_singleton_cpu() -> None:
    """Verify `score_next_token_logprobs` reuses `cached_pkv` on Wave 1 AND trailing singleton Wave 2 (`n=5, bs=2`)."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(seed=5555, num_kv_shared=2, use_double_wide_mlp=True, window_size=16)
        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = model
        eng._gpu_lock = threading.Lock()
        eng.tokenizer = SimpleNamespace(bos_token_id=2)

        prefix = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50, 53, 56, 59]
        # Wave 0 coincidentally shares 4 extra tokens [9, 9, 9, 9]; Wave 1 and singleton Wave 2 diverge after `prefix`.
        full_seqs = [
            prefix + [9, 9, 9, 9, 3, 6],
            prefix + [9, 9, 9, 9, 4, 7, 10],
            prefix + [12, 13],
            prefix + [15, 18, 21],
            prefix + [25, 28, 31, 34],  # Trailing singleton Wave 2!
        ]
        cand_groups = [[10, 11], [20, 21]]

        probs_off = eng.score_next_token_logprobs(full_seqs, cand_groups, batch_size=2, use_early_exit="off")

        for sp_len in (None, len(prefix)):
            nonempty_prefix_calls: list[int] = []
            orig_prefill_prefix = model.prefill_prefix

            def _spy_prefill_prefix(p_ids: list[int], *args: Any, **kwargs: Any):
                if p_ids:
                    nonempty_prefix_calls.append(len(p_ids))
                return orig_prefill_prefix(p_ids, *args, **kwargs)

            model.prefill_prefix = _spy_prefill_prefix  # type: ignore[method-assign]
            try:
                probs_ee = eng.score_next_token_logprobs(
                    full_seqs,
                    cand_groups,
                    batch_size=2,
                    use_early_exit="require",
                    shared_prefix_len=sp_len,
                )
            finally:
                model.prefill_prefix = orig_prefill_prefix  # type: ignore[method-assign]

            # Prefix MUST be prefilled ONCE in Wave 0 and reused across Wave 1 + trailing singleton Wave 2!
            assert nonempty_prefix_calls == [len(prefix)], f"sp_len={sp_len}: got calls={nonempty_prefix_calls}"
            assert np.allclose(probs_ee, probs_off, atol=1e-4)


def test_project_readout_logits_honors_full_vocab_when_remapper_active_cpu() -> None:
    """Verify `_project_readout_logits` routes `candidate_ids=None, full_vocab=True` via `compute_full_vocab_logits_1d`."""
    with _cpu_patched_kernels():
        model = _build_tiny_gemma4_model(seed=6666, num_kv_shared=2, use_double_wide_mlp=True, vocab_size=64, window_size=16)
        # Simulate vocab-remapped compact active lm_head (16 rows) alongside 64-row _full_lm_head
        active_head = nn.Linear(model.hidden_size, 16, bias=False)
        active_head.weight = model._full_lm_head.weight[:16]
        model.lm_head = active_head
        model.remapper = SimpleNamespace(active=True)

        full_calls: list[int] = []
        orig_full_1d = model.compute_full_vocab_logits_1d

        def _spy_full_1d(x_row: mx.array, *, apply_softcap: bool = True) -> np.ndarray:
            full_calls.append(1)
            return orig_full_1d(x_row, apply_softcap=apply_softcap)

        model.compute_full_vocab_logits_1d = _spy_full_1d  # type: ignore[method-assign]
        try:
            seq = [2, 5, 11, 17, 23, 31]
            lg_full = model.forward_single_pass_readout(
                seq, candidate_ids=None, full_vocab=True, use_early_exit="require"
            )
            lg_active = model.forward_single_pass_readout(
                seq, candidate_ids=None, full_vocab=False, use_early_exit="require"
            )
        finally:
            model.compute_full_vocab_logits_1d = orig_full_1d  # type: ignore[method-assign]

        mx.eval(lg_full, lg_active)
        assert full_calls == [1]
        assert lg_full.shape == (1, 64)
        assert lg_active.shape == (1, 16)
        assert float(mx.max(mx.abs(lg_full[:, :16] - lg_active)).item()) <= 1e-4
