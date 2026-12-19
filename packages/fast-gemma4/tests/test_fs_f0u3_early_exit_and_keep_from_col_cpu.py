"""Pure-CPU regression tests for `fs-f0u3` Part B1 (`fast-gemma4`).

Verifies:
1. `FastGemma4Model.forward_step_ragged(..., allow_early_exit=False)` NEVER invokes
   `forward_early14_ragged` when `step_len < L_q` and `c_end <= keep_from_col`, runs
   full layers across discarded prefix chunks, returns exact `[B, L_q - keep_from_col, ...]`
   outputs and `cache["_last_x_in"]`, updates KV/SWA caches identically, and achieves 0.0 ULP
   parity against unchunked (`step_len == L_q`) and `L_q=1` sequential execution.
2. Positive control (`allow_early_exit=True` on eligible KV-shared models) still takes the
   `forward_early14_ragged` fast path for prefix chunks (`c_end <= keep_from_col`), while
   ineligible architectures (`num_kv_shared == 0`, missing `kv_proj_only`/`q_proj_split`, or
   missing `pli_proj_14` when `ple_dim > 0`) NEVER invoke `forward_early14_ragged` and fall
   back cleanly with 0.0 ULP parity.
3. Boolean (`True`, `False`, `np.bool_`) and non-integer (`float`, `str`, `None`) `keep_from_col`
   values raise `ValueError` without mutating cache across ALL guarded `fast-gemma4` entrypoints
   (`forward_step_ragged`, `forward_step_slot`, `forward_verify_mtp_slot`), while valid Python
   `int` and `np.integer` (`np.int64`, `np.int32`) values succeed identically.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_gemma4.model as fg4_model
from fast_gemma4.model import FastGemma4Model


@pytest.fixture(autouse=True)
def _pin_mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# =============================================================================
# Pure-CPU Reference Kernels & Tiny Synthetic Model Builders
# =============================================================================


def _cpu_rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    xn = np.asarray(x.astype(mx.float32))  # guard: allow-fp32
    wn = np.asarray(w.astype(mx.float32))  # guard: allow-fp32
    inv = np.float32(1.0) / np.sqrt(np.mean(xn * xn, axis=-1, keepdims=True) + np.float32(eps))
    return mx.array((xn * inv * wn).astype(np.float32), dtype=x.dtype)


def _cpu_apply_rope(x: mx.array, inv_freq: mx.array, off_b: mx.array) -> mx.array:
    B, L, _H, D = x.shape
    half = int(inv_freq.shape[0])
    pos = (off_b[:, None] + mx.arange(L, dtype=mx.int32)[None, :]).astype(mx.float32)  # guard: allow-fp32
    freqs = pos[:, :, None, None] * inv_freq.astype(mx.float32)[None, None, None, :]  # guard: allow-fp32
    cos = mx.cos(freqs)
    sin = mx.sin(freqs)
    xf = x.astype(mx.float32)  # guard: allow-fp32
    x1 = xf[..., :half]
    x2 = xf[..., half : 2 * half]
    r1 = x1 * cos - x2 * sin
    r2 = x2 * cos + x1 * sin
    if 2 * half < D:
        out = mx.concatenate([r1, r2, xf[..., 2 * half :]], axis=-1)
    else:
        out = mx.concatenate([r1, r2], axis=-1)
    return out.astype(x.dtype)


def _cpu_fused_qkv_packed_norm_rope_ragged(
    qkv: mx.array,
    w_qn: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float,
    *,
    n_q: int,
    n_kv: int,
) -> tuple[mx.array, mx.array, mx.array]:
    B, L, tot = qkv.shape
    D = tot // (n_q + 2 * n_kv)
    q = qkv[..., : n_q * D].reshape(B, L, n_q, D)
    k = qkv[..., n_q * D : (n_q + n_kv) * D].reshape(B, L, n_kv, D)
    v = qkv[..., (n_q + n_kv) * D :].reshape(B, L, n_kv, D)
    q_rot = _cpu_apply_rope(_cpu_rms_norm(q, w_qn, eps), inv_freq, off_b)
    k_rot = _cpu_apply_rope(_cpu_rms_norm(k, w_kn, eps), inv_freq, off_b)
    v_norm = _cpu_rms_norm(v, mx.ones((D,), dtype=v.dtype), eps)
    return q_rot, k_rot, v_norm


def _cpu_fused_kv_only_norm_rope_ragged(
    kv: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float,
    *,
    n_kv: int,
) -> tuple[mx.array, mx.array]:
    B, L, tot = kv.shape
    D = tot // (2 * n_kv)
    k = kv[..., : n_kv * D].reshape(B, L, n_kv, D)
    v = kv[..., n_kv * D :].reshape(B, L, n_kv, D)
    k_rot = _cpu_apply_rope(_cpu_rms_norm(k, w_kn, eps), inv_freq, off_b)
    v_norm = _cpu_rms_norm(v, mx.ones((D,), dtype=v.dtype), eps)
    return k_rot, v_norm


def _cpu_fused_q_norm_rope_ragged(
    q_raw: mx.array,
    w_qn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float,
    *,
    n_q: int,
) -> mx.array:
    B, L, tot = q_raw.shape
    D = tot // n_q
    q = q_raw.reshape(B, L, n_q, D)
    return _cpu_apply_rope(_cpu_rms_norm(q, w_qn, eps), inv_freq, off_b)


def _cpu_fused_geglu_split(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return (nn.gelu_approx(g.astype(mx.float32)) * u.astype(mx.float32)).astype(gu.dtype)  # guard: allow-fp32


def _cpu_fused_ple_geglu_indexed(
    g: mx.array,
    pli: mx.array,
    layer_idx: mx.array,
) -> mx.array:
    idx = int(np.asarray(layer_idx).reshape(-1)[0])
    pli_l = pli[:, :, idx, :]
    return (nn.gelu_approx(g.astype(mx.float32)) * pli_l.astype(mx.float32)).astype(g.dtype)  # guard: allow-fp32


def _cpu_fused_norm_add_norm(
    h: mx.array,
    delta: mx.array,
    w_post: mx.array,
    w_next: mx.array,
    eps: float,
    layer_scalar: mx.array | None,
) -> tuple[mx.array, mx.array]:
    h_new = h.astype(mx.float32) + _cpu_rms_norm(delta, w_post, eps).astype(mx.float32)  # guard: allow-fp32
    if layer_scalar is not None:
        h_new = h_new * layer_scalar.astype(mx.float32)  # guard: allow-fp32
    h_out = h_new.astype(h.dtype)
    return h_out, _cpu_rms_norm(h_out, w_next, eps)


def _cpu_fused_res_rms_norm(
    h: mx.array,
    delta: mx.array,
    w_post: mx.array,
    eps: float,
) -> mx.array:
    return (h.astype(mx.float32) + _cpu_rms_norm(delta, w_post, eps).astype(mx.float32)).astype(h.dtype)  # guard: allow-fp32


def _cpu_sdpa_from_ring_cache(
    q_rot: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    k_doc: mx.array,
    v_doc: mx.array,
    off_b: mx.array,
    slot_idx: mx.array | None,
    *,
    l_sys: int,
    doc_cap: int,
    window_size: int,
    is_ring: bool,
) -> mx.array:
    q_np = np.asarray(q_rot.astype(mx.float32))  # guard: allow-fp32
    ks_np = np.asarray(k_sys.astype(mx.float32))  # guard: allow-fp32
    vs_np = np.asarray(v_sys.astype(mx.float32))  # guard: allow-fp32
    kd_np = np.asarray(k_doc.astype(mx.float32))  # guard: allow-fp32
    vd_np = np.asarray(v_doc.astype(mx.float32))  # guard: allow-fp32
    off_np = np.asarray(off_b, dtype=np.int32)
    B, L_q, n_q, D = q_np.shape
    n_kv = kd_np.shape[2]
    slots_np = np.arange(B, dtype=np.int32) if slot_idx is None else np.asarray(slot_idx, dtype=np.int32)
    out = np.zeros((B, L_q, n_q, D), dtype=np.float32)
    gqa = n_q // n_kv

    for b in range(B):
        s_id = int(slots_np[b])
        base_off = int(off_np[b])
        for qi in range(L_q):
            q_pos = base_off + qi
            lo = max(0, q_pos - window_size + 1) if window_size > 0 else 0
            k_positions = np.arange(lo, q_pos + 1, dtype=np.int32)
            n_k = len(k_positions)
            k_seq = np.empty((n_k, n_kv, D), dtype=np.float32)
            v_seq = np.empty((n_k, n_kv, D), dtype=np.float32)
            sys_mask = k_positions < l_sys
            if np.any(sys_mask):
                sys_pos = k_positions[sys_mask]
                k_seq[sys_mask] = ks_np[sys_pos]
                v_seq[sys_mask] = vs_np[sys_pos]
            doc_mask = ~sys_mask
            if np.any(doc_mask):
                priv = k_positions[doc_mask] - l_sys
                r_idx = (priv % doc_cap) if is_ring else priv
                k_seq[doc_mask] = kd_np[s_id, r_idx]
                v_seq[doc_mask] = vd_np[s_id, r_idx]
            for hq in range(n_q):
                hkv = hq // gqa
                scores = k_seq[:, hkv, :] @ q_np[b, qi, hq, :]
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                out[b, qi, hq, :] = probs @ v_seq[:, hkv, :]
    return mx.array(out.reshape(B, L_q, n_q * D), dtype=q_rot.dtype)


def _cpu_mqa8_sdpa_prefix_ragged(
    q_rot: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    k_doc: mx.array,
    v_doc: mx.array,
    off_b: mx.array,
    *,
    window_size: int = 0,
    doc_ring_cap: int = 0,
    n_splits: int = 4,
    meta: mx.array | None = None,
    vec4_reduce: bool = False,
) -> mx.array:
    assert meta is not None
    m_np = np.asarray(meta, dtype=np.int32).tolist()
    l_sys, cap, win, is_ring = int(m_np[0]), int(m_np[1]), int(m_np[2]), bool(m_np[3])
    return _cpu_sdpa_from_ring_cache(
        q_rot,
        k_sys,
        v_sys,
        k_doc,
        v_doc,
        off_b,
        None,
        l_sys=l_sys,
        doc_cap=cap,
        window_size=win,
        is_ring=is_ring,
    )


def _cpu_mqa8_sdpa_prefix_ragged_slot(
    q_rot: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    k_doc: mx.array,
    v_doc: mx.array,
    off_b: mx.array,
    slot_idx: mx.array,
    n_splits: int,
    meta: mx.array,
    *,
    k_s_doc: mx.array | None = None,
    v_s_doc: mx.array | None = None,
    vec4_reduce: bool = False,
) -> mx.array:
    m_np = np.asarray(meta, dtype=np.int32).tolist()
    l_sys, cap, win, is_ring = int(m_np[0]), int(m_np[1]), int(m_np[2]), bool(m_np[3])
    return _cpu_sdpa_from_ring_cache(
        q_rot,
        k_sys,
        v_sys,
        k_doc,
        v_doc,
        off_b,
        slot_idx,
        l_sys=l_sys,
        doc_cap=cap,
        window_size=win,
        is_ring=is_ring,
    )


def _cpu_sdpa_multi_query_prefix_cache(
    self: FastGemma4Model,
    q_rot: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    c: dict[str, Any],
    off_b: mx.array,
    l_sys: int,
    *,
    is_full: bool,
    slot_idx: mx.array | None = None,
    use_kv_i8: bool = False,
) -> mx.array:
    """Bit-identical CPU SDPA for `L_q > 1` matching `_cpu_mqa8_sdpa_prefix_ragged` to 0.0 ULP."""
    _ = use_kv_i8
    return _cpu_sdpa_from_ring_cache(
        q_rot,
        k_sys,
        v_sys,
        c["k"],
        c["v"],
        off_b,
        slot_idx,
        l_sys=int(l_sys),
        doc_cap=int(c["cap"]),
        window_size=0 if is_full else int(self.window_size),
        is_ring=bool(c["ring"]),
    )


@contextlib.contextmanager
def _patch_gemma4_cpu_kernels():
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(fg4_model, "fused_qkv_packed_norm_rope_ragged", _cpu_fused_qkv_packed_norm_rope_ragged)
        )
        stack.enter_context(
            patch.object(fg4_model, "fused_kv_only_norm_rope_ragged", _cpu_fused_kv_only_norm_rope_ragged)
        )
        stack.enter_context(patch.object(fg4_model, "fused_q_norm_rope_ragged", _cpu_fused_q_norm_rope_ragged))
        stack.enter_context(patch.object(fg4_model, "fused_geglu_split", _cpu_fused_geglu_split))
        stack.enter_context(patch.object(fg4_model, "fused_ple_geglu_indexed", _cpu_fused_ple_geglu_indexed))
        stack.enter_context(patch.object(fg4_model, "fused_norm_add_norm", _cpu_fused_norm_add_norm))
        stack.enter_context(patch.object(fg4_model, "fused_res_rms_norm", _cpu_fused_res_rms_norm))
        stack.enter_context(patch.object(fg4_model, "mqa8_sdpa_prefix_ragged", _cpu_mqa8_sdpa_prefix_ragged))
        stack.enter_context(
            patch.object(fg4_model, "mqa8_sdpa_prefix_ragged_slot", _cpu_mqa8_sdpa_prefix_ragged_slot)
        )
        stack.enter_context(
            patch.object(FastGemma4Model, "_sdpa_multi_query_prefix_cache", _cpu_sdpa_multi_query_prefix_cache)
        )
        stack.enter_context(patch.object(mx.fast, "rms_norm", _cpu_rms_norm))
        yield


class _RowExactLinear(nn.Linear):
    """`nn.Linear` subclass that computes each sequence column identically across `L_q=1`, chunked, and unchunked calls."""

    def __call__(self, x: mx.array) -> mx.array:
        w_t = self.weight.T
        if x.ndim == 3 and int(x.shape[1]) > 1:
            return mx.concatenate([x[:, t : t + 1, :] @ w_t for t in range(int(x.shape[1]))], axis=1)
        return x @ w_t


def _make_linear(
    rng: np.random.Generator,
    in_f: int,
    out_f: int,
    scale: float = 0.25,
    *,
    row_exact: bool = True,
) -> nn.Linear:
    cls = _RowExactLinear if row_exact else nn.Linear
    lin = cls(in_f, out_f, bias=False)
    lin.weight = mx.array(rng.standard_normal((out_f, in_f)).astype(np.float32) * scale)
    return lin


def _make_tiny_gemma4_model(
    *,
    window_size: int = 16,
    num_kv_shared: int = 1,
    ple_dim: int = 0,
    include_split_projs: bool = True,
    include_pli_proj_14: bool = True,
    row_exact: bool = True,
    seed: int = 17,
) -> FastGemma4Model:
    """Build a deterministic float32 CPU `FastGemma4Model` (KV-shared or non-KV-shared, with or without PLE)."""
    rng = np.random.default_rng(seed)
    V, H, D, n_q, n_kv, d_ff = 32, 8, 4, 2, 1, 12

    m = FastGemma4Model.__new__(FastGemma4Model)
    m.vocab_size = V
    m.hidden_size = H
    if num_kv_shared > 0:
        m.num_layers = 3
        m.first_kv_shared = 2  # L0=SWA, L1=Full (split_idx=1), L2=KV-shared SWA (prev_kv=0)
        m.num_kv_shared = 1
        layer_specs = [
            (False, False, 0),
            (True, False, 1),
            (False, True, 0),
        ]
    else:
        m.num_layers = 3
        m.first_kv_shared = 3  # Non-KV-shared (26B/31B-like): L0=SWA, L1=Full, L2=SWA
        m.num_kv_shared = 0
        layer_specs = [
            (False, False, 0),
            (True, False, 1),
            (False, False, 2),
        ]
    m.window_size = int(window_size)
    m.n_q_heads = n_q
    m.n_kv_heads = n_kv
    m.full_head_dim = D
    m.ple_dim = int(ple_dim)
    m._n_early_pli_layers = max(0, m.first_kv_shared - 1) if ple_dim > 0 else 0
    m._etpl_14_groups = 0
    m._etpl_14_wcols = 0
    m._ple_mmap_i8 = None
    m._ple_mmap_scales = None
    m.eps = 1e-6
    m.softcap = 30.0
    m.act_dtype = mx.float32
    m.kv_i8 = False
    m.k_eq_v_v_only = False
    m.use_mpp = False
    m.use_fused_softcap_argmax = False
    m.vec4_reduce = False
    m.w_lm_bf16_pad = None
    m.remapper = None
    m.new_to_old = np.arange(V, dtype=np.int32)
    m.old_to_new = np.arange(V, dtype=np.int32)
    m.embed_scale = mx.array(math.sqrt(H), dtype=mx.float32)
    m._layer_idx_mx = [mx.array([i], dtype=mx.int32) for i in range(m.num_layers)]

    emb = nn.Embedding(V, H)
    emb.weight = mx.array(rng.standard_normal((V, H)).astype(np.float32) * 0.5)
    m.embed_tokens = emb
    m.lm_head = _make_linear(rng, H, V, scale=0.4, row_exact=row_exact)
    m.norm_w = mx.ones((H,), dtype=mx.float32)

    if ple_dim > 0:
        tot_ple = m.num_layers * ple_dim
        etpl = nn.Embedding(V, tot_ple)
        etpl.weight = mx.array(rng.standard_normal((V, tot_ple)).astype(np.float32) * 0.2)
        m.embed_tokens_per_layer = etpl
        m.embed_tokens_per_layer_scale = mx.array(math.sqrt(ple_dim), dtype=mx.float32)
        pmp = _make_linear(rng, H, tot_ple, scale=0.25, row_exact=row_exact)
        m.per_layer_model_projection = pmp
        m.per_layer_projection_scale = mx.array(1.0 / math.sqrt(H), dtype=mx.float32)
        m.per_layer_projection_norm_w = mx.ones((ple_dim,), dtype=mx.float32)
        m.per_layer_input_scale = mx.array(2.0**-0.5, dtype=mx.float32)
        if include_pli_proj_14 and m._n_early_pli_layers > 0:
            n_early_dim = m._n_early_pli_layers * ple_dim
            pli_cls = _RowExactLinear if row_exact else nn.Linear
            pli14 = pli_cls(H, n_early_dim, bias=False)
            pli14.weight = pmp.weight[:n_early_dim]
            m.pli_proj_14 = pli14
        else:
            m.pli_proj_14 = None
    else:
        m.embed_tokens_per_layer = None
        m.per_layer_model_projection = None
        m.pli_proj_14 = None

    inv_freq = mx.array([1.0, 0.25], dtype=mx.float32)
    layers: list[dict[str, Any]] = []
    for i, (is_full, is_shared, prev_kv) in enumerate(layer_specs):
        ld: dict[str, Any] = {
            "is_full": is_full,
            "is_shared": is_shared,
            "prev_kv": prev_kv,
            "head_dim": D,
            "n_q_heads": n_q,
            "n_kv_heads": n_kv,
            "w_in": mx.ones((H,), dtype=mx.float32),
            "w_qn": mx.ones((D,), dtype=mx.float32),
            "w_kn": mx.ones((D,), dtype=mx.float32),
            "inv_freq": inv_freq,
            "o_proj": _make_linear(rng, n_q * D, H, scale=0.3, row_exact=row_exact),
            "w_post_attn": mx.ones((H,), dtype=mx.float32),
            "w_pre_ff": mx.ones((H,), dtype=mx.float32),
            "gate_up_proj": _make_linear(rng, H, 2 * d_ff, scale=0.3, row_exact=row_exact),
            "down_proj": _make_linear(rng, d_ff, H, scale=0.3, row_exact=row_exact),
            "w_post_ff": mx.ones((H,), dtype=mx.float32),
            "w_next_norm": mx.ones((H,), dtype=mx.float32),
            "layer_scalar": None,
            "ple_gate": _make_linear(rng, H, ple_dim, scale=0.25, row_exact=row_exact) if ple_dim > 0 else None,
            "ple_proj": _make_linear(rng, ple_dim, H, scale=0.25, row_exact=row_exact) if ple_dim > 0 else None,
            "w_post_ple": mx.ones((H,), dtype=mx.float32) if ple_dim > 0 else None,
            "moe_router": None,
            "moe_experts": None,
        }
        if not is_shared:
            qkv = _make_linear(rng, H, (n_q + 2 * n_kv) * D, scale=0.35, row_exact=row_exact)
            ld["qkv_proj"] = qkv
            if i == m.first_kv_shared - 1 and include_split_projs:
                q_dim = n_q * D
                lin_cls = _RowExactLinear if row_exact else nn.Linear
                kv_only = lin_cls(H, 2 * n_kv * D, bias=False)
                kv_only.weight = qkv.weight[q_dim:]
                q_split = lin_cls(H, q_dim, bias=False)
                q_split.weight = qkv.weight[:q_dim]
                ld["kv_proj_only"] = kv_only
                ld["q_proj_split"] = q_split
        else:
            ld["q_proj"] = _make_linear(rng, H, n_q * D, scale=0.35, row_exact=row_exact)
        layers.append(ld)

    m.layers = layers
    m.swa_layers = [i for i in range(m.first_kv_shared) if not layer_specs[i][0]]
    m.full_layers = [i for i in range(m.first_kv_shared) if layer_specs[i][0]]
    m.swa_slot = {li: idx for idx, li in enumerate(m.swa_layers)}
    m.full_slot = {li: idx for idx, li in enumerate(m.full_layers)}
    return m


def _make_prefix_kv(model: FastGemma4Model, l_sys: int = 0, seed: int = 123) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    k_sys: list[mx.array] = []
    v_sys: list[mx.array] = []
    for i in range(model.first_kv_shared):
        D = model.layers[i]["head_dim"]
        n_kv = model.layers[i]["n_kv_heads"]
        if l_sys == 0:
            k_sys.append(mx.zeros((0, n_kv, D), dtype=model.act_dtype))
            v_sys.append(mx.zeros((0, n_kv, D), dtype=model.act_dtype))
        else:
            k_sys.append(mx.array(rng.standard_normal((l_sys, n_kv, D)).astype(np.float32) * 0.4))
            v_sys.append(mx.array(rng.standard_normal((l_sys, n_kv, D)).astype(np.float32) * 0.4))
    return {"l_sys": int(l_sys), "k_sys": k_sys, "v_sys": v_sys}


def _seed_cache_history(
    cache: dict[str, Any],
    *,
    n_priv_tokens: int,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    for layer_idx, c in enumerate(cache["layers"]):
        B_slots, cap, n_kv, D = (int(x) for x in c["k"].shape)
        k_np = np.zeros((B_slots, cap, n_kv, D), dtype=np.float32)
        v_np = np.zeros((B_slots, cap, n_kv, D), dtype=np.float32)
        for p in range(n_priv_tokens):
            slot = (p % cap) if c["ring"] else p
            if slot < cap:
                k_np[:, slot] = rng.standard_normal((B_slots, n_kv, D)).astype(np.float32) * (0.3 + 0.05 * layer_idx)
                v_np[:, slot] = rng.standard_normal((B_slots, n_kv, D)).astype(np.float32) * (0.3 + 0.05 * layer_idx)
        c["k"] = mx.array(k_np, dtype=c["k"].dtype)
        c["v"] = mx.array(v_np, dtype=c["v"].dtype)
    mx.eval(*[(c["k"], c["v"]) for c in cache["layers"]])


def _clone_cache(cache: dict[str, Any]) -> dict[str, Any]:
    out = dict(cache)
    out.pop("_last_x_in", None)
    out["layers"] = [{**c, "k": mx.array(c["k"]), "v": mx.array(c["v"])} for c in cache["layers"]]
    mx.eval(*[(c["k"], c["v"]) for c in out["layers"]])
    return out


def _copy_history_to_larger_ring(
    src_cache: dict[str, Any],
    dst_cache: dict[str, Any],
    *,
    n_priv_tokens: int,
) -> None:
    """Copy the active private history `[0..n_priv_tokens-1]` from a small ring into a larger wrap-free ring."""
    for src_c, dst_c in zip(src_cache["layers"], dst_cache["layers"]):
        src_k = np.asarray(src_c["k"])
        src_v = np.asarray(src_c["v"])
        dst_k = np.zeros_like(np.asarray(dst_c["k"]))
        dst_v = np.zeros_like(np.asarray(dst_c["v"]))
        src_cap = int(src_c["cap"])
        dst_cap = int(dst_c["cap"])
        if src_c["ring"]:
            lo = max(0, n_priv_tokens - src_cap)
            for p in range(lo, n_priv_tokens):
                dst_k[:, p % dst_cap] = src_k[:, p % src_cap]
                dst_v[:, p % dst_cap] = src_v[:, p % src_cap]
        else:
            dst_k[:, :n_priv_tokens] = src_k[:, :n_priv_tokens]
            dst_v[:, :n_priv_tokens] = src_v[:, :n_priv_tokens]
        dst_c["k"] = mx.array(dst_k, dtype=dst_c["k"].dtype)
        dst_c["v"] = mx.array(dst_v, dtype=dst_c["v"].dtype)
    mx.eval(*[(c["k"], c["v"]) for c in dst_cache["layers"]])


def _assert_cache_kv_equal(
    cache_a: dict[str, Any],
    cache_b: dict[str, Any],
    *,
    n_priv_total: int,
    window_size: int,
) -> None:
    """Assert 0.0 max abs diff across all live KV positions in every KV-owning layer."""
    assert len(cache_a["layers"]) == len(cache_b["layers"])
    for layer_idx, (ca, cb) in enumerate(zip(cache_a["layers"], cache_b["layers"])):
        ka, va = np.asarray(ca["k"]), np.asarray(ca["v"])
        kb, vb = np.asarray(cb["k"]), np.asarray(cb["v"])
        if ca["ring"]:
            cap_a, cap_b = int(ca["cap"]), int(cb["cap"])
            lo = max(0, n_priv_total - min(window_size, cap_a, cap_b))
            for p in range(lo, n_priv_total):
                assert float(np.max(np.abs(ka[:, p % cap_a] - kb[:, p % cap_b]))) == 0.0, (
                    f"layer {layer_idx} ring K mismatch at priv={p}"
                )
                assert float(np.max(np.abs(va[:, p % cap_a] - vb[:, p % cap_b]))) == 0.0, (
                    f"layer {layer_idx} ring V mismatch at priv={p}"
                )
        else:
            assert float(np.max(np.abs(ka[:, :n_priv_total] - kb[:, :n_priv_total]))) == 0.0, (
                f"layer {layer_idx} full K mismatch"
            )
            assert float(np.max(np.abs(va[:, :n_priv_total] - vb[:, :n_priv_total]))) == 0.0, (
                f"layer {layer_idx} full V mismatch"
            )


def _snapshot_cache(cache: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(np.asarray(c["k"]).copy(), np.asarray(c["v"]).copy()) for c in cache["layers"]]


def _assert_cache_unchanged(cache: dict[str, Any], snap: list[tuple[np.ndarray, np.ndarray]]) -> None:
    for idx, ((k0, v0), c) in enumerate(zip(snap, cache["layers"])):
        assert np.array_equal(np.asarray(c["k"]), k0), f"layer {idx} K was mutated on rejected call"
        assert np.array_equal(np.asarray(c["v"]), v0), f"layer {idx} V was mutated on rejected call"


# =============================================================================
# 1. `forward_step_ragged(..., allow_early_exit=False)` Chunked Bypass Regression
# =============================================================================


class TestForwardStepRaggedEarlyExitGuard:
    @pytest.mark.parametrize(
        "window_size,swa_cap,l_q,keep_from_col,expected_step_len,project_lm_head",
        [
            # step_len = 1: chunks [0:1], [1:2] are prefix (<= 2), [2:3], [3:4] are kept
            (16, 16, 4, 2, 1, True),
            # step_len = 1: chunks [0:1], [1:2], [2:3] are prefix (<= 3), [3:4] is kept, hidden readout
            (16, 16, 4, 3, 1, False),
            # step_len = 2: [0:2] prefix (<= 3), [2:4] straddles (local_keep=1), [4:5] trailing (local_keep=0)
            (15, 16, 5, 3, 2, True),
            # step_len = 2: [0:2] prefix (<= 2), [2:4] kept, [4:5] kept, hidden readout
            (15, 16, 5, 2, 2, False),
        ],
    )
    def test_allow_early_exit_false_never_calls_early14_and_matches_unchunked_0ulp(
        self,
        window_size: int,
        swa_cap: int,
        l_q: int,
        keep_from_col: int,
        expected_step_len: int,
        project_lm_head: bool,
    ) -> None:
        """Chunked `allow_early_exit=False` must NEVER invoke `forward_early14_ragged` and must match unchunked 0.0 ULP."""
        l_sys = 3
        priv_start = swa_cap - l_q + 1
        doc_cap_full = swa_cap + 32

        m = _make_tiny_gemma4_model(window_size=window_size, num_kv_shared=1, ple_dim=4, seed=101 + l_q * 7 + keep_from_col)
        pkv = _make_prefix_kv(m, l_sys=l_sys, seed=202)
        c_chunked = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap)
        _seed_cache_history(c_chunked, n_priv_tokens=priv_start, seed=303)

        # Unchunked reference uses a larger SWA ring (`swa_cap * 2 >= window_size + l_q - 1`) so `step_len == L_q`.
        c_unchunked = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap * 2)
        _copy_history_to_larger_ring(c_chunked, c_unchunked, n_priv_tokens=priv_start)

        toks = mx.array([[3, 9, 14, 21, 5][:l_q]], dtype=mx.int32)
        off_b = mx.array([l_sys + priv_start], dtype=mx.int32)

        assert m._swa_safe_step_len(c_chunked, off_b, l_q) == expected_step_len
        assert m._swa_safe_step_len(c_unchunked, off_b, l_q) == l_q

        # Track upper KV-shared layer (layer 2) token counts to prove full layers ran on ALL L_q tokens.
        upper_q_tokens: list[int] = []
        orig_upper_q = m.layers[2]["q_proj"]

        def _spy_upper_q(x: mx.array) -> mx.array:
            upper_q_tokens.append(int(x.shape[1]))
            return orig_upper_q(x)

        with _patch_gemma4_cpu_kernels():
            out_ref = m.forward_step_ragged(
                toks,
                c_unchunked,
                off_b,
                apply_softcap=True,
                keep_from_col=keep_from_col,
                project_lm_head=project_lm_head,
                allow_early_exit=False,
            )
            mx.eval(out_ref, c_unchunked["_last_x_in"])

            m.layers[2]["q_proj"] = _spy_upper_q
            try:
                with patch.object(
                    m, "forward_early14_ragged", wraps=m.forward_early14_ragged
                ) as spy_early14:
                    out_chunked = m.forward_step_ragged(
                        toks,
                        c_chunked,
                        off_b,
                        apply_softcap=True,
                        keep_from_col=keep_from_col,
                        project_lm_head=project_lm_head,
                        allow_early_exit=False,
                    )
                    mx.eval(out_chunked, c_chunked["_last_x_in"])
                    assert spy_early14.call_count == 0, (
                        f"forward_step_ragged(..., allow_early_exit=False) illegally invoked "
                        f"forward_early14_ragged {spy_early14.call_count} time(s)"
                    )
            finally:
                m.layers[2]["q_proj"] = orig_upper_q

        expected_cols = l_q - keep_from_col
        expected_last_dim = m.vocab_size if project_lm_head else m.hidden_size
        assert tuple(int(d) for d in out_chunked.shape) == (1, expected_cols, expected_last_dim)
        assert tuple(int(d) for d in c_chunked["_last_x_in"].shape) == (1, expected_cols, m.hidden_size)
        # Upper KV-shared layer must have processed all L_q tokens (including discarded prefix tokens).
        assert sum(upper_q_tokens) == l_q, f"Expected upper layer to process all {l_q} tokens, got {upper_q_tokens}"
        # 0.0 ULP exact parity vs unchunked reference on outputs, `_last_x_in`, and KV caches.
        assert float(np.max(np.abs(np.asarray(out_chunked) - np.asarray(out_ref)))) == 0.0
        assert float(np.max(np.abs(np.asarray(c_chunked["_last_x_in"]) - np.asarray(c_unchunked["_last_x_in"])))) == 0.0
        _assert_cache_kv_equal(c_chunked, c_unchunked, n_priv_total=priv_start + l_q, window_size=window_size)

    def test_allow_early_exit_false_ragged_batch_b_gt_1_matches_unchunked_0ulp(self) -> None:
        """Chunked `allow_early_exit=False` with `B=2` ragged offsets matches unchunked execution to 0.0 ULP."""
        window_size, swa_cap, l_q, keep_from_col = 16, 16, 4, 2
        l_sys = 2
        priv_max = swa_cap - l_q + 1
        priv_b = [priv_max, priv_max - 3]
        doc_cap_full = swa_cap + 32

        m = _make_tiny_gemma4_model(window_size=window_size, num_kv_shared=1, ple_dim=0, seed=404)
        pkv = _make_prefix_kv(m, l_sys=l_sys, seed=505)
        c_chunked = m.make_batch_cache(pkv, batch_size=2, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap)
        _seed_cache_history(c_chunked, n_priv_tokens=priv_max, seed=606)

        c_unchunked = m.make_batch_cache(pkv, batch_size=2, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap * 2)
        _copy_history_to_larger_ring(c_chunked, c_unchunked, n_priv_tokens=priv_max)

        toks = mx.array([[2, 7, 11, 19], [4, 8, 15, 23]], dtype=mx.int32)
        off_b = mx.array([l_sys + priv_b[0], l_sys + priv_b[1]], dtype=mx.int32)

        assert m._swa_safe_step_len(c_chunked, off_b, l_q) == 1
        assert m._swa_safe_step_len(c_unchunked, off_b, l_q) == l_q

        with _patch_gemma4_cpu_kernels():
            out_ref = m.forward_step_ragged(
                toks, c_unchunked, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=False
            )
            mx.eval(out_ref, c_unchunked["_last_x_in"])

            with patch.object(m, "forward_early14_ragged", wraps=m.forward_early14_ragged) as spy_early14:
                out_chunked = m.forward_step_ragged(
                    toks, c_chunked, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=False
                )
                mx.eval(out_chunked, c_chunked["_last_x_in"])
                assert spy_early14.call_count == 0

        assert tuple(int(d) for d in out_chunked.shape) == (2, l_q - keep_from_col, m.vocab_size)
        assert tuple(int(d) for d in c_chunked["_last_x_in"].shape) == (2, l_q - keep_from_col, m.hidden_size)
        assert float(np.max(np.abs(np.asarray(out_chunked) - np.asarray(out_ref)))) == 0.0
        assert float(np.max(np.abs(np.asarray(c_chunked["_last_x_in"]) - np.asarray(c_unchunked["_last_x_in"])))) == 0.0

    @pytest.mark.parametrize("ple_dim", [0, 4])
    def test_allow_early_exit_true_still_uses_early14_when_eligible(self, ple_dim: int) -> None:
        """Positive control: eligible KV-shared model with `allow_early_exit=True` still uses `forward_early14_ragged`."""
        window_size, swa_cap, l_q, keep_from_col = 16, 16, 4, 2
        priv_start = swa_cap - l_q + 1
        doc_cap_full = swa_cap + 32

        m = _make_tiny_gemma4_model(window_size=window_size, num_kv_shared=1, ple_dim=ple_dim, seed=707 + ple_dim)
        pkv = _make_prefix_kv(m, l_sys=2, seed=808)
        c_early = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap)
        _seed_cache_history(c_early, n_priv_tokens=priv_start, seed=909)
        c_ref = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap * 2)
        _copy_history_to_larger_ring(c_early, c_ref, n_priv_tokens=priv_start)

        toks = mx.array([[5, 10, 15, 20]], dtype=mx.int32)
        off_b = mx.array([2 + priv_start], dtype=mx.int32)

        assert m._swa_safe_step_len(c_early, off_b, l_q) == 1

        upper_q_tokens: list[int] = []
        orig_upper_q = m.layers[2]["q_proj"]

        def _spy_upper_q(x: mx.array) -> mx.array:
            upper_q_tokens.append(int(x.shape[1]))
            return orig_upper_q(x)

        with _patch_gemma4_cpu_kernels():
            out_ref = m.forward_step_ragged(
                toks, c_ref, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=False
            )
            mx.eval(out_ref, c_ref["_last_x_in"])

            m.layers[2]["q_proj"] = _spy_upper_q
            try:
                with patch.object(
                    m, "forward_early14_ragged", wraps=m.forward_early14_ragged
                ) as spy_early14:
                    out_early = m.forward_step_ragged(
                        toks, c_early, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=True
                    )
                    mx.eval(out_early, c_early["_last_x_in"])
                    # Prefix chunks [0:1] and [1:2] have c_end <= keep_from_col=2 -> 2 early14 calls.
                    assert spy_early14.call_count == 2
            finally:
                m.layers[2]["q_proj"] = orig_upper_q

        # Upper KV-shared layer only ran on the kept tokens [2, 3] (2 tokens, not 4).
        assert sum(upper_q_tokens) == l_q - keep_from_col
        assert float(np.max(np.abs(np.asarray(out_early) - np.asarray(out_ref)))) == 0.0
        assert float(np.max(np.abs(np.asarray(c_early["_last_x_in"]) - np.asarray(c_ref["_last_x_in"])))) == 0.0
        _assert_cache_kv_equal(c_early, c_ref, n_priv_total=priv_start + l_q, window_size=window_size)

    @pytest.mark.parametrize(
        "mode",
        ["no_kv_shared", "missing_kv_proj_only", "missing_q_proj_split", "missing_pli_proj_14"],
    )
    def test_ineligible_model_never_calls_early14_even_when_allow_early_exit_true(self, mode: str) -> None:
        """`num_kv_shared == 0`, missing split projections, or missing `pli_proj_14` must NEVER invoke `forward_early14_ragged`."""
        window_size, swa_cap, l_q, keep_from_col = 16, 16, 4, 2
        priv_start = swa_cap - l_q + 1
        doc_cap_full = swa_cap + 32

        if mode == "no_kv_shared":
            m = _make_tiny_gemma4_model(
                window_size=window_size, num_kv_shared=0, ple_dim=0, include_split_projs=True, seed=1111
            )
        elif mode == "missing_kv_proj_only":
            m = _make_tiny_gemma4_model(
                window_size=window_size, num_kv_shared=1, ple_dim=0, include_split_projs=True, seed=1112
            )
            m.layers[m.first_kv_shared - 1].pop("kv_proj_only", None)
        elif mode == "missing_q_proj_split":
            m = _make_tiny_gemma4_model(
                window_size=window_size, num_kv_shared=1, ple_dim=0, include_split_projs=True, seed=1113
            )
            m.layers[m.first_kv_shared - 1].pop("q_proj_split", None)
        else:
            m = _make_tiny_gemma4_model(
                window_size=window_size,
                num_kv_shared=1,
                ple_dim=4,
                include_split_projs=True,
                include_pli_proj_14=False,
                seed=1114,
            )

        pkv = _make_prefix_kv(m, l_sys=2, seed=1212)
        c_chunked = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap)
        _seed_cache_history(c_chunked, n_priv_tokens=priv_start, seed=1313)
        c_ref = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap * 2)
        _copy_history_to_larger_ring(c_chunked, c_ref, n_priv_tokens=priv_start)

        toks = mx.array([[6, 12, 18, 24]], dtype=mx.int32)
        off_b = mx.array([2 + priv_start], dtype=mx.int32)

        assert m._swa_safe_step_len(c_chunked, off_b, l_q) == 1

        with _patch_gemma4_cpu_kernels():
            out_ref = m.forward_step_ragged(
                toks, c_ref, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=False
            )
            mx.eval(out_ref, c_ref["_last_x_in"])

            with patch.object(m, "forward_early14_ragged", wraps=m.forward_early14_ragged) as spy_early14:
                out_chunked = m.forward_step_ragged(
                    toks, c_chunked, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=True
                )
                mx.eval(out_chunked, c_chunked["_last_x_in"])
                assert spy_early14.call_count == 0, f"mode={mode} illegally invoked forward_early14_ragged"

        assert tuple(int(d) for d in out_chunked.shape) == (1, l_q - keep_from_col, m.vocab_size)
        assert float(np.max(np.abs(np.asarray(out_chunked) - np.asarray(out_ref)))) == 0.0
        assert float(np.max(np.abs(np.asarray(c_chunked["_last_x_in"]) - np.asarray(c_ref["_last_x_in"])))) == 0.0
        _assert_cache_kv_equal(c_chunked, c_ref, n_priv_total=priv_start + l_q, window_size=window_size)

    def test_real_nn_linear_chunked_allow_early_exit_false_matches_sequential_0ulp_and_unchunked(self) -> None:
        """With stock `nn.Linear`, `step_len=1` `allow_early_exit=False` matches `L_q=1` 0.0 ULP and unchunked `<1e-5`."""
        window_size, swa_cap, l_q, keep_from_col = 16, 16, 4, 2
        priv_start = swa_cap - l_q + 1
        doc_cap_full = swa_cap + 32

        m = _make_tiny_gemma4_model(
            window_size=window_size, num_kv_shared=1, ple_dim=0, row_exact=False, seed=1414
        )
        pkv = _make_prefix_kv(m, l_sys=2, seed=1415)
        c_chunked = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap)
        _seed_cache_history(c_chunked, n_priv_tokens=priv_start, seed=1416)
        c_seq = _clone_cache(c_chunked)
        c_unchunked = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=swa_cap * 2)
        _copy_history_to_larger_ring(c_chunked, c_unchunked, n_priv_tokens=priv_start)

        toks = mx.array([[3, 7, 11, 15]], dtype=mx.int32)
        off_b = mx.array([2 + priv_start], dtype=mx.int32)

        with _patch_gemma4_cpu_kernels():
            seq_cols: list[np.ndarray] = []
            for t in range(l_q):
                lg_t = m.forward_step_ragged(
                    toks[:, t : t + 1], c_seq, off_b + t, apply_softcap=True, allow_early_exit=False
                )
                mx.eval(lg_t)
                seq_cols.append(np.asarray(lg_t))
            ref_seq = np.concatenate(seq_cols, axis=1)[:, keep_from_col:, :]

            out_unchunked = m.forward_step_ragged(
                toks, c_unchunked, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=False
            )
            mx.eval(out_unchunked)

            with patch.object(m, "forward_early14_ragged", wraps=m.forward_early14_ragged) as spy_early14:
                out_chunked = m.forward_step_ragged(
                    toks, c_chunked, off_b, apply_softcap=True, keep_from_col=keep_from_col, allow_early_exit=False
                )
                mx.eval(out_chunked)
                assert spy_early14.call_count == 0

        assert float(np.max(np.abs(np.asarray(out_chunked) - ref_seq))) == 0.0
        assert float(np.max(np.abs(np.asarray(out_chunked) - np.asarray(out_unchunked)))) < 1e-5
        assert np.array_equal(np.argmax(np.asarray(out_chunked), axis=-1), np.argmax(np.asarray(out_unchunked), axis=-1))


# =============================================================================
# 2. Boolean & Non-Int `keep_from_col` Guards Across All `fast-gemma4` Entrypoints
# =============================================================================


class TestGemma4KeepFromColValidation:
    @pytest.mark.parametrize(
        "bad_keep_from_col",
        [True, False, np.bool_(True), np.bool_(False), 1.5, 0.0, "1", None, -1, 4],
    )
    def test_all_entrypoints_reject_bool_non_int_and_oob_without_cache_mutation(
        self,
        bad_keep_from_col: Any,
    ) -> None:
        m = _make_tiny_gemma4_model(window_size=16, num_kv_shared=1, ple_dim=0, seed=1515)
        pkv = _make_prefix_kv(m, l_sys=0)
        c_rag = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=32, swa_ring_cap=16)
        c_slot = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=32, swa_ring_cap=16)
        _seed_cache_history(c_rag, n_priv_tokens=2, seed=1616)
        _seed_cache_history(c_slot, n_priv_tokens=2, seed=1616)
        snap_rag = _snapshot_cache(c_rag)
        snap_slot = _snapshot_cache(c_slot)

        toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        off_b = mx.array([2], dtype=mx.int32)
        slot_idx = mx.array([0], dtype=mx.int32)

        with pytest.raises(ValueError, match="keep_from_col"):
            m.forward_step_ragged(toks, c_rag, off_b, keep_from_col=bad_keep_from_col)
        _assert_cache_unchanged(c_rag, snap_rag)

        with pytest.raises(ValueError, match="keep_from_col"):
            m.forward_step_slot(toks, c_slot, off_b, slot_idx, keep_from_col=bad_keep_from_col)
        _assert_cache_unchanged(c_slot, snap_slot)

        with pytest.raises(ValueError, match="keep_from_col"):
            m.forward_verify_mtp_slot(toks, c_slot, off_b, slot_idx, keep_from_col=bad_keep_from_col)
        _assert_cache_unchanged(c_slot, snap_slot)

    @pytest.mark.parametrize("bad_keep_from_col", [0, False, True, np.bool_(False)])
    def test_all_entrypoints_reject_empty_sequence_lq_zero_without_cache_mutation(
        self,
        bad_keep_from_col: Any,
    ) -> None:
        """`L_q == 0` with `keep_from_col=0` or boolean raises `ValueError` without mutating cache."""
        m = _make_tiny_gemma4_model(window_size=16, num_kv_shared=1, ple_dim=0, seed=1617)
        pkv = _make_prefix_kv(m, l_sys=0)
        c_rag = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=32, swa_ring_cap=16)
        c_slot = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=32, swa_ring_cap=16)
        _seed_cache_history(c_rag, n_priv_tokens=2, seed=1618)
        _seed_cache_history(c_slot, n_priv_tokens=2, seed=1618)
        snap_rag = _snapshot_cache(c_rag)
        snap_slot = _snapshot_cache(c_slot)

        empty_toks = mx.zeros((1, 0), dtype=mx.int32)
        off_b = mx.array([2], dtype=mx.int32)
        slot_idx = mx.array([0], dtype=mx.int32)

        with pytest.raises(ValueError, match="keep_from_col"):
            m.forward_step_ragged(empty_toks, c_rag, off_b, keep_from_col=bad_keep_from_col)
        _assert_cache_unchanged(c_rag, snap_rag)

        with pytest.raises(ValueError, match="keep_from_col"):
            m.forward_step_slot(empty_toks, c_slot, off_b, slot_idx, keep_from_col=bad_keep_from_col)
        _assert_cache_unchanged(c_slot, snap_slot)

        with pytest.raises(ValueError, match="keep_from_col"):
            m.forward_verify_mtp_slot(empty_toks, c_slot, off_b, slot_idx, keep_from_col=bad_keep_from_col)
        _assert_cache_unchanged(c_slot, snap_slot)

    @pytest.mark.parametrize("kfc_np", [np.int64(0), np.int64(2), np.int32(3)])
    def test_valid_python_int_and_numpy_integer_keep_from_col_succeed_identically(
        self,
        kfc_np: np.integer,
    ) -> None:
        kfc_py = int(kfc_np)
        m = _make_tiny_gemma4_model(window_size=16, num_kv_shared=1, ple_dim=0, seed=1717)
        pkv = _make_prefix_kv(m, l_sys=0)
        base_rag = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=32, swa_ring_cap=32)
        base_slot = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=32, swa_ring_cap=32)
        _seed_cache_history(base_rag, n_priv_tokens=2, seed=1818)
        _seed_cache_history(base_slot, n_priv_tokens=2, seed=1818)

        toks = mx.array([[2, 5, 8, 11]], dtype=mx.int32)
        off_b = mx.array([2], dtype=mx.int32)
        slot_idx = mx.array([0], dtype=mx.int32)

        with _patch_gemma4_cpu_kernels():
            # forward_step_ragged
            out_rag_py = m.forward_step_ragged(toks, _clone_cache(base_rag), off_b, keep_from_col=kfc_py)
            out_rag_np = m.forward_step_ragged(toks, _clone_cache(base_rag), off_b, keep_from_col=kfc_np)
            mx.eval(out_rag_py, out_rag_np)
            assert tuple(int(d) for d in out_rag_np.shape) == (1, 4 - kfc_py, m.vocab_size)
            assert float(np.max(np.abs(np.asarray(out_rag_np) - np.asarray(out_rag_py)))) == 0.0

            # forward_step_slot
            out_slot_py = m.forward_step_slot(toks, _clone_cache(base_slot), off_b, slot_idx, keep_from_col=kfc_py)
            out_slot_np = m.forward_step_slot(toks, _clone_cache(base_slot), off_b, slot_idx, keep_from_col=kfc_np)
            mx.eval(out_slot_py, out_slot_np)
            assert tuple(int(d) for d in out_slot_np.shape) == (1, 4 - kfc_py, m.vocab_size)
            assert float(np.max(np.abs(np.asarray(out_slot_np) - np.asarray(out_slot_py)))) == 0.0

            # forward_verify_mtp_slot
            out_mtp_py, am_py = m.forward_verify_mtp_slot(
                toks, _clone_cache(base_slot), off_b, slot_idx, return_logits=True, keep_from_col=kfc_py
            )
            out_mtp_np, am_np = m.forward_verify_mtp_slot(
                toks, _clone_cache(base_slot), off_b, slot_idx, return_logits=True, keep_from_col=kfc_np
            )
            mx.eval(out_mtp_py, am_py, out_mtp_np, am_np)
            assert tuple(int(d) for d in out_mtp_np.shape) == (1, 4 - kfc_py, m.vocab_size)
            assert float(np.max(np.abs(np.asarray(out_mtp_np) - np.asarray(out_mtp_py)))) == 0.0
            assert np.array_equal(np.asarray(am_np), np.asarray(am_py))
