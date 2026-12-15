"""Pure-CPU regression tests for `fs-ol2p`: SWA ring-wrap multi-token clobber in `fast-gemma4` & `fast-shared`.

Covers all acceptance criteria of `fs-ol2p`:
1. Shared `compute_safe_spec_swa_ring_cap(window_size, max_l_q)` helper, `make_slot_cache` / `make_batch_cache`
   capacity guards, and all 6 previously hardcoded `1024` sites (`fast-gemma4/engine.py` + `fast-shared/pipeline_llm.py`)
   plus `_B1_SLOT_CACHE_MAX_SWA_CAP` / `_max_b1_slot_cache_swa_cap()` for 31B/26B (`W=1024`).
2. Exact pre-SDPA clobber boundary `priv = window_size - L_q + 1` for BOTH `W=512` (E2B/E4B) and `W=1024` (31B/26B)
   across all 5 multi-token model entrypoints (`forward_verify_mtp_slot`, `forward_ff_jump_slot`, `forward_step_slot`,
   `forward_step_ragged`, `forward_early14_slot`) proving 0.0 max abs drift vs `L_q=1` reference (plus a non-vacuity
   negative control proving an unguarded `swa_cap == W` scatter genuinely drifts at `priv = W - L_q + 1`).
3. Step-time SWA wrap clamps in `mtp_drafter.py` (`run_decode_mtp` and `_run_decode_mtp_unconstrained`) and
   `speculative.py` (`run_decode_prompt_lookup`) with forced `swa_ring_cap == W` and draft rejections across wrap,
   proving exact token parity vs `L_q=1` reference.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_gemma4.model as fg4_model
import fast_gemma4.mtp_drafter as fg4_mtp
import fast_gemma4.speculative as fg4_spec
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.model import FastGemma4Model
from fast_shared.suffix_drafter import compute_safe_spec_swa_ring_cap


@pytest.fixture(autouse=True)
def _pin_mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# =============================================================================
# Pure-CPU Reference Kernels for Synthetic FastGemma4Model
# =============================================================================


def _cpu_rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf * inv * w.astype(mx.float32)).astype(x.dtype)


def _cpu_apply_rope(x: mx.array, inv_freq: mx.array, off_b: mx.array) -> mx.array:
    """Apply rotary embedding to `[B, L, H, D]` using `pos = off_b[:, None] + arange(L)`."""
    B, L, H, D = x.shape
    half = int(inv_freq.shape[0])
    pos = (off_b[:, None] + mx.arange(L, dtype=mx.int32)[None, :]).astype(mx.float32)
    freqs = pos[:, :, None, None] * inv_freq.astype(mx.float32)[None, None, None, :]
    cos = mx.cos(freqs)
    sin = mx.sin(freqs)
    xf = x.astype(mx.float32)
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
    return (nn.gelu_approx(g.astype(mx.float32)) * u.astype(mx.float32)).astype(gu.dtype)


def _cpu_fused_norm_add_norm(
    h: mx.array,
    delta: mx.array,
    w_post: mx.array,
    w_next: mx.array,
    eps: float,
    layer_scalar: mx.array | None,
) -> tuple[mx.array, mx.array]:
    h_new = h.astype(mx.float32) + _cpu_rms_norm(delta, w_post, eps).astype(mx.float32)
    if layer_scalar is not None:
        h_new = h_new * layer_scalar.astype(mx.float32)
    h_out = h_new.astype(h.dtype)
    return h_out, _cpu_rms_norm(h_out, w_next, eps)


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
    """Exact CPU mirror of `mqa8_sdpa_prefix_ragged(_slot)` reading ring slots AFTER scatter.

    Crucially, this reads `k_doc[slot, (pos - l_sys) % doc_cap]` directly from the post-scatter
    ring buffer, so any pre-SDPA clobber of an in-window key causes immediate, measurable drift!
    """
    q_np = np.asarray(q_rot.astype(mx.float32))  # [B, L_q, n_q, D]
    ks_np = np.asarray(k_sys.astype(mx.float32))  # [l_sys, n_kv, D]
    vs_np = np.asarray(v_sys.astype(mx.float32))
    kd_np = np.asarray(k_doc.astype(mx.float32))  # [B_slots, cap, n_kv, D]
    vd_np = np.asarray(v_doc.astype(mx.float32))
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
            # Assemble K, V from prefix (`pos < l_sys`) + ring/linear doc buffer (`pos >= l_sys`).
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
                scores = k_seq[:, hkv, :] @ q_np[b, qi, hq, :]  # Gemma-4 uses scale=1.0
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


@contextlib.contextmanager
def _patch_gemma4_cpu_kernels():
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(fg4_model, "fused_qkv_packed_norm_rope_ragged", _cpu_fused_qkv_packed_norm_rope_ragged)
        )
        stack.enter_context(
            patch.object(fg4_model, "fused_kv_only_norm_rope_ragged", _cpu_fused_kv_only_norm_rope_ragged)
        )
        stack.enter_context(
            patch.object(fg4_model, "fused_q_norm_rope_ragged", _cpu_fused_q_norm_rope_ragged)
        )
        stack.enter_context(patch.object(fg4_model, "fused_geglu_split", _cpu_fused_geglu_split))
        stack.enter_context(patch.object(fg4_model, "fused_norm_add_norm", _cpu_fused_norm_add_norm))
        stack.enter_context(patch.object(fg4_model, "mqa8_sdpa_prefix_ragged", _cpu_mqa8_sdpa_prefix_ragged))
        stack.enter_context(patch.object(fg4_model, "mqa8_sdpa_prefix_ragged_slot", _cpu_mqa8_sdpa_prefix_ragged_slot))
        yield


def _make_linear(rng: np.random.Generator, in_f: int, out_f: int, scale: float = 0.25) -> nn.Linear:
    lin = nn.Linear(in_f, out_f, bias=False)
    lin.weight = mx.array(rng.standard_normal((out_f, in_f)).astype(np.float32) * scale)
    return lin


def _make_tiny_gemma4_model(*, window_size: int, seed: int = 17) -> FastGemma4Model:
    """Build a tiny 3-layer CPU `FastGemma4Model` (`L0` SWA, `L1` Full, `L2` KV-shared SWA).

    Uses float32 activations so `L_q=1` vs multi-token parity is deterministic to `0.0` (exact float equality
    or `< 1e-6` GEMM associativity when batching; on `B=1` singleton path literally bit-exact `0.0`!).
    """
    rng = np.random.default_rng(seed)
    V, H, D, n_q, n_kv, d_ff = 32, 8, 4, 2, 1, 12

    m = FastGemma4Model.__new__(FastGemma4Model)
    m.vocab_size = V
    m.hidden_size = H
    m.num_layers = 3
    m.first_kv_shared = 2  # L0=SWA, L1=Full (split_idx=1), L2=KV-shared SWA (prev_kv=0)
    m.num_kv_shared = 1
    m.window_size = int(window_size)
    m.n_q_heads = n_q
    m.n_kv_heads = n_kv
    m.full_head_dim = D
    m.ple_dim = 0
    m._n_early_pli_layers = 0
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

    emb = nn.Embedding(V, H)
    emb.weight = mx.array(rng.standard_normal((V, H)).astype(np.float32) * 0.5)
    m.embed_tokens = emb
    m.lm_head = _make_linear(rng, H, V, scale=0.4)
    m.norm_w = mx.ones((H,), dtype=mx.float32)

    inv_freq = mx.array([1.0, 0.25], dtype=mx.float32)  # half = D // 2 = 2
    layers: list[dict[str, Any]] = []
    # L0: SWA (KV owner 0); L1: Full (KV owner 1 = split_idx); L2: KV-shared SWA (prev_kv = 0)
    layer_specs = [
        (False, False, 0),
        (True, False, 1),
        (False, True, 0),
    ]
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
            "o_proj": _make_linear(rng, n_q * D, H, scale=0.3),
            "w_post_attn": mx.ones((H,), dtype=mx.float32),
            "w_pre_ff": mx.ones((H,), dtype=mx.float32),
            "gate_up_proj": _make_linear(rng, H, 2 * d_ff, scale=0.3),
            "down_proj": _make_linear(rng, d_ff, H, scale=0.3),
            "w_post_ff": mx.ones((H,), dtype=mx.float32),
            "w_next_norm": mx.ones((H,), dtype=mx.float32),
            "layer_scalar": None,
            "ple_gate": None,
            "moe_router": None,
        }
        if not is_shared:
            qkv = _make_linear(rng, H, (n_q + 2 * n_kv) * D, scale=0.35)
            ld["qkv_proj"] = qkv
            if i == m.first_kv_shared - 1:
                q_dim = n_q * D
                kv_only = nn.Linear(H, 2 * n_kv * D, bias=False)
                kv_only.weight = qkv.weight[q_dim:]
                q_split = nn.Linear(H, q_dim, bias=False)
                q_split.weight = qkv.weight[:q_dim]
                ld["kv_proj_only"] = kv_only
                ld["q_proj_split"] = q_split
        else:
            ld["q_proj"] = _make_linear(rng, H, n_q * D, scale=0.35)
        layers.append(ld)

    m.layers = layers
    m.swa_layers = [0]
    m.full_layers = [1]
    m.swa_slot = {0: 0}
    m.full_slot = {1: 0}
    return m


def _make_empty_prefix_kv(model: FastGemma4Model, l_sys: int = 0, seed: int = 123) -> dict[str, Any]:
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


def _seed_cache_with_distinct_history(
    cache: dict[str, Any],
    *,
    n_priv_tokens: int,
    seed: int = 42,
) -> None:
    """Populate `n_priv_tokens` distinct K/V vectors into `cache` (slot 0..B-1) without running 1000 forward steps.

    Position 0 gets a high-norm salient key/value signature so clobbering ring slot `0` at wrap
    causes a massive, unmistakable attention output shift!
    """
    rng = np.random.default_rng(seed)
    for c in cache["layers"]:
        B_slots, cap, n_kv, D = c["k"].shape
        k_np = np.zeros((B_slots, cap, n_kv, D), dtype=np.float32)
        v_np = np.zeros((B_slots, cap, n_kv, D), dtype=np.float32)
        n_fill = min(n_priv_tokens, cap) if c["ring"] else n_priv_tokens
        start_pos = max(0, n_priv_tokens - n_fill) if c["ring"] else 0
        for p in range(start_pos, n_priv_tokens):
            slot = (p % cap) if c["ring"] else p
            scale = 4.0 if p == 0 else 0.5
            k_np[:, slot, :, :] = rng.standard_normal((B_slots, n_kv, D)).astype(np.float32) * scale
            v_np[:, slot, :, :] = rng.standard_normal((B_slots, n_kv, D)).astype(np.float32) * scale
        c["k"] = mx.array(k_np, dtype=c["k"].dtype)
        c["v"] = mx.array(v_np, dtype=c["v"].dtype)


def _clone_cache(cache: dict[str, Any]) -> dict[str, Any]:
    out = dict(cache)
    out["layers"] = [
        {k: (mx.array(v) if isinstance(v, mx.array) else v) for k, v in c.items()} for c in cache["layers"]
    ]
    if "meta_cache" in cache:
        out["meta_cache"] = {}
    return out


# =============================================================================
# 1. Shared Helper, Cache Constructors, & 6 Hardcoded-1024 Sites Verification
# =============================================================================


class TestSafeSpecSwaRingCapAndSitesCpu:
    @pytest.mark.parametrize(
        "window_size,max_l_q,expected",
        [
            (512, 1, 512),
            (512, 2, 1024),
            (512, 4, 1024),
            (512, 8, 1024),
            (512, 16, 1024),
            (1024, 1, 1024),
            (1024, 2, 2048),
            (1024, 4, 2048),
            (1024, 8, 2048),
            (1024, 16, 2048),
            (1024, 65, 2048),
        ],
    )
    def test_compute_safe_spec_swa_ring_cap_pow2_and_safe(
        self, window_size: int, max_l_q: int, expected: int
    ) -> None:
        cap = compute_safe_spec_swa_ring_cap(window_size, max_l_q=max_l_q)
        assert cap == expected
        assert (cap & (cap - 1)) == 0
        assert cap >= window_size + max_l_q - 1
        # Also verify `max_draft_k` positional form (`max_l_q = max_draft_k + 1`).
        cap_k = compute_safe_spec_swa_ring_cap(window_size, max_l_q - 1)
        assert cap_k == expected
        # Re-export from fast_gemma4.speculative must point to the exact same helper.
        assert fg4_spec.compute_safe_spec_swa_ring_cap is compute_safe_spec_swa_ring_cap

    @pytest.mark.parametrize("window_size,expected_spec_cap", [(512, 1024), (1024, 2048)])
    def test_make_slot_and_batch_cache_default_and_validation(
        self, window_size: int, expected_spec_cap: int
    ) -> None:
        m = _make_tiny_gemma4_model(window_size=window_size)
        pkv = _make_empty_prefix_kv(m, l_sys=0)

        # Default (speculative_max_l_q=1) allocates window_size.
        sc1 = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=window_size + 64)
        assert sc1["swa_cap"] == window_size
        bc1 = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=window_size + 64)
        assert FastGemma4Model._cache_swa_cap(bc1) == window_size

        # Speculative default (`speculative_max_l_q=8`) auto-sizes to `>= W + 8 - 1` (1024 / 2048).
        sc8 = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=window_size + 64, speculative_max_l_q=8)
        assert sc8["swa_cap"] == expected_spec_cap
        bc8 = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=window_size + 64, speculative_max_l_q=8)
        assert FastGemma4Model._cache_swa_cap(bc8) == expected_spec_cap

        # Explicit undersized swa_ring_cap == W fails closed when speculative_max_l_q > 1!
        with pytest.raises(ValueError, match="too small for speculative_max_l_q"):
            m.make_slot_cache(
                pkv, batch_size=1, doc_cap_full=window_size + 64, swa_ring_cap=window_size, speculative_max_l_q=4
            )
        with pytest.raises(ValueError, match="too small for speculative_max_l_q"):
            m.make_batch_cache(
                pkv, batch_size=1, doc_cap_full=window_size + 64, swa_ring_cap=window_size, speculative_max_l_q=4
            )

    def test_b1_slot_cache_max_swa_cap_supports_31b_and_no_hardcoded_1024_sites(self) -> None:
        # `_B1_SLOT_CACHE_MAX_SWA_CAP` must cover 31B/26B (`W=1024 -> swa_cap=2048`) so B=1 cache reuse stays live.
        assert FastGemma4Engine._B1_SLOT_CACHE_MAX_SWA_CAP >= 2048

        eng_e2b = FastGemma4Engine.__new__(FastGemma4Engine)
        eng_e2b.model = _make_tiny_gemma4_model(window_size=512)
        assert eng_e2b._max_b1_slot_cache_swa_cap() >= 1024

        eng_31b = FastGemma4Engine.__new__(FastGemma4Engine)
        eng_31b.model = _make_tiny_gemma4_model(window_size=1024)
        assert eng_31b._max_b1_slot_cache_swa_cap() >= 2048

        # Verify source files have replaced all 6 hardcoded 1024 SWA ring caps with `compute_safe_spec_swa_ring_cap`.
        repo_root = Path(__file__).resolve().parents[3]
        engine_src = (repo_root / "packages/fast-gemma4/src/fast_gemma4/engine.py").read_text()
        pipe_src = (repo_root / "packages/fast-shared/src/fast_shared/pipeline_llm.py").read_text()
        assert "compute_safe_spec_swa_ring_cap" in engine_src
        assert "compute_safe_spec_swa_ring_cap" in pipe_src
        assert "swa_ring_cap=1024" not in engine_src
        assert "swa_ring_cap=1024" not in pipe_src
        assert "max(1024, self.model.window_size)" not in engine_src
        assert "max(1024, getattr(model, \"window_size\"" not in pipe_src


# =============================================================================
# 2. Exact Clobber Boundary (`priv = W - L_q + 1`) Across All 5 Entrypoints
# =============================================================================


class TestFiveModelEntrypointsZeroDriftAcrossWrapCpu:
    @pytest.mark.parametrize("window_size", [512, 1024])
    @pytest.mark.parametrize("l_q", [4, 8])
    @pytest.mark.parametrize("l_sys", [0, 12])
    def test_all_five_entrypoints_zero_drift_at_exact_clobber_boundary(
        self, window_size: int, l_q: int, l_sys: int
    ) -> None:
        """Reproduce `priv = W - L_q + 1` with `swa_ring_cap == W` across ALL 5 multi-token entrypoints."""
        priv_start = window_size - l_q + 1
        off_start = l_sys + priv_start
        doc_cap_full = priv_start + l_q + 16
        toks_list = [(1 + i * 3) % 32 for i in range(l_q)]
        toks_mx = mx.array([toks_list], dtype=mx.int32)
        off_mx = mx.array([off_start], dtype=mx.int32)
        slot_mx = mx.array([0], dtype=mx.int32)

        m = _make_tiny_gemma4_model(window_size=window_size, seed=101 + window_size + l_q + l_sys)
        pkv = _make_empty_prefix_kv(m, l_sys=l_sys, seed=202 + l_sys)

        base_slot = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=window_size)
        _seed_cache_with_distinct_history(base_slot, n_priv_tokens=priv_start, seed=303 + window_size)

        base_batch = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=doc_cap_full, swa_ring_cap=window_size)
        for i in range(m.first_kv_shared):
            base_batch["layers"][i]["k"] = mx.array(base_slot["layers"][i]["k"])
            base_batch["layers"][i]["v"] = mx.array(base_slot["layers"][i]["v"])

        with _patch_gemma4_cpu_kernels():
            # Ground-truth L_q=1 sequential reference (using forward_step_slot 1 token at a time).
            ref_slot = _clone_cache(base_slot)
            ref_logits_cols: list[np.ndarray] = []
            ref_x_cols: list[np.ndarray] = []
            for t in range(l_q):
                lg_t = m.forward_step_slot(
                    toks_mx[:, t : t + 1], ref_slot, off_mx + t, slot_mx, apply_softcap=True
                )
                mx.eval(lg_t, ref_slot["_last_x_in"])
                ref_logits_cols.append(np.asarray(lg_t))
                ref_x_cols.append(np.asarray(ref_slot["_last_x_in"]))
            ref_logits = np.concatenate(ref_logits_cols, axis=1)  # [1, L_q, V]
            ref_x = np.concatenate(ref_x_cols, axis=1)  # [1, L_q, H]
            ref_am = np.argmax(ref_logits, axis=-1)

            # (1a) forward_verify_mtp_slot on slot cache (keep_from_col=0 AND keep_from_col=2)
            c_vslot = _clone_cache(base_slot)
            lg_vslot, am_vslot = m.forward_verify_mtp_slot(
                toks_mx, c_vslot, off_mx, slot_mx, return_logits=True, keep_from_col=0
            )
            mx.eval(lg_vslot, am_vslot, c_vslot["_last_x_in"])
            assert float(np.max(np.abs(np.asarray(lg_vslot) - ref_logits))) == 0.0
            assert np.array_equal(np.asarray(am_vslot), ref_am)
            assert float(np.max(np.abs(np.asarray(c_vslot["_last_x_in"]) - ref_x))) == 0.0

            c_vslot_k2 = _clone_cache(base_slot)
            lg_vslot_k2, am_vslot_k2 = m.forward_verify_mtp_slot(
                toks_mx, c_vslot_k2, off_mx, slot_mx, return_logits=True, keep_from_col=2
            )
            mx.eval(lg_vslot_k2, am_vslot_k2)
            assert float(np.max(np.abs(np.asarray(lg_vslot_k2) - ref_logits[:, 2:, :]))) == 0.0
            assert np.array_equal(np.asarray(am_vslot_k2), ref_am[:, 2:])

            # (1b) forward_verify_mtp_slot on non-slot batch cache
            c_vbatch = _clone_cache(base_batch)
            lg_vbatch, am_vbatch = m.forward_verify_mtp_slot(
                toks_mx, c_vbatch, off_mx, None, return_logits=True, keep_from_col=0
            )
            mx.eval(lg_vbatch, am_vbatch)
            assert float(np.max(np.abs(np.asarray(lg_vbatch) - ref_logits))) == 0.0
            assert np.array_equal(np.asarray(am_vbatch), ref_am)

            # (2) forward_ff_jump_slot (return_logits=True -> last token logits + argmax)
            c_ff = _clone_cache(base_slot)
            lg_ff, am_ff = m.forward_ff_jump_slot(toks_mx, c_ff, off_mx, slot_mx, return_logits=True)
            mx.eval(lg_ff, am_ff)
            assert float(np.max(np.abs(np.asarray(lg_ff) - ref_logits[:, -1:, :]))) == 0.0
            assert np.array_equal(np.asarray(am_ff), ref_am[:, -1])

            # (3) forward_step_slot (keep_from_col=0 AND keep_from_col=2)
            c_step = _clone_cache(base_slot)
            lg_step = m.forward_step_slot(toks_mx, c_step, off_mx, slot_mx, apply_softcap=True, keep_from_col=0)
            mx.eval(lg_step)
            assert float(np.max(np.abs(np.asarray(lg_step) - ref_logits))) == 0.0

            c_step_k2 = _clone_cache(base_slot)
            lg_step_k2 = m.forward_step_slot(toks_mx, c_step_k2, off_mx, slot_mx, apply_softcap=True, keep_from_col=2)
            mx.eval(lg_step_k2)
            assert float(np.max(np.abs(np.asarray(lg_step_k2) - ref_logits[:, 2:, :]))) == 0.0

            # (4) forward_step_ragged (keep_from_col=0 AND keep_from_col=2)
            c_rag = _clone_cache(base_batch)
            lg_rag = m.forward_step_ragged(toks_mx, c_rag, off_mx, apply_softcap=True, keep_from_col=0)
            mx.eval(lg_rag)
            assert float(np.max(np.abs(np.asarray(lg_rag) - ref_logits))) == 0.0

            c_rag_k2 = _clone_cache(base_batch)
            lg_rag_k2 = m.forward_step_ragged(toks_mx, c_rag_k2, off_mx, apply_softcap=True, keep_from_col=2)
            mx.eval(lg_rag_k2)
            assert float(np.max(np.abs(np.asarray(lg_rag_k2) - ref_logits[:, 2:, :]))) == 0.0

            # (5) forward_early14_slot: KV cache after early14 MUST match ref_slot KV bit-for-bit,
            #     and a subsequent L_q=1 step MUST produce 0.0 drift!
            c_e14 = _clone_cache(base_slot)
            m.forward_early14_slot(toks_mx, c_e14, off_mx, slot_mx, exact=True)
            for i in range(m.first_kv_shared):
                assert float(np.max(np.abs(np.asarray(c_e14["layers"][i]["k"]) - np.asarray(ref_slot["layers"][i]["k"])))) == 0.0
                assert float(np.max(np.abs(np.asarray(c_e14["layers"][i]["v"]) - np.asarray(ref_slot["layers"][i]["v"])))) == 0.0

            next_tok = mx.array([[7]], dtype=mx.int32)
            lg_after_ref = m.forward_step_slot(next_tok, ref_slot, off_mx + l_q, slot_mx, apply_softcap=True)
            lg_after_e14 = m.forward_step_slot(next_tok, c_e14, off_mx + l_q, slot_mx, apply_softcap=True)
            mx.eval(lg_after_ref, lg_after_e14)
            assert float(np.max(np.abs(np.asarray(lg_after_e14) - np.asarray(lg_after_ref)))) == 0.0

    @pytest.mark.parametrize("window_size,l_q", [(512, 4), (1024, 4)])
    def test_negative_control_unguarded_scatter_genuinely_clobbers_at_boundary(
        self, window_size: int, l_q: int
    ) -> None:
        """Prove the test harness is non-vacuous: bypassing `_swa_safe_step_len` drifts massively at `W - L_q + 1`."""
        priv_start = window_size - l_q + 1
        m = _make_tiny_gemma4_model(window_size=window_size, seed=777 + window_size)
        pkv = _make_empty_prefix_kv(m, l_sys=0)
        base_slot = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=window_size + 32, swa_ring_cap=window_size)
        _seed_cache_with_distinct_history(base_slot, n_priv_tokens=priv_start, seed=888 + window_size)

        toks_mx = mx.array([[3, 9, 14, 21]], dtype=mx.int32)
        off_mx = mx.array([priv_start], dtype=mx.int32)
        slot_mx = mx.array([0], dtype=mx.int32)

        with _patch_gemma4_cpu_kernels():
            # Guarded reference (0.0 drift)
            c_ok = _clone_cache(base_slot)
            lg_ok, _ = m.forward_verify_mtp_slot(toks_mx, c_ok, off_mx, slot_mx, return_logits=True)
            mx.eval(lg_ok)

            # Simulate pre-fix bug by disabling `_swa_safe_step_len`
            c_bug = _clone_cache(base_slot)
            with patch.object(FastGemma4Model, "_swa_safe_step_len", return_value=l_q):
                lg_bug, _ = m.forward_verify_mtp_slot(toks_mx, c_bug, off_mx, slot_mx, return_logits=True)
                mx.eval(lg_bug)

            drift_col0 = float(np.max(np.abs(np.asarray(lg_bug)[0, 0] - np.asarray(lg_ok)[0, 0])))
            assert drift_col0 > 1e-2, f"Expected substantial clobber drift on unguarded col 0, got {drift_col0}"

    @pytest.mark.parametrize("window_size,safe_cap", [(512, 1024), (1024, 2048)])
    def test_safe_capacity_takes_zero_sync_fast_path_and_matches_lq1(
        self, window_size: int, safe_cap: int
    ) -> None:
        """When `swa_cap >= W + L_q - 1`, `_swa_safe_step_len` NEVER inspects `off_b` and stays exact across wrap."""
        l_q = 4
        priv_start = window_size - l_q + 1
        m = _make_tiny_gemma4_model(window_size=window_size, seed=555 + window_size)
        pkv = _make_empty_prefix_kv(m, l_sys=0)
        base_slot = m.make_slot_cache(
            pkv, batch_size=1, doc_cap_full=safe_cap + 64, swa_ring_cap=safe_cap, speculative_max_l_q=l_q
        )
        _seed_cache_with_distinct_history(base_slot, n_priv_tokens=priv_start, seed=666 + window_size)

        # Pass a sentinel object for off_b to `_swa_safe_step_len` — must return L_q without touching it!
        class _FailOnAccess:
            def __getattr__(self, name: str) -> Any:
                raise AssertionError(f"Zero-sync fast path must not touch off_b.{name}")

        assert m._swa_safe_step_len(base_slot, _FailOnAccess(), l_q) == l_q  # type: ignore[arg-type]

        # And single-pass multi-token verify across wrap matches L_q=1 to 0.0!
        toks_mx = mx.array([[2, 5, 11, 19]], dtype=mx.int32)
        off_mx = mx.array([priv_start], dtype=mx.int32)
        slot_mx = mx.array([0], dtype=mx.int32)
        with _patch_gemma4_cpu_kernels():
            c_ref = _clone_cache(base_slot)
            ref_cols = []
            for t in range(l_q):
                lg_t = m.forward_step_slot(toks_mx[:, t : t + 1], c_ref, off_mx + t, slot_mx, apply_softcap=True)
                mx.eval(lg_t)
                ref_cols.append(np.asarray(lg_t))
            ref_lg = np.concatenate(ref_cols, axis=1)

            c_fast = _clone_cache(base_slot)
            lg_fast, _ = m.forward_verify_mtp_slot(toks_mx, c_fast, off_mx, slot_mx, return_logits=True)
            mx.eval(lg_fast)
            assert float(np.max(np.abs(np.asarray(lg_fast) - ref_lg))) < 1e-5


# =============================================================================
# 3. Speculative Loops Step-Time SWA Wrap Clamps (MTP & PLD Rejection Parity)
# =============================================================================


class _MispredictingStubDrafter:
    """Deterministic MTP drafter that intentionally proposes WRONG tokens across wrap to trigger rejection."""

    def __init__(self, vocab_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.draft_k_calls: list[tuple[int, int]] = []  # (priv_off, cur_k)
        self.draft_cand_calls: list[tuple[int, int]] = []

    def draft_k(
        self,
        anchor_mx: mx.array,
        seed_h: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        priv = int(mx.max(off_cur).item()) - int(cache["l_sys"])
        self.draft_k_calls.append((priv, int(k)))
        B = int(anchor_mx.shape[0])
        # Deliberately emit alternating wrong tokens (offset by +7 mod V) so verify rejects at wrap!
        base = int(anchor_mx[0, 0].item())
        row = [((base + 7 * (j + 1)) % (self.vocab_size - 1)) + 1 for j in range(k)]
        return mx.array([row for _ in range(B)], dtype=mx.int32)

    def draft_k_candidates(
        self,
        anchor_mx: mx.array,
        seed_h: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        top_m: int = 1,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        priv = int(mx.max(off_cur).item()) - int(cache["l_sys"])
        self.draft_cand_calls.append((priv, int(k)))
        B = int(anchor_mx.shape[0])
        base = int(anchor_mx[0, 0].item())
        cands = []
        for j in range(k):
            tok0 = ((base + 5 * (j + 1)) % (self.vocab_size - 1)) + 1
            cands.append([(tok0 + m_i) % self.vocab_size for m_i in range(top_m)])
        return mx.array([cands for _ in range(B)], dtype=mx.int32)


def _greedy_lq1_reference_tokens(
    model: FastGemma4Model,
    base_cache: dict[str, Any],
    init_lg: mx.array,
    init_off: int,
    n_tokens: int,
    *,
    is_slot: bool,
) -> list[int]:
    """Generate `n_tokens` strictly with `L_q = 1` steps as exact ground truth."""
    c = _clone_cache(base_cache)
    slot_mx = mx.array([0], dtype=mx.int32)
    tok = int(mx.argmax(init_lg[0, 0], axis=-1).item())
    out = [tok]
    off = int(init_off)
    while len(out) < n_tokens:
        tok_mx = mx.array([[tok]], dtype=mx.int32)
        off_mx = mx.array([off], dtype=mx.int32)
        if is_slot:
            lg = model.forward_step_slot(tok_mx, c, off_mx, slot_mx, apply_softcap=True)
        else:
            lg = model.forward_step_ragged(tok_mx, c, off_mx, apply_softcap=True)
        mx.eval(lg)
        tok = int(mx.argmax(lg[0, 0], axis=-1).item())
        out.append(tok)
        off += 1
    return out


class TestSpeculativeLoopWrapClampsCpu:
    @pytest.mark.parametrize("window_size", [512, 1024])
    def test_mtp_unconstrained_and_constrained_loops_clamp_across_wrap_with_rejections(
        self, window_size: int
    ) -> None:
        """On forced `swa_ring_cap == W`, both MTP loops clamp `cur_k` across wrap and stay 100% token-exact."""
        # Start 4 tokens before wrap (`priv = W - 4`) and generate 12 tokens -> crosses `W - 3..W + 7`!
        priv_seed = window_size - 5
        n_gen = 12
        m = _make_tiny_gemma4_model(window_size=window_size, seed=900 + window_size)
        pkv = _make_empty_prefix_kv(m, l_sys=0)
        base_slot = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=window_size + 64, swa_ring_cap=window_size)
        _seed_cache_with_distinct_history(base_slot, n_priv_tokens=priv_seed, seed=901 + window_size)

        with _patch_gemma4_cpu_kernels():
            # Produce initial prefill tail logits & hidden state at `priv_seed` (`off_cur` becomes `priv_seed + 1 = W - 4`).
            seed_tok = mx.array([[4]], dtype=mx.int32)
            init_lg = m.forward_step_slot(
                seed_tok, base_slot, mx.array([priv_seed], dtype=mx.int32), mx.array([0], dtype=mx.int32)
            )
            init_x = mx.array(base_slot["_last_x_in"])
            mx.eval(init_lg, init_x)
            init_off = priv_seed + 1  # W - 4
            init_off_mx = mx.array([init_off], dtype=mx.int32)

            ref_toks = _greedy_lq1_reference_tokens(m, base_slot, init_lg, init_off, n_gen, is_slot=True)

            # (A) `_run_decode_mtp_unconstrained` with draft_k=4 and forced swa_ring_cap == W
            drafter_u = _MispredictingStubDrafter(vocab_size=m.vocab_size)
            c_u = _clone_cache(base_slot)
            res_u = fg4_mtp._run_decode_mtp_unconstrained(
                m,
                drafter_u,  # type: ignore[arg-type]
                frozenset(),
                init_lg,
                init_x,
                init_off_mx,
                c_u,
                B=1,
                max_tokens=n_gen,
                draft_k=4,
                t_dec0=0.0,
                repeat_4gram_breaker=False,
            )
            assert res_u["gen_toks"][0] == ref_toks, (
                f"Unconstrained MTP diverged across wrap (W={window_size}): "
                f"got={res_u['tokens'][0]} vs ref={ref_toks}"
            )
            # Every draft_k call made on `swa_cap == W` MUST satisfy `priv + cur_k < W` (never wraps during verify!).
            for priv_call, k_call in drafter_u.draft_k_calls:
                assert priv_call + k_call < window_size, (
                    f"Unclamped draft_k={k_call} at priv={priv_call} would clobber swa_cap={window_size}"
                )

            # (B) `run_decode_mtp` main constrained-capable loop (grammar=None, doc_prompts provided -> enters main loop)
            # Note: `run_decode_mtp` routes grammar=None + per_doc_grammars=None to `_run_decode_mtp_unconstrained`
            # unless we exercise the main loop with an open/accept-all stub grammar matcher!
            class _AcceptAllMatcher:
                def is_stopped(self) -> bool:
                    return False

                def is_accepting(self) -> bool:
                    return False

                def validate_tokens(self, toks: list[int]) -> int:
                    return len(toks)

                def try_consume_tokens(self, toks: list[int]) -> int:
                    return len(toks)

                def compute_ff_tokens(self) -> list[int]:
                    return []

                def rollback(self, n: int) -> None:
                    pass

            class _AcceptAllGrammar:
                def new_matcher(self) -> _AcceptAllMatcher:
                    return _AcceptAllMatcher()

            drafter_c = _MispredictingStubDrafter(vocab_size=m.vocab_size)
            c_c = _clone_cache(base_slot)
            res_c = fg4_mtp.run_decode_mtp(
                m,
                drafter_c,  # type: ignore[arg-type]
                frozenset(),
                _AcceptAllGrammar(),  # type: ignore[arg-type]
                init_lg,
                init_off_mx,
                c_c,
                B=1,
                max_tokens=n_gen,
                draft_k=4,
                enable_ff_jump=False,
                doc_prompts=[[1, 2, 3, 4]],
                repeat_4gram_breaker=False,
                ff_splice=False,
            )
            assert res_c["gen_toks"][0] == ref_toks, (
                f"Main MTP loop diverged across wrap (W={window_size}): "
                f"got={res_c['tokens'][0]} vs ref={ref_toks}"
            )
            for priv_call, k_call in drafter_c.draft_cand_calls:
                assert priv_call + k_call < window_size, (
                    f"Unclamped draft_k_candidates={k_call} at priv={priv_call} would clobber swa_cap={window_size}"
                )

    @pytest.mark.parametrize("window_size", [512, 1024])
    def test_pld_loop_clamps_across_wrap_even_when_prompt_ngram_matches_and_rejects(
        self, window_size: int
    ) -> None:
        """On forced `swa_ring_cap == W`, `run_decode_prompt_lookup` clamps `eff_step` across wrap -> exact parity."""
        priv_seed = window_size - 5
        n_gen = 12
        m = _make_tiny_gemma4_model(window_size=window_size, seed=950 + window_size)
        pkv = _make_empty_prefix_kv(m, l_sys=0)
        base_batch = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=window_size + 64, swa_ring_cap=window_size)
        _seed_cache_with_distinct_history(base_batch, n_priv_tokens=priv_seed, seed=951 + window_size)

        with _patch_gemma4_cpu_kernels():
            seed_tok = mx.array([[6]], dtype=mx.int32)
            init_lg = m.forward_step_ragged(seed_tok, base_batch, mx.array([priv_seed], dtype=mx.int32))
            mx.eval(init_lg)
            init_off = priv_seed + 1  # W - 4
            init_off_mx = mx.array([init_off], dtype=mx.int32)

            ref_toks = _greedy_lq1_reference_tokens(m, base_batch, init_lg, init_off, n_gen, is_slot=False)

            # Craft a doc prompt that intentionally triggers PLD 2-gram/3-gram hits on the first generated tokens
            # followed by WRONG continuation tokens so PLD drafts and gets REJECTED right across the wrap boundary!
            bait_prompt: list[int] = [1, 2, 3]
            for i in range(len(ref_toks) - 2):
                bait_prompt.extend(
                    [
                        ref_toks[i],
                        ref_toks[i + 1],
                        (ref_toks[i + 2] + 9) % m.vocab_size,
                        (ref_toks[i + 2] + 13) % m.vocab_size,
                        (ref_toks[i + 2] + 17) % m.vocab_size,
                    ]
                )

            c_pld = _clone_cache(base_batch)
            seen_step_lqs: list[tuple[int, int]] = []
            orig_fwd = m.forward_step_ragged

            def _spy_fwd(toks_in, cache_in, off_in, **kwargs):
                priv_in = int(mx.max(off_in).item()) - int(cache_in["l_sys"])
                seen_step_lqs.append((priv_in, int(toks_in.shape[1])))
                return orig_fwd(toks_in, cache_in, off_in, **kwargs)

            with patch.object(m, "forward_step_ragged", side_effect=_spy_fwd):
                res_pld = fg4_spec.run_decode_prompt_lookup(
                    m,
                    frozenset(),
                    None,
                    init_lg,
                    init_off_mx,
                    c_pld,
                    [bait_prompt],
                    B=1,
                    max_tokens=n_gen,
                    draft_k=4,
                    enable_ff_jump=False,
                    repeat_4gram_breaker=False,
                )

            assert res_pld["gen_toks"][0] == ref_toks, (
                f"PLD loop diverged across wrap (W={window_size}): "
                f"got={res_pld['tokens'][0]} vs ref={ref_toks}"
            )
            # Confirm no step sent an unclamped wrapping multi-token batch on `swa_cap == W`!
            for priv_in, lq_in in seen_step_lqs:
                if lq_in > 1:
                    assert priv_in + lq_in - 1 < window_size, (
                        f"Unclamped PLD L_q={lq_in} at priv={priv_in} would clobber swa_cap={window_size}"
                    )
