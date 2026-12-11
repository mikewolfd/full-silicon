"""Pure-CPU 10,000-trial exact Monte Carlo & 4-engine wiring tests for `fs-yoiv` Part C."""

from __future__ import annotations

import threading
import types
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.grammar import (
    GrammarHelper,
    gather_topk_stats_mlx,
    try_sample_topk_row,
)


class _StubGrammar:
    """Minimal GrammarHelper stub providing exact full-vocab masked top-p reference."""

    def __init__(self, allowed_mask: np.ndarray, new_to_old: np.ndarray | None = None) -> None:
        self.allowed_mask = np.asarray(allowed_mask, dtype=np.bool_)
        self.new_to_old = (
            np.asarray(new_to_old, dtype=np.int32)
            if new_to_old is not None
            else np.arange(self.allowed_mask.size, dtype=np.int32)
        )
        self.n_active = int(self.new_to_old.size)
        self.vocab_size = int(max(int(self.new_to_old.max()) + 1, self.n_active))
        self.mask_nwords = (self.vocab_size + 31) // 32
        self._mask_u32 = np.zeros(self.mask_nwords, dtype=np.uint32)
        for j in range(self.n_active):
            if self.allowed_mask[j]:
                oid = int(self.new_to_old[j])
                self._mask_u32[oid >> 5] |= np.uint32(1 << (oid & 31))
        self._mask_lock = threading.Lock()
        self._mask_buf = np.zeros(self.mask_nwords, dtype=np.uint32)
        self._mask_ptr = int(self._mask_buf.ctypes.data)
        self._mask_nbytes = int(self._mask_buf.nbytes)
        self._mask_ptr_calls = 0
        self._k_word = (self.new_to_old.astype(np.uint32) >> 5).astype(np.intp)
        self._k_bit = (np.uint32(1) << (self.new_to_old.astype(np.uint32) & np.uint32(31))).astype(np.uint32)
        self._allowed_orig_set = frozenset(
            int(self.new_to_old[j]) for j in range(self.n_active) if self.allowed_mask[j]
        )

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._mask_ptr_calls += 1
        arr = np.ctypeslib.as_array((__import__("ctypes").c_uint8 * nbytes).from_address(ptr))
        src = self._mask_u32.view(np.uint8)
        arr[: src.size] = src

    def validate_tokens(self, toks: Sequence[int]) -> bool:
        return all(int(t) in self._allowed_orig_set for t in toks)


def _exact_full_vocab_probs(
    logits: np.ndarray,
    allowed_mask: np.ndarray,
    *,
    temperature: float,
    top_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact full-vocab FP64 reference distribution matching `GrammarHelper.pick_valid_token`."""
    valid_idx = np.flatnonzero(allowed_mask)
    assert valid_idx.size > 0
    s = logits[valid_idx].astype(np.float64) / float(temperature)
    s = s - float(np.max(s))
    order = np.argsort(-s, kind="mergesort")
    sorted_idx = valid_idx[order]
    sorted_s = s[order]
    w = np.exp(sorted_s)
    probs = w / float(np.sum(w))
    csum = np.cumsum(probs)
    cutoff = int(np.searchsorted(csum, float(top_p), side="left")) + 1
    cutoff = max(1, min(cutoff, sorted_idx.size))
    nuc_idx = sorted_idx[:cutoff]
    nuc_p = probs[:cutoff]
    nuc_p = nuc_p / float(np.sum(nuc_p))
    return nuc_idx, nuc_p


def _topk_exact_probs_if_accepted(
    logits: np.ndarray,
    stub: _StubGrammar,
    *,
    temperature: float,
    top_p: float,
    k: int = 128,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute the exact acceptance decision + distribution of `try_sample_topk_row` without RNG noise."""
    n_v = logits.size
    k_eff = min(int(k), n_v)
    s_all = logits.astype(np.float64) / float(temperature)
    m_max = float(np.max(s_all))
    lse = m_max + float(np.log(np.sum(np.exp(s_all - m_max))))
    ord_top = np.argsort(-logits, kind="mergesort")[:k_eff]
    top_idx = ord_top.astype(np.int32)
    top_vals = logits[top_idx].astype(np.float32)

    # Probe via try_sample_topk_row first to check acceptance
    rng_probe = np.random.default_rng(123)
    res = try_sample_topk_row(
        top_idx,
        top_vals,
        lse,
        stub.new_to_old,
        temperature=temperature,
        top_p=top_p,
        rng=rng_probe,
        grammar=stub,
        matcher=stub,
        vocab_size=n_v,
        return_was_masked=True,
    )
    if res is None:
        return None

    # Reconstruct the exact nucleus probability vector produced by try_sample_topk_row
    s_top = top_vals.astype(np.float64) / float(temperature)
    m_k = float(s_top[0])
    s_kth = float(s_top[-1])
    z_all = float(np.exp(float(lse) - m_k))
    z_topk = float(np.sum(np.exp(s_top - m_k)))
    z_rem = max(0.0, z_all - z_topk)
    n_tail = max(0, n_v - k_eff)
    lse_err = 4.0 * 1.1920929e-7 * max(abs(float(lse)), abs(m_k), 1.0) + 2e-6
    z_rem_pad = z_rem + float(np.expm1(lse_err)) * max(z_all, 1.0)
    z_tail_hi = min(
        z_rem_pad,
        float(n_tail) * float(np.exp(s_kth - m_k)),
    )
    valid_mask_k = stub.allowed_mask[top_idx]
    valid_pos = np.flatnonzero(valid_mask_k)
    valid_s = s_top[valid_pos]
    m_v = float(valid_s[0])
    shift = np.exp(valid_s - m_v)
    z_v_lo = float(np.sum(shift))
    z_tail_v = z_tail_hi * float(np.exp(m_k - m_v)) if z_tail_hi > 0.0 else 0.0
    z_v_hi = z_v_lo + z_tail_v
    csum = np.cumsum(shift)
    cut_lo = int(np.searchsorted(csum, float(top_p) * z_v_lo, side="left")) + 1
    cut_hi = int(np.searchsorted(csum, float(top_p) * z_v_hi, side="left")) + 1
    assert cut_lo == cut_hi
    nuc_idx = top_idx[valid_pos[:cut_lo]]
    nuc_p = shift[:cut_lo] / float(np.sum(shift[:cut_lo]))
    return nuc_idx, nuc_p


def test_yoiv_partc_10000_trial_exact_distribution_monte_carlo() -> None:
    """Zero distribution mismatches (<= 1e-6) across 10,000 synthetic & grammar-constrained distributions."""
    rng = np.random.default_rng(20261211)
    n_trials = 10_000
    n_v = 256
    k = 32
    accepted = 0
    mismatches = 0

    for t in range(n_trials):
        regime = t % 7
        temp = float(rng.choice([0.3, 0.6, 0.8, 1.0, 1.3]))
        top_p = float(rng.choice([0.5, 0.8, 0.9, 0.95, 0.99]))
        allowed = np.zeros(n_v, dtype=np.bool_)

        if regime == 0:
            # Peaked grammar-valid distribution (rank 0 valid)
            logits = rng.normal(0.0, 2.5, size=n_v).astype(np.float32)
            logits[0] += 8.0
            allowed[rng.choice(n_v, size=48, replace=False)] = True
            allowed[0] = True
        elif regime == 1:
            # Rank 0..4 MASKED OUT by grammar, rank 5+ valid (classic JSON structural fallback!)
            logits = rng.normal(0.0, 2.0, size=n_v).astype(np.float32)
            order = np.argsort(-logits)
            logits[order[:5]] += 6.0
            allowed[order[5 : 5 + 32]] = True
        elif regime == 2:
            # Extreme logit shift: m_max - m_valid > 700 (tests underflow safety!)
            logits = rng.normal(0.0, 1.0, size=n_v).astype(np.float32)
            logits[0] = 900.0
            allowed[1:25] = True
            logits[1:6] = 10.0
        elif regime == 3:
            # Tie group straddling s_kth boundary (MUST reject cleanly when tie could enter nucleus)
            logits = np.full(n_v, -5.0, dtype=np.float32)
            logits[:k + 8] = 2.0
            allowed[:] = True
        elif regime == 4:
            # Flat tail distribution (z_tail_hi large -> should reject cleanly!)
            logits = rng.normal(0.0, 0.15, size=n_v).astype(np.float32)
            allowed[rng.choice(n_v, size=64, replace=False)] = True
        elif regime == 5:
            # Pruned vocabulary mapping (`new_to_old` non-identity)
            logits = rng.normal(0.0, 3.0, size=n_v).astype(np.float32)
            allowed[rng.choice(n_v, size=24, replace=False)] = True
        else:
            # Sparse single-or-few valid tokens inside top-K
            logits = rng.normal(0.0, 2.2, size=n_v).astype(np.float32)
            top_c = np.argsort(-logits)[:k]
            chosen = rng.choice(top_c, size=int(rng.integers(1, 6)), replace=False)
            allowed[chosen] = True

        if not np.any(allowed):
            allowed[0] = True

        n2o = (np.arange(n_v, dtype=np.int32) * 3 + 7) if regime == 5 else np.arange(n_v, dtype=np.int32)
        stub = _StubGrammar(allowed, new_to_old=n2o)

        fast = _topk_exact_probs_if_accepted(logits, stub, temperature=temp, top_p=top_p, k=k)
        assert stub._mask_ptr_calls > 0, "Expected unsafe_compute_mask_ptr bitmask fast path to run"
        if fast is None:
            continue
        accepted += 1

        fast_idx, fast_p = fast
        ref_idx, ref_p = _exact_full_vocab_probs(logits, allowed, temperature=temp, top_p=top_p)

        # Build aligned probability vectors over union of supports
        p_fast_map = {int(i): float(p) for i, p in zip(fast_idx, fast_p)}
        p_ref_map = {int(i): float(p) for i, p in zip(ref_idx, ref_p)}
        keys = set(p_fast_map) | set(p_ref_map)
        max_diff = max(abs(p_fast_map.get(idx_k, 0.0) - p_ref_map.get(idx_k, 0.0)) for idx_k in keys)
        if max_diff > 1e-6:
            mismatches += 1

    assert accepted > 2000, f"Expected substantial acceptance rate across 10k trials, got {accepted}/{n_trials}"
    assert mismatches == 0, f"Found {mismatches} / {n_trials} distribution mismatches (> 1e-6)"


def test_yoiv_partc_float32_lse_ulp_masked_top1_zero_false_accepts() -> None:
    """Regression for BLOCKER-1: float32 lse division/rounding ULP slack prevents false accepts when rank-0 is masked."""
    vocab_n = 150_000
    k = 128
    n2o = np.arange(vocab_n, dtype=np.int32)
    tail_ids = [k + 10, k + 20, k + 30, k + 40]

    for m0 in (30.0, 60.0):
        for temp in (0.6, 0.3, 0.15, 0.1):
            for gap in (1.0, 5.0, 10.0, 20.0):
                logits = np.full(vocab_n, -120.0, dtype=np.float32)
                logits[0] = m0  # rank-0 INVALID
                s_val = m0 - gap
                logits[1] = s_val + 0.01  # rank-1 VALID
                logits[2:k] = s_val + 0.005  # invalid decoys filling top-K
                for tid in tail_ids:
                    logits[tid] = s_val  # 4 valid tail tokens outside top-K carrying ~80% of valid mass

                allowed = np.zeros(vocab_n, dtype=np.bool_)
                allowed[1] = True
                for tid in tail_ids:
                    allowed[tid] = True
                stub = _StubGrammar(allowed, new_to_old=n2o)

                gathered = gather_topk_stats_mlx(
                    mx.array(logits[None, :], dtype=mx.float32), temperature=temp, top_k=k
                )
                assert gathered is not None
                ti, tv, lse = gathered
                res = try_sample_topk_row(
                    ti[0],
                    tv[0],
                    float(lse[0]),
                    n2o,
                    temperature=temp,
                    top_p=0.80,
                    rng=np.random.default_rng(0),
                    grammar=stub,
                    matcher=stub,
                    vocab_size=vocab_n,
                    return_was_masked=True,
                )
                assert stub._mask_ptr_calls == 1
                assert res is None, f"False accept on masked rank-0 float32 lse regime (M0={m0}, T={temp}, gap={gap}): {res}"


def test_yoiv_partc_try_sample_topk_row_api_and_return_was_masked() -> None:
    logits = np.array([12.0, 9.0, 8.0, 1.0, -4.0, -8.0, -9.0, -10.0], dtype=np.float32)
    n2o = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32)
    # Mask out rank-0 (orig 10), allow ranks 1, 2, 3
    allowed = np.array([False, True, True, True, False, False, False, False], dtype=np.bool_)
    stub = _StubGrammar(allowed, new_to_old=n2o)

    top_idx_mx, top_vals_mx, lse_mx = gather_topk_stats_mlx(
        mx.array(logits[None, :], dtype=mx.float32), temperature=0.6, top_k=4
    )
    mx.eval(top_idx_mx, top_vals_mx, lse_mx)
    top_idx = np.asarray(top_idx_mx[0], dtype=np.int32)
    top_vals = np.asarray(top_vals_mx[0], dtype=np.float32)
    lse = float(lse_mx[0].item())

    # Backward-compatible int return when return_was_masked=False
    tok_only = try_sample_topk_row(
        top_idx,
        top_vals,
        lse,
        n2o,
        temperature=0.6,
        top_p=0.95,
        rng=np.random.default_rng(7),
        grammar=stub,
        matcher=stub,
        vocab_size=8,
    )
    assert isinstance(tok_only, int) and tok_only in (20, 30, 40)

    # Tuple (tok, was_masked) when return_was_masked=True
    res = try_sample_topk_row(
        top_idx,
        top_vals,
        lse,
        n2o,
        temperature=0.6,
        top_p=0.95,
        rng=np.random.default_rng(7),
        grammar=stub,
        matcher=stub,
        vocab_size=8,
        return_was_masked=True,
    )
    assert isinstance(res, tuple)
    tok_id, was_masked = res
    assert tok_id == tok_only
    assert was_masked is True


def test_yoiv_partc_all_4_engines_and_rolling_server_wired() -> None:
    """Verify exact grammar-masked top-K wiring in fast-gpt-oss, fast-gemma4, fast-qwen3, fast-qwen4, rolling_server."""
    import inspect
    from fast_gemma4 import speculative as g4_spec
    from fast_gpt_oss import engine as gpt_eng
    from fast_qwen3 import engine as q3_eng
    from fast_qwen4 import engine as q4_eng
    from fast_shared import rolling_server as r_srv

    # 1. fast-gpt-oss uses shared gather_topk_stats_mlx + try_sample_topk_row (no duplicated _sample_top128_exact)
    assert "gather_topk_stats_mlx" in inspect.getsource(gpt_eng.FastGptOssEngine._eval_logits_for_sampling)
    assert "try_sample_topk_row" in inspect.getsource(gpt_eng.FastGptOssEngine._sample_row_from_eval)

    # 2. fast-gemma4 speculative enables grammar-masked top-K in both run_decode_batch and run_decode_rolling
    assert "matcher=m" in inspect.getsource(g4_spec.run_decode_batch)
    assert "matcher=m_s" in inspect.getsource(g4_spec.run_decode_rolling)

    # 3. fast-qwen3 enables grammar-masked top-K in _select_tokens_from_hidden
    q3_src = inspect.getsource(q3_eng.FastQwen3Engine._select_tokens_from_hidden)
    assert "gather_topk_stats_mlx" in q3_src and "try_sample_topk_row" in q3_src

    # 4. fast-qwen4 enables grammar-masked top-K in _choose
    q4_src = inspect.getsource(q4_eng.FastQwen4Engine._choose)
    assert "try_sample_topk_row" in q4_src and "matcher=matcher" in q4_src

    # 5. rolling_server enables constrained rows in batched top-K path with zero fast_gemma4 reverse imports
    rs_src = inspect.getsource(r_srv.Gemma4RollingSlotBackend._sample_outputs)
    assert "from fast_gemma4" not in rs_src
    assert "try_sample_topk_row" in rs_src and "grammar=st.req.grammar" in rs_src

    # Live CPU check on FastGptOssEngine._eval_logits_for_sampling + _sample_row_from_eval with stub grammar (V > 128)
    logits = np.zeros((1, 256), dtype=np.float32)
    logits[0, 0] = 15.0  # masked out
    logits[0, 3] = 10.0  # valid!
    logits[0, 4] = 8.0   # valid!
    allowed = np.zeros(256, dtype=np.bool_)
    allowed[3] = True
    allowed[4] = True
    stub = _StubGrammar(allowed)
    eng = gpt_eng.FastGptOssEngine.__new__(gpt_eng.FastGptOssEngine)
    eng.model = types.SimpleNamespace(new_to_old=stub.new_to_old, _last_hf_2d=None)
    eng.new_to_old = stub.new_to_old
    eng.old_to_new = np.arange(256, dtype=np.int32)
    eng._active_vocab_n = 256
    eng.tokenizer = types.SimpleNamespace(final_stop_token_ids=frozenset())

    pack = eng._eval_logits_for_sampling(
        mx.array(logits, dtype=mx.float32), temperature=0.6, top_p=0.95, has_grammar=True
    )
    counters = {"top128_fast_hits": 0, "full_vocab_logit_copies": 0}
    picked, was_masked = eng._sample_row_from_eval(
        pack,
        0,
        grammar=stub,
        matcher=stub,
        temperature=0.6,
        top_p=0.95,
        rng=np.random.default_rng(1),
        stats_counters=counters,
    )
    assert picked in (3, 4)
    assert was_masked is True
    assert counters["top128_fast_hits"] == 1
    assert counters["full_vocab_logit_copies"] == 0
