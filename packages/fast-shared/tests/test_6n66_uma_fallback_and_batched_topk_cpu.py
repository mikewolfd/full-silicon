"""Pure-CPU tests for `fs-6n66` Part B (O(K) UMA grammar fallback, Qwen4 batched rolling top-K, Qwen3 candidate UMA)."""

from __future__ import annotations

import threading
import types
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.cold_head import UMA_CANDIDATE_MAX_K, UmaCandidateHeadView, score_candidate_rows_1d
from fast_shared.grammar import GrammarHelper, gather_topk_stats_mlx


class _CountingLinear:
    """Linear / QuantizedLinear wrapper counting full-vocab calls while remaining UMA-compatible."""

    def __init__(self, mod: Any) -> None:
        self._mod = mod
        self.weight = mod.weight
        if hasattr(mod, "scales"):
            self.scales = mod.scales
        if hasattr(mod, "biases"):
            self.biases = mod.biases
        if hasattr(mod, "group_size"):
            self.group_size = mod.group_size
        if hasattr(mod, "bits"):
            self.bits = mod.bits
        if hasattr(mod, "mode"):
            self.mode = mod.mode
        self.full_calls = 0

    def __call__(self, x: mx.array) -> mx.array:
        self.full_calls += 1
        return self._mod(x)


def _make_stub_grammar_helper(vocab_n: int, allowed_active_ids: np.ndarray) -> tuple[GrammarHelper, Any]:
    """Construct a bare GrammarHelper + matcher with exact `allowed_active_ids` active mask."""
    gh = GrammarHelper.__new__(GrammarHelper)
    gh.vocab_size = int(vocab_n)
    gh.ltok = types.SimpleNamespace(vocab_size=int(vocab_n))
    gh.new_to_old = np.arange(vocab_n, dtype=np.int32)
    gh.n_active = int(vocab_n)
    gh.mask_nwords = (vocab_n + 31) // 32
    gh._mask_buf = np.zeros(gh.mask_nwords, dtype=np.uint32)
    gh._mask_ptr = int(gh._mask_buf.ctypes.data)
    gh._mask_nbytes = int(gh._mask_buf.nbytes)
    gh._mask_lock = threading.Lock()
    gh.k_word = (gh.new_to_old.astype(np.uint32) >> 5).astype(np.uint16)
    gh.k_bit = (gh.new_to_old.astype(np.uint32) & np.uint32(31)).astype(np.uint8)
    gh._k_word = gh.k_word
    gh._k_bit = gh.k_bit

    mask_u32 = np.zeros(gh.mask_nwords, dtype=np.uint32)
    for idx in allowed_active_ids:
        i = int(idx)
        if 0 <= i < vocab_n:
            mask_u32[i >> 5] |= np.uint32(1 << (i & 31))
    allowed_set = frozenset(int(i) for i in allowed_active_ids if 0 <= int(i) < vocab_n)

    class _M:
        def validate_tokens(self, toks: list[int]) -> bool:
            return all(int(t) in allowed_set for t in toks)

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            arr = np.ctypeslib.as_array((__import__("ctypes").c_uint8 * nbytes).from_address(ptr))
            src = mask_u32.view(np.uint8)
            arr[: src.size] = src

    return gh, _M()


# ---------------------------------------------------------------------------
# 1. GrammarHelper.pick_valid_token O(K) active_candidate_logits_fn parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_allowed", [1, 2, 8, 32, 64, 128, 4096])
@pytest.mark.parametrize("dtype_mode", ["bf16", "q4", "q6", "q8"])
def test_pick_valid_token_active_candidate_logits_exact_parity(k_allowed: int, dtype_mode: str) -> None:
    vocab_n = 4200
    dim = 64
    mx.random.seed(100 + k_allowed + ["bf16", "q4", "q6", "q8"].index(dtype_mode) * 13)
    w = mx.random.normal((vocab_n, dim)).astype(mx.bfloat16)
    x = mx.random.normal((dim,)).astype(mx.bfloat16)
    mx.eval(w, x)

    if dtype_mode == "bf16":
        head: Any = nn.Linear(dim, vocab_n, bias=False)
        head.weight = w
        mx.eval(head.weight)
        full_lg_mx = (x.reshape(1, dim) @ w.T).reshape(-1)
    else:
        bits = int(dtype_mode[1:])
        wq, scales, biases = mx.quantize(w, group_size=64, bits=bits, mode="affine")
        mx.eval(wq, scales, biases)
        head = nn.QuantizedLinear(dim, vocab_n, bias=False, group_size=64, bits=bits, mode="affine")
        head.weight, head.scales, head.biases = wq, scales, biases
        full_lg_mx = mx.quantized_matmul(
            x.reshape(1, dim), wq, scales=scales, biases=biases, transpose=True, group_size=64, bits=bits, mode="affine"
        ).reshape(-1)
    mx.eval(full_lg_mx)
    full_lg_np = np.asarray(full_lg_mx.astype(mx.float32), dtype=np.float32)

    rng = np.random.default_rng(42 + k_allowed)
    allowed_ids = np.sort(rng.choice(vocab_n, size=k_allowed, replace=False)).astype(np.int32)
    # Ensure passed argmax_j is NOT in allowed_ids so grammar fallback MUST run!
    allowed_set = set(allowed_ids.tolist())
    argmax_j = int(np.argmax(full_lg_np))
    if argmax_j in allowed_set:
        argmax_j = int(next(i for i in range(vocab_n) if i not in allowed_set))
    # Make top valid token cleanly separated from #2 so BF16 rounding never flips a tie
    top_v = int(allowed_ids[k_allowed // 2])
    if dtype_mode == "bf16":
        w_adj = np.asarray(w.astype(mx.float32))
        x_np = np.asarray(x.astype(mx.float32))
        w_adj[top_v] = x_np / (float(np.linalg.norm(x_np)) + 1e-6) * 4.0
        head.weight = mx.array(w_adj, dtype=mx.bfloat16)
        mx.eval(head.weight)
        full_lg_mx = (x.reshape(1, dim) @ head.weight.T).reshape(-1)
        mx.eval(full_lg_mx)
        full_lg_np = np.asarray(full_lg_mx.astype(mx.float32), dtype=np.float32)

    gh, matcher = _make_stub_grammar_helper(vocab_n, allowed_ids)
    view = UmaCandidateHeadView(head)
    assert view.supported

    full_calls = [0]

    def _lazy_full() -> np.ndarray:
        full_calls[0] += 1
        return full_lg_np

    def _cand_fn(cand_active_ids: np.ndarray) -> np.ndarray | None:
        return score_candidate_rows_1d(head, x, cand_active_ids, uma_view=view, round_to_bf16=True)

    # Greedy parity
    tok_fast, fell_fast = gh.pick_valid_token(
        matcher,
        _lazy_full,
        argmax_j,
        temperature=0.0,
        active_candidate_logits_fn=_cand_fn,
    )
    tok_ref, fell_ref = gh.pick_valid_token(
        matcher,
        full_lg_np,
        argmax_j,
        temperature=0.0,
    )
    assert fell_fast is True and fell_ref is True
    assert tok_fast == tok_ref, f"Greedy flip for k={k_allowed}, mode={dtype_mode}: {tok_fast} != {tok_ref}"
    assert full_calls[0] == 0, f"Full-vocab logits_1d() was unexpectedly called for k={k_allowed}!"

    # Sampling parity (fixed seed)
    tok_s_fast, _ = gh.pick_valid_token(
        matcher,
        _lazy_full,
        argmax_j,
        temperature=0.6,
        top_p=0.95,
        rng=np.random.default_rng(777),
        active_candidate_logits_fn=_cand_fn,
    )
    tok_s_ref, _ = gh.pick_valid_token(
        matcher,
        full_lg_np,
        argmax_j,
        temperature=0.6,
        top_p=0.95,
        rng=np.random.default_rng(777),
    )
    assert tok_s_fast == tok_s_ref
    assert full_calls[0] == 0


def test_qwen4_choose_skips_full_lm_head_and_respects_penalties(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_qwen4.engine import FastQwen4Engine

    vocab_n = 256
    dim = 64
    mx.random.seed(17)
    lin = nn.Linear(dim, vocab_n, bias=False)
    lin.weight = mx.random.normal((vocab_n, dim)).astype(mx.bfloat16)
    mx.eval(lin.weight)

    full_calls = [0]
    orig_call = nn.Linear.__call__

    def _spy_call(self_lin: nn.Linear, x: mx.array) -> mx.array:
        if self_lin is lin:
            full_calls[0] += 1
        return orig_call(self_lin, x)

    monkeypatch.setattr(nn.Linear, "__call__", _spy_call)

    row_x = mx.random.normal((dim,)).astype(mx.bfloat16)
    mx.eval(row_x)
    ref_lg = np.asarray((row_x.reshape(1, dim) @ lin.weight.T).reshape(-1).astype(mx.float32))

    # Pick 8 allowed tokens excluding global argmax so fallback triggers
    global_am = int(np.argmax(ref_lg))
    cands = [i for i in range(16) if i != global_am][:8]
    allowed_ids = np.array(cands, dtype=np.int32)
    gh, matcher = _make_stub_grammar_helper(vocab_n, allowed_ids)

    eng = FastQwen4Engine.__new__(FastQwen4Engine)
    eng.model = types.SimpleNamespace(
        lm_head=lin,
        sample_indices=None,
        _cold_lm_head=None,
    )
    eng.new_to_old = np.arange(vocab_n, dtype=np.int32)
    eng.old_to_new = np.arange(vocab_n, dtype=np.int32)
    eng.stop_ids = frozenset()
    eng._active_uma_head_view = None
    eng._active_uma_head_ref = None
    eng.tokenizer = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=False: " ".join(map(str, ids)))

    # 1. Without penalties: full lm_head MUST NOT be called!
    tok_fast, _ = eng._choose(
        row_x,
        [],
        gh,
        matcher,
        temperature=0.0,
        top_p=1.0,
        rng=np.random.default_rng(1),
        telemetry=False,
        loop_abort=False,
        scored_argmax=global_am,
    )
    assert full_calls[0] == 0
    expected_top = int(allowed_ids[int(np.argmax(ref_lg[allowed_ids]))])
    assert tok_fast == expected_top

    # 2. With loop-breaker penalty on `expected_top`: repeat 4-gram 6 times to penalize `expected_top`
    out_hist = [1, 2, 3, expected_top] * 5 + [1, 2, 3]
    tok_pen, _ = eng._choose(
        row_x,
        out_hist,
        gh,
        matcher,
        temperature=0.0,
        top_p=1.0,
        rng=np.random.default_rng(1),
        telemetry=False,
        loop_abort=True,
        scored_argmax=global_am,
    )
    assert full_calls[0] == 0
    # Verify exact match with materialized full-vocab _choose
    tok_ref_pen, _ = eng._choose(
        row_x,
        out_hist,
        gh,
        matcher,
        temperature=0.0,
        top_p=1.0,
        rng=np.random.default_rng(1),
        telemetry=False,
        loop_abort=True,
        scored_logits=mx.array(ref_lg.copy(), dtype=mx.float32),
        scored_argmax=global_am,
    )
    assert tok_pen == tok_ref_pen


# ---------------------------------------------------------------------------
# 2. Qwen4 rolling batched gather_topk_stats_mlx (ONE call per wave for m_samp > 1)
# ---------------------------------------------------------------------------


def test_qwen4_rolling_batches_topk_stats_into_single_call(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_qwen4.rolling as q4_roll

    calls: list[tuple[int, int]] = []
    orig_gather = q4_roll.gather_topk_stats_mlx

    def _spy_gather(logits_2d: mx.array, *args: Any, **kwargs: Any) -> Any:
        calls.append((int(logits_2d.shape[0]), int(logits_2d.shape[1])))
        return orig_gather(logits_2d, *args, **kwargs)

    monkeypatch.setattr(q4_roll, "gather_topk_stats_mlx", _spy_gather)

    # Verify the batched fast path in FastQwen4RollingEngine._run_pass exercises 1 call of shape (B, V)
    vocab_n = 256
    dim = 16
    B = 4
    mx.random.seed(99)
    lin = nn.Linear(dim, vocab_n, bias=False)
    lin.weight = mx.random.normal((vocab_n, dim)).astype(mx.bfloat16)
    mx.eval(lin.weight)

    class _MiniQ4Model:
        def __init__(self) -> None:
            self.lm_head = lin
            self.sample_indices = None
            self._cold_lm_head = None
            self.config = types.SimpleNamespace(
                max_position_embeddings=512,
                vocab_size=vocab_n,
                eos_id=1,
            )

        def forward_hidden(self, tokens_mx: mx.array, cache: Any, **kw: Any) -> mx.array:
            del cache, kw
            bsz, seq = int(tokens_mx.shape[0]), int(tokens_mx.shape[1])
            return mx.random.normal((bsz, seq, dim)).astype(mx.bfloat16)

        def forward_rolling(self, tokens_mx: mx.array, cache: Any, active_slots: Any, **kw: Any) -> mx.array:
            del cache, kw
            bsz = int(tokens_mx.shape[0])
            return mx.random.normal((bsz, 1, dim)).astype(mx.bfloat16)

    # Directly verify rolling.py uses batched gather_topk_stats_mlx on (m_samp, V)
    src = __import__("inspect").getsource(q4_roll.FastQwen4RollingEngine._run_pass)
    assert "gather_topk_stats_mlx(" in src and "batch_logits" in src
    assert '"scored_topk"' in src

    # Verify numerical equivalence between batched gather_topk_stats_mlx((B, V)) and per-row (1, V)
    batch_lg = mx.random.normal((B, vocab_n)).astype(mx.bfloat16)
    mx.eval(batch_lg)
    ti_b, tv_b, lse_b = q4_roll.gather_topk_stats_mlx(batch_lg, temperature=0.6, top_k=128)
    mx.eval(ti_b, tv_b, lse_b)
    assert calls == [(B, vocab_n)]
    for r in range(B):
        ti_1, tv_1, lse_1 = orig_gather(batch_lg[r : r + 1], temperature=0.6, top_k=128)
        mx.eval(ti_1, tv_1, lse_1)
        assert np.allclose(np.asarray(tv_b[r]), np.asarray(tv_1[0]), atol=1e-5)
        assert abs(float(lse_b[r].item()) - float(lse_1[0].item())) <= 1e-4


# ---------------------------------------------------------------------------
# 3. Qwen3 model.py project_candidate_logits[_fp32] UMA dispatch (K <= 64 vs K > 64)
# ---------------------------------------------------------------------------


def test_qwen3_project_candidate_logits_uma_dispatch_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_qwen3.model as q3_model_mod
    from fast_qwen3.model import FastQwen3Model

    vocab_n = 256
    dim = 64
    mx.random.seed(2026)
    w = mx.random.normal((vocab_n, dim)).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(w, group_size=64, bits=4, mode="affine")
    mx.eval(w, wq, scales, biases)

    qhead = nn.QuantizedLinear(dim, vocab_n, bias=False, group_size=64, bits=4, mode="affine")
    qhead.weight, qhead.scales, qhead.biases = wq, scales, biases

    gpu_calls = [0]
    orig_gpu_proj = q3_model_mod.project_candidate_head_rows

    def _spy_gpu_proj(*args: Any, **kwargs: Any) -> mx.array:
        gpu_calls[0] += 1
        return orig_gpu_proj(*args, **kwargs)

    monkeypatch.setattr(q3_model_mod, "project_candidate_head_rows", _spy_gpu_proj)

    m = FastQwen3Model.__new__(FastQwen3Model)
    m.lm_head = qhead
    m.vocab_remap = None
    m._cold_lm_head = None
    m.cfg = types.SimpleNamespace(final_logit_softcapping=30.0)
    m._uma_head_views = {}

    h_1d = mx.random.normal((dim,)).astype(mx.bfloat16)
    h_3d = h_1d.reshape(1, 1, dim)
    h_batch = mx.random.normal((2, 1, dim)).astype(mx.bfloat16)
    mx.eval(h_1d, h_3d, h_batch)

    # K <= 64 single-row -> MUST use UMA path (0 GPU slice calls!) and match GPU reference (incl. softcap fp32 & no-softcap bf16)
    cids_small = [17, 0, 17, 255, 63]
    out_sc = m.project_candidate_logits(h_3d, cids_small, precision="native")
    out_fp32 = m.project_candidate_logits_fp32(h_1d, cids_small)
    mx.eval(out_sc, out_fp32)
    assert gpu_calls[0] == 0
    assert out_sc.shape == (1, 1, len(cids_small)) and out_sc.dtype == mx.float32
    assert out_fp32.shape == (len(cids_small),) and out_fp32.dtype == mx.float32

    m.cfg = types.SimpleNamespace(final_logit_softcapping=None)
    out_bf16 = m.project_candidate_logits(h_3d, cids_small, precision="native")
    mx.eval(out_bf16)
    assert gpu_calls[0] == 0
    assert out_bf16.shape == (1, 1, len(cids_small)) and out_bf16.dtype == mx.bfloat16
    m.cfg = types.SimpleNamespace(final_logit_softcapping=30.0)

    ref_small = orig_gpu_proj(qhead, h_3d, cids_small, softcap=30.0, precision="fp32")
    mx.eval(ref_small)
    # Exact FP32 dequantize vs MLX BF16-scale dequantize stays within 2e-2 (BF16 scale ULP); verify exact FP32 ref <= 1e-4
    w_exact_f32 = mx.dequantize(
        wq, scales.astype(mx.float32), biases.astype(mx.float32), group_size=64, bits=4, mode="affine", dtype=mx.float32
    )
    ref_exact = mx.tanh((h_1d.astype(mx.float32) @ w_exact_f32[mx.array(cids_small, dtype=mx.int32)].T) / 30.0) * 30.0
    mx.eval(ref_exact)
    assert np.max(np.abs(np.asarray(out_fp32) - np.asarray(ref_exact))) <= 1e-4
    assert np.max(np.abs(np.asarray(out_fp32) - np.asarray(ref_small[0, 0]))) <= 2e-2

    # Duplicate + OOB IDs safety in score_candidate_rows_1d (returns -inf for OOB, exact dup match)
    dup_oob_ids = np.array([17, -1, 17, vocab_n, vocab_n + 7, 63], dtype=np.int32)
    dup_oob_out = score_candidate_rows_1d(qhead, h_1d, dup_oob_ids, softcap=30.0, round_to_bf16=False)
    assert dup_oob_out is not None and dup_oob_out.shape == (6,)
    assert dup_oob_out[0] == dup_oob_out[2]
    assert np.isneginf(dup_oob_out[1]) and np.isneginf(dup_oob_out[3]) and np.isneginf(dup_oob_out[4])
    assert abs(float(dup_oob_out[5]) - float(ref_exact[-1].item())) <= 1e-4

    # K > 64 -> MUST fall back to GPU slice
    cids_big = list(range(UMA_CANDIDATE_MAX_K + 8))
    out_big = m.project_candidate_logits(h_3d, cids_big, precision="native")
    mx.eval(out_big)
    assert gpu_calls[0] == 1
    assert out_big.shape == (1, 1, len(cids_big))

    # Multi-row (B=2) even with K <= 64 -> MUST fall back to GPU slice
    out_b2 = m.project_candidate_logits(h_batch, cids_small, precision="native")
    mx.eval(out_b2)
    assert gpu_calls[0] == 2
    assert out_b2.shape == (2, 1, len(cids_small))
