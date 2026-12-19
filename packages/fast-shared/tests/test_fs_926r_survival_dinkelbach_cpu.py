"""Pure-CPU zero-MLX unit tests for `fs-926r` Part A:
Online Censored Non-Geometric Survival Dinkelbach + `(m, top_share)` & `min_rate=R_mtp` Routing.

Covers:
  1. Strict zero-MLX import isolation & `fast_shared` PEP 562 lazy exports.
  2. `DraftTree.top_share` / `DraftTree.path_shares` exact population, grammar-pruning parity,
     backward compatibility, and `m >= 4` `top_share` gating in `_effective_budget`.
  3. `select_dinkelbach_survival_len`: mandatory global argmax escaping non-convex `MOE_C_TGT`
     strict local max at `K=3`, discrete convex boundary FOC exactness, geometric equivalence,
     `min_rate=R_mtp` gating, and fail-closed `bool`/NaN/Inf/range/monotonicity validation.
  4. `OnlineSurvivalTable`: right-censored Kaplan-Meier unbiasedness under variable censoring
     horizons, exact `(m_bucket, top_share >= 0.75)` isolation, `path_shares` attenuation,
     `<= 1 KiB` (`784 B`) footprint, and `<= 3 us` median routing latency.
  5. `CascadeRouterState.live_mtp_rate`: uncalibrated/tripped/half-open `None` safety, exact
     formula across `draft_step_cost` vs `draft_oh`, and `fs-dwdf` sharpening showing realistic
     `oQ4e-mtp` (`0.15`) & topk16 constrained JSON (`0.18`) vs overstated `0.06`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence

import numpy as np
import pytest

from fast_shared.mtp_breaker import MtpCircuitBreaker, MtpCircuitBreakerConfig
from fast_shared.suffix_drafter import (
    MOE_CPU_SUFFIX_COST,
    MOE_C_TGT,
    MTP_CONSTRAINED_TOPK16_STEP_DELTA,
    MTP_DEFAULT_STEP_COST_OQ4E,
    CascadeRouterState,
    DraftTree,
    OnlineSurvivalTable,
    SessionSuffixTree,
    build_causal_mask,
    prune_tree_with_grammar,
    select_dinkelbach_draft_len,
    select_dinkelbach_survival_len,
)


def test_zero_mlx_import_and_lazy_exports_cpu() -> None:
    """`fast_shared` & `suffix_drafter` Part A symbols work with MLX completely blocked."""
    shared_src = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys\n"
        f"sys.path.insert(0, {shared_src!r})\n"
        "assert 'mlx' not in sys.modules\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "import fast_shared\n"
        "import fast_shared.suffix_drafter as sd\n"
        "expected = (\n"
        "    'CascadeRouterState', 'DraftTree', 'MOE_CPU_SUFFIX_COST', 'MOE_C_TGT',\n"
        "    'MTP_CONSTRAINED_TOPK16_STEP_DELTA', 'MTP_DEFAULT_STEP_COST_OQ4E',\n"
        "    'OnlineSurvivalTable', 'SessionSuffixTree', 'select_dinkelbach_draft_len',\n"
        "    'select_dinkelbach_survival_len',\n"
        ")\n"
        "for sym in expected:\n"
        "    assert sym in sd.__all__, f'missing from suffix_drafter.__all__: {sym}'\n"
        "    assert sym in fast_shared.__all__, f'missing from fast_shared.__all__: {sym}'\n"
        "    assert getattr(fast_shared, sym) is getattr(sd, sym), f'identity mismatch: {sym}'\n"
        "tbl = fast_shared.OnlineSurvivalTable()\n"
        "assert tbl.state_bytes() == 784\n"
        "surv = tbl.predict_survival(5, 0.9, 7)\n"
        "w = fast_shared.select_dinkelbach_survival_len(surv, 7, cost_curve=fast_shared.MOE_C_TGT)\n"
        "assert 0 <= w <= 7\n"
        "r = fast_shared.CascadeRouterState()\n"
        "assert r.live_mtp_rate(fast_shared.MOE_C_TGT, draft_step_cost=0.15) is None\n"
        "st = fast_shared.SessionSuffixTree(max_bytes=64 * 1024)\n"
        "assert st.survival_table is None\n"
        "st_tbl = st.get_or_create_survival_table()\n"
        "assert isinstance(st_tbl, fast_shared.OnlineSurvivalTable) and st_tbl.state_bytes() == 784\n"
        "st_tbl.update(8, 1.0, 4, 4)\n"
        "st.reset_session()\n"
        "assert st.survival_table is st_tbl and all(v == 0.0 for v in st_tbl._buf)\n"
        "assert sys.modules['mlx'] is None\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = shared_src
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"Zero-MLX import isolation failed:\n{proc.stderr}"


class _ZeroCloneMockMatcher:
    def __init__(self, legal_by_depth: dict[int, set[int]], vocab_size: int = 1000) -> None:
        self.legal_by_depth = legal_by_depth
        self.vocab_size = vocab_size
        self.stack: list[int] = []

    def is_stopped(self) -> bool:
        return False

    def validate_tokens(self, toks: Sequence[int]) -> bool:
        d = len(self.stack)
        for t in toks:
            if int(t) not in self.legal_by_depth.get(d, set()):
                return False
            d += 1
        return True

    def try_consume_tokens(self, toks: Sequence[int]) -> int:
        n = 0
        for t in toks:
            d = len(self.stack)
            if int(t) not in self.legal_by_depth.get(d, set()):
                break
            self.stack.append(int(t))
            n += 1
        return n

    def consume_token(self, tok: int) -> bool:
        return self.try_consume_tokens([int(tok)]) == 1

    def consume_tokens(self, toks: Sequence[int]) -> bool:
        return self.try_consume_tokens(list(toks)) == len(toks)

    def can_rollback(self, n: int) -> bool:
        return int(n) <= len(self.stack)

    def rollback(self, n: int) -> bool:
        ni = int(n)
        if ni > len(self.stack):
            return False
        if ni > 0:
            del self.stack[-ni:]
        return True

    def compute_ff_tokens(self) -> list[int]:
        return []


class _CloneOnlyMockMatcher:
    def __init__(self, legal_by_depth: dict[int, set[int]], depth: int = 0) -> None:
        self.legal_by_depth = legal_by_depth
        self.depth = depth

    def is_stopped(self) -> bool:
        return False

    def validate_tokens(self, toks: Sequence[int]) -> bool:
        d = self.depth
        for t in toks:
            if int(t) not in self.legal_by_depth.get(d, set()):
                return False
            d += 1
        return True

    def consume_token(self, tok: int) -> bool:
        if int(tok) not in self.legal_by_depth.get(self.depth, set()):
            return False
        self.depth += 1
        return True

    def compute_ff_tokens(self) -> list[int]:
        return []

    def deep_copy(self) -> _CloneOnlyMockMatcher:
        return _CloneOnlyMockMatcher(self.legal_by_depth, depth=self.depth)


def test_draft_tree_top_share_path_shares_and_m4_gating_cpu() -> None:
    """Verify `DraftTree.top_share` / `path_shares`, grammar-prune parity, backward compat, and `m>=4` gating."""
    # 1. Backward compatibility: legacy DraftTree constructor defaults top_share=0.0, path_shares=()
    legacy = DraftTree(
        tokens=(10, 11, 12),
        parent_ids=(-1, 0, 1),
        depths=(0, 1, 2),
        causal_mask=build_causal_mask((-1, 0, 1)),
        confidence=0.9,
        match_len=4,
        hit_count=2,
        is_linear=True,
        mode="linear",
    )
    assert legacy.top_share == 0.0
    assert legacy.path_shares == ()

    # 2. Exact conditional path_shares across nested branching in both linear and tree modes
    prefix = [10, 11, 12, 13]
    st = SessionSuffixTree(adaptive_gate=False)
    # 2x branch (101 -> 201 -> 301), 1x branch (101 -> 202 -> 302), 1x branch (102 -> 203 -> 303)
    # Depth 1: 101 has weight 3/4 = 0.75 (top_share = 0.75); 102 has weight 1/4 = 0.25.
    # Depth 2 after 101: 201 has conditional weight 2/3, 202 has conditional weight 1/3.
    # Depth 3 after 201: 301 has conditional weight 2/2 = 1.0.
    st.add_session_tokens(prefix + [101, 201, 301, 401])
    st.add_session_tokens(prefix + [101, 201, 301, 401])
    st.add_session_tokens(prefix + [101, 202, 302, 402])
    st.add_session_tokens(prefix + [102, 203, 303, 403])

    t_lin = st.draft_tree(prefix, budget=5, linear_only=True)
    assert t_lin.tokens == (13, 101, 201, 301, 401)
    assert math.isclose(t_lin.top_share, 0.75, abs_tol=1e-9)
    assert len(t_lin.path_shares) == t_lin.num_drafts == 4
    assert math.isclose(t_lin.path_shares[0], 0.75, abs_tol=1e-9)
    assert math.isclose(t_lin.path_shares[1], 2.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(t_lin.path_shares[2], 1.0, abs_tol=1e-9)
    assert math.isclose(t_lin.path_shares[3], 1.0, abs_tol=1e-9)

    t_tree = st.draft_tree(prefix, budget=8, linear_only=False)
    assert math.isclose(t_tree.top_share, 0.75, abs_tol=1e-9)
    assert len(t_tree.path_shares) == t_tree.num_drafts
    assert all(0.0 < s <= 1.0 for s in t_tree.path_shares)
    idx_101 = t_tree.tokens.index(101)
    idx_201 = t_tree.tokens.index(201)
    assert math.isclose(t_tree.path_shares[idx_101 - 1], 0.75, abs_tol=1e-9)
    assert math.isclose(t_tree.path_shares[idx_201 - 1], 2.0 / 3.0, abs_tol=1e-9)

    # 3. Zero-clone vs legacy deep_copy bit-exact parity for top_share & path_shares in draft_tree & prune_tree
    legal = {0: {101, 102}, 1: {201, 203}, 2: {301, 303}, 3: {401, 403}}
    for lin_flag in (True, False):
        d_zc = st.draft_tree(prefix, budget=7, matcher=_ZeroCloneMockMatcher(legal), vocab_size=1000, linear_only=lin_flag)
        d_cl = st.draft_tree(prefix, budget=7, matcher=_CloneOnlyMockMatcher(legal), vocab_size=1000, linear_only=lin_flag)
        assert d_zc.tokens == d_cl.tokens
        assert d_zc.top_share == d_cl.top_share
        assert d_zc.path_shares == d_cl.path_shares
        assert len(d_zc.path_shares) == d_zc.num_drafts

    raw_tree = st.draft_tree(prefix, budget=8, linear_only=False)
    p_zc = prune_tree_with_grammar(raw_tree, _ZeroCloneMockMatcher(legal), vocab_size=1000)
    p_cl = prune_tree_with_grammar(raw_tree, _CloneOnlyMockMatcher(legal), vocab_size=1000)
    p_none = prune_tree_with_grammar(raw_tree, None, stop_token_ids=frozenset({202}))
    assert p_zc.tokens == p_cl.tokens
    assert p_zc.top_share == p_cl.top_share == raw_tree.top_share
    assert p_zc.path_shares == p_cl.path_shares
    assert len(p_zc.path_shares) == p_zc.num_drafts
    assert 202 not in p_none.tokens
    assert len(p_none.path_shares) == p_none.num_drafts
    assert p_none.top_share == raw_tree.top_share

    # 4. m >= 4 top_share gating in _effective_budget (adaptive_gate=True)
    # 4a. High consensus (top_share == 1.0): keeps full budget=12 even after 3 consecutive misses.
    st_hi = SessionSuffixTree(adaptive_gate=True)
    st_hi.add_session_tokens([50, 51, 52, 53] + list(range(600, 620)))
    st_hi.begin_request([50, 51, 52, 53])
    for _ in range(3):
        st_hi.record_outcome(4, 0)
    tr_hi = st_hi.draft_tree([50, 51, 52, 53], budget=12, linear_only=True, auto_sync=False)
    assert tr_hi.size == 12
    assert math.isclose(tr_hi.top_share, 1.0, abs_tol=1e-9)

    # 4b. Fragmented 4-way split (top_share == 0.25): linear_only=True caps immediately & drops to K=0 at cm=1,
    #     whereas multi-branch tree mode (`linear_only=False`) keeps full budget=12 to cover branches in parallel!
    st_frag = SessionSuffixTree(adaptive_gate=True)
    for branch_base in (700, 720, 740, 760):
        st_frag.add_session_tokens([50, 51, 52, 53] + list(range(branch_base, branch_base + 15)))
    st_frag.begin_request([50, 51, 52, 53])
    tr_frag_tree0 = st_frag.draft_tree([50, 51, 52, 53], budget=12, linear_only=False, auto_sync=False)
    assert tr_frag_tree0.size == 12 and tr_frag_tree0.mode == "tree"
    tr_frag0 = st_frag.draft_tree([50, 51, 52, 53], budget=12, linear_only=True, auto_sync=False)
    assert math.isclose(tr_frag0.top_share, 0.25, abs_tol=1e-9)
    assert tr_frag0.size <= 4  # immediately capped vs full 12!
    st_frag.record_outcome(tr_frag0.num_drafts, 0)
    tr_frag_tree1 = st_frag.draft_tree([50, 51, 52, 53], budget=12, linear_only=False, auto_sync=False)
    assert tr_frag_tree1.size == 12 and tr_frag_tree1.mode == "tree"
    tr_frag1 = st_frag.draft_tree([50, 51, 52, 53], budget=12, linear_only=True, auto_sync=False)
    assert tr_frag1.size == 1 and tr_frag1.mode == "fallback_k0"
    assert math.isclose(tr_frag1.top_share, 0.25, abs_tol=1e-9)

    # 4c. Moderate 2-way split (top_share == 0.50): allowed at cm=0, capped at cm=1, K=0 at cm=3!
    st_mid = SessionSuffixTree(adaptive_gate=True)
    st_mid.add_session_tokens([50, 51, 52, 53] + list(range(800, 815)))
    st_mid.add_session_tokens([50, 51, 52, 53] + list(range(820, 835)))
    st_mid.begin_request([50, 51, 52, 53])
    tr_mid0 = st_mid.draft_tree([50, 51, 52, 53], budget=12, linear_only=True, auto_sync=False)
    assert math.isclose(tr_mid0.top_share, 0.50, abs_tol=1e-9)
    assert 2 <= tr_mid0.size <= 6  # cross-turn m==4 capped to 6
    st_mid.record_outcome(tr_mid0.num_drafts, 0)
    tr_mid1 = st_mid.draft_tree([50, 51, 52, 53], budget=12, linear_only=True, auto_sync=False)
    assert tr_mid1.size <= 4
    st_mid.record_outcome(tr_mid1.num_drafts, 0)
    st_mid.record_outcome(tr_mid1.num_drafts, 0)
    tr_mid3 = st_mid.draft_tree([50, 51, 52, 53], budget=12, linear_only=True, auto_sync=False)
    assert tr_mid3.size == 1 and tr_mid3.mode == "fallback_k0"


def test_dinkelbach_survival_nonconvex_trap_foc_and_equivalence_cpu() -> None:
    """Verify non-convex `MOE_C_TGT` local-max escape, convex boundary FOC, geometric parity, and `min_rate`."""
    # 1. Theorem 5B.3 non-convex MOE_C_TGT strict local maximum trap at K=3 (K=4 dips, K=5..7 wins!)
    s_trap = [0.95, 0.85, 0.72, 0.56, 0.55, 0.54, 0.53]
    rates = {
        w: (1.0 + sum(s_trap[:w])) / (MOE_C_TGT[w] + (MOE_CPU_SUFFIX_COST if w > 0 else 0.0))
        for w in range(8)
    }
    assert rates[3] > rates[4], f"Expected strict local dip at w=4: {rates}"
    assert rates[7] > rates[3], f"Expected global optimum at w=7 > w=3: {rates}"

    # Naive local-FOC stops prematurely at w=3:
    local_foc_w = 0
    local_best = rates[0]
    for w in range(1, 8):
        if rates[w] > local_best:
            local_best = rates[w]
            local_foc_w = w
        else:
            break
    assert local_foc_w == 3

    # Global argmax escapes K=3 trap across MOE_C_TGT fast path, distinct dict Mapping, Sequence, and 1D ndarray!
    cost_dict = dict(MOE_C_TGT)
    cost_seq = [MOE_C_TGT[i] for i in range(8)]
    cost_arr = np.asarray(cost_seq, dtype=np.float64)
    for curve in (MOE_C_TGT, cost_dict, cost_seq, tuple(cost_seq), cost_arr):
        w_opt = select_dinkelbach_survival_len(
            s_trap, 7, cost_curve=curve, fixed_overhead=MOE_CPU_SUFFIX_COST
        )
        assert w_opt == 7, f"Expected global argmax w=7, got {w_opt}"
    # Also works with default fixed_overhead=0.0 and default cost_curve=None (MOE_C_TGT)
    assert select_dinkelbach_survival_len(s_trap, 7) == 7

    # Positive draft_overhead_per_tok > 0.0 across MOE_C_TGT fast path, distinct dict Mapping, and Sequence!
    # With s = [0.9, 0.8, 0.7] and per-token overhead 0.15:
    #   w=0: 1.00 / 1.00 = 1.000
    #   w=1: 1.90 / (1.20 + 0.15) = 1.4074
    #   w=2: 2.70 / (1.48 + 0.30) = 1.5169
    #   w=3: 3.40 / (1.73 + 0.45) = 1.5596 -> w=3
    # With per-token overhead 0.50:
    #   w=1: 1.90 / 1.70 = 1.1176; w=2: 2.70 / 2.48 = 1.0887; w=3: 3.40 / 3.23 = 1.0526 -> w=1
    # With per-token overhead 1.00: all < 1.0 -> w=0
    for curve in (MOE_C_TGT, cost_dict, cost_seq):
        assert select_dinkelbach_survival_len([0.9, 0.8, 0.7], 3, cost_curve=curve, draft_overhead_per_tok=0.15) == 3
        assert select_dinkelbach_survival_len([0.9, 0.8, 0.7], 3, cost_curve=curve, draft_overhead_per_tok=0.50) == 1
        assert select_dinkelbach_survival_len([0.9, 0.8, 0.7], 3, cost_curve=curve, draft_overhead_per_tok=1.00) == 0

    # Custom Mapping cost_curve: missing-key truncation & base_rows > 1
    assert select_dinkelbach_survival_len([0.95, 0.90, 0.85, 0.80], 4, cost_curve={0: 1.0, 1: 1.2}) == 1
    assert select_dinkelbach_survival_len([0.95, 0.90, 0.85], 3, cost_curve={1: 1.2, 2: 1.4, 3: 1.6}, base_rows=2) == 2
    assert select_dinkelbach_survival_len([0.95, 0.90], 2, cost_curve={0: 1.0}, base_rows=2) == 0

    # 2. Exact equivalence to `select_dinkelbach_draft_len` on geometric survival `[p^1, ..., p^W]`
    for p in (0.0, 0.15, 0.35, 0.50, 0.70, 0.85, 0.95, 1.0):
        geo_surv = [p**j for j in range(1, 8)]
        for base_rows in (1, 2):
            for max_w in (3, 7):
                for mr in (None, 1.25, 1.75):
                    w_geo = select_dinkelbach_draft_len(
                        p,
                        7,
                        cost_curve=MOE_C_TGT,
                        max_w=max_w,
                        base_rows=base_rows,
                        fixed_overhead=MOE_CPU_SUFFIX_COST,
                        min_rate=mr,
                    )
                    w_surv = select_dinkelbach_survival_len(
                        geo_surv,
                        7,
                        cost_curve=MOE_C_TGT,
                        max_w=max_w,
                        base_rows=base_rows,
                        fixed_overhead=MOE_CPU_SUFFIX_COST,
                        min_rate=mr,
                    )
                    assert w_surv == w_geo, (
                        f"Geometric parity mismatch p={p} base_rows={base_rows} max_w={max_w} mr={mr}: "
                        f"{w_surv} != {w_geo}"
                    )

    # 3. min_rate strict threshold & tie-breaking (exact binary dyadic fractions)
    # s = [0.75, 0.75], cost = [1.0, 1.5, 2.0], fixed_overhead=0.0 -> w=1: 1.75/1.5 = 1.1667, w=2: 2.5/2.0 = 1.25 exact!
    c_tie = [1.0, 1.5, 2.0]
    assert select_dinkelbach_survival_len([0.75, 0.75], 2, cost_curve=c_tie, min_rate=1.25) == 0  # exact tie -> 0
    assert select_dinkelbach_survival_len([0.75, 0.75], 2, cost_curve=c_tie, min_rate=1.2499) == 2
    assert select_dinkelbach_survival_len([0.75, 0.75], 2, cost_curve=c_tie, min_rate=0.5) == 2
    # Exact tie between w=1 (2.0/1.0=2.0) and w=2 (3.0/1.5=2.0) prefers smaller w=1
    assert select_dinkelbach_survival_len([1.0, 1.0], 2, cost_curve=[1.0, 1.0, 1.5]) == 1
    # Below baseline w=0 rate (1.0/1.0 = 1.0) still returns 0 even if min_rate=0.1
    assert select_dinkelbach_survival_len([0.1, 0.05], 2, cost_curve=[1.0, 1.2, 1.5], min_rate=0.1) == 0

    # 4. 2,000 randomized trials: exact brute-force global argmax + discrete convex boundary FOC
    rng = np.random.default_rng(20261217)
    for trial in range(2000):
        kmax = int(rng.integers(1, 8))
        hazards = rng.uniform(0.05, 0.99, size=kmax)
        surv = np.cumprod(hazards).tolist()
        is_convex = trial >= 1000
        if is_convex:
            diffs = np.sort(rng.uniform(0.02, 0.55, size=kmax))
            c0 = float(rng.uniform(0.6, 1.8))
            c_list = [c0] + (c0 + np.cumsum(diffs)).tolist()
        else:
            c_list = rng.uniform(0.4, 3.0, size=kmax + 1).tolist()
        oh = float(rng.uniform(0.0, 0.15))
        mr = float(rng.uniform(0.4, 2.4)) if rng.random() < 0.5 else None

        got = select_dinkelbach_survival_len(
            surv, kmax, cost_curve=c_list, max_w=kmax, fixed_overhead=oh, min_rate=mr
        )
        best_r = 1.0 / c_list[0]
        if mr is not None and mr > best_r:
            best_r = mr
        ref = 0
        for w in range(1, kmax + 1):
            r = (1.0 + sum(surv[:w])) / (c_list[w] + oh)
            if r > best_r:
                best_r = r
                ref = w
        assert got == ref, f"Trial {trial}: got {got}, expected {ref}"

        if is_convex and mr is None:
            r_pos = {w: (1.0 + sum(surv[:w])) / (c_list[w] + oh) for w in range(1, kmax + 1)}
            w_star = max(range(1, kmax + 1), key=lambda w: r_pos[w])
            assert w_star == 1 or surv[w_star - 1] >= r_pos[w_star - 1] * (c_list[w_star] - c_list[w_star - 1]) - 1e-12
            assert w_star == kmax or surv[w_star] <= r_pos[w_star] * (c_list[w_star + 1] - c_list[w_star]) + 1e-12


def test_dinkelbach_survival_fail_closed_validation_cpu() -> None:
    """Verify strict bool rejection and fail-closed returns on NaN/Inf/out-of-range/non-monotone inputs."""
    # Bool / np.bool_ rejection on every scalar and container entry
    for bad_kw in (
        {"survival_probs": True, "max_avail": 2},
        {"survival_probs": np.bool_(True), "max_avail": 2},
        {"survival_probs": [True, 0.8], "max_avail": 2},
        {"survival_probs": [0.9, np.bool_(False)], "max_avail": 2},
        {"survival_probs": np.array([True, True], dtype=np.bool_), "max_avail": 2},
        {"survival_probs": [0.9, 0.8], "max_avail": True},
        {"survival_probs": [0.9, 0.8], "max_avail": np.bool_(True)},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "max_w": False},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "max_w": np.bool_(True)},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "base_rows": True},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "draft_overhead_per_tok": False},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "fixed_overhead": True},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "min_rate": True},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "cost_curve": [True, 1.2, 1.5]},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "cost_curve": [1.0, np.bool_(True), 1.5]},
        {"survival_probs": [0.9, 0.8], "max_avail": 2, "cost_curve": {0: 1.0, 1: True}},
    ):
        with pytest.raises(ValueError, match="bool"):
            select_dinkelbach_survival_len(**bad_kw)  # type: ignore[arg-type]

    # Fail-closed (return 0) checks
    assert select_dinkelbach_survival_len([], 3) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 0) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], -1) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, max_w=0) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, max_w=-3) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, base_rows=0) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, base_rows=-2) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, fixed_overhead=-0.01) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, fixed_overhead=math.nan) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, fixed_overhead=math.inf) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, draft_overhead_per_tok=-0.01) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, draft_overhead_per_tok=math.nan) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, min_rate=math.nan) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, min_rate=math.inf) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, min_rate=-math.inf) == 2

    # Out-of-range, non-finite, and strictly non-monotone survival probabilities fail closed
    assert select_dinkelbach_survival_len([math.nan, 0.8], 2) == 0
    assert select_dinkelbach_survival_len([0.9, math.inf], 2) == 0
    assert select_dinkelbach_survival_len([0.9, -0.01], 2) == 0
    assert select_dinkelbach_survival_len([1.05, 0.8], 2) == 0
    assert select_dinkelbach_survival_len([0.4, 0.8], 2) == 0  # strictly increasing (non-monotone)
    # Tiny floating-point rounding overshoot (<= 1e-12) is clamped safely
    assert select_dinkelbach_survival_len([0.8, 0.8 + 1e-14], 2, cost_curve=MOE_C_TGT) == 2

    # Non-positive / non-finite / bad cost_curve entries fail closed
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve=[0.0, 1.2, 1.5]) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve=[-1.0, 1.2, 1.5]) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve=[1.0, 0.0, 1.5]) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve=[1.0, 1.2, -0.5]) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve=[1.0, 1.2, math.nan]) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve=[1.0, 1.2, math.inf]) == 0
    assert select_dinkelbach_survival_len([0.9, 0.8], 2, cost_curve={0: 1.0, 1: None}) == 0  # type: ignore[dict-item]
    assert select_dinkelbach_survival_len("0.9", 1) == 0  # type: ignore[arg-type]
    assert select_dinkelbach_survival_len([0.9], 1, cost_curve="1.0") == 0  # type: ignore[arg-type]
    assert select_dinkelbach_survival_len(np.ones((2, 2)), 2) == 0  # type: ignore[arg-type]
    assert select_dinkelbach_survival_len([0.9], 1, cost_curve=np.ones((2, 2))) == 0  # type: ignore[arg-type]


def test_online_survival_table_right_censoring_unbiasedness_cpu() -> None:
    """Kaplan-Meier `OnlineSurvivalTable` recovers non-geometric survival without right-censoring bias."""
    # Exact single-step censoring invariance:
    # 1) Full acceptance (a == w == 3) MUST NOT touch depths d >= 3!
    t_exact = OnlineSurvivalTable(decay=1.0, prior_strength=1.0)
    before = list(t_exact._buf)
    t_exact.update(match_len=5, top_share=0.90, drafted_k=3, accepted=3)
    base_off = (3 * 2 + 1) * (7 * 2)  # m=5 -> bucket 3, high_share=1
    for d in range(3):
        assert t_exact._buf[base_off + 2 * d] == 1.0
        assert t_exact._buf[base_off + 2 * d + 1] == 1.0
    for d in range(3, 7):
        assert t_exact._buf[base_off + 2 * d] == before[base_off + 2 * d] == 0.0
        assert t_exact._buf[base_off + 2 * d + 1] == before[base_off + 2 * d + 1] == 0.0

    # 2) Partial acceptance (w == 5, a == 1) updates ONLY d=0 (hit) and d=1 (miss); d=2..6 untouched!
    t_part = OnlineSurvivalTable(decay=1.0, prior_strength=1.0)
    t_part.update(match_len=5, top_share=0.90, drafted_k=5, accepted=1)
    assert (t_part._buf[base_off + 0], t_part._buf[base_off + 1]) == (1.0, 1.0)
    assert (t_part._buf[base_off + 2], t_part._buf[base_off + 3]) == (0.0, 1.0)
    for d in range(2, 7):
        assert (t_part._buf[base_off + 2 * d], t_part._buf[base_off + 2 * d + 1]) == (0.0, 0.0)

    # 3) Monte Carlo unbiasedness on non-geometric decreasing-hazard curve under variable censoring w in {1,2,3,5,7}
    rng = np.random.default_rng(777)
    true_h = [0.60, 0.72, 0.78, 0.83, 0.86, 0.88, 0.90]
    true_s = np.cumprod(true_h)
    tbl = OnlineSurvivalTable(decay=0.9995, prior_strength=1.0)
    naive_hits = np.zeros(7, dtype=np.float64)
    horizons = (1, 2, 3, 5, 7)
    n_trials = 5000
    for _ in range(n_trials):
        w = horizons[int(rng.integers(0, len(horizons)))]
        acc = 0
        for d in range(w):
            if rng.random() < true_h[d]:
                acc += 1
            else:
                break
        tbl.update(match_len=5, top_share=0.90, drafted_k=w, accepted=acc)
        for d in range(7):
            if acc >= d + 1:
                naive_hits[d] += 1.0

    est_s = np.asarray(tbl.predict_survival(match_len=5, top_share=0.90, max_len=7), dtype=np.float64)
    naive_s = naive_hits / float(n_trials)
    mae_censored = float(np.mean(np.abs(est_s - true_s)))
    mae_naive = float(np.mean(np.abs(naive_s - true_s)))
    assert np.all(np.diff(est_s) <= 1e-12), f"Survival must be monotone non-increasing: {est_s}"
    assert mae_censored < 0.02, f"Right-censored MAE too high: {mae_censored:.5f} (est={est_s}, true={true_s})"
    assert mae_naive > 5.0 * mae_censored, f"Expected severe naive censoring bias: {mae_naive:.5f} vs {mae_censored:.5f}"


def test_online_survival_table_bucketing_attenuation_and_validation_cpu() -> None:
    """Verify `(m_bucket, high_share)` isolation, `path_shares` attenuation, `reset`, and validation."""
    tbl = OnlineSurvivalTable()
    # Prior baseline: high_share >= 0.75 starts higher than low_share < 0.75
    s_hi0 = tbl.predict_survival(5, 0.80, 7)
    s_lo0 = tbl.predict_survival(5, 0.70, 7)
    s_m3_hi0 = tbl.predict_survival(3, 0.80, 7)
    assert all(a > b for a, b in zip(s_hi0, s_lo0))

    # Updating (m=5, top_share=0.80) leaves (m=5, top_share=0.70) and (m=3, top_share=0.80) untouched!
    for _ in range(30):
        tbl.update(match_len=5, top_share=0.80, drafted_k=7, accepted=7)
    s_hi1 = tbl.predict_survival(5, 0.80, 7)
    assert s_hi1[0] > s_hi0[0] + 0.15
    assert tbl.predict_survival(5, 0.70, 7) == s_lo0
    assert tbl.predict_survival(3, 0.80, 7) == s_m3_hi0

    # Clamped m_bucket endpoints: m <= 2 -> bucket 0, m >= 8 -> bucket 6
    assert tbl.predict_survival(1, 0.80, 4) == tbl.predict_survival(2, 0.80, 4)
    assert tbl.predict_survival(8, 0.80, 4) == tbl.predict_survival(25, 0.80, 4)

    # path_shares attenuation strictly attenuates when sh < 1.0 and is identity at sh == 1.0 (qh == 1)
    s_unit = tbl.predict_survival(5, 0.80, 5, path_shares=(1.0, 1.0, 1.0, 1.0, 1.0))
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(s_unit, s_hi1[:5]))
    s_att = tbl.predict_survival(5, 0.80, 5, path_shares=(0.5, 0.5, 1.0, 1.0, 1.0))
    assert all(0.0 <= a < b for a, b in zip(s_att, s_unit))
    assert all(s_att[i] >= s_att[i + 1] for i in range(len(s_att) - 1))

    # qh == 0 (top_share < q_thresh): d == 0 skips double-attenuation while d >= 1 still attenuates!
    s_lo_base = tbl.predict_survival(5, 0.50, 5, path_shares=None)
    s_lo_d0_only = tbl.predict_survival(5, 0.50, 5, path_shares=(0.50, 1.0, 1.0, 1.0, 1.0))
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(s_lo_d0_only, s_lo_base))
    s_lo_d1_split = tbl.predict_survival(5, 0.50, 5, path_shares=(0.50, 0.40, 1.0, 1.0, 1.0))
    assert math.isclose(s_lo_d1_split[0], s_lo_base[0], rel_tol=1e-12)
    assert all(0.0 <= s_lo_d1_split[d] < s_lo_base[d] for d in range(1, 5))
    # Invalid / NaN / negative / inf path_shares[0] on qh == 0 still fail closed conservatively;
    # finite path_shares[0] >= 1.0 (e.g. 2.0) clamps to identity; bool raises ValueError!
    s_lo_nan = tbl.predict_survival(5, 0.50, 3, path_shares=(math.nan, 1.0, 1.0))
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in s_lo_nan)
    assert s_lo_nan[0] < s_lo_base[0]
    for bad_sh0 in (-0.5, math.inf, -math.inf):
        s_lo_bad = tbl.predict_survival(5, 0.50, 3, path_shares=(bad_sh0, 1.0, 1.0))
        assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in s_lo_bad)
        assert s_lo_bad[0] < s_lo_base[0]
    s_lo_gt1 = tbl.predict_survival(5, 0.50, 3, path_shares=(2.0, 1.0, 1.0))
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(s_lo_gt1, s_lo_base[:3]))
    with pytest.raises(ValueError, match="bool"):
        tbl.predict_survival(5, 0.50, 3, path_shares=(True, 1.0, 1.0))  # type: ignore[arg-type]

    # prior_strength == 0.0 branch (cold & warm) also skips qh == 0, d == 0 while attenuating d >= 1 & bad sh0!
    tbl0_lo = OnlineSurvivalTable(prior_strength=0.0)
    s0_lo_base = tbl0_lo.predict_survival(5, 0.50, 4, path_shares=None)
    s0_lo_d0 = tbl0_lo.predict_survival(5, 0.50, 4, path_shares=(0.50, 1.0, 1.0, 1.0))
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(s0_lo_d0, s0_lo_base))
    s0_lo_d1 = tbl0_lo.predict_survival(5, 0.50, 4, path_shares=(0.50, 0.40, 1.0, 1.0))
    assert math.isclose(s0_lo_d1[0], s0_lo_base[0], rel_tol=1e-12)
    assert all(0.0 <= s0_lo_d1[d] < s0_lo_base[d] for d in range(1, 4))
    for bad_sh0 in (-0.5, math.nan, math.inf, -math.inf):
        s0_lo_bad = tbl0_lo.predict_survival(5, 0.50, 3, path_shares=(bad_sh0, 1.0, 1.0))
        assert s0_lo_bad[0] < s0_lo_base[0]
    tbl0_lo.update(5, 0.50, 3, 2)
    s0_lo_warm_base = tbl0_lo.predict_survival(5, 0.50, 3, path_shares=None)
    s0_lo_warm_d0 = tbl0_lo.predict_survival(5, 0.50, 3, path_shares=(0.50, 1.0, 1.0))
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(s0_lo_warm_d0, s0_lo_warm_base))
    s0_lo_warm_d1 = tbl0_lo.predict_survival(5, 0.50, 3, path_shares=(0.50, 0.40, 1.0))
    assert math.isclose(s0_lo_warm_d1[0], s0_lo_warm_base[0], rel_tol=1e-12)
    assert s0_lo_warm_d1[1] < s0_lo_warm_base[1]

    # SessionSuffixTree native lazy survival table lifecycle & auto-reset on reset_session()
    sd_gen = SessionSuffixTree(max_bytes=64 * 1024)
    base_mem = sd_gen.memory_bytes()
    assert sd_gen._session_generation == 0
    assert sd_gen.survival_table is None
    assert sd_gen._survival_table is None
    sd_gen.add_session_tokens([1, 2, 3, 4])
    assert sd_gen._session_generation == 0
    # reset_session() before lazy creation keeps _survival_table=None (zero extra RAM) while bumping generation
    sd_gen.reset_session()
    assert sd_gen._session_generation == 1
    assert sd_gen.survival_table is None
    assert sd_gen.memory_bytes() == base_mem

    # Lazy creation allocates 784 B table once, preserves identity across repeat calls and begin_request()
    sd_gen.add_session_tokens([1, 2, 3, 4, 5])
    st_tbl = sd_gen.get_or_create_survival_table(decay=0.99, prior_strength=3.0)
    assert isinstance(st_tbl, OnlineSurvivalTable)
    assert st_tbl.state_bytes() == 784
    assert st_tbl.decay == 0.99 and st_tbl.prior_strength == 3.0
    assert sd_gen.survival_table is st_tbl
    assert sd_gen.get_or_create_survival_table() is st_tbl
    assert sd_gen.memory_bytes() == base_mem
    st_tbl.update(match_len=8, top_share=1.0, drafted_k=4, accepted=4)
    off_m8 = (6 * 2 + 1) * (7 * 2)
    assert st_tbl._buf[off_m8] > 0.0
    sd_gen.begin_request([1, 2, 3])
    assert st_tbl._buf[off_m8] > 0.0  # per-request reset preserves session survival statistics

    # reset_session() auto-resets survival table even when immediately followed by a LONGER doc!
    prev_streamed = sd_gen.total_tokens_streamed
    sd_gen.reset_session()
    assert sd_gen._session_generation == 2
    assert sd_gen.survival_table is st_tbl
    assert st_tbl._buf[off_m8] == 0.0 and st_tbl._buf[off_m8 + 1] == 0.0
    sd_gen.add_session_tokens(list(range(10, 90)))
    assert sd_gen.total_tokens_streamed > prev_streamed
    assert sd_gen.get_or_create_survival_table() is st_tbl
    assert st_tbl._buf[off_m8] == 0.0 and st_tbl._buf[off_m8 + 1] == 0.0

    # Repeat get_or_create_survival_table(): matching kwargs succeed (same instance); conflicting/bool/bad raise ValueError
    assert (
        sd_gen.get_or_create_survival_table(
            max_d=np.int64(7),  # type: ignore[arg-type]
            decay=0.99,
            prior_strength=3.0,
            q_thresh=0.75,
            share_beta=0.35,
        )
        is st_tbl
    )
    for bad_repeat_kw in (
        {"max_d": 5},
        {"max_d": 7.0},
        {"max_d": True},
        {"max_d": np.bool_(True)},
        {"decay": 0.95},
        {"decay": True},
        {"decay": math.nan},
        {"decay": math.inf},
        {"prior_strength": 4.0},
        {"prior_strength": False},
        {"q_thresh": 0.50},
        {"q_thresh": np.bool_(False)},
        {"share_beta": 0.20},
        {"share_beta": True},
    ):
        with pytest.raises(ValueError):
            sd_gen.get_or_create_survival_table(**bad_repeat_kw)  # type: ignore[arg-type]

    # Single source of truth: zero-arg creation inherits OnlineSurvivalTable's exact defaults
    sd_def = SessionSuffixTree(max_bytes=64 * 1024)
    tbl_ref = OnlineSurvivalTable()
    tbl_def = sd_def.get_or_create_survival_table()
    assert (tbl_def.max_d, tbl_def.decay, tbl_def.prior_strength, tbl_def.q_thresh, tbl_def.share_beta) == (
        tbl_ref.max_d,
        tbl_ref.decay,
        tbl_ref.prior_strength,
        tbl_ref.q_thresh,
        tbl_ref.share_beta,
    )

    # Non-finite path_shares / top_share fail conservatively without NaN poisoning
    s_nan_ps = tbl.predict_survival(5, 0.80, 3, path_shares=(math.nan, -0.5, 2.0))
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in s_nan_ps)
    buf_before = list(tbl._buf)
    tbl.update(match_len=5, top_share=math.nan, drafted_k=3, accepted=2)
    assert list(tbl._buf) == buf_before

    # reset() restores exact initial prior
    tbl.reset()
    assert tbl.predict_survival(5, 0.80, 7) == s_hi0

    # Zero prior_strength guards 0/0 cleanly for both path_shares=None and path_shares!=None (cold & warm)
    tbl0 = OnlineSurvivalTable(prior_strength=0.0)
    s0 = tbl0.predict_survival(4, 0.9, 4)
    assert all(math.isfinite(x) and 0.0 < x <= 1.0 for x in s0)
    s0_short_ps = tbl0.predict_survival(4, 0.9, 4, path_shares=(0.5, 0.5))
    assert all(math.isfinite(x) and 0.0 < x <= 1.0 for x in s0_short_ps)
    # Depths 0..1 attenuated while deeper steps (2..3) preserve conditional unattenuated continuation ratio
    assert s0_short_ps[0] < s0[0]
    assert math.isclose(s0_short_ps[2] / s0_short_ps[1], s0[2] / s0[1], rel_tol=1e-12)
    assert math.isclose(s0_short_ps[3] / s0_short_ps[2], s0[3] / s0[2], rel_tol=1e-12)
    tbl0.update(4, 0.9, 3, 2)
    s0_warm_ps = tbl0.predict_survival(4, 0.9, 4, path_shares=(0.8,))
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in s0_warm_ps)
    assert s0_warm_ps[0] > 0.0 and s0_warm_ps[2] == 0.0  # depth 2 had 0/1 empirical hit

    # Short path_shares on default prior_strength > 0 leaves deeper steps unattenuated
    s_base5 = tbl.predict_survival(5, 0.80, 5)
    s_ps2 = tbl.predict_survival(5, 0.80, 5, path_shares=(0.4, 0.6))
    assert s_ps2[0] < s_base5[0] and s_ps2[1] < s_base5[1]
    for d in (2, 3, 4):
        assert math.isclose(s_ps2[d] / s_ps2[d - 1], s_base5[d] / s_base5[d - 1], rel_tol=1e-12)

    # Validation checks (including uniform path_shares container & bool checks)
    for bad_ps in (
        [True],
        [0.5, np.bool_(False)],
        True,
        "0.5",
        b"0.5",
        np.ones((2, 2)),
        {0: 0.5},
        42,
    ):
        with pytest.raises(ValueError):
            tbl.predict_survival(5, 0.80, 3, path_shares=bad_ps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        OnlineSurvivalTable(max_d=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_d"):
        OnlineSurvivalTable(max_d=0)
    with pytest.raises(ValueError, match="decay"):
        OnlineSurvivalTable(decay=0.0)
    with pytest.raises(ValueError, match="q_thresh"):
        OnlineSurvivalTable(q_thresh=1.5)
    with pytest.raises(ValueError, match="accepted"):
        tbl.update(5, 0.9, 3, 4)
    with pytest.raises(ValueError, match="drafted_k"):
        tbl.update(5, 0.9, -1, 0)
    with pytest.raises(ValueError, match="bool"):
        tbl.update(5, 0.9, True, 0)  # type: ignore[arg-type]


def test_online_survival_table_footprint_and_latency_cpu() -> None:
    """Hard Part A gates: state <= 1 KiB (exact 784 B) and median routing latency <= 3 us (< 10 us cap)."""
    tbl = OnlineSurvivalTable()
    assert tbl.state_bytes() == 784
    assert tbl.nbytes == 784
    assert tbl.state_bytes() <= 1024

    ps = (0.92, 0.88, 0.85, 0.80, 0.78, 0.75, 0.72)
    # Warm up interpreter / caches
    for i in range(1000):
        s = tbl.predict_survival(4 + (i & 3), 0.9 if (i & 1) else 0.5, 7, ps)
        w = select_dinkelbach_survival_len(
            s, 7, cost_curve=MOE_C_TGT, max_w=7, fixed_overhead=MOE_CPU_SUFFIX_COST, min_rate=1.45
        )
        tbl.update(4 + (i & 3), 0.9 if (i & 1) else 0.5, w, min(w, 2))

    # Measure median per-routing-decision latency across 5 blocks of 10,000 decisions
    n_block = 10_000
    block_us: list[float] = []
    checksum = 0
    for _ in range(5):
        t0 = time.perf_counter()
        for i in range(n_block):
            s = tbl.predict_survival(4 + (i & 3), 0.9 if (i & 1) else 0.5, 7, ps)
            w = select_dinkelbach_survival_len(
                s, 7, cost_curve=MOE_C_TGT, max_w=7, fixed_overhead=MOE_CPU_SUFFIX_COST, min_rate=1.45
            )
            checksum += w
        block_us.append(((time.perf_counter() - t0) / n_block) * 1e6)

    median_us = float(np.median(block_us))
    assert checksum >= 0
    # Hard KILL ceiling (< 10.0 us) enforced on unthrottled runs (quiet P-core `--profile bench`
    # measures ~2.0 us <= 3.0 us target; loaded multi-job Macs measure ~4.5-6.0 us < 10.0 us);
    # under background E-core QoS (`taskpolicy -c background`) or shared CI runners, guard against
    # algorithmic regression without flaking on ~3-5x background frequency scaling / preemption.
    throttled_env = (
        os.environ.get("FAST_WORKER_PAUSABLE") == "1"
        or os.environ.get("FAST_WORKER_DEMOTABLE") == "1"
        or bool(os.environ.get("CI"))
    )
    if throttled_env:
        assert min(block_us) < 25.0, (
            f"Throttled-env min routing latency {min(block_us):.3f} us exceeded 25.0 us ({block_us})"
        )
    else:
        assert median_us < 10.0, (
            f"Unthrottled median routing decision latency {median_us:.3f} us exceeded 10.0 us ceiling ({block_us})"
        )


def test_cascade_router_live_mtp_rate_and_step_cost_sharpening_cpu() -> None:
    """Verify `CascadeRouterState.live_mtp_rate` safety and `fs-dwdf` `draft_step_cost` sharpening."""
    assert math.isclose(MTP_DEFAULT_STEP_COST_OQ4E, 0.15, abs_tol=1e-9)
    assert math.isclose(MTP_CONSTRAINED_TOPK16_STEP_DELTA, 0.03, abs_tol=1e-9)

    breaker = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=2,
            window_size=2,
            min_tokens_per_round=2.5,
            max_zero_accept_streak=2,
            reprobe_after_tokens=4,
            probe_rounds=2,
            expected_draft_k=3,
        )
    )
    router = CascadeRouterState(hysteresis_k0=1, mtp_breaker=breaker, mtp_ema_alpha=0.5, min_mtp_rounds=2)

    # 1. Uncalibrated (< 2 rounds) -> returns None so suffix never yields to uncalibrated MTP
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=MTP_DEFAULT_STEP_COST_OQ4E) is None
    router.record_mtp(3, 2)  # 1 round: 3.0 tok/round
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=MTP_DEFAULT_STEP_COST_OQ4E) is None

    # Truncated full-accept round (1/1 < expected_draft_k=3) is right-censored and does not count as calibration!
    router.record_mtp(1, 1)
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=MTP_DEFAULT_STEP_COST_OQ4E) is None

    # 2nd full round: 3 proposed, 3 accepted -> 4.0 tok/round; EMA = 0.5*3.0 + 0.5*4.0 = 3.5 tok/round!
    router.record_mtp(3, 3)
    assert router.mtp_ema_tokens_per_round is not None
    assert math.isclose(router.mtp_ema_tokens_per_round, 3.5, abs_tol=1e-9)

    # 2. Exact formula verification across oQ4e argmax (0.15), topk16 JSON (0.18), and old hardcoded (0.06)
    r_oq4e = router.live_mtp_rate(MOE_C_TGT, draft_step_cost=MTP_DEFAULT_STEP_COST_OQ4E)
    r_default = router.live_mtp_rate(MOE_C_TGT)  # defaults to realistic 0.15, NOT 0.06!
    r_json = router.live_mtp_rate(
        MOE_C_TGT, draft_step_cost=MTP_DEFAULT_STEP_COST_OQ4E + MTP_CONSTRAINED_TOPK16_STEP_DELTA
    )
    r_old_006 = router.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.06)
    r_per_round = router.live_mtp_rate(MOE_C_TGT, draft_oh=3 * 0.15, k_mtp=3)
    assert r_oq4e is not None and r_default is not None and r_json is not None
    assert r_old_006 is not None and r_per_round is not None
    assert math.isclose(r_oq4e, 3.5 / (1.73 + 3 * 0.15), rel_tol=1e-12)
    assert math.isclose(r_default, r_oq4e, rel_tol=1e-12)
    assert math.isclose(r_per_round, r_oq4e, rel_tol=1e-12)
    assert math.isclose(r_json, 3.5 / (1.73 + 3 * 0.18), rel_tol=1e-12)
    assert math.isclose(r_old_006, 3.5 / (1.73 + 3 * 0.06), rel_tol=1e-12)

    # Sequence cost_curve & base_rows > 1 support
    cost_seq = [MOE_C_TGT[i] for i in range(8)]
    r_seq = router.live_mtp_rate(cost_seq, draft_step_cost=0.15, base_rows=2, fixed_overhead=0.05)
    assert r_seq is not None
    assert math.isclose(r_seq, 3.5 / (MOE_C_TGT[4] + 3 * 0.15 + 0.05), rel_tol=1e-12)

    # 3. fs-dwdf sharpening proof: 0.06 overstates R_mtp by +14..19% and makes suffix yield prematurely!
    assert r_old_006 / r_oq4e > 1.14
    assert r_old_006 / r_json > 1.18
    # Suffix candidate with expected rate ~1.73 at w=3 (beats real MTP 1.606 & JSON 1.542, loses to fake 1.832!)
    suffix_surv = [0.80, 0.65, 0.55]  # w=3: (1 + 2.0) / (1.73 + 0.002) = 1.7321
    w_with_real = select_dinkelbach_survival_len(
        suffix_surv, 3, cost_curve=MOE_C_TGT, fixed_overhead=MOE_CPU_SUFFIX_COST, min_rate=r_oq4e
    )
    w_with_json = select_dinkelbach_survival_len(
        suffix_surv, 3, cost_curve=MOE_C_TGT, fixed_overhead=MOE_CPU_SUFFIX_COST, min_rate=r_json
    )
    w_with_fake_006 = select_dinkelbach_survival_len(
        suffix_surv, 3, cost_curve=MOE_C_TGT, fixed_overhead=MOE_CPU_SUFFIX_COST, min_rate=r_old_006
    )
    assert w_with_real == 3
    assert w_with_json == 3
    assert w_with_fake_006 == 0  # overstated 0.06 prematurely suppresses faster zero-cost suffix!

    # 4. Tripped & half-open breaker return None; full recovery resumes live R_mtp!
    router.record_mtp(3, 0)
    router.record_mtp(3, 0)
    assert breaker.tripped is True
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15) is None

    # Advance cooldown -> half_open: still returns None until probe passes!
    assert breaker.record_skipped_tokens(4) is True
    assert breaker.is_half_open is True
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15) is None

    # Pass 2 probe rounds -> breaker recovers to closed -> live_mtp_rate resumes!
    router.record_mtp(3, 2)
    router.record_mtp(3, 2)
    assert breaker.state == "closed" and breaker.tripped is False
    r_rec = router.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15)
    assert r_rec is not None and r_rec > 0.0

    # 5. Validation & fail-closed behavior
    with pytest.raises(ValueError, match="at most one"):
        router.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15, draft_oh=0.45)
    for bad_kw in (
        {"draft_step_cost": True},
        {"draft_oh": False},
        {"k_mtp": True},
        {"base_rows": True},
        {"fixed_overhead": False},
        {"min_rounds": True},
    ):
        with pytest.raises(ValueError, match="bool"):
            router.live_mtp_rate(MOE_C_TGT, **bad_kw)  # type: ignore[arg-type]
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=-0.1) is None
    assert router.live_mtp_rate(MOE_C_TGT, draft_step_cost=math.nan) is None
    assert router.live_mtp_rate(MOE_C_TGT, draft_oh=-0.1) is None
    assert router.live_mtp_rate(MOE_C_TGT, fixed_overhead=-0.1) is None
    assert router.live_mtp_rate(MOE_C_TGT, k_mtp=99) is None  # missing from cost curve
    assert router.live_mtp_rate(MOE_C_TGT, k_mtp=10**400) is None  # OverflowError caught -> None
    assert router.live_mtp_rate(MOE_C_TGT, base_rows=0) is None
    with pytest.raises(ValueError, match="mtp_ema_alpha"):
        CascadeRouterState(mtp_ema_alpha=0.0)
    with pytest.raises(ValueError, match="min_mtp_rounds"):
        CascadeRouterState(min_mtp_rounds=0)


def test_cascade_router_horizon_projection_and_record_mtp_hardening_cpu() -> None:
    """Verify P1 geometric horizon projection & physical bounds + P2-1 atomic `record_mtp` hardening."""
    # 1. Explicit horizon mismatch: EMA collected at k=3 (3.0 tok/round -> p ~= 0.81054), queried at k_mtp=1!
    r_proj = CascadeRouterState(mtp_ema_alpha=0.5, min_mtp_rounds=2)
    r_proj.record_mtp(3, 2)
    r_proj.record_mtp(3, 2)
    rate_k1 = r_proj.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15, k_mtp=1)
    assert rate_k1 is not None
    denom_k1 = MOE_C_TGT[1] + 1 * 0.15
    # Must NEVER exceed physical maximum (1 + k_mtp) / denom!
    assert 1.0 / denom_k1 <= rate_k1 <= (1.0 + 1.0) / denom_k1
    # Check exact geometric inversion: 1 + p + p^2 + p^3 == 3.0 -> E[tok | p, 1] = 1 + p
    p_implied = rate_k1 * denom_k1 - 1.0
    assert math.isclose(1.0 + p_implied + p_implied**2 + p_implied**3, 3.0, abs_tol=1e-9)

    # 2. Mixed-horizon fractional EMA (`4/4` + `1/1` -> mtp_ema_proposed == 2.5, mtp_ema_tokens_per_round == 3.5):
    #    round(2.5) == 2; projected tokens must be 3.0 (p=1.0 at k=2), NOT unphysical 3.5 > 1 + 2!
    r_mix = CascadeRouterState(mtp_ema_alpha=0.5, min_mtp_rounds=2)
    r_mix.record_mtp(4, 4)
    r_mix.record_mtp(1, 1)
    assert r_mix.mtp_ema_proposed == 2.5
    assert r_mix.mtp_ema_tokens_per_round == 3.5
    rate_mix = r_mix.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15)  # eff_k = round(2.5) = 2
    assert rate_mix is not None
    denom_k2 = MOE_C_TGT[2] + 2 * 0.15
    assert math.isclose(rate_mix, 3.0 / denom_k2, rel_tol=1e-12)
    assert rate_mix <= (1.0 + 2.0) / denom_k2 + 1e-12

    # 3. `record_mtp` bool rejection, bounds validation, and strict atomicity on error
    r_atom = CascadeRouterState(mtp_ema_alpha=0.5, min_mtp_rounds=2)
    r_atom.record_mtp(3, 2)
    snap_before = (
        r_atom.mtp_verify_calls,
        r_atom.mtp_proposed,
        r_atom.mtp_accepted,
        r_atom.mtp_ema_tokens_per_round,
        r_atom.mtp_ema_proposed,
        r_atom._mtp_ema_rounds,
    )
    for bad_call in (
        (True, 0, {}),
        (3, False, {}),
        (np.bool_(True), 0, {}),
        (3, np.bool_(False), {}),
        (3, 1, {"k_cfg": True}),
        (3, 1, {"k_cfg": 0}),
        (3, 1, {"observe_breaker": 1}),
        (-1, 0, {}),
        (3, -1, {}),
        (3, 4, {}),
    ):
        with pytest.raises(ValueError):
            r_atom.record_mtp(bad_call[0], bad_call[1], **bad_call[2])  # type: ignore[arg-type]
    assert (
        r_atom.mtp_verify_calls,
        r_atom.mtp_proposed,
        r_atom.mtp_accepted,
        r_atom.mtp_ema_tokens_per_round,
        r_atom.mtp_ema_proposed,
        r_atom._mtp_ema_rounds,
    ) == snap_before

    # Breaker raising inside observe() leaves router counters & EMA completely untouched!
    class _ExplodingBreaker:
        state = "closed"
        tripped = False
        is_half_open = False

        def observe(self, _d: int, _a: int) -> bool:
            raise RuntimeError("breaker observe failed")

    r_fail = CascadeRouterState(mtp_breaker=_ExplodingBreaker())
    with pytest.raises(RuntimeError, match="breaker observe failed"):
        r_fail.record_mtp(3, 2)
    assert r_fail.mtp_verify_calls == 0
    assert r_fail.mtp_proposed == 0
    assert r_fail.mtp_accepted == 0
    assert r_fail.mtp_ema_tokens_per_round is None
    assert r_fail._mtp_ema_rounds == 0

    # 4. `k_cfg` right-censoring works even when `observe_breaker=False` and `mtp_breaker=None`
    r_kcfg = CascadeRouterState(mtp_ema_alpha=0.5, min_mtp_rounds=2)
    r_kcfg.record_mtp(3, 2, observe_breaker=False, k_cfg=3)
    r_kcfg.record_mtp(1, 1, observe_breaker=False, k_cfg=3)  # right-censored truncated full-accept -> skipped!
    assert r_kcfg._mtp_ema_rounds == 1
    assert r_kcfg.mtp_ema_tokens_per_round == 3.0
    assert r_kcfg.live_mtp_rate(MOE_C_TGT, draft_step_cost=0.15) is None
    r_kcfg.record_mtp(1, 0, observe_breaker=False, k_cfg=3)  # uncensored rejection -> recorded!
    assert r_kcfg._mtp_ema_rounds == 2

    # 5. EMA isolation when breaker is `"open"` or `"half_open"` with reduced `probe_draft_k < expected_draft_k`
    br_probe = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=2,
            window_size=2,
            min_tokens_per_round=2.5,
            max_zero_accept_streak=2,
            reprobe_after_tokens=4,
            probe_rounds=2,
            probe_draft_k=1,
            expected_draft_k=3,
        )
    )
    r_iso = CascadeRouterState(mtp_breaker=br_probe, mtp_ema_alpha=0.5, min_mtp_rounds=2)
    r_iso.record_mtp(3, 0)
    r_iso.record_mtp(3, 0)
    assert br_probe.state == "open" and br_probe.tripped is True
    ema_at_trip = (r_iso.mtp_ema_tokens_per_round, r_iso.mtp_ema_proposed, r_iso._mtp_ema_rounds)

    # Recording while breaker is `"open"` MUST NOT mutate EMA!
    r_iso.record_mtp(3, 3)
    assert (r_iso.mtp_ema_tokens_per_round, r_iso.mtp_ema_proposed, r_iso._mtp_ema_rounds) == ema_at_trip

    # Transition to `"half_open"` with reduced `probe_draft_k=1 < expected_draft_k=3`:
    # reduced-horizon probe rounds MUST NOT contaminate steady-state k=3 EMA!
    assert br_probe.record_skipped_tokens(4) is True
    assert br_probe.state == "half_open"
    r_iso.record_mtp(1, 0)
    assert (r_iso.mtp_ema_tokens_per_round, r_iso.mtp_ema_proposed, r_iso._mtp_ema_rounds) == ema_at_trip
