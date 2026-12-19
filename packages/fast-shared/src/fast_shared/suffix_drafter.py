"""Zero-VRAM bounded-LRU Session+Dynamic Suffix-Tree Drafter & Grammar-Safe Tree Pruner.

Clean-room synthesis for B=1 dense speculative verification (ticket `fs-da1y`):
  - Bounded `<= 4 MiB` fixed-capacity flat `array('i')` ring buffer + multi-order (2/3/4-gram)
    hash chains. Memory stays strictly constant O(1) even after 1,000,000+ streamed tokens.
  - Strict monotonic logical addressing with deferred indexing (n-grams ending at `p` are only
    indexed once `p + 1` exists and is non-sentinel), eliminating EOF self-match bugs and
    stale ring-wrap reads by construction.
  - Empirical frequency-weighted greedy tree builder emitting coherent observed continuations
    (0 chimeras) in topological order `(tokens, parent_ids, depths, causal_mask)` for
    `T_tree in {6, 8, 12}` (or any `budget >= 1`).
  - Grammar-safe node pruning via zero-clone `try_consume_tokens`/`rollback` (with automatic
    `LLMatcher.deep_copy()` fallback for minimal mocks) without violating `compute_ff_tokens()`
    boundaries, supporting both integrated grammar-guided expansion and standalone tree pruning.
  - Adaptive confidence gate with online acceptance-rate hysteresis falling back cleanly to
    linear / `K=0` (`T_tree=1`) on non-repetitive cold prose.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import heapq
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, AbstractSet, Any

import numpy as np

if TYPE_CHECKING:
    from .mtp_breaker import MtpCircuitBreaker

from .grammar import (
    _effective_rollback_cap,
    _guarded_vocab_limit,
    _resolve_vocab_limit,
    consume_tokens_non_poisoning,
    grammar_is_clean_stop,
    matcher_has_any_pruned_token as _matcher_has_any_pruned_token,
    preserve_whitespace_guards,
    resolve_grammar_termination,
    rollback_matcher_exact,
    supports_deep_copy,
    supports_zero_clone_rollback,
    take_ff_prefix,
    validate_token_non_poisoning,
)

_SENTINEL: int = -1
_DEFAULT_MAX_BYTES: int = 4 * 1024 * 1024  # 4 MiB hard cap

# 32-bit integer mixing constants (unsigned bitmask applied after each op)
_M1: int = 0x9E3779B1
_M2: int = 0x85EBCA77
_M3: int = 0xC2B2AE3D
_M4: int = 0x27D4EB2F


@dataclass(frozen=True)
class DraftTree:
    """Speculative verification tree rooted at `tokens[0]` (depth 0, `parent_ids[0] == -1`).

    Nodes are strictly topologically ordered (`parent_ids[j] < j` for all `j >= 1`).
    `causal_mask` is a `[T_tree, T_tree]` boolean ancestor matrix where `causal_mask[q, k]` is
    True iff node `k` is an ancestor of node `q` (including `k == q`).

    `top_share` is the root first-token consensus share in `[0.0, 1.0]` over legal matched
    occurrences (`0.0` when no match exists). `path_shares` holds per-draft-node conditional
    continuation shares aligned 1-to-1 with `tokens[1:]` (empty `()` for singleton trees or
    legacy manually constructed trees); for `linear_only=True` chains, `path_shares[d]` is
    depth-aligned to step `d + 1` and passes directly into `OnlineSurvivalTable.predict_survival`.
    """

    tokens: tuple[int, ...]
    parent_ids: tuple[int, ...]
    depths: tuple[int, ...]
    causal_mask: np.ndarray
    confidence: float
    match_len: int
    hit_count: int
    is_linear: bool
    mode: str  # "tree" | "linear" | "fallback_k0"
    top_share: float = 0.0
    path_shares: tuple[float, ...] = ()

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def num_drafts(self) -> int:
        return max(0, len(self.tokens) - 1)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    def additive_mask(self, dtype: Any = np.float32) -> np.ndarray:
        """Return `[T_tree, T_tree]` additive `0.0 / -inf` attention mask."""
        out = np.full(self.causal_mask.shape, -np.inf, dtype=dtype)
        out[self.causal_mask] = 0.0
        return out

    def ancestor_table(self) -> np.ndarray:
        """Return `[T_tree, max_depth + 1]` int32 table mapping `(node, depth) -> ancestor_id`."""
        t_n = len(self.tokens)
        max_d = self.max_depth
        table = np.zeros((t_n, max_d + 1), dtype=np.int32)
        for j in range(t_n):
            cur = j
            while cur >= 0:
                table[j, self.depths[cur]] = cur
                cur = self.parent_ids[cur]
        return table

    def children_map(self) -> list[list[int]]:
        """Return adjacency list `children[u] -> [child_node_ids]`."""
        children: list[list[int]] = [[] for _ in range(len(self.tokens))]
        for j in range(1, len(self.tokens)):
            children[self.parent_ids[j]].append(j)
        return children


def build_causal_mask(parent_ids: Sequence[int]) -> np.ndarray:
    """Build `[T, T]` boolean causal ancestor mask from topologically ordered `parent_ids`."""
    t_n = len(parent_ids)
    mask = np.zeros((t_n, t_n), dtype=np.bool_)
    if t_n == 0:
        return mask
    mask[0, 0] = True
    for j in range(1, t_n):
        p = int(parent_ids[j])
        if p < 0 or p >= j:
            raise ValueError(f"parent_ids must be topologically ordered with 0 <= p < j, got parent_ids[{j}]={p}")
        mask[j] = mask[p]
        mask[j, j] = True
    return mask


def _is_linear_parents(parent_ids: Sequence[int]) -> bool:
    for j in range(1, len(parent_ids)):
        if int(parent_ids[j]) != j - 1:
            return False
    return True


def _resolve_eff_vocab_size(vocab_size: int | None, json_gram: Any) -> int | None:
    if vocab_size is not None:
        return int(vocab_size)
    if json_gram is not None:
        ltok = getattr(json_gram, "ltok", None)
        v = getattr(ltok, "vocab_size", None) if ltok is not None else None
        if v is not None:
            return int(v)
    return None


def _token_in_bounds(
    tok: int,
    stop_token_ids: AbstractSet[int],
    vocab_size: int | None,
    old_to_new: np.ndarray | None,
) -> bool:
    if tok < 0 or tok in stop_token_ids:
        return False
    if vocab_size is not None and tok >= int(vocab_size):
        return False
    if old_to_new is not None and (tok >= len(old_to_new) or int(old_to_new[tok]) < 0):
        return False
    return True


def prune_tree_with_grammar(
    tree: DraftTree,
    matcher: Any,
    stop_token_ids: AbstractSet[int] = frozenset(),
    *,
    json_gram: Any = None,
    vocab_size: int | None = None,
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
    strict_ff_boundary: bool = False,
) -> DraftTree:
    """Prune `tree` via zero-clone `rollback` (or `deep_copy()` fallback) so every branch is grammar-valid.

    Assumes `matcher` has ALREADY consumed `tree.tokens[0]` (the root token), matching
    `fast_gemma4.speculative` and `fast_shared.pld_drafter.filter_drafts_with_grammar`.

    FF-token boundary invariant:
      - No node is EVER kept as a child of a token that triggers non-empty `compute_ff_tokens()`
        or puts `matcher` into `is_stopped()`.
      - When `strict_ff_boundary=True`, any node that triggers non-empty `compute_ff_tokens()`,
        `is_stopped()`, or zero allowed pruned tokens is pruned itself (identical to
        `filter_drafts_with_grammar`).
      - When `strict_ff_boundary=False` (default), a valid token that triggers `compute_ff_tokens()`
        or `is_stopped()` may be kept strictly as a **leaf** (zero descendants), allowing the
        verifier to accept that boundary token in the same forward pass and immediately consume
        its forced tokens without sampling past the boundary.
    """
    if tree.size <= 1:
        return tree

    root_tok = int(tree.tokens[0])
    has_path_shares = len(tree.path_shares) == tree.num_drafts
    if matcher is None:
        kept_toks: list[int] = [root_tok]
        kept_parents: list[int] = [-1]
        kept_depths: list[int] = [0]
        kept_shares: list[float] | None = [] if has_path_shares else None
        old_to_kept: dict[int, int] = {0: 0}
        for j in range(1, tree.size):
            p_old = int(tree.parent_ids[j])
            p_new = old_to_kept.get(p_old)
            if p_new is None:
                continue
            dt = int(tree.tokens[j])
            if not _token_in_bounds(dt, stop_token_ids, vocab_size, old_to_new):
                continue
            new_idx = len(kept_toks)
            old_to_kept[j] = new_idx
            kept_toks.append(dt)
            kept_parents.append(p_new)
            kept_depths.append(kept_depths[p_new] + 1)
            if kept_shares is not None:
                kept_shares.append(float(tree.path_shares[j - 1]))
        return _rebuild_tree(tree, kept_toks, kept_parents, kept_depths, kept_shares=kept_shares)

    eff_vocab_size = _resolve_eff_vocab_size(vocab_size, json_gram)
    if matcher.is_stopped() or not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
        return _singleton_tree(
            root_tok, match_len=tree.match_len, hit_count=tree.hit_count, top_share=tree.top_share
        )

    max_d = tree.max_depth
    use_zc = supports_zero_clone_rollback(matcher, max_d)
    eff_max_d = max_d
    if not use_zc and not supports_deep_copy(matcher):
        rb_cap = _effective_rollback_cap(matcher, max_d)
        if rb_cap <= 0 or not supports_zero_clone_rollback(matcher, rb_cap):
            return _singleton_tree(
                root_tok, match_len=tree.match_len, hit_count=tree.hit_count, top_share=tree.top_share
            )
        eff_max_d = rb_cap
        use_zc = True

    if use_zc:
        children = tree.children_map()
        survived: set[int] = {0}
        stack: list[tuple[int, int]] = [(0, 0)]
        consumed_depth = 0
        with preserve_whitespace_guards(matcher):
            try:
                while stack:
                    u, pos = stack[-1]
                    ch = children[u]
                    if pos >= len(ch):
                        stack.pop()
                        if u != 0:
                            rollback_matcher_exact(matcher, 1)
                            consumed_depth -= 1
                        continue
                    stack[-1] = (u, pos + 1)
                    j = ch[pos]
                    dt = int(tree.tokens[j])
                    if not _token_in_bounds(dt, stop_token_ids, eff_vocab_size, old_to_new):
                        continue
                    if int(matcher.try_consume_tokens([dt])) != 1:
                        continue
                    consumed_depth += 1
                    stopped = bool(matcher.is_stopped())
                    ff = [] if stopped else [int(t) for t in matcher.compute_ff_tokens() if int(t) not in stop_token_ids]
                    has_pruned = (
                        (not stopped)
                        and (not ff)
                        and _matcher_has_any_pruned_token(matcher, json_gram, new_to_old)
                    )
                    is_terminal = stopped or bool(ff) or (not has_pruned)
                    if strict_ff_boundary and is_terminal:
                        rollback_matcher_exact(matcher, 1)
                        consumed_depth -= 1
                        continue
                    survived.add(j)
                    if is_terminal or not children[j] or consumed_depth >= eff_max_d:
                        rollback_matcher_exact(matcher, 1)
                        consumed_depth -= 1
                    else:
                        stack.append((j, 0))
            finally:
                if consumed_depth > 0:
                    rollback_matcher_exact(matcher, consumed_depth)

        kept_toks = [root_tok]
        kept_parents = [-1]
        kept_depths = [0]
        kept_shares = [] if has_path_shares else None
        old_to_kept = {0: 0}
        for j in range(1, tree.size):
            if j not in survived:
                continue
            p_new = old_to_kept[int(tree.parent_ids[j])]
            new_idx = len(kept_toks)
            old_to_kept[j] = new_idx
            kept_toks.append(int(tree.tokens[j]))
            kept_parents.append(p_new)
            kept_depths.append(kept_depths[p_new] + 1)
            if kept_shares is not None:
                kept_shares.append(float(tree.path_shares[j - 1]))
        return _rebuild_tree(tree, kept_toks, kept_parents, kept_depths, kept_shares=kept_shares)

    kept_toks = [root_tok]
    kept_parents = [-1]
    kept_depths = [0]
    kept_shares = [] if has_path_shares else None
    old_to_kept = {0: 0}
    # Legacy fallback for minimal mocks lacking `try_consume_tokens`/`rollback` or exceeding rollback cap.
    sim_states: dict[int, Any] = {0: matcher.deep_copy()}
    # Count remaining children in original tree so we can move (skip final deep_copy) on last child.
    rem_children = [0] * tree.size
    for j in range(1, tree.size):
        rem_children[int(tree.parent_ids[j])] += 1

    for j in range(1, tree.size):
        p_old = int(tree.parent_ids[j])
        rem_children[p_old] -= 1
        p_new = old_to_kept.get(p_old)
        if p_new is None:
            continue
        sim_parent = sim_states.get(p_new)
        if sim_parent is None:
            continue

        dt = int(tree.tokens[j])
        if not _token_in_bounds(dt, stop_token_ids, eff_vocab_size, old_to_new):
            continue
        if not sim_parent.validate_tokens([dt]):
            continue

        # Reuse parent's sim on its last original child to halve deep_copy overhead.
        if rem_children[p_old] == 0:
            sim_child = sim_parent
            sim_states[p_new] = None
        else:
            sim_child = sim_parent.deep_copy()

        if not consume_tokens_non_poisoning(
            sim_child, [dt], allow_guard_fail_open=True, vocab_size=eff_vocab_size
        ):
            continue

        stopped = bool(sim_child.is_stopped())
        ff = [] if stopped else [int(t) for t in sim_child.compute_ff_tokens() if int(t) not in stop_token_ids]
        has_pruned = (not stopped) and (not ff) and _matcher_has_any_pruned_token(sim_child, json_gram, new_to_old)
        is_terminal = stopped or bool(ff) or (not has_pruned)

        if strict_ff_boundary and is_terminal:
            continue

        new_idx = len(kept_toks)
        old_to_kept[j] = new_idx
        kept_toks.append(dt)
        kept_parents.append(p_new)
        kept_depths.append(kept_depths[p_new] + 1)
        if kept_shares is not None:
            kept_shares.append(float(tree.path_shares[j - 1]))
        sim_states[new_idx] = None if is_terminal else sim_child

    return _rebuild_tree(tree, kept_toks, kept_parents, kept_depths, kept_shares=kept_shares)


def _singleton_tree(
    root_tok: int,
    *,
    match_len: int = 0,
    hit_count: int = 0,
    top_share: float = 0.0,
) -> DraftTree:
    return DraftTree(
        tokens=(int(root_tok),),
        parent_ids=(-1,),
        depths=(0,),
        causal_mask=np.ones((1, 1), dtype=np.bool_),
        confidence=0.0,
        match_len=int(match_len),
        hit_count=int(hit_count),
        is_linear=True,
        mode="fallback_k0",
        top_share=float(top_share),
        path_shares=(),
    )


def _rebuild_tree(
    orig: DraftTree,
    kept_toks: list[int],
    kept_parents: list[int],
    kept_depths: list[int],
    *,
    kept_shares: Sequence[float] | None = None,
) -> DraftTree:
    if len(kept_toks) <= 1:
        return _singleton_tree(
            kept_toks[0],
            match_len=orig.match_len,
            hit_count=orig.hit_count,
            top_share=orig.top_share,
        )
    is_lin = _is_linear_parents(kept_parents)
    mode = "linear" if is_lin else "tree"
    return DraftTree(
        tokens=tuple(kept_toks),
        parent_ids=tuple(kept_parents),
        depths=tuple(kept_depths),
        causal_mask=build_causal_mask(kept_parents),
        confidence=orig.confidence,
        match_len=orig.match_len,
        hit_count=orig.hit_count,
        is_linear=is_lin,
        mode=mode,
        top_share=orig.top_share,
        path_shares=tuple(kept_shares) if kept_shares is not None else (),
    )


def verify_tree_greedy(
    tree: DraftTree,
    predicted_tokens: Sequence[int],
    *,
    stop_token_ids: AbstractSet[int] = frozenset(),
) -> tuple[list[int], list[int], int]:
    """Exact greedy root-to-leaf verification against target `predicted_tokens[0..T_tree-1]`.

    Returns `(accepted_node_ids, accepted_draft_tokens, bonus_token)`:
      - `accepted_node_ids`: `[0, u_1, ..., u_k]` (length `k + 1`, depths `0..k`), whose KV
        vectors must be compacted in-place into cache slots `[off, off + k + 1)`.
      - `accepted_draft_tokens`: `[tree.tokens[u_1], ..., tree.tokens[u_k]]` (length `k`).
      - `bonus_token`: `predicted_tokens[accepted_node_ids[-1]]` (the next token predicted from
        the deepest accepted node; becomes root node 0 of the next step unless it is a stop token).
    """
    if len(predicted_tokens) < tree.size:
        raise ValueError(f"Expected >= {tree.size} predicted tokens, got {len(predicted_tokens)}")
    children = tree.children_map()
    accepted_nodes: list[int] = [0]
    accepted_drafts: list[int] = []
    cur = 0
    while True:
        pred = int(predicted_tokens[cur])
        if pred in stop_token_ids:
            return accepted_nodes, accepted_drafts, pred
        matched_child = -1
        for child in children[cur]:
            if int(tree.tokens[child]) == pred:
                matched_child = child
                break
        if matched_child < 0:
            return accepted_nodes, accepted_drafts, pred
        accepted_drafts.append(pred)
        accepted_nodes.append(matched_child)
        cur = matched_child


class SessionSuffixTree:
    """Zero-VRAM bounded-LRU Session+Dynamic Suffix-Tree Drafter (`<= 4 MiB` hard cap).

    Maintains a fixed-size flat `int32` circular token buffer plus 2/3/4-gram hash chains:
      - Total backing array memory is strictly bounded `<= max_bytes` (default `1.75 MiB <= 4 MiB`)
        regardless of how many millions of tokens are streamed across turns.
      - Deferred indexing (`end_pos = write_pos - 1` is only indexed once `write_pos` is written
        with a non-sentinel continuation) guarantees 0 EOF self-match bugs by construction.
      - Frequency-weighted greedy best-first expansion maximizes expected accepted tokens under
        `T_tree` node budget (default `T_tree in {6, 8, 12}`), emitting only observed coherent
        continuations (0 chimeras).
    """

    def __init__(
        self,
        *,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        ring_cap: int | None = None,
        hash_size: int | None = None,
        max_ngram: int = 4,
        min_ngram: int = 2,
        max_chain_walk: int = 40,
        max_matched_hits: int = 24,
        max_back_ext: int = 12,
        depth_discount: float = 0.92,
        adaptive_gate: bool = True,
    ) -> None:
        self.max_bytes = max(65_536, int(max_bytes))
        self.max_ngram = max(2, min(4, int(max_ngram)))
        self.min_ngram = max(2, min(self.max_ngram, int(min_ngram)))
        self.max_chain_walk = max(4, int(max_chain_walk))
        self.max_matched_hits = max(4, int(max_matched_hits))
        self.max_back_ext = max(0, int(max_back_ext))
        self.depth_discount = float(depth_discount)
        self.adaptive_gate = bool(adaptive_gate)

        # Size backing arrays to stay comfortably within `max_bytes` (target <= 85% for headroom).
        # 4 arrays of size `ring_cap` (ring + prev2/3/4) + 3 arrays of size `hash_size` (head2/3/4), 4 B each.
        if ring_cap is None or hash_size is None:
            budget_ints = int((self.max_bytes * 0.85) // 4)
            # Pick equal power-of-2 ring_cap & hash_size: 7 * cap <= budget_ints -> cap <= budget_ints // 7.
            cap_pow2 = 1 << max(10, (max(1024, budget_ints // 7)).bit_length() - 1)
            cap_pow2 = min(cap_pow2, 65_536)
            eff_ring = cap_pow2 if ring_cap is None else int(ring_cap)
            eff_hash = cap_pow2 if hash_size is None else int(hash_size)
        else:
            eff_ring = int(ring_cap)
            eff_hash = int(hash_size)

        if eff_ring < 256 or (eff_ring & (eff_ring - 1)) != 0:
            raise ValueError(f"ring_cap must be a power of 2 >= 256, got {eff_ring}")
        if eff_hash < 256 or (eff_hash & (eff_hash - 1)) != 0:
            raise ValueError(f"hash_size must be a power of 2 >= 256, got {eff_hash}")
        total_arr_bytes = (4 * eff_ring + 3 * eff_hash) * 4
        if total_arr_bytes > self.max_bytes:
            raise ValueError(
                f"Backing array footprint {total_arr_bytes} B exceeds max_bytes={self.max_bytes} B"
            )

        self._ring_cap: int = eff_ring
        self._ring_mask: int = eff_ring - 1
        self._hash_size: int = eff_hash
        self._hash_mask: int = eff_hash - 1

        self._ring: array = array("i", [_SENTINEL]) * eff_ring
        self._prev2: array = array("i", [_SENTINEL]) * eff_ring
        self._prev3: array = array("i", [_SENTINEL]) * eff_ring
        self._prev4: array = array("i", [_SENTINEL]) * eff_ring
        self._head2: array = array("i", [_SENTINEL]) * eff_hash
        self._head3: array = array("i", [_SENTINEL]) * eff_hash
        self._head4: array = array("i", [_SENTINEL]) * eff_hash

        # Monotonic logical stream position (never wraps; mapped into ring via `& _ring_mask`).
        self._write_pos: int = 0
        self._run_len: int = 0  # non-sentinel consecutive tokens ending at `_write_pos - 1`
        self._turns_ingested: int = 0
        self._session_generation: int = 0
        self._survival_table: OnlineSurvivalTable | None = None

        # Active request tracking for incremental O(delta) `draft_tree(context)` sync.
        self._req_start_pos: int = 0
        self._req_len: int = 0
        self._req_anchors: list[tuple[int, int]] = []

        # Online adaptive confidence-gate state (per request).
        self._ema_accept: float = 1.0
        self._consecutive_misses: int = 0
        self._total_attempts: int = 0
        self._total_accepted: int = 0
        self._k0_fallbacks: int = 0

    @property
    def ring_cap(self) -> int:
        return self._ring_cap

    @property
    def total_tokens_streamed(self) -> int:
        return self._write_pos

    @property
    def survival_table(self) -> OnlineSurvivalTable | None:
        """Return the lazily attached `OnlineSurvivalTable`, or `None` if never created."""
        return self._survival_table

    def get_or_create_survival_table(
        self,
        *,
        max_d: int | None = None,
        decay: float | None = None,
        prior_strength: float | None = None,
        q_thresh: float | None = None,
        share_beta: float | None = None,
    ) -> OnlineSurvivalTable:
        """Lazily allocate and return this session's `OnlineSurvivalTable` (`784 B` default).

        Zero extra RAM is allocated until first requested; `None` kwargs inherit
        `OnlineSurvivalTable`'s defaults as the single source of truth. Repeat calls with
        all kwargs omitted (`None`) return the existing instance in O(1); repeat calls
        passing explicit non-`None` kwargs validate types (rejecting `bool`/`np.bool_`)
        and raise `ValueError` if any value disagrees with the existing table's config.
        `reset_session()` automatically resets the attached table's decayed accumulators
        while preserving instance identity.
        """
        tbl = self._survival_table
        if tbl is None:
            kw: dict[str, Any] = {}
            if max_d is not None:
                kw["max_d"] = max_d
            if decay is not None:
                kw["decay"] = decay
            if prior_strength is not None:
                kw["prior_strength"] = prior_strength
            if q_thresh is not None:
                kw["q_thresh"] = q_thresh
            if share_beta is not None:
                kw["share_beta"] = share_beta
            tbl = OnlineSurvivalTable(**kw)
            self._survival_table = tbl
            return tbl

        if (
            max_d is None
            and decay is None
            and prior_strength is None
            and q_thresh is None
            and share_beta is None
        ):
            return tbl

        if max_d is not None:
            _reject_bool_numeric(max_d, "max_d")
            if not isinstance(max_d, (int, np.integer)):
                raise ValueError(f"max_d must be an integer, got {max_d!r}")
            if int(max_d) != tbl.max_d:
                raise ValueError(
                    f"Existing survival_table has max_d={tbl.max_d}, got conflicting max_d={max_d!r}"
                )
        for name, raw_val, existing_val in (
            ("decay", decay, tbl.decay),
            ("prior_strength", prior_strength, tbl.prior_strength),
            ("q_thresh", q_thresh, tbl.q_thresh),
            ("share_beta", share_beta, tbl.share_beta),
        ):
            if raw_val is None:
                continue
            _reject_bool_numeric(raw_val, name)
            try:
                eff_val = float(raw_val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be a finite float, got {raw_val!r}") from exc
            if not math.isfinite(eff_val) or eff_val != existing_val:
                raise ValueError(
                    f"Existing survival_table has {name}={existing_val!r}, got conflicting {name}={raw_val!r}"
                )
        return tbl

    def memory_bytes(self) -> int:
        """Exact resident byte size of all flat index buffers."""
        return (
            len(self._ring)
            + len(self._prev2)
            + len(self._prev3)
            + len(self._prev4)
            + len(self._head2)
            + len(self._head3)
            + len(self._head4)
        ) * self._ring.itemsize

    def reset_session(self) -> None:
        """Clear all session history, active request state, adaptive gate stats, and any lazily attached `OnlineSurvivalTable`."""
        cap = self._ring_cap
        hs = self._hash_size
        self._ring = array("i", [_SENTINEL]) * cap
        self._prev2 = array("i", [_SENTINEL]) * cap
        self._prev3 = array("i", [_SENTINEL]) * cap
        self._prev4 = array("i", [_SENTINEL]) * cap
        self._head2 = array("i", [_SENTINEL]) * hs
        self._head3 = array("i", [_SENTINEL]) * hs
        self._head4 = array("i", [_SENTINEL]) * hs
        self._write_pos = 0
        self._run_len = 0
        self._turns_ingested = 0
        self._session_generation += 1
        if self._survival_table is not None:
            self._survival_table.reset()
        self.reset_request_state()

    def reset_request_state(self) -> None:
        """Reset per-request tracking & adaptive confidence gate while keeping session history."""
        self._req_start_pos = self._write_pos
        self._req_len = 0
        self._req_anchors.clear()
        self._ema_accept = 1.0
        self._consecutive_misses = 0

    def _append_sentinel(self) -> None:
        if self._run_len == 0:
            return
        slot = self._write_pos & self._ring_mask
        self._ring[slot] = _SENTINEL
        self._prev2[slot] = _SENTINEL
        self._prev3[slot] = _SENTINEL
        self._prev4[slot] = _SENTINEL
        self._write_pos += 1
        self._run_len = 0

    def _append_tokens(self, tokens: Sequence[int]) -> None:
        """Stream `tokens` into the bounded ring with deferred n-gram indexing.

        Invariant: when token `t` is written at `pos`, n-grams ending at `end_pos = pos - 1`
        are indexed ONLY because `t` (a non-sentinel continuation) now exists at `end_pos + 1`.
        Thus `end_pos == _write_pos - 1` (tail EOF) is NEVER present in `_head2/_head3/_head4`.
        """
        ring = self._ring
        prev2 = self._prev2
        prev3 = self._prev3
        prev4 = self._prev4
        head2 = self._head2
        head3 = self._head3
        head4 = self._head4
        rmask = self._ring_mask
        hmask = self._hash_mask
        wp = self._write_pos
        rlen = self._run_len
        max_ng = self.max_ngram
        m1 = _M1
        m2 = _M2
        m3 = _M3
        m4 = _M4

        for raw_t in tokens:
            t = int(raw_t)
            if t < 0:
                if rlen > 0:
                    slot = wp & rmask
                    ring[slot] = _SENTINEL
                    prev2[slot] = _SENTINEL
                    prev3[slot] = _SENTINEL
                    prev4[slot] = _SENTINEL
                    wp += 1
                    rlen = 0
                continue

            # Index n-grams ending at `end_pos = wp - 1` now that continuation `t` is arriving at `wp`.
            if rlen >= 2:
                end_pos = wp - 1
                eslot = end_pos & rmask
                t1 = ring[eslot]
                t0 = ring[(end_pos - 1) & rmask]
                h2 = ((t0 * m1) ^ (t1 * m2)) & hmask
                prev2[eslot] = head2[h2]
                head2[h2] = end_pos

                if rlen >= 3 and max_ng >= 3:
                    tm1 = ring[(end_pos - 2) & rmask]
                    h3 = ((((tm1 * m1) ^ (t0 * m2)) * m3) ^ t1) & hmask
                    prev3[eslot] = head3[h3]
                    head3[h3] = end_pos

                    if rlen >= 4 and max_ng >= 4:
                        tm2 = ring[(end_pos - 3) & rmask]
                        h4 = ((((((tm2 * m1) ^ (tm1 * m2)) * m3) ^ t0) * m4) ^ t1) & hmask
                        prev4[eslot] = head4[h4]
                        head4[h4] = end_pos

            slot = wp & rmask
            ring[slot] = t
            prev2[slot] = _SENTINEL
            prev3[slot] = _SENTINEL
            prev4[slot] = _SENTINEL
            wp += 1
            rlen += 1

        self._write_pos = wp
        self._run_len = rlen

    def add_session_tokens(self, tokens: Sequence[int]) -> None:
        """Ingest a completed turn / file / prior context into the bounded session ring."""
        if not tokens:
            return
        self._append_sentinel()
        self._append_tokens(tokens)
        self._append_sentinel()
        self._turns_ingested += 1
        # Invalidate active request tracking so next `draft_tree` starts a fresh request segment.
        self._req_len = 0
        self._req_anchors.clear()
        self._req_start_pos = self._write_pos

    def begin_request(self, prompt_tokens: Sequence[int]) -> None:
        """Start a new active request (keeps prior session corpus, inserts boundary sentinel)."""
        self._append_sentinel()
        self.reset_request_state()
        self._req_start_pos = self._write_pos
        if prompt_tokens:
            self._append_tokens(prompt_tokens)
            self._req_len = len(prompt_tokens)
            self._update_req_anchors(prompt_tokens)

    def commit_tokens(self, new_tokens: Sequence[int]) -> None:
        """Append newly verified/accepted tokens to the active request stream."""
        if not new_tokens:
            return
        self._append_tokens(new_tokens)
        self._req_len += len(new_tokens)

    def _update_req_anchors(self, context: Sequence[int]) -> None:
        n = len(context)
        if n == 0:
            self._req_anchors.clear()
            return
        idxs = sorted({0, n // 2, max(0, n - 2), n - 1})
        self._req_anchors = [(idx, int(context[idx])) for idx in idxs]

    def _sync_context(self, context: Sequence[int]) -> None:
        """Incrementally sync `context` (prompt + accepted tokens) into the ring in O(delta)."""
        c_len = len(context)
        if c_len == 0:
            return
        matches_active = self._req_len > 0 and c_len >= self._req_len
        if matches_active:
            for idx, val in self._req_anchors:
                if int(context[idx]) != val:
                    matches_active = False
                    break
        if matches_active:
            if c_len > self._req_len:
                self._append_tokens(context[self._req_len :])
                self._req_len = c_len
                self._update_req_anchors(context)
        else:
            self.begin_request(context)

    def record_outcome(self, n_draft_proposed: int, n_draft_accepted: int) -> None:
        """Update online adaptive confidence gate after a verification step."""
        prop = max(0, int(n_draft_proposed))
        acc = max(0, int(n_draft_accepted))
        if prop <= 0:
            return
        self._total_attempts += 1
        self._total_accepted += acc
        self._ema_accept = 0.70 * self._ema_accept + 0.30 * float(acc)
        if acc == 0:
            self._consecutive_misses += 1
        else:
            self._consecutive_misses = 0

    def stats(self) -> dict[str, Any]:
        return {
            "memory_bytes": self.memory_bytes(),
            "max_bytes": self.max_bytes,
            "ring_cap": self._ring_cap,
            "hash_size": self._hash_size,
            "tokens_streamed": self._write_pos,
            "turns_ingested": self._turns_ingested,
            "total_attempts": self._total_attempts,
            "total_accepted": self._total_accepted,
            "mean_draft_accepted": (
                float(self._total_accepted) / float(self._total_attempts)
                if self._total_attempts > 0
                else 0.0
            ),
            "ema_accept": round(self._ema_accept, 4),
            "consecutive_misses": self._consecutive_misses,
            "k0_fallbacks": self._k0_fallbacks,
        }

    def _lookup_occurrences(
        self,
        context: Sequence[int],
    ) -> tuple[list[tuple[int, int]], int]:
        """Find verified suffix occurrences `(occ_end_pos, match_len)` and `max_match_len`."""
        c_len = len(context)
        if c_len < self.min_ngram or self._write_pos <= self.min_ngram:
            return [], 0

        ring = self._ring
        rmask = self._ring_mask
        hmask = self._hash_mask
        wp = self._write_pos
        eof_pos = wp - 1  # Tail EOF: strictly excluded from matching!
        min_live = max(0, wp - self._ring_cap)
        max_walk = self.max_chain_walk
        max_hits = self.max_matched_hits
        max_ext = self.max_back_ext

        t1 = int(context[-1])
        t0 = int(context[-2])

        # Try longest available order first (4 -> 3 -> 2).
        max_order = min(self.max_ngram, c_len)
        for ng in range(max_order, self.min_ngram - 1, -1):
            if ng == 4:
                tm1 = int(context[-3])
                tm2 = int(context[-4])
                h = ((((((tm2 * _M1) ^ (tm1 * _M2)) * _M3) ^ t0) * _M4) ^ t1) & hmask
                occ = self._head4[h]
                prev_arr = self._prev4
            elif ng == 3:
                tm1 = int(context[-3])
                h = ((((tm1 * _M1) ^ (t0 * _M2)) * _M3) ^ t1) & hmask
                occ = self._head3[h]
                prev_arr = self._prev3
                tm2 = 0
            else:
                h = ((t0 * _M1) ^ (t1 * _M2)) & hmask
                occ = self._head2[h]
                prev_arr = self._prev2
                tm1 = 0
                tm2 = 0

            min_valid_end = min_live + ng - 1
            hits: list[tuple[int, int]] = []
            max_mlen = 0
            steps = 0
            while occ >= min_valid_end and steps < max_walk:
                steps += 1
                nxt_occ = prev_arr[occ & rmask]
                # Guard: never self-match at tail EOF and ensure continuation exists and is non-sentinel.
                if occ < eof_pos and ring[(occ + 1) & rmask] != _SENTINEL:
                    # Verify exact n-gram tokens (eliminates hash collisions).
                    if (
                        ring[occ & rmask] == t1
                        and ring[(occ - 1) & rmask] == t0
                        and (ng < 3 or ring[(occ - 2) & rmask] == tm1)
                        and (ng < 4 or ring[(occ - 3) & rmask] == tm2)
                    ):
                        # Extend backwards up to `max_ext` tokens to measure exact suffix match length.
                        mlen = ng
                        ext_cap = min(max_ext, c_len - ng, occ - min_live - ng + 1)
                        for ek in range(ext_cap):
                            pos_b = occ - ng - ek
                            rb = ring[pos_b & rmask]
                            if rb == _SENTINEL or rb != int(context[c_len - 1 - ng - ek]):
                                break
                            mlen += 1
                        hits.append((occ, mlen))
                        if mlen > max_mlen:
                            max_mlen = mlen
                        if len(hits) >= max_hits:
                            break
                if nxt_occ >= occ:
                    # Defensive cycle guard against any corrupted chain.
                    break
                occ = nxt_occ

            if hits:
                return hits, max_mlen

        return [], 0

    def _effective_budget(
        self,
        budget: int,
        max_mlen: int,
        hit_count: int,
        top_share: float,
        has_recent_hit: bool,
        *,
        linear_only: bool = True,
    ) -> int:
        """Adaptive confidence gate: return `1` (`K=0`) on low-confidence cold prose."""
        if budget <= 1 or hit_count <= 0:
            return 1
        if not self.adaptive_gate:
            return budget

        cm = self._consecutive_misses
        ema = self._ema_accept

        if max_mlen >= 4:
            if linear_only and top_share < 0.75:
                if cm >= 3 or (cm >= 2 and top_share < 0.50):
                    return 1
                if top_share < 0.40 and (cm >= 1 or (ema < 0.8 and not has_recent_hit)):
                    return 1
                if cm >= 1 or ema < 0.8 or top_share < 0.40:
                    return min(budget, 4)
                if max_mlen == 4 and not has_recent_hit:
                    return min(budget, 6)
            if cm >= 6 and max_mlen == 4 and hit_count == 1:
                return min(budget, 4)
            return budget

        if max_mlen == 3:
            if cm >= 3 and hit_count == 1 and not has_recent_hit:
                return 1
            if cm >= 4 and top_share < 0.65:
                return 1
            if cm >= 2:
                return min(budget, 4)
            if ema >= 0.8 or hit_count >= 2 or has_recent_hit:
                return budget
            return min(budget, 8)

        # max_mlen == 2: high collision rate on cold English prose -> strictly gated!
        # Cross-turn session 2-grams require high EMA/multi-hit confidence, whereas an
        # active-request in-prompt 2-gram (`has_recent_hit`) with zero consecutive misses
        # (`cm == 0`) recovers unique grounded-QA/code copies while 1 miss immediately gates it.
        if cm >= 2:
            return 1
        if cm == 1 and not (hit_count >= 3 and top_share >= 0.70 and ema >= 1.2):
            return 1
        if ema >= 1.2 and (hit_count >= 2 or has_recent_hit):
            return min(budget, 6)
        if hit_count >= 2 and top_share >= 0.60:
            return min(budget, 6)
        if has_recent_hit and cm == 0:
            return min(budget, 5)
        return 1

    def draft_tree(
        self,
        context: Sequence[int],
        *,
        budget: int = 12,
        matcher: Any = None,
        stop_token_ids: AbstractSet[int] = frozenset(),
        json_gram: Any = None,
        vocab_size: int | None = None,
        new_to_old: np.ndarray | None = None,
        old_to_new: np.ndarray | None = None,
        strict_ff_boundary: bool = False,
        auto_sync: bool = True,
        linear_only: bool = False,
    ) -> DraftTree:
        """Build a frequency-ranked speculative `DraftTree` rooted at `context[-1]`.

        Returns a `DraftTree` of size `1 <= T_tree <= budget`, with `tokens[0] == context[-1]`,
        `parent_ids[0] == -1`, `depths[0] == 0`, and `[T_tree, T_tree]` boolean `causal_mask`.
        When `matcher` is provided, invalid / stopped / post-ff branches are pruned on the fly
        during greedy expansion so grammar-valid alternatives receive the full node budget.
        """
        if not context:
            raise ValueError("context must contain at least 1 token (root token)")
        root_tok = int(context[-1])
        eff_req_budget = max(1, int(budget))
        if auto_sync:
            self._sync_context(context)
        if eff_req_budget <= 1:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok)

        hits, max_mlen = self._lookup_occurrences(context)
        if not hits:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok)

        ring = self._ring
        rmask = self._ring_mask
        wp = self._write_pos
        req_start = self._req_start_pos

        # Filter to high-precision matches near `max_mlen` and compute occurrence weights.
        mlen_floor = max(self.min_ngram, max_mlen - 1) if max_mlen >= 5 else max_mlen
        raw_hits: list[tuple[int, float, int, bool]] = []
        distinct_first_toks: dict[int, None] = {}
        for occ, mlen in hits:
            if mlen < mlen_floor:
                continue
            w = 1.0 if mlen == max_mlen else 0.35
            is_rec = occ >= req_start
            if is_rec:
                w *= 1.15
            nt = ring[(occ + 1) & rmask]
            if nt == _SENTINEL:
                continue
            raw_hits.append((occ, w, nt, is_rec))
            distinct_first_toks[nt] = None

        if not raw_hits:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok)

        # Pre-mask candidate root mass to active grammar set A_t BEFORE computing top_share,
        # _effective_budget, trie construction, and confidence (fs-idrn / W3-5B thm_W3_5B_1).
        eff_vocab_size = _resolve_eff_vocab_size(vocab_size, json_gram)
        if matcher is not None:
            eff_vocab_size = _resolve_vocab_limit(matcher, eff_vocab_size)
            if matcher.is_stopped() or not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
                self._k0_fallbacks += 1
                return _singleton_tree(root_tok, match_len=max_mlen, hit_count=0)
            legal_root_toks: set[int] = set()
            for nt in distinct_first_toks:
                if not _token_in_bounds(nt, stop_token_ids, eff_vocab_size, old_to_new):
                    continue
                if validate_token_non_poisoning(matcher, nt, vocab_size=eff_vocab_size):
                    legal_root_toks.add(nt)
            if not legal_root_toks:
                self._k0_fallbacks += 1
                return _singleton_tree(root_tok, match_len=max_mlen, hit_count=0)
            weighted_hits: list[tuple[int, float]] = []
            first_tok_weights: dict[int, float] = {}
            total_w = 0.0
            has_recent = False
            for occ, w, nt, is_rec in raw_hits:
                if nt not in legal_root_toks:
                    continue
                weighted_hits.append((occ, w))
                first_tok_weights[nt] = first_tok_weights.get(nt, 0.0) + w
                total_w += w
                if is_rec:
                    has_recent = True
        else:
            weighted_hits = []
            first_tok_weights = {}
            total_w = 0.0
            has_recent = False
            for occ, w, nt, is_rec in raw_hits:
                weighted_hits.append((occ, w))
                first_tok_weights[nt] = first_tok_weights.get(nt, 0.0) + w
                total_w += w
                if is_rec:
                    has_recent = True

        if not weighted_hits or total_w <= 0.0:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok, match_len=max_mlen, hit_count=0)

        top_share = max(first_tok_weights.values()) / total_w
        eff_budget = self._effective_budget(
            eff_req_budget,
            max_mlen,
            len(weighted_hits),
            top_share,
            has_recent,
            linear_only=linear_only,
        )
        if eff_budget <= 1:
            self._k0_fallbacks += 1
            return _singleton_tree(
                root_tok, match_len=max_mlen, hit_count=len(weighted_hits), top_share=top_share
            )

        max_depth = eff_budget - 1
        use_zc_matcher = False
        root_sim: Any = None
        if matcher is not None:
            use_zc_matcher = supports_zero_clone_rollback(matcher, max_depth)
            if not use_zc_matcher and not supports_deep_copy(matcher):
                rb_cap = _effective_rollback_cap(matcher, max_depth)
                if rb_cap <= 0 or not supports_zero_clone_rollback(matcher, rb_cap):
                    self._k0_fallbacks += 1
                    return _singleton_tree(
                        root_tok, match_len=max_mlen, hit_count=len(weighted_hits), top_share=top_share
                    )
                max_depth = rb_cap
                use_zc_matcher = True
            if not use_zc_matcher:
                root_sim = matcher.deep_copy()

        # Build compact local continuation trie (only coherent empirically observed paths!).
        # Flat arrays for local trie nodes:
        #   trie_tok[nid], trie_w[nid], trie_children[nid]: dict[tok -> child_nid]
        trie_tok: list[int] = [root_tok]
        trie_w: list[float] = [total_w]
        trie_children: list[dict[int, int]] = [{}]

        for occ, w in weighted_hits:
            cur = 0
            max_d = min(max_depth, wp - 1 - occ)
            for d in range(1, max_d + 1):
                tok = ring[(occ + d) & rmask]
                if tok == _SENTINEL:
                    break
                ch_map = trie_children[cur]
                nxt = ch_map.get(tok)
                if nxt is None:
                    nxt = len(trie_tok)
                    ch_map[tok] = nxt
                    trie_tok.append(tok)
                    trie_w.append(w)
                    trie_children.append({})
                else:
                    trie_w[nxt] += w
                cur = nxt

        # Frequency-ranked greedy best-first expansion (or single best chain if `linear_only=True`).
        out_tokens: list[int] = [root_tok]
        out_parents: list[int] = [-1]
        out_depths: list[int] = [0]
        out_shares: list[float] = []
        sim_by_out: list[Any] = [root_sim]
        gamma = self.depth_discount
        gamma_pow = [gamma**d for d in range(max_depth + 2)]

        if linear_only:
            if use_zc_matcher and matcher is not None:
                cur_trie = 0
                consumed_depth = 0
                with preserve_whitespace_guards(matcher):
                    try:
                        while len(out_tokens) < eff_budget:
                            ch_map = trie_children[cur_trie]
                            if not ch_map:
                                break
                            parent_cont_w = sum(trie_w[cnid] for cnid in ch_map.values())
                            # Timsort is stable: preserves exact insertion-order tie-breaking of `cw > best_w`.
                            ordered_ch = sorted(ch_map.items(), key=lambda kv: -trie_w[kv[1]])
                            best_child = -1
                            best_terminal = False
                            for tok, cnid in ordered_ch:
                                if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                                    continue
                                if int(matcher.try_consume_tokens([tok])) != 1:
                                    continue
                                consumed_depth += 1
                                stopped = bool(matcher.is_stopped())
                                ff = (
                                    []
                                    if stopped
                                    else [int(t) for t in matcher.compute_ff_tokens() if int(t) not in stop_token_ids]
                                )
                                has_p = (
                                    (not stopped)
                                    and (not ff)
                                    and _matcher_has_any_pruned_token(matcher, json_gram, new_to_old)
                                )
                                term = stopped or bool(ff) or (not has_p)
                                if strict_ff_boundary and term:
                                    rollback_matcher_exact(matcher, 1)
                                    consumed_depth -= 1
                                    continue
                                best_child = cnid
                                best_terminal = term
                                break
                            if best_child < 0:
                                break
                            cur_out = len(out_tokens)
                            out_tokens.append(trie_tok[best_child])
                            out_parents.append(cur_out - 1)
                            out_depths.append(out_depths[-1] + 1)
                            step_sh = (trie_w[best_child] / parent_cont_w) if parent_cont_w > 0.0 else 0.0
                            out_shares.append(min(1.0, max(0.0, step_sh)))
                            if best_terminal:
                                break
                            cur_trie = best_child
                    finally:
                        if consumed_depth > 0:
                            rollback_matcher_exact(matcher, consumed_depth)
            else:
                cur_trie = 0
                cur_out = 0
                while len(out_tokens) < eff_budget:
                    ch_map = trie_children[cur_trie]
                    if not ch_map:
                        break
                    # Pick highest-weight valid child.
                    best_child = -1
                    best_w = -1.0
                    best_sim = None
                    best_terminal = False
                    parent_cont_w = 0.0
                    for tok, cnid in ch_map.items():
                        cw = trie_w[cnid]
                        parent_cont_w += cw
                        if cw <= best_w:
                            continue
                        if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                            continue
                        if matcher is not None:
                            p_sim = sim_by_out[cur_out]
                            if p_sim is None or not validate_token_non_poisoning(
                                p_sim, tok, vocab_size=eff_vocab_size
                            ):
                                continue
                            c_sim = p_sim.deep_copy()
                            if not consume_tokens_non_poisoning(
                                c_sim, [tok], allow_guard_fail_open=True, vocab_size=eff_vocab_size
                            ):
                                continue
                            stopped = bool(c_sim.is_stopped())
                            ff = [] if stopped else [int(t) for t in c_sim.compute_ff_tokens() if int(t) not in stop_token_ids]
                            has_p = (not stopped) and (not ff) and _matcher_has_any_pruned_token(c_sim, json_gram, new_to_old)
                            term = stopped or bool(ff) or (not has_p)
                            if strict_ff_boundary and term:
                                continue
                            best_sim = None if term else c_sim
                            best_terminal = term
                        best_w = cw
                        best_child = cnid
                    if best_child < 0:
                        break
                    cur_out = len(out_tokens)
                    out_tokens.append(trie_tok[best_child])
                    out_parents.append(cur_out - 1)
                    out_depths.append(out_depths[-1] + 1)
                    step_sh = (best_w / parent_cont_w) if parent_cont_w > 0.0 else 0.0
                    out_shares.append(min(1.0, max(0.0, step_sh)))
                    sim_by_out.append(best_sim)
                    if best_terminal:
                        break
                    cur_trie = best_child
        else:
            # Max-heap entries: (-score, depth, tie_seq, trie_nid, parent_out_id)
            heap: list[tuple[float, int, int, int, int]] = []
            out_trie_cont_w: list[float] = [total_w]
            tie_seq = 0
            for tok, cnid in trie_children[0].items():
                score = (trie_w[cnid] / total_w) * gamma_pow[1]
                tie_seq += 1
                heapq.heappush(heap, (-score, 1, tie_seq, cnid, 0))

            if use_zc_matcher and matcher is not None:
                out_paths: list[tuple[int, ...]] = [()]
                out_can_expand: list[bool] = [True]
                cur_path: list[int] = []
                with preserve_whitespace_guards(matcher):
                    try:
                        while heap and len(out_tokens) < eff_budget:
                            _neg_sc, depth, _ts, cnid, parent_out = heapq.heappop(heap)
                            tok = trie_tok[cnid]
                            if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                                continue
                            if not out_can_expand[parent_out]:
                                continue

                            target_path = out_paths[parent_out]
                            lca = 0
                            lim = min(len(cur_path), len(target_path))
                            while lca < lim and cur_path[lca] == target_path[lca]:
                                lca += 1
                            if len(cur_path) > lca:
                                rollback_matcher_exact(matcher, len(cur_path) - lca)
                                del cur_path[lca:]
                            if lca < len(target_path):
                                need = list(target_path[lca:])
                                n_ok = int(matcher.try_consume_tokens(need))
                                cur_path.extend(need[:n_ok])
                                if n_ok != len(need):
                                    raise RuntimeError(
                                        f"Zero-clone suffix tree replay failed: consumed {n_ok}/{len(need)} parent tokens."
                                    )

                            if int(matcher.try_consume_tokens([tok])) != 1:
                                continue
                            cur_path.append(tok)
                            stopped = bool(matcher.is_stopped())
                            ff = (
                                []
                                if stopped
                                else [int(t) for t in matcher.compute_ff_tokens() if int(t) not in stop_token_ids]
                            )
                            has_p = (
                                (not stopped)
                                and (not ff)
                                and _matcher_has_any_pruned_token(matcher, json_gram, new_to_old)
                            )
                            is_term = stopped or bool(ff) or (not has_p)
                            if strict_ff_boundary and is_term:
                                rollback_matcher_exact(matcher, 1)
                                cur_path.pop()
                                continue

                            can_expand = not is_term
                            new_out = len(out_tokens)
                            out_tokens.append(tok)
                            out_parents.append(parent_out)
                            out_depths.append(depth)
                            p_cont_w = out_trie_cont_w[parent_out]
                            step_sh = (trie_w[cnid] / p_cont_w) if p_cont_w > 0.0 else 0.0
                            out_shares.append(min(1.0, max(0.0, step_sh)))
                            out_paths.append(target_path + (tok,))
                            out_can_expand.append(can_expand)

                            ch_map = trie_children[cnid] if (can_expand and depth < max_depth) else None
                            if ch_map:
                                ch_tot = 0.0
                                nd = depth + 1
                                gp = gamma_pow[nd]
                                for _ctok, grand_nid in ch_map.items():
                                    w_gn = trie_w[grand_nid]
                                    ch_tot += w_gn
                                    sc = (w_gn / total_w) * gp
                                    tie_seq += 1
                                    heapq.heappush(heap, (-sc, nd, tie_seq, grand_nid, new_out))
                                out_trie_cont_w.append(ch_tot)
                            else:
                                out_trie_cont_w.append(0.0)
                    finally:
                        if cur_path:
                            rollback_matcher_exact(matcher, len(cur_path))
            else:
                while heap and len(out_tokens) < eff_budget:
                    _neg_sc, depth, _ts, cnid, parent_out = heapq.heappop(heap)
                    tok = trie_tok[cnid]
                    if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                        continue

                    child_sim: Any = None
                    can_expand = True
                    if matcher is not None:
                        p_sim = sim_by_out[parent_out]
                        if p_sim is None or not validate_token_non_poisoning(
                            p_sim, tok, vocab_size=eff_vocab_size
                        ):
                            continue
                        c_sim = p_sim.deep_copy()
                        if not consume_tokens_non_poisoning(
                            c_sim, [tok], allow_guard_fail_open=True, vocab_size=eff_vocab_size
                        ):
                            continue
                        stopped = bool(c_sim.is_stopped())
                        ff = [] if stopped else [int(t) for t in c_sim.compute_ff_tokens() if int(t) not in stop_token_ids]
                        has_p = (not stopped) and (not ff) and _matcher_has_any_pruned_token(c_sim, json_gram, new_to_old)
                        is_term = stopped or bool(ff) or (not has_p)
                        if strict_ff_boundary and is_term:
                            continue
                        can_expand = not is_term
                        child_sim = c_sim if can_expand else None

                    new_out = len(out_tokens)
                    out_tokens.append(tok)
                    out_parents.append(parent_out)
                    out_depths.append(depth)
                    p_cont_w = out_trie_cont_w[parent_out]
                    step_sh = (trie_w[cnid] / p_cont_w) if p_cont_w > 0.0 else 0.0
                    out_shares.append(min(1.0, max(0.0, step_sh)))
                    sim_by_out.append(child_sim)

                    ch_map = trie_children[cnid] if (can_expand and depth < max_depth) else None
                    if ch_map:
                        ch_tot = 0.0
                        nd = depth + 1
                        gp = gamma_pow[nd]
                        for _ctok, grand_nid in ch_map.items():
                            w_gn = trie_w[grand_nid]
                            ch_tot += w_gn
                            sc = (w_gn / total_w) * gp
                            tie_seq += 1
                            heapq.heappush(heap, (-sc, nd, tie_seq, grand_nid, new_out))
                        out_trie_cont_w.append(ch_tot)
                    else:
                        out_trie_cont_w.append(0.0)

        if len(out_tokens) <= 1:
            self._k0_fallbacks += 1
            return _singleton_tree(
                root_tok, match_len=max_mlen, hit_count=len(weighted_hits), top_share=top_share
            )

        is_lin = _is_linear_parents(out_parents)
        mode = "linear" if is_lin else "tree"
        confidence = min(1.0, top_share * min(1.0, float(max_mlen) / 4.0))
        return DraftTree(
            tokens=tuple(out_tokens),
            parent_ids=tuple(out_parents),
            depths=tuple(out_depths),
            causal_mask=build_causal_mask(out_parents),
            confidence=confidence,
            match_len=max_mlen,
            hit_count=len(weighted_hits),
            is_linear=is_lin,
            mode=mode,
            top_share=top_share,
            path_shares=tuple(out_shares),
        )


# Measured Qwen4-35B-A3B 256-expert MoE relative target verify cost C_tgt(w) for w drafted tokens
# (L_q = w + 1 tokens verified in parallel). Shared across fs-e6uu (Suffix -> MTP Cascade) and
# fs-3c4l (HybridSpec draft-side Dinkelbach dynamic length selector).
MOE_C_TGT: Mapping[int, float] = MappingProxyType(
    {
        0: 1.00,
        1: 1.20,
        2: 1.48,
        3: 1.73,
        4: 2.02,
        5: 2.18,
        6: 2.38,
        7: 2.55,
    }
)
_MOE_C_TGT_TUPLE: tuple[float, ...] = tuple(MOE_C_TGT[i] for i in range(len(MOE_C_TGT)))
MOE_SUFFIX_MAX_DRAFT_K: int = 3  # L_q <= 4 default cap on 256E MoE (avoids L_q=5 expert-union cliff)
MOE_SUFFIX_MIN_MATCH_LEN: int = 3
MOE_CPU_SUFFIX_COST: float = 0.002  # ~0.047 ms CPU lookup vs ~22 ms target MoE verify step

# Calibrated per-step neural MTP draft cost presets relative to 1-token R1 target decode cost
# (forensic sharpening from `fs-dwdf`: never hardcode `0.06`, which overstates `R_mtp` by +15-20%
# and makes zero-cost `SessionSuffixTree` yield prematurely to expensive MTP):
#   - `oQ4e-mtp` argmax on M4 Pro: ~0.14-0.16x R1 per step (`K=3` -> `1.73 + 3*0.15 = 2.18x R1`).
#   - Constrained JSON topk16 adds ~+0.03x R1 per step (~0.18x R1/step).
#   - Lower post-`fs-76wu`/`fs-fyim` fast-B1 MTP; higher on lower-bpw `oMX`/`xort3` targets.
MTP_DEFAULT_STEP_COST_OQ4E: float = 0.15
MTP_CONSTRAINED_TOPK16_STEP_DELTA: float = 0.03


_INF: float = math.inf


def _reject_bool_numeric(val: Any, name: str) -> None:
    tv = type(val)
    if tv is float or tv is int:
        return
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric value, not bool; got {val!r}")


def select_dinkelbach_draft_len(
    p_hat: float,
    max_avail: int,
    *,
    cost_curve: Mapping[int, float] | None = None,
    max_w: int = MOE_SUFFIX_MAX_DRAFT_K,
    base_rows: int = 1,
    draft_overhead_per_tok: float = 0.0,
    fixed_overhead: float = MOE_CPU_SUFFIX_COST,
    min_rate: float | None = None,
) -> int:
    """Select Dinkelbach marginal-utility draft length `w*(p_hat) = argmax_w E[tok(w, p_hat)] / C(w)`.

    Under geometric per-token acceptance probability `p_hat in [0, 1]`, verifying `w` drafted
    tokens on top of `base_rows >= 1` pending anchor rows (`L_q = base_rows + w`) emits
    `E[tok(w, p_hat)] = sum_{i=0}^{w} p_hat^i` new tokens at relative cost
    `cost_curve[(base_rows - 1) + w] + fixed_overhead + w * draft_overhead_per_tok`.

    Returns `w* in [0, min(max_avail, max_w)]`. Fails closed (returns `0`) on non-finite / negative
    overheads, `min_rate=NaN/+inf`, `base_rows < 1`, or when no `w >= 1` strictly beats baseline
    `w = 0` (`1.0 / cost_curve[base_rows - 1]`) and `min_rate`. Rejects `bool` numeric arguments.
    """
    _reject_bool_numeric(p_hat, "p_hat")
    _reject_bool_numeric(max_avail, "max_avail")
    _reject_bool_numeric(max_w, "max_w")
    _reject_bool_numeric(base_rows, "base_rows")
    _reject_bool_numeric(draft_overhead_per_tok, "draft_overhead_per_tok")
    _reject_bool_numeric(fixed_overhead, "fixed_overhead")
    if min_rate is not None:
        _reject_bool_numeric(min_rate, "min_rate")

    eff_max_avail = int(max_avail)
    eff_max_w = int(max_w)
    eff_base_rows = int(base_rows)
    if eff_max_avail <= 0 or eff_max_w <= 0 or eff_base_rows < 1:
        return 0
    try:
        p_raw = float(p_hat)
        per_tok_oh = float(draft_overhead_per_tok)
        fix_oh = float(fixed_overhead)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(p_raw) or p_raw <= 0.0:
        return 0
    if not math.isfinite(per_tok_oh) or per_tok_oh < 0.0:
        return 0
    if not math.isfinite(fix_oh) or fix_oh < 0.0:
        return 0
    p = min(1.0, p_raw)

    curve = MOE_C_TGT if cost_curve is None else cost_curve
    base_idx = eff_base_rows - 1
    base_cost = curve.get(base_idx)
    if base_cost is None:
        return 0
    _reject_bool_numeric(base_cost, f"cost_curve[{base_idx}]")
    try:
        base_cost_f = float(base_cost)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(base_cost_f) or base_cost_f <= 0.0:
        return 0

    best_w = 0
    best_rate = 1.0 / base_cost_f
    if min_rate is not None:
        try:
            mr_val = float(min_rate)
        except (TypeError, ValueError):
            return 0
        if math.isnan(mr_val) or (math.isinf(mr_val) and mr_val > 0.0):
            return 0
        best_rate = max(best_rate, mr_val)

    cap = min(eff_max_avail, eff_max_w)
    p_pow = 1.0
    exp_tok = 1.0
    for w in range(1, cap + 1):
        c_raw = curve.get(base_idx + w)
        if c_raw is None:
            break
        _reject_bool_numeric(c_raw, f"cost_curve[{base_idx + w}]")
        try:
            c_val = float(c_raw)
        except (TypeError, ValueError):
            break
        if not math.isfinite(c_val) or c_val <= 0.0:
            break
        p_pow *= p
        exp_tok += p_pow
        total_cost = c_val + fix_oh + float(w) * per_tok_oh
        if not math.isfinite(total_cost) or total_cost <= 0.0:
            continue
        rate = exp_tok / total_cost
        if rate > best_rate:
            best_rate = rate
            best_w = w
    return best_w


def _extract_cost_curve_entry(
    curve: Any,
    idx: int,
    *,
    is_mapping: bool,
    curve_len: int,
) -> tuple[bool, float | None]:
    """Return `(present, finite_positive_float_or_None)` for `curve[idx]`, rejecting bools."""
    if is_mapping:
        if idx not in curve:
            return False, None
        raw = curve[idx]
    else:
        if idx < 0 or idx >= curve_len:
            return False, None
        raw = curve[idx]
    tr = type(raw)
    if tr is float:
        val = raw
    elif tr is int:
        val = float(raw)
    else:
        _reject_bool_numeric(raw, f"cost_curve[{idx}]")
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return True, None
    if not math.isfinite(val) or val <= 0.0:
        return True, None
    return True, val


def select_dinkelbach_survival_len(
    survival_probs: Sequence[float],
    max_avail: int,
    *,
    cost_curve: Mapping[int, float] | Sequence[float] | None = None,
    max_w: int = 7,
    base_rows: int = 1,
    draft_overhead_per_tok: float = 0.0,
    fixed_overhead: float = 0.0,
    min_rate: float | None = None,
) -> int:
    """Select global-argmax non-geometric Dinkelbach draft length (`fs-926r`, Theorem 5B.3).

    Given marginal survival probabilities `S_1, S_2, ..., S_W` (`1 >= S_1 >= S_2 >= ... >= S_W >= 0`,
    where `S_j = P(accept >= j tokens)`), verifying `w` drafted tokens on top of `base_rows >= 1`
    pending anchor rows (`L_q = base_rows + w`) emits expected
    `E[tok(w)] = 1.0 + sum_{j=0}^{w-1} survival_probs[j]` new tokens at relative cost
    `cost_curve[(base_rows - 1) + w] + fixed_overhead + w * draft_overhead_per_tok`.

    MANDATORY GLOBAL ARGMAX over `w = 1..cap` (`cap = min(max_avail, max_w, len(survival_probs))`):
    never exits early on a local first-order decrease because shipped `MOE_C_TGT` is non-convex
    and admits strict non-global local maxima (e.g., at `K=3` vs `K=4..7`).

    `fixed_overhead` defaults to `0.0` for pure cost-curve comparisons; production Part B callers
    accounting for CPU suffix-tree lookup cost should pass `fixed_overhead=MOE_CPU_SUFFIX_COST`.

    Fail-closed contract:
      - Raises `ValueError` on any `bool` / `np.bool_` numeric argument or accessed entry.
      - Returns `0` on `max_avail <= 0`, `max_w <= 0`, `base_rows < 1`, negative/non-finite
        overheads, `min_rate=NaN/+inf`, missing/non-positive/non-finite `cost_curve` entries,
        out-of-range (`not 0 <= S_j <= 1`) or strictly non-monotone (`S_j > S_{j-1} + 1e-12`)
        survival probabilities, or when no `w >= 1` strictly beats both baseline `w = 0`
        (`1.0 / cost_curve[base_rows - 1]`) and `min_rate`.
    """
    inf = _INF
    if type(max_avail) is int:
        eff_max_avail = max_avail
    else:
        _reject_bool_numeric(max_avail, "max_avail")
        try:
            eff_max_avail = int(max_avail)
        except (TypeError, ValueError, OverflowError):
            return 0
    if type(max_w) is int:
        eff_max_w = max_w
    else:
        _reject_bool_numeric(max_w, "max_w")
        try:
            eff_max_w = int(max_w)
        except (TypeError, ValueError, OverflowError):
            return 0
    if type(base_rows) is int:
        eff_base_rows = base_rows
    else:
        _reject_bool_numeric(base_rows, "base_rows")
        try:
            eff_base_rows = int(base_rows)
        except (TypeError, ValueError, OverflowError):
            return 0
    if type(draft_overhead_per_tok) is float:
        per_tok_oh = draft_overhead_per_tok
    else:
        _reject_bool_numeric(draft_overhead_per_tok, "draft_overhead_per_tok")
        try:
            per_tok_oh = float(draft_overhead_per_tok)
        except (TypeError, ValueError, OverflowError):
            return 0
    if type(fixed_overhead) is float:
        fix_oh = fixed_overhead
    else:
        _reject_bool_numeric(fixed_overhead, "fixed_overhead")
        try:
            fix_oh = float(fixed_overhead)
        except (TypeError, ValueError, OverflowError):
            return 0
    if min_rate is not None and type(min_rate) is not float:
        _reject_bool_numeric(min_rate, "min_rate")

    tsurv = type(survival_probs)
    if tsurv is list or tsurv is tuple:
        n_surv = len(survival_probs)
    elif isinstance(survival_probs, (bool, np.bool_)):
        raise ValueError(
            f"survival_probs must be a sequence of floats, not bool; got {survival_probs!r}"
        )
    elif isinstance(survival_probs, (str, bytes, bytearray)):
        return 0
    elif isinstance(survival_probs, np.ndarray):
        if survival_probs.ndim != 1:
            return 0
        n_surv = int(survival_probs.shape[0])
    elif isinstance(survival_probs, Sequence):
        n_surv = len(survival_probs)
    else:
        return 0

    if eff_max_avail <= 0 or eff_max_w <= 0 or eff_base_rows < 1:
        return 0
    if not (0.0 <= per_tok_oh < inf) or not (0.0 <= fix_oh < inf):
        return 0

    cap = eff_max_avail if eff_max_avail < eff_max_w else eff_max_w
    if n_surv < cap:
        cap = n_surv
    if cap <= 0:
        return 0

    if cost_curve is None or cost_curve is MOE_C_TGT:
        base_idx = eff_base_rows - 1
        moe_len = len(_MOE_C_TGT_TUPLE)
        if base_idx >= moe_len:
            return 0
        best_w = 0
        best_rate = 1.0 / _MOE_C_TGT_TUPLE[base_idx]
        if min_rate is not None:
            if type(min_rate) is float:
                mr_val = min_rate
            else:
                try:
                    mr_val = float(min_rate)
                except (TypeError, ValueError, OverflowError):
                    return 0
            if mr_val != mr_val or mr_val == inf:
                return 0
            if mr_val > best_rate:
                best_rate = mr_val
        lim = cap
        avail_c = moe_len - 1 - base_idx
        if avail_c < lim:
            lim = avail_c
        exp_tok = 1.0
        prev_s = 1.0
        moe_tup = _MOE_C_TGT_TUPLE
        if per_tok_oh == 0.0:
            for w in range(1, lim + 1):
                s_raw = survival_probs[w - 1]
                if type(s_raw) is float:
                    s_val = s_raw
                elif type(s_raw) is int:
                    s_val = float(s_raw)
                else:
                    _reject_bool_numeric(s_raw, f"survival_probs[{w - 1}]")
                    try:
                        s_val = float(s_raw)
                    except (TypeError, ValueError, OverflowError):
                        return 0
                if not (0.0 <= s_val <= 1.0):
                    return 0
                if s_val > prev_s:
                    if s_val - prev_s > 1e-12:
                        return 0
                    s_val = prev_s
                prev_s = s_val
                exp_tok += s_val
                total_cost = moe_tup[base_idx + w] + fix_oh
                if not (0.0 < total_cost < inf):
                    return 0
                rate = exp_tok / total_cost
                if rate > best_rate:
                    best_rate = rate
                    best_w = w
        else:
            for w in range(1, lim + 1):
                s_raw = survival_probs[w - 1]
                if type(s_raw) is float:
                    s_val = s_raw
                elif type(s_raw) is int:
                    s_val = float(s_raw)
                else:
                    _reject_bool_numeric(s_raw, f"survival_probs[{w - 1}]")
                    try:
                        s_val = float(s_raw)
                    except (TypeError, ValueError, OverflowError):
                        return 0
                if not (0.0 <= s_val <= 1.0):
                    return 0
                if s_val > prev_s:
                    if s_val - prev_s > 1e-12:
                        return 0
                    s_val = prev_s
                prev_s = s_val
                exp_tok += s_val
                total_cost = moe_tup[base_idx + w] + fix_oh + w * per_tok_oh
                if not (0.0 < total_cost < inf):
                    return 0
                rate = exp_tok / total_cost
                if rate > best_rate:
                    best_rate = rate
                    best_w = w
        return best_w

    curve: Any = cost_curve
    tcur = type(curve)
    if tcur is MappingProxyType or tcur is dict:
        is_mapping = True
        curve_len = 0
    elif tcur is list or tcur is tuple:
        is_mapping = False
        curve_len = len(curve)
    elif isinstance(curve, Mapping):
        is_mapping = True
        curve_len = 0
    elif isinstance(curve, (str, bytes, bytearray)):
        return 0
    elif isinstance(curve, np.ndarray):
        if curve.ndim != 1:
            return 0
        is_mapping = False
        curve_len = int(curve.shape[0])
    elif isinstance(curve, Sequence):
        is_mapping = False
        curve_len = len(curve)
    else:
        return 0

    base_idx = eff_base_rows - 1
    if is_mapping:
        _curve_get = curve.get
        base_raw = _curve_get(base_idx)
        if base_raw is None:
            return 0
    else:
        _curve_get = None
        if base_idx >= curve_len:
            return 0
        base_raw = curve[base_idx]
    tb = type(base_raw)
    if tb is float:
        base_cost_f = base_raw
    elif tb is int:
        base_cost_f = float(base_raw)
    else:
        _reject_bool_numeric(base_raw, f"cost_curve[{base_idx}]")
        try:
            base_cost_f = float(base_raw)
        except (TypeError, ValueError, OverflowError):
            return 0
    if not (0.0 < base_cost_f < inf):
        return 0

    best_w = 0
    best_rate = 1.0 / base_cost_f
    if min_rate is not None:
        if type(min_rate) is float:
            mr_val = min_rate
        else:
            try:
                mr_val = float(min_rate)
            except (TypeError, ValueError, OverflowError):
                return 0
        if mr_val != mr_val or mr_val == inf:
            return 0
        if mr_val > best_rate:
            best_rate = mr_val

    exp_tok = 1.0
    prev_s = 1.0
    has_per_tok = per_tok_oh != 0.0
    if is_mapping:
        for w in range(1, cap + 1):
            c_idx = base_idx + w
            c_raw = _curve_get(c_idx)  # type: ignore[misc]
            if c_raw is None:
                if c_idx not in curve:
                    break
                return 0
            tc = type(c_raw)
            if tc is float:
                c_val = c_raw
            elif tc is int:
                c_val = float(c_raw)
            else:
                _reject_bool_numeric(c_raw, f"cost_curve[{c_idx}]")
                try:
                    c_val = float(c_raw)
                except (TypeError, ValueError, OverflowError):
                    return 0
            if not (0.0 < c_val < inf):
                return 0

            s_raw = survival_probs[w - 1]
            ts = type(s_raw)
            if ts is float:
                s_val = s_raw
            elif ts is int:
                s_val = float(s_raw)
            else:
                _reject_bool_numeric(s_raw, f"survival_probs[{w - 1}]")
                try:
                    s_val = float(s_raw)
                except (TypeError, ValueError, OverflowError):
                    return 0
            if not (0.0 <= s_val <= 1.0):
                return 0
            if s_val > prev_s:
                if s_val - prev_s > 1e-12:
                    return 0
                s_val = prev_s
            prev_s = s_val

            exp_tok += s_val
            total_cost = (c_val + fix_oh + w * per_tok_oh) if has_per_tok else (c_val + fix_oh)
            if not (0.0 < total_cost < inf):
                return 0
            rate = exp_tok / total_cost
            if rate > best_rate:
                best_rate = rate
                best_w = w
    else:
        lim = cap
        avail_c = curve_len - 1 - base_idx
        if avail_c < lim:
            lim = avail_c
        for w in range(1, lim + 1):
            c_idx = base_idx + w
            c_raw = curve[c_idx]
            tc = type(c_raw)
            if tc is float:
                c_val = c_raw
            elif tc is int:
                c_val = float(c_raw)
            else:
                _reject_bool_numeric(c_raw, f"cost_curve[{c_idx}]")
                try:
                    c_val = float(c_raw)
                except (TypeError, ValueError, OverflowError):
                    return 0
            if not (0.0 < c_val < inf):
                return 0

            s_raw = survival_probs[w - 1]
            ts = type(s_raw)
            if ts is float:
                s_val = s_raw
            elif ts is int:
                s_val = float(s_raw)
            else:
                _reject_bool_numeric(s_raw, f"survival_probs[{w - 1}]")
                try:
                    s_val = float(s_raw)
                except (TypeError, ValueError, OverflowError):
                    return 0
            if not (0.0 <= s_val <= 1.0):
                return 0
            if s_val > prev_s:
                if s_val - prev_s > 1e-12:
                    return 0
                s_val = prev_s
            prev_s = s_val

            exp_tok += s_val
            total_cost = (c_val + fix_oh + w * per_tok_oh) if has_per_tok else (c_val + fix_oh)
            if not (0.0 < total_cost < inf):
                return 0
            rate = exp_tok / total_cost
            if rate > best_rate:
                best_rate = rate
                best_w = w
    return best_w


class OnlineSurvivalTable:
    """Compact (`784 B <= 1 KiB`) right-censored Kaplan-Meier `(m_bucket, high_share)` survival table (`fs-926r`).

    Tracks conditional continuation hazards `h_d = P(accept >= d + 1 | accept >= d)` across:
      - `NUM_M = 7` suffix match-length buckets: `m in {<=2, 3, 4, 5, 6, 7, >=8}`
      - `NUM_Q = 2` root consensus buckets: `high_share = (top_share >= q_thresh)` (`q_thresh = 0.75`)
      - `max_d = 7` depths (compact per Wave-3 W4a: `7 * 2 * 7 * 2 = 196` `float32` = `784 B`)

    Right-censoring unbiasedness (Kaplan-Meier product-limit estimator):
      - Given a round that drafted `w` tokens and accepted `a` (`0 <= a <= w`), depths
        `d = 0 .. min(a, w, max_d) - 1` succeeded (`hits = decay*hits + 1`, `trials = decay*trials + 1`).
      - If `a < min(w, max_d)`, depth `d = a` was observed rejected (`hits = decay*hits`,
        `trials = decay*trials + 1`).
      - Depths `d > a` (unreached) and `d >= w` (right-censored when `a == w`) are NOT updated.
      - Marginal survival `S_k = prod_{d=0}^{k-1} h_d` is automatically monotone non-increasing
        in `[0, 1]` and asymptotically unbiased under variable censoring lengths `w`.
    """

    NUM_M: int = 7
    NUM_Q: int = 2
    DEFAULT_MAX_D: int = 7

    _PRIOR_H_HIGH: tuple[float, ...] = (0.35, 0.45, 0.55, 0.62, 0.68, 0.73, 0.78)
    _PRIOR_H_LOW: tuple[float, ...] = (0.12, 0.15, 0.20, 0.24, 0.28, 0.30, 0.34)
    _PRIOR_CONT_BOOST: tuple[float, ...] = (0.00, 0.12, 0.18, 0.22, 0.24, 0.25, 0.26)

    def __init__(
        self,
        *,
        max_d: int = DEFAULT_MAX_D,
        decay: float = 0.992,
        prior_strength: float = 4.0,
        q_thresh: float = 0.75,
        share_beta: float = 0.35,
    ) -> None:
        _reject_bool_numeric(max_d, "max_d")
        _reject_bool_numeric(decay, "decay")
        _reject_bool_numeric(prior_strength, "prior_strength")
        _reject_bool_numeric(q_thresh, "q_thresh")
        _reject_bool_numeric(share_beta, "share_beta")

        eff_max_d = int(max_d)
        if eff_max_d < 1:
            raise ValueError(f"max_d must be >= 1, got {max_d!r}")
        eff_decay = float(decay)
        if not math.isfinite(eff_decay) or not (0.0 < eff_decay <= 1.0):
            raise ValueError(f"decay must be finite in (0, 1], got {decay!r}")
        eff_ps = float(prior_strength)
        if not math.isfinite(eff_ps) or eff_ps < 0.0:
            raise ValueError(f"prior_strength must be finite >= 0, got {prior_strength!r}")
        eff_qt = float(q_thresh)
        if not math.isfinite(eff_qt) or not (0.0 <= eff_qt <= 1.0):
            raise ValueError(f"q_thresh must be finite in [0, 1], got {q_thresh!r}")
        eff_beta = float(share_beta)
        if not math.isfinite(eff_beta) or not (0.0 <= eff_beta <= 1.0):
            raise ValueError(f"share_beta must be finite in [0, 1], got {share_beta!r}")

        self.max_d: int = eff_max_d
        self.decay: float = eff_decay
        self.prior_strength: float = eff_ps
        self.q_thresh: float = eff_qt
        self.share_beta: float = eff_beta
        self._stride: int = eff_max_d * 2

        cont_boost = [
            self._PRIOR_CONT_BOOST[d] if d < len(self._PRIOR_CONT_BOOST) else self._PRIOR_CONT_BOOST[-1]
            for d in range(eff_max_d)
        ]
        self._prior_h: tuple[tuple[tuple[float, ...], ...], ...] = tuple(
            tuple(
                tuple(
                    min(
                        0.95,
                        (self._PRIOR_H_HIGH[mb] if qh == 1 else self._PRIOR_H_LOW[mb])
                        + (cont_boost[d] if qh == 1 else 0.5 * cont_boost[d]),
                    )
                    for d in range(eff_max_d)
                )
                for qh in range(self.NUM_Q)
            )
            for mb in range(self.NUM_M)
        )
        self._prior_hits: tuple[tuple[tuple[float, ...], ...], ...] = tuple(
            tuple(
                tuple(eff_ps * h for h in self._prior_h[mb][qh])
                for qh in range(self.NUM_Q)
            )
            for mb in range(self.NUM_M)
        )
        self._buf: array = array("f", [0.0]) * (self.NUM_M * self.NUM_Q * self._stride)

    def state_bytes(self) -> int:
        """Exact resident byte size of the flat float32 survival accumulator buffer."""
        return len(self._buf) * self._buf.itemsize

    @property
    def nbytes(self) -> int:
        return self.state_bytes()

    def reset(self) -> None:
        """Reset all decayed hit/trial accumulators to zero (preserving prior & hyperparameters)."""
        self._buf = array("f", [0.0]) * len(self._buf)

    @staticmethod
    def _m_bucket(match_len: int) -> int:
        if match_len <= 2:
            return 0
        if match_len >= 8:
            return 6
        return match_len - 2

    def predict_survival(
        self,
        match_len: int,
        top_share: float,
        max_len: int,
        path_shares: Sequence[float] | None = None,
        *,
        share_beta: float | None = None,
    ) -> list[float]:
        """Return monotone non-increasing marginal survival vector `[S_1, ..., S_n]` in `[0, 1]`.

        When `path_shares` is supplied (1D sequence of per-depth conditional continuation shares
        aligned with `DraftTree.path_shares` on a `linear_only=True` chain), depths
        `d < min(len(path_shares), n)` attenuate conditional hazard `h_d` by
        `1 - share_beta * (1 - sh_d)`, while deeper steps `d >= len(path_shares)` remain
        unattenuated. For low-consensus roots (`top_share < q_thresh`, i.e. `qh == 0`), finite
        `path_shares[0] >= 0.0` (matching the clamp-to-`1.0` semantics for `sh >= 1.0`) does not
        re-attenuate depth `d == 0` because the `qh == 0` bucket already conditions on root
        branching (`path_shares[0] == top_share`), avoiding double-attenuation while retaining
        full attenuation for deeper splits `d >= 1`. Non-finite or negative entries attenuate
        conservatively (`sh_d -> 0.0`); non-sequence / `str` / `bytes` / non-1D / `bool` inputs
        raise `ValueError`.
        """
        inf = _INF
        if type(match_len) is int:
            ml = match_len
        else:
            _reject_bool_numeric(match_len, "match_len")
            ml = int(match_len)
        if type(top_share) is float:
            ts = top_share
        else:
            _reject_bool_numeric(top_share, "top_share")
            ts = float(top_share)
        if type(max_len) is int:
            n = max_len
        else:
            _reject_bool_numeric(max_len, "max_len")
            n = int(max_len)
        if share_beta is None:
            eff_beta = self.share_beta
        else:
            _reject_bool_numeric(share_beta, "share_beta")
            eff_beta = float(share_beta)
            if not (0.0 <= eff_beta <= 1.0):
                raise ValueError(f"share_beta must be finite in [0, 1], got {share_beta!r}")

        n_sh = 0
        if path_shares is not None:
            tps = type(path_shares)
            if tps is tuple or tps is list:
                n_sh = len(path_shares)
            elif isinstance(path_shares, (bool, np.bool_)):
                raise ValueError(
                    f"path_shares must be a sequence of floats or None, not bool; got {path_shares!r}"
                )
            elif isinstance(path_shares, (str, bytes, bytearray)):
                raise ValueError(
                    f"path_shares must be a sequence of floats or None, not {tps.__name__}"
                )
            elif isinstance(path_shares, np.ndarray):
                if path_shares.ndim != 1:
                    raise ValueError(
                        f"path_shares ndarray must be 1D, got shape {path_shares.shape}"
                    )
                n_sh = int(path_shares.shape[0])
            elif isinstance(path_shares, Sequence):
                n_sh = len(path_shares)
            else:
                raise ValueError(
                    f"path_shares must be a 1D sequence of floats or None, got {tps.__name__}"
                )

        if n <= 0:
            return []
        max_d = self.max_d
        if n > max_d:
            n = max_d

        mb = 0 if ml <= 2 else (6 if ml >= 8 else ml - 2)
        qh = 1 if (self.q_thresh <= ts < inf) else 0

        phits = self._prior_hits[mb][qh]
        buf = self._buf
        ps = self.prior_strength
        idx = (mb * 2 + qh) * self._stride
        out: list[float] = [0.0] * n
        s_cum = 1.0

        if path_shares is None:
            if ps > 0.0:
                for d in range(n):
                    s_cum *= (buf[idx] + phits[d]) / (buf[idx + 1] + ps)
                    out[d] = s_cum
                    idx += 2
            else:
                ph_row = self._prior_h[mb][qh]
                for d in range(n):
                    den = buf[idx + 1]
                    s_cum *= (buf[idx] / den) if den > 0.0 else ph_row[d]
                    out[d] = s_cum
                    idx += 2
        else:
            n_att = n if n <= n_sh else n_sh
            one_minus_beta = 1.0 - eff_beta
            if ps > 0.0:
                for d in range(n_att):
                    h = (buf[idx] + phits[d]) / (buf[idx + 1] + ps)
                    sh_raw = path_shares[d]
                    if type(sh_raw) is float:
                        sh = sh_raw
                    else:
                        _reject_bool_numeric(sh_raw, f"path_shares[{d}]")
                        sh = float(sh_raw)
                    if not (qh == 0 and d == 0 and 0.0 <= sh < inf):
                        if 0.0 <= sh < 1.0:
                            h *= one_minus_beta + eff_beta * sh
                        elif not (1.0 <= sh < inf):
                            h *= one_minus_beta
                    s_cum *= h
                    out[d] = s_cum
                    idx += 2
                for d in range(n_att, n):
                    s_cum *= (buf[idx] + phits[d]) / (buf[idx + 1] + ps)
                    out[d] = s_cum
                    idx += 2
            else:
                ph_row = self._prior_h[mb][qh]
                for d in range(n_att):
                    den = buf[idx + 1]
                    h = (buf[idx] / den) if den > 0.0 else ph_row[d]
                    sh_raw = path_shares[d]
                    if type(sh_raw) is float:
                        sh = sh_raw
                    else:
                        _reject_bool_numeric(sh_raw, f"path_shares[{d}]")
                        sh = float(sh_raw)
                    if not (qh == 0 and d == 0 and 0.0 <= sh < inf):
                        if 0.0 <= sh < 1.0:
                            h *= one_minus_beta + eff_beta * sh
                        elif not (1.0 <= sh < inf):
                            h *= one_minus_beta
                    s_cum *= h
                    out[d] = s_cum
                    idx += 2
                for d in range(n_att, n):
                    den = buf[idx + 1]
                    s_cum *= (buf[idx] / den) if den > 0.0 else ph_row[d]
                    out[d] = s_cum
                    idx += 2
        return out

    def update(
        self,
        match_len: int,
        top_share: float,
        drafted_k: int,
        accepted: int,
    ) -> None:
        """Apply exact right-censored Kaplan-Meier exponential-decay update for one verified round."""
        _reject_bool_numeric(match_len, "match_len")
        _reject_bool_numeric(top_share, "top_share")
        _reject_bool_numeric(drafted_k, "drafted_k")
        _reject_bool_numeric(accepted, "accepted")

        dk = int(drafted_k)
        acc = int(accepted)
        if dk < 0:
            raise ValueError(f"drafted_k must be >= 0, got {drafted_k!r}")
        if acc < 0 or acc > dk:
            raise ValueError(f"accepted ({acc}) must be in [0, drafted_k={dk}]")
        if dk == 0:
            return
        ts = top_share if type(top_share) is float else float(top_share)
        if not math.isfinite(ts):
            return

        ml = int(match_len)
        mb = 0 if ml <= 2 else (6 if ml >= 8 else ml - 2)
        qh = 1 if ts >= self.q_thresh else 0
        buf = self._buf
        dec = self.decay
        base_off = (mb * 2 + qh) * self._stride

        n_obs = dk if dk < self.max_d else self.max_d
        n_hit = acc if acc < n_obs else n_obs
        for d in range(n_hit):
            p = base_off + (d << 1)
            buf[p] = buf[p] * dec + 1.0
            buf[p + 1] = buf[p + 1] * dec + 1.0
        if acc < n_obs:
            p = base_off + (acc << 1)
            buf[p] = buf[p] * dec
            buf[p + 1] = buf[p + 1] * dec + 1.0


@dataclass(frozen=True)
class PendingMtpPair:
    """One deferred `(token_id, prev_hidden, rope_pos)` input for stateful MTP KV catch-up (`fs-306e` / `fs-e6uu`)."""

    token_id: int
    prev_hidden: Any
    rope_pos: int

    def __len__(self) -> int:
        return 3

    def __iter__(self):
        yield self.token_id
        yield self.prev_hidden
        yield self.rope_pos

    def __getitem__(self, index: int) -> Any:
        if index == 0 or index == -3:
            return self.token_id
        if index == 1 or index == -2:
            return self.prev_hidden
        if index == 2 or index == -1:
            return self.rope_pos
        raise IndexError(f"PendingMtpPair index out of range: {index}")


def _concat_hidden_axis1(arrays: Sequence[Any]) -> Any:
    """Concatenate `[1, 1, D]` hidden tensors along axis 1 without importing MLX eagerly."""
    h_list = [
        a.reshape(1, 1, -1) if getattr(a, "ndim", 3) != 3 else a
        for a in arrays
    ]
    if len(h_list) == 1:
        return h_list[0]
    first = h_list[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(h_list, axis=1)
    if type(first).__module__.startswith("mlx"):
        import mlx.core as mx

        return mx.concatenate(h_list, axis=1)
    return np.concatenate([np.asarray(x) for x in h_list], axis=1)


class LazyMtpCatchupTracker:
    """Bounded lazy batched KV catch-up buffer (`<= 64` tail tokens) for stateful neural MTP drafters (`fs-306e` / `fs-e6uu`).

    During `SessionSuffixTree` streaks, accepted `(token_id, prev_hidden, rope_pos)` pairs are queued
    with `0` MTP forward passes. On a `suffix -> MTP` transition, `flush()` runs ONE batched catch-up
    pass.

    Overflow semantics:
      - When `auto_flush_fn` is provided (either on `__init__` or on `enqueue`/`enqueue_many`), hitting
        `max_pending` automatically flushes the full `<= max_pending` chunk in ONE batched pass so
        stateful MTP KV stays `0.0 ULP` exact with zero truncation and `cache_resets == 0` across
        arbitrary-length verbatim streaks (`>= 128` tokens).
      - When `auto_flush_fn` is `None`, the buffer keeps the most recent `max_pending` pairs and sets
        `overflowed=True` so the next `flush()` signals `reset_cache=True`.
    """

    def __init__(
        self,
        *,
        max_pending: int = 64,
        auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = None,
    ) -> None:
        _reject_bool_numeric(max_pending, "max_pending")
        if int(max_pending) <= 0:
            raise ValueError(f"max_pending must be positive, got {max_pending}")
        self.max_pending: int = int(max_pending)
        self._auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = auto_flush_fn
        self.pending_pairs: list[PendingMtpPair] = []
        self.overflowed: bool = False
        self.catchup_calls: int = 0
        self.catchup_tokens: int = 0
        self.cache_resets: int = 0
        self.auto_flushes: int = 0

    def enqueue(
        self,
        token_id: int,
        prev_hidden: Any,
        rope_pos: int,
        *,
        auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = None,
    ) -> None:
        """Queue one accepted token + pre-token hidden state without invoking the MTP drafter."""
        cb = auto_flush_fn if auto_flush_fn is not None else self._auto_flush_fn
        if cb is not None:
            if len(self.pending_pairs) >= self.max_pending:
                self.flush(cb)
                self.auto_flushes += 1
            self.pending_pairs.append(PendingMtpPair(int(token_id), prev_hidden, int(rope_pos)))
            if len(self.pending_pairs) >= self.max_pending:
                self.flush(cb)
                self.auto_flushes += 1
            return

        self.pending_pairs.append(PendingMtpPair(int(token_id), prev_hidden, int(rope_pos)))
        if len(self.pending_pairs) > self.max_pending:
            del self.pending_pairs[: len(self.pending_pairs) - self.max_pending]
            self.overflowed = True

    def enqueue_many(
        self,
        tokens: Sequence[int],
        hiddens: Sequence[Any],
        start_pos: int,
        *,
        auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = None,
    ) -> None:
        """Queue a contiguous accepted span starting at `start_pos`."""
        if len(tokens) != len(hiddens):
            raise ValueError(f"Mismatched tokens ({len(tokens)}) vs hiddens ({len(hiddens)})")
        cb = auto_flush_fn if auto_flush_fn is not None else self._auto_flush_fn
        if cb is not None and self.pending_pairs and (len(self.pending_pairs) + len(tokens)) > self.max_pending:
            self.flush(cb)
            self.auto_flushes += 1
        base = int(start_pos)
        for idx, (tok, h_i) in enumerate(zip(tokens, hiddens)):
            self.enqueue(int(tok), h_i, base + idx, auto_flush_fn=cb)

    def flush(
        self,
        warm_fn: Callable[[list[int], Any, list[int], bool], None],
    ) -> int:
        """Execute ONE batched catch-up pass for all queued pairs; returns flushed token count."""
        if not self.pending_pairs:
            return 0
        toks = [p.token_id for p in self.pending_pairs]
        positions = [p.rope_pos for p in self.pending_pairs]
        h_cat = _concat_hidden_axis1([p.prev_hidden for p in self.pending_pairs])
        need_reset = self.overflowed
        warm_fn(toks, h_cat, positions, need_reset)
        n_flushed = len(toks)
        self.catchup_calls += 1
        self.catchup_tokens += n_flushed
        if need_reset:
            self.cache_resets += 1
        self.pending_pairs.clear()
        self.overflowed = False
        return n_flushed

    def clear(self) -> None:
        self.pending_pairs.clear()
        self.overflowed = False


def _geometric_expected_tokens_real(p: float, k: float) -> float:
    """Closed-form geometric expected tokens `E[tok | p, k] = (1 - p^(k + 1)) / (1 - p)` for real `k > 0`."""
    if p <= 0.0 or k <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 + k
    if p < 1.0 - 1e-12:
        try:
            return (1.0 - (p ** (k + 1.0))) / (1.0 - p)
        except (OverflowError, ZeroDivisionError):
            return 1.0 / (1.0 - p)
    delta = 1.0 - p
    try:
        return -math.expm1(math.log1p(-delta) * (k + 1.0)) / delta
    except (OverflowError, ZeroDivisionError):
        return 1.0 + k


def _project_mtp_tokens_to_horizon(
    obs_tokens: float,
    obs_k: float,
    target_k: float,
) -> float:
    """Project observed `obs_tokens` at horizon `obs_k` to `target_k` via exact geometric inversion.

    Solves `(1 - p^(obs_k + 1)) / (1 - p) = obs_tokens` for `p in [0, 1]` and evaluates
    `(1 - p^(target_k + 1)) / (1 - p)`, clamped to the physical bounds `[1.0, 1.0 + target_k]`.
    """
    max_target = 1.0 + target_k
    if obs_tokens <= 1.0 or target_k <= 0.0:
        return 1.0
    if obs_k <= 0.0:
        return min(max(1.0, obs_tokens), max_target)
    if abs(target_k - obs_k) <= 1e-9:
        return min(max(1.0, obs_tokens), max_target)
    max_obs = 1.0 + obs_k
    if obs_tokens >= max_obs - 1e-12:
        return max_target
    lo, hi = 0.0, 1.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _geometric_expected_tokens_real(mid, obs_k) < obs_tokens:
            lo = mid
        else:
            hi = mid
    proj = _geometric_expected_tokens_real(0.5 * (lo + hi), target_k)
    return min(max(1.0, proj), max_target)


class CascadeRouterState:
    """Cost-calibrated `SessionSuffixTree -> MTP -> L_q=1` per-step route & telemetry controller (`fs-306e` / `fs-e6uu`)."""

    def __init__(
        self,
        *,
        hysteresis_k0: int = 1,
        mtp_breaker: MtpCircuitBreaker | Any | None = None,
        mtp_ema_alpha: float = 0.25,
        min_mtp_rounds: int = 2,
    ) -> None:
        _reject_bool_numeric(hysteresis_k0, "hysteresis_k0")
        _reject_bool_numeric(mtp_ema_alpha, "mtp_ema_alpha")
        _reject_bool_numeric(min_mtp_rounds, "min_mtp_rounds")
        if int(hysteresis_k0) < 1:
            raise ValueError(f"hysteresis_k0 must be >= 1, got {hysteresis_k0}")
        eff_alpha = float(mtp_ema_alpha)
        if not math.isfinite(eff_alpha) or not (0.0 < eff_alpha <= 1.0):
            raise ValueError(f"mtp_ema_alpha must be finite in (0, 1], got {mtp_ema_alpha!r}")
        eff_min_mtp = int(min_mtp_rounds)
        if eff_min_mtp < 1:
            raise ValueError(f"min_mtp_rounds must be >= 1, got {min_mtp_rounds!r}")
        self.hysteresis_k0: int = int(hysteresis_k0)
        self.mtp_breaker: MtpCircuitBreaker | Any | None = mtp_breaker
        self.mtp_ema_alpha: float = eff_alpha
        self.min_mtp_rounds: int = eff_min_mtp
        self.consec_suffix_misses: int = 0
        self.suffix_verify_calls: int = 0
        self.mtp_verify_calls: int = 0
        self.k0_steps: int = 0
        self.hysteresis_suppressed_steps: int = 0
        self.suffix_proposed: int = 0
        self.suffix_accepted: int = 0
        self.mtp_proposed: int = 0
        self.mtp_accepted: int = 0
        self.transitions_suffix_to_mtp: int = 0
        self.transitions_mtp_to_suffix: int = 0
        self.mtp_ema_tokens_per_round: float | None = None
        self.mtp_ema_proposed: float | None = None
        self._mtp_ema_rounds: int = 0
        self._last_spec_route: str | None = None

    def choose_route(
        self,
        suffix_drafts: Sequence[int],
        *,
        has_mtp: bool,
        seed_valid: bool,
        safe_k_mtp: int,
    ) -> str:
        """Select `'suffix'`, `'mtp'`, or `'k0'` using cost-calibrated hysteresis + circuit breaker."""
        if suffix_drafts:
            if self._last_spec_route == "mtp":
                self.transitions_mtp_to_suffix += 1
            self._last_spec_route = "suffix"
            self.consec_suffix_misses = 0
            return "suffix"

        self.consec_suffix_misses += 1
        if not has_mtp or not seed_valid or int(safe_k_mtp) <= 0:
            self.k0_steps += 1
            return "k0"
        if self.mtp_breaker is not None and self.mtp_breaker.tripped:
            self.k0_steps += 1
            return "k0"
        if self.consec_suffix_misses < self.hysteresis_k0:
            self.hysteresis_suppressed_steps += 1
            self.k0_steps += 1
            return "k0"

        if self._last_spec_route == "suffix":
            self.transitions_suffix_to_mtp += 1
        self._last_spec_route = "mtp"
        return "mtp"

    def record_suffix(self, n_proposed: int, n_accepted: int, drafter: SessionSuffixTree | None = None) -> None:
        self.suffix_verify_calls += 1
        self.suffix_proposed += int(n_proposed)
        self.suffix_accepted += int(n_accepted)
        if drafter is not None:
            drafter.record_outcome(int(n_proposed), int(n_accepted))

    def record_mtp(
        self,
        n_proposed: int,
        n_accepted: int,
        *,
        observe_breaker: bool = True,
        k_cfg: int | None = None,
    ) -> None:
        _reject_bool_numeric(n_proposed, "n_proposed")
        _reject_bool_numeric(n_accepted, "n_accepted")
        if k_cfg is not None:
            _reject_bool_numeric(k_cfg, "k_cfg")
        if not isinstance(observe_breaker, (bool, np.bool_)):
            raise ValueError(f"observe_breaker must be a bool; got {observe_breaker!r}")

        prop = int(n_proposed)
        acc = int(n_accepted)
        if prop < 0:
            raise ValueError(f"n_proposed must be >= 0; got {n_proposed!r}")
        if acc < 0 or acc > prop:
            raise ValueError(f"n_accepted ({acc}) must be in [0, n_proposed={prop}]")
        eff_k_cfg: int | None = None
        if k_cfg is not None:
            eff_k_cfg = int(k_cfg)
            if eff_k_cfg < 1:
                raise ValueError(f"k_cfg must be >= 1 or None; got {k_cfg!r}")

        breaker = self.mtp_breaker
        pre_state = getattr(breaker, "state", None) if breaker is not None else None
        pre_open = (
            (pre_state == "open" or bool(getattr(breaker, "tripped", False)))
            if breaker is not None
            else False
        )
        pre_half_open = (
            (pre_state == "half_open" or bool(getattr(breaker, "is_half_open", False)))
            if breaker is not None
            else False
        )

        # Observe breaker BEFORE mutating counters or EMA so any breaker exception is atomic.
        if bool(observe_breaker) and breaker is not None:
            if eff_k_cfg is not None:
                try:
                    breaker.observe(prop, acc, k_cfg=eff_k_cfg)
                except TypeError:
                    breaker.observe(prop, acc)
            else:
                breaker.observe(prop, acc)

        self.mtp_verify_calls += 1
        self.mtp_proposed += prop
        self.mtp_accepted += acc

        if prop <= 0 or pre_open:
            return

        cfg_exp_k = (
            getattr(getattr(breaker, "config", None), "expected_draft_k", None)
            if breaker is not None
            else None
        )
        exp_k: int | None = (
            eff_k_cfg if eff_k_cfg is not None else (int(cfg_exp_k) if cfg_exp_k is not None else None)
        )
        # Skip EMA updates when a half_open probe runs at a reduced draft horizon (`prop < exp_k`).
        if pre_half_open and exp_k is not None and prop < exp_k:
            return
        # Mirror MtpCircuitBreaker's right-censoring guard so boundary-truncated rounds where all
        # drafted tokens accepted do not pull down the steady-state MTP EMA.
        if exp_k is not None and prop < exp_k and acc == prop:
            return

        toks_round = 1.0 + float(acc)
        if (
            self._mtp_ema_rounds == 0
            or self.mtp_ema_tokens_per_round is None
            or self.mtp_ema_proposed is None
        ):
            self.mtp_ema_tokens_per_round = toks_round
            self.mtp_ema_proposed = float(prop)
        else:
            a = self.mtp_ema_alpha
            om = 1.0 - a
            self.mtp_ema_tokens_per_round = om * self.mtp_ema_tokens_per_round + a * toks_round
            self.mtp_ema_proposed = om * self.mtp_ema_proposed + a * float(prop)
        self._mtp_ema_rounds += 1

    def live_mtp_rate(
        self,
        cost_curve: Mapping[int, float] | Sequence[float] | None = None,
        *,
        draft_step_cost: float | None = None,
        draft_oh: float | None = None,
        k_mtp: int | None = None,
        base_rows: int = 1,
        fixed_overhead: float = 0.0,
        min_rounds: int | None = None,
    ) -> float | None:
        """Compute live observed MTP rate `R_mtp = E[tok_mtp | k_mtp] / (C_tgt(base_rows + k_mtp) + overhead)`.

        Pass either per-step `draft_step_cost` (multiplied by `k_mtp`; defaults to
        `MTP_DEFAULT_STEP_COST_OQ4E = 0.15`, reflecting measured ~0.14-0.16x R1 on `oQ4e-mtp`
        argmax; add `MTP_CONSTRAINED_TOPK16_STEP_DELTA = +0.03` for topk16 constrained JSON, and
        parameterize lower post-`fs-76wu`/`fs-fyim` or higher on lower-bpw `oMX`/`xort3`) OR
        pre-multiplied total per-round `draft_oh` (mutually exclusive).

        When target `k_mtp` differs from observed `mtp_ema_proposed` (including mixed-horizon
        fractional EMAs), projects expected tokens to horizon `k_mtp` via exact geometric
        inversion and clamps to `[1.0, 1.0 + k_mtp]` so rates remain physically bounded.

        Returns `None` when MTP is tripped/half-open, has fewer than `min_rounds` observations,
        or has invalid/missing cost inputs so zero-cost `SessionSuffixTree` never yields to
        uncalibrated or tripped MTP.
        """
        if draft_step_cost is not None and draft_oh is not None:
            raise ValueError("Pass at most one of draft_step_cost (per-step) or draft_oh (per-round)")
        if draft_step_cost is not None:
            _reject_bool_numeric(draft_step_cost, "draft_step_cost")
        if draft_oh is not None:
            _reject_bool_numeric(draft_oh, "draft_oh")
        if k_mtp is not None:
            _reject_bool_numeric(k_mtp, "k_mtp")
        _reject_bool_numeric(base_rows, "base_rows")
        _reject_bool_numeric(fixed_overhead, "fixed_overhead")
        if min_rounds is not None:
            _reject_bool_numeric(min_rounds, "min_rounds")

        try:
            eff_base_rows = int(base_rows)
            fix_oh = float(fixed_overhead)
            eff_min_rounds = self.min_mtp_rounds if min_rounds is None else int(min_rounds)
            eff_k_arg = None if k_mtp is None else int(k_mtp)
            eff_step_cost = (
                MTP_DEFAULT_STEP_COST_OQ4E if draft_step_cost is None else float(draft_step_cost)
            )
            eff_draft_oh = None if draft_oh is None else float(draft_oh)
        except (TypeError, ValueError, OverflowError):
            return None

        if eff_base_rows < 1 or eff_min_rounds < 1:
            return None
        if not math.isfinite(fix_oh) or fix_oh < 0.0:
            return None
        if eff_draft_oh is not None:
            if not math.isfinite(eff_draft_oh) or eff_draft_oh < 0.0:
                return None
        elif not math.isfinite(eff_step_cost) or eff_step_cost < 0.0:
            return None

        if self.mtp_breaker is not None and (
            bool(getattr(self.mtp_breaker, "tripped", False))
            or bool(getattr(self.mtp_breaker, "is_half_open", False))
        ):
            return None
        if (
            self._mtp_ema_rounds < eff_min_rounds
            or self.mtp_ema_tokens_per_round is None
            or self.mtp_ema_proposed is None
        ):
            return None

        eff_k = max(1, int(round(self.mtp_ema_proposed))) if eff_k_arg is None else eff_k_arg
        if eff_k <= 0:
            return None
        try:
            eff_k_f = float(eff_k)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(eff_k_f) or eff_k_f <= 0.0:
            return None

        curve: Any = MOE_C_TGT if cost_curve is None else cost_curve
        is_mapping = isinstance(curve, Mapping)
        if is_mapping:
            curve_len = 0
        elif isinstance(curve, (str, bytes, bytearray)):
            return None
        elif isinstance(curve, np.ndarray):
            if curve.ndim != 1:
                return None
            curve_len = int(curve.shape[0])
        elif isinstance(curve, Sequence):
            curve_len = len(curve)
        else:
            return None

        c_idx = (eff_base_rows - 1) + eff_k
        present, c_tgt = _extract_cost_curve_entry(
            curve, c_idx, is_mapping=is_mapping, curve_len=curve_len
        )
        if not present or c_tgt is None:
            return None

        total_draft_oh = eff_draft_oh if eff_draft_oh is not None else eff_k_f * eff_step_cost
        denom = c_tgt + total_draft_oh + fix_oh
        if not math.isfinite(denom) or denom <= 0.0:
            return None
        eff_toks = _project_mtp_tokens_to_horizon(
            self.mtp_ema_tokens_per_round, self.mtp_ema_proposed, eff_k_f
        )
        rate = eff_toks / denom
        return rate if (math.isfinite(rate) and rate > 0.0) else None


def build_prompt_ngrams(
    token_ids: Sequence[int],
    *,
    max_per_key: int = 4,
) -> tuple[dict[tuple[int, int, int], list[int]], dict[tuple[int, int], list[int]]]:
    """Index original-ID trigram and bigram continuations for prompt lookup during constrained MTP DFS."""
    t3: dict[tuple[int, int, int], list[int]] = {}
    t2: dict[tuple[int, int], list[int]] = {}
    ids = [int(t) for t in token_ids]
    n = len(ids)
    # Iterate newest-first so recent prompt phrasing takes priority.
    for i in range(n - 1, 1, -1):
        nxt = ids[i]
        k2 = (ids[i - 2], ids[i - 1])
        bucket2 = t2.setdefault(k2, [])
        if nxt not in bucket2 and len(bucket2) < max_per_key:
            bucket2.append(nxt)
        if i >= 3:
            k3 = (ids[i - 3], ids[i - 2], ids[i - 1])
            bucket3 = t3.setdefault(k3, [])
            if nxt not in bucket3 and len(bucket3) < max_per_key:
                bucket3.append(nxt)
    return t3, t2


class ConstrainedMtpWalker:
    """Hardened single-matcher DFS walker (`take_ff_prefix` + prompt n-grams + MTP spine + recursive guard preservation)."""

    def __init__(
        self,
        matcher: Any,
        vocab_size: int,
        stop_token_ids: AbstractSet[int],
        t3: dict[tuple[int, int, int], list[int]],
        t2: dict[tuple[int, int], list[int]],
        *,
        ff_splice: bool = True,
    ) -> None:
        self.matcher = matcher
        self.vocab_size = int(vocab_size)
        self.stop_token_ids = frozenset(int(t) for t in stop_token_ids)
        self.t3 = t3
        self.t2 = t2
        self.ff_splice = bool(ff_splice)

    def _reach(self, rows_rem: int) -> tuple[int, ...]:
        if rows_rem <= 0 or not self.ff_splice:
            return ()
        raw = take_ff_prefix(self.matcher, self.stop_token_ids)
        out: list[int] = []
        for tid in raw:
            if not (0 <= tid < self.vocab_size):
                break
            out.append(tid)
            if len(out) >= rows_rem:
                break
        return tuple(out)

    def _prompt_lookup_candidates(self, ctx: Sequence[int]) -> list[int]:
        if len(ctx) >= 3:
            hit = self.t3.get((int(ctx[-3]), int(ctx[-2]), int(ctx[-1])))
            if hit:
                return [int(t) for t in hit]
        if len(ctx) >= 2:
            hit2 = self.t2.get((int(ctx[-2]), int(ctx[-1])))
            if hit2:
                return [int(t) for t in hit2]
        return []

    def _walk(
        self,
        cand_step: int,
        slots_rem: int,
        cands_by_step: Sequence[Sequence[int]],
        ctx: list[int],
        shifted: bool,
        *,
        max_branch: int = 4,
    ) -> tuple[list[int], bool]:
        if slots_rem <= 0:
            return [], False

        ff = self._reach(slots_rem)
        if ff:
            n_ff = int(self.matcher.try_consume_tokens(list(ff)))
            if n_ff > 0:
                taken = [int(t) for t in ff[:n_ff]]
                ctx.extend(taken)
                try:
                    accepting = grammar_is_clean_stop(self.matcher)
                    if accepting or n_ff >= slots_rem:
                        return taken, accepting
                    tail, tail_acc = self._walk(
                        cand_step,
                        slots_rem - n_ff,
                        cands_by_step,
                        ctx,
                        True,
                        max_branch=max_branch,
                    )
                    return taken + tail, tail_acc
                finally:
                    del ctx[-n_ff:]
                    rollback_matcher_exact(self.matcher, n_ff)

        pl = self._prompt_lookup_candidates(ctx)
        step_i = min(cand_step, len(cands_by_step) - 1) if cands_by_step else 0
        dr = [int(t) for t in cands_by_step[step_i]] if cands_by_step else []

        ordered: list[tuple[int, bool, int]] = []
        seen: set[int] = set()
        if not shifted and dr:
            t0 = dr[0]
            if 0 <= t0 < self.vocab_size and t0 not in self.stop_token_ids:
                seen.add(t0)
                ordered.append((t0, False, cand_step + 1))
        for pt in pl:
            if (
                pt not in seen
                and 0 <= pt < self.vocab_size
                and pt not in self.stop_token_ids
            ):
                seen.add(pt)
                ordered.append((pt, True, cand_step))
        for dt in dr:
            if (
                dt not in seen
                and 0 <= dt < self.vocab_size
                and dt not in self.stop_token_ids
            ):
                seen.add(dt)
                ordered.append(
                    (dt, shifted or not dr or dt != dr[0], cand_step + 1)
                )

        best_path: list[int] = []
        best_acc = False
        tried = 0
        branch_limit = (
            max_branch if cand_step == 0 and not shifted else min(2, max_branch)
        )
        for tok, child_shifted, next_cand_step in ordered:
            n_tok = int(self.matcher.try_consume_tokens([tok]))
            if n_tok <= 0:
                continue
            tried += 1
            ctx.append(tok)
            try:
                accepting = grammar_is_clean_stop(self.matcher)
                if accepting or slots_rem == 1:
                    cand_path, cand_acc = [tok], accepting
                else:
                    tail, cand_acc = self._walk(
                        next_cand_step,
                        slots_rem - 1,
                        cands_by_step,
                        ctx,
                        child_shifted,
                        max_branch=branch_limit,
                    )
                    cand_path = [tok] + tail
            finally:
                ctx.pop()
                rollback_matcher_exact(self.matcher, n_tok)

            if (len(cand_path) > len(best_path)) or (
                cand_acc and not best_acc and len(cand_path) == len(best_path)
            ):
                best_path = cand_path
                best_acc = cand_acc
            if (
                len(best_path) >= slots_rem
                or tried >= branch_limit
                or (not child_shifted and best_path)
            ):
                break
        return best_path, best_acc

    def build_draft(
        self,
        cands_by_step: Sequence[Sequence[int]],
        ctx: Sequence[int],
        max_draft: int,
    ) -> list[int]:
        eff_max = min(int(max_draft), _effective_rollback_cap(self.matcher, int(max_draft)))
        if eff_max <= 0 or grammar_is_clean_stop(self.matcher):
            return []
        with preserve_whitespace_guards(self.matcher):
            path, _ = self._walk(
                0, eff_max, cands_by_step, [int(t) for t in ctx], False
            )
            return path[:eff_max]


def resolve_mtp_ff_splice(
    ff_splice: bool | None,
    *,
    temperature: float = 0.0,
    telemetry: Any | None = None,
    default_greedy: bool = True,
    strict_greedy: bool = True,
) -> bool:
    """Resolve GaaD FF-splicing policy for constrained MTP (`arXiv:2605.07698v1`, Row 192/64).

    When `strict_greedy=True` (default), unconditionally disabled when `temperature > 0`
    (Row 192/64 exactness invariant). At greedy `temperature <= 0`, defaults off when per-token
    telemetry auditing is active, and may be overridden explicitly via `ff_splice=True/False`.
    """
    if strict_greedy and float(temperature) > 0.0:
        return False
    if ff_splice is not None:
        return bool(ff_splice)
    return bool(default_greedy) and float(temperature) <= 0.0 and telemetry is None


def verify_constrained_mtp_round(
    matcher: Any,
    pending_tokens: Sequence[int],
    draft_path: Sequence[int],
    choose_row_fn: Callable[[int, list[int]], int],
    *,
    output_prefix: Sequence[int],
    remaining: int,
    stop_ids: AbstractSet[int],
    stop_reason_fn: Callable[[int], str],
    is_repeat_abort_fn: Callable[[list[int]], bool] | None = None,
    can_bypass_ff_fn: Callable[[int], bool] | None = None,
    ff_splice: bool = True,
    default_reason: str = "length",
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Verify `pending_tokens + draft_path` in-place on `matcher` with zero `deep_copy()` calls.

    When `ff_splice=True` (strictly greedy `T <= 0`):
      - Deterministic single-choice `take_ff_prefix(matcher, stop_ids)` slots bypass
        `choose_row_fn` (zero redundant grammar mask applications / `lm_head` projections).
      - Post-mismatch and post-bonus deterministic FF runs fold directly into `next_pending`
        so multi-token anchor runs sustain speculation across JSON key boundaries.
      - Any exception unwinds `matcher.rollback(matcher_consumed)` atomically before re-raising.
    """
    m_pend = len(pending_tokens)
    if m_pend < 1:
        raise ValueError("verify_constrained_mtp_round requires len(pending_tokens) >= 1")
    draft_toks = [int(t) for t in draft_path]
    k_len = len(draft_toks)
    rem_cap = max(0, int(remaining))

    if matcher.is_stopped():
        return {
            "staged_output": [],
            "accepted_drafts": 0,
            "keep_c": m_pend,
            "next_pending": [],
            "next_seed_row": m_pend - 1,
            "done": True,
            "reason": resolve_grammar_termination(
                matcher,
                emitted_len=0,
                max_tokens=rem_cap,
                hit_eos=False,
            ),
            "matcher_consumed": 0,
            "ff_bypassed": 0,
            "ff_spliced": 0,
            "choose_evals": 0,
        }
    if rem_cap <= 0:
        return {
            "staged_output": [],
            "accepted_drafts": 0,
            "keep_c": m_pend,
            "next_pending": [],
            "next_seed_row": m_pend - 1,
            "done": True,
            "reason": "stop" if grammar_is_clean_stop(matcher) else "length",
            "matcher_consumed": 0,
            "ff_bypassed": 0,
            "ff_spliced": 0,
            "choose_evals": 0,
        }

    staged_output: list[int] = []
    out_buf = [int(t) for t in output_prefix]
    accepted_drafts = 0
    matcher_consumed = 0
    ff_bypassed = 0
    ff_spliced = 0
    choose_evals = 0
    done = False
    staged_reason = default_reason
    next_pending: list[int] = []
    eff_vlim = _guarded_vocab_limit(matcher)
    if vocab_size is not None and not isinstance(vocab_size, bool) and int(vocab_size) > 0:
        eff_vlim = int(vocab_size) if eff_vlim is None else min(eff_vlim, int(vocab_size))

    def _can_bypass(tid: int) -> bool:
        if tid in stop_ids or tid < 0:
            return False
        if eff_vlim is not None and tid >= eff_vlim:
            return False
        if can_bypass_ff_fn is not None and not bool(can_bypass_ff_fn(tid)):
            return False
        return bool(matcher.validate_tokens([tid]))

    def _splice_ff_tail(target_pending: list[int]) -> None:
        nonlocal matcher_consumed, ff_spliced, done, staged_reason
        if done or matcher.is_stopped() or (rem_cap - len(staged_output)) <= 0:
            return
        for raw_ft in take_ff_prefix(matcher, stop_ids):
            ftok = int(raw_ft)
            if not _can_bypass(ftok):
                break
            if not consume_tokens_non_poisoning(
                matcher, [ftok], allow_guard_fail_open=True, vocab_size=eff_vlim
            ):
                raise RuntimeError(f"Deterministic FF consume_token failed on {ftok}")
            matcher_consumed += 1
            staged_output.append(ftok)
            out_buf.append(ftok)
            target_pending.append(ftok)
            ff_spliced += 1
            if is_repeat_abort_fn is not None and is_repeat_abort_fn(out_buf):
                staged_reason = "loop"
                done = True
                target_pending.clear()
                break
            if matcher.is_stopped():
                staged_reason = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(staged_output),
                    max_tokens=rem_cap,
                    hit_eos=False,
                )
                done = True
                target_pending.clear()
                break
            if rem_cap - len(staged_output) <= 0:
                staged_reason = "stop" if grammar_is_clean_stop(matcher) else "length"
                done = True
                target_pending.clear()
                break

    try:
        j = 0
        while j <= k_len:
            if matcher.is_stopped():
                staged_reason = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(staged_output),
                    max_tokens=rem_cap,
                    hit_eos=False,
                )
                done = True
                break

            if ff_splice:
                ff_cur = take_ff_prefix(matcher, stop_ids)
                if ff_cur:
                    if j < k_len:
                        ftok = int(ff_cur[0])
                        if _can_bypass(ftok):
                            if not consume_tokens_non_poisoning(
                                matcher, [ftok], allow_guard_fail_open=True, vocab_size=eff_vlim
                            ):
                                raise RuntimeError(
                                    f"Deterministic FF consume_token failed on {ftok}"
                                )
                            matcher_consumed += 1
                            staged_output.append(ftok)
                            out_buf.append(ftok)
                            ff_bypassed += 1
                            if is_repeat_abort_fn is not None and is_repeat_abort_fn(out_buf):
                                staged_reason = "loop"
                                done = True
                                break
                            if matcher.is_stopped():
                                staged_reason = resolve_grammar_termination(
                                    matcher,
                                    emitted_len=len(staged_output),
                                    max_tokens=rem_cap,
                                    hit_eos=False,
                                )
                                done = True
                                break
                            if rem_cap - len(staged_output) <= 0:
                                staged_reason = (
                                    "stop" if grammar_is_clean_stop(matcher) else "length"
                                )
                                done = True
                                break
                            if ftok == draft_toks[j]:
                                accepted_drafts += 1
                                j += 1
                                continue
                            next_pending = [ftok]
                            _splice_ff_tail(next_pending)
                            break
                    else:
                        _splice_ff_tail(next_pending)
                        if done or next_pending:
                            break

            verify_row = (m_pend - 1) + j
            choose_evals += 1
            picked = int(choose_row_fn(verify_row, out_buf))
            if picked < 0:
                staged_reason = "invalid_logits"
                done = True
                break
            if eff_vlim is not None and picked >= eff_vlim:
                staged_reason = "no_valid_token"
                done = True
                break
            if not matcher.validate_tokens([picked]):
                staged_reason = "no_valid_token"
                done = True
                break
            if picked in stop_ids:
                raw_stop = stop_reason_fn(picked)
                staged_reason = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(staged_output),
                        max_tokens=rem_cap,
                        hit_eos=True,
                    )
                    if raw_stop == "stop"
                    else raw_stop
                )
                done = True
                break
            if not consume_tokens_non_poisoning(
                matcher, [picked], allow_guard_fail_open=True, vocab_size=eff_vlim
            ):
                raise RuntimeError(f"choose_row_fn returned unconsumable token {picked}")
            matcher_consumed += 1
            staged_output.append(picked)
            out_buf.append(picked)
            if is_repeat_abort_fn is not None and is_repeat_abort_fn(out_buf):
                staged_reason = "loop"
                done = True
                break
            if matcher.is_stopped():
                staged_reason = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(staged_output),
                    max_tokens=rem_cap,
                    hit_eos=False,
                )
                done = True
                break
            if rem_cap - len(staged_output) <= 0:
                staged_reason = "stop" if grammar_is_clean_stop(matcher) else "length"
                done = True
                break
            if j < k_len and picked == draft_toks[j]:
                accepted_drafts += 1
                j += 1
                continue
            next_pending = [picked]
            if ff_splice:
                _splice_ff_tail(next_pending)
            break
    except BaseException:
        if matcher_consumed > 0:
            rollback_matcher_exact(matcher, matcher_consumed)
        raise

    keep_c = m_pend + accepted_drafts
    return {
        "staged_output": staged_output,
        "accepted_drafts": accepted_drafts,
        "keep_c": keep_c,
        "next_pending": next_pending,
        "next_seed_row": keep_c - 1,
        "done": done,
        "reason": staged_reason,
        "matcher_consumed": matcher_consumed,
        "ff_bypassed": ff_bypassed,
        "ff_spliced": ff_spliced,
        "choose_evals": choose_evals,
    }


def compute_safe_spec_swa_ring_cap(
    window_size: int,
    max_draft_k: int = 7,
    *,
    max_l_q: int | None = None,
) -> int:
    """Return power-of-2 `swa_ring_cap` preventing pre-SDPA SWA ring clobber during multi-token steps.

    - With `max_l_q` (total query tokens in one verify/jump call): guarantees
      `swa_ring_cap >= window_size + max_l_q` when `max_l_q > 1` (and `>= window_size` for `L_q <= 1`),
      rounded up to a power of 2 (`1024` for `W=512`, `2048` for `W=1024`).
    - With positional/keyword `max_draft_k` (backward-compatible draft count): guarantees
      `swa_ring_cap >= window_size + max(0, max_draft_k)`.
    """
    win = max(1, int(window_size))
    if max_l_q is not None:
        lq = max(1, int(max_l_q))
        req = win if lq <= 1 else (win + lq)
    else:
        req = max(1, win + max(0, int(max_draft_k)))
    return 1 << (req - 1).bit_length()


__all__ = [
    "CascadeRouterState",
    "ConstrainedMtpWalker",
    "DraftTree",
    "LazyMtpCatchupTracker",
    "MOE_CPU_SUFFIX_COST",
    "MOE_C_TGT",
    "MOE_SUFFIX_MAX_DRAFT_K",
    "MOE_SUFFIX_MIN_MATCH_LEN",
    "MTP_CONSTRAINED_TOPK16_STEP_DELTA",
    "MTP_DEFAULT_STEP_COST_OQ4E",
    "OnlineSurvivalTable",
    "PendingMtpPair",
    "SessionSuffixTree",
    "build_causal_mask",
    "build_prompt_ngrams",
    "compute_safe_spec_swa_ring_cap",
    "prune_tree_with_grammar",
    "resolve_mtp_ff_splice",
    "select_dinkelbach_draft_len",
    "select_dinkelbach_survival_len",
    "verify_constrained_mtp_round",
    "verify_tree_greedy",
]
