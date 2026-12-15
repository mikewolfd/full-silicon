"""Pure-stdlib exact token log-probability and greedy margin confidence statistics.

Zero heavy imports (`mlx`, `numpy`, `scipy`, etc. are strictly forbidden here) so
`import fast_shared.confidence` stays `< 10 ms` and works in any lightweight CPU
or daemon context. Provides exact Shewchuk `math.fsum` + subtraction-free Van Herk
sliding-window minimum means immune to IEEE-754 catastrophic cancellation, overflow,
and `NaN`/`Inf` poisoning.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
import itertools
import math
from typing import Any, Sequence

DEFAULT_CONFIDENCE_WINDOW: int = 16
DEFAULT_LOW_LOGPROB_THRESHOLD: float = -0.7
DEFAULT_LOW_MARGIN_THRESHOLD: float = 1.0

_POS_INF: float = float("inf")
_NEG_INF: float = float("-inf")
_FAST_WINDOW_MAX_ABS: float = 1e4
_FAST_WINDOW_MAX_W: int = 1024


@dataclass(frozen=True)
class LogprobConfidence:
    """Aggregated per-sequence token log-probability and greedy logit-margin statistics."""

    n_tokens: int
    mean_logprob: float
    mean_prob: float
    min_window_logprob: float
    p05_logprob: float
    low_conf_frac: float
    window_size: int = DEFAULT_CONFIDENCE_WINDOW
    low_logprob_threshold: float = DEFAULT_LOW_LOGPROB_THRESHOLD
    mean_margin: float | None = None
    min_window_margin: float | None = None
    low_margin_frac: float | None = None
    low_margin_threshold: float = DEFAULT_LOW_MARGIN_THRESHOLD
    mean_entropy: float | None = None
    p05_margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        # Emit lossless IEEE-754 float64 scores so exact strict-`<` conformal cutoffs
        # (`conformal_escalation.py`) never flip ESCALATE -> ACCEPT on boundary ties.
        out: dict[str, Any] = {
            "n_tokens": int(self.n_tokens),
            "mean_logprob": float(self.mean_logprob),
            "mean_prob": float(self.mean_prob),
            "min_window_logprob": float(self.min_window_logprob),
            "p05_logprob": float(self.p05_logprob),
            "low_conf_frac": float(self.low_conf_frac),
            "window_size": int(self.window_size),
            "low_logprob_threshold": float(self.low_logprob_threshold),
        }
        if self.mean_margin is not None:
            out["mean_margin"] = float(self.mean_margin)
        if self.min_window_margin is not None:
            out["min_window_margin"] = float(self.min_window_margin)
        if self.p05_margin is not None:
            out["p05_margin"] = float(self.p05_margin)
        if self.low_margin_frac is not None:
            out["low_margin_frac"] = float(self.low_margin_frac)
            out["low_margin_threshold"] = float(self.low_margin_threshold)
        if self.mean_entropy is not None:
            out["mean_entropy"] = float(self.mean_entropy)
        return out


def _exact_min_sliding_window_mean(values: list[float], w: int) -> float:
    """Exact subtraction-free, overflow-free, NaN/Inf-exact sliding-window minimum mean.

    Uses pure Python stdlib (`itertools`, `math`):
    - Order-invariant `NaN` propagation (`any(isnan) -> nan`).
    - Exact `+-Inf` window semantics via O(n) integer counters (never evaluates `inf - inf`
      when `+inf` exits a window; returns `nan` iff a single window contains both `+inf`
      and `-inf`, `-inf` if any window contains `-inf` with no `nan` windows, `+inf` if
      every window contains `+inf`).
    - Uses exact Shewchuk `math.fsum` (with half-scaled `0.5 / w` `OverflowError` fallback
      so even `[sys.float_info.max] * w` never overflows) when `w <= 64` or
      `(n - w + 1) * w <= 2_000_000`.
    - For large `w > 64` windows exceeding `2_000_000` operations, uses O(n) subtraction-free
      and overflow-free Van Herk block prefix/suffix sums on half-scaled values.
    """
    n = len(values)
    if n == 0:
        return 0.0
    if any(math.isnan(x) for x in values):
        return float("nan")
    if w == 1:
        return min(values)

    pos_inf_cnt = 0
    neg_inf_cnt = 0
    for x in values[:w]:
        if x == _POS_INF:
            pos_inf_cnt += 1
        elif x == _NEG_INF:
            neg_inf_cnt += 1
    if pos_inf_cnt > 0 and neg_inf_cnt > 0:
        return float("nan")
    saw_neg = neg_inf_cnt > 0
    has_finite_win = pos_inf_cnt == 0 and neg_inf_cnt == 0

    for i in range(w, n):
        in_v = values[i]
        out_v = values[i - w]
        if in_v == _POS_INF:
            pos_inf_cnt += 1
        elif in_v == _NEG_INF:
            neg_inf_cnt += 1
        if out_v == _POS_INF:
            pos_inf_cnt -= 1
        elif out_v == _NEG_INF:
            neg_inf_cnt -= 1
        if pos_inf_cnt > 0 and neg_inf_cnt > 0:
            return float("nan")
        if neg_inf_cnt > 0:
            saw_neg = True
        elif pos_inf_cnt == 0:
            has_finite_win = True

    if saw_neg:
        return _NEG_INF
    if not has_finite_win:
        return _POS_INF

    wf = float(w)
    half_inv_w = 0.5 / wf
    if w <= 64 or (n - w + 1) * w <= 2_000_000:
        pos_inf_cnt = sum(1 for x in values[:w] if x == _POS_INF)
        min_mean = _POS_INF
        for s in range(n - w + 1):
            if pos_inf_cnt == 0:
                win = values[s : s + w]
                try:
                    w_mean = math.fsum(win) / wf
                except OverflowError:
                    w_mean = math.fsum(x * half_inv_w for x in win) * 2.0
                if w_mean < min_mean:
                    min_mean = w_mean
            if s + w < n:
                if values[s + w] == _POS_INF:
                    pos_inf_cnt += 1
                if values[s] == _POS_INF:
                    pos_inf_cnt -= 1
        return min_mean

    scaled = [x * half_inv_w if x != _POS_INF else _POS_INF for x in values]
    acc = itertools.accumulate
    prev_blk = scaled[:w]
    min_half = _POS_INF if _POS_INF in prev_blk else math.fsum(prev_blk)
    for b in range(w, n, w):
        cur_blk = scaled[b : b + w]
        suffs = list(acc(prev_blk[:0:-1]))[::-1]
        prefs = list(acc(cur_blk))
        m = len(prefs)
        if m == w:
            ws = prefs[w - 1]
            if ws < min_half:
                min_half = ws
            m = w - 1
        for k in range(m):
            ws = suffs[k] + prefs[k]
            if ws < min_half:
                min_half = ws
        prev_blk = cur_blk
    return min_half * 2.0


def _min_sliding_window_mean_floats(
    values: list[float],
    window: int,
    *,
    sum_val: float | None = None,
) -> float:
    """Compute minimum sliding-window mean over `list[float]` with exact overflow/Inf/NaN guards.

    Fast path runs only for finite `sum_val`, `values` within `[-1e4, 1e4]`, and `w <= 1024`,
    using subtraction-free O(n) Van Herk block prefix/suffix sums paired with a Higham
    rounding error bound (`4 * w^2 * max_abs * u`) that verifies every candidate window
    capable of beating the incumbent via exact Shewchuk `math.fsum`. Non-finite or extreme
    inputs delegate to `_exact_min_sliding_window_mean` (exact Shewchuk `fsum` for
    `w <= 64` or `(n - w + 1) * w <= 2_000_000`, and subtraction-free, overflow-free O(n)
    Van Herk block prefix/suffix sums for larger `w > 64` windows).
    """
    n = len(values)
    if n == 0:
        return 0.0
    w = min(max(1, int(window)), n)
    if sum_val is None:
        sum_val = sum(values)
    if not math.isfinite(sum_val):
        return _exact_min_sliding_window_mean(values, w)
    if w == 1:
        return min(values)
    if w == n:
        try:
            return math.fsum(values) / float(w)
        except OverflowError:
            return _exact_min_sliding_window_mean(values, w)
    lo = min(values)
    hi = max(values)
    if lo < -_FAST_WINDOW_MAX_ABS or hi > _FAST_WINDOW_MAX_ABS or w > _FAST_WINDOW_MAX_W:
        return _exact_min_sliding_window_mean(values, w)
    if lo == hi:
        return lo

    max_abs = max(abs(lo), abs(hi))
    # Higham summation error bound: |fl(sum) - exact(sum)| <= (w - 1) * u * w * max_abs;
    # a 4x margin covers float64 rounding of `best_exact + err_bound` as well.
    err_bound = (4.0 * float(w) * float(w) * max_abs) * 1.1102230246251565e-16
    acc = itertools.accumulate
    prev_blk = values[:w]
    best_exact = math.fsum(prev_blk)
    cutoff = best_exact + err_bound
    exact_ops = w
    max_exact_ops = 2_000_000
    for b in range(w, n, w):
        cur_blk = values[b : b + w]
        suffs = list(acc(prev_blk[:0:-1]))[::-1]
        prefs = list(acc(cur_blk))
        m = len(prefs)
        if m == w:
            ws = prefs[w - 1]
            if ws <= cutoff and (exact_ops < max_exact_ops or ws < best_exact):
                ex = math.fsum(cur_blk)
                exact_ops += w
                if ex < best_exact:
                    best_exact = ex
                    cutoff = best_exact + err_bound
            m = w - 1
        base = b - w + 1
        for k in range(m):
            ws = suffs[k] + prefs[k]
            if ws <= cutoff and (exact_ops < max_exact_ops or ws < best_exact):
                s = base + k
                ex = math.fsum(values[s : s + w])
                exact_ops += w
                if ex < best_exact:
                    best_exact = ex
                    cutoff = best_exact + err_bound
        prev_blk = cur_blk
    return best_exact / float(w)


def _min_sliding_window_mean(values: Sequence[float], window: int) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    return _min_sliding_window_mean_floats([float(v) for v in values], window)


def _p05_and_low_frac(
    vals: list[float],
    sum_val: float,
    p05_idx: int,
    thresh: float,
) -> tuple[float, float]:
    """Compute exact `(sorted(vals)[p05_idx], count(x < thresh) / n)` in pure stdlib (`bisect`, `math`).

    Uses deterministic strided-sample pivot filtering for `n > 128` to avoid full O(n log n)
    Timsort while preserving bit-exact agreement with `sorted(vals)[p05_idx]` and order-invariant
    `NaN` propagation (detected in O(1) via `math.isnan(sum_val)`).
    """
    n = len(vals)
    if math.isnan(sum_val) and any(math.isnan(x) for x in vals):
        return float("nan"), len([x for x in vals if x < thresh]) / float(n)

    if n <= 128:
        s = sorted(vals)
        return s[p05_idx], bisect.bisect_left(s, thresh) / float(n)

    step = max(1, n >> 7)
    sample = vals[::step]
    sample.sort()
    s_len = len(sample)
    piv_i = min(s_len - 1, max(1, int(0.08 * s_len) + 2))
    pivot = sample[piv_i]

    low = [x for x in vals if x < pivot]
    n_low = len(low)
    if n_low > p05_idx:
        low.sort()
        p05_val = low[p05_idx]
        if pivot >= thresh:
            low_frac = bisect.bisect_left(low, thresh) / float(n)
        else:
            low_frac = len([x for x in vals if x < thresh]) / float(n)
        return p05_val, low_frac

    n_eq = vals.count(pivot)
    if n_low + n_eq > p05_idx:
        if n_low == 0 and n_eq == n:
            low_cnt = n if pivot < thresh else 0
        elif pivot > thresh:
            low_cnt = len([x for x in low if x < thresh]) if n_low else 0
        elif pivot == thresh:
            low_cnt = n_low
        else:
            low_cnt = len([x for x in vals if x < thresh])
        return pivot, low_cnt / float(n)

    s = sorted(vals)
    return s[p05_idx], bisect.bisect_left(s, thresh) / float(n)


def summarize_logprob_confidence(
    logprobs: Sequence[float],
    *,
    probs: Sequence[float] | None = None,
    margins: Sequence[float] | None = None,
    entropies: Sequence[float] | None = None,
    window_size: int = DEFAULT_CONFIDENCE_WINDOW,
    low_logprob_threshold: float = DEFAULT_LOW_LOGPROB_THRESHOLD,
    low_margin_threshold: float = DEFAULT_LOW_MARGIN_THRESHOLD,
) -> LogprobConfidence:
    """Compute per-sequence token confidence summary in pure Python stdlib."""
    n = len(logprobs)
    w_eff = min(max(1, int(window_size)), max(1, n))
    if n == 0:
        return LogprobConfidence(
            n_tokens=0,
            mean_logprob=0.0,
            mean_prob=1.0,
            min_window_logprob=0.0,
            p05_logprob=0.0,
            low_conf_frac=0.0,
            window_size=int(window_size),
            low_logprob_threshold=float(low_logprob_threshold),
            mean_margin=0.0 if margins is not None else None,
            min_window_margin=0.0 if margins is not None else None,
            low_margin_frac=0.0 if margins is not None else None,
            low_margin_threshold=float(low_margin_threshold),
            mean_entropy=0.0 if entropies is not None else None,
            p05_margin=0.0 if margins is not None else None,
        )

    lps = [float(x) for x in logprobs]
    sum_lp = sum(lps)
    mean_lp = sum_lp / float(n)
    if probs is not None and len(probs) == n:
        mean_p = sum(float(p) for p in probs) / float(n)
    else:
        mean_p = sum(math.exp(max(-60.0, min(0.0, lp))) for lp in lps) / float(n)

    min_win_lp = _min_sliding_window_mean_floats(lps, w_eff, sum_val=sum_lp)
    p05_idx = min(n - 1, max(0, int(0.05 * (n - 1))))
    low_lp_thresh = float(low_logprob_threshold)
    p05_lp, low_conf_frac = _p05_and_low_frac(lps, sum_lp, p05_idx, low_lp_thresh)

    mean_m: float | None = None
    min_win_m: float | None = None
    p05_m: float | None = None
    low_m_frac: float | None = None
    low_m_thresh = float(low_margin_threshold)
    if margins is not None and len(margins) == n:
        m_vals = [float(m) for m in margins]
        sum_m = sum(m_vals)
        mean_m = sum_m / float(n)
        min_win_m = _min_sliding_window_mean_floats(m_vals, w_eff, sum_val=sum_m)
        p05_m, low_m_frac = _p05_and_low_frac(m_vals, sum_m, p05_idx, low_m_thresh)

    mean_ent: float | None = None
    if entropies is not None and len(entropies) == n:
        mean_ent = sum(float(e) for e in entropies) / float(n)

    return LogprobConfidence(
        n_tokens=n,
        mean_logprob=mean_lp,
        mean_prob=mean_p,
        min_window_logprob=min_win_lp,
        p05_logprob=p05_lp,
        low_conf_frac=low_conf_frac,
        window_size=int(window_size),
        low_logprob_threshold=low_lp_thresh,
        mean_margin=mean_m,
        min_window_margin=min_win_m,
        low_margin_frac=low_m_frac,
        low_margin_threshold=low_m_thresh,
        mean_entropy=mean_ent,
        p05_margin=p05_m,
    )


__all__ = [
    "DEFAULT_CONFIDENCE_WINDOW",
    "DEFAULT_LOW_LOGPROB_THRESHOLD",
    "DEFAULT_LOW_MARGIN_THRESHOLD",
    "LogprobConfidence",
    "_exact_min_sliding_window_mean",
    "_min_sliding_window_mean",
    "_min_sliding_window_mean_floats",
    "_p05_and_low_frac",
    "summarize_logprob_confidence",
]
