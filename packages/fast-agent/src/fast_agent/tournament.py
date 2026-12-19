"""Divergent multi-proposal tournaments, anonymized snapshots, sealed holdout vault, and certified REUSE budgets.

Compiles `variants` declarations down to standard `fast-agent` DAG nodes, seals holdout
fixtures with unique per-fixture nonces + HMAC tamper checks + permanent exposure tracking,
derives mathematically certified combinatorial adaptive REUSE budgets (1-bit Protocol A
`halt_on_k`, Protocol B `continue_after_k`, multi-bit `Q_b(T)` channel leakage alarms,
Hoeffding / Bernstein / exact Bennett / opt-in one-sided binary paired trinomial rates),
enforces per-partition and global query + promotion hard-halts atomically under vault flock,
anonymizes candidate artifacts into pass-neutral `snap-<sha256>/` directories (redacting
variant IDs and rejecting symlinks), and promotes the winning variant into the canonical
node directory so downstream `hard_deps` consume it transparently.

IMPORTANT: `paired_variance` MUST be a FIXED, data-independent uniform ceiling chosen a priori
across all queried hypotheses. NEVER estimate `paired_variance` on the sealed holdout itself
(variance peeking invalidates concentration bounds). Pass `observed_paired_variance` to
`SealedHoldoutVault.reuse_budget_status(...)` solely as a post-hoc invalidation alarm.
"""

from __future__ import annotations

import math

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path
    from typing import Any

__all__ = [
    "CertifiedReuseBudget",
    "HoldoutScore",
    "ReuseBudgetExhaustedError",
    "SealedHoldoutVault",
    "anonymize_snapshots",
    "assert_no_symlink_components",
    "bennett_rate",
    "bernstein_rate",
    "certified_reuse_budget",
    "evaluate_holdout_budget",
    "evaluate_vault_budget_readonly",
    "expand_variant_manifest",
    "hoeffding_rate",
    "inspect_vault_readonly",
    "n_adapt_histories",
    "open_existing_vault",
    "promote_winner",
    "queried_nodes_b_bits",
    "queried_nodes_cont",
    "queried_nodes_halt",
    "resolve_vault_secret_key",
    "trinomial_exact_rate",
]

_VALID_PROTOCOLS = frozenset({"halt_on_k", "continue_after_k"})
_VALID_MODES = frozenset({"general", "binary_paired_one_sided"})
_LN2 = math.log(2.0)
_LN_HALF_PI = math.log(0.5 * math.pi)
_LN2PI = math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
# Exact integer accumulation gated on small bit-work so K=4096 never stalls on 100k-bit bigints.
_EXACT_INT_MAX_TERMS = 64
_EXACT_INT_MAX_BITWORK = 4096
# Threshold where O(1) continuity-corrected Lugannani-Rice beats O(sqrt(t)) recurrence with <1e-8 error.
_LR_MIN_T = 100_000
# Safety cap (~1.04e1233) preventing OOM on degenerate huge-n queries while remaining exact for all realistic regimes.
_MAX_SEARCH_T = 1 << 4096


class ReuseBudgetExhaustedError(RuntimeError):
    """Raised fail-closed when recording a holdout query would violate certified query or promotion caps."""


# ------------------------------------------------------------------ Shared Validators & Crypto Helpers


def _xor_stream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    """Per-fixture nonce-keyed SHA-256 CTR stream (no keystream reuse across fixtures)."""
    import hashlib

    out = bytearray(len(data))
    block_idx = 0
    pos = 0
    while pos < len(data):
        block = hashlib.sha256(key + nonce + block_idx.to_bytes(8, "big")).digest()
        n = min(len(block), len(data) - pos)
        for i in range(n):
            out[pos + i] = data[pos + i] ^ block[i]
        pos += n
        block_idx += 1
    return bytes(out)


def _validate_partition(partition: Any) -> str:
    if not isinstance(partition, str):
        raise ValueError(f"partition must be a non-empty string, got {type(partition).__name__}")
    part = partition.strip()
    if not part:
        raise ValueError("partition must be a non-empty string")
    return part


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_pos_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return v


def _validate_nonneg_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return v


def _validate_open_unit_float(value: Any, name: str) -> float:
    v = _validate_pos_finite_float(value, name)
    if v >= 1.0:
        raise ValueError(f"{name} must be strictly in (0, 1), got {value!r}")
    return v


def _coefficient_of_variation(counts: Sequence[int | float]) -> float:
    if len(counts) <= 1:
        return 0.0
    mean = sum(counts) / float(len(counts))
    if mean <= 0.0:
        return 0.0
    var = sum((c - mean) ** 2 for c in counts) / float(len(counts))
    return math.sqrt(var) / mean


# ------------------------------------------------------------------ Exact Combinatorial REUSE Node Counts


def _int_ratio_float(num: int, den: int) -> float:
    """Overflow-free float64 ratio `num / den` for arbitrarily large non-negative `num` and positive `den`."""
    if num <= 0:
        return 0.0
    if num.bit_length() <= 1020 and den.bit_length() <= 1020:
        return float(num) / float(den)
    n_bits = num.bit_length()
    d_bits = den.bit_length()
    if d_bits - n_bits > 1075:
        return 0.0
    if n_bits - d_bits > 1020:
        return math.inf
    n_shift = max(0, n_bits - 60)
    d_shift = max(0, d_bits - 60)
    return math.ldexp(float(num >> n_shift) / float(den >> d_shift), n_shift - d_shift)


def _t_ln2_upper(t: int) -> float:
    """Strictly conservative float64 upper bound on `t * ln(2)` (returns `inf` if `t.bit_length() > 1020`)."""
    if t.bit_length() > 1020:
        return math.inf
    t_up = math.nextafter(float(t), math.inf) if t.bit_length() > 53 else float(t)
    return math.nextafter(t_up * _LN2, math.inf)


def _sum_comb_1_to_m_exact(t: int, m: int) -> int:
    """Exact integer sum_{r=1}^{min(t, m)} comb(t, r) for t >= 0, m >= 0."""
    upper = min(t, m)
    if upper <= 0:
        return 0
    if upper == t:
        return (1 << t) - 1
    c = 1
    total = 0
    for r in range(1, upper + 1):
        c = (c * (t - r + 1)) // r
        total += c
    return total


def _log_comb_cancellation_free(t: int, u: int) -> float:
    """Cancellation-free, arbitrary-int-safe log(comb(t, u)) for 0 <= u <= t.

    Never subtracts `lgamma(t + 1) - lgamma(t - u + 1)`; uses direct log-product for small
    `k = min(u, t - u) <= 64` and exact Stirling / binary-entropy expansion for `k >= 65`.
    """
    k = min(u, t - u)
    if k <= 0:
        return 0.0
    if k == 1:
        return math.log(t)
    # If k >= 2^1020 and t >= 2*k, log(comb(t, k)) >= k*ln(2) exceeds or saturates float64.
    if k.bit_length() > 1020:
        return math.inf
    if k <= 64:
        acc = 0.0
        for j in range(k):
            acc += math.log(t - j)
        return acc - math.lgamma(k + 1)
    p = _int_ratio_float(k, t)
    log_t = math.log(t)
    log_k = math.log(k)
    kf = float(k)
    if p < 1e-4:
        # t * H_2(p) = k * (log(t) - log(k) + 1) - k * sum_{j=1..12} p^j / (j*(j+1))
        series = 0.0
        if p > 0.0:
            pj = p
            for j in range(1, 13):
                series += pj / float(j * (j + 1))
                pj *= p
        ent = kf * (log_t - log_k + 1.0 - series)
    else:
        ent = kf * (log_t - log_k - ((1.0 - p) / p) * math.log1p(-p))
    half_term = -0.5 * (_LN2PI + log_k + math.log1p(-p))
    # Cancellation-free Stirling remainder R(t) - R(k) - R(t - k):
    inv_k = 1.0 / kf
    inv_k2 = inv_k * inv_k
    one_m_p = 1.0 - p
    inv_t = p * inv_k
    inv_tmk = inv_t / one_m_p
    r1 = -(p * p) / (12.0 * kf * one_m_p) - inv_k / 12.0
    inv_tmk3 = inv_tmk * inv_tmk * inv_tmk
    r3 = (inv_k * inv_k2 + inv_tmk3 * p * (3.0 - 3.0 * p + p * p)) / 360.0
    inv_tmk5 = inv_tmk3 * inv_tmk * inv_tmk
    r5 = -(inv_k * inv_k2 * inv_k2 + inv_tmk5 * (1.0 - one_m_p**5)) / 1260.0
    return ent + half_term + r1 + r3 + r5


def _log_sum_lower_half(t: int, u: int, *, conservative_up: bool) -> float:
    """Accurate, O(1)-fast log(sum_{r=1}^u comb(t, r)) for 1 <= u <= t // 2 with conservative margin."""
    if u == 1:
        return math.log(t)
    if u.bit_length() > 1020:
        return math.inf
    if t > 64 and 2 * u + 1 == t:
        if t.bit_length() > 1020:
            return math.inf
        if conservative_up:
            return _t_ln2_upper(t - 1)
        val = float(t - 1) * _LN2
        return val - 1e-12 * max(1.0, abs(val))
    if t > 64 and 2 * u == t:
        if t.bit_length() > 1020:
            return math.inf
        # Exact Stirling central-binomial ratio (zero cancellation, zero float(t) overflow):
        #   log(comb(t, t/2) / 2^t) = -0.5 * (ln(pi/2) + ln(t)) - 1/(4*t) + 1/(24*t^3) - 1/(20*t^5) + ...
        #   sum_{r=1}^{t/2} comb(t, r) = 2^(t - 1) * (1 + comb(t, t/2) / 2^t) - 1.
        log_ratio = -0.5 * (_LN_HALF_PI + math.log(t))
        if t <= 10**15:
            tf = float(t)
            log_ratio += -1.0 / (4.0 * tf) + 1.0 / (24.0 * tf * tf * tf)
        if conservative_up:
            log_ratio_up = math.nextafter(log_ratio, math.inf)
            base = _t_ln2_upper(t - 1)
            t_cap = _t_ln2_upper(t)
            if not math.isfinite(base):
                return math.inf
            inc = math.log1p(math.exp(log_ratio_up)) if log_ratio_up > -745.0 else 0.0
            return min(t_cap, math.nextafter(base + inc, math.inf))
        inc = math.log1p(math.exp(log_ratio)) if log_ratio > -745.0 else 0.0
        val = float(t - 1) * _LN2 + inc
        return val - 1e-12 * max(1.0, abs(val))
    p = _int_ratio_float(u, t)
    lr_tf: float | None = None
    if p > 0.45 and t >= _LR_MIN_T:
        if t.bit_length() > 1020:
            return math.inf
        # Continuity-corrected Lugannani-Rice saddlepoint for P(Bin(t, 1/2) <= u), O(1), O(1/t) remainder.
        # Compute x = 1 - 2*(u + 0.5)/t = (t - 2*u - 1) / t directly in integer arithmetic (cancellation-free).
        tf = float(t)
        lr_tf = tf
        x = _int_ratio_float(t - 2 * u - 1, t)
        x2 = x * x
        s_tail = (1.0 / 12.0) + x2 * (
            (1.0 / 30.0)
            + x2 * ((1.0 / 56.0) + x2 * ((1.0 / 90.0) + x2 * ((1.0 / 132.0) + x2 / 182.0)))
        )
        kl = x2 * (0.5 + x2 * s_tail)
        c_fac = math.sqrt(1.0 + 2.0 * x2 * s_tail)
        sqrt_t = math.sqrt(tf)
        w = x * sqrt_t * c_fac
        # Cancellation-free 1/v - 1/w where v = x * sqrt(t), w = v * c_fac.
        diff_inv = (2.0 * x * s_tail) / (sqrt_t * c_fac * (1.0 + c_fac))
        if w < 25.0:
            cdf = 0.5 * math.erfc(w / _SQRT2) + (math.exp(-0.5 * w * w) / _SQRT2PI) * diff_inv
            val = tf * _LN2 + math.log(cdf)
        else:
            inv_w = 1.0 / w
            inv_w2 = inv_w * inv_w
            mills = inv_w * (
                1.0 - inv_w2 * (1.0 - inv_w2 * (3.0 - inv_w2 * (15.0 - 105.0 * inv_w2)))
            )
            val = tf * _LN2 - tf * kl - 0.5 * _LN2PI + math.log(mills + diff_inv)
    else:
        peak = _log_comb_cancellation_free(t, u)
        if not math.isfinite(peak):
            return peak
        acc = 1.0
        if p > 0.0:
            term = 1.0
            if t.bit_length() <= 1020:
                tf = float(t)
                for r in range(u, 1, -1):
                    term *= float(r) / (tf - float(r) + 1.0)
                    acc += term
                    if term < 1e-18 * acc:
                        break
            else:
                for r in range(u, 1, -1):
                    term *= _int_ratio_float(r, t - r + 1)
                    acc += term
                    if term < 1e-18 * acc:
                        break
        val = peak + math.log(acc)
    margin = 1e-12 * max(1.0, abs(val))
    if lr_tf is not None:
        # Cover omitted O(1/t) Lugannani-Rice remainder while keeping 2*u < t cap intact.
        margin = max(margin, 2.0 / lr_tf)
    if conservative_up:
        res = val + margin
        # For any u with 2 * u < t, sum_{r=1}^u comb(t, r) <= 2^(t - 1) - 1 < 2^(t - 1).
        if 2 * u < t and t > 64:
            return min(res, _t_ln2_upper(t - 1))
        return res
    return val - margin


def _log_sum_comb_1_to_m(t: int, m: int) -> float:
    """Cancellation-free, overflow-free, conservatively upper-bounded log(sum_{r=1}^{min(t, m)} comb(t, r))."""
    upper = min(t, m)
    if upper <= 0:
        return -math.inf
    t_bits = t.bit_length()
    if upper == t:
        if t <= _EXACT_INT_MAX_TERMS:
            return math.log((1 << t) - 1)
        if t_bits > 1020:
            return math.inf
        return _t_ln2_upper(t)
    if upper <= _EXACT_INT_MAX_TERMS and upper * t_bits <= _EXACT_INT_MAX_BITWORK:
        return math.log(_sum_comb_1_to_m_exact(t, upper))
    rem = t - upper
    if rem <= _EXACT_INT_MAX_TERMS and rem * t_bits <= _EXACT_INT_MAX_BITWORK:
        if t_bits > 1020:
            return math.inf
        # Q = 2^t - (1 + tail), where tail = sum_{j=0}^{rem - 1} comb(t, j).
        # Use float(t) * _LN2 with nextafter(..., inf) so the result is strictly >= true log Q even at 1-ULP resolution.
        t_ln2 = _t_ln2_upper(t)
        tail = 1 + _sum_comb_1_to_m_exact(t, rem - 1)
        log_ratio = math.log(1 + tail) - t_ln2
        if log_ratio < -60.0:
            return t_ln2
        val = t_ln2 + math.log1p(-math.exp(log_ratio))
        return min(t_ln2, math.nextafter(val, math.inf))
    if upper <= t // 2:
        return _log_sum_lower_half(t, upper, conservative_up=True)
    if t_bits > 1020:
        return math.inf
    # Upper half: 2^t - 1 - sum_{j=0}^{t - upper - 1} comb(t, j).
    # Subtracting a conservative LOWER estimate of the complement tail yields a conservative UPPER bound.
    comp_u = t - upper - 1
    log_tail = 0.0 if comp_u <= 0 else _log_sum_lower_half(t, comp_u, conservative_up=False)
    t_ln2 = _t_ln2_upper(t)
    log_ratio = log_tail - t_ln2
    if log_ratio < -60.0 or log_ratio >= 0.0:
        return t_ln2
    val = t_ln2 + math.log1p(-math.exp(log_ratio))
    return min(t_ln2, val + 1e-12 * max(1.0, abs(val)))


def _log_queried_nodes_b_bits(t: int, b: int) -> float:
    """Overflow-free log(Q_b(t)) = log((2**(b*t) - 1) / (2**b - 1)) in O(1) for large b*t."""
    if t <= 0:
        return -math.inf
    if t == 1:
        return 0.0
    bt = b * t
    if bt <= 1024:
        return math.log(((1 << bt) - 1) // ((1 << b) - 1))
    shift_bits = b * (t - 1)
    if shift_bits.bit_length() > 1020:
        return math.inf
    neg_two_pow_minus_b = -math.ldexp(1.0, -b) if b <= 1074 else 0.0
    return float(shift_bits) * _LN2 - math.log1p(neg_two_pow_minus_b)


def n_adapt_histories(T: int, K: int) -> int:
    """Exact adaptive 1-bit history count N_adapt(T, K) = sum_{j=0}^{min(T, K)} comb(T, j)."""
    t = _validate_nonneg_int(T, "T")
    k = _validate_nonneg_int(K, "K")
    if k >= t:
        return 1 << t
    return 1 + _sum_comb_1_to_m_exact(t, k)


def queried_nodes_halt(T: int, K: int) -> int:
    """Protocol A (`halt_on_k`, K >= 1) exact queried internal nodes I_halt(T, K) = sum_{r=1}^{min(T, K)} comb(T, r).

    Refuses K == 0 fail-closed because halting on the 0-th promotion allows 0 queries, not an
    unbounded reject-only loop (use `queried_nodes_cont(T, 0)` for Protocol B reject-only queries).
    """
    t = _validate_nonneg_int(T, "T")
    k = _validate_positive_int(K, "K")
    return _sum_comb_1_to_m_exact(t, k)


def queried_nodes_cont(T: int, K: int) -> int:
    """Protocol B (`continue_after_k`, K >= 0) exact queried internal nodes I_cont(T, K) = sum_{r=1}^{min(T, K+1)} comb(T, r)."""
    t = _validate_nonneg_int(T, "T")
    k = _validate_nonneg_int(K, "K")
    return _sum_comb_1_to_m_exact(t, k + 1)


def queried_nodes_b_bits(T: int, b: int) -> int:
    """Exact b-bit adaptive channel queried nodes Q_b(T) = (2**(b*T) - 1) // (2**b - 1).

    Query 1 observes 0 bits of feedback so Q_b(1) == 1 for every b >= 1.
    """
    t = _validate_nonneg_int(T, "T")
    bits = _validate_positive_int(b, "b")
    if t == 0:
        return 0
    if t == 1:
        return 1
    return ((1 << (bits * t)) - 1) // ((1 << bits) - 1)


# ------------------------------------------------------------------ Exact Concentration Rate Functions


def _bennett_h(u: float) -> float:
    """Numerically stable h(u) = (1 + u) * ln(1 + u) - u for u >= 0."""
    if u <= 0.0:
        return 0.0
    if u < 1e-4:
        # Alternating Taylor series truncated at -u^7/42: conservative lower bound accurate to <1e-22 rel err.
        return u * u * (
            0.5 - u * ((1.0 / 6.0) - u * ((1.0 / 12.0) - u * ((1.0 / 20.0) - u * ((1.0 / 30.0) - u / 42.0))))
        )
    return (1.0 + u) * math.log1p(u) - u


def hoeffding_rate(delta: float, score_range: float = 2.0) -> float:
    """Hoeffding rate function I_hoeff(delta; R) = 2 * (delta / R)**2 for scores spanning width R."""
    d = _validate_pos_finite_float(delta, "delta")
    r = _validate_pos_finite_float(score_range, "score_range")
    ratio = d / r
    return 2.0 * ratio * ratio


def bernstein_rate(delta: float, variance_ceiling: float, bound_m: float = 2.0) -> float:
    """Bernstein rate function I_bern(delta; v, M) = delta**2 / (2 * (v + M * delta / 3)).

    For arbitrary unknown mean mu in [a, a + R], set `bound_m = R` (NOT R / 2).
    """
    d = _validate_pos_finite_float(delta, "delta")
    v = _validate_pos_finite_float(variance_ceiling, "variance_ceiling")
    m = _validate_pos_finite_float(bound_m, "bound_m")
    return (d * d) / (2.0 * (v + (m * d) / 3.0))


def bennett_rate(delta: float, variance_ceiling: float, bound_m: float = 2.0) -> float:
    """Exact Bennett rate function I_benn(delta; v, M) = (v / M**2) * h(M * delta / v).

    Strictly tighter than Bernstein (`I_benn > I_bern` for all delta, v, M > 0), unconditionally
    sound for all unknown means mu in [a, a + R] when `bound_m = R`, and overflow-free down to
    subnormal `variance_ceiling` via log-space evaluation.
    """
    d = _validate_pos_finite_float(delta, "delta")
    v = _validate_pos_finite_float(variance_ceiling, "variance_ceiling")
    m = _validate_pos_finite_float(bound_m, "bound_m")
    log_u = math.log(m) + math.log(d) - math.log(v)
    if log_u > 300.0:
        # For u > e^300 (~2e130), (v / M^2) * ((1+u)*ln(1+u) - u) == (d / M) * (ln(u) - 1) to >125 digits.
        return (d / m) * (log_u - 1.0)
    u = (m * d) / v
    if not math.isfinite(u) or u == 0.0:
        u = math.exp(log_u)
    if u < 1e-4:
        return (v / (m * m)) * _bennett_h(u)
    return (d / m) * ((1.0 + 1.0 / u) * math.log1p(u) - 1.0)


def trinomial_exact_rate(delta: float, variance_ceiling: float) -> float:
    """Exact closed-form Cramer-Chernoff rate I_tri_exact(delta; v) for discrete binary paired d_i in {-1, 0, +1}.

    Valid strictly for `0 < delta < 1`, `0 < variance_ceiling <= 1`, discrete `d_i in {-1, 0, +1}`,
    one-sided null `H0: E[d_i] <= 0`, and EITHER `P(d_i != 0) <= v` OR `Var(d_i) <= v`:
        u* = (delta*(1 - v) + sqrt(delta**2*(1 - v)**2 + v**2*(1 - delta**2))) / (v*(1 - delta))
        I_tri_exact(delta; v) = delta * ln(u*) - ln(1 + v * ((u* + 1/u*)/2 - 1))

    Computed in algebraically identical cancellation-free and overflow-free log-space form down to
    subnormal `variance_ceiling` and `delta -> 1^-`. NEVER apply to continuous scores on [-1, 1]
    or two-sided estimation around mu < 0.
    """
    d = _validate_open_unit_float(delta, "delta")
    v = _validate_pos_finite_float(variance_ceiling, "variance_ceiling")
    if v > 1.0:
        raise ValueError(
            f"variance_ceiling must be in (0, 1] for discrete d_i in {{-1, 0, +1}}, got {variance_ceiling!r}"
        )
    a = d * (1.0 - v)
    c = v * math.sqrt((1.0 - d) * (1.0 + d))
    root_disc = math.hypot(a, c)
    if d <= v:
        # Cancellation-free w = u* - 1 in (0, 2]: bounded, zero overflow even for subnormal v.
        w = (2.0 * d) / (root_disc + (v - d))
        t_star = math.log1p(w)
        cosh_minus_1 = (w * w) / (2.0 * (1.0 + w))
        return d * t_star - math.log1p(v * cosh_minus_1)
    # Exact log-space identity for d > v (zero overflow down to v = 1e-323 and d = 1 - 1e-15):
    #   ln(u*) = ln(a + B) - ln(v) - ln(1 - d)
    #   1 + v*(cosh(t*) - 1) = ((1 - v) + B) / (1 - d^2)
    #   For v >= 0.5, (1.0 - v) is exact by Sterbenz's Lemma so log((1.0 - v) + B) keeps full ~1e-15 precision near v -> 1.
    #   For v < 0.5, B > v so log1p(B - v) avoids losing tiny (B - v) near small v, d.
    log_denom = math.log((1.0 - v) + root_disc) if v >= 0.5 else math.log1p(root_disc - v)
    return (
        d * (math.log(a + root_disc) - math.log(v))
        + (1.0 - d) * math.log1p(-d)
        + math.log1p(d)
        - log_denom
    )


# ------------------------------------------------------------------ Exact Rate Inversions & Binary Search


def _invert_hoeffding(target_rate: float, score_range: float) -> float:
    if not math.isfinite(target_rate):
        return math.inf
    return score_range * math.sqrt(target_rate / 2.0)


def _invert_bernstein(target_rate: float, variance_ceiling: float, bound_m: float) -> float:
    if not math.isfinite(target_rate):
        return math.inf
    b = (bound_m * target_rate) / 3.0
    return b + math.sqrt(b * b + 2.0 * variance_ceiling * target_rate)


def _invert_bennett(target_rate: float, variance_ceiling: float, bound_m: float) -> float:
    if not math.isfinite(target_rate):
        return math.inf
    # Bisect directly in delta using Bernstein's analytical upper bracket (zero 1/v overflow!).
    d_lo = 0.0
    d_hi = _invert_bernstein(target_rate, variance_ceiling, bound_m)
    while math.isfinite(d_hi) and bennett_rate(d_hi, variance_ceiling, bound_m) < target_rate:
        d_hi *= 2.0
    if not math.isfinite(d_hi):
        return math.inf
    for _ in range(120):
        mid = 0.5 * (d_lo + d_hi)
        if mid == d_lo or mid == d_hi:
            break
        if bennett_rate(mid, variance_ceiling, bound_m) >= target_rate:
            d_hi = mid
        else:
            d_lo = mid
    if d_lo > 0.0 and bennett_rate(d_lo, variance_ceiling, bound_m) >= target_rate:
        return d_lo
    return d_hi


def _invert_trinomial_exact(target_rate: float, variance_ceiling: float) -> float:
    if not math.isfinite(target_rate):
        return math.inf
    # Supremum of I_tri_exact(delta; v) as delta -> 1^- is ln(2 / v).
    # Strictly > sup_rate is UNCERTIFIABLE under the trinomial bound (return inf, NEVER falsely clamp to 1.0!).
    sup_rate = math.log(2.0 / variance_ceiling)
    if target_rate > sup_rate:
        return math.inf
    if target_rate == sup_rate:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if trinomial_exact_rate(mid, variance_ceiling) >= target_rate:
            hi = mid
        else:
            lo = mid
    if lo > 0.0 and trinomial_exact_rate(lo, variance_ceiling) >= target_rate:
        return lo
    return hi


def _log_q_for_channel(queries: int, *, max_promotions: int, protocol: str, feedback_bits: int) -> float:
    if queries <= 0:
        return -math.inf
    if feedback_bits > 1:
        return _log_queried_nodes_b_bits(queries, feedback_bits)
    m = max_promotions if protocol == "halt_on_k" else (max_promotions + 1)
    return _log_sum_comb_1_to_m(queries, m)


def _exact_q_for_channel(queries: int, *, max_promotions: int, protocol: str, feedback_bits: int) -> int:
    if queries <= 0:
        return 0
    if feedback_bits > 1:
        return queried_nodes_b_bits(queries, feedback_bits)
    if protocol == "halt_on_k":
        return queried_nodes_halt(queries, max_promotions)
    return queried_nodes_cont(queries, max_promotions)


def _req_rate_from_log_q(lq: float, log_pref_over_alpha: float, n_items: int) -> float:
    """Overflow-free `(lq + log_pref_over_alpha) / n_items` for arbitrary positive int `n_items`."""
    if not math.isfinite(lq):
        return math.inf if lq > 0.0 else 0.0
    numer = lq + log_pref_over_alpha
    if n_items.bit_length() <= 1020:
        return numer / float(n_items)
    if numer <= 0.0:
        return 0.0
    return math.exp(math.log(numer) - math.log(n_items))


def _solve_max_queries(
    n_items: int,
    rate: float,
    *,
    prefactor: float | int,
    alpha: float,
    max_promotions: int,
    protocol: str,
    feedback_bits: int,
    log_prefactor: float | None = None,
) -> tuple[int, bool]:
    """Exact log-space binary search returning `(T*, search_capped)`.

    Returns the largest integer `0 <= T* <= _MAX_SEARCH_T` satisfying
    `prefactor * Q(T*) * exp(-n * rate) <= alpha`, plus `search_capped=True` if `_MAX_SEARCH_T + 1`
    also satisfies the bound.
    """
    eff_log_pref = math.log(prefactor) if log_prefactor is None else log_prefactor
    log_pref_over_alpha = eff_log_pref - math.log(alpha)
    n_rate = float(n_items) * rate if n_items.bit_length() <= 1020 else math.inf

    def _holds(t: int) -> bool:
        if t <= 0:
            return True
        lq = _log_q_for_channel(
            t, max_promotions=max_promotions, protocol=protocol, feedback_bits=feedback_bits
        )
        if not math.isfinite(lq):
            return lq < 0.0
        if math.isfinite(n_rate):
            return (lq - n_rate) + log_pref_over_alpha <= 0.0
        return _req_rate_from_log_q(lq, log_pref_over_alpha, n_items) <= rate

    if not _holds(1):
        return 0, False

    if feedback_bits > 1:
        if n_items.bit_length() <= 1020:
            log_budget = float(n_items) * rate - log_pref_over_alpha
        else:
            log_budget = math.inf
        if feedback_bits.bit_length() > 1020:
            hi = 2
        elif not math.isfinite(log_budget):
            hi = _MAX_SEARCH_T
        else:
            est = int(log_budget / (float(feedback_bits) * _LN2)) + 4
            hi = min(_MAX_SEARCH_T, max(2, est))
        while hi < _MAX_SEARCH_T and _holds(hi):
            hi = min(_MAX_SEARCH_T, hi * 2)
        lo = 1
    else:
        lo = 1
        hi = 2
        # Analytic O(1) bit-length jump for huge 1-bit T* (avoids thousands of doubling steps).
        m = max_promotions if protocol == "halt_on_k" else (max_promotions + 1)
        if n_items.bit_length() <= 1020 and m.bit_length() <= 1020:
            log_budget = float(n_items) * rate - log_pref_over_alpha
            if math.isfinite(log_budget) and log_budget > 0.0:
                est_bits = int(((log_budget / float(m)) + math.log(m) - 1.0) / _LN2)
                if est_bits > 24:
                    lo_jump = 1 << min(4095, est_bits - 8)
                    if _holds(lo_jump):
                        lo = lo_jump
                        hi = min(_MAX_SEARCH_T, lo * 2)
        while hi < _MAX_SEARCH_T and _holds(hi):
            lo = hi
            hi = min(_MAX_SEARCH_T, hi * 2)

    if _holds(hi):
        return hi, (hi == _MAX_SEARCH_T and _holds(_MAX_SEARCH_T + 1))

    # Full single-integer convergence for all T <= 2^64; for astronomical T > 2^64 where float64
    # log(T) only resolves 53 bits, stop once bracket width < lo * 2^-60 (conservatively returning `lo`).
    while lo + 1 < hi:
        if hi.bit_length() > 64 and (hi - lo) <= (lo >> 60):
            break
        mid = (lo + hi) // 2
        if _holds(mid):
            lo = mid
        else:
            hi = mid
    return lo, False


# ------------------------------------------------------------------ Immutable Certified Budget & HoldoutScore Types


class CertifiedReuseBudget:
    """Immutable certified combinatorial adaptive holdout REUSE budget receipt."""

    __slots__ = (
        "n_items",
        "max_promotions",
        "min_margin",
        "alpha",
        "score_range",
        "feedback_bits",
        "paired_variance",
        "protocol",
        "mode",
        "two_sided",
        "n_metrics",
        "prefactor",
        "certified_max_queries_hoeffding",
        "certified_max_queries_bernstein",
        "certified_max_queries_bennett",
        "certified_max_queries_trinomial",
        "certified_max_queries",
        "winning_bound",
        "search_capped",
        "one_bit_max_queries",
        "cell_summary_max_queries",
        "channel_leakage_alarm",
        "channel_leakage_collapse_ratio",
        "channel_leakage_warning",
        "rate_hoeffding",
        "rate_bernstein",
        "rate_bennett",
        "rate_trinomial",
        "assumptions",
    )

    def __init__(
        self,
        *,
        n_items: int,
        max_promotions: int,
        min_margin: float,
        alpha: float,
        score_range: float,
        feedback_bits: int,
        paired_variance: float | None,
        protocol: str,
        mode: str,
        two_sided: bool,
        prefactor: float | int,
        n_metrics: int = 1,
        certified_max_queries_hoeffding: int,
        certified_max_queries_bernstein: int | None,
        certified_max_queries_bennett: int | None,
        certified_max_queries_trinomial: int | None,
        certified_max_queries: int,
        winning_bound: str,
        search_capped: bool,
        one_bit_max_queries: int,
        cell_summary_max_queries: int | None,
        channel_leakage_alarm: bool,
        channel_leakage_collapse_ratio: float | None,
        channel_leakage_warning: str | None,
        rate_hoeffding: float,
        rate_bernstein: float | None,
        rate_bennett: float | None,
        rate_trinomial: float | None,
        assumptions: tuple[str, ...],
    ) -> None:
        setter = object.__setattr__
        setter(self, "n_items", n_items)
        setter(self, "max_promotions", max_promotions)
        setter(self, "min_margin", min_margin)
        setter(self, "alpha", alpha)
        setter(self, "score_range", score_range)
        setter(self, "feedback_bits", feedback_bits)
        setter(self, "paired_variance", paired_variance)
        setter(self, "protocol", protocol)
        setter(self, "mode", mode)
        setter(self, "two_sided", two_sided)
        setter(self, "n_metrics", n_metrics)
        setter(self, "prefactor", prefactor)
        setter(self, "certified_max_queries_hoeffding", certified_max_queries_hoeffding)
        setter(self, "certified_max_queries_bernstein", certified_max_queries_bernstein)
        setter(self, "certified_max_queries_bennett", certified_max_queries_bennett)
        setter(self, "certified_max_queries_trinomial", certified_max_queries_trinomial)
        setter(self, "certified_max_queries", certified_max_queries)
        setter(self, "winning_bound", winning_bound)
        setter(self, "search_capped", search_capped)
        setter(self, "one_bit_max_queries", one_bit_max_queries)
        setter(self, "cell_summary_max_queries", cell_summary_max_queries)
        setter(self, "channel_leakage_alarm", channel_leakage_alarm)
        setter(self, "channel_leakage_collapse_ratio", channel_leakage_collapse_ratio)
        setter(self, "channel_leakage_warning", channel_leakage_warning)
        setter(self, "rate_hoeffding", rate_hoeffding)
        setter(self, "rate_bernstein", rate_bernstein)
        setter(self, "rate_bennett", rate_bennett)
        setter(self, "rate_trinomial", rate_trinomial)
        setter(self, "assumptions", tuple(assumptions))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return all(getattr(self, slot) == getattr(other, slot) for slot in self.__slots__)

    def __hash__(self) -> int:
        return hash(tuple(getattr(self, slot) for slot in self.__slots__))

    def __repr__(self) -> str:
        return (
            f"CertifiedReuseBudget(n_items={self.n_items}, max_promotions={self.max_promotions}, "
            f"min_margin={self.min_margin}, alpha={self.alpha}, score_range={self.score_range}, "
            f"feedback_bits={self.feedback_bits}, paired_variance={self.paired_variance}, "
            f"protocol={self.protocol!r}, mode={self.mode!r}, n_metrics={self.n_metrics}, "
            f"certified_max_queries={self.certified_max_queries}, winning_bound={self.winning_bound!r}, "
            f"search_capped={self.search_capped})"
        )

    def queried_nodes(self, queries: int) -> int:
        """Return exact queried-node count Q(queries) for this budget's active protocol and channel."""
        q = _validate_nonneg_int(queries, "queries")
        return _exact_q_for_channel(
            q,
            max_promotions=self.max_promotions,
            protocol=self.protocol,
            feedback_bits=self.feedback_bits,
        )

    def certified_margin_breakdown(self, queries: int) -> dict[str, float]:
        """Return exact certified margin delta*(T) for each valid applicable concentration bound at `queries` >= 1."""
        t = _validate_positive_int(queries, "queries")
        lq = _log_q_for_channel(
            t,
            max_promotions=self.max_promotions,
            protocol=self.protocol,
            feedback_bits=self.feedback_bits,
        )
        log_pref_over_alpha = math.log(self.prefactor) - math.log(self.alpha)
        req_rate = _req_rate_from_log_q(lq, log_pref_over_alpha, self.n_items)
        out: dict[str, float] = {"hoeffding": _invert_hoeffding(req_rate, self.score_range)}
        if self.paired_variance is not None:
            out["bernstein"] = _invert_bernstein(req_rate, self.paired_variance, self.score_range)
            out["bennett"] = _invert_bennett(req_rate, self.paired_variance, self.score_range)
        if self.mode == "binary_paired_one_sided" and self.paired_variance is not None:
            out["trinomial_exact"] = _invert_trinomial_exact(req_rate, self.paired_variance)
        return out

    def certified_margin_at_queries(self, queries: int) -> float:
        """Return sharpest certified margin delta*(T) across all valid applicable bounds at `queries` >= 1."""
        return min(self.certified_margin_breakdown(queries).values())

    def tail_probability_bound(self, queries: int) -> float:
        """Return exact family-wise error probability upper bound at `queries` >= 0 for the winning rate."""
        t = _validate_nonneg_int(queries, "queries")
        if t == 0:
            return 0.0
        best_rate = max(
            r
            for r in (self.rate_hoeffding, self.rate_bernstein, self.rate_bennett, self.rate_trinomial)
            if r is not None
        )
        lq = _log_q_for_channel(
            t,
            max_promotions=self.max_promotions,
            protocol=self.protocol,
            feedback_bits=self.feedback_bits,
        )
        if not math.isfinite(lq):
            return 1.0 if lq > 0.0 else 0.0
        n_rate = float(self.n_items) * best_rate if self.n_items.bit_length() <= 1020 else math.inf
        if not math.isfinite(n_rate):
            return 0.0
        log_prob = math.log(self.prefactor) + (lq - n_rate)
        if log_prob >= 0.0:
            return 1.0
        if log_prob < -745.0:
            return 0.0
        return math.exp(log_prob)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "max_promotions": self.max_promotions,
            "min_margin": self.min_margin,
            "alpha": self.alpha,
            "score_range": self.score_range,
            "feedback_bits": self.feedback_bits,
            "paired_variance": self.paired_variance,
            "protocol": self.protocol,
            "mode": self.mode,
            "two_sided": self.two_sided,
            "n_metrics": self.n_metrics,
            "prefactor": self.prefactor,
            "certified_max_queries_hoeffding": self.certified_max_queries_hoeffding,
            "certified_max_queries_bernstein": self.certified_max_queries_bernstein,
            "certified_max_queries_bennett": self.certified_max_queries_bennett,
            "certified_max_queries_trinomial": self.certified_max_queries_trinomial,
            "certified_max_queries": self.certified_max_queries,
            "winning_bound": self.winning_bound,
            "search_capped": self.search_capped,
            "one_bit_max_queries": self.one_bit_max_queries,
            "cell_summary_max_queries": self.cell_summary_max_queries,
            "channel_leakage_alarm": self.channel_leakage_alarm,
            "channel_leakage_collapse_ratio": self.channel_leakage_collapse_ratio,
            "channel_leakage_warning": self.channel_leakage_warning,
            "rate_hoeffding": self.rate_hoeffding,
            "rate_bernstein": self.rate_bernstein,
            "rate_bennett": self.rate_bennett,
            "rate_trinomial": self.rate_trinomial,
            "assumptions": list(self.assumptions),
        }


def certified_reuse_budget(
    n_items: int,
    max_promotions: int,
    min_margin: float,
    *,
    alpha: float = 0.05,
    score_range: float = 2.0,
    feedback_bits: int = 1,
    paired_variance: float | None = None,
    protocol: str = "halt_on_k",
    mode: str = "general",
    two_sided: bool | None = None,
    continuous_scores: bool = False,
    n_metrics: int = 1,
) -> CertifiedReuseBudget:
    """Derive a mathematically certified adaptive holdout REUSE query budget.

    Parameters
    ----------
    n_items:
        Number of independent holdout items (positive integer).
    max_promotions:
        Maximum allowed promotions K (`>= 1` under `protocol="halt_on_k"`, `>= 0` under
        `protocol="continue_after_k"`). Under `"halt_on_k"`, K == 0 is refused fail-closed.
    min_margin:
        Target score/difference margin `delta > 0` (`delta <= score_range` in `"general"`,
        `0 < delta < 1` in `"binary_paired_one_sided"`).
    alpha:
        Family-wise error probability strictly in `(0, 1)`. Default `0.05`.
    score_range:
        Score interval width `R = b - a > 0` (`1.0` for single-score `[0, 1]`, `2.0` for paired
        difference `[-1, 1]`).
    feedback_bits:
        Bits revealed per holdout query (`1` for binary promote/reject; `> 1` triggers multi-bit
        `Q_b(T)` budget collapse and `channel_leakage_alarm=True`).
    paired_variance:
        Optional FIXED, data-independent uniform a priori variance ceiling `v in (0, (R/2)**2]`
        across all queried hypotheses (NEVER estimated on the sealed holdout!). Enables exact
        Bennett and Bernstein (`M = score_range`), and is required for `"binary_paired_one_sided"`.
    protocol:
        `"halt_on_k"` (Protocol A: hard-halt immediately upon K-th promotion; `I_halt(T, K)`) or
        `"continue_after_k"` (Protocol B: at most K promotions, reject-only afterwards; `I_cont(T, K)`).
    mode:
        `"general"` (default; Hoeffding + optional Bennett/Bernstein `M = score_range`, two-sided
        unless `two_sided=False`) or `"binary_paired_one_sided"` (opt-in exact one-sided trinomial
        Cramer-Chernoff bound strictly for discrete `d_i in {-1, 0, +1}` under `H0: mu <= 0`,
        allowed ONLY when `score_range == 2.0`, `paired_variance is not None`, `0 < min_margin < 1`,
        `two_sided` is not `True`, and `continuous_scores` is `False`).
    two_sided:
        Optional explicit tail mode guard (`None` -> `True` for `"general"`, `False` for
        `"binary_paired_one_sided"`). Passing `two_sided=True` with `"binary_paired_one_sided"`
        is rejected fail-closed.
    continuous_scores:
        Explicit flag indicating continuous scores on `[-1, 1]`; rejected fail-closed under
        `"binary_paired_one_sided"` (route continuous scores to `mode="general"` Bennett `M=2`).
    """
    n = _validate_positive_int(n_items, "n_items")
    if not isinstance(protocol, str) or protocol not in _VALID_PROTOCOLS:
        raise ValueError(f"protocol must be one of {sorted(_VALID_PROTOCOLS)}, got {protocol!r}")
    if not isinstance(mode, str) or mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {mode!r}")
    if not isinstance(continuous_scores, bool):
        raise ValueError(f"continuous_scores must be a bool, got {continuous_scores!r}")
    if two_sided is not None and not isinstance(two_sided, bool):
        raise ValueError(f"two_sided must be a bool or None, got {two_sided!r}")

    if protocol == "halt_on_k":
        if isinstance(max_promotions, bool) or not isinstance(max_promotions, int) or max_promotions < 1:
            raise ValueError(
                f"max_promotions must be >= 1 under protocol='halt_on_k' (K=0 would allow unbounded "
                f"reject-only loops; use protocol='continue_after_k' for K=0), got {max_promotions!r}"
            )
        k = max_promotions
    else:
        k = _validate_nonneg_int(max_promotions, "max_promotions")

    a = _validate_open_unit_float(alpha, "alpha")
    r = _validate_pos_finite_float(score_range, "score_range")
    d = _validate_pos_finite_float(min_margin, "min_margin")
    if d > r:
        raise ValueError(f"min_margin ({d}) cannot exceed score_range ({r})")
    b = _validate_positive_int(feedback_bits, "feedback_bits")
    m_metrics = _validate_positive_int(n_metrics, "n_metrics")

    v_max = (r / 2.0) ** 2
    v: float | None = None
    if paired_variance is not None:
        v = _validate_pos_finite_float(paired_variance, "paired_variance")
        if v > v_max:
            raise ValueError(
                f"paired_variance must be in (0, (score_range/2)^2] = (0, {v_max}], got {paired_variance!r}"
            )

    # Strict fail-closed guard on opt-in discrete binary paired one-sided trinomial mode.
    if mode == "binary_paired_one_sided":
        if continuous_scores:
            raise ValueError(
                "mode='binary_paired_one_sided' is strictly valid ONLY for discrete d_i in {-1, 0, +1} "
                "and refuses continuous scores on [-1, 1]; use mode='general' (Bennett M=score_range)"
            )
        if two_sided is True:
            raise ValueError(
                "mode='binary_paired_one_sided' is strictly one-sided (H0: mu <= 0) and refuses "
                "two-sided requests; use mode='general' (Bennett M=score_range)"
            )
        if r != 2.0:
            raise ValueError(
                f"mode='binary_paired_one_sided' requires score_range == 2.0 (discrete d_i in {{-1, 0, +1}}), "
                f"got score_range={r!r}"
            )
        if v is None:
            raise ValueError(
                "mode='binary_paired_one_sided' requires an explicit a priori paired_variance ceiling in (0, 1]"
            )
        if d >= 1.0:
            raise ValueError(
                f"mode='binary_paired_one_sided' requires 0 < min_margin < 1.0 for discrete d_i in {{-1, 0, +1}}, "
                f"got min_margin={d!r}"
            )
        eff_two_sided = False
    else:
        eff_two_sided = True if two_sided is None else two_sided

    base_prefactor_int = 2 if eff_two_sided else 1
    base_prefactor = float(base_prefactor_int)
    if m_metrics == 1:
        prefactor: float | int = base_prefactor
        log_prefactor = math.log(base_prefactor)
    else:
        prefactor = (
            base_prefactor * float(m_metrics)
            if m_metrics.bit_length() <= 1022
            else base_prefactor_int * m_metrics
        )
        log_prefactor = math.log(base_prefactor) + math.log(m_metrics)

    # Compute exact applicable concentration rates.
    r_hoeff = hoeffding_rate(d, r)
    r_bern: float | None = None
    r_benn: float | None = None
    r_tri: float | None = None
    if v is not None:
        r_bern = bernstein_rate(d, v, r)
        r_benn = bennett_rate(d, v, r)
    if mode == "binary_paired_one_sided" and v is not None:
        r_tri = trinomial_exact_rate(d, v)

    def _solve_for_bits(bits: int) -> tuple[int, int | None, int | None, int | None, int, str, bool]:
        t_h, c_h = _solve_max_queries(
            n,
            r_hoeff,
            prefactor=prefactor,
            alpha=a,
            max_promotions=k,
            protocol=protocol,
            feedback_bits=bits,
            log_prefactor=log_prefactor,
        )
        if r_bern is not None:
            t_s: int | None
            t_s, c_s = _solve_max_queries(
                n,
                r_bern,
                prefactor=prefactor,
                alpha=a,
                max_promotions=k,
                protocol=protocol,
                feedback_bits=bits,
                log_prefactor=log_prefactor,
            )
        else:
            t_s, c_s = None, False
        if r_benn is not None:
            t_b: int | None
            t_b, c_b = _solve_max_queries(
                n,
                r_benn,
                prefactor=prefactor,
                alpha=a,
                max_promotions=k,
                protocol=protocol,
                feedback_bits=bits,
                log_prefactor=log_prefactor,
            )
        else:
            t_b, c_b = None, False
        if r_tri is not None:
            t_t: int | None
            t_t, c_t = _solve_max_queries(
                n,
                r_tri,
                prefactor=prefactor,
                alpha=a,
                max_promotions=k,
                protocol=protocol,
                feedback_bits=bits,
                log_prefactor=log_prefactor,
            )
        else:
            t_t, c_t = None, False

        candidates: list[tuple[int, float, str, bool]] = [(t_h, r_hoeff, "hoeffding", c_h)]
        if t_s is not None and r_bern is not None:
            candidates.append((t_s, r_bern, "bernstein", c_s))
        if t_b is not None and r_benn is not None:
            candidates.append((t_b, r_benn, "bennett", c_b))
        if t_t is not None and r_tri is not None:
            candidates.append((t_t, r_tri, "trinomial_exact", c_t))
        best_t, _best_r, best_name, best_capped = max(candidates, key=lambda item: (item[0], item[1]))
        return t_h, t_s, t_b, t_t, best_t, best_name, best_capped

    t_hoeff, t_bern, t_benn, t_tri, t_best, winning, capped = _solve_for_bits(b)
    best_rate = max(rate for rate in (r_hoeff, r_bern, r_benn, r_tri) if rate is not None)
    if b == 1:
        t_one_bit = t_best
        t_cell: int | None = None
        leak_alarm = False
        collapse_ratio: float | None = None
        leak_warn: str | None = None
    else:
        # Since Q_1(T) is monotonic in T, the largest rate strictly achieves the largest 1-bit T*.
        t_one_bit, _ = _solve_max_queries(
            n,
            best_rate,
            prefactor=prefactor,
            alpha=a,
            max_promotions=k,
            protocol=protocol,
            feedback_bits=1,
            log_prefactor=log_prefactor,
        )
        t_cell = t_best
        leak_alarm = True
        if t_cell > 0 and t_one_bit > 0:
            # Log-space ratio prevents OverflowError on huge Python ints (e.g. t_one_bit > 10**308).
            log_diff = math.log(t_one_bit) - math.log(t_cell)
            if log_diff > 700.0:
                collapse_ratio = None
                approx_pow2 = round(log_diff / _LN2)
                ratio_desc = f"~2^{approx_pow2}x collapse"
            else:
                collapse_ratio = round(math.exp(log_diff), 3)
                ratio_desc = f"{collapse_ratio}x collapse"
        elif t_one_bit > 0 and t_cell == 0:
            collapse_ratio = None
            ratio_desc = "total collapse to 0 queries"
        else:
            collapse_ratio = 1.0
            ratio_desc = "both 0 queries"
        leak_warn = (
            f"CHANNEL LEAKAGE ALARM: multi-bit feedback (feedback_bits={b} bits/query) breaks the "
            f"1-bit REUSE tree invariant and collapses certified holdout capacity from "
            f"{t_one_bit} (1-bit {protocol}) to {t_cell} queries ({ratio_desc}); "
            f"restrict holdout feedback to a 1-bit promote/reject decision"
        )

    assumptions_list: list[str] = [
        "Holdout items are i.i.d. (or independent) and sealed prior to adaptive querying.",
    ]
    if protocol == "halt_on_k":
        assumptions_list.append(
            f"Protocol A (halt_on_k): operational hard-halt MUST trigger immediately upon "
            f"promotions_spent >= {k} (no further holdout queries permitted after K-th promotion)."
        )
    else:
        assumptions_list.append(
            f"Protocol B (continue_after_k): at most {k} promotions permitted across the run; "
            f"subsequent queries up to T* MUST be reject-only."
        )
    if v is not None:
        assumptions_list.append(
            f"paired_variance={v} is a FIXED, data-independent uniform a priori ceiling across all "
            f"queried hypotheses (NEVER estimated on the holdout); if observed holdout variance exceeds "
            f"{v}, variance-dependent bounds are INVALIDATED and must fall back to Hoeffding."
        )
    if mode == "binary_paired_one_sided":
        assumptions_list.append(
            "mode='binary_paired_one_sided': strictly valid ONLY for discrete binary paired differences "
            "d_i in {-1, 0, +1} under one-sided null H0: E[d_i] <= 0 with P(d_i != 0) <= v or Var(d_i) <= v "
            "(INVALID for continuous [-1, 1] scores or two-sided centered estimation around mu < 0)."
        )
    if m_metrics > 1:
        if m_metrics.bit_length() <= 1020 and (a / float(m_metrics)) > 0.0:
            per_metric_alpha_desc = f"{a / float(m_metrics):.6g}"
        else:
            log10_eff = (math.log(a) - math.log(m_metrics)) / math.log(10.0)
            per_metric_alpha_desc = f"~10^{log10_eff:.2f}"
        assumptions_list.append(
            f"Conjunctive multi-metric gate (n_metrics={m_metrics}): union bound scales prefactor by {m_metrics}x "
            f"(effective per-metric alpha = {per_metric_alpha_desc}) for 1-bit conjunctive pass/fail feedback."
        )

    return CertifiedReuseBudget(
        n_items=n,
        max_promotions=k,
        min_margin=d,
        alpha=a,
        score_range=r,
        feedback_bits=b,
        paired_variance=v,
        protocol=protocol,
        mode=mode,
        two_sided=eff_two_sided,
        n_metrics=m_metrics,
        prefactor=prefactor,
        certified_max_queries_hoeffding=t_hoeff,
        certified_max_queries_bernstein=t_bern,
        certified_max_queries_bennett=t_benn,
        certified_max_queries_trinomial=t_tri,
        certified_max_queries=t_best,
        winning_bound=winning,
        search_capped=capped,
        one_bit_max_queries=t_one_bit,
        cell_summary_max_queries=t_cell,
        channel_leakage_alarm=leak_alarm,
        channel_leakage_collapse_ratio=collapse_ratio,
        channel_leakage_warning=leak_warn,
        rate_hoeffding=r_hoeff,
        rate_bernstein=r_bern,
        rate_bennett=r_benn,
        rate_trinomial=r_tri,
        assumptions=tuple(assumptions_list),
    )


class HoldoutScore:
    """Deterministic host-verified holdout grading result for one anonymized candidate."""

    __slots__ = (
        "snap_id",
        "fixture_name",
        "partition",
        "passed",
        "rc",
        "stdout_tail",
        "exposed",
        "cell_id",
        "is_anchor",
        "release_version",
        "retired",
    )

    def __init__(
        self,
        snap_id: str,
        fixture_name: str,
        partition: str,
        passed: bool,
        rc: int,
        stdout_tail: str,
        exposed: bool,
        cell_id: str | None = None,
        is_anchor: bool = False,
        release_version: str = "v1",
        retired: bool = False,
    ) -> None:
        setter = object.__setattr__
        setter(self, "snap_id", snap_id)
        setter(self, "fixture_name", fixture_name)
        setter(self, "partition", partition)
        setter(self, "passed", passed)
        setter(self, "rc", rc)
        setter(self, "stdout_tail", stdout_tail)
        setter(self, "exposed", exposed)
        setter(self, "cell_id", cell_id)
        setter(self, "is_anchor", is_anchor)
        setter(self, "release_version", release_version)
        setter(self, "retired", retired)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return all(getattr(self, slot) == getattr(other, slot) for slot in self.__slots__)

    def __hash__(self) -> int:
        return hash(tuple(getattr(self, slot) for slot in self.__slots__))

    def __repr__(self) -> str:
        return (
            f"HoldoutScore(snap_id={self.snap_id!r}, fixture_name={self.fixture_name!r}, "
            f"partition={self.partition!r}, passed={self.passed!r}, rc={self.rc!r}, "
            f"stdout_tail={self.stdout_tail!r}, exposed={self.exposed!r}, "
            f"cell_id={self.cell_id!r}, is_anchor={self.is_anchor!r}, "
            f"release_version={self.release_version!r}, retired={self.retired!r})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "snap_id": self.snap_id,
            "fixture_name": self.fixture_name,
            "partition": self.partition,
            "passed": self.passed,
            "rc": self.rc,
            "stdout_tail": self.stdout_tail,
            "exposed": self.exposed,
            "cell_id": self.cell_id,
            "is_anchor": self.is_anchor,
            "release_version": self.release_version,
            "retired": self.retired,
        }


# ------------------------------------------------------------------ Sealed Holdout Vault

_MACOS_SYSTEM_SYMLINKS = frozenset({"/tmp", "/var", "/etc"})


def _strict_json_loads(text: str, *, source: str) -> Any:
    import json

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"{source}: non-standard JSON constant {token!r} is forbidden (RFC 8259)")

    try:
        return json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc


def _assert_regular_or_absent(path: Path, *, label: str) -> bool:
    """Return True if `path` exists as a regular file, False if absent; reject symlinks, FIFOs, dirs, devices."""
    import os
    import stat

    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{label} must not be a symlink: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} must be a regular file (got non-regular entry): {path}")
    return True


def _safe_read_bytes_no_follow(path: Path, *, label: str) -> bytes:
    """Read a regular file without following symlinks or blocking on FIFOs."""
    import errno
    import os
    import stat

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink: {path}") from exc
        if exc.errno in {errno.ENXIO, errno.EISDIR}:
            raise ValueError(f"{label} must be a regular file: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must be a regular file (got non-regular entry): {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _safe_write_bytes_no_follow(path: Path, data: bytes, *, label: str, mode: int = 0o644) -> None:
    """Atomically write bytes to `path`, rejecting existing symlinks (incl. dangling), FIFOs, or dirs."""
    import os
    import uuid

    _assert_regular_or_absent(path, label=label)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        _assert_regular_or_absent(path, label=label)
        os.replace(tmp_path, path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _safe_open_lock_no_follow(lock_path: Path, *, readonly: bool, label: str) -> Any:
    """Open a regular lock file without following symlinks or blocking on FIFOs. Returns file object or None."""
    import errno
    import os
    import stat

    exists = _assert_regular_or_absent(lock_path, label=label)
    if readonly and not exists:
        return None
    flags = (os.O_RDONLY if readonly else (os.O_RDWR | os.O_CREAT)) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except FileNotFoundError:
        if readonly:
            return None
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink: {lock_path}") from exc
        if exc.errno in {errno.ENXIO, errno.EISDIR}:
            raise ValueError(f"{label} must be a regular file: {lock_path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must be a regular file (got non-regular entry): {lock_path}")
        return os.fdopen(fd, "r" if readonly else "r+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def assert_no_symlink_components(path: Path | str, *, label: str) -> Path:
    """Reject symlinks at `path` or any traversed component (allowing macOS /tmp, /var, /etc aliases)."""
    import os
    from pathlib import Path as _Path

    if isinstance(path, str) and not path.strip():
        raise ValueError(f"{label}: empty path")
    p = _Path(path)
    if p.is_absolute():
        parts = p.parts
        if not parts:
            raise ValueError(f"{label}: empty path")
        cur = _Path(parts[0])
        rel_parts = parts[1:]
    else:
        cwd = _Path(os.getcwd())
        cwd_parts = cwd.parts
        cur = _Path(cwd_parts[0])
        for part in cwd_parts[1:]:
            cur = cur / part
            if cur.is_symlink() and str(cur) not in _MACOS_SYSTEM_SYMLINKS:
                raise ValueError(f"{label} must not be or traverse a symlink: {cur}")
        rel_parts = p.parts

    for part in rel_parts:
        if part == ".":
            continue
        if part == "..":
            cur = cur / part
            continue
        cur = cur / part
        if cur.is_symlink() and str(cur) not in _MACOS_SYSTEM_SYMLINKS:
            raise ValueError(f"{label} must not be or traverse a symlink: {cur}")
    return cur.resolve()


def resolve_vault_secret_key(
    *,
    vault_dir: Path | str,
    key_env: str | None = None,
    key_file: Path | str | None = None,
    require_key: bool = True,
) -> bytes | None:
    """Resolve vault HMAC secret bytes from `key_env`, `key_file`, or `<vault_dir>/.vault.key`.

    NEVER embeds secret values in exceptions or logs.
    """
    import os

    if key_env is not None and key_file is not None:
        raise ValueError("Specify at most one of key_env or key_file for holdout vault authentication")
    if key_env is not None:
        env_name = str(key_env).strip()
        if not env_name:
            raise ValueError("holdout_vault.key_env must be a non-empty environment variable name")
        raw = os.environ.get(env_name)
        if raw is None or not raw:
            raise ValueError(f"Holdout vault key environment variable {env_name!r} is unset or empty")
        return raw.encode("utf-8")
    if key_file is not None:
        kf = assert_no_symlink_components(key_file, label="holdout_vault.key_file")
        if not _assert_regular_or_absent(kf, label="holdout_vault.key_file"):
            raise ValueError(f"Holdout vault key_file does not exist or is not a regular file: {kf}")
        data = _safe_read_bytes_no_follow(kf, label="holdout_vault.key_file")
        if not data:
            raise ValueError(f"Holdout vault key_file is empty: {kf}")
        return data
    vdir = assert_no_symlink_components(vault_dir, label="holdout_vault.vault_dir")
    default_key = vdir / ".vault.key"
    if _assert_regular_or_absent(default_key, label="Holdout vault key file"):
        data = _safe_read_bytes_no_follow(default_key, label="Holdout vault key file")
        if not data:
            raise ValueError(f"Holdout vault key file is empty: {default_key}")
        return data
    if require_key:
        raise ValueError(
            f"Missing holdout vault key at {default_key}; configure key_env or key_file or seal the vault first"
        )
    return None


class SealedHoldoutVault:
    """Flock-serialized, tamper-checked sealed holdout fixture store with exposure, anchor, and REUSE tracking.

    Keep `vault_dir` outside `repo_dir` and outside every variant's `add_dirs`.
    """

    def __init__(self, vault_dir: Path | str, *, secret_key: bytes | None = None) -> None:
        import os

        self.vault_dir = assert_no_symlink_components(vault_dir, label="holdout_vault.vault_dir")
        self.manifest_path = self.vault_dir / "vault_manifest.json"
        self._lock_path = self.vault_dir / "vault.lock"
        self._key_path = self.vault_dir / ".vault.key"
        self._readonly = False
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        for entry_p, lbl in (
            (self.manifest_path, "Holdout vault manifest"),
            (self._lock_path, "Holdout vault lock file"),
            (self._key_path, "Holdout vault key file"),
        ):
            _assert_regular_or_absent(entry_p, label=lbl)
        if secret_key is not None:
            self._key = secret_key
        elif _assert_regular_or_absent(self._key_path, label="Holdout vault key file"):
            self._key = _safe_read_bytes_no_follow(self._key_path, label="Holdout vault key file")
        else:
            self._key = os.urandom(32)
            _safe_write_bytes_no_follow(self._key_path, self._key, label="Holdout vault key file", mode=0o600)

    @classmethod
    def _open_readonly(cls, vault_dir: Path | str, *, secret_key: bytes | None = None) -> SealedHoldoutVault:
        """Open an existing vault strictly read-only (never creates directories, lock files, or keys)."""
        vdir = assert_no_symlink_components(vault_dir, label="holdout_vault.vault_dir")
        if not vdir.is_dir():
            raise ValueError(f"Holdout vault directory does not exist: {vdir}")
        inst = object.__new__(cls)
        inst.vault_dir = vdir
        inst.manifest_path = vdir / "vault_manifest.json"
        inst._lock_path = vdir / "vault.lock"
        inst._key_path = vdir / ".vault.key"
        inst._readonly = True
        for p, lbl in (
            (inst.manifest_path, "Holdout vault manifest"),
            (inst._lock_path, "Holdout vault lock file"),
            (inst._key_path, "Holdout vault key file"),
        ):
            _assert_regular_or_absent(p, label=lbl)
        inst._key = secret_key if secret_key is not None else b""
        return inst

    def _with_lock(self, fn: Any) -> Any:
        import fcntl

        if getattr(self, "_readonly", False):
            fh = _safe_open_lock_no_follow(self._lock_path, readonly=True, label="Holdout vault lock file")
            if fh is None:
                return fn()
            with fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                try:
                    return fn()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        fh = _safe_open_lock_no_follow(self._lock_path, readonly=False, label="Holdout vault lock file")
        assert fh is not None
        with fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _load_manifest_unlocked(self) -> dict[str, Any]:
        if not _assert_regular_or_absent(self.manifest_path, label="Holdout vault manifest"):
            return {
                "fixtures": {},
                "reuse_budget": {
                    "by_partition": {},
                    "total_queries_spent": 0,
                    "total_promotions_spent": 0,
                },
            }
        raw_bytes = _safe_read_bytes_no_follow(self.manifest_path, label="Holdout vault manifest")
        data = _strict_json_loads(
            raw_bytes.decode("utf-8"),
            source=str(self.manifest_path),
        )
        if not isinstance(data, dict):
            raise ValueError(f"Holdout vault manifest root must be a JSON object: {self.manifest_path}")
        fixtures = data.setdefault("fixtures", {})
        if not isinstance(fixtures, dict):
            raise ValueError("Holdout vault manifest 'fixtures' must be a JSON object")
        rb = data.setdefault("reuse_budget", {})
        if not isinstance(rb, dict):
            raise ValueError("Holdout vault manifest 'reuse_budget' must be a JSON object")
        by_part = rb.setdefault("by_partition", {})
        if not isinstance(by_part, dict):
            raise ValueError("Holdout vault manifest 'reuse_budget.by_partition' must be a JSON object")
        rb.setdefault("total_queries_spent", 0)
        if "total_promotions_spent" not in rb:
            rb["total_promotions_spent"] = sum(
                _validate_nonneg_int((rec or {}).get("promotions_spent", 0), "promotions_spent")
                for rec in by_part.values()
                if isinstance(rec, dict)
            )
        return data

    def verify_integrity(self) -> dict[str, Any]:
        """Fail-closed verification of vault structure, JSON schema, symlinks, and HMAC+SHA-256 of all fixtures."""
        import hashlib
        import hmac

        def _do() -> dict[str, Any]:
            vault_root = assert_no_symlink_components(self.vault_dir, label="holdout_vault.vault_dir")
            if not vault_root.is_dir():
                raise ValueError(f"Holdout vault directory does not exist: {vault_root}")
            for p, lbl in (
                (self.manifest_path, "Holdout vault manifest"),
                (self._lock_path, "Holdout vault lock file"),
                (self._key_path, "Holdout vault key file"),
            ):
                _assert_regular_or_absent(p, label=lbl)
            if not self.manifest_path.exists():
                return {"ok": True, "fixtures_verified": 0, "unexposed": 0, "exposed": 0}
            data = self._load_manifest_unlocked()
            rb = data.get("reuse_budget") or {}
            _validate_nonneg_int(rb.get("total_queries_spent", 0), "reuse_budget.total_queries_spent")
            _validate_nonneg_int(rb.get("total_promotions_spent", 0), "reuse_budget.total_promotions_spent")
            by_part = rb.get("by_partition") or {}
            for pname, prec in by_part.items():
                _validate_partition(pname)
                if not isinstance(prec, dict):
                    raise ValueError(f"reuse_budget.by_partition[{pname!r}] must be a JSON object")
                _validate_nonneg_int(prec.get("queries_spent", 0), f"reuse_budget[{pname!r}].queries_spent")
                _validate_nonneg_int(prec.get("promotions_spent", 0), f"reuse_budget[{pname!r}].promotions_spent")
                if "anchor_queries_spent" in prec:
                    _validate_nonneg_int(
                        prec["anchor_queries_spent"], f"reuse_budget[{pname!r}].anchor_queries_spent"
                    )
                if "anchor_promotions_spent" in prec:
                    _validate_nonneg_int(
                        prec["anchor_promotions_spent"], f"reuse_budget[{pname!r}].anchor_promotions_spent"
                    )
                if "generation" in prec:
                    _validate_nonneg_int(prec["generation"], f"reuse_budget[{pname!r}].generation")
                if "variance_invalidated" in prec and not isinstance(prec["variance_invalidated"], bool):
                    raise ValueError(f"reuse_budget[{pname!r}].variance_invalidated must be a bool")
                if "popoviciu_invalidated" in prec and not isinstance(prec["popoviciu_invalidated"], bool):
                    raise ValueError(f"reuse_budget[{pname!r}].popoviciu_invalidated must be a bool")
                if prec.get("max_observed_paired_variance") is not None:
                    _validate_nonneg_finite_float(
                        prec["max_observed_paired_variance"],
                        f"reuse_budget[{pname!r}].max_observed_paired_variance",
                    )
                if prec.get("hoeffding_fallback_cap") is not None:
                    _validate_nonneg_int(
                        prec["hoeffding_fallback_cap"], f"reuse_budget[{pname!r}].hoeffding_fallback_cap"
                    )

            fixtures = data.get("fixtures") or {}
            if fixtures and not self._key:
                raise ValueError("Missing holdout vault key for verifying sealed fixtures")
            unexp = 0
            exp = 0
            verified = 0
            for name, entry in sorted(fixtures.items()):
                if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in {".", ".."}:
                    raise ValueError(f"Corrupted holdout fixture name: {name!r}")
                if not isinstance(entry, dict):
                    raise ValueError(f"Corrupted holdout fixture metadata for {name!r}")
                sealed_path = self.vault_dir / f"{name}.sealed"
                if not _assert_regular_or_absent(sealed_path, label=f"Holdout sealed file {name!r}"):
                    raise ValueError(f"Missing sealed holdout payload file for {name!r}")
                if not sealed_path.resolve().is_relative_to(vault_root):
                    raise ValueError(f"Holdout sealed file escapes vault_dir: {name!r}")
                nonce_hex = entry.get("nonce_hex")
                expected_hmac = entry.get("hmac")
                plain_sha = entry.get("plain_sha256")
                if not isinstance(nonce_hex, str) or not isinstance(expected_hmac, str) or not isinstance(plain_sha, str):
                    raise ValueError(f"Corrupted holdout fixture integrity fields for {name!r}")
                try:
                    nonce = bytes.fromhex(nonce_hex)
                except ValueError as exc:
                    raise ValueError(f"Corrupted nonce_hex for holdout fixture {name!r}") from exc
                cipher = _safe_read_bytes_no_follow(sealed_path, label=f"Holdout sealed file {name!r}")
                calc_mac = hmac.new(
                    self._key, name.encode("utf-8") + b"\0" + nonce + cipher, hashlib.sha256
                ).hexdigest()
                if not hmac.compare_digest(calc_mac, expected_hmac):
                    raise ValueError(f"Holdout fixture {name!r} failed HMAC tamper check")
                plain = _xor_stream(cipher, self._key, nonce)
                if hashlib.sha256(plain).hexdigest() != plain_sha:
                    raise ValueError(f"Holdout fixture {name!r} failed SHA-256 integrity check")
                verified += 1
                if entry.get("exposed"):
                    exp += 1
                else:
                    unexp += 1
            return {
                "ok": True,
                "fixtures_verified": verified,
                "unexposed": unexp,
                "exposed": exp,
            }

        return self._with_lock(_do)

    def _save_manifest_unlocked(self, data: dict[str, Any]) -> None:
        if getattr(self, "_readonly", False):
            raise RuntimeError("Refusing to write vault manifest on a read-only vault handle")
        import json

        payload = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        _safe_write_bytes_no_follow(self.manifest_path, payload, label="Holdout vault manifest", mode=0o644)

    def seal(
        self,
        name: str,
        payload: bytes,
        *,
        partition: str = "holdout",
        body_group: str | None = None,
        cell_id: str | None = None,
        is_anchor: bool = False,
        release_version: str = "v1",
        retired: bool = False,
        allow_mixed_anchor_body_group: bool = False,
    ) -> dict[str, Any]:
        """Seal a holdout fixture with a fresh 16-byte nonce, HMAC + SHA-256, and capability-matrix metadata."""
        import hashlib
        import hmac
        import os

        from .beacons import utc_now_iso

        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Invalid fixture name: {name!r}")
        norm_part = _validate_partition(partition)
        if not isinstance(release_version, str) or not release_version.strip():
            raise ValueError("release_version must be a non-empty string")
        norm_release = release_version.strip()
        norm_cell = str(cell_id).strip() if cell_id is not None else ""
        norm_cell_val = norm_cell or None
        norm_group = str(body_group).strip() if body_group is not None else ""
        norm_group_val = norm_group or None

        if is_anchor and retired:
            raise ValueError(f"Immutable anchor fixture {name!r} cannot be sealed as retired")

        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            fixtures = manifest.setdefault("fixtures", {})
            prev_self = fixtures.get(name)
            plain_sha = hashlib.sha256(payload).hexdigest()

            # HARD IMMUTABILITY: verify BEFORE writing any ciphertext or mutating manifest.
            if prev_self and bool(prev_self.get("is_anchor")):
                if retired:
                    raise ValueError(f"Immutable anchor fixture {name!r} cannot be retired")
                if not is_anchor:
                    raise ValueError(f"Immutable anchor fixture {name!r} cannot clear is_anchor=True")
                if plain_sha != prev_self.get("plain_sha256"):
                    raise ValueError(
                        f"Immutable anchor fixture {name!r} cannot be overwritten with changed payload"
                    )
                if prev_self.get("cell_id") != norm_cell_val:
                    raise ValueError(
                        f"Immutable anchor fixture {name!r} cannot change cell_id "
                        f"({prev_self.get('cell_id')!r} -> {norm_cell_val!r})"
                    )
                if prev_self.get("partition") != norm_part:
                    raise ValueError(
                        f"Immutable anchor fixture {name!r} cannot change partition "
                        f"({prev_self.get('partition')!r} -> {norm_part!r})"
                    )
                if prev_self.get("release_version", "v1") != norm_release:
                    raise ValueError(
                        f"Immutable anchor fixture {name!r} cannot change release_version "
                        f"({prev_self.get('release_version', 'v1')!r} -> {norm_release!r})"
                    )
                if prev_self.get("body_group") != norm_group_val:
                    raise ValueError(
                        f"Immutable anchor fixture {name!r} cannot change body_group "
                        f"({prev_self.get('body_group')!r} -> {norm_group_val!r})"
                    )
                # Identical idempotent re-seal: preserve original ciphertext and timestamp untouched.
                return dict(prev_self)

            # Anchor body_group isolation guard: prevent non-anchor sibling failures from exposing anchors.
            if norm_group_val is not None and not allow_mixed_anchor_body_group:
                for other_name, other in fixtures.items():
                    if other_name == name or other.get("body_group") != norm_group_val:
                        continue
                    if bool(is_anchor) != bool(other.get("is_anchor")):
                        raise ValueError(
                            f"Refusing to mix anchor and non-anchor fixtures in body_group {norm_group_val!r} "
                            f"({name!r} vs {other_name!r}); pass allow_mixed_anchor_body_group=True to override"
                        )

            nonce = os.urandom(16)
            cipher = _xor_stream(payload, self._key, nonce)
            mac = hmac.new(self._key, name.encode("utf-8") + b"\0" + nonce + cipher, hashlib.sha256).hexdigest()
            sealed_path = self.vault_dir / f"{name}.sealed"
            _safe_write_bytes_no_follow(sealed_path, cipher, label=f"Holdout sealed file {name!r}", mode=0o600)

            # Inherit exposed=True if re-sealing an already-exposed fixture or adding to an exposed body_group.
            prev_dict = prev_self or {}
            inherited_exposed = bool(prev_dict.get("exposed")) or (
                norm_group_val is not None
                and any(
                    f.get("body_group") == norm_group_val and f.get("exposed")
                    for f in fixtures.values()
                )
            )
            now = utc_now_iso()
            entry: dict[str, Any] = {
                "name": name,
                "partition": norm_part,
                "body_group": norm_group_val,
                "cell_id": norm_cell_val,
                "is_anchor": bool(is_anchor),
                "release_version": norm_release,
                "retired": bool(retired),
                "nonce_hex": nonce.hex(),
                "plain_sha256": plain_sha,
                "hmac": mac,
                "exposed": inherited_exposed,
                "sealed_at": now,
            }
            if is_anchor:
                entry["anchor_queried_since_seal"] = False
            if retired:
                entry["retired_at"] = now
            fixtures[name] = entry
            self._save_manifest_unlocked(manifest)
            return dict(entry)

        return self._with_lock(_do)

    def unseal(self, name: str) -> bytes:
        """Verify HMAC + SHA-256 tamper integrity and return plaintext bytes."""
        import hashlib
        import hmac

        def _do() -> bytes:
            manifest = self._load_manifest_unlocked()
            entry = manifest.get("fixtures", {}).get(name)
            if not entry:
                raise KeyError(f"Unknown holdout fixture: {name}")
            nonce = bytes.fromhex(str(entry["nonce_hex"]))
            sealed_path = self.vault_dir / f"{name}.sealed"
            if not _assert_regular_or_absent(sealed_path, label=f"Holdout sealed file {name!r}"):
                raise FileNotFoundError(f"Missing sealed holdout payload file: {sealed_path}")
            cipher = _safe_read_bytes_no_follow(sealed_path, label=f"Holdout sealed file {name!r}")
            expected_mac = hmac.new(
                self._key, name.encode("utf-8") + b"\0" + nonce + cipher, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(expected_mac, str(entry["hmac"])):
                raise ValueError(f"Holdout fixture {name!r} failed HMAC tamper check")
            plain = _xor_stream(cipher, self._key, nonce)
            if hashlib.sha256(plain).hexdigest() != entry["plain_sha256"]:
                raise ValueError(f"Holdout fixture {name!r} failed SHA-256 integrity check")
            return plain

        return self._with_lock(_do)

    def retire(self, name: str, *, reason: str = "") -> dict[str, Any]:
        """Retire a non-anchor evolving fixture. Raises ValueError on immutable anchors."""
        from .beacons import utc_now_iso

        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            entry = manifest.get("fixtures", {}).get(name)
            if not entry:
                raise KeyError(f"Unknown holdout fixture: {name}")
            if bool(entry.get("is_anchor")):
                raise ValueError(f"Immutable anchor fixture {name!r} cannot be retired")
            if not entry.get("retired"):
                entry["retired"] = True
                entry["retired_at"] = utc_now_iso()
                if reason.strip():
                    entry["retired_reason"] = reason.strip()
                self._save_manifest_unlocked(manifest)
            return dict(entry)

        return self._with_lock(_do)

    def mark_exposed(self, name: str) -> list[str]:
        """Permanently tag `name` and every sibling sharing its `body_group` as `exposed`.

        Returns the sorted list of all fixture names newly marked exposed.
        """
        from .beacons import utc_now_iso

        def _do() -> list[str]:
            manifest = self._load_manifest_unlocked()
            fixtures = manifest.get("fixtures", {})
            target = fixtures.get(name)
            if not target:
                return []
            ts = utc_now_iso()
            group = target.get("body_group")
            newly: list[str] = []
            for fname, entry in sorted(fixtures.items()):
                if fname == name or (group and entry.get("body_group") == group):
                    if not entry.get("exposed"):
                        entry["exposed"] = True
                        entry["exposed_at"] = ts
                        entry["exposed_via"] = name
                        newly.append(fname)
            if newly:
                self._save_manifest_unlocked(manifest)
            return newly

        return self._with_lock(_do)

    def exposure_tallies(self, *, include_matrix_counts: bool = False) -> dict[str, Any]:
        """Return unexposed vs. exposed fixture counts globally and per partition.

        By default `by_partition[part]` is strictly `{"unexposed": int, "exposed": int}`;
        pass `include_matrix_counts=True` to include `anchors` and `retired` counts.
        """
        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            by_part: dict[str, dict[str, int]] = {}
            unexp = 0
            exp = 0
            anchors = 0
            retired = 0
            for entry in manifest.get("fixtures", {}).values():
                part = str(entry.get("partition") or "holdout")
                if include_matrix_counts:
                    bucket = by_part.setdefault(
                        part, {"unexposed": 0, "exposed": 0, "anchors": 0, "retired": 0}
                    )
                    if entry.get("is_anchor"):
                        anchors += 1
                        bucket["anchors"] += 1
                    if entry.get("retired"):
                        retired += 1
                        bucket["retired"] += 1
                else:
                    bucket = by_part.setdefault(part, {"unexposed": 0, "exposed": 0})
                if entry.get("exposed"):
                    exp += 1
                    bucket["exposed"] += 1
                else:
                    unexp += 1
                    bucket["unexposed"] += 1
            out: dict[str, Any] = {"unexposed": unexp, "exposed": exp, "by_partition": by_part}
            if include_matrix_counts:
                out["anchors"] = anchors
                out["retired"] = retired
            return out

        return self._with_lock(_do)

    def unexposed_fixtures(
        self,
        *,
        partition: str | None = None,
        anchors_only: bool = False,
        include_retired: bool = False,
        cell_id: str | None = None,
    ) -> list[str]:
        norm_part = _validate_partition(partition) if partition is not None else None
        norm_cell = cell_id.strip() if isinstance(cell_id, str) else cell_id

        def _do() -> list[str]:
            manifest = self._load_manifest_unlocked()
            out: list[str] = []
            for name, entry in sorted(manifest.get("fixtures", {}).items()):
                if entry.get("exposed"):
                    continue
                if not include_retired and entry.get("retired"):
                    continue
                if norm_part is not None and entry.get("partition") != norm_part:
                    continue
                if norm_cell is not None and entry.get("cell_id") != norm_cell:
                    continue
                if anchors_only and not entry.get("is_anchor"):
                    continue
                out.append(name)
            return out

        return self._with_lock(_do)

    def rotate_partition(
        self,
        partition: str,
        *,
        new_release_version: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Rotate evolving fixtures in `partition` to a new generation while preserving anchor exposure.

        Under the vault flock:
        - Retires all active non-anchor (`is_anchor=False`) fixtures in `partition`.
        - Marks immutable anchors (`is_anchor=True`) in `partition` that were present while queries
          were spent as `anchor_previously_queried=True` so they are NEVER counted as fresh i.i.d.
          items toward `certified_budget.n_items` after rotation.
        - Preserves cumulative `anchor_queries_spent` and `anchor_promotions_spent`.
        - Increments partition `generation`, sets `release_version = new_release_version`, and resets
          evolving-generation `queries_spent`, `promotions_spent`, and variance-invalidation latches.
        """
        from .beacons import utc_now_iso

        part = _validate_partition(partition)
        if not isinstance(new_release_version, str) or not new_release_version.strip():
            raise ValueError("new_release_version must be a non-empty string")
        norm_release = new_release_version.strip()
        if not isinstance(reason, str):
            raise ValueError(f"reason must be a string, got {type(reason).__name__}")
        clean_reason = reason.strip()

        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            fixtures = manifest.setdefault("fixtures", {})
            rb = manifest.setdefault(
                "reuse_budget",
                {"by_partition": {}, "total_queries_spent": 0, "total_promotions_spent": 0},
            )
            by_part = rb.setdefault("by_partition", {})
            rec = by_part.setdefault(
                part,
                {
                    "queries_spent": 0,
                    "promotions_spent": 0,
                    "last_query_at": None,
                    "history_count": 0,
                },
            )
            now = utc_now_iso()
            prev_q = _validate_nonneg_int(rec.get("queries_spent", 0), "queries_spent")
            prev_p = _validate_nonneg_int(rec.get("promotions_spent", 0), "promotions_spent")
            prev_gen = _validate_nonneg_int(rec.get("generation", 0), "generation")

            retired_names: list[str] = []
            preserved_anchors: list[str] = []
            queried_anchors: list[str] = []

            queried_in_this_gen = False
            for fname, entry in sorted(fixtures.items()):
                if str(entry.get("partition") or "holdout") != part:
                    continue
                if bool(entry.get("is_anchor")):
                    preserved_anchors.append(fname)
                    was_queried_in_gen = (
                        bool(entry.get("anchor_queried_since_seal"))
                        if "anchor_queried_since_seal" in entry
                        else (prev_q > 0)
                    )
                    if was_queried_in_gen:
                        queried_in_this_gen = True
                        entry["anchor_previously_queried"] = True
                        entry["anchor_last_queried_generation"] = prev_gen
                        entry["anchor_queried_since_seal"] = False
                        queried_anchors.append(fname)
                    elif bool(entry.get("anchor_previously_queried")):
                        queried_anchors.append(fname)
                else:
                    if not entry.get("retired"):
                        entry["retired"] = True
                        entry["retired_at"] = now
                        entry["retired_reason"] = (
                            clean_reason or f"rotated to {norm_release} (gen {prev_gen + 1})"
                        )
                        retired_names.append(fname)

            cur_anc_q = _validate_nonneg_int(rec.get("anchor_queries_spent", 0), "anchor_queries_spent")
            cur_anc_p = _validate_nonneg_int(rec.get("anchor_promotions_spent", 0), "anchor_promotions_spent")
            if queried_in_this_gen and cur_anc_q < prev_q:
                cur_anc_q = prev_q
            if queried_in_this_gen and cur_anc_p < prev_p:
                cur_anc_p = prev_p

            new_gen = prev_gen + 1
            rec["generation"] = new_gen
            rec["release_version"] = norm_release
            rec["rotated_at"] = now
            rec["queries_spent"] = 0
            rec["promotions_spent"] = 0
            rec["anchor_queries_spent"] = cur_anc_q
            rec["anchor_promotions_spent"] = cur_anc_p
            rec["variance_invalidated"] = False
            rec["popoviciu_invalidated"] = False
            rec["max_observed_paired_variance"] = None
            rec["hoeffding_fallback_cap"] = None
            if clean_reason:
                rec["last_rotation_reason"] = clean_reason[:200]

            self._save_manifest_unlocked(manifest)
            return {
                "partition": part,
                "generation": new_gen,
                "release_version": norm_release,
                "rotated_at": now,
                "retired_fixtures": retired_names,
                "retired_count": len(retired_names),
                "preserved_anchors": preserved_anchors,
                "previously_queried_anchors": queried_anchors,
                "queries_spent": 0,
                "promotions_spent": 0,
                "anchor_queries_spent": cur_anc_q,
                "anchor_promotions_spent": cur_anc_p,
                "previous_queries_spent": prev_q,
                "previous_promotions_spent": prev_p,
            }

        return self._with_lock(_do)

    @staticmethod
    def _partition_fixture_counts(
        fixtures: dict[str, Any],
        part_name: str,
    ) -> tuple[int, int, int, int, int]:
        """Return `(total_in_part, active_unexposed, fresh_unexposed, active_anchors, unexposed_anchors)`."""
        total_in_part = 0
        active_unexposed = 0
        fresh_unexposed = 0
        active_anchors = 0
        unexposed_anchors = 0
        for e in fixtures.values():
            if not isinstance(e, dict):
                continue
            if str(e.get("partition") or "holdout") != part_name:
                continue
            total_in_part += 1
            if e.get("retired"):
                continue
            is_anc = bool(e.get("is_anchor"))
            is_unexp = not bool(e.get("exposed"))
            if is_anc:
                active_anchors += 1
                if is_unexp:
                    unexposed_anchors += 1
            if is_unexp:
                active_unexposed += 1
                if not (is_anc and bool(e.get("anchor_previously_queried"))):
                    fresh_unexposed += 1
        return total_in_part, active_unexposed, fresh_unexposed, active_anchors, unexposed_anchors

    @staticmethod
    def _partition_variance_state(
        rec: dict[str, Any],
        *,
        certified_budget: CertifiedReuseBudget | None,
        obs_var: float | None,
    ) -> tuple[bool, bool, float | None, int | None, str | None]:
        """Combine persisted partition variance latches with optional `obs_var` for `certified_budget`.

        Returns `(var_violated, popoviciu_violated, eff_obs_var, eff_hoeff_cap, warn_msg)`.
        """
        persisted_var_inv = bool(rec.get("variance_invalidated", False))
        persisted_pop_inv = bool(rec.get("popoviciu_invalidated", False))
        persisted_max_var_raw = rec.get("max_observed_paired_variance")
        persisted_max_var = (
            _validate_nonneg_finite_float(persisted_max_var_raw, "max_observed_paired_variance")
            if persisted_max_var_raw is not None
            else None
        )
        persisted_hoeff_raw = rec.get("hoeffding_fallback_cap")
        persisted_hoeff = (
            _validate_nonneg_int(persisted_hoeff_raw, "hoeffding_fallback_cap")
            if persisted_hoeff_raw is not None
            else None
        )

        eff_obs_var = obs_var
        if persisted_max_var is not None:
            eff_obs_var = persisted_max_var if eff_obs_var is None else max(eff_obs_var, persisted_max_var)

        if certified_budget is None:
            pop_violated = persisted_pop_inv
            var_violated = persisted_pop_inv or persisted_var_inv
            hoeff_cap: int | None = None if pop_violated else persisted_hoeff
            warn_msg: str | None = None
            if pop_violated:
                var_label = f" ({eff_obs_var:.6g})" if eff_obs_var is not None else " (latched)"
                warn_msg = (
                    f"VARIANCE CEILING INVALIDATION ALARM: persisted Popoviciu invalidation latch is active "
                    f"(observed_paired_variance{var_label}); both variance-dependent and Hoeffding bounds are "
                    f"invalidated until holdout rotation"
                )
            elif var_violated:
                var_label = f" ({eff_obs_var:.6g})" if eff_obs_var is not None else " (latched)"
                cap_label = f"T*={hoeff_cap}" if hoeff_cap is not None else "unbounded"
                warn_msg = (
                    f"VARIANCE CEILING INVALIDATION ALARM: persisted variance-invalidation latch is active "
                    f"(observed_paired_variance{var_label}); enforcing latched Hoeffding fallback cap "
                    f"({cap_label}) until holdout rotation"
                )
            return var_violated, pop_violated, eff_obs_var, hoeff_cap, warn_msg

        v_popoviciu = (certified_budget.score_range / 2.0) ** 2
        pop_violated = persisted_pop_inv or (eff_obs_var is not None and eff_obs_var > v_popoviciu)
        var_violated = (
            pop_violated
            or persisted_var_inv
            or (
                eff_obs_var is not None
                and certified_budget.paired_variance is not None
                and eff_obs_var > certified_budget.paired_variance
            )
        )

        hoeff_cap = None if pop_violated else certified_budget.certified_max_queries_hoeffding
        if var_violated and not pop_violated and persisted_hoeff is not None:
            hoeff_cap = persisted_hoeff if hoeff_cap is None else min(hoeff_cap, persisted_hoeff)

        warn_msg: str | None = None
        if pop_violated:
            var_label = f" ({eff_obs_var:.6g})" if eff_obs_var is not None else " (latched)"
            extra_pv = (
                f" (and a priori paired_variance={certified_budget.paired_variance:.6g})"
                if certified_budget.paired_variance is not None
                else ""
            )
            warn_msg = (
                f"VARIANCE CEILING INVALIDATION ALARM: observed_paired_variance{var_label} "
                f"exceeds Popoviciu maximum (score_range/2)^2 ({v_popoviciu:.6g}){extra_pv}; "
                f"score_range={certified_budget.score_range} is INVALIDATED — both variance-dependent "
                f"and Hoeffding bounds are invalid (verify score_range or rotate holdout)"
            )
        elif var_violated:
            var_label = f" ({eff_obs_var:.6g})" if eff_obs_var is not None else " (latched)"
            pv_label = (
                f" ({certified_budget.paired_variance:.6g})"
                if certified_budget.paired_variance is not None
                else ""
            )
            warn_msg = (
                f"VARIANCE CEILING INVALIDATION ALARM: observed_paired_variance{var_label} "
                f"exceeds a priori paired_variance ceiling{pv_label}; "
                f"variance-dependent certified budget is INVALIDATED — fall back to variance-free "
                f"Hoeffding cap (T*={hoeff_cap}) or rotate holdout"
            )
        return var_violated, pop_violated, eff_obs_var, hoeff_cap, warn_msg

    def record_promotion_query(
        self,
        partition: str = "holdout",
        delta_queries: int = 1,
        *,
        promoted: bool = False,
        delta_promotions: int | None = None,
        note: str | None = None,
        max_queries: int | None = None,
        max_promotions: int | None = None,
        global_max_queries: int | None = None,
        global_max_promotions: int | None = None,
        certified_budget: CertifiedReuseBudget | None = None,
        protocol: str | None = None,
        observed_paired_variance: float | None = None,
        enforce_partition_size: bool | None = None,
    ) -> dict[str, Any]:
        """Record adaptive reuse queries (and optional promotions) against a holdout partition (REUSE / Dwork et al.).

        When `certified_budget`, `max_queries`, `max_promotions`, `global_max_queries`, or
        `global_max_promotions` is passed, atomically enforces per-partition and global hard-halt
        limits under the vault flock BEFORE mutating query counters (raising
        `ReuseBudgetExhaustedError` fail-closed if the query would violate any cap).

        When `observed_paired_variance` invalidates `certified_budget.paired_variance` or exceeds the
        Popoviciu ceiling `(score_range/2)^2`, persistently latches `variance_invalidated=True`
        (and `max_observed_paired_variance` / `hoeffding_fallback_cap`) in `vault_manifest.json` under
        flock so all subsequent calls enforce the Hoeffding fallback cap (or immediate HALT on Popoviciu).
        """
        from .beacons import utc_now_iso

        part = _validate_partition(partition)
        dq = _validate_positive_int(delta_queries, "delta_queries")
        if not isinstance(promoted, bool):
            raise ValueError(f"promoted must be a bool, got {promoted!r}")
        if enforce_partition_size is not None and not isinstance(enforce_partition_size, bool):
            raise ValueError(f"enforce_partition_size must be a bool or None, got {enforce_partition_size!r}")
        if delta_promotions is None:
            dp = 1 if promoted else 0
        else:
            dp = _validate_nonneg_int(delta_promotions, "delta_promotions")
            if promoted and dp == 0:
                raise ValueError("promoted=True contradicts delta_promotions=0")
            if dp > dq:
                raise ValueError(f"delta_promotions ({dp}) cannot exceed delta_queries ({dq})")

        if certified_budget is not None and not isinstance(certified_budget, CertifiedReuseBudget):
            raise ValueError(
                f"certified_budget must be a CertifiedReuseBudget or None, got {type(certified_budget).__name__}"
            )
        if protocol is not None:
            if not isinstance(protocol, str) or protocol not in _VALID_PROTOCOLS:
                raise ValueError(f"protocol must be one of {sorted(_VALID_PROTOCOLS)}, got {protocol!r}")
            if certified_budget is not None and protocol != certified_budget.protocol:
                raise ValueError(
                    f"protocol {protocol!r} contradicts certified_budget.protocol {certified_budget.protocol!r}"
                )
        if observed_paired_variance is not None and certified_budget is None:
            raise ValueError("observed_paired_variance requires certified_budget")
        obs_var = (
            _validate_nonneg_finite_float(observed_paired_variance, "observed_paired_variance")
            if observed_paired_variance is not None
            else None
        )

        explicit_cap = _validate_positive_int(max_queries, "max_queries") if max_queries is not None else None
        eff_protocol = certified_budget.protocol if certified_budget is not None else (protocol or "halt_on_k")
        if max_promotions is not None:
            if eff_protocol == "continue_after_k":
                explicit_promo_cap: int | None = _validate_nonneg_int(max_promotions, "max_promotions")
            else:
                explicit_promo_cap = _validate_positive_int(max_promotions, "max_promotions")
        else:
            explicit_promo_cap = None

        global_cap = (
            _validate_positive_int(global_max_queries, "global_max_queries")
            if global_max_queries is not None
            else None
        )
        if global_max_promotions is not None:
            if eff_protocol == "continue_after_k":
                global_promo_cap: int | None = _validate_nonneg_int(
                    global_max_promotions, "global_max_promotions"
                )
            else:
                global_promo_cap = _validate_positive_int(global_max_promotions, "global_max_promotions")
        else:
            global_promo_cap = None

        base_eff_cap: int | None = explicit_cap
        eff_promo_cap: int | None = explicit_promo_cap
        if certified_budget is not None:
            base_eff_cap = (
                certified_budget.certified_max_queries
                if base_eff_cap is None
                else min(base_eff_cap, certified_budget.certified_max_queries)
            )
            eff_promo_cap = (
                certified_budget.max_promotions
                if eff_promo_cap is None
                else min(eff_promo_cap, certified_budget.max_promotions)
            )

        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            fixtures = manifest.get("fixtures") or {}
            rb = manifest.setdefault(
                "reuse_budget",
                {"by_partition": {}, "total_queries_spent": 0, "total_promotions_spent": 0},
            )
            by_part = rb.setdefault("by_partition", {})
            rec = by_part.setdefault(
                part,
                {
                    "queries_spent": 0,
                    "promotions_spent": 0,
                    "last_query_at": None,
                    "history_count": 0,
                },
            )
            cur_q = _validate_nonneg_int(rec.get("queries_spent", 0), "queries_spent")
            cur_p = _validate_nonneg_int(rec.get("promotions_spent", 0), "promotions_spent")
            cur_total_q = _validate_nonneg_int(rb.get("total_queries_spent", 0), "total_queries_spent")
            cur_total_p = _validate_nonneg_int(rb.get("total_promotions_spent", 0), "total_promotions_spent")

            # Persistently latch variance / Popoviciu invalidation under flock BEFORE checking query caps.
            eff_cap = base_eff_cap
            latched_dirty = False
            v_pop: float | None = None
            if certified_budget is not None:
                v_pop = (certified_budget.score_range / 2.0) ** 2
                if obs_var is not None:
                    prev_max_v = rec.get("max_observed_paired_variance")
                    if prev_max_v is None or obs_var > float(prev_max_v):
                        rec["max_observed_paired_variance"] = obs_var
                        latched_dirty = True
                    if obs_var > v_pop:
                        rec["variance_invalidated"] = True
                        rec["popoviciu_invalidated"] = True
                        rec["hoeffding_fallback_cap"] = None
                        latched_dirty = True
                    elif (
                        not bool(rec.get("popoviciu_invalidated"))
                        and certified_budget.paired_variance is not None
                        and obs_var > certified_budget.paired_variance
                    ):
                        rec["variance_invalidated"] = True
                        hc = certified_budget.certified_max_queries_hoeffding
                        prev_hc = rec.get("hoeffding_fallback_cap")
                        if hc is not None:
                            rec["hoeffding_fallback_cap"] = hc if prev_hc is None else min(int(prev_hc), hc)
                        latched_dirty = True

                if latched_dirty:
                    self._save_manifest_unlocked(manifest)

            var_violated, pop_violated, eff_obs_v, eff_hoeff_cap, _var_msg = self._partition_variance_state(
                rec, certified_budget=certified_budget, obs_var=obs_var
            )
            if pop_violated:
                val_s = f"({eff_obs_v:.6g}) " if eff_obs_v is not None else "(latched) "
                if certified_budget is not None and v_pop is not None:
                    raise ReuseBudgetExhaustedError(
                        f"Hard-halt: observed_paired_variance {val_s}exceeds Popoviciu maximum "
                        f"(score_range/2)^2 ({v_pop:.6g}); score_range={certified_budget.score_range} invalidated"
                    )
                raise ReuseBudgetExhaustedError(
                    f"Hard-halt: partition {part!r} has a persisted Popoviciu invalidation latch "
                    f"{val_s}— rotate holdout before recording further queries"
                )
            if var_violated and eff_hoeff_cap is not None:
                eff_cap = eff_hoeff_cap if eff_cap is None else min(eff_cap, eff_hoeff_cap)

            if certified_budget is not None:
                # Shrinking-n fail-closed guard when partition has sealed fixtures (or enforce_partition_size=True).
                total_in_part, _act_unexp, fresh_unexp, _anc_cnt, _unexp_anc = self._partition_fixture_counts(
                    fixtures, part
                )
                eff_enforce_size = (total_in_part > 0) if enforce_partition_size is None else enforce_partition_size
                if eff_enforce_size and fresh_unexp < certified_budget.n_items:
                    raise ReuseBudgetExhaustedError(
                        f"Hard-halt: partition {part!r} active unexposed fresh fixture pool shrunk below "
                        f"certified_budget.n_items ({fresh_unexp} < {certified_budget.n_items}); "
                        f"re-certify or replenish evolving fixtures"
                    )

            # Optional atomic pre-write per-partition and global hard-halt enforcement.
            if eff_promo_cap is not None:
                if eff_protocol == "halt_on_k" and cur_p >= eff_promo_cap:
                    raise ReuseBudgetExhaustedError(
                        f"Hard-halt: partition {part!r} already exhausted promotion cap "
                        f"({cur_p}/{eff_promo_cap} promotions under halt_on_k); no further queries allowed"
                    )
                if cur_p + dp > eff_promo_cap:
                    raise ReuseBudgetExhaustedError(
                        f"Hard-halt: recording {dp} promotion(s) on partition {part!r} would exceed "
                        f"max_promotions ({cur_p} + {dp} > {eff_promo_cap})"
                    )
            if eff_cap is not None and (cur_q + dq > eff_cap):
                raise ReuseBudgetExhaustedError(
                    f"Hard-halt: recording {dq} query(ies) on partition {part!r} would exceed "
                    f"max_queries ({cur_q} + {dq} > {eff_cap})"
                )
            if global_promo_cap is not None:
                if eff_protocol == "halt_on_k" and cur_total_p >= global_promo_cap:
                    raise ReuseBudgetExhaustedError(
                        f"Hard-halt: global promotion cap already exhausted "
                        f"({cur_total_p}/{global_promo_cap} promotions under halt_on_k); no further queries allowed"
                    )
                if cur_total_p + dp > global_promo_cap:
                    raise ReuseBudgetExhaustedError(
                        f"Hard-halt: recording {dp} promotion(s) would exceed "
                        f"global_max_promotions ({cur_total_p} + {dp} > {global_promo_cap})"
                    )
            if global_cap is not None and (cur_total_q + dq > global_cap):
                raise ReuseBudgetExhaustedError(
                    f"Hard-halt: recording {dq} query(ies) would exceed "
                    f"global_max_queries ({cur_total_q} + {dq} > {global_cap})"
                )

            _tot_p, active_unexposed, fresh_unexposed, anchor_count, unexposed_anchor_count = (
                self._partition_fixture_counts(fixtures, part)
            )
            now = utc_now_iso()
            rec["queries_spent"] = cur_q + dq
            rec["promotions_spent"] = cur_p + dp
            if anchor_count > 0:
                cur_anc_q = _validate_nonneg_int(rec.get("anchor_queries_spent", 0), "anchor_queries_spent")
                cur_anc_p = _validate_nonneg_int(rec.get("anchor_promotions_spent", 0), "anchor_promotions_spent")
                rec["anchor_queries_spent"] = cur_anc_q + dq
                rec["anchor_promotions_spent"] = cur_anc_p + dp
                for f_entry in fixtures.values():
                    if (
                        isinstance(f_entry, dict)
                        and str(f_entry.get("partition") or "holdout") == part
                        and bool(f_entry.get("is_anchor"))
                        and not bool(f_entry.get("retired"))
                    ):
                        f_entry["anchor_queried_since_seal"] = True
            rec["last_query_at"] = now
            if dp > 0:
                rec["last_promotion_at"] = now
            rec["history_count"] = int(rec.get("history_count", 0)) + 1
            if note:
                rec["last_note"] = str(note).strip()[:200]
            rb["total_queries_spent"] = cur_total_q + dq
            rb["total_promotions_spent"] = cur_total_p + dp
            self._save_manifest_unlocked(manifest)

            return {
                "partition": part,
                "queries_spent": rec["queries_spent"],
                "total_queries_spent": rb["total_queries_spent"],
                "promotions_spent": rec["promotions_spent"],
                "total_promotions_spent": rb["total_promotions_spent"],
                "anchor_queries_spent": int(rec.get("anchor_queries_spent", 0)),
                "anchor_promotions_spent": int(rec.get("anchor_promotions_spent", 0)),
                "generation": int(rec.get("generation", 0)),
                "variance_invalidated": bool(rec.get("variance_invalidated", False)),
                "active_unexposed_fixtures": active_unexposed,
                "fresh_unexposed_fixtures": fresh_unexposed,
                "active_anchor_fixtures": anchor_count,
                "active_unexposed_anchor_fixtures": unexposed_anchor_count,
                "last_query_at": now,
            }

        return self._with_lock(_do)

    def reuse_budget_status(
        self,
        max_queries: int | None = None,
        *,
        partition: str | None = None,
        global_max_queries: int | None = None,
        max_promotions: int | None = None,
        global_max_promotions: int | None = None,
        certified_budget: CertifiedReuseBudget | None = None,
        protocol: str | None = None,
        observed_paired_variance: float | None = None,
        warn_ratio: float = 0.80,
        warn_fraction: float | None = None,
        enforce_partition_size: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate adaptive reuse budget saturation per partition (with optional certified budget & promotion hard-halt).

        Preserves 100% exact backward compatibility with legacy `reuse_budget_status(max_queries=...)` calls.
        """
        if certified_budget is not None and not isinstance(certified_budget, CertifiedReuseBudget):
            raise ValueError(
                f"certified_budget must be a CertifiedReuseBudget or None, got {type(certified_budget).__name__}"
            )
        if enforce_partition_size is not None and not isinstance(enforce_partition_size, bool):
            raise ValueError(f"enforce_partition_size must be a bool or None, got {enforce_partition_size!r}")
        if protocol is not None:
            if not isinstance(protocol, str) or protocol not in _VALID_PROTOCOLS:
                raise ValueError(f"protocol must be one of {sorted(_VALID_PROTOCOLS)}, got {protocol!r}")
            if certified_budget is not None and protocol != certified_budget.protocol:
                raise ValueError(
                    f"protocol {protocol!r} contradicts certified_budget.protocol {certified_budget.protocol!r}"
                )
        if max_queries is None and certified_budget is None:
            raise ValueError("Either max_queries or certified_budget must be provided")
        if observed_paired_variance is not None and certified_budget is None:
            raise ValueError("observed_paired_variance requires certified_budget")

        explicit_cap = _validate_positive_int(max_queries, "max_queries") if max_queries is not None else None
        if certified_budget is not None:
            cap = (
                certified_budget.certified_max_queries
                if explicit_cap is None
                else min(explicit_cap, certified_budget.certified_max_queries)
            )
            eff_protocol = certified_budget.protocol
        else:
            assert explicit_cap is not None
            cap = explicit_cap
            eff_protocol = protocol or "halt_on_k"

        global_cap = (
            _validate_positive_int(global_max_queries, "global_max_queries")
            if global_max_queries is not None
            else None
        )

        if max_promotions is not None:
            if eff_protocol == "continue_after_k":
                explicit_promo_cap: int | None = _validate_nonneg_int(max_promotions, "max_promotions")
            else:
                explicit_promo_cap = _validate_positive_int(max_promotions, "max_promotions")
        else:
            explicit_promo_cap = None

        if certified_budget is not None:
            promo_cap: int | None = (
                certified_budget.max_promotions
                if explicit_promo_cap is None
                else min(explicit_promo_cap, certified_budget.max_promotions)
            )
        else:
            promo_cap = explicit_promo_cap

        if global_max_promotions is not None:
            if eff_protocol == "continue_after_k":
                global_promo_cap: int | None = _validate_nonneg_int(
                    global_max_promotions, "global_max_promotions"
                )
            else:
                global_promo_cap = _validate_positive_int(global_max_promotions, "global_max_promotions")
        else:
            global_promo_cap = None

        obs_var = (
            _validate_nonneg_finite_float(observed_paired_variance, "observed_paired_variance")
            if observed_paired_variance is not None
            else None
        )

        raw_warn = warn_fraction if warn_fraction is not None else warn_ratio
        warn_name = "warn_fraction" if warn_fraction is not None else "warn_ratio"
        if isinstance(raw_warn, bool):
            raise ValueError(f"{warn_name} must be a float in (0, 1], not bool")
        wf = float(raw_warn)
        if not math.isfinite(wf) or wf <= 0.0 or wf > 1.0:
            raise ValueError(f"{warn_name} must be in (0, 1], got {raw_warn!r}")
        norm_part = _validate_partition(partition) if partition is not None else None

        # Precompute call-level certified-budget alarms: ALWAYS check Popoviciu (score_range) BEFORE paired_variance!
        channel_alarm = bool(certified_budget.channel_leakage_alarm) if certified_budget is not None else False
        channel_warn_msg = certified_budget.channel_leakage_warning if certified_budget is not None else None
        call_var_violated, call_pop_violated, _call_obs_v, call_hoeff_cap, call_var_warn_msg = (
            self._partition_variance_state({}, certified_budget=certified_budget, obs_var=obs_var)
        )

        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            rb = manifest.get("reuse_budget") or {}
            by_part_raw = rb.get("by_partition") or {}
            fixtures = manifest.get("fixtures") or {}

            def _eval_bucket(
                part_name: str,
                spent: int,
                promos_spent: int,
                part_rec: dict[str, Any],
            ) -> dict[str, Any]:
                total_in_part, unexp, fresh_unexp, anchors, unexp_anchors = self._partition_fixture_counts(
                    fixtures, part_name
                )
                b_var_violated, b_pop_violated, _b_obs_v, b_hoeff_cap, b_var_warn_msg = (
                    self._partition_variance_state(
                        part_rec, certified_budget=certified_budget, obs_var=obs_var
                    )
                )
                b_hoeff_relevant = (
                    b_var_violated and not b_pop_violated and b_hoeff_cap is not None
                )
                eff_cap_b = min(cap, b_hoeff_cap) if b_hoeff_relevant and b_hoeff_cap is not None else cap

                eff_enforce_size = (total_in_part > 0) if enforce_partition_size is None else enforce_partition_size
                partition_size_shrunk = bool(
                    certified_budget is not None
                    and eff_enforce_size
                    and fresh_unexp < certified_budget.n_items
                )

                if cap == 0:
                    util = 1.0
                    q_exhausted = True
                    q_exceeded = spent > 0
                    q_warning = True
                else:
                    util = _int_ratio_float(spent, cap)
                    q_exhausted = spent >= cap
                    q_exceeded = spent > cap
                    q_warning = util >= wf

                if promo_cap is not None:
                    if promo_cap == 0:
                        p_exhausted = True
                        p_exceeded = promos_spent > 0
                        p_warning = True
                        rem_promos: int | None = 0
                    else:
                        p_exhausted = promos_spent >= promo_cap
                        p_exceeded = promos_spent > promo_cap
                        p_warning = _int_ratio_float(promos_spent, promo_cap) >= wf
                        rem_promos = max(0, promo_cap - promos_spent)
                else:
                    p_exhausted = False
                    p_exceeded = False
                    p_warning = False
                    rem_promos = None

                hoeff_exhausted = bool(
                    b_hoeff_relevant and b_hoeff_cap is not None and spent >= b_hoeff_cap
                )
                halt_on_promo = p_exhausted
                exhausted = (
                    q_exhausted
                    or halt_on_promo
                    or b_pop_violated
                    or hoeff_exhausted
                    or partition_size_shrunk
                )
                exceeded = q_exceeded or p_exceeded
                warning = (
                    q_warning
                    or p_warning
                    or exhausted
                    or channel_alarm
                    or b_var_violated
                    or partition_size_shrunk
                )

                # Under Protocol A (halt_on_k), reaching K promotions halts ALL further queries.
                # A Popoviciu violation, exhausted Hoeffding fallback, or shrunk partition invalidates budget -> fail closed.
                if (
                    q_exhausted
                    or b_pop_violated
                    or hoeff_exhausted
                    or partition_size_shrunk
                    or (p_exhausted and eff_protocol == "halt_on_k")
                ):
                    rem_queries = 0
                else:
                    rem_queries = max(0, eff_cap_b - spent)
                if (b_pop_violated or hoeff_exhausted or partition_size_shrunk) and rem_promos is not None:
                    rem_promos = 0

                msg_parts_b: list[str] = []
                if q_exhausted:
                    if cap == 0:
                        msg_parts_b.append(
                            f"Certified reuse budget is 0 queries for partition {part_name!r} "
                            f"(insufficient holdout size for target margin/alpha)"
                        )
                    else:
                        msg_parts_b.append(
                            f"Adaptive reuse budget exhausted for partition {part_name!r} "
                            f"({spent}/{cap} promotion queries; rotate evolving fixtures, keep anchors immutable)"
                        )
                elif q_warning:
                    msg_parts_b.append(
                        f"Adaptive reuse budget nearing cap for partition {part_name!r} "
                        f"({spent}/{cap} queries, {util * 100.0:.1f}% used)"
                    )

                if p_exhausted:
                    if eff_protocol == "continue_after_k":
                        msg_parts_b.append(
                            f"promotion cap exhausted for partition {part_name!r} "
                            f"({promos_spent}/{promo_cap} promotions; further promotions halted; "
                            f"reject-only queries remain per continue_after_k)"
                        )
                    else:
                        msg_parts_b.append(
                            f"promotion cap exhausted for partition {part_name!r} "
                            f"({promos_spent}/{promo_cap} promotions; hard-halt per halt_on_k)"
                        )
                elif p_warning and promo_cap is not None:
                    msg_parts_b.append(
                        f"promotions nearing cap for partition {part_name!r} ({promos_spent}/{promo_cap})"
                    )

                if partition_size_shrunk and certified_budget is not None:
                    msg_parts_b.append(
                        f"HOLDOUT PARTITION SHRUNK: partition {part_name!r} has only {fresh_unexp} fresh "
                        f"active unexposed fixture(s) < certified_budget.n_items ({certified_budget.n_items}); "
                        f"re-certify or replenish evolving fixtures"
                    )
                if channel_warn_msg:
                    msg_parts_b.append(channel_warn_msg)
                if b_var_warn_msg:
                    msg_parts_b.append(b_var_warn_msg)

                status = "HALT" if exhausted else ("WARNING" if warning else "OK")
                msg = "; ".join(msg_parts_b) if msg_parts_b else None
                out_bucket: dict[str, Any] = {
                    "partition": part_name,
                    "protocol": eff_protocol,
                    "queries_spent": spent,
                    "max_queries": cap,
                    "remaining_queries": rem_queries,
                    "utilization": round(util, 4),
                    "promotions_spent": promos_spent,
                    "max_promotions": promo_cap,
                    "remaining_promotions": rem_promos,
                    "promotion_exhausted": p_exhausted,
                    "promotion_exceeded": p_exceeded,
                    "anchor_queries_spent": _validate_nonneg_int(
                        part_rec.get("anchor_queries_spent", 0), "anchor_queries_spent"
                    ),
                    "anchor_promotions_spent": _validate_nonneg_int(
                        part_rec.get("anchor_promotions_spent", 0), "anchor_promotions_spent"
                    ),
                    "generation": _validate_nonneg_int(part_rec.get("generation", 0), "generation"),
                    "active_unexposed_fixtures": unexp,
                    "fresh_unexposed_fixtures": fresh_unexp,
                    "active_anchor_fixtures": anchors,
                    "active_unexposed_anchor_fixtures": unexp_anchors,
                    "partition_size_shrunk": partition_size_shrunk,
                    "warning": warning,
                    "capacity_warning": q_warning or p_warning,
                    "exhausted": exhausted,
                    "exceeded": exceeded,
                    "halt_promotion": exhausted,
                    "can_promote": not exhausted,
                    "status": status,
                    "message": msg,
                    "channel_leakage_alarm": channel_alarm,
                    "variance_ceiling_violated": b_var_violated,
                    "variance_invalidated_latched": bool(part_rec.get("variance_invalidated", False)),
                    "popoviciu_violated": b_pop_violated,
                    "variance_invalidation_warning": b_var_warn_msg,
                }
                if certified_budget is not None or b_var_violated:
                    out_bucket["hoeffding_fallback_max_queries"] = (
                        None if b_pop_violated else b_hoeff_cap
                    )
                    out_bucket["hoeffding_fallback_exhausted"] = (
                        None if b_pop_violated else hoeff_exhausted
                    )
                return out_bucket

            total_spent = _validate_nonneg_int(rb.get("total_queries_spent", 0), "total_queries_spent")
            total_promos = _validate_nonneg_int(rb.get("total_promotions_spent", 0), "total_promotions_spent")

            global_exhausted = (global_cap is not None) and (total_spent >= global_cap)
            global_exceeded = (global_cap is not None) and (total_spent > global_cap)
            global_warn = (global_cap is not None) and (_int_ratio_float(total_spent, global_cap) >= wf)
            global_util = (
                round(_int_ratio_float(total_spent, global_cap), 4) if global_cap is not None else None
            )

            global_p_exhausted = (global_promo_cap is not None) and (total_promos >= global_promo_cap)
            global_p_exceeded = (global_promo_cap is not None) and (total_promos > global_promo_cap)
            global_p_warn = (global_promo_cap is not None) and (
                global_promo_cap == 0 or _int_ratio_float(total_promos, global_promo_cap) >= wf
            )

            if norm_part is not None:
                p_rec = by_part_raw.get(norm_part) or {}
                spent = _validate_nonneg_int(p_rec.get("queries_spent", 0), "queries_spent")
                promos_spent = _validate_nonneg_int(p_rec.get("promotions_spent", 0), "promotions_spent")
                bucket = _eval_bucket(norm_part, spent, promos_spent, p_rec)
                bucket["total_queries_spent"] = total_spent
                bucket["global_max_queries"] = global_cap
                bucket["total_promotions_spent"] = total_promos
                bucket["global_max_promotions"] = global_promo_cap
                if certified_budget is not None:
                    bucket["certified_budget"] = certified_budget.to_dict()

                if global_cap is not None or global_promo_cap is not None:
                    part_msg = bucket["message"]
                    msg_parts_single: list[str] = [part_msg] if part_msg else []
                    if global_cap is not None:
                        if global_exceeded:
                            msg_parts_single.append(f"global cap exceeded ({total_spent}/{global_cap})")
                        elif global_exhausted:
                            msg_parts_single.append(f"global cap exhausted ({total_spent}/{global_cap})")
                        elif global_warn:
                            msg_parts_single.append(f"global usage nearing cap ({total_spent}/{global_cap})")
                    if global_promo_cap is not None:
                        if global_p_exceeded:
                            msg_parts_single.append(
                                f"global promotion cap exceeded ({total_promos}/{global_promo_cap})"
                            )
                        elif global_p_exhausted:
                            msg_parts_single.append(
                                f"global promotion cap exhausted ({total_promos}/{global_promo_cap})"
                            )
                        elif global_p_warn:
                            msg_parts_single.append(
                                f"global promotions nearing cap ({total_promos}/{global_promo_cap})"
                            )
                    comb_p_exhausted = bool(bucket["promotion_exhausted"]) or global_p_exhausted
                    comb_p_exceeded = bool(bucket["promotion_exceeded"]) or global_p_exceeded
                    comb_exhausted = bool(bucket["exhausted"]) or global_exhausted or global_p_exhausted
                    comb_exceeded = bool(bucket["exceeded"]) or global_exceeded or global_p_exceeded
                    comb_warn = bool(bucket["warning"]) or global_warn or global_p_warn or comb_exhausted
                    comb_status = "HALT" if comb_exhausted else ("WARNING" if comb_warn else "OK")
                    rem_q = int(bucket["remaining_queries"])
                    if global_cap is not None:
                        rem_q = min(rem_q, max(0, global_cap - total_spent))
                    if global_p_exhausted and eff_protocol == "halt_on_k":
                        rem_q = 0
                    bucket["remaining_queries"] = rem_q
                    if global_promo_cap is not None:
                        cur_rem_p = bucket["remaining_promotions"]
                        block_p = (
                            bool(bucket.get("popoviciu_violated"))
                            or bool(bucket.get("hoeffding_fallback_exhausted"))
                            or bool(bucket.get("partition_size_shrunk"))
                        )
                        g_rem_p = 0 if block_p else max(0, global_promo_cap - total_promos)
                        bucket["remaining_promotions"] = (
                            g_rem_p if cur_rem_p is None else min(int(cur_rem_p), g_rem_p)
                        )
                    if global_cap is not None:
                        bucket["global_utilization"] = global_util
                    bucket["promotion_exhausted"] = comb_p_exhausted
                    bucket["promotion_exceeded"] = comb_p_exceeded
                    bucket["warning"] = comb_warn
                    bucket["exhausted"] = comb_exhausted
                    bucket["exceeded"] = comb_exceeded
                    bucket["halt_promotion"] = comb_exhausted
                    bucket["can_promote"] = not comb_exhausted
                    bucket["status"] = comb_status
                    bucket["message"] = "; ".join(msg_parts_single) if msg_parts_single else None
                return bucket

            all_parts = sorted(
                set(by_part_raw.keys())
                | {str(e.get("partition") or "holdout") for e in fixtures.values()}
            )
            per_part = {
                p: _eval_bucket(
                    p,
                    _validate_nonneg_int((by_part_raw.get(p) or {}).get("queries_spent", 0), "queries_spent"),
                    _validate_nonneg_int((by_part_raw.get(p) or {}).get("promotions_spent", 0), "promotions_spent"),
                    by_part_raw.get(p) or {},
                )
                for p in all_parts
            }
            halted_parts = [p for p, v in per_part.items() if v["halt_promotion"]]
            query_halted_parts = [p for p, v in per_part.items() if v["queries_spent"] >= cap]
            promo_halted_parts = [p for p, v in per_part.items() if v["promotion_exhausted"]]
            shrunk_parts = [p for p, v in per_part.items() if v.get("partition_size_shrunk")]
            warned_parts = [p for p, v in per_part.items() if v["capacity_warning"] and not v["halt_promotion"]]

            any_pop_violated = call_pop_violated or any(bool(v.get("popoviciu_violated")) for v in per_part.values())
            any_var_violated = call_var_violated or any(
                bool(v.get("variance_ceiling_violated")) for v in per_part.values()
            )
            any_shrunk = bool(shrunk_parts) or (
                bool(enforce_partition_size) and not per_part and certified_budget is not None
            )
            any_hoeff_caps = [
                int(v["hoeffding_fallback_max_queries"])
                for v in per_part.values()
                if v.get("variance_ceiling_violated")
                and not v.get("popoviciu_violated")
                and v.get("hoeffding_fallback_max_queries") is not None
            ]
            if call_var_violated and not call_pop_violated and call_hoeff_cap is not None:
                any_hoeff_caps.append(call_hoeff_cap)
            eff_hoeff_cap_all = min(any_hoeff_caps) if any_hoeff_caps else call_hoeff_cap
            any_hoeff_relevant = any_var_violated and not any_pop_violated and eff_hoeff_cap_all is not None
            any_hoeff_exhausted = bool(
                any_hoeff_relevant
                and eff_hoeff_cap_all is not None
                and (
                    eff_hoeff_cap_all == 0
                    or any(bool(v.get("hoeffding_fallback_exhausted")) for v in per_part.values())
                )
            )
            agg_var_warn_msg = call_var_warn_msg or next(
                (v["variance_invalidation_warning"] for v in per_part.values() if v.get("variance_invalidation_warning")),
                None,
            )

            # Even on an empty vault, cap == 0, promo_cap == 0, Popoviciu, shrunk partition, or exhausted Hoeffding fallback halts fail closed.
            zero_cap_halt = (cap == 0) or (promo_cap == 0)
            any_p_halt = bool(promo_halted_parts) or global_p_exhausted or (promo_cap == 0)
            any_p_exceeded = any(v["promotion_exceeded"] for v in per_part.values()) or global_p_exceeded
            any_halt = (
                bool(halted_parts)
                or global_exhausted
                or global_p_exhausted
                or zero_cap_halt
                or any_pop_violated
                or any_hoeff_exhausted
                or any_shrunk
            )
            any_exceeded = (
                any(v["exceeded"] for v in per_part.values()) or global_exceeded or global_p_exceeded
            )
            any_warn = (
                bool(halted_parts)
                or bool(warned_parts)
                or global_warn
                or global_p_warn
                or zero_cap_halt
                or channel_alarm
                or any_var_violated
                or any_shrunk
            )
            status = "HALT" if any_halt else ("WARNING" if any_warn else "OK")

            msg_parts: list[str] = []
            if cap == 0:
                msg_parts.append("certified reuse budget is 0 queries (insufficient holdout size)")
            elif query_halted_parts:
                msg_parts.append(f"exhausted partition(s): {', '.join(query_halted_parts)} (per-partition cap={cap})")
            if promo_halted_parts:
                if eff_protocol == "continue_after_k":
                    msg_parts.append(
                        f"promotion cap exhausted partition(s): {', '.join(promo_halted_parts)} "
                        f"(max_promotions={promo_cap}; further promotions halted; reject-only queries remain "
                        f"per continue_after_k)"
                    )
                else:
                    msg_parts.append(
                        f"promotion cap exhausted partition(s): {', '.join(promo_halted_parts)} "
                        f"(max_promotions={promo_cap}; hard-halt per halt_on_k)"
                    )
            elif promo_cap == 0:
                msg_parts.append(
                    "promotion cap is 0 (further promotions halted; reject-only queries remain per continue_after_k)"
                )
            if shrunk_parts and certified_budget is not None:
                msg_parts.append(
                    f"HOLDOUT PARTITION SHRUNK in partition(s): {', '.join(shrunk_parts)} "
                    f"(< certified_budget.n_items={certified_budget.n_items})"
                )
            elif any_shrunk and certified_budget is not None:
                msg_parts.append(
                    f"HOLDOUT PARTITION SHRUNK: 0 fresh active unexposed fixtures "
                    f"(< certified_budget.n_items={certified_budget.n_items})"
                )
            if global_exceeded:
                msg_parts.append(f"global cap exceeded ({total_spent}/{global_cap})")
            elif global_exhausted:
                msg_parts.append(f"global cap exhausted ({total_spent}/{global_cap})")
            elif warned_parts:
                msg_parts.append(f"partition(s) nearing cap: {', '.join(warned_parts)}")
            if global_warn and not global_exhausted:
                msg_parts.append(f"global usage nearing cap ({total_spent}/{global_cap})")
            if global_p_exceeded:
                msg_parts.append(f"global promotion cap exceeded ({total_promos}/{global_promo_cap})")
            elif global_p_exhausted:
                msg_parts.append(f"global promotion cap exhausted ({total_promos}/{global_promo_cap})")
            elif global_p_warn:
                msg_parts.append(f"global promotions nearing cap ({total_promos}/{global_promo_cap})")
            if channel_warn_msg:
                msg_parts.append(channel_warn_msg)
            if agg_var_warn_msg:
                msg_parts.append(agg_var_warn_msg)
            summary_msg = "; ".join(msg_parts) if msg_parts else None

            max_part_util = max((v["utilization"] for v in per_part.values()), default=(1.0 if cap == 0 else 0.0))
            min_part_rem_q = min((int(v["remaining_queries"]) for v in per_part.values()), default=cap)
            if (
                cap == 0
                or any_pop_violated
                or any_hoeff_exhausted
                or any_shrunk
                or ((bool(promo_halted_parts) or global_p_exhausted or (promo_cap == 0)) and eff_protocol == "halt_on_k")
            ):
                rem_q_all = 0
            elif global_cap is not None:
                rem_q_all = min(max(0, global_cap - total_spent), min_part_rem_q)
            else:
                rem_q_all = min_part_rem_q
            if any_hoeff_relevant and eff_hoeff_cap_all is not None and not any_hoeff_exhausted:
                rem_q_all = min(rem_q_all, eff_hoeff_cap_all)

            block_all_p = any_pop_violated or any_hoeff_exhausted or any_shrunk
            if promo_cap is not None:
                min_part_rem_p: int | None = min(
                    (
                        int(v["remaining_promotions"])
                        for v in per_part.values()
                        if v["remaining_promotions"] is not None
                    ),
                    default=promo_cap,
                )
            else:
                min_part_rem_p = None
            if global_promo_cap is not None:
                g_rem_p_all = 0 if block_all_p else max(0, global_promo_cap - total_promos)
                rem_p_all: int | None = (
                    g_rem_p_all if min_part_rem_p is None else min(g_rem_p_all, min_part_rem_p)
                )
            else:
                rem_p_all = (0 if block_all_p else min_part_rem_p) if min_part_rem_p is not None else None

            out_all: dict[str, Any] = {
                "partition": None,
                "protocol": eff_protocol,
                "queries_spent": total_spent,
                "total_queries_spent": total_spent,
                "max_queries": cap,
                "global_max_queries": global_cap,
                "remaining_queries": rem_q_all,
                "utilization": global_util if global_util is not None else max_part_util,
                "max_partition_utilization": max_part_util,
                "promotions_spent": total_promos,
                "total_promotions_spent": total_promos,
                "max_promotions": promo_cap,
                "global_max_promotions": global_promo_cap,
                "remaining_promotions": rem_p_all,
                "promotion_exhausted": any_p_halt,
                "promotion_exceeded": any_p_exceeded,
                "partition_size_shrunk": any_shrunk,
                "warning": any_warn,
                "exhausted": any_halt,
                "exceeded": any_exceeded,
                "halt_promotion": any_halt,
                "can_promote": not any_halt,
                "status": status,
                "message": summary_msg,
                "channel_leakage_alarm": channel_alarm,
                "variance_ceiling_violated": any_var_violated,
                "variance_invalidated_latched": any(
                    bool(v.get("variance_invalidated_latched")) for v in per_part.values()
                ),
                "popoviciu_violated": any_pop_violated,
                "variance_invalidation_warning": agg_var_warn_msg,
                "by_partition": per_part,
            }
            if certified_budget is not None or any_var_violated:
                out_all["hoeffding_fallback_max_queries"] = (
                    None if any_pop_violated else eff_hoeff_cap_all
                )
                out_all["hoeffding_fallback_exhausted"] = (
                    None if any_pop_violated else any_hoeff_exhausted
                )
            if certified_budget is not None:
                out_all["certified_budget"] = certified_budget.to_dict()
            return out_all

        return self._with_lock(_do)

    def matrix_summary(
        self,
        expected_cells: Collection[str] | None = None,
        *,
        min_items_per_cell: int = 1,
    ) -> dict[str, Any]:
        """Summarize active/retired/anchor counts and capability-matrix cell balance across the vault."""
        min_items_cell = _validate_positive_int(min_items_per_cell, "min_items_per_cell")

        def _do() -> dict[str, Any]:
            manifest = self._load_manifest_unlocked()
            fixtures = manifest.get("fixtures") or {}
            by_cell: dict[str, dict[str, int]] = {}
            by_release: dict[str, int] = {}
            active_counts_by_cell: dict[str, int] = {}
            for entry in fixtures.values():
                cell = str(entry.get("cell_id") or "(unassigned)")
                rel = str(entry.get("release_version") or "v1")
                by_release[rel] = by_release.get(rel, 0) + 1
                bucket = by_cell.setdefault(
                    cell,
                    {"active": 0, "retired": 0, "anchors": 0, "evolving": 0, "unexposed": 0},
                )
                if entry.get("retired"):
                    bucket["retired"] += 1
                else:
                    bucket["active"] += 1
                    active_counts_by_cell[cell] = active_counts_by_cell.get(cell, 0) + 1
                    if not entry.get("exposed"):
                        bucket["unexposed"] += 1
                if entry.get("is_anchor"):
                    bucket["anchors"] += 1
                else:
                    bucket["evolving"] += 1

            # Retain all known non-unassigned cells (including all-retired cells) so coverage drops when emptied.
            known_cells = {c for c in by_cell if c != "(unassigned)"}
            target_cells = (
                sorted({str(c) for c in expected_cells} | known_cells)
                if expected_cells is not None
                else sorted(known_cells)
            )
            counts = [active_counts_by_cell.get(c, 0) for c in target_cells]
            populated = sum(1 for n in counts if n >= min_items_cell)
            coverage = (populated / float(len(target_cells))) if target_cells else 0.0
            cell_cv = _coefficient_of_variation(counts)
            return {
                "n_fixtures_total": len(fixtures),
                "n_active": sum(v["active"] for v in by_cell.values()),
                "n_retired": sum(v["retired"] for v in by_cell.values()),
                "n_anchors": sum(v["anchors"] for v in by_cell.values()),
                "n_cells_target": len(target_cells),
                "n_cells_populated": populated,
                "coverage": round(coverage, 6),
                "cell_cv": round(cell_cv, 6),
                "by_cell": by_cell,
                "by_release": by_release,
                "reuse_budget": manifest.get("reuse_budget") or {},
            }

        return self._with_lock(_do)

    def grade_snapshot(
        self,
        *,
        snap_id: str,
        snap_dir: Path,
        fixture_name: str,
        grade_cmd: list[str],
        timeout_s: int = 120,
        expose_on_fail: bool = False,
        allow_retired: bool = False,
    ) -> HoldoutScore:
        """Unseal `fixture_name` into an ephemeral temp dir, run `grade_cmd` in a killable group, and wipe."""
        from pathlib import Path
        import subprocess
        import tempfile

        from .providers import ProcessTracker

        def _fetch_entry() -> dict[str, Any]:
            fixtures = self._load_manifest_unlocked().get("fixtures") or {}
            if fixture_name not in fixtures:
                raise KeyError(f"Unknown holdout fixture: {fixture_name}")
            return dict(fixtures[fixture_name])

        entry = self._with_lock(_fetch_entry)
        if entry.get("retired") and not allow_retired:
            raise ValueError(
                f"Refusing to grade retired fixture {fixture_name!r} (pass allow_retired=True to override)"
            )
        if entry.get("is_anchor") and expose_on_fail:
            raise ValueError(
                f"Refusing expose_on_fail=True on immutable anchor fixture {fixture_name!r}"
            )

        plain = self.unseal(fixture_name)
        with tempfile.TemporaryDirectory(prefix="fa-holdout-") as tmp:
            fixture_path = Path(tmp) / fixture_name
            fixture_path.write_bytes(plain)
            cmd = [
                tok.replace("{{SNAP_DIR}}", str(snap_dir))
                .replace("{{SNAP_ID}}", snap_id)
                .replace("{{FIXTURE_PATH}}", str(fixture_path))
                for tok in grade_cmd
            ]
            rc = -1
            tail = ""
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(snap_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    out, err = proc.communicate(timeout=timeout_s)
                    rc = proc.returncode
                    tail = ((out or "") + "\n" + (err or "")).strip()[-1000:]
                except subprocess.TimeoutExpired:
                    ProcessTracker.kill_group(proc.pid, grace_s=2.0, process=proc)
                    rc = -1
                    tail = f"grade_cmd timed out after {timeout_s}s"
                finally:
                    if ProcessTracker.group_alive(proc.pid):
                        ProcessTracker.kill_group(proc.pid, grace_s=1.0, process=proc)
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                    for stream in (proc.stdout, proc.stderr):
                        if stream is not None:
                            try:
                                stream.close()
                            except OSError:
                                pass
            except OSError as exc:
                rc = -1
                tail = f"grade_cmd error: {exc}"
        passed = rc == 0
        if not passed and expose_on_fail:
            self.mark_exposed(fixture_name)
        # Re-read exposed state under lock after grading in case a concurrent sibling exposed this body_group.
        exposed = bool(
            self._with_lock(lambda: self._load_manifest_unlocked()["fixtures"][fixture_name].get("exposed", False))
        )
        return HoldoutScore(
            snap_id=snap_id,
            fixture_name=fixture_name,
            partition=str(entry.get("partition") or "holdout"),
            passed=passed,
            rc=rc,
            stdout_tail=tail if exposed else ("PASS" if passed else "FAIL (diagnostic sealed)"),
            exposed=exposed,
            cell_id=entry.get("cell_id"),
            is_anchor=bool(entry.get("is_anchor", False)),
            release_version=str(entry.get("release_version") or "v1"),
            retired=bool(entry.get("retired", False)),
        )


def open_existing_vault(
    vault_dir: Path | str,
    *,
    key_env: str | None = None,
    key_file: Path | str | None = None,
) -> SealedHoldoutVault:
    """Open an existing `SealedHoldoutVault` without generating a random key over existing fixtures."""
    vdir = assert_no_symlink_components(vault_dir, label="holdout_vault.vault_dir")
    if not vdir.is_dir():
        raise ValueError(f"Holdout vault directory does not exist: {vdir}")
    manifest_p = vdir / "vault_manifest.json"
    has_fixtures = False
    if _assert_regular_or_absent(manifest_p, label="Holdout vault manifest"):
        raw_bytes = _safe_read_bytes_no_follow(manifest_p, label="Holdout vault manifest")
        raw = _strict_json_loads(raw_bytes.decode("utf-8"), source=str(manifest_p))
        if not isinstance(raw, dict):
            raise ValueError(f"Holdout vault manifest root must be a JSON object: {manifest_p}")
        fixtures = raw.get("fixtures")
        if fixtures is not None and not isinstance(fixtures, dict):
            raise ValueError("Holdout vault manifest 'fixtures' must be a JSON object")
        has_fixtures = bool(fixtures)
    secret_key = resolve_vault_secret_key(
        vault_dir=vdir,
        key_env=key_env,
        key_file=key_file,
        require_key=has_fixtures or key_env is not None or key_file is not None,
    )
    if secret_key is None:
        # Empty vault with no fixtures and no key yet: keep non-mutating secret_key=b"" until seal().
        return SealedHoldoutVault(vdir, secret_key=b"")
    return SealedHoldoutVault(vdir, secret_key=secret_key)


def evaluate_holdout_budget(
    vault: SealedHoldoutVault,
    *,
    partition: str | None = "holdout",
    max_queries: int | None = None,
    max_promotions: int | None = None,
    global_max_queries: int | None = None,
    global_max_promotions: int | None = None,
    certified_budget: CertifiedReuseBudget | None = None,
    protocol: str | None = None,
    observed_paired_variance: float | None = None,
    warn_ratio: float = 0.80,
    enforce_partition_size: bool | None = None,
) -> dict[str, Any]:
    """Evaluate holdout REUSE budget status, cleanly supporting certified, query-capped, promo-only, and uncapped modes."""
    if protocol is not None and (not isinstance(protocol, str) or protocol not in _VALID_PROTOCOLS):
        raise ValueError(f"protocol must be one of {sorted(_VALID_PROTOCOLS)}, got {protocol!r}")
    if certified_budget is not None or max_queries is not None:
        st = vault.reuse_budget_status(
            max_queries=max_queries,
            partition=partition,
            global_max_queries=global_max_queries,
            max_promotions=max_promotions,
            global_max_promotions=global_max_promotions,
            certified_budget=certified_budget,
            protocol=protocol,
            observed_paired_variance=observed_paired_variance,
            warn_ratio=warn_ratio,
            enforce_partition_size=enforce_partition_size,
        )
        return st

    eff_protocol = protocol or "halt_on_k"
    if observed_paired_variance is not None:
        raise ValueError("observed_paired_variance requires certified_budget")

    norm_part = _validate_partition(partition) if partition is not None else None
    if max_promotions is not None:
        promo_cap: int | None = (
            _validate_nonneg_int(max_promotions, "max_promotions")
            if eff_protocol == "continue_after_k"
            else _validate_positive_int(max_promotions, "max_promotions")
        )
    else:
        promo_cap = None
    if global_max_promotions is not None:
        g_promo_cap: int | None = (
            _validate_nonneg_int(global_max_promotions, "global_max_promotions")
            if eff_protocol == "continue_after_k"
            else _validate_positive_int(global_max_promotions, "global_max_promotions")
        )
    else:
        g_promo_cap = None
    if global_max_queries is not None:
        g_query_cap: int | None = _validate_positive_int(global_max_queries, "global_max_queries")
    else:
        g_query_cap = None
    if isinstance(warn_ratio, bool):
        raise ValueError("warn_ratio must be a float in (0, 1], not bool")
    wf = float(warn_ratio)
    if not math.isfinite(wf) or wf <= 0.0 or wf > 1.0:
        raise ValueError(f"warn_ratio must be in (0, 1], got {warn_ratio!r}")

    def _do() -> dict[str, Any]:
        manifest = vault._load_manifest_unlocked()
        rb = manifest.get("reuse_budget") or {}
        by_part_raw = rb.get("by_partition") or {}
        total_q = _validate_nonneg_int(rb.get("total_queries_spent", 0), "total_queries_spent")
        total_p = _validate_nonneg_int(rb.get("total_promotions_spent", 0), "total_promotions_spent")
        if norm_part is not None:
            prec = by_part_raw.get(norm_part) or {}
            spent_q = _validate_nonneg_int(prec.get("queries_spent", 0), "queries_spent")
            spent_p = _validate_nonneg_int(prec.get("promotions_spent", 0), "promotions_spent")
            v_violated, pop_violated, _obs_v, eff_hoeff_cap, var_warn_msg = vault._partition_variance_state(
                prec, certified_budget=None, obs_var=None
            )
            var_latched = bool(prec.get("variance_invalidated", False))
            hoeff_exhausted = bool(
                v_violated and not pop_violated and eff_hoeff_cap is not None and spent_q >= eff_hoeff_cap
            )
            hoeff_rem_q: int | None = (
                max(0, eff_hoeff_cap - spent_q)
                if (v_violated and not pop_violated and eff_hoeff_cap is not None)
                else None
            )
        else:
            spent_q = total_q
            spent_p = total_p
            v_violated = False
            pop_violated = False
            var_latched = False
            hoeff_exhausted = False
            var_warn_msg = None
            hoeff_caps_all: list[int] = []
            hoeff_rems_all: list[int] = []
            for pname in sorted(by_part_raw):
                prec = by_part_raw.get(pname) or {}
                pq = _validate_nonneg_int(prec.get("queries_spent", 0), "queries_spent")
                pv, ppop, _po, phc, pmsg = vault._partition_variance_state(
                    prec, certified_budget=None, obs_var=None
                )
                if bool(prec.get("variance_invalidated", False)):
                    var_latched = True
                if ppop:
                    pop_violated = True
                    v_violated = True
                    if var_warn_msg is None:
                        var_warn_msg = pmsg
                elif pv:
                    v_violated = True
                    if var_warn_msg is None:
                        var_warn_msg = pmsg
                    if phc is not None:
                        hoeff_caps_all.append(phc)
                        hoeff_rems_all.append(max(0, phc - pq))
                        if pq >= phc:
                            hoeff_exhausted = True
            eff_hoeff_cap = None if pop_violated else (min(hoeff_caps_all) if hoeff_caps_all else None)
            hoeff_rem_q = None if pop_violated else (min(hoeff_rems_all) if hoeff_rems_all else None)

        p_exhausted = promo_cap is not None and spent_p >= promo_cap
        p_exceeded = promo_cap is not None and spent_p > promo_cap
        p_warn = promo_cap is not None and (promo_cap == 0 or _int_ratio_float(spent_p, promo_cap) >= wf)
        gp_exhausted = g_promo_cap is not None and total_p >= g_promo_cap
        gp_exceeded = g_promo_cap is not None and total_p > g_promo_cap
        gp_warn = g_promo_cap is not None and (g_promo_cap == 0 or _int_ratio_float(total_p, g_promo_cap) >= wf)
        gq_exhausted = g_query_cap is not None and total_q >= g_query_cap
        gq_exceeded = g_query_cap is not None and total_q > g_query_cap
        gq_warn = g_query_cap is not None and _int_ratio_float(total_q, g_query_cap) >= wf

        comb_p_ex = p_exhausted or gp_exhausted
        comb_ex = comb_p_ex or gq_exhausted or pop_violated or hoeff_exhausted
        comb_exc = p_exceeded or gp_exceeded or gq_exceeded
        comb_warn = p_warn or gp_warn or gq_warn or comb_ex or v_violated
        rem_p: int | None = None
        if promo_cap is not None:
            rem_p = 0 if (pop_violated or hoeff_exhausted) else max(0, promo_cap - spent_p)
        if g_promo_cap is not None:
            g_rem_p = 0 if (pop_violated or hoeff_exhausted) else max(0, g_promo_cap - total_p)
            rem_p = g_rem_p if rem_p is None else min(rem_p, g_rem_p)
        rem_q: int | None = None
        if pop_violated or hoeff_exhausted or (comb_p_ex and eff_protocol == "halt_on_k"):
            rem_q = 0
        else:
            if g_query_cap is not None:
                rem_q = max(0, g_query_cap - total_q)
            if hoeff_rem_q is not None:
                rem_q = hoeff_rem_q if rem_q is None else min(rem_q, hoeff_rem_q)

        msgs: list[str] = []
        if p_exhausted:
            msgs.append(
                f"promotion cap exhausted for partition {norm_part or 'all'!r} ({spent_p}/{promo_cap}; {eff_protocol})"
            )
        if gp_exhausted:
            msgs.append(f"global promotion cap exhausted ({total_p}/{g_promo_cap})")
        if gq_exhausted:
            msgs.append(f"global query cap exhausted ({total_q}/{g_query_cap})")
        if var_warn_msg:
            msgs.append(var_warn_msg)
        status = "HALT" if comb_ex else ("WARNING" if comb_warn else "OK")
        out_eval: dict[str, Any] = {
            "partition": norm_part,
            "protocol": eff_protocol,
            "queries_spent": spent_q,
            "max_queries": None,
            "remaining_queries": rem_q,
            "total_queries_spent": total_q,
            "global_max_queries": g_query_cap,
            "promotions_spent": spent_p,
            "max_promotions": promo_cap,
            "remaining_promotions": rem_p,
            "total_promotions_spent": total_p,
            "global_max_promotions": g_promo_cap,
            "promotion_exhausted": comb_p_ex,
            "promotion_exceeded": p_exceeded or gp_exceeded,
            "warning": comb_warn,
            "exhausted": comb_ex,
            "exceeded": comb_exc,
            "halt_promotion": comb_ex,
            "can_promote": not comb_ex,
            "status": status,
            "message": "; ".join(msgs) if msgs else None,
            "channel_leakage_alarm": False,
            "variance_ceiling_violated": v_violated,
            "variance_invalidated_latched": var_latched,
            "popoviciu_violated": pop_violated,
            "variance_invalidation_warning": var_warn_msg,
        }
        if v_violated:
            out_eval["hoeffding_fallback_max_queries"] = None if pop_violated else eff_hoeff_cap
            out_eval["hoeffding_fallback_exhausted"] = None if pop_violated else hoeff_exhausted
        return out_eval

    return vault._with_lock(_do)


def inspect_vault_readonly(
    vault_dir: Path | str,
    *,
    partition: str | None = None,
    verify: bool = False,
    key_env: str | None = None,
    key_file: Path | str | None = None,
) -> dict[str, Any]:
    """Read-only inspection of `SealedHoldoutVault` exposure tallies, matrix summary, and optional HMAC verification."""
    vdir = assert_no_symlink_components(vault_dir, label="holdout_vault.vault_dir")
    secret_key: bytes | None = None
    if verify:
        manifest_p = vdir / "vault_manifest.json"
        has_fixtures = False
        if _assert_regular_or_absent(manifest_p, label="Holdout vault manifest"):
            raw_bytes = _safe_read_bytes_no_follow(manifest_p, label="Holdout vault manifest")
            raw = _strict_json_loads(raw_bytes.decode("utf-8"), source=str(manifest_p))
            has_fixtures = isinstance(raw, dict) and bool(raw.get("fixtures"))
        secret_key = resolve_vault_secret_key(
            vault_dir=vdir,
            key_env=key_env,
            key_file=key_file,
            require_key=has_fixtures or key_env is not None or key_file is not None,
        )
    vault = SealedHoldoutVault._open_readonly(vdir, secret_key=secret_key)
    integrity = vault.verify_integrity() if verify else None
    tallies = vault.exposure_tallies(include_matrix_counts=True)
    matrix = vault.matrix_summary()
    rb_raw = matrix.get("reuse_budget") or {}
    if not isinstance(rb_raw, dict):
        raise ValueError("Holdout vault manifest 'reuse_budget' must be a JSON object")
    total_q = _validate_nonneg_int(rb_raw.get("total_queries_spent", 0), "reuse_budget.total_queries_spent")
    total_p = _validate_nonneg_int(rb_raw.get("total_promotions_spent", 0), "reuse_budget.total_promotions_spent")
    by_part_raw = rb_raw.get("by_partition") or {}
    if not isinstance(by_part_raw, dict):
        raise ValueError("Holdout vault manifest 'reuse_budget.by_partition' must be a JSON object")
    validated_by_part: dict[str, dict[str, Any]] = {}
    for pname, prec in by_part_raw.items():
        _validate_partition(pname)
        if not isinstance(prec, dict):
            raise ValueError(f"reuse_budget.by_partition[{pname!r}] must be a JSON object")
        validated_by_part[pname] = {
            **prec,
            "queries_spent": _validate_nonneg_int(
                prec.get("queries_spent", 0), f"reuse_budget[{pname!r}].queries_spent"
            ),
            "promotions_spent": _validate_nonneg_int(
                prec.get("promotions_spent", 0), f"reuse_budget[{pname!r}].promotions_spent"
            ),
            "history_count": _validate_nonneg_int(
                prec.get("history_count", 0), f"reuse_budget[{pname!r}].history_count"
            ),
        }
    validated_rb = {
        **rb_raw,
        "total_queries_spent": total_q,
        "total_promotions_spent": total_p,
        "by_partition": validated_by_part,
    }
    norm_part = _validate_partition(partition) if partition is not None else None
    out: dict[str, Any] = {
        "vault_dir": str(vdir),
        "partition": norm_part,
        "exposure_tallies": tallies,
        "reuse_budget": validated_rb,
        "matrix_summary": {
            "n_fixtures_total": matrix["n_fixtures_total"],
            "n_active": matrix["n_active"],
            "n_retired": matrix["n_retired"],
            "n_anchors": matrix["n_anchors"],
            "n_cells_target": matrix["n_cells_target"],
            "n_cells_populated": matrix["n_cells_populated"],
            "coverage": matrix["coverage"],
            "cell_cv": matrix["cell_cv"],
            "by_cell": matrix["by_cell"],
            "by_release": matrix["by_release"],
        },
    }
    if norm_part is not None:
        part_exp = tallies.get("by_partition", {}).get(
            norm_part, {"unexposed": 0, "exposed": 0, "anchors": 0, "retired": 0}
        )
        part_rb = validated_by_part.get(norm_part) or {
            "queries_spent": 0,
            "promotions_spent": 0,
            "last_query_at": None,
            "history_count": 0,
        }
        out["partition_summary"] = {
            "partition": norm_part,
            "exposure": part_exp,
            "reuse": {
                "queries_spent": part_rb["queries_spent"],
                "promotions_spent": part_rb["promotions_spent"],
                "last_query_at": part_rb.get("last_query_at"),
                "history_count": part_rb["history_count"],
            },
        }
    if integrity is not None:
        out["integrity"] = integrity
    return out


def evaluate_vault_budget_readonly(
    vault_dir: Path | str,
    *,
    partition: str | None = "holdout",
    max_queries: int | None = None,
    max_promotions: int | None = None,
    global_max_queries: int | None = None,
    global_max_promotions: int | None = None,
    certified_budget: CertifiedReuseBudget | None = None,
    protocol: str = "halt_on_k",
    observed_paired_variance: float | None = None,
    warn_ratio: float = 0.80,
    enforce_partition_size: bool | None = None,
) -> dict[str, Any]:
    """Read-only REUSE budget evaluation against an existing `SealedHoldoutVault`."""
    vault = SealedHoldoutVault._open_readonly(vault_dir)
    tallies = vault.exposure_tallies(include_matrix_counts=True)
    budget_st = evaluate_holdout_budget(
        vault,
        partition=partition,
        max_queries=max_queries,
        max_promotions=max_promotions,
        global_max_queries=global_max_queries,
        global_max_promotions=global_max_promotions,
        certified_budget=certified_budget,
        protocol=protocol,
        observed_paired_variance=observed_paired_variance,
        warn_ratio=warn_ratio,
        enforce_partition_size=enforce_partition_size,
    )
    return {
        "vault_dir": str(vault.vault_dir),
        "exposure_tallies": tallies,
        "budget": budget_st,
    }


# ------------------------------------------------------------------ Snapshot Anonymization & Variant Promotion


def _copy_regular_tree(src: Path, dst: Path) -> None:
    """Copy regular files only (rejecting symlinks and skipping `__pycache__`)."""
    import shutil

    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        if "__pycache__" in rel.parts:
            continue
        if item.is_symlink():
            raise ValueError(f"Refusing to copy symlink in tournament artifact: {rel}")
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def anonymize_snapshots(
    run_dir: Path,
    variant_node_ids: list[str],
    out_dir: Path,
) -> dict[str, str]:
    """Copy variant outputs into pass-neutral `snap-<sha256[:12]>/` dirs with variant IDs redacted.

    Returns private host mapping `{snap_id: variant_node_id}` so judges never see variant names.
    """
    import hashlib
    import json
    import shutil

    from .beacons import atomic_write_text
    from .models import validate_safe_id

    out_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    for vid in variant_node_ids:
        validate_safe_id(vid, "variant")
        src = run_dir / vid
        if not src.is_dir():
            continue
        h = hashlib.sha256()
        files = sorted(p for p in src.rglob("*") if "__pycache__" not in p.parts)
        for f in files:
            if f.is_symlink():
                raise ValueError(f"Refusing to hash symlink in variant {vid}: {f.name}")
            if f.is_file():
                rel = str(f.relative_to(src))
                h.update(rel.encode("utf-8") + b"\0")
                h.update(f.read_bytes())
        h.update(vid.encode("utf-8"))
        snap_id = f"snap-{h.hexdigest()[:12]}"
        dst = out_dir / snap_id
        if dst.exists():
            shutil.rmtree(dst)
        _copy_regular_tree(src, dst)
        # Redact variant node_id inside verdict.json so judges cannot infer variant identity.
        vpath = dst / "verdict.json"
        if vpath.is_file():
            try:
                vdata = json.loads(vpath.read_text(encoding="utf-8"))
                if isinstance(vdata, dict) and "node_id" in vdata:
                    vdata["node_id"] = snap_id
                    atomic_write_text(vpath, json.dumps(vdata, indent=2) + "\n")
            except ValueError:
                pass
        mapping[snap_id] = vid
    return mapping


def promote_winner(run_dir: Path, target_node_id: str, winner_variant_id: str) -> Path:
    """Promote the winning variant's artifacts into canonical `<run_dir>/<target_node_id>/`."""
    import json

    from .beacons import atomic_write_text, utc_now_iso
    from .models import validate_safe_id

    validate_safe_id(target_node_id, "node")
    validate_safe_id(winner_variant_id, "variant")
    src = run_dir / winner_variant_id
    if not src.is_dir():
        raise FileNotFoundError(f"Winning variant directory not found: {src}")
    dst = run_dir / target_node_id
    _copy_regular_tree(src, dst)
    # Rewrite verdict.json node_id to canonical target_node_id so audit/downstream see the promoted ID.
    vpath = dst / "verdict.json"
    if vpath.is_file():
        try:
            vdata = json.loads(vpath.read_text(encoding="utf-8"))
            if isinstance(vdata, dict):
                vdata["node_id"] = target_node_id
                atomic_write_text(vpath, json.dumps(vdata, indent=2) + "\n")
        except ValueError:
            pass
    meta = dst / "tournament_winner.json"
    atomic_write_text(
        meta,
        json.dumps(
            {
                "node_id": target_node_id,
                "winner_variant_id": winner_variant_id,
                "promoted_at": utc_now_iso(),
            },
            indent=2,
        )
        + "\n",
    )
    return dst


def expand_variant_manifest(
    manifest: dict[str, Any],
    *,
    base_dir: Path | None = None,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile any node with `variants: [...]` into sibling variant nodes + an adjudicator node.

    - Sibling variants are attached to the adjudicator via `soft_deps` so one failed/killed
      variant never aborts the entire tournament while healthy siblings still finish.
    - Preserves `prompt_file` content when prepending variant `prior`, handles omitted `lanes`,
      prevents lane-ID collisions across multiple tournament nodes, and copies all lane overrides.
    """
    from pathlib import Path

    raw_nodes = list(manifest.get("nodes") or [])
    has_explicit_lanes = bool(manifest.get("lanes"))
    raw_lanes = [dict(lane) for lane in (manifest.get("lanes") or [])]
    if not any(n.get("variants") for n in raw_nodes):
        return manifest

    new_nodes: list[dict[str, Any]] = []
    extra_lanes: list[dict[str, Any]] = []
    lane_by_id = {lane["id"]: lane for lane in raw_lanes}

    for node in raw_nodes:
        variants = node.get("variants")
        if not variants:
            new_nodes.append(dict(node))
            continue

        base_id = str(node["id"])
        base_lane_id = str(node.get("lane") or f"lane-{base_id}")
        base_lane = lane_by_id.get(base_lane_id, {})
        variant_ids: list[str] = []

        # Resolve base prompt once if prompt_file is used alongside variant priors.
        base_prompt_text = str(node.get("prompt_text") or "")
        if not base_prompt_text and node.get("prompt_file"):
            pf = Path(str(node["prompt_file"]))
            if not pf.is_absolute():
                for root in (base_dir, repo_dir):
                    if root is not None and (root / pf).is_file():
                        pf = root / pf
                        break
            if pf.is_file():
                base_prompt_text = pf.read_text(encoding="utf-8")

        for v in variants:
            vid_suffix = str(v["id"]) if isinstance(v, dict) else str(v)
            prior = str(v.get("prior") or "") if isinstance(v, dict) else ""
            v_node_id = f"{base_id}__{vid_suffix}"
            v_lane_id = f"{base_lane_id}_{base_id}_{vid_suffix}"
            variant_ids.append(v_node_id)

            v_node = {k: val for k, val in node.items() if k not in {"variants", "adjudicate_prompt", "tickets"}}
            v_node["id"] = v_node_id
            v_node["lane"] = v_lane_id
            v_node["title"] = f"{node.get('title', base_id)} [variant {vid_suffix}]"
            if prior:
                v_node["prompt_text"] = (
                    f"## Variant Framing ({vid_suffix})\n{prior}\n"
                    f"Work independently; do not inspect sibling variant directories.\n\n{base_prompt_text}"
                ).strip()
                v_node.pop("prompt_file", None)
            new_nodes.append(v_node)

            if has_explicit_lanes:
                # Copy all lane-level overrides (executor/reviewer/planner/fixer/stealer/skills/fork_from).
                new_lane = {k: val for k, val in base_lane.items() if k not in {"id", "name", "nodes"}}
                new_lane["id"] = v_lane_id
                new_lane["name"] = f"{base_lane.get('name', base_lane_id)}-{base_id}-{vid_suffix}"
                new_lane["nodes"] = [v_node_id]
                extra_lanes.append(new_lane)

        # Canonical node becomes the adjudicator gated via soft_deps on all sibling variants.
        adj = {k: val for k, val in node.items() if k not in {"variants", "adjudicate_prompt"}}
        adj["soft_deps"] = list(dict.fromkeys([*list(node.get("soft_deps") or []), *variant_ids]))
        adj["title"] = f"{node.get('title', base_id)} [adjudicate {len(variant_ids)} variants]"
        if node.get("adjudicate_prompt"):
            adj["prompt_text"] = str(node["adjudicate_prompt"])
            adj.pop("prompt_file", None)
        new_nodes.append(adj)

    out = dict(manifest)
    if has_explicit_lanes:
        out["lanes"] = raw_lanes + extra_lanes
    out["nodes"] = new_nodes
    return out
