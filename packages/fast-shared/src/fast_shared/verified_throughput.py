"""Pure-stdlib Systems Master Composition (T1/T2 x T3) verified-throughput accounting (`fs-fkxi`).

Pure Python 3.12+ stdlib ONLY (imports solely ``math`` at runtime; cold ``-B`` bare import
``< 5 ms``, ``< 0.1 ms``/call). Models exact 2-state persistent-basin resets across ``batch_size >= 1``
and ``continuous_chunked`` / ``continuous_nonchunked_hol`` / ``static_lockstep`` (``[U4]``),
``L_tok(b)`` inflation (``arXiv:2606.25519v2``) with proportional vs fixed-prefill reset transparency,
decimal ``8/16/24/36/48 GB`` UMA buckets (hardware support separate from live headroom), and
fail-closed ``pi_B > alpha_cap`` / retry-FAR soundness blocking.
"""

from __future__ import annotations

import math

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any, Mapping, Sequence

DEFAULT_MEMORY_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
DEFAULT_UMA_POLICY_FRACTION: float = 0.80
DEFAULT_K_VALUES: tuple[int | None, ...] = (1, 2, 3, 4, 6, None)
VALID_BATCH_MODES: tuple[str, ...] = ("continuous_chunked", "continuous_nonchunked_hol", "static_lockstep")
DEFAULT_BATCH_MODE: str = "continuous_chunked"
VALID_RESET_COST_MODES: tuple[str, ...] = ("proportional", "fixed_prefill")
_SEV = {"SOUND_DETERMINISTIC": 0, "SOUND_BOUNDED_VERIFIER": 1, "BLOCKED_FAR_AMPLIFICATION": 2, "BLOCKED_VERIFIER_BLIND_SPOT": 3}
_GL4 = (
    (0.06943184420297371, 0.17392742256872693),
    (0.33000947820757187, 0.3260725774312731),
    (0.6699905217924281, 0.3260725774312731),
    (0.9305681557970263, 0.17392742256872693),
)
_exp, _expm1, _log, _log1p = math.exp, math.expm1, math.log, math.log1p

__all__ = [
    "DEFAULT_BATCH_MODE", "DEFAULT_K_VALUES", "DEFAULT_MEMORY_BUCKETS_GB", "DEFAULT_UMA_POLICY_FRACTION",
    "VALID_BATCH_MODES", "VALID_RESET_COST_MODES", "BatchOccupancy", "CycleSummary",
    "evaluate_batch_occupancy", "evaluate_uma_memory_fit", "exact_cycle_summary", "exact_point_metrics",
    "max_sound_pi_B", "summarize_outcome_pair_verified_throughput", "token_inflation_breakeven_multiplier",
    "verified_throughput_curve",
]


def _fin(name, val, lo=None, hi=None, slo=False, shi=False):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name}: invalid {val!r}")
    f = float(val)
    if not math.isfinite(f) or (lo is not None and (f <= lo if slo else f < lo)) or (hi is not None and (f >= hi if shi else f > hi)):
        raise ValueError(f"{name}: out of range {val!r}")
    return f


def _pint(name, val):
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name}: expected int >= 1, got {val!r}")
    return val


def _bmode(mode):
    if not isinstance(mode, str) or mode not in VALID_BATCH_MODES:
        raise ValueError(f"invalid batch_mode: {mode!r}")
    return mode


def _vprobs(p0, q1, qi, rho, pi_B, bv):
    return (
        _fin("p0", p0, 0.0, 1.0), _fin("q1", q1, 0.0, 1.0), _fin("q_inf", qi, 0.0, 1.0),
        _fin("rho", rho, 0.0, 1.0), _fin("pi_B", pi_B, 0.0, 1.0), _fin("beta_v", bv, 0.0, 1.0, shi=True),
    )


def _vcore(tok_s, p0, q1, qi, rho, L_tok, C_reset, t_ver, pi_B, bv, rc, t_rst):
    fixed = None if t_rst is None else _fin("t_reset_s", t_rst, 0.0)
    m = ("fixed_prefill" if fixed is not None else "proportional") if rc is None else rc
    if not isinstance(m, str) or m not in VALID_RESET_COST_MODES or (m == "fixed_prefill") != (fixed is not None):
        raise ValueError(f"invalid reset_cost_mode={rc!r} with t_reset_s={t_rst!r}")
    return _fin("tok_s", tok_s, 0.0, slo=True), _vprobs(p0, q1, qi, rho, pi_B, bv), _fin("L_tok", L_tok, 0.0, slo=True), _fin("C_reset", C_reset, 0.0), _fin("t_ver", t_ver, 0.0), m, fixed


def _rej(p):
    q = 1.0 - p[4]
    return p[0] * p[5] + (1.0 - p[0]) * q, p[1] * p[5] + (1.0 - p[1]) * q, p[2] * p[5] + (1.0 - p[2]) * q


def _acc(p, suw, saw):
    return (1.0 - p[5]) * (p[0] + p[1] * suw + p[2] * saw), p[4] * (1.0 - p[0] + (1.0 - p[1]) * suw + (1.0 - p[2]) * saw)


class _FrozenRecord:
    __slots__ = ()

    def __init__(self, **kw: Any) -> None:
        for k in self.__slots__:
            object.__setattr__(self, k, kw[k])

    def _ro(self, *_: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    __setattr__ = __delattr__ = _ro

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}

    def __eq__(self, o: object) -> bool:
        return type(self) is type(o) and all(getattr(self, k) == getattr(o, k) for k in self.__slots__)

    def __repr__(self) -> str:
        return type(self).__name__ + "(" + ", ".join(k + "=" + repr(getattr(self, k)) for k in self.__slots__) + ")"


class CycleSummary(_FrozenRecord):
    __slots__ = ("K", "survival_S_K", "end_U", "end_A", "sum_U", "sum_A", "expected_tries_cycle", "p_correct_cycle", "p_wrong_cycle")


class BatchOccupancy(_FrozenRecord):
    __slots__ = ("requested_B", "admitted_B", "observed_active_B", "batch_mode", "has_gap_or_clamp", "gap_reason")


# ---------------------------------------------------------------------------
# Exact Closed-Form Primitives (Cancellation-Free)
# ---------------------------------------------------------------------------


def _gsum(x, n):
    if n <= 0:
        return 0.0
    if n == 1 or not x:
        return 1.0
    if x == 1.0:
        return float(n)
    return (-_expm1(n * _log1p(x - 1.0)) / (1.0 - x)) if 0.0 < x < 1.0 else (1.0 - x**n) / (1.0 - x)


def _dpow(a, b, k):
    if k <= 0:
        return 0.0
    if k == 1:
        return 1.0
    if a < b:
        a, b = b, a
    if a == b:
        return k * (a ** (k - 1))
    return a ** (k - 1) if not b else (a**k) * (-_expm1(k * _log1p((b - a) / a))) / (a - b)


def _fp(x, m):
    u = 1.0 - x
    if not u:
        return 0.5 * m * (m + 1)
    if abs(m * u) <= 0.5:
        term = s = 0.5 * m * (m + 1)
        for r in range(min(m - 1, 24)):
            term *= -u * (m - 1 - r) * (r + 2) / ((r + 1) * (r + 3))
            s += term
            if abs(term) <= 1e-17 * abs(s):
                break
        return s
    return (_gsum(x, m) - m * (_exp(m * _log1p(-u)) if 0.0 < x < 1.0 else x**m)) / u


def _sdpow(a, b, m):
    if m <= 0:
        return 0.0
    if m == 1:
        return 1.0
    if a < b:
        a, b = b, a
    if a == b:
        return _fp(a, m)
    d = a - b
    return ((a * _gsum(a, m) - b * _gsum(b, m)) / d) if d > 0.05 * max(1.0 - a, 1.0 / m) else sum(w * _fp(b + t * d, m) for t, w in _GL4)


def _pany(s, B):
    return 0.0 if s <= 0.0 else (1.0 if s >= 1.0 else -_expm1(B * _log1p(-s)))


def _sum_max_geom(s, c, B):
    if c <= 0.0:
        return 0.0
    if s <= 0.0:
        return _pany(c, B)
    ls = _log(s)
    tx = 1e-4 / B
    m_sw = math.ceil(_log(tx / c) / ls) if c > tx else 0
    if m_sw > 4096:
        omc = max(0.0, 1.0 - c)
        pm = 1.0
        num = 0.0
        for k in range(1, B + 1):
            pm *= omc
            num += (1.0 - pm) / k
        return num / (-ls) + 0.5 * _pany(c, B) - (B * c * (omc ** (B - 1)) * ls if omc else 0.0) / 12.0
    tot = 0.0
    x = c
    for _ in range(m_sw):
        tot += _pany(x, B)
        x *= s
    xp = x
    sp = s
    sg = 1.0
    for r in range(1, min(B, 5) + 1):
        tot += sg * math.comb(B, r) * xp / (-_expm1(r * ls) if sp > 0.999 else 1.0 - sp)
        xp *= x
        sp *= s
        sg = -sg
    return tot


def _em_warm_tail(u, a, ur, ri, g, B):
    lg = _log(g)
    lr = _log(ri)
    diff = abs(ri - g)
    hi, lo = (lr, lg) if ri >= g else (lg, lr)
    inv_l = 1.0 / (-hi)
    h = 50.0 / 512.0
    acc = 0.0
    for i in range(513):
        x = i * h * inv_l
        ax = a * _exp(x * lr)
        if ur:
            ax += ur * (x * _exp((x - 1.0) * lr) if not diff else _exp(x * hi) * (-_expm1(x * (lo - hi))) / diff)
        w = 1.0 if i in (0, 512) else (4.0 if i & 1 else 2.0)
        acc += w * _pany(u * _exp(x * lg) + ax, B)
    return (acc * h / 3.0) * inv_l + 0.5 * _pany(u + a, B)


def _lockstep_exp(rej, rho, K, T_max, B, s_trap, sk_v):
    r0, r1, ri = rej
    g = r1 * (1.0 - rho)
    ur = r1 * rho
    u0 = r0 * (1.0 - rho)
    a0 = r0 * rho
    u = u0
    a = a0
    if T_max is not None:
        exp_M = 1.0
        exp_R = 0.0
        last_p = 1.0 if T_max == 1 else 0.0
        for t in range(1, T_max):
            s_t = u + a
            if s_t <= 0.0:
                return exp_M, exp_R, False, 0.0
            last_p = _pany(s_t, B)
            exp_M += last_p
            if K is not None and t % K == 0:
                exp_R += last_p
                u = s_t * u0
                a = s_t * a0
            else:
                a = a * ri + u * ur
                u *= g
        return exp_M, exp_R, False, last_p

    if s_trap or (K is not None and sk_v >= 1.0 - 1e-15):
        return math.inf, (0.0 if K is None else math.inf), True, None
    if K is not None:
        exp_R = _sum_max_geom(sk_v, sk_v, B)
        tot = 1.0 + exp_R
        for _ in range(1, K):
            tot += _sum_max_geom(sk_v, min(1.0, u + a), B)
            a = a * ri + u * ur
            u *= g
        return tot, exp_R, False, None

    exp_M = 1.0
    diff = ri - g
    for _ in range(4096):
        if not u:
            return exp_M + _sum_max_geom(ri, min(1.0, a), B), 0.0, False, None
        if not a and not rho:
            return exp_M + _sum_max_geom(g, min(1.0, u), B), 0.0, False, None
        s_t = u + a
        if B * s_t <= 1e-8:
            tu = u / (1.0 - g)
            return exp_M + B * (tu + (a + ur * tu) / (1.0 - ri)), 0.0, False, None
        if abs(diff) > 1e-12:
            ca = a + u * ur / diff
            cu = u * (1.0 - ur / diff)
            sh, sl, ch, cl = (ri, g, ca, cu) if ri > g else (g, ri, cu, ca)
            if 0.0 <= ch <= 1.0 + 1e-12 and B * abs(cl) / (1.0 - sl) <= 1e-12 * max(1.0, exp_M):
                return exp_M + _sum_max_geom(sh, min(1.0, ch), B), 0.0, False, None
        exp_M += _pany(s_t, B)
        a = a * ri + u * ur
        u *= g
    return exp_M + _em_warm_tail(u, a, u * ur, ri, g, B), 0.0, False, None


# ---------------------------------------------------------------------------
# Core Exact Closed-Form Accounting API
# ---------------------------------------------------------------------------


def _cycle_tuple(p, K, rej=None):
    rho = p[3]
    r0, r1, ri = _rej(p) if rej is None else rej
    g = r1 * (1.0 - rho)
    u0 = r0 * (1.0 - rho)
    a0 = r0 * rho
    eu = u0 * (g ** (K - 1))
    ea = a0 * _dpow(ri, g, K)
    suw = u0 * _gsum(g, K - 1)
    saw = a0 * _sdpow(ri, g, K - 1)
    pc, pw = _acc(p, suw, saw)
    return eu + ea, eu, ea, 1.0 + suw, saw, 1.0 + suw + saw, pc, pw


def exact_cycle_summary(*, p0: float, q1: float, q_inf: float, rho: float, K: int, pi_B: float, beta_v: float = 0.0) -> CycleSummary:
    """Exact O(1) closed-form survival S(K), expected tries, and accept masses for ONE K-attempt cycle."""
    K = _pint("K", K)
    s, eu, ea, su, sa, tr, pc, pw = _cycle_tuple(_vprobs(p0, q1, q_inf, rho, pi_B, beta_v), K)
    return CycleSummary(K=K, survival_S_K=s, end_U=eu, end_A=ea, sum_U=su, sum_A=sa, expected_tries_cycle=tr, p_correct_cycle=pc, p_wrong_cycle=pw)


def _renewal(p, K, T_max, rej=None):
    rho = p[3]
    rej = _rej(p) if rej is None else rej
    r0, r1, ri = rej
    g = r1 * (1.0 - rho)
    if T_max is not None:
        if K is None or K >= T_max:
            c = _cycle_tuple(p, T_max, rej)
            return c[0], c[6], c[7], c[0], c[5], 0.0, False
        c = _cycle_tuple(p, K, rej)
        sk = c[0]
        fc, rem = divmod(T_max, K)
        wf = _gsum(sk, fc)
        sp = sk**fc
        if rem:
            t = _cycle_tuple(p, rem, rej)
            return sk, wf * c[6] + sp * t[6], wf * c[7] + sp * t[7], sp * t[0], wf * c[5] + sp * t[5], sk * wf, False
        return sk, wf * c[6], wf * c[7], sp, wf * c[5], sk * _gsum(sk, fc - 1), False

    if K is None:
        if g >= 1.0 - 1e-15:
            suw = saw = 0.0
            pt = r0 * (1.0 - rho)
        else:
            suw = r0 * (1.0 - rho) / (1.0 - g)
            saw, pt = (0.0, r0 * rho / (1.0 - g)) if ri >= 1.0 - 1e-15 else (r0 * rho / ((1.0 - ri) * (1.0 - g)), 0.0)
        pc, pw = _acc(p, suw, saw)
        return (pt, pc, pw, pt, math.inf, 0.0, True) if pt else (0.0, pc, pw, 0.0, 1.0 + suw + saw, 0.0, False)

    c = _cycle_tuple(p, K, rej)
    sk = c[0]
    if sk >= 1.0 - 1e-15:
        return sk, 0.0, 0.0, 1.0, math.inf, math.inf, True
    inv = 1.0 / (1.0 - sk)
    return sk, c[6] * inv, c[7] * inv, 0.0, c[5] * inv, sk * inv, False


def _point_core(tok_s, p, L_tok, C_reset, t_ver, K, T_max, B, mode, rc, frst):
    t_gen = L_tok * B / tok_s
    t_try = t_gen + t_ver
    b_rst = t_gen * C_reset if rc == "proportional" else (frst or 0.0)
    rej = _rej(p)
    sk, pc, pw, pf, tr, rs, trap = _renewal(p, K, T_max, rej)

    if mode == "static_lockstep":
        rst_s = b_rst
        if B == 1:
            bt = tr
            br = rs
            strag = None if T_max is None else (1.0 if T_max == 1 else _renewal(p, K, T_max - 1, rej)[3])
        else:
            bt, br, trap, strag = _lockstep_exp(rej, p[3], K, T_max, B, trap, sk)
    else:
        rst_s = (B if mode == "continuous_nonchunked_hol" else 1.0) * b_rst
        bt = tr
        br = rs
        strag = None
    eff_c = (rst_s / t_gen) if rc != "proportional" else (C_reset * (B if mode == "continuous_nonchunked_hol" else 1.0))

    far = pw / (pc + pw) if (pc + pw) > 0.0 else 0.0
    if trap:
        bs = et = etok = math.inf
        ch_vam = vs = vm = rsh = vsh = 0.0
        lpen = None
    else:
        bs = t_try * bt + rst_s * br
        et = bs / B
        cw = (t_try * tr + b_rst * rs) / B
        ch_vam = 60.0 * pc / cw if cw else 0.0
        vs = pc / et if et else 0.0
        vm = 60.0 * vs
        etok = L_tok * (tr + (eff_c * rs if rc == "proportional" else 0.0))
        rsh = rst_s * br / bs if bs else 0.0
        vsh = t_ver * bt / bs if bs else 0.0
        lpen = (ch_vam / vm) if (mode == "static_lockstep" and vm) else (1.0 if mode == "continuous_chunked" else None)

    return {
        "K": K, "K_label": "always_warm" if K is None else f"K={K}", "batch_size": B, "batch_mode": mode,
        "reset_cost_mode": rc, "effective_C_reset": eff_c, "cycle_survival_S_K": sk,
        "p_correct_accept": pc, "p_wrong_accept": pw, "p_unaccepted_fail": pf, "false_accept_rate": far,
        "expected_tries": tr, "expected_resets": rs, "expected_batch_tries": bt, "expected_batch_resets": br,
        "expected_tokens": etok, "expected_slot_time_s": bs, "expected_batch_time_s": bs, "expected_time_s": et,
        "batch_straggler_prob": strag, "reset_time_share": rsh, "verification_time_share": vsh,
        "verified_ans_per_sec": vs, "verified_ans_per_min": vm, "chunked_reference_verified_ans_per_min": ch_vam,
        "lockstep_penalty_vs_chunked": lpen, "is_trapped_forever": trap,
    }


def exact_point_metrics(
    *, tok_s: float, p0: float, q1: float, q_inf: float, rho: float, L_tok: float, C_reset: float, t_ver: float,
    pi_B: float, beta_v: float = 0.0, K: int | None = 2, T_max: int | None = None, batch_size: int = 1,
    batch_mode: str = DEFAULT_BATCH_MODE, t_reset_s: float | None = None, reset_cost_mode: str | None = None,
) -> dict[str, Any]:
    """Exact closed-form verified-throughput metrics for one cadence ``K``, batch size ``B``, and mode."""
    tok_s, p, L_tok, C_reset, t_ver, rc, frst = _vcore(tok_s, p0, q1, q_inf, rho, L_tok, C_reset, t_ver, pi_B, beta_v, reset_cost_mode, t_reset_s)
    return _point_core(tok_s, p, L_tok, C_reset, t_ver, None if K is None else _pint("K", K), None if T_max is None else _pint("T_max", T_max), _pint("batch_size", batch_size), _bmode(batch_mode), rc, frst)


# ---------------------------------------------------------------------------
# Batch Occupancy, Decimal UMA Buckets & Retry-Aware Soundness Threshold
# ---------------------------------------------------------------------------


def _occ_dict(batch_size=1, batch_mode=DEFAULT_BATCH_MODE, req=None, adm=None, obs=None, reason=None):
    B = _pint("batch_size", batch_size)
    mode = _bmode(batch_mode)
    ob = B if obs is None else _pint("observed_active_batch_size", obs)
    ab = ob if adm is None else _pint("admitted_batch_size", adm)
    rb = ab if req is None else _pint("requested_batch_size", req)
    if ob != B or ob > ab or ab > rb:
        raise ValueError(f"invalid batch hierarchy: B={B}, obs={ob}, adm={ab}, req={rb}")
    rs = []
    if ab < rb:
        rs.append(f"admitted_B ({ab}) < requested_B ({rb})")
    if ob < ab:
        rs.append(f"observed_active_B ({ob}) < admitted_B ({ab})")
    if reason and str(reason).strip():
        rs.append(str(reason).strip())
    return {"requested_B": rb, "admitted_B": ab, "observed_active_B": ob, "batch_mode": mode, "has_gap_or_clamp": bool(rs), "gap_reason": "; ".join(rs) if rs else None}


def evaluate_batch_occupancy(
    *, batch_size: int = 1, batch_mode: str = DEFAULT_BATCH_MODE, requested_batch_size: int | None = None,
    admitted_batch_size: int | None = None, observed_active_batch_size: int | None = None, batch_clamp_reason: str | None = None,
) -> BatchOccupancy:
    """Validate and summarize requested, admitted, and observed active batch size ``B``."""
    return BatchOccupancy(**_occ_dict(batch_size, batch_mode, requested_batch_size, admitted_batch_size, observed_active_batch_size, batch_clamp_reason))


def evaluate_uma_memory_fit(
    peak_mem_gb: float, *, uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    memory_buckets_gb: Sequence[int] = DEFAULT_MEMORY_BUCKETS_GB, live_free_mem_gb: float | None = None,
    batch_size: int | None = None, batch_mode: str = DEFAULT_BATCH_MODE, requested_batch_size: int | None = None,
    admitted_batch_size: int | None = None, observed_active_batch_size: int | None = None,
    batch_clamp_reason: str | None = None, _occ: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check measured full-job peak GB against 8/16/24/36/48 GB decimal buckets under <= 78-80% UMA policy."""
    peak = _fin("peak_mem_gb", peak_mem_gb, 0.0)
    frac = _fin("uma_policy_fraction", uma_policy_fraction, 0.0, 1.0, slo=True)
    if not memory_buckets_gb:
        raise ValueError("memory_buckets_gb must be non-empty")
    lf = None if live_free_mem_gb is None else _fin("live_free_mem_gb", live_free_mem_gb, 0.0)

    buckets = {}
    fits_list = []
    for raw_b in memory_buckets_gb:
        bg = _pint("memory_bucket_gb", raw_b)
        bud = bg * frac
        fits = peak <= bud + 1e-12
        if fits:
            fits_list.append(bg)
        buckets[f"{bg}GB"] = {"bucket_gb": bg, "policy_budget_gb": round(bud, 4), "fits": fits, "headroom_gb": round(bud - peak, 4), "utilization_of_total": round(peak / bg, 4)}

    occ = _occ
    if occ is None:
        eb = next((x for x in (batch_size, observed_active_batch_size, admitted_batch_size, requested_batch_size) if x is not None), None)
        if eb is not None:
            occ = _occ_dict(eb, batch_mode, requested_batch_size, admitted_batch_size, observed_active_batch_size, batch_clamp_reason)

    lh = {"measured": False, "live_free_mem_gb": None, "fits_live_headroom": None, "live_margin_gb": None} if lf is None else {"measured": True, "live_free_mem_gb": round(lf, 4), "fits_live_headroom": peak <= lf + 1e-12, "live_margin_gb": round(lf - peak, 4)}
    return {"peak_mem_gb": round(peak, 4), "uma_policy_fraction": frac, "fits_buckets_gb": fits_list, "min_fitting_bucket_gb": min(fits_list) if fits_list else None, "buckets": buckets, "live_headroom": lh, "batch_occupancy": occ}


def _max_sound_core(p, ac, K_vals, T_max):
    if ac <= 0.0 or not (p[0] or p[1] or p[2]):
        return 0.0
    if ac >= 1.0:
        return 1.0
    uk = list(dict.fromkeys(None if (T_max is not None and k is not None and k >= T_max) else k for k in K_vals))

    def _mf(pb):
        pp = (p[0], p[1], p[2], p[3], pb, p[5])
        rej = _rej(pp)
        best = 1.0
        for k in uk:
            _, pc, pw, _, _, _, _ = _renewal(pp, k, T_max, rej)
            f = pw / (pc + pw) if (pc + pw) else 1.0
            if f < best:
                best = f
        return best - ac

    f_hi = _mf(ac)
    if f_hi <= 1e-15:
        return ac
    lo, hi, f_lo, side, tol = 0.0, ac, -ac, 0, 1e-12 * max(1.0, ac)
    for _ in range(64):
        w = hi - lo
        if w <= tol:
            break
        sec = lo - f_lo * w / (f_hi - f_lo) if f_hi > f_lo else lo + 0.5 * w
        mid = sec if lo + 0.05 * w <= sec <= hi - 0.05 * w else lo + 0.5 * w
        fm = _mf(mid)
        if fm <= 0.0:
            lo = mid
            f_lo = fm
            if side == -1:
                f_hi *= 0.5
            side = -1
        else:
            hi = mid
            f_hi = fm
            if side == 1:
                f_lo *= 0.5
            side = 1
    return lo


def max_sound_pi_B(
    *, p0: float, q1: float, q_inf: float, rho: float, alpha_cap: float = 0.05, beta_v: float = 0.0,
    K_values: Sequence[int | None] = DEFAULT_K_VALUES, T_max: int | None = None,
) -> float:
    """Exact largest ``pi_B in [0, alpha_cap]`` achieving retry-aware ``min_K FAR(K, pi_B) <= alpha_cap``."""
    p = _vprobs(p0, q1, q_inf, rho, 0.0, beta_v)
    ac = _fin("alpha_cap", alpha_cap, 0.0, 1.0)
    if not K_values:
        raise ValueError("K_values must be non-empty")
    return _max_sound_core(p, ac, [None if k is None else _pint("K", k) for k in K_values], None if T_max is None else _pint("T_max", T_max))


# ---------------------------------------------------------------------------
# Full Systems Master Verified-Throughput Curve & L_tok(b) Break-Even Solver
# ---------------------------------------------------------------------------


def _rank(d, field):
    return (d[field], d["p_correct_accept"], d["K"] is None, -d["expected_resets"])


def verified_throughput_curve(
    tok_s: float, p0: float, q1: float, rho: float, L_tok: float, C_reset: float, t_ver: float,
    pi_B: float, alpha_cap: float = 0.05, *, q_inf: float = 0.02, beta_v: float = 0.0,
    K_values: Sequence[int | None] = DEFAULT_K_VALUES, T_max: int | None = None, batch_size: int = 1,
    batch_mode: str = DEFAULT_BATCH_MODE, requested_batch_size: int | None = None,
    admitted_batch_size: int | None = None, observed_active_batch_size: int | None = None,
    batch_clamp_reason: str | None = None, t_reset_s: float | None = None, reset_cost_mode: str | None = None,
    baseline_L_tok: float | None = None, peak_mem_gb: float | None = None,
    uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    memory_buckets_gb: Sequence[int] = DEFAULT_MEMORY_BUCKETS_GB, live_free_mem_gb: float | None = None,
) -> dict[str, Any]:
    """Compute exact closed-form Systems Master Composition verified-throughput curve across ``K`` values."""
    tok_s, p, L_tok, C_reset, t_ver, rc, frst = _vcore(tok_s, p0, q1, q_inf, rho, L_tok, C_reset, t_ver, pi_B, beta_v, reset_cost_mode, t_reset_s)
    p0, q1, qi, rho, pi_B, bv = p
    ac = _fin("alpha_cap", alpha_cap, 0.0, 1.0)
    if not K_values:
        raise ValueError("K_values must be non-empty")
    vk = [None if k is None else _pint("K", k) for k in K_values]
    T_max = None if T_max is None else _pint("T_max", T_max)
    occ = _occ_dict(batch_size, batch_mode, requested_batch_size, admitted_batch_size, observed_active_batch_size, batch_clamp_reason)
    B = occ["observed_active_B"]
    mode = occ["batch_mode"]
    infl = 1.0 if baseline_L_tok is None else L_tok / _fin("baseline_L_tok", baseline_L_tok, 0.0, slo=True)

    blind = pi_B > ac + 1e-15
    points = []
    wcache = None
    for k in vk:
        is_w = (k is None) or (T_max is not None and k >= T_max)
        if is_w and wcache is not None:
            pt = {**wcache, "K": k, "K_label": "always_warm" if k is None else f"K={k}"}
        else:
            pt = _point_core(tok_s, p, L_tok, C_reset, t_ver, k, T_max, B, mode, rc, frst)
            pt["soundness_eligible"] = (not blind) and (pt["false_accept_rate"] <= ac + 1e-15)
            if is_w:
                wcache = pt
        points.append(pt)

    t_gen = L_tok * B / tok_s
    eff_c = points[0]["effective_C_reset"]
    max_far = max(pt["false_accept_rate"] for pt in points)
    warnings = []
    reason = rec_pt = ch_pt = ls_pen = sk_pen = None
    hol_shift = False
    elig = [] if blind else [pt for pt in points if pt["soundness_eligible"]]
    if not elig:
        blocked = True
        status = "BLOCKED_VERIFIER_BLIND_SPOT" if blind else "BLOCKED_FAR_AMPLIFICATION"
        reason = "pi_B_exceeds_alpha_cap" if blind else "retry_far_amplification_exceeds_alpha_cap"
        sth = _max_sound_core(p, ac, vk, T_max)
        warnings.append(f"FAIL-CLOSED {status}: pi_B={pi_B:.4f}, alpha_cap={ac:.4f}, threshold={sth:.4f}.")
    else:
        blocked = False
        status = "SOUND_DETERMINISTIC" if not pi_B else "SOUND_BOUNDED_VERIFIER"
        rec_pt = max(elig, key=lambda d: _rank(d, "verified_ans_per_min"))
        sth = ac if (not pi_B and 1 in vk and not bv and p0 >= ((1.0 - ac) / (2.0 - ac) if ac < 1.0 else 0.0)) else _max_sound_core(p, ac, vk, T_max)
        if len(elig) < len(points):
            warnings.append(f"Some K values excluded (FAR > alpha_cap={ac:.4f}).")
        if mode == "continuous_chunked":
            ch_pt = rec_pt
            ls_pen = sk_pen = 1.0
        else:
            ch_pt = max(elig, key=lambda d: _rank(d, "chunked_reference_verified_ans_per_min"))
            if mode == "continuous_nonchunked_hol" and B >= 2 and rec_pt["K"] != ch_pt["K"]:
                hol_shift = True
                tag = "HOL_PREFILL_K_STAR_FLIP" if (rec_pt["K"] is None and ch_pt["K"] is not None) else "HOL_PREFILL_K_STAR_SHIFT"
                warnings.append(f"{tag}: B={B}, {ch_pt['K_label']} -> {rec_pt['K_label']}.")
            elif mode == "static_lockstep":
                sk_pen = rec_pt["lockstep_penalty_vs_chunked"]
                rv = rec_pt["verified_ans_per_min"]
                ls_pen = ch_pt["chunked_reference_verified_ans_per_min"] / rv if rv else None
                if B >= 4 and ls_pen is not None and ls_pen >= 1.5:
                    warnings.append(f"STATIC_LOCKSTEP_STRAGGLER_PENALTY: B={B} loses {ls_pen:.2f}x.")

    if infl > 1.0:
        warnings.append(f"TOKEN_INFLATION_BILLED: {infl:.3f}x.")
    if occ["has_gap_or_clamp"]:
        warnings.append(f"BATCH_OCCUPANCY_GAP: {occ['gap_reason']}.")

    uma = None if peak_mem_gb is None else evaluate_uma_memory_fit(peak_mem_gb, uma_policy_fraction=uma_policy_fraction, memory_buckets_gb=memory_buckets_gb, live_free_mem_gb=live_free_mem_gb, _occ=occ)
    r = rec_pt or {}
    c = ch_pt or {}
    return {
        "inputs": {"tok_s": tok_s, "per_slot_tok_s": tok_s / B, "t_gen_slot_s": t_gen, "p0": p0, "q1": q1, "q_inf": qi, "rho": rho, "L_tok": L_tok, "baseline_L_tok": baseline_L_tok, "token_inflation_ratio": infl, "C_reset": C_reset, "reset_cost_mode": rc, "t_reset_s": frst, "effective_C_reset": eff_c, "reset_time_per_reset_slot_s": eff_c * t_gen, "t_ver": t_ver, "pi_B": pi_B, "beta_v": bv, "alpha_cap": ac, "T_max": T_max, "batch_size": B, "batch_mode": mode},
        "batch_occupancy": occ, "soundness_blocked": blocked, "soundness_status": status, "blocked_reason": reason,
        "sound_pi_B_threshold": sth, "max_realized_far": max_far, "warnings": warnings,
        "recommended_K": r.get("K"), "recommended_K_label": r.get("K_label"),
        "recommended_verified_ans_per_sec": r.get("verified_ans_per_sec"), "recommended_verified_ans_per_min": r.get("verified_ans_per_min"),
        "chunked_reference_recommended_K": c.get("K"), "chunked_reference_verified_ans_per_min": c.get("chunked_reference_verified_ans_per_min"),
        "hol_shifted_K_star": hol_shift, "lockstep_penalty_vs_chunked": ls_pen, "lockstep_same_K_penalty_vs_chunked": sk_pen,
        "uma_memory_fit": uma, "curve": points,
    }


def _prep_pt(src, L, bs, bm):
    return (
        *_vcore(src["tok_s"], src["p0"], src["q1"], src.get("q_inf", 0.02), src["rho"], L, src["C_reset"], src["t_ver"], src["pi_B"], src.get("beta_v", 0.0), src.get("reset_cost_mode"), src.get("t_reset_s")),
        _pint("batch_size", src.get("batch_size", 1) if bs is None else bs),
        _bmode(src.get("batch_mode", DEFAULT_BATCH_MODE) if bm is None else bm),
    )


def token_inflation_breakeven_multiplier(
    baseline_params: Mapping[str, Any], candidate_params: Mapping[str, Any], *,
    K_base: int | None = 2, K_cand: int | None = 2, T_max: int | None = 4,
    batch_size: int | None = None, batch_mode: str | None = None, alpha_cap: float = 0.05,
    multipliers: Sequence[float] = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0),
) -> dict[str, Any]:
    """Exact closed-form ``L_tok(b)`` break-even multiplier ``m*`` where candidate VAM == baseline VAM."""
    ac = _fin("alpha_cap", alpha_cap, 0.0, 1.0)
    Kb = None if K_base is None else _pint("K_base", K_base)
    Kc = None if K_cand is None else _pint("K_cand", K_cand)
    Tm = None if T_max is None else _pint("T_max", T_max)
    btok, bp, lb, bc, btv, brc, bfr, bb, bm = _prep_pt(baseline_params, baseline_params["L_tok"], batch_size, batch_mode)
    ctok, cp, _, cc, ctv, crc, cfr, cb, cm = _prep_pt(candidate_params, lb, batch_size, batch_mode)
    bvam = _point_core(btok, bp, lb, bc, btv, Kb, Tm, bb, bm, brc, bfr)["verified_ans_per_min"]
    cand_iso = _point_core(ctok, cp, lb, cc, ctv, Kc, Tm, cb, cm, crc, cfr)
    cvam = cand_iso["verified_ans_per_min"]

    c_blk = cp[4] > ac + 1e-15 or cand_iso["false_accept_rate"] > ac + 1e-15
    et = cand_iso["expected_batch_tries"]
    er = cand_iso["expected_batch_resets"]
    hol = cb if cm == "continuous_nonchunked_hol" else 1.0
    sa = (lb / ctok) * (et + (hol * cc * er if crc == "proportional" else 0.0))
    fd = (ctv * et + (0.0 if crc == "proportional" else hol * (cfr or 0.0) * er)) / cb
    m_raw = ((60.0 * cand_iso["p_correct_accept"] / bvam - fd) / sa) if (bvam and sa and cand_iso["p_correct_accept"]) else math.nan
    m_star = m_raw if (math.isfinite(m_raw) and m_raw > 0.0) else None

    def _ev(L):
        return _point_core(ctok, cp, L, cc, ctv, Kc, Tm, cb, cm, crc, cfr)["verified_ans_per_min"]

    grid = []
    for mult in multipliers:
        mv = _fin("multiplier", mult, 0.0, slo=True)
        vm = _ev(mv * lb)
        rat = vm / bvam if bvam else 0.0
        grid.append({"L_tok_multiplier": mv, "candidate_L_tok": round(mv * lb, 2), "candidate_verified_ans_per_min": round(vm, 6), "baseline_verified_ans_per_min": round(bvam, 6), "vam_ratio_vs_baseline": round(rat, 6), "candidate_wins": (not c_blk) and rat > 1.0})

    return {
        "baseline_verified_ans_per_min": bvam, "candidate_iso_L_tok_verified_ans_per_min": cvam,
        "iso_L_tok_vam_ratio": cvam / bvam if bvam else None,
        "reset_cost_mode": crc, "batch_size": cb, "batch_mode": cm, "candidate_soundness_blocked": c_blk,
        "breakeven_L_tok_multiplier_m_star": m_star, "breakeven_candidate_L_tok": None if m_star is None else m_star * lb,
        "breakeven_verification_abs_err": abs(_ev(m_star * lb) / bvam - 1.0) if (m_star is not None and bvam) else None,
        "sensitivity_grid": grid,
    }


# ---------------------------------------------------------------------------
# Thin Outcome-Benchmark Integration Helper (`scripts/benchmark_outcomes.py`)
# ---------------------------------------------------------------------------


def _pick(srcs, keys, want_int=False):
    for m in srcs:
        for k in keys:
            v = m.get(k)
            if not isinstance(v, bool) and ((isinstance(v, int) and v >= 1) if want_int else (isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0)):
                return v if want_int else float(v)
    return None


def _fdef(m, k, d, lo=None, hi=None):
    v = m.get(k)
    f = float(v) if (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) else d
    return min(hi, max(lo, f)) if (lo is not None and hi is not None) else (max(lo, f) if lo is not None else f)


def _sum_rec(rec, base_l, frac, live_free):
    diag = rec.get("diagnostics")
    if not hasattr(diag, "get"):
        diag = {}
    vt = diag.get("verified_throughput")
    if not hasattr(vt, "get"):
        vt = {}
    srcs = (vt, diag)
    ob = _pick(srcs, ("observed_active_batch_size", "observed_batch_size", "largest_batch_used", "batch_size"), True)
    ab = _pick(srcs, ("admitted_batch_size", "batch_size_admitted", "batch_size"), True) or ob
    rb = _pick(srcs, ("requested_batch_size", "batch_size_requested"), True) or ab
    ob = ob or ab or rb or 1
    ab = max(ob, ab or ob)
    rb = max(ab, rb or 1)

    rm = vt.get("batch_mode") or diag.get("batch_mode")
    if isinstance(rm, str) and rm in VALID_BATCH_MODES:
        mode = rm
    else:
        dp = diag.get("decode_path")
        raw = [dp] if isinstance(dp, str) else (dp if isinstance(dp, (list, tuple, set)) else ())
        s = " ".join(str(x).strip().lower() for x in raw if x is not None)
        if "nonchunked_hol" in s:
            mode = "continuous_nonchunked_hol"
        elif "static" in s and "rolling" not in s and "chunked" not in s:
            mode = "static_lockstep"
        else:
            mode = "continuous_chunked"

    cr = vt.get("batch_clamp_reason") or diag.get("batch_clamp_reason")
    occ = _occ_dict(ob, mode, rb, ab, ob, cr)

    mem4 = rec.get("memory_4bucket_gb")
    peak_gb = None
    if hasattr(mem4, "get"):
        for ks in (("peak_combined_with_model_mapped_gb", "peak_footprint_gb", "combined_with_model_mapped_gb"), ("mlx_peak_gb", "max_rss_gb")):
            pv = max(_fdef(mem4, k, 0.0) for k in ks)
            if pv > 0.0:
                peak_gb = pv
                break

    pi_b = _fin("pi_B", _fdef(vt, "pi_B", _fdef(diag, "verifier_pi_B", 0.0)), 0.0, 1.0)
    ac = _fin("alpha_cap", _fdef(vt, "alpha_cap", _fdef(diag, "verifier_alpha_cap", 0.05)), 0.0, 1.0)
    ni = _pick((rec,), ("n_items",)) or 0.0
    wl = _pick((rec,), ("wall_sec",))
    tt = _pick((diag,), ("total_completion_tokens", "completion_tokens", "total_generated_tokens"))
    lt = _pick(srcs, ("L_tok", "avg_completion_tokens", "mean_generated_tokens", "avg_generated_tokens", "tokens_per_page")) or (tt / ni if tt and ni else None)
    ts = _pick(srcs, ("tok_s", "decode_tok_s", "completion_tokens_per_sec", "e2e_tok_s")) or (tt / wl if tt and wl else (lt * ni / wl if lt and ni and wl else None))

    if any(k in vt for k in ("q1", "rho", "C_reset", "t_reset_s", "K_values", "T_max", "tok_s")) and ts and lt:
        v = lambda k, d, hi=1.0: _fdef(vt, k, d, 0.0, hi)
        p0 = v("p0", _fdef(rec, "objective_score_e2e", 0.0))
        r = verified_throughput_curve(
            ts, p0, v("q1", p0), v("rho", 0.45), lt, v("C_reset", 0.25, None), v("t_ver", 0.05, None), pi_b, ac,
            q_inf=v("q_inf", 0.02), beta_v=v("beta_v", 0.0, 0.999999),
            K_values=vt.get("K_values") or DEFAULT_K_VALUES, T_max=vt["T_max"] if "T_max" in vt else 4,
            batch_size=ob, batch_mode=mode, requested_batch_size=rb, admitted_batch_size=ab, batch_clamp_reason=cr,
            t_reset_s=vt.get("t_reset_s"), reset_cost_mode=vt.get("reset_cost_mode"),
            baseline_L_tok=base_l, peak_mem_gb=peak_gb, uma_policy_fraction=frac, live_free_mem_gb=live_free,
        )
        return r, "markov_renewal_curve", round(lt, 2), round(r["inputs"]["token_inflation_ratio"], 4)

    eot = _fdef(rec, "effective_outcome_per_sec", 0.0, 0.0)
    blk = pi_b > ac + 1e-15
    infl = (lt / base_l) if (lt and base_l) else 1.0
    warn = ([f"FAIL-CLOSED BLIND-SPOT BLOCK: pi_B={pi_b:.4f} > alpha_cap={ac:.4f}."] if blk else []) + ([f"TOKEN_INFLATION_OBSERVED: {infl:.3f}x."] if infl > 1.0 and lt and base_l else [])
    r = {
        "recommended_verified_ans_per_sec": None if blk else round(eot, 6),
        "recommended_verified_ans_per_min": None if blk else round(60.0 * eot, 4),
        "soundness_blocked": blk, "blocked_reason": "pi_B_exceeds_alpha_cap" if blk else None,
        "soundness_status": "BLOCKED_VERIFIER_BLIND_SPOT" if blk else ("SOUND_DETERMINISTIC" if not pi_b else "SOUND_BOUNDED_VERIFIER"),
        "sound_pi_B_threshold": ac, "hol_shifted_K_star": False, "batch_occupancy": occ, "warnings": warn,
        "uma_memory_fit": None if peak_gb is None else evaluate_uma_memory_fit(peak_gb, uma_policy_fraction=frac, live_free_mem_gb=live_free, _occ=occ),
    }
    return r, "empirical_eot", (None if lt is None else round(lt, 2)), round(infl, 4)


def summarize_outcome_pair_verified_throughput(
    baseline_record: Mapping[str, Any], candidate_record: Mapping[str, Any], *,
    uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION, live_free_mem_gb: float | None = None,
) -> dict[str, Any]:
    """Compute additive verified-throughput and UMA bucket-fit enrichment for an outcome comparison pair."""
    b, _, b_lt, _ = _sum_rec(baseline_record, None, uma_policy_fraction, live_free_mem_gb)
    c, c_mode, _, c_infl = _sum_rec(candidate_record, b_lt, uma_policy_fraction, live_free_mem_gb)
    any_blk = bool(b["soundness_blocked"] or c["soundness_blocked"])
    bv = b["recommended_verified_ans_per_min"]
    cv = c["recommended_verified_ans_per_min"]
    bvm = None if bv is None else round(bv, 4)
    cvm = None if cv is None else round(cv, 4)
    ratio = round(cv / bv, 4) if (not any_blk and bv and cv is not None) else None
    comb_st = c["soundness_status"] if _SEV.get(str(c["soundness_status"]), 0) >= _SEV.get(str(b["soundness_status"]), 0) else b["soundness_status"]
    return {
        "baseline_verified_answers_per_min": bvm, "candidate_verified_answers_per_min": cvm,
        "effective_verified_throughput": {
            "accounting_mode": c_mode, "baseline_ans_per_sec": b["recommended_verified_ans_per_sec"],
            "candidate_ans_per_sec": c["recommended_verified_ans_per_sec"], "baseline_answers_per_min": bvm,
            "candidate_answers_per_min": cvm, "ratio": ratio, "token_inflation_ratio": c_infl,
            "candidate_recommended_K": c.get("recommended_K"), "candidate_recommended_K_label": c.get("recommended_K_label"),
            "soundness_blocked": any_blk, "soundness_status": comb_st,
            "blocked_reason": c["blocked_reason"] or b["blocked_reason"],
            "sound_pi_B_threshold": round(c["sound_pi_B_threshold"], 6),
            "hol_shifted_K_star": c["hol_shifted_K_star"], "lockstep_penalty_vs_chunked": c.get("lockstep_penalty_vs_chunked"),
            "baseline_batch_occupancy": b["batch_occupancy"], "candidate_batch_occupancy": c["batch_occupancy"],
            "warnings": list(dict.fromkeys([*b["warnings"], *c["warnings"]])),
        },
        "uma_bucket_fit": {"baseline": b["uma_memory_fit"], "candidate": c["uma_memory_fit"]},
    }
