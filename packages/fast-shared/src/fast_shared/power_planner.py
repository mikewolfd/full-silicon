"""Bonferroni ratio-linearization power planner & leave-one-out sign-reversal audit (`fs-n6wy`).

Pure Python stdlib + NumPy implementation (zero MLX, zero ``pyarrow`` imports).
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceABC
import math
from numbers import Integral, Real
from statistics import NormalDist
import sys
from typing import Any, Iterable, Sequence

import numpy as np

_STD_NORMAL = NormalDist()
_ZERO_SUM_EPS_MULT = 4.0 * sys.float_info.epsilon
_DIRECT_FSUM_MAX_UNITS = 4096


def _safe_fsum(values: Iterable[float], *, label: str) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows float64") from exc
    if not math.isfinite(total):
        raise ValueError(f"{label} is not finite: {total!r}")
    return total


def _as_finite_1d_f64(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be a 1D numeric sequence, not {type(values).__name__}")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _validate_labels(
    labels: Sequence[str],
    *,
    name: str,
    expected_len: int,
) -> list[str]:
    if isinstance(labels, (str, bytes, bytearray, memoryview)) or not isinstance(
        labels, SequenceABC
    ):
        raise TypeError(f"{name} must be a sequence of strings, not {type(labels).__name__}")
    if len(labels) != expected_len:
        raise ValueError(f"{name} length ({len(labels)}) != data length ({expected_len})")
    out: list[str] = []
    for idx, val in enumerate(labels):
        if not isinstance(val, str):
            raise TypeError(f"{name}[{idx}] must be a str, got {type(val).__name__}")
        out.append(val)
    return out


def _signed_with_tol(value: float, sum_abs: float) -> int:
    tol = _ZERO_SUM_EPS_MULT * sum_abs
    if value > tol:
        return 1
    if value < -tol:
        return -1
    return 0


def bonferroni_ratio_power(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    target_half_width: float = 0.025,
    num_comparisons: int = 1,
    alpha: float = 0.05,
    group_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Paired delta-method ratio interval & Bonferroni-adjusted independent sample sizing.

    Computes ``r = sum(y) / sum(x)`` (requiring ``sum(x) > 0``) and linearized influence
    scores ``z_i = (y_i - r * x_i) / mean(x)``. When ``group_ids`` is supplied, ``x`` and
    ``y`` are summed within each group first so repeated templates/pages remain one cluster.
    """
    x_arr = _as_finite_1d_f64(x, name="x")
    y_arr = _as_finite_1d_f64(y, name="y")
    if x_arr.size != y_arr.size:
        raise ValueError(f"x ({x_arr.size}) and y ({y_arr.size}) length mismatch")

    if isinstance(target_half_width, bool) or not isinstance(target_half_width, Real):
        raise TypeError(
            f"target_half_width must be a positive finite float, got {type(target_half_width).__name__}"
        )
    thw = float(target_half_width)
    if not math.isfinite(thw) or thw <= 0.0:
        raise ValueError(f"target_half_width must be positive and finite, got {target_half_width!r}")

    if isinstance(num_comparisons, bool) or not isinstance(num_comparisons, Integral):
        raise TypeError(
            f"num_comparisons must be a positive int, got {type(num_comparisons).__name__}"
        )
    m_comp = int(num_comparisons)
    if m_comp < 1:
        raise ValueError(f"num_comparisons must be >= 1, got {m_comp}")

    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(f"alpha must be a float in (0, 1), got {type(alpha).__name__}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must be finite and strictly in (0, 1), got {alpha!r}")

    try:
        m_comp_f = float(m_comp)
    except OverflowError as exc:
        raise ValueError(
            f"alpha / (2 * num_comparisons) underflows to 0 for alpha={alpha_f!r}, "
            f"num_comparisons={m_comp!r}"
        ) from exc
    tail_p = alpha_f / (2.0 * m_comp_f)
    if not math.isfinite(tail_p) or tail_p <= 0.0 or tail_p >= 0.5:
        raise ValueError(
            f"alpha / (2 * num_comparisons) underflowed or is out of (0, 0.5): "
            f"alpha={alpha_f!r}, num_comparisons={m_comp!r}, tail_p={tail_p!r}"
        )

    n_items = int(x_arr.size)
    if group_ids is not None:
        g_labels = _validate_labels(group_ids, name="group_ids", expected_len=n_items)
        group_x: dict[str, list[float]] = {}
        group_y: dict[str, list[float]] = {}
        for gid, xv, yv in zip(g_labels, x_arr.tolist(), y_arr.tolist()):
            group_x.setdefault(gid, []).append(xv)
            group_y.setdefault(gid, []).append(yv)
        xg = np.asarray(
            [_safe_fsum(vals, label=f"group sum(x)[{gid!r}]") for gid, vals in group_x.items()],
            dtype=np.float64,
        )
        yg = np.asarray(
            [_safe_fsum(vals, label=f"group sum(y)[{gid!r}]") for gid, vals in group_y.items()],
            dtype=np.float64,
        )
    else:
        xg = x_arr
        yg = y_arr

    n_indep = int(xg.size)
    if n_indep < 2:
        raise ValueError(
            f"At least 2 independent units/groups are required for variance estimation, got {n_indep}"
        )

    sum_x = _safe_fsum(xg.tolist(), label="sum(x)")
    sum_y = _safe_fsum(yg.tolist(), label="sum(y)")
    if sum_x <= 0.0:
        raise ValueError(f"sum(x) must be strictly positive, got {sum_x!r}")

    mean_x = sum_x / float(n_indep)
    if not math.isfinite(mean_x) or mean_x <= 0.0:
        raise ValueError(f"mean(x) must be finite and strictly positive, got {mean_x!r}")
    ratio = sum_y / sum_x
    if not math.isfinite(ratio):
        raise ValueError(f"ratio sum(y)/sum(x) is not finite: {ratio!r}")

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        z = (yg - ratio * xg) / mean_x
        if not np.all(np.isfinite(z)):
            raise ValueError("Linearized ratio scores overflowed float64")
        sd_z = float(np.std(z, ddof=1))
        if not math.isfinite(sd_z):
            raise ValueError(
                f"Linearized score standard deviation overflows float64: {sd_z!r}"
            )
        y_scale = float(np.max(np.abs(yg))) / mean_x
        x_scale = abs(ratio) * (float(np.max(np.abs(xg))) / mean_x)
        zero_tol = 1e-15 * max(y_scale, x_scale)
    if math.isfinite(zero_tol) and sd_z <= zero_tol:
        sd_z = 0.0

    # Use lower tail symmetry for full precision when alpha / (2 * m_comp) is very small.
    z_crit = -float(_STD_NORMAL.inv_cdf(tail_p))
    se = sd_z / math.sqrt(float(n_indep))
    half_width = z_crit * se
    if not math.isfinite(half_width):
        raise ValueError(f"Confidence half-width overflows float64: {half_width!r}")
    ci_low = ratio - half_width
    ci_high = ratio + half_width
    if not (math.isfinite(ci_low) and math.isfinite(ci_high)):
        raise ValueError("Confidence interval bounds overflow float64")

    if sd_z == 0.0:
        req_n = 0
    else:
        try:
            scaled_n = (z_crit * sd_z) / thw
            if not math.isfinite(scaled_n):
                raise OverflowError("z_crit * sd_z / target_half_width overflowed")
            req_n_sq = scaled_n * scaled_n
            if not math.isfinite(req_n_sq):
                raise OverflowError("(z_crit * sd_z / target_half_width)**2 overflowed")
            req_n = int(math.ceil(req_n_sq))
        except OverflowError as exc:
            raise ValueError(
                "required_independent_n overflows float64 for the given variance and target_half_width"
            ) from exc
    meets_target = bool(half_width <= thw)

    return {
        "ratio": float(ratio),
        "n_items": n_items,
        "n_independent": n_indep,
        "sum_x": float(sum_x),
        "sum_y": float(sum_y),
        "mean_x": float(mean_x),
        "sd_z": float(sd_z),
        "se": float(se),
        "alpha": float(alpha_f),
        "num_comparisons": m_comp,
        "bonferroni_alpha": float(alpha_f / m_comp_f),
        "z_crit": float(z_crit),
        "half_width": float(half_width),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "target_half_width": float(thw),
        "required_independent_n": req_n,
        "meets_target": meets_target,
    }


def plan_paired_comparison_power(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    num_comparisons: int = 1,
    alpha: float = 0.05,
    gain_half_width: float = 0.025,
    guard_half_width: float = 0.010,
    group_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return paired Bonferroni ratio power plans for 5% gain (<=2.5 pp) and 2% guard (<=1.0 pp)."""
    gain = bonferroni_ratio_power(
        x,
        y,
        target_half_width=gain_half_width,
        num_comparisons=num_comparisons,
        alpha=alpha,
        group_ids=group_ids,
    )
    guard = bonferroni_ratio_power(
        x,
        y,
        target_half_width=guard_half_width,
        num_comparisons=num_comparisons,
        alpha=alpha,
        group_ids=group_ids,
    )
    return {
        "gain_5pct": gain,
        "guard_2pct": guard,
        "ratio": gain["ratio"],
        "n_items": gain["n_items"],
        "n_independent": gain["n_independent"],
        "alpha": gain["alpha"],
        "num_comparisons": gain["num_comparisons"],
    }


def leave_one_out_sign_audit(
    deltas: Sequence[float] | np.ndarray,
    *,
    ids: Sequence[str] | None = None,
    group_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit whether dropping any single item or group reverses or zeroes a pooled mean.

    When ``group_ids`` is supplied, item deltas are summed within each group first (matching
    cluster-level aggregation in :func:`bonferroni_ratio_power`).
    """
    arr = _as_finite_1d_f64(deltas, name="deltas")
    n_items = int(arr.size)
    item_ids = (
        _validate_labels(ids, name="ids", expected_len=n_items)
        if ids is not None
        else [f"item_{i}" for i in range(n_items)]
    )

    if group_ids is not None:
        g_labels = _validate_labels(group_ids, name="group_ids", expected_len=n_items)
        buckets: dict[str, list[float]] = {}
        for gid, dv in zip(g_labels, arr.tolist()):
            buckets.setdefault(gid, []).append(dv)
        unit_ids = list(buckets.keys())
        unit_vals = [
            _safe_fsum(vals, label=f"group sum(deltas)[{gid!r}]")
            for gid, vals in buckets.items()
        ]
        unit_counts = [len(vals) for vals in buckets.values()]
        grouped = True
    else:
        unit_ids = item_ids
        unit_vals = arr.tolist()
        unit_counts = [1] * n_items
        grouped = False

    m = len(unit_vals)
    if m < 2:
        raise ValueError(
            f"At least 2 items/groups are required for leave-one-out audit, got {m}"
        )

    abs_vals = [abs(v) for v in unit_vals]
    full_sum = _safe_fsum(unit_vals, label="sum(deltas)")
    full_sum_abs = _safe_fsum(abs_vals, label="sum(|deltas|)")
    full_mean = full_sum / float(m)
    if not math.isfinite(full_mean):
        raise ValueError(f"full_mean is not finite: {full_mean!r}")
    full_sign = _signed_with_tol(full_sum, full_sum_abs)

    use_direct_fsum = m <= _DIRECT_FSUM_MAX_UNITS
    if use_direct_fsum:
        tmp_vals = list(unit_vals)
        tmp_abs = list(abs_vals)
        prefix_sum = prefix_abs = suffix_sum = suffix_abs = []
    else:
        # Prefix/suffix sums keep LOO O(m) on very large cohorts, falling back to math.fsum
        # on close cancellations or overflow.
        tmp_vals = tmp_abs = []
        prefix_sum = [0.0] * (m + 1)
        prefix_abs = [0.0] * (m + 1)
        for i in range(m):
            prefix_sum[i + 1] = prefix_sum[i] + unit_vals[i]
            prefix_abs[i + 1] = prefix_abs[i] + abs_vals[i]
        suffix_sum = [0.0] * (m + 1)
        suffix_abs = [0.0] * (m + 1)
        for i in range(m - 1, -1, -1):
            suffix_sum[i] = suffix_sum[i + 1] + unit_vals[i]
            suffix_abs[i] = suffix_abs[i + 1] + abs_vals[i]

    denom = float(m - 1)
    per_item: list[dict[str, Any]] = []
    influential_ids: list[str] = []
    min_loo_mean = math.inf
    max_loo_mean = -math.inf
    max_abs_shift = 0.0

    for i in range(m):
        val = unit_vals[i]
        if use_direct_fsum:
            aval = abs_vals[i]
            tmp_vals[i] = 0.0
            tmp_abs[i] = 0.0
            loo_sum = _safe_fsum(tmp_vals, label="leave-one-out sum")
            loo_abs = _safe_fsum(tmp_abs, label="leave-one-out abs sum")
            tmp_vals[i] = val
            tmp_abs[i] = aval
        else:
            approx_sum = prefix_sum[i] + suffix_sum[i + 1]
            loo_abs = prefix_abs[i] + suffix_abs[i + 1]
            if (
                not math.isfinite(approx_sum)
                or not math.isfinite(loo_abs)
                or abs(approx_sum) <= 1e-6 * max(loo_abs, abs(val))
            ):
                loo_sum = _safe_fsum(
                    (unit_vals[j] for j in range(m) if j != i), label="leave-one-out sum"
                )
                loo_abs = _safe_fsum(
                    (abs_vals[j] for j in range(m) if j != i), label="leave-one-out abs sum"
                )
            else:
                loo_sum = approx_sum
        loo_mean = loo_sum / denom
        shift = loo_mean - full_mean
        if not (math.isfinite(loo_mean) and math.isfinite(shift)):
            raise ValueError(f"leave-one-out mean/shift overflowed for {unit_ids[i]!r}")
        abs_shift = abs(shift)
        loo_sign = _signed_with_tol(loo_sum, loo_abs)
        reverses = (full_sign > 0 and loo_sign <= 0) or (full_sign < 0 and loo_sign >= 0)
        if reverses:
            influential_ids.append(unit_ids[i])
        if loo_mean < min_loo_mean:
            min_loo_mean = loo_mean
        if loo_mean > max_loo_mean:
            max_loo_mean = loo_mean
        if abs_shift > max_abs_shift:
            max_abs_shift = abs_shift
        per_item.append(
            {
                "id": unit_ids[i],
                "value": float(val),
                "count": int(unit_counts[i]),
                "loo_sum": float(loo_sum),
                "loo_mean": float(loo_mean),
                "shift": float(shift),
                "abs_shift": float(abs_shift),
                "reverses_sign": bool(reverses),
            }
        )

    return {
        "n_items": n_items,
        "n_units": m,
        "grouped": grouped,
        "full_sum": float(full_sum),
        "full_mean": float(full_mean),
        "min_loo_mean": float(min_loo_mean),
        "max_loo_mean": float(max_loo_mean),
        "max_abs_shift": float(max_abs_shift),
        "sign_reversal": bool(influential_ids),
        "influential_ids": influential_ids,
        "per_item": per_item,
    }


__all__ = [
    "bonferroni_ratio_power",
    "leave_one_out_sign_audit",
    "plan_paired_comparison_power",
]
