"""Exact finite-sample Pareto-LTT-FST & Regime-Routed Cascade Calibration (Pure CPU / Stdlib + Lazy NumPy).

Canonical shared implementation (Theorem T3B-1 Part A) reused with zero duplication by both:
  - `fast_decision_models.calibration` (3-stage decision cascades & `DecisionCascadeScorer`), and
  - `fast_ocr.ocr_cascade_calibration` (3D OCR Split-CRC over `margin x D_clust x table_drift`).

Mathematical guarantees (all finite-sample exact, zero `scipy` or `mlx` dependencies):
  1. Exact Clopper-Pearson binomial p-values & upper confidence bounds reusing
     `fast_shared._selective_risk.{binom_cdf_le, clopper_pearson_ucb}` (conservatively super-uniform
     under arbitrary stage/threshold dependence, returning `1.0` strictly when `m == 0`).
  2. Berger's Intersection-Union Test (IUT) for simultaneous multi-risk control (`r_e2e` and `r_s1`)
     via `p_IUT = max(p_e2e, p_s1)` with zero Bonferroni tax across risk metrics.
  3. Disjoint two-split Pareto-LTT Fixed-Sequence Testing (`pareto_ltt_fst`):
     extracts the empirical Pareto frontier strictly on `D_design` (external dev proxy or
     data-independent split) and tests sequentially at full level `alpha` on strictly disjoint
     `D_cal` (zero post-selection leakage; exact finite-sample `FWER <= alpha`).
  4. Analytical crossover diagnostics (`compute_cascade_crossover_law`, Theorem A.2a / Prop A.2b /
     Design Rule A.2c) and zero-leakage pre-data router (`select_cascade_calibration_route`) plus
     exact union-bound `alpha_split_fallback` (`alpha_1 + alpha_2 = alpha`).
  5. Order-invariant log-space fixed-grid cluster betting e-values/p-values
     (`cluster_betting_p_value`, `cluster_betting_e_value`, `cluster_betting_ucb`,
     `cluster_betting_p_value_matrix`) and hedged disjoint-`D_design` mixture weighting
     (`compute_design_betting_weights`, mandatory uniform hedge floor `>= 0.10`) for exact
     finite-sample `FWER <= alpha` under arbitrary intra-cluster correlation (`rho in [0, 1]`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import TYPE_CHECKING, Any

from ._selective_risk import binom_cdf_le, clopper_pearson_ucb

if TYPE_CHECKING:
    import numpy as np


def _np() -> Any:
    import numpy as np

    return np


# ---------------------------------------------------------------------------
# 1. Input & Disjoint-Split Validation Helpers (Fail-Closed)
# ---------------------------------------------------------------------------


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    t = type(val)
    return t.__module__ == "numpy" and t.__name__ in ("bool", "bool_")


def _validate_unit_open(val: Any, *, name: str) -> float:
    if _is_bool_like(val):
        raise ValueError(f"{name} cannot be bool, got {val!r}.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in (0, 1), got {val!r}.") from exc
    if not math.isfinite(fv) or not (0.0 < fv < 1.0):
        raise ValueError(f"{name} must lie strictly in (0, 1), got {val!r}.")
    return fv


def _validate_unit_closed(val: Any, *, name: str) -> float:
    if _is_bool_like(val):
        raise ValueError(f"{name} cannot be bool, got {val!r}.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in [0, 1], got {val!r}.") from exc
    if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {val!r}.")
    return fv


def _validate_positive_int(val: Any, *, name: str, minimum: int = 1) -> int:
    if _is_bool_like(val) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}.")
    iv = int(val)
    if iv < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}.")
    return iv


def _coerce_nonbool_int_array(values: Any, *, name: str) -> np.ndarray:
    """Coerce an array of counts to int64, strictly rejecting bools, NaN/Inf, and non-integral floats."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be an integer array, got {type(values).__name__}.")
    raw_arr = np.asarray(values)
    if raw_arr.dtype == np.bool_:
        raise ValueError(f"{name} cannot have boolean dtype.")
    if np.issubdtype(raw_arr.dtype, np.integer):
        return raw_arr.astype(np.int64, copy=False)
    if raw_arr.dtype == object:
        for item in raw_arr.reshape(-1).tolist():
            if _is_bool_like(item):
                raise ValueError(f"{name} cannot contain bool values, got {item!r}.")
    try:
        arr_f = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer values.") from exc
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if not bool(np.all(arr_f == np.trunc(arr_f))):
        raise ValueError(f"{name} must contain exact integer counts (got fractional floats).")
    if arr_f.size > 0 and (float(np.min(arr_f)) < -(1 << 62) or float(np.max(arr_f)) > (1 << 62)):
        raise ValueError(f"{name} values exceed safe int64 range.")
    return arr_f.astype(np.int64)


def _validate_unique_ids(
    ids: Sequence[Any],
    *,
    expected_len: int,
    name: str,
    context: str,
) -> list[Any]:
    """Validate sample/page IDs: non-string sequence, exact length, hashable, and intra-split unique."""
    if isinstance(ids, (str, bytes, bytearray)):
        raise ValueError(f"{context}: {name} must be a sequence of sample identifiers.")
    id_list = list(ids)
    if len(id_list) != expected_len:
        raise ValueError(f"{context}: {name} length ({len(id_list)}) != split length ({expected_len}).")
    try:
        uniq = set(id_list)
    except TypeError as exc:
        raise ValueError(f"{context}: {name} entries must be hashable identifiers.") from exc
    if len(uniq) != len(id_list):
        raise ValueError(
            f"{context}: {name} contains {len(id_list) - len(uniq)} duplicate sample identifiers; "
            "all identifiers within a split must be unique."
        )
    return id_list


def _coerce_finite_1d_float64(values: Any, *, name: str, allow_inf: bool = False) -> np.ndarray:
    """Coerce a 1D numeric sequence/array to lossless float64, rejecting bools and NaN (and Inf unless allowed)."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D numeric sequence, got {type(values).__name__}.")
    raw_arr = np.asarray(values)
    if raw_arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape={raw_arr.shape}.")
    if raw_arr.dtype == np.bool_:
        raise ValueError(f"{name} cannot have boolean dtype.")
    if raw_arr.dtype == object:
        for idx, item in enumerate(raw_arr.tolist()):
            if _is_bool_like(item):
                raise ValueError(f"{name}[{idx}] cannot be bool, got {item!r}.")
    try:
        arr = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if allow_inf:
        if bool(np.any(np.isnan(arr))):
            raise ValueError(f"{name} contains NaN values.")
    else:
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return arr


def _coerce_1d_bool(values: Any, *, name: str) -> np.ndarray:
    """Coerce a 1D correctness/flag array to bool, strictly rejecting NaN and non-binary values."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D boolean sequence, got {type(values).__name__}.")
    raw_arr = np.asarray(values)
    if raw_arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape={raw_arr.shape}.")
    if raw_arr.dtype == np.bool_:
        return raw_arr.copy()
    if raw_arr.dtype == object:
        out = np.empty(raw_arr.shape[0], dtype=bool)
        for idx, item in enumerate(raw_arr.tolist()):
            if _is_bool_like(item):
                out[idx] = bool(item)
            elif isinstance(item, numbers.Integral) and int(item) in (0, 1):
                out[idx] = bool(int(item))
            else:
                raise ValueError(f"{name}[{idx}] must be bool or binary 0/1, got {item!r}.")
        return out
    try:
        arr_f = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain boolean or binary 0/1 values.") from exc
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if not bool(np.all((arr_f == 0.0) | (arr_f == 1.0))):
        raise ValueError(f"{name} must contain only boolean or binary 0/1 values.")
    return arr_f == 1.0


def validate_disjoint_splits(
    dev_raw_arrays: Sequence[Any],
    cal_raw_arrays: Sequence[Any],
    *,
    dev_coerced_arrays: Sequence[np.ndarray] | None = None,
    cal_coerced_arrays: Sequence[np.ndarray] | None = None,
    n_design: int,
    n_cal: int,
    dev_ids: Sequence[Any] | None = None,
    cal_ids: Sequence[Any] | None = None,
    context: str = "pareto_ltt_fst",
    min_duplicate_check_len: int = 8,
    min_unique_for_duplicate_check: int = 4,
    check_value_duplicates: bool = True,
) -> None:
    """Enforce strict disjointness between design (`dev`) and calibration (`cal`) splits (fail-closed).

    Rejects:
      1. Any overlap between explicit `dev_ids` and `cal_ids`, intra-split duplicate IDs, mismatched lengths, or one-sided IDs.
      2. Object identity (`dev_arr is cal_arr`) or overlapping NumPy memory (`np.shares_memory`).
      3. Bit-for-bit identical copied non-degenerate arrays of identical length `>= min_duplicate_check_len`
         (when `check_value_duplicates=True` and explicit IDs were not supplied).
    """
    np = _np()
    if (dev_ids is None) != (cal_ids is None):
        raise ValueError(
            f"{context}: both dev_ids and cal_ids must be provided together (got only one)."
        )
    if dev_ids is not None and cal_ids is not None:
        d_list = _validate_unique_ids(dev_ids, expected_len=n_design, name="dev_ids", context=context)
        c_list = _validate_unique_ids(cal_ids, expected_len=n_cal, name="cal_ids", context=context)
        overlap = set(d_list) & set(c_list)
        if overlap:
            sample_preview = sorted(repr(x) for x in list(overlap)[:5])
            raise ValueError(
                f"{context}: design/dev and calibration splits must be strictly disjoint; "
                f"found {len(overlap)} overlapping sample IDs (e.g. {', '.join(sample_preview)})."
            )

    for idx, (d_raw, c_raw) in enumerate(zip(dev_raw_arrays, cal_raw_arrays, strict=True)):
        if d_raw is c_raw and n_design > 0 and n_cal > 0:
            raise ValueError(
                f"{context}: design and calibration splits must be strictly disjoint "
                f"(input[{idx}] refers to the exact same object; never order the Pareto frontier on the calibration split)."
            )
        if isinstance(d_raw, np.ndarray) and isinstance(c_raw, np.ndarray):
            if d_raw.size > 0 and c_raw.size > 0 and bool(np.shares_memory(d_raw, c_raw)):
                raise ValueError(
                    f"{context}: design and calibration split input[{idx}] share overlapping memory; "
                    "splits must be strictly disjoint."
                )

    if (
        check_value_duplicates
        and dev_ids is None
        and cal_ids is None
        and dev_coerced_arrays is not None
        and cal_coerced_arrays is not None
        and n_design == n_cal
        and n_design >= min_duplicate_check_len
        and len(dev_coerced_arrays) == len(cal_coerced_arrays)
        and len(dev_coerced_arrays) > 0
    ):
        all_equal = all(
            bool(np.array_equal(da, ca))
            for da, ca in zip(dev_coerced_arrays, cal_coerced_arrays, strict=True)
        )
        if all_equal:
            max_unique = max(
                int(np.unique(da).size)
                for da in dev_coerced_arrays
                if da.dtype != np.bool_
            ) if any(da.dtype != np.bool_ for da in dev_coerced_arrays) else 0
            if max_unique >= min_unique_for_duplicate_check:
                raise ValueError(
                    f"{context}: design/dev and calibration splits are bit-for-bit identical copies "
                    f"(n={n_design}); never order the Pareto frontier on the calibration split."
                )


# Fixed data-independent 22-point betting grid in (0, 1]:
#   - 2 small-gamma anchors (0.01, 0.03) for large-D near-null alternatives (e.g. D=10,000)
#   - 20 exact Beta(1, 0.5) quantiles 1 - (1 - k/20)^2 (including gamma = 1.0) for high
#     finite-sample power across both low-rho and high-rho (rho -> 1) regimes.
DEFAULT_CLUSTER_BETTING_GAMMAS: tuple[float, ...] = (0.01, 0.03) + tuple(
    1.0 - (1.0 - float(k + 1) / 20.0) ** 2 for k in range(20)
)
MIN_DESIGN_BETTING_UNIFORM_HEDGE: float = 0.10
DEFAULT_DESIGN_BETTING_UNIFORM_HEDGE: float = 0.10
DEFAULT_DESIGN_BETTING_TEMPERING: float = 0.5
_WEIGHT_SUM_TOL: float = 1e-6


def _is_nan_value(val: Any) -> bool:
    if isinstance(val, float):
        return math.isnan(val)
    t = type(val)
    if t.__module__ == "numpy" and isinstance(val, numbers.Real) and not _is_bool_like(val):
        return math.isnan(float(val))
    return False


def _materialize_1d_sequence(values: Any, *, name: str) -> list[Any]:
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D sequence, got {type(values).__name__}.")
    if hasattr(values, "ndim"):
        ndim = int(values.ndim)
        if ndim != 1:
            raise ValueError(f"{name} must be 1D, got ndim={ndim}.")
        if hasattr(values, "dtype") and str(values.dtype) == "bool":
            raise ValueError(f"{name} cannot have boolean dtype.")
        return values.tolist()
    return list(values)


def _coerce_bounded_unit_losses(
    cluster_losses: Sequence[float] | Any,
    *,
    name: str = "cluster_losses",
    allow_empty: bool = False,
) -> list[float]:
    """Validate and coerce 1D losses to finite floats strictly in [0, 1] (pure stdlib)."""
    raw = _materialize_1d_sequence(cluster_losses, name=name)
    if not raw and not allow_empty:
        raise ValueError(f"{name} must be non-empty.")
    out: list[float] = []
    for idx, item in enumerate(raw):
        if _is_bool_like(item):
            raise ValueError(f"{name}[{idx}] cannot be bool, got {item!r}.")
        try:
            fv = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}[{idx}] must be numeric, got {item!r}.") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] must be finite (no NaN or Inf), got {item!r}.")
        if fv < 0.0 or fv > 1.0:
            raise ValueError(f"{name}[{idx}]={fv!r} lies outside [0, 1].")
        out.append(fv)
    return out


def _validate_uniform_hedge(uniform_hedge: Any, *, name: str = "uniform_hedge") -> float:
    if _is_bool_like(uniform_hedge):
        raise ValueError(f"{name} cannot be bool, got {uniform_hedge!r}.")
    try:
        hf = float(uniform_hedge)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in [{MIN_DESIGN_BETTING_UNIFORM_HEDGE}, 1.0], got {uniform_hedge!r}.") from exc
    if not math.isfinite(hf) or hf < MIN_DESIGN_BETTING_UNIFORM_HEDGE or hf > 1.0:
        raise ValueError(
            f"{name} must lie in [{MIN_DESIGN_BETTING_UNIFORM_HEDGE}, 1.0] "
            f"(mandatory uniform hedge floor to prevent unhedged Kelly bankruptcy), got {uniform_hedge!r}."
        )
    return hf


def _conservative_log_weights_stdlib(log_w_raw: list[float]) -> list[float]:
    """Normalize finite log-weights so `lse(log_w) <= 0.0` AND `sum(exp(log_w)) <= 1.0` in IEEE-754 float64.

    Uses bounded downward `math.nextafter(..., -math.inf)` nudges (typically 0-2 ULPs) so point-mass
    nulls `L_d == r0` yield exact `p == 1.0` across all grid sizes and simplex weight vectors.
    """
    max_lw = max(log_w_raw)
    lse = max_lw + math.log(math.fsum(sorted(math.exp(lw - max_lw) for lw in log_w_raw)))
    log_w = [lw - lse for lw in log_w_raw]
    for _ in range(16):
        max_n = max(log_w)
        lse_chk = max_n + math.log(math.fsum(sorted(math.exp(lw - max_n) for lw in log_w)))
        sum_exp = math.fsum(sorted(math.exp(lw) for lw in log_w))
        if lse_chk <= 0.0 and sum_exp <= 1.0:
            break
        log_w = [math.nextafter(lw, -math.inf) for lw in log_w]
    return log_w


def _validate_betting_grid(
    gammas: Sequence[float],
    weights: Sequence[float] | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate fixed betting grid gammas in [0, 1] and prior simplex weights summing to 1."""
    g_raw = _materialize_1d_sequence(gammas, name="gammas")
    if not g_raw:
        raise ValueError("gammas must be non-empty.")
    g_clean: list[float] = []
    for idx, g in enumerate(g_raw):
        g_clean.append(_validate_unit_closed(g, name=f"gammas[{idx}]"))

    k = len(g_clean)
    if weights is None:
        log_w = -math.log(float(k))
        for _ in range(16):
            if (log_w + math.log(float(k))) <= 0.0 and math.fsum([math.exp(log_w)] * k) <= 1.0:
                break
            log_w = math.nextafter(log_w, -math.inf)
        return tuple(g_clean), tuple(log_w for _ in range(k))

    w_raw = _materialize_1d_sequence(weights, name="weights")
    if len(w_raw) != k:
        raise ValueError(f"weights length ({len(w_raw)}) != gammas length ({k}).")
    w_clean: list[float] = []
    for idx, w in enumerate(w_raw):
        if _is_bool_like(w):
            raise ValueError(f"weights[{idx}] cannot be bool, got {w!r}.")
        try:
            wf = float(w)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"weights[{idx}] must be finite float, got {w!r}.") from exc
        if not math.isfinite(wf) or wf < 0.0:
            raise ValueError(f"weights[{idx}] must be finite and >= 0, got {w!r}.")
        w_clean.append(wf)
    total_w = math.fsum(sorted(w_clean))
    if not math.isfinite(total_w) or abs(total_w - 1.0) > _WEIGHT_SUM_TOL:
        raise ValueError(
            f"weights must sum to 1.0 (within {_WEIGHT_SUM_TOL:g}), got sum={total_w!r}."
        )
    g_active: list[float] = []
    w_active: list[float] = []
    for gv, wv in zip(g_clean, w_clean, strict=True):
        if wv > 0.0:
            g_active.append(gv)
            w_active.append(wv)
    log_w_active = _conservative_log_weights_stdlib([math.log(wv) for wv in w_active])
    return tuple(g_active), tuple(log_w_active)


def _validate_cluster_ids(
    cluster_ids: Sequence[Any],
    *,
    expected_len: int | None,
    name: str,
    context: str,
) -> list[Any]:
    """Validate cluster/document IDs: non-string 1D sequence, hashable, non-None, non-NaN, exact length."""
    if isinstance(cluster_ids, (str, bytes, bytearray)):
        raise ValueError(f"{context}: {name} must be a sequence of cluster identifiers.")
    if hasattr(cluster_ids, "ndim"):
        if int(cluster_ids.ndim) != 1:
            raise ValueError(f"{context}: {name} must be 1D, got ndim={int(cluster_ids.ndim)}.")
        c_list = cluster_ids.tolist()
    else:
        c_list = list(cluster_ids)
    if expected_len is not None and len(c_list) != expected_len:
        raise ValueError(f"{context}: {name} length ({len(c_list)}) != split length ({expected_len}).")
    if len(c_list) == 0:
        raise ValueError(f"{context}: {name} must be non-empty.")
    for idx, item in enumerate(c_list):
        if item is None:
            raise ValueError(f"{context}: {name}[{idx}] cannot be None.")
        if _is_nan_value(item):
            raise ValueError(f"{context}: {name}[{idx}] cannot be NaN.")
        try:
            hash(item)
        except TypeError as exc:
            raise ValueError(f"{context}: {name}[{idx}] must be hashable, got {type(item).__name__}.") from exc
    return c_list


def validate_disjoint_clusters(
    dev_cluster_ids: Sequence[Any] | None,
    cal_cluster_ids: Sequence[Any] | None,
    *,
    n_design: int | None = None,
    n_cal: int | None = None,
    context: str = "pareto_ltt_fst",
    dev_name: str = "dev_cluster_ids",
    cal_name: str = "cal_cluster_ids",
) -> tuple[list[Any] | None, list[Any] | None]:
    """Enforce strict cluster disjointness between design (`D_design`) and calibration (`D_cal`).

    Fail-closed: rejects one-sided cluster IDs, invalid/None/NaN/unhashable entries,
    length mismatches, and ANY non-empty intersection `set(D_design) & set(D_cal)`.
    """
    if (dev_cluster_ids is None) != (cal_cluster_ids is None):
        raise ValueError(
            f"{context}: both {dev_name} and {cal_name} must be provided together when using a two-split design."
        )
    if dev_cluster_ids is None or cal_cluster_ids is None:
        return None, None
    d_list = _validate_cluster_ids(dev_cluster_ids, expected_len=n_design, name=dev_name, context=context)
    c_list = _validate_cluster_ids(cal_cluster_ids, expected_len=n_cal, name=cal_name, context=context)
    overlap = set(d_list) & set(c_list)
    if overlap:
        preview = sorted(repr(x) for x in list(overlap)[:5])
        raise ValueError(
            f"{context}: design and calibration splits must be strictly cluster-disjoint; "
            f"found {len(overlap)} overlapping cluster IDs (e.g. {', '.join(preview)})."
        )
    return d_list, c_list


def _sort_unique_cluster_keys(unique_keys: set[Any]) -> list[Any]:
    """Canonical order-invariant sort for unique cluster IDs (handles homogeneous & mixed types)."""
    try:
        return sorted(unique_keys)
    except TypeError:
        return sorted(unique_keys, key=lambda x: (type(x).__qualname__, repr(x)))


def _canonical_cluster_encoding(cluster_ids: Sequence[Any]) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray]:
    """Encode cluster IDs into canonical sorted integer groups for O(N * M) order-invariant reduceat."""
    np = _np()
    uniq_sorted = _sort_unique_cluster_keys(set(cluster_ids))
    key_to_idx = {k: i for i, k in enumerate(uniq_sorted)}
    cid_int = np.asarray([key_to_idx[k] for k in cluster_ids], dtype=np.int64)
    order = np.argsort(cid_int, kind="mergesort")
    sorted_cids = cid_int[order]
    n = int(sorted_cids.shape[0])
    if n == 0:
        starts = np.zeros(0, dtype=np.int64)
    else:
        change = np.flatnonzero(sorted_cids[1:] != sorted_cids[:-1]) + 1
        starts = np.concatenate([np.array([0], dtype=np.int64), change])
    return uniq_sorted, cid_int, order, starts


def _split_cluster_indices(
    cluster_ids: list[Any],
    *,
    design_frac: float,
    split_seed: int,
    context: str,
) -> tuple[np.ndarray, np.ndarray, list[Any], list[Any]]:
    """Split a single pool strictly by cluster IDs (zero cross-split cluster leakage, order-invariant)."""
    np = _np()
    uniq_sorted = _sort_unique_cluster_keys(set(cluster_ids))
    n_clusters = len(uniq_sorted)
    if n_clusters < 2:
        raise ValueError(
            f"{context}: single-pool clustered split requires at least 2 distinct clusters, got {n_clusters}."
        )
    n_cal_c = max(1, min(n_clusters - 1, int(math.floor(float(n_clusters) * (1.0 - design_frac)))))
    n_des_c = n_clusters - n_cal_c
    perm = np.random.default_rng(int(split_seed)).permutation(n_clusters)
    des_set = {uniq_sorted[int(i)] for i in perm[:n_des_c].tolist()}
    d_idx_list: list[int] = []
    c_idx_list: list[int] = []
    d_cids: list[Any] = []
    c_cids: list[Any] = []
    for idx, cid in enumerate(cluster_ids):
        if cid in des_set:
            d_idx_list.append(idx)
            d_cids.append(cid)
        else:
            c_idx_list.append(idx)
            c_cids.append(cid)
    return (
        np.asarray(d_idx_list, dtype=np.int64),
        np.asarray(c_idx_list, dtype=np.int64),
        d_cids,
        c_cids,
    )


def _aggregate_cluster_mean_losses_stdlib(
    losses: list[float],
    cluster_ids: Sequence[Any] | None,
    *,
    context: str,
    id_name: str = "cluster_ids",
) -> list[float]:
    """Order-invariantly aggregate bounded losses by cluster ID in pure stdlib (0.0 shuffle diff)."""
    if cluster_ids is None:
        return losses
    c_list = _validate_cluster_ids(cluster_ids, expected_len=len(losses), name=id_name, context=context)
    groups: dict[Any, list[float]] = {}
    for cid, loss_val in zip(c_list, losses, strict=True):
        groups.setdefault(cid, []).append(loss_val)
    agg: list[float] = []
    for vals in groups.values():
        vals.sort()
        mean_v = math.fsum(vals) / float(len(vals))
        agg.append(0.0 if mean_v < 0.0 else (1.0 if mean_v > 1.0 else mean_v))
    return agg


def _cluster_betting_log_wealth_per_gamma_validated(
    sorted_losses: list[float],
    r0: float,
    gammas_t: tuple[float, ...],
) -> list[float]:
    """Compute exact log-wealth `sum_d log(1 + g*(r0 - L_d)/(1 - r0))` for each gamma (pure stdlib)."""
    if not sorted_losses:
        return [0.0 for _ in gammas_t]
    if r0 >= 1.0:
        any_lt_one = sorted_losses[0] < 1.0
        return [(math.inf if (g > 0.0 and any_lt_one) else 0.0) for g in gammas_t]

    inv_1mr = 1.0 / (1.0 - r0)
    out: list[float] = []
    for g in gammas_t:
        if g <= 0.0:
            out.append(0.0)
            continue
        log_terms: list[float] = []
        bankrupt = False
        one_minus_g = 1.0 - g
        for loss_d in sorted_losses:
            x = g * (r0 - loss_d) * inv_1mr
            if x > -0.5:
                log_terms.append(math.log1p(x))
            else:
                w_d = one_minus_g + g * (1.0 - loss_d) * inv_1mr
                if w_d <= 0.0:
                    bankrupt = True
                    break
                log_terms.append(math.log(w_d))
        out.append(-math.inf if bankrupt else math.fsum(log_terms))
    return out


def _cluster_betting_log_e_value_validated(
    sorted_losses: list[float],
    r0: float,
    gammas_t: tuple[float, ...],
    log_weights_t: tuple[float, ...],
) -> float:
    """Compute log(E_mix) in pure stdlib float64 from pre-validated sorted losses in [0, 1]."""
    if not sorted_losses:
        return 0.0
    lw_list = _cluster_betting_log_wealth_per_gamma_validated(sorted_losses, r0, gammas_t)
    log_components: list[float] = []
    for lw, log_w in zip(lw_list, log_weights_t, strict=True):
        if lw == -math.inf:
            continue
        if math.isinf(lw) and lw > 0.0:
            return math.inf
        log_components.append(log_w + lw)
    if not log_components:
        return -math.inf
    log_components.sort()
    max_le = log_components[-1]
    if not math.isfinite(max_le):
        return max_le
    scaled_sum = math.fsum(math.exp(le - max_le) for le in log_components)
    return max_le + math.log(scaled_sum)


def cluster_betting_e_value(
    cluster_losses: Sequence[float] | Any,
    r0: float,
    *,
    cluster_ids: Sequence[Any] | None = None,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    weights: Sequence[float] | None = None,
) -> float:
    """Order-invariant fixed-grid mixture betting e-value for bounded cluster losses `L_d in [0, 1]`.

    Pure stdlib float64 (zero eager NumPy/MLX). Raises `ValueError` fail-closed on empty inputs,
    NaN/Inf/bool, out-of-[0, 1] losses, invalid `r0`/`gammas`/`weights`, negative or non-summing
    weights, or length mismatch. Returns `math.inf` if `log(E_mix) > 709.78` (never overflows).
    """
    raw_losses = _coerce_bounded_unit_losses(cluster_losses, name="cluster_losses", allow_empty=False)
    rf = _validate_unit_closed(r0, name="r0")
    gammas_t, log_weights_t = _validate_betting_grid(gammas, weights)
    losses = _aggregate_cluster_mean_losses_stdlib(
        raw_losses, cluster_ids, context="cluster_betting_e_value", id_name="cluster_ids"
    )
    losses.sort()
    log_e = _cluster_betting_log_e_value_validated(losses, rf, gammas_t, log_weights_t)
    if log_e == -math.inf:
        return 0.0
    if math.isinf(log_e) or log_e > 709.78:
        return math.inf
    return math.exp(log_e)


def cluster_betting_p_value(
    cluster_losses: Sequence[float] | Any,
    r0: float,
    *,
    cluster_ids: Sequence[Any] | None = None,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    weights: Sequence[float] | None = None,
) -> float:
    """Exact finite-sample super-uniform p-value `min(1, 1 / E_mix)` over bounded cluster losses in `[0, 1]`.

    Strictly permutation-invariant (`0.0` float64 diff across any cluster/page ordering), log-space
    stable up to `D >= 10,000`, pure stdlib (zero eager NumPy/MLX), and fail-closed (`ValueError`
    on empty inputs, NaN/Inf/bool, out-of-[0, 1] losses, invalid `r0`/`gammas`/`weights`, negative
    or non-summing weights, or length mismatch).
    """
    raw_losses = _coerce_bounded_unit_losses(cluster_losses, name="cluster_losses", allow_empty=False)
    rf = _validate_unit_closed(r0, name="r0")
    gammas_t, log_weights_t = _validate_betting_grid(gammas, weights)
    losses = _aggregate_cluster_mean_losses_stdlib(
        raw_losses, cluster_ids, context="cluster_betting_p_value", id_name="cluster_ids"
    )
    losses.sort()
    log_e = _cluster_betting_log_e_value_validated(losses, rf, gammas_t, log_weights_t)
    if log_e <= 0.0:
        return 1.0
    if math.isinf(log_e) or log_e > 745.0:
        return 0.0
    val = math.exp(-log_e)
    return 1.0 if val > 1.0 else val


def cluster_betting_ucb(
    cluster_losses: Sequence[float] | Any,
    alpha: float,
    *,
    cluster_ids: Sequence[Any] | None = None,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    weights: Sequence[float] | None = None,
) -> float:
    """Exact conservative `(1 - alpha)` upper confidence bound via monotone bisection on `cluster_betting_p_value`."""
    raw_losses = _coerce_bounded_unit_losses(cluster_losses, name="cluster_losses", allow_empty=False)
    af = _validate_unit_open(alpha, name="alpha")
    gammas_t, log_weights_t = _validate_betting_grid(gammas, weights)
    losses = _aggregate_cluster_mean_losses_stdlib(
        raw_losses, cluster_ids, context="cluster_betting_ucb", id_name="cluster_ids"
    )
    losses.sort()
    mean_loss = math.fsum(losses) / float(len(losses))
    if mean_loss >= 1.0:
        return 1.0

    def _pval(r_cand: float) -> float:
        le = _cluster_betting_log_e_value_validated(losses, r_cand, gammas_t, log_weights_t)
        if le <= 0.0:
            return 1.0
        if math.isinf(le) or le > 745.0:
            return 0.0
        v = math.exp(-le)
        return 1.0 if v > 1.0 else v

    if _pval(1.0 - 1e-15) > af:
        return 1.0
    lo = max(0.0, min(1.0, mean_loss))
    hi = 1.0
    if _pval(lo) <= af:
        return lo
    for _ in range(56):
        if hi - lo <= 1e-14:
            break
        mid = 0.5 * (lo + hi)
        if _pval(mid) > af:
            lo = mid
        else:
            hi = mid
    return hi


def compute_design_betting_weights(
    design_cluster_losses: Sequence[float] | Any | None,
    r0: float,
    *,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    uniform_hedge: float = DEFAULT_DESIGN_BETTING_UNIFORM_HEDGE,
    tempering: float = DEFAULT_DESIGN_BETTING_TEMPERING,
    design_cluster_ids: Sequence[Any] | None = None,
    cal_cluster_ids: Sequence[Any] | None = None,
) -> tuple[float, ...]:
    """Learn hedged betting-grid mixture weights strictly from a disjoint design split `D_design`.

    Computes `w_k = (1 - h) * softmax_k(tempering * log_wealth_design(gamma_k)) + h / G` with a
    mandatory uniform hedge floor `h >= 0.10` (default `0.10`; prevents unhedged Kelly null
    bankruptcy, arXiv:2602.08888v2). Falls back cleanly to uniform `1/G` when `design_cluster_losses`
    is `None` or contains `< 2` clusters (or at boundary `r0 in {0, 1}`).

    Fail-closed: raises `ValueError` if `uniform_hedge < 0.10`, if ANY cluster ID overlaps between
    `design_cluster_ids` and `cal_cluster_ids` (or if only one of them is supplied), or on invalid
    losses/`r0`/`gammas`/`tempering`. Pure stdlib and strictly permutation-invariant (`0.0` diff).
    """
    rf = _validate_unit_closed(r0, name="r0")
    gammas_t, _ = _validate_betting_grid(gammas, None)
    hedge = _validate_uniform_hedge(uniform_hedge, name="uniform_hedge")
    if _is_bool_like(tempering):
        raise ValueError(f"tempering cannot be bool, got {tempering!r}.")
    try:
        temp_f = float(tempering)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tempering must be a finite float >= 0, got {tempering!r}.") from exc
    if not math.isfinite(temp_f) or temp_f < 0.0:
        raise ValueError(f"tempering must be finite and >= 0, got {tempering!r}.")

    g_cnt = len(gammas_t)
    uniform_out = tuple(1.0 / float(g_cnt) for _ in range(g_cnt))

    d_cids: list[Any] | None = None
    if design_cluster_ids is not None or cal_cluster_ids is not None:
        d_cids, _ = validate_disjoint_clusters(
            design_cluster_ids,
            cal_cluster_ids,
            n_design=None,
            n_cal=None,
            context="compute_design_betting_weights",
            dev_name="design_cluster_ids",
            cal_name="cal_cluster_ids",
        )

    if design_cluster_losses is None:
        return uniform_out

    raw_losses = _coerce_bounded_unit_losses(
        design_cluster_losses, name="design_cluster_losses", allow_empty=True
    )
    if d_cids is not None:
        if len(raw_losses) != len(d_cids):
            raise ValueError(
                f"compute_design_betting_weights: design_cluster_losses length ({len(raw_losses)}) "
                f"!= design_cluster_ids length ({len(d_cids)})."
            )
        losses = _aggregate_cluster_mean_losses_stdlib(
            raw_losses,
            d_cids,
            context="compute_design_betting_weights",
            id_name="design_cluster_ids",
        )
    else:
        losses = raw_losses

    if len(losses) < 2 or rf <= 0.0 or rf >= 1.0 or temp_f == 0.0 or hedge >= 1.0:
        return uniform_out

    losses.sort()
    lw_list = _cluster_betting_log_wealth_per_gamma_validated(losses, rf, gammas_t)
    finite_lw = [lw for lw in lw_list if math.isfinite(lw)]
    if not finite_lw:
        return uniform_out

    max_lw = max(finite_lw)
    unnorm = [
        0.0 if not math.isfinite(lw) else math.exp(max(temp_f * (lw - max_lw), -745.0))
        for lw in lw_list
    ]
    denom = math.fsum(sorted(unnorm))
    if not (denom > 0.0):
        return uniform_out

    hedge_floor = hedge / float(g_cnt)
    one_minus_h = 1.0 - hedge
    w_mix = [one_minus_h * (u / denom) + hedge_floor for u in unnorm]
    tot = math.fsum(sorted(w_mix))
    return tuple(w / tot for w in w_mix)


def _zero_error_betting_p_value_fast(
    d_cnt: int,
    r0: float,
    gammas_t: tuple[float, ...],
    log_weights_t: tuple[float, ...],
) -> float:
    """Evaluate exact `O(G)` zero-error cluster betting p-value on `d_cnt` clusters with `L_d = 0`."""
    if d_cnt <= 0 or r0 <= 0.0:
        return 1.0
    if r0 >= 1.0:
        return 0.0 if any(g > 0.0 for g in gammas_t) else 1.0
    inv_1mr = 1.0 / (1.0 - r0)
    log_components = [
        log_w + (float(d_cnt) * math.log1p(g * r0 * inv_1mr) if g > 0.0 else 0.0)
        for g, log_w in zip(gammas_t, log_weights_t, strict=True)
    ]
    log_components.sort()
    max_le = log_components[-1]
    if not math.isfinite(max_le):
        return 0.0 if max_le > 0.0 else 1.0
    log_e = max_le + math.log(math.fsum(math.exp(le - max_le) for le in log_components))
    if log_e <= 0.0:
        return 1.0
    if log_e > 745.0:
        return 0.0
    val = math.exp(-log_e)
    return 1.0 if val > 1.0 else val


def cluster_betting_min_clusters_zero_error(
    r0: float,
    alpha: float,
    *,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    weights: Sequence[float] | None = None,
) -> int:
    """Return exact pre-data minimum zero-error cluster count `D_min0 >= 1` for `cluster_betting_p_value <= alpha`.

    Runs in `O(G log D)` pure stdlib (zero peeking at data). Raises `ValueError` if no positive
    betting parameter `gamma > 0` carries positive weight (certification impossible at any `D`).
    """
    rf = _validate_unit_open(r0, name="r0")
    af = _validate_unit_open(alpha, name="alpha")
    gammas_t, log_weights_t = _validate_betting_grid(gammas, weights)
    if not any(g > 0.0 for g in gammas_t):
        raise ValueError("cluster_betting_min_clusters_zero_error requires at least one gamma > 0 with positive weight.")

    hi = 1
    while _zero_error_betting_p_value_fast(hi, rf, gammas_t, log_weights_t) > af:
        hi *= 2
        if hi > (1 << 50):
            raise ValueError(f"Zero-error cluster floor exceeded safe search bound for r0={rf!r}, alpha={af!r}.")
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _zero_error_betting_p_value_fast(mid, rf, gammas_t, log_weights_t) <= af:
            hi = mid
        else:
            lo = mid
    return hi


def _best_case_design_hedge_weights(
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    uniform_hedge: float = DEFAULT_DESIGN_BETTING_UNIFORM_HEDGE,
) -> tuple[float, ...]:
    """Pre-data best-case `[U1]` simplex weights putting `(1 - hedge)` on `max(gammas)` + `hedge / G` everywhere.

    Strictly pre-data (zero peeking at `D_design` or `D_cal`), giving the tightest exact impossibility
    lower bound on `D_min0` achievable by any hedged `compute_design_betting_weights` output.
    """
    gammas_t, _ = _validate_betting_grid(gammas, None)
    hedge = _validate_uniform_hedge(uniform_hedge, name="uniform_hedge")
    g_cnt = len(gammas_t)
    best_idx = max(range(g_cnt), key=lambda i: gammas_t[i])
    floor_w = hedge / float(g_cnt)
    w = [floor_w for _ in range(g_cnt)]
    w[best_idx] += 1.0 - hedge
    tot = math.fsum(sorted(w))
    return tuple(v / tot for v in w)


def _conservative_matrix_log_weights_inplace(log_w: np.ndarray) -> np.ndarray:
    """Nudge matrix log-weights downward by bounded ULPs until `lse_sorted <= 0.0` AND `sum(exp) <= 1.0`."""
    np = _np()
    if log_w.size == 0:
        return log_w
    for _ in range(16):
        max_n = np.max(log_w, axis=0, keepdims=True)
        shifted = np.sort(np.exp(log_w - max_n), axis=0)
        lse_chk = max_n[0, :] + np.log(np.sum(shifted, axis=0))
        exp_sum = np.sum(np.sort(np.exp(log_w), axis=0), axis=0)
        bad = (lse_chk > 0.0) | (exp_sum > 1.0)
        if not bool(np.any(bad)):
            break
        mask = np.isfinite(log_w) & bad[None, :]
        log_w = np.where(mask, np.nextafter(log_w, -np.inf), log_w)
    return log_w


def _coerce_nonbool_2d_float64(values: Any, *, name: str) -> np.ndarray:
    """Coerce a 2D numeric matrix to float64, strictly rejecting boolean dtypes and object bools."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 2D numeric array, got {type(values).__name__}.")
    raw = np.asarray(values)
    if raw.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape={raw.shape}.")
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} cannot have boolean dtype.")
    if raw.dtype == object:
        for item in raw.reshape(-1).tolist():
            if _is_bool_like(item):
                raise ValueError(f"{name} cannot contain bool values, got {item!r}.")
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values.") from exc


def _prepare_matrix_log_weights(
    gammas_t: tuple[float, ...],
    weights: Sequence[float] | np.ndarray | None,
    m_grid: int,
) -> np.ndarray:
    """Validate 1D `(G,)` or 2D `(G, M)` simplex weights and return conservative log-weights `(G, 1)` or `(G, M)`."""
    np = _np()
    k_cnt = len(gammas_t)
    if weights is None:
        log_w = np.full((k_cnt, 1), -math.log(float(k_cnt)), dtype=np.float64)
        return _conservative_matrix_log_weights_inplace(log_w)

    if isinstance(weights, (str, bytes, bytearray)):
        raise ValueError("weights must be a 1D or 2D sequence/array of non-negative finite floats.")
    arr = np.asarray(weights)
    if arr.dtype == np.bool_:
        raise ValueError("weights cannot have boolean dtype.")
    if arr.ndim == 1:
        if arr.shape[0] != k_cnt:
            raise ValueError(f"weights length ({arr.shape[0]}) != gammas length ({k_cnt}).")
        # Delegate strict elementwise check (catches object bools / NaN / Inf / sum != 1)
        w_raw = _materialize_1d_sequence(weights, name="weights")
        w_clean: list[float] = []
        for idx, w in enumerate(w_raw):
            if _is_bool_like(w):
                raise ValueError(f"weights[{idx}] cannot be bool, got {w!r}.")
            try:
                wf = float(w)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"weights[{idx}] must be finite float, got {w!r}.") from exc
            if not math.isfinite(wf) or wf < 0.0:
                raise ValueError(f"weights[{idx}] must be finite and >= 0, got {w!r}.")
            w_clean.append(wf)
        tot = math.fsum(sorted(w_clean))
        if not math.isfinite(tot) or abs(tot - 1.0) > _WEIGHT_SUM_TOL:
            raise ValueError(f"weights must sum to 1.0 (within {_WEIGHT_SUM_TOL:g}), got sum={tot!r}.")
        pos_idx = [i for i, wv in enumerate(w_clean) if wv > 0.0]
        pos_norm = _conservative_log_weights_stdlib([math.log(w_clean[i]) for i in pos_idx])
        log_w_norm = [-math.inf] * k_cnt
        for i, lw in zip(pos_idx, pos_norm, strict=True):
            log_w_norm[i] = lw
        return _conservative_matrix_log_weights_inplace(np.asarray(log_w_norm, dtype=np.float64)[:, None])

    if arr.ndim == 2:
        if arr.shape != (k_cnt, m_grid):
            raise ValueError(f"2D weights shape {arr.shape} != expected ({k_cnt}, {m_grid}).")
        if arr.dtype == object:
            for item in arr.reshape(-1).tolist():
                if _is_bool_like(item):
                    raise ValueError(f"weights cannot contain bool values, got {item!r}.")
        try:
            w_mat = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("2D weights must contain finite numeric values.") from exc
        if not bool(np.all(np.isfinite(w_mat))) or bool(np.any(w_mat < 0.0)):
            raise ValueError("2D weights must be finite and >= 0 everywhere.")
        if m_grid == 0:
            return np.empty((k_cnt, 0), dtype=np.float64)
        col_sums = np.sum(w_mat, axis=0)
        if bool(np.any(np.abs(col_sums - 1.0) > _WEIGHT_SUM_TOL)):
            raise ValueError(f"Every column of 2D weights must sum to 1.0 (within {_WEIGHT_SUM_TOL:g}).")
        w_norm = w_mat / col_sums[None, :]
        with np.errstate(divide="ignore"):
            log_w = np.where(w_norm > 0.0, np.log(np.where(w_norm > 0.0, w_norm, 1.0)), -np.inf)
        max_lw = np.max(log_w, axis=0, keepdims=True)
        lse = max_lw + np.log(np.sum(np.sort(np.exp(log_w - max_lw), axis=0), axis=0, keepdims=True))
        log_w = np.where(np.isfinite(log_w), log_w - lse, -np.inf)
        return _conservative_matrix_log_weights_inplace(log_w)

    raise ValueError(f"weights must be 1D or 2D, got ndim={arr.ndim}.")


def _compute_design_betting_weights_matrix(
    design_errors_dm: np.ndarray,
    design_accepted_dm: np.ndarray,
    r0: float,
    *,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    uniform_hedge: float = DEFAULT_DESIGN_BETTING_UNIFORM_HEDGE,
    tempering: float = DEFAULT_DESIGN_BETTING_TEMPERING,
) -> np.ndarray:
    """Vectorized order-invariant `[U1]` `D_design` betting weights across M grid candidates -> shape `(G, M)`."""
    np = _np()
    rf = _validate_unit_closed(r0, name="r0")
    gammas_t, _ = _validate_betting_grid(gammas, None)
    hedge = _validate_uniform_hedge(uniform_hedge, name="uniform_hedge")
    if _is_bool_like(tempering):
        raise ValueError(f"tempering cannot be bool, got {tempering!r}.")
    try:
        temp_f = float(tempering)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tempering must be finite and >= 0, got {tempering!r}.") from exc
    if not math.isfinite(temp_f) or temp_f < 0.0:
        raise ValueError(f"tempering must be finite and >= 0, got {tempering!r}.")

    err = _coerce_nonbool_2d_float64(design_errors_dm, name="design_errors_dm")
    acc = _coerce_nonbool_2d_float64(design_accepted_dm, name="design_accepted_dm")
    if err.shape != acc.shape:
        raise ValueError(f"design_errors_dm {err.shape} and design_accepted_dm {acc.shape} must be matching 2D.")
    if not bool(np.all(np.isfinite(err))) or not bool(np.all(np.isfinite(acc))):
        raise ValueError("design_errors_dm and design_accepted_dm must be finite.")
    if bool(np.any(err < 0.0)) or bool(np.any(acc < 0.0)) or bool(np.any(err > acc)):
        raise ValueError("Require 0 <= design_errors_dm <= design_accepted_dm everywhere.")
    d_cnt, m_grid = err.shape
    k_cnt = len(gammas_t)
    w_out = np.full((k_cnt, m_grid), 1.0 / float(k_cnt), dtype=np.float64)
    if d_cnt < 2 or m_grid == 0 or rf <= 0.0 or rf >= 1.0 or temp_f == 0.0 or hedge >= 1.0:
        return w_out

    active = acc > 0.0
    has_ge2 = np.sum(active, axis=0) >= 2
    if not bool(np.any(has_ge2)):
        return w_out

    losses = np.where(active, err / np.where(active, acc, 1.0), -1.0)
    losses_sorted = np.sort(losses, axis=0)
    act_sorted = losses_sorted >= 0.0

    inv_1mr = 1.0 / (1.0 - rf)
    lw_gm = np.full((k_cnt, m_grid), -np.inf, dtype=np.float64)
    for k_idx, g in enumerate(gammas_t):
        if g <= 0.0:
            lw_gm[k_idx, has_ge2] = 0.0
            continue
        x = np.where(act_sorted, g * (rf - losses_sorted) * inv_1mr, 0.0)
        w = np.where(act_sorted, (1.0 - g) + g * (1.0 - losses_sorted) * inv_1mr, 1.0)
        alive = has_ge2 & np.all(w > 0.0, axis=0)
        if not bool(np.any(alive)):
            continue
        x_a = x[:, alive]
        w_a = w[:, alive]
        lw_terms = np.where(x_a > -0.5, np.log1p(np.maximum(x_a, -0.999999999999)), np.log(w_a))
        lw_gm[k_idx, alive] = np.sum(lw_terms, axis=0)

    lw_max = np.max(lw_gm, axis=0)
    valid_cols = has_ge2 & np.isfinite(lw_max)
    if bool(np.any(valid_cols)):
        lw_v = lw_gm[:, valid_cols]
        lm_v = lw_max[None, valid_cols]
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = np.where(np.isfinite(lw_v), temp_f * (lw_v - lm_v), -np.inf)
        unnorm = np.where(np.isfinite(lw_v), np.exp(np.clip(scaled, -745.0, 0.0)), 0.0)
        denom = np.sum(unnorm, axis=0, keepdims=True)
        w_post = unnorm / denom
        w_mix = (1.0 - hedge) * w_post + (hedge / float(k_cnt))
        w_mix /= np.sum(w_mix, axis=0, keepdims=True)
        w_out[:, valid_cols] = w_mix
    return w_out


def cluster_betting_p_value_matrix(
    cluster_errors_dm: np.ndarray,
    cluster_accepted_dm: np.ndarray,
    r0: float,
    *,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized exact permutation-invariant betting p-values across M grid points for D clusters.

    Certifies the **active-cluster-mean selective risk** `E[E_d / A_d | A_d > 0] <= r0` (equal
    weight per active cluster; coincides with item/page-weighted risk when `A_d` is constant across
    active clusters or independent of `E_d / A_d`).

    `cluster_errors_dm` and `cluster_accepted_dm` have shape `(D, M)`.
    `weights` may be `None` (uniform), 1D `(G,)`, or 2D `(G, M)` (per-candidate disjoint `D_design`
    mixture weights). Inactive clusters (`A_d == 0`) contribute 0 log-wealth (skipped); columns
    with 0 active clusters fail closed with `p = 1.0`. Columns are sorted along axis 0 before
    summation so floating-point summation is strictly bit-invariant to row (cluster) permutations.
    """
    np = _np()
    rf = _validate_unit_closed(r0, name="r0")
    gammas_t, _ = _validate_betting_grid(gammas, None)
    err = _coerce_nonbool_2d_float64(cluster_errors_dm, name="cluster_errors_dm")
    acc = _coerce_nonbool_2d_float64(cluster_accepted_dm, name="cluster_accepted_dm")
    if err.shape != acc.shape:
        raise ValueError(f"cluster_errors_dm {err.shape} and cluster_accepted_dm {acc.shape} must be matching 2D.")
    if not bool(np.all(np.isfinite(err))) or not bool(np.all(np.isfinite(acc))):
        raise ValueError("cluster_errors_dm and cluster_accepted_dm must be finite.")
    if bool(np.any(err < 0.0)) or bool(np.any(acc < 0.0)) or bool(np.any(err > acc)):
        raise ValueError("Require 0 <= cluster_errors_dm <= cluster_accepted_dm everywhere.")

    d_cnt, m_grid = err.shape
    log_w_mat = _prepare_matrix_log_weights(gammas_t, weights, m_grid)
    out = np.ones(m_grid, dtype=np.float64)
    if d_cnt == 0 or m_grid == 0 or rf <= 0.0:
        return out

    active = acc > 0.0
    n_act = np.sum(active, axis=0)
    has_act = n_act > 0
    if not bool(np.any(has_act)):
        return out

    # Compute L_d in [0, 1] for active entries; sentinel -1.0 for inactive entries
    losses = np.where(active, err / np.where(active, acc, 1.0), -1.0)
    # Sort each column ascending so inactive (-1.0) sort first and active L_d are canonicalized
    losses_sorted = np.sort(losses, axis=0)
    act_sorted = losses_sorted >= 0.0

    k_cnt = len(gammas_t)
    if rf >= 1.0:
        pos_g = np.asarray([g > 0.0 for g in gammas_t], dtype=bool)[:, None]
        has_pos_g_weight = np.any(pos_g & np.isfinite(log_w_mat), axis=0)
        any_lt_one = np.any(act_sorted & (losses_sorted < 1.0), axis=0)
        out[has_act & any_lt_one & has_pos_g_weight] = 0.0
        return out

    inv_1mr = 1.0 / (1.0 - rf)
    log_es = np.full((k_cnt, m_grid), -np.inf, dtype=np.float64)
    is_2d_w = log_w_mat.shape[1] == m_grid

    for k_idx, g in enumerate(gammas_t):
        lw_row = log_w_mat[k_idx, :] if is_2d_w else log_w_mat[k_idx, 0]
        if g <= 0.0:
            if is_2d_w:
                log_es[k_idx, has_act] = lw_row[has_act]
            else:
                log_es[k_idx, has_act] = lw_row
            continue
        x = np.where(act_sorted, g * (rf - losses_sorted) * inv_1mr, 0.0)
        w = np.where(act_sorted, (1.0 - g) + g * (1.0 - losses_sorted) * inv_1mr, 1.0)
        if is_2d_w:
            alive = has_act & np.isfinite(lw_row) & np.all(w > 0.0, axis=0)
        else:
            alive = (has_act & np.all(w > 0.0, axis=0)) if math.isfinite(float(lw_row)) else np.zeros(m_grid, dtype=bool)
        if not bool(np.any(alive)):
            continue
        x_a = x[:, alive]
        w_a = w[:, alive]
        lw = np.where(x_a > -0.5, np.log1p(np.maximum(x_a, -0.999999999999)), np.log(w_a))
        add_w = lw_row[alive] if is_2d_w else lw_row
        log_es[k_idx, alive] = np.sum(lw, axis=0) + add_w

    max_le = np.max(log_es, axis=0)
    finite_mask = has_act & np.isfinite(max_le)
    if bool(np.any(finite_mask)):
        shifted = np.sort(np.exp(log_es[:, finite_mask] - max_le[None, finite_mask]), axis=0)
        log_emix = max_le[finite_mask] + np.log(np.sum(shifted, axis=0))
        p_vals = np.where(
            log_emix <= 0.0,
            1.0,
            np.where(log_emix > 745.0, 0.0, np.exp(-np.clip(log_emix, 0.0, 745.0))),
        )
        out[finite_mask] = np.minimum(1.0, p_vals)
    return out


def _extract_active_cluster_losses(c_err_col: np.ndarray, c_ans_col: np.ndarray) -> list[float]:
    return [
        float(e) / float(a)
        for e, a in zip(c_err_col.tolist(), c_ans_col.tolist(), strict=True)
        if a > 0
    ]


# ---------------------------------------------------------------------------
# 2. Exact Binomial CDF & Clopper-Pearson UCB (Reusing `fast_shared._selective_risk`)
# ---------------------------------------------------------------------------


def exact_binom_cdf(k: int, n: int, p: float) -> float:
    """Exact super-uniform `P(Binomial(n, p) <= k)` reusing `fast_shared._selective_risk.binom_cdf_le`.

    Handles all boundary cases (`n <= 0 -> 1.0`, `k < 0 -> 0.0`, `k >= n -> 1.0`,
    `p == 0.0`, `p == 1.0`) without `NaN` or warnings.
    """
    if _is_bool_like(k) or _is_bool_like(n) or not isinstance(k, numbers.Integral) or not isinstance(n, numbers.Integral):
        raise ValueError(f"k and n must be non-bool integers, got k={k!r}, n={n!r}.")
    pf = _validate_unit_closed(p, name="p")
    ki = int(k)
    ni = int(n)
    if ni <= 0:
        return 1.0
    if ki < 0:
        return 0.0
    if ki >= ni:
        return 1.0
    if pf <= 0.0:
        return 1.0
    if pf >= 1.0:
        return 0.0
    return float(binom_cdf_le(ki, ni, pf))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """Exact one-sided `(1 - delta)` Clopper-Pearson upper confidence bound (lossless float64, zero scipy)."""
    return float(clopper_pearson_ucb(k, n, delta))


class ExactBinomialPValueTable:
    """Cached exact lookup table for `P(Binomial(m, r0) <= k)` for finite-sample selective-risk LTT.

    Delegates scalar computation directly to `fast_shared._selective_risk.binom_cdf_le` (exact
    mode-outward recurrence with conservative geometric tail bound, zero duplicate binomial logic)
    and deduplicates `(k, m)` pairs for fast vectorized grid evaluation.
    """

    def __init__(self, n_max: int, r0: float) -> None:
        self.n_max = _validate_positive_int(n_max, name="n_max", minimum=0)
        self.r0 = _validate_unit_closed(r0, name="r0")
        self._cache: dict[tuple[int, int], float] = {}

    def pvalue_scalar(self, k: int, m: int) -> float:
        """Return exact super-uniform p-value for `H0: R > r0` given `k` errors in `m` answered.

        Returns `1.0` strictly when `m <= 0` so zero-sample prefixes can never falsely reject `H0`.
        """
        if _is_bool_like(k) or _is_bool_like(m) or not isinstance(k, numbers.Integral) or not isinstance(m, numbers.Integral):
            raise ValueError(f"k and m must be non-bool integers, got k={k!r}, m={m!r}.")
        ki = int(k)
        mi = int(m)
        if mi <= 0:
            return 1.0
        if ki < 0:
            return 0.0
        if ki >= mi:
            return 1.0
        if self.r0 <= 0.0:
            return 1.0
        if self.r0 >= 1.0:
            return 0.0
        key = (ki, mi)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        val = float(binom_cdf_le(ki, mi, self.r0))
        self._cache[key] = val
        return val

    def pvalue_vec(self, k_arr: Any, m_arr: Any) -> np.ndarray:
        """Vectorized exact p-value lookup over unique `(k, m)` pairs."""
        np = _np()
        k_int = _coerce_nonbool_int_array(k_arr, name="k_arr")
        m_int = _coerce_nonbool_int_array(m_arr, name="m_arr")
        if k_int.shape != m_int.shape:
            raise ValueError(f"k_arr shape {k_int.shape} != m_arr shape {m_int.shape}.")
        out = np.ones(k_int.shape, dtype=np.float64)
        valid = m_int > 0
        if not bool(np.any(valid)):
            return out
        ks = k_int[valid]
        ms = m_int[valid]
        m_stride = int(np.max(ms)) + 1
        k_min = int(np.min(ks))
        k_max = int(np.max(ks))
        cache = self._cache
        if k_min >= 0 and k_max < (1 << 30) and m_stride < (1 << 30):
            keys = ks * m_stride + ms
            uniq_keys, inv = np.unique(keys, return_inverse=True)
            uniq_p = np.empty(uniq_keys.shape[0], dtype=np.float64)
            for idx, key_val in enumerate(uniq_keys.tolist()):
                k_i = key_val // m_stride
                m_i = key_val % m_stride
                hit = cache.get((k_i, m_i))
                uniq_p[idx] = hit if hit is not None else self.pvalue_scalar(k_i, m_i)
            out[valid] = uniq_p[inv]
            return out
        pairs = np.stack([ks, ms], axis=-1)
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        uniq_p = np.empty(uniq.shape[0], dtype=np.float64)
        for idx in range(uniq.shape[0]):
            uniq_p[idx] = self.pvalue_scalar(int(uniq[idx, 0]), int(uniq[idx, 1]))
        out[valid] = uniq_p[inv]
        return out


_ExactBinomialPValueTable = ExactBinomialPValueTable


def _reference_binom_cdf_lse(k: int, n: int, p: float) -> float:
    """Independent pure-stdlib log-sum-exp Binomial CDF reference used strictly for parity verification."""
    if n <= 0 or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    max_lt = max(log_terms)
    return min(1.0, math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms))


def verify_binomial_table_parity(
    *,
    n_max: int = 200,
    r0_values: Sequence[float] = (0.0, 0.05, 0.10, 0.50, 1.0),
    reference_cdf: Callable[[int, int, float], float] | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify `ExactBinomialPValueTable` and `clopper_pearson_upper` parity to `< tol` (default `1e-12`)."""
    ref_fn = reference_cdf if reference_cdf is not None else _reference_binom_cdf_lse
    max_diff = 0.0
    checked = 0
    for r0 in r0_values:
        tbl = ExactBinomialPValueTable(n_max, float(r0))
        ms = tuple(m for m in (1, 5, 20, 50, 100, min(200, n_max)) if m <= n_max) if 0.0 < r0 < 1.0 else (1, 5, 10)
        for m in ms:
            for k in range(m + 1):
                a = tbl.pvalue_scalar(k, m)
                b = float(ref_fn(k, m, float(r0)))
                if not math.isfinite(a):
                    raise AssertionError(f"Non-finite pvalue at r0={r0}, k={k}, m={m}: {a!r}")
                diff = abs(a - b)
                if diff > max_diff:
                    max_diff = diff
                checked += 1

    cp_checked = 0
    cp_bracket_ok = True
    for delta in (0.01, 0.05, 0.10):
        for m in (1, 10, 59, 120, min(200, n_max)):
            for k in sorted({0, 1, min(3, m), m // 2, m}):
                ucb = clopper_pearson_upper(k, m, delta)
                if not (0.0 <= ucb <= 1.0 and math.isfinite(ucb)):
                    cp_bracket_ok = False
                elif k < m and exact_binom_cdf(k, m, ucb) > delta + 1e-12:
                    cp_bracket_ok = False
                cp_checked += 1

    passed = (max_diff < tol) and cp_bracket_ok
    return {
        "checked_pairs": checked,
        "clopper_pearson_checked": cp_checked,
        "max_abs_diff": max_diff,
        "boundary_r0_checked": [float(r) for r in r0_values],
        "clopper_pearson_bracket_ok": cp_bracket_ok,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 3. Exact Multiple Testing Procedures (Strict `<=`, Zero Floating-Point Drift)
# ---------------------------------------------------------------------------


def _validate_pvals(pvals: Any, *, name: str = "pvals") -> np.ndarray:
    np = _np()
    arr = _coerce_finite_1d_float64(pvals, name=name, allow_inf=False)
    if arr.size > 0 and (bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0))):
        raise ValueError(f"{name} must lie in [0, 1].")
    return arr


def _validate_mtp_weights(length: int, weights: Any) -> np.ndarray:
    np = _np()
    if weights is None:
        return np.full(length, 1.0 / float(length), dtype=np.float64)
    w = _coerce_finite_1d_float64(weights, name="weights", allow_inf=False).copy()
    if w.shape != (length,):
        raise ValueError(f"weights shape {w.shape} does not match L={length}.")
    if bool(np.any(w < 0.0)):
        raise ValueError("weights must be finite and non-negative.")
    total = float(np.sum(w))
    if not (total > 0.0):
        raise ValueError("weights must have strictly positive sum.")
    return w / total


def mtp_fixed_sequence(pvals: Any, alpha: float) -> np.ndarray:
    """Exact Fixed-Sequence Testing (FST) at full level `alpha` until first non-rejection (strict `<=`)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    rejected = np.zeros(length, dtype=bool)
    for i in range(length):
        if float(p[i]) <= af:
            rejected[i] = True
        else:
            break
    return rejected


def mtp_bonferroni(pvals: Any, alpha: float) -> np.ndarray:
    """Exact Bonferroni at `alpha / L` (strict `<=`, zero `+1e-15` slack)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    if length == 0:
        return np.zeros(0, dtype=bool)
    return p <= (af / float(length))


def mtp_weighted_holm(pvals: Any, alpha: float, weights: Any = None) -> np.ndarray:
    """Exact Weighted Holm-Bonferroni step-down procedure (FWER <= alpha under arbitrary dependence)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    if length == 0:
        return np.zeros(0, dtype=bool)
    rejected = np.zeros(length, dtype=bool)
    if weights is None:
        # Uniform Holm: exact step-down threshold alpha / (L - step) with zero subtraction drift.
        order = np.argsort(p, kind="mergesort")
        for step, idx in enumerate(order.tolist()):
            thresh = af / float(length - step)
            if float(p[idx]) <= thresh:
                rejected[idx] = True
            else:
                break
        return rejected

    w = _validate_mtp_weights(length, weights)
    ratios = np.where(w > 0.0, p / np.maximum(w, 1e-300), np.inf)
    order = np.argsort(ratios, kind="mergesort")
    w_ord = w[order]
    # Exact reverse suffix sums eliminate iterative floating-point subtraction drift in w_rem.
    w_rem_arr = np.cumsum(w_ord[::-1])[::-1]
    for step, idx in enumerate(order.tolist()):
        wi = float(w_ord[step])
        if wi <= 0.0:
            break
        w_rem = float(w_rem_arr[step])
        thresh = af * (wi / w_rem) if w_rem > wi else af
        if float(p[idx]) <= thresh:
            rejected[idx] = True
        else:
            break
    return rejected


def mtp_cyclic_fallback(pvals: Any, alpha: float, weights: Any = None) -> np.ndarray:
    """Exact Cyclic Pareto-Fallback (Bretz cyclic chain alpha-recycling; strict `<=`, zero upward weight drift)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    if length == 0:
        return np.zeros(0, dtype=bool)
    active = np.ones(length, dtype=bool)
    rejected = np.zeros(length, dtype=bool)

    if weights is None:
        # Exact integer weight counts eliminate iterative float64 drift completely.
        counts = [1] * length
        while True:
            progressed = False
            for i in range(length):
                if bool(active[i]) and float(p[i]) <= af * (float(counts[i]) / float(length)):
                    rejected[i] = True
                    active[i] = False
                    progressed = True
                    rem_indices = np.flatnonzero(active)
                    if rem_indices.size > 0:
                        after = rem_indices[rem_indices > i]
                        nxt = int(after[0]) if after.size > 0 else int(rem_indices[0])
                        counts[nxt] += counts[i]
                    counts[i] = 0
                    break
            if not progressed:
                break
        return rejected

    w = _validate_mtp_weights(length, weights)
    # Track exact recycled original weight buckets and sum with math.fsum (capped at 1.0).
    buckets: list[list[float]] = [[float(x)] for x in w.tolist()]
    while True:
        progressed = False
        for i in range(length):
            if bool(active[i]):
                wi = min(1.0, math.fsum(buckets[i]))
                if float(p[i]) <= wi * af:
                    rejected[i] = True
                    active[i] = False
                    progressed = True
                    rem_indices = np.flatnonzero(active)
                    if rem_indices.size > 0:
                        after = rem_indices[rem_indices > i]
                        nxt = int(after[0]) if after.size > 0 else int(rem_indices[0])
                        buckets[nxt].extend(buckets[i])
                    buckets[i].clear()
                    break
        if not progressed:
            break
    return rejected


# ---------------------------------------------------------------------------
# 4. Pareto Frontier Extraction & Shared `pareto_ltt_fst` Core
# ---------------------------------------------------------------------------


def extract_pareto_frontier(
    design_pvals: Any,
    design_utility: Any,
    *,
    max_frontier: int = 16,
    design_p_cap: float = 0.50,
) -> np.ndarray:
    """Extract compact empirical Pareto frontier over `(design_pval, -design_utility)` strictly on `D_design`.

    Returns candidate indices sorted by ascending `design_pval` (strongest safety evidence first ->
    highest utility last). Never inspect calibration-split data here!
    """
    np = _np()
    p_arr = _validate_pvals(design_pvals, name="design_pvals")
    u_arr = _coerce_finite_1d_float64(design_utility, name="design_utility", allow_inf=False)
    m = int(p_arr.shape[0])
    if m == 0:
        raise ValueError("design_pvals and design_utility must be non-empty.")
    if u_arr.shape != (m,):
        raise ValueError(f"design_utility shape {u_arr.shape} != design_pvals shape {p_arr.shape}.")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    p_cap = _validate_unit_closed(design_p_cap, name="design_p_cap")
    if p_cap <= 0.0:
        raise ValueError(f"design_p_cap must be in (0, 1], got {design_p_cap!r}.")

    order = np.lexsort((-u_arr, p_arr))
    frontier: list[int] = []
    best_u = -math.inf
    for idx in order.tolist():
        u = float(u_arr[idx])
        p = float(p_arr[idx])
        if p > p_cap and frontier:
            if len(frontier) >= max(4, k_max // 2):
                break
        if not frontier or u > best_u + 1e-12:
            frontier.append(int(idx))
            best_u = u

    if not frontier:
        return order[: min(k_max, m)].astype(np.int64)
    if len(frontier) <= k_max:
        return np.asarray(frontier, dtype=np.int64)

    pos = np.linspace(0, len(frontier) - 1, num=k_max)
    picked = sorted(set(int(round(x)) for x in pos.tolist()))
    return np.asarray([frontier[i] for i in picked], dtype=np.int64)


@dataclass(frozen=True)
class ParetoLttFstResult:
    """Result of disjoint two-split Pareto-LTT Fixed-Sequence Testing (exact `FWER <= alpha`)."""

    certified: bool
    chosen_index: int | None
    frontier_indices: tuple[int, ...]
    certified_indices: tuple[int, ...]
    n_certified_set: int
    frontier_size: int
    chosen_pvalue: float | None
    chosen_utility: float | None
    chosen_n_ans: int | None
    chosen_n_err: int | None
    chosen_error_ucb: float | None
    alpha: float
    r_target: float | None
    n_design: int
    n_cal: int
    feasible: bool
    min_n_required: int


def pareto_ltt_fst(
    design_pvals: Any,
    design_utility: Any,
    cal_pvals: Any,
    cal_utility: Any,
    *,
    alpha: float = 0.05,
    max_frontier: int = 16,
    design_p_cap: float = 0.50,
    r_target: float | None = None,
    n_design: int | None = None,
    n_cal: int | None = None,
    cal_n_ans: Any | None = None,
    cal_n_err: Any | None = None,
    dev_ids: Sequence[Any] | None = None,
    cal_ids: Sequence[Any] | None = None,
    dev_cluster_ids: Sequence[Any] | None = None,
    cal_cluster_ids: Sequence[Any] | None = None,
    design_cluster_ids: Sequence[Any] | None = None,
    _prevalidated_disjoint: bool = False,
) -> ParetoLttFstResult:
    """Run exact two-split Pareto-LTT Fixed-Sequence Testing at full level `alpha` on disjoint splits.

    Extracts the empirical Pareto frontier strictly from `(design_pvals, design_utility)` and tests
    that ordered frontier sequentially at full `alpha` on strictly disjoint `(cal_pvals, cal_utility)`.
    Selects the highest-`cal_utility` certified candidate (zero post-selection leakage; Theorem A.1).
    When `dev_cluster_ids` (or `design_cluster_ids`) and `cal_cluster_ids` are supplied, enforces
    strict cluster disjointness, checks feasibility against distinct calibration cluster count using
    the exact zero-error cluster-betting floor (`cluster_betting_min_clusters_zero_error`), and
    suppresses invalid page-level Clopper-Pearson UCBs (`chosen_error_ucb=None`); `n_design`/`n_cal`
    retain row/sample lengths matching the supplied split IDs.
    """
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    rt = _validate_unit_open(r_target, name="r_target") if r_target is not None else None
    n_des_i = _validate_positive_int(n_design, name="n_design", minimum=1) if n_design is not None else 0
    n_cal_i = _validate_positive_int(n_cal, name="n_cal", minimum=1) if n_cal is not None else 0

    if dev_cluster_ids is not None and design_cluster_ids is not None:
        raise ValueError("pareto_ltt_fst: specify only one of dev_cluster_ids or design_cluster_ids, not both.")
    eff_dev_cids = dev_cluster_ids if dev_cluster_ids is not None else design_cluster_ids
    dev_cid_name = "design_cluster_ids" if design_cluster_ids is not None else "dev_cluster_ids"

    dp = _validate_pvals(design_pvals, name="design_pvals")
    du = _coerce_finite_1d_float64(design_utility, name="design_utility", allow_inf=False)
    cp = _validate_pvals(cal_pvals, name="cal_pvals")
    cu = _coerce_finite_1d_float64(cal_utility, name="cal_utility", allow_inf=False)
    m = int(dp.shape[0])
    if m == 0:
        raise ValueError("Candidate grid must be non-empty.")
    if du.shape != (m,) or cp.shape != (m,) or cu.shape != (m,):
        raise ValueError(
            f"All grid vectors must have matching shape ({m},); got "
            f"design_utility={du.shape}, cal_pvals={cp.shape}, cal_utility={cu.shape}."
        )

    # Enforce strict disjointness between design and calibration inputs (never order frontier on cal!)
    dev_id_list: list[Any] | None = None
    cal_id_list: list[Any] | None = None
    if dev_ids is not None or cal_ids is not None:
        if dev_ids is None or cal_ids is None:
            raise ValueError("pareto_ltt_fst: both dev_ids and cal_ids must be provided together.")
        if isinstance(dev_ids, (str, bytes, bytearray)) or isinstance(cal_ids, (str, bytes, bytearray)):
            raise ValueError("pareto_ltt_fst: dev_ids and cal_ids must be sequences of sample identifiers.")
        dev_id_list = list(dev_ids)
        cal_id_list = list(cal_ids)
        eff_nd = n_des_i if n_design is not None else len(dev_id_list)
        eff_nc = n_cal_i if n_cal is not None else len(cal_id_list)
    elif n_design is not None and n_cal is not None and n_design != n_cal:
        eff_nd = n_des_i
        eff_nc = n_cal_i
    else:
        eff_nd = m
        eff_nc = m

    clustered = eff_dev_cids is not None or cal_cluster_ids is not None
    n_cal_clusters: int | None = None
    if clustered:
        d_cids, c_cids = validate_disjoint_clusters(
            eff_dev_cids,
            cal_cluster_ids,
            n_design=(n_des_i if n_design is not None else (len(dev_id_list) if dev_id_list is not None else None)),
            n_cal=(n_cal_i if n_cal is not None else (len(cal_id_list) if cal_id_list is not None else None)),
            context="pareto_ltt_fst",
            dev_name=dev_cid_name,
            cal_name="cal_cluster_ids",
        )
        assert d_cids is not None and c_cids is not None
        if n_design is None:
            n_des_i = len(d_cids)
        if n_cal is None:
            n_cal_i = len(c_cids)
        n_cal_clusters = len(set(c_cids))

    validate_disjoint_splits(
        (design_pvals, design_utility),
        (cal_pvals, cal_utility),
        dev_coerced_arrays=(dp, du),
        cal_coerced_arrays=(cp, cu),
        n_design=eff_nd,
        n_cal=eff_nc,
        dev_ids=dev_id_list,
        cal_ids=cal_id_list,
        context="pareto_ltt_fst",
        check_value_duplicates=(not _prevalidated_disjoint),
    )

    n_ans_arr: np.ndarray | None = None
    n_err_arr: np.ndarray | None = None
    if (cal_n_ans is None) != (cal_n_err is None):
        raise ValueError("cal_n_ans and cal_n_err must either both be provided or both be None.")
    if cal_n_ans is not None and cal_n_err is not None:
        n_ans_arr = _coerce_nonbool_int_array(cal_n_ans, name="cal_n_ans")
        n_err_arr = _coerce_nonbool_int_array(cal_n_err, name="cal_n_err")
        if n_ans_arr.shape != (m,) or n_err_arr.shape != (m,):
            raise ValueError("cal_n_ans and cal_n_err must match candidate grid length.")
        if bool(np.any(n_ans_arr < 0)) or bool(np.any(n_err_arr < 0)):
            raise ValueError("cal_n_ans and cal_n_err must be non-negative.")
        if bool(np.any(n_err_arr > n_ans_arr)):
            raise ValueError("cal_n_err cannot exceed cal_n_ans.")

    if clustered:
        assert n_cal_clusters is not None
        min_n_req = cluster_betting_min_clusters_zero_error(rt, af) if rt is not None else 1
        feasible = (n_cal_clusters >= min_n_req) if rt is not None else True
    else:
        min_n_req = (
            int(math.ceil(math.log(1.0 / af) / (-math.log1p(-rt))))
            if rt is not None
            else 1
        )
        feasible = (n_cal_i >= min_n_req) if (rt is not None and n_cal is not None) else True

    frontier_idx = extract_pareto_frontier(
        dp,
        du,
        max_frontier=k_max,
        design_p_cap=design_p_cap,
    )
    rej_mask = mtp_fixed_sequence(cp[frontier_idx], af)
    cert_local = np.flatnonzero(rej_mask)
    frontier_tuple = tuple(int(x) for x in frontier_idx.tolist())

    if cert_local.size == 0:
        return ParetoLttFstResult(
            certified=False,
            chosen_index=None,
            frontier_indices=frontier_tuple,
            certified_indices=(),
            n_certified_set=0,
            frontier_size=len(frontier_tuple),
            chosen_pvalue=None,
            chosen_utility=None,
            chosen_n_ans=None,
            chosen_n_err=None,
            chosen_error_ucb=None,
            alpha=af,
            r_target=rt,
            n_design=n_des_i,
            n_cal=n_cal_i,
            feasible=feasible,
            min_n_required=min_n_req,
        )

    cert_global = frontier_idx[cert_local]
    best_pos = int(np.argmax(cu[cert_global]))
    chosen_idx = int(cert_global[best_pos])
    chosen_n_ans: int | None = None
    chosen_n_err: int | None = None
    chosen_ucb: float | None = None
    if n_ans_arr is not None and n_err_arr is not None:
        chosen_n_ans = int(n_ans_arr[chosen_idx])
        chosen_n_err = int(n_err_arr[chosen_idx])
        if not clustered:
            chosen_ucb = clopper_pearson_upper(chosen_n_err, chosen_n_ans, af) if chosen_n_ans > 0 else 1.0

    return ParetoLttFstResult(
        certified=True,
        chosen_index=chosen_idx,
        frontier_indices=frontier_tuple,
        certified_indices=tuple(int(x) for x in cert_global.tolist()),
        n_certified_set=int(cert_global.size),
        frontier_size=len(frontier_tuple),
        chosen_pvalue=float(cp[chosen_idx]),
        chosen_utility=float(cu[chosen_idx]),
        chosen_n_ans=chosen_n_ans,
        chosen_n_err=chosen_n_err,
        chosen_error_ucb=chosen_ucb,
        alpha=af,
        r_target=rt,
        n_design=n_des_i,
        n_cal=n_cal_i,
        feasible=feasible,
        min_n_required=min_n_req,
    )


# ---------------------------------------------------------------------------
# 5. Analytical Crossover Law & Pre-Data Router (Theorem A.2a / Prop A.2b / Rule A.2c)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossoverLawDiagnostics:
    """Crossover diagnostics between split `Pareto-LTT-FST` and full-sample `Grid-Holm`/`Grid-Bonf`."""

    n_total: int
    grid_size_total: int
    alpha: float
    design_frac: float
    r_min: float
    max_frontier: int
    m_grid_min0: int
    m_fst_min0: int
    n_fst_min0: int
    m_crit_kl_fst: float
    m_crit_kl_cyclic: float
    n_grid_viable: int
    n_crit_design: int
    kl_sample_ratio_grid_over_fst: float
    feasible_grid: bool = True
    feasible_fst: bool = True
    min_n_required: int = 1
    feasible: bool = True


@dataclass(frozen=True)
class CascadeRouteDecision:
    """Pre-data (zero-leakage) regime route between `pareto_ltt_fst` and `grid_holm`."""

    route: str  # "pareto_ltt_fst" | "grid_holm"
    reason: str
    diagnostics: CrossoverLawDiagnostics
    feasible: bool = True
    min_n_required: int = 1


def compute_cascade_crossover_law(
    n_total: int,
    grid_size_total: int,
    *,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    r_min: float = 0.10,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
) -> CrossoverLawDiagnostics:
    """Compute exact analytical zero-error floors and crossover diagnostics (Theorem T3B-1 Part A)."""
    n_tot = _validate_positive_int(n_total, name="n_total", minimum=1)
    m_tot = _validate_positive_int(grid_size_total, name="grid_size_total", minimum=1)
    af = _validate_unit_open(alpha, name="alpha")
    rho = _validate_unit_open(design_frac, name="design_frac")
    rm = _validate_unit_open(r_min, name="r_min")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    if _is_bool_like(grid_viability_mult) or not math.isfinite(float(grid_viability_mult)) or float(grid_viability_mult) <= 0.0:
        raise ValueError(f"grid_viability_mult must be finite and > 0, got {grid_viability_mult!r}.")
    gvm = float(grid_viability_mult)

    neg_log_1mr = -math.log1p(-rm)
    m_grid_min0 = int(math.ceil(math.log(float(m_tot) / af) / neg_log_1mr))
    m_fst_min0 = int(math.ceil(math.log(1.0 / af) / neg_log_1mr))
    n_fst_min0 = int(math.ceil(float(m_fst_min0) / (1.0 - rho)))

    l_eff = max(1, min(m_tot, k_max))
    log_m_crit_fst = (rho / (1.0 - rho)) * math.log(1.0 / af)
    m_crit_kl_fst = math.inf if log_m_crit_fst >= 709.78 else float(math.exp(log_m_crit_fst))
    log_m_crit_cyclic = (1.0 / (1.0 - rho)) * math.log(float(l_eff)) + log_m_crit_fst
    m_crit_kl_cyclic = math.inf if log_m_crit_cyclic >= 709.78 else float(math.exp(log_m_crit_cyclic))

    m_design_sep = int(math.ceil(math.log(float(l_eff) / af) / neg_log_1mr))
    n_crit_design = int(math.ceil(float(m_design_sep) / rho))
    n_grid_viable = int(math.ceil(gvm * float(m_grid_min0)))

    kl_ratio = ((1.0 - rho) * math.log(float(m_tot) / af)) / math.log(1.0 / af)
    feasible_grid = n_tot >= m_grid_min0
    feasible_fst = n_tot >= n_fst_min0
    min_n_single_pool = min(m_grid_min0, n_fst_min0)

    return CrossoverLawDiagnostics(
        n_total=n_tot,
        grid_size_total=m_tot,
        alpha=af,
        design_frac=rho,
        r_min=rm,
        max_frontier=k_max,
        m_grid_min0=m_grid_min0,
        m_fst_min0=m_fst_min0,
        n_fst_min0=n_fst_min0,
        m_crit_kl_fst=m_crit_kl_fst,
        m_crit_kl_cyclic=m_crit_kl_cyclic,
        n_grid_viable=n_grid_viable,
        n_crit_design=n_crit_design,
        kl_sample_ratio_grid_over_fst=float(kl_ratio),
        feasible_grid=feasible_grid,
        feasible_fst=feasible_fst,
        min_n_required=min_n_single_pool,
        feasible=(n_tot >= min_n_single_pool),
    )


def select_cascade_calibration_route(
    *,
    n_total: int,
    grid_size_total: int,
    r_e2e: float,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    r_s1: float | None = None,
    has_dev_proxy: bool = False,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
) -> CascadeRouteDecision:
    """Pure pre-data (zero-leakage) regime router between `pareto_ltt_fst` and `grid_holm`.

    Evaluates strictly from experimental metadata in exact precedence order:
      1. `has_dev_proxy` -> `pareto_ltt_fst` (zero sample-split tax)
      2. `M <= M_crit_kl_fst` -> `grid_holm` (checked BEFORE `r_s1` so tiny grids never split)
      3. `r_s1 is not None` -> `pareto_ltt_fst` (multi-risk Berger IUT Stage-1 sub-pool)
      4. `N_grid_viable <= N <= N_crit_design` -> `grid_holm` (Design Rule A.2c window)
      5. Else (`N < N_grid_viable` or `N > N_crit_design`) -> `pareto_ltt_fst`
    """
    re = _validate_unit_open(r_e2e, name="r_e2e")
    rs1 = _validate_unit_open(r_s1, name="r_s1") if r_s1 is not None else None
    r_min = min(re, rs1) if rs1 is not None else re
    diag = compute_cascade_crossover_law(
        n_total,
        grid_size_total,
        alpha=alpha,
        design_frac=design_frac,
        r_min=r_min,
        max_frontier=max_frontier,
        grid_viability_mult=grid_viability_mult,
    )
    if has_dev_proxy:
        req = diag.m_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="external_dev_proxy_zero_split_tax",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if float(diag.grid_size_total) <= diag.m_crit_kl_fst:
        req = diag.m_grid_min0
        return CascadeRouteDecision(
            route="grid_holm",
            reason="tiny_grid_below_m_crit_kl",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if rs1 is not None:
        req = diag.n_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="multi_risk_iut_stage1_subpool",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if diag.n_grid_viable <= diag.n_total <= diag.n_crit_design:
        req = diag.m_grid_min0
        return CascadeRouteDecision(
            route="grid_holm",
            reason="small_pool_loose_risk_grid_holm_viable",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if diag.n_total < diag.n_grid_viable:
        req = diag.n_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="below_grid_holm_viability_wall",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    req = diag.n_fst_min0
    return CascadeRouteDecision(
        route="pareto_ltt_fst",
        reason="above_n_crit_design_fst_dominates",
        diagnostics=diag,
        feasible=(diag.n_total >= req),
        min_n_required=req,
    )


def _compute_clustered_crossover_law(
    n_clusters_total: int,
    grid_size_total: int,
    *,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    r_min: float = 0.10,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    grid_weights: Sequence[float] | None = None,
    fst_weights: Sequence[float] | None = None,
) -> CrossoverLawDiagnostics:
    """Compute exact pre-data cluster-betting zero-error floors and crossover diagnostics (zero leakage)."""
    base = compute_cascade_crossover_law(
        n_clusters_total,
        grid_size_total,
        alpha=alpha,
        design_frac=design_frac,
        r_min=r_min,
        max_frontier=max_frontier,
        grid_viability_mult=grid_viability_mult,
    )
    af = base.alpha
    rho = base.design_frac
    rm = base.r_min
    m_tot = base.grid_size_total
    k_max = base.max_frontier
    gvm = float(grid_viability_mult)

    d_grid_min0 = cluster_betting_min_clusters_zero_error(
        rm, af / float(m_tot), gammas=gammas, weights=grid_weights
    )
    d_fst_min0 = cluster_betting_min_clusters_zero_error(
        rm, af, gammas=gammas, weights=fst_weights
    )
    n_fst_min0 = int(math.ceil(float(d_fst_min0) / (1.0 - rho)))

    l_eff = max(1, min(m_tot, k_max))
    d_design_sep = cluster_betting_min_clusters_zero_error(
        rm, af / float(l_eff), gammas=gammas, weights=fst_weights
    )
    n_crit_design = int(math.ceil(float(d_design_sep) / rho))
    n_grid_viable = int(math.ceil(gvm * float(d_grid_min0)))

    feasible_grid = base.n_total >= d_grid_min0
    feasible_fst = base.n_total >= n_fst_min0
    min_n_single_pool = min(d_grid_min0, n_fst_min0)

    return CrossoverLawDiagnostics(
        n_total=base.n_total,
        grid_size_total=m_tot,
        alpha=af,
        design_frac=rho,
        r_min=rm,
        max_frontier=k_max,
        m_grid_min0=d_grid_min0,
        m_fst_min0=d_fst_min0,
        n_fst_min0=n_fst_min0,
        m_crit_kl_fst=base.m_crit_kl_fst,
        m_crit_kl_cyclic=base.m_crit_kl_cyclic,
        n_grid_viable=n_grid_viable,
        n_crit_design=n_crit_design,
        kl_sample_ratio_grid_over_fst=base.kl_sample_ratio_grid_over_fst,
        feasible_grid=feasible_grid,
        feasible_fst=feasible_fst,
        min_n_required=min_n_single_pool,
        feasible=(base.n_total >= min_n_single_pool),
    )


def _select_clustered_cascade_route(
    *,
    n_total: int,
    grid_size_total: int,
    r_e2e: float,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    r_s1: float | None = None,
    has_dev_proxy: bool = False,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
    gammas: Sequence[float] = DEFAULT_CLUSTER_BETTING_GAMMAS,
    grid_weights: Sequence[float] | None = None,
    fst_weights: Sequence[float] | None = None,
) -> CascadeRouteDecision:
    """Pure pre-data (zero-leakage) clustered regime router using exact cluster-betting `D_min0` floors."""
    re = _validate_unit_open(r_e2e, name="r_e2e")
    rs1 = _validate_unit_open(r_s1, name="r_s1") if r_s1 is not None else None
    r_min = min(re, rs1) if rs1 is not None else re
    diag = _compute_clustered_crossover_law(
        n_total,
        grid_size_total,
        alpha=alpha,
        design_frac=design_frac,
        r_min=r_min,
        max_frontier=max_frontier,
        grid_viability_mult=grid_viability_mult,
        gammas=gammas,
        grid_weights=grid_weights,
        fst_weights=fst_weights,
    )
    if has_dev_proxy:
        req = diag.m_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="external_dev_proxy_zero_split_tax",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if float(diag.grid_size_total) <= diag.m_crit_kl_fst:
        req = diag.m_grid_min0
        return CascadeRouteDecision(
            route="grid_holm",
            reason="tiny_grid_below_m_crit_kl",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if rs1 is not None:
        req = diag.n_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="multi_risk_iut_stage1_subpool",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if diag.n_grid_viable <= diag.n_total <= diag.n_crit_design:
        req = diag.m_grid_min0
        return CascadeRouteDecision(
            route="grid_holm",
            reason="small_pool_loose_risk_grid_holm_viable",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if diag.n_total < diag.n_grid_viable:
        req = diag.n_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="below_grid_holm_viability_wall",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    req = diag.n_fst_min0
    return CascadeRouteDecision(
        route="pareto_ltt_fst",
        reason="above_n_crit_design_fst_dominates",
        diagnostics=diag,
        feasible=(diag.n_total >= req),
        min_n_required=req,
    )


# ---------------------------------------------------------------------------
# 6. 3-Stage Cascade Evaluation & Joint FWER Calibrator (`calibrate_cascade_fwer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CascadeCalibrationResult:
    """Joint FWER-certified multi-stage cascade thresholds and audit metadata."""

    certified: bool
    thresholds: tuple[float, float, float] | None  # (tau1, tau2, tau3); None iff not certified
    route: str
    route_reason: str
    routing_mode: str  # "pre_data" | "alpha_split_fallback"
    executed_branch: str
    n_certified_set: int
    frontier_size: int
    n_design_used: int
    n_cal_used: int
    alpha_spent_grid: float
    alpha_spent_fst: float
    diagnostics: CrossoverLawDiagnostics
    cal_summary: Mapping[str, float] | None = None
    feasible: bool = True
    min_n_required: int = 1
    error_ucb: float | None = None
    stage1_error_ucb: float | None = None


def _validate_stage_costs(stage_costs: Sequence[Any]) -> tuple[float, float, float]:
    if len(stage_costs) != 3:
        raise ValueError(f"stage_costs must have length 3, got {len(stage_costs)}.")
    out: list[float] = []
    for idx, c in enumerate(stage_costs):
        if _is_bool_like(c):
            raise ValueError(f"stage_costs[{idx}] cannot be bool, got {c!r}.")
        cf = float(c)
        if not math.isfinite(cf) or cf < 0.0:
            raise ValueError(f"stage_costs[{idx}] must be finite and >= 0, got {c!r}.")
        out.append(cf)
    if sum(out) <= 0.0:
        raise ValueError("stage_costs must have strictly positive total cost.")
    return (out[0], out[1], out[2])


def evaluate_cascade_single(
    stage_scores: Sequence[np.ndarray],
    stage_correct: Sequence[np.ndarray],
    tau: tuple[float, float, float],
    *,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    eot_eta: float = 0.5,
) -> dict[str, float]:
    """Evaluate a single 3-stage threshold tuple `(tau1, tau2, tau3)` losslessly in float64."""
    np = _np()
    s1, s2, s3 = stage_scores
    ok1, ok2, ok3 = stage_correct
    n = int(s1.shape[0])
    t1, t2, t3 = float(tau[0]), float(tau[1]), float(tau[2])
    c1, c2, c3 = stage_costs
    total_max_cost = c1 + c2 + c3

    exit1 = s1 >= t1
    esc1 = ~exit1
    exit2 = esc1 & (s2 >= t2)
    esc2 = esc1 & (~(s2 >= t2))
    exit3 = esc2 & (s3 >= t3)

    answered = exit1 | exit2 | exit3
    err1 = exit1 & (~ok1)
    err2 = exit2 & (~ok2)
    err3 = exit3 & (~ok3)
    err = err1 | err2 | err3

    n_ans = int(np.sum(answered))
    n_err = int(np.sum(err))
    n_ans1 = int(np.sum(exit1))
    n_err1 = int(np.sum(err1))
    n_ans2 = int(np.sum(exit2))
    n_err2 = int(np.sum(err2))
    n_ans3 = int(np.sum(exit3))
    n_err3 = int(np.sum(err3))

    cov = float(n_ans) / float(n) if n > 0 else 0.0
    cost_vec = c1 + esc1.astype(np.float64) * c2 + esc2.astype(np.float64) * c3
    norm_cost = float(np.mean(cost_vec)) / total_max_cost if n > 0 else 1.0
    sel_risk = (float(n_err) / float(n_ans)) if n_ans > 0 else 0.0
    s1_risk = (float(n_err1) / float(n_ans1)) if n_ans1 > 0 else 0.0
    far = float(n_err) / float(n) if n > 0 else 0.0
    eot = cov * (1.0 - float(eot_eta) * norm_cost)

    return {
        "n_ans": float(n_ans),
        "n_err": float(n_err),
        "n_ans1": float(n_ans1),
        "n_err1": float(n_err1),
        "n_ans2": float(n_ans2),
        "n_err2": float(n_err2),
        "n_ans3": float(n_ans3),
        "n_err3": float(n_err3),
        "coverage": cov,
        "norm_cost": norm_cost,
        "sel_risk": sel_risk,
        "s1_risk": s1_risk,
        "far": far,
        "eot": eot,
    }


def evaluate_cascade_grid(
    stage_scores: Sequence[np.ndarray],
    stage_correct: Sequence[np.ndarray],
    stage_grids: Sequence[np.ndarray],
    *,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    eot_eta: float = 0.5,
) -> dict[str, np.ndarray]:
    """Chunked vectorized exact evaluation over all `G1 * G2 * G3` 3-stage threshold tuples."""
    np = _np()
    s1, s2, s3 = stage_scores
    ok1, ok2, ok3 = stage_correct
    grid_t1, grid_t2, grid_t3 = stage_grids
    g1, g2, g3 = int(grid_t1.shape[0]), int(grid_t2.shape[0]), int(grid_t3.shape[0])
    n = int(s1.shape[0])
    c1, c2, c3 = stage_costs
    total_max_cost = c1 + c2 + c3

    n_ans1 = np.zeros(g1, dtype=np.int64)
    n_err1 = np.zeros(g1, dtype=np.int64)
    n_ans2 = np.zeros((g1, g2), dtype=np.int64)
    n_err2 = np.zeros((g1, g2), dtype=np.int64)
    n_esc2 = np.zeros((g1, g2), dtype=np.int64)
    n_ans3 = np.zeros((g1, g2, g3), dtype=np.int64)
    n_err3 = np.zeros((g1, g2, g3), dtype=np.int64)

    # Chunk size 4096 guarantees exact integer sums in IEEE-754 float64 (< 2^53) with tiny peak RSS.
    chunk_sz = 4096
    for start in range(0, n, chunk_sz):
        end = min(n, start + chunk_sz)
        s1_c = s1[start:end]
        s2_c = s2[start:end]
        s3_c = s3[start:end]
        bad1 = (~ok1[start:end]).astype(np.float64)
        bad2 = (~ok2[start:end]).astype(np.float64)
        bad3 = (~ok3[start:end]).astype(np.float64)

        ex1 = s1_c[None, :] >= grid_t1[:, None]
        esc1 = ~ex1
        p2_ge = s2_c[None, :] >= grid_t2[:, None]
        p2_lt = ~p2_ge
        p3_ge = s3_c[None, :] >= grid_t3[:, None]

        n_ans1 += np.sum(ex1, axis=1, dtype=np.int64)
        n_err1 += np.rint(ex1.astype(np.float64) @ bad1).astype(np.int64)

        esc1_f = esc1.astype(np.float64)
        p2_ge_f = p2_ge.astype(np.float64)
        p2_lt_f = p2_lt.astype(np.float64)
        n_ans2 += np.rint(esc1_f @ p2_ge_f.T).astype(np.int64)
        n_err2 += np.rint((esc1_f * bad2[None, :]) @ p2_ge_f.T).astype(np.int64)
        n_esc2 += np.rint(esc1_f @ p2_lt_f.T).astype(np.int64)

        esc2_3d = (esc1[:, None, :] & p2_lt[None, :, :]).reshape(g1 * g2, end - start).astype(np.float64)
        p3_ge_f = p3_ge.astype(np.float64)
        n_ans3 += np.rint(esc2_3d @ p3_ge_f.T).astype(np.int64).reshape(g1, g2, g3)
        n_err3 += np.rint((esc2_3d * bad3[None, :]) @ p3_ge_f.T).astype(np.int64).reshape(g1, g2, g3)

    n_esc1 = n - n_ans1
    tot_ans = (n_ans1[:, None, None] + n_ans2[:, :, None] + n_ans3).reshape(-1)
    tot_err = (n_err1[:, None, None] + n_err2[:, :, None] + n_err3).reshape(-1)
    tot_ans1 = np.broadcast_to(n_ans1[:, None, None], (g1, g2, g3)).reshape(-1)
    tot_err1 = np.broadcast_to(n_err1[:, None, None], (g1, g2, g3)).reshape(-1)

    cov = tot_ans.astype(np.float64) / float(n)
    mean_cost_3d = np.broadcast_to(
        c1
        + (n_esc1[:, None, None].astype(np.float64) / float(n)) * c2
        + (n_esc2[:, :, None].astype(np.float64) / float(n)) * c3,
        (g1, g2, g3),
    )
    norm_cost = mean_cost_3d.reshape(-1) / total_max_cost
    eot = cov * (1.0 - float(eot_eta) * norm_cost)

    return {
        "n_ans": tot_ans,
        "n_err": tot_err,
        "n_ans1": tot_ans1,
        "n_err1": tot_err1,
        "coverage": cov,
        "norm_cost": norm_cost,
        "eot": eot,
    }


def _compute_cascade_pvalues(
    stats: Mapping[str, np.ndarray],
    p_table_e2e: ExactBinomialPValueTable,
    *,
    p_table_s1: ExactBinomialPValueTable | None = None,
) -> np.ndarray:
    np = _np()
    p_e2e = p_table_e2e.pvalue_vec(stats["n_err"], stats["n_ans"])
    if p_table_s1 is None:
        return p_e2e
    p_s1 = p_table_s1.pvalue_vec(stats["n_err1"], stats["n_ans1"])
    return np.maximum(p_e2e, p_s1)


def _holm_effective_level(pvals: np.ndarray, chosen_idx: int, alpha: float) -> float:
    """Return exact uniform Holm step-down test level `alpha / (L - step)` at which `chosen_idx` rejected."""
    np = _np()
    order = np.argsort(pvals, kind="mergesort")
    length = int(pvals.shape[0])
    pos = int(np.flatnonzero(order == chosen_idx)[0])
    return float(alpha) / float(length - pos)


def _evaluate_cascade_grid_clustered(
    stage_scores: Sequence[np.ndarray],
    stage_correct: Sequence[np.ndarray],
    stage_grids: Sequence[np.ndarray],
    cluster_ids: list[Any],
    *,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    eot_eta: float = 0.5,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3-stage cascade grid aggregated per canonical cluster (shape `[D, M]`)."""
    np = _np()
    stats = evaluate_cascade_grid(
        stage_scores, stage_correct, stage_grids, stage_costs=stage_costs, eot_eta=eot_eta
    )
    _, _, order, starts = _canonical_cluster_encoding(cluster_ids)
    s1 = stage_scores[0][order]
    s2 = stage_scores[1][order]
    s3 = stage_scores[2][order]
    bad1 = ~stage_correct[0][order]
    bad2 = ~stage_correct[1][order]
    bad3 = ~stage_correct[2][order]
    grid_t1, grid_t2, grid_t3 = stage_grids
    g1, g2, g3 = int(grid_t1.shape[0]), int(grid_t2.shape[0]), int(grid_t3.shape[0])
    d_cnt = int(starts.shape[0])
    m_grid = g1 * g2 * g3

    c_ans = np.empty((d_cnt, m_grid), dtype=np.int64)
    c_err = np.empty((d_cnt, m_grid), dtype=np.int64)
    c_ans1 = np.empty((d_cnt, m_grid), dtype=np.int64)
    c_err1 = np.empty((d_cnt, m_grid), dtype=np.int64)

    ex1 = s1[:, None] >= grid_t1[None, :]
    err1 = ex1 & bad1[:, None]
    d_ans1_g1 = np.add.reduceat(ex1.astype(np.int64), starts, axis=0)
    d_err1_g1 = np.add.reduceat(err1.astype(np.int64), starts, axis=0)

    p2_ge = s2[:, None] >= grid_t2[None, :]
    p3_ge = s3[:, None] >= grid_t3[None, :]

    for i1 in range(g1):
        esc1_i = ~ex1[:, i1]
        a1_d = d_ans1_g1[:, i1]
        e1_d = d_err1_g1[:, i1]
        ex2_i = esc1_i[:, None] & p2_ge
        err2_i = ex2_i & bad2[:, None]
        d_ans2_i = np.add.reduceat(ex2_i.astype(np.int64), starts, axis=0)
        d_err2_i = np.add.reduceat(err2_i.astype(np.int64), starts, axis=0)
        for i2 in range(g2):
            esc2_ij = esc1_i & (~p2_ge[:, i2])
            ex3_ij = esc2_ij[:, None] & p3_ge
            err3_ij = ex3_ij & bad3[:, None]
            d_ans3_ij = np.add.reduceat(ex3_ij.astype(np.int64), starts, axis=0)
            d_err3_ij = np.add.reduceat(err3_ij.astype(np.int64), starts, axis=0)
            base = (i1 * g2 + i2) * g3
            c_ans[:, base : base + g3] = a1_d[:, None] + d_ans2_i[:, i2 : i2 + 1] + d_ans3_ij
            c_err[:, base : base + g3] = e1_d[:, None] + d_err2_i[:, i2 : i2 + 1] + d_err3_ij
            c_ans1[:, base : base + g3] = a1_d[:, None]
            c_err1[:, base : base + g3] = e1_d[:, None]

    return stats, c_ans, c_err, c_ans1, c_err1


def calibrate_cascade_fwer(
    stage_scores: Sequence[Any],
    stage_correct: Sequence[Any],
    stage_grids: Sequence[Any],
    *,
    r_e2e: float = 0.10,
    r_s1: float | None = None,
    alpha: float = 0.05,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    dev_proxy_scores: Sequence[Any] | None = None,
    dev_proxy_correct: Sequence[Any] | None = None,
    dev_proxy_ids: Sequence[Any] | None = None,
    cal_ids: Sequence[Any] | None = None,
    dev_cluster_ids: Sequence[Any] | None = None,
    cal_cluster_ids: Sequence[Any] | None = None,
    design_cluster_ids: Sequence[Any] | None = None,
    betting_weights: Sequence[float] | None = None,
    use_design_betting_weights: bool = False,
    design_betting_uniform_hedge: float = DEFAULT_DESIGN_BETTING_UNIFORM_HEDGE,
    design_frac: float = 0.25,
    max_frontier: int = 16,
    eot_eta: float = 0.5,
    routing: str = "pre_data",
    fallback_grid_alpha_frac: float = 0.20,
    split_seed: int = 42,
) -> CascadeCalibrationResult:
    """Joint finite-sample `FWER <= alpha` multi-stage cascade calibrator (Theorem T3B-1 Part A).

    Interprets higher score = higher confidence (`exit_k iff s_k >= tau_k`).
    All finite thresholds are returned losslessly in IEEE-754 float64 (`±math.inf` allowed in grids).
    When `cal_cluster_ids` (and `dev_cluster_ids`/`design_cluster_ids` for two-split external dev
    proxies) are provided, certifies **active-cluster-mean selective risk**
    `E[E_d / A_d | A_d > 0] <= r_e2e` (and `r_s1` when supplied; equal weight per active cluster,
    coinciding with item-weighted risk when `A_d` is constant across active clusters or independent
    of `E_d / A_d`), aligns `cal_summary["sel_risk"]` / `cal_summary["s1_risk"]` with the certified
    active-cluster mean (`<= error_ucb`), splits strictly at cluster boundaries, and routes using
    exact pre-data cluster-betting `D_min0` floors. Note that `use_design_betting_weights=True`
    applies strictly on disjoint two-split FST branches and falls back to uniform `1/G` on
    full-sample `grid_holm` branches. When all cluster IDs are `None`, preserves exact shipped
    i.i.d. `binom_cdf_le` behavior bit-for-bit.
    """
    np = _np()
    if routing not in ("pre_data", "alpha_split_fallback"):
        raise ValueError(f"Unsupported routing={routing!r}; expected 'pre_data' or 'alpha_split_fallback'.")
    re = _validate_unit_open(r_e2e, name="r_e2e")
    rs1 = _validate_unit_open(r_s1, name="r_s1") if r_s1 is not None else None
    af = _validate_unit_open(alpha, name="alpha")
    rho = _validate_unit_open(design_frac, name="design_frac")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    eta = _validate_unit_closed(eot_eta, name="eot_eta")
    fg_frac = _validate_unit_open(fallback_grid_alpha_frac, name="fallback_grid_alpha_frac")
    if _is_bool_like(split_seed) or not isinstance(split_seed, numbers.Integral):
        raise ValueError(f"split_seed must be an integer, got {split_seed!r}.")
    costs = _validate_stage_costs(stage_costs)
    if not isinstance(use_design_betting_weights, bool):
        raise ValueError(f"use_design_betting_weights must be bool, got {use_design_betting_weights!r}.")
    hedge_f = _validate_uniform_hedge(design_betting_uniform_hedge, name="design_betting_uniform_hedge")
    if betting_weights is not None and use_design_betting_weights:
        raise ValueError("calibrate_cascade_fwer: cannot specify both betting_weights and use_design_betting_weights=True.")
    if dev_cluster_ids is not None and design_cluster_ids is not None:
        raise ValueError(
            "calibrate_cascade_fwer: specify only one of dev_cluster_ids or design_cluster_ids, not both."
        )
    eff_dev_cids = dev_cluster_ids if dev_cluster_ids is not None else design_cluster_ids
    dev_cid_name = "design_cluster_ids" if design_cluster_ids is not None else "dev_cluster_ids"
    clustered = eff_dev_cids is not None or cal_cluster_ids is not None

    betting_weights_clean: tuple[float, ...] | None = None
    if betting_weights is not None:
        _validate_betting_grid(DEFAULT_CLUSTER_BETTING_GAMMAS, betting_weights)
        w_list = [float(x) for x in _materialize_1d_sequence(betting_weights, name="betting_weights")]
        w_tot = math.fsum(sorted(w_list))
        betting_weights_clean = tuple(w / w_tot for w in w_list)
    if not clustered and (betting_weights_clean is not None or use_design_betting_weights):
        raise ValueError(
            "calibrate_cascade_fwer: betting_weights and use_design_betting_weights require cal_cluster_ids."
        )

    if len(stage_scores) != 3 or len(stage_correct) != 3 or len(stage_grids) != 3:
        raise ValueError("stage_scores, stage_correct, and stage_grids must each have length 3.")

    cal_s = tuple(_coerce_finite_1d_float64(stage_scores[i], name=f"stage_scores[{i}]") for i in range(3))
    cal_ok = tuple(_coerce_1d_bool(stage_correct[i], name=f"stage_correct[{i}]") for i in range(3))
    grids = tuple(
        _coerce_finite_1d_float64(stage_grids[i], name=f"stage_grids[{i}]", allow_inf=True)
        for i in range(3)
    )

    n_total = int(cal_s[0].shape[0])
    if n_total < 2:
        raise ValueError(f"Calibration pool must have N >= 2 samples, got {n_total}.")
    for i in range(3):
        if int(cal_s[i].shape[0]) != n_total or int(cal_ok[i].shape[0]) != n_total:
            raise ValueError("All stage_scores and stage_correct arrays must have identical length N.")
        if int(grids[i].shape[0]) < 1:
            raise ValueError(f"stage_grids[{i}] must be non-empty.")

    if (dev_proxy_scores is None) != (dev_proxy_correct is None):
        raise ValueError("dev_proxy_scores and dev_proxy_correct must either both be None or both be provided.")

    has_dev = dev_proxy_scores is not None
    dev_s: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    dev_ok: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    dev_cids: list[Any] | None = None
    cal_cids: list[Any] | None = None
    n_dev = 0
    if has_dev:
        assert dev_proxy_scores is not None and dev_proxy_correct is not None
        if len(dev_proxy_scores) != 3 or len(dev_proxy_correct) != 3:
            raise ValueError("dev_proxy_scores and dev_proxy_correct must each have length 3.")
        if dev_proxy_scores is stage_scores or dev_proxy_correct is stage_correct:
            raise ValueError("dev_proxy and calibration splits must be strictly disjoint.")
        dev_s = tuple(
            _coerce_finite_1d_float64(dev_proxy_scores[i], name=f"dev_proxy_scores[{i}]") for i in range(3)
        )
        dev_ok = tuple(
            _coerce_1d_bool(dev_proxy_correct[i], name=f"dev_proxy_correct[{i}]") for i in range(3)
        )
        n_dev = int(dev_s[0].shape[0])
        if n_dev < 1:
            raise ValueError(f"dev_proxy pool must have N_dev >= 1, got {n_dev}.")
        for i in range(3):
            if int(dev_s[i].shape[0]) != n_dev or int(dev_ok[i].shape[0]) != n_dev:
                raise ValueError("All dev_proxy_scores and dev_proxy_correct arrays must have identical length N_dev.")
        validate_disjoint_splits(
            (*dev_proxy_scores, *dev_proxy_correct),
            (*stage_scores, *stage_correct),
            dev_coerced_arrays=(*dev_s, *dev_ok),
            cal_coerced_arrays=(*cal_s, *cal_ok),
            n_design=n_dev,
            n_cal=n_total,
            dev_ids=dev_proxy_ids,
            cal_ids=cal_ids,
            context="calibrate_cascade_fwer",
        )
        if clustered:
            dev_cids, cal_cids = validate_disjoint_clusters(
                eff_dev_cids,
                cal_cluster_ids,
                n_design=n_dev,
                n_cal=n_total,
                context="calibrate_cascade_fwer",
                dev_name=dev_cid_name,
                cal_name="cal_cluster_ids",
            )
    else:
        if dev_proxy_ids is not None:
            raise ValueError("dev_proxy_ids cannot be provided when dev_proxy_scores is None.")
        if eff_dev_cids is not None:
            raise ValueError(f"{dev_cid_name} cannot be provided when dev_proxy_scores is None.")
        if cal_ids is not None:
            _validate_unique_ids(cal_ids, expected_len=n_total, name="cal_ids", context="calibrate_cascade_fwer")
        if clustered:
            assert cal_cluster_ids is not None
            cal_cids = _validate_cluster_ids(
                cal_cluster_ids, expected_len=n_total, name="cal_cluster_ids", context="calibrate_cascade_fwer"
            )

    grid_tuples = [
        (float(t1), float(t2), float(t3))
        for t1 in grids[0].tolist()
        for t2 in grids[1].tolist()
        for t3 in grids[2].tolist()
    ]
    m_grid = len(grid_tuples)

    if clustered:
        assert cal_cids is not None
        n_cal_clusters_total = len(set(cal_cids))
        fst_floor_weights = (
            _best_case_design_hedge_weights(uniform_hedge=hedge_f)
            if use_design_betting_weights
            else betting_weights_clean
        )
        route_dec = _select_clustered_cascade_route(
            n_total=n_cal_clusters_total,
            grid_size_total=m_grid,
            r_e2e=re,
            r_s1=rs1,
            alpha=af,
            design_frac=rho,
            has_dev_proxy=has_dev,
            max_frontier=k_max,
            grid_weights=betting_weights_clean,
            fst_weights=fst_floor_weights,
        )

        def _compute_clustered_pvals(
            c_ans: np.ndarray,
            c_err: np.ndarray,
            c_ans1: np.ndarray,
            c_err1: np.ndarray,
            *,
            weights_e2e: Sequence[float] | np.ndarray | None = None,
            weights_s1: Sequence[float] | np.ndarray | None = None,
        ) -> np.ndarray:
            p_e2e = cluster_betting_p_value_matrix(c_err, c_ans, re, weights=weights_e2e)
            if rs1 is None:
                return p_e2e
            p_s1 = cluster_betting_p_value_matrix(c_err1, c_ans1, rs1, weights=weights_s1)
            return np.maximum(p_e2e, p_s1)

        def _split_pool_clustered() -> tuple[
            tuple[np.ndarray, np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray],
            list[Any],
            tuple[np.ndarray, np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray],
            list[Any],
        ]:
            if has_dev:
                assert dev_s is not None and dev_ok is not None and dev_cids is not None and cal_cids is not None
                return dev_s, dev_ok, dev_cids, cal_s, cal_ok, cal_cids
            assert cal_cids is not None
            d_idx, c_idx, d_c, c_c = _split_cluster_indices(
                cal_cids, design_frac=rho, split_seed=int(split_seed), context="calibrate_cascade_fwer"
            )
            return (
                tuple(arr[d_idx] for arr in cal_s),  # type: ignore[return-value]
                tuple(arr[d_idx] for arr in cal_ok),  # type: ignore[return-value]
                d_c,
                tuple(arr[c_idx] for arr in cal_s),  # type: ignore[return-value]
                tuple(arr[c_idx] for arr in cal_ok),  # type: ignore[return-value]
                c_c,
            )

        def _run_fst_clustered(
            d_s: tuple[np.ndarray, np.ndarray, np.ndarray],
            d_ok: tuple[np.ndarray, np.ndarray, np.ndarray],
            d_c: list[Any],
            c_s: tuple[np.ndarray, np.ndarray, np.ndarray],
            c_ok: tuple[np.ndarray, np.ndarray, np.ndarray],
            c_c: list[Any],
            eff_alpha: float,
        ) -> tuple[ParetoLttFstResult, Mapping[str, float] | None, float | None, float | None]:
            d_stats, da, de, da1, de1 = _evaluate_cascade_grid_clustered(
                d_s, d_ok, grids, d_c, stage_costs=costs, eot_eta=eta
            )
            d_pvals = _compute_clustered_pvals(
                da, de, da1, de1, weights_e2e=betting_weights_clean, weights_s1=betting_weights_clean
            )
            c_stats, ca, ce, ca1, ce1 = _evaluate_cascade_grid_clustered(
                c_s, c_ok, grids, c_c, stage_costs=costs, eot_eta=eta
            )
            w_e2e_cal: Sequence[float] | np.ndarray | None
            w_s1_cal: Sequence[float] | np.ndarray | None
            if use_design_betting_weights:
                w_e2e_cal = _compute_design_betting_weights_matrix(de, da, re, uniform_hedge=hedge_f)
                w_s1_cal = (
                    _compute_design_betting_weights_matrix(de1, da1, rs1, uniform_hedge=hedge_f)
                    if rs1 is not None
                    else None
                )
            else:
                w_e2e_cal = betting_weights_clean
                w_s1_cal = betting_weights_clean

            c_pvals = _compute_clustered_pvals(
                ca, ce, ca1, ce1, weights_e2e=w_e2e_cal, weights_s1=w_s1_cal
            )
            fst_res = pareto_ltt_fst(
                d_pvals,
                d_stats["eot"],
                c_pvals,
                c_stats["eot"],
                alpha=eff_alpha,
                max_frontier=k_max,
                r_target=min(re, rs1) if rs1 is not None else re,
                n_design=len(d_c),
                n_cal=len(c_c),
                cal_n_ans=c_stats["n_ans"],
                cal_n_err=c_stats["n_err"],
                dev_cluster_ids=d_c,
                cal_cluster_ids=c_c,
                _prevalidated_disjoint=True,
            )
            if not fst_res.certified or fst_res.chosen_index is None:
                return fst_res, None, None, None
            idx = fst_res.chosen_index
            chosen_tau = grid_tuples[idx]
            summary = evaluate_cascade_single(c_s, c_ok, chosen_tau, stage_costs=costs, eot_eta=eta)
            sel_w_e2e = w_e2e_cal[:, idx].tolist() if isinstance(w_e2e_cal, np.ndarray) else betting_weights_clean
            act_e2e = _extract_active_cluster_losses(ce[:, idx], ca[:, idx])
            err_ucb = cluster_betting_ucb(act_e2e, eff_alpha, weights=sel_w_e2e) if act_e2e else 1.0
            summary["page_sel_risk"] = summary["sel_risk"]
            summary["page_s1_risk"] = summary["s1_risk"]
            summary["n_active_clusters"] = float(len(act_e2e))
            summary["sel_risk"] = (math.fsum(sorted(act_e2e)) / float(len(act_e2e))) if act_e2e else 0.0
            act_s1 = _extract_active_cluster_losses(ce1[:, idx], ca1[:, idx])
            summary["s1_risk"] = (math.fsum(sorted(act_s1)) / float(len(act_s1))) if act_s1 else 0.0
            s1_ucb: float | None = None
            if rs1 is not None:
                sel_w_s1 = w_s1_cal[:, idx].tolist() if isinstance(w_s1_cal, np.ndarray) else betting_weights_clean
                s1_ucb = cluster_betting_ucb(act_s1, eff_alpha, weights=sel_w_s1) if act_s1 else 1.0
            return fst_res, summary, err_ucb, s1_ucb

        def _run_grid_holm_clustered(
            eff_alpha: float,
        ) -> tuple[bool, tuple[float, float, float] | None, int, Mapping[str, float] | None, float | None, float | None]:
            assert cal_cids is not None
            f_stats, fa, fe, fa1, fe1 = _evaluate_cascade_grid_clustered(
                cal_s, cal_ok, grids, cal_cids, stage_costs=costs, eot_eta=eta
            )
            f_pvals = _compute_clustered_pvals(
                fa, fe, fa1, fe1, weights_e2e=betting_weights_clean, weights_s1=betting_weights_clean
            )
            rej = mtp_weighted_holm(f_pvals, eff_alpha)
            cert_ids = np.flatnonzero(rej)
            if cert_ids.size == 0:
                return False, None, 0, None, None, None
            best_pos = int(np.argmax(f_stats["eot"][cert_ids]))
            chosen_idx = int(cert_ids[best_pos])
            chosen_tau = grid_tuples[chosen_idx]
            summary = evaluate_cascade_single(cal_s, cal_ok, chosen_tau, stage_costs=costs, eot_eta=eta)
            eff_level = _holm_effective_level(f_pvals, chosen_idx, eff_alpha)
            act_e2e = _extract_active_cluster_losses(fe[:, chosen_idx], fa[:, chosen_idx])
            err_ucb = cluster_betting_ucb(act_e2e, eff_level, weights=betting_weights_clean) if act_e2e else 1.0
            summary["page_sel_risk"] = summary["sel_risk"]
            summary["page_s1_risk"] = summary["s1_risk"]
            summary["n_active_clusters"] = float(len(act_e2e))
            summary["sel_risk"] = (math.fsum(sorted(act_e2e)) / float(len(act_e2e))) if act_e2e else 0.0
            act_s1 = _extract_active_cluster_losses(fe1[:, chosen_idx], fa1[:, chosen_idx])
            summary["s1_risk"] = (math.fsum(sorted(act_s1)) / float(len(act_s1))) if act_s1 else 0.0
            s1_ucb: float | None = None
            if rs1 is not None:
                s1_ucb = cluster_betting_ucb(act_s1, eff_level, weights=betting_weights_clean) if act_s1 else 1.0
            return True, chosen_tau, int(cert_ids.size), summary, err_ucb, s1_ucb

        if (
            routing == "alpha_split_fallback"
            and not has_dev
            and rs1 is None
            and float(m_grid) > route_dec.diagnostics.m_crit_kl_fst
        ):
            alpha_grid = af * fg_frac
            alpha_fst = af - alpha_grid
            diag_grid_fb = _compute_clustered_crossover_law(
                n_cal_clusters_total,
                m_grid,
                alpha=alpha_grid,
                design_frac=rho,
                r_min=re,
                max_frontier=k_max,
                grid_weights=betting_weights_clean,
                fst_weights=fst_floor_weights,
            )
            diag_fst_fb = _compute_clustered_crossover_law(
                n_cal_clusters_total,
                m_grid,
                alpha=alpha_fst,
                design_frac=rho,
                r_min=re,
                max_frontier=k_max,
                grid_weights=betting_weights_clean,
                fst_weights=fst_floor_weights,
            )
            min_n_fb = min(diag_grid_fb.m_grid_min0, diag_fst_fb.n_fst_min0)
            cert_g, tau_g, n_cert_g, sum_g, ucb_g, s1_ucb_g = _run_grid_holm_clustered(alpha_grid)
            if cert_g:
                return CascadeCalibrationResult(
                    certified=True,
                    thresholds=tau_g,
                    route=route_dec.route,
                    route_reason=route_dec.reason,
                    routing_mode=routing,
                    executed_branch="grid_holm_alpha_split",
                    n_certified_set=n_cert_g,
                    frontier_size=m_grid,
                    n_design_used=0,
                    n_cal_used=n_cal_clusters_total,
                    alpha_spent_grid=alpha_grid,
                    alpha_spent_fst=0.0,
                    diagnostics=route_dec.diagnostics,
                    cal_summary=sum_g,
                    feasible=(n_cal_clusters_total >= min_n_fb),
                    min_n_required=min_n_fb,
                    error_ucb=ucb_g,
                    stage1_error_ucb=s1_ucb_g,
                )
            d_s, d_ok, d_c, c_s, c_ok, c_c = _split_pool_clustered()
            fst_res, sum_f, ucb_f, s1_ucb_f = _run_fst_clustered(d_s, d_ok, d_c, c_s, c_ok, c_c, alpha_fst)
            return CascadeCalibrationResult(
                certified=fst_res.certified,
                thresholds=grid_tuples[fst_res.chosen_index] if fst_res.chosen_index is not None else None,
                route=route_dec.route,
                route_reason=route_dec.reason,
                routing_mode=routing,
                executed_branch="pareto_ltt_fst_fallback",
                n_certified_set=fst_res.n_certified_set,
                frontier_size=fst_res.frontier_size,
                n_design_used=len(set(d_c)),
                n_cal_used=len(set(c_c)),
                alpha_spent_grid=alpha_grid,
                alpha_spent_fst=alpha_fst,
                diagnostics=route_dec.diagnostics,
                cal_summary=sum_f,
                feasible=(n_cal_clusters_total >= min_n_fb),
                min_n_required=min_n_fb,
                error_ucb=ucb_f,
                stage1_error_ucb=s1_ucb_f,
            )

        if route_dec.route == "grid_holm":
            cert_g, tau_g, n_cert_g, sum_g, ucb_g, s1_ucb_g = _run_grid_holm_clustered(af)
            return CascadeCalibrationResult(
                certified=cert_g,
                thresholds=tau_g,
                route=route_dec.route,
                route_reason=route_dec.reason,
                routing_mode=routing,
                executed_branch="grid_holm",
                n_certified_set=n_cert_g,
                frontier_size=m_grid,
                n_design_used=0,
                n_cal_used=n_cal_clusters_total,
                alpha_spent_grid=af,
                alpha_spent_fst=0.0,
                diagnostics=route_dec.diagnostics,
                cal_summary=sum_g,
                feasible=route_dec.feasible,
                min_n_required=route_dec.min_n_required,
                error_ucb=ucb_g,
                stage1_error_ucb=s1_ucb_g,
            )

        d_s, d_ok, d_c, c_s, c_ok, c_c = _split_pool_clustered()
        fst_res, sum_f, ucb_f, s1_ucb_f = _run_fst_clustered(d_s, d_ok, d_c, c_s, c_ok, c_c, af)
        return CascadeCalibrationResult(
            certified=fst_res.certified,
            thresholds=grid_tuples[fst_res.chosen_index] if fst_res.chosen_index is not None else None,
            route=route_dec.route,
            route_reason=route_dec.reason,
            routing_mode=routing,
            executed_branch="pareto_ltt_fst_devproxy" if has_dev else "pareto_ltt_fst_split",
            n_certified_set=fst_res.n_certified_set,
            frontier_size=fst_res.frontier_size,
            n_design_used=len(set(d_c)),
            n_cal_used=len(set(c_c)),
            alpha_spent_grid=0.0,
            alpha_spent_fst=af,
            diagnostics=route_dec.diagnostics,
            cal_summary=sum_f,
            feasible=route_dec.feasible,
            min_n_required=route_dec.min_n_required,
            error_ucb=ucb_f,
            stage1_error_ucb=s1_ucb_f,
        )

    route_dec = select_cascade_calibration_route(
        n_total=n_total,
        grid_size_total=m_grid,
        r_e2e=re,
        r_s1=rs1,
        alpha=af,
        design_frac=rho,
        has_dev_proxy=has_dev,
        max_frontier=k_max,
    )

    def _split_pool() -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ]:
        if has_dev:
            assert dev_s is not None and dev_ok is not None
            return dev_s, dev_ok, cal_s, cal_ok
        # Exact `n_cal = floor(n_total * (1 - rho))` matches `n_fst_min0 = ceil(m_fst_min0 / (1 - rho))`.
        n_cal_split = max(1, min(n_total - 1, int(math.floor(float(n_total) * (1.0 - rho)))))
        n_design = n_total - n_cal_split
        perm = np.random.default_rng(int(split_seed)).permutation(n_total)
        d_idx = perm[:n_design]
        c_idx = perm[n_design:]
        return (
            tuple(arr[d_idx] for arr in cal_s),  # type: ignore[return-value]
            tuple(arr[d_idx] for arr in cal_ok),  # type: ignore[return-value]
            tuple(arr[c_idx] for arr in cal_s),  # type: ignore[return-value]
            tuple(arr[c_idx] for arr in cal_ok),  # type: ignore[return-value]
        )

    def _run_fst(
        d_s: tuple[np.ndarray, np.ndarray, np.ndarray],
        d_ok: tuple[np.ndarray, np.ndarray, np.ndarray],
        c_s: tuple[np.ndarray, np.ndarray, np.ndarray],
        c_ok: tuple[np.ndarray, np.ndarray, np.ndarray],
        eff_alpha: float,
    ) -> tuple[ParetoLttFstResult, Mapping[str, float] | None, float | None, float | None]:
        nd = int(d_s[0].shape[0])
        nc = int(c_s[0].shape[0])
        d_stats = evaluate_cascade_grid(d_s, d_ok, grids, stage_costs=costs, eot_eta=eta)
        d_pvals = _compute_cascade_pvalues(
            d_stats,
            ExactBinomialPValueTable(nd, re),
            p_table_s1=ExactBinomialPValueTable(nd, rs1) if rs1 is not None else None,
        )
        c_stats = evaluate_cascade_grid(c_s, c_ok, grids, stage_costs=costs, eot_eta=eta)
        c_pvals = _compute_cascade_pvalues(
            c_stats,
            ExactBinomialPValueTable(nc, re),
            p_table_s1=ExactBinomialPValueTable(nc, rs1) if rs1 is not None else None,
        )
        fst_res = pareto_ltt_fst(
            d_pvals,
            d_stats["eot"],
            c_pvals,
            c_stats["eot"],
            alpha=eff_alpha,
            max_frontier=k_max,
            r_target=min(re, rs1) if rs1 is not None else re,
            n_design=nd,
            n_cal=nc,
            cal_n_ans=c_stats["n_ans"],
            cal_n_err=c_stats["n_err"],
            _prevalidated_disjoint=True,
        )
        if not fst_res.certified or fst_res.chosen_index is None:
            return fst_res, None, None, None
        chosen_tau = grid_tuples[fst_res.chosen_index]
        summary = evaluate_cascade_single(c_s, c_ok, chosen_tau, stage_costs=costs, eot_eta=eta)
        n_ans_sel = int(summary["n_ans"])
        n_err_sel = int(summary["n_err"])
        err_ucb = clopper_pearson_upper(n_err_sel, n_ans_sel, eff_alpha) if n_ans_sel > 0 else 1.0
        s1_ucb: float | None = None
        if rs1 is not None:
            n_ans1_sel = int(summary["n_ans1"])
            n_err1_sel = int(summary["n_err1"])
            s1_ucb = clopper_pearson_upper(n_err1_sel, n_ans1_sel, eff_alpha) if n_ans1_sel > 0 else 1.0
        return fst_res, summary, err_ucb, s1_ucb

    def _run_grid_holm(
        eff_alpha: float,
    ) -> tuple[bool, tuple[float, float, float] | None, int, Mapping[str, float] | None, float | None, float | None]:
        f_stats = evaluate_cascade_grid(cal_s, cal_ok, grids, stage_costs=costs, eot_eta=eta)
        f_pvals = _compute_cascade_pvalues(
            f_stats,
            ExactBinomialPValueTable(n_total, re),
            p_table_s1=ExactBinomialPValueTable(n_total, rs1) if rs1 is not None else None,
        )
        rej = mtp_weighted_holm(f_pvals, eff_alpha)
        cert_ids = np.flatnonzero(rej)
        if cert_ids.size == 0:
            return False, None, 0, None, None, None
        best_pos = int(np.argmax(f_stats["eot"][cert_ids]))
        chosen_idx = int(cert_ids[best_pos])
        chosen_tau = grid_tuples[chosen_idx]
        summary = evaluate_cascade_single(cal_s, cal_ok, chosen_tau, stage_costs=costs, eot_eta=eta)
        eff_level = _holm_effective_level(f_pvals, chosen_idx, eff_alpha)
        n_ans_sel = int(summary["n_ans"])
        n_err_sel = int(summary["n_err"])
        err_ucb = clopper_pearson_upper(n_err_sel, n_ans_sel, eff_level) if n_ans_sel > 0 else 1.0
        s1_ucb: float | None = None
        if rs1 is not None:
            n_ans1_sel = int(summary["n_ans1"])
            n_err1_sel = int(summary["n_err1"])
            s1_ucb = clopper_pearson_upper(n_err1_sel, n_ans1_sel, eff_level) if n_ans1_sel > 0 else 1.0
        return True, chosen_tau, int(cert_ids.size), summary, err_ucb, s1_ucb

    if (
        routing == "alpha_split_fallback"
        and not has_dev
        and rs1 is None
        and float(m_grid) > route_dec.diagnostics.m_crit_kl_fst
    ):
        alpha_grid = af * fg_frac
        alpha_fst = af - alpha_grid
        diag_grid_fb = compute_cascade_crossover_law(
            n_total, m_grid, alpha=alpha_grid, design_frac=rho, r_min=re, max_frontier=k_max
        )
        diag_fst_fb = compute_cascade_crossover_law(
            n_total, m_grid, alpha=alpha_fst, design_frac=rho, r_min=re, max_frontier=k_max
        )
        min_n_fb = min(diag_grid_fb.m_grid_min0, diag_fst_fb.n_fst_min0)
        cert_g, tau_g, n_cert_g, sum_g, ucb_g, s1_ucb_g = _run_grid_holm(alpha_grid)
        if cert_g:
            return CascadeCalibrationResult(
                certified=True,
                thresholds=tau_g,
                route=route_dec.route,
                route_reason=route_dec.reason,
                routing_mode=routing,
                executed_branch="grid_holm_alpha_split",
                n_certified_set=n_cert_g,
                frontier_size=m_grid,
                n_design_used=0,
                n_cal_used=n_total,
                alpha_spent_grid=alpha_grid,
                alpha_spent_fst=0.0,
                diagnostics=route_dec.diagnostics,
                cal_summary=sum_g,
                feasible=(n_total >= min_n_fb),
                min_n_required=min_n_fb,
                error_ucb=ucb_g,
                stage1_error_ucb=s1_ucb_g,
            )
        d_s, d_ok, c_s, c_ok = _split_pool()
        fst_res, sum_f, ucb_f, s1_ucb_f = _run_fst(d_s, d_ok, c_s, c_ok, alpha_fst)
        return CascadeCalibrationResult(
            certified=fst_res.certified,
            thresholds=grid_tuples[fst_res.chosen_index] if fst_res.chosen_index is not None else None,
            route=route_dec.route,
            route_reason=route_dec.reason,
            routing_mode=routing,
            executed_branch="pareto_ltt_fst_fallback",
            n_certified_set=fst_res.n_certified_set,
            frontier_size=fst_res.frontier_size,
            n_design_used=fst_res.n_design,
            n_cal_used=fst_res.n_cal,
            alpha_spent_grid=alpha_grid,
            alpha_spent_fst=alpha_fst,
            diagnostics=route_dec.diagnostics,
            cal_summary=sum_f,
            feasible=(n_total >= min_n_fb),
            min_n_required=min_n_fb,
            error_ucb=ucb_f,
            stage1_error_ucb=s1_ucb_f,
        )

    if route_dec.route == "grid_holm":
        cert_g, tau_g, n_cert_g, sum_g, ucb_g, s1_ucb_g = _run_grid_holm(af)
        return CascadeCalibrationResult(
            certified=cert_g,
            thresholds=tau_g,
            route=route_dec.route,
            route_reason=route_dec.reason,
            routing_mode=routing,
            executed_branch="grid_holm",
            n_certified_set=n_cert_g,
            frontier_size=m_grid,
            n_design_used=0,
            n_cal_used=n_total,
            alpha_spent_grid=af,
            alpha_spent_fst=0.0,
            diagnostics=route_dec.diagnostics,
            cal_summary=sum_g,
            feasible=route_dec.feasible,
            min_n_required=route_dec.min_n_required,
            error_ucb=ucb_g,
            stage1_error_ucb=s1_ucb_g,
        )

    d_s, d_ok, c_s, c_ok = _split_pool()
    fst_res, sum_f, ucb_f, s1_ucb_f = _run_fst(d_s, d_ok, c_s, c_ok, af)
    return CascadeCalibrationResult(
        certified=fst_res.certified,
        thresholds=grid_tuples[fst_res.chosen_index] if fst_res.chosen_index is not None else None,
        route=route_dec.route,
        route_reason=route_dec.reason,
        routing_mode=routing,
        executed_branch="pareto_ltt_fst_devproxy" if has_dev else "pareto_ltt_fst_split",
        n_certified_set=fst_res.n_certified_set,
        frontier_size=fst_res.frontier_size,
        n_design_used=fst_res.n_design,
        n_cal_used=fst_res.n_cal,
        alpha_spent_grid=0.0,
        alpha_spent_fst=af,
        diagnostics=route_dec.diagnostics,
        cal_summary=sum_f,
        feasible=route_dec.feasible,
        min_n_required=route_dec.min_n_required,
        error_ucb=ucb_f,
        stage1_error_ucb=s1_ucb_f,
    )


__all__ = [
    "DEFAULT_CLUSTER_BETTING_GAMMAS",
    "DEFAULT_DESIGN_BETTING_TEMPERING",
    "DEFAULT_DESIGN_BETTING_UNIFORM_HEDGE",
    "MIN_DESIGN_BETTING_UNIFORM_HEDGE",
    "CascadeCalibrationResult",
    "CascadeRouteDecision",
    "CrossoverLawDiagnostics",
    "ExactBinomialPValueTable",
    "ParetoLttFstResult",
    "_ExactBinomialPValueTable",
    "calibrate_cascade_fwer",
    "clopper_pearson_upper",
    "cluster_betting_e_value",
    "cluster_betting_min_clusters_zero_error",
    "cluster_betting_p_value",
    "cluster_betting_p_value_matrix",
    "cluster_betting_ucb",
    "compute_cascade_crossover_law",
    "compute_design_betting_weights",
    "evaluate_cascade_grid",
    "evaluate_cascade_single",
    "exact_binom_cdf",
    "extract_pareto_frontier",
    "mtp_bonferroni",
    "mtp_cyclic_fallback",
    "mtp_fixed_sequence",
    "mtp_weighted_holm",
    "pareto_ltt_fst",
    "select_cascade_calibration_route",
    "validate_disjoint_clusters",
    "validate_disjoint_splits",
    "verify_binomial_table_parity",
]
