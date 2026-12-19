"""Pure-stdlib O(|V|+|E|) 1D Hodge-curl cycle-consistency verifier & fault localizer.

Imports only `math` and `itemgetter` (zero `numpy`, `mlx`, `scipy`, `dataclasses`,
`typing`). Strictly 1D scalar additive (`x_v - x_u = y_e`) and log-ratio
(`x_v / x_u = r_e > 0`) constraint graphs; rejects high-d containers fail-closed.

Guarantees:
  - O(|V|+|E|) verification with iterative Tarjan offline LCA and tree-difference
    clean-cycle counting (deterministic 64-bit XOR clean-cycle set signatures prevent
    collapsing edges on distinct clean cycles). Materializing `ViolatedCycle.edge_indices`
    is output-sensitive O(sum |C_v|).
  - IEEE-754 prefix error guards eliminate root-potential scale contamination,
    catastrophic cancellation, and `tree_tol` ULP inflation via exact `math.fsum`.
  - `[U2]` Pre-peel minimal `ambiguity_classes` (basis-invariant cographic-matroid
    series equivalence classes for single-fault graphs), tie-aware
    `is_uniquely_localized`, and cycle-gated `refine_suspects_with_inequalities`
    strictly behind `not result.is_consistent` (preserving 0.0% clean-graph FPR).
"""

from __future__ import annotations

import math

try:
    from _operator import itemgetter as _itemgetter
except ImportError:  # pragma: no cover
    from operator import itemgetter as _itemgetter

_IG0, _IG1, _IG2, _IG3, _IG4 = _itemgetter(0), _itemgetter(1), _itemgetter(2), _itemgetter(3), _itemgetter(4)
_NUM_TYPES = {float, int}
_NODE_FAST = {int, str}
_LOG, _LOG1P, _ISFINITE = math.log, math.log1p, math.isfinite
_U = 2.220446049250313e-16  # 2 * unit roundoff (ulp(1.0)): strict float64 add/sub bound
_DETAIL_MOD: object | None = None


def _get_detail() -> object:
    global _DETAIL_MOD
    if _DETAIL_MOD is None:
        if __package__:
            from . import _hodge_cycle_detail as _mod
        else:
            import _hodge_cycle_detail as _mod  # type: ignore[no-redef]
        _DETAIL_MOD = _mod
    return _DETAIL_MOD


class _SlotRecord:
    __slots__ = ()

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={getattr(self, k)!r}" for k in self.__slots__)
        return f"{type(self).__name__}({fields})"

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(getattr(self, k) == getattr(other, k) for k in self.__slots__)


class CycleEdge(_SlotRecord):
    """Directed 1D scalar constraint edge `(u -> v)` with optional tolerance and label."""

    __slots__ = ("u", "v", "value", "tol", "label")

    def __init__(self, u: object, v: object, value: float, tol: float | None = None, label: str | None = None) -> None:
        self.u, self.v, self.value, self.tol, self.label = u, v, value, tol, label


class ViolatedCycle(_SlotRecord):
    """Fundamental cycle whose Hodge curl exceeds exact cycle rounding tolerance."""

    __slots__ = ("chord_index", "edge_indices", "curl", "tolerance", "excess", "label")

    def __init__(self, chord_index: int, edge_indices: tuple[int, ...], curl: float, tolerance: float, excess: float, label: str | None = None) -> None:
        self.chord_index, self.edge_indices, self.curl, self.tolerance, self.excess, self.label = chord_index, edge_indices, curl, tolerance, excess, label

    def to_dict(self) -> dict[str, object]:
        return {
            "chord_index": int(self.chord_index), "edge_indices": list(self.edge_indices),
            "curl": float(self.curl), "tolerance": float(self.tolerance),
            "excess": float(self.excess), "label": self.label,
        }


class SuspectEdge(_SlotRecord):
    """Ranked candidate corrupted edge localized by L0 Hodge-curl residual peeling."""

    __slots__ = ("edge_index", "u", "v", "label", "estimated_delta", "net_cycle_reduction", "violated_cycle_count", "clean_cycle_count")

    def __init__(self, edge_index: int, u: object, v: object, label: str | None, estimated_delta: float, net_cycle_reduction: int, violated_cycle_count: int, clean_cycle_count: int) -> None:
        self.edge_index, self.u, self.v, self.label = edge_index, u, v, label
        self.estimated_delta, self.net_cycle_reduction = estimated_delta, net_cycle_reduction
        self.violated_cycle_count, self.clean_cycle_count = violated_cycle_count, clean_cycle_count

    def to_dict(self) -> dict[str, object]:
        return {
            "edge_index": int(self.edge_index),
            "u": self.u if isinstance(self.u, (str, int, float)) else repr(self.u),
            "v": self.v if isinstance(self.v, (str, int, float)) else repr(self.v),
            "label": self.label, "estimated_delta": float(self.estimated_delta),
            "net_cycle_reduction": int(self.net_cycle_reduction),
            "violated_cycle_count": int(self.violated_cycle_count),
            "clean_cycle_count": int(self.clean_cycle_count),
        }


class AmbiguityClass(_SlotRecord):
    """Pre-peel minimal cycle-incidence equivalence class of indistinguishable suspect edges."""

    __slots__ = ("edge_indices", "labels", "violated_cycle_indices", "fixed_cycle_count", "clean_cycle_count", "net_cycle_reduction", "estimated_deltas", "residual_reduction")

    def __init__(self, edge_indices: tuple[int, ...], labels: tuple[str | None, ...], violated_cycle_indices: tuple[int, ...], fixed_cycle_count: int, clean_cycle_count: int, net_cycle_reduction: int, estimated_deltas: tuple[float, ...], residual_reduction: float = 0.0) -> None:
        self.edge_indices, self.labels, self.violated_cycle_indices = edge_indices, labels, violated_cycle_indices
        self.fixed_cycle_count, self.clean_cycle_count, self.net_cycle_reduction = fixed_cycle_count, clean_cycle_count, net_cycle_reduction
        self.estimated_deltas, self.residual_reduction = estimated_deltas, residual_reduction

    @property
    def size(self) -> int:
        return len(self.edge_indices)

    def __len__(self) -> int:
        return len(self.edge_indices)

    def rank_key(self) -> tuple[int, int, int, float]:
        return (-self.net_cycle_reduction, self.clean_cycle_count, -self.fixed_cycle_count, -round(self.residual_reduction, 9))

    def to_dict(self) -> dict[str, object]:
        return {
            "edge_indices": list(self.edge_indices), "labels": list(self.labels), "size": len(self.edge_indices),
            "violated_cycle_indices": list(self.violated_cycle_indices),
            "fixed_cycle_count": int(self.fixed_cycle_count), "clean_cycle_count": int(self.clean_cycle_count),
            "net_cycle_reduction": int(self.net_cycle_reduction),
            "estimated_deltas": [float(d) for d in self.estimated_deltas],
            "residual_reduction": float(self.residual_reduction),
        }


class CycleVerificationResult(_SlotRecord):
    """Result of 1D Hodge-curl cycle-consistency verification and fault localization."""

    __slots__ = (
        "is_consistent", "mode", "n_nodes", "n_edges", "n_components", "n_fundamental_cycles",
        "n_violated_cycles", "max_abs_curl", "max_excess", "violated_cycles", "suspects",
        "ambiguity_classes", "is_uniquely_localized", "default_tol", "tol_mode",
    )

    def __init__(self, is_consistent: bool, mode: str, n_nodes: int, n_edges: int, n_components: int, n_fundamental_cycles: int, n_violated_cycles: int, max_abs_curl: float, max_excess: float, violated_cycles: tuple[ViolatedCycle, ...], suspects: tuple[SuspectEdge, ...], ambiguity_classes: tuple[AmbiguityClass, ...] = (), is_uniquely_localized: bool = False, default_tol: float = 0.0, tol_mode: str = "additive") -> None:
        self.is_consistent, self.mode, self.n_nodes, self.n_edges, self.n_components = is_consistent, mode, n_nodes, n_edges, n_components
        self.n_fundamental_cycles, self.n_violated_cycles, self.max_abs_curl, self.max_excess = n_fundamental_cycles, n_violated_cycles, max_abs_curl, max_excess
        self.violated_cycles, self.suspects, self.ambiguity_classes, self.is_uniquely_localized = violated_cycles, suspects, ambiguity_classes, is_uniquely_localized
        self.default_tol, self.tol_mode = default_tol, tol_mode

    def to_dict(self) -> dict[str, object]:
        return {
            "is_consistent": bool(self.is_consistent), "mode": str(self.mode),
            "n_nodes": int(self.n_nodes), "n_edges": int(self.n_edges), "n_components": int(self.n_components),
            "n_fundamental_cycles": int(self.n_fundamental_cycles), "n_violated_cycles": int(self.n_violated_cycles),
            "max_abs_curl": float(self.max_abs_curl), "max_excess": float(self.max_excess),
            "violated_cycles": [c.to_dict() for c in self.violated_cycles],
            "suspects": [s.to_dict() for s in self.suspects],
            "ambiguity_classes": [a.to_dict() for a in self.ambiguity_classes],
            "is_uniquely_localized": bool(self.is_uniquely_localized),
            "default_tol": float(self.default_tol), "tol_mode": str(self.tol_mode),
        }


class EdgeBound(_SlotRecord):
    """1D scalar bound `min_value <= edge_value <= max_value` for cycle-gated disambiguation."""

    __slots__ = ("edge", "min_value", "max_value", "tol", "label")

    def __init__(self, edge: int | str, min_value: float | None = None, max_value: float | None = None, tol: float | None = None, label: str | None = None) -> None:
        self.edge, self.min_value, self.max_value, self.tol, self.label = edge, min_value, max_value, tol, label


class EdgeInequality(_SlotRecord):
    """1D relational inequality `y[lhs] <= rhs_scale * y[rhs] + rhs_offset` (or `>=`)."""

    __slots__ = ("lhs_edge", "rhs_edge", "rhs_scale", "rhs_offset", "sense", "tol", "weight", "label")

    def __init__(self, lhs_edge: int | str, rhs_edge: int | str, rhs_scale: float = 1.0, rhs_offset: float = 0.0, sense: str = "<=", tol: float | None = None, weight: float = 1.0, label: str | None = None) -> None:
        self.lhs_edge, self.rhs_edge, self.rhs_scale, self.rhs_offset = lhs_edge, rhs_edge, rhs_scale, rhs_offset
        self.sense, self.tol, self.weight, self.label = sense, tol, weight, label


class NodeInequality(_SlotRecord):
    """1D node potential bound `min_diff <= x_v - x_u <= max_diff` (additive) or `x_v / x_u` (log_ratio).

    Exact and path-independent on single-fault graphs after repairing the true fault; on
    multi-fault graphs, evaluates potentials along a spanning forest of the partially repaired graph.
    """

    __slots__ = ("u", "v", "min_diff", "max_diff", "tol", "label")

    def __init__(self, u: object, v: object, min_diff: float | None = 0.0, max_diff: float | None = None, tol: float | None = None, label: str | None = None) -> None:
        self.u, self.v, self.min_diff, self.max_diff, self.tol, self.label = u, v, min_diff, max_diff, tol, label


class InequalityRefinementResult(_SlotRecord):
    """Result of cycle-gated 1D inequality disambiguation on top ambiguity class(es)."""

    __slots__ = (
        "applied", "is_consistent", "class_index", "original_edge_indices", "feasible_edge_indices",
        "eliminated_edge_indices", "refined_edge_indices", "refined_labels", "is_uniquely_localized",
        "observed_violation_scores", "counterfactual_violation_counts",
    )

    def __init__(self, applied: bool, is_consistent: bool, class_index: int, original_edge_indices: tuple[int, ...], feasible_edge_indices: tuple[int, ...], eliminated_edge_indices: tuple[int, ...], refined_edge_indices: tuple[int, ...], refined_labels: tuple[str | None, ...], is_uniquely_localized: bool, observed_violation_scores: dict[int, float], counterfactual_violation_counts: dict[int, int]) -> None:
        self.applied, self.is_consistent, self.class_index = applied, is_consistent, class_index
        self.original_edge_indices, self.feasible_edge_indices, self.eliminated_edge_indices = original_edge_indices, feasible_edge_indices, eliminated_edge_indices
        self.refined_edge_indices, self.refined_labels, self.is_uniquely_localized = refined_edge_indices, refined_labels, is_uniquely_localized
        self.observed_violation_scores, self.counterfactual_violation_counts = observed_violation_scores, counterfactual_violation_counts

    def to_dict(self) -> dict[str, object]:
        return {
            "applied": bool(self.applied), "is_consistent": bool(self.is_consistent), "class_index": int(self.class_index),
            "original_edge_indices": list(self.original_edge_indices), "feasible_edge_indices": list(self.feasible_edge_indices),
            "eliminated_edge_indices": list(self.eliminated_edge_indices), "refined_edge_indices": list(self.refined_edge_indices),
            "refined_labels": list(self.refined_labels), "is_uniquely_localized": bool(self.is_uniquely_localized),
            "observed_violation_scores": {str(int(k)): float(v) for k, v in self.observed_violation_scores.items()},
            "counterfactual_violation_counts": {str(int(k)): int(v) for k, v in self.counterfactual_violation_counts.items()},
        }


# ---------------------------------------------------------------------------
# Fail-Closed Validators & Edge Unpacker
# ---------------------------------------------------------------------------


def _is_bool(val: object) -> bool:
    return isinstance(val, bool) or (type(val).__module__ == "numpy" and type(val).__name__ in ("bool", "bool_"))


def _val_finite(val: object, name: str) -> float:
    if _is_bool(val):
        raise ValueError(f"{name} cannot be bool, got {val!r}.")
    if isinstance(val, (str, bytes, bytearray, list, tuple, dict, set)) or hasattr(val, "__len__"):
        raise ValueError(f"{name} must be a 1D scalar float (high-d containers forbidden), got {type(val).__name__}.")
    try:
        fv = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite 1D float64 scalar, got {val!r}.") from exc
    if not _ISFINITE(fv):
        raise ValueError(f"{name} must be finite (no NaN or Inf), got {val!r}.")
    return fv


def _val_nonneg(val: object, name: str) -> float:
    fv = _val_finite(val, name)
    if fv < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {val!r}.")
    return fv


def _val_pos(val: object, name: str) -> float:
    fv = _val_finite(val, name)
    if fv <= 0.0:
        raise ValueError(f"{name} must be strictly > 0.0, got {val!r}.")
    return fv


def _val_nonneg_int(val: object, name: str) -> int:
    if type(val) is int and val >= 0:
        return val
    if _is_bool(val) or not isinstance(val, int) or int(val) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}.")
    return int(val)


def _val_vertex(node: object, name: str) -> object:
    t = type(node)
    if t is int or t is str:
        return node
    if node is None:
        raise ValueError(f"{name} vertex cannot be None.")
    if t is float:
        if node != node:
            raise ValueError(f"{name} vertex cannot be NaN.")
        return node
    if not _is_bool(node):
        try:
            fv = float(node)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if math.isnan(fv):
                raise ValueError(f"{name} vertex cannot be NaN.")
    try:
        hash(node)
    except TypeError as exc:
        raise ValueError(f"{name} vertex must be hashable, got {t.__name__}.") from exc
    return node


def _val_bounds(lo_r: object, hi_r: object, name: str) -> tuple[float | None, float | None]:
    lo = None if lo_r is None else _val_finite(lo_r, f"{name}.min_value")
    hi = None if hi_r is None else _val_finite(hi_r, f"{name}.max_value")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"{name} min_value ({lo}) > max_value ({hi}).")
    return lo, hi


def _parse_edges(edges: object, mode: str, dt: float, tol_mode: str) -> tuple[list[object], list[object], list[float], list[float], list[str | None] | None]:
    if isinstance(edges, (str, bytes, bytearray)):
        raise ValueError(f"edges must be a sequence, got {type(edges).__name__}.")
    raw = edges if type(edges) is list else list(edges)  # type: ignore[arg-type]
    m = len(raw)
    if m == 0:
        return [], [], [], [], None

    if set(map(type, raw)) == {tuple}:
        lens = set(map(len, raw))
        if len(lens) == 1:
            n_el = next(iter(lens))
            if n_el in (3, 4, 5):
                rw = list(map(_IG2, raw))
                rw_t = set(map(type, rw))
                if rw_t <= _NUM_TYPES:
                    if rw_t == {float}:
                        wf: list[float] | None = rw  # type: ignore[assignment]
                    else:
                        try:
                            wf = list(map(float, rw))
                        except OverflowError:
                            wf = None
                    if wf is not None and _ISFINITE(sum(wf)) and (mode == "additive" or min(wf) > 0.0):
                        us, vs = list(map(_IG0, raw)), list(map(_IG1, raw))
                        if set(map(type, us)) <= _NODE_FAST and set(map(type, vs)) <= _NODE_FAST:
                            tols: list[float] | None = None
                            if n_el == 3:
                                if mode == "additive" or tol_mode == "log":
                                    tols = [dt] * m
                                elif tol_mode == "relative":
                                    tols = [-_LOG1P(-dt) if dt > 0.0 else 0.0] * m
                                elif dt < min(wf):
                                    tols = [(-_LOG1P(-dt / r) if dt > 0.0 else 0.0) for r in wf]
                            else:
                                rt_raw = list(map(_IG3, raw))
                                rt_t = set(map(type, rt_raw))
                                if rt_t <= _NUM_TYPES:
                                    if rt_t == {float}:
                                        tf_l: list[float] | None = rt_raw  # type: ignore[assignment]
                                    else:
                                        try:
                                            tf_l = list(map(float, rt_raw))
                                        except OverflowError:
                                            tf_l = None
                                    if tf_l is not None and _ISFINITE(sum(tf_l)):
                                        tmin, tmax = min(tf_l), max(tf_l)
                                        if tmin >= 0.0:
                                            if mode == "additive" or tol_mode == "log":
                                                tols = tf_l
                                            elif tol_mode == "relative" and tmax < 1.0:
                                                tols = ([-_LOG1P(-tmin) if tmin > 0.0 else 0.0] * m) if tmin == tmax else [(-_LOG1P(-t) if t > 0.0 else 0.0) for t in tf_l]
                                            elif tol_mode == "absolute" and all(t < r for t, r in zip(tf_l, wf)):
                                                tols = [(-_LOG1P(-t / r) if t > 0.0 else 0.0) for t, r in zip(tf_l, wf)]
                            if tols is not None:
                                ys = wf if mode == "additive" else list(map(_LOG, wf))
                                lbls = [None if x is None else str(x) for x in map(_IG4, raw)] if n_el == 5 else None
                                return us, vs, ys, tols, lbls

    return _get_detail().parse_edges_slow(raw, mode, dt, tol_mode)  # type: ignore[attr-defined]


def _fast_clean_pass(us: list[object], vs: list[object], ys: list[float], tols: list[float], mode: str, rtol: float, dt: float, tol_mode: str) -> CycleVerificationResult | None:
    """Single-pass certified-clean detector with strict IEEE-754 scalar prefix error bound."""
    pot: dict[object, float] = {}
    p_get = pot.get
    self_nodes: list[object] = []
    m = len(ys)
    max_c, max_m, err_k = 0.0, 0.0, (2 * m + 4) * _U
    for u, v, y, tol in zip(us, vs, ys, tols):
        ay = y if y >= 0.0 else -y
        if u == v:
            self_nodes.append(u)
            if ay > max_c:
                max_c = ay
            if not (ay <= tol + rtol * ay):
                return None
            continue
        pu = p_get(u)
        if pu is not None:
            pv = p_get(v)
            if pv is not None:
                c = (pu - pv) + y
                ac = c if c >= 0.0 else -c
                er = err_k * (max_m + ay)
                if (ac + er) * 0.0 != 0.0 or not (ac + er <= tol + rtol * ay):
                    return None
                if ac > max_c:
                    max_c = ac
            else:
                pv_n = pu + y
                pot[v] = pv_n
                ap = pv_n if pv_n >= 0.0 else -pv_n
                if ap > max_m:
                    max_m = ap
                if ay > max_m:
                    max_m = ay
        else:
            pv = p_get(v)
            if pv is not None:
                pu_n = pv - y
                pot[u] = pu_n
                ap = pu_n if pu_n >= 0.0 else -pu_n
                if ap > max_m:
                    max_m = ap
                if ay > max_m:
                    max_m = ay
            elif not pot:
                pot[u], pot[v] = 0.0, y
                max_m = ay
            else:
                return None
    nc = 1 if pot else 0
    for nd in self_nodes:
        if p_get(nd) is None:
            pot[nd] = 0.0
            nc += 1
    nn = len(pot)
    return CycleVerificationResult(True, mode, nn, m, nc, m - nn + nc, 0, max_c, 0.0, (), (), (), False, dt, tol_mode)


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def verify_additive_cycle_consistency(edges: object, *, default_tol: float | None = None, rtol: float | None = None, abs_tol: float | None = None, rel_tol: float | None = None, max_suspects: int = 5) -> CycleVerificationResult:
    """Verify 1D additive cycle consistency (`x_v - x_u = y_e`) in O(|V|+|E|) pure stdlib.

    `abs_tol` aliases `default_tol` (default `0.0`); `rel_tol` aliases `rtol` (default `1e-12`).
    """
    if default_tol is not None and abs_tol is not None:
        raise ValueError("Specify either default_tol or abs_tol, not both.")
    dt_r: object = abs_tol if abs_tol is not None else (0.0 if default_tol is None else default_tol)
    dt = float(dt_r) if (type(dt_r) is float and dt_r >= 0.0 and _ISFINITE(dt_r)) else _val_nonneg(dt_r, "default_tol")
    if rtol is not None and rel_tol is not None:
        raise ValueError("Specify either rtol or rel_tol, not both.")
    rt_r: object = rel_tol if rel_tol is not None else (1e-12 if rtol is None else rtol)
    rt = float(rt_r) if (type(rt_r) is float and rt_r >= 0.0 and _ISFINITE(rt_r)) else _val_nonneg(rt_r, "rtol")
    ms = _val_nonneg_int(max_suspects, "max_suspects")
    us, vs, ys, tols, lbls = _parse_edges(edges, "additive", dt, "additive")
    if not ys:
        return CycleVerificationResult(True, "additive", 0, 0, 0, 0, 0, 0.0, 0.0, (), (), (), False, dt, "additive")
    fast = _fast_clean_pass(us, vs, ys, tols, "additive", rt, dt, "additive")
    if fast is not None:
        return fast
    return _get_detail().tarjan_verify_and_localize(us, vs, ys, tols, lbls if lbls is not None else [None] * len(ys), "additive", rt, ms, dt, "additive")  # type: ignore[attr-defined]


def verify_log_ratio_cycle_consistency(edges: object, *, default_tol: float | None = None, tol_mode: str | None = None, rtol: float = 1e-12, abs_tol: float | None = None, rel_tol: float | None = None, max_suspects: int = 5) -> CycleVerificationResult:
    """Verify 1D multiplicative log-ratio cycle consistency (`x_v / x_u = r_e > 0`) in O(|V|+|E|).

    `rel_tol` sets `tol_mode="relative"` (`|r_obs/r_true - 1| <= rel_tol < 1`);
    `abs_tol` sets `tol_mode="absolute"` (`|r_obs - r_true| <= abs_tol < r_obs`);
    `rtol` is the log-domain IEEE-754 relative scale tolerance multiplier.
    """
    if (default_tol is not None) + (abs_tol is not None) + (rel_tol is not None) > 1:
        raise ValueError("Specify at most one of default_tol, abs_tol, or rel_tol.")
    if abs_tol is not None:
        if tol_mode is not None and tol_mode != "absolute":
            raise ValueError(f"abs_tol conflicts with tol_mode={tol_mode!r}.")
        eff, dt_r = "absolute", abs_tol
    elif rel_tol is not None:
        if tol_mode is not None and tol_mode != "relative":
            raise ValueError(f"rel_tol conflicts with tol_mode={tol_mode!r}.")
        eff, dt_r = "relative", rel_tol
    else:
        eff, dt_r = ("relative" if tol_mode is None else tol_mode), (0.0 if default_tol is None else default_tol)
    if eff not in ("relative", "log", "absolute"):
        raise ValueError(f"Unsupported tol_mode={eff!r}.")
    dt = _val_nonneg(dt_r, "default_tol")
    if eff == "relative" and dt >= 1.0:
        raise ValueError(f"default_tol must be < 1.0 in relative mode, got {dt_r!r}.")
    rt = float(rtol) if (type(rtol) is float and rtol >= 0.0 and _ISFINITE(rtol)) else _val_nonneg(rtol, "rtol")
    ms = _val_nonneg_int(max_suspects, "max_suspects")
    us, vs, ys, tols, lbls = _parse_edges(edges, "log_ratio", dt, eff)
    if not ys:
        return CycleVerificationResult(True, "log_ratio", 0, 0, 0, 0, 0, 0.0, 0.0, (), (), (), False, dt, eff)
    fast = _fast_clean_pass(us, vs, ys, tols, "log_ratio", rt, dt, eff)
    if fast is not None:
        return fast
    return _get_detail().tarjan_verify_and_localize(us, vs, ys, tols, lbls if lbls is not None else [None] * len(ys), "log_ratio", rt, ms, dt, eff)  # type: ignore[attr-defined]


def refine_suspects_with_inequalities(result: CycleVerificationResult, edges: object, *, edge_bounds: object = None, default_bounds: tuple[float | None, float | None] | None = None, inequalities: object = None, node_inequalities: object = None, class_index: int = 0, tol: float | None = None, rtol: float = 1e-12, prefer_direct_violators: bool = True, include_tied_top_classes: bool = True) -> InequalityRefinementResult:
    """Cycle-gated 1D domain inequality tie-breaker (strictly no-op when `result.is_consistent`)."""
    if not isinstance(result, CycleVerificationResult):
        raise ValueError(f"result must be CycleVerificationResult, got {type(result).__name__}.")
    ci = _val_nonneg_int(class_index, "class_index")
    if not isinstance(prefer_direct_violators, bool) or not isinstance(include_tied_top_classes, bool):
        raise ValueError("Boolean flag expected for prefer_direct_violators/include_tied_top_classes.")
    rt = _val_nonneg(rtol, "rtol")
    tov = None if tol is None else _val_nonneg(tol, "tol")
    dlo = dhi = None
    if default_bounds is not None:
        if not isinstance(default_bounds, (tuple, list)) or len(default_bounds) != 2:
            raise ValueError("default_bounds must be (min_value, max_value) or None.")
        dlo, dhi = _val_bounds(default_bounds[0], default_bounds[1], "default_bounds")
    if result.is_consistent:
        return InequalityRefinementResult(False, True, ci, (), (), (), (), (), False, {}, {})
    return _get_detail().refine_inconsistent(  # type: ignore[attr-defined]
        result, edges, edge_bounds, dlo, dhi, inequalities, node_inequalities,
        ci, tov, rt, prefer_direct_violators, include_tied_top_classes,
    )


__all__ = [
    "AmbiguityClass", "CycleEdge", "CycleVerificationResult", "EdgeBound",
    "EdgeInequality", "InequalityRefinementResult", "NodeInequality", "SuspectEdge",
    "ViolatedCycle", "refine_suspects_with_inequalities",
    "verify_additive_cycle_consistency", "verify_log_ratio_cycle_consistency",
]
