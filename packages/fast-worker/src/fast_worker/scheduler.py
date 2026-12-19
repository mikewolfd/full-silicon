"""BoPF + non-clamping hyperbolic Aged-SJF + DRFH/Thermal + PhaseGate scheduler.

Pure Python 3.12+ standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
import time
from typing import Any, Protocol, runtime_checkable

from .models import (
    ANE_WORKLOAD_CLASSES,
    CPU_WORKLOAD_CLASSES,
    GPU_WORKLOAD_CLASSES,
    MEM_WORKLOAD_CLASSES,
    BurdenState,
    JobRecord,
    JobState,
    NodeConfig,
    NodeRecord,
    OwnerConfig,
    QueueConfig,
    QuiesceMode,
    WorkloadClass,
)

_THERMAL_ORDER: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}

_THERMAL_PENALTY: dict[str, float] = {
    "nominal": 0.0,
    "fair": -20.0,
    "serious": -60.0,
    "critical": -120.0,
}

ANE_LIGHT_COEXEC_MAX_MEM_GB = 1.0
STRICT_MAX_AGX_UTIL_PCT = 5.0


def _parse_nonneg_finite_wait(value: Any) -> float | None:
    """Return a validated finite float >= 0.0, or None if invalid/missing."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def resolve_headroom_agx_wait_sec(
    job: JobRecord,
    cfg: NodeConfig,
) -> float | None:
    """Resolve bounded compositor-AGX fallback wait (seconds) for HEADROOM/PAIRED jobs.

    Precedence:
    1. Explicit per-job ``job.max_strict_wait_sec`` (always honored if finite and >= 0;
       invalid values such as negative, NaN, inf, or bool fail closed as ``None``).
    2. Node-level ``cfg.max_headroom_agx_wait_sec`` (default ``900.0``s) and
       ``cfg.max_strict_wait_sec``: among valid finite ``>= 0`` candidates, return the
       tighter (smaller) bound; if none are valid, return ``None`` (fail-closed).
    """
    if job.max_strict_wait_sec is not None:
        return _parse_nonneg_finite_wait(job.max_strict_wait_sec)
    node_candidates: list[float] = []
    for raw in (cfg.max_headroom_agx_wait_sec, cfg.max_strict_wait_sec):
        val = _parse_nonneg_finite_wait(raw)
        if val is not None:
            node_candidates.append(val)
    if not node_candidates:
        return None
    return min(node_candidates)

_CAPACITY_BLOCK_PREFIXES: tuple[str, ...] = (
    "cpu_cores_exhausted(",
    "uma_budget_exceeded(",
    "free_uma_below_floor(",
    "sme2_units_exhausted(",
    "cpu_headroom(",
    "cpu_external_load_throttle(",
    "phasegate_gpu_during_headroom_bench",
    "headroom_active_cpu",
    "headroom_active_mem_heavy",
)


def _thermal_rank(state: str | None) -> int:
    if state is None:
        return 0
    return _THERMAL_ORDER.get(str(state).lower(), 0)


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        res = float(value)
    except (TypeError, ValueError):
        return None
    return res if math.isfinite(res) else None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _match_str_or_list(actual: str, expected: Any, *, case_insensitive: bool = True) -> bool:
    act = actual.lower() if case_insensitive else actual
    if isinstance(expected, str):
        exp = expected.lower() if case_insensitive else expected
        return act == exp
    if isinstance(expected, (list, tuple, set, frozenset)):
        exps = {str(x).lower() if case_insensitive else str(x) for x in expected}
        return act in exps
    return False


def _to_str_set(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(x) for x in value}
    return set()


def _normalize_chip_token(value: str) -> str:
    """Normalize chip strings so 'M4 Pro', 'm4_pro', and 'm4-pro' compare equal."""
    cleaned = value.strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(cleaned.split())


def _match_chip_or_list(actual: str, expected: Any) -> bool:
    norm_actual = _normalize_chip_token(actual)
    if isinstance(expected, (list, tuple, set)):
        return any(_normalize_chip_token(str(v)) == norm_actual for v in expected)
    return _normalize_chip_token(str(expected)) == norm_actual


def _is_paused_gpu_job(job: JobRecord) -> bool:
    """Return True iff ``job`` is a cooperatively paused ``gpu_pausable`` GPU job."""
    return bool(
        job.workload_class in GPU_WORKLOAD_CLASSES
        and job.gpu_pausable
        and job.paused
    )


def _is_paused_cpu_job(job: JobRecord) -> bool:
    """Return True iff ``job`` is a cooperatively paused ``pausable`` CPU job."""
    return bool(
        job.workload_class in CPU_WORKLOAD_CLASSES
        and job.pausable
        and job.paused
    )


def _is_paused_mem_job(job: JobRecord) -> bool:
    """Return True iff ``job`` is a cooperatively paused ``pausable`` MEM_HEAVY job."""
    return bool(
        job.workload_class in MEM_WORKLOAD_CLASSES
        and job.pausable
        and job.paused
    )


def _is_paused_cpu_or_mem_job(job: JobRecord) -> bool:
    """Return True iff a CPU or MEM_HEAVY job is paused or user-pause-requested (non-drainable)."""
    return bool(
        (
            job.workload_class in CPU_WORKLOAD_CLASSES
            or job.workload_class in MEM_WORKLOAD_CLASSES
        )
        and (
            _is_paused_cpu_job(job)
            or _is_paused_mem_job(job)
            or bool(job.paused)
            or bool(job.pause_requested)
        )
    )


def _is_headroom_gpu_job(job: JobRecord) -> bool:
    """Return True iff ``job`` is a timed HEADROOM GPU decode/train benchmark."""
    return bool(
        job.quiesce == QuiesceMode.HEADROOM
        and job.workload_class in (WorkloadClass.GPU_DECODE, WorkloadClass.GPU_TRAIN)
    )


def _paused_gpu_residual_gb(job: JobRecord) -> float:
    """Return conservative residual UMA (GiB) retained by a paused ``gpu_pausable`` job (FW-10).

    Uses the pause hook's measured ``paused_gpu_uma_mib`` when positive; otherwise
    falls back conservatively to ``job.mem_gb`` because a paused MLX/GPU process still
    retains its weights/footprint in UMA when residual telemetry is absent or zero
    (including prior to cooperative pause on tight 8/16/24 GiB hosts).
    """
    raw_mib = _safe_float(getattr(job, "paused_gpu_uma_mib", None))
    if raw_mib is not None and raw_mib > 0.0:
        return raw_mib / 1024.0
    return max(0.0, float(_safe_float(getattr(job, "mem_gb", None)) or 0.0))


@dataclass(frozen=True)
class AdmissionDecision:
    """Outcome of checking whether a specific node can admit a job right now."""

    admitted: bool
    reason: str
    needs_strict_drain: bool = False


@dataclass(frozen=True)
class JobScore:
    """Computed BoPF + non-clamping hyperbolic Aged-SJF score for a queued job."""

    job_id: str
    priority: int
    est_sec: float
    waited_sec: float
    aged_est_sec: float
    jumps_suffered: int
    effective_max_jumps: int
    max_wait_sec: float
    starvation_promoted: bool
    promotion_reason: str | None
    sort_key: tuple[int, int, float, float, str]
    effective_priority: int = 0
    owner: str = ""
    owner_priority_offset: int = 0
    owner_weight: float = 1.0
    fair_share_factor: float = 1.0


@dataclass(frozen=True)
class NodeScore:
    """DRFH + thermal/CLTM coolness + Astraea locality placement score."""

    node_id: str
    score: float
    breakdown: dict[str, float] = field(default_factory=dict)


@dataclass
class SelectionResult:
    """Result of selecting the next job to claim for a pulling node."""

    selected_job: JobRecord | None = None
    score: JobScore | None = None
    jumped_job_ids: list[str] = field(default_factory=list)
    needs_strict_drain: bool = False
    reserved_job: JobRecord | None = None
    yielded_strict_job_id: str | None = None
    settling_strict_job_id: str | None = None
    reason: str = ""


@runtime_checkable
class SchedulingPolicy(Protocol):
    """Pluggable scheduling policy protocol for StateStore and coordinator."""

    def matches_capabilities(
        self,
        node: NodeRecord,
        job: JobRecord,
    ) -> tuple[bool, str]:
        ...

    def can_node_admit(
        self,
        node: NodeRecord,
        queue: QueueConfig,
        job: JobRecord,
        active_jobs: Sequence[JobRecord],
        *,
        queue_active_count: int | None = None,
        now: float | None = None,
    ) -> AdmissionDecision:
        ...

    def score_job(
        self,
        job: JobRecord,
        queue: QueueConfig,
        now: float,
    ) -> JobScore:
        ...

    def score_node_for_job(
        self,
        node: NodeRecord,
        job: JobRecord,
        active_jobs: Sequence[JobRecord] = (),
    ) -> NodeScore:
        ...

    def select_next_job(
        self,
        node: NodeRecord,
        queues: Mapping[str, QueueConfig],
        queued_jobs: Sequence[JobRecord],
        active_jobs_on_node: Sequence[JobRecord],
        all_active_jobs: Sequence[JobRecord],
        now: float,
    ) -> SelectionResult:
        ...

    def explain_ranking(
        self,
        jobs: Sequence[JobRecord],
        queues: Mapping[str, QueueConfig],
        nodes: Sequence[NodeRecord],
        active_jobs: Sequence[JobRecord],
        now: float,
    ) -> list[dict[str, Any]]:
        ...


class BoPFAgedSJFPolicy:
    """Default scheduler: BoPF + Hyperbolic Aged-SJF + PhaseGate + DRFH/Thermal."""

    def matches_capabilities(
        self,
        node: NodeRecord,
        job: JobRecord,
    ) -> tuple[bool, str]:
        caps = node.caps
        req = job.require

        # Implicit hardware accelerator requirements by workload class.
        if job.workload_class in GPU_WORKLOAD_CLASSES and caps.gpu_cores <= 0:
            return False, "node_has_no_gpu"
        if job.workload_class in ANE_WORKLOAD_CLASSES and caps.ane_cores <= 0:
            return False, "node_has_no_ane"

        # Static UMA ceiling: if job alone exceeds node's max UMA budget, it can never fit here.
        max_uma_gb = caps.mem_gb * node.config.max_uma_fraction
        if job.mem_gb > max_uma_gb + 1e-9:
            return False, f"mem_gb({job.mem_gb:.1f})>node_uma_cap({max_uma_gb:.1f})"

        if job.pin_cores and caps.cpu_cores > 0 and max(job.pin_cores) >= caps.cpu_cores:
            return False, f"pin_cores_out_of_range(max={max(job.pin_cores)},cores={caps.cpu_cores})"

        # Explicit require selectors.
        if "node" in req and req["node"] is not None:
            if not _match_str_or_list(node.node_id, req["node"], case_insensitive=False):
                return False, f"require_node({req['node']!r})"
        if "node_id" in req and req["node_id"] is not None:
            if not _match_str_or_list(node.node_id, req["node_id"], case_insensitive=False):
                return False, f"require_node_id({req['node_id']!r})"
        if "hostname" in req and req["hostname"] is not None:
            actual_host = str(getattr(caps, "hostname", "") or node.node_id)
            if not _match_str_or_list(actual_host, req["hostname"]):
                return False, f"require_hostname({req['hostname']!r})"
        if "os" in req and req["os"] is not None:
            if not _match_str_or_list(caps.os, req["os"]):
                return False, f"require_os({req['os']!r})"
        if "arch" in req and req["arch"] is not None:
            if not _match_str_or_list(caps.arch, req["arch"]):
                return False, f"require_arch({req['arch']!r})"
        if "chip_family" in req and req["chip_family"] is not None:
            if not _match_chip_or_list(caps.chip_family, req["chip_family"]):
                return False, f"require_chip_family({req['chip_family']!r})"
        if "chip" in req and req["chip"] is not None:
            if not _match_chip_or_list(caps.chip_family, req["chip"]):
                return False, f"require_chip({req['chip']!r})"
        if "gpu_family" in req and req["gpu_family"] is not None:
            if not _match_str_or_list(caps.gpu_family, req["gpu_family"]):
                return False, f"require_gpu_family({req['gpu_family']!r})"
        if "hw_model" in req and req["hw_model"] is not None:
            if not _match_str_or_list(caps.hw_model, req["hw_model"]):
                return False, f"require_hw_model({req['hw_model']!r})"
        if "has_nax" in req and req["has_nax"] is not None:
            if bool(caps.has_nax) != bool(req["has_nax"]):
                return False, f"require_has_nax({req['has_nax']!r})"
        if "min_mem_gb" in req and req["min_mem_gb"] is not None:
            min_mem = _safe_float(req["min_mem_gb"])
            if min_mem is None:
                return False, f"invalid_require_min_mem_gb({req['min_mem_gb']!r})"
            if caps.mem_gb + 1e-9 < min_mem:
                return False, f"require_min_mem_gb({req['min_mem_gb']})"
        if "min_p_cores" in req and req["min_p_cores"] is not None:
            need = _safe_int(req["min_p_cores"])
            if need is None:
                return False, f"invalid_require_min_p_cores({req['min_p_cores']!r})"
            if caps.perf_cores < need:
                return False, f"require_min_p_cores({req['min_p_cores']})"
        if "min_perf_cores" in req and req["min_perf_cores"] is not None:
            need = _safe_int(req["min_perf_cores"])
            if need is None:
                return False, f"invalid_require_min_perf_cores({req['min_perf_cores']!r})"
            if caps.perf_cores < need:
                return False, f"require_min_perf_cores({req['min_perf_cores']})"
        if "min_cpu_cores" in req and req["min_cpu_cores"] is not None:
            need = _safe_int(req["min_cpu_cores"])
            if need is None:
                return False, f"invalid_require_min_cpu_cores({req['min_cpu_cores']!r})"
            if caps.cpu_cores < need:
                return False, f"require_min_cpu_cores({req['min_cpu_cores']})"
        if "min_gpu_cores" in req and req["min_gpu_cores"] is not None:
            need = _safe_int(req["min_gpu_cores"])
            if need is None:
                return False, f"invalid_require_min_gpu_cores({req['min_gpu_cores']!r})"
            if caps.gpu_cores < need:
                return False, f"require_min_gpu_cores({req['min_gpu_cores']})"
        if "min_ane_cores" in req and req["min_ane_cores"] is not None:
            need = _safe_int(req["min_ane_cores"])
            if need is None:
                return False, f"invalid_require_min_ane_cores({req['min_ane_cores']!r})"
            if caps.ane_cores < need:
                return False, f"require_min_ane_cores({req['min_ane_cores']})"
        if "has_eff_cores" in req and req["has_eff_cores"] is not None:
            if bool(caps.has_eff_cores) != bool(req["has_eff_cores"]):
                return False, f"require_has_eff_cores({req['has_eff_cores']!r})"
        if "dual_ane" in req and req["dual_ane"] is not None:
            node_dual_ane = bool(getattr(caps, "dual_ane", False) or caps.ane_cores >= 32)
            if node_dual_ane != bool(req["dual_ane"]):
                return False, f"require_dual_ane({req['dual_ane']!r})"
        if req.get("uses_sme2") and caps.sme2_units <= 0:
            return False, "node_has_no_sme2"
        if "tags" in req and req["tags"] is not None:
            needed_tags = _to_str_set(req["tags"])
            missing_tags = needed_tags - node.all_tags
            if missing_tags:
                return False, f"missing_tags({sorted(missing_tags)})"
        if "has_weights" in req and req["has_weights"] is not None:
            needed_weights = _to_str_set(req["has_weights"])
            missing_weights = needed_weights - set(caps.has_weights)
            if missing_weights:
                return False, f"missing_weights({sorted(missing_weights)})"

        return True, "ok"

    @staticmethod
    def _swap_pressure_reason(node: NodeRecord) -> str | None:
        """Return ``low_free_swap(...)`` or ``swap_delta(...)`` if active, else None."""
        tel = node.telemetry
        cfg = node.config
        swap_disabled = tel.swap_total_mib is not None and float(tel.swap_total_mib) <= 0.0
        if (
            not swap_disabled
            and tel.swap_free_mib is not None
            and cfg.min_free_swap_mb > 0.0
            and float(tel.swap_free_mib) + 1e-9 < float(cfg.min_free_swap_mb)
        ):
            return (
                f"low_free_swap({float(tel.swap_free_mib):.1f}<{float(cfg.min_free_swap_mb):.1f})"
            )
        swap_delta = (
            float(tel.swap_delta_10s_mib) if tel.swap_delta_10s_mib is not None else 0.0
        )
        if swap_delta > cfg.swap_delta_halt_mib:
            return f"swap_delta({swap_delta:.1f}>{cfg.swap_delta_halt_mib:.1f})"
        return None

    @classmethod
    def _non_uma_pressure_reason(cls, node: NodeRecord) -> str | None:
        """Return the first active non-UMA pressure reason on ``node``, or None.

        Checks every pressure signal except ``uma_over_cap`` and bare
        ``burden_pressured``: critical/warn VM pressure, critical/backpressure
        thermal state, GPU CLTM clamping, low free swap, and swap delta halt.
        """
        tel = node.telemetry
        cfg = node.config
        vm_pressure = (
            str(tel.vm_pressure).strip().lower()
            if tel.vm_pressure is not None
            else "unknown"
        )
        thermal_state = (
            str(tel.thermal_state).strip().lower()
            if tel.thermal_state is not None
            else "unknown"
        )
        gpu_cltm = float(tel.gpu_cltm_frac) if tel.gpu_cltm_frac is not None else 0.0

        if vm_pressure == "critical":
            return "vm_pressure_critical"
        if _thermal_rank(thermal_state) >= _THERMAL_ORDER["critical"]:
            return "thermal_critical"
        if vm_pressure not in ("normal", "unknown", ""):
            return (
                "vm_pressure_warn"
                if vm_pressure in ("warn", "warning")
                else f"vm_pressure_{vm_pressure}"
            )
        if _thermal_rank(thermal_state) >= _thermal_rank(cfg.thermal_backpressure_level):
            return f"thermal_backpressure({thermal_state})"
        if gpu_cltm > cfg.cltm_clamp_threshold:
            return f"cltm_clamped({gpu_cltm:.2f}>{cfg.cltm_clamp_threshold:.2f})"
        return cls._swap_pressure_reason(node)

    @classmethod
    def _projected_burden_after_managed_release(
        cls,
        node: NodeRecord,
        *,
        released_mem_gb: float,
        projected_free_uma_gb: float | None,
        has_remaining_unpaused: bool,
        projected_active_gpu_slots: int = 0,
        projected_agx_util_pct: float | None = None,
    ) -> BurdenState:
        """Compute projected ``BurdenState`` after releasing active managed memory.

        Promotes ``BUSY_MANAGED`` / ``RESERVING_STRICT`` (after clearing strict
        reservation) to ``CONTENDED_EXTERNAL`` when external contenders,
        external flock, or unattributed external AGX utilization
        ``>= STRICT_MAX_AGX_UTIL_PCT`` with zero projected active GPU slots are
        present, otherwise ``BUSY_MANAGED`` when unpaused jobs remain or
        ``IDLE`` when none remain. Promotes ``PRESSURED`` under the same
        post-release states iff active managed drain releases positive UMA,
        ``external_flock_held`` is False, no non-UMA pressure signal is active,
        ``uma_over_cap`` held pre-drain, and projected post-drain UMA clears
        ``max_uma_fraction`` (fs-3myy, fs-exf9).
        """
        tel = node.telemetry
        cfg = node.config
        ext_contenders = (
            int(tel.external_contenders) if tel.external_contenders is not None else 0
        )
        has_external_agx = (
            int(projected_active_gpu_slots) == 0
            and projected_agx_util_pct is not None
            and not isinstance(projected_agx_util_pct, bool)
            and math.isfinite(float(projected_agx_util_pct))
            and float(projected_agx_util_pct) >= STRICT_MAX_AGX_UTIL_PCT
        )
        has_external_contention = (
            ext_contenders > 0 or has_external_agx or bool(tel.external_flock_held)
        )
        if tel.burden_state in (BurdenState.BUSY_MANAGED, BurdenState.RESERVING_STRICT):
            if has_external_contention:
                return BurdenState.CONTENDED_EXTERNAL
            return BurdenState.BUSY_MANAGED if has_remaining_unpaused else BurdenState.IDLE
        if tel.burden_state != BurdenState.PRESSURED:
            return tel.burden_state

        if (
            not math.isfinite(float(released_mem_gb))
            or float(released_mem_gb) <= 0.0
            or bool(tel.external_flock_held)
            or tel.free_uma_gb is None
            or projected_free_uma_gb is None
            or not math.isfinite(float(tel.free_uma_gb))
            or not math.isfinite(float(projected_free_uma_gb))
            or not math.isfinite(float(node.caps.mem_gb))
            or float(node.caps.mem_gb) <= 0.0
        ):
            return tel.burden_state

        total_mem_gb = float(node.caps.mem_gb)
        pre_used_frac = (total_mem_gb - float(tel.free_uma_gb)) / total_mem_gb
        if pre_used_frac <= float(cfg.max_uma_fraction):
            # Bare synthetic burden_pressured: uma_over_cap did NOT hold pre-drain.
            return tel.burden_state

        if cls._non_uma_pressure_reason(node) is not None:
            return tel.burden_state

        proj_used_frac = (total_mem_gb - float(projected_free_uma_gb)) / total_mem_gb
        if proj_used_frac > float(cfg.max_uma_fraction) + 1e-9:
            return tel.burden_state

        if has_external_contention:
            return BurdenState.CONTENDED_EXTERNAL
        return BurdenState.BUSY_MANAGED if has_remaining_unpaused else BurdenState.IDLE

    def _is_node_pressured(self, node: NodeRecord) -> tuple[bool, bool, str]:
        """Return (is_pressured, is_critical, reason).

        Non-swap pressure signals (VM pressure, thermal, CLTM, non-swap burden)
        take precedence over ``swap_delta`` so ``can_node_admit`` can decouple pure
        swap-delta spikes for normal non-strict GPU jobs while still blocking on any
        genuine VM/thermal/CLTM/UMA pressure.
        """
        tel = node.telemetry
        cfg = node.config
        vm_pressure = str(tel.vm_pressure).lower() if tel.vm_pressure is not None else "unknown"
        thermal_state = str(tel.thermal_state) if tel.thermal_state is not None else "unknown"
        gpu_cltm = float(tel.gpu_cltm_frac) if tel.gpu_cltm_frac is not None else 0.0

        if vm_pressure == "critical":
            return True, True, "vm_pressure_critical"
        if _thermal_rank(thermal_state) >= _THERMAL_ORDER["critical"]:
            return True, True, "thermal_critical"
        if vm_pressure in ("warn", "warning"):
            return True, False, "vm_pressure_warn"
        if _thermal_rank(thermal_state) >= _thermal_rank(cfg.thermal_backpressure_level):
            return True, False, f"thermal_backpressure({thermal_state})"
        if gpu_cltm > cfg.cltm_clamp_threshold:
            return (
                True,
                False,
                f"cltm_clamped({gpu_cltm:.2f}>{cfg.cltm_clamp_threshold:.2f})",
            )
        uma_used_frac: float | None = None
        if tel.free_uma_gb is not None and node.caps.mem_gb > 0.0:
            uma_used_frac = (float(node.caps.mem_gb) - float(tel.free_uma_gb)) / float(
                node.caps.mem_gb
            )
        uma_over_cap = uma_used_frac is not None and uma_used_frac > cfg.max_uma_fraction
        if uma_over_cap and tel.burden_state == BurdenState.PRESSURED:
            assert uma_used_frac is not None
            return (
                True,
                False,
                f"uma_over_cap({uma_used_frac:.2f}>{cfg.max_uma_fraction:.2f})",
            )
        swap_reason = self._swap_pressure_reason(node)
        if swap_reason is not None:
            return True, False, swap_reason
        if tel.burden_state == BurdenState.PRESSURED:
            return True, False, "burden_pressured"
        return False, False, ""

    def _has_non_cltm_pressure(
        self,
        node: NodeRecord,
        *,
        has_active_managed: bool = False,
    ) -> tuple[bool, str]:
        """Check whether non-CLTM pressure conditions also hold alongside `cltm_clamped`.

        Called only after `_is_node_pressured` already ruled out critical/warn VM pressure
        and thermal_backpressure (>= thermal_backpressure_level), checking the remaining
        pressure checks ordered after `gpu_cltm` (`uma_over_cap`, `low_free_swap`, `swap_delta`).
        """
        tel = node.telemetry
        cfg = node.config
        uma_used_frac: float | None = None
        if tel.free_uma_gb is not None and node.caps.mem_gb > 0.0:
            uma_used_frac = (float(node.caps.mem_gb) - float(tel.free_uma_gb)) / float(
                node.caps.mem_gb
            )
        uma_over_cap = (
            uma_used_frac is not None and uma_used_frac > cfg.max_uma_fraction
        )
        if uma_over_cap and not has_active_managed and tel.burden_state == BurdenState.PRESSURED:
            assert uma_used_frac is not None
            return True, f"uma_over_cap({uma_used_frac:.2f}>{cfg.max_uma_fraction:.2f})"
        swap_reason = self._swap_pressure_reason(node)
        if swap_reason is not None:
            return True, swap_reason
        return False, ""

    def can_node_admit(
        self,
        node: NodeRecord,
        queue: QueueConfig,
        job: JobRecord,
        active_jobs: Sequence[JobRecord],
        *,
        queue_active_count: int | None = None,
        now: float | None = None,
    ) -> AdmissionDecision:
        tel = node.telemetry
        cfg = node.config
        is_strict = (
            job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
            or job.quiesce == QuiesceMode.STRICT
        )

        # 1. Node availability / drain / strict reservation.
        if node.status != "online":
            return AdmissionDecision(False, f"node_{node.status}")
        if cfg.drain or tel.burden_state == BurdenState.DRAINING:
            return AdmissionDecision(False, "node_draining")
        if (
            node.reserved_strict_job_id is not None
            and node.reserved_strict_job_id != job.job_id
        ):
            return AdmissionDecision(False, "node_reserved_strict")
        if (
            tel.burden_state == BurdenState.RESERVING_STRICT
            and node.reserved_strict_job_id != job.job_id
            and not is_strict
        ):
            return AdmissionDecision(False, "node_reserving_strict")

        # 2. Queue pause state.
        if queue.paused:
            return AdmissionDecision(False, "queue_paused")

        # 3. Static capability matching.
        cap_ok, cap_reason = self.matches_capabilities(node, job)
        if not cap_ok:
            return AdmissionDecision(False, cap_reason)

        # 4. Per-node queue concurrency cap.
        # For strict jobs, do not let an active managed job ON THIS NODE short-circuit
        # before strict-drain evaluation (prevents gpu_decode/ane_light livelock).
        # Cooperatively paused gpu_pausable jobs release their GPU concurrency slot.
        node_q_paused_gpu = sum(
            1 for j in active_jobs if j.queue == queue.name and _is_paused_gpu_job(j)
        )
        node_q_active = sum(
            1 for j in active_jobs if j.queue == queue.name and not _is_paused_gpu_job(j)
        )
        q_active = (
            max(0, queue_active_count - node_q_paused_gpu)
            if queue_active_count is not None
            else node_q_active
        )
        other_q_active = max(0, q_active - node_q_active)
        if not is_strict:
            if q_active >= queue.max_concurrent:
                return AdmissionDecision(
                    False, f"queue_max_concurrent({q_active}/{queue.max_concurrent})"
                )
        elif other_q_active >= queue.max_concurrent:
            return AdmissionDecision(
                False, f"queue_max_concurrent({q_active}/{queue.max_concurrent})"
            )

        # Pre-classify active jobs on this node once so Step 5/6 UMA checks and
        # Step 8 PhaseGate/strict-drain share the exact same drainable job set.
        # Strict jobs never co-execute with unpaused GPU/ANE/MEM or unpaused CPU
        # jobs (they drain them to completion before running), whereas paused GPU
        # residual UMA (FW-10) and already-SIGSTOP'd paused_cpu_only jobs stay
        # resident in UMA alongside the strict job.
        active_bench = [
            j
            for j in active_jobs
            if j.workload_class == WorkloadClass.EXCLUSIVE_BENCH
            or j.quiesce == QuiesceMode.STRICT
        ]
        active_paired = [
            j
            for j in active_jobs
            if j.quiesce == QuiesceMode.PAIRED and not _is_paused_gpu_job(j)
        ]
        active_gpu = [
            j
            for j in active_jobs
            if j.workload_class in GPU_WORKLOAD_CLASSES and not _is_paused_gpu_job(j)
        ]
        active_ane = [j for j in active_jobs if j.workload_class in ANE_WORKLOAD_CLASSES]
        active_cpu = [j for j in active_jobs if j.workload_class in CPU_WORKLOAD_CLASSES]
        active_mem = [j for j in active_jobs if j.workload_class in MEM_WORKLOAD_CLASSES]
        paused_cpu_only = (
            is_strict
            and bool(active_cpu)
            and not active_bench
            and not active_paired
            and not active_gpu
            and not active_ane
            and not active_mem
            and node.reserved_strict_job_id == job.job_id
            and tel.burden_state == BurdenState.RESERVING_STRICT
            and tel.active_jobs == 0
            and all(
                j.pausable and j.workload_class in CPU_WORKLOAD_CLASSES
                for j in active_cpu
            )
        )
        paused_cpu_mem_jobs = [
            j for j in active_jobs if _is_paused_cpu_or_mem_job(j)
        ]
        # Only unpaused, non-pause-requested active jobs can be drained by strict
        # reservation to release RAM. Paused GPU jobs (FW-10) and paused/user-paused
        # CPU/MEM jobs remain resident in UMA and are never credited as drainable_mem_gb.
        strict_drainable_jobs = (
            [
                j
                for j in active_jobs
                if not _is_paused_gpu_job(j)
                and not _is_paused_cpu_or_mem_job(j)
            ]
            if (
                is_strict
                and not active_bench
                and not active_paired
                and not paused_cpu_only
            )
            else []
        )
        strict_will_drain_managed = bool(strict_drainable_jobs)
        drainable_mem_gb = sum(float(j.mem_gb) for j in strict_drainable_jobs)

        # 5. Soft thermal / CLTM / swap / VM pressure backpressure.
        is_gpu = job.workload_class in GPU_WORKLOAD_CLASSES
        is_gpu_or_strict = is_gpu or is_strict
        evict_mem_gb = max(0.0, float(getattr(tel, "evictable_server_mem_gb", 0.0) or 0.0))
        has_evict_servers = bool(getattr(tel, "has_evictable_servers", False))
        reclaimable_res_gb = 0.0
        if is_gpu_or_strict and tel.resident_mem_gb and tel.resident_mem_gb > 0.0:
            reclaimable_res_gb = float(tel.resident_mem_gb)
            res_fp = getattr(tel, "resident_footprint_gb", None)
            if res_fp is not None and float(res_fp) >= 0.0:
                reclaimable_res_gb = min(reclaimable_res_gb, float(res_fp))
        total_reclaim_gb = reclaimable_res_gb + evict_mem_gb + drainable_mem_gb
        pressured, critical, pressure_reason = self._is_node_pressured(node)
        if critical:
            return AdmissionDecision(False, f"critical_pressure:{pressure_reason}")
        if (
            pressured
            and is_gpu_or_strict
            and pressure_reason.startswith("uma_over_cap(")
            and (total_reclaim_gb > 0.0 or has_evict_servers)
            and tel.free_uma_gb is not None
            and node.caps.mem_gb > 0.0
        ):
            evict_relieves_uma = True
            if not (has_evict_servers and evict_mem_gb <= 0.0):
                proj_free = min(float(node.caps.mem_gb), float(tel.free_uma_gb) + total_reclaim_gb)
                proj_used_frac = (float(node.caps.mem_gb) - proj_free) / float(node.caps.mem_gb)
                evict_relieves_uma = proj_used_frac <= float(cfg.max_uma_fraction) + 1e-9
            if evict_relieves_uma:
                # Re-check only the non-UMA pressure signals ordered after uma_over_cap.
                swap_reason = self._swap_pressure_reason(node)
                if swap_reason is not None:
                    pressure_reason = swap_reason
                else:
                    pressured = False
                    pressure_reason = ""
        cltm_cooldown_reason: str | None = None
        if pressured and job.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED):
            return AdmissionDecision(False, f"pressured_backpressure:{pressure_reason}")
        if pressured:
            is_swap_delta_only = pressure_reason.startswith("swap_delta(")
            is_cltm_only = pressure_reason.startswith("cltm_clamped(")
            is_non_strict_accel = (
                job.workload_class in GPU_WORKLOAD_CLASSES
                or job.workload_class in ANE_WORKLOAD_CLASSES
            ) and not is_strict
            is_untimed = (
                job.quiesce in (QuiesceMode.NONE, QuiesceMode.SOFT)
                and not is_strict
            )
            if is_swap_delta_only and is_non_strict_accel:
                # Normal non-strict GPU/ANE workloads are decoupled from transient 10s
                # swap-delta spikes as long as VM pressure, thermal/CLTM, UMA
                # headroom, and the free-swap floor remain healthy.
                pass
            elif is_cltm_only and is_untimed:
                # GPU CLTM (Closed-Loop Thermal Management) tracks mild GPU clock
                # trimming at nominal/fair thermals. Decouple untimed (none/soft)
                # workloads from GPU-only CLTM clamping as long as overall thermal_state
                # (< backpressure level), VM pressure, UMA headroom, free swap, and
                # (for CPU/mem_heavy) swap_delta remain healthy. Timed (headroom/paired/
                # strict) workloads remain gated on CLTM, and score_node_for_job still
                # steers untimed jobs to cooler Macs first.
                has_other_p, other_p_reason = self._has_non_cltm_pressure(
                    node, has_active_managed=False
                )
                if has_other_p and not (
                    is_non_strict_accel and other_p_reason.startswith("swap_delta(")
                ):
                    if job.workload_class in GPU_WORKLOAD_CLASSES and bool(
                        tel.external_flock_held
                    ):
                        return AdmissionDecision(
                            False,
                            f"external_flock_held+pressured_backpressure:{other_p_reason}",
                        )
                    return AdmissionDecision(
                        False, f"pressured_backpressure:{other_p_reason}"
                    )
            elif (
                is_strict
                and is_cltm_only
                and not bool(tel.external_flock_held)
                and (
                    strict_will_drain_managed
                    or node.reserved_strict_job_id == job.job_id
                )
            ):
                # fs-zk8k: Do not let non-critical GPU CLTM clamping caused by an active
                # managed job (or decaying right after drain while reserved) short-circuit
                # strict-drain reservation; otherwise new gpu_decode jobs continuously cut
                # ahead and re-heat the GPU indefinitely.
                has_other_p, other_p_reason = self._has_non_cltm_pressure(
                    node,
                    has_active_managed=strict_will_drain_managed,
                )
                if has_other_p:
                    return AdmissionDecision(
                        False, f"pressured_backpressure:{other_p_reason}"
                    )
                cltm_cooldown_reason = pressure_reason
            elif (
                job.priority >= 0
                or job.workload_class in CPU_WORKLOAD_CLASSES
                or job.workload_class in MEM_WORKLOAD_CLASSES
                or is_strict
            ):
                if job.workload_class in GPU_WORKLOAD_CLASSES and bool(
                    tel.external_flock_held
                ):
                    return AdmissionDecision(
                        False,
                        f"external_flock_held+pressured_backpressure:{pressure_reason}",
                    )
                return AdmissionDecision(False, f"pressured_backpressure:{pressure_reason}")

        # 6. External legacy flock check for GPU / bench workloads.
        if job.workload_class in GPU_WORKLOAD_CLASSES and bool(tel.external_flock_held):
            return AdmissionDecision(False, "external_flock_held")

        # The agent synchronously retires or reuses its one idle process
        # before any new GPU job. CPU/ANE jobs may overlap it.
        paused_gpu_uma_gb = sum(
            _paused_gpu_residual_gb(j)
            for j in active_jobs
            if _is_paused_gpu_job(j)
        )
        active_mem_gb = sum(
            _paused_gpu_residual_gb(j)
            if _is_paused_gpu_job(j)
            else j.mem_gb
            for j in active_jobs
        )
        # A claim snapshot can precede the GPU job's completion by a few
        # milliseconds. Its process can still be resident after the store
        # removes the job from active_jobs.
        if tel.active_gpu_slots and job.workload_class not in GPU_WORKLOAD_CLASSES:
            active_mem_gb = max(active_mem_gb, tel.active_mem_gb)
        if tel.resident_mem_gb:
            if tel.free_uma_gb is None or tel.resident_mem_gb < 0:
                return AdmissionDecision(False, "resident_memory_unknown")
            if not is_gpu_or_strict:
                active_mem_gb += tel.resident_mem_gb
        max_uma_gb = node.caps.mem_gb * cfg.max_uma_fraction
        # FW-10: Reject/defer admission when paused GPU residual UMA plus incoming job
        # alone exceeds the node UMA cap (protecting tight 8/16/24 GiB hosts without
        # triggering fruitless capacity-drain of unrelated unpaused jobs).
        if paused_gpu_uma_gb > 0.0 and paused_gpu_uma_gb + float(job.mem_gb) > max_uma_gb + 1e-9:
            return AdmissionDecision(
                False,
                (
                    f"paused_gpu_uma_risk(paused={paused_gpu_uma_gb:.1f}"
                    f"+incoming={float(job.mem_gb):.1f}>{max_uma_gb:.1f})"
                ),
            )
        # Paused/user-paused CPU/MEM jobs retain their RAM across strict drain; enforce
        # retained paused UMA + incoming job <= max_uma_gb even when unpaused jobs are
        # also present so strict reservation never triggers fruitless drain.
        paused_retained_mem_gb = paused_gpu_uma_gb + sum(
            float(j.mem_gb) for j in paused_cpu_mem_jobs
        )
        if strict_will_drain_managed:
            if (
                paused_retained_mem_gb > 0.0
                and paused_retained_mem_gb + float(job.mem_gb) > max_uma_gb + 1e-9
            ):
                return AdmissionDecision(
                    False,
                    f"uma_budget_exceeded({paused_retained_mem_gb + float(job.mem_gb):.1f}>{max_uma_gb:.1f})",
                )
        elif active_mem_gb + job.mem_gb > max_uma_gb + 1e-9:
            return AdmissionDecision(
                False,
                f"uma_budget_exceeded({active_mem_gb + job.mem_gb:.1f}>{max_uma_gb:.1f})",
            )

        # Strict and paired zero-swap Row-61 benchmarks must reserve headroom for paused GPU
        # jobs' residual UMA (which may sit in Inactive/reclaimable pages after madvise) so
        # allocating benchmark tensors never swaps a paused GPU job.
        if (is_strict or job.quiesce == QuiesceMode.PAIRED) and paused_gpu_uma_gb > 0.0:
            required_min_free_gb = max(float(job.min_free_mem_gb), float(job.mem_gb))
            if tel.free_uma_gb is None:
                return AdmissionDecision(
                    False,
                    f"paused_gpu_uma_risk(free_uma_unknown,paused={paused_gpu_uma_gb:.1f})",
                )
            base_free_uma = float(tel.free_uma_gb)
            projected_base_free = base_free_uma
            if strict_will_drain_managed and drainable_mem_gb > 0.0:
                projected_base_free = (
                    min(float(node.caps.mem_gb), base_free_uma + drainable_mem_gb)
                    if node.caps.mem_gb > 0.0
                    else base_free_uma + drainable_mem_gb
                )
            if (projected_base_free - paused_gpu_uma_gb) + 1e-9 < required_min_free_gb:
                return AdmissionDecision(
                    False,
                    f"paused_gpu_uma_risk({projected_base_free:.1f}-{paused_gpu_uma_gb:.1f}<{required_min_free_gb:.1f})",
                )

        effective_free_uma = (
            tel.free_uma_gb
            if tel.free_uma_gb is not None
            else max(0.0, node.caps.mem_gb - active_mem_gb)
        )
        if tel.free_uma_gb is not None and reclaimable_res_gb > 0.0:
            # Agent synchronously retires or reuses its idle resident GPU worker before launch.
            # Credit is already capped by measured footprint when available to avoid over-crediting.
            effective_free_uma = (
                min(float(node.caps.mem_gb), effective_free_uma + reclaimable_res_gb)
                if node.caps.mem_gb > 0.0
                else effective_free_uma + reclaimable_res_gb
            )
        required_free_uma_gb = max(float(job.min_free_mem_gb), float(job.mem_gb))
        if effective_free_uma + 1e-9 < required_free_uma_gb:
            can_reclaim_to_fit = False
            reclaim_credit_gb = drainable_mem_gb if strict_will_drain_managed else 0.0
            if tel.free_uma_gb is not None and is_gpu_or_strict:
                if evict_mem_gb > 0.0:
                    reclaim_credit_gb += evict_mem_gb
                elif has_evict_servers:
                    can_reclaim_to_fit = True
            if not can_reclaim_to_fit and reclaim_credit_gb > 0.0:
                projected_free = (
                    min(float(node.caps.mem_gb), effective_free_uma + reclaim_credit_gb)
                    if node.caps.mem_gb > 0.0
                    else effective_free_uma + reclaim_credit_gb
                )
                can_reclaim_to_fit = projected_free + 1e-9 >= required_free_uma_gb
            if not can_reclaim_to_fit:
                return AdmissionDecision(
                    False,
                    f"free_uma_below_floor({effective_free_uma:.1f}<{required_free_uma_gb:.1f})",
                )

        swap_disabled = tel.swap_total_mib is not None and float(tel.swap_total_mib) <= 0.0
        swap_floor_mib = max(float(cfg.min_free_swap_mb), float(job.min_free_swap_mb))
        if (
            not swap_disabled
            and tel.swap_free_mib is not None
            and swap_floor_mib > 0.0
            and float(tel.swap_free_mib) + 1e-9 < swap_floor_mib
        ):
            return AdmissionDecision(
                False,
                f"low_free_swap({float(tel.swap_free_mib):.1f}<{swap_floor_mib:.1f})",
            )

        # 8. PhaseGate co-execution matrix & strict quiescence gate.
        if active_bench:
            return AdmissionDecision(False, "active_exclusive_bench")
        if active_paired:
            return AdmissionDecision(False, "active_paired_bench")

        active_gpu_decode_or_train = [
            j
            for j in active_gpu
            if j.workload_class in (WorkloadClass.GPU_DECODE, WorkloadClass.GPU_TRAIN)
        ]
        active_headroom_gpu = [
            j for j in active_gpu_decode_or_train if j.quiesce == QuiesceMode.HEADROOM
        ]
        active_headroom_non_gpu = [
            j
            for j in active_jobs
            if j.workload_class not in GPU_WORKLOAD_CLASSES
            and j.quiesce == QuiesceMode.HEADROOM
        ]
        active_gpu_prefill = [
            j for j in active_gpu if j.workload_class == WorkloadClass.GPU_PREFILL
        ]
        active_ane_heavy = [
            j for j in active_jobs if j.workload_class == WorkloadClass.ANE_HEAVY
        ]
        is_headroom_gpu = _is_headroom_gpu_job(job)
        active_cpu_unpaused = [j for j in active_cpu if not _is_paused_cpu_job(j)]
        active_mem_unpaused = [j for j in active_mem if not _is_paused_mem_job(j)]
        active_cpu_cores = sum(
            j.cpu_cores for j in active_jobs if not _is_paused_gpu_job(j)
        )
        unpaused_active_cpu_cores = sum(
            j.cpu_cores
            for j in active_jobs
            if not _is_paused_gpu_job(j)
            and not _is_paused_cpu_job(j)
            and not _is_paused_mem_job(j)
        )

        ext_contenders = int(tel.external_contenders) if tel.external_contenders is not None else 0
        agx_util = float(tel.agx_util_pct) if tel.agx_util_pct is not None else 0.0
        swap_delta = float(tel.swap_delta_10s_mib) if tel.swap_delta_10s_mib is not None else 0.0

        degraded_headroom_agx = False
        degraded_headroom_agx_waited = 0.0
        degraded_headroom_agx_limit: float | None = None
        if job.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED) and not is_strict:
            if tel.idle_cpu_cores is None:
                return AdmissionDecision(False, "cpu_headroom_unknown")
            if not active_gpu and agx_util >= STRICT_MAX_AGX_UTIL_PCT:
                eff_agx_wait = resolve_headroom_agx_wait_sec(job, cfg)
                waited_agx = (
                    max(0.0, float(now) - float(job.enqueued_at))
                    if now is not None
                    else 0.0
                )
                can_degrade_compositor_agx = (
                    eff_agx_wait is not None
                    and now is not None
                    and (float(eff_agx_wait) <= 0.0 or float(job.enqueued_at) > 0.0)
                    and waited_agx >= float(eff_agx_wait)
                    and ext_contenders == 0
                    and not bool(tel.external_flock_held)
                )
                if can_degrade_compositor_agx:
                    degraded_headroom_agx = True
                    degraded_headroom_agx_waited = waited_agx
                    degraded_headroom_agx_limit = float(eff_agx_wait)
                else:
                    if ext_contenders > 0:
                        summary = getattr(tel, "external_contender_summary", None)
                        if isinstance(summary, str) and summary.strip():
                            return AdmissionDecision(
                                False,
                                f"external_agx_busy({agx_util:.1f}%>={STRICT_MAX_AGX_UTIL_PCT:.1f}%,{summary.strip()})",
                            )
                    return AdmissionDecision(
                        False,
                        f"external_agx_busy({agx_util:.1f}%>={STRICT_MAX_AGX_UTIL_PCT:.1f}%)",
                    )
            if is_headroom_gpu and not active_gpu and not active_headroom_non_gpu:
                if active_mem_unpaused:
                    return AdmissionDecision(False, "headroom_active_mem_heavy")
                if active_cpu_unpaused:
                    return AdmissionDecision(False, "headroom_active_cpu")
            headroom_active_cpu_cores = (
                unpaused_active_cpu_cores if is_headroom_gpu else active_cpu_cores
            )
            # A claim made since the sample may consume cores that still appear idle.
            # Exclude cooperatively paused CPU/MEM jobs (they consume 0 CPU and are
            # excluded from tel.active_cpu_cores by _snapshot_managed_state).
            new_claim_cores = sum(
                j.cpu_cores
                for j in active_jobs
                if not _is_paused_gpu_job(j)
                and not _is_paused_cpu_job(j)
                and not _is_paused_mem_job(j)
                and (j.started_at is None or j.started_at >= tel.sampled_at)
            )
            # Node and coordinator clocks may differ. Also cover unsampled reservations
            # using the agent's own count from the same heartbeat.
            new_claim_cores = max(new_claim_cores, unpaused_active_cpu_cores - tel.active_cpu_cores)
            available = min(
                node.caps.cpu_cores - headroom_active_cpu_cores,
                tel.idle_cpu_cores - new_claim_cores,
            )
            if available < job.cpu_cores:
                return AdmissionDecision(False, f"cpu_headroom({max(0.0, available):.2f}<{job.cpu_cores})")
            if job.quiesce == QuiesceMode.PAIRED:
                if swap_delta > 0.0:
                    return AdmissionDecision(
                        False, f"paired_swap_delta({swap_delta:.1f}MiB)"
                    )
                if any(not _is_paused_gpu_job(j) for j in active_jobs):
                    return AdmissionDecision(False, "paired_active_managed_jobs")

        if is_strict:
            eff_max_strict_wait = (
                job.max_strict_wait_sec
                if job.max_strict_wait_sec is not None
                else cfg.max_strict_wait_sec
            )
            waited_strict = (
                max(0.0, float(now) - float(job.enqueued_at))
                if now is not None
                else 0.0
            )
            allow_strict_degraded = (
                eff_max_strict_wait is not None
                and now is not None
                and waited_strict >= float(eff_max_strict_wait)
            )
            degraded_strict_triggered = False

            if ext_contenders > 0:
                if allow_strict_degraded:
                    degraded_strict_triggered = True
                else:
                    summary = getattr(tel, "external_contender_summary", None)
                    if isinstance(summary, str) and summary.strip():
                        return AdmissionDecision(
                            False, f"strict_external_contenders({summary.strip()})"
                        )
                    return AdmissionDecision(False, "strict_external_contenders")
            if tel.burden_state == BurdenState.CONTENDED_EXTERNAL:
                if allow_strict_degraded:
                    degraded_strict_triggered = True
                else:
                    summary = getattr(tel, "external_contender_summary", None)
                    if isinstance(summary, str) and summary.strip():
                        return AdmissionDecision(
                            False, f"strict_external_contenders({summary.strip()})"
                        )
                    if not active_gpu and agx_util >= STRICT_MAX_AGX_UTIL_PCT:
                        return AdmissionDecision(
                            False, f"strict_external_agx_busy({agx_util:.1f}%)"
                        )
                    return AdmissionDecision(False, "strict_external_contenders")
            if swap_delta > 0.0:
                if allow_strict_degraded and swap_delta <= float(cfg.swap_delta_halt_mib):
                    degraded_strict_triggered = True
                else:
                    return AdmissionDecision(
                        False, f"strict_swap_delta({swap_delta:.1f}MiB)"
                    )
            if not active_gpu and agx_util >= STRICT_MAX_AGX_UTIL_PCT:
                if allow_strict_degraded:
                    degraded_strict_triggered = True
                else:
                    return AdmissionDecision(
                        False, f"strict_agx_busy({agx_util:.1f}%)"
                    )
            if any(_is_paused_cpu_or_mem_job(j) for j in active_mem):
                return AdmissionDecision(False, "paused_mem_heavy_active")
            if active_gpu or active_ane or active_mem or (active_cpu and not paused_cpu_only):
                drain_reason = (
                    f"strict_needs_drain_cltm_cooldown:{cltm_cooldown_reason}"
                    if cltm_cooldown_reason is not None
                    else "strict_needs_drain"
                )
                return AdmissionDecision(
                    False,
                    drain_reason,
                    needs_strict_drain=True,
                )
            effective_q_active = other_q_active if paused_cpu_only else q_active
            if effective_q_active >= queue.max_concurrent:
                return AdmissionDecision(
                    False,
                    f"queue_max_concurrent({effective_q_active}/{queue.max_concurrent})",
                )
            if cltm_cooldown_reason is not None:
                return AdmissionDecision(
                    False,
                    f"strict_needs_drain_cltm_cooldown:{cltm_cooldown_reason}",
                    needs_strict_drain=True,
                )
            if degraded_strict_triggered and eff_max_strict_wait is not None:
                return AdmissionDecision(
                    True,
                    f"admitted_quiesce_degraded(waited={waited_strict:.0f}s>={float(eff_max_strict_wait):.0f}s)",
                )
            return AdmissionDecision(True, "admitted_strict")

        def _admit_reason(default_reason: str) -> str:
            if degraded_headroom_agx and degraded_headroom_agx_limit is not None:
                return (
                    f"admitted_quiesce_degraded("
                    f"external_agx={agx_util:.1f}%,"
                    f"waited={degraded_headroom_agx_waited:.0f}s>={degraded_headroom_agx_limit:.0f}s)"
                )
            return default_reason

        # Non-bench GPU workloads (gpu_decode / gpu_prefill / gpu_train).
        if job.workload_class in GPU_WORKLOAD_CLASSES:
            if active_gpu:
                return AdmissionDecision(False, "gpu_slot_busy")
            if active_headroom_non_gpu:
                return AdmissionDecision(False, "phasegate_gpu_during_headroom_bench")
            if active_ane_heavy:
                return AdmissionDecision(False, "active_ane_heavy")
            if any(j.mem_gb > ANE_LIGHT_COEXEC_MAX_MEM_GB for j in active_ane):
                return AdmissionDecision(False, "active_ane_exceeds_coexec_mem")
            return AdmissionDecision(True, _admit_reason("admitted_gpu"))

        # CPU workloads (cpu_compute / cpu_io).
        if job.workload_class in CPU_WORKLOAD_CLASSES:
            if active_headroom_gpu:
                return AdmissionDecision(
                    False,
                    "phasegate_cpu_during_headroom_bench",
                )
            if job.quiesce == QuiesceMode.HEADROOM and active_gpu:
                return AdmissionDecision(False, "phasegate_headroom_during_gpu")
            if active_gpu_decode_or_train:
                if len(active_cpu) >= queue.coexec_cpu_during_gpu_decode:
                    return AdmissionDecision(
                        False,
                        f"phasegate_cpu_during_gpu_decode({len(active_cpu)}/{queue.coexec_cpu_during_gpu_decode})",
                    )
            elif active_gpu_prefill:
                if len(active_cpu) >= queue.coexec_cpu_during_gpu_prefill:
                    return AdmissionDecision(
                        False,
                        f"phasegate_cpu_during_gpu_prefill({len(active_cpu)}/{queue.coexec_cpu_during_gpu_prefill})",
                    )

            total_cores = (
                node.caps.cpu_cores
                if node.caps.cpu_cores > 0
                else (node.caps.perf_cores + node.caps.eff_cores)
            )
            if total_cores > 0 and (active_cpu_cores + job.cpu_cores) > total_cores:
                return AdmissionDecision(
                    False,
                    f"cpu_cores_exhausted({active_cpu_cores + job.cpu_cores}/{total_cores})",
                )

            # Adaptive soft concurrency throttle under heavy external user/system CPU load:
            # always allow the 1st untimed CPU job (zero starvation; agent softly demotes it),
            # but avoid piling on additional CPU jobs when live idle cores cannot cover them.
            if (
                job.quiesce in (QuiesceMode.NONE, QuiesceMode.SOFT)
                and job.priority >= 0
                and len(active_cpu) >= 1
                and tel.idle_cpu_cores is not None
            ):
                new_claim_cores = sum(
                    j.cpu_cores
                    for j in active_jobs
                    if not _is_paused_gpu_job(j)
                    and not _is_paused_cpu_job(j)
                    and not _is_paused_mem_job(j)
                    and (j.started_at is None or j.started_at >= tel.sampled_at)
                )
                new_claim_cores = max(new_claim_cores, unpaused_active_cpu_cores - tel.active_cpu_cores)
                live_idle = max(0.0, float(tel.idle_cpu_cores) - new_claim_cores)
                if live_idle + 1e-6 < float(job.cpu_cores):
                    return AdmissionDecision(
                        False,
                        f"cpu_external_load_throttle(idle={live_idle:.1f}<{job.cpu_cores},active_cpu={len(active_cpu)})",
                    )

            if job.require.get("uses_sme2") or job.prefer.get("uses_sme2"):
                sme2_cap = node.caps.sme2_units if node.caps.sme2_units > 0 else 2
                active_sme2 = sum(
                    1
                    for j in active_jobs
                    if not _is_paused_gpu_job(j)
                    and (j.require.get("uses_sme2") or j.prefer.get("uses_sme2"))
                )
                if active_sme2 >= sme2_cap:
                    return AdmissionDecision(
                        False, f"sme2_units_exhausted({active_sme2}/{sme2_cap})"
                    )
            return AdmissionDecision(True, _admit_reason("admitted_cpu"))

        # ANE workloads (ane_light / ane_heavy).
        if job.workload_class in ANE_WORKLOAD_CLASSES:
            if active_gpu:
                if job.workload_class == WorkloadClass.ANE_HEAVY:
                    return AdmissionDecision(False, "phasegate_ane_heavy_during_gpu")
                if job.quiesce == QuiesceMode.HEADROOM:
                    return AdmissionDecision(False, "phasegate_headroom_during_gpu")
                if job.mem_gb > ANE_LIGHT_COEXEC_MAX_MEM_GB + 1e-9:
                    return AdmissionDecision(
                        False,
                        f"phasegate_ane_light_mem({job.mem_gb:.2f}>{ANE_LIGHT_COEXEC_MAX_MEM_GB:.1f})",
                    )
                if len(active_ane) >= queue.coexec_ane_light_during_gpu:
                    return AdmissionDecision(
                        False,
                        f"phasegate_ane_light_cap_during_gpu({len(active_ane)}/{queue.coexec_ane_light_during_gpu})",
                    )
            if active_ane_heavy:
                return AdmissionDecision(False, "active_ane_heavy")
            if job.workload_class == WorkloadClass.ANE_HEAVY and active_ane:
                return AdmissionDecision(False, "ane_slot_busy")
            return AdmissionDecision(True, _admit_reason("admitted_ane"))

        # Memory-heavy workloads (mem_heavy).
        if job.workload_class in MEM_WORKLOAD_CLASSES:
            if len(active_mem) >= queue.max_concurrent:
                return AdmissionDecision(
                    False,
                    f"mem_heavy_max_concurrent({len(active_mem)}/{queue.max_concurrent})",
                )
            if active_headroom_gpu:
                return AdmissionDecision(
                    False,
                    "phasegate_mem_heavy_during_headroom_bench",
                )
            if job.quiesce == QuiesceMode.HEADROOM and active_gpu:
                return AdmissionDecision(False, "phasegate_headroom_during_gpu")
            if (
                active_gpu_decode_or_train
                and len(active_mem) >= queue.coexec_cpu_during_gpu_decode
            ):
                return AdmissionDecision(
                    False,
                    f"phasegate_mem_heavy_during_gpu_decode({len(active_mem)}/{queue.coexec_cpu_during_gpu_decode})",
                )
            total_cores = (
                node.caps.cpu_cores
                if node.caps.cpu_cores > 0
                else (node.caps.perf_cores + node.caps.eff_cores)
            )
            if total_cores > 0 and (active_cpu_cores + job.cpu_cores) > total_cores:
                return AdmissionDecision(
                    False,
                    f"cpu_cores_exhausted({active_cpu_cores + job.cpu_cores}/{total_cores})",
                )

            # Adaptive soft concurrency throttle under heavy external user/system CPU load:
            # always allow the 1st untimed CPU job (zero starvation; agent softly demotes it),
            # but avoid piling on additional CPU jobs when live idle cores cannot cover them.
            if (
                job.quiesce in (QuiesceMode.NONE, QuiesceMode.SOFT)
                and job.priority >= 0
                and len(active_cpu) >= 1
                and tel.idle_cpu_cores is not None
            ):
                new_claim_cores = sum(
                    j.cpu_cores
                    for j in active_jobs
                    if not _is_paused_gpu_job(j)
                    and not _is_paused_cpu_job(j)
                    and not _is_paused_mem_job(j)
                    and (j.started_at is None or j.started_at >= tel.sampled_at)
                )
                new_claim_cores = max(new_claim_cores, unpaused_active_cpu_cores - tel.active_cpu_cores)
                live_idle = max(0.0, float(tel.idle_cpu_cores) - new_claim_cores)
                if live_idle + 1e-6 < float(job.cpu_cores):
                    return AdmissionDecision(
                        False,
                        f"cpu_external_load_throttle(idle={live_idle:.1f}<{job.cpu_cores},active_cpu={len(active_cpu)})",
                    )
            return AdmissionDecision(True, _admit_reason("admitted_mem_heavy"))

        return AdmissionDecision(True, _admit_reason("admitted"))

    def score_job(
        self,
        job: JobRecord,
        queue: QueueConfig,
        now: float,
        *,
        owner_configs: Mapping[str, OwnerConfig] | None = None,
        owner_usage_sec: Mapping[str, float] | None = None,
    ) -> JobScore:
        waited = max(0.0, float(now) - float(job.enqueued_at))
        effective_max_jumps = min(int(job.max_jumps), int(queue.bopf_max_jumps))
        max_wait = float(job.max_wait_sec)
        half_life = max(1.0, float(queue.aging_half_life_sec))
        est_floor = max(1.0, float(job.est_sec))

        owner_name = str(job.owner or "")
        oc = owner_configs.get(owner_name) if (owner_name and owner_configs) else None
        owner_offset = int(oc.priority_offset) if oc is not None else 0
        owner_weight = float(oc.weight) if (oc is not None and float(oc.weight) > 0.0) else 1.0
        usage_sec = (
            max(0.0, float(owner_usage_sec.get(owner_name, 0.0)))
            if (owner_name and owner_usage_sec)
            else 0.0
        )
        fair_share_factor = 1.0 + (
            (usage_sec / max(1e-6, owner_weight)) / max(60.0, half_life)
        )

        # Non-clamping hyperbolic Aged-SJF scaled by weighted fair-share factor.
        aged_est = (est_floor * fair_share_factor) / (1.0 + waited / half_life)

        promotion_reason: str | None = None
        if effective_max_jumps > 0 and job.jumps_suffered >= effective_max_jumps:
            promotion_reason = "max_jumps"
        elif max_wait > 0.0 and waited >= max_wait:
            promotion_reason = "max_wait_sec"

        starvation_promoted = promotion_reason is not None
        raw_priority = int(job.priority)
        offset_priority = raw_priority + owner_offset
        effective_priority = 0 if (starvation_promoted and offset_priority >= 1) else offset_priority

        if starvation_promoted or int(queue.bopf_max_jumps) == 0:
            # Effective priority band FIRST (starved priority >= 1 promotes to 0 so it
            # beats newly arriving priority=0 jobs while still yielding to urgent priority < 0;
            # queue.bopf_max_jumps == 0 enforces queue-wide strict intra-band FIFO without
            # allowing a per-job max_jumps == 0 to bypass shorter same-priority jobs in
            # Aged-SJF queues), then FIFO by (enqueued_at, job_id).
            sort_key = (effective_priority, 0, float(job.enqueued_at), 0.0, job.job_id)
        else:
            # Priority band FIRST, then non-promoted hyperbolic aged_est, then FIFO tie-break.
            sort_key = (
                effective_priority,
                1,
                float(aged_est),
                float(job.enqueued_at),
                job.job_id,
            )

        return JobScore(
            job_id=job.job_id,
            priority=raw_priority,
            est_sec=float(job.est_sec),
            waited_sec=waited,
            aged_est_sec=aged_est,
            jumps_suffered=int(job.jumps_suffered),
            effective_max_jumps=effective_max_jumps,
            max_wait_sec=max_wait,
            starvation_promoted=starvation_promoted,
            promotion_reason=promotion_reason,
            sort_key=sort_key,
            effective_priority=effective_priority,
            owner=owner_name,
            owner_priority_offset=owner_offset,
            owner_weight=owner_weight,
            fair_share_factor=fair_share_factor,
        )

    def score_node_for_job(
        self,
        node: NodeRecord,
        job: JobRecord,
        active_jobs: Sequence[JobRecord] = (),
    ) -> NodeScore:
        """Compute DRFH + ETCInfer/TLB coolness + Astraea locality node preference.

        Higher score indicates a better target node for ``job``.
        """
        tel = node.telemetry
        caps = node.caps
        cfg = node.config
        breakdown: dict[str, float] = {}

        # 1. ETCInfer / TLB thermal + CLTM + swap coolness-first.
        thermal_key = str(tel.thermal_state).lower() if tel.thermal_state is not None else "unknown"
        gpu_cltm = float(tel.gpu_cltm_frac) if tel.gpu_cltm_frac is not None else 0.0
        swap_delta = float(tel.swap_delta_10s_mib) if tel.swap_delta_10s_mib is not None else 0.0
        ext_contenders = int(tel.external_contenders) if tel.external_contenders is not None else 0
        agx_util = float(tel.agx_util_pct) if tel.agx_util_pct is not None else 0.0

        thermal_score = _THERMAL_PENALTY.get(thermal_key, 0.0)
        cltm_score = -50.0 * max(0.0, gpu_cltm)
        swap_score = -min(30.0, max(0.0, swap_delta) * 0.5)
        contend_score = 0.0
        if tel.burden_state == BurdenState.CONTENDED_EXTERNAL or ext_contenders > 0:
            contend_score -= 15.0
        if agx_util >= STRICT_MAX_AGX_UTIL_PCT:
            contend_score -= 10.0
        coolness = thermal_score + cltm_score + swap_score + contend_score
        breakdown["coolness"] = round(coolness, 4)

        # 2. DRFH fractional UMA & CPU headroom after placing job.
        active_mem = sum(
            _paused_gpu_residual_gb(j)
            if _is_paused_gpu_job(j)
            else j.mem_gb
            for j in active_jobs
        )
        max_uma = max(1e-6, caps.mem_gb * cfg.max_uma_fraction)
        projected_uma_headroom = max(0.0, (max_uma - (active_mem + job.mem_gb)) / max_uma)
        if tel.free_uma_gb is not None and caps.mem_gb > 0:
            live_free_frac = max(0.0, (tel.free_uma_gb - job.mem_gb) / caps.mem_gb)
            uma_headroom_frac = min(projected_uma_headroom, live_free_frac)
        else:
            uma_headroom_frac = projected_uma_headroom

        active_cores = sum(
            j.cpu_cores for j in active_jobs if not _is_paused_gpu_job(j)
        )
        total_cores = max(1, caps.cpu_cores)
        cpu_headroom_frac = max(0.0, (total_cores - (active_cores + job.cpu_cores)) / total_cores)

        if job.workload_class in CPU_WORKLOAD_CLASSES:
            drfh_headroom = 10.0 * uma_headroom_frac + 10.0 * cpu_headroom_frac
        else:
            drfh_headroom = 20.0 * uma_headroom_frac + 5.0 * cpu_headroom_frac
            if tel.burden_state == BurdenState.IDLE and not any(
                not _is_paused_gpu_job(j) for j in active_jobs
            ):
                drfh_headroom += 5.0
        breakdown["drfh_headroom"] = round(drfh_headroom, 4)

        # 3. Astraea locality & soft prefer matches.
        locality = 0.0
        pref = job.prefer
        if "node" in pref and pref["node"] is not None:
            if _match_str_or_list(node.node_id, pref["node"], case_insensitive=False):
                locality += 30.0
        if "node_id" in pref and pref["node_id"] is not None:
            if _match_str_or_list(node.node_id, pref["node_id"], case_insensitive=False):
                locality += 30.0
        if "hostname" in pref and pref["hostname"] is not None:
            actual_host = str(getattr(caps, "hostname", "") or node.node_id)
            if _match_str_or_list(actual_host, pref["hostname"]):
                locality += 30.0
        if "has_weights" in pref and pref["has_weights"] is not None:
            wanted = _to_str_set(pref["has_weights"])
            if wanted:
                matched = len(wanted & set(caps.has_weights))
                locality += 25.0 * (matched / len(wanted))
        if "tags" in pref and pref["tags"] is not None:
            wanted_tags = _to_str_set(pref["tags"])
            if wanted_tags:
                matched_tags = len(wanted_tags & node.all_tags)
                locality += 15.0 * (matched_tags / len(wanted_tags))
        for key, actual in (
            ("os", caps.os),
            ("arch", caps.arch),
            ("gpu_family", caps.gpu_family),
            ("hw_model", caps.hw_model),
        ):
            if key in pref and pref[key] is not None and _match_str_or_list(actual, pref[key]):
                locality += 15.0
        for key in ("chip_family", "chip"):
            if key in pref and pref[key] is not None and _match_chip_or_list(caps.chip_family, pref[key]):
                locality += 15.0
        if "has_nax" in pref and pref["has_nax"] is not None:
            if bool(caps.has_nax) == bool(pref["has_nax"]):
                locality += 15.0
        if "has_eff_cores" in pref and pref["has_eff_cores"] is not None:
            if bool(caps.has_eff_cores) == bool(pref["has_eff_cores"]):
                locality += 10.0
        if "dual_ane" in pref and pref["dual_ane"] is not None:
            node_dual_ane = bool(getattr(caps, "dual_ane", False) or caps.ane_cores >= 32)
            if node_dual_ane == bool(pref["dual_ane"]):
                locality += 15.0
        if pref.get("uses_sme2") and caps.sme2_units > 0:
            locality += 10.0
        if "min_mem_gb" in pref and pref["min_mem_gb"] is not None:
            pref_mem = _safe_float(pref["min_mem_gb"])
            if pref_mem is not None and caps.mem_gb >= pref_mem:
                locality += 10.0
        breakdown["locality"] = round(locality, 4)

        # 4. Tighter fit for CPU / MEM_HEAVY jobs: avoid heating up a quiet GPU/UMA Mac
        # when a CPU-only (e.g. Linux) or smaller/already-active CPU node fits comfortably,
        # and steer non-demotable MEM_HEAVY jobs away from active GPU nodes.
        fit_bonus = 0.0
        if job.workload_class in CPU_WORKLOAD_CLASSES and job.quiesce != QuiesceMode.STRICT:
            if caps.gpu_cores == 0:
                fit_bonus += 15.0
            if uma_headroom_frac >= 0.25:
                fit_ratio = min(1.0, max(0.0, job.mem_gb / max(1.0, caps.mem_gb)))
                fit_bonus += 8.0 * fit_ratio
            if (
                any(not _is_paused_gpu_job(j) for j in active_jobs)
                and uma_headroom_frac >= 0.30
                and cpu_headroom_frac >= 0.25
            ):
                fit_bonus += 4.0
        elif job.workload_class in MEM_WORKLOAD_CLASSES and job.quiesce != QuiesceMode.STRICT:
            if caps.gpu_cores == 0 and uma_headroom_frac >= 0.25:
                fit_bonus += 10.0
            if any(
                j.workload_class in GPU_WORKLOAD_CLASSES and not _is_paused_gpu_job(j)
                for j in active_jobs
            ):
                fit_bonus -= 15.0
        breakdown["fit"] = round(fit_bonus, 4)

        total = coolness + drfh_headroom + locality + fit_bonus
        return NodeScore(node_id=node.node_id, score=round(total, 4), breakdown=breakdown)

    @classmethod
    def _make_idle_node_snapshot(
        cls,
        node: NodeRecord,
        active_jobs_on_node: Sequence[JobRecord],
    ) -> NodeRecord:
        tel = node.telemetry
        active_mem = sum(
            (max(0.0, float(j.paused_gpu_uma_mib)) / 1024.0)
            if _is_paused_gpu_job(j)
            else max(0.0, float(j.mem_gb))
            for j in active_jobs_on_node
        )
        unpaused_released_mem = sum(
            max(0.0, float(j.mem_gb))
            for j in active_jobs_on_node
            if not _is_paused_gpu_job(j) and not _is_paused_cpu_or_mem_job(j)
        )
        active_cores = sum(
            j.cpu_cores for j in active_jobs_on_node if not _is_paused_gpu_job(j)
        )
        idle_free_uma = (
            min(node.caps.mem_gb, tel.free_uma_gb + active_mem)
            if (tel.free_uma_gb is not None and active_mem > 0.0)
            else tel.free_uma_gb
        )
        relief_projected_free = (
            min(node.caps.mem_gb, tel.free_uma_gb + unpaused_released_mem)
            if (tel.free_uma_gb is not None and unpaused_released_mem > 0.0)
            else tel.free_uma_gb
        )
        # Sampled idle_cpu_cores already reflects tel.active_cpu_cores; newly claimed
        # jobs since sampled_at have not yet reduced tel.idle_cpu_cores.
        sampled_active_cores = min(active_cores, max(0, int(tel.active_cpu_cores)))
        total_caps_cores = node.caps.cpu_cores or (node.caps.perf_cores + node.caps.eff_cores)
        idle_cpu_cores = (
            min(float(total_caps_cores), tel.idle_cpu_cores + sampled_active_cores)
            if (
                tel.idle_cpu_cores is not None
                and sampled_active_cores > 0
                and total_caps_cores > 0
            )
            else tel.idle_cpu_cores
        )
        draining_gpu = any(
            j.workload_class in GPU_WORKLOAD_CLASSES and not _is_paused_gpu_job(j)
            for j in active_jobs_on_node
        )
        ext_contenders = (
            int(tel.external_contenders) if tel.external_contenders is not None else 0
        )
        idle_agx_util = (
            0.0
            if (
                draining_gpu
                and not tel.external_flock_held
                and tel.burden_state != BurdenState.CONTENDED_EXTERNAL
                and ext_contenders == 0
            )
            else tel.agx_util_pct
        )
        idle_burden = cls._projected_burden_after_managed_release(
            node,
            released_mem_gb=unpaused_released_mem,
            projected_free_uma_gb=relief_projected_free,
            has_remaining_unpaused=False,
            projected_active_gpu_slots=0,
            projected_agx_util_pct=idle_agx_util,
        )
        return replace(
            node,
            reserved_strict_job_id=None,
            telemetry=replace(
                tel,
                burden_state=idle_burden,
                free_uma_gb=idle_free_uma,
                idle_cpu_cores=idle_cpu_cores,
                agx_util_pct=idle_agx_util,
                active_jobs=0,
                active_mem_gb=0.0,
                active_cpu_cores=0,
                active_gpu_slots=0,
                active_ane_slots=0,
            ),
        )

    @classmethod
    def _make_drained_node_snapshot(
        cls,
        node: NodeRecord,
        active_jobs_on_node: Sequence[JobRecord],
    ) -> tuple[NodeRecord, list[JobRecord]]:
        """Snapshot ``node`` after unpaused active jobs finish, keeping paused jobs resident."""
        paused = [
            j
            for j in active_jobs_on_node
            if _is_paused_gpu_job(j) or _is_paused_cpu_or_mem_job(j)
        ]
        paused_ids = {id(j) for j in paused}
        unpaused = [j for j in active_jobs_on_node if id(j) not in paused_ids]
        drained = cls._make_idle_node_snapshot(node, unpaused)
        if paused:
            paused_mem = sum(
                _paused_gpu_residual_gb(j) if _is_paused_gpu_job(j) else float(j.mem_gb)
                for j in paused
            )
            drained = replace(
                drained,
                telemetry=replace(drained.telemetry, active_mem_gb=paused_mem),
            )
        return drained, paused

    def _cand_blocks_capacity_waiter(
        self,
        idle_node: NodeRecord,
        cap_job: JobRecord,
        cap_queue: QueueConfig,
        cap_reason: str,
        cand: JobRecord,
        now: float,
        *,
        extra_active: Sequence[JobRecord] = (),
    ) -> bool:
        """Return True iff admitting ``cand`` contends with ``cap_job``'s scarce resource drain."""
        if cap_reason.startswith(
            ("cpu_cores_exhausted(", "cpu_headroom(", "cpu_external_load_throttle(")
        ):
            if cand.cpu_cores > 0 and (
                cand.queue == cap_job.queue
                or cand.workload_class in CPU_WORKLOAD_CLASSES
                or cand.workload_class in MEM_WORKLOAD_CLASSES
            ):
                return True
        elif cap_reason.startswith(("uma_budget_exceeded(", "free_uma_below_floor(")):
            if cand.mem_gb > 0.0 and (
                cand.queue == cap_job.queue
                or cand.workload_class in MEM_WORKLOAD_CLASSES
                or cand.workload_class in CPU_WORKLOAD_CLASSES
                or cand.workload_class in GPU_WORKLOAD_CLASSES
            ):
                return True
        elif cap_reason.startswith("sme2_units_exhausted("):
            if bool(cand.require.get("uses_sme2") or cand.prefer.get("uses_sme2")):
                return True

        # Cross-queue co-existence guard: even on a different queue, reject backfill if
        # running ``cand`` alone on the drained node would still prevent ``cap_job`` from admitting.
        idle_tel = idle_node.telemetry
        cand_free_uma = (
            max(0.0, idle_tel.free_uma_gb - cand.mem_gb)
            if idle_tel.free_uma_gb is not None
            else None
        )
        cand_idle_cores = (
            max(0.0, idle_tel.idle_cpu_cores - cand.cpu_cores)
            if idle_tel.idle_cpu_cores is not None
            else None
        )
        node_with_cand = replace(
            idle_node,
            telemetry=replace(
                idle_tel,
                free_uma_gb=cand_free_uma,
                idle_cpu_cores=cand_idle_cores,
                active_jobs=1,
                active_mem_gb=idle_tel.active_mem_gb + cand.mem_gb,
                active_cpu_cores=cand.cpu_cores,
                active_gpu_slots=1 if cand.workload_class in GPU_WORKLOAD_CLASSES else 0,
                active_ane_slots=1 if cand.workload_class in ANE_WORKLOAD_CLASSES else 0,
            ),
        )
        # Mark sim_cand as already reflected in idle_tel.idle_cpu_cores/active_cpu_cores
        # so can_node_admit does not double-subtract cand.cpu_cores via new_claim_cores.
        sim_cand = replace(cand, started_at=float(idle_tel.sampled_at) - 1.0)
        sim_active = (*extra_active, sim_cand) if extra_active else [sim_cand]
        return not self.can_node_admit(node_with_cand, cap_queue, cap_job, sim_active, now=now).admitted

    def _has_strictly_higher_priority_waiter(
        self,
        node: NodeRecord,
        queues: Mapping[str, QueueConfig],
        queued_jobs: Sequence[JobRecord],
        active_jobs_on_node: Sequence[JobRecord],
        now: float,
        *,
        strict_job_id: str,
        strict_effective_priority: int,
        owner_configs: Mapping[str, OwnerConfig] | None = None,
        owner_usage_sec: Mapping[str, float] | None = None,
    ) -> bool:
        """True if a strictly higher-urgency non-strict job can run on ``node`` once active jobs finish."""
        idle_node, paused_active = self._make_drained_node_snapshot(node, active_jobs_on_node)
        for job in queued_jobs:
            if job.job_id == strict_job_id or job.state != JobState.QUEUED:
                continue
            if job.not_before is not None and job.not_before > now:
                continue
            is_strict = (
                job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                or job.quiesce == QuiesceMode.STRICT
            )
            if is_strict:
                continue
            queue = queues.get(job.queue)
            if queue is None:
                continue
            if (
                self.score_job(
                    job,
                    queue,
                    now,
                    owner_configs=owner_configs,
                    owner_usage_sec=owner_usage_sec,
                ).effective_priority
                >= strict_effective_priority
            ):
                continue
            if self.can_node_admit(idle_node, queue, job, paused_active, now=now).admitted:
                return True
        return False

    def find_preemption_victim(
        self,
        node: NodeRecord,
        queues: Mapping[str, QueueConfig],
        queued_jobs: Sequence[JobRecord],
        active_jobs_on_node: Sequence[JobRecord],
        now: float,
        *,
        owner_configs: Mapping[str, OwnerConfig] | None = None,
        owner_usage_sec: Mapping[str, float] | None = None,
    ) -> tuple[JobRecord, JobRecord] | None:
        """Select a running ``--preemptible`` non-strict victim if a higher-priority waiter outranks it by >= margin (fs-yard)."""
        if node.status != "online" or node.config.drain:
            return None
        preemptible_victims = [
            v
            for v in active_jobs_on_node
            if v.state == JobState.RUNNING
            and v.preemptible
            and not v.preempt_requested
            and not v.cancel_requested
            and not v.paused
            and not _is_paused_gpu_job(v)
            and v.workload_class != WorkloadClass.EXCLUSIVE_BENCH
            and v.quiesce != QuiesceMode.STRICT
        ]
        if not preemptible_victims:
            return None

        scored_waiters: list[tuple[JobScore, JobRecord, QueueConfig]] = []
        for job in queued_jobs:
            if job.state != JobState.QUEUED:
                continue
            if job.not_before is not None and job.not_before > now:
                continue
            queue = queues.get(job.queue)
            if queue is None or queue.paused:
                continue
            cap_ok, _ = self.matches_capabilities(node, job)
            if not cap_ok:
                continue
            sc = self.score_job(
                job,
                queue,
                now,
                owner_configs=owner_configs,
                owner_usage_sec=owner_usage_sec,
            )
            scored_waiters.append((sc, job, queue))
        if not scored_waiters:
            return None
        scored_waiters.sort(key=lambda item: item[0].sort_key)

        tel = node.telemetry
        for cand_score, cand, cand_q in scored_waiters:
            margin = max(1, int(cand_q.preempt_priority_margin))
            eligible_victims: list[tuple[int, float, JobRecord]] = []
            for victim in preemptible_victims:
                vic_oc = (
                    owner_configs.get(victim.owner)
                    if (victim.owner and owner_configs)
                    else None
                )
                vic_eff_prio = int(victim.priority) + (
                    int(vic_oc.priority_offset) if vic_oc is not None else 0
                )
                if (vic_eff_prio - cand_score.effective_priority) < margin:
                    continue
                remaining_active = [a for a in active_jobs_on_node if a.job_id != victim.job_id]
                released_mem_gb = max(0.0, float(victim.mem_gb))
                sim_free_uma = (
                    min(node.caps.mem_gb, tel.free_uma_gb + released_mem_gb)
                    if (tel.free_uma_gb is not None and released_mem_gb > 0.0)
                    else tel.free_uma_gb
                )
                sim_unpaused_remaining = [
                    a
                    for a in remaining_active
                    if not _is_paused_gpu_job(a)
                    and not (
                        (
                            a.workload_class in CPU_WORKLOAD_CLASSES
                            or a.workload_class in MEM_WORKLOAD_CLASSES
                        )
                        and bool(a.paused)
                    )
                ]
                sim_active_gpu_slots = sum(
                    1
                    for a in sim_unpaused_remaining
                    if a.workload_class in GPU_WORKLOAD_CLASSES
                )
                preempting_last_gpu = (
                    victim.workload_class in GPU_WORKLOAD_CLASSES
                    and sim_active_gpu_slots == 0
                )
                ext_contenders = (
                    int(tel.external_contenders)
                    if tel.external_contenders is not None
                    else 0
                )
                sim_agx_util = (
                    0.0
                    if (
                        preempting_last_gpu
                        and not tel.external_flock_held
                        and tel.burden_state != BurdenState.CONTENDED_EXTERNAL
                        and ext_contenders == 0
                    )
                    else tel.agx_util_pct
                )
                sim_burden = self._projected_burden_after_managed_release(
                    node,
                    released_mem_gb=released_mem_gb,
                    projected_free_uma_gb=sim_free_uma,
                    has_remaining_unpaused=bool(sim_unpaused_remaining),
                    projected_active_gpu_slots=sim_active_gpu_slots,
                    projected_agx_util_pct=sim_agx_util,
                )
                sim_node = replace(
                    node,
                    reserved_strict_job_id=None,
                    telemetry=replace(
                        tel,
                        burden_state=sim_burden,
                        free_uma_gb=sim_free_uma,
                        agx_util_pct=sim_agx_util,
                        active_jobs=len(sim_unpaused_remaining),
                        active_mem_gb=sum(
                            _paused_gpu_residual_gb(a)
                            if _is_paused_gpu_job(a)
                            else a.mem_gb
                            for a in remaining_active
                        ),
                        active_cpu_cores=sum(a.cpu_cores for a in sim_unpaused_remaining),
                        active_gpu_slots=sim_active_gpu_slots,
                        active_ane_slots=sum(
                            1
                            for a in sim_unpaused_remaining
                            if a.workload_class in ANE_WORKLOAD_CLASSES
                        ),
                    ),
                )
                sim_dec = self.can_node_admit(sim_node, cand_q, cand, remaining_active, now=now)
                if sim_dec.admitted or (
                    sim_dec.needs_strict_drain
                    and (
                        cand.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                        or cand.quiesce == QuiesceMode.STRICT
                    )
                ):
                    eligible_victims.append((-vic_eff_prio, -float(victim.started_at or 0.0), victim))
            if eligible_victims:
                eligible_victims.sort(key=lambda t: (t[0], t[1]))
                return eligible_victims[0][2], cand
        return None

    @staticmethod
    def _is_strict_yield_active(node: NodeRecord, now: float | None) -> bool:
        """True while the node is in its post-stall strict-reservation yield window."""
        if now is None or node.strict_yield_until is None:
            return False
        return float(now) < float(node.strict_yield_until)

    @staticmethod
    def _is_short_yield_candidate(job: JobRecord, cfg: NodeConfig) -> bool:
        """True if ``job`` is a non-strict job eligible to drain during strict-reservation yield."""
        if job.workload_class == WorkloadClass.EXCLUSIVE_BENCH or job.quiesce == QuiesceMode.STRICT:
            return False
        cap = float(cfg.strict_reserve_yield_max_est_sec)
        if cap <= 0.0:
            return True
        return float(job.est_sec) <= cap + 1e-9

    @staticmethod
    def _is_strict_reservation_idle_expired(
        node: NodeRecord,
        unpaused_active_on_node: Sequence[JobRecord],
        now: float | None,
    ) -> bool:
        """True when an idle strict reservation has exceeded ``strict_reserve_max_idle_sec``."""
        if (
            now is None
            or node.reserved_strict_job_id is None
            or unpaused_active_on_node
        ):
            return False
        max_idle = float(node.config.strict_reserve_max_idle_sec)
        if max_idle <= 0.0:
            return False
        idle_since = (
            node.strict_settling_since
            if (
                node.strict_settling_since is not None
                and node.strict_settling_job_id in (None, node.reserved_strict_job_id)
            )
            else node.reserved_strict_since
        )
        if idle_since is None:
            return False
        return (float(now) - float(idle_since)) >= max_idle

    @staticmethod
    def _is_strict_settling_idle_expired(
        node: NodeRecord,
        unpaused_active_on_node: Sequence[JobRecord],
        now: float | None,
        *,
        settling_job_id: str | None = None,
    ) -> bool:
        """True when continuous idle ``strict_settling`` has exceeded ``strict_reserve_max_idle_sec``."""
        if now is None or node.strict_settling_since is None or unpaused_active_on_node:
            return False
        if (
            settling_job_id is not None
            and node.strict_settling_job_id is not None
            and node.strict_settling_job_id != settling_job_id
        ):
            return False
        max_idle = float(node.config.strict_reserve_max_idle_sec)
        if max_idle <= 0.0:
            return False
        return (float(now) - float(node.strict_settling_since)) >= max_idle

    def select_next_job(
        self,
        node: NodeRecord,
        queues: Mapping[str, QueueConfig],
        queued_jobs: Sequence[JobRecord],
        active_jobs_on_node: Sequence[JobRecord],
        all_active_jobs: Sequence[JobRecord],
        now: float,
        *,
        owner_configs: Mapping[str, OwnerConfig] | None = None,
        owner_usage_sec: Mapping[str, float] | None = None,
    ) -> SelectionResult:
        del all_active_jobs  # Concurrency & PhaseGate checks evaluate per-node active jobs.

        admissible: list[tuple[JobScore, JobRecord]] = []
        strict_drain: list[tuple[JobScore, JobRecord, str]] = []
        strict_settling: list[tuple[JobScore, JobRecord, str]] = []
        capacity_blocked: list[tuple[JobScore, JobRecord, QueueConfig, str]] = []
        idle_node: NodeRecord | None = None
        unpaused_active_on_node = [
            j
            for j in active_jobs_on_node
            if not _is_paused_gpu_job(j) and not _is_paused_cpu_or_mem_job(j)
        ]
        paused_active_on_node = [
            j
            for j in active_jobs_on_node
            if _is_paused_gpu_job(j) or _is_paused_cpu_or_mem_job(j)
        ]

        # fs-7ylq: Cap strict-quiescence reservation starvation. When a node sits idle
        # (zero unpaused managed jobs) holding reserved_strict_job_id for >=
        # strict_reserve_max_idle_sec and the reserved strict job STILL cannot admit
        # (blocked on external contenders/AGX/CLTM/swap), yield the reservation and
        # enter a bounded cooldown window so short non-strict jobs can drain.
        eval_node = node
        yielded_strict_job_id: str | None = None
        if self._is_strict_reservation_idle_expired(node, unpaused_active_on_node, now):
            res_jid = node.reserved_strict_job_id
            assert res_jid is not None
            res_job = next(
                (
                    j
                    for j in queued_jobs
                    if j.job_id == res_jid
                    and j.state == JobState.QUEUED
                    and (j.not_before is None or j.not_before <= now)
                ),
                None,
            )
            res_ready_now = False
            if res_job is not None:
                res_q = queues.get(res_job.queue)
                if res_q is not None:
                    res_dec = self.can_node_admit(
                        node, res_q, res_job, active_jobs_on_node, now=now
                    )
                    res_ready_now = res_dec.admitted
            if not res_ready_now:
                yielded_strict_job_id = res_jid
                yield_sec = float(node.config.strict_reserve_yield_sec)
                eval_node = replace(
                    node,
                    reserved_strict_job_id=None,
                    reserved_strict_since=None,
                    strict_settling_since=None,
                    strict_settling_job_id=None,
                    strict_yield_until=(float(now) + yield_sec) if yield_sec > 0.0 else None,
                    strict_yield_job_id=res_jid if yield_sec > 0.0 else None,
                    telemetry=replace(
                        node.telemetry,
                        burden_state=(
                            BurdenState.IDLE
                            if node.telemetry.burden_state == BurdenState.RESERVING_STRICT
                            else node.telemetry.burden_state
                        ),
                    ),
                )

        swap_delta_now = (
            float(eval_node.telemetry.swap_delta_10s_mib)
            if eval_node.telemetry.swap_delta_10s_mib is not None
            else 0.0
        )

        for job in queued_jobs:
            if job.state != JobState.QUEUED:
                continue
            if job.not_before is not None and job.not_before > now:
                continue
            queue = queues.get(job.queue)
            if queue is None:
                continue
            decision = self.can_node_admit(eval_node, queue, job, active_jobs_on_node, now=now)
            if decision.admitted:
                admissible.append(
                    (
                        self.score_job(
                            job,
                            queue,
                            now,
                            owner_configs=owner_configs,
                            owner_usage_sec=owner_usage_sec,
                        ),
                        job,
                    )
                )
            elif decision.needs_strict_drain:
                strict_drain.append(
                    (
                        self.score_job(
                            job,
                            queue,
                            now,
                            owner_configs=owner_configs,
                            owner_usage_sec=owner_usage_sec,
                        ),
                        job,
                        decision.reason,
                    )
                )
            elif (
                not unpaused_active_on_node
                and (
                    job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                    or job.quiesce == QuiesceMode.STRICT
                )
                and (
                    decision.reason.startswith("strict_agx_busy(")
                    or (
                        decision.reason.startswith("strict_swap_delta(")
                        and swap_delta_now <= float(eval_node.config.swap_delta_halt_mib)
                    )
                    or decision.reason.startswith("pressured_backpressure:cltm_clamped(")
                )
            ):
                strict_settling.append(
                    (
                        self.score_job(
                            job,
                            queue,
                            now,
                            owner_configs=owner_configs,
                            owner_usage_sec=owner_usage_sec,
                        ),
                        job,
                        decision.reason,
                    )
                )
            elif (
                unpaused_active_on_node
                and decision.reason.startswith(_CAPACITY_BLOCK_PREFIXES)
            ):
                if idle_node is None:
                    # Only unpaused active jobs drain on their own; keep residual UMA
                    # of any paused GPU jobs so capacity_drain cannot stall behind them.
                    idle_node, paused_active_on_node = self._make_drained_node_snapshot(
                        eval_node, active_jobs_on_node
                    )
                if self.can_node_admit(idle_node, queue, job, paused_active_on_node, now=now).admitted:
                    capacity_blocked.append(
                        (
                            self.score_job(
                                job,
                                queue,
                                now,
                                owner_configs=owner_configs,
                                owner_usage_sec=owner_usage_sec,
                            ),
                            job,
                            queue,
                            decision.reason,
                        )
                    )

        admissible.sort(key=lambda pair: pair[0].sort_key)
        strict_drain.sort(key=lambda triple: triple[0].sort_key)

        strict_yield_active = self._is_strict_yield_active(eval_node, now)
        short_admissible = [
            pair
            for pair in admissible
            if self._is_short_yield_candidate(pair[1], eval_node.config)
        ]
        yield_restricted_to_short = strict_yield_active or yielded_strict_job_id is not None

        # If a strict/exclusive_bench job is waiting only on active managed jobs to drain
        # (or on post-drain GPU CLTM cooldown while reserved), reserve the node rather than
        # admitting new lower/equal-priority jobs that would starve and re-heat it.
        # However, never let a lower-priority strict job steal a strict reservation ahead
        # of strictly higher-urgency non-strict jobs waiting only for the active slot (fs-r5fi),
        # and during an active strict-yield window (or on the tick a reservation just yielded)
        # never re-reserve or admit long non-strict jobs ahead of short draining jobs (fs-7ylq).
        if strict_drain:
            top_strict_score, top_strict_job, top_strict_reason = strict_drain[0]
            already_drained_for_reserved = (
                not unpaused_active_on_node
                and eval_node.reserved_strict_job_id == top_strict_job.job_id
            )
            if strict_yield_active or yielded_strict_job_id is not None:
                yield_restricted_to_short = True
            elif (
                (
                    not admissible
                    or top_strict_score.effective_priority <= admissible[0][0].effective_priority
                )
                and (
                    already_drained_for_reserved
                    or not self._has_strictly_higher_priority_waiter(
                        eval_node,
                        queues,
                        queued_jobs,
                        active_jobs_on_node,
                        now,
                        strict_job_id=top_strict_job.job_id,
                        strict_effective_priority=top_strict_score.effective_priority,
                        owner_configs=owner_configs,
                        owner_usage_sec=owner_usage_sec,
                    )
                )
            ):
                return SelectionResult(
                    selected_job=None,
                    score=top_strict_score,
                    needs_strict_drain=True,
                    reserved_job=top_strict_job,
                    yielded_strict_job_id=yielded_strict_job_id,
                    reason=top_strict_reason,
                )

        # When the node is idle and a promoted or strictly higher-urgency strict job is
        # waiting only on brief post-job GPU/swap/CLTM settle (zero external contenders/flock),
        # pause equal/lower-urgency admissions rather than letting non-strict jobs leapfrog it.
        # Cap continuous idle settling at strict_reserve_max_idle_sec so persistent desktop
        # AGX/CLTM noise yields to short non-strict jobs (fs-7ylq).
        if strict_settling:
            strict_settling.sort(key=lambda triple: triple[0].sort_key)
            top_settle_score, top_settle_job, top_settle_reason = strict_settling[0]
            settling_would_hold = not admissible or (
                (
                    top_settle_score.starvation_promoted
                    and top_settle_score.effective_priority <= admissible[0][0].effective_priority
                )
                or top_settle_score.effective_priority < admissible[0][0].effective_priority
            )
            if settling_would_hold:
                settling_expired = self._is_strict_settling_idle_expired(
                    eval_node,
                    unpaused_active_on_node,
                    now,
                    settling_job_id=top_settle_job.job_id,
                )
                if settling_expired and yielded_strict_job_id is None:
                    yielded_strict_job_id = top_settle_job.job_id
                    if float(eval_node.config.strict_reserve_yield_sec) > 0.0:
                        strict_yield_active = True
                if (strict_yield_active or settling_expired or yielded_strict_job_id is not None) and short_admissible:
                    yield_restricted_to_short = True
                elif settling_expired or yielded_strict_job_id is not None:
                    return SelectionResult(
                        selected_job=None,
                        score=top_settle_score,
                        needs_strict_drain=False,
                        reserved_job=None,
                        yielded_strict_job_id=yielded_strict_job_id,
                        reason="strict_reservation_yielded",
                    )
                elif strict_yield_active:
                    yield_restricted_to_short = True
                else:
                    return SelectionResult(
                        selected_job=None,
                        score=top_settle_score,
                        needs_strict_drain=False,
                        reserved_job=None,
                        yielded_strict_job_id=yielded_strict_job_id,
                        settling_strict_job_id=top_settle_job.job_id,
                        reason=f"strict_settling:{top_settle_reason}",
                    )

        if yield_restricted_to_short:
            admissible = [
                pair
                for pair in admissible
                if (
                    pair[1].workload_class == WorkloadClass.EXCLUSIVE_BENCH
                    or pair[1].quiesce == QuiesceMode.STRICT
                    or self._is_short_yield_candidate(pair[1], eval_node.config)
                )
            ]

        if not admissible:
            return SelectionResult(
                selected_job=None,
                yielded_strict_job_id=yielded_strict_job_id,
                reason=(
                    "strict_reservation_yielded"
                    if yielded_strict_job_id is not None
                    else "no_eligible_jobs"
                ),
            )

        # EASY-style Band-0 / higher-urgency capacity reservation & drain (fs-hadt):
        # When a multi-slot CPU/MEM waiter is capacity-blocked ONLY by active jobs on
        # this node (and would admit once active jobs drain) and holds Band-0 starvation
        # promotion, queue-wide strict FIFO (queue.bopf_max_jumps == 0, matching score_job),
        # or strictly higher urgency, prevent lower-ranked candidates that consume its
        # scarce resource from backfilling indefinitely around it.
        if capacity_blocked:
            capacity_blocked.sort(key=lambda quad: quad[0].sort_key)
            assert idle_node is not None
            filtered_admissible: list[tuple[JobScore, JobRecord]] = []
            first_blocker: tuple[JobScore, str] | None = None
            for cand_score, cand_job in admissible:
                blocked_by: tuple[JobScore, str] | None = None
                for cap_score, cap_job, cap_q, cap_reason in capacity_blocked:
                    if cap_score.sort_key >= cand_score.sort_key:
                        break
                    must_reserve = (
                        cap_score.starvation_promoted
                        or int(cap_q.bopf_max_jumps) == 0
                        or cap_score.effective_priority < cand_score.effective_priority
                    )
                    if not must_reserve:
                        continue
                    if self._cand_blocks_capacity_waiter(
                        idle_node,
                        cap_job,
                        cap_q,
                        cap_reason,
                        cand_job,
                        now,
                        extra_active=paused_active_on_node,
                    ):
                        blocked_by = (cap_score, cap_reason)
                        break
                if blocked_by is None:
                    filtered_admissible.append((cand_score, cand_job))
                elif first_blocker is None:
                    first_blocker = blocked_by
            if not filtered_admissible:
                assert first_blocker is not None
                blk_score, blk_reason = first_blocker
                return SelectionResult(
                    selected_job=None,
                    score=blk_score,
                    needs_strict_drain=False,
                    reserved_job=None,
                    yielded_strict_job_id=yielded_strict_job_id,
                    reason=f"capacity_drain:{blk_reason}",
                )
            winner_score, winner = filtered_admissible[0]
        else:
            winner_score, winner = admissible[0]

        # Exact BoPF jump accounting:
        # Increment jumps_suffered ONLY for queued jobs in the SAME queue that:
        #   1) were enqueued strictly earlier than the claimed job,
        #   2) have equal or lower effective urgency
        #      (other_score.effective_priority >= winner_score.effective_priority), AND
        #   3) were either directly eligible on THIS node (`admissible`), waiting solely
        #      on brief post-job settle (`strict_settling`, zero external contenders/flock),
        #      or capacity-blocked solely by active jobs on THIS node (`capacity_blocked`).
        jumped_candidates: list[tuple[JobScore, JobRecord]] = [
            (sc, jb) for sc, jb in admissible if jb.job_id != winner.job_id
        ]
        if not strict_yield_active and yielded_strict_job_id is None:
            jumped_candidates.extend((sc, jb) for sc, jb, _ in strict_settling)
        jumped_candidates.extend((sc, jb) for sc, jb, _, _ in capacity_blocked)
        jumped_job_ids = [
            other.job_id
            for other_score, other in jumped_candidates
            if other.queue == winner.queue
            and other.enqueued_at < winner.enqueued_at
            and other_score.effective_priority >= winner_score.effective_priority
        ]

        return SelectionResult(
            selected_job=winner,
            score=winner_score,
            jumped_job_ids=jumped_job_ids,
            needs_strict_drain=False,
            yielded_strict_job_id=yielded_strict_job_id,
            reason="admitted",
        )

    def explain_ranking(
        self,
        jobs: Sequence[JobRecord],
        queues: Mapping[str, QueueConfig],
        nodes: Sequence[NodeRecord],
        active_jobs: Sequence[JobRecord],
        now: float,
        *,
        owner_configs: Mapping[str, OwnerConfig] | None = None,
        owner_usage_sec: Mapping[str, float] | None = None,
        coordinator_draining_for_restart: bool = False,
        restart_remaining_timeout_sec: float | None = None,
        restart_waiting_job_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Explain effective queue rank and per-node eligibility for ``status --why``."""
        active_by_node: dict[str, list[JobRecord]] = {}
        for aj in active_jobs:
            if aj.state == JobState.RUNNING and aj.node_id:
                active_by_node.setdefault(aj.node_id, []).append(aj)

        restart_pause_desc: str | None = None
        if coordinator_draining_for_restart:
            detail_parts: list[str] = []
            w_ids = [str(x).strip() for x in restart_waiting_job_ids if str(x).strip()]
            if not w_ids:
                w_ids = sorted(
                    aj.job_id for aj in active_jobs if aj.state == JobState.RUNNING
                )
            if w_ids:
                shown = ",".join(w_ids[:3])
                if len(w_ids) > 3:
                    shown += f",+{len(w_ids) - 3}"
                detail_parts.append(f"waiting_on={shown}")
            if restart_remaining_timeout_sec is not None:
                rem_val = max(0.0, float(restart_remaining_timeout_sec))
                detail_parts.append(f"timeout_rem={rem_val:.0f}s")
            if detail_parts:
                restart_pause_desc = (
                    f"coordinator_draining_for_restart({', '.join(detail_parts)})"
                )
            else:
                restart_pause_desc = "coordinator_draining_for_restart"

        jobs_by_id: dict[str, JobRecord] = {j.job_id: j for j in jobs}
        nodes_by_id: dict[str, NodeRecord] = {n.node_id: n for n in nodes}
        node_res_info: dict[str, dict[str, Any]] = {}
        for node in nodes:
            if node.reserved_strict_job_id is None:
                continue
            node_active = active_by_node.get(node.node_id, [])
            active_cpu_cores = sum(
                j.cpu_cores for j in node_active if not _is_paused_gpu_job(j)
            )
            res_age_sec = (
                round(max(0.0, float(now) - float(node.reserved_strict_since)), 1)
                if node.reserved_strict_since is not None
                else None
            )
            res_ext_blocker: str | None = None
            res_job = jobs_by_id.get(node.reserved_strict_job_id)
            if res_job is not None:
                res_q = queues.get(res_job.queue) or QueueConfig(name=res_job.queue)
                res_dec = self.can_node_admit(node, res_q, res_job, node_active, now=now)
                if not res_dec.admitted and _is_external_block_reason(
                    res_dec.reason, active_cpu_cores=active_cpu_cores
                ):
                    res_ext_blocker = res_dec.reason
            node_res_info[node.node_id] = {
                "job_id": node.reserved_strict_job_id,
                "age_sec": res_age_sec,
                "idle": not any(not _is_paused_gpu_job(j) for j in node_active),
                "external_blocker": res_ext_blocker,
            }

        scored_entries: list[tuple[tuple[int, int, float, float, str], dict[str, Any]]] = []
        for job in jobs:
            if job.state != JobState.QUEUED:
                continue
            queue = queues.get(job.queue) or QueueConfig(name=job.queue)
            jscore = self.score_job(
                job,
                queue,
                now,
                owner_configs=owner_configs,
                owner_usage_sec=owner_usage_sec,
            )

            backoff_remaining = (
                max(0.0, float(job.not_before) - float(now))
                if job.not_before is not None and float(job.not_before) > float(now)
                else 0.0
            )
            eligible_nodes: list[dict[str, Any]] = []
            blocked_nodes: list[dict[str, Any]] = []
            if backoff_remaining > 0.0:
                backoff_reason = f"not_before_backoff({backoff_remaining:.1f}s)"
                for node in nodes:
                    blocked_nodes.append(
                        {
                            "node_id": node.node_id,
                            "reason": backoff_reason,
                            "needs_strict_drain": False,
                        }
                    )
            else:
                for node in nodes:
                    node_active = active_by_node.get(node.node_id, [])
                    decision = self.can_node_admit(node, queue, job, node_active, now=now)
                    if decision.admitted:
                        nscore = self.score_node_for_job(node, job, node_active)
                        elig_item: dict[str, Any] = {
                            "node_id": node.node_id,
                            "score": nscore.score,
                            "breakdown": dict(nscore.breakdown),
                        }
                        if decision.reason.startswith("admitted_quiesce_degraded("):
                            elig_item["reason"] = decision.reason
                        eligible_nodes.append(elig_item)
                    else:
                        active_cpu_cores = sum(
                            j.cpu_cores for j in node_active if not _is_paused_gpu_job(j)
                        )
                        blocked_item: dict[str, Any] = {
                            "node_id": node.node_id,
                            "reason": decision.reason,
                            "needs_strict_drain": decision.needs_strict_drain,
                        }
                        res_meta = node_res_info.get(node.node_id)
                        if (
                            res_meta is not None
                            and res_meta["job_id"] == job.job_id
                            and _is_external_block_reason(
                                decision.reason, active_cpu_cores=active_cpu_cores
                            )
                        ):
                            blocked_item["external_blocker"] = decision.reason
                            blocked_item["idle_reservation"] = bool(res_meta["idle"])
                            if res_meta["age_sec"] is not None:
                                blocked_item["strict_reservation_age_sec"] = res_meta["age_sec"]
                        elif (
                            decision.reason in ("node_reserved_strict", "node_reserving_strict")
                            and res_meta is not None
                        ):
                            blocked_item["strict_reservation_job_id"] = res_meta["job_id"]
                            blocked_item["idle_reservation"] = bool(res_meta["idle"])
                            if res_meta["age_sec"] is not None:
                                blocked_item["strict_reservation_age_sec"] = res_meta["age_sec"]
                            if res_meta["external_blocker"] is not None:
                                blocked_item["external_blocker"] = res_meta["external_blocker"]
                        blocked_nodes.append(blocked_item)

            eligible_nodes.sort(key=lambda item: (-item["score"], item["node_id"]))

            if jscore.starvation_promoted:
                rank_desc = (
                    f"PROMOTED ({jscore.promotion_reason}: "
                    f"jumps={jscore.jumps_suffered}/{jscore.effective_max_jumps}, "
                    f"waited={jscore.waited_sec:.0f}s/{jscore.max_wait_sec:.0f}s)"
                )
            else:
                rank_desc = (
                    f"aged_est={jscore.aged_est_sec:.1f}s "
                    f"(est={jscore.est_sec:.0f}s, waited={jscore.waited_sec:.0f}s, "
                    f"jumps={jscore.jumps_suffered}/{jscore.effective_max_jumps})"
                )

            if backoff_remaining > 0.0:
                node_desc = f"not_before_backoff({backoff_remaining:.1f}s)"
            elif eligible_nodes:
                best = eligible_nodes[0]
                best_reason = best.get("reason")
                if restart_pause_desc is not None:
                    if isinstance(best_reason, str) and best_reason:
                        node_desc = (
                            f"paused={restart_pause_desc} "
                            f"(would_admit={best['node_id']}, score={best['score']:.1f}, {best_reason})"
                        )
                    else:
                        node_desc = (
                            f"paused={restart_pause_desc} "
                            f"(would_admit={best['node_id']}, score={best['score']:.1f})"
                        )
                elif isinstance(best_reason, str) and best_reason:
                    node_desc = f"best_node={best['node_id']} (score={best['score']:.1f}, {best_reason})"
                else:
                    node_desc = f"best_node={best['node_id']} (score={best['score']:.1f})"
            elif any(b["needs_strict_drain"] for b in blocked_nodes):
                drainers = [b["node_id"] for b in blocked_nodes if b["needs_strict_drain"]]
                node_desc = f"waiting_strict_drain={drainers}"
                if restart_pause_desc is not None:
                    node_desc += f"; paused={restart_pause_desc}"
            elif blocked_nodes:
                formatted_blocks: list[str] = []
                for b in blocked_nodes:
                    if b.get("strict_reservation_job_id"):
                        details = [f"job={b['strict_reservation_job_id']}"]
                        if b.get("strict_reservation_age_sec") is not None:
                            details.append(f"age={int(round(float(b['strict_reservation_age_sec'])))}s")
                        if b.get("idle_reservation"):
                            details.append("idle")
                        if b.get("external_blocker"):
                            details.append(f"blocker={b['external_blocker']}")
                        formatted_blocks.append(
                            f"{b['node_id']}:{b['reason']}({', '.join(details)})"
                        )
                    elif (
                        b.get("external_blocker")
                        and b.get("strict_reservation_age_sec") is not None
                    ):
                        idle_tag = ", idle" if b.get("idle_reservation") else ""
                        formatted_blocks.append(
                            f"{b['node_id']}:{b['reason']} "
                            f"[reserved {int(round(float(b['strict_reservation_age_sec'])))}s{idle_tag}]"
                        )
                    else:
                        formatted_blocks.append(f"{b['node_id']}:{b['reason']}")
                reasons = ", ".join(formatted_blocks)
                node_desc = f"blocked=[{reasons}]"
                if restart_pause_desc is not None:
                    node_desc += f"; paused={restart_pause_desc}"
            else:
                node_desc = "no_registered_nodes"
                if restart_pause_desc is not None:
                    node_desc += f"; paused={restart_pause_desc}"

            if job.failure_reason:
                if job.last_probe_at is not None:
                    probe_age = max(0.0, float(now) - float(job.last_probe_at))
                    last_probe_desc = f"; last_probe={job.failure_reason} ({int(round(probe_age))}s ago)"
                else:
                    last_probe_desc = f"; last_probe={job.failure_reason}"
            else:
                last_probe_desc = ""
            if job.prior_receipts:
                last_probe_desc += f"; rerun after contended mid-run ({len(job.prior_receipts)} prior)"

            pin_blocker_hint: str | None = None
            pin_unblocked_nodes: list[str] = []
            pin_keys_present = [
                k for k in ("node_id", "node", "hostname") if job.require.get(k) is not None
            ]
            if (
                backoff_remaining <= 0.0
                and not eligible_nodes
                and pin_keys_present
                and jscore.waited_sec > jscore.max_wait_sec
            ):
                relaxed_spec_dict = job.spec.to_dict()
                relaxed_req = dict(relaxed_spec_dict.get("require") or {})
                for pk in pin_keys_present:
                    relaxed_req.pop(pk, None)
                relaxed_spec_dict["require"] = relaxed_req
                relaxed_job = JobRecord.from_dict(
                    {**job.to_dict(), "spec": relaxed_spec_dict}
                )
                for b in blocked_nodes:
                    reason_s = str(b.get("reason", ""))
                    if not (
                        reason_s.startswith("require_node_id(")
                        or reason_s.startswith("require_node(")
                        or reason_s.startswith("require_hostname(")
                    ):
                        continue
                    cand_node = nodes_by_id.get(str(b["node_id"]))
                    if cand_node is None:
                        continue
                    cand_dec = self.can_node_admit(
                        cand_node,
                        queue,
                        relaxed_job,
                        active_by_node.get(cand_node.node_id, []),
                        now=now,
                    )
                    if cand_dec.admitted:
                        pin_unblocked_nodes.append(cand_node.node_id)
                if pin_unblocked_nodes:
                    raw_pin = (
                        job.require.get("node_id")
                        or job.require.get("node")
                        or job.require.get("hostname")
                    )
                    if isinstance(raw_pin, (list, tuple, set)):
                        pinned_target = ",".join(str(x) for x in raw_pin)
                    else:
                        pinned_target = str(raw_pin)
                    pinned_node_obj = nodes_by_id.get(pinned_target)
                    chip_hint = (
                        repr(pinned_node_obj.caps.chip_family)
                        if (pinned_node_obj is not None and pinned_node_obj.caps.chip_family)
                        else "..."
                    )
                    other_str = (
                        pin_unblocked_nodes[0]
                        if len(pin_unblocked_nodes) == 1
                        else ",".join(pin_unblocked_nodes)
                    )
                    if job.workload_class in CPU_WORKLOAD_CLASSES:
                        pin_blocker_hint = (
                            f"pinned to {pinned_target}; {other_str} is admissible now; "
                            f"consider --sync bundle (or --prefer node_id={pinned_target}) without a chip pin"
                        )
                    else:
                        pin_blocker_hint = (
                            f"pinned to {pinned_target}; {other_str} is admissible now; "
                            f"consider --prefer node_id={pinned_target} or --require chip={chip_hint}"
                        )

            agx_blocker_hint: str | None = None
            is_strict_job = (
                job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                or job.quiesce == QuiesceMode.STRICT
            )
            if (
                backoff_remaining <= 0.0
                and not eligible_nodes
                and blocked_nodes
                and not is_strict_job
                and job.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED)
            ):
                agx_blocked = [
                    b
                    for b in blocked_nodes
                    if str(b.get("reason", "")).startswith("external_agx_busy(")
                ]
                if agx_blocked:
                    fallback_rems: list[float] = []
                    for b in agx_blocked:
                        b_node = nodes_by_id.get(str(b.get("node_id", "")))
                        if b_node is None:
                            continue
                        b_tel = b_node.telemetry
                        b_ext = (
                            int(b_tel.external_contenders)
                            if b_tel.external_contenders is not None
                            else 0
                        )
                        if b_ext == 0 and not bool(b_tel.external_flock_held):
                            b_limit = resolve_headroom_agx_wait_sec(job, b_node.config)
                            if b_limit is not None and (
                                float(b_limit) <= 0.0 or float(job.enqueued_at) > 0.0
                            ):
                                b_waited = max(0.0, float(now) - float(job.enqueued_at))
                                fallback_rems.append(max(0.0, float(b_limit) - b_waited))
                    if fallback_rems:
                        rem_s = int(round(min(fallback_rems)))
                        agx_blocker_hint = (
                            f"external AGX stall; run fast-worker tune {job.job_id} --quiesce soft "
                            f"to bypass (or wait {rem_s}s for compositor AGX fallback)"
                        )
                    else:
                        agx_blocker_hint = (
                            f"external AGX stall; run fast-worker tune {job.job_id} --quiesce soft to bypass"
                        )

            hints = [h for h in (pin_blocker_hint, agx_blocker_hint) if h]
            hint_desc = f"; hint: {'; '.join(hints)}" if hints else ""
            if jscore.owner_priority_offset != 0 or abs(jscore.owner_weight - 1.0) > 1e-6:
                sign = "+" if jscore.owner_priority_offset >= 0 else ""
                prio_desc = (
                    f"prio={jscore.priority}{sign}{jscore.owner_priority_offset}"
                    f"(owner={jscore.owner},weight={jscore.owner_weight:g})={jscore.effective_priority}"
                )
            elif jscore.owner:
                prio_desc = f"prio={jscore.priority} (owner={jscore.owner})"
            else:
                prio_desc = f"prio={jscore.priority}"

            entry = {
                "job_id": job.job_id,
                "label": job.label,
                "owner": job.owner,
                "queue": job.queue,
                "state": str(job.state),
                "priority": jscore.priority,
                "owner_priority_offset": jscore.owner_priority_offset,
                "owner_weight": jscore.owner_weight,
                "fair_share_factor": round(jscore.fair_share_factor, 4),
                "effective_priority": jscore.effective_priority,
                "workload_class": str(job.workload_class),
                "est_sec": jscore.est_sec,
                "waited_sec": round(jscore.waited_sec, 2),
                "aged_est_sec": round(jscore.aged_est_sec, 3),
                "jumps_suffered": jscore.jumps_suffered,
                "effective_max_jumps": jscore.effective_max_jumps,
                "max_wait_sec": jscore.max_wait_sec,
                "starvation_promoted": jscore.starvation_promoted,
                "promotion_reason": jscore.promotion_reason,
                "not_before": job.not_before,
                "backoff_remaining_sec": round(backoff_remaining, 2),
                "failure_reason": job.failure_reason,
                "last_probe_at": job.last_probe_at,
                "eligible_nodes": eligible_nodes,
                "blocked_nodes": blocked_nodes,
                "pin_blocker_hint": pin_blocker_hint,
                "pin_unblocked_nodes": pin_unblocked_nodes,
                "agx_blocker_hint": agx_blocker_hint,
                "summary": f"{prio_desc} {rank_desc}; {node_desc}{last_probe_desc}{hint_desc}",
            }
            if job.spec.est_sec_calibrated_from is not None:
                entry["est_sec_calibrated_from"] = job.spec.est_sec_calibrated_from
                if job.spec.est_sec_declared is not None:
                    entry["est_sec_declared"] = float(job.spec.est_sec_declared)
            if restart_pause_desc is not None:
                entry["coordinator_draining_for_restart"] = True
                entry["dispatch_paused_reason"] = restart_pause_desc
            if not eligible_nodes and blocked_nodes:
                ext_blockers = [
                    str(b["external_blocker"])
                    for b in blocked_nodes
                    if isinstance(b.get("external_blocker"), str) and b.get("external_blocker")
                ]
                res_ages = [
                    float(b["strict_reservation_age_sec"])
                    for b in blocked_nodes
                    if b.get("strict_reservation_age_sec") is not None
                ]
                if ext_blockers:
                    entry["external_blocker"] = ext_blockers[0]
                if res_ages:
                    entry["strict_reservation_age_sec"] = round(max(res_ages), 1)
            scored_entries.append((jscore.sort_key, entry))

        scored_entries.sort(key=lambda item: item[0])
        return [entry for _, entry in scored_entries]


_EXTERNAL_AGX_BLOCK_PREFIXES: tuple[str, ...] = (
    "external_agx_busy(",
    "strict_external_agx_busy(",
    "strict_agx_busy(",
)

_EXTERNAL_BLOCK_PREFIXES: tuple[str, ...] = (
    *_EXTERNAL_AGX_BLOCK_PREFIXES,
    "strict_external_contenders",
    "strict_swap_delta(",
    "external_flock_held",
)


def _is_external_block_reason(reason: str, *, active_cpu_cores: int = 0) -> bool:
    if reason.startswith(_EXTERNAL_BLOCK_PREFIXES):
        return True
    if reason.startswith("cpu_headroom(") and active_cpu_cores == 0:
        return True
    return False


def _external_wait_gate_for_job(
    sched: SchedulingPolicy,
    job: JobRecord,
    queue: QueueConfig,
    queues: Mapping[str, QueueConfig],
    online_nodes: Sequence[NodeRecord],
    active_by_node: Mapping[str, Sequence[JobRecord]],
    jobs_by_id: Mapping[str, JobRecord],
    now: float,
) -> dict[str, float] | None:
    """Return wire-safe float ETA flags when all capable online nodes block ``job``
    on external activity (directly or via an idle strict reservation waiting on external activity).
    """
    capable_nodes = [
        node for node in online_nodes if sched.matches_capabilities(node, job)[0]
    ]
    if not capable_nodes:
        return None

    blocked_by_res = False
    res_ages: list[float] = []
    for node in capable_nodes:
        node_active = active_by_node.get(node.node_id, ())
        active_cpu_cores = sum(
            j.cpu_cores for j in node_active if not _is_paused_gpu_job(j)
        )
        dec = sched.can_node_admit(node, queue, job, node_active, now=now)
        if dec.admitted:
            return None
        if _is_external_block_reason(dec.reason, active_cpu_cores=active_cpu_cores):
            if (
                node.reserved_strict_job_id == job.job_id
                and node.reserved_strict_since is not None
            ):
                res_ages.append(max(0.0, float(now) - float(node.reserved_strict_since)))
            continue
        if (
            dec.reason in ("node_reserved_strict", "node_reserving_strict")
            and node.reserved_strict_job_id is not None
        ):
            res_job = jobs_by_id.get(node.reserved_strict_job_id)
            res_ext_blocked = False
            if res_job is not None:
                res_q = queues.get(res_job.queue) or QueueConfig(name=res_job.queue)
                res_dec = sched.can_node_admit(node, res_q, res_job, node_active, now=now)
                res_ext_blocked = (
                    not res_dec.admitted
                    and _is_external_block_reason(
                        res_dec.reason, active_cpu_cores=active_cpu_cores
                    )
                )
            else:
                tel = node.telemetry
                ext_cnt = int(getattr(tel, "external_contenders", 0) or 0)
                agx_u = float(tel.agx_util_pct) if tel.agx_util_pct is not None else 0.0
                active_gpu_slots = int(getattr(tel, "active_gpu_slots", 0) or 0)
                res_ext_blocked = (
                    ext_cnt > 0
                    or tel.burden_state == BurdenState.CONTENDED_EXTERNAL
                    or bool(tel.external_flock_held)
                    or (active_gpu_slots == 0 and agx_u >= STRICT_MAX_AGX_UTIL_PCT)
                )
            if not res_ext_blocked:
                return None
            blocked_by_res = True
            if node.reserved_strict_since is not None:
                res_ages.append(max(0.0, float(now) - float(node.reserved_strict_since)))
            continue
        return None

    out: dict[str, float] = {"external_wait": 1.0}
    if blocked_by_res:
        out["blocked_by_strict_reservation"] = 1.0
    if res_ages:
        out["strict_reservation_age_sec"] = round(max(res_ages), 1)
    return out


def _external_gpu_gate_for_job(
    sched: SchedulingPolicy,
    job: JobRecord,
    queue: QueueConfig,
    online_nodes: Sequence[NodeRecord],
    active_by_node: Mapping[str, Sequence[JobRecord]],
    now: float,
) -> tuple[float, float] | None:
    """Return ``(measured_agx_pct, threshold_pct)`` when all capable online nodes
    block ``job`` solely on external GPU activity above ``STRICT_MAX_AGX_UTIL_PCT``.
    """
    capable_nodes = [
        node for node in online_nodes if sched.matches_capabilities(node, job)[0]
    ]
    if not capable_nodes:
        return None

    blocked_utils: list[float] = []
    for node in capable_nodes:
        if int(getattr(node.telemetry, "active_gpu_slots", 0) or 0) > 0:
            return None
        node_active = active_by_node.get(node.node_id, ())
        dec = sched.can_node_admit(node, queue, job, node_active, now=now)
        if dec.admitted or not dec.reason.startswith(_EXTERNAL_AGX_BLOCK_PREFIXES):
            return None
        agx_util = (
            float(node.telemetry.agx_util_pct)
            if node.telemetry.agx_util_pct is not None
            else STRICT_MAX_AGX_UTIL_PCT
        )
        blocked_utils.append(agx_util)

    return round(min(blocked_utils), 1), float(STRICT_MAX_AGX_UTIL_PCT)


def estimate_queue_etas(
    jobs: Sequence[JobRecord],
    queues: Mapping[str, QueueConfig],
    nodes: Sequence[NodeRecord],
    now: float,
    *,
    policy: SchedulingPolicy | None = None,
    all_active_jobs: Sequence[JobRecord] | None = None,
) -> dict[str, dict[str, float]]:
    """Estimate start/completion ETAs and running overruns for active and queued jobs.

    Returns ``{job_id: {"start_eta_sec": float, "done_eta_sec": float, "overrun_sec": float}}``
    for every active (``running`` / ``claimed``) and ``queued`` job. When a queued job is
    gated on external GPU utilization across all capable online nodes, also includes
    ``external_agx_util_pct`` and ``external_agx_threshold_pct`` so status views mark the
    start time as conditional instead of reporting a bare ``start~+0s``.
    """
    import heapq

    sched: SchedulingPolicy = policy if policy is not None else BoPFAgedSJFPolicy()
    now_ts = float(now)

    running_by_queue: dict[str, list[JobRecord]] = {}
    queued_by_queue: dict[str, list[JobRecord]] = {}
    all_queues: set[str] = set()
    active_by_node: dict[str, list[JobRecord]] = {}
    jobs_by_id: dict[str, JobRecord] = {j.job_id: j for j in jobs}

    if all_active_jobs is not None:
        for aj in all_active_jobs:
            state_str = str(aj.state)
            if (aj.state == JobState.RUNNING or state_str == "claimed") and aj.node_id:
                active_by_node.setdefault(aj.node_id, []).append(aj)

    for job in jobs:
        state_str = str(job.state)
        if job.state == JobState.RUNNING or state_str == "claimed":
            running_by_queue.setdefault(job.queue, []).append(job)
            all_queues.add(job.queue)
            if all_active_jobs is None and job.node_id:
                active_by_node.setdefault(job.node_id, []).append(job)
        elif job.state == JobState.QUEUED:
            queued_by_queue.setdefault(job.queue, []).append(job)
            all_queues.add(job.queue)

    online_nodes = [
        node
        for node in nodes
        if node.status == "online"
        and not node.config.drain
        and node.telemetry.burden_state != BurdenState.DRAINING
    ]

    etas: dict[str, dict[str, float]] = {}

    for q_name in sorted(all_queues):
        q_cfg = queues.get(q_name) or QueueConfig(name=q_name)
        q_running = running_by_queue.get(q_name, [])
        q_queued = queued_by_queue.get(q_name, [])
        q_jobs = [*q_running, *q_queued]

        running_rems: list[float] = []
        for rjob in q_running:
            est = max(0.0, float(rjob.est_sec))
            if getattr(rjob, "phase", None) == "quiescing":
                running_rems.append(est)
                etas[rjob.job_id] = {
                    "start_eta_sec": 0.0,
                    "done_eta_sec": round(est, 3),
                    "overrun_sec": 0.0,
                }
                continue
            start_ts = (
                float(rjob.started_at)
                if rjob.started_at is not None
                else float(rjob.enqueued_at)
            )
            live_paused = max(0.0, float(getattr(rjob, "paused_sec", 0.0) or 0.0))
            if getattr(rjob, "phase", None) == "paused" or getattr(rjob, "paused", False):
                p_since = getattr(rjob, "paused_since", None)
                if p_since is not None:
                    live_paused = max(live_paused, max(0.0, now_ts - float(p_since)))
            elapsed = max(0.0, now_ts - start_ts - live_paused)
            overrun = max(0.0, elapsed - est)
            rem = max(0.0, est - elapsed)
            if not _is_paused_gpu_job(rjob):
                running_rems.append(rem)
            etas[rjob.job_id] = {
                "start_eta_sec": 0.0,
                "done_eta_sec": round(rem, 3),
                "overrun_sec": round(overrun, 3),
            }

        if not q_queued:
            continue

        per_node_slots = max(1, int(q_cfg.max_concurrent))
        if online_nodes:
            capable_nodes = sum(
                1
                for node in online_nodes
                if any(sched.matches_capabilities(node, j)[0] for j in q_jobs)
            )
            effective_nodes = max(1, capable_nodes)
        else:
            effective_nodes = 1
        total_slots = max(1, effective_nodes * per_node_slots)

        running_rems.sort()
        if len(running_rems) < total_slots:
            slot_heap: list[float] = [0.0] * (total_slots - len(running_rems)) + running_rems
        else:
            slot_heap = list(running_rems[-total_slots:])
        heapq.heapify(slot_heap)

        scored_queued = [
            (sched.score_job(qjob, q_cfg, now_ts).sort_key, qjob) for qjob in q_queued
        ]
        scored_queued.sort(key=lambda pair: pair[0])

        for _, qjob in scored_queued:
            earliest_slot = heapq.heappop(slot_heap)
            backoff_wait = (
                max(0.0, float(qjob.not_before) - now_ts)
                if qjob.not_before is not None and float(qjob.not_before) > now_ts
                else 0.0
            )
            start_eta = max(earliest_slot, backoff_wait)
            est = max(0.0, float(qjob.est_sec))
            done_eta = start_eta + est
            heapq.heappush(slot_heap, done_eta)
            eta_entry: dict[str, float] = {
                "start_eta_sec": round(start_eta, 3),
                "done_eta_sec": round(done_eta, 3),
                "overrun_sec": 0.0,
            }
            ext_gpu_gate = _external_gpu_gate_for_job(
                sched,
                qjob,
                q_cfg,
                online_nodes,
                active_by_node,
                now_ts,
            )
            if ext_gpu_gate is not None:
                eta_entry["external_agx_util_pct"] = ext_gpu_gate[0]
                eta_entry["external_agx_threshold_pct"] = ext_gpu_gate[1]
            else:
                ext_wait_gate = _external_wait_gate_for_job(
                    sched,
                    qjob,
                    q_cfg,
                    queues,
                    online_nodes,
                    active_by_node,
                    jobs_by_id,
                    now_ts,
                )
                if ext_wait_gate is not None:
                    eta_entry.update(ext_wait_gate)
            etas[qjob.job_id] = eta_entry

    return etas


def _is_express_gpu_job(job: JobRecord) -> bool:
    """True when ``job`` matches an express/short GPU probe profile (<=60s cap, <=30s est)."""
    return (
        job.workload_class in GPU_WORKLOAD_CLASSES
        and job.timeout_sec is not None
        and float(job.timeout_sec) <= 60.0
        and float(job.est_sec) <= 30.0
    )


def _queued_job_allows_node_id(job: JobRecord, node_id: str) -> bool:
    """Return False if ``job.require`` explicitly pins to a different node_id/node."""
    req = job.require
    if "node_id" in req and req["node_id"] is not None:
        if not _match_str_or_list(node_id, req["node_id"], case_insensitive=False):
            return False
    if "node" in req and req["node"] is not None:
        if not _match_str_or_list(node_id, req["node"], case_insensitive=False):
            return False
    return True


def find_gpu_pause_preemption_candidates(
    node_running_jobs: Sequence[JobRecord],
    queued_jobs: Sequence[JobRecord],
    *,
    node_id: str,
    node: NodeRecord | None = None,
    now: float | None = None,
    queues: Mapping[str, QueueConfig] | None = None,
) -> list[JobRecord]:
    """Identify running, non-paused ``gpu_pausable`` jobs on ``node_id`` to cooperatively pause.

    Uses ``fast-worker``'s standard Unix priority ordering (lower integer ``priority`` = higher
    urgency). A running, unpaused ``gpu_pausable=True`` GPU job on ``node_id`` is selected when
    a queued GPU job eligible for ``node_id`` satisfies any of:
    1. Strictly higher urgency (``queued.priority < running.priority``).
    2. Timed benchmark (``quiesce`` in ``HEADROOM``/``PAIRED``/``STRICT`` or ``EXCLUSIVE_BENCH``)
       with equal or higher urgency (``queued.priority <= running.priority``) while the running
       job is untimed (``quiesce`` in ``NONE``/``SOFT``).
    3. Express short GPU probe (``timeout_sec <= 60`` and ``est_sec <= 30``) with equal or
       higher urgency (``queued.priority <= running.priority``) while the running job is longer
       (``est_sec > 60`` or ``unbounded``) and untimed.

    FW-10 UMA guard: when ``node`` reports ``caps.mem_gb > 0``, refuses to select ``running``
    for any waiter whose ``mem_gb`` plus projected resident UMA (``running``'s residual via
    ``_paused_gpu_residual_gb`` — conservatively ``running.mem_gb`` when unknown — plus any
    already-paused GPU jobs on ``node_id``, plus active non-GPU jobs for non-strict waiters)
    would exceed ``node.caps.mem_gb * node.config.max_uma_fraction``. This prevents pointless
    pause/resume churn and OOM/swap overshoot on tight 8/16/24 GiB hosts.
    """
    check_now = float(now) if now is not None else time.time()
    cap_policy = BoPFAgedSJFPolicy() if node is not None else None
    node_max_uma_gb: float | None = None
    if node is not None:
        node_mem_gb = _safe_float(getattr(node.caps, "mem_gb", None))
        if node_mem_gb is not None and node_mem_gb > 0.0:
            node_uma_frac = _safe_float(getattr(node.config, "max_uma_fraction", None))
            frac = node_uma_frac if (node_uma_frac is not None and node_uma_frac > 0.0) else 0.78
            node_max_uma_gb = node_mem_gb * frac
    waiting_gpu: list[JobRecord] = []
    for q in queued_jobs:
        if q.state != JobState.QUEUED:
            continue
        if q.workload_class not in GPU_WORKLOAD_CLASSES:
            continue
        if q.not_before is not None and float(q.not_before) > check_now:
            continue
        if queues is not None:
            q_cfg = queues.get(q.queue)
            if q_cfg is not None and q_cfg.paused:
                continue
        if q.spec.protected_node_id is not None and q.spec.protected_node_id != node_id:
            continue
        if not _queued_job_allows_node_id(q, node_id):
            continue
        if cap_policy is not None and node is not None:
            if not cap_policy.matches_capabilities(node, q)[0]:
                continue
        waiting_gpu.append(q)
    if not waiting_gpu:
        return []

    # Pre-compute already-resident UMA on node_id (excluding exiting jobs) for FW-10 checks.
    total_paused_gpu_gb = 0.0
    total_active_non_gpu_gb = 0.0
    if node_max_uma_gb is not None:
        for other in node_running_jobs:
            if (
                other.state != JobState.RUNNING
                or other.node_id != node_id
                or other.cancel_requested
                or other.preempt_requested
            ):
                continue
            if _is_paused_gpu_job(other):
                total_paused_gpu_gb += _paused_gpu_residual_gb(other)
            elif other.workload_class not in GPU_WORKLOAD_CLASSES:
                total_active_non_gpu_gb += max(0.0, float(_safe_float(other.mem_gb) or 0.0))

    candidates: list[JobRecord] = []
    for running in node_running_jobs:
        if running.state != JobState.RUNNING:
            continue
        if running.node_id != node_id:
            continue
        if running.workload_class not in GPU_WORKLOAD_CLASSES:
            continue
        if running.workload_class == WorkloadClass.EXCLUSIVE_BENCH:
            continue
        if running.quiesce in (QuiesceMode.STRICT, QuiesceMode.HEADROOM, QuiesceMode.PAIRED):
            continue
        if not running.gpu_pausable:
            continue
        if (
            running.paused
            or running.pause_requested
            or running.cancel_requested
            or running.preempt_requested
        ):
            continue

        running_untimed = running.quiesce in (QuiesceMode.NONE, QuiesceMode.SOFT)
        running_elapsed = (
            max(
                0.0,
                check_now
                - float(running.started_at)
                - max(0.0, float(getattr(running, "paused_sec", 0.0) or 0.0)),
            )
            if running.started_at is not None
            else 0.0
        )
        running_severe_overrun = running_elapsed > max(
            60.0, 5.0 * max(1.0, float(running.est_sec))
        )
        running_long = (
            running.unbounded
            or float(running.est_sec) > 60.0
            or running_severe_overrun
        )
        running_residual_gb = _paused_gpu_residual_gb(running) if node_max_uma_gb is not None else 0.0
        should_pause = False
        for waiter in waiting_gpu:
            if node_max_uma_gb is not None:
                waiter_is_strict = (
                    waiter.quiesce == QuiesceMode.STRICT
                    or waiter.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                )
                base_resident_gb = total_paused_gpu_gb + running_residual_gb + (
                    0.0 if waiter_is_strict else total_active_non_gpu_gb
                )
                waiter_mem_gb = max(0.0, float(_safe_float(waiter.mem_gb) or 0.0))
                if base_resident_gb + waiter_mem_gb > node_max_uma_gb + 1e-9:
                    continue
            if int(waiter.priority) < int(running.priority):
                should_pause = True
                break
            if int(waiter.priority) <= int(running.priority) and running_untimed:
                waiter_timed = (
                    waiter.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED, QuiesceMode.STRICT)
                    or waiter.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                )
                if waiter_timed:
                    should_pause = True
                    break
                if running_long and _is_express_gpu_job(waiter):
                    should_pause = True
                    break
        if should_pause:
            candidates.append(running)

    candidates.sort(
        key=lambda j: (
            -int(j.priority),
            -float(j.started_at if j.started_at is not None else 0.0),
            j.job_id,
        )
    )
    return candidates


def find_headroom_cpu_pause_candidates(
    node: NodeRecord,
    node_running_jobs: Sequence[JobRecord],
    queued_jobs: Sequence[JobRecord],
    *,
    queues: Mapping[str, QueueConfig] | None = None,
    now: float | None = None,
    policy: BoPFAgedSJFPolicy | None = None,
    exclude_job_ids: Sequence[str] = (),
    owner_configs: Mapping[str, OwnerConfig] | None = None,
    owner_usage_sec: Mapping[str, float] | None = None,
) -> list[JobRecord]:
    """Identify running, unpaused untimed ``pausable=True`` CPU jobs on ``node`` to pause for a waiting HEADROOM GPU benchmark.

    All-or-nothing admission check: simulates pausing every eligible untimed ``pausable=True``
    CPU job on ``node`` (preserving their resident UMA footprint in ``active_mem_gb`` and live
    ``free_uma_gb``, AGX util, thermal/CLTM, swap, and external flock telemetry) and runs
    ``select_next_job`` on the simulated post-pause snapshot. Returns the pause set iff:
    1. ``select_next_job`` actually selects a queued ``HEADROOM`` GPU decode/train benchmark
       (so non-pausable CPU, ``MEM_HEAVY``, active GPU, external AGX/CLTM/UMA limits, or a
       higher-ranked competing waiter never trigger pointless pause churn), AND
    2. the selected ``HEADROOM`` GPU benchmark has equal or higher effective urgency than
       every candidate CPU job (``waiter.effective_priority <= running.effective_priority``).
    """
    check_now = float(now) if now is not None else time.time()
    sched = policy if policy is not None else BoPFAgedSJFPolicy()
    excluded = set(exclude_job_ids)

    has_headroom_waiter = False
    for q in queued_jobs:
        if q.state != JobState.QUEUED or not _is_headroom_gpu_job(q):
            continue
        if q.not_before is not None and float(q.not_before) > check_now:
            continue
        if q.spec.protected_node_id is not None and q.spec.protected_node_id != node.node_id:
            continue
        if not _queued_job_allows_node_id(q, node.node_id):
            continue
        if queues is not None:
            q_cfg = queues.get(q.queue)
            if q_cfg is None or q_cfg.paused:
                continue
        has_headroom_waiter = True
        break
    if not has_headroom_waiter:
        return []

    pausable_unpaused_cpu: list[JobRecord] = []
    sim_active: list[JobRecord] = []
    for running in node_running_jobs:
        if running.state != JobState.RUNNING or running.node_id != node.node_id:
            continue
        if running.cancel_requested or running.preempt_requested:
            continue
        if (
            running.workload_class in CPU_WORKLOAD_CLASSES
            and running.pausable
            and not running.paused
            and not running.pause_requested
            and running.quiesce in (QuiesceMode.NONE, QuiesceMode.SOFT)
            and running.job_id not in excluded
        ):
            pausable_unpaused_cpu.append(running)
            sim_active.append(replace(running, paused=True))
        else:
            sim_active.append(running)

    if not pausable_unpaused_cpu:
        return []

    tel = node.telemetry
    paused_cores = sum(max(0, int(j.cpu_cores)) for j in pausable_unpaused_cpu)
    total_cores = (
        node.caps.cpu_cores
        if node.caps.cpu_cores > 0
        else (node.caps.perf_cores + node.caps.eff_cores)
    )
    sim_idle_cpu_cores = (
        min(float(total_cores), float(tel.idle_cpu_cores) + float(paused_cores))
        if (tel.idle_cpu_cores is not None and total_cores > 0)
        else tel.idle_cpu_cores
    )
    sim_active_cpu_cores = max(0, int(tel.active_cpu_cores) - paused_cores)
    sim_active_jobs = max(0, int(tel.active_jobs) - len(pausable_unpaused_cpu))
    sim_burden = (
        BurdenState.IDLE
        if (sim_active_jobs == 0 and tel.burden_state == BurdenState.BUSY_MANAGED)
        else tel.burden_state
    )
    sim_node = replace(
        node,
        telemetry=replace(
            tel,
            burden_state=sim_burden,
            idle_cpu_cores=sim_idle_cpu_cores,
            active_jobs=sim_active_jobs,
            active_cpu_cores=sim_active_cpu_cores,
        ),
    )

    if queues is not None:
        eff_queues: Mapping[str, QueueConfig] = queues
    else:
        eff_queues = {q.queue: QueueConfig(name=q.queue) for q in queued_jobs}

    sel = sched.select_next_job(
        sim_node,
        eff_queues,
        queued_jobs,
        sim_active,
        sim_active,
        check_now,
        owner_configs=owner_configs,
        owner_usage_sec=owner_usage_sec,
    )
    if sel.selected_job is None or not _is_headroom_gpu_job(sel.selected_job):
        return []

    waiter_eff_prio = (
        int(sel.score.effective_priority)
        if sel.score is not None
        else int(sel.selected_job.priority)
    )
    for running in pausable_unpaused_cpu:
        oc = (
            owner_configs.get(running.owner)
            if (running.owner and owner_configs)
            else None
        )
        running_eff_prio = int(running.priority) + (
            int(oc.priority_offset) if oc is not None else 0
        )
        if waiter_eff_prio > running_eff_prio:
            return []

    pausable_unpaused_cpu.sort(
        key=lambda j: (
            -int(j.priority),
            -float(j.started_at if j.started_at is not None else 0.0),
            j.job_id,
        )
    )
    return pausable_unpaused_cpu
