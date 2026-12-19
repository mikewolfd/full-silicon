"""Validated domain models, closed state enums, and lane-augmented DAG validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable

from .hw import DEFAULT_HW_PARK_PROFILES, fast_worker_priority_for_node
from .watchdog import WatchdogConfig

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class DagValidationError(ValueError):
    """Raised when a DAG manifest violates structural, path, or acyclicity invariants."""


class PlanTag(StrEnum):
    WAITING_DEPS = "WAITING_DEPS"
    PAUSED = "PAUSED"
    RUNNING = "RUNNING"
    READY = "READY"
    ABORT = "ABORT"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_PLAN_TAGS


TERMINAL_PLAN_TAGS: frozenset[PlanTag] = frozenset(
    {
        PlanTag.READY,
        PlanTag.ABORT,
        PlanTag.SKIPPED,
        PlanTag.ERROR,
    }
)


class ExecTag(StrEnum):
    WAITING_DEPS = "WAITING_DEPS"
    READY = "READY"
    PAUSED = "PAUSED"
    WAITING_HW = "WAITING_HW"
    RUNNING = "RUNNING"
    PROCEED = "PROCEED"
    KILL = "KILL"
    SKIPPED_UPSTREAM_KILL = "SKIPPED_UPSTREAM_KILL"
    ERROR = "ERROR"
    STOPPED = "STOPPED"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_EXEC_TAGS


TERMINAL_EXEC_TAGS: frozenset[ExecTag] = frozenset(
    {
        ExecTag.PROCEED,
        ExecTag.KILL,
        ExecTag.SKIPPED_UPSTREAM_KILL,
        ExecTag.ERROR,
        ExecTag.STOPPED,
    }
)

# Terminal outcomes a resumed run keeps. STOPPED is terminal for the live run (`fast-agent stop`) but means
# "unfinished" to `--resume`, which re-runs it (continuing the saved session if it was stopped mid-turn).
SETTLED_EXEC_TAGS: frozenset[ExecTag] = TERMINAL_EXEC_TAGS - {ExecTag.STOPPED}


class ReviewTag(StrEnum):
    WAITING_EXEC = "WAITING_EXEC"
    PAUSED = "PAUSED"
    RUNNING = "RUNNING"
    PASS = "PASS"
    PASS_WITH_NOTES = "PASS_WITH_NOTES"
    NEEDS_FIX = "NEEDS_FIX"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_REVIEW_TAGS


TERMINAL_REVIEW_TAGS: frozenset[ReviewTag] = frozenset(
    {
        ReviewTag.PASS,
        ReviewTag.PASS_WITH_NOTES,
        ReviewTag.NEEDS_FIX,
        ReviewTag.SKIPPED,
        ReviewTag.ERROR,
    }
)


class FixTag(StrEnum):
    WAITING_REVIEW = "WAITING_REVIEW"
    PAUSED = "PAUSED"
    WAITING_HW = "WAITING_HW"
    RUNNING = "RUNNING"
    FIXED = "FIXED"
    REFUTED = "REFUTED"
    PARTIAL = "PARTIAL"
    NO_FIX_NEEDED = "NO_FIX_NEEDED"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_FIX_TAGS


TERMINAL_FIX_TAGS: frozenset[FixTag] = frozenset(
    {
        FixTag.FIXED,
        FixTag.REFUTED,
        FixTag.PARTIAL,
        FixTag.NO_FIX_NEEDED,
        FixTag.SKIPPED,
        FixTag.FAILED,
    }
)


class StopStatus(StrEnum):
    """Why the run stopped (kept distinct from what is deliverable)."""

    LOCAL_CONVERGENCE = "LOCAL_CONVERGENCE"
    BOUNDED_STOP = "BOUNDED_STOP"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


class Deliverability(StrEnum):
    """What can honestly be delivered from the run's frozen outputs."""

    CONVERGED = "CONVERGED"
    QUALIFIED_PARTIAL = "QUALIFIED_PARTIAL"
    INCUMBENT_FALLBACK = "INCUMBENT_FALLBACK"
    WITHHELD = "WITHHELD"


class StealTag(StrEnum):
    """Outcome of the optional `/steal` forensic follow-up that runs after a node's review/fix settles."""

    WAITING = "WAITING"
    PAUSED = "PAUSED"
    WAITING_HW = "WAITING_HW"
    RUNNING = "RUNNING"
    HARVESTED = "HARVESTED"  # found salvageable juice / transferable mechanisms
    RIND = "RIND"  # nothing salvageable; the outcome is a true dead end
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_STEAL_TAGS


TERMINAL_STEAL_TAGS: frozenset[StealTag] = frozenset(
    {StealTag.HARVESTED, StealTag.RIND, StealTag.SKIPPED, StealTag.ERROR}
)

DEFAULT_STEAL_ON: tuple[ExecTag, ...] = (ExecTag.PROCEED, ExecTag.KILL, ExecTag.ERROR)


class ProviderKind(StrEnum):
    CODEX = "codex"
    CLAUDE = "claude"
    AGY = "agy"
    COMMAND = "command"
    MOCK = "mock"


class PermissionMode(StrEnum):
    READ_ONLY = "read-only"
    PLAN = "plan"
    EDIT = "edit"
    AUTO = "auto"
    BYPASS = "bypass"


class EffortLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


@dataclass(frozen=True)
class FallbackTarget:
    """Caliber-matched failover peer target for quota exhaustion or rolling-window limits."""

    provider: ProviderKind
    model: str = ""
    effort: EffortLevel | None = None
    extra_args: tuple[str, ...] = ()
    binary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"provider": self.provider.value, "model": self.model}
        if self.effort is not None:
            out["effort"] = self.effort.value
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        if self.binary:
            out["binary"] = self.binary
        return out


@dataclass(frozen=True)
class FailoverConfig:
    """Automatic quota / rolling-window (e.g. 5h) failover & context handoff policy."""

    enabled: bool = True
    auto_peers: bool = True
    default_cooldown_s: float = 1800.0
    window_limit_cooldown_s: float = 18000.0
    proactive_rotate_after_s: float = 16200.0
    max_failovers_per_turn: int = 3
    failover_on_transient_exhausted: bool = True
    # "prefer": rank cross-family critics first, allow same-family only if no cross-family peer is healthy;
    # "strict": never fail a critic over onto the executor's model family;
    # "off": ignore family preference during critic failover (defense_audit still honors audit.defense_audit_enforce_family_disjoint).
    preserve_critic_family_disjoint: str = "prefer"
    sticky_lane_switch: bool = True
    handoff_tail_chars: int = 2500
    peers: dict[str, tuple[FallbackTarget, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "auto_peers": self.auto_peers,
            "default_cooldown_s": self.default_cooldown_s,
            "window_limit_cooldown_s": self.window_limit_cooldown_s,
            "proactive_rotate_after_s": self.proactive_rotate_after_s,
            "max_failovers_per_turn": self.max_failovers_per_turn,
            "failover_on_transient_exhausted": self.failover_on_transient_exhausted,
            "preserve_critic_family_disjoint": self.preserve_critic_family_disjoint,
            "sticky_lane_switch": self.sticky_lane_switch,
            "handoff_tail_chars": self.handoff_tail_chars,
            "peers": {k: [t.to_dict() for t in v] for k, v in self.peers.items()},
        }


@dataclass(frozen=True)
class RoleConfig:
    """Provider, model, effort, and isolation configuration for exec/review/fix roles."""

    provider: ProviderKind
    model: str = ""
    effort: EffortLevel = EffortLevel.XHIGH
    mode: PermissionMode = PermissionMode.BYPASS
    warm_resume: bool = True
    strict_mcp: bool = False
    disable_mcp_servers: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = ()
    binary: str | None = None
    max_retries: int = 1
    timeout_s: int = 1800
    skills: tuple[Path, ...] = ()  # role-specific skills preloaded on the role's first (cold) turn
    skill_names: tuple[str, ...] = ()
    lens_skills: tuple[Path, ...] = ()  # offered with descriptions; the agent reads only those that fit the node
    lens_names: tuple[str, ...] = ()
    fallbacks: tuple[FallbackTarget, ...] = ()  # explicit ordered failover peers for quota/5h-limit transitions

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "provider": self.provider.value,
            "model": self.model,
            "effort": self.effort.value,
            "mode": self.mode.value,
            "warm_resume": self.warm_resume,
            "strict_mcp": self.strict_mcp,
            "disable_mcp_servers": list(self.disable_mcp_servers),
            "extra_args": list(self.extra_args),
            "binary": self.binary,
            "max_retries": self.max_retries,
            "timeout_s": self.timeout_s,
            "skills": [str(p) for p in self.skills],
            "lens_skills": [str(p) for p in self.lens_skills],
        }
        if self.fallbacks:
            d["fallbacks"] = [fb.to_dict() for fb in self.fallbacks]
        return d


@dataclass(frozen=True)
class AuditPolicy:
    """Host-side deterministic audit rules executed before invoking the blind reviewer."""

    forbid_repo_edits: bool = True
    allow_git_paths: tuple[str, ...] = ()
    required_artifacts: tuple[str, ...] = ("verdict.json",)
    check_python_syntax: bool = True
    fail_closed_on_hard_invariants: bool = True
    verify_cmd: tuple[str, ...] = ()
    verify_timeout_s: int = 120
    require_review_anchors: bool = False
    enforce_capability_parity: bool = False
    defense_audit_on_kill: bool = False
    defense_audit_on_kill_cli: bool = False
    defense_audit_require_anchors: bool = True
    defense_audit_enforce_capability_parity: bool = True
    defense_audit_enforce_family_disjoint: bool = True
    defense_audit_strict_family_attestation: bool = False
    defense_calibration_path: Path | None = None
    defense_calibration_path_cli: bool = False
    defense_calibration_manifest_path: Path | None = None
    defense_witness_cmd: tuple[str, ...] = ()
    defense_witness_timeout_s: int = 60
    defense_monitor_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "forbid_repo_edits": self.forbid_repo_edits,
            "allow_git_paths": list(self.allow_git_paths),
            "required_artifacts": list(self.required_artifacts),
            "check_python_syntax": self.check_python_syntax,
            "fail_closed_on_hard_invariants": self.fail_closed_on_hard_invariants,
            "verify_cmd_configured": bool(self.verify_cmd),
            "verify_cmd_argc": len(self.verify_cmd),
            "verify_timeout_s": self.verify_timeout_s,
            "require_review_anchors": self.require_review_anchors,
            "enforce_capability_parity": self.enforce_capability_parity,
            "defense_audit_on_kill": self.defense_audit_on_kill,
            "defense_audit_on_kill_cli": self.defense_audit_on_kill_cli,
            "defense_audit_require_anchors": self.defense_audit_require_anchors,
            "defense_audit_enforce_capability_parity": self.defense_audit_enforce_capability_parity,
            "defense_audit_enforce_family_disjoint": self.defense_audit_enforce_family_disjoint,
            "defense_audit_strict_family_attestation": self.defense_audit_strict_family_attestation,
            "defense_calibration_path": (
                str(self.defense_calibration_path) if self.defense_calibration_path is not None else None
            ),
            "defense_calibration_path_cli": self.defense_calibration_path_cli,
            "defense_calibration_manifest_path": (
                str(self.defense_calibration_manifest_path)
                if self.defense_calibration_manifest_path is not None
                else None
            ),
            "defense_witness_cmd_configured": bool(self.defense_witness_cmd),
            "defense_witness_timeout_s": self.defense_witness_timeout_s,
            "defense_monitor_enabled": self.defense_monitor_enabled,
        }


VALID_FIX_RESET_SCOPES: frozenset[str] = frozenset({"semantic_only", "all"})


def validate_fix_reset_every(raw: Any, *, field_name: str = "concurrency.fix_reset_every") -> int:
    """Validate a clean-slate fix-reset cadence: null/0 (disabled) or positive integer >= 1."""
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise DagValidationError(f"{field_name} must be 0/null (disabled) or an integer >= 1, got {raw!r}")
    return raw


@dataclass(frozen=True)
class ConcurrencyConfig:
    """Bounded concurrency across mini-planners, executors, blind reviewers, and fixers."""

    max_plan: int = 3
    max_exec: int = 6
    max_review: int = 3
    max_fix: int = 2
    max_fix_rounds: int = 1
    recheck_after_fix: bool = True
    abort_on_plan_abort: bool = False
    # "declared": nodes wait for the reviews listed in their wait_review_of. "none": reviews never gate anything
    # (fully async); a later fix that flips a verdict only flags dependents with upstream_invalidated_by.
    review_gating: str = "declared"
    fresh_confirm_gates: bool = False
    # Clean-slate fix reset cadence (0 = disabled/warm-only; K >= 1 resets every K rounds per scope).
    fix_reset_every: int = 0
    # "semantic_only": fix_reset_every counts only blind-LLM semantic fix rounds; "all": counts all fix rounds jointly.
    fix_reset_scope: str = "semantic_only"
    # Separate clean-slate reset cadence for deterministic pre_audit-triggered fix rounds (0 = disabled).
    det_fix_reset_every: int = 3
    # Opt-in deterministic-first screening: skip blind LLM review on rc==0 failed pre_audit and route directly to FIX.
    short_circuit_failed_pre_audit: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "fix_reset_every",
            validate_fix_reset_every(self.fix_reset_every, field_name="concurrency.fix_reset_every"),
        )
        object.__setattr__(
            self,
            "det_fix_reset_every",
            validate_fix_reset_every(self.det_fix_reset_every, field_name="concurrency.det_fix_reset_every"),
        )
        if not isinstance(self.fix_reset_scope, str) or self.fix_reset_scope not in VALID_FIX_RESET_SCOPES:
            raise DagValidationError(
                f"concurrency.fix_reset_scope must be one of {sorted(VALID_FIX_RESET_SCOPES)}, "
                f"got {self.fix_reset_scope!r}"
            )
        if not isinstance(self.short_circuit_failed_pre_audit, bool):
            raise DagValidationError(
                "concurrency.short_circuit_failed_pre_audit must be a JSON boolean, "
                f"got {self.short_circuit_failed_pre_audit!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_plan": self.max_plan,
            "max_exec": self.max_exec,
            "max_review": self.max_review,
            "max_fix": self.max_fix,
            "max_fix_rounds": self.max_fix_rounds,
            "recheck_after_fix": self.recheck_after_fix,
            "abort_on_plan_abort": self.abort_on_plan_abort,
            "review_gating": self.review_gating,
            "fresh_confirm_gates": self.fresh_confirm_gates,
            "fix_reset_every": self.fix_reset_every,
            "fix_reset_scope": self.fix_reset_scope,
            "det_fix_reset_every": self.det_fix_reset_every,
            "short_circuit_failed_pre_audit": self.short_circuit_failed_pre_audit,
        }


@dataclass(frozen=True)
class NodeFixState:
    """Persisted per-node fix-reset and short-circuit counters for `--resume` and `WAITING_HW` idempotency."""

    semantic_fix_round: int = 0
    det_fix_round: int = 0
    reset_cycle: int = 0
    review_short_circuited: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> NodeFixState:
        """Backward-compatible deserialization defaulting missing fields on pre-change state files to 0 / False."""
        if not isinstance(data, Mapping):
            return cls()

        def _nonneg_int(key: str) -> int:
            raw = data.get(key, 0)
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
                return 0
            return raw

        return cls(
            semantic_fix_round=_nonneg_int("semantic_fix_round"),
            det_fix_round=_nonneg_int("det_fix_round"),
            reset_cycle=_nonneg_int("reset_cycle"),
            review_short_circuited=bool(
                data.get("review_short_circuited") or data.get("pre_audit_short_circuit") or False
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_fix_round": self.semantic_fix_round,
            "det_fix_round": self.det_fix_round,
            "reset_cycle": self.reset_cycle,
            "review_short_circuited": self.review_short_circuited,
        }


@dataclass(frozen=True)
class StealConfig:
    """Opt-in `/steal` follow-up: a forensic harvest pass per node after its review/fix cycle settles.

    Advisory only: it never changes exec beacons or gates downstream nodes.
    """

    enabled: bool = False
    disabled: bool = False  # explicit --no-steal takes precedence over node overrides
    on: tuple[ExecTag, ...] = DEFAULT_STEAL_ON
    template_file: Path | None = None
    create_tickets: bool = False
    max_concurrent: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "disabled": self.disabled,
            "on": [tag.value for tag in self.on],
            "template_file": str(self.template_file) if self.template_file is not None else None,
            "create_tickets": self.create_tickets,
            "max_concurrent": self.max_concurrent,
        }

@dataclass(frozen=True)
class HwParkConfig:
    """Default-on hardware submit-and-park policy: park agent turns while fast-worker jobs run."""

    enabled: bool = True
    park_profiles: tuple[str, ...] = DEFAULT_HW_PARK_PROFILES
    sync_threshold_s: float = 60.0
    auto_park_after_s: float = 45.0
    poll_s: float = 5.0
    max_wait_s: float = 14400.0
    max_park_cycles: int = 8
    log_tail_bytes: int = 4096
    base_fw_priority: int = 0
    allow_negative_fw_priority: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.base_fw_priority, bool) or not isinstance(self.base_fw_priority, int):
            raise ValueError(f"base_fw_priority must be an integer, got {self.base_fw_priority!r}")
        if not isinstance(self.allow_negative_fw_priority, bool):
            raise ValueError(
                f"allow_negative_fw_priority must be a boolean, got {self.allow_negative_fw_priority!r}"
            )
        if self.base_fw_priority < 0 and not self.allow_negative_fw_priority:
            raise ValueError("hw_park.base_fw_priority < 0 requires hw_park.allow_negative_fw_priority=true")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "park_profiles": list(self.park_profiles),
            "sync_threshold_s": self.sync_threshold_s,
            "auto_park_after_s": self.auto_park_after_s,
            "poll_s": self.poll_s,
            "max_wait_s": self.max_wait_s,
            "max_park_cycles": self.max_park_cycles,
            "log_tail_bytes": self.log_tail_bytes,
            "base_fw_priority": self.base_fw_priority,
            "allow_negative_fw_priority": self.allow_negative_fw_priority,
        }


@dataclass(frozen=True)
class TicketSyncConfig:
    """Native `tk` ticket synchronization policy for a DAG run."""

    enabled: bool = False
    tickets_dir: str = ".tickets"
    sync_status: bool = True
    sync_notes: bool = True
    auto_close: bool = False
    allow_agent_edits: bool = False
    redact_home_paths: bool = True

    @property
    def writes_enabled(self) -> bool:
        return self.enabled and (
            self.sync_status or self.sync_notes or self.auto_close or self.allow_agent_edits
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "tickets_dir": self.tickets_dir,
            "sync_status": self.sync_status,
            "sync_notes": self.sync_notes,
            "auto_close": self.auto_close,
            "allow_agent_edits": self.allow_agent_edits,
            "redact_home_paths": self.redact_home_paths,
            "writes_enabled": self.writes_enabled,
        }


@dataclass(frozen=True)
class ReuseBudgetConfig:
    """Declarative adaptive holdout REUSE budget & promotion cap policy."""

    max_promotions: int | None = None
    max_queries: int | None = None
    global_max_queries: int | None = None
    global_max_promotions: int | None = None
    n_items: int | None = None
    eps: float | None = None
    delta: float = 0.05
    sigma2: float | None = None
    protocol: str = "halt_on_k"
    bits_per_query: int = 1
    value_range: float = 2.0
    binary_paired: bool = False
    two_sided: bool | None = None
    continuous_scores: bool = False
    n_metrics: int = 1
    warn_ratio: float = 0.80

    @property
    def has_certified_params(self) -> bool:
        return self.n_items is not None or self.eps is not None

    def compute_certified_budget(self) -> Any:
        """Compute exact `CertifiedReuseBudget` when certified parameters are set, else `None`."""
        if not self.has_certified_params:
            return None
        if self.n_items is None or self.eps is None or self.max_promotions is None:
            raise DagValidationError(
                "Certified REUSE budget requires n_items, eps (min_margin), and max_promotions"
            )
        from .tournament import certified_reuse_budget

        return certified_reuse_budget(
            self.n_items,
            self.max_promotions,
            self.eps,
            alpha=self.delta,
            score_range=self.value_range,
            feedback_bits=self.bits_per_query,
            paired_variance=self.sigma2,
            protocol=self.protocol,
            mode="binary_paired_one_sided" if self.binary_paired else "general",
            two_sided=self.two_sided,
            continuous_scores=self.continuous_scores,
            n_metrics=self.n_metrics,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_promotions": self.max_promotions,
            "max_queries": self.max_queries,
            "global_max_queries": self.global_max_queries,
            "global_max_promotions": self.global_max_promotions,
            "n_items": self.n_items,
            "eps": self.eps,
            "delta": self.delta,
            "sigma2": self.sigma2,
            "protocol": self.protocol,
            "bits_per_query": self.bits_per_query,
            "value_range": self.value_range,
            "binary_paired": self.binary_paired,
            "two_sided": self.two_sided,
            "continuous_scores": self.continuous_scores,
            "n_metrics": self.n_metrics,
            "warn_ratio": self.warn_ratio,
        }


@dataclass(frozen=True)
class HoldoutVaultConfig:
    """Declarative sealed holdout vault & REUSE enforcement configuration (never holds raw key bytes)."""

    vault_dir: Path
    key_env: str | None = None
    key_file: Path | None = None
    partition: str = "holdout"
    reuse_budget: ReuseBudgetConfig | None = None
    fail_closed: bool = True

    @property
    def key_source(self) -> str:
        if self.key_env is not None:
            return f"env:{self.key_env}"
        if self.key_file is not None:
            return f"file:{self.key_file}"
        return "vault_default"

    def to_sanitized_dict(self, *, include_certified: bool = False) -> dict[str, Any]:
        """Return a sanitized metadata dict (guaranteed zero secret key values or plaintext payloads)."""
        out: dict[str, Any] = {
            "vault_dir": str(self.vault_dir),
            "key_source": self.key_source,
            "key_env": self.key_env,
            "key_file": str(self.key_file) if self.key_file is not None else None,
            "partition": self.partition,
            "fail_closed": self.fail_closed,
            "reuse_budget": self.reuse_budget.to_dict() if self.reuse_budget is not None else None,
        }
        if include_certified and self.reuse_budget is not None and self.reuse_budget.has_certified_params:
            out["certified_budget"] = self.reuse_budget.compute_certified_budget().to_dict()
        return out


@dataclass(frozen=True)
class NodeSpec:
    """Single DAG node executed inside its assigned lane."""

    id: str
    lane: str
    title: str
    prompt_file: Path | None = None
    prompt_text: str | None = None
    command: tuple[str, ...] = ()
    wave: int = 0
    priority: int = 10
    tickets: tuple[str, ...] = ()
    hard_deps: tuple[str, ...] = ()
    soft_deps: tuple[str, ...] = ()
    wait_review_of: tuple[str, ...] = ()
    plan_after: tuple[str, ...] = ()
    wait_plan_before_exec: bool = True
    timeout_s: int = 1800
    plan_enabled: bool = False
    review_enabled: bool = True
    fix_enabled: bool = True
    fresh_confirm: bool = False
    defense_audit_on_kill: bool | None = None  # None inherits AuditPolicy.defense_audit_on_kill
    steal_enabled: bool | None = None  # None inherits StealConfig.enabled
    verify_cmd: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    worktree: Path | None = None

    @property
    def all_deps(self) -> tuple[str, ...]:
        return self.hard_deps + self.soft_deps


@dataclass(frozen=True)
class LaneSpec:
    """Warm persistent execution lane carrying an ordered sequence of overlapping nodes."""

    id: str
    name: str
    nodes: tuple[str, ...]
    skills: tuple[Path, ...] = ()
    skill_names: tuple[str, ...] = ()
    # Filled only on per-role prompt views built by `prompts.lane_for_role`; manifests set lenses on roles.
    lens_skills: tuple[Path, ...] = ()
    lens_names: tuple[str, ...] = ()
    planner: RoleConfig | None = None
    executor: RoleConfig | None = None
    reviewer: RoleConfig | None = None
    fixer: RoleConfig | None = None
    stealer: RoleConfig | None = None
    fork_from: str | None = None  # saved executor briefing, shared read-only by sibling turns
    worktree: Path | None = None

    def exec_session_key(self, node_id: str) -> str:
        return f"exec:{node_id}" if self.fork_from else "exec"


@dataclass(frozen=True)
class DagSpec:
    """Validated, acyclic, lane-partitioned multi-agent DAG specification."""

    name: str
    repo_dir: Path
    run_dir: Path
    executor: RoleConfig
    reviewer: RoleConfig | None
    fixer: RoleConfig | None
    lanes: tuple[LaneSpec, ...]
    nodes: tuple[NodeSpec, ...]
    concurrency: ConcurrencyConfig
    audit: AuditPolicy
    planner: RoleConfig | None = None
    plan_path: Path | None = None
    planner_template_file: Path | None = None
    review_template_file: Path | None = None
    fixer_template_file: Path | None = None
    add_dirs: tuple[Path, ...] = ()
    source_path: Path | None = None
    stealer: RoleConfig | None = None
    steal: StealConfig = field(default_factory=StealConfig)
    default_stealer_skills: tuple[Path, ...] = ()
    survey: bool = False
    fix_with: str = "executor"  # "executor": the agent that did the work fixes it in its warm session; "fixer": independent
    watchdog: WatchdogConfig = field(default_factory=WatchdogConfig)
    hw_park: HwParkConfig = field(default_factory=HwParkConfig)
    failover: FailoverConfig = field(default_factory=FailoverConfig)
    tickets: TicketSyncConfig = field(default_factory=TicketSyncConfig)
    holdout_vault: HoldoutVaultConfig | None = None
    resolved_manifest_dict: dict[str, Any] | None = None

    @property
    def reuse_budget(self) -> ReuseBudgetConfig | None:
        return self.holdout_vault.reuse_budget if self.holdout_vault is not None else None

    @property
    def node_by_id(self) -> dict[str, NodeSpec]:
        return {n.id: n for n in self.nodes}

    @property
    def lane_by_id(self) -> dict[str, LaneSpec]:
        return {lane.id: lane for lane in self.lanes}

    @property
    def max_node_priority(self) -> int:
        return max((n.priority for n in self.nodes), default=0)

    def fast_worker_priority_for(
        self,
        node: NodeSpec | str,
        *,
        base_fw_priority: int | None = None,
        allow_negative: bool | None = None,
    ) -> int:
        """Map a DAG node's higher-is-more-urgent priority to fast-worker's lower-is-more-urgent -p."""
        target = self.node_by_id[node] if isinstance(node, str) else node
        eff_base = self.hw_park.base_fw_priority if base_fw_priority is None else base_fw_priority
        eff_allow_neg = self.hw_park.allow_negative_fw_priority if allow_negative is None else allow_negative
        return fast_worker_priority_for_node(
            target.priority,
            self.max_node_priority,
            base_fw_priority=eff_base,
            allow_negative=eff_allow_neg,
        )

    def effective_planner(self, lane: LaneSpec) -> RoleConfig | None:
        return lane.planner if lane.planner is not None else self.planner

    def uses_survey(self, lane: LaneSpec) -> bool:
        role = self.effective_executor(lane)
        return (self.survey and role.provider != ProviderKind.COMMAND
                and (role.provider, role.model) == (self.executor.provider, self.executor.model))

    def survey_lane(self) -> LaneSpec:
        nodes = self.node_by_id
        for lane in self.lanes:
            if self.uses_survey(lane) and any(not nodes[k].command for k in lane.nodes):
                return lane
        raise DagValidationError("A survey requires at least one agent task using the primary executor model")

    def effective_executor(self, lane: LaneSpec) -> RoleConfig:
        return lane.executor or self.executor

    def effective_reviewer(self, lane: LaneSpec) -> RoleConfig | None:
        return lane.reviewer if lane.reviewer is not None else self.reviewer

    def effective_fixer(self, lane: LaneSpec) -> RoleConfig | None:
        if self.fix_with == "executor":
            ex = self.effective_executor(lane)
            if ex.provider != ProviderKind.COMMAND:
                return ex
        return lane.fixer if lane.fixer is not None else self.fixer

    def fix_session_key(self, lane: LaneSpec) -> str:
        """Session a fix turn resumes: the lane's executor session (same agent that did the work) or a fixer session."""
        if self.fix_with == "executor" and self.effective_executor(lane).provider != ProviderKind.COMMAND:
            return "exec"
        return "fix"

    def effective_stealer(self, lane: LaneSpec) -> RoleConfig:
        """Steal role for a lane. Without a configured stealer, reuse this lane's executor provider/model at high
        effort (900 s cap) with the default steal skills, so `--steal` works without extra config."""
        if lane.stealer is not None:
            return lane.stealer
        if self.stealer is not None:
            return self.stealer
        ex = self.effective_executor(lane)
        return replace(
            ex,
            effort=EffortLevel.HIGH,
            timeout_s=min(ex.timeout_s, 900),
            skills=self.default_stealer_skills,
            skill_names=tuple(skill_display_name(p) for p in self.default_stealer_skills),
            lens_skills=(),
            lens_names=(),
        )

    def role_skill_paths(self, lane: LaneSpec) -> tuple[Path, ...]:
        """Every skill file any role in this lane may preload (used to grant provider read access)."""
        roles = (
            self.effective_planner(lane),
            self.effective_executor(lane),
            self.effective_reviewer(lane),
            self.effective_fixer(lane),
            self.effective_stealer(lane),
        )
        return tuple(dict.fromkeys(p for r in roles if r is not None for p in (*r.skills, *r.lens_skills)))

    def steal_enabled_for(self, node: NodeSpec) -> bool:
        return not self.steal.disabled and (node.steal_enabled if node.steal_enabled is not None else self.steal.enabled)

    def defense_audit_enabled_for(self, node: NodeSpec) -> bool:
        if node.defense_audit_on_kill is not None:
            return node.defense_audit_on_kill
        if isinstance(node.metadata, dict) and "defense_audit_on_kill" in node.metadata:
            raw = node.metadata["defense_audit_on_kill"]
            if raw is not None:
                if not isinstance(raw, bool):
                    raise DagValidationError(f"Node {node.id!r}: metadata.defense_audit_on_kill must be a bool")
                return raw
        return self.audit.defense_audit_on_kill

    def cold_start_savings(self) -> dict[str, int]:
        """Potential session continuations, excluding commands and forks. Cache hits are unknown."""
        def continuations(role: RoleConfig | None, count: int) -> int:
            if role is None or not role.warm_resume or role.provider == ProviderKind.COMMAND:
                return 0
            return max(0, count - 1)

        by_id = self.node_by_id
        execution = planning = review = 0
        for lane in self.lanes:
            nodes = [by_id[nid] for nid in lane.nodes]
            if not lane.fork_from and not self.uses_survey(lane):
                execution += continuations(self.effective_executor(lane), sum(not n.command for n in nodes))
            planning += continuations(self.effective_planner(lane), sum(n.plan_enabled for n in nodes))
            review += continuations(self.effective_reviewer(lane), sum(n.review_enabled for n in nodes))
        return {
            "nodes": len(self.nodes),
            "lanes": len(self.lanes),
            "exec_cold_starts_saved": execution,
            "plan_cold_starts_saved": planning,
            "review_cold_starts_saved": review,
        }


@dataclass(frozen=True)
class PlanVerdict:
    """Structured outcome parsed from a read-only deep-plan mini-planner."""

    node_id: str
    verdict: PlanTag
    summary: str
    exact_seams: tuple[str, ...] = ()
    kill_list_hits: tuple[str, ...] = ()
    negative_controls: tuple[str, ...] = ()
    abort_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    """Structured outcome parsed from a node's verdict.json."""

    node_id: str
    tag: ExecTag
    summary: str
    hard_invariants_ok: bool | None = None
    negative_controls_passed: bool | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    kill_reason: str | None = None
    forfeit_diagnosis: str | None = None
    ticket_note: str | None = None
    ticket_updates_suggested: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewVerdict:
    """Structured outcome parsed from the blind reviewer's final JSON block."""

    node_id: str
    verdict: ReviewTag
    summary: str
    recommended_beacon_tag: ExecTag | None = None
    critical_errors: tuple[str, ...] = ()
    major_gaps: tuple[str, ...] = ()
    minor_gaps: tuple[str, ...] = ()
    p0_blockers: tuple[str, ...] = ()
    p1_findings: tuple[str, ...] = ()
    inspection_anchors: tuple[str, ...] = ()
    refutation_verdicts: tuple[dict[str, Any], ...] = ()
    rerun_required: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FixVerdict:
    """Structured outcome parsed from the hindsight-safe fixer's fix.json."""

    node_id: str
    status: FixTag
    summary: str
    addressed_errors: tuple[str, ...] = ()
    refutations: tuple[dict[str, Any], ...] = ()
    accepted_p1_tradeoffs: tuple[str, ...] = ()
    rerun_executed: bool = False
    new_verdict_tag: ExecTag | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StealVerdict:
    """Structured outcome parsed from the `/steal` follow-up's steal.json."""

    node_id: str
    verdict: StealTag
    summary: str
    juice: tuple[Any, ...] = ()
    rind: tuple[Any, ...] = ()
    proposed_tickets: tuple[Any, ...] = ()
    created_tickets: tuple[str, ...] = ()
    registry_writebacks: tuple[Any, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)


def validate_safe_id(raw: Any, kind: str) -> str:
    if not isinstance(raw, str) or not SAFE_ID_RE.fullmatch(raw) or ".." in raw:
        raise DagValidationError(
            f"Invalid {kind} id {raw!r}: must match {SAFE_ID_RE.pattern} and contain no '..'"
        )
    key = raw.casefold()
    if kind == "lane" and (key in {"all", "detach"} or key.startswith("immediate_") or key.endswith((".beacon", ".beacon.json"))):
        raise DagValidationError(f"Reserved pause control name for lane {raw!r}")
    if kind == "node" and (
        key in {"beacons", "lanes", "history", "transcripts", "defense_audits", "runner.lock", "runner.pid", "events.jsonl",
                "git_baseline.json", "lane_sessions.json", "status.md", "dag_manifest.snapshot.json",
                "empty_mcp.json", "steal_index.md", "worker_jobs.json", "state.md",
                "board.jsonl", "board_cursors.json", "board.lock",
                "ticket_sync_ledger.json", "dag.json", "prompts", "from_tickets.resolved.json",
                "experiments.jsonl", "experiments.lock", "lineage.md", "lineage.json"}
        or key.endswith((".plan", ".review", ".recheck", ".confirm", ".fix", ".steal", ".defense", ".override"))
    ):
        raise DagValidationError(f"Reserved control name for node {raw!r}")
    return raw


def _resolve_path(raw: str | Path, *, base_dir: Path, repo_dir: Path) -> Path:
    expanded = os.path.expandvars(str(raw))
    if expanded.startswith("~/"):
        p = Path.home() / expanded[2:]
    else:
        p = Path(expanded)
    if p.is_absolute():
        return p.resolve()
    cand_base = (base_dir / p).resolve()
    if cand_base.exists():
        return cand_base
    return (repo_dir / p).resolve()


# Defaults when a role omits the key (resolved best-effort; missing ones are skipped; an explicit [] disables).
# "skills" are always preloaded on the role's cold turn; "lens_skills" are offered with their descriptions and the
# agent reads only the ones that fit the node in front of it.
DEFAULT_ROLE_SKILLS: dict[str, tuple[str, ...]] = {
    "stealer": ("steal", "apple-silicon-ml-optimizer", "frontier-ml-architect", "frontier-math-prover"),
}
DEFAULT_ROLE_LENSES: dict[str, tuple[str, ...]] = {
    "reviewer": ("semi-formal-code-review", "semi-formal-architecture-review", "etl-workflow", "greybeard"),
}
SKILL_SEARCH_SUBDIRS: tuple[str, ...] = (".agents/skills", ".claude/skills", ".codex/skills")


def skill_display_name(path: Path) -> str:
    return path.parent.name if path.name == "SKILL.md" else path.stem


def resolve_skill_ref(
    ref: str | Path, *, base_dir: Path, repo_dir: Path, extra_roots: tuple[Path, ...] = ()
) -> Path | None:
    """Resolve a skill path, or a bare skill name searched in FAST_AGENT_SKILL_PATH, the manifest's
    `skill_dirs`, the repo's `.agents/skills`, and the user's agent skill dirs under $HOME."""
    raw = str(ref).strip()
    if not raw:
        return None
    if "/" in raw or raw.endswith(".md") or raw.startswith(("$", "~")):
        p = _resolve_path(raw, base_dir=base_dir, repo_dir=repo_dir)
        return p / "SKILL.md" if p.is_dir() else p
    roots = [Path(x) for x in os.environ.get("FAST_AGENT_SKILL_PATH", "").split(os.pathsep) if x]
    roots.extend(extra_roots)
    roots.append(repo_dir / ".agents" / "skills")
    roots.extend(Path.home() / sub for sub in SKILL_SEARCH_SUBDIRS)
    for root in roots:
        cand = root / raw / "SKILL.md"
        if cand.is_file():
            return cand.resolve()
    return None


def resolve_skill_list(
    refs: Any,
    *,
    owner: str,
    base_dir: Path,
    repo_dir: Path,
    strict: bool,
    extra_roots: tuple[Path, ...] = (),
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Resolve skill refs; strict raises on a missing skill, otherwise missing ones are skipped."""
    if isinstance(refs, (str, Path)):
        refs = [refs]
    paths: list[Path] = []
    for ref in refs or ():
        p = resolve_skill_ref(ref, base_dir=base_dir, repo_dir=repo_dir, extra_roots=extra_roots)
        if p is None or not p.is_file():
            if strict:
                raise DagValidationError(f"{owner}: skill file does not exist: {ref} (checked paths and skill dirs)")
            if p is None:
                continue
        if p not in paths:
            paths.append(p)
    return tuple(paths), tuple(skill_display_name(p) for p in paths)


def _strings(settings: dict[str, Any], name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Never split a scalar into paths, arguments or dependency IDs."""
    values = settings.get(name, default)
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, (str, Path)) for v in values):
        raise DagValidationError(f"{name} must be an array of strings")
    return tuple(map(str, values))


def _flag(settings: dict[str, Any], name: str, default: bool) -> bool:
    """Only JSON booleans can grant permissions or change execution policy."""
    value = settings.get(name, default)
    if not isinstance(value, bool):
        raise DagValidationError(f"{name} must be a JSON boolean")
    return value


def _parse_fallback_targets(raw: Any, *, owner: str) -> tuple[FallbackTarget, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise DagValidationError(f"{owner}: must be a JSON list of fallback target objects")
    out: list[FallbackTarget] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise DagValidationError(f"{owner}[{idx}]: must be a JSON object")
        prov_raw = item.get("provider") or item.get("tool")
        if not prov_raw:
            raise DagValidationError(f"{owner}[{idx}]: requires 'provider' (codex|claude|agy|mock)")
        try:
            provider = ProviderKind(str(prov_raw).strip().lower())
        except ValueError as exc:
            raise DagValidationError(f"{owner}[{idx}]: unsupported provider {prov_raw!r}") from exc
        if provider == ProviderKind.COMMAND:
            raise DagValidationError(f"{owner}[{idx}]: command provider cannot be used as an LLM failover target")
        effort: EffortLevel | None = None
        if item.get("effort") is not None:
            try:
                effort = EffortLevel(str(item["effort"]).strip().lower())
            except ValueError as exc:
                raise DagValidationError(f"{owner}[{idx}]: unsupported effort {item.get('effort')!r}") from exc
        out.append(
            FallbackTarget(
                provider=provider,
                model=str(item.get("model", "")).strip(),
                effort=effort,
                extra_args=_strings(item, "extra_args"),
                binary=str(item["binary"]).strip() if item.get("binary") else None,
            )
        )
    return tuple(out)


def _parse_failover_config(raw: Any) -> FailoverConfig:
    if raw is None:
        return FailoverConfig()
    if isinstance(raw, bool):
        return FailoverConfig(enabled=raw)
    if not isinstance(raw, dict):
        raise DagValidationError("'failover' must be a boolean or JSON object")
    for num_k in (
        "default_cooldown_s",
        "window_limit_cooldown_s",
        "proactive_rotate_after_s",
        "max_failovers_per_turn",
        "handoff_tail_chars",
    ):
        if num_k in raw and isinstance(raw[num_k], bool):
            raise DagValidationError(f"failover.{num_k} cannot be a boolean")
    try:
        default_cooldown_s = float(raw.get("default_cooldown_s", 1800.0))
        window_limit_cooldown_s = float(raw.get("window_limit_cooldown_s", 18000.0))
        proactive_rotate_after_s = float(raw.get("proactive_rotate_after_s", 16200.0))
        max_failovers_per_turn = int(raw.get("max_failovers_per_turn", 3))
        handoff_tail_chars = int(raw.get("handoff_tail_chars", 2500))
    except (TypeError, ValueError) as exc:
        raise DagValidationError(f"Invalid numeric field in 'failover': {exc}") from exc
    if (
        not all(math.isfinite(x) for x in (default_cooldown_s, window_limit_cooldown_s, proactive_rotate_after_s))
        or default_cooldown_s <= 0
        or window_limit_cooldown_s <= 0
        or proactive_rotate_after_s < 0
        or max_failovers_per_turn < 0
        or handoff_tail_chars < 0
    ):
        raise DagValidationError(
            "failover timings must be finite (cooldowns > 0, proactive_rotate_after_s/max_failovers_per_turn/handoff_tail_chars >= 0)"
        )
    disjoint_mode = str(raw.get("preserve_critic_family_disjoint", "prefer")).strip().lower()
    if disjoint_mode not in {"prefer", "strict", "off"}:
        raise DagValidationError(
            f"failover.preserve_critic_family_disjoint must be 'prefer', 'strict', or 'off', got {disjoint_mode!r}"
        )
    peers_raw = raw.get("peers") or {}
    if not isinstance(peers_raw, dict):
        raise DagValidationError("'failover.peers' must be a JSON object mapping tier/profile names to fallback lists")
    peers: dict[str, tuple[FallbackTarget, ...]] = {}
    for k, v in peers_raw.items():
        key = str(k).strip().lower()
        if not key:
            raise DagValidationError("failover.peers keys must be non-empty strings")
        peers[key] = _parse_fallback_targets(v, owner=f"failover.peers.{key}")
    return FailoverConfig(
        enabled=_flag(raw, "enabled", True),
        auto_peers=_flag(raw, "auto_peers", True),
        default_cooldown_s=default_cooldown_s,
        window_limit_cooldown_s=window_limit_cooldown_s,
        proactive_rotate_after_s=proactive_rotate_after_s,
        max_failovers_per_turn=max_failovers_per_turn,
        failover_on_transient_exhausted=_flag(raw, "failover_on_transient_exhausted", True),
        preserve_critic_family_disjoint=disjoint_mode,
        sticky_lane_switch=_flag(raw, "sticky_lane_switch", True),
        handoff_tail_chars=handoff_tail_chars,
        peers=peers,
    )


def _parse_role(
    raw: dict[str, Any] | None,
    *,
    role_name: str,
    default_mode: PermissionMode,
    default_effort: EffortLevel,
    default_timeout_s: int,
    base_dir: Path | None = None,
    repo_dir: Path | None = None,
    check_files: bool = True,
    inherit: RoleConfig | None = None,
    skill_dirs: tuple[Path, ...] = (),
) -> RoleConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise DagValidationError(f"Role {role_name!r} must be a JSON object")
    prov_raw = raw.get("provider") or raw.get("tool")
    if not prov_raw:
        raise DagValidationError(f"Role {role_name!r} requires 'provider' (codex|claude|command|mock)")
    try:
        provider = ProviderKind(str(prov_raw).strip().lower())
    except ValueError as exc:
        raise DagValidationError(f"Role {role_name!r}: unsupported provider {prov_raw!r}") from exc
    try:
        effort = EffortLevel(str(raw.get("effort", default_effort.value)).strip().lower())
    except ValueError as exc:
        raise DagValidationError(f"Role {role_name!r}: unsupported effort {raw.get('effort')!r}") from exc
    try:
        mode = PermissionMode(str(raw.get("mode", default_mode.value)).strip().lower())
    except ValueError as exc:
        raise DagValidationError(f"Role {role_name!r}: unsupported mode {raw.get('mode')!r}") from exc
    timeout_s = int(raw.get("timeout_s", default_timeout_s))
    max_retries = int(raw.get("max_retries", 1))
    if timeout_s <= 0:
        raise DagValidationError(f"Role {role_name!r}: timeout_s must be > 0, got {timeout_s}")
    if max_retries < 0:
        raise DagValidationError(f"Role {role_name!r}: max_retries must be >= 0, got {max_retries}")
    sk_base = base_dir or Path.cwd()
    sk_repo = repo_dir or sk_base
    base_role = role_name.rsplit(".", 1)[-1]

    def _skill_set(key: str, defaults: dict[str, tuple[str, ...]], inherited: tuple[tuple[Path, ...], tuple[str, ...]] | None):
        if key in raw:
            return resolve_skill_list(
                raw.get(key),
                owner=f"Role {role_name!r} {key}",
                base_dir=sk_base,
                repo_dir=sk_repo,
                strict=check_files,
                extra_roots=skill_dirs,
            )
        if inherited is not None:
            return inherited
        return resolve_skill_list(
            defaults.get(base_role, ()),
            owner=f"Role {role_name!r} {key}",
            base_dir=sk_base,
            repo_dir=sk_repo,
            strict=False,
            extra_roots=skill_dirs,
        )

    skills = _skill_set("skills", DEFAULT_ROLE_SKILLS, (inherit.skills, inherit.skill_names) if inherit else None)
    lenses = _skill_set("lens_skills", DEFAULT_ROLE_LENSES, (inherit.lens_skills, inherit.lens_names) if inherit else None)
    # A skill that is always preloaded need not also be offered as a lens.
    lens_pairs = [(p, n) for p, n in zip(*lenses) if p not in skills[0]]
    fallbacks = (
        _parse_fallback_targets(raw.get("fallbacks"), owner=f"Role {role_name!r} fallbacks")
        if "fallbacks" in raw
        else (inherit.fallbacks if inherit is not None else ())
    )
    return RoleConfig(
        provider=provider,
        model=str(raw.get("model", "")),
        effort=effort,
        mode=mode,
        warm_resume=_flag(raw, "warm_resume", True),
        strict_mcp=_flag(raw, "strict_mcp", provider == ProviderKind.CLAUDE),
        disable_mcp_servers=_strings(raw, "disable_mcp_servers"),
        extra_args=_strings(raw, "extra_args"),
        binary=str(raw["binary"]) if raw.get("binary") else None,
        max_retries=max_retries,
        timeout_s=timeout_s,
        skills=skills[0],
        skill_names=skills[1],
        lens_skills=tuple(p for p, _ in lens_pairs),
        lens_names=tuple(n for _, n in lens_pairs),
        fallbacks=fallbacks,
    )


def _parse_steal_config(raw: Any, *, base_dir: Path, repo_dir: Path, check_files: bool) -> StealConfig:
    if raw is None:
        return StealConfig()
    if isinstance(raw, bool):
        return StealConfig(enabled=raw)
    if not isinstance(raw, dict):
        raise DagValidationError("'steal' must be a boolean or JSON object")
    on_raw = _strings(raw, "on", tuple(t.value for t in DEFAULT_STEAL_ON))
    on: list[ExecTag] = []
    for t in on_raw:
        try:
            tag = ExecTag(str(t).strip().upper())
        except ValueError as exc:
            raise DagValidationError(f"steal.on: unknown exec tag {t!r}") from exc
        if not tag.is_terminal:
            raise DagValidationError(f"steal.on: {tag.value} is not a terminal exec tag")
        on.append(tag)
    template = (
        _resolve_path(raw["template_file"], base_dir=base_dir, repo_dir=repo_dir) if raw.get("template_file") else None
    )
    if check_files:
        if template is not None and not template.is_file():
            raise DagValidationError(f"steal.template_file does not exist: {template}")
    max_conc = int(raw.get("max_concurrent", 2))
    if max_conc <= 0:
        raise DagValidationError("steal.max_concurrent must be > 0")
    return StealConfig(
        enabled=_flag(raw, "enabled", True),
        on=tuple(on),
        template_file=template,
        create_tickets=_flag(raw, "create_tickets", False),
        max_concurrent=max_conc,
    )


_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HOLDOUT_FORBIDDEN_RAW_KEYS = frozenset({"secret_key", "key", "hmac_key", "raw_key", "vault_key", "secret"})
_VALID_VAULT_PARTITIONS = frozenset({"holdout", "reserve"})
_VALID_REUSE_PROTOCOLS = frozenset({"halt_on_k", "continue_after_k"})
_REUSE_BUDGET_KEYS = frozenset(
    {
        "max_promotions",
        "max_queries",
        "global_max_queries",
        "global_max_promotions",
        "n_items",
        "eps",
        "min_margin",
        "delta",
        "alpha",
        "sigma2",
        "paired_variance",
        "protocol",
        "bits_per_query",
        "feedback_bits",
        "value_range",
        "score_range",
        "binary_paired",
        "mode",
        "two_sided",
        "continuous_scores",
        "n_metrics",
        "warn_ratio",
        "warn_fraction",
    }
)
_HOLDOUT_VAULT_KEYS = frozenset({"vault_dir", "key_env", "key_file", "partition", "fail_closed", "reuse_budget"}) | _REUSE_BUDGET_KEYS


def _strict_opt_int(raw: dict[str, Any], key: str, *, min_val: int = 1, owner: str) -> int | None:
    if key not in raw or raw[key] is None:
        return None
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise DagValidationError(f"{owner}.{key} must be a non-bool integer >= {min_val}, got {val!r}")
    return val


def _strict_opt_float(raw: dict[str, Any], key: str, *, owner: str) -> float | None:
    if key not in raw or raw[key] is None:
        return None
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DagValidationError(f"{owner}.{key} must be a finite number (not bool), got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise DagValidationError(f"{owner}.{key} must be finite (no NaN/Inf), got {val!r}")
    return fval


def _resolve_no_symlink_path(
    raw: Any,
    *,
    base_dir: Path,
    repo_dir: Path,
    label: str,
    fallback_to_repo: bool = False,
) -> Path:
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise DagValidationError(f"{label} must be a non-empty path string")
    expanded = os.path.expandvars(str(raw).strip())
    if expanded.startswith("~/"):
        p = Path.home() / expanded[2:]
    else:
        p = Path(expanded)
    if p.is_absolute():
        cand = p
    else:
        cand_base = base_dir / p
        if fallback_to_repo and not cand_base.exists() and not cand_base.is_symlink():
            cand_repo = repo_dir / p
            cand = cand_repo if (cand_repo.exists() or cand_repo.is_symlink()) else cand_base
        else:
            cand = cand_base
    from .tournament import assert_no_symlink_components

    try:
        return assert_no_symlink_components(cand, label=label)
    except ValueError as exc:
        raise DagValidationError(str(exc)) from exc


def _same_typed_value(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b  # noqa: E721


def _resolve_aliased_value(raw: dict[str, Any], primary: str, alias: str, *, owner: str) -> Any:
    has_p = primary in raw and raw[primary] is not None
    has_a = alias in raw and raw[alias] is not None
    if has_p and has_a and not _same_typed_value(raw[primary], raw[alias]):
        raise DagValidationError(f"{owner}: conflicting values for {primary!r} and alias {alias!r}")
    if has_p:
        return raw[primary]
    if has_a:
        return raw[alias]
    return None


def _parse_reuse_budget_config(raw: Any, *, owner: str = "reuse_budget") -> ReuseBudgetConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise DagValidationError(f"'{owner}' must be a JSON object")
    unknown = sorted(set(raw.keys()) - _REUSE_BUDGET_KEYS)
    if unknown:
        raise DagValidationError(f"{owner}: unknown key(s): {', '.join(unknown)}")
    if not raw:
        return None

    protocol_raw = raw.get("protocol", "halt_on_k")
    if not isinstance(protocol_raw, str) or protocol_raw.strip() not in _VALID_REUSE_PROTOCOLS:
        raise DagValidationError(
            f"{owner}.protocol must be one of {sorted(_VALID_REUSE_PROTOCOLS)}, got {protocol_raw!r}"
        )
    protocol = protocol_raw.strip()

    promo_min = 0 if protocol == "continue_after_k" else 1
    max_promotions = _strict_opt_int(raw, "max_promotions", min_val=promo_min, owner=owner)
    max_queries = _strict_opt_int(raw, "max_queries", min_val=1, owner=owner)
    global_max_queries = _strict_opt_int(raw, "global_max_queries", min_val=1, owner=owner)
    global_max_promotions = _strict_opt_int(raw, "global_max_promotions", min_val=promo_min, owner=owner)
    n_items = _strict_opt_int(raw, "n_items", min_val=1, owner=owner)

    eps_val = _resolve_aliased_value(raw, "eps", "min_margin", owner=owner)
    eps = _strict_opt_float({"eps": eps_val}, "eps", owner=owner) if eps_val is not None else None
    delta_val = _resolve_aliased_value(raw, "delta", "alpha", owner=owner)
    delta = _strict_opt_float({"delta": delta_val}, "delta", owner=owner) if delta_val is not None else 0.05
    assert delta is not None
    if delta <= 0.0 or delta >= 1.0:
        raise DagValidationError(f"{owner}.delta must be strictly in (0, 1), got {delta!r}")

    sigma2_val = _resolve_aliased_value(raw, "sigma2", "paired_variance", owner=owner)
    sigma2 = _strict_opt_float({"sigma2": sigma2_val}, "sigma2", owner=owner) if sigma2_val is not None else None

    bits_val = _resolve_aliased_value(raw, "bits_per_query", "feedback_bits", owner=owner)
    bits_per_query = (
        _strict_opt_int({"bits_per_query": bits_val}, "bits_per_query", min_val=1, owner=owner)
        if bits_val is not None
        else 1
    )
    assert bits_per_query is not None

    range_val = _resolve_aliased_value(raw, "value_range", "score_range", owner=owner)
    value_range = (
        _strict_opt_float({"value_range": range_val}, "value_range", owner=owner) if range_val is not None else 2.0
    )
    assert value_range is not None
    if value_range <= 0.0:
        raise DagValidationError(f"{owner}.value_range must be positive, got {value_range!r}")

    mode_raw = raw.get("mode")
    if mode_raw is not None and (not isinstance(mode_raw, str) or mode_raw not in {"general", "binary_paired_one_sided"}):
        raise DagValidationError(f"{owner}.mode must be 'general' or 'binary_paired_one_sided', got {mode_raw!r}")
    has_bp = "binary_paired" in raw and raw["binary_paired"] is not None
    if has_bp and not isinstance(raw["binary_paired"], bool):
        raise DagValidationError(f"{owner}.binary_paired must be a JSON boolean")
    if has_bp and mode_raw is not None:
        if bool(raw["binary_paired"]) != (mode_raw == "binary_paired_one_sided"):
            raise DagValidationError(f"{owner}: conflicting binary_paired={raw['binary_paired']!r} and mode={mode_raw!r}")
    binary_paired = bool(raw["binary_paired"]) if has_bp else (mode_raw == "binary_paired_one_sided")

    two_sided_raw = raw.get("two_sided")
    if two_sided_raw is not None and not isinstance(two_sided_raw, bool):
        raise DagValidationError(f"{owner}.two_sided must be a JSON boolean or null")
    continuous_scores = _flag(raw, "continuous_scores", False)
    n_metrics_val = _strict_opt_int(raw, "n_metrics", min_val=1, owner=owner)
    n_metrics = n_metrics_val if n_metrics_val is not None else 1

    warn_val = _resolve_aliased_value(raw, "warn_ratio", "warn_fraction", owner=owner)
    warn_ratio = (
        _strict_opt_float({"warn_ratio": warn_val}, "warn_ratio", owner=owner) if warn_val is not None else 0.80
    )
    assert warn_ratio is not None
    if warn_ratio <= 0.0 or warn_ratio > 1.0:
        raise DagValidationError(f"{owner}.warn_ratio must be in (0, 1], got {warn_ratio!r}")

    cfg = ReuseBudgetConfig(
        max_promotions=max_promotions,
        max_queries=max_queries,
        global_max_queries=global_max_queries,
        global_max_promotions=global_max_promotions,
        n_items=n_items,
        eps=eps,
        delta=delta,
        sigma2=sigma2,
        protocol=protocol,
        bits_per_query=bits_per_query,
        value_range=value_range,
        binary_paired=binary_paired,
        two_sided=two_sided_raw,
        continuous_scores=continuous_scores,
        n_metrics=n_metrics,
        warn_ratio=warn_ratio,
    )
    # Any certified-only parameter requires the full certified triple (n_items, eps, max_promotions).
    has_any_certified = (
        n_items is not None
        or eps is not None
        or sigma2 is not None
        or binary_paired
        or bits_per_query != 1
        or two_sided_raw is not None
        or continuous_scores
        or n_metrics != 1
    )
    if has_any_certified:
        if n_items is None or eps is None or max_promotions is None:
            raise DagValidationError(
                f"{owner}: certified REUSE parameters require n_items, eps (min_margin), and max_promotions"
            )
        try:
            cfg.compute_certified_budget()
        except (ValueError, OverflowError) as exc:
            raise DagValidationError(f"{owner}: invalid certified REUSE parameters: {exc}") from exc
    return cfg


def _parse_holdout_vault_config(
    raw_vault: Any,
    raw_top_budget: Any,
    *,
    base_dir: Path,
    repo_dir: Path,
    run_dir: Path,
    add_dirs: tuple[Path, ...],
    check_files: bool,
) -> HoldoutVaultConfig | None:
    if raw_vault is None:
        if raw_top_budget is not None:
            raise DagValidationError("Top-level 'reuse_budget' requires a 'holdout_vault' configuration")
        return None
    if not isinstance(raw_vault, dict):
        raise DagValidationError("'holdout_vault' must be a JSON object")
    for bad_k in sorted(_HOLDOUT_FORBIDDEN_RAW_KEYS & set(raw_vault.keys())):
        raise DagValidationError(
            f"holdout_vault.{bad_k} is forbidden: NEVER store raw vault keys in manifests; use 'key_env' or 'key_file'"
        )
    unknown = sorted(set(raw_vault.keys()) - _HOLDOUT_VAULT_KEYS)
    if unknown:
        raise DagValidationError(f"holdout_vault: unknown key(s): {', '.join(unknown)}")
    if "vault_dir" not in raw_vault or raw_vault["vault_dir"] is None:
        raise DagValidationError("holdout_vault requires 'vault_dir'")
    vault_dir = _resolve_no_symlink_path(
        raw_vault["vault_dir"],
        base_dir=base_dir,
        repo_dir=repo_dir,
        label="holdout_vault.vault_dir",
        fallback_to_repo=False,
    )
    if repo_dir.is_relative_to(vault_dir) or vault_dir.is_relative_to(repo_dir):
        raise DagValidationError("holdout_vault.vault_dir must not overlap repo_dir")
    if run_dir.is_relative_to(vault_dir) or vault_dir.is_relative_to(run_dir):
        raise DagValidationError("holdout_vault.vault_dir must not overlap run_dir")
    for ad in add_dirs:
        ad_res = ad.resolve()
        if vault_dir.is_relative_to(ad_res) or ad_res.is_relative_to(vault_dir):
            raise DagValidationError(
                f"holdout_vault.vault_dir ({vault_dir}) must stay outside agent add_dirs ({ad})"
            )
    if vault_dir.exists() and not vault_dir.is_dir():
        raise DagValidationError(f"holdout_vault.vault_dir is not a directory: {vault_dir}")
    if check_files and not vault_dir.is_dir():
        raise DagValidationError(f"holdout_vault.vault_dir does not exist: {vault_dir}")

    key_env_raw = raw_vault.get("key_env")
    key_env: str | None = None
    if key_env_raw is not None:
        if not isinstance(key_env_raw, str) or not _ENV_VAR_NAME_RE.fullmatch(key_env_raw.strip()):
            raise DagValidationError(
                f"holdout_vault.key_env must be a valid environment variable name, got {key_env_raw!r}"
            )
        key_env = key_env_raw.strip()

    key_file_raw = raw_vault.get("key_file")
    key_file: Path | None = None
    if key_file_raw is not None:
        key_file = _resolve_no_symlink_path(
            key_file_raw,
            base_dir=base_dir,
            repo_dir=repo_dir,
            label="holdout_vault.key_file",
            fallback_to_repo=False,
        )
        if key_file.is_relative_to(repo_dir) or repo_dir.is_relative_to(key_file):
            raise DagValidationError("holdout_vault.key_file must stay outside repo_dir")
        if key_file.is_relative_to(run_dir) or run_dir.is_relative_to(key_file):
            raise DagValidationError("holdout_vault.key_file must stay outside run_dir")
        for ad in add_dirs:
            ad_res = ad.resolve()
            if key_file.is_relative_to(ad_res) or ad_res.is_relative_to(key_file):
                raise DagValidationError(
                    f"holdout_vault.key_file ({key_file}) must stay outside agent add_dirs ({ad})"
                )
        if key_file.exists() and not key_file.is_file():
            raise DagValidationError(f"holdout_vault.key_file is not a regular file: {key_file}")
        if check_files and not key_file.is_file():
            raise DagValidationError(f"holdout_vault.key_file does not exist: {key_file}")

    if key_env is not None and key_file is not None:
        raise DagValidationError("Specify at most one of holdout_vault.key_env or holdout_vault.key_file")

    part_raw = raw_vault.get("partition", "holdout")
    if not isinstance(part_raw, str) or part_raw.strip() not in _VALID_VAULT_PARTITIONS:
        raise DagValidationError(
            f"holdout_vault.partition must be one of {sorted(_VALID_VAULT_PARTITIONS)}, got {part_raw!r}"
        )
    partition = part_raw.strip()
    fail_closed = _flag(raw_vault, "fail_closed", True)

    # Combine nested holdout_vault.reuse_budget, inline reuse_budget keys, and optional top-level reuse_budget.
    merged_rb: dict[str, Any] = {}
    sources: list[tuple[str, dict[str, Any]]] = []
    if raw_top_budget is not None:
        if not isinstance(raw_top_budget, dict):
            raise DagValidationError("'reuse_budget' must be a JSON object")
        sources.append(("reuse_budget", raw_top_budget))
    nested_rb = raw_vault.get("reuse_budget")
    if nested_rb is not None:
        if not isinstance(nested_rb, dict):
            raise DagValidationError("'holdout_vault.reuse_budget' must be a JSON object")
        sources.append(("holdout_vault.reuse_budget", nested_rb))
    inline_rb = {k: raw_vault[k] for k in _REUSE_BUDGET_KEYS if k in raw_vault}
    if inline_rb:
        sources.append(("holdout_vault", inline_rb))
    for src_name, src_dict in sources:
        for k, v in src_dict.items():
            if k in merged_rb and not _same_typed_value(merged_rb[k], v):
                raise DagValidationError(
                    f"Conflicting REUSE budget parameter {k!r} in {src_name}: {merged_rb[k]!r} vs {v!r}"
                )
            merged_rb[k] = v

    reuse_budget = _parse_reuse_budget_config(merged_rb or None, owner="holdout_vault.reuse_budget")
    return HoldoutVaultConfig(
        vault_dir=vault_dir,
        key_env=key_env,
        key_file=key_file,
        partition=partition,
        reuse_budget=reuse_budget,
        fail_closed=fail_closed,
    )


def find_lane_augmented_cycle(nodes: tuple[NodeSpec, ...], lanes: tuple[LaneSpec, ...]) -> list[str] | None:
    """Return a cycle path [u, ..., u] if explicit deps, blocking plan_after, and lane order cycle."""
    adj: dict[str, list[str]] = {}
    for n in nodes:
        edges = list(n.hard_deps) + list(n.soft_deps)
        if n.plan_enabled and n.wait_plan_before_exec:
            for pd in n.plan_after:
                if pd not in edges:
                    edges.append(pd)
        adj[n.id] = edges
    for lane in lanes:
        for prev_id, next_id in zip(lane.nodes, lane.nodes[1:]):
            if prev_id not in adj[next_id]:
                adj[next_id].append(prev_id)

    color: dict[str, int] = {}
    stack: list[str] = []
    pos: dict[str, int] = {}

    def dfs(u: str) -> list[str] | None:
        color[u] = 1
        pos[u] = len(stack)
        stack.append(u)
        for dep in adj[u]:
            st = color.get(dep, 0)
            if st == 1:
                return stack[pos[dep] :] + [dep]
            if st == 0:
                cyc = dfs(dep)
                if cyc is not None:
                    return cyc
        stack.pop()
        pos.pop(u, None)
        color[u] = 2
        return None

    for n in nodes:
        if color.get(n.id, 0) == 0:
            cyc = dfs(n.id)
            if cyc is not None:
                return cyc
    return None


def topological_order(spec: DagSpec) -> list[str]:
    """Return a valid topological execution order respecting explicit deps and lane sequence."""
    deps: dict[str, set[str]] = {}
    for n in spec.nodes:
        dset = set(n.all_deps)
        if n.plan_enabled and n.wait_plan_before_exec:
            dset.update(n.plan_after)
        deps[n.id] = dset
    for lane in spec.lanes:
        for prev_id, next_id in zip(lane.nodes, lane.nodes[1:]):
            deps[next_id].add(prev_id)
    indeg = {nid: len(d) for nid, d in deps.items()}
    rev: dict[str, list[str]] = {nid: [] for nid in deps}
    for nid, dset in deps.items():
        for d in dset:
            rev[d].append(nid)
    wave_prio = {n.id: (n.wave, -n.priority, n.id) for n in spec.nodes}
    ready = sorted((nid for nid, deg in indeg.items() if deg == 0), key=lambda x: wave_prio[x])
    order: list[str] = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in rev[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort(key=lambda x: wave_prio[x])
    if len(order) != len(spec.nodes):
        cyc = find_lane_augmented_cycle(spec.nodes, spec.lanes)
        raise DagValidationError(f"Cycle detected in lane-augmented DAG: {' -> '.join(cyc or [])}")
    return order


def load_dag_spec(
    source: str | Path | dict[str, Any],
    *,
    base_dir: Path | None = None,
    run_dir_override: Path | None = None,
    check_files: bool = True,
    async_reviews_for: Callable[[Path], bool] | None = None,
    survey_for: Callable[[Path], bool] | None = None,
    defense_audit_on_kill_for: Callable[[Path], bool] | None = None,
    defense_calibration_path_for: Callable[[Path], Path | str | None] | None = None,
    defense_calibration_cli_explicit: bool = False,
    defense_calibration_saved_manifest_for: Callable[[Path], Path | None] | None = None,
    resume: bool = False,
    tickets_override: dict[str, Any] | None = None,
) -> DagSpec:
    """Parse and strictly validate a DAG manifest from a JSON file path or dict."""
    source_path: Path | None = None
    if isinstance(source, (str, Path)):
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise DagValidationError(f"Manifest file not found: {source_path}")
        try:
            data = json.loads(source_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DagValidationError(f"Invalid JSON in {source_path}: {exc}") from exc
        eff_base = base_dir.resolve() if base_dir is not None else source_path.parent
    elif isinstance(source, dict):
        data = source
        eff_base = base_dir.resolve() if base_dir is not None else Path.cwd().resolve()
    else:
        raise DagValidationError(f"Unsupported manifest source type: {type(source).__name__}")

    if not isinstance(data, dict):
        raise DagValidationError("Manifest root must be a JSON object")

    name = str(data.get("name", "")).strip() or "fast-agent-dag"
    repo_raw = data.get("repo_dir", ".")
    repo_dir = _resolve_path(repo_raw, base_dir=eff_base, repo_dir=eff_base)
    if check_files and not repo_dir.is_dir():
        raise DagValidationError(f"repo_dir does not exist: {repo_dir}")
    resolved_manifest_dict: dict[str, Any] | None = None
    if "from_tickets" in data and data["from_tickets"] is not None:
        # Fast-path resume when run_dir is explicitly known: reload frozen snapshot BEFORE re-querying
        # dynamic ticket selectors like `tk:ready` (whose tickets may all be closed after Run 1).
        explicit_prelim_run: Path | None = None
        if run_dir_override is not None:
            explicit_prelim_run = run_dir_override.expanduser().resolve()
        elif "run_dir" in data and data["run_dir"] is not None:
            explicit_prelim_run = _resolve_path(data["run_dir"], base_dir=eff_base, repo_dir=eff_base)

        frozen_loaded = False
        if resume and explicit_prelim_run is not None:
            frozen_path = explicit_prelim_run / "from_tickets.resolved.json"
            if frozen_path.is_file():
                try:
                    frozen_data = json.loads(frozen_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise DagValidationError(f"Invalid frozen from_tickets snapshot {frozen_path}: {exc}") from exc
                if not isinstance(frozen_data, dict):
                    raise DagValidationError(f"Frozen snapshot {frozen_path} must be a JSON object")
                data = frozen_data
                resolved_manifest_dict = dict(frozen_data)
                name = str(data.get("name", "")).strip() or "fast-agent-dag"
                frozen_loaded = True

        if not frozen_loaded:
            ft = data["from_tickets"]
            if isinstance(ft, str):
                ft_dict: dict[str, Any] = {"selector": ft}
            elif isinstance(ft, list):
                ft_dict = {"ids": [str(x) for x in ft]}
            elif isinstance(ft, dict):
                ft_dict = dict(ft)
            else:
                raise DagValidationError("'from_tickets' must be a ticket selector string, list of IDs, or object")
            from .tickets import build_dag_from_tickets, default_tk_run_dir, find_tickets_dir, load_tickets, parse_ticket_selector

            tdir_ft = str(ft_dict.get("tickets_dir", ".tickets"))
            find_tickets_dir(repo_dir, tdir_ft)  # enforce strict containment before reading anything
            inc_closed = _flag(ft_dict, "include_closed", False)
            all_tk = load_tickets(repo_dir, tickets_dir=tdir_ft)
            if ft_dict.get("selector"):
                eids = parse_ticket_selector(str(ft_dict["selector"]), all_tk, include_closed=inc_closed or resume)
            elif ft_dict.get("tag"):
                eids = parse_ticket_selector(f"tk:tag={ft_dict['tag']}", all_tk, include_closed=inc_closed or resume)
            else:
                raw_ids = ft_dict.get("ids") or ()
                if not isinstance(raw_ids, list) or not raw_ids:
                    raise DagValidationError("'from_tickets' requires 'ids', 'selector', or 'tag'")
                eids = [str(x) for x in raw_ids]

            prelim_run = explicit_prelim_run if explicit_prelim_run is not None else default_tk_run_dir(repo_dir, eids)
            frozen_path = prelim_run / "from_tickets.resolved.json"
            if resume and frozen_path.is_file():
                try:
                    frozen_data = json.loads(frozen_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise DagValidationError(f"Invalid frozen from_tickets snapshot {frozen_path}: {exc}") from exc
                if not isinstance(frozen_data, dict):
                    raise DagValidationError(f"Frozen snapshot {frozen_path} must be a JSON object")
                data = frozen_data
                resolved_manifest_dict = dict(frozen_data)
                name = str(data.get("name", "")).strip() or "fast-agent-dag"
            else:
                # Respect top-level audit/tickets overlays BEFORE rendering prompts so prompts match effective policy.
                top_audit = data.get("audit") if isinstance(data.get("audit"), dict) else {}
                eff_read_only = (
                    _flag(top_audit, "forbid_repo_edits", False)
                    if "forbid_repo_edits" in top_audit
                    else _flag(ft_dict, "read_only", False)
                )
                top_tk = data.get("tickets")
                eff_tk_enabled = _flag(ft_dict, "tickets_enabled", True)
                eff_sync_status = _flag(ft_dict, "sync_status", True)
                eff_sync_notes = _flag(ft_dict, "sync_notes", True)
                eff_auto_close = _flag(ft_dict, "auto_close", False)
                eff_agent_edits = _flag(ft_dict, "allow_agent_edits", False)
                if isinstance(top_tk, bool):
                    eff_tk_enabled = top_tk
                elif isinstance(top_tk, dict):
                    eff_tk_enabled = _flag(top_tk, "enabled", eff_tk_enabled)
                    eff_sync_status = _flag(top_tk, "sync_status", eff_sync_status)
                    eff_sync_notes = _flag(top_tk, "sync_notes", eff_sync_notes)
                    eff_auto_close = _flag(top_tk, "auto_close", eff_auto_close)
                    eff_agent_edits = _flag(top_tk, "allow_agent_edits", eff_agent_edits)
                if tickets_override:
                    if "enabled" in tickets_override:
                        eff_tk_enabled = bool(tickets_override["enabled"])
                    if "auto_close" in tickets_override:
                        eff_auto_close = bool(tickets_override["auto_close"])
                compiled, _ = build_dag_from_tickets(
                    repo_dir,
                    eids,
                    run_dir=prelim_run,
                    tickets_dir=tdir_ft,
                    include_deps=_flag(ft_dict, "include_deps", True),
                    include_children=_flag(ft_dict, "include_children", True),
                    include_closed=inc_closed,
                    include_parent_gate=_flag(ft_dict, "include_parent_gate", True),
                    provider=str(ft_dict.get("provider", "agy")),
                    model=str(ft_dict["model"]) if ft_dict.get("model") else None,
                    workflow_mode=_flag(ft_dict, "workflow_mode", False),
                    plan_enabled=_flag(ft_dict, "plan_enabled", True),
                    review_enabled=_flag(ft_dict, "review_enabled", True),
                    fresh_confirm=_flag(ft_dict, "fresh_confirm", False),
                    steal_enabled=_flag(ft_dict, "steal_enabled", False),
                    read_only=eff_read_only,
                    tickets_enabled=eff_tk_enabled,
                    sync_status=eff_sync_status,
                    sync_notes=eff_sync_notes,
                    auto_close=eff_auto_close,
                    allow_agent_edits=eff_agent_edits,
                    require_review_anchors=_flag(ft_dict, "require_review_anchors", True),
                    prompts_as_files=False,
                )
                # Overlay explicit manifest keys on top of compiled ticket defaults, normalizing all relative paths
                # to absolute paths so <run_dir>/from_tickets.resolved.json reloads cleanly from any base_dir.
                merged = dict(compiled)
                for k, v in data.items():
                    if k == "from_tickets":
                        continue
                    if k in {"models", "concurrency", "audit", "steal", "tickets", "watchdog", "hw_park"} and isinstance(v, dict) and isinstance(merged.get(k), dict):
                        merged[k] = {**merged[k], **v}
                    else:
                        merged[k] = v
                merged["repo_dir"] = str(repo_dir)
                merged["run_dir"] = str(prelim_run)
                for pkey in ("plan_path", "planner_template_file", "review_template_file", "fixer_template_file"):
                    if merged.get(pkey):
                        merged[pkey] = str(_resolve_path(merged[pkey], base_dir=eff_base, repo_dir=repo_dir))
                for lkey in ("skill_dirs", "add_dirs"):
                    if merged.get(lkey):
                        merged[lkey] = [str(_resolve_path(d, base_dir=eff_base, repo_dir=repo_dir)) for d in _strings(merged, lkey)]
                if isinstance(merged.get("steal"), dict) and merged["steal"].get("template_file"):
                    merged["steal"] = {
                        **merged["steal"],
                        "template_file": str(_resolve_path(merged["steal"]["template_file"], base_dir=eff_base, repo_dir=repo_dir)),
                    }
                if isinstance(merged.get("holdout_vault"), dict):
                    hv_m = dict(merged["holdout_vault"])
                    for hv_pk in ("vault_dir", "key_file"):
                        if hv_m.get(hv_pk):
                            hv_m[hv_pk] = str(
                                _resolve_no_symlink_path(
                                    hv_m[hv_pk],
                                    base_dir=eff_base,
                                    repo_dir=repo_dir,
                                    label=f"holdout_vault.{hv_pk}",
                                )
                            )
                    merged["holdout_vault"] = hv_m
                if isinstance(merged.get("audit"), dict) and merged["audit"].get("defense_calibration_path"):
                    merged["audit"] = {
                        **merged["audit"],
                        "defense_calibration_path": str(
                            _resolve_no_symlink_path(
                                merged["audit"]["defense_calibration_path"],
                                base_dir=eff_base,
                                repo_dir=repo_dir,
                                label="audit.defense_calibration_path",
                                fallback_to_repo=True,
                            )
                        ),
                    }
                data = merged
                resolved_manifest_dict = dict(merged)
                name = str(data.get("name", "")).strip() or "fast-agent-dag"

    from .tournament import expand_variant_manifest

    data = expand_variant_manifest(data, base_dir=eff_base, repo_dir=repo_dir)

    if run_dir_override is not None:
        run_dir = run_dir_override.expanduser().resolve()
    else:
        run_raw = data.get("run_dir", "run")
        # Output paths must not change with directory existence or collide
        # across manifests that target the same checkout.
        run_dir = _resolve_path(run_raw, base_dir=eff_base, repo_dir=eff_base)

    if repo_dir.is_relative_to(run_dir):
        raise DagValidationError("Use a dedicated run_dir that does not contain the repository")
    skill_dirs = tuple(_resolve_path(d, base_dir=eff_base, repo_dir=repo_dir) for d in _strings(data, "skill_dirs"))

    models_raw = data.get("models") or {}
    if not isinstance(models_raw, dict):
        raise DagValidationError("'models' must be a JSON object")
    executor = _parse_role(
        models_raw.get("executor") or data.get("executor"),
        role_name="executor",
        default_mode=PermissionMode.BYPASS,
        default_effort=EffortLevel.XHIGH,
        default_timeout_s=1800,
        base_dir=eff_base,
        repo_dir=repo_dir,
        check_files=check_files,
        skill_dirs=skill_dirs,
    )
    if executor is None:
        raise DagValidationError("Manifest requires models.executor configuration")
    planner = _parse_role(
        models_raw.get("planner") if "planner" in models_raw else data.get("planner"),
        role_name="planner",
        default_mode=PermissionMode.READ_ONLY,
        default_effort=EffortLevel.HIGH,
        default_timeout_s=420,
        base_dir=eff_base,
        repo_dir=repo_dir,
        check_files=check_files,
        skill_dirs=skill_dirs,
    )
    reviewer = _parse_role(
        models_raw.get("reviewer") if "reviewer" in models_raw else data.get("reviewer"),
        role_name="reviewer",
        default_mode=PermissionMode.READ_ONLY,
        default_effort=EffortLevel.MAX,
        default_timeout_s=900,
        base_dir=eff_base,
        repo_dir=repo_dir,
        check_files=check_files,
        skill_dirs=skill_dirs,
    )
    fixer = _parse_role(
        models_raw.get("fixer") if "fixer" in models_raw else data.get("fixer"),
        role_name="fixer",
        default_mode=PermissionMode.BYPASS,
        default_effort=EffortLevel.MEDIUM,
        default_timeout_s=1800,
        base_dir=eff_base,
        repo_dir=repo_dir,
        check_files=check_files,
        skill_dirs=skill_dirs,
    )
    stealer = _parse_role(
        models_raw.get("stealer") if "stealer" in models_raw else data.get("stealer"),
        role_name="stealer",
        default_mode=executor.mode,
        default_effort=EffortLevel.HIGH,
        default_timeout_s=900,
        base_dir=eff_base,
        repo_dir=repo_dir,
        check_files=check_files,
        skill_dirs=skill_dirs,
    )
    default_stealer_skills = resolve_skill_list(
        DEFAULT_ROLE_SKILLS["stealer"],
        owner="stealer",
        base_dir=eff_base,
        repo_dir=repo_dir,
        strict=False,
        extra_roots=skill_dirs,
    )[0]

    conc_raw = data.get("concurrency", {})
    if not isinstance(conc_raw, dict):
        raise DagValidationError("concurrency must be a JSON object")
    audit_raw = data.get("audit", {})
    if not isinstance(audit_raw, dict):
        raise DagValidationError("audit must be a JSON object")
    has_conc_sc = "short_circuit_failed_pre_audit" in conc_raw
    has_audit_sc = "short_circuit_failed_pre_audit" in audit_raw
    if has_conc_sc and has_audit_sc:
        c_sc = _flag(conc_raw, "short_circuit_failed_pre_audit", False)
        a_sc = _flag(audit_raw, "short_circuit_failed_pre_audit", False)
        if c_sc != a_sc:
            raise DagValidationError(
                "Conflicting values for concurrency.short_circuit_failed_pre_audit "
                "and audit.short_circuit_failed_pre_audit"
            )
        short_circuit_failed_pre_audit = c_sc
    elif has_conc_sc:
        short_circuit_failed_pre_audit = _flag(conc_raw, "short_circuit_failed_pre_audit", False)
    elif has_audit_sc:
        short_circuit_failed_pre_audit = _flag(audit_raw, "short_circuit_failed_pre_audit", False)
    else:
        short_circuit_failed_pre_audit = False
    raw_fix_reset_scope = conc_raw.get("fix_reset_scope", "semantic_only")
    if not isinstance(raw_fix_reset_scope, str) or raw_fix_reset_scope not in VALID_FIX_RESET_SCOPES:
        raise DagValidationError(
            f"concurrency.fix_reset_scope must be one of {sorted(VALID_FIX_RESET_SCOPES)}, "
            f"got {raw_fix_reset_scope!r}"
        )
    concurrency = ConcurrencyConfig(
        max_plan=int(conc_raw.get("max_plan", 3)),
        max_exec=int(conc_raw.get("max_exec", 6)),
        max_review=int(conc_raw.get("max_review", 3)),
        max_fix=int(conc_raw.get("max_fix", 2)),
        max_fix_rounds=int(conc_raw.get("max_fix_rounds", 1)),
        recheck_after_fix=_flag(conc_raw, "recheck_after_fix", True),
        abort_on_plan_abort=_flag(conc_raw, "abort_on_plan_abort", False),
        review_gating=str(conc_raw.get("review_gating", "declared")),
        fresh_confirm_gates=_flag(conc_raw, "fresh_confirm_gates", False),
        fix_reset_every=validate_fix_reset_every(
            conc_raw.get("fix_reset_every", 0), field_name="concurrency.fix_reset_every"
        ),
        fix_reset_scope=raw_fix_reset_scope,
        det_fix_reset_every=validate_fix_reset_every(
            conc_raw.get("det_fix_reset_every", 3), field_name="concurrency.det_fix_reset_every"
        ),
        short_circuit_failed_pre_audit=short_circuit_failed_pre_audit,
    )
    if concurrency.review_gating not in {"declared", "none"}:
        raise DagValidationError("concurrency.review_gating must be 'declared' or 'none'")
    # A saved CLI policy can be looked up only after the run directory is resolved.
    if async_reviews_for and async_reviews_for(run_dir):
        concurrency = replace(concurrency, review_gating="none")
    fix_with = str(data.get("fix_with", "executor"))
    if fix_with not in {"executor", "fixer"}:
        raise DagValidationError("fix_with must be 'executor' or 'fixer'")
    for cname in ("max_plan", "max_exec", "max_review", "max_fix"):
        if getattr(concurrency, cname) <= 0:
            raise DagValidationError(f"concurrency.{cname} must be > 0")
    if concurrency.max_fix_rounds < 0:
        raise DagValidationError("concurrency.max_fix_rounds must be >= 0")

    manifest_defense_on_kill = _flag(audit_raw, "defense_audit_on_kill", False)
    cli_defense_on_kill = bool(defense_audit_on_kill_for and defense_audit_on_kill_for(run_dir))

    manifest_cal_raw = audit_raw.get("defense_calibration_path")
    manifest_cal_path: Path | None = (
        _resolve_no_symlink_path(
            manifest_cal_raw,
            base_dir=eff_base,
            repo_dir=repo_dir,
            label="audit.defense_calibration_path",
            fallback_to_repo=True,
        )
        if manifest_cal_raw is not None
        else None
    )
    cli_cal_raw = defense_calibration_path_for(run_dir) if defense_calibration_path_for else None
    cli_cal_path: Path | None = (
        _resolve_no_symlink_path(
            cli_cal_raw,
            base_dir=Path.cwd().resolve(),
            repo_dir=repo_dir,
            label="--defense-calibration",
            fallback_to_repo=False,
        )
        if cli_cal_raw is not None
        else None
    )
    if cli_cal_path is not None:
        if not resume or defense_calibration_cli_explicit:
            eff_cal_path: Path | None = cli_cal_path
            eff_cal_cli = cli_cal_path != manifest_cal_path
        else:
            saved_manifest_cal = (
                defense_calibration_saved_manifest_for(run_dir)
                if defense_calibration_saved_manifest_for is not None
                else None
            )
            if manifest_cal_path == saved_manifest_cal:
                eff_cal_path = cli_cal_path
                eff_cal_cli = True
            else:
                # Manifest was edited while resuming without explicit CLI override: let manifest drive
                # input_digest so validate_resume() fails closed symmetrically.
                eff_cal_path = manifest_cal_path
                eff_cal_cli = False
    else:
        eff_cal_path = manifest_cal_path
        eff_cal_cli = False

    if eff_cal_path is not None and (check_files or eff_cal_path.exists()):
        from .defense_audit import load_negative_control_calibration

        try:
            load_negative_control_calibration(eff_cal_path)
        except (ValueError, OSError) as exc:
            raise DagValidationError(f"Invalid defense calibration file: {exc}") from exc

    raw_witness_timeout = audit_raw.get("defense_witness_timeout_s", 60)
    if isinstance(raw_witness_timeout, bool) or not isinstance(raw_witness_timeout, int) or raw_witness_timeout < 1:
        raise DagValidationError(
            f"audit.defense_witness_timeout_s must be a positive integer (not bool), got {raw_witness_timeout!r}"
        )
    raw_witness_cmd = _strings(audit_raw, "defense_witness_cmd")
    if any(not tok.strip() for tok in raw_witness_cmd):
        raise DagValidationError("audit.defense_witness_cmd entries must be non-empty strings")

    audit = AuditPolicy(
        forbid_repo_edits=_flag(audit_raw, "forbid_repo_edits", True),
        allow_git_paths=_strings(audit_raw, "allow_git_paths"),
        required_artifacts=_strings(audit_raw, "required_artifacts", ("verdict.json",)),
        check_python_syntax=_flag(audit_raw, "check_python_syntax", True),
        fail_closed_on_hard_invariants=_flag(audit_raw, "fail_closed_on_hard_invariants", True),
        verify_cmd=_strings(audit_raw, "verify_cmd"),
        verify_timeout_s=int(audit_raw.get("verify_timeout_s", 120)),
        require_review_anchors=_flag(audit_raw, "require_review_anchors", False),
        enforce_capability_parity=_flag(audit_raw, "enforce_capability_parity", False),
        defense_audit_on_kill=manifest_defense_on_kill or cli_defense_on_kill,
        defense_audit_on_kill_cli=(not manifest_defense_on_kill) and cli_defense_on_kill,
        defense_audit_require_anchors=_flag(audit_raw, "defense_audit_require_anchors", True),
        defense_audit_enforce_capability_parity=_flag(audit_raw, "defense_audit_enforce_capability_parity", True),
        defense_audit_enforce_family_disjoint=_flag(audit_raw, "defense_audit_enforce_family_disjoint", True),
        defense_audit_strict_family_attestation=_flag(audit_raw, "defense_audit_strict_family_attestation", False),
        defense_calibration_path=eff_cal_path,
        defense_calibration_path_cli=eff_cal_cli,
        defense_calibration_manifest_path=manifest_cal_path,
        defense_witness_cmd=raw_witness_cmd,
        defense_witness_timeout_s=raw_witness_timeout,
        defense_monitor_enabled=_flag(audit_raw, "defense_monitor_enabled", False),
    )

    if audit.verify_timeout_s <= 0:
        raise DagValidationError("audit.verify_timeout_s must be positive")
    for rel in audit.required_artifacts:
        path = Path(rel)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise DagValidationError(f"Invalid required artifact path {rel!r}")

    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise DagValidationError("Manifest requires a non-empty 'nodes' list")

    nodes_list: list[NodeSpec] = []
    seen_nodes: set[str] = set()
    folded_nodes: set[str] = set()
    for item in raw_nodes:
        if not isinstance(item, dict):
            raise DagValidationError("Every entry in 'nodes' must be a JSON object")
        nid = validate_safe_id(item.get("id"), "node")
        if nid.casefold() in folded_nodes:
            raise DagValidationError(f"Duplicate node id: {nid!r}")
        seen_nodes.add(nid)
        folded_nodes.add(nid.casefold())
        lane_id = validate_safe_id(item.get("lane", f"lane-{nid}"), "lane")
        pfile = (
            _resolve_path(item["prompt_file"], base_dir=eff_base, repo_dir=repo_dir)
            if item.get("prompt_file")
            else None
        )
        ptext = str(item["prompt_text"]) if item.get("prompt_text") is not None else None
        cmd = _strings(item, "command")
        if pfile is None and ptext is None and not cmd:
            raise DagValidationError(f"Node {nid!r} requires 'prompt_file', 'prompt_text', or 'command'")
        if check_files and pfile is not None and not pfile.is_file():
            raise DagValidationError(f"Node {nid!r}: prompt_file does not exist: {pfile}")
        hard_deps = tuple(validate_safe_id(d, "hard_dep") for d in _strings(item, "hard_deps"))
        soft_deps = tuple(validate_safe_id(d, "soft_dep") for d in _strings(item, "soft_deps"))
        wait_rev = tuple(validate_safe_id(d, "wait_review_of") for d in _strings(item, "wait_review_of"))
        plan_after = tuple(validate_safe_id(d, "plan_after") for d in _strings(item, "plan_after"))
        overlap = set(hard_deps) & set(soft_deps)
        if overlap:
            raise DagValidationError(f"Node {nid!r}: deps cannot be both hard and soft: {sorted(overlap)}")
        if nid in hard_deps or nid in soft_deps or nid in plan_after:
            raise DagValidationError(f"Node {nid!r} cannot depend on itself")
        timeout_s = int(item.get("timeout_s", executor.timeout_s))
        if timeout_s <= 0:
            raise DagValidationError(f"Node {nid!r}: timeout_s must be > 0, got {timeout_s}")
        raw_meta = item.get("metadata", {})
        if raw_meta is None:
            raw_meta = {}
        if not isinstance(raw_meta, dict):
            raise DagValidationError(f"Node {nid!r}: metadata must be a JSON object")
        if "defense_audit_on_kill" in raw_meta and raw_meta["defense_audit_on_kill"] is not None:
            if not isinstance(raw_meta["defense_audit_on_kill"], bool):
                raise DagValidationError(f"Node {nid!r}: metadata.defense_audit_on_kill must be a JSON boolean")
        for wt_meta_key in ("worktree", "worktree_dir"):
            if wt_meta_key in raw_meta and raw_meta[wt_meta_key] is not None:
                if (
                    not isinstance(raw_meta[wt_meta_key], str)
                    or not raw_meta[wt_meta_key].strip()
                    or "\x00" in raw_meta[wt_meta_key]
                ):
                    raise DagValidationError(
                        f"Node {nid!r}: metadata.{wt_meta_key} must be a non-empty string without NUL bytes"
                    )
        raw_node_wt = item.get("worktree", item.get("worktree_dir"))
        if raw_node_wt is not None:
            if not isinstance(raw_node_wt, str) or not raw_node_wt.strip() or "\x00" in raw_node_wt:
                raise DagValidationError(f"Node {nid!r}: worktree must be a non-empty string without NUL bytes")
            node_wt: Path | None = _resolve_path(raw_node_wt.strip(), base_dir=eff_base, repo_dir=repo_dir)
        else:
            node_wt = None
        raw_prio = item.get("priority", item.get("prio", 10))
        if isinstance(raw_prio, bool) or not isinstance(raw_prio, int):
            raise DagValidationError(f"Node {nid!r}: priority must be an integer, got {raw_prio!r}")
        node_prio = int(raw_prio)
        nodes_list.append(
            NodeSpec(
                id=nid,
                lane=lane_id,
                title=str(item.get("title", nid)),
                prompt_file=pfile,
                prompt_text=ptext,
                command=cmd,
                wave=int(item.get("wave", 0)),
                priority=node_prio,
                tickets=_strings(item, "tickets"),
                hard_deps=hard_deps,
                soft_deps=soft_deps,
                wait_review_of=wait_rev,
                plan_after=plan_after,
                wait_plan_before_exec=_flag(item, "wait_plan_before_exec", True),
                timeout_s=timeout_s,
                fresh_confirm=_flag(item, "fresh_confirm", False),
                defense_audit_on_kill=(
                    _flag(item, "defense_audit_on_kill", False)
                    if "defense_audit_on_kill" in item and item["defense_audit_on_kill"] is not None
                    else None
                ),
                steal_enabled=_flag(item, "steal_enabled", False) if "steal_enabled" in item else None,
                verify_cmd=_strings(item, "verify_cmd"),
                metadata=dict(raw_meta),
                worktree=node_wt,
            )
        )

    # Validate dependency references
    for node in nodes_list:
        for d in node.all_deps + node.plan_after:
            if d not in seen_nodes:
                raise DagValidationError(f"Node {node.id!r} references unknown dependency {d!r}")
        dep_set = set(node.all_deps)
        for wr in node.wait_review_of:
            if wr not in dep_set:
                raise DagValidationError(
                    f"Node {node.id!r}: wait_review_of entry {wr!r} must also appear in hard_deps or soft_deps"
                )

    # Parse lanes (or synthesize 1-node lanes when omitted)
    raw_lanes = data.get("lanes")
    lanes_list: list[LaneSpec] = []
    if raw_lanes is None:
        by_lane: dict[str, list[str]] = {}
        for node in nodes_list:
            by_lane.setdefault(node.lane, []).append(node.id)
        for lid, ln_nodes in by_lane.items():
            lanes_list.append(LaneSpec(id=lid, name=lid, nodes=tuple(ln_nodes)))
    else:
        if not isinstance(raw_lanes, list) or not raw_lanes:
            raise DagValidationError("'lanes' must be a non-empty list when provided")
        seen_lanes: set[str] = set()
        assigned_nodes: set[str] = set()
        node_map = {n.id: n for n in nodes_list}
        for lraw in raw_lanes:
            if not isinstance(lraw, dict):
                raise DagValidationError("Every entry in 'lanes' must be a JSON object")
            lid = validate_safe_id(lraw.get("id"), "lane")
            base = lraw.get("fork_from")
            if "fork_from" in lraw and not (
                isinstance(base, str) and re.fullmatch(r"[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", base, re.ASCII)
            ):
                raise DagValidationError(f"Lane {lid!r}: fork_from must be a saved session UUID")
            if lid.casefold() in seen_lanes:
                raise DagValidationError(f"Duplicate lane id: {lid!r}")
            seen_lanes.add(lid.casefold())
            ln_nodes = tuple(validate_safe_id(x, "lane node") for x in _strings(lraw, "nodes"))
            if not ln_nodes:
                raise DagValidationError(f"Lane {lid!r} must list at least one node")
            for nid in ln_nodes:
                if nid not in seen_nodes:
                    raise DagValidationError(f"Lane {lid!r} references unknown node {nid!r}")
                if nid in assigned_nodes:
                    raise DagValidationError(f"Node {nid!r} appears in more than one lane")
                if node_map[nid].lane != lid:
                    raise DagValidationError(
                        f"Node {nid!r} declares lane={node_map[nid].lane!r}, but appears in lane {lid!r}"
                    )
                assigned_nodes.add(nid)
            skill_raws = lraw.get("skills") or lraw.get("skill_paths") or ()
            skill_paths, resolved_names = resolve_skill_list(
                skill_raws,
                owner=f"Lane {lid!r}",
                base_dir=eff_base,
                repo_dir=repo_dir,
                strict=check_files,
                extra_roots=skill_dirs,
            )
            skill_names = _strings(lraw, "skill_names") or resolved_names
            raw_lane_wt = lraw.get("worktree", lraw.get("worktree_dir"))
            if raw_lane_wt is not None:
                if not isinstance(raw_lane_wt, str) or not raw_lane_wt.strip() or "\x00" in raw_lane_wt:
                    raise DagValidationError(f"Lane {lid!r}: worktree must be a non-empty string without NUL bytes")
                lane_wt: Path | None = _resolve_path(raw_lane_wt.strip(), base_dir=eff_base, repo_dir=repo_dir)
            else:
                lane_wt = None

            lanes_list.append(
                LaneSpec(
                    id=lid,
                    name=str(lraw.get("name", lid)),
                    nodes=ln_nodes,
                    fork_from=base.lower() if base else None,
                    skills=skill_paths,
                    skill_names=skill_names,
                    worktree=lane_wt,
                    planner=_parse_role(
                        lraw.get("planner"),
                        role_name=f"lane.{lid}.planner",
                        default_mode=planner.mode if planner else PermissionMode.READ_ONLY,
                        default_effort=planner.effort if planner else EffortLevel.HIGH,
                        default_timeout_s=planner.timeout_s if planner else 420,
                        base_dir=eff_base,
                        repo_dir=repo_dir,
                        check_files=check_files,
                        skill_dirs=skill_dirs,
                        inherit=planner,
                    ),
                    executor=_parse_role(
                        lraw.get("executor"),
                        role_name=f"lane.{lid}.executor",
                        default_mode=executor.mode,
                        default_effort=executor.effort,
                        default_timeout_s=executor.timeout_s,
                        base_dir=eff_base,
                        repo_dir=repo_dir,
                        check_files=check_files,
                        skill_dirs=skill_dirs,
                        inherit=executor,
                    ),
                    reviewer=_parse_role(
                        lraw.get("reviewer"),
                        role_name=f"lane.{lid}.reviewer",
                        default_mode=reviewer.mode if reviewer else PermissionMode.READ_ONLY,
                        default_effort=reviewer.effort if reviewer else EffortLevel.MAX,
                        default_timeout_s=reviewer.timeout_s if reviewer else 900,
                        base_dir=eff_base,
                        repo_dir=repo_dir,
                        check_files=check_files,
                        skill_dirs=skill_dirs,
                        inherit=reviewer,
                    ),
                    fixer=_parse_role(
                        lraw.get("fixer"),
                        role_name=f"lane.{lid}.fixer",
                        default_mode=fixer.mode if fixer else PermissionMode.BYPASS,
                        default_effort=fixer.effort if fixer else EffortLevel.MEDIUM,
                        default_timeout_s=fixer.timeout_s if fixer else 1800,
                        base_dir=eff_base,
                        repo_dir=repo_dir,
                        check_files=check_files,
                        skill_dirs=skill_dirs,
                        inherit=fixer,
                    ),
                    stealer=_parse_role(
                        lraw.get("stealer"),
                        role_name=f"lane.{lid}.stealer",
                        default_mode=stealer.mode if stealer else executor.mode,
                        default_effort=stealer.effort if stealer else EffortLevel.HIGH,
                        default_timeout_s=stealer.timeout_s if stealer else 900,
                        base_dir=eff_base,
                        repo_dir=repo_dir,
                        check_files=check_files,
                        skill_dirs=skill_dirs,
                        inherit=stealer,
                    ),
                )
            )
        missing = seen_nodes - assigned_nodes
        if missing:
            raise DagValidationError(f"Nodes not assigned to any lane: {sorted(missing)}")

    # Defaults belong to the effective role, including a role configured only on the lane.
    lanes_tuple = tuple(lanes_list)
    lanes_by_id = {lane.id: lane for lane in lanes_tuple}
    if len({key.casefold() for key in lanes_by_id}) != len(lanes_tuple):
        raise DagValidationError("Duplicate lane id on case-insensitive filesystems")
    for i, (node, raw_node) in enumerate(zip(nodes_list, raw_nodes)):
        lane = lanes_by_id[node.lane]
        ex = lane.executor or executor
        if lane.fork_from and (node.command or ex.provider == ProviderKind.COMMAND):
            raise DagValidationError(f"Lane {lane.id!r}: fork_from requires an agent executor for every node")
        effective = {
            "plan_enabled": lane.planner or planner,
            "review_enabled": lane.reviewer or reviewer,
            "fix_enabled": ex if fix_with == "executor" and ex.provider != ProviderKind.COMMAND else lane.fixer or fixer,
        }
        flags = {}
        for key, role in effective.items():
            value = raw_node.get(key, role is not None)
            if not isinstance(value, bool) or (value and role is None):
                raise DagValidationError(f"Node {node.id!r}: {key} requires a boolean and an available role when enabled")
            flags[key] = value
        if node.fresh_confirm and (not flags["review_enabled"] or effective["review_enabled"] is None):
            raise DagValidationError(f"Node {node.id!r}: fresh_confirm requires review_enabled=true and a configured reviewer")
        nodes_list[i] = replace(node, **flags, timeout_s=int(raw_node.get("timeout_s", ex.timeout_s)))

    nodes_tuple = tuple(nodes_list)
    reviewable = {n.id for n in nodes_tuple if n.review_enabled}
    if concurrency.review_gating == "declared":
        for node in nodes_tuple:
            for upstream in node.wait_review_of:
                if upstream not in reviewable:
                    raise DagValidationError(f"Node {node.id!r}: wait_review_of requires a reviewer on {upstream!r}")
    cycle = find_lane_augmented_cycle(nodes_tuple, lanes_tuple)
    if cycle is not None:
        raise DagValidationError(f"Lane-augmented DAG contains a cycle: {' -> '.join(cycle)}")

    plan_path = (
        _resolve_path(data["plan_path"], base_dir=eff_base, repo_dir=repo_dir)
        if data.get("plan_path")
        else None
    )
    plan_tmpl = (
        _resolve_path(data["planner_template_file"], base_dir=eff_base, repo_dir=repo_dir)
        if data.get("planner_template_file")
        else None
    )
    rev_tmpl = (
        _resolve_path(data["review_template_file"], base_dir=eff_base, repo_dir=repo_dir)
        if data.get("review_template_file")
        else None
    )
    fix_tmpl = (
        _resolve_path(data["fixer_template_file"], base_dir=eff_base, repo_dir=repo_dir)
        if data.get("fixer_template_file")
        else None
    )
    if check_files:
        for label, path in (
            ("plan_path", plan_path),
            ("planner_template_file", plan_tmpl),
            ("review_template_file", rev_tmpl),
            ("fixer_template_file", fix_tmpl),
        ):
            if path is not None and not path.is_file():
                raise DagValidationError(f"{label} does not exist: {path}")

    add_dirs = tuple(_resolve_path(d, base_dir=eff_base, repo_dir=repo_dir) for d in _strings(data, "add_dirs"))
    steal = _parse_steal_config(data.get("steal"), base_dir=eff_base, repo_dir=repo_dir, check_files=check_files)

    wd_raw = data.get("watchdog") or {}
    if not isinstance(wd_raw, dict):
        raise DagValidationError("'watchdog' must be a JSON object")
    watchdog = WatchdogConfig(
        enabled=_flag(wd_raw, "enabled", False),
        soft_stall_s=float(wd_raw.get("soft_stall_s", 180.0)),
        poll_s=float(wd_raw.get("poll_s", 5.0)),
        max_nudges=int(wd_raw.get("max_nudges", 1)),
        check_fast_worker=_flag(wd_raw, "check_fast_worker", True),
    )
    if watchdog.soft_stall_s <= 0 or watchdog.poll_s <= 0 or watchdog.max_nudges < 0:
        raise DagValidationError("watchdog timings must be positive and max_nudges >= 0")

    hw_park_raw = data.get("hw_park")
    if hw_park_raw is None:
        hw_park = HwParkConfig()
    elif isinstance(hw_park_raw, bool):
        hw_park = HwParkConfig(enabled=hw_park_raw)
    elif isinstance(hw_park_raw, dict):
        raw_profiles = hw_park_raw.get("park_profiles")
        if raw_profiles is None:
            profiles = DEFAULT_HW_PARK_PROFILES
        else:
            if not isinstance(raw_profiles, list) or not all(isinstance(p, str) and p.strip() for p in raw_profiles):
                raise DagValidationError("'hw_park.park_profiles' must be a list of non-empty strings")
            profiles = tuple(dict.fromkeys(p.strip().lower() for p in raw_profiles))
        try:
            for num_k in (
                "sync_threshold_s",
                "auto_park_after_s",
                "poll_s",
                "max_wait_s",
                "max_park_cycles",
                "log_tail_bytes",
                "base_fw_priority",
            ):
                if num_k in hw_park_raw and isinstance(hw_park_raw[num_k], bool):
                    raise TypeError(f"{num_k} cannot be a boolean")
            if "base_fw_priority" in hw_park_raw and (
                isinstance(hw_park_raw["base_fw_priority"], bool)
                or not isinstance(hw_park_raw["base_fw_priority"], int)
            ):
                raise TypeError("base_fw_priority must be an integer")
            sync_threshold_s = float(hw_park_raw.get("sync_threshold_s", 60.0))
            auto_park_after_s = float(hw_park_raw.get("auto_park_after_s", 45.0))
            poll_s = float(hw_park_raw.get("poll_s", 5.0))
            max_wait_s = float(hw_park_raw.get("max_wait_s", 14400.0))
            max_park_cycles = int(hw_park_raw.get("max_park_cycles", 8))
            log_tail_bytes = int(hw_park_raw.get("log_tail_bytes", 4096))
            base_fw_priority = int(hw_park_raw.get("base_fw_priority", 0))
        except (TypeError, ValueError) as exc:
            raise DagValidationError(f"Invalid numeric field in 'hw_park': {exc}") from exc
        allow_negative_fw_priority = _flag(hw_park_raw, "allow_negative_fw_priority", False)
        if base_fw_priority < 0 and not allow_negative_fw_priority:
            raise DagValidationError(
                "hw_park.base_fw_priority < 0 requires hw_park.allow_negative_fw_priority=true"
            )
        hw_park = HwParkConfig(
            enabled=_flag(hw_park_raw, "enabled", True),
            park_profiles=profiles,
            sync_threshold_s=sync_threshold_s,
            auto_park_after_s=auto_park_after_s,
            poll_s=poll_s,
            max_wait_s=max_wait_s,
            max_park_cycles=max_park_cycles,
            log_tail_bytes=log_tail_bytes,
            base_fw_priority=base_fw_priority,
            allow_negative_fw_priority=allow_negative_fw_priority,
        )
    else:
        raise DagValidationError("'hw_park' must be a boolean or JSON object")
    if (
        not all(math.isfinite(x) for x in (hw_park.sync_threshold_s, hw_park.auto_park_after_s, hw_park.poll_s, hw_park.max_wait_s))
        or hw_park.sync_threshold_s < 0
        or hw_park.auto_park_after_s <= 0
        or hw_park.poll_s <= 0
        or hw_park.max_wait_s <= 0
        or hw_park.max_park_cycles < 1
        or hw_park.log_tail_bytes < 0
    ):
        raise DagValidationError("hw_park timings must be finite and positive (sync_threshold_s/log_tail_bytes >= 0, max_park_cycles >= 1)")

    failover_cfg = _parse_failover_config(data.get("failover"))

    tk_raw = data.get("tickets")
    if tk_raw is None:
        tickets_cfg = TicketSyncConfig()
    elif isinstance(tk_raw, bool):
        tickets_cfg = TicketSyncConfig(enabled=tk_raw)
    elif isinstance(tk_raw, dict):
        tdir_str = str(tk_raw.get("tickets_dir", ".tickets")).strip()
        tickets_cfg = TicketSyncConfig(
            enabled=_flag(tk_raw, "enabled", True),
            tickets_dir=tdir_str,
            sync_status=_flag(tk_raw, "sync_status", True),
            sync_notes=_flag(tk_raw, "sync_notes", True),
            auto_close=_flag(tk_raw, "auto_close", False),
            allow_agent_edits=_flag(tk_raw, "allow_agent_edits", False),
            redact_home_paths=_flag(tk_raw, "redact_home_paths", True),
        )
    else:
        raise DagValidationError("'tickets' must be a boolean or JSON object")

    if tickets_override:
        ov: dict[str, Any] = {}
        for k in ("enabled", "sync_status", "sync_notes", "auto_close", "allow_agent_edits", "redact_home_paths"):
            if k in tickets_override and tickets_override[k] is not None:
                ov[k] = bool(tickets_override[k])
        if ov:
            tickets_cfg = replace(tickets_cfg, **ov)

    if tickets_cfg.enabled:
        from .tickets import find_tickets_dir, load_tickets

        tdir_resolved = find_tickets_dir(repo_dir, tickets_cfg.tickets_dir)
        for n in nodes_tuple:
            for tid in n.tickets:
                validate_safe_id(tid, "ticket")
        if check_files:
            all_tk = load_tickets(repo_dir, tickets_dir=tickets_cfg.tickets_dir)
            missing_tk = sorted({tid for n in nodes_tuple for tid in n.tickets if tid not in all_tk})
            if missing_tk:
                raise DagValidationError(
                    f"Unknown tk ticket ID(s) under {tdir_resolved}: {', '.join(missing_tk)}"
                )

    holdout_vault = _parse_holdout_vault_config(
        data.get("holdout_vault"),
        data.get("reuse_budget"),
        base_dir=eff_base,
        repo_dir=repo_dir,
        run_dir=run_dir,
        add_dirs=add_dirs,
        check_files=check_files,
    )

    survey = _flag(data, "survey", False) or bool(survey_for and survey_for(run_dir))
    if survey and any(lane.fork_from for lane in lanes_tuple):
        raise DagValidationError("Choose an initial survey or an explicit fork_from briefing")
    spec = DagSpec(
        survey=survey,
        name=name,
        repo_dir=repo_dir,
        run_dir=run_dir,
        planner=planner,
        executor=executor,
        reviewer=reviewer,
        fixer=fixer,
        lanes=lanes_tuple,
        nodes=nodes_tuple,
        concurrency=concurrency,
        audit=audit,
        plan_path=plan_path,
        planner_template_file=plan_tmpl,
        review_template_file=rev_tmpl,
        fixer_template_file=fix_tmpl,
        add_dirs=add_dirs,
        source_path=source_path,
        stealer=stealer,
        steal=steal,
        default_stealer_skills=default_stealer_skills,
        fix_with=fix_with,
        watchdog=watchdog,
        hw_park=hw_park,
        failover=failover_cfg,
        tickets=tickets_cfg,
        holdout_vault=holdout_vault,
        resolved_manifest_dict=resolved_manifest_dict,
    )
    if survey:
        spec.survey_lane()
    if audit.enforce_capability_parity:
        warnings = check_capability_parity(spec)
        if warnings:
            raise DagValidationError("Capability parity check failed: " + "; ".join(warnings))
    return spec


LIGHT_HELPER_RE = re.compile(
    r"(?:^|[-_/.:@\s0-9])(flash[_-]?lite|flash|haiku|mini|nano|lite)(?:[0-9]*(?:$|[-_/.:@\s]))",
    re.IGNORECASE,
)
_OPENAI_O_RE = re.compile(r"(?:^|[-_/.])o[134](?:$|[-_/.])", re.IGNORECASE)


def _model_family(role: RoleConfig | None) -> str:
    if role is None or role.provider in {ProviderKind.COMMAND, ProviderKind.MOCK}:
        return "unknown"
    m = role.model.strip().lower()
    # Check model-name keywords before provider fallback to avoid misclassifying cross-family hosted models.
    if any(k in m for k in ("gpt", "astra", "codex")) or _OPENAI_O_RE.search(m):
        return "openai"
    if any(k in m for k in ("claude", "fable", "opus", "sonnet", "haiku")):
        return "anthropic"
    if any(k in m for k in ("gemini", "neon", "carbon", "hydrogen")):
        return "google"
    if role.provider == ProviderKind.CODEX:
        return "openai"
    if role.provider == ProviderKind.CLAUDE:
        return "anthropic"
    if role.provider == ProviderKind.AGY:
        return "google"
    return role.provider.value


def check_capability_parity(spec: DagSpec) -> list[str]:
    """Flag epistemic roles downgraded to light helper tiers (`flash`, `haiku`, `mini`, `nano`, `lite`)."""
    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    checks: list[tuple[str, RoleConfig | None]] = [
        ("planner", spec.planner),
        ("reviewer", spec.reviewer),
        ("stealer", spec.stealer),
    ]
    if spec.fix_with == "fixer":
        checks.append(("fixer", spec.fixer))
    for lane in spec.lanes:
        if lane.planner is not None:
            checks.append((f"lane:{lane.id}.planner", lane.planner))
        if lane.reviewer is not None:
            checks.append((f"lane:{lane.id}.reviewer", lane.reviewer))
        if spec.fix_with == "fixer" and lane.fixer is not None:
            checks.append((f"lane:{lane.id}.fixer", lane.fixer))
        if lane.stealer is not None:
            checks.append((f"lane:{lane.id}.stealer", lane.stealer))
        elif spec.steal.enabled and not spec.steal.disabled:
            eff_st = spec.effective_stealer(lane)
            checks.append((f"lane:{lane.id}.stealer(effective)", eff_st))
    for label, cfg in checks:
        if cfg is None or cfg.provider in {ProviderKind.COMMAND, ProviderKind.MOCK}:
            continue
        model = cfg.model.strip() if cfg.model else ""
        if model and LIGHT_HELPER_RE.search(model):
            key = (label, model)
            if key not in seen:
                seen.add(key)
                warnings.append(f"{label} uses light helper tier model {model!r} (provider={cfg.provider.value})")
        for idx, fb in enumerate(cfg.fallbacks):
            if fb.provider in {ProviderKind.COMMAND, ProviderKind.MOCK}:
                continue
            fb_model = fb.model.strip() if fb.model else ""
            if fb_model and LIGHT_HELPER_RE.search(fb_model):
                key = (f"{label}.fallbacks[{idx}]", fb_model)
                if key not in seen:
                    seen.add(key)
                    warnings.append(
                        f"{label}.fallbacks[{idx}] uses light helper tier model {fb_model!r} (provider={fb.provider.value})"
                    )
    for tier, targets in spec.failover.peers.items():
        if tier == "light" or tier.startswith("light:"):
            continue
        for idx, fb in enumerate(targets):
            if fb.provider in {ProviderKind.COMMAND, ProviderKind.MOCK}:
                continue
            fb_model = fb.model.strip() if fb.model else ""
            if fb_model and LIGHT_HELPER_RE.search(fb_model):
                key = (f"failover.peers.{tier}[{idx}]", fb_model)
                if key not in seen:
                    seen.add(key)
                    warnings.append(
                        f"failover.peers.{tier}[{idx}] uses light helper tier model {fb_model!r} (provider={fb.provider.value})"
                    )
    return warnings


def compute_provenance(spec: DagSpec) -> dict[str, Any]:
    """Record requested role models, per-lane critic-family disjointness, and capability-parity warnings."""
    roles: dict[str, dict[str, str]] = {}
    for name, cfg in (
        ("planner", spec.planner),
        ("executor", spec.executor),
        ("reviewer", spec.reviewer),
        ("fixer", spec.fixer),
        ("stealer", spec.stealer),
    ):
        if cfg is not None:
            roles[name] = {
                "provider": cfg.provider.value,
                "model": cfg.model or "(default)",
                "effort": cfg.effort.value,
                "mode": cfg.mode.value,
            }
    # Evaluate disjointness across all review-enabled lanes using effective executor vs effective reviewer.
    lane_disjoints: list[bool] = []
    for lane in spec.lanes:
        has_reviewable = any(spec.node_by_id[nid].review_enabled for nid in lane.nodes if nid in spec.node_by_id)
        if not has_reviewable:
            continue
        ef = _model_family(spec.effective_executor(lane))
        rf = _model_family(spec.effective_reviewer(lane))
        if ef != "unknown" and rf != "unknown":
            lane_disjoints.append(ef != rf)
    if not lane_disjoints:
        disjoint = "unknown"
    else:
        disjoint = "true" if all(lane_disjoints) else "false"
    return {
        "roles": roles,
        "critic_family_disjoint": disjoint,
        "capability_parity_warnings": check_capability_parity(spec),
    }
