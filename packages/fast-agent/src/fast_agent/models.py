"""Validated domain models, closed state enums, and lane-augmented DAG validation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
import json
import os
from pathlib import Path
import re
from typing import Any, Callable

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
    RUNNING = "RUNNING"
    FIXED = "FIXED"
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
        FixTag.PARTIAL,
        FixTag.NO_FIX_NEEDED,
        FixTag.SKIPPED,
        FixTag.FAILED,
    }
)


class StealTag(StrEnum):
    """Outcome of the optional `/steal` forensic follow-up that runs after a node's review/fix settles."""

    WAITING = "WAITING"
    PAUSED = "PAUSED"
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

    def to_dict(self) -> dict[str, Any]:
        return {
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
    steal_enabled: bool | None = None  # None inherits StealConfig.enabled
    verify_cmd: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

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

    @property
    def node_by_id(self) -> dict[str, NodeSpec]:
        return {n.id: n for n in self.nodes}

    @property
    def lane_by_id(self) -> dict[str, LaneSpec]:
        return {lane.id: lane for lane in self.lanes}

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
    rerun_required: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FixVerdict:
    """Structured outcome parsed from the hindsight-safe fixer's fix.json."""

    node_id: str
    status: FixTag
    summary: str
    addressed_errors: tuple[str, ...] = ()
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
        key in {"beacons", "lanes", "history", "transcripts", "runner.lock", "runner.pid", "events.jsonl",
                "git_baseline.json", "lane_sessions.json", "status.md", "dag_manifest.snapshot.json",
                "empty_mcp.json", "steal_index.md", "worker_jobs.json"}
        or key.endswith((".plan", ".review", ".recheck", ".fix", ".steal", ".override"))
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
    concurrency = ConcurrencyConfig(
        max_plan=int(conc_raw.get("max_plan", 3)),
        max_exec=int(conc_raw.get("max_exec", 6)),
        max_review=int(conc_raw.get("max_review", 3)),
        max_fix=int(conc_raw.get("max_fix", 2)),
        max_fix_rounds=int(conc_raw.get("max_fix_rounds", 1)),
        recheck_after_fix=_flag(conc_raw, "recheck_after_fix", True),
        abort_on_plan_abort=_flag(conc_raw, "abort_on_plan_abort", False),
        review_gating=str(conc_raw.get("review_gating", "declared")),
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

    audit_raw = data.get("audit", {})
    if not isinstance(audit_raw, dict):
        raise DagValidationError("audit must be a JSON object")
    audit = AuditPolicy(
        forbid_repo_edits=_flag(audit_raw, "forbid_repo_edits", True),
        allow_git_paths=_strings(audit_raw, "allow_git_paths"),
        required_artifacts=_strings(audit_raw, "required_artifacts", ("verdict.json",)),
        check_python_syntax=_flag(audit_raw, "check_python_syntax", True),
        fail_closed_on_hard_invariants=_flag(audit_raw, "fail_closed_on_hard_invariants", True),
        verify_cmd=_strings(audit_raw, "verify_cmd"),
        verify_timeout_s=int(audit_raw.get("verify_timeout_s", 120)),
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
        nodes_list.append(
            NodeSpec(
                id=nid,
                lane=lane_id,
                title=str(item.get("title", nid)),
                prompt_file=pfile,
                prompt_text=ptext,
                command=cmd,
                wave=int(item.get("wave", 0)),
                priority=int(item.get("priority", item.get("prio", 10))),
                tickets=tuple(str(t) for t in item.get("tickets", ())),
                hard_deps=hard_deps,
                soft_deps=soft_deps,
                wait_review_of=wait_rev,
                plan_after=plan_after,
                wait_plan_before_exec=_flag(item, "wait_plan_before_exec", True),
                timeout_s=timeout_s,
                steal_enabled=_flag(item, "steal_enabled", False) if "steal_enabled" in item else None,
                verify_cmd=_strings(item, "verify_cmd"),
                metadata=dict(item.get("metadata", {})),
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

            lanes_list.append(
                LaneSpec(
                    id=lid,
                    name=str(lraw.get("name", lid)),
                    nodes=ln_nodes,
                    fork_from=base.lower() if base else None,
                    skills=skill_paths,
                    skill_names=skill_names,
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
    )
    if survey:
        spec.survey_lane()
    return spec
