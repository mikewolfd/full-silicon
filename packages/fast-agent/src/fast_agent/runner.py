"""Warm-lane beacon-gated DAG runner with pipelined deep-plan mini-planners, blind reviews, fixers, and steal follow-ups.

Beacons on disk are the single source of truth: every "what is left to do for node X" decision is derived from them
(see `next_review_step`), both in a live run and after `--resume`, so a pause, detach, crash, or stop never loses or
double-runs work.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
import json
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Mapping

from .audit import (
    GitBaseline,
    PreAuditResult,
    _git_unexpected_changes,
    capture_git_baseline,
    load_git_baseline,
    save_git_baseline,
    parse_exec_verdict,
    parse_fix_verdict,
    parse_plan_verdict,
    parse_review_verdict,
    parse_steal_verdict,
    run_deterministic_pre_audit,
)
from .beacons import BeaconStore, RunnerBusyError, atomic_write_text, utc_now_iso, write_node_report
from .evidence import archive_outputs, digest, evidence_files
from .hw import reconcile_jobs, worker_owner
from .models import (
    AuditPolicy,
    DagValidationError,
    DagSpec,
    ExecTag,
    FixTag,
    LaneSpec,
    NodeSpec,
    PermissionMode,
    PlanTag,
    ProviderKind,
    ReviewTag,
    ReviewVerdict,
    RoleConfig,
    StealTag,
    TERMINAL_EXEC_TAGS,
    TERMINAL_FIX_TAGS,
    TERMINAL_PLAN_TAGS,
    TERMINAL_REVIEW_TAGS,
    TERMINAL_STEAL_TAGS,
)
from .prompts import (
    build_continuation_prompt,
    build_exec_prompt,
    build_fixer_prompt,
    build_planner_prompt,
    build_review_prompt,
    build_steal_prompt,
    build_survey_prompt,
    lane_for_role,
)
from .providers import (
    MockProviderBackend,
    ProcessTracker,
    ProviderBackend,
    ProviderRequest,
    ProviderResult,
    SubprocessProviderBackend,
    detect_loopback_proxy,
    is_transient_error,
)

__all__ = [
    "DagRunner",
    "PlanReadyDecision",
    "ReadyDecision",
    "ReviewStep",
    "RunSummary",
    "RunnerBusyError",
    "evaluate_node_readiness",
    "evaluate_plan_readiness",
    "next_review_step",
]

# Returned by `_invoke_pausable` instead of a result when the run stops or detaches.
STOP = "STOP"
DETACH = "DETACH"
REEVALUATE = "REEVALUATE"
# A failed resumed turn is retried cold only if it failed this fast without emitting a session (stale session).
STALE_RESUME_MAX_S = 120.0


class ReadyDecision(StrEnum):
    WAIT = "WAIT"
    RUN = "RUN"
    SKIP_UPSTREAM_KILL = "SKIP_UPSTREAM_KILL"
    ABORT_BY_PLAN = "ABORT_BY_PLAN"
    STOP = "STOP"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


class PlanReadyDecision(StrEnum):
    WAIT = "WAIT"
    RUN = "RUN"
    SKIP_UPSTREAM_KILL = "SKIP_UPSTREAM_KILL"
    STOP = "STOP"


class ReviewStep(StrEnum):
    REVIEW = "REVIEW"
    FIX = "FIX"
    RECHECK = "RECHECK"
    DONE = "DONE"


def evaluate_plan_readiness(
    node: NodeSpec,
    *,
    dep_tags: Mapping[str, ExecTag | None],
    review_done: Mapping[str, bool],
    stop_requested: bool,
) -> PlanReadyDecision:
    """Pure decision function deciding whether a node's pipelined mini-planner can start."""
    if stop_requested:
        return PlanReadyDecision.STOP
    # Fail fast if any hard_dep is already definitively killed (and reviewed if required).
    for d in node.hard_deps:
        tag = dep_tags.get(d)
        if tag in {ExecTag.KILL, ExecTag.SKIPPED_UPSTREAM_KILL, ExecTag.ERROR, ExecTag.STOPPED}:
            if d not in node.wait_review_of or review_done.get(d, False):
                return PlanReadyDecision.SKIP_UPSTREAM_KILL
    if all(dep_tags.get(d) in TERMINAL_EXEC_TAGS for d in node.plan_after):
        return PlanReadyDecision.RUN
    return PlanReadyDecision.WAIT


def evaluate_node_readiness(
    node: NodeSpec,
    *,
    dep_tags: Mapping[str, ExecTag | None],
    review_done: Mapping[str, bool],
    plan_done: bool,
    plan_tag: PlanTag | None,
    abort_on_plan_abort: bool,
    manual_override: ExecTag | None,
    stop_requested: bool,
) -> ReadyDecision:
    """Pure decision function deciding whether a node can execute, skip, abort, or wait."""
    if stop_requested:
        return ReadyDecision.STOP
    if manual_override is not None and manual_override.is_terminal:
        return ReadyDecision.MANUAL_OVERRIDE

    # Check whether any hard dep is definitively non-PROCEED.
    killed_hard = [
        d
        for d in node.hard_deps
        if dep_tags.get(d) in {ExecTag.KILL, ExecTag.SKIPPED_UPSTREAM_KILL, ExecTag.ERROR, ExecTag.STOPPED}
    ]
    if killed_hard and all(review_done.get(d, False) for d in killed_hard if d in node.wait_review_of):
        return ReadyDecision.SKIP_UPSTREAM_KILL

    if not all(dep_tags.get(d) in TERMINAL_EXEC_TAGS for d in node.all_deps):
        return ReadyDecision.WAIT
    if not all(review_done.get(d, False) for d in node.wait_review_of):
        return ReadyDecision.WAIT

    # Re-check hard deps after wait_review_of finished (fixer might have flipped a beacon).
    if any(dep_tags.get(d) != ExecTag.PROCEED for d in node.hard_deps):
        return ReadyDecision.SKIP_UPSTREAM_KILL

    if node.plan_enabled and node.wait_plan_before_exec:
        if not plan_done:
            return ReadyDecision.WAIT
        if abort_on_plan_abort and plan_tag == PlanTag.ABORT:
            return ReadyDecision.ABORT_BY_PLAN

    return ReadyDecision.RUN


def next_review_step(
    *,
    review_enabled: bool,
    review_tag: ReviewTag | None,
    fix_enabled: bool,
    fix_tag: FixTag | None,
    fix_round: int,
    recheck_tag: ReviewTag | None,
    recheck_round: int,
    recheck_after_fix: bool,
    max_fix_rounds: int,
) -> tuple[ReviewStep, int]:
    """Pure reducer: the next review/fix/recheck step for a node whose exec has settled, from its beacons alone.

    Returns (step, fix_round). Used by the live run and by `--resume`, so both always agree on what is left.
    """
    if not review_enabled:
        return ReviewStep.DONE, 0
    if review_tag not in TERMINAL_REVIEW_TAGS:
        return ReviewStep.REVIEW, 0
    if review_tag != ReviewTag.NEEDS_FIX or not fix_enabled or max_fix_rounds <= 0:
        return ReviewStep.DONE, 0
    if fix_tag in {None, FixTag.WAITING_REVIEW}:
        return ReviewStep.FIX, 1
    if fix_tag in {FixTag.RUNNING, FixTag.PAUSED}:
        return ReviewStep.FIX, max(1, fix_round)
    if fix_tag != FixTag.FIXED or not recheck_after_fix:
        return ReviewStep.DONE, 0
    if recheck_tag not in TERMINAL_REVIEW_TAGS or recheck_round != fix_round:
        return ReviewStep.RECHECK, fix_round
    if recheck_tag == ReviewTag.NEEDS_FIX and fix_round < max_fix_rounds:
        return ReviewStep.FIX, fix_round + 1
    return ReviewStep.DONE, 0


def _archive(path: Path) -> None:
    """Move a previous attempt's output aside so a fresh attempt can never be judged by stale files."""
    if path.is_file():
        path.replace(path.with_name(f"{path.stem}.prev{path.suffix}"))


@dataclass(frozen=True)
class RunSummary:
    """Final aggregate outcome returned by DagRunner.run()."""

    name: str
    run_dir: Path
    exec_counts: dict[str, int]
    review_counts: dict[str, int]
    plan_counts: dict[str, int]
    steal_counts: dict[str, int]
    elapsed_s: float
    stopped: bool
    paused: bool
    ok: bool
    invalidated_nodes: tuple[str, ...] = ()


class DagRunner:
    """Executes a validated DagSpec across persistent warm lanes with beacon gating."""

    def __init__(
        self,
        spec: DagSpec,
        *,
        backend: ProviderBackend | None = None,
        retry_backoff_base_s: float | None = None,
        poll_interval_s: float = 1.0,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.spec = spec
        self.backend = backend or SubprocessProviderBackend()
        self.store = BeaconStore(spec.run_dir, spec=spec)
        self.tracker = ProcessTracker()
        if retry_backoff_base_s is None:
            retry_backoff_base_s = 0.01 if isinstance(self.backend, MockProviderBackend) else 30.0
        self.retry_backoff_base_s = max(0.0, retry_backoff_base_s)
        self.poll_interval_s = poll_interval_s
        self._event_sink = event_sink

        self._plan_sem = threading.Semaphore(spec.concurrency.max_plan)
        self._exec_sem = threading.Semaphore(spec.concurrency.max_exec)
        self._review_sem = threading.Semaphore(spec.concurrency.max_review)
        self._fix_sem = threading.Semaphore(spec.concurrency.max_fix)
        self._steal_sem = threading.Semaphore(spec.steal.max_concurrent)

        self._node_map = spec.node_by_id
        self._lane_map = spec.lane_by_id
        self._git_baseline: GitBaseline | None = None
        self._settled_at_pass_start: frozenset[str] = frozenset()
        self._signals_seen = 0
        self._backend_mode = "mock" if isinstance(self.backend, MockProviderBackend) else "live"
        self._cleanup_failed = False
        self._detach_latched = False
        # One provider process per warm session at a time (e.g. a fix turn reuses the executor's session).
        self._session_locks: dict[tuple[str, str], threading.RLock] = {}
        self._session_locks_guard = threading.Lock()

    # ------------------------------------------------------------------ helpers

    def _emit(self, kind: str, node_id: str, **data: Any) -> None:
        rec = self.store.log_event(kind, node_id, **data)
        if self._event_sink is not None:
            self._event_sink(rec)

    def _reconcile(self, reason: str, owner: str | None = None, *, prior: dict[str, Any] | None = None) -> None:
        roles = ("exec", "fix", "plan", "review", "recheck", "steal", "verify")
        # Use the owning run's configuration even when a new manifest replaces it.
        rid = prior["run_id"] if prior else self.store.run_id
        mock = (prior.get("backend") if prior else self._backend_mode) == "mock"
        survey = prior.get("survey") if prior else self.spec.survey
        pending = self.store.cleanup_pending
        if owner and not mock:
            owners = {owner}
        else:
            # Only configured verifiers can launch jobs in mock runs.
            nodes = ((item["id"], item.get("has_verifier", True)) for item in prior["nodes"]) if prior else (
                (n.id, n.verify_cmd or self.spec.audit.verify_cmd) for n in self.spec.nodes
            )
            owners = {
                worker_owner(rid, nid, role) for nid, has_verifier in nodes if not mock or has_verifier
                for role in (("verify",) if mock else roles)
            }
            if survey and not mock:
                owners.add(worker_owner(rid, ".survey", "survey"))
            if owner:
                owners.intersection_update({owner})
        if not owners and (owner or not pending.exists()):
            return
        try:
            jobs = reconcile_jobs(self.spec.repo_dir, owners, reason, pending)
            if owner is None:
                pending.unlink(missing_ok=True)  # only a full sweep discharges the run's obligation
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            self._cleanup_failed = True
            pending.touch()
            self._emit("WORKER_CLEANUP_FAILED", "ALL", reason=reason, error=str(exc))
            raise DagValidationError("Cannot confirm that previous fast-worker jobs have stopped") from exc
        if jobs:
            self._emit("WORKER_JOBS_CANCELLED", "ALL", jobs=jobs, reason=reason)

    def _add_dirs_for_lane(self, lane: LaneSpec, node: NodeSpec, role: str) -> tuple[Path, ...]:
        if role == "survey":
            return ()
        dirs = [self.spec.run_dir / node.id] if role in {"review", "recheck"} else [self.spec.run_dir]
        for d in self.spec.add_dirs:
            if d not in dirs:
                dirs.append(d)
        for sp in (*lane.skills, *self.spec.role_skill_paths(lane)):
            parent = sp.parent
            if parent not in dirs:
                dirs.append(parent)
        return tuple(dirs)

    def _audit_policy(self) -> AuditPolicy:
        policy = self.spec.audit
        if self.spec.steal.enabled and self.spec.steal.create_tickets:
            # Tickets filed by steal follow-ups are expected repo writes, not a node's forbidden edit.
            policy = replace(policy, allow_git_paths=(*policy.allow_git_paths, ".tickets/**"))
        return policy

    def _check_checkout(self) -> None:
        """Reviews and advisory turns must respect the same Git rules as execution."""
        if self._git_baseline is None:
            return
        changes = _git_unexpected_changes(
            self.spec.repo_dir, self._audit_policy().allow_git_paths, self._git_baseline, (self.spec.run_dir,),
        )
        if changes:
            raise DagValidationError("Unexpected checkout changes: " + ", ".join(changes[:5]))

    def _pre_audit(self, node: NodeSpec) -> PreAuditResult:
        owner = worker_owner(self.store.run_id, node.id, "verify")
        audit = run_deterministic_pre_audit(
            repo_dir=self.spec.repo_dir,
            node_dir=self.spec.run_dir / node.id,
            node=node,
            policy=self._audit_policy(),
            git_baseline=self._git_baseline,
            exclude_dirs=(self.spec.run_dir,),
            tracker=self.tracker,
            should_pause=lambda: self.store.is_immediate_pause(node.lane) or self.store.stop_requested(),
            worker_owner=owner,
            previous_verifier_outputs=self.store.read_json(node.id).get("audit", {}).get("verifier_outputs"),
        )
        if audit.verify_cmd_rc:
            self._reconcile("Verifier interrupted or failed", owner)
        return audit

    def _saved_audit(self, node: NodeSpec) -> PreAuditResult:
        data = self.store.read_json(node.id)
        saved = data.get("audit")
        if not saved:
            # Never rebuild evidence from changed files for an audited decision.
            if data.get("tag") in {ExecTag.PROCEED, ExecTag.KILL}:
                raise ValueError("Missing execution audit")
            return self._pre_audit(node)
        return PreAuditResult(**saved)

    def _check_evidence(self, node: NodeSpec) -> None:
        """Compare against the host snapshot, never a provider's claim about its own files."""
        data = self.store.read_json(node.id)
        tag = self.store.read_exec_tag(node.id, allow_override=False)
        if tag not in {ExecTag.PROCEED, ExecTag.KILL}:
            return
        if tag == ExecTag.KILL and data.get("aborted_by_plan"):
            return  # A planner veto has no execution outputs.
        if data.get("tag") != tag or data.get("rc") or data.get("timed_out"):
            raise ValueError(f"Inconsistent execution evidence for {node.id}")
        audit = self._saved_audit(node)
        # Failed checks can justify KILL. Fallback tasks still rely on the original files.
        must_pass = tag == ExecTag.PROCEED and self.spec.audit.fail_closed_on_hard_invariants
        if ((must_pass and not audit.passed)
                or audit.evidence_digest != digest(evidence_files(self.spec.run_dir / node.id))):
            raise ValueError(f"Audit failed or evidence changed for {node.id}")

    def _inputs(self, node: NodeSpec) -> dict[str, list[Any]]:
        # A same-tag fix still changes the meaning of a previously prepared plan.
        return {
            d: [self.store.read_exec_tag(d), self.store.read_json(d).get("revision", 0)]
            for d in dict.fromkeys(node.all_deps + node.plan_after)
        }

    def _plan_stale(self, node: NodeSpec) -> bool:
        if not node.plan_enabled:
            return False
        tag = self.store.read_plan_tag(node.id)
        plan = self.store.read_json(f"{node.id}.plan")
        if tag == PlanTag.SKIPPED and plan.get("upstream_killed"):
            return all(self.store.read_exec_tag(d) == ExecTag.PROCEED for d in node.hard_deps)
        if tag not in {PlanTag.READY, PlanTag.ABORT}:
            return False
        now = self._inputs(node)
        prior = plan.get("inputs", {})
        for dep, (tag, revision) in now.items():
            if dep not in prior:
                return True
            before, version = prior[dep]
            if version != revision or (before != tag and (before in TERMINAL_EXEC_TAGS or plan.get("tag") == PlanTag.ABORT)):
                return True
        return False

    def _inputs_being_fixed(self, dependencies: tuple[str, ...]) -> bool:
        # Async reviews may overlap execution. An active writer has no
        # publishable evidence until its post-fix audit has finished.
        return any(
            self.store.read_fix_tag(d) in {FixTag.RUNNING, FixTag.PAUSED} and not self.store.has_override(d)
            for d in dependencies
        )

    def _plan_done(self, node: NodeSpec) -> bool:
        if not node.plan_enabled:
            return True
        return self.store.read_plan_tag(node.id) in TERMINAL_PLAN_TAGS

    def _review_gate(self, node: NodeSpec) -> dict[str, bool]:
        """Which wait_review_of reviews have settled; with review_gating "none" reviews never block."""
        if self.spec.concurrency.review_gating == "none":
            return {d: True for d in node.wait_review_of}
        return {d: self._review_settled(d) for d in node.wait_review_of}

    def _review_unresolved(self, nid: str) -> bool:
        """The review failed (unreviewed), or said NEEDS_FIX and no fix (with a clean recheck, when on) resolved it."""
        rtag = self.store.read_review_tag(nid)
        if rtag == ReviewTag.ERROR:
            return True
        if rtag != ReviewTag.NEEDS_FIX:
            return False
        if self.store.read_fix_tag(nid) != FixTag.FIXED:
            return True
        return self.spec.concurrency.recheck_after_fix and self.store.read_recheck_tag(nid) in {ReviewTag.NEEDS_FIX, ReviewTag.ERROR}

    def _review_settled(self, nid: str) -> bool:
        """Review cycle finished AND closed out (fix beacon terminal, unresolved PROCEED already failed closed)."""
        node = self._node_map[nid]
        exec_tag = self.store.read_exec_tag(nid, allow_override=True)
        if self.store.has_override(nid) and exec_tag in TERMINAL_EXEC_TAGS:
            return True  # operator decision: never wait on a review for it
        if exec_tag == ExecTag.STOPPED:
            return True  # a cleared override cannot leave a lane waiting on nonexistent execution
        if exec_tag not in TERMINAL_EXEC_TAGS or self._next_review_step(node)[0] != ReviewStep.DONE:
            return False
        if node.review_enabled and self.store.read_fix_tag(nid) not in TERMINAL_FIX_TAGS:
            return False
        return not (exec_tag == ExecTag.PROCEED and self._review_unresolved(nid))

    def _next_review_step(self, node: NodeSpec) -> tuple[ReviewStep, int]:
        lane = self._lane_map[node.lane]
        rev_cfg = self.spec.effective_reviewer(lane)
        fix_cfg = self.spec.effective_fixer(lane)
        nid = node.id
        return next_review_step(
            review_enabled=node.review_enabled and rev_cfg is not None,
            review_tag=self.store.read_review_tag(nid),
            fix_enabled=node.fix_enabled and fix_cfg is not None,
            fix_tag=self.store.read_fix_tag(nid),
            fix_round=int(self.store.read_json(f"{nid}.fix").get("round") or 1),
            recheck_tag=self.store.read_recheck_tag(nid),
            recheck_round=int(self.store.read_json(f"{nid}.recheck").get("round") or 0),
            recheck_after_fix=self.spec.concurrency.recheck_after_fix,
            max_fix_rounds=self.spec.concurrency.max_fix_rounds,
        )

    def _steal_pending(self, node: NodeSpec) -> bool:
        """Enabled and not yet settled; a SKIPPED-because-disabled beacon counts as pending once `--steal` is on."""
        if not self.spec.steal_enabled_for(node):
            return False
        tag = self.store.read_steal_tag(node.id)
        if tag == StealTag.SKIPPED and self.store.read_json(f"{node.id}.steal").get("disabled"):
            return True
        return tag not in TERMINAL_STEAL_TAGS

    def _session_lock(self, lane_id: str, key: str) -> threading.RLock:
        with self._session_locks_guard:
            return self._session_locks.setdefault((lane_id, key), threading.RLock())

    def _detaching(self) -> bool:
        """Latched: once any worker sees a detach request, the whole run winds down even if the flag is cleared."""
        if not self._detach_latched and self.store.is_detach_pause():
            self._detach_latched = True
        return self._detach_latched

    def _retry_file(self, node: NodeSpec, role: str) -> Path:
        return self.store.beacons_dir / ".retries" / self.store.run_id / node.id / f"{role}.json"

    def _schedule_retry(
        self, node: NodeSpec, role: str, attempt: int, reason: str, *, cold_fallback_used: bool = False,
    ) -> None:
        """Persist the retry budget and wall-clock deadline before allowing a detach."""
        delay = min(120.0, self.retry_backoff_base_s * (2 ** max(0, min(attempt - 1, 12))))
        state = {"attempt": attempt, "fallback_used": cold_fallback_used, "retry_at": time.time() + delay}
        atomic_write_text(self._retry_file(node, role), json.dumps(state))
        self._emit("RETRY_COOLDOWN", node.id, lane=node.lane, role=role, attempt=attempt,
                   backoff_s=delay, reason=reason)

    def _await_retry(self, node: NodeSpec, role: str, deadline: float) -> str:
        # Keep the sleep bounded across system clock changes.
        until = time.monotonic() + min(120.0, max(0.0, deadline - time.time()))
        while (remaining := until - time.monotonic()) > 0:
            if self.store.stop_requested():
                return STOP
            if self._detaching():
                return DETACH
            self.store.wait_for_change(min(self.poll_interval_s, remaining))
        self._reconcile(f"{node.id} {role} before retry", worker_owner(self.store.run_id, node.id, role))
        return "CONTINUE"

    # ------------------------------------------------------------------ provider invocation

    def _invoke_role_locked(
        self,
        *,
        node: NodeSpec,
        lane: LaneSpec,
        role: str,
        role_config: RoleConfig,
        cold_prompt: str,
        warm_prompt: str,
        log_file: Path,
        timeout_s: int,
        command: tuple[str, ...],
        skey: str,
    ) -> ProviderResult:
        resume_sid = (
            self.store.get_lane_session(lane.id, skey)
            if (role_config.warm_resume and role_config.provider in {ProviderKind.CODEX, ProviderKind.CLAUDE, ProviderKind.MOCK})
            else None
        )
        use_resume = bool(resume_sid)
        parent = lane.fork_from if not command and skey == lane.exec_session_key(node.id) else None
        fork_sid = parent if role == "exec" and not use_resume else None
        add_dirs = self._add_dirs_for_lane(lane, node, role)
        node_dir = self.spec.run_dir / node.id
        owner = worker_owner(self.store.run_id, node.id, role)
        logs = self.spec.run_dir / "transcripts" / self.store.run_id / node.id
        log_file = logs / log_file.name
        atomic_write_text(logs / f"{role}_prompt_cold.md", cold_prompt)
        if use_resume:
            atomic_write_text(logs / f"{role}_prompt_warm.md", warm_prompt)

        req = ProviderRequest(
            node_id=node.id,
            lane_id=lane.id,
            role=role,
            role_config=role_config,
            repo_dir=self.spec.repo_dir,
            run_dir=self.spec.run_dir,
            node_dir=node_dir,
            prompt_text=warm_prompt if use_resume else cold_prompt,
            log_file=log_file,
            timeout_s=timeout_s,
            resume_session=resume_sid,
            fork_session=fork_sid,
            add_dirs=add_dirs,
            command=command,
            worker_owner=owner,
            run_name=f"fa-{lane.id.lower()}-{node.id.lower()}-{role}",
        )
        res = self.backend.invoke(
            req,
            self.tracker,
            should_pause=lambda lid=lane.id: self.store.is_immediate_pause(lid) or self.store.stop_requested(),
        )
        if res.timed_out and res.rc == 0:
            res = replace(res, rc=-1)
        with self.store.transaction():
            if parent:
                # A new branch must identify itself, including when interrupted.
                # Never save the briefing as a writable continuation.
                sid = res.session_id
                invalid = sid and (
                    not self.store.is_child_session(sid, lane.id, skey)
                    or (use_resume and sid != resume_sid)
                    or (not use_resume and not self.store.claim_child(sid))
                )
                if invalid or (not sid and not res.rc and not res.paused):
                    self._emit("INVALID_CHILD_SESSION", node.id, lane=lane.id)
                    res = replace(res, rc=-1, session_id=None, stderr_tail="Missing or inconsistent child session ID")
            if res.session_id and role_config.warm_resume:
                self.store.set_lane_session(lane.id, skey, res.session_id)
        if res.paused or res.rc:
            self._reconcile(f"{node.id} {role} interrupted or failed", owner)
        return replace(res, resumed=use_resume)

    def _wait_while_paused(
        self,
        lane_id: str,
        node_id: str,
        *,
        on_enter_pause: Callable[[], None],
    ) -> str:
        """Block cleanly while lane/global pause is active. Returns 'CONTINUE', DETACH, or STOP."""
        entered = False
        if self._detaching():
            on_enter_pause()
            return DETACH
        while self.store.is_paused(lane_id):
            if self.store.stop_requested():
                return STOP
            if self._detaching():
                if not entered:
                    on_enter_pause()
                return DETACH
            if not entered:
                on_enter_pause()
                self._emit("NODE_PAUSED", node_id, lane=lane_id)
                entered = True
            self.store.wait_for_change(self.poll_interval_s)
        if self.store.stop_requested():
            return STOP
        if entered:
            self._emit("NODE_RESUMED", node_id, lane=lane_id)
        return "CONTINUE"

    def _invoke_pausable(
        self,
        *,
        node: NodeSpec,
        lane: LaneSpec,
        role: str,
        role_config: RoleConfig,
        sem: threading.Semaphore,
        prompts: Callable[[bool], tuple[str, str]],
        on_hold: Callable[[], None],
        on_start: Callable[[bool], None],
        on_paused: Callable[[ProviderResult], None],
        log_file: Path,
        timeout_s: int,
        session_role_key: str | None = None,
        continued: bool = False,
        command: tuple[str, ...] = (),
        precheck: Callable[[], bool] | None = None,
    ) -> ProviderResult | str:
        """The one pause-aware way to run any role turn.

        Holds before starting while a graceful pause is active (`on_hold` writes the PAUSED-before beacon). On an
        immediate pause, `on_paused` checkpoints the session and the same session continues after resume with the
        continuation prompt (`prompts(True)`). The semaphore is held only while the provider runs. Returns the
        result, or STOP / DETACH; the PAUSED beacons left behind are what `--resume` picks up.
        """
        skey = session_role_key or role
        if continued:
            suffix = "" if role == "exec" else f".{role}"
            checkpoint = self.store.read_json(node.id + suffix)
            saved_id = self.store.get_lane_session(lane.id, skey)
            continued = bool(role_config.warm_resume and saved_id and saved_id == checkpoint.get("session_id"))
        if role in {"exec", "fix"}:
            state = self.store.read_json(node.id if role == "exec" else f"{node.id}.fix")
            if state.get("pending_audit"):
                return ProviderResult(**state["pending_audit"])
        noop: Callable[[], None] = lambda: None  # noqa: E731
        hold = noop if continued else on_hold  # a mid-turn checkpoint must survive any later hold
        retry_file = self._retry_file(node, role)
        node_dir = self.spec.run_dir / node.id
        while True:
            pending = json.loads(retry_file.read_text(encoding="utf-8")) if retry_file.is_file() else {}
            attempt = pending.get("attempt", 0)
            cold_fallback_used = pending.get("fallback_used", False)
            if pending:
                wait = self._await_retry(node, role, pending["retry_at"])
                if wait != "CONTINUE":
                    return wait
            gate = self._wait_while_paused(lane.id, node.id, on_enter_pause=hold)
            if gate != "CONTINUE":
                return gate
            # Session first, then the role's slot: a turn queued behind another turn on the same session (a fix
            # behind the lane's exec) holds no slot and is never shown RUNNING before it actually starts.
            with self._session_lock(lane.id, skey), sem:
                if self.store.stop_requested():
                    return STOP
                if self.store.is_paused(lane.id):
                    continue  # paused while queued: hold again before starting
                with self.store.transaction():
                    if precheck is not None and not precheck():
                        return REEVALUATE
                    on_start(continued)
                cold, warm = prompts(continued)
                if role == "fix":
                    before_fix = digest(evidence_files(node_dir))
                res = self._invoke_role_locked(
                    node=node,
                    lane=lane,
                    role=role,
                    role_config=role_config,
                    cold_prompt=cold,
                    warm_prompt=warm,
                    log_file=log_file,
                    timeout_s=timeout_s,
                    command=command,
                    skey=skey,
                )
                stale_resume = (res.rc and not res.paused and res.resumed and not cold_fallback_used
                                and not is_transient_error(res) and not res.timed_out
                                and not res.session_id and res.elapsed_s < STALE_RESUME_MAX_S)
                if stale_resume:
                    self.store.forget_lane_session(lane.id, skey)
            if not res.paused:
                # Reviews own their single retry, including malformed output.
                retry = (attempt < role_config.max_retries and (is_transient_error(res) or res.timed_out)
                         and role_config.provider != ProviderKind.COMMAND and role not in {"review", "recheck"})
                if not stale_resume and not retry:
                    retry_file.unlink(missing_ok=True)
                    return res
                if role == "fix":
                    _archive(node_dir / "fix.json")
                    if digest(evidence_files(node_dir)) != before_fix:
                        return res  # never rerun a fixer over partial edits
                elif role == "steal":
                    _archive(node_dir / "steal" / "steal.json")
                # No semaphore or session lock is held during cooldown. Every
                # subsequent attempt goes through the full readiness check.
                reason = "stale session" if stale_resume else "timeout" if res.timed_out else "transient failure"
                if stale_resume:
                    cold_fallback_used = True
                    self._emit("RESUME_FALLBACK_COLD", node.id, lane=lane.id, role=role)
                else:
                    attempt += 1
                    self._emit("TRANSIENT_RETRY", node.id, lane=lane.id, role=role, attempt=attempt)
                self._schedule_retry(node, role, attempt, reason, cold_fallback_used=cold_fallback_used)
                continued = False
                hold = on_hold
                continue
            if role_config.warm_resume and res.session_id:
                continued = True
                self._emit(f"{role.upper()}_PAUSED_MID_TURN", node.id, lane=lane.id, session_id=res.session_id)
                on_paused(res)
            else:
                # Interrupted before the agent emitted a session: there is no turn to continue, so record a
                # plain hold and re-send the full prompt after resume.
                self._emit(f"{role.upper()}_PAUSED_BEFORE_SESSION", node.id, lane=lane.id)
                if not continued:
                    on_hold()
            hold = noop  # never overwrite the checkpoint just written
            if self.store.stop_requested():
                return STOP

    # ------------------------------------------------------------------ planner lane

    def _plan_lane_worker(self, lane: LaneSpec, *, resume: bool) -> None:
        """Pipelined async /deep-plan mini-planner running ahead of execution on lane P_k."""
        for nid in lane.nodes:
            if self._plan_node(self._node_map[nid], lane, resume=resume) in {STOP, DETACH}:
                return

    def _plan_node(self, node: NodeSpec, lane: LaneSpec, *, resume: bool = False) -> str | None:
        """A planner failure is advisory, including during a blocking plan refresh."""
        nid = node.id
        try:
            if resume and self.store.read_plan_tag(nid) in TERMINAL_PLAN_TAGS:
                return None
            planner_cfg = self.spec.effective_planner(lane)
            if resume and nid in self._settled_at_pass_start:
                self.store.write_plan(nid, PlanTag.SKIPPED, "Exec already settled", {"lane": lane.id})
            elif not node.plan_enabled or planner_cfg is None:
                self.store.write_plan(nid, PlanTag.SKIPPED, "Mini-planner disabled", {"lane": lane.id})
            else:
                return self._invoke_plan(node, lane, planner_cfg)
        except Exception as exc:
            self._emit("PLAN_EXCEPTION", nid, lane=lane.id, error=repr(exc))
            self.store.write_plan(nid, PlanTag.ERROR, repr(exc)[:180], {"lane": lane.id})
        finally:
            self.store.notify_all()
        return None

    def _invoke_plan(self, node: NodeSpec, lane: LaneSpec, planner_cfg: RoleConfig) -> str | None:
        nid = node.id
        node_dir = self.spec.run_dir / nid
        # Wait for plan_after deps (pipelined ahead of hard_deps).
        while True:
            if self._detaching():
                return DETACH
            if not node.wait_plan_before_exec:
                cur = self.store.read_exec_tag(nid, allow_override=False)
                if cur == ExecTag.RUNNING or cur in TERMINAL_EXEC_TAGS:
                    # The executor does not wait for this plan and has already started: a plan now is useless,
                    # and waiting here would block the planner's later nodes.
                    self.store.write_plan(nid, PlanTag.SKIPPED, "Exec started before plan_after deps settled", {"lane": lane.id})
                    return None
            dep_tags = {d: self.store.read_exec_tag(d, allow_override=True) for d in set(node.hard_deps) | set(node.plan_after)}
            decision = evaluate_plan_readiness(
                node,
                dep_tags=dep_tags,
                review_done=self._review_gate(node),
                stop_requested=self.store.stop_requested(),
            )
            if decision == PlanReadyDecision.STOP:
                return STOP  # leave the plan unfinished; --resume runs it
            if self._inputs_being_fixed(node.all_deps + node.plan_after):
                self.store.wait_for_change(self.poll_interval_s)
                continue
            if decision == PlanReadyDecision.SKIP_UPSTREAM_KILL:
                self.store.write_plan(nid, PlanTag.SKIPPED, "Upstream hard_dep killed", {"lane": lane.id, "upstream_killed": True})
                return None
            if decision == PlanReadyDecision.RUN:
                break
            self.store.wait_for_change(self.poll_interval_s)

        role_lane = lane_for_role(lane, planner_cfg)
        continued = bool(
            self.store.read_plan_tag(nid) == PlanTag.PAUSED and self.store.read_json(f"{nid}.plan").get("paused_mid_turn")
        )
        inputs = self.store.read_json(f"{nid}.plan").get("inputs") if continued else None
        if inputs is None:
            inputs = self._inputs(node)
        upstream = {d: str(t or "MISSING") for d, (t, _) in inputs.items()}
        if not continued:
            _archive(node_dir / "mini_plan.json")
            _archive(node_dir / "mini_plan.md")

        def prompts(continued: bool) -> tuple[str, str]:
            cold = build_planner_prompt(self.spec, role_lane, node, upstream_tags=upstream, is_warm=False)
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="plan")
                if continued
                else build_planner_prompt(self.spec, role_lane, node, upstream_tags=upstream, is_warm=True)
            )
            return cold, warm

        def on_start(continued: bool) -> None:
            warm = bool(self.store.get_lane_session(lane.id, "plan"))
            self.store.write_plan(nid, PlanTag.RUNNING, f"Deep-plan mini-planner ({'warm P' if warm else 'cold P'}:{lane.id})", {"lane": lane.id})
            self._emit("PLAN_START", nid, lane=lane.id, warm=warm, continued=continued)

        pres = self._invoke_pausable(
            node=node,
            lane=lane,
            role="plan",
            role_config=planner_cfg,
            sem=self._plan_sem,
            prompts=prompts,
            on_hold=lambda: self.store.write_plan(nid, PlanTag.PAUSED, f"Paused before mini-plan ({lane.id})", {"lane": lane.id}),
            on_start=on_start,
            on_paused=lambda r: self.store.write_plan(
                nid,
                PlanTag.PAUSED,
                f"Paused mid-turn (session preserved: {r.session_id or 'pending'})",
                {"lane": lane.id, "paused_mid_turn": True, "session_id": r.session_id, "inputs": inputs},
            ),
            log_file=node_dir / "plan.log",
            timeout_s=planner_cfg.timeout_s,
            continued=continued,
        )
        if isinstance(pres, str):
            return pres
        pv = parse_plan_verdict(nid, None, pres.final_text, pres.rc)
        if pv.verdict == PlanTag.READY and pres.final_text:
            write_node_report(node_dir / "mini_plan.md", pres.final_text.strip() + "\n")
        if pv.raw:
            write_node_report(node_dir / "mini_plan.json", json.dumps(pv.raw, indent=2) + "\n")
        self.store.write_plan(
            nid,
            pv.verdict,
            pv.summary,
            {
                "lane": lane.id,
                "elapsed_s": pres.elapsed_s,
                "inputs": inputs,
                "resumed": pres.resumed,
                "session_id": pres.session_id,
                "abort_reason": pv.abort_reason,
                "exact_seams": list(pv.exact_seams),
                "kill_list_hits": list(pv.kill_list_hits),
                "negative_controls": list(pv.negative_controls),
            },
        )
        self._emit("PLAN_DONE", nid, lane=lane.id, tag=pv.verdict.value, elapsed_s=pres.elapsed_s)
        return None

    # ------------------------------------------------------------------ review / fix / recheck lane

    def _run_review(
        self,
        node: NodeSpec,
        lane: LaneSpec,
        rev_cfg: RoleConfig,
        exec_tag: ExecTag | None,
        pre_audit: PreAuditResult,
        *,
        retried: bool = False,
    ) -> ReviewVerdict | str:
        nid = node.id
        node_dir = self.spec.run_dir / nid
        exec_label = exec_tag.value if exec_tag else "ERROR"
        role_lane = lane_for_role(lane, rev_cfg)
        prior = self.store.read_json(f"{nid}.review")
        retried = retried or (prior.get("round") == 1 and bool(prior.get("retry_pending")))
        details = {"lane": lane.id, "round": 1, "retry_pending": retried}
        continued = bool(
            self.store.read_review_tag(nid) == ReviewTag.PAUSED and self.store.read_json(f"{nid}.review").get("paused_mid_turn")
        )
        if not continued:
            _archive(node_dir / "review.json")

        def prompts(cont: bool) -> tuple[str, str]:
            kw = {"exec_tag": exec_label, "pre_audit": pre_audit.to_dict(), "round_label": "1"}
            cold = build_review_prompt(self.spec, role_lane, node, is_warm=False, **kw)
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="review")
                if cont
                else build_review_prompt(self.spec, role_lane, node, is_warm=True, **kw)
            )
            return cold, warm

        def on_start(cont: bool) -> None:
            warm = bool(self.store.get_lane_session(lane.id, "review"))
            self.store.write_review(nid, ReviewTag.RUNNING, f"Blind review ({'warm R' if warm else 'cold R'}:{lane.id})", details)
            self._emit("REVIEW_START", nid, lane=lane.id, warm=warm, round=1, continued=cont)

        rres = self._invoke_pausable(
            node=node,
            lane=lane,
            role="review",
            role_config=rev_cfg,
            sem=self._review_sem,
            prompts=prompts,
            on_hold=lambda: self.store.write_review(nid, ReviewTag.PAUSED, f"Paused before blind review ({lane.id})", details),
            on_start=on_start,
            on_paused=lambda r: self.store.write_review(
                nid,
                ReviewTag.PAUSED,
                f"Paused mid-review (session preserved: {r.session_id or 'pending'})",
                {**details, "paused_mid_turn": True, "session_id": r.session_id},
            ),
            log_file=node_dir / "review.log",
            timeout_s=rev_cfg.timeout_s,
            continued=continued,
        )
        if isinstance(rres, str):
            return rres
        if rres.final_text:
            write_node_report(node_dir / "review.md", rres.final_text.strip() + "\n")
        self._check_evidence(node)
        self._check_checkout()
        rv = parse_review_verdict(nid, None, rres.final_text, rres.rc, exec_tag=exec_tag)
        if rv.raw:
            write_node_report(node_dir / "review.json", json.dumps(rv.raw, indent=2) + "\n")
        if rv.verdict == ReviewTag.ERROR and rev_cfg.max_retries and not retried:
            self.store.write_review(nid, ReviewTag.PAUSED, "Waiting to retry review", {**details, "retry_pending": True})
            # One retry for a crashed/garbled review; a second failure leaves the node unreviewed (fails closed).
            self._schedule_retry(node, "review", 1, "failed or invalid review")
            self._emit("REVIEW_RETRY", nid, lane=lane.id)
            return self._run_review(node, lane, rev_cfg, exec_tag, pre_audit, retried=True)
        self.store.write_review(
            nid,
            rv.verdict,
            rv.summary,
            {
                "lane": lane.id,
                "elapsed_s": rres.elapsed_s,
                "resumed": rres.resumed,
                "session_id": rres.session_id,
                "critical_errors": list(rv.critical_errors),
                "major_gaps": list(rv.major_gaps),
                "minor_gaps": list(rv.minor_gaps),
                "rerun_required": rv.rerun_required,
                "recommended_beacon_tag": rv.recommended_beacon_tag.value if rv.recommended_beacon_tag else None,
            },
        )
        self._emit("REVIEW_DONE", nid, lane=lane.id, tag=rv.verdict.value, elapsed_s=rres.elapsed_s)
        return rv

    def _run_fix(self, node: NodeSpec, lane: LaneSpec, fix_cfg: RoleConfig, fix_round: int) -> str | None:
        """One fix round, by the executor in its own warm session (default) or by an independent fixer
        (`fix_with: "fixer"`). Returns STOP/DETACH or None."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        role_lane = lane_for_role(lane, fix_cfg)
        # A command node has no agent session of its own to resume, so its fix always runs independently.
        session_key = "fix" if node.command else self.spec.fix_session_key(lane)
        reuse_executor = session_key == "exec"
        if reuse_executor:
            session_key = lane.exec_session_key(nid)
        same_agent = reuse_executor and bool(self.store.get_lane_session(lane.id, session_key))
        fj = self.store.read_json(f"{nid}.fix")
        continued = bool(
            self.store.read_fix_tag(nid) == FixTag.PAUSED and fj.get("paused_mid_turn") and int(fj.get("round") or 1) == fix_round
        )
        def inputs_digest() -> str:
            files = evidence_files(node_dir)
            files.pop("fix.json", None)
            return digest(files)

        expected = fj.get("fix_inputs") if fj.get("round") == fix_round else None
        details = {"lane": lane.id, "round": fix_round, "fix_inputs": expected or inputs_digest()}
        execution = self.store.read_json(nid)
        if execution.get("rc") or execution.get("timed_out"):
            # A fixer is not a replacement executor. It cannot certify intermediate
            # files left by a process that never completed.
            self.store.write_fix(nid, FixTag.FAILED, "Failed execution requires a fresh attempt",
                                 {"lane": lane.id, "round": fix_round})
            return None

        def prompts(cont: bool) -> tuple[str, str]:
            cold = build_fixer_prompt(self.spec, role_lane, node, fix_round=fix_round, is_warm=False, same_agent=same_agent)
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="fix")
                if cont
                else build_fixer_prompt(self.spec, role_lane, node, fix_round=fix_round, is_warm=True, same_agent=same_agent)
            )
            return cold, warm

        def on_start(cont: bool) -> None:
            if not cont:
                if inputs_digest() != details["fix_inputs"]:
                    raise ValueError("Cannot retry a cold fix over partial edits")
                _archive(node_dir / "fix.json")
            warm = bool(self.store.get_lane_session(lane.id, session_key))
            who = "executor fixing its own work" if same_agent else "independent fixer"
            self.store.write_fix(
                nid,
                FixTag.RUNNING,
                f"Fix round {fix_round}: {who} ({'warm' if warm else 'cold'}:{lane.id})",
                {**details, "session": session_key},
            )
            self._emit("FIX_START", nid, lane=lane.id, round=fix_round, warm=warm, continued=cont, session=session_key)

        fres = self._invoke_pausable(
            node=node,
            lane=lane,
            role="fix",
            role_config=fix_cfg,
            sem=self._fix_sem,
            prompts=prompts,
            on_hold=lambda: self.store.write_fix(nid, FixTag.PAUSED, f"Paused before fix r{fix_round}", details),
            on_start=on_start,
            on_paused=lambda r: self.store.write_fix(
                nid,
                FixTag.PAUSED,
                f"Paused mid-fix r{fix_round} (session preserved: {r.session_id or 'pending'})",
                {**details, "paused_mid_turn": True, "session_id": r.session_id},
            ),
            log_file=node_dir / f"fix_r{fix_round}.log",
            timeout_s=min(node.timeout_s, fix_cfg.timeout_s),
            session_role_key=session_key,
            continued=continued,
        )
        if isinstance(fres, str):
            return fres
        fv = parse_fix_verdict(nid, node_dir / "fix.json", fres.final_text, fres.rc)

        # Always audit the result, including a fix that removed the verdict.
        post_audit = self._finish_audit(node, fres, fix_round=fix_round)
        if isinstance(post_audit, str):
            return post_audit
        old_tag = self.store.read_exec_tag(nid, allow_override=False)
        new_v = parse_exec_verdict(
            node_id=nid, verdict_path=node_dir / "verdict.json", fallback_text="",
            provider_rc=fres.rc, pre_audit=post_audit, policy=self.spec.audit,
        )
        source = "review" if fix_round == 1 else "recheck"
        if fv.status == FixTag.FIXED:
            if self.store.read_json(f"{nid}.{source}").get("rerun_required") and not fv.rerun_executed:
                fv = replace(fv, status=FixTag.FAILED, summary="Required rerun was not executed")
            elif fv.new_verdict_tag is not None and fv.new_verdict_tag != new_v.tag:
                fv = replace(fv, status=FixTag.FAILED, summary="Fix contradicts the audited verdict")
            elif not post_audit.passed or new_v.tag == ExecTag.ERROR:
                fv = replace(fv, status=FixTag.FAILED, summary="Post-fix audit or verdict failed")
        prev = self.store.read_json(nid)
        # Publish the updated execution state before the fix goes terminal. Never
        # promote work from an unsuccessful fix, even temporarily.
        if fv.status == FixTag.FIXED:
            prev.update(
                hard_invariants_ok=new_v.hard_invariants_ok,
                negative_controls_passed=new_v.negative_controls_passed, metrics=new_v.metrics,
                kill_reason=new_v.kill_reason, forfeit_diagnosis=new_v.forfeit_diagnosis,
                prior_tag_before_fix=old_tag, fixed_at=utc_now_iso(),
                revision=prev.get("revision", 0) + 1, audit=post_audit.to_dict(),
                pre_audit_passed=post_audit.passed,
            )
            self.store.write_exec(nid, new_v.tag, f"[FIXED] {new_v.summary}"[:240], prev)
            if old_tag is not None:
                flagged = self.store.flag_downstream_invalidation(nid, old_tag, new_v.tag)
                kind = "BEACON_FLIPPED_BY_FIX" if old_tag != new_v.tag else "ARTIFACTS_CHANGED_BY_FIX"
                self._emit(kind, nid, old=old_tag.value, new=new_v.tag.value, invalidated_downstream=flagged)
        else:
            prev.update(audit=post_audit.to_dict(), pre_audit_passed=post_audit.passed)
            if old_tag == ExecTag.PROCEED:
                self.store.write_exec(nid, ExecTag.ERROR, f"[REVIEW UNRESOLVED] {fv.summary}", prev)
                self.store.flag_downstream_invalidation(nid, old_tag, ExecTag.ERROR)
        self.store.write_fix(
            nid,
            fv.status,
            fv.summary,
            {
                "lane": lane.id,
                "round": fix_round,
                "elapsed_s": fres.elapsed_s,
                "resumed": fres.resumed,
                "session_id": fres.session_id,
                "addressed_errors": list(fv.addressed_errors),
                "rerun_executed": fv.rerun_executed,
            },
        )
        self._emit("FIX_DONE", nid, lane=lane.id, round=fix_round, tag=fv.status.value, elapsed_s=fres.elapsed_s)
        return None

    def _run_recheck(
        self, node: NodeSpec, lane: LaneSpec, rev_cfg: RoleConfig, fix_round: int, *, retried: bool = False
    ) -> str | None:
        """Warm recheck by the reviewer's session after fix round `fix_round`. Returns STOP/DETACH or None."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        role_lane = lane_for_role(lane, rev_cfg)
        prior = self.store.read_json(f"{nid}.recheck")
        retried = retried or (prior.get("round") == fix_round and bool(prior.get("retry_pending")))
        details = {"lane": lane.id, "round": fix_round, "retry_pending": retried}
        continued = bool(
            self.store.read_recheck_tag(nid) == ReviewTag.PAUSED and prior.get("paused_mid_turn") and int(prior.get("round") or 0) == fix_round
        )
        if not continued:
            _archive(node_dir / "recheck.json")
        post_audit = self._saved_audit(node)
        round_label = f"{fix_round + 1} (recheck after fix)"

        def prompts(cont: bool) -> tuple[str, str]:
            cur = (self.store.read_exec_tag(nid, allow_override=True) or ExecTag.ERROR).value
            kw = {"exec_tag": cur, "pre_audit": post_audit.to_dict(), "round_label": round_label}
            cold = build_review_prompt(self.spec, role_lane, node, is_warm=False, **kw)
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="recheck")
                if cont
                else build_review_prompt(self.spec, role_lane, node, is_warm=True, **kw)
            )
            return cold, warm

        rcres = self._invoke_pausable(
            node=node,
            lane=lane,
            role="recheck",
            role_config=rev_cfg,
            sem=self._review_sem,
            prompts=prompts,
            on_hold=lambda: self.store.write_recheck(nid, ReviewTag.PAUSED, f"Paused before recheck r{fix_round}", details),
            on_start=lambda cont: self.store.write_recheck(
                nid, ReviewTag.RUNNING, f"Warm recheck after fix r{fix_round}", details
            ),
            on_paused=lambda r: self.store.write_recheck(
                nid,
                ReviewTag.PAUSED,
                f"Paused mid-recheck r{fix_round} (session preserved: {r.session_id or 'pending'})",
                {**details, "paused_mid_turn": True, "session_id": r.session_id},
            ),
            log_file=node_dir / f"recheck_r{fix_round}.log",
            timeout_s=rev_cfg.timeout_s,
            session_role_key="review",
            continued=continued,
        )
        if isinstance(rcres, str):
            return rcres
        if rcres.final_text:
            write_node_report(node_dir / "recheck.md", rcres.final_text.strip() + "\n")
        self._check_evidence(node)
        self._check_checkout()
        rcv = parse_review_verdict(nid, None, rcres.final_text, rcres.rc, exec_tag=self.store.read_exec_tag(nid))
        if rcv.raw:
            write_node_report(node_dir / "recheck.json", json.dumps(rcv.raw, indent=2) + "\n")
        if rcv.verdict == ReviewTag.ERROR and rev_cfg.max_retries and not retried:
            self.store.write_recheck(nid, ReviewTag.PAUSED, "Waiting to retry recheck", {**details, "retry_pending": True})
            self._schedule_retry(node, "recheck", 1, "failed or invalid recheck")
            self._emit("RECHECK_RETRY", nid, lane=lane.id, round=fix_round)
            return self._run_recheck(node, lane, rev_cfg, fix_round, retried=True)
        self.store.write_recheck(
            nid, rcv.verdict, rcv.summary, {"lane": lane.id, "round": fix_round, "elapsed_s": rcres.elapsed_s, "resumed": rcres.resumed, "rerun_required": rcv.rerun_required}
        )
        self._emit("RECHECK_DONE", nid, lane=lane.id, round=fix_round, tag=rcv.verdict.value)
        return None

    def _review_and_fix_node(self, node: NodeSpec, lane: LaneSpec) -> None:
        """Drive review -> fix -> recheck rounds to completion, re-deriving the next step from beacons each time."""
        nid = node.id
        rev_cfg = self.spec.effective_reviewer(lane)
        fix_cfg = self.spec.effective_fixer(lane)
        step, fix_round = ReviewStep.REVIEW, 0
        try:
            exec_tag = self.store.read_exec_tag(nid, allow_override=True)
            if self.store.has_override(nid):
                # The operator decided this node's outcome; there is nothing for a review to gate.
                if self.store.read_review_tag(nid) not in TERMINAL_REVIEW_TAGS:
                    why = f"Manual override: {exec_tag.value if exec_tag else 'MISSING'}"
                    owed = node.review_enabled and rev_cfg is not None
                    self.store.write_review(nid, ReviewTag.SKIPPED, why, {"lane": lane.id, "manual_override": owed})
                    self.store.write_fix(nid, FixTag.SKIPPED, why, {"lane": lane.id})
                return
            if exec_tag == ExecTag.STOPPED:
                return  # unfinished node: --resume re-runs it and reviews the real result
            if self.store.read_review_tag(nid) not in TERMINAL_REVIEW_TAGS:
                reason = None
                if exec_tag == ExecTag.SKIPPED_UPSTREAM_KILL:
                    reason = f"Exec was {exec_tag.value}"
                elif self.store.read_json(nid).get("aborted_by_plan"):
                    reason = "Mini-planner ABORT; node never ran"
                elif not node.review_enabled or rev_cfg is None:
                    reason = "Review disabled"
                if reason is not None:
                    self.store.write_review(nid, ReviewTag.SKIPPED, reason, {"lane": lane.id})
                    self.store.write_fix(nid, FixTag.SKIPPED, reason, {"lane": lane.id})
                    return
            pre_audit: PreAuditResult | None = None
            while True:
                step, fix_round = self._next_review_step(node)
                if step == ReviewStep.DONE:
                    self._finalize_fix_beacon(node, lane)
                    return
                if self.store.stop_requested():
                    return  # leave the remaining step non-terminal; --resume continues it
                if step == ReviewStep.REVIEW:
                    assert rev_cfg is not None
                    pre_audit = pre_audit or self._saved_audit(node)
                    out = self._run_review(node, lane, rev_cfg, exec_tag, pre_audit)
                    if isinstance(out, str):
                        return
                elif step == ReviewStep.FIX:
                    assert fix_cfg is not None
                    if self._run_fix(node, lane, fix_cfg, fix_round) is not None:
                        return
                else:
                    assert rev_cfg is not None
                    if self._run_recheck(node, lane, rev_cfg, fix_round) is not None:
                        return
        except Exception as exc:
            # Close out only the step that failed, so the reducer (and fail-closed finalize) see a real outcome.
            self._emit("REVIEW_EXCEPTION", nid, lane=lane.id, step=step.value, error=repr(exc))
            if step == ReviewStep.FIX:
                self.store.write_fix(nid, FixTag.FAILED, f"Fix crashed: {exc!r}"[:180], {"lane": lane.id, "round": fix_round})
            elif step == ReviewStep.RECHECK:
                self.store.write_recheck(nid, ReviewTag.ERROR, f"Recheck crashed: {exc!r}"[:180], {"lane": lane.id, "round": fix_round})
            else:
                self.store.write_review(nid, ReviewTag.ERROR, repr(exc)[:180], {"lane": lane.id})
            try:
                self._finalize_fix_beacon(node, lane)
            except Exception as exc2:  # never let cleanup hide the original failure
                self._emit("FINALIZE_EXCEPTION", nid, lane=lane.id, error=repr(exc2))
        finally:
            self.store.notify_all()

    def _finalize_fix_beacon(self, node: NodeSpec, lane: LaneSpec) -> None:
        """Close out a settled review cycle: terminal fix tag, and fail closed if the review failed or NEEDS_FIX
        was never resolved (an unreviewed or still-broken PROCEED must not gate anything)."""
        nid = node.id
        rtag = self.store.read_review_tag(nid)
        if self.store.read_fix_tag(nid) not in TERMINAL_FIX_TAGS:
            if rtag == ReviewTag.NEEDS_FIX:
                self.store.write_fix(nid, FixTag.SKIPPED, "Fixer disabled or max_fix_rounds=0", {"lane": lane.id})
            elif rtag == ReviewTag.ERROR:
                self.store.write_fix(nid, FixTag.SKIPPED, "Review failed; nothing to fix", {"lane": lane.id})
            elif rtag is not None:
                self.store.write_fix(nid, FixTag.NO_FIX_NEEDED, f"Review was {rtag.value}", {"lane": lane.id})
        if not self._review_unresolved(nid) or self.store.read_exec_tag(nid, allow_override=False) != ExecTag.PROCEED:
            return
        ftag = self.store.read_fix_tag(nid)
        # A PROCEED the blind review still says is broken must not gate anything downstream.
        prev = self.store.read_json(nid)
        why = f"[REVIEW UNRESOLVED] review {rtag.value if rtag else 'MISSING'}, fix={ftag.value if ftag else 'none'}"
        recheck = self.store.read_recheck_tag(nid)
        if recheck is not None:
            why += f", recheck={recheck.value}"
        self.store.write_exec(nid, ExecTag.ERROR, f"{why}; was: {prev.get('summary', '')}"[:240], {**prev, "prior_tag_before_review": "PROCEED"})
        flagged = self.store.flag_downstream_invalidation(nid, ExecTag.PROCEED, ExecTag.ERROR)
        self._emit("REVIEW_UNRESOLVED_FAIL_CLOSED", nid, lane=lane.id, invalidated_downstream=flagged)

    def _review_lane_worker(
        self,
        lane: LaneSpec,
        rev_q: queue.Queue[NodeSpec | None],
        steal_q: queue.Queue[NodeSpec | None],
    ) -> None:
        try:
            while True:
                item = rev_q.get()
                if item is None:
                    return
                self._review_and_fix_node(item, lane)
                steal_q.put(item)
        finally:
            steal_q.put(None)

    # ------------------------------------------------------------------ steal lane

    def _steal_lane_worker(self, lane: LaneSpec, steal_q: queue.Queue[NodeSpec | None]) -> None:
        while True:
            item = steal_q.get()
            if item is None:
                return
            self._steal_node(item, lane)

    def _steal_node(self, node: NodeSpec, lane: LaneSpec) -> None:
        """Advisory `/steal` follow-up after a node's review/fix settles. Never touches exec beacons or gating."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        steal_dir = node_dir / "steal"
        try:
            if not self._steal_pending(node):
                if not self.spec.steal_enabled_for(node) and self.store.read_steal_tag(nid) not in TERMINAL_STEAL_TAGS:
                    self.store.write_steal(nid, StealTag.SKIPPED, "Steal follow-up disabled", {"lane": lane.id, "disabled": True})
                return
            if self.store.stop_requested() or not self._review_settled(nid):
                return  # stopped or detached before review settled: --resume runs the steal later
            exec_tag = self.store.read_exec_tag(nid, allow_override=True)
            if exec_tag == ExecTag.STOPPED:
                return  # unfinished node: --resume re-runs it, then harvests
            if exec_tag not in self.spec.steal.on:
                on = ", ".join(t.value for t in self.spec.steal.on)
                self.store.write_steal(
                    nid, StealTag.SKIPPED, f"Exec was {exec_tag.value if exec_tag else 'MISSING'}; steal.on=[{on}]", {"lane": lane.id}
                )
                return
            if self.store.read_json(nid).get("manual_override"):
                self.store.write_steal(nid, StealTag.SKIPPED, "Manual override; node never ran", {"lane": lane.id})
                return

            steal_cfg = self.spec.effective_stealer(lane)
            role_lane = lane_for_role(lane, steal_cfg)
            exec_label = exec_tag.value if exec_tag else "ERROR"
            review_label = (self.store.read_review_tag(nid) or ReviewTag.SKIPPED).value
            fix_label = (self.store.read_fix_tag(nid) or FixTag.SKIPPED).value
            steal_dir.mkdir(parents=True, exist_ok=True)
            continued = bool(
                self.store.read_steal_tag(nid) == StealTag.PAUSED and self.store.read_json(f"{nid}.steal").get("paused_mid_turn")
            )
            if not continued:
                _archive(steal_dir / "steal.json")

            def prompts(cont: bool) -> tuple[str, str]:
                kw = {"exec_tag": exec_label, "review_tag": review_label, "fix_tag": fix_label}
                cold = build_steal_prompt(self.spec, role_lane, node, is_warm=False, **kw)
                warm = (
                    build_continuation_prompt(self.spec, lane, node, role="steal")
                    if cont
                    else build_steal_prompt(self.spec, role_lane, node, is_warm=True, **kw)
                )
                return cold, warm

            def on_start(cont: bool) -> None:
                warm = bool(self.store.get_lane_session(lane.id, "steal"))
                self.store.write_steal(nid, StealTag.RUNNING, f"/steal follow-up ({'warm S' if warm else 'cold S'}:{lane.id})", {"lane": lane.id})
                self._emit("STEAL_START", nid, lane=lane.id, warm=warm, continued=cont, exec_tag=exec_label)

            sres = self._invoke_pausable(
                node=node,
                lane=lane,
                role="steal",
                role_config=steal_cfg,
                sem=self._steal_sem,
                prompts=prompts,
                on_hold=lambda: self.store.write_steal(nid, StealTag.PAUSED, f"Paused before steal ({lane.id})", {"lane": lane.id}),
                on_start=on_start,
                on_paused=lambda r: self.store.write_steal(
                    nid,
                    StealTag.PAUSED,
                    f"Paused mid-steal (session preserved: {r.session_id or 'pending'})",
                    {"lane": lane.id, "paused_mid_turn": True, "session_id": r.session_id},
                ),
                log_file=steal_dir / "steal.log",
                timeout_s=steal_cfg.timeout_s,
                continued=continued,
            )
            if isinstance(sres, str):
                return
            if sres.final_text:
                atomic_write_text(steal_dir / "steal_reply.md", sres.final_text.strip() + "\n")
            sv = parse_steal_verdict(nid, steal_dir / "steal.json", sres.final_text, sres.rc)
            if sv.raw and not (steal_dir / "steal.json").is_file():
                atomic_write_text(steal_dir / "steal.json", json.dumps(sv.raw, indent=2) + "\n")
            self.store.write_steal(
                nid,
                sv.verdict,
                sv.summary,
                {
                    "lane": lane.id,
                    "elapsed_s": sres.elapsed_s,
                    "resumed": sres.resumed,
                    "session_id": sres.session_id,
                    "juice": len(sv.juice),
                    "rind": len(sv.rind),
                    "proposed_tickets": len(sv.proposed_tickets),
                    "created_tickets": list(sv.created_tickets),
                    "registry_writebacks": len(sv.registry_writebacks),
                },
            )
            self._emit("STEAL_DONE", nid, lane=lane.id, tag=sv.verdict.value, juice=len(sv.juice), elapsed_s=sres.elapsed_s)
        except Exception as exc:
            self._emit("STEAL_EXCEPTION", nid, lane=lane.id, error=repr(exc))
            self.store.write_steal(nid, StealTag.ERROR, repr(exc)[:180], {"lane": lane.id})
        finally:
            self.store.notify_all()

    def _write_steal_index(self) -> None:
        """Deterministic roll-up of every node's steal.json so the operator triages one file."""
        lines = [f"# `/steal` Follow-Up Index — `{self.spec.name}`", ""]
        found = False
        for node in self.spec.nodes:
            tag = self.store.read_steal_tag(node.id)
            if tag not in {StealTag.HARVESTED, StealTag.RIND, StealTag.ERROR}:
                continue
            found = True
            data = self.store.read_json(f"{node.id}.steal")
            lines.append(f"## `{node.id}` — {tag.value}: {data.get('summary', '')}")
            sj = self.spec.run_dir / node.id / "steal" / "steal.json"
            # Reuse the parser on resume. Never publish suggestions from a failed turn.
            report = parse_steal_verdict(node.id, sj, "", int(tag == StealTag.ERROR))
            for item in report.juice:
                title = item.get("title", "") if isinstance(item, dict) else str(item)
                lines.append(f"- Juice: {title}")
            for item in report.proposed_tickets:
                title = item.get("title", "") if isinstance(item, dict) else str(item)
                lines.append(f"- Proposed ticket: {title}")
            for tid in report.created_tickets:
                lines.append(f"- Created ticket: {tid}")
            for item in report.registry_writebacks:
                reg = item.get("registry", "") if isinstance(item, dict) else ""
                lines.append(f"- Registry write-back (needs approval): {reg}")
            lines.append(f"- Details: `{sj.parent}`")
            lines.append("")
        if found:
            atomic_write_text(self.spec.run_dir / "steal_index.md", "\n".join(lines) + "\n")

    # ------------------------------------------------------------------ exec lane

    def _exec_lane_worker(self, lane: LaneSpec, rev_q: queue.Queue[NodeSpec | None], *, resume: bool) -> None:
        """Run one lane's executor; an unexpected exception fails the lane closed instead of deadlocking the DAG."""
        try:
            self._exec_lane_nodes(lane, rev_q, resume=resume)
        except Exception as exc:
            self._emit("LANE_EXCEPTION", lane.id, error=repr(exc))
            for nid in lane.nodes:
                if self.store.read_exec_tag(nid, allow_override=False) in TERMINAL_EXEC_TAGS:
                    continue
                self.store.write_exec(nid, ExecTag.ERROR, f"Lane worker exception: {exc!r}"[:180], {"lane": lane.id})
                self.store.write_review(nid, ReviewTag.SKIPPED, "Lane worker exception", {"lane": lane.id})
                self.store.write_fix(nid, FixTag.SKIPPED, "Lane worker exception", {"lane": lane.id})
                self.store.write_steal(nid, StealTag.SKIPPED, "Lane worker exception", {"lane": lane.id})
            self.store.notify_all()
        finally:
            rev_q.put(None)
            self._emit("LANE_EXEC_DONE", lane.id)

    def _exec_lane_nodes(self, lane: LaneSpec, rev_q: queue.Queue[NodeSpec | None], *, resume: bool) -> None:
        exec_cfg = self.spec.effective_executor(lane)
        self._emit("LANE_START", lane.id, name=lane.name, nodes=list(lane.nodes), skills=list(lane.skill_names))
        for nid in lane.nodes:
            node = self._node_map[nid]
            if resume and nid in self._settled_at_pass_start:
                rev_q.put(node)  # the review lane re-derives what (if anything) is left from beacons
                continue
            outcome = self._exec_node(node, lane, exec_cfg, rev_q)
            if outcome == DETACH:
                return

    def _exec_node(self, node: NodeSpec, lane: LaneSpec, exec_cfg: RoleConfig, rev_q: queue.Queue[NodeSpec | None]) -> str | None:
        while True:
            out = self._exec_node_once(node, lane, exec_cfg, rev_q)
            if out != REEVALUATE:
                return out
            self._emit("EXEC_REEVALUATE", node.id, lane=lane.id, reason="dependency, plan or override changed")

    def _exec_node_once(
        self, node: NodeSpec, lane: LaneSpec, exec_cfg: RoleConfig, rev_q: queue.Queue[NodeSpec | None]
    ) -> str | None:
        nid = node.id
        node_dir = self.spec.run_dir / nid
        # Wait on explicit deps, review gates, and pipelined mini-plan.
        while True:
            if self._detaching():
                return DETACH
            dep_tags = {d: self.store.read_exec_tag(d, allow_override=True) for d in node.all_deps}
            override_tag = self.store.read_exec_tag(nid, allow_override=True) if self.store.has_override(nid) else None
            decision = evaluate_node_readiness(
                node,
                dep_tags=dep_tags,
                review_done=self._review_gate(node),
                plan_done=self._plan_done(node),
                plan_tag=self.store.read_plan_tag(nid),
                abort_on_plan_abort=self.spec.concurrency.abort_on_plan_abort,
                manual_override=override_tag,
                stop_requested=self.store.stop_requested(),
            )
            if decision in {ReadyDecision.STOP, ReadyDecision.MANUAL_OVERRIDE}:
                break
            if decision != ReadyDecision.WAIT and not self._inputs_being_fixed(node.all_deps):
                break
            self.store.wait_for_change(self.poll_interval_s)

        dep_str_map = {d: (t.value if t else "MISSING") for d, t in dep_tags.items()}
        if decision == ReadyDecision.STOP:
            prev = self.store.read_json(nid)
            mid = self.store.read_exec_tag(nid, allow_override=False) == ExecTag.PAUSED and bool(prev.get("paused_mid_turn"))
            payload = {"lane": lane.id, "paused_mid_turn": mid, "session_id": prev.get("session_id") if mid else None}
            self.store.write_exec(nid, ExecTag.STOPPED, "Stopped" + (" (mid-turn checkpoint kept)" if mid else " before start"), payload)
            rev_q.put(node)
            return None
        if decision == ReadyDecision.MANUAL_OVERRIDE and override_tag is not None:
            # The override file alone confers authority. Clearing it exposes an
            # unexecuted, resumable node, never an unaudited canonical PROCEED.
            self.store.write_exec(nid, ExecTag.STOPPED, f"Manual override: {override_tag.value}", {"lane": lane.id, "manual_override": True})
            # Nothing ran, so there is nothing to review, fix, or harvest.
            why = "Manual override; node never ran"
            self.store.write_review(nid, ReviewTag.SKIPPED, why, {"lane": lane.id})
            self.store.write_fix(nid, FixTag.SKIPPED, why, {"lane": lane.id})
            self.store.write_steal(nid, StealTag.SKIPPED, why, {"lane": lane.id})
            rev_q.put(node)
            return None
        if decision == ReadyDecision.SKIP_UPSTREAM_KILL:
            bad = [f"{d}={dep_str_map.get(d)}" for d in node.hard_deps if dep_tags.get(d) != ExecTag.PROCEED]
            reason = f"Hard dep(s) not PROCEED: {', '.join(bad)}"
            self.store.write_exec(nid, ExecTag.SKIPPED_UPSTREAM_KILL, reason, {"lane": lane.id, "dep_tags": dep_str_map})
            self._emit("NODE_SKIPPED", nid, lane=lane.id, reason=reason)
            rev_q.put(node)
            return None
        if node.wait_plan_before_exec and self._plan_stale(node):
            self._emit("PLAN_STALE", nid, lane=lane.id)
            return self._plan_node(node, lane) or REEVALUATE
        if decision == ReadyDecision.ABORT_BY_PLAN:
            pj = self.store.read_json(f"{nid}.plan")
            reason = f"Mini-planner ABORT: {pj.get('abort_reason') or pj.get('summary') or 'aborted'}"
            self.store.write_exec(nid, ExecTag.KILL, reason[:180], {"lane": lane.id, "aborted_by_plan": True})
            why = "Mini-planner ABORT; node never ran"
            self.store.write_review(nid, ReviewTag.SKIPPED, why, {"lane": lane.id})
            self.store.write_fix(nid, FixTag.SKIPPED, why, {"lane": lane.id})
            self._emit("NODE_ABORTED_BY_PLAN", nid, lane=lane.id, reason=reason)
            rev_q.put(node)
            return None

        eff_cfg = (
            RoleConfig(provider=ProviderKind.COMMAND, timeout_s=node.timeout_s, max_retries=exec_cfg.max_retries)
            if node.command
            else exec_cfg
        )
        role_lane = lane_for_role(lane, exec_cfg)
        session_key = lane.exec_session_key(nid)
        prev = self.store.read_json(nid)
        continued = bool(self.store.read_exec_tag(nid, allow_override=False) == ExecTag.PAUSED and prev.get("paused_mid_turn"))
        if not continued and not prev.get("pending_audit"):
            # A new attempt invalidates every follow-up of the previous one (e.g. a node revived after a skip).
            self.store.reset_followups(self.spec, node, keep_paused=False)
            self.store.write_exec(nid, ExecTag.READY, f"Deps ready; awaiting exec slot ({lane.id})", {"lane": lane.id, "dep_tags": dep_str_map})
        started = prev.get("started_at") or utc_now_iso()

        def prompts(cont: bool) -> tuple[str, str]:
            # Composed after the mini-plan lands so mini_plan.md is injected only when READY.
            plan_ready = self.store.read_plan_tag(nid) == PlanTag.READY and not self._plan_stale(node)
            cold = build_exec_prompt(self.spec, role_lane, node, is_warm=False, dep_tags=dep_str_map, plan_ready=plan_ready)
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="exec")
                if cont
                else build_exec_prompt(self.spec, role_lane, node, is_warm=True, dep_tags=dep_str_map, plan_ready=plan_ready)
            )
            return cold, warm

        def on_start(cont: bool) -> None:
            nonlocal started
            if not cont or node.all_deps:
                self._check_checkout()
            for dep in node.all_deps:
                if not self.store.has_override(dep):
                    self._check_evidence(self._node_map[dep])
            if not cont:
                archive_outputs(node_dir)
            started = utc_now_iso()
            fork = bool(lane.fork_from and not node.command and not cont)
            if fork:
                # Each fresh attempt branches from the briefing, never from a failed attempt.
                self.store.forget_lane_session(lane.id, session_key)
            warm = bool(self.store.get_lane_session(lane.id, session_key))
            mode = "cmd" if node.command else "resume" if cont else "fork" if fork else "warm" if warm else "cold"
            self.store.write_exec(
                nid, ExecTag.RUNNING, f"{eff_cfg.provider.value} ({mode}: {node.title[:40]})", {"lane": lane.id, "started_at": started, "dep_tags": dep_str_map}
            )
            self._emit("EXEC_START", nid, lane=lane.id, warm=warm, forked=fork, continued=cont, provider=eff_cfg.provider.value, title=node.title)

        def on_paused(r: ProviderResult) -> None:
            self.store.write_exec(
                nid,
                ExecTag.PAUSED,
                f"Paused mid-turn (session preserved: {r.session_id or 'pending'})",
                {"lane": lane.id, "started_at": started, "paused_at": utc_now_iso(), "paused_mid_turn": True, "session_id": r.session_id, "dep_tags": dep_str_map},
            )

        eres = self._invoke_pausable(
            node=node,
            lane=lane,
            role="exec",
            role_config=eff_cfg,
            sem=self._exec_sem,
            prompts=prompts,
            on_hold=lambda: self.store.write_exec(nid, ExecTag.PAUSED, f"Paused before exec ({lane.id})", {"lane": lane.id, "dep_tags": dep_str_map}),
            on_start=on_start,
            on_paused=on_paused,
            log_file=node_dir / "exec.log",
            timeout_s=node.timeout_s,
            continued=continued,
            session_role_key=session_key,
            command=node.command,
            # Clearing an override can reopen a review even if every dependency tag is unchanged.
            precheck=lambda: not self.store.has_override(nid)
            and all(self._review_gate(node).values())
            and not self._inputs_being_fixed(node.all_deps)
            and all(self.store.read_exec_tag(d) == dep_tags[d] for d in node.all_deps)
            and not (node.wait_plan_before_exec and self._plan_stale(node)),
        )
        if eres == REEVALUATE:
            return REEVALUATE
        if eres == DETACH:
            return DETACH
        if eres == STOP:
            prev = self.store.read_json(nid)
            mid_turn = self.store.read_exec_tag(nid, allow_override=False) == ExecTag.PAUSED and prev.get("paused_mid_turn")
            payload = {"lane": lane.id, "paused_mid_turn": bool(mid_turn), "session_id": prev.get("session_id")}
            self.store.write_exec(nid, ExecTag.STOPPED, "Stopped" + (" mid-turn (resume continues the session)" if mid_turn else " before start"), payload)
            rev_q.put(node)
            return None
        assert isinstance(eres, ProviderResult)

        pre_audit = self._finish_audit(node, eres)
        if isinstance(pre_audit, str):
            return pre_audit
        verdict = parse_exec_verdict(
            node_id=nid,
            verdict_path=node_dir / "verdict.json",
            fallback_text=eres.final_text or eres.stdout_tail,
            provider_rc=eres.rc,
            pre_audit=pre_audit,
            policy=self.spec.audit,
        )
        self.store.write_exec(
            nid,
            verdict.tag,
            verdict.summary,
            {
                "lane": lane.id,
                "started_at": started,
                "ended_at": utc_now_iso(),
                "elapsed_s": eres.elapsed_s,
                "rc": eres.rc,
                "timed_out": eres.timed_out,
                "resumed": eres.resumed,
                "session_id": eres.session_id,
                "hard_invariants_ok": verdict.hard_invariants_ok,
                "negative_controls_passed": verdict.negative_controls_passed,
                "metrics": verdict.metrics,
                "kill_reason": verdict.kill_reason,
                "forfeit_diagnosis": verdict.forfeit_diagnosis,
                "pre_audit_passed": pre_audit.passed,
                "audit": pre_audit.to_dict(),
                "receipt_path": str(node_dir / "receipt.json"),
            },
        )
        self._emit("EXEC_DONE", nid, lane=lane.id, tag=verdict.tag.value, elapsed_s=eres.elapsed_s, hard_ok=verdict.hard_invariants_ok)
        rev_q.put(node)
        return None

    # ------------------------------------------------------------------ run

    def _finish_audit(
        self, node: NodeSpec, result: ProviderResult, *, fix_round: int = 0,
    ) -> PreAuditResult | str:
        """Checkpoint the completed provider turn if the verifier itself is interrupted."""
        while True:
            state = self.store.read_json(f"{node.id}.fix" if fix_round else node.id)
            if state.get("pending_audit"):
                if state.get("pending_digest") != digest(evidence_files(self.spec.run_dir / node.id)):
                    raise ValueError("Evidence changed while verification was interrupted")
            audit = self._pre_audit(node)
            if not audit.interrupted:
                return audit
            pending = {
                "rc": result.rc, "elapsed_s": result.elapsed_s, "session_id": result.session_id,
                "resumed": result.resumed, "timed_out": result.timed_out,
            }
            if not (self.spec.run_dir / node.id / "verdict.json").is_file():
                pending["final_text"] = result.final_text or result.stdout_tail
            data = {"lane": node.lane, "pending_audit": pending, "pending_digest": audit.evidence_digest}
            message = "Verification interrupted. Resume will retry the verifier."
            if fix_round:
                self.store.write_fix(node.id, FixTag.PAUSED, message, {**data, "round": fix_round})
            else:
                data["started_at"] = state.get("started_at")
                self.store.write_exec(node.id, ExecTag.PAUSED, message, data)
            action = self._wait_while_paused(node.lane, node.id, on_enter_pause=lambda: None)
            if action != "CONTINUE":
                return action

    def _validate_evidence(self) -> None:
        for node in self.spec.nodes:
            if self.store.read_fix_tag(node.id) in {FixTag.PAUSED, FixTag.RUNNING}:
                continue  # a fixer may have left partial edits that still need an audit
            try:
                self._check_evidence(node)
            except (ValueError, TypeError, OSError) as exc:
                raise DagValidationError(f"Cannot trust saved output for {node.id}: {exc}") from exc

    def _install_signals(self) -> list[tuple[int, Any]]:
        """First SIGINT/SIGTERM/SIGHUP = immediate detach-pause (sessions saved, resumable); a second = hard stop."""

        def _handle(signum: int, _frame: Any) -> None:
            self._signals_seen += 1
            if self._signals_seen == 1:
                self._emit("SIGNAL_DETACH", "ALL", signum=signum)
                self.store.request_pause(immediate=True, detach=True, reason=f"Received signal {signum}")
            else:
                self._emit("SIGNAL_HARD_STOP", "ALL", signum=signum)
                self.store.request_stop(f"Received second signal {signum}")
                self.tracker.kill_all()

        previous: list[tuple[int, Any]] = []
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None:
                previous.append((sig, signal.signal(sig, _handle)))
        return previous

    def _prepare_survey(self) -> bool:
        """Create one read-only primary-executor briefing before starting any lane."""
        if self.store.survey_parent:
            self._emit("SURVEY_REUSED", "ALL")
            return True

        lane = self.spec.survey_lane()
        node = NodeSpec(id=".survey", lane=lane.id, title="Codebase survey")
        cfg = replace(self.spec.executor, mode=PermissionMode.READ_ONLY, strict_mcp=True,
                      extra_args=(), warm_resume=False)
        prompt = build_survey_prompt(self.spec)
        baseline = capture_git_baseline(self.spec.repo_dir)
        result = self._invoke_pausable(
            node=node, lane=lane, role="survey", role_config=cfg, sem=self._exec_sem,
            prompts=lambda _: (prompt, prompt), log_file=Path("survey.log"), timeout_s=cfg.timeout_s,
            on_hold=lambda: self._emit("SURVEY_PAUSED", "ALL"),
            on_start=lambda _: self._emit("SURVEY_START", "ALL", provider=cfg.provider.value, model=cfg.model),
            on_paused=lambda _: None,
        )
        if _git_unexpected_changes(self.spec.repo_dir, (), baseline, (self.spec.run_dir,)):
            raise DagValidationError("The checkout changed during the read-only survey. Check the changes before retrying.")
        if isinstance(result, str):
            return False  # stop or detach before a complete survey
        sid = result.session_id
        if (result.rc or result.timed_out or not result.final_text.strip() or not sid
                or not self.store.is_child_session(sid, lane.id, "survey")):
            self._emit("SURVEY_FAILED", "ALL", rc=result.rc)
            raise DagValidationError("The survey needs a successful response with a saved session. No tasks started.")
        self.store.save_survey({
            "run_id": self.store.run_id, "provider": cfg.provider.value, "model": cfg.model,
            "session_id": sid, "briefing": result.final_text.strip()[:4000],
        })
        self.store.survey_parent = sid
        self._emit("SURVEY_DONE", "ALL", elapsed_s=result.elapsed_s)
        return True

    def _run_pass(self, *, resume: bool) -> None:
        """One pass of every lane's planner, executor, review, and steal workers until all of them finish.

        What counts as already done is fixed when the pass starts; nodes revived mid-pass wait for the next pass,
        whose `initialize` resets their plan and follow-up beacons.
        """
        self._settled_at_pass_start = frozenset(n.id for n in self.spec.nodes if self.store.is_settled(n.id))
        threads: list[threading.Thread] = []
        for lane in self.spec.lanes:
            if self.spec.uses_survey(lane):
                lane = replace(lane, fork_from=self.store.survey_parent)
            rq: queue.Queue[NodeSpec | None] = queue.Queue()
            sq: queue.Queue[NodeSpec | None] = queue.Queue()
            threads += [
                threading.Thread(target=self._plan_lane_worker, args=(lane,), kwargs={"resume": resume}, name=f"plan-{lane.id}"),
                threading.Thread(target=self._review_lane_worker, args=(lane, rq, sq), name=f"rev-{lane.id}"),
                threading.Thread(target=self._steal_lane_worker, args=(lane, sq), name=f"steal-{lane.id}"),
                threading.Thread(target=self._exec_lane_worker, args=(lane, rq), kwargs={"resume": resume}, name=f"exec-{lane.id}"),
            ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def run(
        self, *, resume: bool = False, install_signals: bool = True, resume_lane: str | None = None,
    ) -> RunSummary:
        """Run (or resume) the DAG. Raises RunnerBusyError if another runner owns this run directory."""
        t0 = time.monotonic()
        lock = self.store.acquire_runner_lock()
        previous_handlers: list[tuple[int, Any]] = []
        try:
            if install_signals and threading.current_thread() is threading.main_thread():
                previous_handlers = self._install_signals()
            self._detach_latched = False
            self._signals_seen = 0
            self._cleanup_failed = False
            try:
                self.tracker.watch(self.spec.run_dir / ".processes")
            except (ValueError, RuntimeError, OSError) as exc:
                raise DagValidationError(f"Cannot confirm prior process cleanup: {exc}") from exc
            if resume:
                saved = self.store.validate_resume(self.spec, self._backend_mode)
                self.store.run_id = saved["run_id"]
                self._reconcile("Resuming interrupted run")
                self._validate_evidence()
            else:
                prior = self.store.prior_run()
                if prior and prior.get("backend") != "prepared":
                    # Never run a worker binary selected by a saved snapshot, or accept
                    # a different checkout's empty queue as proof of cleanup.
                    if prior.get("repo_dir") != str(self.spec.repo_dir):
                        raise DagValidationError("Run directory belongs to another repository. Use a separate run directory.")
                    self.store.run_id = prior["run_id"]
                    self._reconcile("Replacing previous run", prior=prior)
            bpath = self.spec.run_dir / "git_baseline.json"
            if self.spec.audit.forbid_repo_edits:
                self._git_baseline = load_git_baseline(bpath) if resume else None
                if resume and saved.get("baseline_required") and self._git_baseline is None:
                    raise DagValidationError("Missing or unreadable git baseline. Start a fresh run.")
            self.store.run_active = True
            self.store.initialize(self.spec, resume=resume, mode=self._backend_mode)
            if resume:
                self.store.clear_stop()
                self.store.clear_pause(lane_id=resume_lane)
                (self.store.beacons_dir / "PAUSE_DETACH").unlink(missing_ok=True)
            if self.spec.audit.forbid_repo_edits:
                # Captured once per run directory: a resume must not forgive edits made before the interruption.
                if self._git_baseline is None:
                    self._git_baseline = capture_git_baseline(self.spec.repo_dir)
                    save_git_baseline(bpath, self._git_baseline)
            self._emit(
                "DAG_INIT",
                "ALL",
                name=self.spec.name,
                n_nodes=len(self.spec.nodes),
                n_lanes=len(self.spec.lanes),
                resume=resume,
                loopback_proxy=bool(detect_loopback_proxy()),
            )

            if self.spec.survey and not self._prepare_survey():
                return self._summary(t0)
            self._run_pass(resume=resume)
            # A fix that repaired an upstream to PROCEED revives the nodes it had caused to be skipped.
            for _ in range(len(self.spec.nodes)):
                if self.store.stop_requested() or self._detaching():
                    break
                revive = [n.id for n in self.spec.nodes if self.store.is_revivable(n.id)]
                if not revive:
                    break
                self._emit("NODES_REVIVED", "ALL", nodes=revive)
                self.store.initialize(self.spec, resume=True)
                self._run_pass(resume=True)
            try:
                self._reconcile("Run finished or interrupted")
            except DagValidationError:
                pass  # already logged and included in the result
            return self._summary(t0)
        finally:
            for sig, handler in previous_handlers:
                signal.signal(sig, handler)
            self.store.release_runner_lock(lock)

    def _summary(self, t0: float) -> RunSummary:
        if not self.store.stop_requested() and not self._detaching():
            try:
                self._validate_evidence()
                self._check_checkout()
            except DagValidationError as exc:
                self._emit("EVIDENCE_CHANGED", "ALL", error=str(exc))
                self._cleanup_failed = True
        self.store.render_status_md()
        self._write_steal_index()
        elapsed = round(time.monotonic() - t0, 2)
        rows = self.store.snapshot_rows()
        counts: dict[str, dict[str, int]] = {k: {} for k in ("exec", "review", "plan", "steal")}
        for r in rows:
            for key, bucket in counts.items():
                bucket[r[key]] = bucket.get(r[key], 0) + 1
        stopped = self.store.stop_requested() or counts["exec"].get(ExecTag.STOPPED.value, 0) > 0
        paused_out = not stopped and (
            self._detaching()
            or any(r[col] == "PAUSED" for r in rows for col in ("plan", "exec", "review", "fix", "recheck", "steal"))
        )
        unfinished = [r["id"] for r in rows if r["exec"] not in {t.value for t in TERMINAL_EXEC_TAGS} and r["exec"] != "PAUSED"]
        if unfinished and not stopped and not paused_out:
            self._emit("DAG_INCOMPLETE", "ALL", unfinished=unfinished)
        exec_by_id = {r["id"]: r["exec"] for r in rows}
        invalidated_nodes = tuple(
            n.id
            for n in self.spec.nodes
            if exec_by_id.get(n.id) == ExecTag.PROCEED.value
            and any(exec_by_id.get(d) != ExecTag.PROCEED.value for d in n.hard_deps)
        )
        ok = (
            counts["exec"].get(ExecTag.ERROR.value, 0) == 0
            and not stopped
            and not paused_out
            and not unfinished
            and not invalidated_nodes
            and not self._cleanup_failed
        )
        self._emit(
            "DAG_COMPLETE",
            "ALL",
            elapsed_s=elapsed,
            exec_counts=counts["exec"],
            paused=paused_out,
            stopped=stopped,
            invalidated_nodes=list(invalidated_nodes),
            ok=ok,
        )
        return RunSummary(
            name=self.spec.name,
            run_dir=self.spec.run_dir,
            exec_counts=counts["exec"],
            review_counts=counts["review"],
            plan_counts=counts["plan"],
            steal_counts=counts["steal"],
            elapsed_s=elapsed,
            stopped=stopped,
            paused=paused_out,
            ok=ok,
            invalidated_nodes=invalidated_nodes,
        )
