"""Warm-lane beacon-gated DAG runner with pipelined deep-plan mini-planners, blind reviews, fixers, and steal follow-ups.

Beacons on disk are the single source of truth: every "what is left to do for node X" decision is derived from them
(see `next_review_step`), both in a live run and after `--resume`, so a pause, detach, crash, or stop never loses or
double-runs work.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from enum import StrEnum
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .audit import (
    GitBaseline,
    PreAuditResult,
    _git_root,
    _git_unexpected_changes,
    capture_git_baseline,
    git_baseline_matches_path,
    load_git_baseline,
    save_git_baseline,
    update_git_baseline_paths,
    parse_exec_verdict,
    parse_fix_verdict,
    parse_plan_verdict,
    parse_review_verdict,
    parse_steal_verdict,
    run_deterministic_pre_audit,
)
from .beacons import (
    BeaconStore,
    RunnerBusyError,
    atomic_write_text,
    redact_home_paths,
    utc_now_iso,
    write_node_report,
)
from .board import BoardStore, allowed_channels, allowed_write_channels, format_board_delta
from .defense_audit import (
    DEFENSE_AUDIT_ROLE,
    MONITOR_STATE_FILENAME,
    ControlLeakageError,
    DefenseAuditVerdict,
    DefenseTag,
    DeterministicDefectWitness,
    EarlyKillSnapshot,
    NegativeControlCalibration,
    RetirementEligibility,
    assess_retirement_eligibility,
    build_blind_defense_audit_prompt_for_spec,
    find_control_label_leaks,
    is_deterministic_physical_fail,
    load_negative_control_calibration,
    load_persisted_early_kill_monitor,
    parse_defense_audit_verdict,
    record_persisted_early_kill_observation,
    run_host_defense_witness_cmd,
)
from .evidence import HOST_OUTPUTS, ROLLBACK_GUIDANCE_FILENAME, archive_outputs, digest, evidence_files
from .failover import (
    BLIND_CRITIC_ROLES,
    FailoverClassification,
    FailoverRegistry,
    FailoverTrigger,
    build_candidate_role_config,
    classify_failover_error,
    is_quota_or_limit_error,
    target_key,
    write_failover_handoff,
)
from .tickets import TicketSync, find_tickets_dir
from .watchdog import StallAction, StallWatchdog, _dir_activity_fingerprint
from .job_watch import JobWatch, WatchedStates
from .hw import (
    TERMINAL_HW_JOB_STATES,
    WORKER_ROLES,
    fetch_hw_job_outcome,
    list_active_owner_jobs,
    poll_hw_jobs,
    read_hw_wait_file,
    reconcile_jobs,
    record_hw_wait_jobs,
    worker_owner,
)
from .models import (
    AuditPolicy,
    DagValidationError,
    DagSpec,
    Deliverability,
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
    StopStatus,
    TERMINAL_EXEC_TAGS,
    TERMINAL_FIX_TAGS,
    TERMINAL_PLAN_TAGS,
    TERMINAL_REVIEW_TAGS,
    TERMINAL_STEAL_TAGS,
    _model_family,
    compute_provenance,
)
from .prompts import (
    build_continuation_prompt,
    build_dirty_worktree_handoff_block,
    build_exec_prompt,
    build_fixer_prompt,
    build_fresh_confirm_prompt,
    build_hw_resume_prompt,
    build_planner_prompt,
    build_review_prompt,
    build_steal_prompt,
    build_survey_prompt,
    build_timeout_wip_block,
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
    parse_agy_stream_json,
    parse_claude_stream_json,
    parse_codex_jsonl,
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

# Files/directories inside `node_dir` that MUST NEVER be exposed to an unanchored T5-Reverse critic.
_ANCHORING_FILE_NAMES: frozenset[str] = frozenset(
    {
        "review.md",
        "review.prev.md",
        "review.json",
        "review.prev.json",
        "fix.md",
        "fix.prev.md",
        "fix.json",
        "fix.prev.json",
        "recheck.md",
        "recheck.prev.md",
        "recheck.json",
        "recheck.prev.json",
        "confirm.md",
        "confirm.prev.md",
        "confirm.json",
        "confirm.prev.json",
    }
)
_ANCHORING_TOP_DIRS: frozenset[str] = frozenset({"steal", "__pycache__"})
_ANCHORING_LOG_PREFIXES: tuple[str, ...] = ("review", "fix", "recheck", "confirm", "defense_audit", "exec", "plan")

# Minimal synthetic payload used ONLY to run Guard 1 (capability parity) & Guard 2 (family
# disjointness) inside `parse_defense_audit_verdict` BEFORE spending a provider turn.
_DEFENSE_PREFLIGHT_PROBE_TEXT: str = (
    "```json\n"
    '{"node_id": "__preflight__", "round": "defense_audit", "verdict": "UPHOLD_KILL", '
    '"summary": "preflight", "defect_class": null, "rubric_variable_findings": [], '
    '"spec_vs_trace_discrepancies": [], "inspection_anchors": ["preflight:1"]}\n'
    "```"
)

_DEFENSE_PREFLIGHT_REJECTION_REASONS: frozenset[str] = frozenset(
    {
        "CAPABILITY_PARITY_VIOLATION",
        "UNVERIFIED_CAPABILITY_PARITY",
        "SAME_FAMILY_CRITIC_VIOLATION",
        "UNVERIFIED_FAMILY_DISJOINTNESS",
    }
)


def _is_anchoring_rel_path(rel: Path) -> bool:
    parts = rel.parts
    if not parts:
        return True
    if parts[0] in _ANCHORING_TOP_DIRS:
        return True
    name = rel.name
    if name in _ANCHORING_FILE_NAMES:
        return True
    if name.endswith(".log") and any(name.startswith(pref) for pref in _ANCHORING_LOG_PREFIXES):
        return True
    return False


def _node_dir_has_anchoring_files(node_dir: Path) -> bool:
    if not node_dir.is_dir():
        return False
    prev_verdict = node_dir / "verdict.prev.json"
    if prev_verdict.is_file() and not prev_verdict.is_symlink():
        return True
    for path in node_dir.rglob("*"):
        if _is_anchoring_rel_path(path.relative_to(node_dir)):
            return True
    return False


def _stage_unanchored_snapshot(node_dir: Path, snapshot_dir: Path, *, run_dir: Path) -> Path:
    """Copy ONLY primary execution artifacts into a clean read-only snapshot dir (zero review/fix/recheck/confirm).

    When `verdict.prev.json` exists alongside a post-fix rewritten `verdict.json`, stages `verdict.prev.json`
    as `verdict.json` (and omits the post-fix rewritten `verdict.json` and raw `verdict.prev.json`) so
    fixer-copied reviewer findings never anchor the defense critic.
    """
    run_root = run_dir.resolve()
    try:
        rel_snap = snapshot_dir.relative_to(run_dir)
    except ValueError:
        try:
            rel_snap = snapshot_dir.relative_to(run_root)
        except ValueError as exc:
            raise DagValidationError(
                f"Defense snapshot directory {snapshot_dir} must stay strictly inside {run_root}"
            ) from exc
    if not rel_snap.parts or ".." in rel_snap.parts:
        raise DagValidationError(f"Invalid defense snapshot path: {snapshot_dir}")
    # Walk EVERY path component from run_dir down BEFORE resolving symlinks so no symlinked
    # parent or target can redirect `shutil.rmtree` or `mkdir` outside `run_dir`.
    cur = run_dir
    for part in rel_snap.parts:
        cur = cur / part
        if cur.is_symlink():
            raise DagValidationError(f"Defense snapshot path component must not be a symlink: {cur}")
    resolved_parent = snapshot_dir.parent.resolve()
    resolved_snap = snapshot_dir.resolve()
    if (
        not resolved_parent.is_relative_to(run_root)
        or not resolved_snap.is_relative_to(run_root)
        or resolved_snap == run_root
    ):
        raise DagValidationError(
            f"Defense snapshot directory {snapshot_dir} escapes run_dir {run_root}"
        )
    if snapshot_dir.exists():
        if not snapshot_dir.is_dir():
            raise DagValidationError(f"Defense snapshot path is not a directory: {snapshot_dir}")
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    resolved_snap = snapshot_dir.resolve()
    if not resolved_snap.is_relative_to(run_root) or resolved_snap == run_root:
        raise DagValidationError(
            f"Defense snapshot directory {snapshot_dir} escaped run_dir {run_root}"
        )
    if not node_dir.is_dir():
        return resolved_snap
    verdict_prev = node_dir / "verdict.prev.json"
    prefer_prev_verdict = verdict_prev.is_file() and not verdict_prev.is_symlink()
    for src in sorted(node_dir.rglob("*")):
        if src.is_symlink():
            continue
        rel = src.relative_to(node_dir)
        if _is_anchoring_rel_path(rel):
            continue
        if prefer_prev_verdict and rel == Path("verdict.json"):
            continue
        if prefer_prev_verdict and rel == Path("verdict.prev.json"):
            dst = resolved_snap / "verdict.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            continue
        dst = resolved_snap / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return resolved_snap


_HOST_VERDICT_MISMATCH_PREFIX = "[HOST FAIL-CLOSED] expected verdict for "


def _extract_unanchored_kill_reason(exec_json: Mapping[str, Any]) -> str | None:
    """Return ONLY pre-review execution kill reason; never leak `[REVIEW UNRESOLVED]` or post-fix text."""
    raw_kill = exec_json.get("kill_reason")
    if isinstance(raw_kill, str) and raw_kill.strip():
        return raw_kill.strip()
    # If the exec beacon was rewritten by a post-review/fix transition, omit post-review summary.
    if exec_json.get("prior_tag_before_review") or exec_json.get("prior_tag_before_fix"):
        return None
    raw_summary = exec_json.get("summary")
    if isinstance(raw_summary, str):
        clean = raw_summary.strip()
        if not clean:
            return None
        upper = clean.upper()
        if "[REVIEW UNRESOLVED]" in upper or "[FIXED]" in upper:
            return None
        if clean.startswith(_HOST_VERDICT_MISMATCH_PREFIX):
            clean = "[HOST FAIL-CLOSED] verdict node_id mismatch for " + clean[len(_HOST_VERDICT_MISMATCH_PREFIX) :]
        return clean
    return None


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
    CONFIRM = "CONFIRM"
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
    fresh_confirm: bool = False,
    confirm_tag: ReviewTag | None = None,
    review_short_circuited: bool = False,
) -> tuple[ReviewStep, int]:
    """Pure reducer: the next review/fix/recheck/confirm step for a node whose exec has settled, from beacons alone.

    Returns (step, fix_round). Used by the live run and by `--resume`, so both always agree on what is left.
    When `review_short_circuited=True`, a `FIXED` fix MUST still undergo a real blind LLM `RECHECK` even when
    `recheck_after_fix=False`, preserving 0% soundness loss.
    """
    if not review_enabled:
        return ReviewStep.DONE, 0
    if review_tag not in TERMINAL_REVIEW_TAGS:
        return ReviewStep.REVIEW, 0
    if review_tag in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}:
        if fresh_confirm and confirm_tag not in TERMINAL_REVIEW_TAGS:
            return ReviewStep.CONFIRM, 0
        return ReviewStep.DONE, 0
    if review_tag != ReviewTag.NEEDS_FIX or not fix_enabled or max_fix_rounds <= 0:
        return ReviewStep.DONE, 0
    if fix_tag in {None, FixTag.WAITING_REVIEW}:
        return ReviewStep.FIX, 1
    if fix_tag in {FixTag.RUNNING, FixTag.PAUSED, FixTag.WAITING_HW}:
        return ReviewStep.FIX, max(1, fix_round)
    # REFUTED and pre-audit short-circuited reviews always require a real blind LLM recheck
    # even if recheck_after_fix is False.
    if fix_tag not in {FixTag.FIXED, FixTag.REFUTED}:
        return ReviewStep.DONE, 0
    if fix_tag == FixTag.FIXED and not (recheck_after_fix or review_short_circuited):
        if fresh_confirm and confirm_tag not in TERMINAL_REVIEW_TAGS:
            return ReviewStep.CONFIRM, 0
        return ReviewStep.DONE, 0
    if recheck_tag not in TERMINAL_REVIEW_TAGS or recheck_round != fix_round:
        return ReviewStep.RECHECK, fix_round
    if recheck_tag == ReviewTag.NEEDS_FIX and fix_round < max_fix_rounds:
        return ReviewStep.FIX, fix_round + 1
    if recheck_tag in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES} and fresh_confirm and confirm_tag not in TERMINAL_REVIEW_TAGS:
        return ReviewStep.CONFIRM, 0
    return ReviewStep.DONE, 0


@dataclass(frozen=True)
class FixSessionPlan:
    """Deterministic session-key, split-counter, and clean-slate reset plan for a fix round."""

    session_key: str
    base_session_key: str
    reuse_executor: bool
    fix_kind: str  # "det" | "semantic"
    semantic_fix_round: int
    det_fix_round: int
    reset_cycle: int
    is_reset_round: bool
    active_reset_every: int
    prior_session_key: str | None


def resolve_fix_session_plan(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    fix_round: int,
    fix_kind: str = "semantic",
    prev_semantic_fix_round: int = 0,
    prev_det_fix_round: int = 0,
    prev_reset_cycle: int = 0,
) -> FixSessionPlan:
    """Pure deterministic mapping from (node, fix_round, fix_kind, prior counters) -> session key & reset plan.

    Uses node+cycle-scoped keys (`fix_reset_{node_id}_c{cycle}`, zero colons) so clean-slate resets never
    poison a lane's shared `exec` or `fix` sessions across sibling nodes.
    """
    raw_key = "fix" if node.command else spec.fix_session_key(lane)
    reuse_executor = raw_key == "exec"
    base_key = lane.exec_session_key(node.id) if reuse_executor else raw_key
    norm_kind = "det" if fix_kind == "det" else "semantic"
    sem_round = prev_semantic_fix_round + (1 if norm_kind == "semantic" else 0)
    det_round = prev_det_fix_round + (1 if norm_kind == "det" else 0)

    k_sem = spec.concurrency.fix_reset_every
    k_det = spec.concurrency.det_fix_reset_every
    scope = spec.concurrency.fix_reset_scope
    if scope == "all":
        active_k = k_sem
        is_reset = active_k >= 1 and (fix_round % active_k == 0)
    elif norm_kind == "det":
        active_k = k_det
        is_reset = active_k >= 1 and (det_round % active_k == 0)
    else:
        active_k = k_sem
        is_reset = active_k >= 1 and (sem_round % active_k == 0)

    cycle = prev_reset_cycle + (1 if is_reset else 0)
    if cycle == 0:
        session_key = base_key
        prior_key = None
    else:
        session_key = f"fix_reset_{node.id}_c{cycle}"
        prior_key = (base_key if cycle == 1 else f"fix_reset_{node.id}_c{cycle - 1}") if is_reset else None
    return FixSessionPlan(
        session_key=session_key,
        base_session_key=base_key,
        reuse_executor=reuse_executor,
        fix_kind=norm_kind,
        semantic_fix_round=sem_round,
        det_fix_round=det_round,
        reset_cycle=cycle,
        is_reset_round=is_reset,
        active_reset_every=active_k,
        prior_session_key=prior_key,
    )


def extract_pre_audit_short_circuit_findings(pre_audit: PreAuditResult) -> tuple[list[str], bool]:
    """Extract deterministic fixable pre-audit findings and whether unauthorized repo edits exist."""
    has_git_violation = bool(pre_audit.unexpected_git_changes)
    findings: list[str] = []
    if pre_audit.missing_artifacts:
        findings.append(f"missing_artifacts: {', '.join(pre_audit.missing_artifacts)}")
    for err in pre_audit.python_syntax_errors:
        findings.append(f"python_syntax_error: {err}")
    if pre_audit.verify_cmd_rc not in (None, 0):
        tail = (pre_audit.verify_cmd_tail or "").strip()
        suffix = f": {tail[:300]}" if tail else ""
        findings.append(f"verify_cmd failed (rc={pre_audit.verify_cmd_rc}){suffix}")
    return findings, has_git_violation


def _archive(path: Path) -> None:
    """Move a previous attempt's output aside so a fresh attempt can never be judged by stale files."""
    if path.is_file():
        path.replace(path.with_name(f"{path.stem}.prev{path.suffix}"))


_PROMPT_WT_DIR_RE = re.compile(
    r"""(?:^|[\s`"'(=])WT_DIR=(?:"([^"\n]+)"|'([^'\n]+)'|([^\s`"'();,]+))"""
)


def _capture_git_worktree_wip(wt_dir: Path, *, max_status_lines: int = 40, max_diff_chars: int = 2500) -> dict[str, Any]:
    """Read-only, bounded git status/diff snapshot for timeout WIP continuation and dirty-worktree notices."""
    out: dict[str, Any] = {"is_git": False, "branch": "", "head": "", "status_short": [], "diff_stat": "", "diff_excerpt": ""}
    if not wt_dir.is_dir():
        return out
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(wt_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return out
    if probe.returncode != 0 or probe.stdout.strip().lower() != "true":
        return out
    out["is_git"] = True

    def _run_git(*args: str) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(wt_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return ""
        return proc.stdout if proc.returncode == 0 else ""

    out["branch"] = _run_git("rev-parse", "--abbrev-ref", "HEAD").strip()
    out["head"] = _run_git("rev-parse", "--short", "HEAD").strip()
    raw_status = _run_git("status", "--short")
    status_lines = [ln.rstrip() for ln in raw_status.splitlines() if ln.strip()]
    out["status_short"] = status_lines[:max_status_lines]
    diff_stat = _run_git("diff", "--stat").strip()
    staged_stat = _run_git("diff", "--cached", "--stat").strip()
    if diff_stat and staged_stat:
        out["diff_stat"] = f"{diff_stat}\n[staged]\n{staged_stat}"[:2000]
    else:
        out["diff_stat"] = (diff_stat or staged_stat)[:2000]
    if max_diff_chars > 0 and (diff_stat or staged_stat):
        raw_diff = _run_git("diff", "--unified=2") or _run_git("diff", "--cached", "--unified=2")
        if raw_diff:
            excerpt = raw_diff.strip()
            if len(excerpt) > max_diff_chars:
                excerpt = excerpt[:max_diff_chars].rstrip() + "\n... (diff truncated)"
            out["diff_excerpt"] = excerpt
    return out


def _list_wip_inventory(directory: Path, *, max_files: int = 40, exclude_host_outputs: bool = False) -> list[dict[str, Any]]:
    """Bounded, symlink-safe inventory of regular files under `directory` (newest first)."""
    if not directory.is_dir() or directory.is_symlink():
        return []
    rows: list[tuple[float, str, int]] = []
    for root, dirs, files in os.walk(directory, followlinks=False):
        root_p = Path(root)
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in {"__pycache__", ".git", "steal"} and not (root_p / d).is_symlink()
        ]
        for name in sorted(files):
            fp = root_p / name
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            rel = str(fp.relative_to(directory))
            if exclude_host_outputs and rel in HOST_OUTPUTS:
                continue
            rows.append((st.st_mtime, rel, st.st_size))
    rows.sort(key=lambda item: (-item[0], item[1]))
    return [{"path": rel, "bytes": size} for _, rel, size in rows[:max_files]]


def _read_bounded_log_tail(path: Path, *, max_lines: int = 40, max_chars: int = 2500) -> str:
    """Read at most the final `max_lines` / `max_chars` from a regular log file without loading huge files."""
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return ""
        read_bytes = min(st.st_size, 32768)
        with path.open("rb") as fh:
            if st.st_size > read_bytes:
                fh.seek(st.st_size - read_bytes)
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [ln.rstrip() for ln in raw.splitlines()]
    tail = "\n".join(lines[-max_lines:]).strip()
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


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
    stop_status: StopStatus = StopStatus.LOCAL_CONVERGENCE
    deliverability: Deliverability = Deliverability.CONVERGED
    provenance: dict[str, Any] = field(default_factory=dict)
    defense_counts: dict[str, int] = field(default_factory=dict)
    failover: dict[str, Any] = field(default_factory=dict)
    holdout_status: dict[str, Any] | None = None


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
        tk_bin: str | Path | None = None,
        hw_poller: Callable[[Path, list[str]], dict[str, dict[str, Any]] | None] | None = None,
        hw_active_probe: Callable[[Path, str], list[dict[str, Any]] | None] | None = None,
        hw_outcome_fetcher: Callable[[Path, str, dict[str, Any] | None, int], dict[str, Any]] | None = None,
        defense_critic: RoleConfig | None = None,
        defense_calibration: NegativeControlCalibration | None = None,
        defense_witness_provider: Callable[
            [NodeSpec, DefenseAuditVerdict], DeterministicDefectWitness | Mapping[str, Any] | None
        ] | None = None,
        defense_forbidden_control_tokens: Sequence[str] = (),
        defense_scan_artifacts: bool = False,
        defense_critic_is_lighter_tier: bool | None = None,
        failover_clock: Callable[[], float] | None = None,
        defense_negative_control_nodes: Sequence[str] = (),
        holdout_vault: Any = None,
        telemetry_db: Path | str | None = None,
    ) -> None:
        self.spec = spec
        self.backend = backend or SubprocessProviderBackend()
        self.store = BeaconStore(spec.run_dir, spec=spec)
        self.failover = FailoverRegistry(spec.run_dir, spec.failover, clock=failover_clock)
        self.board = BoardStore(spec.run_dir)
        self.ticket_sync = TicketSync(
            repo_dir=spec.repo_dir,
            run_dir=spec.run_dir,
            config=spec.tickets,
            dag_name=spec.name,
            tk_bin=tk_bin,
            on_event=lambda kind, node, extra: self._emit(kind, node, **extra),
            write_guard=self._git_baseline_write_guard,
        )
        self.watchdog = StallWatchdog(
            spec.watchdog,
            repo_dir=spec.repo_dir,
            on_event=lambda kind, key, extra: self._emit(kind, key, **extra),
        )
        self._wd_lock = threading.Lock()
        self._turn_nudges: dict[str, int] = {}
        self._last_wd_action: dict[str, tuple[str, str]] = {}
        self._hw_auto_parked: dict[str, bool] = {}
        self._hw_poller = hw_poller
        self._hw_watch = JobWatch()
        self._hw_active_probe = hw_active_probe
        self._hw_outcome_fetcher = hw_outcome_fetcher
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
        self._git_baseline_lock = threading.Lock()
        self._settled_at_pass_start: frozenset[str] = frozenset()
        self._signals_seen = 0
        self._backend_mode = "mock" if isinstance(self.backend, MockProviderBackend) else "live"
        self._cleanup_failed = False
        self._cleanup_failed_reason = ""
        self._detach_latched = False
        # One provider process per warm session at a time (e.g. a fix turn reuses the executor's session).
        self._session_locks: dict[tuple[str, str], threading.RLock] = {}
        self._session_locks_guard = threading.Lock()
        # T5-Reverse defense-audit runtime state (opt-in, strictly advisory, unanchored).
        self._defense_dir_lock = threading.Lock()
        self._active_defense_dirs: dict[str, Path] = {}
        self._active_defense_cfgs: dict[str, RoleConfig] = {}
        self.defense_critic = defense_critic
        if defense_calibration is not None:
            self.defense_calibration: NegativeControlCalibration | None = defense_calibration
        elif spec.audit.defense_calibration_path is not None:
            try:
                self.defense_calibration = load_negative_control_calibration(spec.audit.defense_calibration_path)
            except (ValueError, OSError) as exc:
                raise DagValidationError(f"Invalid defense calibration file: {exc}") from exc
        else:
            self.defense_calibration = None
        if defense_witness_provider is not None:
            self.defense_witness_provider: Callable[
                [NodeSpec, DefenseAuditVerdict], DeterministicDefectWitness | Mapping[str, Any] | None
            ] | None = defense_witness_provider
        elif spec.audit.defense_witness_cmd:
            self.defense_witness_provider = self._run_configured_defense_witness_cmd
        else:
            self.defense_witness_provider = None
        self.defense_forbidden_control_tokens = tuple(defense_forbidden_control_tokens)
        self.defense_scan_artifacts = bool(defense_scan_artifacts)
        self.defense_critic_is_lighter_tier = defense_critic_is_lighter_tier
        self.defense_negative_control_nodes: frozenset[str] = frozenset(defense_negative_control_nodes)
        self.defense_monitor_path: Path = spec.run_dir / "defense_audits" / MONITOR_STATE_FILENAME
        self.defense_verdicts: dict[str, DefenseAuditVerdict] = {}
        self.defense_retirement: dict[str, RetirementEligibility] = {}
        # Sealed holdout vault & certified REUSE budget runtime state (never logs or persists secrets).
        self._holdout_lock = threading.RLock()
        self._holdout_vault: Any = holdout_vault
        self._certified_reuse_budget: Any = None
        self._holdout_status: dict[str, Any] | None = None
        self._holdout_reservations: dict[str, int] = {}
        self._holdout_node_recorded_count: dict[str, int] = {}
        # Normalized CLI/workflow telemetry recorder (pure stdlib, best-effort I/O never fails DAG runs).
        self._telemetry_db: Path | None = Path(telemetry_db).expanduser() if telemetry_db is not None else None
        self._telemetry: Any = None
        self._telemetry_turn_lock = threading.Lock()
        self._last_turn_ids: dict[tuple[str, str, int], str] = {}
        # Same-worktree serialization and timeout WIP continuation state (pure stdlib, deadlock-free).
        self._worktree_lock = threading.RLock()
        self._node_worktrees: dict[str, Path | None] = self._resolve_all_node_worktrees()
        self._active_worktree_execs: dict[Path, set[str]] = {}
        self._queued_or_active_reviews: set[str] = set()
        self._pre_init_inflight_wip: frozenset[str] = frozenset()
        self._last_timeout_wip_packet: dict[str, str] = {}

    def _init_telemetry(self) -> None:
        try:
            from .telemetry import RunTelemetryRecorder, config_from_dag_spec

            cfg_id, cfg_summary = config_from_dag_spec(self.spec)
            allow_ledger = (
                self._telemetry_db is not None
                or bool(os.environ.get("FAST_AGENT_TELEMETRY_DB", "").strip())
                or self._backend_mode != "mock"
            )
            self._telemetry = RunTelemetryRecorder(
                run_id=self.store.run_id,
                run_dir=self.spec.run_dir,
                dag_name=self.spec.name,
                config_id=cfg_id,
                config_summary=cfg_summary,
                telemetry_db=self._telemetry_db,
                enable_ledger=allow_ledger,
            )
        except Exception:
            self._telemetry = None

    def _record_telemetry_turn(
        self,
        *,
        node_id: str,
        lane_id: str,
        role: str,
        attempt: int,
        round_num: int,
        warm_resumed: bool,
        forked: bool,
        failover_used: bool,
        provider: str,
        model: str,
        effort: str,
        session_id: str | None,
        rc: int,
        timed_out: bool,
        paused: bool,
        verdict: str | None,
        elapsed_s: float,
        raw_usage: Mapping[str, Any] | None,
    ) -> str | None:
        rec = self._telemetry
        if rec is None:
            return None
        try:
            turn_id, _ = rec.record_turn(
                node_id=node_id,
                lane_id=lane_id,
                role=role,
                attempt=attempt,
                round_num=round_num,
                warm_resumed=warm_resumed,
                forked=forked,
                failover_used=failover_used,
                provider=provider,
                model=model,
                effort=effort,
                session_id=session_id,
                rc=rc,
                timed_out=timed_out,
                paused=paused,
                verdict=verdict,
                elapsed_s=elapsed_s,
                raw_usage=raw_usage,
            )
            if turn_id:
                with self._telemetry_turn_lock:
                    self._last_turn_ids[(node_id, role, round_num)] = turn_id
            return turn_id
        except Exception:
            return None

    def _update_telemetry_verdict(self, node_id: str, role: str, verdict: str | None, *, round_num: int = 0) -> None:
        rec = self._telemetry
        if rec is None or not verdict:
            return
        try:
            with self._telemetry_turn_lock:
                turn_id = self._last_turn_ids.pop((node_id, role, round_num), None)
            if turn_id:
                rec.update_turn_verdict(turn_id, verdict)
        except Exception:
            return

    def _compact_usage_extra(self, res: ProviderResult) -> dict[str, Any]:
        """Return additive `{"usage": ...}` for `*_DONE` events when token or cost usage is present."""
        if not isinstance(res.usage, Mapping) or not res.usage:
            return {}
        try:
            from .telemetry import normalize_provider_usage

            pricing = getattr(self._telemetry, "pricing", None)
            norm = normalize_provider_usage(
                res.effective_provider or "",
                res.usage,
                model=res.effective_model or None,
                pricing=pricing,
            )
            if norm.has_data:
                return {"usage": norm.to_compact_dict()}
        except Exception:
            pass
        return {}

    @property
    def holdout_vault(self) -> Any:
        return self._holdout_vault

    @property
    def certified_reuse_budget(self) -> Any:
        return self._certified_reuse_budget

    @staticmethod
    def _is_holdout_scoring_node(node: NodeSpec) -> bool:
        """Return True for tournament adjudicators (`<id>__*` soft_deps) or explicit metadata.holdout_query nodes."""
        if isinstance(node.metadata, Mapping) and node.metadata.get("holdout_query") is True:
            return True
        prefix = f"{node.id}__"
        return any(dep.startswith(prefix) for dep in node.soft_deps)

    @staticmethod
    def _required_holdout_queries(node: NodeSpec, dep_tags: Mapping[str, ExecTag] | None = None) -> int:
        """Compute required holdout queries for `node` (surviving `<id>__*` variants, or explicit metadata, min 1)."""
        if isinstance(node.metadata, Mapping):
            raw_q = node.metadata.get("holdout_queries")
            if raw_q is not None and not isinstance(raw_q, bool) and isinstance(raw_q, int) and raw_q >= 1:
                return raw_q
        prefix = f"{node.id}__"
        variant_deps = list(dict.fromkeys(d for d in (*node.hard_deps, *node.soft_deps) if d.startswith(prefix)))
        if variant_deps:
            if dep_tags is not None:
                surviving = sum(1 for d in variant_deps if dep_tags.get(d) == ExecTag.PROCEED)
                return max(1, surviving)
            return max(1, len(variant_deps))
        return 1

    @staticmethod
    def _holdout_tallies_from_status(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if status is None:
            return None
        return {
            "partition": status.get("partition"),
            "unexposed": int(status.get("unexposed", 0)),
            "exposed": int(status.get("exposed", 0)),
            "promotions_spent": status.get("promotions_spent"),
            "max_promotions": status.get("max_promotions"),
            "remaining_promotions": status.get("remaining_promotions"),
            "queries_spent": status.get("queries_spent"),
            "max_queries": status.get("max_queries"),
            "total_queries_spent": status.get("total_queries_spent"),
            "global_max_queries": status.get("global_max_queries"),
            "remaining_queries": status.get("remaining_queries"),
            "status": status.get("status"),
        }

    @staticmethod
    def _is_hard_halted_for_queries(status: Mapping[str, Any]) -> bool:
        if (
            status.get("popoviciu_violated")
            or status.get("hoeffding_fallback_exhausted")
            or status.get("partition_size_shrunk")
        ):
            return True
        protocol = str(status.get("protocol") or "halt_on_k")
        if protocol == "continue_after_k":
            if status.get("max_queries") is not None or status.get("global_max_queries") is not None:
                rem_q = status.get("remaining_queries")
                return rem_q is not None and int(rem_q) <= 0
            return False
        return bool(status.get("exhausted") or status.get("halt_promotion"))

    def refresh_holdout_status(
        self,
        *,
        observed_paired_variance: float | None = None,
    ) -> dict[str, Any] | None:
        """Recompute sanitized holdout exposure + REUSE budget status and sync STATE.md / beacons snapshot."""
        with self._holdout_lock:
            vault = self._holdout_vault
            if vault is None:
                return None
            from .tournament import evaluate_holdout_budget

            hv = self.spec.holdout_vault
            rb = hv.reuse_budget if hv is not None else None
            tallies = vault.exposure_tallies(include_matrix_counts=True)
            budget_st = evaluate_holdout_budget(
                vault,
                partition=hv.partition if hv is not None else "holdout",
                max_queries=rb.max_queries if rb is not None else None,
                max_promotions=rb.max_promotions if rb is not None else None,
                global_max_queries=rb.global_max_queries if rb is not None else None,
                global_max_promotions=rb.global_max_promotions if rb is not None else None,
                certified_budget=self._certified_reuse_budget,
                protocol=rb.protocol if rb is not None else None,
                observed_paired_variance=observed_paired_variance,
                warn_ratio=rb.warn_ratio if rb is not None else 0.80,
            )
            status: dict[str, Any] = {
                "vault_dir": str(vault.vault_dir),
                "key_source": hv.key_source if hv is not None else "injected",
                "partition": budget_st.get("partition"),
                "protocol": budget_st.get("protocol"),
                "fail_closed": hv.fail_closed if hv is not None else True,
                "unexposed": int(tallies.get("unexposed", 0)),
                "exposed": int(tallies.get("exposed", 0)),
                "anchors": int(tallies.get("anchors", 0)),
                "retired": int(tallies.get("retired", 0)),
                "by_partition": tallies.get("by_partition", {}),
                "queries_spent": int(budget_st.get("queries_spent", 0)),
                "max_queries": budget_st.get("max_queries"),
                "remaining_queries": budget_st.get("remaining_queries"),
                "total_queries_spent": int(budget_st.get("total_queries_spent", 0)),
                "global_max_queries": budget_st.get("global_max_queries"),
                "promotions_spent": int(budget_st.get("promotions_spent", 0)),
                "max_promotions": budget_st.get("max_promotions"),
                "remaining_promotions": budget_st.get("remaining_promotions"),
                "total_promotions_spent": int(budget_st.get("total_promotions_spent", 0)),
                "global_max_promotions": budget_st.get("global_max_promotions"),
                "promotion_exhausted": bool(budget_st.get("promotion_exhausted", False)),
                "exhausted": bool(budget_st.get("exhausted", False)),
                "halt_promotion": bool(budget_st.get("halt_promotion", False)),
                "can_promote": bool(budget_st.get("can_promote", True)),
                "channel_leakage_alarm": bool(budget_st.get("channel_leakage_alarm", False)),
                "variance_ceiling_violated": bool(budget_st.get("variance_ceiling_violated", False)),
                "variance_invalidated_latched": bool(budget_st.get("variance_invalidated_latched", False)),
                "popoviciu_violated": bool(budget_st.get("popoviciu_violated", False)),
                "partition_size_shrunk": bool(budget_st.get("partition_size_shrunk", False)),
                "variance_invalidation_warning": budget_st.get("variance_invalidation_warning"),
                "hoeffding_fallback_max_queries": budget_st.get("hoeffding_fallback_max_queries"),
                "hoeffding_fallback_exhausted": budget_st.get("hoeffding_fallback_exhausted"),
                "status": str(budget_st.get("status", "OK")),
                "integrity_ok": True,
                "message": budget_st.get("message"),
                "certified_budget": budget_st.get("certified_budget"),
            }
            self._holdout_status = status
            self.store.set_holdout_tallies(self._holdout_tallies_from_status(status))
            if self.store.beacons_dir.is_dir():
                try:
                    self.store.save_holdout_status(status)
                except OSError:
                    pass
            return dict(status)

    def _persist_holdout_integrity_failure(self, exc: Exception) -> dict[str, Any]:
        """Record a holdout vault integrity failure in memory and atomically on disk for status --json parity."""
        with self._holdout_lock:
            base_hs = dict(self._holdout_status) if self._holdout_status is not None else {}
            base_hs["status"] = "ERROR"
            base_hs["integrity_ok"] = False
            base_hs["integrity_error"] = redact_home_paths(str(exc))[:240]
            self._holdout_status = dict(base_hs)
            self.store.set_holdout_tallies(self._holdout_tallies_from_status(base_hs))
            if self.store.beacons_dir.is_dir():
                try:
                    self.store.save_holdout_status(base_hs)
                except (OSError, DagValidationError):
                    pass
            return base_hs

    def _init_and_check_holdout_vault(self) -> None:
        """Open, verify integrity of, and enforce preflight REUSE budget caps on `spec.holdout_vault`."""
        hv = self.spec.holdout_vault
        if hv is None and self._holdout_vault is None:
            return
        from .tournament import ReuseBudgetExhaustedError, open_existing_vault

        if self._holdout_vault is None:
            assert hv is not None
            try:
                self._holdout_vault = open_existing_vault(
                    hv.vault_dir,
                    key_env=hv.key_env,
                    key_file=hv.key_file,
                )
            except (ValueError, OSError) as exc:
                self._emit("HOLDOUT_VAULT_ERROR", "ALL", stage="preflight", error=str(exc)[:240])
                raise DagValidationError(f"Holdout vault initialization failed: {exc}") from exc

        try:
            integrity = self._holdout_vault.verify_integrity()
        except (ValueError, OSError) as exc:
            self._emit("HOLDOUT_VAULT_ERROR", "ALL", stage="preflight_integrity", error=redact_home_paths(str(exc))[:240])
            self._persist_holdout_integrity_failure(exc)
            raise DagValidationError(f"Holdout vault integrity verification failed: {exc}") from exc

        if hv is not None and hv.reuse_budget is not None and hv.reuse_budget.has_certified_params:
            self._certified_reuse_budget = hv.reuse_budget.compute_certified_budget()

        status = self.refresh_holdout_status()
        assert status is not None
        self.store.render_state_md(
            stop_status="RUNNING",
            deliverability="WITHHELD",
            holdout_tallies=self._holdout_tallies_from_status(status),
        )
        self._emit(
            "HOLDOUT_VAULT_READY",
            "ALL",
            partition=status.get("partition"),
            fixtures_verified=integrity.get("fixtures_verified", 0),
            unexposed=status.get("unexposed", 0),
            exposed=status.get("exposed", 0),
            queries_spent=status.get("queries_spent", 0),
            max_queries=status.get("max_queries"),
            promotions_spent=status.get("promotions_spent", 0),
            max_promotions=status.get("max_promotions"),
            status=status.get("status"),
        )
        if self._is_hard_halted_for_queries(status):
            msg = str(status.get("message") or "Holdout REUSE budget exhausted")
            self._emit(
                "HOLDOUT_BUDGET_EXHAUSTED",
                "ALL",
                stage="preflight",
                partition=status.get("partition"),
                protocol=status.get("protocol"),
                queries_spent=status.get("queries_spent"),
                max_queries=status.get("max_queries"),
                remaining_queries=status.get("remaining_queries"),
                promotions_spent=status.get("promotions_spent"),
                max_promotions=status.get("max_promotions"),
                remaining_promotions=status.get("remaining_promotions"),
                message=msg[:240],
            )
            self.store.render_state_md(
                stop_status=StopStatus.BOUNDED_STOP.value,
                deliverability=Deliverability.WITHHELD.value,
                holdout_tallies=self._holdout_tallies_from_status(status),
            )
            if hv is None or hv.fail_closed:
                raise DagValidationError(f"Holdout REUSE budget exhausted: {msg}") from ReuseBudgetExhaustedError(msg)
        elif status.get("warning") or status.get("promotion_exhausted") or status.get("channel_leakage_alarm"):
            self._emit(
                "HOLDOUT_BUDGET_WARNING",
                "ALL",
                stage="preflight",
                partition=status.get("partition"),
                protocol=status.get("protocol"),
                queries_spent=status.get("queries_spent"),
                max_queries=status.get("max_queries"),
                promotions_spent=status.get("promotions_spent"),
                max_promotions=status.get("max_promotions"),
                channel_leakage_alarm=status.get("channel_leakage_alarm"),
                message=str(status.get("message") or "")[:240],
            )

    def enforce_holdout_budget(
        self,
        node_id: str = "ALL",
        *,
        stage: str = "scoring",
        required_queries: int = 1,
        reserve: bool = False,
        observed_paired_variance: float | None = None,
    ) -> dict[str, Any]:
        """Re-verify vault integrity and fail closed on REUSE cap exhaustion (with atomic reservation) before scoring."""
        from .tournament import ReuseBudgetExhaustedError

        with self._holdout_lock:
            vault = self._holdout_vault
            if vault is None:
                raise DagValidationError("Holdout vault is not initialized")
            try:
                vault.verify_integrity()
            except (ValueError, OSError) as exc:
                self._emit("HOLDOUT_VAULT_ERROR", node_id, stage=stage, error=redact_home_paths(str(exc))[:240])
                self._persist_holdout_integrity_failure(exc)
                raise
            status = self.refresh_holdout_status(observed_paired_variance=observed_paired_variance)
            assert status is not None
            reserved_other = sum(q for k, q in self._holdout_reservations.items() if k != node_id)
            rem_q = status.get("remaining_queries")
            eff_rem_q = (int(rem_q) - reserved_other) if rem_q is not None else None
            insufficient_queries = eff_rem_q is not None and eff_rem_q < max(1, int(required_queries))
            if self._is_hard_halted_for_queries(status) or insufficient_queries:
                if insufficient_queries and not self._is_hard_halted_for_queries(status):
                    msg = (
                        f"Holdout REUSE budget insufficient for {required_queries} required query(ies) "
                        f"(remaining={rem_q}, inflight_reserved={reserved_other}, effective_remaining={eff_rem_q})"
                    )
                else:
                    msg = str(status.get("message") or "Holdout REUSE budget exhausted")
                self._emit(
                    "HOLDOUT_BUDGET_EXHAUSTED",
                    node_id,
                    stage=stage,
                    partition=status.get("partition"),
                    protocol=status.get("protocol"),
                    required_queries=required_queries,
                    inflight_reserved=reserved_other,
                    queries_spent=status.get("queries_spent"),
                    max_queries=status.get("max_queries"),
                    remaining_queries=status.get("remaining_queries"),
                    promotions_spent=status.get("promotions_spent"),
                    max_promotions=status.get("max_promotions"),
                    remaining_promotions=status.get("remaining_promotions"),
                    message=msg[:240],
                )
                self.store.render_state_md(
                    stop_status="RUNNING",
                    deliverability="WITHHELD",
                    holdout_tallies=self._holdout_tallies_from_status(status),
                )
                if self.spec.holdout_vault is None or self.spec.holdout_vault.fail_closed:
                    raise ReuseBudgetExhaustedError(msg)
            if reserve:
                self._holdout_reservations[node_id] = max(1, int(required_queries))
            return status

    def record_holdout_query(
        self,
        node_id: str,
        *,
        promoted: bool = False,
        delta_queries: int = 1,
        delta_promotions: int | None = None,
        partition: str | None = None,
        note: str | None = None,
        observed_paired_variance: float | None = None,
    ) -> dict[str, Any]:
        """Atomically record a holdout query/promotion under vault flock and enforce REUSE hard-halts."""
        from .tournament import ReuseBudgetExhaustedError

        with self._holdout_lock:
            vault = self._holdout_vault
            if vault is None:
                raise DagValidationError("Holdout vault is not initialized")
            hv = self.spec.holdout_vault
            rb = hv.reuse_budget if hv is not None else None
            eff_part = partition or (hv.partition if hv is not None else "holdout")
            try:
                vault.verify_integrity()
                vault.record_promotion_query(
                    partition=eff_part,
                    delta_queries=delta_queries,
                    promoted=promoted,
                    delta_promotions=delta_promotions,
                    note=note or f"node:{node_id}",
                    max_queries=rb.max_queries if rb is not None else None,
                    max_promotions=rb.max_promotions if rb is not None else None,
                    global_max_queries=rb.global_max_queries if rb is not None else None,
                    global_max_promotions=rb.global_max_promotions if rb is not None else None,
                    certified_budget=self._certified_reuse_budget,
                    protocol=rb.protocol if rb is not None else None,
                    observed_paired_variance=observed_paired_variance,
                )
            except ReuseBudgetExhaustedError as exc:
                self._holdout_reservations.pop(node_id, None)
                status = self.refresh_holdout_status(observed_paired_variance=observed_paired_variance) or {}
                self._emit(
                    "HOLDOUT_BUDGET_EXHAUSTED",
                    node_id,
                    stage="record_query",
                    partition=eff_part,
                    promoted=promoted,
                    delta_queries=delta_queries,
                    queries_spent=status.get("queries_spent"),
                    max_queries=status.get("max_queries"),
                    remaining_queries=status.get("remaining_queries"),
                    promotions_spent=status.get("promotions_spent"),
                    max_promotions=status.get("max_promotions"),
                    remaining_promotions=status.get("remaining_promotions"),
                    message=str(exc)[:240],
                )
                self.store.render_state_md(
                    stop_status="RUNNING",
                    deliverability="WITHHELD",
                    holdout_tallies=self._holdout_tallies_from_status(status),
                )
                raise
            except (ValueError, OSError) as exc:
                self._holdout_reservations.pop(node_id, None)
                self._emit("HOLDOUT_VAULT_ERROR", node_id, stage="record_query", error=redact_home_paths(str(exc))[:240])
                self._persist_holdout_integrity_failure(exc)
                raise
            self._holdout_reservations.pop(node_id, None)
            self._holdout_node_recorded_count[node_id] = self._holdout_node_recorded_count.get(node_id, 0) + 1
            status = self.refresh_holdout_status(observed_paired_variance=observed_paired_variance)
            assert status is not None
            self.store.render_state_md(
                stop_status="RUNNING",
                deliverability="WITHHELD",
                holdout_tallies=self._holdout_tallies_from_status(status),
            )
            self._emit(
                "HOLDOUT_QUERY_RECORDED",
                node_id,
                partition=eff_part,
                promoted=promoted,
                delta_queries=delta_queries,
                queries_spent=status.get("queries_spent"),
                max_queries=status.get("max_queries"),
                remaining_queries=status.get("remaining_queries"),
                promotions_spent=status.get("promotions_spent"),
                max_promotions=status.get("max_promotions"),
                remaining_promotions=status.get("remaining_promotions"),
                status=status.get("status"),
            )
            return status

    # ------------------------------------------------------------------ helpers

    def _emit(self, kind: str, node_id: str, **data: Any) -> None:
        rec = self.store.log_event(kind, node_id, **data)
        if self._event_sink is not None:
            self._event_sink(rec)

    def _archive_rollback_guidance(self, node_dir: Path) -> None:
        """Archive or clear `rollback_guidance.md` once a rerun writes a fresh terminal exec beacon."""
        guidance = node_dir / ROLLBACK_GUIDANCE_FILENAME
        try:
            st = os.lstat(guidance)
        except FileNotFoundError:
            return
        if stat.S_ISREG(st.st_mode):
            archive_outputs(node_dir, only={ROLLBACK_GUIDANCE_FILENAME})
        elif stat.S_ISDIR(st.st_mode):
            shutil.rmtree(guidance)
        else:
            guidance.unlink(missing_ok=True)

    def _hw_wait_file(self, node: NodeSpec, role: str) -> Path:
        return self.store.beacons_dir / ".hw_wait" / self.store.run_id / node.id / f"{role}.json"

    def _parked_hw_owners(self, run_id: str | None = None) -> set[str]:
        """Return canonical worker_owner strings whose hardware jobs are intentionally parked in WAITING_HW."""
        rid = run_id or self.store.run_id
        if not rid:
            return set()
        root = self.store.beacons_dir / ".hw_wait" / rid
        if not root.is_dir():
            return set()
        valid_nodes = set(self._node_map)
        owners: set[str] = set()
        for path in root.glob("*/*.json"):
            if path.name.endswith(".last.json") or path.name.startswith("."):
                continue
            nid = path.parent.name
            role = path.stem
            if nid not in valid_nodes or role not in {"exec", "fix", "steal"}:
                continue
            if not read_hw_wait_file(path):
                continue
            # Always derive owner canonically from (run_id, node_id, role); never trust arbitrary disk text.
            owners.add(worker_owner(rid, nid, role))
        return owners

    def _clear_all_hw_wait_files(self, run_id: str | None = None) -> None:
        rid = run_id or self.store.run_id
        if not rid:
            return
        root = self.store.beacons_dir / ".hw_wait" / rid
        if not root.is_dir():
            return
        for path in root.glob("*/*.json"):
            if path.name.endswith(".last.json") or path.name.startswith("."):
                continue
            path.unlink(missing_ok=True)

    def _poll_hw_jobs(self, job_ids: list[str]) -> dict[str, dict[str, Any]] | None:
        if self._hw_poller is not None:
            return self._hw_poller(self.spec.repo_dir, job_ids)
        return self._hw_watch.poll(job_ids, lambda ids: poll_hw_jobs(self.spec.repo_dir, ids))

    def _list_active_hw_jobs(self, owner: str) -> list[dict[str, Any]] | None:
        if self._hw_active_probe is not None:
            return self._hw_active_probe(self.spec.repo_dir, owner)
        if self._backend_mode == "mock":
            return []
        return list_active_owner_jobs(self.spec.repo_dir, owner)

    def _fetch_hw_outcome(self, job_id: str, status_job: dict[str, Any] | None) -> dict[str, Any]:
        tail_bytes = self.spec.hw_park.log_tail_bytes
        if self._hw_outcome_fetcher is not None:
            return self._hw_outcome_fetcher(self.spec.repo_dir, job_id, status_job, tail_bytes)
        if self._backend_mode == "mock" and self._hw_poller is not None:
            st_dict = status_job if isinstance(status_job, dict) else {}
            spec = st_dict.get("spec") if isinstance(st_dict.get("spec"), dict) else {}
            rec = st_dict.get("receipt") if isinstance(st_dict.get("receipt"), dict) else {}
            peak_gb = st_dict.get("peak_phys_gb", rec.get("peak_phys_gb"))
            if peak_gb is None:
                for mk in ("peak_phys_footprint_mib", "peak_rss_mib", "peak_rss_mb"):
                    val = rec.get(mk, st_dict.get(mk))
                    if val is not None:
                        peak_gb = round(float(val) / 1024.0, 3)
                        break
            return {
                "job_id": job_id,
                "label": str(spec.get("label") or job_id),
                "state": str(st_dict.get("state") or rec.get("state") or "unknown"),
                "exit_code": st_dict.get("exit_code", rec.get("exit_code", 0 if st_dict.get("state") == "succeeded" else None)),
                "node_id": st_dict.get("node_id") or rec.get("node_id") or st_dict.get("assigned_node"),
                "elapsed_s": rec.get("duration_sec") or rec.get("exec_duration_sec") or st_dict.get("elapsed_sec"),
                "peak_phys_gb": peak_gb,
                "swap_delta_mib": rec.get("swap_delta_mib", st_dict.get("swap_delta_mib")),
                "error": st_dict.get("failure_reason") or rec.get("failure_reason") or st_dict.get("error"),
                "log_tail": str(st_dict.get("log_tail") or st_dict.get("last_log_line") or ""),
            }
        return fetch_hw_job_outcome(
            self.spec.repo_dir,
            job_id,
            status_job=status_job,
            log_tail_bytes=tail_bytes,
        )

    @staticmethod
    def _extract_live_session_id(provider: ProviderKind, log_file: Path, log_start: int) -> str | None:
        """Read only bytes emitted in the current turn to see if a resumable session_id already exists."""
        if not log_file.is_file():
            return None
        try:
            with log_file.open("rb") as fh:
                fh.seek(log_start)
                text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        if not text:
            return None
        if provider == ProviderKind.CODEX:
            return parse_codex_jsonl(text)[0]
        if provider == ProviderKind.CLAUDE:
            return parse_claude_stream_json(text)[0]
        if provider == ProviderKind.AGY:
            return parse_agy_stream_json(text)[0]
        return None

    def _consume_hw_wait_file(self, wait_file: Path) -> None:
        if wait_file.is_file():
            try:
                wait_file.replace(wait_file.with_name(f"{wait_file.stem}.last.json"))
            except OSError:
                wait_file.unlink(missing_ok=True)

    def _await_hw_jobs(
        self,
        *,
        node: NodeSpec,
        lane: LaneSpec,
        role: str,
        owner: str,
        wait_file: Path,
        wait_state: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], float, bool] | str:
        """Park outside semaphores/session-locks until fast-worker jobs reach terminal state (or stop/detach)."""
        jobs_meta = list(wait_state.get("jobs") or ())
        job_ids = [str(j["job_id"]) for j in jobs_meta if j.get("job_id")]
        wait_mode = str(wait_state.get("wait_mode") or "all")
        t0 = time.monotonic()
        deadline = t0 + max(0.05, float(self.spec.hw_park.max_wait_s))
        poll_s = max(0.02, float(self.spec.hw_park.poll_s))
        missing_polls: dict[str, int] = {}
        seen_ids: set[str] = set()
        latest_map: dict[str, dict[str, Any]] = {}
        done_ids: set[str] = set()
        unavailable = False

        while True:
            if self.store.stop_requested():
                try:
                    self._reconcile(f"{node.id} {role} stopped while WAITING_HW", owner, force=True)
                except DagValidationError:
                    pass
                finally:
                    wait_file.unlink(missing_ok=True)
                return STOP
            if self._detaching():
                # Keep wait_file and fast-worker jobs intact so `--resume` picks up completed receipts!
                return DETACH

            pending = [jid for jid in job_ids if jid not in done_ids]
            polled = self._poll_hw_jobs(pending)
            if self._detaching() or self.store.stop_requested():
                continue
            if polled is None and not unavailable and self._hw_poller is None:
                self._emit("HW_WATCH_UNAVAILABLE", node.id, lane=lane.id, role=role,
                           hint="Check coordinator health and fast-worker job-states support in the runner repo")
            unavailable = polled is None
            if polled is not None:
                latest_map.update(polled)
                for jid in pending:
                    info = polled.get(jid)
                    if info is not None:
                        seen_ids.add(jid)
                        missing_polls.pop(jid, None)
                        st = str(info.get("state") or "").lower()
                        if st in TERMINAL_HW_JOB_STATES:
                            done_ids.add(jid)
                    else:
                        # If a job vanished across 3 consecutive healthy polls (e.g. GC'd),
                        # overwrite latest_map so we stop waiting and report the disappearance honestly.
                        missing_polls[jid] = missing_polls.get(jid, 0) + 1
                        if missing_polls[jid] >= 3:
                            prev_info = latest_map.get(jid) or {}
                            latest_map[jid] = {
                                **prev_info,
                                "job_id": jid,
                                "state": "missing",
                                "failure_reason": (
                                    "Job no longer present in fast-worker"
                                    if jid in seen_ids
                                    else "Job not found in fast-worker coordinator"
                                ),
                            }
                            done_ids.add(jid)
                ready = (bool(done_ids) if wait_mode == "any" else len(done_ids) == len(job_ids))
                if ready:
                    meta_by_id = {str(j["job_id"]): j for j in jobs_meta if j.get("job_id")}
                    summary: list[dict[str, Any]] = []
                    for jid in job_ids:
                        st_job = latest_map.get(jid)
                        st = str((st_job or {}).get("state") or "unknown").lower()
                        if st in TERMINAL_HW_JOB_STATES:
                            out = self._fetch_hw_outcome(jid, st_job)
                        else:
                            out = {
                                "job_id": jid,
                                "label": str(meta_by_id.get(jid, {}).get("label") or jid),
                                "state": st,
                                "exit_code": (st_job or {}).get("exit_code"),
                                "node_id": (st_job or {}).get("node_id") or (st_job or {}).get("assigned_node"),
                                "elapsed_s": None,
                                "peak_phys_gb": None,
                                "swap_delta_mib": None,
                                "error": (st_job or {}).get("failure_reason") or (st_job or {}).get("error"),
                                "log_tail": "",
                            }
                        if (not out.get("label") or out["label"] == jid) and jid in meta_by_id:
                            out["label"] = str(meta_by_id[jid].get("label") or jid)
                        summary.append(out)
                    return summary, round(time.monotonic() - t0, 2), False

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._emit("HW_WAIT_TIMEOUT", node.id, lane=lane.id, role=role, job_ids=job_ids, max_wait_s=self.spec.hw_park.max_wait_s)
                try:
                    self._reconcile(f"{node.id} {role} exceeded hw_park.max_wait_s", owner, force=True)
                except DagValidationError:
                    pass
                summary = [
                    {
                        "job_id": jid,
                        "label": str(next((m.get("label") for m in jobs_meta if m.get("job_id") == jid), jid)),
                        "state": str((latest_map.get(jid) or {}).get("state") or "timed_out"),
                        "exit_code": (latest_map.get(jid) or {}).get("exit_code"),
                        "node_id": (latest_map.get(jid) or {}).get("node_id") or (latest_map.get(jid) or {}).get("assigned_node"),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "peak_phys_gb": None,
                        "swap_delta_mib": None,
                        "error": f"Exceeded hw_park.max_wait_s ({self.spec.hw_park.max_wait_s}s)",
                        "log_tail": "",
                    }
                    for jid in job_ids
                ]
                return summary, round(time.monotonic() - t0, 2), True

            delay = poll_s
            if self._hw_poller is None:
                if polled is None:
                    delay = min(1.0, max(0.02, self._hw_watch.retry_delay()))
                elif isinstance(polled, WatchedStates):
                    # Re-arm promptly after a transition or a quiet long poll.
                    delay = min(delay, 0.1)
            self.store.wait_for_change(min(delay, remaining))

    def _reconcile(
        self,
        reason: str,
        owner: str | None = None,
        *,
        prior: dict[str, Any] | None = None,
        exclude_owners: set[str] | None = None,
        extra_owners: set[str] | None = None,
        force: bool = False,
    ) -> None:
        # Use the owning run's configuration even when a new manifest replaces it.
        rid = prior["run_id"] if prior else self.store.run_id
        mock = (prior.get("backend") if prior else self._backend_mode) == "mock"
        survey = prior.get("survey") if prior else self.spec.survey
        pending = self.store.cleanup_pending
        if owner and (not mock or force):
            owners = {owner}
        else:
            # Only configured verifiers can launch jobs in mock runs.
            nodes = ((item["id"], item.get("has_verifier", True)) for item in prior["nodes"]) if prior else (
                (n.id, n.verify_cmd or self.spec.audit.verify_cmd) for n in self.spec.nodes
            )
            owners = {
                worker_owner(rid, nid, role) for nid, has_verifier in nodes if not mock or has_verifier
                for role in (("verify",) if mock else WORKER_ROLES)
            }
            if survey and not mock:
                owners.add(worker_owner(rid, ".survey", "survey"))
            if owner:
                owners.intersection_update({owner})
        if extra_owners:
            owners.update(extra_owners)
        if exclude_owners:
            owners.difference_update(exclude_owners)
        if not owners and (owner or exclude_owners or not pending.exists()):
            return
        try:
            jobs = reconcile_jobs(self.spec.repo_dir, owners, reason, pending)
            if owner is None and not exclude_owners:
                pending.unlink(missing_ok=True)  # only a full sweep discharges the run's obligation
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            self._cleanup_failed = True
            self._cleanup_failed_reason = redact_home_paths(f"worker cleanup failed ({reason}): {exc}")[:240]
            pending.touch()
            if self.store.beacons_dir.is_dir():
                try:
                    self.store.save_run_integrity(
                        cleanup_failed=True,
                        reason=self._cleanup_failed_reason,
                        run_id=rid,
                    )
                except (OSError, DagValidationError):
                    pass
            self._emit("WORKER_CLEANUP_FAILED", "ALL", reason=reason, error=str(exc))
            raise DagValidationError("Cannot confirm that previous fast-worker jobs have stopped") from exc
        if jobs:
            self._emit("WORKER_JOBS_CANCELLED", "ALL", jobs=jobs, reason=reason)

    def _add_dirs_for_lane(self, lane: LaneSpec, node: NodeSpec, role: str) -> tuple[Path, ...]:
        if role == "survey":
            return ()
        if role == DEFENSE_AUDIT_ROLE:
            # Strictly isolate defense critic from run_dir, ANY ancestor of run_dir,
            # history/, transcripts/, beacons/, defense_audits/, sibling nodes, and non-critic skills.
            run_root = self.spec.run_dir.resolve()
            vault_root = self.spec.holdout_vault.vault_dir.resolve() if self.spec.holdout_vault is not None else None
            key_file_root = (
                self.spec.holdout_vault.key_file.resolve()
                if (self.spec.holdout_vault is not None and self.spec.holdout_vault.key_file is not None)
                else None
            )
            with self._defense_dir_lock:
                allowed_dir = (self._active_defense_dirs.get(node.id) or (self.spec.run_dir / node.id)).resolve()
                active_cfg = self._active_defense_cfgs.get(node.id) or self._effective_defense_critic(lane)

            def _is_forbidden(path: Path) -> bool:
                rd = path.resolve()
                # Block run_root itself AND any ancestor of run_root (e.g. parent dir granting access to board/history).
                if run_root.is_relative_to(rd):
                    return True
                # Inside run_root, allow ONLY the exact target node_dir or staged unanchored snapshot_dir.
                if rd.is_relative_to(run_root) and rd != allowed_dir:
                    return True
                if vault_root is not None and (rd.is_relative_to(vault_root) or vault_root.is_relative_to(rd)):
                    return True
                if key_file_root is not None and (rd == key_file_root or key_file_root.is_relative_to(rd)):
                    return True
                return False

            dirs: list[Path] = [allowed_dir]
            for d in self.spec.add_dirs:
                rd = d.resolve()
                if _is_forbidden(rd):
                    continue
                if rd not in dirs:
                    dirs.append(rd)
            # Restrict skill dirs strictly to lane skills + defense critic's own skills/lenses.
            critic_skills: list[Path] = list(lane.skills)
            if active_cfg is not None:
                critic_skills.extend(active_cfg.skills)
                critic_skills.extend(active_cfg.lens_skills)
            for sp in critic_skills:
                parent = sp.parent.resolve()
                if _is_forbidden(parent):
                    continue
                if parent not in dirs:
                    dirs.append(parent)
            return tuple(dirs)
        dirs = [self.spec.run_dir / node.id] if role in {"review", "recheck", "confirm"} else [self.spec.run_dir]
        vault_root = self.spec.holdout_vault.vault_dir.resolve() if self.spec.holdout_vault is not None else None
        key_file_root = (
            self.spec.holdout_vault.key_file.resolve()
            if (self.spec.holdout_vault is not None and self.spec.holdout_vault.key_file is not None)
            else None
        )

        def _overlaps_holdout_secret(path: Path) -> bool:
            rp = path.resolve()
            if vault_root is not None and (rp.is_relative_to(vault_root) or vault_root.is_relative_to(rp)):
                return True
            if key_file_root is not None and (rp == key_file_root or key_file_root.is_relative_to(rp)):
                return True
            return False

        for d in self.spec.add_dirs:
            if _overlaps_holdout_secret(d):
                continue
            if d not in dirs:
                dirs.append(d)
        for sp in (*lane.skills, *self.spec.role_skill_paths(lane)):
            parent = sp.parent
            if _overlaps_holdout_secret(parent):
                continue
            if parent not in dirs:
                dirs.append(parent)
        return tuple(dirs)

    @contextlib.contextmanager
    def _git_baseline_write_guard(self, path: Path) -> Any:
        """Hold `_git_baseline_lock` across a host TicketSync write and refresh that path ONLY if untampered prior."""
        with self._git_baseline_lock:
            pre_clean = (
                self._git_baseline is not None
                and git_baseline_matches_path(self._git_baseline, path)
            )
            try:
                yield
            finally:
                if pre_clean and self._git_baseline is not None:
                    updated = update_git_baseline_paths(self._git_baseline, (path,))
                    self._git_baseline = updated
                    try:
                        save_git_baseline(self.spec.run_dir / "git_baseline.json", updated)
                    except OSError:
                        pass

    def _audit_policy(self) -> AuditPolicy:
        policy = self.spec.audit
        extra_globs: list[str] = []
        git_root = _git_root(self.spec.repo_dir) or self.spec.repo_dir
        if self.spec.steal.enabled and self.spec.steal.create_tickets:
            tdir = find_tickets_dir(self.spec.repo_dir, ".tickets")
            if tdir.is_relative_to(git_root):
                rel = tdir.relative_to(git_root).as_posix().rstrip("/")
                if rel and rel != ".":
                    extra_globs.append(f"{rel}/**")
        # Only whitelist `.tickets/**` for agent writes when allow_agent_edits=True; host-side
        # TicketSync updates refresh `_git_baseline` strictly per written file so unauthorized
        # agent edits to `.tickets/` still fail closed under forbid_repo_edits=True.
        if self.spec.tickets.enabled and self.spec.tickets.allow_agent_edits:
            tdir = find_tickets_dir(self.spec.repo_dir, self.spec.tickets.tickets_dir)
            if tdir.is_relative_to(git_root):
                rel = tdir.relative_to(git_root).as_posix().rstrip("/")
                if rel and rel != ".":
                    extra_globs.append(f"{rel}/**")
        if extra_globs:
            merged = list(policy.allow_git_paths)
            for g in extra_globs:
                if g not in merged:
                    merged.append(g)
            policy = replace(policy, allow_git_paths=tuple(merged))
        return policy

    def _check_checkout(self) -> None:
        """Reviews and advisory turns must respect the same Git rules as execution."""
        with self._git_baseline_lock:
            if self._git_baseline is None:
                return
            changes = _git_unexpected_changes(
                self.spec.repo_dir, self._audit_policy().allow_git_paths, self._git_baseline, (self.spec.run_dir,),
            )
        if changes:
            raise DagValidationError("Unexpected checkout changes: " + ", ".join(changes[:5]))

    def _holdout_scrub_env_keys(self) -> tuple[str, ...]:
        hv = self.spec.holdout_vault
        if hv is not None and hv.key_env:
            return (hv.key_env,)
        return ()

    def _pre_audit(self, node: NodeSpec) -> PreAuditResult:
        owner = worker_owner(self.store.run_id, node.id, "verify")
        audit = run_deterministic_pre_audit(
            repo_dir=self.spec.repo_dir,
            node_dir=self.spec.run_dir / node.id,
            node=node,
            policy=self._audit_policy(),
            git_baseline_getter=lambda: self._git_baseline,
            git_lock=self._git_baseline_lock,
            exclude_dirs=(self.spec.run_dir,),
            tracker=self.tracker,
            should_pause=lambda: self.store.is_immediate_pause(node.lane) or self.store.stop_requested(),
            worker_owner=owner,
            previous_verifier_outputs=self.store.read_json(node.id).get("audit", {}).get("verifier_outputs"),
            scrub_env_keys=self._holdout_scrub_env_keys(),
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
            self.store.read_fix_tag(d) in {FixTag.RUNNING, FixTag.PAUSED, FixTag.WAITING_HW} and not self.store.has_override(d)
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

    def _needs_fresh_confirm(self, node: NodeSpec) -> bool:
        if node.fresh_confirm:
            return True
        if self.spec.concurrency.fresh_confirm_gates:
            return any(node.id in other.wait_review_of for other in self.spec.nodes)
        return False

    def _review_unresolved(self, nid: str) -> bool:
        """The review failed (unreviewed), or NEEDS_FIX was never resolved, or fresh confirm rejected."""
        node = self._node_map.get(nid)
        return self.store.is_review_unresolved(
            nid,
            recheck_after_fix=self.spec.concurrency.recheck_after_fix,
            fresh_confirm=bool(node is not None and self._needs_fresh_confirm(node)),
        )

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
            fresh_confirm=self._needs_fresh_confirm(node),
            confirm_tag=self.store.read_confirm_tag(nid),
            review_short_circuited=self.store.is_review_short_circuited(nid),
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

    # ------------------------------------------------------------------ worktree serialization & timeout WIP

    def _resolve_node_worktree(self, node: NodeSpec) -> Path | None:
        """Resolve an explicit or prompt-declared git worktree directory for `node`, or None if implicit."""
        if node.worktree is not None:
            return node.worktree.expanduser().resolve()
        if isinstance(node.metadata, Mapping):
            for key in ("worktree", "worktree_dir"):
                raw = node.metadata.get(key)
                if isinstance(raw, str) and raw.strip() and "\x00" not in raw:
                    expanded = os.path.expandvars(raw.strip())
                    if expanded.startswith("~/"):
                        p = Path.home() / expanded[2:]
                    else:
                        p = Path(expanded).expanduser()
                    return (p if p.is_absolute() else (self.spec.repo_dir / p)).resolve()
        lane = self._lane_map.get(node.lane)
        if lane is not None and lane.worktree is not None:
            return lane.worktree.expanduser().resolve()
        # Zero-config fallback: detect explicit `WT_DIR=/abs/path` directives pointing to a real git checkout.
        text = ""
        if node.prompt_file is not None and node.prompt_file.is_file():
            try:
                text = node.prompt_file.read_text(encoding="utf-8", errors="replace")[:16384]
            except OSError:
                text = ""
        elif node.prompt_text:
            text = node.prompt_text[:16384]
        for match in _PROMPT_WT_DIR_RE.finditer(text):
            raw_cand = (match.group(1) or match.group(2) or match.group(3) or "").strip()
            if not raw_cand.startswith("/") or "\x00" in raw_cand:
                continue
            cand = Path(raw_cand)
            try:
                if cand.is_dir() and (cand / ".git").exists():
                    return cand.resolve()
            except OSError:
                continue
        return None

    def _resolve_all_node_worktrees(self) -> dict[str, Path | None]:
        return {node.id: self._resolve_node_worktree(node) for node in self.spec.nodes}

    def _node_worktree(self, node: NodeSpec) -> Path | None:
        return self._node_worktrees.get(node.id)

    def _effective_wip_worktree(self, node: NodeSpec) -> Path | None:
        """Worktree to inspect for git WIP status/diff on timeout or dirty handoff (None when edits are forbidden)."""
        wt = self._node_worktree(node)
        if wt is not None:
            return wt
        if not self.spec.audit.forbid_repo_edits:
            return self.spec.repo_dir.resolve()
        return None

    def _shares_worktree(self, a: NodeSpec, b: NodeSpec) -> bool:
        """True when two nodes operate on the same mutable worktree (explicit/WT_DIR match, or same coding lane)."""
        wt_a = self._node_worktree(a)
        wt_b = self._node_worktree(b)
        if wt_a is not None and wt_b is not None:
            return wt_a == wt_b
        if wt_a is not None or wt_b is not None:
            eff_a = self._effective_wip_worktree(a)
            eff_b = self._effective_wip_worktree(b)
            return eff_a is not None and eff_b is not None and eff_a == eff_b
        return (not self.spec.audit.forbid_repo_edits) and (a.lane == b.lane)

    def _enqueue_review(self, rev_q: queue.Queue[NodeSpec | None], node: NodeSpec) -> None:
        """Mark `node` as queued for review/defense BEFORE putting on `rev_q` (zero gap before releasing worktree)."""
        with self._worktree_lock:
            self._queued_or_active_reviews.add(node.id)
        rev_q.put(node)

    def _claim_worktree_exec(self, node: NodeSpec) -> None:
        wt = self._effective_wip_worktree(node)
        if wt is None:
            return
        with self._worktree_lock:
            self._active_worktree_execs.setdefault(wt, set()).add(node.id)

    def _release_worktree_exec(self, node: NodeSpec) -> None:
        wt = self._effective_wip_worktree(node)
        if wt is None:
            return
        released = False
        with self._worktree_lock:
            owners = self._active_worktree_execs.get(wt)
            if owners is not None and node.id in owners:
                owners.discard(node.id)
                if not owners:
                    self._active_worktree_execs.pop(wt, None)
                released = True
        if released:
            self.store.notify_all()

    def _has_inflight_worktree_wip(self, node: NodeSpec) -> bool:
        """True when an unsettled node has in-flight WIP on disk (retry cooldown, WAITING_HW, mid-turn PAUSED/RUNNING)."""
        nid = node.id
        raw_tag = self.store.read_exec_tag(nid, allow_override=False)
        if raw_tag in {ExecTag.RUNNING, ExecTag.WAITING_HW}:
            return True
        prev = self.store.read_json(nid)
        if raw_tag in {ExecTag.PAUSED, ExecTag.STOPPED} and bool(prev.get("paused_mid_turn")):
            return True
        if not self.store.is_settled(nid) and bool(prev.get("interrupted_wip")):
            return True
        if bool(prev.get("pending_audit")):
            return True
        if self._retry_file(node, "exec").is_file() or self._hw_wait_file(node, "exec").is_file():
            return True
        return False

    def _same_worktree_review_blockers(self, node: NodeSpec) -> list[str]:
        """Return upstream/peer node IDs that must finish EXEC/REVIEW/FIX/defense before `node` starts EXEC."""
        eff_wt = self._effective_wip_worktree(node)
        with self._worktree_lock:
            queued_or_active_reviews = set(self._queued_or_active_reviews)
            active_execs = set(self._active_worktree_execs.get(eff_wt, ())) if eff_wt is not None else set()
        blockers: set[str] = set()
        # 1. Any upstream dep (hard_deps OR soft_deps, even without wait_review_of) sharing a worktree must
        #    finish its REVIEW/FIX/RECHECK/CONFIRM/defense cycle before downstream EXEC touches the worktree.
        for dep_id in node.all_deps:
            dep_node = self._node_map.get(dep_id)
            if dep_node is None:
                continue
            if self._shares_worktree(dep_node, node):
                if dep_id in queued_or_active_reviews or not self._review_settled(dep_id):
                    blockers.add(dep_id)
        # 2. Any peer node sharing an explicit/mixed mutable worktree (explicit match, or mixed explicit/implicit
        #    repo_dir match) must not overlap active EXEC or queued/active REVIEW/FIX/defense. Gating strictly on
        #    live/queued work prevents wait-for cycles with unqueued nodes on `--resume` while preserving zero gap
        #    on handoff. Implicit same-lane peers without explicit worktrees stay dep-serialized via step 1 so
        #    independent nodes in a lane preserve async review pipelining.
        if eff_wt is not None:
            node_wt = self._node_worktree(node)
            for other in self.spec.nodes:
                if other.id == node.id:
                    continue
                if node_wt is None and self._node_worktree(other) is None:
                    continue
                if not self._shares_worktree(other, node):
                    continue
                if other.id in active_execs or other.id in queued_or_active_reviews:
                    blockers.add(other.id)
        return sorted(blockers)

    def _write_timeout_wip_handoff(
        self,
        *,
        node: NodeSpec,
        lane: LaneSpec,
        role: str,
        attempt: int,
        timeout_s: int,
        res: ProviderResult,
        log_file: Path,
        session_mode: str,
    ) -> tuple[Path, Path, str, dict[str, Any]]:
        """Persist a leak-redacted timeout WIP snapshot under `run_dir/handoffs/` and return the prompt block."""
        handoffs_dir = self.spec.run_dir / "handoffs"
        if handoffs_dir.is_symlink():
            raise ValueError(f"Handoffs directory must not be a symlink: {handoffs_dir}")
        handoffs_dir.mkdir(parents=True, exist_ok=True)
        safe_nid = node.id.lstrip(".") or "node"
        stem = f"{safe_nid}_{role}_timeout_wip_{attempt:02d}"
        md_path = handoffs_dir / f"{stem}.md"
        json_path = handoffs_dir / f"{stem}.json"

        node_dir = self.spec.run_dir / node.id
        wt_dir = self._effective_wip_worktree(node)
        git_wip = _capture_git_worktree_wip(wt_dir) if wt_dir is not None else {}
        node_files = _list_wip_inventory(node_dir, max_files=40, exclude_host_outputs=True)
        lane_files = _list_wip_inventory(self.spec.run_dir / "lanes" / lane.id, max_files=20)

        actual_log = self.spec.run_dir / "transcripts" / self.store.run_id / node.id / log_file.name
        disk_tail = _read_bounded_log_tail(actual_log if actual_log.is_file() else log_file)
        tail_parts = [
            part.strip()
            for part in (res.stderr_tail, res.final_text or res.stdout_tail, disk_tail)
            if isinstance(part, str) and part.strip()
        ]
        # Deduplicate when stdout_tail is already inside exec.log tail.
        combined_tail = ""
        for part in tail_parts:
            if part not in combined_tail:
                combined_tail = f"{combined_tail}\n{part}" if combined_tail else part
        if len(combined_tail) > 2500:
            combined_tail = combined_tail[-2500:]

        prompt_block = build_timeout_wip_block(
            node=node,
            lane=lane,
            role=role,
            attempt=attempt,
            elapsed_s=res.elapsed_s,
            timeout_s=timeout_s,
            session_mode=session_mode,
            worktree_dir=wt_dir,
            git_wip=git_wip,
            node_dir=node_dir,
            node_files=node_files,
            lane_files=lane_files,
            log_tail=combined_tail,
            handoff_path=md_path,
        )
        redacted_md = redact_home_paths(prompt_block)
        status_lines = list(git_wip.get("status_short") or ())
        record = {
            "schema_version": 1,
            "created_at": utc_now_iso(),
            "node_id": node.id,
            "lane_id": lane.id,
            "role": role,
            "attempt": attempt,
            "elapsed_s": res.elapsed_s,
            "timeout_s": timeout_s,
            "session_mode": session_mode,
            "worktree_dir": redact_home_paths(str(wt_dir)) if wt_dir is not None else None,
            "git_branch": git_wip.get("branch") or "",
            "git_head": git_wip.get("head") or "",
            "git_status_short": status_lines,
            "node_files": node_files,
            "lane_files": lane_files,
            "log_tail": redact_home_paths(combined_tail),
        }
        atomic_write_text(json_path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        atomic_write_text(md_path, redacted_md)
        meta = {
            "worktree": redact_home_paths(str(wt_dir)) if wt_dir is not None else None,
            "dirty_files": len(status_lines),
            "node_files": len(node_files),
            "handoff_file": str(md_path.relative_to(self.spec.run_dir)),
        }
        return md_path, json_path, prompt_block, meta

    def _load_persisted_timeout_wip_prompt(self, raw_path: Any) -> str | None:
        """Safely reload a bounded (`<= 64 KiB`) persisted timeout WIP packet after detach + `--resume`."""
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            return None
        try:
            handoffs_dir = self.spec.run_dir / "handoffs"
            st_h = os.lstat(handoffs_dir)
            if stat.S_ISLNK(st_h.st_mode) or not stat.S_ISDIR(st_h.st_mode):
                return None
            handoffs_root = handoffs_dir.resolve()
            p = Path(raw_path.strip())
            if not p.is_absolute():
                p = self.spec.run_dir / p
            p_resolved = p.resolve()
            if not p_resolved.is_relative_to(handoffs_root):
                return None
            rel_parts = p_resolved.relative_to(handoffs_root).parts
            if not rel_parts:
                return None
            cur = handoffs_dir
            for part in rel_parts[:-1]:
                cur = cur / part
                st_cur = os.lstat(cur)
                if stat.S_ISLNK(st_cur.st_mode) or not stat.S_ISDIR(st_cur.st_mode):
                    return None
            target = cur / rel_parts[-1]
            st = os.lstat(target)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                return None
            max_bytes = 65536
            with target.open("rb") as fh:
                raw_bytes = fh.read(max_bytes + 1)
            truncated = len(raw_bytes) > max_bytes
            text = raw_bytes[:max_bytes].decode("utf-8", errors="replace").strip()
            if not text:
                return None
            if truncated:
                text += "\n... (timeout WIP packet truncated at 64 KiB)"
            return text + "\n"
        except (OSError, ValueError):
            return None

    def _find_latest_timeout_wip_packet(self, dep_id: str) -> str | None:
        """Return the latest timeout WIP packet path for `dep_id` (in-memory or disk fallback across `--resume`)."""
        with self._worktree_lock:
            pkt = self._last_timeout_wip_packet.get(dep_id)
        if pkt:
            return pkt
        handoffs_dir = self.spec.run_dir / "handoffs"
        try:
            st_h = os.lstat(handoffs_dir)
            if stat.S_ISLNK(st_h.st_mode) or not stat.S_ISDIR(st_h.st_mode):
                return None
            handoffs_root = handoffs_dir.resolve()
        except OSError:
            return None
        safe_dep = dep_id.lstrip(".") or "node"
        matches: list[tuple[float, str, Path]] = []
        for cand in handoffs_dir.glob(f"{safe_dep}_exec_timeout_wip_*.md"):
            try:
                st = os.lstat(cand)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                if not cand.resolve().is_relative_to(handoffs_root):
                    continue
                matches.append((st.st_mtime, cand.name, cand))
            except OSError:
                continue
        if not matches:
            return None
        matches.sort(key=lambda row: (row[0], row[1]))
        return str(matches[-1][2].relative_to(self.spec.run_dir))

    def _build_dirty_worktree_notice_for_node(self, node: NodeSpec) -> str:
        """If an upstream same-worktree dep failed/killed and left dirty git WIP, build a quarantine notice."""
        wt_dir = self._effective_wip_worktree(node)
        if wt_dir is None:
            return ""
        if self.spec.audit.forbid_repo_edits and wt_dir == self.spec.repo_dir.resolve():
            return ""
        failed_same_wt: list[tuple[str, str, str | None]] = []
        for dep_id in node.all_deps:
            dep_node = self._node_map.get(dep_id)
            if dep_node is None or not self._shares_worktree(dep_node, node):
                continue
            dep_tag = self.store.read_exec_tag(dep_id, allow_override=True)
            if dep_tag in {ExecTag.ERROR, ExecTag.KILL}:
                pkt = self._find_latest_timeout_wip_packet(dep_id)
                failed_same_wt.append((dep_id, dep_tag.value, pkt))
        if not failed_same_wt:
            return ""
        git_wip = _capture_git_worktree_wip(wt_dir, max_diff_chars=0)
        status_lines = list(git_wip.get("status_short") or ())
        if not status_lines:
            return ""
        self._emit(
            "WORKTREE_DIRTY_HANDOFF_NOTICE",
            node.id,
            lane=node.lane,
            worktree=redact_home_paths(str(wt_dir)),
            upstream=[nid for nid, _, _ in failed_same_wt],
            dirty_files=len(status_lines),
        )
        return build_dirty_worktree_handoff_block(
            node=node,
            worktree_dir=wt_dir,
            upstream_failures=failed_same_wt,
            status_lines=status_lines,
        )

    def _detaching(self) -> bool:
        """Latched: once any worker sees a detach request, the whole run winds down even if the flag is cleared."""
        if not self._detach_latched and self.store.is_detach_pause():
            self._detach_latched = True
        return self._detach_latched

    def _retry_file(self, node: NodeSpec, role: str) -> Path:
        return self.store.beacons_dir / ".retries" / self.store.run_id / node.id / f"{role}.json"

    def _schedule_retry(
        self,
        node: NodeSpec,
        role: str,
        attempt: int,
        reason: str,
        *,
        cold_fallback_used: bool = False,
        timeout_wip_handoff: str | None = None,
    ) -> None:
        """Persist the retry budget and wall-clock deadline before allowing a detach."""
        delay = min(120.0, self.retry_backoff_base_s * (2 ** max(0, min(attempt - 1, 12))))
        state: dict[str, Any] = {"attempt": attempt, "fallback_used": cold_fallback_used, "retry_at": time.time() + delay}
        if timeout_wip_handoff:
            state["timeout_wip_handoff"] = timeout_wip_handoff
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
        allow_hw_park: bool = True,
        allow_fork: bool = True,
        on_backend_invoke: Callable[[], None] | None = None,
    ) -> ProviderResult:
        resume_sid = (
            self.store.get_lane_session(lane.id, skey)
            if (role_config.warm_resume and role_config.provider in {ProviderKind.CODEX, ProviderKind.CLAUDE, ProviderKind.AGY, ProviderKind.MOCK})
            else None
        )
        saved_prov = self.failover.get_session_provider(lane.id, skey)
        if resume_sid and saved_prov and saved_prov != role_config.provider.value:
            # Never pass a saved session ID belonging to a different provider (e.g. after quota failover).
            resume_sid = None
        live_fn = getattr(self.backend, "has_live_session", None)
        has_live = bool(live_fn(role_config.provider, lane.id, skey)) if callable(live_fn) else True
        use_resume = bool(resume_sid) and has_live
        parent = (
            lane.fork_from
            if (allow_fork and not command and skey == lane.exec_session_key(node.id))
            else None
        )
        fork_sid = parent if role == "exec" and not use_resume else None
        add_dirs = self._add_dirs_for_lane(lane, node, role)
        if role == DEFENSE_AUDIT_ROLE:
            with self._defense_dir_lock:
                node_dir = self._active_defense_dirs.get(node.id, self.spec.run_dir / node.id)
        else:
            node_dir = self.spec.run_dir / node.id
        owner = worker_owner(self.store.run_id, node.id, role)
        logs = self.spec.run_dir / "transcripts" / self.store.run_id / node.id
        log_file = logs / log_file.name
        atomic_write_text(logs / f"{role}_prompt_cold.md", cold_prompt)
        if use_resume:
            atomic_write_text(logs / f"{role}_prompt_warm.md", warm_prompt)

        wkey = f"{node.id}:{role}"
        variant_id = node.id.split("__", 1)[1] if "__" in node.id else None
        is_cmd = role_config.provider == ProviderKind.COMMAND
        nudge_fn = getattr(self.backend, "supports_mid_turn_nudge", None)
        can_nudge = bool(nudge_fn(role_config.provider)) if callable(nudge_fn) else True
        hw_park_role = (
            allow_hw_park
            and self.spec.hw_park.enabled
            and role in {"exec", "fix", "steal"}
            and role_config.warm_resume
            and not is_cmd
        )
        hw_wait_file = self._hw_wait_file(node, role) if hw_park_role else None
        hw_prio_role = role in {"exec", "fix", "steal"}

        scrub_env_keys = self._holdout_scrub_env_keys()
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
            resume_session=resume_sid if use_resume else None,
            fork_session=fork_sid,
            add_dirs=add_dirs,
            command=command,
            worker_owner=owner,
            run_name=f"fa-{lane.id.lower()}-{node.id.lower()}-{role}",
            session_role_key=skey,
            hw_wait_file=hw_wait_file,
            hw_park_profiles=self.spec.hw_park.park_profiles if hw_park_role else None,
            hw_sync_threshold_s=self.spec.hw_park.sync_threshold_s,
            hw_detach_on_interrupt=bool(hw_park_role and can_nudge),
            hw_max_dag_priority=self.spec.max_node_priority if hw_prio_role else None,
            hw_base_fw_priority=self.spec.hw_park.base_fw_priority if hw_prio_role else 0,
            hw_allow_negative_fw_priority=self.spec.hw_park.allow_negative_fw_priority if hw_prio_role else False,
            hw_fw_priority=self.spec.fast_worker_priority_for(node) if hw_prio_role else None,
            scrub_env_keys=scrub_env_keys,
        )
        use_wd = self.spec.watchdog.enabled and can_nudge
        with self._wd_lock:
            prev_nudges = self._turn_nudges.get(wkey, 0)
            self._hw_auto_parked.pop(wkey, None)
        if role == "exec" and node.tickets and self.spec.tickets.enabled:
            try:
                self.ticket_sync.on_node_start(
                    run_id=self.store.run_id,
                    node_id=node.id,
                    ticket_ids=node.tickets,
                )
            except Exception as exc:
                self._emit("TK_ERROR", node.id, op="start", error=repr(exc)[:180])
        if use_wd:
            self.watchdog.register(
                wkey,
                log_file=log_file,
                owner=owner,
                nudges=prev_nudges,
                activity_dir=node_dir,
                node_id=node.id,
            )
        wd_action, wd_reason = StallAction.NONE, ""
        log_start = log_file.stat().st_size if log_file.is_file() else 0
        auto_park_state: dict[str, Any] = {
            "triggered": False,
            "last_size": log_start,
            "last_dir_fp": _dir_activity_fingerprint(node_dir),
            "last_dir_check": time.monotonic(),
            "last_progress": time.monotonic(),
            "last_hw_check": 0.0,
        }
        auto_park_cli = bool(
            hw_park_role
            and hw_wait_file is not None
            and can_nudge
            and (self._backend_mode != "mock" or self._hw_active_probe is not None)
        )

        def _should_pause() -> bool:
            if self.store.is_immediate_pause(lane.id) or self.store.stop_requested():
                return True
            if (
                not is_cmd
                and can_nudge
                and role not in {"confirm", DEFENSE_AUDIT_ROLE}
                and self.board.has_interrupt(lane.id, role, variant_id=variant_id, ignore_self_node=node.id) is not None
            ):
                return True
            if use_wd and self.watchdog.action_for(wkey)[0] != StallAction.NONE:
                return True
            if auto_park_cli and not auto_park_state["triggered"]:
                now = time.monotonic()
                try:
                    cur_size = log_file.stat().st_size if log_file.is_file() else 0
                except OSError:
                    cur_size = auto_park_state["last_size"]
                if cur_size > auto_park_state["last_size"]:
                    auto_park_state["last_size"] = cur_size
                    auto_park_state["last_progress"] = now
                    return False
                if now - auto_park_state["last_dir_check"] >= min(2.0, max(0.05, self.spec.hw_park.auto_park_after_s / 2.0)):
                    auto_park_state["last_dir_check"] = now
                    cur_fp = _dir_activity_fingerprint(node_dir)
                    if cur_fp != auto_park_state["last_dir_fp"]:
                        auto_park_state["last_dir_fp"] = cur_fp
                        auto_park_state["last_progress"] = now
                        return False
                if (
                    now - auto_park_state["last_progress"] >= self.spec.hw_park.auto_park_after_s
                    and now - auto_park_state["last_hw_check"] >= max(0.05, self.spec.hw_park.poll_s)
                ):
                    auto_park_state["last_hw_check"] = now
                    live_sid = resume_sid or self._extract_live_session_id(role_config.provider, log_file, log_start)
                    if live_sid:
                        active = self._list_active_hw_jobs(owner)
                        if active:
                            assert hw_wait_file is not None
                            record_hw_wait_jobs(hw_wait_file, active, owner=owner, interrupted_blocking=True)
                            auto_park_state["triggered"] = True
                            return True
            return False

        try:
            if on_backend_invoke is not None:
                on_backend_invoke()
            res = self.backend.invoke(
                req,
                self.tracker,
                should_pause=_should_pause,
            )
        finally:
            if use_wd:
                wd_action, wd_reason = self.watchdog.action_for(wkey)
                with self._wd_lock:
                    self._turn_nudges[wkey] = self.watchdog.nudge_count(wkey)
                self.watchdog.unregister(wkey)
        hw_auto = bool(auto_park_state["triggered"] and not self.store.stop_requested() and not self.store.is_immediate_pause(lane.id))
        with self._wd_lock:
            self._last_wd_action[wkey] = (wd_action, wd_reason)
            self._hw_auto_parked[wkey] = hw_auto
        if res.timed_out and res.rc == 0:
            res = replace(res, rc=-1)
        if hw_auto and not res.session_id and use_resume and resume_sid:
            res = replace(res, session_id=resume_sid)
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
                    hw_auto = False
            if not can_nudge and (res.paused or res.timed_out) and role_config.warm_resume:
                self.store.forget_lane_session(lane.id, skey)
                self.failover.clear_session_provider(lane.id, skey)
            elif res.session_id and role_config.warm_resume:
                self.store.set_lane_session(lane.id, skey, res.session_id)
                self.failover.set_session_provider(lane.id, skey, role_config.provider)
        with self._wd_lock:
            self._hw_auto_parked[wkey] = hw_auto
        preserve_hw_for_failover = bool(
            res.rc
            and not res.paused
            and self.spec.failover.enabled
            and role_config.provider != ProviderKind.COMMAND
            and is_quota_or_limit_error(res, self.spec.failover)
        )
        if (res.paused or res.rc) and not hw_auto and not preserve_hw_for_failover:
            # Never leave a stale wait_file behind after an interrupted/failed turn's jobs are cancelled.
            if hw_wait_file is not None:
                hw_wait_file.unlink(missing_ok=True)
            self._reconcile(f"{node.id} {role} interrupted or failed", owner)
        _non_concrete_tiers = {"", "(default)", "default", "inherit", "pro", "flash", "flash_lite"}
        eff_model = (
            res.effective_model
            if (res.effective_model and role_config.model.strip().lower() in _non_concrete_tiers)
            else (role_config.model or res.effective_model)
        )
        return replace(
            res,
            resumed=use_resume,
            effective_provider=role_config.provider.value,
            effective_model=eff_model,
            effective_effort=role_config.effort.value,
        )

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
        on_waiting_hw: Callable[[list[dict[str, Any]], str | None, int], None] | None = None,
        has_terminal_output: Callable[[], bool] | None = None,
        allow_transient_failover: bool = True,
        round_num: int = 0,
        retry_attempt_base: int = 0,
        on_backend_invoke: Callable[[], None] | None = None,
    ) -> ProviderResult | str:
        """The one pause-aware way to run any role turn (including default-on WAITING_HW submit-and-park).

        Holds before starting while a graceful pause is active (`on_hold` writes the PAUSED-before beacon). On an
        immediate pause, `on_paused` checkpoints the session and the same session continues after resume with the
        continuation prompt (`prompts(True)`). When a hardware turn submits `fast-worker` job(s) and yields (or
        auto-parks a blocking CLI job), this loop releases the semaphore and session lock, waits in `WAITING_HW`,
        and automatically resumes the exact same warm session with job receipts and log tails.
        """
        skey = session_role_key or role
        with self._telemetry_turn_lock:
            self._last_turn_ids.pop((node.id, role, round_num), None)
        if continued:
            suffix = "" if role == "exec" else f".{role}"
            checkpoint = self.store.read_json(node.id + suffix)
            saved_id = self.store.get_lane_session(lane.id, skey)
            continued = bool(role_config.warm_resume and saved_id and saved_id == checkpoint.get("session_id"))
        if role in {"exec", "fix"}:
            state = self.store.read_json(node.id if role == "exec" else f"{node.id}.fix")
            if state.get("pending_audit"):
                if role == "exec":
                    with self.store.transaction():
                        if precheck is not None and not precheck():
                            return REEVALUATE
                        self._claim_worktree_exec(node)
                return ProviderResult(**state["pending_audit"])
        noop: Callable[[], None] = lambda: None  # noqa: E731
        hold = noop if continued else on_hold  # a mid-turn checkpoint must survive any later hold
        retry_file = self._retry_file(node, role)
        node_dir = self.spec.run_dir / node.id
        owner = worker_owner(self.store.run_id, node.id, role)
        hw_park_role = (
            self.spec.hw_park.enabled
            and role in {"exec", "fix", "steal"}
            and role_config.warm_resume
            and role_config.provider != ProviderKind.COMMAND
        )
        hw_wait_file = self._hw_wait_file(node, role) if hw_park_role else None
        hw_resume_prompt: str | None = None
        hw_wait_pending_consume = False
        hw_resumed_turn = False
        park_cycles = 0
        total_agent_elapsed_s = 0.0
        base_role_config = role_config
        active_cfg = role_config
        tried_targets: set[tuple[str, str]] = set()
        failover_count = 0
        failover_active = False
        preserve_artifacts_after_attempt = False
        active_handoff_prompt: str | None = None
        active_handoff_path: str | None = None
        active_timeout_wip_prompt: str | None = None
        active_timeout_wip_path: str | None = None

        def _is_provider_available(prov: ProviderKind, *, binary: str | None = None) -> bool:
            fn = getattr(self.backend, "is_provider_available", None)
            if not callable(fn):
                return True
            try:
                return bool(fn(prov, binary=binary))
            except TypeError:
                return bool(fn(prov))

        def _forget_backend_session(prov: ProviderKind, lid: str, sk: str) -> None:
            fn = getattr(self.backend, "forget_session", None)
            if callable(fn):
                fn(prov, lid, sk)

        def _active_node_dir() -> Path:
            if role == DEFENSE_AUDIT_ROLE:
                with self._defense_dir_lock:
                    return self._active_defense_dirs.get(node.id, node_dir)
            return node_dir

        def _transition_to_peer(
            *,
            cls: FailoverClassification,
            prior_res: ProviderResult | None,
            is_pre_route: bool = False,
            allow_same_family_fallback: bool = True,
            already_locked: bool = False,
        ) -> bool:
            nonlocal active_cfg, failover_count, failover_active, preserve_artifacts_after_attempt
            nonlocal active_handoff_prompt, active_handoff_path, active_timeout_wip_prompt, active_timeout_wip_path, continued, hold
            if not self.spec.failover.enabled or base_role_config.provider == ProviderKind.COMMAND:
                return False
            if failover_count >= self.spec.failover.max_failovers_per_turn:
                self._emit(
                    "MODEL_FAILOVER_EXHAUSTED",
                    node.id,
                    lane=lane.id,
                    role=role,
                    from_provider=active_cfg.provider.value,
                    from_model=active_cfg.model or "(default)",
                    trigger=cls.trigger.value,
                    reason=f"max_failovers_per_turn ({self.spec.failover.max_failovers_per_turn}) reached: {cls.reason}",
                    tried=[f"{p}/{m}" for p, m in sorted(tried_targets)],
                )
                return False
            # Survey exists strictly to produce a forkable parent session for `spec.executor`'s provider;
            # never cross to a foreign provider whose session ID cannot be forked by downstream lanes.
            allowed_provs = frozenset({base_role_config.provider}) if role == "survey" else None
            sel = self.failover.select_candidate(
                spec=self.spec,
                base_config=base_role_config,
                current_config=active_cfg,
                role=role,
                lane=lane,
                node=node,
                tried=tried_targets,
                is_available=_is_provider_available,
                prefer_cross_provider=(cls.trigger == FailoverTrigger.TRANSIENT_EXHAUSTED),
                allowed_providers=allowed_provs,
                allow_same_family_fallback=allow_same_family_fallback,
            )
            if sel is None:
                self._emit(
                    "MODEL_FAILOVER_EXHAUSTED",
                    node.id,
                    lane=lane.id,
                    role=role,
                    from_provider=active_cfg.provider.value,
                    from_model=active_cfg.model or "(default)",
                    trigger=cls.trigger.value,
                    reason=cls.reason,
                    tried=[f"{p}/{m}" for p, m in sorted(tried_targets)],
                )
                return False
            next_cfg, next_target, meta = sel
            cur_dir = _active_node_dir()
            active_hw_jobs: list[dict[str, Any]] = []
            if role not in BLIND_CRITIC_ROLES and hw_wait_file is not None:
                prior_w = read_hw_wait_file(hw_wait_file)
                if prior_w and isinstance(prior_w.get("jobs"), list):
                    active_hw_jobs = list(prior_w["jobs"])
                elif self._backend_mode != "mock" or self._hw_active_probe is not None:
                    active_hw_jobs = list(self._list_active_hw_jobs(owner) or ())
            # On fresh-attempt pre-routes (`on_start(False)` is about to archive stale fix.json / revived outputs),
            # omit pre-archive node_files for non-blind writers so the handoff never points at files about to move.
            include_files = (
                True
                if (role in BLIND_CRITIC_ROLES or not is_pre_route or continued or hw_resumed_turn or preserve_artifacts_after_attempt)
                else False
            )
            md_path, json_path, handoff_block = write_failover_handoff(
                registry=self.failover,
                spec=self.spec,
                lane=lane,
                node=node,
                role=role,
                from_cfg=active_cfg,
                to_cfg=next_cfg,
                classification=cls,
                prior_result=prior_res,
                active_node_dir=cur_dir,
                active_hw_jobs=active_hw_jobs,
                hw_resume_prompt=hw_resume_prompt,
                meta=meta,
                include_node_files=include_files,
            )
            # Mutate shared `(lane.id, skey)` session/handle/sticky state strictly under `_session_lock`
            # (never clobbering a sibling exec/fix thread that already established a healthy session on another peer).
            from_prov, from_model = active_cfg.provider, active_cfg.model
            lock_ctx = contextlib.nullcontext() if already_locked else self._session_lock(lane.id, skey)
            with lock_ctx:
                cur_saved_prov = self.failover.get_session_provider(lane.id, skey)
                if cur_saved_prov is None or cur_saved_prov == from_prov.value:
                    self.store.forget_lane_session(lane.id, skey)
                    _forget_backend_session(from_prov, lane.id, skey)
                    self.failover.clear_session_provider(lane.id, skey)
                self.failover.reset_session_age(lane.id, skey, from_prov, from_model)
                if self.spec.failover.sticky_lane_switch and role not in {"confirm", DEFENSE_AUDIT_ROLE, "survey"}:
                    cur_sticky = self.failover.get_sticky_target(lane.id, skey)
                    can_update_sticky = (
                        cur_sticky is None
                        or target_key(cur_sticky.provider, cur_sticky.model) == target_key(from_prov, from_model)
                        or self.failover.is_cooled_down(cur_sticky.provider, cur_sticky.model) is not None
                    )
                    if can_update_sticky:
                        if target_key(next_cfg.provider, next_cfg.model) == target_key(base_role_config.provider, base_role_config.model):
                            self.failover.clear_sticky_target(lane.id, skey)
                        else:
                            self.failover.set_sticky_target(lane.id, skey, next_target, reason=cls.reason)
                if role == DEFENSE_AUDIT_ROLE:
                    with self._defense_dir_lock:
                        self._active_defense_cfgs[node.id] = next_cfg
            ev_payload = {
                "ts": utc_now_iso(),
                "node": node.id,
                "lane": lane.id,
                "role": role,
                "from_provider": active_cfg.provider.value,
                "from_model": active_cfg.model or "(default)",
                "from_effort": active_cfg.effort.value,
                "to_provider": next_cfg.provider.value,
                "to_model": next_cfg.model or "(default)",
                "to_effort": next_cfg.effort.value,
                "trigger": cls.trigger.value,
                "reason": cls.reason,
                "cooldown_s": round(float(cls.cooldown_s), 2),
                "handoff_file": str(md_path.relative_to(self.spec.run_dir)),
                "handoff_json": str(json_path.relative_to(self.spec.run_dir)),
                "pre_route": bool(is_pre_route),
                "failover_num": failover_count + 1,
                "family_disjoint_degraded": bool(meta.get("family_disjoint_degraded", False)),
            }
            self.failover.record_event(ev_payload)
            self._emit("MODEL_FAILOVER", node.id, **{k: v for k, v in ev_payload.items() if k not in {"ts", "node"}})
            active_cfg = next_cfg
            active_handoff_prompt = handoff_block
            active_handoff_path = str(md_path)
            active_timeout_wip_prompt = None
            active_timeout_wip_path = None
            failover_count += 1
            failover_active = True
            # Only suppress fresh-attempt archival / hold on post-failure failover (after a turn actually ran),
            # never on a pre-route before the first attempt (so stale fix.json / revived-node files still archive).
            if not is_pre_route:
                preserve_artifacts_after_attempt = True
                continued = True
                hold = noop
            return True

        # Pre-route before starting turn (under _session_lock to prevent concurrent session/sticky mutation
        # between exec and fix threads sharing `(lane.id, skey)`): honor sticky lane switch, active cooldowns,
        # dynamic post-failover critic family disjointness, and proactive 5-hour-wall rotation with zero service pause.
        if self.spec.failover.enabled and base_role_config.provider != ProviderKind.COMMAND:
            with self._session_lock(lane.id, skey):
                static_exec_cfg = self.spec.effective_executor(lane)
                static_exec_fam = _model_family(static_exec_cfg)
                exec_fam = self.failover.get_node_executor_family(node.id, static_exec_cfg)
                author_fams = self.failover.get_node_author_families(node.id, static_exec_cfg)
                exec_fam_shifted = any(f != static_exec_fam for f in author_fams)
                strict_critic_disjoint = (
                    (role == DEFENSE_AUDIT_ROLE and self.spec.audit.defense_audit_enforce_family_disjoint)
                    or (role in BLIND_CRITIC_ROLES and self.spec.failover.preserve_critic_family_disjoint == "strict")
                )
                need_critic_disjoint = (
                    strict_critic_disjoint
                    or (role in BLIND_CRITIC_ROLES and self.spec.failover.preserve_critic_family_disjoint == "prefer")
                )
                should_pre_route_disjoint = strict_critic_disjoint or (need_critic_disjoint and exec_fam_shifted)
                sticky = (
                    self.failover.get_sticky_target(lane.id, skey)
                    if role not in {"confirm", DEFENSE_AUDIT_ROLE, "survey"}
                    else None
                )
                if sticky is not None:
                    sticky_cfg = build_candidate_role_config(base_role_config, sticky)
                    sticky_fam = _model_family(sticky_cfg)
                    sticky_collides = (
                        need_critic_disjoint
                        and sticky_fam != "unknown"
                        and sticky_fam in author_fams
                    )
                    if (
                        not sticky_collides
                        and _is_provider_available(sticky.provider, binary=sticky.binary)
                        and self.failover.is_cooled_down(sticky.provider, sticky.model) is None
                    ):
                        active_cfg = sticky_cfg
                    elif (
                        self.failover.is_cooled_down(sticky.provider, sticky.model) is not None
                        and self.failover.is_cooled_down(base_role_config.provider, base_role_config.model) is None
                        and _is_provider_available(base_role_config.provider, binary=base_role_config.binary)
                    ):
                        self.failover.clear_sticky_target(lane.id, skey)
                        # Clear the cooled-down sticky provider's warm session so returning to primary starts genuinely cold.
                        if self.failover.get_session_provider(lane.id, skey) in (None, sticky.provider.value):
                            self.store.forget_lane_session(lane.id, skey)
                            _forget_backend_session(sticky.provider, lane.id, skey)
                            self.failover.clear_session_provider(lane.id, skey)
                cd = self.failover.is_cooled_down(active_cfg.provider, active_cfg.model)
                if cd is not None:
                    tried_targets.add(target_key(active_cfg.provider, active_cfg.model))
                    rem = max(1.0, float(cd.get("until", 0.0)) - self.failover.now())
                    cls_cd = FailoverClassification(
                        trigger=FailoverTrigger(str(cd.get("trigger", FailoverTrigger.QUOTA_EXHAUSTED.value))),
                        provider_wide=bool(cd.get("provider_wide", True)),
                        cooldown_s=rem,
                        reason=f"pre-routed around active cooldown ({cd.get('reason', 'quota/limit')})",
                    )
                    _transition_to_peer(cls=cls_cd, prior_res=None, is_pre_route=True, already_locked=True)
                elif (
                    should_pre_route_disjoint
                    and _model_family(active_cfg) in author_fams
                ):
                    tried_targets.add(target_key(active_cfg.provider, active_cfg.model))
                    cls_fam = FailoverClassification(
                        trigger=FailoverTrigger.FAMILY_DISJOINT,
                        provider_wide=False,
                        cooldown_s=0.0,
                        reason=f"pre-routed {role} away from post-failover authoring family ({','.join(sorted(author_fams))})",
                    )
                    switched = _transition_to_peer(cls=cls_fam, prior_res=None, is_pre_route=True, already_locked=True)
                    if not switched and strict_critic_disjoint:
                        return ProviderResult(
                            rc=1,
                            elapsed_s=0.0,
                            stderr_tail=(
                                f"Family-disjoint {role} required (post-failover executor_family={exec_fam}) "
                                f"but no disjoint peer available"
                            ),
                            effective_provider=active_cfg.provider.value,
                            effective_model=active_cfg.model or "(default)",
                        )
                elif (
                    self.spec.failover.proactive_rotate_after_s > 0
                    and active_cfg.warm_resume
                    and self.failover.session_age_s(lane.id, skey, active_cfg.provider, active_cfg.model)
                    >= self.spec.failover.proactive_rotate_after_s
                ):
                    age_s = self.failover.session_age_s(lane.id, skey, active_cfg.provider, active_cfg.model)
                    aging_prov, aging_model = active_cfg.provider, active_cfg.model
                    tried_targets.add(target_key(aging_prov, aging_model))
                    cls_age = FailoverClassification(
                        trigger=FailoverTrigger.PROACTIVE_SESSION_AGE,
                        provider_wide=False,
                        cooldown_s=min(900.0, self.spec.failover.default_cooldown_s),
                        reason=f"proactive rotation at session age {int(age_s)}s before rolling-window limit",
                    )
                    # Never proactively degrade blind-critic family disjointness while the disjoint critic is still healthy.
                    if _transition_to_peer(
                        cls=cls_age,
                        prior_res=None,
                        is_pre_route=True,
                        allow_same_family_fallback=not (role in BLIND_CRITIC_ROLES and need_critic_disjoint),
                        already_locked=True,
                    ):
                        self.failover.record_cooldown(
                            aging_prov,
                            aging_model,
                            provider_wide=False,
                            cooldown_s=cls_age.cooldown_s,
                            reason=cls_age.reason,
                            trigger=FailoverTrigger.PROACTIVE_SESSION_AGE,
                        )
                # Final fail-closed guard when a cooled-down primary fell back without finding a disjoint peer.
                if (
                    strict_critic_disjoint
                    and _model_family(active_cfg) in author_fams
                ):
                    return ProviderResult(
                        rc=1,
                        elapsed_s=0.0,
                        stderr_tail=(
                            f"Family-disjoint {role} required (post-failover executor_family={exec_fam}) "
                            f"but active candidate remains same-family"
                        ),
                        effective_provider=active_cfg.provider.value,
                        effective_model=active_cfg.model or "(default)",
                    )

        # Crash/detach `--resume` recovery: if hardware jobs were already parked before detach,
        # finish waiting on them first without burning a fresh LLM turn!
        if hw_wait_file is not None:
            prior_wait = read_hw_wait_file(hw_wait_file)
            if prior_wait is not None:
                park_cycles = max(1, int(self.store.read_json(node.id if role == "exec" else f"{node.id}.{role}").get("park_cycle") or 1))
                if on_waiting_hw is not None:
                    on_waiting_hw(prior_wait["jobs"], self.store.get_lane_session(lane.id, skey), park_cycles)
                hw_out = self._await_hw_jobs(
                    node=node, lane=lane, role=role, owner=owner, wait_file=hw_wait_file, wait_state=prior_wait
                )
                if isinstance(hw_out, str):
                    return hw_out
                jobs_summary, wait_s, hw_timed_out = hw_out
                hw_wait_pending_consume = True
                hw_resumed_turn = True
                self._emit(
                    "HW_RESUMED",
                    node.id,
                    lane=lane.id,
                    role=role,
                    job_ids=[j["job_id"] for j in jobs_summary],
                    states={j["job_id"]: j["state"] for j in jobs_summary},
                    wait_s=wait_s,
                    park_cycle=park_cycles,
                    timed_out=hw_timed_out,
                    from_resume=True,
                )
                hw_resume_prompt = build_hw_resume_prompt(
                    self.spec,
                    lane,
                    node,
                    role=role,
                    jobs_summary=jobs_summary,
                    park_cycle=park_cycles,
                    interrupted_blocking=bool(prior_wait.get("interrupted_blocking", False)),
                    timed_out=hw_timed_out,
                )
                continued = True
                hold = noop

        while True:
            pending = json.loads(retry_file.read_text(encoding="utf-8")) if retry_file.is_file() else {}
            attempt = pending.get("attempt", 0)
            cold_fallback_used = pending.get("fallback_used", False)
            if active_timeout_wip_prompt is None and not continued and pending.get("timeout_wip_handoff"):
                reloaded_wip = self._load_persisted_timeout_wip_prompt(pending.get("timeout_wip_handoff"))
                if reloaded_wip is not None:
                    active_timeout_wip_prompt = reloaded_wip
                    active_timeout_wip_path = str(pending.get("timeout_wip_handoff"))
            if pending:
                wait = self._await_retry(node, role, pending["retry_at"])
                if wait != "CONTINUE":
                    return wait
            gate = self._wait_while_paused(lane.id, node.id, on_enter_pause=hold)
            if gate != "CONTINUE":
                return gate
            pending_hw_wait: dict[str, Any] | None = None
            hw_auto_triggered = False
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
                    # Consume wait_file ONLY once Turn 2 is committed to start (never before pause/REEVALUATE!).
                    if hw_wait_pending_consume and hw_wait_file is not None:
                        self._consume_hw_wait_file(hw_wait_file)
                        hw_wait_pending_consume = False
                    on_start(continued or hw_resumed_turn or preserve_artifacts_after_attempt)
                cold, warm = prompts(continued)
                active_hw_resume = hw_resume_prompt
                if active_hw_resume is not None:
                    warm = active_hw_resume
                    cold = f"{cold}\n\n{active_hw_resume}"
                if active_handoff_prompt is not None:
                    cold = f"{active_handoff_prompt}\n\n---\n\n{cold}"
                    warm = f"{active_handoff_prompt}\n\n---\n\n{warm}"
                if active_timeout_wip_prompt is not None and role not in BLIND_CRITIC_ROLES:
                    cold = f"{active_timeout_wip_prompt}\n\n---\n\n{cold}"
                    warm = f"{active_timeout_wip_prompt}\n\n---\n\n{warm}"
                if role == DEFENSE_AUDIT_ROLE:
                    post_leaks = find_control_label_leaks(
                        cold,
                        forbidden_tokens=self._effective_defense_forbidden_tokens(node),
                        blind_control_strict=self._is_blind_control_strict_node(node),
                    )
                    if post_leaks:
                        raise ControlLeakageError(
                            f"Control-label leakage detected in composed defense_audit prompt: {post_leaks}"
                        )
                variant_id = node.id.split("__", 1)[1] if "__" in node.id else None
                board_delta = (
                    ""
                    if role in {"confirm", DEFENSE_AUDIT_ROLE}
                    else format_board_delta(self.board.read_delta(lane.id, role, variant_id=variant_id))
                )
                if board_delta:
                    cold = f"{board_delta}\n{cold}"
                    warm = f"{board_delta}\n{warm}"
                wkey = f"{node.id}:{role}"
                with self._wd_lock:
                    prev_wd_action, prev_wd_reason = self._last_wd_action.get(wkey, (StallAction.NONE, ""))
                if prev_wd_action == StallAction.NUDGE:
                    nudge_note = (
                        f"## Stall Watchdog Nudge\n{prev_wd_reason}\n"
                        "Check `fast-worker status` or any blocked command, state your blocker concisely, or complete/emit ERROR.\n"
                    )
                    cold = f"{nudge_note}\n{cold}"
                    warm = f"{nudge_note}\n{warm}"
                if role == "fix":
                    before_fix = digest(evidence_files(node_dir))
                turn_started_at = self.failover.now()
                inv_attempt = max(attempt, retry_attempt_base) + 1
                inv_cfg = active_cfg
                inv_failover = failover_active
                inv_allow_fork = inv_cfg.provider == base_role_config.provider
                res = self._invoke_role_locked(
                    node=node,
                    lane=lane,
                    role=role,
                    role_config=inv_cfg,
                    cold_prompt=cold,
                    warm_prompt=warm,
                    log_file=log_file,
                    timeout_s=timeout_s,
                    command=command,
                    skey=skey,
                    allow_hw_park=park_cycles < self.spec.hw_park.max_park_cycles,
                    allow_fork=inv_allow_fork,
                    on_backend_invoke=on_backend_invoke,
                )
                total_agent_elapsed_s = round(total_agent_elapsed_s + res.elapsed_s, 2)
                inv_forked = bool(
                    inv_allow_fork
                    and not command
                    and skey == lane.exec_session_key(node.id)
                    and lane.fork_from
                    and role == "exec"
                    and not res.resumed
                )

                def _rec_turn(
                    verdict_lbl: str | None,
                    *,
                    timed_out_ov: bool | None = None,
                    paused_ov: bool | None = None,
                    rc_ov: int | None = None,
                ) -> None:
                    self._record_telemetry_turn(
                        node_id=node.id,
                        lane_id=lane.id,
                        role=role,
                        attempt=inv_attempt,
                        round_num=round_num,
                        warm_resumed=bool(res.resumed),
                        forked=inv_forked,
                        failover_used=bool(inv_failover),
                        provider=res.effective_provider or inv_cfg.provider.value,
                        model=res.effective_model or inv_cfg.model,
                        effort=res.effective_effort or inv_cfg.effort.value,
                        session_id=res.session_id,
                        rc=res.rc if rc_ov is None else rc_ov,
                        timed_out=res.timed_out if timed_out_ov is None else timed_out_ov,
                        paused=res.paused if paused_ov is None else paused_ov,
                        verdict=verdict_lbl,
                        elapsed_s=res.elapsed_s,
                        raw_usage=res.usage,
                    )

                with self._wd_lock:
                    wd_action, wd_reason = self._last_wd_action.get(wkey, (StallAction.NONE, ""))
                    hw_auto_triggered = bool(self._hw_auto_parked.pop(wkey, False))
                nudge_fn = getattr(self.backend, "supports_mid_turn_nudge", None)
                can_nudge = bool(nudge_fn(active_cfg.provider)) if callable(nudge_fn) else True
                board_int = (
                    None
                    if (active_cfg.provider == ProviderKind.COMMAND or not can_nudge or role in {"confirm", DEFENSE_AUDIT_ROLE})
                    else self.board.has_interrupt(lane.id, role, variant_id=variant_id, ignore_self_node=node.id)
                )
                if wd_action == StallAction.ABORT and (res.paused or res.rc != 0):
                    _rec_turn("TIMEOUT", timed_out_ov=True, paused_ov=False, rc_ov=-1)
                    if role == "exec":
                        self.failover.record_node_executor_family(node.id, active_cfg)
                    elif role == "fix":
                        self.failover.record_node_author_family(node.id, active_cfg)
                    with self._wd_lock:
                        self._turn_nudges.pop(wkey, None)
                        self._last_wd_action.pop(wkey, None)
                    if hw_wait_file is not None:
                        hw_wait_file.unlink(missing_ok=True)
                    retry_file.unlink(missing_ok=True)
                    return replace(
                        res,
                        rc=-1,
                        timed_out=True,
                        paused=False,
                        elapsed_s=total_agent_elapsed_s,
                        stderr_tail=wd_reason,
                        failover_handoff=active_handoff_path,
                    )
                if (
                    res.paused
                    and not hw_auto_triggered
                    and (wd_action == StallAction.NUDGE or board_int is not None)
                    and not self.store.is_paused(lane.id)
                    and not self.store.stop_requested()
                ):
                    _rec_turn("NUDGED", paused_ov=True)
                    continued = bool(active_cfg.warm_resume and res.session_id)
                    if continued:
                        active_handoff_prompt = None
                        active_timeout_wip_prompt = None
                        active_timeout_wip_path = None
                    continue
                if not res.paused:
                    with self._wd_lock:
                        self._turn_nudges.pop(wkey, None)
                        self._last_wd_action.pop(wkey, None)

                # Detect WAITING_HW handoff (Path 1 explicit/implicit submit-and-yield or Path 2 CLI auto-park).
                if hw_wait_file is not None and not self.store.stop_requested():
                    cand_wait: dict[str, Any] | None = None
                    if hw_auto_triggered and res.paused and res.session_id and res.rc != -1:
                        cand_wait = read_hw_wait_file(hw_wait_file)
                    elif not res.paused and res.rc == 0 and not res.timed_out:
                        terminal_done = bool(has_terminal_output is not None and has_terminal_output())
                        if terminal_done:
                            if hw_wait_file.is_file():
                                self._consume_hw_wait_file(hw_wait_file)
                        else:
                            cand_wait = read_hw_wait_file(hw_wait_file)
                            if cand_wait is None and (self._backend_mode != "mock" or self._hw_active_probe is not None):
                                active_jobs = self._list_active_hw_jobs(owner)
                                if active_jobs:
                                    cand_wait = record_hw_wait_jobs(hw_wait_file, active_jobs, owner=owner)
                    if cand_wait is not None:
                        if park_cycles < self.spec.hw_park.max_park_cycles:
                            pending_hw_wait = cand_wait
                        else:
                            self._emit(
                                "HW_PARK_LIMIT_REACHED",
                                node.id,
                                lane=lane.id,
                                role=role,
                                max_park_cycles=self.spec.hw_park.max_park_cycles,
                            )
                            hw_wait_file.unlink(missing_ok=True)
                            try:
                                self._reconcile(f"{node.id} {role} exceeded hw_park.max_park_cycles", owner, force=True)
                            except DagValidationError:
                                pass
                            res = replace(
                                res,
                                paused=False,
                                rc=-1,
                                timed_out=False,
                                stderr_tail=f"Exceeded hw_park.max_park_cycles ({self.spec.hw_park.max_park_cycles})",
                            )

                stale_resume = (
                    pending_hw_wait is None
                    and res.rc
                    and not res.paused
                    and res.resumed
                    and not cold_fallback_used
                    and not is_transient_error(res)
                    and not is_quota_or_limit_error(res, self.spec.failover)
                    and not res.timed_out
                    and not res.session_id
                    and res.elapsed_s < STALE_RESUME_MAX_S
                )
                if stale_resume:
                    self.store.forget_lane_session(lane.id, skey)
                    self.failover.clear_session_provider(lane.id, skey)
                # Pre-classify and record immediate quota/limit cooldowns BEFORE releasing `_session_lock`
                # so sibling exec/fix threads sharing `(lane.id, skey)` immediately pre-route around the wall.
                locked_fo_cls = (
                    classify_failover_error(res, self.spec.failover)
                    if (
                        pending_hw_wait is None
                        and res.rc
                        and not res.paused
                        and self.spec.failover.enabled
                        and active_cfg.provider != ProviderKind.COMMAND
                    )
                    else FailoverClassification(FailoverTrigger.NONE)
                )
                locked_cd_rec: dict[str, Any] | None = None
                if locked_fo_cls.is_immediate:
                    locked_cd_rec = self.failover.record_cooldown(
                        active_cfg.provider,
                        active_cfg.model,
                        provider_wide=locked_fo_cls.provider_wide,
                        cooldown_s=locked_fo_cls.cooldown_s,
                        reason=locked_fo_cls.reason,
                        trigger=locked_fo_cls.trigger,
                    )

            # Semaphore and session lock are now RELEASED — park cleanly in WAITING_HW if jobs were handed off!
            if pending_hw_wait is not None and hw_wait_file is not None:
                _rec_turn("PARKED_HW")
                park_cycles += 1
                hw_resume_prompt = None
                saved_sid = res.session_id or self.store.get_lane_session(lane.id, skey)
                if on_waiting_hw is not None:
                    on_waiting_hw(pending_hw_wait["jobs"], saved_sid, park_cycles)
                self._emit(
                    "HW_PARKED",
                    node.id,
                    lane=lane.id,
                    role=role,
                    job_ids=[j["job_id"] for j in pending_hw_wait["jobs"]],
                    wait_mode=pending_hw_wait.get("wait_mode", "all"),
                    park_cycle=park_cycles,
                    interrupted_blocking=bool(pending_hw_wait.get("interrupted_blocking", False)),
                )
                hw_out = self._await_hw_jobs(
                    node=node,
                    lane=lane,
                    role=role,
                    owner=owner,
                    wait_file=hw_wait_file,
                    wait_state=pending_hw_wait,
                )
                if isinstance(hw_out, str):
                    return hw_out
                jobs_summary, wait_s, hw_timed_out = hw_out
                hw_wait_pending_consume = True
                hw_resumed_turn = True
                self._emit(
                    "HW_RESUMED",
                    node.id,
                    lane=lane.id,
                    role=role,
                    job_ids=[j["job_id"] for j in jobs_summary],
                    states={j["job_id"]: j["state"] for j in jobs_summary},
                    wait_s=wait_s,
                    park_cycle=park_cycles,
                    timed_out=hw_timed_out,
                )
                hw_resume_prompt = build_hw_resume_prompt(
                    self.spec,
                    lane,
                    node,
                    role=role,
                    jobs_summary=jobs_summary,
                    park_cycle=park_cycles,
                    interrupted_blocking=bool(pending_hw_wait.get("interrupted_blocking", False)),
                    timed_out=hw_timed_out,
                )
                continued = True
                active_handoff_prompt = None
                active_timeout_wip_prompt = None
                active_timeout_wip_path = None
                hold = noop
                continue

            if not res.paused:
                if res.rc == 0:
                    _rec_turn(None)
                    self.failover.mark_session_used(
                        lane.id, skey, active_cfg.provider, active_cfg.model, started_at=turn_started_at
                    )
                    if role == "exec":
                        self.failover.record_node_executor_family(node.id, active_cfg)
                    elif role == "fix":
                        self.failover.record_node_author_family(node.id, active_cfg)
                    retry_file.unlink(missing_ok=True)
                    hw_resume_prompt = None
                    active_timeout_wip_prompt = None
                    active_timeout_wip_path = None
                    return replace(res, elapsed_s=total_agent_elapsed_s, failover_handoff=active_handoff_path)

                fo_cls = locked_fo_cls
                # Immediate zero-pause failover on hard quota exhaustion or 5-hour rolling-window wall.
                if fo_cls.is_immediate:
                    tried_targets.add(target_key(active_cfg.provider, active_cfg.model))
                    cd_rec = locked_cd_rec or self.failover.record_cooldown(
                        active_cfg.provider,
                        active_cfg.model,
                        provider_wide=fo_cls.provider_wide,
                        cooldown_s=fo_cls.cooldown_s,
                        reason=fo_cls.reason,
                        trigger=fo_cls.trigger,
                    )
                    self._emit(
                        "QUOTA_COOLDOWN_SET",
                        node.id,
                        lane=lane.id,
                        role=role,
                        provider=cd_rec["provider"],
                        model=cd_rec["model"],
                        provider_wide=cd_rec["provider_wide"],
                        trigger=cd_rec["trigger"],
                        cooldown_s=cd_rec["cooldown_s"],
                        until_iso=cd_rec["until_iso"],
                        reason=cd_rec["reason"],
                    )
                    if _transition_to_peer(cls=fo_cls, prior_res=res, is_pre_route=False):
                        _rec_turn("FAILOVER")
                        retry_file.unlink(missing_ok=True)
                        continue
                    _rec_turn("ERROR")
                    # All failover candidates exhausted: clean up any preserved hardware wait state before failing.
                    if hw_wait_file is not None:
                        hw_wait_file.unlink(missing_ok=True)
                    self._reconcile(f"{node.id} {role} quota failover exhausted", owner)
                    if role == "exec":
                        self.failover.record_node_executor_family(node.id, active_cfg)
                    elif role == "fix":
                        self.failover.record_node_author_family(node.id, active_cfg)
                    retry_file.unlink(missing_ok=True)
                    hw_resume_prompt = None
                    return replace(res, elapsed_s=total_agent_elapsed_s, failover_handoff=active_handoff_path)

                # Reviews own their single retry, including malformed output.
                retry = (attempt < active_cfg.max_retries and (is_transient_error(res) or res.timed_out)
                         and active_cfg.provider != ProviderKind.COMMAND
                         and role not in {"review", "recheck", "confirm", DEFENSE_AUDIT_ROLE})
                if (
                    not stale_resume
                    and not retry
                    and allow_transient_failover
                    and self.spec.failover.enabled
                    and self.spec.failover.failover_on_transient_exhausted
                    and fo_cls.trigger == FailoverTrigger.TRANSIENT_EXHAUSTED
                ):
                    tried_targets.add(target_key(active_cfg.provider, active_cfg.model))
                    with self._session_lock(lane.id, skey):
                        self.failover.record_cooldown(
                            active_cfg.provider,
                            active_cfg.model,
                            provider_wide=False,
                            cooldown_s=fo_cls.cooldown_s,
                            reason=fo_cls.reason,
                            trigger=fo_cls.trigger,
                        )
                    if _transition_to_peer(cls=fo_cls, prior_res=res, is_pre_route=False):
                        _rec_turn("FAILOVER")
                        retry_file.unlink(missing_ok=True)
                        continue
                if not stale_resume and not retry:
                    if res.timed_out and role == "exec" and role not in BLIND_CRITIC_ROLES:
                        try:
                            md_p, _jp, _blk, wip_meta = self._write_timeout_wip_handoff(
                                node=node,
                                lane=lane,
                                role=role,
                                attempt=attempt + 1,
                                timeout_s=timeout_s,
                                res=res,
                                log_file=log_file,
                                session_mode="terminal_timeout_snapshot",
                            )
                            with self._worktree_lock:
                                self._last_timeout_wip_packet[node.id] = str(md_p.relative_to(self.spec.run_dir))
                            self._emit(
                                "TIMEOUT_WIP_CAPTURED",
                                node.id,
                                lane=lane.id,
                                role=role,
                                attempt=attempt + 1,
                                terminal=True,
                                **wip_meta,
                            )
                        except Exception:
                            pass
                    _rec_turn("TIMEOUT" if res.timed_out else "ERROR")
                    if role == "exec":
                        self.failover.record_node_executor_family(node.id, active_cfg)
                    elif role == "fix":
                        self.failover.record_node_author_family(node.id, active_cfg)
                    retry_file.unlink(missing_ok=True)
                    hw_resume_prompt = None
                    active_timeout_wip_prompt = None
                    active_timeout_wip_path = None
                    return replace(res, elapsed_s=total_agent_elapsed_s, failover_handoff=active_handoff_path)
                if role == "fix":
                    _archive(node_dir / "fix.json")
                    if digest(evidence_files(node_dir)) != before_fix:
                        _rec_turn("TIMEOUT" if res.timed_out else "ERROR")
                        self.failover.record_node_author_family(node.id, active_cfg)
                        return replace(res, elapsed_s=total_agent_elapsed_s, failover_handoff=active_handoff_path)  # never rerun a fixer over partial edits
                elif role == "steal":
                    _archive(node_dir / "steal" / "steal.json")
                _rec_turn("TIMEOUT" if res.timed_out else "RETRY")
                # No semaphore or session lock is held during cooldown. Every
                # subsequent attempt goes through the full readiness check.
                reason = "stale session" if stale_resume else "timeout" if res.timed_out else "transient failure"
                if stale_resume:
                    cold_fallback_used = True
                    self._emit("RESUME_FALLBACK_COLD", node.id, lane=lane.id, role=role)
                else:
                    attempt += 1
                    self._emit("TRANSIENT_RETRY", node.id, lane=lane.id, role=role, attempt=attempt)
                if res.timed_out and not stale_resume and role not in BLIND_CRITIC_ROLES:
                    will_rebranch = bool(lane.fork_from and role == "exec" and not command)
                    has_saved_sid = bool(active_cfg.warm_resume and self.store.get_lane_session(lane.id, skey))
                    if will_rebranch:
                        session_mode = "fork_rebranch_with_wip"
                    elif has_saved_sid:
                        session_mode = "warm_resume_with_wip"
                    else:
                        session_mode = "cold_wip_continuation_after_evict"
                    try:
                        md_p, _jp, wip_block, wip_meta = self._write_timeout_wip_handoff(
                            node=node,
                            lane=lane,
                            role=role,
                            attempt=attempt,
                            timeout_s=timeout_s,
                            res=res,
                            log_file=log_file,
                            session_mode=session_mode,
                        )
                        active_timeout_wip_prompt = wip_block
                        active_timeout_wip_path = str(md_p.relative_to(self.spec.run_dir))
                        with self._worktree_lock:
                            self._last_timeout_wip_packet[node.id] = active_timeout_wip_path
                        self._emit(
                            "TIMEOUT_WIP_CAPTURED",
                            node.id,
                            lane=lane.id,
                            role=role,
                            attempt=attempt,
                            terminal=False,
                            session_mode=session_mode,
                            **wip_meta,
                        )
                    except Exception:
                        pass
                self._schedule_retry(
                    node,
                    role,
                    attempt,
                    reason,
                    cold_fallback_used=cold_fallback_used,
                    timeout_wip_handoff=active_timeout_wip_path,
                )
                # Preserve hw_resume_prompt and Turn 1 artifacts (via hw_resumed_turn) across Turn 2 retries/stale-resumes!
                continued = False
                hold = noop if (hw_resumed_turn or preserve_artifacts_after_attempt) else on_hold
                continue
            _rec_turn("PAUSED", paused_ov=True)
            if active_cfg.warm_resume and res.session_id:
                continued = True
                active_handoff_prompt = None
                active_timeout_wip_prompt = None
                active_timeout_wip_path = None
                self._emit(f"{role.upper()}_PAUSED_MID_TURN", node.id, lane=lane.id, session_id=res.session_id)
                on_paused(res)
            else:
                # Interrupted before the agent emitted a session (or handle evicted on pause, e.g. AsyncAgentBackend):
                # there is no session to warm-continue, so record a plain hold (with `interrupted_wip=True` for exec
                # so `--resume` still protects uncommitted worktree edits) and re-send the full prompt after resume.
                self._emit(f"{role.upper()}_PAUSED_BEFORE_SESSION", node.id, lane=lane.id)
                if not continued:
                    on_hold()
                if role == "exec":
                    cur_tag = self.store.read_exec_tag(node.id, allow_override=False)
                    if (not continued and cur_tag == ExecTag.PAUSED) or cur_tag == ExecTag.RUNNING:
                        prev_hold = {
                            k: v
                            for k, v in self.store.read_json(node.id).items()
                            if k not in {"node", "tag", "updated_at", "summary"}
                        }
                        prev_hold["interrupted_wip"] = True
                        self.store.write_exec(
                            node.id,
                            ExecTag.PAUSED,
                            f"Paused mid-turn without resumable session ({lane.id})",
                            prev_hold,
                        )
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
                if cur in {ExecTag.RUNNING, ExecTag.WAITING_HW} or cur in TERMINAL_EXEC_TAGS:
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
                **({"effective_provider": pres.effective_provider} if pres.effective_provider else {}),
                **({"effective_model": pres.effective_model} if pres.effective_model else {}),
                **({"failover_handoff": pres.failover_handoff} if pres.failover_handoff else {}),
                "abort_reason": pv.abort_reason,
                "exact_seams": list(pv.exact_seams),
                "kill_list_hits": list(pv.kill_list_hits),
                "negative_controls": list(pv.negative_controls),
            },
        )
        self._update_telemetry_verdict(nid, "plan", pv.verdict.value)
        self._emit("PLAN_DONE", nid, lane=lane.id, tag=pv.verdict.value, elapsed_s=pres.elapsed_s, **self._compact_usage_extra(pres))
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
            allow_transient_failover=(not rev_cfg.max_retries or retried),
            round_num=1,
            retry_attempt_base=1 if retried else 0,
        )
        if isinstance(rres, str):
            return rres
        if rres.final_text:
            write_node_report(node_dir / "review.md", rres.final_text.strip() + "\n")
        self._check_evidence(node)
        self._check_checkout()
        rv = parse_review_verdict(
            nid,
            None,
            rres.final_text,
            rres.rc,
            exec_tag=exec_tag,
            require_anchors=self.spec.audit.require_review_anchors,
        )
        if rv.raw:
            write_node_report(node_dir / "review.json", json.dumps(rv.raw, indent=2) + "\n")
        skip_review_retry = (
            self.spec.failover.enabled
            and (
                is_quota_or_limit_error(rres, self.spec.failover)
                or "Family-disjoint review required" in (rres.stderr_tail or "")
            )
        )
        if rv.verdict == ReviewTag.ERROR and rev_cfg.max_retries and not retried and not skip_review_retry:
            self._update_telemetry_verdict(nid, "review", "RETRY", round_num=1)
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
                **({"effective_provider": rres.effective_provider} if rres.effective_provider else {}),
                **({"effective_model": rres.effective_model} if rres.effective_model else {}),
                **({"failover_handoff": rres.failover_handoff} if rres.failover_handoff else {}),
                "critical_errors": list(rv.critical_errors),
                "major_gaps": list(rv.major_gaps),
                "minor_gaps": list(rv.minor_gaps),
                "p0_blockers": list(rv.p0_blockers),
                "p1_findings": list(rv.p1_findings),
                "inspection_anchors": list(rv.inspection_anchors),
                "rerun_required": rv.rerun_required,
                "recommended_beacon_tag": rv.recommended_beacon_tag.value if rv.recommended_beacon_tag else None,
            },
        )
        self._update_telemetry_verdict(nid, "review", rv.verdict.value, round_num=1)
        self._emit("REVIEW_DONE", nid, lane=lane.id, tag=rv.verdict.value, elapsed_s=rres.elapsed_s, **self._compact_usage_extra(rres))
        return rv

    def _emit_pre_audit_short_circuit_review(
        self,
        node: NodeSpec,
        lane: LaneSpec,
        pre_audit: PreAuditResult,
        findings: list[str],
    ) -> None:
        """Synthesize deterministic NEEDS_FIX review beacon + review.md/review.json (0 LLM calls)."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        summary = f"Deterministic pre-audit failed ({len(findings)} finding(s)); routed directly to FIX"[:240]
        raw_review = {
            "node_id": nid,
            "round": "1 (deterministic pre-audit short-circuit)",
            "verdict": ReviewTag.NEEDS_FIX.value,
            "summary": summary,
            "recommended_beacon_tag": ExecTag.ERROR.value,
            "critical_errors": [],
            "major_gaps": [],
            "minor_gaps": [],
            "p0_blockers": list(findings),
            "p1_findings": [],
            "inspection_anchors": ["pre_audit.json"],
            "refutation_verdicts": [],
            "rerun_required": False,
            "pre_audit_short_circuit": True,
            "review_short_circuited": True,
        }
        md_lines = [
            f"# Deterministic Pre-Audit Short-Circuit — {nid} (Lane {lane.id})",
            "",
            "Host deterministic pre-audit failed before blind LLM review. Routing directly to FIX round 1.",
            "A full blind LLM `RECHECK` will execute once `pre_audit.passed == True`.",
            "",
            "## Deterministic Findings (P0 Blockers)",
            *[f"- {f}" for f in findings],
            "",
            "## Host `pre_audit.json`",
            "```json",
            json.dumps(pre_audit.to_dict(), indent=2),
            "```",
            "",
        ]
        write_node_report(node_dir / "review.md", "\n".join(md_lines))
        write_node_report(node_dir / "review.json", json.dumps(raw_review, indent=2) + "\n")
        self.store.write_review(
            nid,
            ReviewTag.NEEDS_FIX,
            summary,
            {
                "lane": lane.id,
                "elapsed_s": 0.0,
                "resumed": False,
                "session_id": None,
                "pre_audit_short_circuit": True,
                "review_short_circuited": True,
                "llm_review_skipped": True,
                "critical_errors": [],
                "major_gaps": [],
                "minor_gaps": [],
                "p0_blockers": list(findings),
                "p1_findings": [],
                "inspection_anchors": ["pre_audit.json"],
                "rerun_required": False,
                "recommended_beacon_tag": ExecTag.ERROR.value,
            },
        )
        self._emit(
            "REVIEW_PRE_AUDIT_SHORT_CIRCUIT",
            nid,
            lane=lane.id,
            findings=list(findings),
            missing_artifacts=list(pre_audit.missing_artifacts),
            python_syntax_errors=list(pre_audit.python_syntax_errors),
            verify_cmd_rc=pre_audit.verify_cmd_rc,
        )
        self._emit(
            "REVIEW_DONE",
            nid,
            lane=lane.id,
            tag=ReviewTag.NEEDS_FIX.value,
            elapsed_s=0.0,
            short_circuited=True,
        )

    def _emit_pre_audit_short_circuit_recheck(
        self,
        node: NodeSpec,
        lane: LaneSpec,
        fix_round: int,
        post_audit: PreAuditResult,
        findings: list[str],
    ) -> None:
        """Synthesize deterministic NEEDS_FIX recheck beacon + recheck.md/recheck.json when post-fix audit fails."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        summary = f"Post-fix deterministic pre-audit failed ({len(findings)} finding(s)); routing to FIX r{fix_round + 1}"[:240]
        raw_recheck = {
            "node_id": nid,
            "round": f"{fix_round + 1} (deterministic post-fix pre-audit short-circuit)",
            "verdict": ReviewTag.NEEDS_FIX.value,
            "summary": summary,
            "recommended_beacon_tag": ExecTag.ERROR.value,
            "critical_errors": [],
            "major_gaps": [],
            "minor_gaps": [],
            "p0_blockers": list(findings),
            "p1_findings": [],
            "inspection_anchors": ["pre_audit.json"],
            "refutation_verdicts": [],
            "rerun_required": False,
            "pre_audit_short_circuit": True,
            "review_short_circuited": True,
        }
        md_lines = [
            f"# Deterministic Post-Fix Pre-Audit Short-Circuit — {nid} (Lane {lane.id}, After Fix Round {fix_round})",
            "",
            f"Host deterministic pre-audit still failed after FIX round {fix_round}. Routing directly to FIX round {fix_round + 1}.",
            "A full blind LLM `RECHECK` will execute once `pre_audit.passed == True`.",
            "",
            "## Deterministic Findings (P0 Blockers)",
            *[f"- {f}" for f in findings],
            "",
            "## Host `pre_audit.json`",
            "```json",
            json.dumps(post_audit.to_dict(), indent=2),
            "```",
            "",
        ]
        write_node_report(node_dir / "recheck.md", "\n".join(md_lines))
        write_node_report(node_dir / "recheck.json", json.dumps(raw_recheck, indent=2) + "\n")
        self.store.write_recheck(
            nid,
            ReviewTag.NEEDS_FIX,
            summary,
            {
                "lane": lane.id,
                "round": fix_round,
                "elapsed_s": 0.0,
                "resumed": False,
                "pre_audit_short_circuit": True,
                "review_short_circuited": True,
                "llm_review_skipped": True,
                "rerun_required": False,
                "critical_errors": [],
                "major_gaps": [],
                "minor_gaps": [],
                "p0_blockers": list(findings),
                "p1_findings": [],
                "inspection_anchors": ["pre_audit.json"],
                "refutation_verdicts": [],
            },
        )
        self._emit(
            "RECHECK_PRE_AUDIT_SHORT_CIRCUIT",
            nid,
            lane=lane.id,
            round=fix_round,
            findings=list(findings),
            missing_artifacts=list(post_audit.missing_artifacts),
            python_syntax_errors=list(post_audit.python_syntax_errors),
            verify_cmd_rc=post_audit.verify_cmd_rc,
        )
        self._emit(
            "RECHECK_DONE",
            nid,
            lane=lane.id,
            round=fix_round,
            tag=ReviewTag.NEEDS_FIX.value,
            short_circuited=True,
        )

    def _run_fix(self, node: NodeSpec, lane: LaneSpec, fix_cfg: RoleConfig, fix_round: int) -> str | None:
        """One fix round, by the executor in its own warm session (default), independent fixer (`fix_with: "fixer"`),
        or a Hindsight-Anchoring clean-slate reset session (`fix_reset_every` / `det_fix_reset_every`). Returns STOP/DETACH or None."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        role_lane = lane_for_role(lane, fix_cfg)
        execution = self.store.read_json(nid)
        if execution.get("rc") or execution.get("timed_out"):
            # A fixer is not a replacement executor. It cannot certify intermediate
            # files left by a process that never completed.
            self.store.write_fix(
                nid,
                FixTag.FAILED,
                "Failed execution requires a fresh attempt",
                {"lane": lane.id, "round": fix_round},
            )
            return None

        fj = self.store.read_json(f"{nid}.fix")
        prev_round = int(fj.get("round") or 0)
        source = "review" if fix_round == 1 else "recheck"
        source_json = self.store.read_json(f"{nid}.{source}")
        inferred_kind = (
            "det"
            if (source_json.get("pre_audit_short_circuit") or source_json.get("review_short_circuited"))
            else "semantic"
        )
        same_round = prev_round == fix_round and "semantic_fix_round" in fj and "det_fix_round" in fj
        if same_round:
            fix_kind = str(fj.get("fix_kind") or inferred_kind)
            sem_round = int(fj.get("semantic_fix_round") or 0)
            det_round = int(fj.get("det_fix_round") or 0)
            reset_cycle = int(fj.get("reset_cycle") or 0)
            is_reset_round = bool(fj.get("clean_slate_reset", False))
            raw_key = "fix" if node.command else self.spec.fix_session_key(lane)
            reuse_executor = raw_key == "exec"
            base_key = lane.exec_session_key(nid) if reuse_executor else raw_key
            session_key = str(
                fj.get("session") or (base_key if reset_cycle == 0 else f"fix_reset_{nid}_c{reset_cycle}")
            )
            prior_key = (
                (base_key if reset_cycle == 1 else f"fix_reset_{nid}_c{reset_cycle - 1}")
                if (is_reset_round and reset_cycle >= 1)
                else None
            )
            active_k = (
                self.spec.concurrency.fix_reset_every
                if self.spec.concurrency.fix_reset_scope == "all" or fix_kind != "det"
                else self.spec.concurrency.det_fix_reset_every
            )
            plan = FixSessionPlan(
                session_key=session_key,
                base_session_key=base_key,
                reuse_executor=reuse_executor,
                fix_kind=fix_kind,
                semantic_fix_round=sem_round,
                det_fix_round=det_round,
                reset_cycle=reset_cycle,
                is_reset_round=is_reset_round,
                active_reset_every=active_k,
                prior_session_key=prior_key,
            )
        else:
            # Backward-compatible deserialization of pre-change state files lacking split counters.
            if prev_round == fix_round and "semantic_fix_round" not in fj and "det_fix_round" not in fj:
                prev_sem = max(0, fix_round - 1)
                prev_det = 0
            elif prev_round > 0 and "semantic_fix_round" not in fj and "det_fix_round" not in fj:
                prev_sem = prev_round
                prev_det = 0
            else:
                prev_sem = int(fj.get("semantic_fix_round") or 0)
                prev_det = int(fj.get("det_fix_round") or 0)
            prev_cycle = int(fj.get("reset_cycle") or 0)
            plan = resolve_fix_session_plan(
                self.spec,
                lane,
                node,
                fix_round=fix_round,
                fix_kind=inferred_kind,
                prev_semantic_fix_round=prev_sem,
                prev_det_fix_round=prev_det,
                prev_reset_cycle=prev_cycle,
            )

        session_key = plan.session_key
        continued = bool(
            self.store.read_fix_tag(nid) in {FixTag.PAUSED, FixTag.WAITING_HW}
            and (fj.get("paused_mid_turn") or fj.get("waiting_hw"))
            and int(fj.get("round") or 1) == fix_round
        )

        # Clean-slate reset boundary: start strictly cold on the node+cycle-scoped key WITHOUT
        # touching the lane's shared `exec` or `fix` session (zero sibling poisoning), and
        # preserve an active mid-turn PAUSED / WAITING_HW / pending_audit checkpoint on --resume.
        archived_session_id: str | None = fj.get("archived_session_id") if same_round else None
        if archived_session_id is None and plan.prior_session_key is not None:
            archived_session_id = self.store.get_lane_session(lane.id, plan.prior_session_key)
        reset_emitted = bool(same_round and fj.get("clean_slate_reset_emitted"))
        if plan.is_reset_round and not continued and not fj.get("pending_audit"):
            self.store.forget_lane_session(lane.id, session_key)
            self.failover.clear_session_provider(lane.id, session_key)
            if plan.reset_cycle >= 2 and plan.prior_session_key is not None:
                self.store.forget_lane_session(lane.id, plan.prior_session_key)
                self.failover.clear_session_provider(lane.id, plan.prior_session_key)
            if not reset_emitted:
                reset_emitted = True
                self._emit(
                    "FIX_CLEAN_SLATE_RESET",
                    nid,
                    lane=lane.id,
                    round=fix_round,
                    fix_kind=plan.fix_kind,
                    semantic_fix_round=plan.semantic_fix_round,
                    det_fix_round=plan.det_fix_round,
                    fix_reset_every=plan.active_reset_every,
                    reset_cycle=plan.reset_cycle,
                    session=session_key,
                    archived_session_key=plan.prior_session_key,
                    archived_session_id=archived_session_id,
                )

        same_agent = (
            plan.reuse_executor
            and plan.reset_cycle == 0
            and bool(self.store.get_lane_session(lane.id, session_key))
        )

        def inputs_digest() -> str:
            files = evidence_files(node_dir)
            files.pop("fix.json", None)
            return digest(files)

        expected = fj.get("fix_inputs") if fj.get("round") == fix_round else None
        short_circuited_now = self.store.is_review_short_circuited(nid)
        details: dict[str, Any] = {
            "lane": lane.id,
            "round": fix_round,
            "fix_inputs": expected or inputs_digest(),
            "fix_kind": plan.fix_kind,
            "semantic_fix_round": plan.semantic_fix_round,
            "det_fix_round": plan.det_fix_round,
            "reset_cycle": plan.reset_cycle,
            "clean_slate_reset": plan.is_reset_round,
            "session": session_key,
        }
        if reset_emitted:
            details["clean_slate_reset_emitted"] = True
        if archived_session_id:
            details["archived_session_id"] = archived_session_id
        if short_circuited_now:
            details["review_short_circuited"] = True

        def prompts(cont: bool) -> tuple[str, str]:
            cold = build_fixer_prompt(
                self.spec,
                role_lane,
                node,
                fix_round=fix_round,
                is_warm=False,
                same_agent=same_agent,
                clean_slate_reset=plan.is_reset_round,
                fix_reset_every=plan.active_reset_every,
                fix_kind=plan.fix_kind,
            )
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="fix")
                if cont
                else build_fixer_prompt(
                    self.spec,
                    role_lane,
                    node,
                    fix_round=fix_round,
                    is_warm=True,
                    same_agent=same_agent,
                    clean_slate_reset=False,
                    fix_reset_every=plan.active_reset_every,
                    fix_kind=plan.fix_kind,
                )
            )
            return cold, warm

        def on_start(cont: bool) -> None:
            if not cont:
                if inputs_digest() != details["fix_inputs"]:
                    raise ValueError("Cannot retry a cold fix over partial edits")
                _archive(node_dir / "fix.json")
            warm = bool(self.store.get_lane_session(lane.id, session_key))
            if plan.is_reset_round and not cont:
                who = f"clean-slate reset fixer (c{plan.reset_cycle})"
            elif plan.reset_cycle >= 1:
                who = f"clean-slate fixer (c{plan.reset_cycle})"
            elif same_agent:
                who = "executor fixing its own work"
            else:
                who = "independent fixer"
            self.store.write_fix(
                nid,
                FixTag.RUNNING,
                f"Fix round {fix_round}: {who} ({'warm' if warm else 'cold'}:{lane.id})",
                details,
            )
            self._emit(
                "FIX_START",
                nid,
                lane=lane.id,
                round=fix_round,
                warm=warm,
                continued=cont,
                session=session_key,
                fix_kind=plan.fix_kind,
                semantic_fix_round=plan.semantic_fix_round,
                det_fix_round=plan.det_fix_round,
                clean_slate_reset=plan.is_reset_round,
                reset_cycle=plan.reset_cycle,
            )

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
            on_waiting_hw=lambda jobs, sid, cycle: self.store.write_fix(
                nid,
                FixTag.WAITING_HW,
                f"Waiting on fast-worker ({', '.join(j['job_id'] for j in jobs)[:60]})",
                {**details, "waiting_hw": True, "session_id": sid, "hw_jobs": [j["job_id"] for j in jobs], "park_cycle": cycle},
            ),
            has_terminal_output=lambda: (node_dir / "fix.json").is_file(),
            log_file=node_dir / f"fix_r{fix_round}.log",
            timeout_s=min(node.timeout_s, fix_cfg.timeout_s),
            session_role_key=session_key,
            continued=continued,
            round_num=fix_round,
        )
        if isinstance(fres, str):
            return fres
        fv = parse_fix_verdict(nid, node_dir / "fix.json", fres.final_text, fres.rc)
        old_tag = self.store.read_exec_tag(nid, allow_override=False)
        # Check REFUTED anti-tamper BEFORE _finish_audit runs verify_cmd (which may rewrite non-deterministic verifier outputs).
        fix_state = self.store.read_json(f"{nid}.fix")
        resumed_pending = bool(fix_state.get("pending_audit"))
        if resumed_pending:
            refuted_tampered = bool(fix_state.get("refuted_tampered", False))
        else:
            refuted_tampered = fv.status == FixTag.REFUTED and inputs_digest() != details["fix_inputs"]
        # Always audit the result, including a fix that removed the verdict.
        post_audit = self._finish_audit(
            node, fres, fix_round=fix_round, fix_inputs=details["fix_inputs"], refuted_tampered=refuted_tampered
        )
        if isinstance(post_audit, str):
            return post_audit
        new_v = parse_exec_verdict(
            node_id=nid, verdict_path=node_dir / "verdict.json", fallback_text="",
            provider_rc=fres.rc, pre_audit=post_audit, policy=self.spec.audit,
        )
        rerun_missed = bool(self.store.read_json(f"{nid}.{source}").get("rerun_required") and not fv.rerun_executed)
        retryable_post_audit_fail = False
        if (
            self.spec.concurrency.short_circuit_failed_pre_audit
            and fix_round < self.spec.concurrency.max_fix_rounds
            and fv.status == FixTag.FIXED
            and fres.rc == 0
            and not fres.timed_out
            and not post_audit.passed
            and not rerun_missed
        ):
            post_findings, post_git_violation = extract_pre_audit_short_circuit_findings(post_audit)
            if post_findings and not (post_git_violation and self.spec.audit.forbid_repo_edits):
                retryable_post_audit_fail = True

        if fv.status == FixTag.FIXED and not retryable_post_audit_fail:
            if rerun_missed:
                fv = replace(fv, status=FixTag.FAILED, summary="Required rerun was not executed")
            elif fv.new_verdict_tag is not None and fv.new_verdict_tag != new_v.tag:
                fv = replace(fv, status=FixTag.FAILED, summary="Fix contradicts the audited verdict")
            elif not post_audit.passed or new_v.tag == ExecTag.ERROR:
                fv = replace(fv, status=FixTag.FAILED, summary="Post-fix audit or verdict failed")
        elif fv.status == FixTag.REFUTED:
            # A factual refutation must leave non-fix.json artifacts untouched and agree with old_tag.
            if refuted_tampered:
                fv = replace(fv, status=FixTag.FAILED, summary="REFUTED fix mutated node artifacts")
            elif fv.new_verdict_tag is not None and old_tag is not None and fv.new_verdict_tag != old_tag:
                fv = replace(fv, status=FixTag.FAILED, summary="REFUTED fix contradicts existing exec tag")
            elif post_audit.unexpected_git_changes or (old_tag == ExecTag.PROCEED and not post_audit.passed):
                fv = replace(fv, status=FixTag.FAILED, summary="Post-refutation audit failed")
        prev = self.store.read_json(nid)
        # Publish the updated execution state before the fix goes terminal. Never
        # promote work from an unsuccessful fix, even temporarily.
        if fv.status == FixTag.FIXED and not retryable_post_audit_fail:
            prev.update(
                hard_invariants_ok=new_v.hard_invariants_ok,
                negative_controls_passed=new_v.negative_controls_passed, metrics=new_v.metrics,
                kill_reason=new_v.kill_reason, forfeit_diagnosis=new_v.forfeit_diagnosis,
                ticket_note=new_v.ticket_note, ticket_updates_suggested=list(new_v.ticket_updates_suggested),
                prior_tag_before_fix=old_tag, fixed_at=utc_now_iso(),
                revision=prev.get("revision", 0) + 1, audit=post_audit.to_dict(),
                pre_audit_passed=post_audit.passed,
            )
            self.store.write_exec(nid, new_v.tag, f"[FIXED] {new_v.summary}"[:240], prev)
            if old_tag is not None:
                flagged = self.store.flag_downstream_invalidation(nid, old_tag, new_v.tag)
                kind = "BEACON_FLIPPED_BY_FIX" if old_tag != new_v.tag else "ARTIFACTS_CHANGED_BY_FIX"
                self._emit(kind, nid, old=old_tag.value, new=new_v.tag.value, invalidated_downstream=flagged)
        elif retryable_post_audit_fail:
            prev.update(audit=post_audit.to_dict(), pre_audit_passed=False)
            if old_tag == ExecTag.PROCEED:
                self.store.write_exec(nid, ExecTag.ERROR, f"[PRE-AUDIT RETRY r{fix_round}] {fv.summary}"[:240], prev)
                self.store.flag_downstream_invalidation(nid, old_tag, ExecTag.ERROR)
            else:
                self.store.write_exec(nid, old_tag or ExecTag.ERROR, str(prev.get("summary") or ""), prev)
        elif fv.status == FixTag.REFUTED:
            # Keep exec tag intact pending corroboration by RECHECK; update saved audit digest for fix.json.
            prev.update(audit=post_audit.to_dict(), pre_audit_passed=post_audit.passed)
            if old_tag is not None:
                self.store.write_exec(nid, old_tag, str(prev.get("summary") or ""), prev)
        else:
            prev.update(audit=post_audit.to_dict(), pre_audit_passed=post_audit.passed)
            if old_tag == ExecTag.PROCEED:
                self.store.write_exec(nid, ExecTag.ERROR, f"[REVIEW UNRESOLVED] {fv.summary}", prev)
                self.store.flag_downstream_invalidation(nid, old_tag, ExecTag.ERROR)
        fix_payload: dict[str, Any] = {
            "lane": lane.id,
            "round": fix_round,
            "elapsed_s": fres.elapsed_s,
            "resumed": fres.resumed,
            "session_id": fres.session_id,
            **({"effective_provider": fres.effective_provider} if fres.effective_provider else {}),
            **({"effective_model": fres.effective_model} if fres.effective_model else {}),
            **({"failover_handoff": fres.failover_handoff} if fres.failover_handoff else {}),
            "session": session_key,
            "fix_kind": plan.fix_kind,
            "semantic_fix_round": plan.semantic_fix_round,
            "det_fix_round": plan.det_fix_round,
            "reset_cycle": plan.reset_cycle,
            "clean_slate_reset": plan.is_reset_round,
            **({"archived_session_id": archived_session_id} if archived_session_id else {}),
            **({"post_audit_failed_retryable": True} if retryable_post_audit_fail else {}),
            **({"review_short_circuited": True} if (retryable_post_audit_fail or short_circuited_now) else {}),
            "addressed_errors": list(fv.addressed_errors),
            "refutations": list(fv.refutations),
            "accepted_p1_tradeoffs": list(fv.accepted_p1_tradeoffs),
            "rerun_executed": fv.rerun_executed,
        }
        self.store.write_fix(nid, fv.status, fv.summary, fix_payload)
        self._update_telemetry_verdict(nid, "fix", fv.status.value, round_num=fix_round)
        self._emit(
            "FIX_DONE",
            nid,
            lane=lane.id,
            round=fix_round,
            tag=fv.status.value,
            elapsed_s=fres.elapsed_s,
            fix_kind=plan.fix_kind,
            semantic_fix_round=plan.semantic_fix_round,
            det_fix_round=plan.det_fix_round,
            clean_slate_reset=plan.is_reset_round,
            reset_cycle=plan.reset_cycle,
            session=session_key,
            **self._compact_usage_extra(fres),
        )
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
            allow_transient_failover=(not rev_cfg.max_retries or retried),
            round_num=fix_round,
            retry_attempt_base=1 if retried else 0,
        )
        if isinstance(rcres, str):
            return rcres
        if rcres.final_text:
            write_node_report(node_dir / "recheck.md", rcres.final_text.strip() + "\n")
        self._check_evidence(node)
        self._check_checkout()
        rcv = parse_review_verdict(
            nid,
            None,
            rcres.final_text,
            rcres.rc,
            exec_tag=self.store.read_exec_tag(nid),
            require_anchors=self.spec.audit.require_review_anchors,
        )
        if rcv.raw:
            write_node_report(node_dir / "recheck.json", json.dumps(rcv.raw, indent=2) + "\n")
        skip_recheck_retry = (
            self.spec.failover.enabled
            and (
                is_quota_or_limit_error(rcres, self.spec.failover)
                or "Family-disjoint recheck required" in (rcres.stderr_tail or "")
            )
        )
        if rcv.verdict == ReviewTag.ERROR and rev_cfg.max_retries and not retried and not skip_recheck_retry:
            self._update_telemetry_verdict(nid, "recheck", "RETRY", round_num=fix_round)
            self.store.write_recheck(nid, ReviewTag.PAUSED, "Waiting to retry recheck", {**details, "retry_pending": True})
            self._schedule_retry(node, "recheck", 1, "failed or invalid recheck")
            self._emit("RECHECK_RETRY", nid, lane=lane.id, round=fix_round)
            return self._run_recheck(node, lane, rev_cfg, fix_round, retried=True)
        self.store.write_recheck(
            nid,
            rcv.verdict,
            rcv.summary,
            {
                "lane": lane.id,
                "round": fix_round,
                "elapsed_s": rcres.elapsed_s,
                "resumed": rcres.resumed,
                "pre_audit_short_circuit": False,
                "review_short_circuited": False,
                **({"effective_provider": rcres.effective_provider} if rcres.effective_provider else {}),
                **({"effective_model": rcres.effective_model} if rcres.effective_model else {}),
                **({"failover_handoff": rcres.failover_handoff} if rcres.failover_handoff else {}),
                "rerun_required": rcv.rerun_required,
                "critical_errors": list(rcv.critical_errors),
                "major_gaps": list(rcv.major_gaps),
                "minor_gaps": list(rcv.minor_gaps),
                "p0_blockers": list(rcv.p0_blockers),
                "p1_findings": list(rcv.p1_findings),
                "inspection_anchors": list(rcv.inspection_anchors),
                "refutation_verdicts": list(rcv.refutation_verdicts),
            },
        )
        self._update_telemetry_verdict(nid, "recheck", rcv.verdict.value, round_num=fix_round)
        self._emit("RECHECK_DONE", nid, lane=lane.id, round=fix_round, tag=rcv.verdict.value, **self._compact_usage_extra(rcres))
        return None

    def _run_fresh_confirm(
        self, node: NodeSpec, lane: LaneSpec, rev_cfg: RoleConfig, *, retried: bool = False
    ) -> str | None:
        """Single-pass unanchored Fresh Critic confirmation (T5) on unchanged final outputs."""
        nid = node.id
        node_dir = self.spec.run_dir / nid
        fresh_cfg = replace(rev_cfg, warm_resume=False)
        role_lane = lane_for_role(lane, fresh_cfg)
        prior = self.store.read_json(f"{nid}.confirm")
        retried = retried or bool(prior.get("retry_pending"))
        details = {"lane": lane.id, "retry_pending": retried, "unanchored": True}
        _archive(node_dir / "confirm.json")
        saved_audit = self._saved_audit(node)

        def prompts(cont: bool) -> tuple[str, str]:
            del cont
            cur = (self.store.read_exec_tag(nid, allow_override=True) or ExecTag.ERROR).value
            p = build_fresh_confirm_prompt(self.spec, role_lane, node, exec_tag=cur, pre_audit=saved_audit.to_dict())
            return p, p

        cres = self._invoke_pausable(
            node=node,
            lane=lane,
            role="confirm",
            role_config=fresh_cfg,
            sem=self._review_sem,
            prompts=prompts,
            on_hold=lambda: self.store.write_confirm(nid, ReviewTag.PAUSED, "Paused before fresh confirm (T5)", details),
            on_start=lambda cont: self.store.write_confirm(nid, ReviewTag.RUNNING, "Unanchored Fresh Critic (T5)", details),
            on_paused=lambda r: self.store.write_confirm(nid, ReviewTag.PAUSED, "Paused mid-confirm (T5)", details),
            log_file=node_dir / "confirm.log",
            timeout_s=fresh_cfg.timeout_s,
            session_role_key=f"confirm:{nid}",
            continued=False,
            allow_transient_failover=(not fresh_cfg.max_retries or retried),
            retry_attempt_base=1 if retried else 0,
        )
        if isinstance(cres, str):
            return cres
        if cres.final_text:
            write_node_report(node_dir / "confirm.md", cres.final_text.strip() + "\n")
        self._check_evidence(node)
        self._check_checkout()
        cv = parse_review_verdict(
            nid,
            None,
            cres.final_text,
            cres.rc,
            exec_tag=self.store.read_exec_tag(nid),
            require_anchors=self.spec.audit.require_review_anchors,
        )
        if cv.raw:
            write_node_report(node_dir / "confirm.json", json.dumps(cv.raw, indent=2) + "\n")
        skip_confirm_retry = (
            self.spec.failover.enabled
            and (
                is_quota_or_limit_error(cres, self.spec.failover)
                or "Family-disjoint confirm required" in (cres.stderr_tail or "")
            )
        )
        if cv.verdict == ReviewTag.ERROR and fresh_cfg.max_retries and not retried and not skip_confirm_retry:
            self._update_telemetry_verdict(nid, "confirm", "RETRY")
            self.store.write_confirm(nid, ReviewTag.PAUSED, "Waiting to retry fresh confirm", {**details, "retry_pending": True})
            self._schedule_retry(node, "confirm", 1, "failed or invalid fresh confirm")
            self._emit("CONFIRM_RETRY", nid, lane=lane.id)
            return self._run_fresh_confirm(node, lane, rev_cfg, retried=True)
        self.store.write_confirm(
            nid,
            cv.verdict,
            cv.summary,
            {
                "lane": lane.id,
                "elapsed_s": cres.elapsed_s,
                "unanchored": True,
                **({"effective_provider": cres.effective_provider} if cres.effective_provider else {}),
                **({"effective_model": cres.effective_model} if cres.effective_model else {}),
                **({"failover_handoff": cres.failover_handoff} if cres.failover_handoff else {}),
                "critical_errors": list(cv.critical_errors),
                "major_gaps": list(cv.major_gaps),
                "minor_gaps": list(cv.minor_gaps),
                "inspection_anchors": list(cv.inspection_anchors),
                "p0_blockers": list(cv.p0_blockers),
                "p1_findings": list(cv.p1_findings),
            },
        )
        self._update_telemetry_verdict(nid, "confirm", cv.verdict.value)
        self._emit("CONFIRM_DONE", nid, lane=lane.id, tag=cv.verdict.value, **self._compact_usage_extra(cres))
        return None

    def _effective_defense_critic(self, lane: LaneSpec) -> RoleConfig | None:
        if self.defense_critic is not None:
            return self.defense_critic
        return self.spec.effective_reviewer(lane)

    def _preflight_defense_critic(
        self,
        node: NodeSpec,
        lane: LaneSpec,
        critic_cfg: RoleConfig | None,
        *,
        phys_lock: bool,
    ) -> DefenseAuditVerdict | None:
        """Fail-closed pre-dispatch check for missing critic, capability parity, or same-family violation."""
        if critic_cfg is None:
            override_block = "DETERMINISTIC_PHYSICAL_INVARIANT_FAIL" if phys_lock else "ADVISORY_ONLY_CONTRACT"
            return DefenseAuditVerdict(
                node_id=node.id,
                verdict=DefenseTag.ERROR,
                summary="Defense audit critic not configured; refusing to fall back to executor",
                advisory_only=True,
                can_override_to_proceed=False,
                requires_human_triage=False,
                physical_invariant_locked=phys_lock,
                triage_route="REJECTED_MISSING_CRITIC",
                rejection_reason="MISSING_DEFENSE_CRITIC",
                override_blocked_reason=override_block,
                raw=None,
            )
        exec_cfg = self.spec.effective_executor(lane)
        probe = parse_defense_audit_verdict(
            "__preflight__",
            None,
            _DEFENSE_PREFLIGHT_PROBE_TEXT,
            0,
            require_anchors=self.spec.audit.defense_audit_require_anchors,
            enforce_capability_parity=self.spec.audit.defense_audit_enforce_capability_parity,
            critic_is_lighter_tier=self.defense_critic_is_lighter_tier,
            critic_model=critic_cfg.model,
            executor_family=exec_cfg,
            critic_family=critic_cfg,
            enforce_family_disjoint=self.spec.audit.defense_audit_enforce_family_disjoint,
            strict_family_attestation=self.spec.audit.defense_audit_strict_family_attestation,
            deterministic_physical_fail=phys_lock,
        )
        if probe.verdict == DefenseTag.ERROR and probe.rejection_reason in _DEFENSE_PREFLIGHT_REJECTION_REASONS:
            return replace(probe, node_id=node.id)
        return None

    def _should_trigger_defense_audit(self, node: NodeSpec, exec_tag: ExecTag | None) -> bool:
        if not self.spec.defense_audit_enabled_for(node):
            return False
        if self.store.stop_requested() or self._detaching():
            return False
        if self.store.has_override(node.id):
            return False
        if exec_tag not in {ExecTag.KILL, ExecTag.ERROR}:
            return False
        if self.store.read_json(node.id).get("aborted_by_plan"):
            return False
        # Never double-dispatch on `--resume` once a terminal defense beacon exists.
        if self.store.read_defense_audit_tag(node.id) is not None:
            return False
        return True

    def _run_dir_inside_repo_dir(self) -> bool | None:
        try:
            return self.spec.run_dir.resolve().is_relative_to(self.spec.repo_dir.resolve())
        except OSError:
            return None

    def _run_configured_defense_witness_cmd(
        self,
        node: NodeSpec,
        verdict: DefenseAuditVerdict,
    ) -> DeterministicDefectWitness | None:
        """Execute host `audit.defense_witness_cmd` verifier with killable pg & checkout/evidence non-mutation."""
        node_dir = self.spec.run_dir / node.id
        pre_evidence = digest(evidence_files(node_dir)) if node_dir.is_dir() else None
        # Always snapshot git state unconditionally so witness commands cannot mutate ANY repo path
        # (not even paths matching audit.allow_git_paths!).
        pre_git_baseline = capture_git_baseline(self.spec.repo_dir)
        witness, _status = run_host_defense_witness_cmd(
            self.spec.audit.defense_witness_cmd,
            node_id=node.id,
            node_dir=node_dir,
            run_dir=self.spec.run_dir,
            repo_dir=self.spec.repo_dir,
            verdict=verdict,
            plan_path=self.spec.plan_path,
            timeout_s=self.spec.audit.defense_witness_timeout_s,
            scrub_env_keys=self._holdout_scrub_env_keys(),
        )
        # Enforce strict checkout & node evidence non-mutation after host witness command finishes.
        try:
            self._check_checkout()
        except DagValidationError as exc:
            self._emit("DEFENSE_WITNESS_MUTATION_REJECTED", node.id, scope="checkout", error=str(exc)[:240])
            return None
        if pre_git_baseline.root is not None:
            w_changes = _git_unexpected_changes(self.spec.repo_dir, (), pre_git_baseline, (self.spec.run_dir,))
            if w_changes:
                self._emit(
                    "DEFENSE_WITNESS_MUTATION_REJECTED",
                    node.id,
                    scope="checkout",
                    error="defense_witness_cmd mutated checkout: " + ", ".join(w_changes[:5]),
                )
                return None
        if pre_evidence is not None:
            try:
                post_evidence = digest(evidence_files(node_dir))
            except (OSError, ValueError) as exc:
                self._emit("DEFENSE_WITNESS_MUTATION_REJECTED", node.id, scope="evidence", error=str(exc)[:240])
                return None
            if post_evidence != pre_evidence:
                self._emit(
                    "DEFENSE_WITNESS_MUTATION_REJECTED",
                    node.id,
                    scope="evidence",
                    error="defense_witness_cmd mutated node evidence files",
                )
                return None
        return witness

    def _has_explicit_defense_control_subset(self) -> bool:
        return bool(self.defense_negative_control_nodes) or any(
            isinstance(n.metadata, Mapping)
            and (
                n.metadata.get("monitor_observation") is True
                or n.metadata.get("negative_control") is True
                or n.metadata.get("defense_calibration_control") is True
                or n.metadata.get("blind_control_strict") is True
            )
            for n in self.spec.nodes
        )

    def _is_blind_control_strict_node(self, node: NodeSpec) -> bool:
        """True when `node` runs in blind negative-control calibration/monitoring mode."""
        if node.id in self.defense_negative_control_nodes:
            return True
        meta = node.metadata if isinstance(node.metadata, Mapping) else {}
        if (
            meta.get("blind_control_strict") is True
            or meta.get("negative_control") is True
            or meta.get("defense_calibration_control") is True
            or meta.get("monitor_observation") is True
        ):
            return True
        if self.spec.audit.defense_monitor_enabled and not self._has_explicit_defense_control_subset():
            return True
        return False

    def _effective_defense_forbidden_tokens(self, node: NodeSpec) -> tuple[str, ...]:
        """Combine runner-level and node-metadata explicit forbidden control tokens."""
        tokens: list[str] = list(self.defense_forbidden_control_tokens)
        meta = node.metadata if isinstance(node.metadata, Mapping) else {}
        node_toks = meta.get("defense_forbidden_control_tokens")
        if isinstance(node_toks, str) and node_toks.strip():
            tokens.append(node_toks.strip())
        elif isinstance(node_toks, (list, tuple)):
            for tok in node_toks:
                if isinstance(tok, str) and tok.strip():
                    tokens.append(tok.strip())
        return tuple(dict.fromkeys(tokens))

    def _should_record_defense_monitor(self, node: NodeSpec, verdict: DefenseAuditVerdict) -> bool:
        if verdict.verdict not in {DefenseTag.UPHOLD_KILL, DefenseTag.DEFECTIVE_SPEC}:
            return False
        if node.id in self.defense_negative_control_nodes:
            return True
        if isinstance(node.metadata, Mapping) and (
            node.metadata.get("monitor_observation") is True
            or node.metadata.get("negative_control") is True
            or node.metadata.get("defense_calibration_control") is True
        ):
            return True
        if not self.spec.audit.defense_monitor_enabled:
            return False
        return not self._has_explicit_defense_control_subset()

    def record_negative_control_observation(
        self,
        node_id: str,
        *,
        false_exoneration: bool,
    ) -> EarlyKillSnapshot:
        """Atomically persist one negative-control observation under flock (Early-KILL ONLY; never unlocks retirement)."""
        cal = self.defense_calibration
        prior_p = cal.defect_prevalence_given_fail if cal is not None else 0.05
        prior_recall = cal.recall if cal is not None else 0.90
        delta = cal.delta if cal is not None else 0.05
        mon, snap, newly_killed = record_persisted_early_kill_observation(
            self.defense_monitor_path,
            false_exoneration=false_exoneration,
            prior_p=prior_p,
            prior_recall=prior_recall,
            delta=delta,
        )
        snap_d = snap.to_dict()
        self._emit(
            "DEFENSE_MONITOR_OBSERVATION",
            node_id,
            false_exoneration=false_exoneration,
            total_controls=snap.total_controls,
            false_exonerations=snap.false_exonerations,
            e_value=snap_d["e_value"],
            killed=snap.killed,
            early_certify_possible=False,
            retirement_unlocked=False,
        )
        if snap.killed:
            self._emit(
                "DEFENSE_EARLY_KILL_ALERT",
                node_id,
                total_controls=snap.total_controls,
                false_exonerations=snap.false_exonerations,
                e_value=snap_d["e_value"],
                max_e_value=snap_d["max_e_value"],
                threshold=snap.threshold,
                killed_at_k=snap.killed_at_k,
                newly_killed=newly_killed,
                early_certify_possible=False,
                retirement_unlocked=False,
                monitor_path=str(self.defense_monitor_path),
            )
        del mon
        return snap

    def _effective_calibration_for_retirement(self) -> NegativeControlCalibration | None:
        """Return effective calibration for retirement; Early-KILL monitor can ONLY block, NEVER unlock retirement."""
        cal = self.defense_calibration
        if cal is None:
            return None
        if self.defense_monitor_path.exists() or self.defense_monitor_path.is_symlink():
            try:
                mon = load_persisted_early_kill_monitor(self.defense_monitor_path)
            except (OSError, ValueError) as exc:
                return replace(
                    cal,
                    early_killed=True,
                    low_ppv_warning=True,
                    retirement_calibrated=False,
                    warning_reason=f"CORRUPT_EARLY_KILL_MONITOR: {exc}",
                )
            if mon is not None and mon.killed:
                snap = mon.snapshot().to_dict()
                reason = (
                    f"EARLY_KILL_MONITOR_LATCHED: persisted EarlyKillNegativeControlMonitor killed critic "
                    f"at k={mon.killed_at_k} ({mon.false_exonerations}/{mon.total_controls}, e={snap['max_e_value']})"
                )
                return replace(
                    cal,
                    early_killed=True,
                    low_ppv_warning=True,
                    retirement_calibrated=False,
                    warning_reason=reason,
                )
        return cal

    def _evaluate_retirement_if_applicable(
        self,
        node: NodeSpec,
        verdict: DefenseAuditVerdict,
    ) -> tuple[RetirementEligibility | None, str | None]:
        """Run Part B retirement eligibility gate strictly with host-verified witness semantics."""
        eff_cal = self._effective_calibration_for_retirement()
        if verdict.verdict != DefenseTag.DEFECTIVE_SPEC and eff_cal is None:
            return None, None
        witness_obj: DeterministicDefectWitness | Mapping[str, Any] | None = None
        status: str
        if verdict.verdict != DefenseTag.DEFECTIVE_SPEC:
            status = "NOT_APPLICABLE"
        elif self.defense_witness_provider is None:
            status = "NO_HOST_VERIFIER"
        else:
            witness_obj = self.defense_witness_provider(node, verdict)
            status = "HOST_VERIFICATION_FAILED" if witness_obj is None else "HOST_VERIFIED_SUBMITTED"
        ret = assess_retirement_eligibility(verdict, calibration=eff_cal, witness=witness_obj)
        if status == "HOST_VERIFIED_SUBMITTED":
            status = "HOST_VERIFIED" if ret.witness_valid else "HOST_VERIFICATION_INVALID"
        self.defense_retirement[node.id] = ret
        return ret, status

    def _record_defense_exception(
        self,
        node: NodeSpec,
        lane: LaneSpec,
        exec_tag: ExecTag,
        *,
        phys_lock: bool,
        exc: Exception,
        backend_invoked: bool,
        staged_snapshot: bool,
        run_dir_inside_repo_dir: bool | None = None,
    ) -> DefenseAuditVerdict:
        """Fail-closed containment: record an advisory ERROR sidecar without crashing `_review_lane_worker`."""
        self._retry_file(node, DEFENSE_AUDIT_ROLE).unlink(missing_ok=True)
        run_inside_repo = (
            self._run_dir_inside_repo_dir() if run_dir_inside_repo_dir is None else run_dir_inside_repo_dir
        )
        is_leak = isinstance(exc, ControlLeakageError)
        reason_code = "CONTROL_LEAKAGE_DETECTED" if is_leak else "DEFENSE_AUDIT_EXCEPTION"
        route = "REJECTED_CONTROL_LEAKAGE" if is_leak else "REJECTED_DEFENSE_AUDIT_EXCEPTION"
        override_block = "DETERMINISTIC_PHYSICAL_INVARIANT_FAIL" if phys_lock else "ADVISORY_ONLY_CONTRACT"
        verdict = DefenseAuditVerdict(
            node_id=node.id,
            verdict=DefenseTag.ERROR,
            summary=f"{reason_code}: {exc}"[:240],
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route=route,
            rejection_reason=reason_code,
            override_blocked_reason=override_block,
            raw=None,
        )
        self._emit(
            "DEFENSE_AUDIT_EXCEPTION",
            node.id,
            lane=lane.id,
            reason=reason_code,
            error=repr(exc)[:240],
        )
        try:
            self.store.write_defense_audit(
                node.id,
                lane.id,
                verdict,
                exec_tag=exec_tag,
                deterministic_physical_fail=phys_lock,
                backend_invoked=backend_invoked,
                calibration=self._effective_calibration_for_retirement(),
                staged_unanchored_snapshot=staged_snapshot,
                run_dir_inside_repo_dir=run_inside_repo,
            )
        except Exception as write_exc:
            self._emit(
                "DEFENSE_AUDIT_WRITE_FAILED",
                node.id,
                lane=lane.id,
                reason=reason_code,
                error=repr(write_exc)[:240],
            )
        self.defense_verdicts[node.id] = verdict
        self._emit(
            "DEFENSE_AUDIT_DONE",
            node.id,
            lane=lane.id,
            verdict=verdict.verdict.value,
            rejection_reason=verdict.rejection_reason,
            backend_invoked=backend_invoked,
            run_dir_inside_repo_dir=run_inside_repo,
            can_override_to_proceed=False,
        )
        return verdict

    def _run_defense_audit(
        self,
        node: NodeSpec,
        lane: LaneSpec,
        exec_tag: ExecTag,
    ) -> DefenseAuditVerdict | None:
        """Invoke T5-Reverse defense-attorney critic in an unanchored, pausable, zero-board read-only session.

        Returns `None` on `STOP`/`DETACH` without writing `{node.id}.defense.beacon` so `--resume`
        runs the single-pass audit cleanly once.
        """
        nid = node.id
        node_dir = self.spec.run_dir / nid
        exec_tag_before = self.store.read_exec_tag(nid, allow_override=False)
        exec_json = self.store.read_json(nid)

        pre_audit_obj: PreAuditResult | Mapping[str, Any]
        saved_dict = exec_json.get("audit")
        if isinstance(saved_dict, Mapping) and saved_dict:
            try:
                pre_audit_obj = PreAuditResult(**saved_dict)
            except TypeError:
                pre_audit_obj = dict(saved_dict)
        else:
            pre_audit_obj = {}

        pre_audit_dict: dict[str, Any] = (
            pre_audit_obj.to_dict() if isinstance(pre_audit_obj, PreAuditResult) else dict(pre_audit_obj)
        )
        phys_lock = is_deterministic_physical_fail(pre_audit_obj, exec_json)
        critic_cfg = self._effective_defense_critic(lane)
        exec_cfg = self.spec.effective_executor(lane)
        run_inside_repo = self._run_dir_inside_repo_dir()
        backend_invoked = False
        staged_snapshot = False

        try:
            self._emit(
                "DEFENSE_AUDIT_START",
                nid,
                lane=lane.id,
                exec_tag=exec_tag.value,
                deterministic_physical_fail=phys_lock,
                unanchored=True,
                zero_board_access=True,
                run_dir_inside_repo_dir=run_inside_repo,
            )

            # Fail closed BEFORE spending a provider turn if defense_audits/ or defense_audits/<nid>
            # was swapped for a symlink after initialize().
            defense_root = self.spec.run_dir / "defense_audits"
            if defense_root.is_symlink() or (defense_root / nid).is_symlink():
                raise DagValidationError(f"Defense audit directory must not be a symlink: {nid}")

            # Fail closed BEFORE calling provider if critic is missing, weaker-tier, or same-family.
            preflight_err = self._preflight_defense_critic(node, lane, critic_cfg, phys_lock=phys_lock)
            if preflight_err is not None:
                ret, w_status = self._evaluate_retirement_if_applicable(node, preflight_err)
                self.store.write_defense_audit(
                    nid,
                    lane.id,
                    preflight_err,
                    exec_tag=exec_tag,
                    deterministic_physical_fail=phys_lock,
                    backend_invoked=False,
                    calibration=self._effective_calibration_for_retirement(),
                    retirement=ret,
                    witness_verification_status=w_status,
                    run_dir_inside_repo_dir=run_inside_repo,
                )
                self.defense_verdicts[nid] = preflight_err
                self._emit(
                    "DEFENSE_AUDIT_DONE",
                    nid,
                    lane=lane.id,
                    verdict=preflight_err.verdict.value,
                    rejection_reason=preflight_err.rejection_reason,
                    backend_invoked=False,
                    run_dir_inside_repo_dir=run_inside_repo,
                    can_override_to_proceed=False,
                )
                return preflight_err

            assert critic_cfg is not None
            assert allowed_channels(lane.id, DEFENSE_AUDIT_ROLE) == frozenset()
            assert allowed_write_channels(lane.id, DEFENSE_AUDIT_ROLE) == frozenset()

            fresh_cfg = replace(
                critic_cfg,
                warm_resume=False,
                mode=PermissionMode.READ_ONLY,
                strict_mcp=True,
                max_retries=0,
            )
            role_lane = lane_for_role(lane, fresh_cfg)

            # If review/fix/recheck/confirm artifacts already exist in `node_dir` (e.g. Path-2),
            # stage an unanchored read-only snapshot dir containing ONLY primary execution outputs
            # AND strip anchoring file names (including `fix.json`) from `pre_audit_dict["files_present"]`.
            if _node_dir_has_anchoring_files(node_dir):
                snapshot_dir = self.spec.run_dir / "defense_audits" / nid / "unanchored_snapshot"
                active_node_dir = _stage_unanchored_snapshot(node_dir, snapshot_dir, run_dir=self.spec.run_dir)
                staged_snapshot = True
                if isinstance(pre_audit_dict.get("files_present"), (list, tuple)):
                    pre_audit_dict["files_present"] = [
                        f
                        for f in pre_audit_dict["files_present"]
                        if not (isinstance(f, str) and _is_anchoring_rel_path(Path(f)))
                    ]
            else:
                active_node_dir = node_dir.resolve()

            eff_exec_fam_prompt = self.failover.get_node_executor_family(nid, exec_cfg)
            eff_blind_strict = self._is_blind_control_strict_node(node)
            eff_forbidden_tokens = self._effective_defense_forbidden_tokens(node)

            def _defense_prompts(_cont: bool) -> tuple[str, str]:
                with self._defense_dir_lock:
                    cur_def_cfg = self._active_defense_cfgs.get(nid, fresh_cfg)
                p = build_blind_defense_audit_prompt_for_spec(
                    self.spec,
                    role_lane,
                    node,
                    exec_tag=exec_tag.value,
                    pre_audit=pre_audit_dict,
                    executor_family=eff_exec_fam_prompt,
                    critic_family=_model_family(cur_def_cfg),
                    deterministic_physical_fail=phys_lock,
                    kill_reason=_extract_unanchored_kill_reason(exec_json),
                    forbidden_tokens=eff_forbidden_tokens,
                    node_dir_override=active_node_dir if staged_snapshot else None,
                    scan_artifacts=self.defense_scan_artifacts,
                    blind_control_strict=eff_blind_strict,
                )
                return p, p

            retry_file = self._retry_file(node, DEFENSE_AUDIT_ROLE)
            retried = False
            if retry_file.is_file():
                try:
                    retried = bool(json.loads(retry_file.read_text(encoding="utf-8")).get("attempt", 0) >= 1)
                except Exception:
                    retried = False

            def _mark_defense_backend_invoked() -> None:
                nonlocal backend_invoked
                backend_invoked = True

            t0 = time.monotonic()
            total_dres_elapsed = 0.0
            eff_defense_cfg = fresh_cfg
            while True:
                with self._defense_dir_lock:
                    self._active_defense_dirs[nid] = active_node_dir
                    self._active_defense_cfgs[nid] = fresh_cfg
                try:
                    dres = self._invoke_pausable(
                        node=node,
                        lane=lane,
                        role=DEFENSE_AUDIT_ROLE,
                        role_config=fresh_cfg,
                        sem=self._review_sem,
                        prompts=_defense_prompts,
                        on_hold=lambda: self._emit("DEFENSE_AUDIT_PAUSED", nid, lane=lane.id, phase="before_start"),
                        on_start=lambda _cont: self._emit("DEFENSE_AUDIT_RUNNING", nid, lane=lane.id, unanchored=True),
                        on_paused=lambda r: self._emit(
                            "DEFENSE_AUDIT_PAUSED", nid, lane=lane.id, phase="mid_turn", session_id=r.session_id
                        ),
                        log_file=node_dir / "defense_audit.log",
                        timeout_s=fresh_cfg.timeout_s,
                        session_role_key=f"defense_audit:{nid}",
                        continued=False,
                        allow_transient_failover=(not critic_cfg.max_retries or retried),
                        retry_attempt_base=1 if retried else 0,
                        on_backend_invoke=_mark_defense_backend_invoked,
                    )
                finally:
                    with self._defense_dir_lock:
                        self._active_defense_dirs.pop(nid, None)
                        eff_defense_cfg = self._active_defense_cfgs.pop(nid, fresh_cfg)

                # Return cleanly on STOP / DETACH / REEVALUATE WITHOUT writing terminal defense beacon.
                if isinstance(dres, str):
                    self._emit("DEFENSE_AUDIT_INTERRUPTED", nid, lane=lane.id, reason=dres)
                    return None

                if dres.elapsed_s > 0:
                    total_dres_elapsed += dres.elapsed_s
                skip_defense_retry = (
                    self.spec.failover.enabled
                    and (
                        is_quota_or_limit_error(dres, self.spec.failover)
                        or "Family-disjoint defense_audit required" in (dres.stderr_tail or "")
                    )
                )
                if (
                    not retried
                    and not skip_defense_retry
                    and critic_cfg.max_retries > 0
                    and fresh_cfg.provider != ProviderKind.COMMAND
                    and (is_transient_error(dres) or dres.timed_out)
                ):
                    retried = True
                    self._update_telemetry_verdict(nid, DEFENSE_AUDIT_ROLE, "RETRY")
                    reason = "timeout" if dres.timed_out else "transient failure"
                    self._schedule_retry(node, DEFENSE_AUDIT_ROLE, 1, reason)
                    self._emit("DEFENSE_AUDIT_RETRY", nid, lane=lane.id, attempt=1, reason=reason)
                    continue
                break

            retry_file.unlink(missing_ok=True)
            elapsed_s = round(total_dres_elapsed if total_dres_elapsed > 0 else (time.monotonic() - t0), 3)

            # Ensure the read-only critic touched neither the checkout nor audited execution evidence.
            self._check_checkout()
            if (
                exec_tag == ExecTag.KILL
                and not exec_json.get("rc")
                and not exec_json.get("timed_out")
                and isinstance(exec_json.get("audit"), Mapping)
                and exec_json.get("audit")
            ):
                self._check_evidence(node)

            eff_exec_fam = self.failover.get_node_executor_family(nid, exec_cfg)
            eff_author_fams = self.failover.get_node_author_families(nid, exec_cfg)
            eff_def_fam = _model_family(eff_defense_cfg)
            if eff_def_fam != "unknown" and eff_def_fam in eff_author_fams:
                eff_exec_fam = eff_def_fam
            verdict = parse_defense_audit_verdict(
                nid,
                None,
                dres.final_text,
                dres.rc,
                require_anchors=self.spec.audit.defense_audit_require_anchors,
                enforce_capability_parity=self.spec.audit.defense_audit_enforce_capability_parity,
                critic_is_lighter_tier=self.defense_critic_is_lighter_tier,
                critic_model=eff_defense_cfg.model,
                executor_family=eff_exec_fam,
                critic_family=eff_defense_cfg,
                enforce_family_disjoint=self.spec.audit.defense_audit_enforce_family_disjoint,
                strict_family_attestation=self.spec.audit.defense_audit_strict_family_attestation,
                deterministic_physical_fail=phys_lock,
            )

            if self._should_record_defense_monitor(node, verdict):
                self.record_negative_control_observation(
                    nid,
                    false_exoneration=(verdict.verdict == DefenseTag.DEFECTIVE_SPEC),
                )

            ret, w_status = self._evaluate_retirement_if_applicable(node, verdict)
            eff_cal = self._effective_calibration_for_retirement()
            self.store.write_defense_audit(
                nid,
                lane.id,
                verdict,
                exec_tag=exec_tag,
                deterministic_physical_fail=phys_lock,
                backend_invoked=backend_invoked,
                raw_markdown=dres.final_text,
                elapsed_s=elapsed_s,
                calibration=eff_cal,
                retirement=ret,
                witness_verification_status=w_status,
                staged_unanchored_snapshot=staged_snapshot,
                run_dir_inside_repo_dir=run_inside_repo,
                effective_provider=dres.effective_provider if backend_invoked else None,
                effective_model=dres.effective_model if backend_invoked else None,
                failover_handoff=dres.failover_handoff if backend_invoked else None,
            )

            # Hard non-override postcondition: canonical exec beacon MUST remain completely unchanged.
            exec_tag_after = self.store.read_exec_tag(nid, allow_override=False)
            if exec_tag_after != exec_tag_before or verdict.can_override_to_proceed is not False:
                raise AssertionError(
                    f"T5-Reverse invariant violated for {nid}: exec tag changed "
                    f"{exec_tag_before!r} -> {exec_tag_after!r} or can_override_to_proceed={verdict.can_override_to_proceed!r}"
                )

            self.defense_verdicts[nid] = verdict
            self._update_telemetry_verdict(nid, DEFENSE_AUDIT_ROLE, verdict.verdict.value)
            self._emit(
                "DEFENSE_AUDIT_DONE",
                nid,
                lane=lane.id,
                verdict=verdict.verdict.value,
                defect_class=verdict.defect_class.value if verdict.defect_class else None,
                triage_route=verdict.triage_route,
                rejection_reason=verdict.rejection_reason,
                physical_invariant_locked=verdict.physical_invariant_locked,
                can_override_to_proceed=False,
                backend_invoked=backend_invoked,
                staged_unanchored_snapshot=staged_snapshot,
                run_dir_inside_repo_dir=run_inside_repo,
                elapsed_s=elapsed_s,
                **self._compact_usage_extra(dres),
            )
            return verdict
        except Exception as exc:
            return self._record_defense_exception(
                node,
                lane,
                exec_tag,
                phys_lock=phys_lock,
                exc=exc,
                backend_invoked=backend_invoked,
                staged_snapshot=staged_snapshot,
                run_dir_inside_repo_dir=run_inside_repo,
            )

    def _review_and_fix_node(self, node: NodeSpec, lane: LaneSpec) -> None:
        """Drive opt-in T5-Reverse defense audit + review -> fix -> recheck rounds to completion."""
        nid = node.id
        with self._worktree_lock:
            self._queued_or_active_reviews.add(nid)
        try:
            attempted_defense = False
            # Path 1 (preferred): Run unanchored T5-Reverse BEFORE blind review writes review.md/review.json
            # when exec already landed in KILL or ERROR.
            pre_exec_tag = self.store.read_exec_tag(nid, allow_override=True)
            if self._should_trigger_defense_audit(node, pre_exec_tag):
                assert pre_exec_tag is not None
                attempted_defense = True
                out = self._run_defense_audit(node, lane, pre_exec_tag)
                if out is None:
                    # Interrupted by STOP or DETACH — exit review cleanly so `--resume` finishes it.
                    return

            self._review_and_fix_node_core(node, lane)

            # Path 2: If a PROCEED node later failed closed into ERROR/KILL during review/fix, trigger
            # defense audit once using an unanchored snapshot excluding review/fix/recheck/confirm files.
            if not attempted_defense:
                post_exec_tag = self.store.read_exec_tag(nid, allow_override=True)
                if self._should_trigger_defense_audit(node, post_exec_tag):
                    assert post_exec_tag is not None
                    self._run_defense_audit(node, lane, post_exec_tag)
        finally:
            with self._worktree_lock:
                self._queued_or_active_reviews.discard(nid)
            self.store.notify_all()

    def _review_and_fix_node_core(self, node: NodeSpec, lane: LaneSpec) -> None:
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
                    if self.spec.concurrency.short_circuit_failed_pre_audit and not pre_audit.passed:
                        findings, has_git_violation = extract_pre_audit_short_circuit_findings(pre_audit)
                        if has_git_violation and self.spec.audit.forbid_repo_edits:
                            self._check_checkout()
                            raise DagValidationError(
                                "Unexpected checkout changes in pre_audit: "
                                + ", ".join(pre_audit.unexpected_git_changes[:5])
                            )
                        exec_json = self.store.read_json(nid)
                        exec_rc = exec_json.get("rc")
                        exec_ok = (
                            (not isinstance(exec_rc, bool))
                            and exec_rc == 0
                            and not exec_json.get("timed_out")
                            and not str(exec_json.get("forfeit_diagnosis") or "").startswith("PROVIDER_FAILED")
                        )
                        can_fix = (
                            node.fix_enabled
                            and fix_cfg is not None
                            and self.spec.concurrency.max_fix_rounds > 0
                            and exec_ok
                        )
                        if findings and can_fix:
                            self._emit_pre_audit_short_circuit_review(node, lane, pre_audit, findings)
                            continue
                    out = self._run_review(node, lane, rev_cfg, exec_tag, pre_audit)
                    if isinstance(out, str):
                        return
                elif step == ReviewStep.FIX:
                    assert fix_cfg is not None
                    if self._run_fix(node, lane, fix_cfg, fix_round) is not None:
                        return
                elif step == ReviewStep.CONFIRM:
                    assert rev_cfg is not None
                    if self._run_fresh_confirm(node, lane, rev_cfg) is not None:
                        return
                else:
                    assert rev_cfg is not None
                    if self.spec.concurrency.short_circuit_failed_pre_audit:
                        post_audit = self._saved_audit(node)
                        if not post_audit.passed:
                            findings, has_git_violation = extract_pre_audit_short_circuit_findings(post_audit)
                            if has_git_violation and self.spec.audit.forbid_repo_edits:
                                self._check_checkout()
                                raise DagValidationError(
                                    "Unexpected checkout changes in post_audit: "
                                    + ", ".join(post_audit.unexpected_git_changes[:5])
                                )
                            if findings and fix_round < self.spec.concurrency.max_fix_rounds:
                                self._emit_pre_audit_short_circuit_recheck(
                                    node, lane, fix_round, post_audit, findings
                                )
                                continue
                    if self._run_recheck(node, lane, rev_cfg, fix_round) is not None:
                        return
        except Exception as exc:
            # Close out only the step that failed, so the reducer (and fail-closed finalize) see a real outcome.
            self._emit("REVIEW_EXCEPTION", nid, lane=lane.id, step=step.value, error=repr(exc))
            if step == ReviewStep.FIX:
                self.store.write_fix(nid, FixTag.FAILED, f"Fix crashed: {exc!r}"[:180], {"lane": lane.id, "round": fix_round})
            elif step == ReviewStep.RECHECK:
                self.store.write_recheck(nid, ReviewTag.ERROR, f"Recheck crashed: {exc!r}"[:180], {"lane": lane.id, "round": fix_round})
            elif step == ReviewStep.CONFIRM:
                self.store.write_confirm(nid, ReviewTag.ERROR, f"Fresh confirm crashed: {exc!r}"[:180], {"lane": lane.id})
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
        confirm = self.store.read_confirm_tag(nid)
        if confirm is not None:
            why += f", confirm={confirm.value}"
        self.store.write_exec(nid, ExecTag.ERROR, f"{why}; was: {prev.get('summary', '')}"[:240], {**prev, "prior_tag_before_review": "PROCEED"})
        flagged = self.store.flag_downstream_invalidation(nid, ExecTag.PROCEED, ExecTag.ERROR)
        self._emit("REVIEW_UNRESOLVED_FAIL_CLOSED", nid, lane=lane.id, invalidated_downstream=flagged)

    def _sync_settled_node_tickets(self, node: NodeSpec) -> None:
        """Append a deduplicated, leak-safe `tk` note once a node's exec + review/confirm cycle settles."""
        if not (self.spec.tickets.enabled and self.spec.tickets.sync_notes and node.tickets):
            return
        nid = node.id
        try:
            exec_tag = self.store.read_exec_tag(nid, allow_override=True)
            if exec_tag not in {ExecTag.PROCEED, ExecTag.KILL, ExecTag.ERROR}:
                return
            if not self._review_settled(nid):
                return
            rev_tag = self.store.read_review_tag(nid)
            rck_tag = self.store.read_recheck_tag(nid)
            cfm_tag = self.store.read_confirm_tag(nid)
            fix_tag = self.store.read_fix_tag(nid)
            eff_rev = rck_tag if rck_tag is not None else rev_tag
            exec_data = self.store.read_json(nid)
            # Only report unresolved findings from the active failing stage (never stale round-1 findings after PASS recheck).
            stage_data: dict[str, Any] = {}
            if cfm_tag in {ReviewTag.NEEDS_FIX, ReviewTag.ERROR}:
                stage_data = self.store.read_json(f"{nid}.confirm")
            elif rck_tag in {ReviewTag.NEEDS_FIX, ReviewTag.ERROR}:
                stage_data = self.store.read_json(f"{nid}.recheck")
            elif rck_tag is None and rev_tag in {ReviewTag.NEEDS_FIX, ReviewTag.ERROR}:
                effective_recheck = self.spec.concurrency.recheck_after_fix or self.store.is_review_short_circuited(nid)
                if not (fix_tag == FixTag.FIXED and not effective_recheck):
                    stage_data = self.store.read_json(f"{nid}.review")
            p0 = list(stage_data.get("p0_blockers") or ()) + list(stage_data.get("critical_errors") or ())
            p1 = list(stage_data.get("p1_findings") or ()) + list(stage_data.get("major_gaps") or ())
            self.ticket_sync.on_node_settled(
                run_id=self.store.run_id,
                node_id=nid,
                ticket_ids=node.tickets,
                exec_tag=exec_tag,
                review_tag=eff_rev,
                confirm_tag=cfm_tag,
                summary=str(exec_data.get("summary") or ""),
                revision=int(exec_data.get("revision") or 0),
                ticket_note=str(exec_data.get("ticket_note") or ""),
                p0_blockers=p0,
                p1_findings=p1,
            )
        except Exception as exc:
            self._emit("TK_ERROR", nid, op="note", error=repr(exc)[:180])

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
                self._sync_settled_node_tickets(item)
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
            sj = self.store.read_json(f"{nid}.steal")
            continued = bool(
                self.store.read_steal_tag(nid) in {StealTag.PAUSED, StealTag.WAITING_HW}
                and (sj.get("paused_mid_turn") or sj.get("waiting_hw"))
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
                on_waiting_hw=lambda jobs, sid, cycle: self.store.write_steal(
                    nid,
                    StealTag.WAITING_HW,
                    f"Waiting on fast-worker ({', '.join(j['job_id'] for j in jobs)[:60]})",
                    {"lane": lane.id, "waiting_hw": True, "session_id": sid, "hw_jobs": [j["job_id"] for j in jobs], "park_cycle": cycle},
                ),
                has_terminal_output=lambda: (steal_dir / "steal.json").is_file(),
                log_file=steal_dir / "steal.log",
                timeout_s=steal_cfg.timeout_s,
                continued=continued,
            )
            if isinstance(sres, str):
                return
            if sres.final_text:
                atomic_write_text(steal_dir / "steal_reply.md", sres.final_text.strip() + "\n")
            self._check_checkout()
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
                    **({"effective_provider": sres.effective_provider} if sres.effective_provider else {}),
                    **({"effective_model": sres.effective_model} if sres.effective_model else {}),
                    **({"failover_handoff": sres.failover_handoff} if sres.failover_handoff else {}),
                    "juice": len(sv.juice),
                    "rind": len(sv.rind),
                    "proposed_tickets": len(sv.proposed_tickets),
                    "created_tickets": list(sv.created_tickets),
                    "registry_writebacks": len(sv.registry_writebacks),
                },
            )
            self._update_telemetry_verdict(nid, "steal", sv.verdict.value)
            self._emit("STEAL_DONE", nid, lane=lane.id, tag=sv.verdict.value, juice=len(sv.juice), elapsed_s=sres.elapsed_s, **self._compact_usage_extra(sres))
            if sv.verdict == StealTag.HARVESTED and node.tickets and self.spec.tickets.enabled:
                juice_titles = [
                    (j.get("title", "") if isinstance(j, dict) else str(j))
                    for j in sv.juice
                ]
                self.ticket_sync.on_steal_settled(
                    run_id=self.store.run_id,
                    node_id=nid,
                    ticket_ids=node.tickets,
                    steal_summary=sv.summary,
                    juice_titles=[t for t in juice_titles if t],
                    created_tickets=sv.created_tickets,
                )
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
            for nid in lane.nodes:
                self._release_worktree_exec(self._node_map[nid])
            rev_q.put(None)
            self._emit("LANE_EXEC_DONE", lane.id)

    def _exec_lane_nodes(self, lane: LaneSpec, rev_q: queue.Queue[NodeSpec | None], *, resume: bool) -> None:
        exec_cfg = self.spec.effective_executor(lane)
        self._emit("LANE_START", lane.id, name=lane.name, nodes=list(lane.nodes), skills=list(lane.skill_names))
        for nid in lane.nodes:
            node = self._node_map[nid]
            if resume and nid in self._settled_at_pass_start:
                continue  # pre-enqueued onto rev_q at pass start so rev-{lane.id} never blocks on earlier nodes
            outcome = self._exec_node(node, lane, exec_cfg, rev_q)
            if outcome == DETACH:
                return

    def _exec_node(self, node: NodeSpec, lane: LaneSpec, exec_cfg: RoleConfig, rev_q: queue.Queue[NodeSpec | None]) -> str | None:
        try:
            while True:
                out = self._exec_node_once(node, lane, exec_cfg, rev_q)
                if out != REEVALUATE:
                    return out
                self._emit("EXEC_REEVALUATE", node.id, lane=lane.id, reason="dependency, plan or override changed")
        finally:
            self._release_worktree_exec(node)

    def _exec_node_once(
        self, node: NodeSpec, lane: LaneSpec, exec_cfg: RoleConfig, rev_q: queue.Queue[NodeSpec | None]
    ) -> str | None:
        nid = node.id
        node_dir = self.spec.run_dir / nid
        # Wait on explicit deps, review gates, same-worktree review/exec serialization, and pipelined mini-plan.
        logged_wt_wait = False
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
            if decision == ReadyDecision.WAIT and (
                any(t not in TERMINAL_EXEC_TAGS for t in dep_tags.values())
                or (node.plan_enabled and node.wait_plan_before_exec and not self._plan_done(node))
            ):
                # Never hold a worktree claim while waiting on an unsettled upstream exec or incomplete blocking plan
                # (prevents AB-BA deadlocks when an override is cleared or a peer sharing the worktree must run first).
                self._release_worktree_exec(node)
            if decision != ReadyDecision.WAIT and not self._inputs_being_fixed(node.all_deps):
                wt_blockers = self._same_worktree_review_blockers(node) if decision == ReadyDecision.RUN else []
                if not wt_blockers:
                    break
                if not logged_wt_wait:
                    logged_wt_wait = True
                    self._emit(
                        "WORKTREE_SERIALIZE_WAIT",
                        nid,
                        lane=lane.id,
                        blocking_nodes=wt_blockers,
                        worktree=redact_home_paths(str(self._node_worktree(node) or self.spec.repo_dir)),
                    )
            self.store.wait_for_change(self.poll_interval_s)

        dep_str_map = {d: (t.value if t else "MISSING") for d, t in dep_tags.items()}
        if decision == ReadyDecision.STOP:
            raw_tag = self.store.read_exec_tag(nid, allow_override=False)
            prev = self.store.read_json(nid)
            mid = raw_tag == ExecTag.PAUSED and bool(prev.get("paused_mid_turn"))
            iwip = (
                bool(prev.get("interrupted_wip"))
                or raw_tag in {ExecTag.RUNNING, ExecTag.WAITING_HW}
                or bool(prev.get("waiting_hw"))
                or bool(prev.get("pending_audit"))
            )
            payload: dict[str, Any] = {"lane": lane.id, "paused_mid_turn": mid, "session_id": prev.get("session_id") if mid else None}
            if iwip:
                payload["interrupted_wip"] = True
            self.store.write_exec(nid, ExecTag.STOPPED, "Stopped" + (" (mid-turn checkpoint kept)" if mid else " before start"), payload)
            self._enqueue_review(rev_q, node)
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
            self._enqueue_review(rev_q, node)
            return None
        if decision == ReadyDecision.SKIP_UPSTREAM_KILL:
            bad = [f"{d}={dep_str_map.get(d)}" for d in node.hard_deps if dep_tags.get(d) != ExecTag.PROCEED]
            reason = f"Hard dep(s) not PROCEED: {', '.join(bad)}"
            self.store.write_exec(nid, ExecTag.SKIPPED_UPSTREAM_KILL, reason, {"lane": lane.id, "dep_tags": dep_str_map})
            self._emit("NODE_SKIPPED", nid, lane=lane.id, reason=reason)
            self._enqueue_review(rev_q, node)
            return None
        if node.wait_plan_before_exec and self._plan_stale(node):
            self._release_worktree_exec(node)
            self._emit("PLAN_STALE", nid, lane=lane.id)
            return self._plan_node(node, lane) or REEVALUATE
        if decision == ReadyDecision.ABORT_BY_PLAN:
            pj = self.store.read_json(f"{nid}.plan")
            reason = f"Mini-planner ABORT: {pj.get('abort_reason') or pj.get('summary') or 'aborted'}"
            self.store.write_exec(nid, ExecTag.KILL, reason[:180], {"lane": lane.id, "aborted_by_plan": True})
            self._archive_rollback_guidance(node_dir)
            why = "Mini-planner ABORT; node never ran"
            self.store.write_review(nid, ReviewTag.SKIPPED, why, {"lane": lane.id})
            self.store.write_fix(nid, FixTag.SKIPPED, why, {"lane": lane.id})
            self._emit("NODE_ABORTED_BY_PLAN", nid, lane=lane.id, reason=reason)
            self._enqueue_review(rev_q, node)
            return None

        eff_cfg = (
            RoleConfig(provider=ProviderKind.COMMAND, timeout_s=node.timeout_s, max_retries=exec_cfg.max_retries)
            if node.command
            else exec_cfg
        )
        role_lane = lane_for_role(lane, exec_cfg)
        session_key = lane.exec_session_key(nid)
        prev = self.store.read_json(nid)
        cur_exec_raw = self.store.read_exec_tag(nid, allow_override=False)
        had_interrupted_wip = bool(
            prev.get("interrupted_wip")
            or cur_exec_raw in {ExecTag.RUNNING, ExecTag.WAITING_HW}
            or prev.get("paused_mid_turn")
            or prev.get("waiting_hw")
            or prev.get("pending_audit")
        )
        continued = bool(
            cur_exec_raw in {ExecTag.PAUSED, ExecTag.WAITING_HW}
            and (prev.get("paused_mid_turn") or prev.get("waiting_hw"))
        )
        if not continued and not prev.get("pending_audit"):
            # A new attempt invalidates every follow-up of the previous one (e.g. a node revived after a skip).
            self.store.reset_followups(self.spec, node, keep_paused=False)
            ready_extra: dict[str, Any] = {"lane": lane.id, "dep_tags": dep_str_map}
            if had_interrupted_wip:
                ready_extra["interrupted_wip"] = True
            self.store.write_exec(nid, ExecTag.READY, f"Deps ready; awaiting exec slot ({lane.id})", ready_extra)
        started = prev.get("started_at") or utc_now_iso()

        is_holdout_node = self._holdout_vault is not None and self._is_holdout_scoring_node(node)
        req_holdout_queries = self._required_holdout_queries(node, dep_tags) if is_holdout_node else 1
        pre_recorded_count = 0
        holdout_reserved = False
        if is_holdout_node:
            from .tournament import ReuseBudgetExhaustedError

            try:
                with self._holdout_lock:
                    pre_recorded_count = self._holdout_node_recorded_count.get(nid, 0)
                    self.enforce_holdout_budget(
                        nid,
                        stage="pre_scoring",
                        required_queries=req_holdout_queries,
                        reserve=True,
                    )
                    holdout_reserved = True
            except (ReuseBudgetExhaustedError, ValueError, OSError) as exc:
                reason = f"Holdout REUSE hard-halt: {exc}"[:240]
                self.store.write_exec(
                    nid,
                    ExecTag.ERROR,
                    reason,
                    {"lane": lane.id, "dep_tags": dep_str_map, "holdout_budget_exhausted": True},
                )
                why = "Holdout REUSE budget exhausted; node did not score"
                self.store.write_review(nid, ReviewTag.SKIPPED, why, {"lane": lane.id})
                self.store.write_fix(nid, FixTag.SKIPPED, why, {"lane": lane.id})
                self.store.write_steal(nid, StealTag.SKIPPED, why, {"lane": lane.id})
                self._enqueue_review(rev_q, node)
                return None

        dirty_wt_notice = ""
        dirty_notice_checked = False

        def prompts(cont: bool) -> tuple[str, str]:
            nonlocal dirty_wt_notice, dirty_notice_checked
            # Computed after `on_start` has committed and claimed `wt` (outside `store.transaction()`).
            if not cont and not dirty_notice_checked:
                dirty_notice_checked = True
                dirty_wt_notice = self._build_dirty_worktree_notice_for_node(node)
            # Composed after the mini-plan lands so mini_plan.md is injected only when READY.
            plan_ready = self.store.read_plan_tag(nid) == PlanTag.READY and not self._plan_stale(node)
            cold = build_exec_prompt(self.spec, role_lane, node, is_warm=False, dep_tags=dep_str_map, plan_ready=plan_ready)
            warm = (
                build_continuation_prompt(self.spec, lane, node, role="exec")
                if cont
                else build_exec_prompt(self.spec, role_lane, node, is_warm=True, dep_tags=dep_str_map, plan_ready=plan_ready)
            )
            if dirty_wt_notice and not cont:
                cold = f"{dirty_wt_notice}\n---\n\n{cold}"
                warm = f"{dirty_wt_notice}\n---\n\n{warm}"
            return cold, warm

        def on_start(cont: bool) -> None:
            nonlocal started, had_interrupted_wip
            had_interrupted_wip = True
            self._claim_worktree_exec(node)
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
                forget_fn = getattr(self.backend, "forget_session", None)
                if callable(forget_fn):
                    forget_fn(eff_cfg.provider, lane.id, session_key)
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

        def on_waiting_hw(jobs: list[dict[str, Any]], sid: str | None, cycle: int) -> None:
            ids_str = ", ".join(j["job_id"] for j in jobs)
            self.store.write_exec(
                nid,
                ExecTag.WAITING_HW,
                f"Waiting on fast-worker: {ids_str[:65]}",
                {
                    "lane": lane.id,
                    "started_at": started,
                    "parked_at": utc_now_iso(),
                    "waiting_hw": True,
                    "session_id": sid,
                    "hw_jobs": [j["job_id"] for j in jobs],
                    "park_cycle": cycle,
                    "dep_tags": dep_str_map,
                },
            )

        try:
            eres = self._invoke_pausable(
                node=node,
                lane=lane,
                role="exec",
                role_config=eff_cfg,
                sem=self._exec_sem,
                prompts=prompts,
                on_hold=lambda: self.store.write_exec(
                    nid,
                    ExecTag.PAUSED,
                    f"Paused before exec ({lane.id})",
                    {"lane": lane.id, "dep_tags": dep_str_map, **({"interrupted_wip": True} if had_interrupted_wip else {})},
                ),
                on_start=on_start,
                on_paused=on_paused,
                on_waiting_hw=on_waiting_hw,
                has_terminal_output=lambda: (node_dir / "verdict.json").is_file(),
                log_file=node_dir / "exec.log",
                timeout_s=node.timeout_s,
                continued=continued,
                session_role_key=session_key,
                command=node.command,
                # Clearing an override can reopen a review even if every dependency tag is unchanged.
                precheck=lambda: not self.store.has_override(nid)
                and all(self._review_gate(node).values())
                and not self._same_worktree_review_blockers(node)
                and not self._inputs_being_fixed(node.all_deps)
                and all(self.store.read_exec_tag(d) == dep_tags[d] for d in node.all_deps)
                and not (node.wait_plan_before_exec and self._plan_stale(node)),
            )
            if eres == REEVALUATE:
                self._release_worktree_exec(node)
                return REEVALUATE
            if eres == DETACH:
                return DETACH
            if eres == STOP:
                raw_tag = self.store.read_exec_tag(nid, allow_override=False)
                prev = self.store.read_json(nid)
                mid_turn = raw_tag == ExecTag.PAUSED and bool(prev.get("paused_mid_turn"))
                iwip = (
                    bool(prev.get("interrupted_wip"))
                    or had_interrupted_wip
                    or raw_tag in {ExecTag.RUNNING, ExecTag.WAITING_HW}
                    or bool(prev.get("waiting_hw"))
                    or bool(prev.get("pending_audit"))
                )
                payload = {"lane": lane.id, "paused_mid_turn": bool(mid_turn), "session_id": prev.get("session_id")}
                if iwip:
                    payload["interrupted_wip"] = True
                self.store.write_exec(nid, ExecTag.STOPPED, "Stopped" + (" mid-turn (resume continues the session)" if mid_turn else " before start"), payload)
                self._enqueue_review(rev_q, node)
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
            holdout_exhausted_post = False
            if is_holdout_node and self._holdout_vault is not None:
                from .tournament import ReuseBudgetExhaustedError

                try:
                    with self._holdout_lock:
                        # Re-verify vault integrity post-scoring to catch mid-scoring tampering.
                        self._holdout_vault.verify_integrity()
                        already_recorded = self._holdout_node_recorded_count.get(nid, 0) > pre_recorded_count
                        if verdict.tag in {ExecTag.PROCEED, ExecTag.KILL} and not already_recorded:
                            self.record_holdout_query(
                                nid,
                                promoted=(verdict.tag == ExecTag.PROCEED),
                                delta_queries=req_holdout_queries,
                                note=f"node:{nid}:{verdict.tag.value}",
                            )
                            holdout_reserved = False
                        else:
                            self._holdout_reservations.pop(nid, None)
                            holdout_reserved = False
                except (ReuseBudgetExhaustedError, ValueError, OSError) as exc:
                    holdout_exhausted_post = True
                    if not isinstance(exc, ReuseBudgetExhaustedError):
                        self._emit("HOLDOUT_VAULT_ERROR", nid, stage="post_scoring", error=redact_home_paths(str(exc))[:240])
                        self._persist_holdout_integrity_failure(exc)
                    if self.spec.holdout_vault is None or self.spec.holdout_vault.fail_closed:
                        verdict = replace(
                            verdict,
                            tag=ExecTag.ERROR,
                            summary=f"Holdout REUSE budget exhausted: {exc}"[:240],
                            hard_invariants_ok=False,
                        )
        finally:
            if holdout_reserved:
                with self._holdout_lock:
                    self._holdout_reservations.pop(nid, None)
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
                **({"effective_provider": eres.effective_provider} if eres.effective_provider else {}),
                **({"effective_model": eres.effective_model} if eres.effective_model else {}),
                **({"failover_handoff": eres.failover_handoff} if eres.failover_handoff else {}),
                "hard_invariants_ok": verdict.hard_invariants_ok,
                "negative_controls_passed": verdict.negative_controls_passed,
                "metrics": verdict.metrics,
                "kill_reason": verdict.kill_reason,
                "forfeit_diagnosis": verdict.forfeit_diagnosis,
                "ticket_note": verdict.ticket_note,
                "ticket_updates_suggested": list(verdict.ticket_updates_suggested),
                "pre_audit_passed": pre_audit.passed,
                "audit": pre_audit.to_dict(),
                "receipt_path": str(node_dir / "receipt.json"),
                **({"holdout_budget_exhausted": True} if holdout_exhausted_post else {}),
            },
        )
        self._archive_rollback_guidance(node_dir)
        self._update_telemetry_verdict(nid, "exec", verdict.tag.value)
        self._emit("EXEC_DONE", nid, lane=lane.id, tag=verdict.tag.value, elapsed_s=eres.elapsed_s, hard_ok=verdict.hard_invariants_ok, **self._compact_usage_extra(eres))
        self._enqueue_review(rev_q, node)
        return None

    # ------------------------------------------------------------------ run

    def _finish_audit(
        self,
        node: NodeSpec,
        result: ProviderResult,
        *,
        fix_round: int = 0,
        fix_inputs: str | None = None,
        refuted_tampered: bool = False,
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
                extra: dict[str, Any] = {"round": fix_round, "refuted_tampered": refuted_tampered}
                if fix_inputs is not None:
                    extra["fix_inputs"] = fix_inputs
                for k in (
                    "fix_kind",
                    "semantic_fix_round",
                    "det_fix_round",
                    "reset_cycle",
                    "clean_slate_reset",
                    "clean_slate_reset_emitted",
                    "session",
                    "archived_session_id",
                    "review_short_circuited",
                ):
                    if k in state:
                        extra[k] = state[k]
                self.store.write_fix(node.id, FixTag.PAUSED, message, {**data, **extra})
            else:
                data["started_at"] = state.get("started_at")
                self.store.write_exec(node.id, ExecTag.PAUSED, message, data)
            action = self._wait_while_paused(node.lane, node.id, on_enter_pause=lambda: None)
            if action != "CONTINUE":
                return action

    def _validate_evidence(self) -> None:
        for node in self.spec.nodes:
            if self.store.read_fix_tag(node.id) in {FixTag.PAUSED, FixTag.RUNNING, FixTag.WAITING_HW}:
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
            "run_id": self.store.run_id,
            "provider": result.effective_provider or cfg.provider.value,
            "model": result.effective_model or cfg.model,
            "session_id": sid,
            "briefing": result.final_text.strip()[:4000],
        })
        self.store.survey_parent = sid
        self._update_telemetry_verdict(".survey", "survey", "DONE")
        self._emit("SURVEY_DONE", "ALL", elapsed_s=result.elapsed_s, **self._compact_usage_extra(result))
        return True

    def _run_pass(self, *, resume: bool) -> None:
        """One pass of every lane's planner, executor, review, and steal workers until all of them finish.

        What counts as already done is fixed when the pass starts; nodes revived mid-pass wait for the next pass,
        whose `initialize` resets their plan and follow-up beacons.
        """
        self._settled_at_pass_start = frozenset(n.id for n in self.spec.nodes if self.store.is_settled(n.id))
        with self._worktree_lock:
            self._active_worktree_execs.clear()
            self._queued_or_active_reviews.clear()
        preclaimed_any_wts: set[Path] = set()
        preclaimed_explicit_wts: set[Path] = set()
        threads: list[threading.Thread] = []
        for lane in self.spec.lanes:
            if self.spec.uses_survey(lane):
                lane = replace(lane, fork_from=self.store.survey_parent)
            rq: queue.Queue[NodeSpec | None] = queue.Queue()
            sq: queue.Queue[NodeSpec | None] = queue.Queue()
            if resume:
                # Pre-enqueue settled nodes before starting workers so rev-{lane.id} can settle
                # pending reviews/defense-audits without waiting on earlier rolled-back/revived nodes.
                for nid in lane.nodes:
                    if nid in self._settled_at_pass_start:
                        self._enqueue_review(rq, self._node_map[nid])
                # Pre-claim in-flight unsettled WIP owners BEFORE threads start so peer lanes cannot clobber
                # uncommitted WIP or mutate files during retry cooldown / WAITING_HW / PAUSED. Explicit worktree
                # owners remain strictly 1-per-worktree; co-running implicit `repo_dir` owners may co-pre-claim
                # (deadlock-free since implicit peers skip each other) to block any explicit `worktree=repo_dir` peer.
                for nid in lane.nodes:
                    if nid in self._settled_at_pass_start:
                        continue
                    first_node = self._node_map[nid]
                    eff_wt = self._effective_wip_worktree(first_node)
                    is_explicit_wt = self._node_worktree(first_node) is not None
                    wt_conflict = (
                        (eff_wt in preclaimed_any_wts)
                        if is_explicit_wt
                        else (eff_wt in preclaimed_explicit_wts)
                    )
                    plan_blocks = bool(first_node.plan_enabled and first_node.wait_plan_before_exec)
                    blocking_deps = first_node.all_deps + (first_node.plan_after if plan_blocks else ())
                    if (
                        eff_wt is not None
                        and not wt_conflict
                        and not self.store.has_override(nid)
                        and all(d in self._settled_at_pass_start or self.store.has_override(d) for d in blocking_deps)
                        and not (plan_blocks and (not self._plan_done(first_node) or self._plan_stale(first_node)))
                        and (nid in self._pre_init_inflight_wip or self._has_inflight_worktree_wip(first_node))
                    ):
                        self._claim_worktree_exec(first_node)
                        preclaimed_any_wts.add(eff_wt)
                        if is_explicit_wt:
                            preclaimed_explicit_wts.add(eff_wt)
                    break
            threads += [
                threading.Thread(target=self._plan_lane_worker, args=(lane,), kwargs={"resume": resume}, name=f"plan-{lane.id}"),
                threading.Thread(target=self._review_lane_worker, args=(lane, rq, sq), name=f"rev-{lane.id}"),
                threading.Thread(target=self._steal_lane_worker, args=(lane, sq), name=f"steal-{lane.id}"),
                threading.Thread(target=self._exec_lane_worker, args=(lane, rq), kwargs={"resume": resume}, name=f"exec-{lane.id}"),
            ]
        # Pre-init crash snapshot applies only to the initial resumed pass (not revived passes).
        self._pre_init_inflight_wip = frozenset()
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
            self._cleanup_failed_reason = ""
            try:
                self.tracker.watch(self.spec.run_dir / ".processes")
            except (ValueError, RuntimeError, OSError) as exc:
                raise DagValidationError(f"Cannot confirm prior process cleanup: {exc}") from exc
            resume_skill_drift: list[dict[str, Any]] = []
            if resume:
                saved = self.store.validate_resume(self.spec, self._backend_mode)
                resume_skill_drift = self.store.detect_skill_drift(self.spec, saved)
                self.store.run_id = saved["run_id"]
                if self.spec.hw_park.enabled:
                    keep_hw = self._parked_hw_owners(saved["run_id"])
                    self._reconcile("Resuming interrupted run", exclude_owners=keep_hw)
                else:
                    abandoned_hw = self._parked_hw_owners(saved["run_id"])
                    self._reconcile("Resuming interrupted run", extra_owners=abandoned_hw)
                    self._clear_all_hw_wait_files(saved["run_id"])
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
            self._pre_init_inflight_wip = (
                frozenset(n.id for n in self.spec.nodes if self._has_inflight_worktree_wip(n))
                if resume
                else frozenset()
            )
            self.store.run_active = True
            self.store.initialize(self.spec, resume=resume, mode=self._backend_mode)
            self._init_telemetry()
            if resume:
                self.failover.load()
                self.store.clear_stop()
                self.store.clear_pause(lane_id=resume_lane)
                (self.store.beacons_dir / "PAUSE_DETACH").unlink(missing_ok=True)
            if self.spec.audit.forbid_repo_edits:
                # Captured once per run directory: a resume must not forgive edits made before the interruption.
                if self._git_baseline is None:
                    self._git_baseline = capture_git_baseline(self.spec.repo_dir)
                    save_git_baseline(bpath, self._git_baseline)
            self._init_and_check_holdout_vault()
            self._emit(
                "DAG_INIT",
                "ALL",
                name=self.spec.name,
                n_nodes=len(self.spec.nodes),
                n_lanes=len(self.spec.lanes),
                resume=resume,
                loopback_proxy=bool(detect_loopback_proxy()),
            )
            if resume and resume_skill_drift:
                self._emit(
                    "SKILL_DRIFT_DETECTED",
                    "ALL",
                    count=len(resume_skill_drift),
                    files=[
                        {
                            "path": redact_home_paths(str(d["path"])),
                            "status": d["status"],
                            "before": d["before"][:12] if isinstance(d.get("before"), str) else None,
                            "after": d["after"][:12] if isinstance(d.get("after"), str) else None,
                        }
                        for d in resume_skill_drift
                    ],
                    note="Advisory SKILL.md content changed since launch; resume allowed (immutable task inputs unchanged).",
                )

            self.watchdog.start()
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
                keep_hw = self._parked_hw_owners() if (self._detaching() and not self.store.stop_requested()) else None
                self._reconcile("Run finished or interrupted", exclude_owners=keep_hw)
            except DagValidationError:
                pass  # already logged and included in the result
            return self._summary(t0)
        finally:
            self.watchdog.stop()
            for sig, handler in previous_handlers:
                signal.signal(sig, handler)
            self.store.release_runner_lock(lock)

    def _summary(self, t0: float) -> RunSummary:
        checks_ran = not self.store.stop_requested() and not self._detaching()
        if checks_ran:
            try:
                self._validate_evidence()
                self._check_checkout()
            except DagValidationError as exc:
                self._emit("EVIDENCE_CHANGED", "ALL", error=str(exc))
                self._cleanup_failed = True
                self._cleanup_failed_reason = redact_home_paths(str(exc))[:240]
            if self.store.has_cleanup_pending() and not self._cleanup_failed:
                self._cleanup_failed = True
                self._cleanup_failed_reason = "Pending fast-worker cleanup sentinel present"
        if self.store.beacons_dir.is_dir():
            if self._cleanup_failed:
                try:
                    self.store.save_run_integrity(
                        cleanup_failed=True,
                        reason=self._cleanup_failed_reason or "Evidence, checkout, or worker cleanup check failed",
                        run_id=self.store.run_id,
                    )
                except (OSError, DagValidationError):
                    pass
            elif checks_ran and not self.store.has_cleanup_pending():
                try:
                    self.store.clear_run_integrity()
                except DagValidationError as exc:
                    self._cleanup_failed = True
                    self._cleanup_failed_reason = redact_home_paths(str(exc))[:240]
                except OSError:
                    pass
        self.store.render_status_md()
        self._write_steal_index()
        elapsed = round(time.monotonic() - t0, 2)
        rows = self.store.snapshot_rows()
        counts: dict[str, dict[str, int]] = {k: {} for k in ("exec", "review", "plan", "steal", "defense")}
        for r in rows:
            for key, bucket in counts.items():
                val = r.get(key) or "-"
                bucket[val] = bucket.get(val, 0) + 1
        stopped = self.store.stop_requested() or counts["exec"].get(ExecTag.STOPPED.value, 0) > 0
        paused_out = not stopped and (
            self._detaching()
            or any(
                r.get(col) in {"PAUSED", "WAITING_HW"}
                for r in rows
                for col in ("plan", "exec", "review", "fix", "recheck", "confirm", "steal")
            )
        )
        unfinished = [
            r["id"]
            for r in rows
            if r["exec"] not in {t.value for t in TERMINAL_EXEC_TAGS} and r["exec"] not in {"PAUSED", "WAITING_HW"}
        ]
        if unfinished and not stopped and not paused_out:
            self._emit("DAG_INCOMPLETE", "ALL", unfinished=unfinished)
        holdout_status: dict[str, Any] | None = None
        holdout_integrity_failed = False
        if self._holdout_vault is not None:
            try:
                self._holdout_vault.verify_integrity()
                holdout_status = self.refresh_holdout_status()
            except (ValueError, OSError) as exc:
                holdout_integrity_failed = True
                self._emit("HOLDOUT_VAULT_ERROR", "ALL", stage="summary", error=redact_home_paths(str(exc))[:240])
                holdout_status = self._persist_holdout_integrity_failure(exc)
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
            and not holdout_integrity_failed
        )
        invalidated_set = set(invalidated_nodes)
        trustworthy_proceeds = [
            r["id"]
            for r in rows
            if r["exec"] == ExecTag.PROCEED.value
            and r["id"] not in invalidated_set
            and not self._review_unresolved(r["id"])
        ]
        if stopped:
            stop_status = StopStatus.STOPPED
            deliverability = Deliverability.WITHHELD
        elif paused_out:
            stop_status = StopStatus.PAUSED
            deliverability = Deliverability.WITHHELD
        elif ok:
            stop_status = StopStatus.LOCAL_CONVERGENCE
            deliverability = (
                Deliverability.CONVERGED if trustworthy_proceeds else Deliverability.INCUMBENT_FALLBACK
            )
        else:
            stop_status = StopStatus.BOUNDED_STOP
            deliverability = (
                Deliverability.QUALIFIED_PARTIAL
                if (not self._cleanup_failed and not holdout_integrity_failed and bool(trustworthy_proceeds))
                else Deliverability.WITHHELD
            )
        if (
            self.spec.tickets.enabled
            and self.spec.tickets.auto_close
            and not stopped
            and not paused_out
            and not unfinished
            and not self._cleanup_failed
            and not holdout_integrity_failed
        ):
            ticket_outcomes: dict[str, list[dict[str, Any]]] = {}
            for node in self.spec.nodes:
                if not node.tickets:
                    continue
                nid = node.id
                et = self.store.read_exec_tag(nid, allow_override=False)
                ed = self.store.read_json(nid)
                rev_tag = self.store.read_review_tag(nid)
                rck_tag = self.store.read_recheck_tag(nid)
                fix_tag = self.store.read_fix_tag(nid)
                final_rev = rck_tag if rck_tag is not None else rev_tag
                ct = self.store.read_confirm_tag(nid)
                lane_obj = self._lane_map[node.lane]
                review_req = bool(node.review_enabled and self.spec.effective_reviewer(lane_obj) is not None)
                effective_recheck = (
                    self.spec.concurrency.recheck_after_fix or self.store.is_review_short_circuited(nid)
                )
                review_passed = (
                    not review_req
                    or final_rev in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}
                    or (
                        rck_tag is None
                        and rev_tag == ReviewTag.NEEDS_FIX
                        and fix_tag == FixTag.FIXED
                        and not effective_recheck
                    )
                )
                outcome = {
                    "node_id": nid,
                    "exec_tag": et,
                    "has_override": self.store.has_override(nid),
                    "hard_invariants_ok": ed.get("hard_invariants_ok"),
                    "negative_controls_passed": ed.get("negative_controls_passed"),
                    "pre_audit_passed": ed.get("pre_audit_passed"),
                    "invalidated": (nid in invalidated_set) or bool(ed.get("upstream_invalidated_by")),
                    "review_settled": self._review_settled(nid),
                    "review_required": review_req,
                    "review_passed": review_passed,
                    "final_review_tag": final_rev,
                    "confirm_required": self._needs_fresh_confirm(node),
                    "confirm_tag": ct,
                }
                for tid in node.tickets:
                    ticket_outcomes.setdefault(tid, []).append(outcome)
            try:
                self.ticket_sync.on_dag_complete(run_id=self.store.run_id, ticket_outcomes=ticket_outcomes)
            except Exception as exc:
                self._emit("TK_ERROR", "ALL", op="close", error=repr(exc)[:180])
        provenance = compute_provenance(self.spec)
        failover_snap = self.failover.snapshot()
        self.store.render_state_md(
            stop_status=stop_status.value,
            deliverability=deliverability.value,
            provenance=provenance,
            holdout_tallies=self._holdout_tallies_from_status(holdout_status),
        )
        self._emit(
            "DAG_COMPLETE",
            "ALL",
            elapsed_s=elapsed,
            exec_counts=counts["exec"],
            defense_counts=counts["defense"],
            failover_count=failover_snap.get("failover_count", 0),
            paused=paused_out,
            stopped=stopped,
            invalidated_nodes=list(invalidated_nodes),
            stop_status=stop_status.value,
            deliverability=deliverability.value,
            ok=ok,
            **({"holdout_status": holdout_status} if holdout_status is not None else {}),
        )
        if self._telemetry is not None:
            try:
                self._telemetry.finalize(wall_s=elapsed, exec_counts=counts["exec"])
            except Exception:
                pass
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
            stop_status=stop_status,
            deliverability=deliverability,
            provenance=provenance,
            defense_counts=counts["defense"],
            failover=failover_snap,
            holdout_status=holdout_status,
        )
