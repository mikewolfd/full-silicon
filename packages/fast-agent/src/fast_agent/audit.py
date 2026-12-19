"""Host-side deterministic pre-audit and fail-closed verdict enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import tempfile
from typing import Any, Callable, Iterable

from .beacons import atomic_write_text, utc_now_iso, write_node_report
from .evidence import archive_outputs, digest, evidence_files, file_hash
from .providers import ProcessTracker, _run_subprocess_in_group
from .models import (
    AuditPolicy,
    ExecTag,
    FixTag,
    FixVerdict,
    NodeSpec,
    PlanTag,
    PlanVerdict,
    ReviewTag,
    ReviewVerdict,
    StealTag,
    StealVerdict,
    Verdict,
)

BEACON_TAG_RE = re.compile(r"BEACON_TAG=(PROCEED|KILL|ERROR)\b")


@dataclass(frozen=True)
class PreAuditResult:
    """Deterministic host checks that an executor cannot self-certify or forge."""

    node_id: str
    files_present: tuple[str, ...]
    missing_artifacts: tuple[str, ...]
    python_syntax_errors: tuple[str, ...]
    unexpected_git_changes: tuple[str, ...]
    verify_cmd_rc: int | None
    verify_cmd_tail: str
    passed: bool
    checked_at: str
    evidence_digest: str = ""
    interrupted: bool = False
    verifier_outputs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "files_present": list(self.files_present),
            "missing_artifacts": list(self.missing_artifacts),
            "python_syntax_errors": list(self.python_syntax_errors),
            "unexpected_git_changes": list(self.unexpected_git_changes),
            "verify_cmd_rc": self.verify_cmd_rc,
            "verify_cmd_tail": self.verify_cmd_tail,
            "passed": self.passed,
            "checked_at": self.checked_at,
            "evidence_digest": self.evidence_digest,
            "interrupted": self.interrupted,
            "verifier_outputs": self.verifier_outputs,
        }


@dataclass(frozen=True)
class GitBaseline:
    """Working-tree state captured when a runner starts, so pre-existing uncommitted work is never blamed on agents."""

    root: Path | None
    entries: dict[str, str]  # repo-relative path -> index metadata and working file fingerprint
    error: str | None = None
    head: str | None = None


def save_git_baseline(path: Path, baseline: GitBaseline) -> None:
    payload = {"root": str(baseline.root) if baseline.root else None, "entries": baseline.entries, "error": baseline.error, "head": baseline.head}
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_git_baseline(path: Path) -> GitBaseline | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return GitBaseline(
            root=Path(raw["root"]) if raw.get("root") else None,
            entries={str(k): str(v) for k, v in (raw.get("entries") or {}).items()},
            error=raw.get("error"), head=raw.get("head"),
        )
    except (OSError, ValueError, KeyError, AttributeError):
        return None


def _git_root(repo_dir: Path) -> Path | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=15,
            start_new_session=True,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return Path(proc.stdout.strip()).resolve()


def _git_status(root: Path) -> dict[str, str] | str:
    """Map paths to status, file modes and index object IDs. Preserve partially staged work."""
    try:
        proc = subprocess.run(
            # Audit the deletion and addition independently, including moves into allowed paths.
            ["git", "status", "--porcelain=v2", "-z", "--no-renames", "--untracked-files=all"],
            cwd=str(root),
            capture_output=True,
            errors="surrogateescape",
            timeout=60,
            start_new_session=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"git status failed: {exc}"
    if proc.returncode != 0:
        return f"git status failed (rc={proc.returncode}): {proc.stderr.strip()}"
    entries = {}
    for rec in proc.stdout.split("\0"):
        if not rec:
            continue
        if rec.startswith("? "):
            entries[rec[2:]] = "??"
            continue
        # v2 records contain eight fixed fields (ten for unmerged paths).
        # Split only those fields so whitespace inside the filename survives.
        count = {"1": 8, "u": 10}.get(rec[0])
        if count is None:
            return "git status returned an unexpected record"
        fields = rec.split(" ", count)
        if len(fields) != count + 1:
            return "git status returned an incomplete record"
        entries[fields[-1]] = " ".join(fields[1:-1])
    return entries


def _fingerprint(root: Path, rel: str, xy: str) -> str:
    try:
        path = root / rel
        if path.is_symlink():
            return f"{xy}|link:{path.readlink()}"
        return f"{xy}|{file_hash(path) if path.is_file() else 'other'}"
    except OSError:
        return f"{xy}|missing"


def _git_head(root: Path) -> str:
    """Also detect edits followed by a commit, which no longer appear in git status."""
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=root, capture_output=True,
        text=True, timeout=15, start_new_session=True,
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError("Could not read git HEAD")
    return proc.stdout.strip()  # empty for an unborn branch


def capture_git_baseline(repo_dir: Path) -> GitBaseline:
    root = _git_root(repo_dir)
    if root is None:
        return GitBaseline(root=None, entries={})
    status = _git_status(root)
    if isinstance(status, str):
        return GitBaseline(root=root, entries={}, error=status)
    return GitBaseline(root=root, head=_git_head(root), entries={rel: _fingerprint(root, rel, xy) for rel, xy in status.items()})


def git_baseline_matches_path(baseline: GitBaseline, path: Path) -> bool:
    """Return True if `path` currently matches its saved GitBaseline fingerprint (untampered)."""
    if baseline.root is None or baseline.error:
        return False
    status = _git_status(baseline.root)
    if isinstance(status, str):
        return False
    try:
        rel = path.resolve().relative_to(baseline.root).as_posix()
    except ValueError:
        return False
    xy = status.get(rel)
    if xy is None:
        return rel not in baseline.entries
    return baseline.entries.get(rel) == _fingerprint(baseline.root, rel, xy)


def update_git_baseline_paths(baseline: GitBaseline, paths: list[Path] | tuple[Path, ...]) -> GitBaseline:
    """Refresh only the specified repo paths in a GitBaseline (e.g. after host-side TicketSync writes)."""
    if baseline.root is None or baseline.error or not paths:
        return baseline
    status = _git_status(baseline.root)
    if isinstance(status, str):
        return baseline
    entries = dict(baseline.entries)
    for raw_p in paths:
        try:
            rel = raw_p.resolve().relative_to(baseline.root).as_posix()
        except ValueError:
            continue
        xy = status.get(rel)
        if xy is None:
            entries.pop(rel, None)
        else:
            entries[rel] = _fingerprint(baseline.root, rel, xy)
    return GitBaseline(root=baseline.root, head=baseline.head, entries=entries, error=baseline.error)


def _git_unexpected_changes(
    repo_dir: Path,
    allow_globs: tuple[str, ...],
    baseline: GitBaseline | None = None,
    exclude_dirs: tuple[Path, ...] = (),
) -> list[str]:
    """Changes to the working tree since the baseline (new, modified, or reverted paths), minus run artifacts."""
    base = baseline if baseline is not None else capture_git_baseline(repo_dir)
    if baseline is None:
        base = GitBaseline(root=base.root, entries={}, error=base.error)  # no snapshot: every dirty path counts
    if base.root is None:
        return []
    if base.error:
        return [base.error]
    root = base.root
    excludes = tuple(Path(os.path.abspath(d)) for d in exclude_dirs)

    def _ignored(rel: str) -> bool:
        if any(fnmatch.fnmatch(rel, pat) for pat in allow_globs):
            return True
        absolute = Path(os.path.abspath(root / rel))
        return any(absolute == ex or absolute.is_relative_to(ex) for ex in excludes)

    current = _git_status(root)
    if isinstance(current, str):
        return [current]
    unexpected: list[str] = []
    if base.head is not None and base.head != _git_head(root):
        unexpected.append("Git HEAD changed during run")
    for rel, xy in sorted(current.items()):
        if _ignored(rel):
            continue
        before = base.entries.get(rel)
        if before is None:
            unexpected.append(f"{xy[:2]} {rel}")
        elif before != _fingerprint(root, rel, xy):
            unexpected.append(f"{xy[:2]} {rel} (changed during run)")
    for rel in sorted(base.entries):
        if rel not in current and not _ignored(rel):
            unexpected.append(f"   {rel} (reverted during run)")
    return unexpected


def run_deterministic_pre_audit(
    *,
    repo_dir: Path,
    node_dir: Path,
    node: NodeSpec,
    policy: AuditPolicy,
    git_baseline: GitBaseline | None = None,
    git_baseline_getter: Callable[[], GitBaseline | None] | None = None,
    git_lock: Any = None,
    exclude_dirs: tuple[Path, ...] = (),
    tracker: ProcessTracker | None = None,
    should_pause: Callable[[], bool] | None = None,
    worker_owner: str = "",
    previous_verifier_outputs: dict[str, str] | None = None,
    scrub_env_keys: Iterable[str] = (),
) -> PreAuditResult:
    """Execute deterministic artifact, git cleanliness, syntax, and verify_cmd checks.

    Pass the runner's `git_baseline` so only changes made during the run count, and `exclude_dirs` (run dir,
    add_dirs) so run artifacts inside the repo never count.
    """
    before = evidence_files(node_dir)
    interrupted = False
    verify_cmd = node.verify_cmd or policy.verify_cmd
    verify_rc: int | None = None
    verify_tail = ""
    if verify_cmd:
        # A fix may legitimately regenerate its checks. Only retire files the
        # previous verifier created and that no other writer has since changed.
        if previous_verifier_outputs:
            old = {k for k, v in before.items() if previous_verifier_outputs.get(k) == v}
            archive_outputs(node_dir, only=old)
            for key in old:
                del before[key]
        expanded_cmd = [
            tok.replace("{{NODE_DIR}}", str(node_dir))
            .replace("{{NODE_ID}}", node.id)
            .replace("{{REPO_DIR}}", str(repo_dir))
            for tok in verify_cmd
        ]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out, err = Path(tmp) / "out", Path(tmp) / "err"
                env = os.environ.copy()
                for secret_key in scrub_env_keys:
                    if secret_key:
                        env.pop(secret_key, None)
                if worker_owner:
                    env["FAST_WORKER_OWNER"] = worker_owner
                verify_rc, _, timed_out, interrupted = _run_subprocess_in_group(
                    cmd=expanded_cmd, cwd=repo_dir, env=env, stdin_text=None,
                    log_file=out, err_file=err, timeout_s=policy.verify_timeout_s,
                    tracker=tracker or ProcessTracker(), header="VERIFY", should_pause=should_pause,
                )
                tails = []
                for path in (out, err):
                    with path.open("rb") as stream:
                        stream.seek(max(0, path.stat().st_size - 2000))
                        tails.append(stream.read().decode("utf-8", errors="replace"))
                verify_tail = ("\n".join(tails)).strip()[-1000:]
                if timed_out:
                    verify_tail = f"verify_cmd timed out after {policy.verify_timeout_s}s"
        except OSError as exc:
            verify_rc = -1
            verify_tail = f"verify_cmd failed to launch: {exc}"

    outputs = evidence_files(node_dir) if verify_cmd else before
    generated = {k: v for k, v in outputs.items() if k not in before}
    if interrupted:
        # Keep partial logs for diagnosis, outside the inputs to the next try.
        archive_outputs(node_dir, only=set(generated))
        for key in generated:
            del outputs[key]
    missing = tuple(req for req in policy.required_artifacts if str(Path(req)) not in outputs)
    py_errors: list[str] = []
    if policy.check_python_syntax:
        for rel in sorted(outputs):
            if rel.endswith(".py"):
                try:
                    py_compile.compile(str(node_dir / rel), doraise=True)
                except py_compile.PyCompileError as exc:
                    py_errors.append(f"{rel}: {exc.msg}")
    if policy.forbid_repo_edits:
        if git_lock is not None:
            with git_lock:
                eff_base = git_baseline_getter() if git_baseline_getter is not None else git_baseline
                unexpected = _git_unexpected_changes(repo_dir, policy.allow_git_paths, eff_base, exclude_dirs)
        else:
            eff_base = git_baseline_getter() if git_baseline_getter is not None else git_baseline
            unexpected = _git_unexpected_changes(repo_dir, policy.allow_git_paths, eff_base, exclude_dirs)
    else:
        unexpected = []
    if any(outputs.get(k) != v for k, v in before.items()):
        verify_rc = 1
        verify_tail = "An input changed during verification"
    passed = (
        not interrupted
        and not missing
        and not py_errors
        and not unexpected
        and (verify_rc is None or verify_rc == 0)
    )
    result = PreAuditResult(
        node_id=node.id,
        files_present=tuple(sorted(outputs)),
        evidence_digest=digest(before if interrupted else outputs),
        verifier_outputs={} if interrupted else generated,
        interrupted=interrupted,
        missing_artifacts=missing,
        python_syntax_errors=tuple(py_errors),
        unexpected_git_changes=tuple(unexpected),
        verify_cmd_rc=verify_rc,
        verify_cmd_tail=verify_tail,
        passed=passed,
        checked_at=utc_now_iso(),
    )
    write_node_report(node_dir / "pre_audit.json", json.dumps(result.to_dict(), indent=2) + "\n")
    return result


def extract_json_object(json_path: Path | None, fallback_text: str = "") -> dict[str, Any]:
    if json_path is not None and json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}
    # A correction supersedes earlier drafts even when it was truncated.
    _, opening, tail = fallback_text.rpartition("```json")
    body, closing, _ = tail.partition("```")
    if not opening or not closing:
        return {}
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_exec_verdict(
    *,
    node_id: str,
    verdict_path: Path,
    fallback_text: str,
    provider_rc: int,
    pre_audit: PreAuditResult | None = None,
    policy: AuditPolicy | None = None,
) -> Verdict:
    """Parse verdict.json fail-closed and enforce host-verified hard invariants."""
    data = extract_json_object(verdict_path, fallback_text)
    raw_tag = data.get("tag")
    tag = ExecTag(raw_tag) if raw_tag in ("PROCEED", "KILL", "ERROR") else ExecTag.ERROR
    if not data and not verdict_path.exists() and policy is None and provider_rc == 0:
        match = BEACON_TAG_RE.search(fallback_text)
        if match and match.group(1) == "KILL":
            tag = ExecTag.KILL

    hard_ok = data.get("hard_invariants_ok")
    neg_ok = data.get("negative_controls_passed")
    hard_ok = hard_ok if isinstance(hard_ok, bool) else None
    neg_ok = neg_ok if isinstance(neg_ok, bool) else None
    summary = str(data.get("summary") or f"rc={provider_rc} (missing structured verdict)").strip()
    kill_reason = str(data["kill_reason"]) if data.get("kill_reason") else None
    forfeit = str(data["forfeit_diagnosis"]) if data.get("forfeit_diagnosis") else None

    # A turn that failed or timed out can never PROCEED, whatever an early verdict.json claimed.
    if provider_rc != 0:
        tag = ExecTag.ERROR
        summary = f"[HOST FAIL-CLOSED] provider rc={provider_rc}; {summary}"
        forfeit = forfeit or f"PROVIDER_FAILED rc={provider_rc}"

    if data and data.get("node_id") != node_id:
        tag = ExecTag.ERROR
        summary = f"[HOST FAIL-CLOSED] expected verdict for {node_id}"
    # Host fail-closed enforcement: an executor cannot self-certify PROCEED past a hard failure.
    if policy is not None and policy.fail_closed_on_hard_invariants and tag == ExecTag.PROCEED:
        reasons: list[str] = []
        if hard_ok is not True:
            reasons.append(f"hard_invariants_ok={hard_ok}")
        if neg_ok is not True:
            reasons.append(f"negative_controls_passed={neg_ok}")
        if pre_audit is not None:
            if pre_audit.missing_artifacts:
                reasons.append(f"missing_artifacts({','.join(pre_audit.missing_artifacts)})")
            if pre_audit.unexpected_git_changes:
                reasons.append(f"unexpected_git_changes({len(pre_audit.unexpected_git_changes)})")
            if pre_audit.verify_cmd_rc not in (None, 0):
                reasons.append(f"verify_cmd_rc={pre_audit.verify_cmd_rc}")
            if pre_audit.python_syntax_errors:
                reasons.append("python_syntax_errors")
        if reasons:
            tag = ExecTag.ERROR
            hard_ok = False
            reason_str = "; ".join(reasons)
            summary = f"[HOST FAIL-CLOSED] downgraded PROCEED -> ERROR ({reason_str}); {summary}"
            forfeit = forfeit or f"HOST_HARD_INVARIANT_FAIL: {reason_str}"

    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    node_mismatch = bool(data and data.get("node_id") != node_id)
    raw_tnote = None if (provider_rc != 0 or node_mismatch) else data.get("ticket_note")
    ticket_note = str(raw_tnote).strip() if isinstance(raw_tnote, str) and raw_tnote.strip() else None
    raw_tupd = None if (provider_rc != 0 or node_mismatch) else data.get("ticket_updates_suggested")
    ticket_updates = (
        tuple(str(x).strip() for x in raw_tupd if isinstance(x, str) and x.strip())
        if isinstance(raw_tupd, list)
        else ()
    )
    return Verdict(
        node_id=node_id,
        tag=tag,
        summary=summary[:240],
        hard_invariants_ok=hard_ok,
        negative_controls_passed=neg_ok,
        metrics=metrics,
        kill_reason=kill_reason,
        forfeit_diagnosis=forfeit,
        ticket_note=ticket_note,
        ticket_updates_suggested=ticket_updates,
        raw=data,
    )


def parse_plan_verdict(node_id: str, plan_json_path: Path | None, final_text: str, provider_rc: int) -> PlanVerdict:
    data = extract_json_object(plan_json_path, final_text)
    raw_v = data.get("verdict")
    if (provider_rc or data.get("node_id") != node_id or raw_v not in ("READY", "ABORT")
            or any(not isinstance(data.get(key, []), list) for key in ("exact_seams", "kill_list_hits", "negative_controls"))):
        return PlanVerdict(node_id, PlanTag.ERROR, f"Failed or invalid plan for {node_id} (rc={provider_rc})")
    tag = PlanTag(raw_v)
    summary = str(data.get("summary") or f"mini-plan rc={provider_rc}").strip()[:240]
    abort_reason = str(data["abort_reason"]) if data.get("abort_reason") else None
    return PlanVerdict(
        node_id=node_id,
        verdict=tag,
        summary=summary,
        exact_seams=tuple(str(x) for x in data.get("exact_seams", ())),
        kill_list_hits=tuple(str(x) for x in data.get("kill_list_hits", ())),
        negative_controls=tuple(str(x) for x in data.get("negative_controls", ())),
        abort_reason=abort_reason,
        raw=data,
    )


def parse_review_verdict(
    node_id: str,
    review_json_path: Path | None,
    final_text: str,
    provider_rc: int,
    *,
    exec_tag: ExecTag | None = None,
    require_anchors: bool = False,
) -> ReviewVerdict:
    data = extract_json_object(review_json_path, final_text)
    raw_v = data.get("verdict")
    rec_raw = data.get("recommended_beacon_tag")
    list_keys = (
        "critical_errors",
        "major_gaps",
        "minor_gaps",
        "p0_blockers",
        "p1_findings",
        "inspection_anchors",
        "refutation_verdicts",
    )
    if (
        provider_rc
        or data.get("node_id") != node_id
        or raw_v not in ("PASS", "PASS_WITH_NOTES", "NEEDS_FIX")
        or rec_raw not in (None, "PROCEED", "KILL", "ERROR")
        or not isinstance(data.get("rerun_required", False), bool)
        or any(not isinstance(data.get(k, []), list) for k in list_keys)
    ):
        return ReviewVerdict(node_id, ReviewTag.ERROR, f"Failed or invalid review for {node_id} (rc={provider_rc})")
    tag = ReviewTag(raw_v)
    rec_tag = ExecTag(rec_raw) if rec_raw else None
    raw_anchors = data.get("inspection_anchors", ())
    if any(not isinstance(x, str) for x in raw_anchors):
        return ReviewVerdict(node_id, ReviewTag.ERROR, "Invalid inspection_anchors: every entry must be a string")
    anchors = tuple(x.strip() for x in raw_anchors if x.strip())
    p0 = tuple(str(x) for x in data.get("p0_blockers", ()))
    p1 = tuple(str(x) for x in data.get("p1_findings", ()))
    ref_v = tuple(x for x in data.get("refutation_verdicts", ()) if isinstance(x, dict))
    # P0 blockers are never waivable; any non-empty critical/major/p0/rerun forbids PASS.
    if tag != ReviewTag.NEEDS_FIX and (
        data.get("critical_errors")
        or data.get("major_gaps")
        or p0
        or data.get("rerun_required")
        or (rec_tag is not None and exec_tag is not None and rec_tag != exec_tag)
    ):
        return ReviewVerdict(node_id, ReviewTag.ERROR, "Review contradicts its findings or the execution verdict")
    if require_anchors and tag in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES} and not anchors:
        return ReviewVerdict(node_id, ReviewTag.ERROR, "Zero-anchor LGTM rejected: PASS requires concrete inspection_anchors")
    summary = str(data.get("summary") or f"review rc={provider_rc}").strip()[:240]
    return ReviewVerdict(
        node_id=node_id,
        verdict=tag,
        summary=summary,
        recommended_beacon_tag=rec_tag,
        critical_errors=tuple(str(x) for x in data.get("critical_errors", ())),
        major_gaps=tuple(str(x) for x in data.get("major_gaps", ())),
        minor_gaps=tuple(str(x) for x in data.get("minor_gaps", ())),
        p0_blockers=p0,
        p1_findings=p1,
        inspection_anchors=anchors,
        refutation_verdicts=ref_v,
        rerun_required=bool(data.get("rerun_required", False)),
        raw=data,
    )


def parse_fix_verdict(node_id: str, fix_json_path: Path, final_text: str, provider_rc: int) -> FixVerdict:
    data = extract_json_object(fix_json_path)
    raw_s = data.get("status")
    new_raw = data.get("new_verdict_tag")
    if (
        provider_rc
        or data.get("node_id") != node_id
        or raw_s not in ("FIXED", "REFUTED", "PARTIAL", "FAILED")
        or new_raw not in (None, "PROCEED", "KILL", "ERROR")
        or not isinstance(data.get("addressed_errors", []), list)
        or not isinstance(data.get("refutations", []), list)
        or not isinstance(data.get("accepted_p1_tradeoffs", []), list)
        or not isinstance(data.get("rerun_executed", False), bool)
    ):
        return FixVerdict(node_id, FixTag.FAILED, f"Failed or invalid fix for {node_id} (rc={provider_rc})")
    refutations = tuple(
        x
        for x in data.get("refutations", ())
        if isinstance(x, dict) and isinstance(x.get("anchor"), str) and x["anchor"].strip()
    )
    if raw_s == "REFUTED" and not refutations:
        return FixVerdict(node_id, FixTag.FAILED, "REFUTED status requires artifact-anchored refutations")
    status = FixTag(raw_s)
    new_tag = ExecTag(new_raw) if new_raw else None
    summary = str(data.get("summary") or f"fix rc={provider_rc}").strip()[:240]
    return FixVerdict(
        node_id=node_id,
        status=status,
        summary=summary,
        addressed_errors=tuple(str(x) for x in data.get("addressed_errors", ())),
        refutations=refutations,
        accepted_p1_tradeoffs=tuple(str(x) for x in data.get("accepted_p1_tradeoffs", ())),
        rerun_executed=bool(data.get("rerun_executed", False)),
        new_verdict_tag=new_tag,
        raw=data,
    )


def parse_steal_verdict(node_id: str, steal_json_path: Path, final_text: str, provider_rc: int) -> StealVerdict:
    """Parse the advisory `/steal` follow-up result; never affects exec beacons."""
    data = extract_json_object(steal_json_path, final_text)
    if provider_rc or data.get("node_id") != node_id:
        return StealVerdict(node_id, StealTag.ERROR, f"Failed or invalid follow-up (rc={provider_rc})")
    for name in ("juice", "rind", "proposed_tickets", "created_tickets", "registry_writebacks"):
        if name in data and not isinstance(data[name], list):
            return StealVerdict(node_id, StealTag.ERROR, f"Invalid follow-up: {name} must be an array")
    juice = tuple(data.get("juice") or ())
    raw_v = str(data.get("verdict") or "").strip().upper()
    if raw_v in {"HARVESTED", "RIND"}:
        tag = StealTag(raw_v)
    elif provider_rc != 0 or not data:
        tag = StealTag.ERROR
    else:
        tag = StealTag.HARVESTED if juice else StealTag.RIND
    # A HARVESTED claim with no juice is not a harvest.
    if tag == StealTag.HARVESTED and not juice:
        tag = StealTag.RIND
    summary = str(data.get("summary") or f"steal rc={provider_rc}").strip()[:240]
    return StealVerdict(
        node_id=node_id,
        verdict=tag,
        summary=summary,
        juice=juice,
        rind=tuple(data.get("rind") or ()),
        proposed_tickets=tuple(data.get("proposed_tickets") or ()),
        created_tickets=tuple(str(x) for x in data.get("created_tickets") or ()),
        registry_writebacks=tuple(data.get("registry_writebacks") or ()),
        raw=data,
    )
