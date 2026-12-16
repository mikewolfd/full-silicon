"""Authoritative atomic beacon store, event log, session state, and status renderer."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import threading
import uuid
from typing import Any

from .evidence import digest, input_digest
from .models import (
    DagSpec,
    DagValidationError,
    ExecTag,
    FixTag,
    PlanTag,
    ReviewTag,
    SETTLED_EXEC_TAGS,
    StealTag,
    TERMINAL_EXEC_TAGS,
    TERMINAL_PLAN_TAGS,
    validate_safe_id,
)
from .run_lock import try_runner_lock


class RunnerBusyError(RuntimeError):
    """Another live runner already owns this run directory."""


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: Path, content: str, *, staging_dir: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = (staging_dir or path.parent) / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_node_report(path: Path, content: str) -> None:
    """Stage host metadata outside the node so concurrent audits never hash a partial report."""
    atomic_write_text(path, content, staging_dir=path.parent.parent)


def parse_plan_tag(raw: str | None) -> PlanTag | None:
    if not raw:
        return None
    try:
        return PlanTag(raw.strip().upper())
    except ValueError:
        return None


def parse_exec_tag(raw: str | None) -> ExecTag | None:
    if not raw:
        return None
    try:
        return ExecTag(raw.strip().upper())
    except ValueError:
        return None


def parse_review_tag(raw: str | None) -> ReviewTag | None:
    if not raw:
        return None
    try:
        return ReviewTag(raw.strip().upper())
    except ValueError:
        return None


def parse_fix_tag(raw: str | None) -> FixTag | None:
    if not raw:
        return None
    try:
        return FixTag(raw.strip().upper())
    except ValueError:
        return None


def parse_steal_tag(raw: str | None) -> StealTag | None:
    if not raw:
        return None
    try:
        return StealTag(raw.strip().upper())
    except ValueError:
        return None


class BeaconStore:
    """Thread-safe owner of all run-directory beacons, lane sessions, events, and status.md."""

    def __init__(self, run_dir: Path, spec: DagSpec | None = None) -> None:
        self.run_dir = run_dir.resolve()
        self.beacons_dir = self.run_dir / "beacons"
        self.events_path = self.run_dir / "events.jsonl"
        self.cleanup_pending = self.beacons_dir / ".worker-cleanup-pending"
        self.sessions_path = self.run_dir / "lane_sessions.json"
        self.survey_path = self.beacons_dir / "survey.json"
        self.survey_parent: str | None = None
        self.status_md_path = self.run_dir / "status.md"
        self.manifest_copy_path = self.run_dir / "dag_manifest.snapshot.json"
        self._spec = spec
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._lane_sessions: dict[str, dict[str, str]] = {}

        self.run_id = ""
        self.run_active = False
        self.mode = ""

    def prior_run(self) -> dict[str, Any]:
        """Return the owning run before replacing any of its files."""
        if not self.manifest_copy_path.exists() and not self.cleanup_pending.exists():
            return {}
        try:
            prior = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
            if uuid.UUID(hex=prior["run_id"]).hex != prior["run_id"] or not prior["nodes"]:
                raise ValueError("Invalid identity")
            for node in prior["nodes"]:
                validate_safe_id(node["id"], "node")
            return prior
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            raise DagValidationError("Cannot identify the previous run. Use a separate run directory.") from exc

    def validate_resume(self, spec: DagSpec, mode: str) -> dict[str, Any]:
        """Reject incompatible work before changing any checkpoint, pause or stop state."""
        try:
            snap = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DagValidationError("Resume requires a readable fast-agent snapshot. Start a fresh run.") from exc
        if not isinstance(snap, dict) or not snap.get("run_id") or (self.run_dir / ".initializing").exists():
            raise DagValidationError("Incomplete or legacy run snapshot. Start a fresh run.")
        if mode != "prepared" and snap.get("backend") not in {"prepared", mode}:
            raise DagValidationError("Cannot resume across mock and live backends. Start a fresh run.")
        if snap.get("input_digest") != input_digest(spec):
            raise DagValidationError("Task inputs changed since launch. Start a fresh run.")
        if spec.survey and snap.get("survey_digest"):
            self.load_survey(snap)
        return snap

    def initialize(self, spec: DagSpec, *, resume: bool = False, mode: str | None = None) -> None:
        """Create run layout and pre-create all node exec/review/fix beacons upfront."""
        self._spec = spec
        mode = mode or self.mode or ("mock" if spec.executor.provider.value == "mock" else "live")
        snap = self.validate_resume(spec, mode) if resume else {}
        self.mode = mode
        self.survey_parent = self.load_survey(snap)["session_id"] if snap.get("survey_digest") else None
        self.run_id = snap.get("run_id") or uuid.uuid4().hex
        prior = {} if resume else self.prior_run()
        managed = {item["id"] for item in prior.get("nodes", [])}
        current = {node.id for node in spec.nodes}
        for name in ("beacons", "history", "transcripts", "lanes", *managed, *current):
            if (self.run_dir / name).is_symlink():
                raise DagValidationError(f"Run directory entry must not be a symlink: {name}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.beacons_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "lanes").mkdir(parents=True, exist_ok=True)
        for lane in spec.lanes:
            (self.run_dir / "lanes" / lane.id).mkdir(parents=True, exist_ok=True)
        if not resume:
            # Preserve old evidence, but never let it authorize work in a new run.
            old = self.run_dir / "history" / self.run_id
            if self.cleanup_pending.exists() or (mode == "prepared" and prior and prior.get("backend") != "prepared"):
                raise DagValidationError("Preserving previous run state. Use a separate directory for a dry run.")
            for name in current - managed:
                directory = self.run_dir / name
                if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                    raise DagValidationError(f"Refusing to reuse unmanaged node directory: {name}")
            atomic_write_text(self.run_dir / ".initializing", self.run_id)
            self._lane_sessions.clear()
            for path in (self.sessions_path, self.survey_path, self.run_dir / "steal_index.md", self.run_dir / "git_baseline.json",
                         *self.beacons_dir.glob("*.beacon"), *self.beacons_dir.glob("*.beacon.json")):
                if path.is_file():
                    target = old / path.relative_to(self.run_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)
            # Archive the entire previous node set, including IDs retired by this manifest.
            for name in managed:
                directory = self.run_dir / name
                if directory.is_dir():
                    target = old / "nodes" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    directory.replace(target)
            self.clear_stop()
            self.clear_pause()
        for name in current:
            (self.run_dir / name).mkdir(parents=True, exist_ok=True)

        if resume and self.sessions_path.is_file():
            try:
                loaded = json.loads(self.sessions_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    with self._lock:
                        self._lane_sessions = {
                            str(k): {str(rk): str(rv) for rk, rv in v.items()}
                            for k, v in loaded.items()
                            if isinstance(v, dict)
                        }
            except Exception:
                pass

        # Save a lightweight manifest snapshot for read-only `fast-agent status <run_dir>`.
        snapshot = {
            "run_id": self.run_id,
            "backend": mode,
            "survey": spec.survey,
            "survey_digest": snap.get("survey_digest"),
            "baseline_required": spec.audit.forbid_repo_edits and (
                snap.get("baseline_required", False) or bool(self.mode != "prepared" and self.run_active)
            ),
            "input_digest": input_digest(spec),
            "steal_disabled": spec.steal.disabled,
            "name": spec.name,
            "source_path": str(spec.source_path) if spec.source_path else None,
            "repo_dir": str(spec.repo_dir),
            "run_dir": str(spec.run_dir),
            "lanes": [
                {
                    "id": lane.id,
                    "name": lane.name,
                    "nodes": list(lane.nodes),
                    "skill_names": list(lane.skill_names),
                }
                for lane in spec.lanes
            ],
            "nodes": [
                {
                    "id": n.id,
                    "lane": n.lane,
                    "wave": n.wave,
                    "priority": n.priority,
                    "title": n.title,
                    "hard_deps": list(n.hard_deps),
                    "soft_deps": list(n.soft_deps),
                    "wait_review_of": list(n.wait_review_of),
                    "has_verifier": bool(n.verify_cmd or spec.audit.verify_cmd),
                    "tickets": list(n.tickets),
                }
                for n in spec.nodes
            ],
            "steal_enabled": spec.steal.enabled,
            "review_gating": spec.concurrency.review_gating,
            "concurrency": {
                "max_exec": spec.concurrency.max_exec,
                "max_review": spec.concurrency.max_review,
                "max_fix": spec.concurrency.max_fix,
                "max_fix_rounds": spec.concurrency.max_fix_rounds,
            },
        }
        for node in spec.nodes:
            cur_exec = self.read_exec_tag(node.id, allow_override=False)
            if resume and cur_exec == ExecTag.STOPPED and self.read_json(node.id).get("paused_mid_turn"):
                # Stopped mid-turn: resume continues the saved session exactly like an immediate pause.
                prev = self.read_json(node.id)
                self.write_exec(node.id, ExecTag.PAUSED, "Stopped mid-turn; resuming saved session", prev, render=False)
                continue
            if resume and (cur_exec == ExecTag.PAUSED or self.is_settled(node.id)):
                if not self.has_override(node.id) and self.read_json(f"{node.id}.review").get("manual_override"):
                    self.reset_followups(spec, node, keep_paused=False, render=False)
                continue
            init_tag = ExecTag.READY if not node.all_deps else ExecTag.WAITING_DEPS
            reason = "No deps" if not node.all_deps else f"Waiting on {', '.join(node.all_deps)}"
            cur_plan = self.read_plan_tag(node.id)
            # A finished or checkpointed mini-plan stays valid for the re-run.
            plan_reusable = cur_plan == PlanTag.PAUSED or (
                cur_plan in TERMINAL_PLAN_TAGS and not self.read_json(f"{node.id}.plan").get("upstream_killed")
            )
            if not (resume and plan_reusable):
                node_dir = self.run_dir / node.id
                for stale_plan in ("mini_plan.json", "mini_plan.md"):
                    p = node_dir / stale_plan
                    if p.is_file():
                        p.replace(p.with_name(f"{p.stem}.prev{p.suffix}"))
                self.write_plan(
                    node.id,
                    PlanTag.WAITING_DEPS if node.plan_enabled else PlanTag.SKIPPED,
                    (
                        f"Pipelined deep-plan after {', '.join(node.plan_after)}"
                        if (node.plan_enabled and node.plan_after)
                        else ("Ready for pipelined deep-plan" if node.plan_enabled else "Mini-planner disabled")
                    ),
                    {"lane": node.lane},
                    render=False,
                )
            self.write_exec(
                node.id,
                init_tag,
                reason,
                {
                    "lane": node.lane,
                    "wave": node.wave,
                    "title": node.title,
                    "hard_deps": list(node.hard_deps),
                    "soft_deps": list(node.soft_deps),
                },
                render=False,
                keep_flags=False,
            )
            self.reset_followups(spec, node, keep_paused=resume, render=False)
        atomic_write_text(self.manifest_copy_path, json.dumps(snapshot, indent=2) + "\n")
        (self.run_dir / ".initializing").unlink(missing_ok=True)
        self.render_status_md()

    def reset_followups(self, spec: DagSpec, node: Any, *, keep_paused: bool, render: bool = True) -> None:
        """Fresh review/fix/recheck/steal beacons for a node whose exec is about to (re)run.

        Every new exec attempt calls this, so a revived or re-run node is always reviewed against its new result.
        `keep_paused` preserves a mid-turn review/steal checkpoint on resume.
        """
        for stale in (f"{node.id}.recheck.beacon", f"{node.id}.recheck.beacon.json"):
            (self.beacons_dir / stale).unlink(missing_ok=True)
        if not (keep_paused and self.read_review_tag(node.id) == ReviewTag.PAUSED):
            self.write_review(
                node.id,
                ReviewTag.WAITING_EXEC if node.review_enabled else ReviewTag.SKIPPED,
                f"Awaiting {node.lane} exec" if node.review_enabled else "Review disabled",
                {"lane": node.lane},
                render=False,
            )
            self.write_fix(
                node.id,
                FixTag.WAITING_REVIEW if (node.review_enabled and node.fix_enabled) else FixTag.SKIPPED,
                "Awaiting reviewer verdict" if (node.review_enabled and node.fix_enabled) else "Fixer disabled",
                {"lane": node.lane},
                render=False,
            )
        if not (keep_paused and self.read_steal_tag(node.id) == StealTag.PAUSED):
            steal_on = spec.steal_enabled_for(node)
            self.write_steal(
                node.id,
                StealTag.WAITING if steal_on else StealTag.SKIPPED,
                "Awaiting review/fix to settle" if steal_on else "Steal follow-up disabled",
                {"lane": node.lane, "disabled": not steal_on},
                render=False,
            )
        if render:
            self.render_status_md()

    def transaction(self) -> threading.RLock:
        """Keep an in-process readiness check and the corresponding state change together."""
        return self._lock

    def notify_all(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def wait_for_change(self, timeout_s: float = 1.0) -> None:
        with self._cv:
            self._cv.wait(timeout=timeout_s)

    def log_event(self, kind: str, node_id: str, **data: Any) -> dict[str, Any]:
        # A fresh run can reuse the directory and append to the same history.
        rec = {"ts": utc_now_iso(), "kind": kind, "node": node_id, **data, "run_id": self.run_id}
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return rec

    def saved_survey(self) -> bool:
        return self.prior_run().get("survey") is True

    def load_survey(self, snapshot: dict[str, Any]) -> dict[str, str]:
        try:
            record = json.loads(self.survey_path.read_text(encoding="utf-8"))
            if digest(record) == snapshot["survey_digest"] and record["run_id"] == snapshot["run_id"]:
                return record
        except (OSError, ValueError, KeyError, TypeError):
            pass
        raise DagValidationError("Saved survey is missing or changed. Start a fresh run.")

    def save_survey(self, record: dict[str, str]) -> None:
        snapshot = self.prior_run()
        atomic_write_text(self.survey_path, json.dumps(record, indent=2) + "\n")
        snapshot["survey_digest"] = digest(record)
        atomic_write_text(self.manifest_copy_path, json.dumps(snapshot, indent=2) + "\n")

    def claim_child(self, sid: str) -> bool:
        """Remember every fork ID across retries and resume, even for cold-only roles."""
        directory = self.beacons_dir / ".children" / self.run_id
        directory.mkdir(parents=True, exist_ok=True)
        try:
            (directory / digest(sid.lower())).touch(exist_ok=False)
        except FileExistsError:
            return False
        return True

    def is_child_session(self, sid: str, lane_id: str, role: str) -> bool:
        """A branch cannot be a briefing or another saved session, even on resume."""
        with self._lock:
            if not sid or sid in {"-", "None", "null"} or sid.startswith("-"):
                return False
            if self.survey_parent and sid.lower() == self.survey_parent.lower():
                return False
            if self._spec and any(lane.fork_from == sid.lower() for lane in self._spec.lanes):
                return False
            return all(
                (lid, key) == (lane_id, role) or value.lower() != sid.lower()
                for lid, sessions in self._lane_sessions.items() for key, value in sessions.items()
            )

    def get_lane_session(self, lane_id: str, role: str) -> str | None:
        with self._lock:
            sid = self._lane_sessions.get(lane_id, {}).get(role)
            if sid and ":" in role and not self.is_child_session(sid, lane_id, role):
                raise DagValidationError("Cannot resume an ambiguous forked session")
            return sid

    def set_lane_session(self, lane_id: str, role: str, session_id: str | None) -> None:
        if not session_id or session_id in {"-", "None", "null"}:
            return
        with self._lock:
            self._lane_sessions.setdefault(lane_id, {})[role] = session_id
            atomic_write_text(self.sessions_path, json.dumps(self._lane_sessions, indent=2) + "\n")

    def forget_lane_session(self, lane_id: str, role: str) -> None:
        """Drop a saved session that can no longer be resumed."""
        with self._lock:
            if self._lane_sessions.get(lane_id, {}).pop(role, None) is not None:
                atomic_write_text(self.sessions_path, json.dumps(self._lane_sessions, indent=2) + "\n")

    def _write_raw(self, stem: str, tag: str, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        ts = utc_now_iso()
        clean_summary = summary.replace("\n", " ").strip()
        txt = f"{tag}\n{clean_summary}\nupdated_at={ts}\n"
        # Fixed keys last: a payload copied from an older beacon can never override the tag being written.
        data = {**payload, "schema_version": 1, "tag": tag, "summary": clean_summary, "updated_at": ts}
        with self._lock:
            # JSON first: anyone who sees the new tag line can rely on the matching JSON already being in place.
            atomic_write_text(self.beacons_dir / f"{stem}.beacon.json", json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            atomic_write_text(self.beacons_dir / f"{stem}.beacon", txt)
            self._cv.notify_all()
        if render:
            self.render_status_md()

    def write_plan(self, node_id: str, tag: PlanTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.plan", tag.value, summary, payload, render=render)

    def write_exec(
        self,
        node_id: str,
        tag: ExecTag,
        summary: str,
        payload: dict[str, Any],
        *,
        render: bool = True,
        keep_flags: bool = True,
    ) -> None:
        """Write the canonical exec beacon. An upstream-invalidation flag survives later writes of the same attempt."""
        validate_safe_id(node_id, "node")
        with self._lock:
            if keep_flags and "upstream_invalidated_by" not in payload:
                prev = self.read_json(node_id).get("upstream_invalidated_by")
                if prev:
                    payload = {**payload, "upstream_invalidated_by": prev}
            self._write_raw(node_id, tag.value, summary, payload, render=render)

    def write_review(self, node_id: str, tag: ReviewTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.review", tag.value, summary, payload, render=render)

    def write_fix(self, node_id: str, tag: FixTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.fix", tag.value, summary, payload, render=render)

    def write_recheck(self, node_id: str, tag: ReviewTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.recheck", tag.value, summary, payload, render=render)

    def write_steal(self, node_id: str, tag: StealTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.steal", tag.value, summary, payload, render=render)

    def _read_first_line(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return lines[0].strip() if lines else None
        except OSError:
            return None

    def read_json(self, stem: str) -> dict[str, Any]:
        p = self.beacons_dir / f"{stem}.beacon.json"
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def read_exec_tag(self, node_id: str, *, allow_override: bool = True) -> ExecTag | None:
        if allow_override:
            ov = parse_exec_tag(self._read_first_line(self.beacons_dir / f"{node_id}.override.beacon"))
            if ov in TERMINAL_EXEC_TAGS:
                return ov
        tag = parse_exec_tag(self._read_first_line(self.beacons_dir / f"{node_id}.beacon"))
        if allow_override and tag == ExecTag.PROCEED and self.read_json(f"{node_id}.review").get("manual_override"):
            # The override skipped a required review. Keep the audited result for
            # resume, but it cannot release dependents after the override is cleared.
            return ExecTag.STOPPED
        return tag

    def has_override(self, node_id: str) -> bool:
        return parse_exec_tag(self._read_first_line(self.beacons_dir / f"{node_id}.override.beacon")) in TERMINAL_EXEC_TAGS

    def set_override(self, node_id: str, tag: ExecTag, reason: str = "Manual operator override") -> Path:
        validate_safe_id(node_id, "node")
        if tag not in {ExecTag.PROCEED, ExecTag.KILL, ExecTag.ERROR, ExecTag.STOPPED}:
            raise ValueError(f"Override tag must be terminal (PROCEED|KILL|ERROR|STOPPED), got {tag.value}")
        p = self.beacons_dir / f"{node_id}.override.beacon"
        atomic_write_text(p, f"{tag.value}\n{reason.strip()}\nupdated_at={utc_now_iso()}\n")
        self.notify_all()
        return p

    def clear_override(self, node_id: str) -> bool:
        validate_safe_id(node_id, "node")
        p = self.beacons_dir / f"{node_id}.override.beacon"
        if p.exists():
            p.unlink()
            self.notify_all()
            return True
        return False

    def read_plan_tag(self, node_id: str) -> PlanTag | None:
        return parse_plan_tag(self._read_first_line(self.beacons_dir / f"{node_id}.plan.beacon"))

    def read_review_tag(self, node_id: str) -> ReviewTag | None:
        return parse_review_tag(self._read_first_line(self.beacons_dir / f"{node_id}.review.beacon"))

    def read_fix_tag(self, node_id: str) -> FixTag | None:
        return parse_fix_tag(self._read_first_line(self.beacons_dir / f"{node_id}.fix.beacon"))

    def read_recheck_tag(self, node_id: str) -> ReviewTag | None:
        return parse_review_tag(self._read_first_line(self.beacons_dir / f"{node_id}.recheck.beacon"))

    def read_steal_tag(self, node_id: str) -> StealTag | None:
        return parse_steal_tag(self._read_first_line(self.beacons_dir / f"{node_id}.steal.beacon"))

    def stop_requested(self) -> bool:
        return (self.beacons_dir / "STOP_ALL").is_file()

    def request_stop(self, reason: str = "Operator requested graceful stop") -> Path:
        p = self.beacons_dir / "STOP_ALL"
        atomic_write_text(p, f"STOP_ALL\n{reason.strip()}\nupdated_at={utc_now_iso()}\n")
        self.notify_all()
        return p

    def clear_stop(self) -> bool:
        p = self.beacons_dir / "STOP_ALL"
        if p.exists():
            p.unlink()
            self.notify_all()
            return True
        return False

    def _pause_sentinel(self, lane_id: str | None = None, *, immediate: bool = False) -> Path:
        if lane_id is not None:
            validate_safe_id(lane_id, "lane")
            prefix = "PAUSE_IMMEDIATE_" if immediate else "PAUSE_"
            return self.beacons_dir / f"{prefix}{lane_id}"
        return self.beacons_dir / ("PAUSE_IMMEDIATE_ALL" if immediate else "PAUSE_ALL")

    def request_pause(
        self,
        *,
        lane_id: str | None = None,
        immediate: bool = False,
        detach: bool = False,
        reason: str = "Operator requested pause",
    ) -> Path:
        """Pause all lanes or one lane. Always writes the graceful sentinel; if immediate, also triggers active-turn checkpoint."""
        ts = utc_now_iso()
        mode = "immediate+detach" if (immediate and detach) else ("immediate" if immediate else ("detach" if detach else "graceful"))
        body = f"PAUSED\nmode={mode}\nreason={reason.strip()}\nupdated_at={ts}\n"
        graceful_p = self._pause_sentinel(lane_id, immediate=False)
        atomic_write_text(graceful_p, body)
        target_p = graceful_p
        if immediate:
            imm_p = self._pause_sentinel(lane_id, immediate=True)
            atomic_write_text(imm_p, body)
            target_p = imm_p
        if detach:
            atomic_write_text(self.beacons_dir / "PAUSE_DETACH", body)
        self.notify_all()
        self.render_status_md()
        return target_p

    def is_paused(self, lane_id: str | None = None) -> bool:
        if (self.beacons_dir / "PAUSE_ALL").is_file() or (self.beacons_dir / "PAUSE_IMMEDIATE_ALL").is_file():
            return True
        if lane_id is not None:
            if self._pause_sentinel(lane_id, immediate=False).is_file():
                return True
            if self._pause_sentinel(lane_id, immediate=True).is_file():
                return True
        return False

    def is_immediate_pause(self, lane_id: str | None = None) -> bool:
        if (self.beacons_dir / "PAUSE_IMMEDIATE_ALL").is_file():
            return True
        if lane_id is not None and self._pause_sentinel(lane_id, immediate=True).is_file():
            return True
        return False

    def is_detach_pause(self) -> bool:
        return (self.beacons_dir / "PAUSE_DETACH").is_file()

    def clear_pause(self, *, lane_id: str | None = None) -> list[str]:
        """Clear pause sentinels (global + all lanes if lane_id is None, or one specific lane)."""
        removed: list[str] = []
        if lane_id is None:
            for p in sorted(self.beacons_dir.glob("PAUSE_*")):
                if p.is_file() and not p.name.endswith((".beacon", ".beacon.json")):
                    p.unlink()
                    removed.append(p.name)
        else:
            for imm in (False, True):
                p = self._pause_sentinel(lane_id, immediate=imm)
                if p.is_file():
                    p.unlink()
                    removed.append(p.name)
        if removed:
            self.notify_all()
            self.render_status_md()
        return removed

    def paused_lanes(self) -> list[str]:
        if not self.beacons_dir.is_dir():
            return []
        out: list[str] = []
        for p in sorted(self.beacons_dir.glob("PAUSE_*")):
            if p.is_file() and not p.name.endswith((".beacon", ".beacon.json")):
                out.append(p.name)
        return out

    def runner_pid_path(self) -> Path:
        return self.run_dir / "runner.pid"

    def acquire_runner_lock(self) -> int:
        """Take exclusive ownership of the run directory for this process (released automatically if it dies)."""
        fd = try_runner_lock(self.run_dir)
        if fd is None:
            raise RunnerBusyError(
                f"Another fast-agent runner (pid={self.live_runner_pid()}) owns {self.run_dir}; refusing to start a second "
                f"one (it would double-execute nodes). Use `fast-agent pause`/`resume` on it, or stop it first."
            )
        try:
            atomic_write_text(self.runner_pid_path(), f"{os.getpid()}\n")
        except BaseException:
            os.close(fd)
            raise
        return fd

    def release_runner_lock(self, fd: int) -> None:
        try:
            self.runner_pid_path().unlink(missing_ok=True)
        finally:
            os.close(fd)

    def live_runner_pid(self) -> int | None:
        """PID of the runner holding the lock, or None if no runner is alive (immune to PID reuse)."""
        fd = try_runner_lock(self.run_dir)
        if fd is not None:
            os.close(fd)
            return None
        try:
            return int(self.runner_pid_path().read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return -1  # alive but pid file not written yet

    def saved_manifest_path(self) -> Path | None:
        if not self.manifest_copy_path.is_file():
            return None
        try:
            snap = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
            raw = snap.get("source_path")
            return Path(raw) if raw else None
        except Exception:
            return None

    def saved_review_gating(self) -> str | None:
        """Review gating the run was last launched with (so `resume` keeps `--async-reviews`)."""
        if not self.manifest_copy_path.is_file():
            return None
        try:
            return json.loads(self.manifest_copy_path.read_text(encoding="utf-8")).get("review_gating")
        except Exception:
            return None

    def saved_steal_disabled(self) -> bool:
        try:
            return bool(json.loads(self.manifest_copy_path.read_text(encoding="utf-8")).get("steal_disabled"))
        except (OSError, ValueError, AttributeError):
            return False

    def saved_steal_enabled(self) -> bool:
        """Whether the run was last launched with steal follow-ups on (so `resume` keeps `--steal`)."""
        if not self.manifest_copy_path.is_file():
            return False
        try:
            return bool(json.loads(self.manifest_copy_path.read_text(encoding="utf-8")).get("steal_enabled"))
        except Exception:
            return False

    def is_revivable(self, node_id: str) -> bool:
        """Skipped because an upstream failed, but a later fix turned every hard dep into PROCEED."""
        if self._spec is None or self.read_exec_tag(node_id, allow_override=False) != ExecTag.SKIPPED_UPSTREAM_KILL:
            return False
        node = self._spec.node_by_id.get(node_id)
        return bool(node and node.hard_deps) and all(
            self.read_exec_tag(d, allow_override=True) == ExecTag.PROCEED for d in node.hard_deps  # type: ignore[union-attr]
        )

    def is_settled(self, node_id: str) -> bool:
        """The one definition of "this node's exec is done for good" that resume uses everywhere.

        STOPPED is unfinished, and a skip whose upstream was later repaired to PROCEED is unfinished.
        """
        return self.read_exec_tag(node_id, allow_override=False) in SETTLED_EXEC_TAGS and not self.is_revivable(node_id)

    def flag_downstream_invalidation(self, upstream_id: str, old_tag: ExecTag, new_tag: ExecTag) -> list[str]:
        """Annotate every already-started node downstream (transitively) when a fix changes an upstream result."""
        if self._spec is None:
            return []
        children: dict[str, list[str]] = {}
        for node in self._spec.nodes:
            for dep in node.all_deps:
                children.setdefault(dep, []).append(node.id)
        flagged: list[str] = []
        frontier, seen = list(children.get(upstream_id, ())), {upstream_id}
        while frontier:
            nid = frontier.pop(0)
            if nid in seen:
                continue
            seen.add(nid)
            frontier.extend(children.get(nid, ()))
            with self._lock:  # read-modify-write must not race the dependent's own beacon writes
                if self._flag_one(nid, upstream_id, old_tag, new_tag):
                    flagged.append(nid)
        return flagged

    def _flag_one(self, node_id: str, upstream_id: str, old_tag: ExecTag, new_tag: ExecTag) -> bool:
        cur = self.read_exec_tag(node_id, allow_override=False)
        data = self.read_json(node_id)
        started = bool(data.get("started_at") or data.get("paused_mid_turn") or data.get("pending_audit"))
        if cur not in {ExecTag.RUNNING, ExecTag.PROCEED, ExecTag.KILL, ExecTag.ERROR} and not (
            cur in {ExecTag.PAUSED, ExecTag.STOPPED} and started
        ):
            return False
        inv = list(data.get("upstream_invalidated_by", []))
        inv.append({"upstream": upstream_id, "old_tag": old_tag.value, "new_tag": new_tag.value, "flipped_at": utc_now_iso()})
        data["upstream_invalidated_by"] = inv
        self.write_exec(node_id, cur, str(data.get("summary", "")), data)
        return True

    def snapshot_rows(self) -> list[dict[str, Any]]:
        """Read-only summary rows for CLI status and status.md (works without live DagSpec)."""
        nodes_meta: list[dict[str, Any]] = []
        if self._spec is not None:
            nodes_meta = [
                {"id": n.id, "lane": n.lane, "wave": n.wave, "title": n.title}
                for n in self._spec.nodes
            ]
        elif self.manifest_copy_path.is_file():
            try:
                snap = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
                nodes_meta = list(snap.get("nodes", []))
            except Exception:
                nodes_meta = []
        if not nodes_meta and self.beacons_dir.is_dir():
            for p in sorted(self.beacons_dir.glob("*.beacon")):
                stem = p.stem
                if "." in stem or stem == "STOP_ALL":
                    continue
                ej = self.read_json(stem)
                nodes_meta.append({"id": stem, "lane": ej.get("lane", "-"), "wave": ej.get("wave", 0), "title": ej.get("title", stem)})

        rows: list[dict[str, Any]] = []
        for m in nodes_meta:
            nid = m["id"]
            pt = self.read_plan_tag(nid)
            et = self.read_exec_tag(nid, allow_override=True)
            rt = self.read_review_tag(nid)
            ft = self.read_fix_tag(nid)
            ct = self.read_recheck_tag(nid)
            st = self.read_steal_tag(nid)
            ej = self.read_json(nid)
            rows.append(
                {
                    "id": nid,
                    "lane": m.get("lane", ej.get("lane", "-")),
                    "wave": m.get("wave", ej.get("wave", 0)),
                    "plan": pt.value if pt else "-",
                    "exec": et.value if et else "MISSING",
                    "override": self.has_override(nid),
                    "review": rt.value if rt else "MISSING",
                    "fix": ft.value if ft else "MISSING",
                    "recheck": ct.value if ct else "-",
                    "steal": st.value if st else "-",
                    "elapsed_s": ej.get("elapsed_s"),
                    "hard_invariants_ok": ej.get("hard_invariants_ok"),
                    "invalidated": bool(ej.get("upstream_invalidated_by")),
                    "summary": str(ej.get("summary") or ""),
                }
            )
        return rows

    def render_status_md(self) -> None:
        rows = self.snapshot_rows()
        if not rows:
            return
        name = self._spec.name if self._spec else self.run_dir.name
        flags: list[str] = []
        if self.stop_requested():
            flags.append("**STOP_ALL ACTIVE**")
        pl = self.paused_lanes()
        if pl:
            flags.append(f"**PAUSED ({', '.join(pl)})**")
        stop_note = (" | " + " | ".join(flags)) if flags else ""
        lines = [
            f"# fast-agent DAG Status — `{name}`",
            "",
            f"Updated: `{utc_now_iso()}`{stop_note}",
            "",
            "| ID | Lane | W | Plan | Exec | Review | Fix | Recheck | Steal | Elapsed | Hard OK | Summary |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            et = f"{r['exec']}*" if r["override"] else r["exec"]
            if r["invalidated"]:
                et += " (!)"
            dur = f"{r['elapsed_s']:.0f}s" if isinstance(r["elapsed_s"], (int, float)) else "-"
            hok = str(r["hard_invariants_ok"]) if r["hard_invariants_ok"] is not None else "-"
            summ = r["summary"].replace("|", "/").replace("\n", " ")[:85]
            lines.append(
                f"| `{r['id']}` | `{r['lane']}` | {r['wave']} | `{r['plan']}` | **{et}** | `{r['review']}` | `{r['fix']}` | `{r['recheck']}` | `{r['steal']}` | {dur} | {hok} | {summ} |"
            )
        lines.append("")
        try:
            atomic_write_text(self.status_md_path, "\n".join(lines))
        except OSError:
            pass
