"""Authoritative atomic beacon store, event log, session state, and status renderer."""

from __future__ import annotations

from collections.abc import Mapping
import datetime as dt
import json
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any

from .evidence import (
    ROLLBACK_GUIDANCE_FILENAME,
    archive_outputs,
    digest,
    input_digest,
    skill_file_drift,
    skill_file_hashes,
)
from .models import (
    DagSpec,
    DagValidationError,
    Deliverability,
    ExecTag,
    FixTag,
    NodeFixState,
    PlanTag,
    ReviewTag,
    SETTLED_EXEC_TAGS,
    StealTag,
    StopStatus,
    TERMINAL_EXEC_TAGS,
    TERMINAL_PLAN_TAGS,
    compute_provenance,
    topological_order,
    validate_safe_id,
)
from .run_lock import try_runner_lock


_TELEMETRY_REDACT_RX: dict[str, Any] = {}


def _get_telemetry_redact_rx() -> dict[str, Any]:
    if _TELEMETRY_REDACT_RX:
        return _TELEMETRY_REDACT_RX
    import re

    from .lineage import _ML_TOKEN_PREFIXES

    # Align CLI secret flag suffixes with `lineage.py` (including `--client-secret`, `--bearer-token`,
    # `--github-token`, `--hf-token`, `--x-api-key`, `--private-key`, `--signing-key`, etc.) while
    # preserving non-secret ML flags (`--eos-token`, `--pad-token`, `--bos-token`, `--max-tokens`).
    cli_secret_flag_body = (
        r"(?:"
        r"authorization|password|passwd|token|secret"
        r"|(?:[A-Z0-9_-]*[_-])?(?:authorization|api[_-]?key|secret(?:[_-]?key)?|private[_-]?key|signing[_-]?key|password|passwd)"
        r"|(?!(?:[A-Z0-9_-]*[_-])?(?:" + _ML_TOKEN_PREFIXES + r")[_-]token(?=$|[\s=]))[A-Z0-9_-]+[_-]token"
        r")"
    )
    already_redacted_val = r"(?!\"<REDACTED(?:_SECRET)?>\"|'<REDACTED(?:_SECRET)?>'|<REDACTED(?:_SECRET)?>(?:$|[\s,;}\]]))"

    _TELEMETRY_REDACT_RX.update(
        {
            # Standalone `token=<val>` or `token: <val>` (exempts `*_token` ML prefixes via negative lookbehind).
            "bare_token_kv": re.compile(
                r"(?i)(?<![A-Za-z0-9_-])([\"']?)(token)\1(\s*[:=]\s*)"
                + already_redacted_val
                + r"(\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
            ),
            # Inline two-token CLI secret flags (`--api-key <val>`, `--client-secret <val>`, `--github-token <val>`, etc.).
            "cli_two_token_secret": re.compile(
                r"(?i)(?<![A-Za-z0-9_-])"
                r"(--" + cli_secret_flag_body + r")"
                r"([ \t]+)"
                + already_redacted_val
                + r"(?!-)"
                r"(\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
            ),
            # Exact CLI secret flag token for argv-list two-token redaction.
            "cli_secret_flag": re.compile(r"(?i)^--" + cli_secret_flag_body + r"$"),
        }
    )
    return _TELEMETRY_REDACT_RX


def _redact_token_kv_match(match: Any) -> str:
    q: str = match.group(1)
    key: str = match.group(2)
    sep: str = match.group(3)
    val: str = match.group(4)
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return f"{q}{key}{q}{sep}{val[0]}<REDACTED>{val[0]}"
    return f"{q}{key}{q}{sep}<REDACTED>"


def _redact_cli_two_token_match(match: Any) -> str:
    flag: str = match.group(1)
    ws: str = match.group(2)
    val: str = match.group(3)
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return f"{flag}{ws}{val[0]}<REDACTED>{val[0]}"
    return f"{flag}{ws}<REDACTED>"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def redact_home_paths(value: str | Path) -> str:
    """Redact `$HOME`/personal home paths and embedded secret tokens from telemetry strings.

    Preserves `file:<path>` prefixes (avoiding false Windows drive-letter matches on `e:` + POSIX home prefix)
    and delegates cross-OS path + secret redaction to `fast_agent.lineage.redact_leaks`.
    """
    from .lineage import _replace_path_prefix, redact_leaks

    raw = os.fspath(value) if isinstance(value, Path) else str(value)
    if not raw:
        return ""
    if raw.startswith("file:"):
        return "file:" + redact_home_paths(raw[5:])
    s = raw
    home_raw = os.path.expanduser("~")
    if home_raw and home_raw != "~":
        for hcand in dict.fromkeys((os.path.realpath(home_raw), os.path.abspath(home_raw), home_raw)):
            s = _replace_path_prefix(s, hcand, "$HOME")
    s = redact_leaks(s)
    rx = _get_telemetry_redact_rx()
    s = rx["bare_token_kv"].sub(_redact_token_kv_match, s)
    s = rx["cli_two_token_secret"].sub(_redact_cli_two_token_match, s)
    return s


def _redact_sequence_items(items: list[Any] | tuple[Any, ...]) -> list[Any]:
    import math

    cli_flag_rx = _get_telemetry_redact_rx()["cli_secret_flag"]
    out: list[Any] = []
    idx = 0
    n = len(items)
    while idx < n:
        item = items[idx]
        redacted = redact_telemetry_value(item)
        out.append(redacted)
        if isinstance(item, str) and cli_flag_rx.fullmatch(item.strip()) and idx + 1 < n:
            nxt = items[idx + 1]
            if isinstance(nxt, str):
                stripped = nxt.strip()
                if stripped and not stripped.startswith("-"):
                    out.append("<REDACTED>")
                    idx += 2
                    continue
            elif isinstance(nxt, (int, float)) and not isinstance(nxt, bool):
                # Redact finite scalar secret values while letting NaN/Inf propagate so allow_nan=False fails closed.
                if math.isfinite(nxt):
                    out.append("<REDACTED>")
                    idx += 2
                    continue
        idx += 1
    return out


def redact_telemetry_value(value: Any) -> Any:
    """Recursively redact `$HOME`/personal paths and secret values across JSON-compatible telemetry."""
    if isinstance(value, Path):
        return redact_home_paths(value)
    if isinstance(value, str):
        return redact_home_paths(value)
    if isinstance(value, dict):
        from .lineage import _get_regexes

        secret_key_rx = _get_regexes()["secret_key_name"]
        out: dict[str, Any] = {}
        for k, v in value.items():
            rk = redact_home_paths(str(k))
            if secret_key_rx.fullmatch(rk.strip()):  # type: ignore[attr-defined]
                if v is None or (isinstance(v, str) and not v.strip()):
                    out[rk] = "" if isinstance(v, str) else None
                else:
                    out[rk] = "<REDACTED>"
            else:
                out[rk] = redact_telemetry_value(v)
        return out
    if isinstance(value, list):
        return _redact_sequence_items(value)
    if isinstance(value, tuple):
        return tuple(_redact_sequence_items(value))
    return value


def _safe_nonneg_int(raw: Any) -> int:
    """Safely parse a non-negative integer from beacon JSON (rejects booleans and corrupt scalars)."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw if raw >= 0 else 0
    if isinstance(raw, str):
        try:
            val = int(raw.strip())
        except ValueError:
            return 0
        return val if val >= 0 else 0
    return 0


def _safe_list_len(mapping: Mapping[str, Any], key: str) -> int:
    """Safely return length of a JSON list field (ignoring corrupt scalars/strings)."""
    val = mapping.get(key)
    return len(val) if isinstance(val, list) else 0


def format_fix_state_compact(fix_state: Mapping[str, Any] | NodeFixState | None) -> str:
    """Format active `NodeFixState` counters compactly (`sem=1,det=2,rst=1,sc`); empty when inactive."""
    if fix_state is None:
        return ""
    state = fix_state if isinstance(fix_state, NodeFixState) else NodeFixState.from_dict(fix_state)
    parts: list[str] = []
    if state.semantic_fix_round > 0:
        parts.append(f"sem={state.semantic_fix_round}")
    if state.det_fix_round > 0:
        parts.append(f"det={state.det_fix_round}")
    if state.reset_cycle > 0:
        parts.append(f"rst={state.reset_cycle}")
    if state.review_short_circuited:
        parts.append("sc")
    return ",".join(parts)


def compute_rollback_closure(spec: DagSpec, node_id: str) -> list[str]:
    """Return `[node_id, ...]` — target plus transitive downstream closure over `hard_deps` and `wait_review_of` in topological order."""
    validate_safe_id(node_id, "node")
    if node_id not in spec.node_by_id:
        raise DagValidationError(f"Unknown node {node_id!r} in DAG {spec.name!r}")
    dependents: dict[str, set[str]] = {}
    for node in spec.nodes:
        for dep in (*node.hard_deps, *node.wait_review_of):
            dependents.setdefault(dep, set()).add(node.id)
    closure_set: set[str] = {node_id}
    frontier: list[str] = [node_id]
    while frontier:
        cur = frontier.pop(0)
        for child in sorted(dependents.get(cur, ())):
            if child not in closure_set:
                closure_set.add(child)
                frontier.append(child)
    topo = topological_order(spec)
    ordered = [nid for nid in topo if nid in closure_set]
    if not ordered or ordered[0] != node_id:
        ordered = [node_id, *(nid for nid in ordered if nid != node_id)]
    return ordered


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


def parse_defense_tag(raw: str | None) -> Any:
    if not raw:
        return None
    from .defense_audit import DefenseTag

    try:
        return DefenseTag(raw.strip().upper())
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
        self.state_md_path = self.run_dir / "STATE.md"
        self.manifest_copy_path = self.run_dir / "dag_manifest.snapshot.json"
        self.holdout_status_path = self.beacons_dir / "holdout_status.json"
        self.run_integrity_path = self.beacons_dir / "run_integrity.json"
        self._spec = spec
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._lane_sessions: dict[str, dict[str, str]] = {}
        self._holdout_tallies: dict[str, Any] | None = None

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
        saved_digest = snap.get("input_digest")
        cur_digest = input_digest(spec)
        if saved_digest != cur_digest:
            # Preserve backward compatibility for pre-decoupling snapshots (no `skill_files` key)
            # whose referenced SKILL.md files have not changed; fail closed on any real input change.
            legacy_ok = (
                "skill_files" not in snap
                and saved_digest == input_digest(spec, include_skill_files=True)
            )
            if not legacy_ok:
                raise DagValidationError("Task inputs changed since launch. Start a fresh run.")
        if "defense_calibration_manifest_path" in snap:
            cur_manifest_cal = (
                str(spec.audit.defense_calibration_manifest_path)
                if spec.audit.defense_calibration_manifest_path is not None
                else None
            )
            if cur_manifest_cal != snap.get("defense_calibration_manifest_path"):
                raise DagValidationError("Task inputs changed since launch. Start a fresh run.")
        if spec.survey and snap.get("survey_digest"):
            self.load_survey(snap)
        return snap

    def detect_skill_drift(self, spec: DagSpec, snap: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return advisory SKILL.md drift records between launch snapshot and current disk state."""
        if snap is None:
            try:
                loaded = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
                snap = loaded if isinstance(loaded, Mapping) else {}
            except (OSError, ValueError):
                return []
        saved_skills = snap.get("skill_files")
        if not isinstance(saved_skills, Mapping):
            return []
        norm_saved = {redact_home_paths(str(k)): v for k, v in saved_skills.items()}
        norm_current = {redact_home_paths(str(k)): v for k, v in skill_file_hashes(spec).items()}
        return skill_file_drift(norm_saved, norm_current)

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
        for name in ("beacons", "history", "transcripts", "lanes", "defense_audits", "handoffs", *managed, *current):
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
            self._assert_lstat_reg(self.holdout_status_path, "Holdout status file")
            self._assert_lstat_reg(self.run_integrity_path, "Run integrity file")
            atomic_write_text(self.run_dir / ".initializing", self.run_id)
            self._lane_sessions.clear()
            self._holdout_tallies = None
            for path in (self.sessions_path, self.survey_path, self.beacons_dir / "failover_state.json",
                         self.holdout_status_path, self.run_integrity_path, self.run_dir / "steal_index.md", self.state_md_path, self.run_dir / "git_baseline.json",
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
            handoffs_dir = self.run_dir / "handoffs"
            if handoffs_dir.is_symlink():
                raise DagValidationError("Run directory entry must not be a symlink: handoffs")
            if handoffs_dir.exists():
                target = old / "handoffs"
                target.parent.mkdir(parents=True, exist_ok=True)
                handoffs_dir.replace(target)
            defense_dir = self.run_dir / "defense_audits"
            if defense_dir.is_symlink():
                raise DagValidationError("Run directory entry must not be a symlink: defense_audits")
            if defense_dir.is_dir():
                import stat as _stat

                monitor_file = defense_dir / "negative_control_monitor.json"
                monitor_lock = defense_dir / "negative_control_monitor.lock"
                monitor_present = False
                for mp, lbl in (
                    (monitor_file, "defense_audits/negative_control_monitor.json"),
                    (monitor_lock, "defense_audits/negative_control_monitor.lock"),
                ):
                    try:
                        st = os.lstat(mp)
                    except FileNotFoundError:
                        continue
                    if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISREG(st.st_mode):
                        raise DagValidationError(f"Run directory entry must be a regular file (not symlink/FIFO): {lbl}")
                    if mp == monitor_file:
                        monitor_present = True
                if monitor_present:
                    # Preserve cross-run EarlyKillNegativeControlMonitor state while archiving per-node audits.
                    for child in list(defense_dir.iterdir()):
                        if child.name in {"negative_control_monitor.json", "negative_control_monitor.lock"}:
                            continue
                        target = old / "defense_audits" / child.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        child.replace(target)
                else:
                    target = old / "defense_audits"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    defense_dir.replace(target)
            elif defense_dir.exists():
                target = old / "defense_audits"
                target.parent.mkdir(parents=True, exist_ok=True)
                defense_dir.replace(target)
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

        # Freeze inline `from_tickets` expansions inside run_dir so `--resume` and `fast-agent resume`
        # always reload the exact initial compiled prompts/nodes even after tk status/note mutations.
        eff_source_path = str(spec.source_path) if spec.source_path else None
        if spec.resolved_manifest_dict is not None:
            frozen_p = self.run_dir / "from_tickets.resolved.json"
            if not resume or not frozen_p.is_file():
                atomic_write_text(frozen_p, json.dumps(spec.resolved_manifest_dict, indent=2) + "\n")
            eff_source_path = str(frozen_p)

        cal_path_str = str(spec.audit.defense_calibration_path) if spec.audit.defense_calibration_path else None
        cal_cli_str = cal_path_str if (cal_path_str and spec.audit.defense_calibration_path_cli) else None
        cal_manifest_str = (
            str(spec.audit.defense_calibration_manifest_path)
            if spec.audit.defense_calibration_manifest_path is not None
            else None
        )
        cal_summary: dict[str, Any] | None = None
        if spec.audit.defense_calibration_path is not None and spec.audit.defense_calibration_path.is_file():
            try:
                from .defense_audit import load_negative_control_calibration

                cal_summary = load_negative_control_calibration(spec.audit.defense_calibration_path).to_dict()
            except Exception:
                cal_summary = None

        # Save a lightweight manifest snapshot for read-only `fast-agent status <run_dir>`.
        cur_skill_hashes = {redact_home_paths(str(k)): v for k, v in skill_file_hashes(spec).items()}
        launch_skill_hashes = (
            {redact_home_paths(str(k)): v for k, v in snap["skill_files"].items()}
            if (resume and isinstance(snap.get("skill_files"), dict))
            else cur_skill_hashes
        )
        redacted_skill_drift = skill_file_drift(launch_skill_hashes, cur_skill_hashes) if resume else []
        snapshot = {
            "run_id": self.run_id,
            "backend": mode,
            "survey": spec.survey,
            "survey_digest": snap.get("survey_digest"),
            "defense_audit_on_kill": spec.audit.defense_audit_on_kill,
            "defense_audit_on_kill_cli": spec.audit.defense_audit_on_kill_cli,
            "defense_calibration_path": cal_path_str,
            "defense_calibration_path_cli": cal_cli_str,
            "defense_calibration_manifest_path": cal_manifest_str,
            "defense_calibration_summary": cal_summary,
            "defense_witness_cmd_configured": bool(spec.audit.defense_witness_cmd),
            "defense_monitor_enabled": spec.audit.defense_monitor_enabled,
            "baseline_required": spec.audit.forbid_repo_edits and (
                snap.get("baseline_required", False) or bool(self.mode != "prepared" and self.run_active)
            ),
            "input_digest": input_digest(spec),
            "skill_files": launch_skill_hashes,
            "current_skill_files": cur_skill_hashes,
            "skill_drift": redacted_skill_drift,
            "steal_disabled": spec.steal.disabled,
            "tickets_sync": {
                "enabled": spec.tickets.enabled,
                "sync_status": spec.tickets.sync_status,
                "sync_notes": spec.tickets.sync_notes,
                "auto_close": spec.tickets.auto_close,
                "allow_agent_edits": spec.tickets.allow_agent_edits,
            },
            "name": spec.name,
            "source_path": eff_source_path,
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
                    "fw_priority": spec.fast_worker_priority_for(n),
                    "title": n.title,
                    "hard_deps": list(n.hard_deps),
                    "soft_deps": list(n.soft_deps),
                    "wait_review_of": list(n.wait_review_of),
                    "has_verifier": bool(n.verify_cmd or spec.audit.verify_cmd),
                    "review_enabled": n.review_enabled,
                    "fresh_confirm": n.fresh_confirm,
                    "tickets": list(n.tickets),
                }
                for n in spec.nodes
            ],
            "steal_enabled": spec.steal.enabled,
            "review_gating": spec.concurrency.review_gating,
            "provenance": compute_provenance(spec),
            "concurrency": {
                "max_exec": spec.concurrency.max_exec,
                "max_review": spec.concurrency.max_review,
                "max_fix": spec.concurrency.max_fix,
                "max_fix_rounds": spec.concurrency.max_fix_rounds,
                "recheck_after_fix": spec.concurrency.recheck_after_fix,
                "fresh_confirm_gates": spec.concurrency.fresh_confirm_gates,
            },
        }
        if spec.holdout_vault is not None:
            snapshot["holdout_vault"] = spec.holdout_vault.to_sanitized_dict()
        for node in spec.nodes:
            cur_exec = self.read_exec_tag(node.id, allow_override=False)
            prev_json = self.read_json(node.id) if resume else {}
            if resume and cur_exec == ExecTag.STOPPED and prev_json.get("paused_mid_turn"):
                # Stopped mid-turn: resume continues the saved session exactly like an immediate pause.
                self.write_exec(node.id, ExecTag.PAUSED, "Stopped mid-turn; resuming saved session", prev_json, render=False)
                continue
            if resume and (cur_exec in {ExecTag.PAUSED, ExecTag.WAITING_HW} or self.is_settled(node.id)):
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
            init_payload: dict[str, Any] = {
                "lane": node.lane,
                "wave": node.wave,
                "title": node.title,
                "hard_deps": list(node.hard_deps),
                "soft_deps": list(node.soft_deps),
            }
            if resume and (cur_exec == ExecTag.RUNNING or bool(prev_json.get("interrupted_wip"))):
                init_payload["interrupted_wip"] = True
            self.write_exec(
                node.id,
                init_tag,
                reason,
                init_payload,
                render=False,
                keep_flags=False,
            )
            self.reset_followups(spec, node, keep_paused=resume, render=False)
        atomic_write_text(self.manifest_copy_path, json.dumps(snapshot, indent=2) + "\n")
        (self.run_dir / ".initializing").unlink(missing_ok=True)
        self.render_status_md()
        self.render_state_md(stop_status="RUNNING", deliverability="WITHHELD")

    def reset_followups(self, spec: DagSpec, node: Any, *, keep_paused: bool, render: bool = True) -> None:
        """Fresh review/fix/recheck/steal beacons for a node whose exec is about to (re)run.

        Every new exec attempt calls this, so a revived or re-run node is always reviewed against its new result.
        `keep_paused` preserves a mid-turn review/steal checkpoint on resume.
        """
        defense_root = self.run_dir / "defense_audits"
        if defense_root.is_symlink():
            raise DagValidationError(f"Defense audit directory must not be a symlink: {node.id}")
        for stale in (
            f"{node.id}.recheck.beacon",
            f"{node.id}.recheck.beacon.json",
            f"{node.id}.confirm.beacon",
            f"{node.id}.confirm.beacon.json",
            f"{node.id}.defense.beacon",
            f"{node.id}.defense.beacon.json",
        ):
            (self.beacons_dir / stale).unlink(missing_ok=True)
        if defense_root.is_dir():
            defense_node_dir = defense_root / node.id
            if defense_node_dir.is_symlink():
                defense_node_dir.unlink(missing_ok=True)
            elif defense_node_dir.is_dir():
                archive_target = self.run_dir / "history" / "defense_audits" / node.id / uuid.uuid4().hex
                archive_target.parent.mkdir(parents=True, exist_ok=True)
                defense_node_dir.replace(archive_target)
            elif defense_node_dir.exists():
                defense_node_dir.unlink(missing_ok=True)
        if not (keep_paused and self.read_review_tag(node.id) == ReviewTag.PAUSED):
            self.write_review(
                node.id,
                ReviewTag.WAITING_EXEC if node.review_enabled else ReviewTag.SKIPPED,
                f"Awaiting {node.lane} exec" if node.review_enabled else "Review disabled",
                {"lane": node.lane},
                render=False,
            )
            if not (keep_paused and self.read_fix_tag(node.id) in {FixTag.PAUSED, FixTag.WAITING_HW}):
                self.forget_node_fix_reset_sessions(node.lane, node.id)
                self.write_fix(
                    node.id,
                    FixTag.WAITING_REVIEW if (node.review_enabled and node.fix_enabled) else FixTag.SKIPPED,
                    "Awaiting reviewer verdict" if (node.review_enabled and node.fix_enabled) else "Fixer disabled",
                    {"lane": node.lane},
                    render=False,
                )
        if not (keep_paused and self.read_steal_tag(node.id) in {StealTag.PAUSED, StealTag.WAITING_HW}):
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

    def saved_defense_audit_on_kill(self) -> bool:
        return self.prior_run().get("defense_audit_on_kill") is True

    def saved_defense_audit_on_kill_cli(self) -> bool:
        return self.prior_run().get("defense_audit_on_kill_cli") is True

    def saved_defense_calibration_path_cli(self) -> Path | None:
        raw = self.prior_run().get("defense_calibration_path_cli")
        return Path(raw) if isinstance(raw, str) and raw.strip() else None

    def saved_defense_calibration_manifest_path(self) -> Path | None:
        raw = self.prior_run().get("defense_calibration_manifest_path")
        return Path(raw) if isinstance(raw, str) and raw.strip() else None

    def read_defense_calibration_summary(self) -> dict[str, Any] | None:
        """Return persisted defense negative-control calibration summary from snapshot, if configured."""
        if not self.manifest_copy_path.is_file() or self.manifest_copy_path.is_symlink():
            return None
        try:
            snap = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(snap, dict):
            return None
        cal_sum = snap.get("defense_calibration_summary")
        cal_path = snap.get("defense_calibration_path")
        if isinstance(cal_sum, dict):
            return {"path": cal_path, **cal_sum}
        if isinstance(cal_path, str) and cal_path.strip():
            return {"path": cal_path}
        return None

    def read_defense_monitor(self) -> dict[str, Any] | None:
        """Read persisted cross-run `EarlyKillNegativeControlMonitor` state strictly read-only, if present.

        If the monitor file or lock exists as a symlink, FIFO, non-regular file, or corrupt JSON,
        returns an explicit fail-closed error payload instead of silently hiding the tamper as `None`.
        """
        monitor_path = self.run_dir / "defense_audits" / "negative_control_monitor.json"
        lock_path = monitor_path.with_suffix(".lock")
        has_entry = False
        for p in (monitor_path, lock_path):
            try:
                os.lstat(p)
                has_entry = True
            except FileNotFoundError:
                continue
            except OSError as exc:
                return {
                    "error": str(exc),
                    "killed": True,
                    "early_certify_possible": False,
                    "retirement_unlock_permitted": False,
                }
        if not has_entry:
            return None
        try:
            from .defense_audit import load_persisted_early_kill_monitor

            mon = load_persisted_early_kill_monitor(monitor_path)
            if mon is None:
                # Monitor state absent, but lock file exists: verify lock wasn't tampered with a symlink/FIFO.
                from .tournament import _assert_regular_or_absent

                _assert_regular_or_absent(lock_path, label="Defense monitor lock file")
                return None
            return mon.to_state_dict()
        except (OSError, ValueError) as exc:
            return {
                "error": str(exc),
                "killed": True,
                "early_certify_possible": False,
                "retirement_unlock_permitted": False,
            }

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

    def forget_node_fix_reset_sessions(self, lane_id: str, node_id: str) -> None:
        """Drop node-scoped clean-slate fix reset keys (`fix_reset_{node_id}_c*`) without touching lane exec/fix."""
        prefix = f"fix_reset_{node_id}_c"
        with self._lock:
            lane_map = self._lane_sessions.get(lane_id)
            if not lane_map:
                return
            stale = [
                k
                for k in lane_map
                if k.startswith(prefix) and k[len(prefix) :].isascii() and k[len(prefix) :].isdigit()
            ]
            if not stale:
                return
            for k in stale:
                lane_map.pop(k, None)
            atomic_write_text(self.sessions_path, json.dumps(self._lane_sessions, indent=2) + "\n")

    def is_review_short_circuited(self, node_id: str) -> bool:
        """True when a short-circuited pre-audit review/recheck still awaits a passing real blind LLM RECHECK."""
        rev = self.read_json(f"{node_id}.review")
        fix = self.read_json(f"{node_id}.fix")
        rck = self.read_json(f"{node_id}.recheck")
        rck_tag = self.read_recheck_tag(node_id)
        fix_round = _safe_nonneg_int(fix.get("round"))
        rck_round = _safe_nonneg_int(rck.get("round"))
        real_recheck_passed = (
            rck_tag in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}
            and not (rck.get("pre_audit_short_circuit") or rck.get("review_short_circuited"))
            and (rck_round == 0 or fix_round == 0 or rck_round == fix_round)
        )
        if real_recheck_passed:
            return False
        return bool(
            rev.get("pre_audit_short_circuit")
            or rev.get("review_short_circuited")
            or fix.get("post_audit_failed_retryable")
            or fix.get("review_short_circuited")
            or rck.get("pre_audit_short_circuit")
            or rck.get("review_short_circuited")
        )

    def read_fix_state(self, node_id: str) -> NodeFixState:
        """Read backward-compatible per-node fix-reset counters and short-circuit flag from beacon state."""
        base = NodeFixState.from_dict(self.read_json(f"{node_id}.fix"))
        return NodeFixState(
            semantic_fix_round=base.semantic_fix_round,
            det_fix_round=base.det_fix_round,
            reset_cycle=base.reset_cycle,
            review_short_circuited=self.is_review_short_circuited(node_id),
        )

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

    def write_confirm(self, node_id: str, tag: ReviewTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.confirm", tag.value, summary, payload, render=render)

    def write_steal(self, node_id: str, tag: StealTag, summary: str, payload: dict[str, Any], *, render: bool = True) -> None:
        validate_safe_id(node_id, "node")
        self._write_raw(f"{node_id}.steal", tag.value, summary, payload, render=render)

    def write_defense_audit(
        self,
        node_id: str,
        lane_id: str,
        verdict: Any,
        *,
        exec_tag: ExecTag,
        deterministic_physical_fail: bool,
        backend_invoked: bool,
        raw_markdown: str = "",
        elapsed_s: float = 0.0,
        calibration: Any = None,
        retirement: Any = None,
        witness_verification_status: str | None = None,
        staged_unanchored_snapshot: bool = False,
        run_dir_inside_repo_dir: bool | None = None,
        effective_provider: str | None = None,
        effective_model: str | None = None,
        failover_handoff: str | None = None,
        render: bool = True,
    ) -> dict[str, Path]:
        """Write strictly advisory T5-Reverse sidecar beacon & report WITHOUT touching canonical exec beacons."""
        validate_safe_id(node_id, "node")
        if verdict.can_override_to_proceed is not False or verdict.advisory_only is not True:
            raise ValueError("Defense audit sidecar MUST be strictly advisory-only (can_override_to_proceed=False)")
        defense_root = self.run_dir / "defense_audits"
        sidecar_dir = defense_root / node_id
        if defense_root.is_symlink() or sidecar_dir.is_symlink():
            raise DagValidationError(f"Defense audit directory must not be a symlink: {node_id}")
        if defense_root.exists() and not defense_root.is_dir():
            raise DagValidationError(f"Defense audit directory must be a directory: {node_id}")
        if sidecar_dir.exists() and not sidecar_dir.is_dir():
            raise DagValidationError(f"Defense audit node path must be a directory: {node_id}")

        if run_dir_inside_repo_dir is None and self._spec is not None:
            try:
                run_dir_inside_repo_dir = self.run_dir.resolve().is_relative_to(self._spec.repo_dir.resolve())
            except OSError:
                run_dir_inside_repo_dir = None

        ts = utc_now_iso()
        clean_summary = verdict.summary.replace("\n", " ").strip()
        payload: dict[str, Any] = {
            **verdict.to_dict(),
            "lane": lane_id,
            "exec_tag_preserved": exec_tag.value,
            "deterministic_physical_fail": bool(deterministic_physical_fail),
            "backend_invoked": bool(backend_invoked),
            "staged_unanchored_snapshot": bool(staged_unanchored_snapshot),
            "elapsed_s": round(float(elapsed_s), 3),
            "unanchored": True,
            "zero_board_access": True,
            "schema_version": 1,
            "tag": verdict.verdict.value,
            "summary": clean_summary,
            "updated_at": ts,
        }
        if run_dir_inside_repo_dir is not None:
            payload["run_dir_inside_repo_dir"] = bool(run_dir_inside_repo_dir)
        if witness_verification_status is not None:
            payload["witness_verification_status"] = witness_verification_status
        if calibration is not None:
            payload["calibration"] = calibration.to_dict()
        if retirement is not None:
            payload["retirement_eligibility"] = retirement.to_dict()
        if effective_provider:
            payload["effective_provider"] = effective_provider
        if effective_model:
            payload["effective_model"] = effective_model
        if failover_handoff:
            payload["failover_handoff"] = failover_handoff

        beacon_json_path = self.beacons_dir / f"{node_id}.defense.beacon.json"
        beacon_txt_path = self.beacons_dir / f"{node_id}.defense.beacon"
        sidecar_json_path = sidecar_dir / "defense_audit.json"
        sidecar_md_path = sidecar_dir / "defense_audit.md"
        serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

        with self._lock:
            atomic_write_text(beacon_json_path, serialized)
            atomic_write_text(beacon_txt_path, f"{verdict.verdict.value}\n{clean_summary}\nupdated_at={ts}\n")
            atomic_write_text(sidecar_json_path, serialized)
            if raw_markdown.strip():
                atomic_write_text(sidecar_md_path, raw_markdown.strip() + "\n")
            self._cv.notify_all()
        if render:
            self.render_status_md()

        out: dict[str, Path] = {
            "beacon": beacon_txt_path,
            "beacon_json": beacon_json_path,
            "sidecar_json": sidecar_json_path,
        }
        if raw_markdown.strip():
            out["sidecar_md"] = sidecar_md_path
        return out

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

    def read_confirm_tag(self, node_id: str) -> ReviewTag | None:
        return parse_review_tag(self._read_first_line(self.beacons_dir / f"{node_id}.confirm.beacon"))

    def read_steal_tag(self, node_id: str) -> StealTag | None:
        return parse_steal_tag(self._read_first_line(self.beacons_dir / f"{node_id}.steal.beacon"))

    def read_defense_audit_tag(self, node_id: str) -> Any:
        """Read advisory T5-Reverse tag from `{node_id}.defense.beacon`, if written."""
        return parse_defense_tag(self._read_first_line(self.beacons_dir / f"{node_id}.defense.beacon"))

    def read_defense_audit_json(self, node_id: str) -> dict[str, Any]:
        """Read advisory T5-Reverse JSON sidecar from `{node_id}.defense.beacon.json`."""
        return self.read_json(f"{node_id}.defense")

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

    def saved_tickets_sync(self) -> dict[str, Any] | None:
        """Return saved ticket sync flags from the prior run snapshot, if any."""
        if not self.manifest_copy_path.is_file():
            return None
        try:
            val = json.loads(self.manifest_copy_path.read_text(encoding="utf-8")).get("tickets_sync")
            return dict(val) if isinstance(val, dict) else None
        except Exception:
            return None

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

    def _read_runner_pid_safe(self) -> int:
        """Read `runner.pid` without following symlinks or blocking on FIFOs."""
        import stat

        pid_path = self.runner_pid_path()
        try:
            fd = os.open(pid_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except OSError:
            return -1
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return -1
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
                fd = -1
                return int(fh.read(64).strip())
        except (OSError, ValueError):
            return -1
        finally:
            if fd >= 0:
                os.close(fd)

    def _probe_runner_live_readonly(self) -> int | None:
        """Check whether a live runner owns `runner.lock` without creating any file."""
        import errno
        import fcntl
        import stat

        lock_path = self.run_dir / "runner.lock"
        if lock_path.is_symlink():
            raise DagValidationError(f"Refusing symlinked runner lock: {lock_path}")
        try:
            fd = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DagValidationError(f"Refusing symlinked runner lock: {lock_path}") from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise DagValidationError(f"Refusing non-regular runner lock: {lock_path}")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return self._read_runner_pid_safe()
            return None
        finally:
            os.close(fd)

    @staticmethod
    def _assert_lstat_dir(path: Path, label: str, *, required: bool = False) -> None:
        import stat

        try:
            st = os.lstat(path)
        except FileNotFoundError as exc:
            if required:
                raise DagValidationError(f"Missing required {label}: {path}") from exc
            return
        if stat.S_ISLNK(st.st_mode):
            raise DagValidationError(f"{label} must not be a symlink: {path.name}")
        if not stat.S_ISDIR(st.st_mode):
            raise DagValidationError(f"{label} must be a directory: {path.name}")

    @staticmethod
    def _assert_lstat_reg(path: Path, label: str) -> None:
        import stat

        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(st.st_mode):
            raise DagValidationError(f"{label} must not be a symlink: {path.name}")
        if not stat.S_ISREG(st.st_mode):
            raise DagValidationError(f"{label} must be a regular file: {path.name}")

    def _read_lane_sessions_disk(self) -> dict[str, dict[str, str]]:
        """Read `lane_sessions.json` safely with `O_NOFOLLOW` + `O_NONBLOCK` + `S_ISREG`."""
        import errno
        import stat

        try:
            fd = os.open(self.sessions_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return {}
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DagValidationError(f"Lane sessions file must not be a symlink: {self.sessions_path.name}") from exc
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise DagValidationError(f"Lane sessions file must be a regular file: {self.sessions_path.name}")
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                raw = json.loads(fh.read())
        except (ValueError, UnicodeDecodeError) as exc:
            raise DagValidationError(f"Unreadable lane_sessions.json at {self.sessions_path}: {exc}") from exc
        finally:
            if fd >= 0:
                os.close(fd)
        if not isinstance(raw, dict):
            raise DagValidationError(f"Invalid lane_sessions.json format at {self.sessions_path}")
        return {
            str(lid): {str(rk): str(rv) for rk, rv in roles.items()}
            for lid, roles in raw.items()
            if isinstance(roles, dict)
        }

    def _read_failover_state_disk(self) -> dict[str, Any] | None:
        """Read `beacons/failover_state.json` safely with `O_NOFOLLOW` + `O_NONBLOCK` + `S_ISREG`."""
        import errno
        import stat

        path = self.beacons_dir / "failover_state.json"
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DagValidationError(
                    f"Control file beacons/failover_state.json must not be a symlink: {path.name}"
                ) from exc
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise DagValidationError(
                    f"Control file beacons/failover_state.json must be a regular file: {path.name}"
                )
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                raw = json.loads(fh.read())
        except (ValueError, UnicodeDecodeError) as exc:
            raise DagValidationError(f"Unreadable beacons/failover_state.json at {path}: {exc}") from exc
        finally:
            if fd >= 0:
                os.close(fd)
        if not isinstance(raw, dict):
            raise DagValidationError(f"Invalid beacons/failover_state.json format at {path}")
        return raw

    @staticmethod
    def _rollback_shared_roles_for_lane(spec: DagSpec, lane: Any, aff_nodes: list[Any]) -> set[str]:
        is_forked = bool(lane.fork_from or spec.uses_survey(lane))
        shared_roles_needed: set[str] = set()
        for n in aff_nodes:
            if not n.command and not is_forked:
                shared_roles_needed.add("exec")
            if n.plan_enabled and spec.effective_planner(lane) is not None:
                shared_roles_needed.add("plan")
            if n.review_enabled and spec.effective_reviewer(lane) is not None:
                shared_roles_needed.add("review")
            if n.review_enabled and n.fix_enabled and spec.effective_fixer(lane) is not None:
                fix_key = "fix" if n.command else spec.fix_session_key(lane)
                if fix_key == "exec":
                    if not is_forked:
                        shared_roles_needed.add("exec")
                else:
                    shared_roles_needed.add("fix")
            if spec.steal_enabled_for(n):
                shared_roles_needed.add("steal")
        return shared_roles_needed

    @staticmethod
    def _session_key_matches_rollback(skey: str, shared_roles: set[str], aff_ids: set[str]) -> bool:
        if skey in shared_roles:
            return True
        return any(
            skey.endswith(f":{aid}")
            or (
                skey.startswith(f"fix_reset_{aid}_c")
                and skey[len(f"fix_reset_{aid}_c") :].isascii()
                and skey[len(f"fix_reset_{aid}_c") :].isdigit()
            )
            for aid in aff_ids
        )

    @classmethod
    def _prune_failover_state_for_rollback(
        cls,
        spec: DagSpec,
        closure: list[str],
        sessions_cleared: dict[str, list[str]],
        fo_data: dict[str, Any],
        *,
        rollback_ts: str,
    ) -> bool:
        """Prune stale rolled-back node families and cleared session metadata while preserving cooldowns/history/siblings."""
        closure_set = set(closure)
        changed = False
        for field in ("node_exec_family", "node_author_families"):
            mapping = fo_data.get(field)
            if isinstance(mapping, dict):
                for nid in closure_set:
                    if nid in mapping:
                        del mapping[nid]
                        changed = True

        affected_by_lane: dict[str, list[Any]] = {}
        for nid in closure:
            node = spec.node_by_id[nid]
            affected_by_lane.setdefault(node.lane, []).append(node)
        lane_rules: dict[str, tuple[set[str], set[str]]] = {}
        for lane_id, aff_nodes in affected_by_lane.items():
            lane = spec.lane_by_id[lane_id]
            lane_rules[lane_id] = (
                cls._rollback_shared_roles_for_lane(spec, lane, aff_nodes),
                {n.id for n in aff_nodes},
            )
        cleared_pairs: set[tuple[str, str]] = {
            (lane_id, skey) for lane_id, keys in sessions_cleared.items() for skey in keys
        }

        def _is_stale_session(lane_id: str, skey: str) -> bool:
            if (lane_id, skey) in cleared_pairs:
                return True
            rule = lane_rules.get(lane_id)
            if rule is None:
                return False
            return cls._session_key_matches_rollback(skey, rule[0], rule[1])

        sp_map = fo_data.get("session_providers")
        if isinstance(sp_map, dict):
            stale_sp = [
                k
                for k in list(sp_map)
                if isinstance(k, str)
                and "::" in k
                and _is_stale_session(*k.split("::", 1))
            ]
            for k in stale_sp:
                del sp_map[k]
                changed = True

        ss_map = fo_data.get("session_started_at")
        if isinstance(ss_map, dict):
            stale_ss: list[str] = []
            for k in list(ss_map):
                if not isinstance(k, str):
                    continue
                parts = k.split("::", 2)
                if len(parts) >= 2 and _is_stale_session(parts[0], parts[1]):
                    stale_ss.append(k)
            for k in stale_ss:
                del ss_map[k]
                changed = True

        if changed:
            fo_data["updated_at"] = rollback_ts
        return changed

    def _plan_rollback_sessions(
        self,
        spec: DagSpec,
        node_id: str,
        closure: list[str],
    ) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
        """Compute safe stale-session drops on affected lanes while protecting same-lane active checkpoints."""
        closure_set = set(closure)
        sessions = self._read_lane_sessions_disk()
        updated: dict[str, dict[str, str]] = {lid: dict(roles) for lid, roles in sessions.items()}
        cleared: dict[str, list[str]] = {}

        affected_by_lane: dict[str, list[Any]] = {}
        for nid in closure:
            node = spec.node_by_id[nid]
            affected_by_lane.setdefault(node.lane, []).append(node)

        for lane_id, aff_nodes in affected_by_lane.items():
            lane = spec.lane_by_id[lane_id]
            is_forked = bool(lane.fork_from or spec.uses_survey(lane))
            shared_roles_needed = self._rollback_shared_roles_for_lane(spec, lane, aff_nodes)

            # Fail closed if an unaffected sibling on the same lane holds an active mid-turn
            # PAUSED/WAITING_HW checkpoint sharing any role session key that a rolled-back node will run.
            for sib_id in lane.nodes:
                if sib_id in closure_set:
                    continue
                sib_node = spec.node_by_id[sib_id]
                conflicts: list[tuple[str, str]] = []
                cur_exec = self.read_exec_tag(sib_id, allow_override=False)
                ej = self.read_json(sib_id)
                if cur_exec in {ExecTag.PAUSED, ExecTag.WAITING_HW, ExecTag.STOPPED} and (
                    ej.get("paused_mid_turn") or ej.get("waiting_hw")
                ):
                    sib_exec_key = f"exec:{sib_id}" if is_forked else "exec"
                    conflicts.append(("exec", sib_exec_key))
                if self.read_plan_tag(sib_id) == PlanTag.PAUSED and self.read_json(f"{sib_id}.plan").get("paused_mid_turn"):
                    conflicts.append(("plan", "plan"))
                if self.read_review_tag(sib_id) == ReviewTag.PAUSED and self.read_json(f"{sib_id}.review").get("paused_mid_turn"):
                    conflicts.append(("review", "review"))
                if self.read_recheck_tag(sib_id) == ReviewTag.PAUSED and self.read_json(f"{sib_id}.recheck").get("paused_mid_turn"):
                    conflicts.append(("recheck", "review"))
                ftag = self.read_fix_tag(sib_id)
                fj = self.read_json(f"{sib_id}.fix")
                if ftag in {FixTag.PAUSED, FixTag.WAITING_HW} and (fj.get("paused_mid_turn") or fj.get("waiting_hw")):
                    sib_fix_key = str(fj.get("session") or ("fix" if sib_node.command else spec.fix_session_key(lane)))
                    if sib_fix_key == "exec" and is_forked:
                        sib_fix_key = f"exec:{sib_id}"
                    conflicts.append(("fix", sib_fix_key))
                stag = self.read_steal_tag(sib_id)
                sj = self.read_json(f"{sib_id}.steal")
                if stag in {StealTag.PAUSED, StealTag.WAITING_HW} and (sj.get("paused_mid_turn") or sj.get("waiting_hw")):
                    conflicts.append(("steal", "steal"))
                for role_lbl, skey in conflicts:
                    if skey in shared_roles_needed:
                        raise DagValidationError(
                            f"Cannot roll back {node_id!r}: unaffected same-lane sibling {sib_id!r} on lane {lane_id!r} "
                            f"holds an active mid-turn {role_lbl} checkpoint sharing session key {skey!r}. "
                            f"Finish/resume {sib_id!r} or roll it back first."
                        )

            lane_map = updated.get(lane_id)
            if not lane_map:
                continue
            aff_ids = {n.id for n in aff_nodes}
            drop_keys = sorted(
                k
                for k in list(lane_map)
                if self._session_key_matches_rollback(k, shared_roles_needed, aff_ids)
            )
            if drop_keys:
                for k in drop_keys:
                    lane_map.pop(k, None)
                cleared[lane_id] = drop_keys

        return updated, cleared

    def _dep_review_settled_for_rollback(self, spec: DagSpec, dep_id: str) -> bool:
        """Return whether an unaffected upstream dependency's review gate is already satisfied."""
        if spec.concurrency.review_gating == "none":
            return True
        if self.has_override(dep_id):
            return True
        dep_node = spec.node_by_id.get(dep_id)
        if dep_node is None or not dep_node.review_enabled:
            return True
        dep_lane = spec.lane_by_id.get(dep_node.lane)
        if dep_lane is None or spec.effective_reviewer(dep_lane) is None:
            return True
        needs_confirm = dep_node.fresh_confirm or spec.concurrency.fresh_confirm_gates
        rtag = self.read_review_tag(dep_id)
        if rtag in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES, ReviewTag.SKIPPED}:
            if needs_confirm:
                return self.read_confirm_tag(dep_id) in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES, ReviewTag.SKIPPED}
            return True
        if rtag == ReviewTag.NEEDS_FIX:
            ftag = self.read_fix_tag(dep_id)
            if ftag in {FixTag.FIXED, FixTag.REFUTED}:
                fix_round = int(self.read_json(f"{dep_id}.fix").get("round") or 1)
                recheck_round = int(self.read_json(f"{dep_id}.recheck").get("round") or 0)
                ok = (
                    True
                    if (not spec.concurrency.recheck_after_fix and ftag == FixTag.FIXED)
                    else (
                        self.read_recheck_tag(dep_id) in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}
                        and recheck_round == fix_round
                    )
                )
                if ok and needs_confirm:
                    return self.read_confirm_tag(dep_id) in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES, ReviewTag.SKIPPED}
                return ok
        return False

    def _validate_rollback_pre_snapshot(self, *, check_survey: bool) -> None:
        """Verify snapshot & control files via `os.lstat` BEFORE reading them (prevents symlink/FIFO hangs)."""
        self._assert_lstat_dir(self.beacons_dir, "Beacons directory", required=True)
        self._assert_lstat_reg(self.manifest_copy_path, "Run manifest snapshot")
        if check_survey:
            self._assert_lstat_reg(self.survey_path, "Saved survey")

    def _validate_rollback_paths(self, closure: list[str], run_id: str) -> None:
        """Fail closed before mutating if any control or affected node path is a symlink, FIFO, or wrong file type."""
        self._assert_lstat_dir(self.beacons_dir, "Beacons directory", required=True)
        if (self.run_dir / ".initializing").exists() or (self.run_dir / ".initializing").is_symlink():
            raise DagValidationError(f"No initialized run at {self.run_dir}")

        history_root = self.run_dir / "history"
        history_defense = history_root / "defense_audits"
        defense_root = self.run_dir / "defense_audits"
        self._assert_lstat_dir(history_root, "History directory")
        self._assert_lstat_dir(history_defense, "History defense_audits directory")
        self._assert_lstat_dir(defense_root, "Defense audits directory")

        for reg_name in (
            "events.jsonl",
            "status.md",
            "STATE.md",
            "runner.lock",
            "runner.pid",
            "dag_manifest.snapshot.json",
            "lane_sessions.json",
        ):
            self._assert_lstat_reg(self.run_dir / reg_name, f"Control file {reg_name}")
        self._assert_lstat_reg(
            self.beacons_dir / "failover_state.json",
            "Control file beacons/failover_state.json",
        )
        self._assert_lstat_reg(
            self.holdout_status_path,
            "Control file beacons/holdout_status.json",
        )
        self._assert_lstat_reg(
            self.run_integrity_path,
            "Control file beacons/run_integrity.json",
        )

        for aux_name in (".hw_wait", ".retries"):
            aux_root = self.beacons_dir / aux_name
            self._assert_lstat_dir(aux_root, f"Control directory {aux_name}")
            if aux_root.is_dir():
                self._assert_lstat_dir(aux_root / run_id, f"Control directory {aux_name}/{run_id}")

        beacon_suffixes = (
            ".beacon",
            ".beacon.json",
            ".override.beacon",
            ".plan.beacon",
            ".plan.beacon.json",
            ".review.beacon",
            ".review.beacon.json",
            ".fix.beacon",
            ".fix.beacon.json",
            ".recheck.beacon",
            ".recheck.beacon.json",
            ".confirm.beacon",
            ".confirm.beacon.json",
            ".steal.beacon",
            ".steal.beacon.json",
            ".defense.beacon",
            ".defense.beacon.json",
        )
        for nid in closure:
            ndir = self.run_dir / nid
            self._assert_lstat_dir(ndir, f"Node directory {nid}")
            self._assert_lstat_dir(history_root / nid, f"History node directory {nid}")
            self._assert_lstat_dir(history_defense / nid, f"History defense_audits directory {nid}")
            if defense_root.is_dir():
                self._assert_lstat_dir(defense_root / nid, f"Defense audit directory {nid}")
            if ndir.is_dir():
                self._assert_lstat_reg(ndir / ROLLBACK_GUIDANCE_FILENAME, f"Rollback guidance {nid}/{ROLLBACK_GUIDANCE_FILENAME}")
            for suffix in beacon_suffixes:
                self._assert_lstat_reg(self.beacons_dir / f"{nid}{suffix}", f"Beacon file {nid}{suffix}")

    def rollback_closure(
        self,
        spec: DagSpec,
        node_id: str,
        *,
        reason: str,
        repair_guidance: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Atomically roll back `node_id` and its transitive `hard_deps`/`wait_review_of` downstream closure.

        Unaffected sibling branches (beacons, outputs, hashes, and unaffected lane sessions) remain 100% untouched.
        Stale warm sessions on affected lanes are safely cleared (failing closed if an unaffected same-lane sibling
        holds an active mid-turn PAUSED/WAITING_HW checkpoint on a shared role session).
        Refuses to mutate an active run while a live runner holds `runner.lock`.
        When `dry_run=True`, returns the exact rollback plan with zero filesystem writes.
        """
        import shutil

        from .lineage import atomic_write_text as strict_atomic_write_text, redact_leaks

        closure = compute_rollback_closure(spec, node_id)
        closure_set = set(closure)
        topo = topological_order(spec)
        downstream = [nid for nid in closure if nid != node_id]
        unaffected = [nid for nid in topo if nid not in closure_set]

        if not isinstance(reason, str) or not reason.strip():
            raise DagValidationError("Rollback requires a non-empty reason")
        clean_reason = redact_leaks(reason, repo_dir=spec.repo_dir, run_dir=self.run_dir).replace("\n", " ").strip()
        if not clean_reason:
            raise DagValidationError("Rollback requires a non-empty reason")

        if repair_guidance is not None and not isinstance(repair_guidance, str):
            raise DagValidationError(f"repair_guidance must be a string or None, got {type(repair_guidance).__name__}")
        clean_guidance = (
            redact_leaks(repair_guidance, repo_dir=spec.repo_dir, run_dir=self.run_dir).strip()
            if repair_guidance is not None
            else ""
        )

        def _validate_snapshot_and_paths() -> str:
            self._validate_rollback_pre_snapshot(check_survey=bool(spec.survey))
            snap = self.validate_resume(spec, "prepared")
            prior_ids = {item["id"] for item in snap.get("nodes", [])}
            missing_in_snap = sorted(closure_set - prior_ids)
            if missing_in_snap:
                raise DagValidationError(
                    f"Rollback closure nodes missing from run snapshot at {self.run_dir}: {missing_in_snap}"
                )
            rid = str(snap["run_id"])
            self._validate_rollback_paths(closure, rid)
            return rid

        run_id = _validate_snapshot_and_paths()

        def _compute_plan() -> tuple[
            dict[str, ExecTag],
            dict[str, ExecTag | None],
            list[str],
            list[str],
            dict[str, dict[str, str]],
            dict[str, list[str]],
        ]:
            updated_sessions, sessions_cleared = self._plan_rollback_sessions(spec, node_id, closure)
            reset_tags_map: dict[str, ExecTag] = {}
            prev_tags_map: dict[str, ExecTag | None] = {}
            overrides_to_clear: list[str] = []
            nodes_with_outputs: list[str] = []
            for nid in closure:
                node = spec.node_by_id[nid]
                prev_tags_map[nid] = self.read_exec_tag(nid, allow_override=True)
                hard_ready = all(
                    (d not in closure_set) and (self.read_exec_tag(d, allow_override=True) == ExecTag.PROCEED)
                    for d in node.hard_deps
                )
                soft_ready = all(
                    (d not in closure_set)
                    and (
                        self.read_exec_tag(d, allow_override=True) in SETTLED_EXEC_TAGS
                        or (self.has_override(d) and self.read_exec_tag(d, allow_override=True) in TERMINAL_EXEC_TAGS)
                    )
                    for d in node.soft_deps
                )
                no_active_fix = all(
                    (d not in closure_set)
                    and not (
                        self.read_fix_tag(d) in {FixTag.RUNNING, FixTag.PAUSED, FixTag.WAITING_HW}
                        and not self.has_override(d)
                    )
                    for d in node.all_deps
                )
                reviews_ready = all(
                    (d not in closure_set) and self._dep_review_settled_for_rollback(spec, d)
                    for d in node.wait_review_of
                )
                reset_tags_map[nid] = (
                    ExecTag.READY if (hard_ready and soft_ready and no_active_fix and reviews_ready) else ExecTag.WAITING_DEPS
                )
                if self.has_override(nid):
                    overrides_to_clear.append(nid)
                ndir = self.run_dir / nid
                if ndir.is_dir() and any(ndir.iterdir()):
                    nodes_with_outputs.append(nid)
            return reset_tags_map, prev_tags_map, overrides_to_clear, nodes_with_outputs, updated_sessions, sessions_cleared

        guidance_path = self.run_dir / node_id / ROLLBACK_GUIDANCE_FILENAME

        if dry_run:
            live_pid = self._probe_runner_live_readonly()
            if live_pid is not None:
                raise RunnerBusyError(
                    f"Another fast-agent runner (pid={live_pid}) owns {self.run_dir}; refusing rollback while runner is active."
                )
            reset_tags, prev_tags, overrides_cleared, archived_nodes, _updated_sessions, sessions_cleared = _compute_plan()
            return {
                "run_dir": str(self.run_dir),
                "run_id": run_id,
                "target_node": node_id,
                "reason": clean_reason,
                "dry_run": True,
                "closure": list(closure),
                "downstream_nodes": list(downstream),
                "unaffected_nodes": list(unaffected),
                "reset_tags": {nid: tag.value for nid, tag in reset_tags.items()},
                "previous_tags": {nid: (tag.value if tag is not None else None) for nid, tag in prev_tags.items()},
                "overrides_cleared": overrides_cleared,
                "archived_nodes": archived_nodes,
                "sessions_cleared": sessions_cleared,
                "guidance_path": str(guidance_path) if clean_guidance else None,
                "guidance_written": False,
            }

        lock = self.acquire_runner_lock()
        try:
            # Re-verify snapshot, input_digest, and symlink/FIFO invariants AFTER acquiring runner.lock (zero TOCTOU).
            run_id = _validate_snapshot_and_paths()

            with self._lock:
                self._spec = spec
                self.run_id = run_id
                reset_tags, prev_tags, overrides_cleared, archived_nodes, updated_sessions, sessions_cleared = _compute_plan()
                failover_state_data = self._read_failover_state_disk()
                rollback_ts = utc_now_iso()

                for nid in closure:
                    node = spec.node_by_id[nid]
                    ndir = self.run_dir / nid
                    if ndir.is_dir():
                        archive_outputs(ndir, preserve_host=False)
                    ndir.mkdir(parents=True, exist_ok=True)

                    # Clear stale hardware park / retry control state ONLY for affected nodes.
                    for aux_name in (".hw_wait", ".retries"):
                        node_aux = self.beacons_dir / aux_name / run_id / nid
                        if node_aux.is_symlink():
                            node_aux.unlink(missing_ok=True)
                        elif node_aux.is_dir():
                            shutil.rmtree(node_aux)
                        elif node_aux.exists():
                            node_aux.unlink(missing_ok=True)

                    self.clear_override(nid)
                    self.reset_followups(spec, node, keep_paused=False, render=False)
                    self.write_plan(
                        nid,
                        PlanTag.WAITING_DEPS if node.plan_enabled else PlanTag.SKIPPED,
                        (
                            f"Pipelined deep-plan after {', '.join(node.plan_after)}"
                            if (node.plan_enabled and node.plan_after)
                            else ("Ready for pipelined deep-plan" if node.plan_enabled else "Mini-planner disabled")
                        ),
                        {"lane": node.lane, "rolled_back_from": node_id},
                        render=False,
                    )
                    new_tag = reset_tags[nid]
                    summary_prefix = (
                        f"Rolled back target ({clean_reason})"
                        if nid == node_id
                        else f"Rolled back downstream of {node_id} ({clean_reason})"
                    )
                    self.write_exec(
                        nid,
                        new_tag,
                        summary_prefix[:240],
                        {
                            "lane": node.lane,
                            "wave": node.wave,
                            "title": node.title,
                            "hard_deps": list(node.hard_deps),
                            "soft_deps": list(node.soft_deps),
                            "rolled_back_from": node_id,
                            "rollback_reason": clean_reason,
                            "rolled_back_at": rollback_ts,
                        },
                        render=False,
                        keep_flags=False,
                    )

                # Drop stale warm sessions on affected lanes while keeping unaffected lanes untouched.
                self._lane_sessions = updated_sessions
                if sessions_cleared:
                    strict_atomic_write_text(
                        self.sessions_path,
                        json.dumps(updated_sessions, indent=2) + "\n",
                    )

                # Prune stale node family and cleared session metadata from beacons/failover_state.json.
                if failover_state_data is not None and self._prune_failover_state_for_rollback(
                    spec, closure, sessions_cleared, failover_state_data, rollback_ts=rollback_ts
                ):
                    strict_atomic_write_text(
                        self.beacons_dir / "failover_state.json",
                        json.dumps(failover_state_data, indent=2) + "\n",
                    )

                guidance_written = False
                if clean_guidance:
                    self._assert_lstat_reg(guidance_path, f"Rollback guidance {node_id}/{ROLLBACK_GUIDANCE_FILENAME}")
                    strict_atomic_write_text(guidance_path, clean_guidance + "\n", staging_dir=self.run_dir)
                    guidance_written = True

                self.log_event(
                    "ROLLBACK_CLOSURE",
                    node_id,
                    reason=clean_reason,
                    closure=list(closure),
                    downstream_nodes=list(downstream),
                    unaffected_nodes=list(unaffected),
                    reset_tags={nid: tag.value for nid, tag in reset_tags.items()},
                    previous_tags={nid: (tag.value if tag is not None else None) for nid, tag in prev_tags.items()},
                    overrides_cleared=list(overrides_cleared),
                    archived_nodes=list(archived_nodes),
                    sessions_cleared=sessions_cleared,
                    guidance_written=guidance_written,
                )
                self.render_status_md()

            return {
                "run_dir": str(self.run_dir),
                "run_id": run_id,
                "target_node": node_id,
                "reason": clean_reason,
                "dry_run": False,
                "closure": list(closure),
                "downstream_nodes": list(downstream),
                "unaffected_nodes": list(unaffected),
                "reset_tags": {nid: tag.value for nid, tag in reset_tags.items()},
                "previous_tags": {nid: (tag.value if tag is not None else None) for nid, tag in prev_tags.items()},
                "overrides_cleared": overrides_cleared,
                "archived_nodes": archived_nodes,
                "sessions_cleared": sessions_cleared,
                "guidance_path": str(guidance_path) if guidance_written else None,
                "guidance_written": guidance_written,
            }
        finally:
            self.release_runner_lock(lock)

    def _flag_one(self, node_id: str, upstream_id: str, old_tag: ExecTag, new_tag: ExecTag) -> bool:
        cur = self.read_exec_tag(node_id, allow_override=False)
        data = self.read_json(node_id)
        started = bool(data.get("started_at") or data.get("paused_mid_turn") or data.get("pending_audit"))
        if cur not in {ExecTag.RUNNING, ExecTag.WAITING_HW, ExecTag.PROCEED, ExecTag.KILL, ExecTag.ERROR} and not (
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
            ft_confirm = self.read_confirm_tag(nid)
            dt_defense = self.read_defense_audit_tag(nid)
            st = self.read_steal_tag(nid)
            ej = self.read_json(nid)
            fix_state = self.read_fix_state(nid)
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
                    "fix_state": fix_state.to_dict(),
                    "recheck": ct.value if ct else "-",
                    "confirm": ft_confirm.value if ft_confirm else "-",
                    "defense": dt_defense.value if dt_defense else "-",
                    "steal": st.value if st else "-",
                    "elapsed_s": ej.get("elapsed_s"),
                    "hard_invariants_ok": ej.get("hard_invariants_ok"),
                    "invalidated": bool(ej.get("upstream_invalidated_by")),
                    "summary": redact_home_paths(str(ej.get("summary") or "")),
                }
            )
        return rows

    def _read_manifest_snapshot_readonly(self) -> dict[str, Any]:
        """Read `dag_manifest.snapshot.json` strictly read-only without raising on missing/corrupt files."""
        if not self.manifest_copy_path.is_file() or self.manifest_copy_path.is_symlink():
            return {}
        try:
            raw = json.loads(self.manifest_copy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _live_runner_pid_readonly(self) -> int | None:
        """Probe live runner PID without creating `runner.lock` or raising on malformed lock files."""
        try:
            return self._probe_runner_live_readonly()
        except (DagValidationError, OSError):
            return None

    def is_review_unresolved(
        self,
        node_id: str,
        *,
        recheck_after_fix: bool | None = None,
        fresh_confirm: bool | None = None,
    ) -> bool:
        """True when review failed, NEEDS_FIX was never resolved, or required fresh confirm rejected."""
        rtag = self.read_review_tag(node_id)
        if rtag == ReviewTag.ERROR:
            return True
        if rtag == ReviewTag.NEEDS_FIX:
            ftag = self.read_fix_tag(node_id)
            if ftag not in {FixTag.FIXED, FixTag.REFUTED}:
                return True
            if recheck_after_fix is None:
                if self._spec is not None:
                    recheck_after_fix = self._spec.concurrency.recheck_after_fix
                else:
                    snap = self._read_manifest_snapshot_readonly()
                    conc = snap.get("concurrency") if isinstance(snap.get("concurrency"), dict) else {}
                    recheck_after_fix = bool(conc.get("recheck_after_fix", True))
            effective_recheck = (
                bool(recheck_after_fix)
                or ftag == FixTag.REFUTED
                or self.is_review_short_circuited(node_id)
            )
            if effective_recheck and self.read_recheck_tag(node_id) not in {
                ReviewTag.PASS,
                ReviewTag.PASS_WITH_NOTES,
            }:
                return True
        check_confirm = True if fresh_confirm is None else bool(fresh_confirm)
        if check_confirm:
            ctag = self.read_confirm_tag(node_id)
            if ctag in {ReviewTag.NEEDS_FIX, ReviewTag.ERROR}:
                return True
        return False

    def parked_hw_jobs(self, rows: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
        """Collect deduplicated parked `WAITING_HW` job IDs from node beacons and `.hw_wait` handoffs."""
        eff_rows = self.snapshot_rows() if rows is None else rows
        seen: set[tuple[str, str, str]] = set()
        parked: list[dict[str, str]] = []

        def _add(nid: str, role: str, raw_jid: Any) -> None:
            jid = redact_home_paths(str(raw_jid or "").strip())
            if not jid:
                return
            key = (nid, role, jid)
            if key not in seen:
                seen.add(key)
                parked.append({"node": nid, "role": role, "job_id": jid})

        for r in eff_rows:
            nid = str(r["id"])
            for role, col, stem in (
                ("exec", "exec", nid),
                ("fix", "fix", f"{nid}.fix"),
                ("steal", "steal", f"{nid}.steal"),
            ):
                if r.get(col) == "WAITING_HW":
                    data = self.read_json(stem)
                    raw_jobs = data.get("hw_jobs")
                    if isinstance(raw_jobs, list):
                        for item in raw_jobs:
                            _add(nid, role, item)

        snap = self._read_manifest_snapshot_readonly()
        rid = self.run_id or str(snap.get("run_id") or "")
        if rid:
            hw_root = self.beacons_dir / ".hw_wait" / rid
            if hw_root.is_dir() and not hw_root.is_symlink():
                from .hw import read_hw_wait_file

                try:
                    node_dirs = sorted(hw_root.iterdir(), key=lambda p: p.name)
                except OSError:
                    node_dirs = []
                for ndir in node_dirs:
                    if not ndir.is_dir() or ndir.is_symlink():
                        continue
                    try:
                        role_files = sorted(ndir.glob("*.json"), key=lambda p: p.name)
                    except OSError:
                        continue
                    for rfile in role_files:
                        if (
                            rfile.is_symlink()
                            or not rfile.is_file()
                            or rfile.name.endswith(".last.json")
                            or rfile.name.startswith(".")
                            or rfile.stem not in {"exec", "fix", "steal"}
                        ):
                            continue
                        payload = read_hw_wait_file(rfile)
                        if not payload:
                            continue
                        for jrec in payload.get("jobs") or ():
                            if isinstance(jrec, dict) and jrec.get("job_id"):
                                _add(ndir.name, rfile.stem, jrec["job_id"])
        return parked

    def steal_index_tally(self, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Tally `/steal` follow-up outcomes and whether `steal_index.md` is present."""
        eff_rows = self.snapshot_rows() if rows is None else rows
        harvested = rind = error = active = skipped = 0
        for r in eff_rows:
            tag = str(r.get("steal") or "-")
            if tag == StealTag.HARVESTED.value:
                harvested += 1
            elif tag == StealTag.RIND.value:
                rind += 1
            elif tag == StealTag.ERROR.value:
                error += 1
            elif tag in {
                StealTag.WAITING.value,
                StealTag.RUNNING.value,
                StealTag.PAUSED.value,
                StealTag.WAITING_HW.value,
            }:
                active += 1
            elif tag == StealTag.SKIPPED.value:
                skipped += 1
        index_path = self.run_dir / "steal_index.md"
        index_present = index_path.is_file() and not index_path.is_symlink()
        return {
            "harvested": harvested,
            "rind": rind,
            "error": error,
            "active": active,
            "skipped": skipped,
            "index_present": index_present,
        }

    def compute_run_health(
        self,
        *,
        rows: list[dict[str, Any]] | None = None,
        stop_status: str | None = None,
        deliverability: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Single authoritative run-health summary shared by `STATE.md` and `status --json`."""
        eff_rows = self.snapshot_rows() if rows is None else rows
        snap = self._read_manifest_snapshot_readonly()
        conc = snap.get("concurrency") if isinstance(snap.get("concurrency"), dict) else {}
        recheck_on = (
            self._spec.concurrency.recheck_after_fix
            if self._spec is not None
            else bool(conc.get("recheck_after_fix", True))
        )

        exec_counts: dict[str, int] = {}
        defense_counts: dict[str, int] = {}
        p0_open = 0
        p1_open = 0
        for r in eff_rows:
            ex_val = str(r.get("exec") or "MISSING")
            exec_counts[ex_val] = exec_counts.get(ex_val, 0) + 1
            dv = str(r.get("defense") or "-")
            defense_counts[dv] = defense_counts.get(dv, 0) + 1
            nid = str(r["id"])
            # Tally open findings from the active unresolved stage (confirm -> recheck -> review).
            stage_json: dict[str, Any] | None = None
            if r.get("confirm") in {ReviewTag.NEEDS_FIX.value, ReviewTag.ERROR.value}:
                stage_json = self.read_json(f"{nid}.confirm")
            elif r.get("recheck") in {ReviewTag.NEEDS_FIX.value, ReviewTag.ERROR.value}:
                stage_json = self.read_json(f"{nid}.recheck")
            elif r.get("review") == ReviewTag.NEEDS_FIX.value and r.get("recheck") not in {
                ReviewTag.PASS.value,
                ReviewTag.PASS_WITH_NOTES.value,
            }:
                effective_recheck = recheck_on or self.is_review_short_circuited(nid)
                if not (r.get("fix") == FixTag.FIXED.value and not effective_recheck):
                    stage_json = self.read_json(f"{nid}.review")
            if stage_json is not None:
                p0_open += _safe_list_len(stage_json, "p0_blockers") + _safe_list_len(stage_json, "critical_errors")
                p1_open += _safe_list_len(stage_json, "p1_findings") + _safe_list_len(stage_json, "major_gaps")

        if provenance is not None:
            eff_prov = dict(provenance)
        elif self._spec is not None:
            eff_prov = compute_provenance(self._spec)
        elif isinstance(snap.get("provenance"), dict):
            eff_prov = dict(snap["provenance"])
        else:
            eff_prov = {
                "roles": {},
                "critic_family_disjoint": "unknown",
                "capability_parity_warnings": [],
            }
        eff_prov = redact_telemetry_value(eff_prov)

        eff_stop = stop_status
        eff_deliv = deliverability
        if eff_stop is None or eff_deliv is None:
            stopped = self.stop_requested() or exec_counts.get(ExecTag.STOPPED.value, 0) > 0
            paused_sentinels = bool(self.paused_lanes())
            any_paused_or_hw = any(
                r.get(col) in {"PAUSED", "WAITING_HW"}
                for r in eff_rows
                for col in ("plan", "exec", "review", "fix", "recheck", "confirm", "steal")
            )
            live_pid = self._live_runner_pid_readonly()
            any_running = any(
                r.get(col) == "RUNNING"
                for r in eff_rows
                for col in ("plan", "exec", "review", "fix", "recheck", "confirm", "steal")
            )
            terminal_vals = {t.value for t in TERMINAL_EXEC_TAGS}
            unfinished = [
                str(r["id"])
                for r in eff_rows
                if r.get("exec") not in terminal_vals and r.get("exec") not in {"PAUSED", "WAITING_HW"}
            ]
            holdout_status = self.read_holdout_status()
            holdout_status_lbl = (
                str(holdout_status.get("status") or "").strip().upper()
                if isinstance(holdout_status, dict)
                else ""
            )
            holdout_integrity_failed = bool(
                isinstance(holdout_status, dict)
                and (
                    ("integrity_ok" in holdout_status and holdout_status.get("integrity_ok") is not True)
                    or holdout_status_lbl in {"ERROR", "TAMPER_HALT"}
                )
            )
            run_integrity = self.read_run_integrity()
            cleanup_pending = self.has_cleanup_pending()
            cleanup_failed = bool(
                cleanup_pending
                or (isinstance(run_integrity, dict) and run_integrity.get("cleanup_failed") is not False)
            )
            if stopped:
                calc_stop = StopStatus.STOPPED.value
                calc_deliv = Deliverability.WITHHELD.value
            elif paused_sentinels:
                calc_stop = StopStatus.PAUSED.value
                calc_deliv = Deliverability.WITHHELD.value
            elif live_pid is not None or any_running:
                calc_stop = "RUNNING"
                calc_deliv = Deliverability.WITHHELD.value
            elif any_paused_or_hw:
                calc_stop = StopStatus.PAUSED.value
                calc_deliv = Deliverability.WITHHELD.value
            elif (
                not eff_rows
                or (
                    bool(unfinished)
                    and all(r.get("exec") in {"READY", "WAITING_DEPS", "MISSING"} for r in eff_rows)
                )
            ) and not holdout_integrity_failed and not cleanup_failed:
                calc_stop = "RUNNING"
                calc_deliv = Deliverability.WITHHELD.value
            else:
                exec_by_id = {str(r["id"]): str(r.get("exec") or "MISSING") for r in eff_rows}
                hard_deps_by_id: dict[str, tuple[str, ...]] = {}
                review_enabled_by_id: dict[str, bool] = {}
                fresh_confirm_by_id: dict[str, bool | None] = {}
                if self._spec is not None:
                    gate_targets = {
                        dep for n in self._spec.nodes for dep in n.wait_review_of
                    }
                    for n in self._spec.nodes:
                        hard_deps_by_id[n.id] = n.hard_deps
                        review_enabled_by_id[n.id] = bool(n.review_enabled)
                        fresh_confirm_by_id[n.id] = bool(
                            n.fresh_confirm
                            or (self._spec.concurrency.fresh_confirm_gates and n.id in gate_targets)
                        )
                else:
                    snap_nodes = [item for item in (snap.get("nodes") or ()) if isinstance(item, dict) and item.get("id")]
                    gates_on = bool(conc.get("fresh_confirm_gates", False))
                    gate_targets = {
                        str(dep)
                        for item in snap_nodes
                        if isinstance(item.get("wait_review_of"), list)
                        for dep in item["wait_review_of"]
                    }
                    for item in snap_nodes:
                        nid_s = str(item["id"])
                        hds = item.get("hard_deps") or ()
                        if isinstance(hds, list):
                            hard_deps_by_id[nid_s] = tuple(str(d) for d in hds)
                        if "review_enabled" in item:
                            review_enabled_by_id[nid_s] = bool(item["review_enabled"])
                        if "fresh_confirm" in item or "fresh_confirm_gates" in conc:
                            fresh_confirm_by_id[nid_s] = bool(
                                item.get("fresh_confirm") or (gates_on and nid_s in gate_targets)
                            )

                # Detect crashed/incomplete post-exec review or gated-confirm stages on PROCEED nodes.
                unfinished_set = set(unfinished)
                pending_verification_set: set[str] = set()
                for r in eff_rows:
                    nid_s = str(r["id"])
                    if r.get("exec") != ExecTag.PROCEED.value or bool(r.get("override")):
                        continue
                    rev_on = review_enabled_by_id.get(nid_s, False)
                    needs_cfm = fresh_confirm_by_id.get(nid_s)
                    if rev_on and (
                        r.get("review") in {"WAITING_EXEC", "MISSING"}
                        or (
                            r.get("review") == ReviewTag.NEEDS_FIX.value
                            and (
                                r.get("fix") in {"WAITING_REVIEW", "MISSING"}
                                or (
                                    r.get("fix") in {FixTag.FIXED.value, FixTag.REFUTED.value}
                                    and (
                                        recheck_on
                                        or r.get("fix") == FixTag.REFUTED.value
                                        or self.is_review_short_circuited(nid_s)
                                    )
                                    and r.get("recheck") in {"-", "WAITING_EXEC", "MISSING"}
                                )
                            )
                        )
                    ):
                        unfinished_set.add(nid_s)
                        pending_verification_set.add(nid_s)
                    elif (
                        needs_cfm is True
                        and r.get("confirm") in {"-", "WAITING_EXEC", "MISSING"}
                        and not self.is_review_unresolved(nid_s, recheck_after_fix=recheck_on, fresh_confirm=False)
                    ):
                        unfinished_set.add(nid_s)
                        pending_verification_set.add(nid_s)

                invalidated_set = {
                    str(r["id"])
                    for r in eff_rows
                    if r.get("exec") == ExecTag.PROCEED.value
                    and any(
                        exec_by_id.get(d) != ExecTag.PROCEED.value
                        for d in hard_deps_by_id.get(str(r["id"]), ())
                    )
                }
                trustworthy_proceeds = [
                    str(r["id"])
                    for r in eff_rows
                    if r.get("exec") == ExecTag.PROCEED.value
                    and str(r["id"]) not in invalidated_set
                    and str(r["id"]) not in pending_verification_set
                    and not self.is_review_unresolved(
                        str(r["id"]),
                        recheck_after_fix=recheck_on,
                        fresh_confirm=fresh_confirm_by_id.get(str(r["id"])),
                    )
                ]
                ok = (
                    exec_counts.get(ExecTag.ERROR.value, 0) == 0
                    and not unfinished_set
                    and not invalidated_set
                    and not holdout_integrity_failed
                    and not cleanup_failed
                )
                if ok:
                    calc_stop = StopStatus.LOCAL_CONVERGENCE.value
                    calc_deliv = (
                        Deliverability.CONVERGED.value
                        if trustworthy_proceeds
                        else Deliverability.INCUMBENT_FALLBACK.value
                    )
                else:
                    calc_stop = StopStatus.BOUNDED_STOP.value
                    calc_deliv = (
                        Deliverability.QUALIFIED_PARTIAL.value
                        if (not holdout_integrity_failed and not cleanup_failed and bool(trustworthy_proceeds))
                        else Deliverability.WITHHELD.value
                    )
            if eff_stop is None:
                eff_stop = calc_stop
            if eff_deliv is None:
                eff_deliv = calc_deliv

        return {
            "exec_counts": exec_counts,
            "defense_counts": defense_counts,
            "p0_open": p0_open,
            "p1_open": p1_open,
            "provenance": eff_prov,
            "stop_status": eff_stop,
            "deliverability": eff_deliv,
        }

    def read_failover_snapshot(self) -> dict[str, Any]:
        """Read current failover transitions, sticky lanes, and active cooldowns from beacons/failover_state.json."""
        path = self.beacons_dir / "failover_state.json"
        if not path.is_file():
            return {"failover_count": 0, "active_cooldowns": {}, "sticky_lanes": {}, "recent_events": []}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"failover_count": 0, "active_cooldowns": {}, "sticky_lanes": {}, "recent_events": []}
        if not isinstance(data, dict):
            return {"failover_count": 0, "active_cooldowns": {}, "sticky_lanes": {}, "recent_events": []}
        now = time.time()
        raw_cds = data.get("cooldowns") if isinstance(data.get("cooldowns"), dict) else {}
        active_cds: dict[str, Any] = {}
        for k, v in raw_cds.items():
            if not isinstance(v, dict):
                continue
            try:
                until = float(v.get("until", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if until > now:
                rec = dict(v)
                rec["remaining_s"] = round(until - now, 1)
                active_cds[str(k)] = rec
        sticky = data.get("sticky_lanes") if isinstance(data.get("sticky_lanes"), dict) else {}
        events = [e for e in (data.get("events") or ()) if isinstance(e, dict)]
        raw_total = data.get("total_failovers")
        total_failovers = max(
            len(events),
            int(raw_total) if isinstance(raw_total, int) and not isinstance(raw_total, bool) else 0,
        )
        return {
            "failover_count": total_failovers,
            "active_cooldowns": active_cds,
            "sticky_lanes": dict(sticky),
            "recent_events": events[-10:],
        }

    def render_status_md(self) -> None:
        rows = self.snapshot_rows()
        if not rows:
            return
        snap = self._read_manifest_snapshot_readonly() if self._spec is None else {}
        raw_name = self._spec.name if self._spec else (snap.get("name") or self.run_dir.name)
        name = redact_home_paths(str(raw_name))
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
            "| ID | Lane | W | Plan | Exec | Review | Fix | Recheck | Confirm | Defense | Steal | Elapsed | Hard OK | Summary |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            et = f"{r['exec']}*" if r["override"] else r["exec"]
            if r["invalidated"]:
                et += " (!)"
            fix_compact = format_fix_state_compact(r.get("fix_state"))
            fix_cell = f"`{r['fix']}` (`{fix_compact}`)" if fix_compact else f"`{r['fix']}`"
            dur = f"{r['elapsed_s']:.0f}s" if isinstance(r["elapsed_s"], (int, float)) else "-"
            hok = str(r["hard_invariants_ok"]) if r["hard_invariants_ok"] is not None else "-"
            summ = redact_home_paths(r["summary"]).replace("|", "/").replace("\n", " ")[:85]
            lines.append(
                f"| `{r['id']}` | `{r['lane']}` | {r['wave']} | `{r['plan']}` | **{et}** | `{r['review']}` | {fix_cell} | `{r['recheck']}` | `{r.get('confirm') or '-'}` | `{r.get('defense') or '-'}` | `{r['steal']}` | {dur} | {hok} | {summ} |"
            )
        lines.append("")
        fo = self.read_failover_snapshot()
        if fo["failover_count"] > 0 or fo["active_cooldowns"]:
            cd_desc = ", ".join(
                f"`{redact_home_paths(k)}` ({int(v.get('remaining_s', 0))}s)"
                for k, v in sorted(fo["active_cooldowns"].items())
            )
            lines.append(
                f"Failover: `{fo['failover_count']}` transition(s)"
                + (f" | Active cooldowns: {cd_desc}" if cd_desc else "")
            )
            lines.append("")
        try:
            atomic_write_text(self.status_md_path, "\n".join(lines))
        except OSError:
            pass
        if self._spec is not None:
            st_lbl = "STOPPED" if self.stop_requested() else ("PAUSED" if pl else "RUNNING")
            self.render_state_md(stop_status=st_lbl, deliverability="WITHHELD")
        elif self.state_md_path.is_file():
            self.render_state_md()

    def set_holdout_tallies(self, tallies: dict[str, Any] | None) -> None:
        """Cache sanitized live holdout tallies so status refreshes keep STATE.md up to date."""
        with self._lock:
            self._holdout_tallies = dict(tallies) if tallies is not None else None

    def has_cleanup_pending(self) -> bool:
        """Return True when `beacons/.worker-cleanup-pending` is present (fails closed on non-ENOENT lstat errors)."""
        try:
            os.lstat(self.cleanup_pending)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return True

    def save_run_integrity(
        self,
        *,
        cleanup_failed: bool,
        reason: str = "",
        run_id: str | None = None,
    ) -> None:
        """Atomically persist evidence/checkout/cleanup integrity flags under `beacons/run_integrity.json`."""
        from .lineage import atomic_write_text as strict_atomic_write_text

        self._assert_lstat_reg(self.run_integrity_path, "Run integrity file")
        payload: dict[str, Any] = {
            "run_id": str(run_id if run_id is not None else self.run_id),
            "cleanup_failed": bool(cleanup_failed),
            "reason": redact_home_paths(str(reason))[:240] if reason else "",
            "updated_at": utc_now_iso(),
        }
        serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock:
            strict_atomic_write_text(self.run_integrity_path, serialized)

    def clear_run_integrity(self) -> None:
        """Remove persisted `beacons/run_integrity.json` after verifying it is not a symlink/FIFO."""
        self._assert_lstat_reg(self.run_integrity_path, "Run integrity file")
        with self._lock:
            self.run_integrity_path.unlink(missing_ok=True)

    def read_run_integrity(self) -> dict[str, Any] | None:
        """Read `beacons/run_integrity.json` safely with `O_NOFOLLOW` + `O_NONBLOCK` + `S_ISREG`.

        Returns `None` when absent. When present as a symlink, FIFO, non-regular file, or malformed/non-finite
        JSON, returns a fail-closed `cleanup_failed=True` payload instead of crashing or failing open.
        """
        import errno
        import stat

        path = self.run_integrity_path
        fd = -1
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return {
                    "cleanup_failed": True,
                    "reason": "beacons/run_integrity.json must not be a symlink",
                    "corrupt": True,
                }
            return {
                "cleanup_failed": True,
                "reason": redact_home_paths(f"Unreadable beacons/run_integrity.json: {exc}")[:240],
                "corrupt": True,
            }
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return {
                    "cleanup_failed": True,
                    "reason": "beacons/run_integrity.json must be a regular file",
                    "corrupt": True,
                }
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                raw_text = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            return {
                "cleanup_failed": True,
                "reason": redact_home_paths(f"Unreadable beacons/run_integrity.json: {exc}")[:240],
                "corrupt": True,
            }
        finally:
            if fd >= 0:
                os.close(fd)
        try:
            data = json.loads(raw_text, parse_constant=_reject_json_constant)
        except ValueError as exc:
            return {
                "cleanup_failed": True,
                "reason": redact_home_paths(f"Malformed beacons/run_integrity.json: {exc}")[:240],
                "corrupt": True,
            }
        if not isinstance(data, dict):
            return {
                "cleanup_failed": True,
                "reason": "Invalid beacons/run_integrity.json format (expected JSON object)",
                "corrupt": True,
            }
        if not isinstance(data.get("cleanup_failed"), bool):
            return {
                **data,
                "cleanup_failed": True,
                "reason": "Invalid cleanup_failed field in beacons/run_integrity.json",
                "corrupt": True,
            }
        return data

    def save_holdout_status(self, status: dict[str, Any]) -> None:
        """Persist sanitized holdout/REUSE status under beacons/ (never contains key bytes or payloads)."""
        from .lineage import atomic_write_text as strict_atomic_write_text

        self._assert_lstat_reg(self.holdout_status_path, "Holdout status file")
        serialized = json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock:
            strict_atomic_write_text(self.holdout_status_path, serialized)

    def read_holdout_status(self) -> dict[str, Any] | None:
        """Read persisted sanitized holdout/REUSE status for read-only CLI `status`, if present.

        Uses `O_NOFOLLOW` + `O_NONBLOCK` + `S_ISREG` and fails closed with `integrity_ok=False` when
        the file exists as a symlink, FIFO/non-regular file, or malformed/non-finite JSON.
        """
        import errno
        import stat

        path = self.holdout_status_path
        fd = -1
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return {
                    "status": "ERROR",
                    "integrity_ok": False,
                    "integrity_error": "beacons/holdout_status.json must not be a symlink",
                }
            return {
                "status": "ERROR",
                "integrity_ok": False,
                "integrity_error": redact_home_paths(f"Unreadable beacons/holdout_status.json: {exc}")[:240],
            }
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return {
                    "status": "ERROR",
                    "integrity_ok": False,
                    "integrity_error": "beacons/holdout_status.json must be a regular file",
                }
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                raw_text = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            return {
                "status": "ERROR",
                "integrity_ok": False,
                "integrity_error": redact_home_paths(f"Unreadable beacons/holdout_status.json: {exc}")[:240],
            }
        finally:
            if fd >= 0:
                os.close(fd)
        try:
            data = json.loads(raw_text, parse_constant=_reject_json_constant)
        except ValueError as exc:
            return {
                "status": "ERROR",
                "integrity_ok": False,
                "integrity_error": redact_home_paths(f"Malformed beacons/holdout_status.json: {exc}")[:240],
            }
        if not isinstance(data, dict):
            return {
                "status": "ERROR",
                "integrity_ok": False,
                "integrity_error": "Invalid beacons/holdout_status.json format (expected JSON object)",
            }
        return data

    def render_state_md(
        self,
        *,
        stop_status: str | None = None,
        deliverability: str | None = None,
        provenance: dict[str, Any] | None = None,
        forbidden_paths: tuple[str, ...] = ("transcripts/",),
        holdout_tallies: dict[str, Any] | None = None,
    ) -> None:
        """Write a compaction-resistant `< 50`-line `STATE.md` checkpoint with a Line-1 barrier."""
        rows = self.snapshot_rows()
        clean = lambda s: " ".join(redact_home_paths(str(s)).splitlines()).strip()  # noqa: E731
        snap = self._read_manifest_snapshot_readonly()
        name = clean(self._spec.name if self._spec else (snap.get("name") or self.run_dir.name))
        eff_run_id = clean(self.run_id or snap.get("run_id") or "init")
        barrier = " ".join(clean(p) for p in (forbidden_paths or ("transcripts/",)) if clean(p)) or "transcripts/"
        health = self.compute_run_health(
            rows=rows,
            stop_status=stop_status,
            deliverability=deliverability,
            provenance=provenance,
        )
        exec_counts = health["exec_counts"]
        active_defense = {k: v for k, v in health["defense_counts"].items() if k != "-"}
        p0_open = health["p0_open"]
        p1_open = health["p1_open"]
        eff_prov = health["provenance"]
        eff_stop = health["stop_status"]
        eff_deliv = health["deliverability"]
        disjoint = eff_prov.get("critic_family_disjoint", "unknown")
        parity_w = eff_prov.get("capability_parity_warnings") or []

        pid = self._live_runner_pid_readonly()
        pid_lbl = str(pid) if pid is not None else "none"
        stop_all_lbl = "true" if self.stop_requested() else "false"
        paused_list = self.paused_lanes()
        paused_lbl = ",".join(clean(p) for p in paused_list[:6]) if paused_list else "none"
        if len(paused_list) > 6:
            paused_lbl += f",+{len(paused_list) - 6}"

        steal_tally = self.steal_index_tally(rows)
        steal_idx_lbl = "present" if steal_tally["index_present"] else "absent"
        parked_hw = self.parked_hw_jobs(rows)
        if parked_hw:
            hw_items = [
                f"`{clean(item['node'])}({clean(item['role'])}):{clean(item['job_id'])}`"
                for item in parked_hw[:6]
            ]
            hw_lbl = ", ".join(hw_items) + (f" (+{len(parked_hw) - 6} more)" if len(parked_hw) > 6 else "")
        else:
            hw_lbl = "`none`"

        defense_note = f" | Defense: `{active_defense}`" if active_defense else ""
        reread_paths = f"`{self.status_md_path.name}`, `beacons/`, `events.jsonl`"
        if active_defense:
            reread_paths += ", `defense_audits/`"
        if steal_tally["index_present"]:
            reread_paths += ", `steal_index.md`"
        lines = [
            f"STOP — DO NOT READ: {barrier}",
            f"# STATE.md — `{name}` (run `{eff_run_id}`)",
            f"- Updated: `{utc_now_iso()}` | Stop: `{eff_stop}` | Deliverability: `{eff_deliv}`",
            f"- Control: `runner_pid={pid_lbl}` | `STOP_ALL={stop_all_lbl}` | `paused={paused_lbl}`",
            f"- Exec counts: `{exec_counts}` | Open findings: `P0={p0_open}, P1={p1_open}`{defense_note}",
            f"- Provenance: `critic_family_disjoint={disjoint}` | Parity warnings: `{len(parity_w)}`",
            (
                f"- Steal index: `harvested={steal_tally['harvested']}, rind={steal_tally['rind']}, "
                f"error={steal_tally['error']}, active={steal_tally['active']}` "
                f"(`steal_index.md` {steal_idx_lbl})"
            ),
            f"- Parked WAITING_HW: {hw_lbl}",
        ]
        with self._lock:
            eff_holdout = holdout_tallies if holdout_tallies is not None else self._holdout_tallies
        if eff_holdout is None:
            eff_holdout = self.read_holdout_status()
        if eff_holdout is not None:
            h_parts = [
                f"`unexposed={eff_holdout.get('unexposed', 0)}`",
                f"`exposed={eff_holdout.get('exposed', 0)}`",
            ]
            if eff_holdout.get("promotions_spent") is not None or eff_holdout.get("max_promotions") is not None:
                ps = eff_holdout.get("promotions_spent", 0)
                mp = eff_holdout.get("max_promotions")
                rp = eff_holdout.get("remaining_promotions")
                if mp is not None:
                    p_seg = f"`promotions_spent={ps}/{mp}`"
                    if rp is not None:
                        p_seg += f", `remaining_promotions={rp}`"
                    h_parts.append(p_seg)
                else:
                    h_parts.append(f"`promotions_spent={ps}`")
            if eff_holdout.get("queries_spent") is not None and eff_holdout.get("max_queries") is not None:
                qs = eff_holdout.get("queries_spent", 0)
                mq = eff_holdout.get("max_queries")
                rq = eff_holdout.get("remaining_queries")
                q_seg = f"`queries={qs}/{mq}`"
                if rq is not None:
                    q_seg += f" (rem={rq})"
                h_parts.append(q_seg)
            elif eff_holdout.get("global_max_queries") is not None:
                tqs = eff_holdout.get("total_queries_spent", eff_holdout.get("queries_spent", 0))
                gmq = eff_holdout.get("global_max_queries")
                rq = eff_holdout.get("remaining_queries")
                q_seg = f"`queries={tqs}/{gmq}`"
                if rq is not None:
                    q_seg += f" (rem={rq})"
                h_parts.append(q_seg)
            if eff_holdout.get("status"):
                h_parts.append(f"`status={clean(eff_holdout['status'])}`")
            lines.append("- Holdout: " + ", ".join(h_parts))
        run_integrity = self.read_run_integrity()
        cleanup_pending = self.has_cleanup_pending()
        integrity_flags: list[str] = []
        if isinstance(run_integrity, dict) and run_integrity.get("cleanup_failed") is not False:
            reason_s = clean(run_integrity.get("reason") or "evidence/cleanup failure")[:120]
            integrity_flags.append(f"`cleanup_failed=true` ({reason_s})")
        if cleanup_pending:
            integrity_flags.append("`worker_cleanup_pending=true`")
        if integrity_flags:
            lines.append("- Integrity: " + " | ".join(integrity_flags))
        if parity_w:
            lines.append(f"- Parity warning: {clean(parity_w[0])[:140]}")
        fo = self.read_failover_snapshot()
        if fo["failover_count"] > 0 or fo["active_cooldowns"]:
            cd_keys = ",".join(clean(k) for k in sorted(fo["active_cooldowns"].keys())) or "none"
            lines.append(f"- Failover: `transitions={fo['failover_count']}` | `cooldowns={cd_keys}`")
        lines.append(f"- Reread paths: {reread_paths}")
        # Keep strictly under 50 lines even for large DAGs while always preserving the (+N more) footer.
        non_proceed = [r for r in rows if r["exec"] != ExecTag.PROCEED.value]
        max_items = min(24, max(1, 47 - len(lines) - 2))
        if non_proceed:
            lines.append("- Active/non-PROCEED nodes:")
            for r in non_proceed[:max_items]:
                dv = r.get("defense", "-")
                def_seg = f" def=`{dv}`" if dv and dv != "-" else ""
                fc = format_fix_state_compact(r.get("fix_state"))
                fix_seg = f" fix=`{fc}`" if fc else ""
                lines.append(
                    f"  - `{r['id']}` ({r['lane']}): exec=`{r['exec']}` rev=`{r['review']}` "
                    f"rck=`{r['recheck']}` cfm=`{r.get('confirm', '-')}`{fix_seg}{def_seg}"
                )
            if len(non_proceed) > max_items:
                lines.append(f"  - ... (+{len(non_proceed) - max_items} more)")
        try:
            atomic_write_text(self.state_md_path, "\n".join(lines[:49]) + "\n")
        except OSError:
            pass


def write_defense_audit_sidecar(
    store: BeaconStore,
    node_id: str,
    lane_id: str,
    verdict: Any,
    *,
    exec_tag: ExecTag,
    deterministic_physical_fail: bool,
    backend_invoked: bool,
    raw_markdown: str = "",
    elapsed_s: float = 0.0,
    calibration: Any = None,
    retirement: Any = None,
    witness_verification_status: str | None = None,
    staged_unanchored_snapshot: bool = False,
    run_dir_inside_repo_dir: bool | None = None,
    effective_provider: str | None = None,
    effective_model: str | None = None,
    failover_handoff: str | None = None,
    render: bool = True,
) -> dict[str, Path]:
    """Convenience wrapper delegating to `BeaconStore.write_defense_audit`."""
    return store.write_defense_audit(
        node_id,
        lane_id,
        verdict,
        exec_tag=exec_tag,
        deterministic_physical_fail=deterministic_physical_fail,
        backend_invoked=backend_invoked,
        raw_markdown=raw_markdown,
        elapsed_s=elapsed_s,
        calibration=calibration,
        retirement=retirement,
        witness_verification_status=witness_verification_status,
        staged_unanchored_snapshot=staged_unanchored_snapshot,
        run_dir_inside_repo_dir=run_dir_inside_repo_dir,
        effective_provider=effective_provider,
        effective_model=effective_model,
        failover_handoff=failover_handoff,
        render=render,
    )


def read_defense_audit_tag(store: BeaconStore, node_id: str) -> Any:
    """Convenience wrapper delegating to `BeaconStore.read_defense_audit_tag`."""
    return store.read_defense_audit_tag(node_id)


def read_defense_audit_json(store: BeaconStore, node_id: str) -> dict[str, Any]:
    """Convenience wrapper delegating to `BeaconStore.read_defense_audit_json`."""
    return store.read_defense_audit_json(node_id)
