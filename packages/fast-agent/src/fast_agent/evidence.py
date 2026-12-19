"""Identity of the work, its inputs and its verified outputs across attempts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any
import uuid

from .models import DagSpec


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def skill_file_hashes(spec: DagSpec) -> dict[str, str | None]:
    """Advisory SHA-256 snapshot of referenced lane/role SKILL.md files (tracked for drift, never gates --resume)."""
    paths: set[Path] = set()
    for lane in spec.lanes:
        paths.update(lane.skills)
        for role in (
            spec.effective_planner(lane),
            spec.effective_executor(lane),
            spec.effective_reviewer(lane),
            spec.effective_fixer(lane),
        ):
            if role:
                paths.update(role.skills)
                paths.update(role.lens_skills)
    return {str(p): file_hash(p) if p.is_file() else None for p in sorted(paths, key=str) if p}


def skill_file_drift(
    saved: Mapping[str, Any] | None,
    current: Mapping[str, str | None],
) -> list[dict[str, Any]]:
    """Compute deterministic advisory drift records between launch skill hashes and current on-disk hashes."""
    if not isinstance(saved, Mapping):
        return []
    drift: list[dict[str, Any]] = []
    for path_key in sorted(set(saved) | set(current)):
        before = saved.get(path_key)
        after = current.get(path_key)
        if before == after:
            continue
        if path_key not in saved:
            status = "added"
        elif path_key not in current:
            status = "removed"
        elif after is None:
            status = "missing"
        elif before is None:
            status = "restored"
        else:
            status = "modified"
        drift.append({"path": str(path_key), "status": status, "before": before, "after": after})
    return drift


def input_digest(spec: DagSpec, *, include_skill_files: bool = False) -> str:
    """Allow changes to slot counts, operational switches, and advisory SKILL.md edits, never to the work being resumed."""
    config = asdict(spec)
    if not spec.survey:
        config.pop("survey")  # preserve the identity of existing runs
    config.pop("watchdog", None)  # operational watchdog timings never invalidate --resume
    config.pop("hw_park", None)  # operational hardware submit-and-park settings never invalidate --resume
    config.pop("failover", None)  # operational quota/5h-limit failover policy never invalidates --resume
    if spec.holdout_vault is None:
        config.pop("holdout_vault", None)  # preserve legacy input_digest when holdout_vault is unset
    elif isinstance(config.get("holdout_vault"), dict):
        rb_cfg = config["holdout_vault"].get("reuse_budget")
        if isinstance(rb_cfg, dict) and not isinstance(rb_cfg.get("n_metrics"), bool) and rb_cfg.get("n_metrics") == 1:
            rb_cfg.pop("n_metrics", None)  # preserve pre-n_metrics resume digests when default 1
    config.pop("resolved_manifest_dict", None)
    config.pop("tickets", None)  # operational tk status/notes/auto_close switches never invalidate --resume
    if spec.tickets.enabled and spec.tickets.allow_agent_edits:
        config["tickets_allow_agent_edits"] = True
    for key in ("require_review_anchors", "enforce_capability_parity"):
        if not config["audit"].get(key):
            config["audit"].pop(key, None)
    config["audit"].pop("defense_audit_on_kill_cli", None)  # CLI provenance metadata; effective defense_audit_on_kill is hashed below
    config["audit"].pop("defense_calibration_path_cli", None)  # CLI provenance metadata; effective defense_calibration_path is hashed below
    config["audit"].pop("defense_calibration_manifest_path", None)  # Manifest provenance checked separately in validate_resume()
    for key, default_val in (
        ("defense_audit_on_kill", False),
        ("defense_audit_require_anchors", True),
        ("defense_audit_enforce_capability_parity", True),
        ("defense_audit_enforce_family_disjoint", True),
        ("defense_audit_strict_family_attestation", False),
        ("defense_calibration_path", None),
        ("defense_witness_cmd", ()),
        ("defense_witness_timeout_s", 60),
        ("defense_monitor_enabled", False),
    ):
        val = config["audit"].get(key)
        if val == default_val and type(val) is type(default_val):
            config["audit"].pop(key, None)
    for key, default_val in (
        ("fresh_confirm_gates", False),
        ("fix_reset_every", 0),
        ("fix_reset_scope", "semantic_only"),
        ("det_fix_reset_every", 3),
        ("short_circuit_failed_pre_audit", False),
    ):
        val = config["concurrency"].get(key)
        if type(val) is type(default_val) and val == default_val:
            config["concurrency"].pop(key, None)
    for key in ("source_path", "run_dir", "steal", "stealer", "default_stealer_skills"):
        config.pop(key)
    for key in ("max_exec", "max_plan", "max_fix", "max_review"):
        config["concurrency"].pop(key)
    paths = {spec.plan_path, spec.planner_template_file, spec.review_template_file, spec.fixer_template_file}
    if spec.audit.defense_calibration_path is not None:
        paths.add(spec.audit.defense_calibration_path)
    for record, node in zip(config["nodes"], spec.nodes):
        record.pop("steal_enabled")
        if not record.get("fresh_confirm"):
            record.pop("fresh_confirm", None)
        if record.get("defense_audit_on_kill") is None:
            record.pop("defense_audit_on_kill", None)
        if node.worktree is None:
            record.pop("worktree", None)  # preserve canonical digest when worktree is unset
        paths.add(node.prompt_file)
    for role_key in ("planner", "executor", "reviewer", "fixer"):
        if isinstance(config.get(role_key), dict):
            config[role_key].pop("fallbacks", None)
    for record, lane in zip(config["lanes"], spec.lanes):
        record.pop("stealer")
        for role_key in ("planner", "executor", "reviewer", "fixer"):
            if isinstance(record.get(role_key), dict):
                record[role_key].pop("fallbacks", None)
        if lane.fork_from is None:
            record.pop("fork_from")  # preserve pre-fork resume digests
        if lane.worktree is None:
            record.pop("worktree", None)  # preserve canonical digest when worktree is unset
        if include_skill_files:
            paths.update(lane.skills)
            for role in (spec.effective_planner(lane), spec.effective_executor(lane),
                         spec.effective_reviewer(lane), spec.effective_fixer(lane)):
                if role:
                    paths.update(role.skills)
                    paths.update(role.lens_skills)
    config["files"] = {str(p): file_hash(p) if p.is_file() else None for p in paths if p}
    return digest(config)


ROLLBACK_GUIDANCE_FILENAME = "rollback_guidance.md"

# Runner-owned files are generated between execution, review and recheck. They
# cannot supply evidence of successful execution.
HOST_OUTPUTS = frozenset({
    "pre_audit.json", "review.json", "review.md", "recheck.json", "recheck.md",
    "confirm.json", "confirm.md", "confirm.prev.json",
    "mini_plan.md", "mini_plan.json", "mini_plan.prev.json", "mini_plan.prev.md",
    "fix.prev.json", "review.prev.json", "recheck.prev.json", "verdict.prev.json",
    ROLLBACK_GUIDANCE_FILENAME, "rollback_guidance.prev.md",
})


def evidence_files(node_dir: Path) -> dict[str, str]:
    """Hash regular outputs recursively. Never follow links outside the node."""
    files = {}
    for path in node_dir.rglob("*"):
        rel = path.relative_to(node_dir)
        if rel.parts[0] == "steal" or "__pycache__" in rel.parts or str(rel) in HOST_OUTPUTS:
            continue
        if path.is_symlink():
            raise ValueError(f"Evidence must not be a symlink: {rel}")
        if path.is_file():
            files[str(rel)] = file_hash(path)
    return files


def _assert_safe_dir_or_missing(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{label} must not be a symlink: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} must be a directory: {path}")


def archive_outputs(node_dir: Path, *, only: set[str] | None = None, preserve_host: bool = True) -> Path | None:
    """Archive previous outputs, or just the verifier files identified by the host. Returns archive dir if moved."""
    try:
        st = os.lstat(node_dir)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Node directory must not be a symlink: {node_dir}")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Node directory must be a directory: {node_dir}")

    history_root = node_dir.parent / "history"
    history_node = history_root / node_dir.name
    _assert_safe_dir_or_missing(history_root, "Archive history directory")
    _assert_safe_dir_or_missing(history_node, "Archive node history directory")

    target = history_node / uuid.uuid4().hex
    if only is None:
        keep = (
            {
                "mini_plan.md",
                "mini_plan.json",
                "mini_plan.prev.md",
                "mini_plan.prev.json",
                ROLLBACK_GUIDANCE_FILENAME,
                "rollback_guidance.prev.md",
            }
            if preserve_host
            else set()
        )
        only = {p.name for p in node_dir.iterdir() if p.name not in keep}
    moved = False
    for rel in sorted(only):
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"Invalid archive entry: {rel!r}")
        rel_path = Path(rel)
        if rel_path.is_absolute() or not rel_path.parts or ".." in rel_path.parts:
            raise ValueError(f"Archive entry must stay inside node directory: {rel!r}")
        cur = node_dir
        for part in rel_path.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Archive entry traverses symlink: {rel!r}")
        src = node_dir / rel_path
        if not src.exists() and not src.is_symlink():
            continue
        destination = target / rel_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        src.replace(destination)
        moved = True
    return target if moved else None
