"""Identity of the work, its inputs and its verified outputs across attempts."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid

from .models import DagSpec


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def input_digest(spec: DagSpec) -> str:
    """Allow changes to slot counts and advisory switches, never to the work being resumed."""
    config = asdict(spec)
    if not spec.survey:
        config.pop("survey")  # preserve the identity of existing runs
    for key in ("source_path", "run_dir", "steal", "stealer", "default_stealer_skills"):
        config.pop(key)
    for key in ("max_exec", "max_plan", "max_fix", "max_review"):
        config["concurrency"].pop(key)
    paths = {spec.plan_path, spec.planner_template_file, spec.review_template_file, spec.fixer_template_file}
    for record, node in zip(config["nodes"], spec.nodes):
        record.pop("steal_enabled")
        paths.add(node.prompt_file)
    for record, lane in zip(config["lanes"], spec.lanes):
        record.pop("stealer")
        if lane.fork_from is None:
            record.pop("fork_from")  # preserve pre-fork resume digests
        paths.update(lane.skills)
        for role in (spec.effective_planner(lane), spec.effective_executor(lane),
                     spec.effective_reviewer(lane), spec.effective_fixer(lane)):
            if role:
                paths.update(role.skills)
                paths.update(role.lens_skills)
    config["files"] = {str(p): file_hash(p) if p.is_file() else None for p in paths if p}
    return digest(config)


# Runner-owned files are generated between execution, review and recheck. They
# cannot supply evidence of successful execution.
HOST_OUTPUTS = frozenset({
    "pre_audit.json", "review.json", "review.md", "recheck.json", "recheck.md",
    "mini_plan.md", "mini_plan.json", "mini_plan.prev.json", "mini_plan.prev.md",
    "fix.prev.json", "review.prev.json", "recheck.prev.json", "verdict.prev.json",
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


def archive_outputs(node_dir: Path, *, only: set[str] | None = None) -> None:
    """Archive previous outputs, or just the verifier files identified by the host."""
    target = node_dir.parent / "history" / node_dir.name / uuid.uuid4().hex
    if only is None:
        only = {p.name for p in node_dir.iterdir() if p.name not in {
            "mini_plan.md", "mini_plan.json", "mini_plan.prev.md", "mini_plan.prev.json",
        }}
    for rel in only:
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        (node_dir / rel).replace(destination)
