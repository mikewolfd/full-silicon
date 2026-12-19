"""Safe single-pass prompt templating, warm/cold skill preloading, and role templates."""

from __future__ import annotations

from dataclasses import replace
import errno
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping, Sequence

from .evidence import ROLLBACK_GUIDANCE_FILENAME
from .lineage import redact_leaks
from .models import AuditPolicy, DagSpec, DagValidationError, LaneSpec, NodeSpec, RoleConfig

TOKEN_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")

DEFAULT_PLANNER_TEMPLATE = """# Pipelined Async Mini-Planner (/deep-plan) — {{NODE_ID}} (Lane {{LANE_ID}})
Title: {{NODE_TITLE}} | Tickets: {{TICKETS}}

{{SKILL_BLOCK}}

You are an **ultra-lightweight, strictly read-only `/deep-plan` mini-planner** running concurrently ahead of node `{{NODE_ID}}` so the executor starts with zero idle gap and zero wasted turns. Do NOT edit any repository files or run heavy replays/downloads.

## Context to Ground Against Live Code & Upstream Receipts
- Master plan: `{{PLAN_PATH}}`
- Node prompt spec: `{{NODE_PROMPT_PATH}}`
- Run directory / beacons: `{{RUN_DIR}}` (`{{BEACONS_DIR}}`)
- Upstream beacon states already available: `{{UPSTREAM_TAGS_JSON}}`
- Lane shared helper dir: `{{LANE_DIR}}`

## Compact `/deep-plan` Micro-Checklist
1. **Live Upstream Receipts (No Stale Summaries):** Inspect landed upstream `receipt.json` / `verdict.json` files referenced by `{{NODE_ID}}` and summarize only the concrete facts/paths/modes that affect `{{NODE_ID}}`.
2. **Seam, Chesterton's Fence & Kill-List Check:** Verify exact live `file:line` seams, deployed API signatures (not stale docs), and check applicable dead-ends / kill lists so the executor avoids refuted traps and preserves hard-won invariants.
3. **Zero-Waste Execution Contract:** Specify the leanest binding-manifold execution plan (e.g., prefix snapshot reuse, exact `prereg.json` schema, hard invariants vs. holistic signals, and at least one mandatory negative/vacuity control that MUST fail).
4. **Early Abort Check:** If live code or an upstream receipt already proves `{{NODE_ID}}`'s premise is invalid/superseded, emit `"verdict": "ABORT"` with `abort_reason`.

## Required Output Format
Write a concise, actionable execution brief (`<= 45` lines) that the executor can follow immediately without re-exploring the codebase, then end with **EXACTLY ONE** fenced JSON block:
```json
{
  "node_id": "{{NODE_ID}}",
  "verdict": "READY | ABORT",
  "summary": "One concise sentence (<= 160 chars)",
  "exact_seams": [],
  "kill_list_hits": [],
  "negative_controls": [],
  "abort_reason": null
}
```
"""

DEFAULT_REVIEW_TEMPLATE = """# Blind Pessimistic Audit — {{NODE_ID}} (Lane {{LANE_ID}}, Round {{ROUND}})
Tickets: {{TICKETS}} | Executor beacon tag: `{{EXEC_TAG}}`

{{SKILL_BLOCK}}

You are an **independent, pessimistic, read-only verifier**. You have NOT seen the executor's reasoning transcript. Inspect only the node outputs and referenced source files. Do not read provider logs, transcripts, or session files. Judge the evidence on disk — never trust summary prose without inspecting the code, raw receipts, and deterministic pre-audit below.

## Files to Inspect
- Plan / Spec: `{{PLAN_PATH}}`
- Node artifact directory: `{{NODE_DIR}}`
- Host deterministic pre-audit:
```json
{{PRE_AUDIT_JSON}}
```
Inspect `{{NODE_DIR}}/verdict.json`, `receipt.json` (if present), `prereg.json` (if present), any generated script (`run.py`), and sample raw rows of `items.ndjson` (if present) plus `fix.json` on round 2.

## Error-Finding Checklist
1. **Boundary cleanliness:** Verify `unexpected_git_changes` is empty when repo edits are forbidden.
2. **Hard invariants & verify_cmd:** Confirm `hard_invariants_ok`, deterministic `verify_cmd` status, memory/safety limits, and parity checks were actually executed (not skipped or mocked away).
3. **Harness & vacuity bugs:** Check for missing negative controls, vacuous checks, broken string matching, label leakage, or silent no-ops.
4. **Arithmetic & verdict honesty:** Verify `verdict.json["tag"]` (`PROCEED` vs `KILL` vs `ERROR`) matches the underlying data without post-hoc threshold moving.
5. **Simplicity & dominance:** Check whether every new abstraction, state, or artifact earns its keep against the task contract or introduces avoidable burden compared to a simpler baseline.

## Required Output Format
Write a concise error-finding report classifying each real issue as `CRITICAL_ERROR` / `P0` (non-waivable contract/soundness/invariant blocker -> `NEEDS_FIX`), `MAJOR_GAP` / `P1` (substantive fixable gap -> `NEEDS_FIX`), or `MINOR_GAP` (`PASS_WITH_NOTES`). Every `PASS` or `PASS_WITH_NOTES` MUST include concrete `inspection_anchors` (exact `file:line` or artifact checks you actually verified — zero-anchor LGTMs are rejected).
Then end with **EXACTLY ONE** fenced JSON block (no triple backticks inside JSON strings):
```json
{
  "node_id": "{{NODE_ID}}",
  "round": "{{ROUND}}",
  "verdict": "PASS | PASS_WITH_NOTES | NEEDS_FIX",
  "summary": "One concise sentence (<= 160 chars)",
  "recommended_beacon_tag": "PROCEED | KILL | ERROR",
  "critical_errors": [],
  "major_gaps": [],
  "minor_gaps": [],
  "p0_blockers": [],
  "p1_findings": [],
  "inspection_anchors": [],
  "refutation_verdicts": [],
  "rerun_required": false
}
```
Use `NEEDS_FIX` ONLY for concrete, fixable harness/integrity/math/code defects inside `{{NODE_DIR}}` — NEVER mark `NEEDS_FIX` solely because an experiment honestly concluded `KILL`. On recheck rounds after a `REFUTED` fix, inspect the cited anchors and record each verdict in `refutation_verdicts`.
"""

DEFAULT_FIXER_TEMPLATE = """# Hindsight-Safe Fixer — {{NODE_ID}} (Lane {{LANE_ID}}, Fix Round {{FIX_ROUND}})
Tickets: {{TICKETS}}

{{SKILL_BLOCK}}

An independent blind review marked `{{NODE_ID}}` as `NEEDS_FIX`.
Per the Hindsight Anchoring Law, you are NOT shown the original executor's reasoning transcript. Repair ONLY the concrete `critical_errors`, `major_gaps`, `p0_blockers`, and `p1_findings` listed in the review.

## Inputs
- Plan / Spec: `{{PLAN_PATH}}`
- Node directory: `{{NODE_DIR}}`
- Review report: `{{REVIEW_MD}}`
- Structured review: `{{REVIEW_JSON}}`

## Instructions
1. Read `{{REVIEW_MD}}` and `{{REVIEW_JSON}}`, then inspect the frozen artifacts in `{{NODE_DIR}}`.
2. Respect repository boundaries: do NOT mutate tracked repo files outside allowed paths.
3. Patch the broken script, schema, or reporting logic inside `{{NODE_DIR}}`. Never move preregistered thresholds post-hoc to rescue a failed hypothesis.
4. If `rerun_required` is true (or measurement/eval code changed), rerun ONLY the affected experiment/slice and update `receipt.json`, `items.ndjson`, `summary.md`, and `{{VERDICT_JSON}}`.
5. Write `{{FIX_JSON}}` (use `"status": "REFUTED"` ONLY if a finding is factually false and you provide exact artifact `anchor` evidence without mutating the artifact; never waive `p0_blockers`):
```json
{
  "node_id": "{{NODE_ID}}",
  "status": "FIXED | REFUTED | PARTIAL | FAILED",
  "summary": "One concise sentence (<= 160 chars) describing the fix or refutation",
  "addressed_errors": [],
  "refutations": [],
  "accepted_p1_tradeoffs": [],
  "rerun_executed": false,
  "new_verdict_tag": "PROCEED | KILL | ERROR"
}
```
"""


DEFAULT_STEAL_TEMPLATE = """# `/steal` Forensic Follow-Up — {{NODE_ID}} (Lane {{LANE_ID}})
Final exec tag: `{{EXEC_TAG}}` | Review: `{{REVIEW_TAG}}` | Fix: `{{FIX_TAG}}` | Tickets: {{TICKETS}}

{{SKILL_BLOCK}}

You are running the `/steal` workflow on ONE settled DAG node: turn its outcome (a `KILL`, an `ERROR`, or a surprising `PROCEED`) into falsifiable, license-clean follow-ups. This pass is **advisory**: you cannot change the node's beacon or verdict, and nothing downstream waits on you.

## Evidence (inspect primary artifacts, never only summaries)
- Node directory: `{{NODE_DIR}}` (`verdict.json`, `receipt.json`, `items.ndjson`, `prereg.json`, `review.md`/`review.json`, `fix.json`, `recheck.json`, logs)
- Plan / spec: `{{PLAN_PATH}}` | Beacons: `{{BEACONS_DIR}}`
- Your scratch directory, the ONLY place you may write: `{{STEAL_DIR}}`

## Workflow
1. **Kill lists first.** Read the dead-end registries named by the steal skill (or this repo's equivalents) and the open tickets (`tk ls`), so you never duplicate active work or revive a refuted idea unchanged.
2. **Disaggregate.** Slice the outcome per item, category, input scale, pipeline stage, and failure mode. Look for a localized slice win hidden by a macro `KILL`, or a `PROCEED` driven by a side effect (cache, shorter outputs, an accidental guard).
3. **Juice vs. rind.** When the logs cannot separate an irreducible ceiling from a salvageable seam, run at most ONE micro-probe per failure: <= 60 s wall-clock, CPU only, no GPU, no multi-GB downloads, writes only under `{{STEAL_DIR}}`.
4. **Classify each delta:** confound / measurement artifact (fix the harness, never port), framework overhead, non-transferable coupling (`NO PORT`), or transferable mechanism.
5. **Gate every survivor:** triple kill-list (drop overlaps unless you state a falsifiable delta-condition), license / clean-room, and prior art when literature tools are available (otherwise record `"prior_art": "UNCHECKED"`).
6. **Shape tickets** with independent Part A / Part B sub-gates and upfront `KILL` criteria. {{TICKET_RULE}}
7. **Never** edit production code, global skill files, or registries. Propose registry write-backs instead; a human approves them.

## Required Output
Write `{{STEAL_JSON}}` and `{{STEAL_DIR}}/steal.md` (<= 60 lines), then end your reply with **EXACTLY ONE** fenced JSON block identical to `steal.json`:
```json
{
  "node_id": "{{NODE_ID}}",
  "verdict": "HARVESTED | RIND",
  "summary": "One concise sentence (<= 160 chars)",
  "juice": [{"title": "", "slice_or_stage": "", "mechanism": "", "evidence": "", "next_probe": "", "kill_gate": ""}],
  "rind": [{"title": "", "reason": "", "registry_entry": ""}],
  "micro_probes": [{"command": "", "seconds": 0, "result": ""}],
  "proposed_tickets": [{"title": "", "user_outcome": "", "seams": [], "parts": [], "kill_criteria": [], "prior_art": ""}],
  "created_tickets": [],
  "registry_writebacks": [{"registry": "", "entry": ""}]
}
```
Use `HARVESTED` only if at least one juice item survives every gate; otherwise `RIND`.
"""

TICKET_RULE_CREATE = (
    "After a `tk ls` duplicate check, create each validated ticket with `tk create` and list the IDs in `created_tickets`."
)
TICKET_RULE_PROPOSE = (
    "Do NOT run `tk create`; list validated tickets in `proposed_tickets` for the operator to file."
)


DEFAULT_SELF_FIX_TEMPLATE = """# Fix Your Own Work — {{NODE_ID}} (Lane {{LANE_ID}}, Fix Round {{FIX_ROUND}})
Tickets: {{TICKETS}}

{{SKILL_BLOCK}}

An independent blind reviewer audited the artifacts you produced for `{{NODE_ID}}` and marked them `NEEDS_FIX`. You are the same agent that did this work, so you already have its context; use it, but treat the review as the authority on what is wrong.

## Inputs
- Plan / Spec: `{{PLAN_PATH}}`
- Node directory: `{{NODE_DIR}}`
- Review report: `{{REVIEW_MD}}`
- Structured review: `{{REVIEW_JSON}}`

## Instructions
1. Read `{{REVIEW_MD}}` and `{{REVIEW_JSON}}`. Repair ONLY the concrete `critical_errors`, `major_gaps`, `p0_blockers`, and `p1_findings`; do not expand scope.
2. Do not defend the original approach: if the reviewer is right, fix it; if a finding is wrong, say why in `fix.json` with evidence.
3. Respect repository boundaries: do NOT mutate tracked repo files outside allowed paths. Never move preregistered thresholds post-hoc to rescue a failed hypothesis.
4. If `rerun_required` is true (or measurement/eval code changed), rerun ONLY the affected experiment/slice and update `receipt.json`, `items.ndjson`, `summary.md`, and `{{VERDICT_JSON}}`.
5. Write `{{FIX_JSON}}` (use `"status": "REFUTED"` ONLY if a finding is factually false and you provide exact artifact `anchor` evidence without mutating the artifact; never waive `p0_blockers`):
```json
{
  "node_id": "{{NODE_ID}}",
  "status": "FIXED | REFUTED | PARTIAL | FAILED",
  "summary": "One concise sentence (<= 160 chars) describing the fix or refutation",
  "addressed_errors": [],
  "refutations": [],
  "accepted_p1_tradeoffs": [],
  "rerun_executed": false,
  "new_verdict_tag": "PROCEED | KILL | ERROR"
}
```
"""


DEFAULT_CLEAN_SLATE_FIX_TEMPLATE = """# Clean-Slate Hindsight-Reset Fixer — {{NODE_ID}} (Lane {{LANE_ID}}, Fix Round {{FIX_ROUND}}, Reset Cadence K={{FIX_RESET_EVERY}})
Tickets: {{TICKETS}} | Trigger: `{{FIX_KIND}}`

{{SKILL_BLOCK}}

An audit marked `{{NODE_ID}}` as `NEEDS_FIX` across repeated attempts.
Per the **Hindsight-Anchoring Clean-Slate Reset Law (`{{FIX_RESET_KEY}}={{FIX_RESET_EVERY}}`)**, this session starts **100% COLD** with **zero prior executor or failed-fix chat history**. Do NOT echo or defend prior patch attempts. Synthesize the root cause fresh from primary artifacts and failing checks.

## Primary Inputs (Fresh-Eyes Grounding)
- Plan / Spec: `{{PLAN_PATH}}`
- Original Node Brief:{{NODE_BRIEF_REF}}
- Host Deterministic Pre-Audit: `{{PRE_AUDIT_JSON}}`
- Node Directory: `{{NODE_DIR}}`
- Distilled Failing Review Report: `{{REVIEW_MD}}`
- Structured Failing Review JSON: `{{REVIEW_JSON}}`

## Instructions
1. Read `{{REVIEW_MD}}`, `{{REVIEW_JSON}}`, `{{PRE_AUDIT_JSON}}`, and the original node brief, then inspect the frozen artifacts in `{{NODE_DIR}}` with fresh eyes.
2. Respect repository boundaries: do NOT mutate tracked repo files outside allowed paths.
3. Diagnose and patch the underlying root cause in `{{NODE_DIR}}` cleanly from first principles. Never move preregistered thresholds post-hoc to rescue a failed hypothesis.
4. If `rerun_required` is true (or measurement/eval code changed), rerun ONLY the affected experiment/slice and update `receipt.json`, `items.ndjson`, `summary.md`, and `{{VERDICT_JSON}}`.
5. Write `{{FIX_JSON}}` (use `"status": "REFUTED"` ONLY if a finding is factually false and you provide exact artifact `anchor` evidence without mutating any non-`fix.json` artifact; never waive `p0_blockers`):
```json
{
  "node_id": "{{NODE_ID}}",
  "status": "FIXED | REFUTED | PARTIAL | FAILED",
  "summary": "One concise sentence (<= 160 chars) describing the clean-slate fix or refutation",
  "addressed_errors": [],
  "refutations": [],
  "accepted_p1_tradeoffs": [],
  "rerun_executed": false,
  "new_verdict_tag": "PROCEED | KILL | ERROR"
}
```
"""


def render_template(template: str, values: Mapping[str, str]) -> str:
    """Single-pass {{KEY}} substitution that never re-expands substituted values."""

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in values:
            return values[key]
        return match.group(0)

    return TOKEN_RE.sub(_replace, template)


def lane_for_role(lane: LaneSpec, role: RoleConfig | None) -> LaneSpec:
    """Per-role prompt view: the role's preloaded skills before the lane's domain skills, plus the role's lenses."""
    if role is None or not (role.skills or role.lens_skills):
        return lane
    skills = tuple(dict.fromkeys((*role.skills, *lane.skills)))
    by_path = dict(zip(role.skills, role.skill_names)) | dict(zip(lane.skills, lane.skill_names))
    lens_by_path = dict(zip(role.lens_skills, role.lens_names))
    lenses = tuple(p for p in lens_by_path if p not in skills)
    return replace(
        lane,
        skills=skills,
        skill_names=tuple(by_path.get(p, p.parent.name) for p in skills),
        lens_skills=lenses,
        lens_names=tuple(lens_by_path[p] for p in lenses),
    )


def skill_description(path: Path, limit: int = 240) -> str:
    """First `description:` from a SKILL.md YAML front matter (handles folded `>-` / `|` blocks)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    lines = text[3 : end if end != -1 else len(text)].splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("description:"):
            continue
        val = line[len("description:") :].strip()
        if val in {"", ">", ">-", "|", "|-"}:
            parts: list[str] = []
            for nxt in lines[i + 1 :]:
                if not nxt.startswith((" ", "\t")):
                    break
                parts.append(nxt.strip())
            val = " ".join(parts)
        val = val.strip().strip("\"'")
        return val if len(val) <= limit else val[: limit - 1].rstrip() + "…"
    return ""


def build_lens_block(lane: LaneSpec, *, is_warm: bool) -> str:
    """Offer lens skills with descriptions; the agent reads only the ones that fit the current node."""
    if not lane.lens_skills:
        return ""
    rows = []
    for path, name in zip(lane.lens_skills, lane.lens_names):
        desc = skill_description(path)
        rows.append(f"- `{name}` (`{path}`)" + (f": {desc}" if desc else ""))
    intro = (
        "Lenses you already read earlier in this session are still in context; read another only if this node needs it."
        if is_warm
        else "These skills are available but not preloaded. Decide which ones fit this node, read only those SKILL.md files, and apply them."
    )
    return (
        "\n## Optional Skill Lenses (use selectively)\n"
        f"{intro} Name the lenses you used in your report, or say none applied. Lenses sharpen your task; "
        "they never replace its instructions, permissions, or output format, and you must not spawn subagents.\n"
        + "\n".join(rows)
        + "\n"
    )


def build_skill_block(lane: LaneSpec, run_dir: Path, *, is_warm: bool) -> str:
    """Preload instructions (cold) or warm-resume reminder (warm), followed by any optional skill lenses."""
    return _preload_block(lane, run_dir, is_warm=is_warm) + build_lens_block(lane, is_warm=is_warm)


def _preload_block(lane: LaneSpec, run_dir: Path, *, is_warm: bool) -> str:
    lane_dir = run_dir / "lanes" / lane.id
    if not lane.skills:
        if is_warm:
            return (
                f"## Warm Session Context (Lane `{lane.id}` — `{lane.name}`)\n"
                f"Continuing in a warm resumed session for lane `{lane.id}`. "
                f"Shared lane workspace: `{lane_dir}`.\n"
            )
        return f"## Lane Context (`{lane.id}` — `{lane.name}`)\nShared lane workspace: `{lane_dir}`.\n"

    if is_warm:
        names = ", ".join(lane.skill_names)
        return (
            f"## Warm Session Context (Lane `{lane.id}` — `{lane.name}`)\n"
            f"Continuing in a **warm resumed session**. Your preloaded skills ({names}) "
            f"and repository context are already in context — **do NOT re-read those SKILL.md files** "
            f"unless checking a specific line. Reuse shared helpers in `{lane_dir}`.\n"
        )
    paths = "\n".join(f"- `{p}`" for p in lane.skills)
    return (
        f"## Mandatory Skill Preload (Lane `{lane.id}` — `{lane.name}` — Turn 1)\n"
        "Read these skill files once before acting, unless you already read their current contents in this session.\n"
        f"{paths}\n"
        f"Store lane-shared helpers/caches under `{lane_dir}`.\n"
    )


def build_survey_prompt(spec: DagSpec) -> str:
    return (
        f"Survey the codebase at {spec.repo_dir} for agents about to work in this checkout. "
        "Read only. Inspect tracked source, contributor guidance and build files. "
        "Do not edit files, run tests, start jobs, use the network or inspect credentials, "
        f"agent transcripts, task results or the run directory ({spec.run_dir}). "
        "Report a neutral repository map in at most 4000 characters. Include key entry points, "
        "which components own which responsibilities, important invariants and commands for validation. "
        "Cite paths. Distinguish observations from uncertainty. Omit secrets, verdicts and task solutions. "
        "The read-only survey ends with your answer. Future turns have separate instructions."
    )


def _hw_priority_guidance(fw_prio: int, node_prio: int) -> str:
    return (
        f"When setting priority on `fast-worker`/`hw-submit`/`hw-run`, pass `-p {fw_prio}` "
        f"(or `--dag-priority {node_prio}`); `fast-worker` uses lower-is-more-urgent `-p` "
        "(`<0` urgent, `0` normal, `>0` lower urgency), so never pass higher-is-more-urgent "
        f"DAG `node.priority` (`{node_prio}`) directly to `-p`."
    )


def _hw_routing_guidance() -> str:
    return (
        "Cluster routing & sizing: for package-scoped/bundle-safe pure-CPU tests (`--profile cpu --pausable`), "
        "pass `--sync bundle` (`--sync-bundle`) and omit chip/GPU pins so jobs spill onto idle M5 instead of queuing "
        "behind M4 Pro GPU load (keep repo-wide `research/`-reading targets local); "
        "for `< 18 GiB` strict/ABBA timing benchmarks, prefer quiet M5 (`--sync bundle --prefer chip=M5`, "
        "or `--sync bundle --require gpu_family=Apple10` for M5-specific checks; on `hw-submit`/`hw-run`, use "
        "`--sync-bundle` and pass `--prefer` via `--extra-fw-arg`) and reserve shared-desktop M4 Pro "
        "(`--require chip='M4 Pro'` / `gpu_family=Apple9`) for `> 18 GiB` models, Apple9-specific verification, or untimed parity; "
        "always run `lake build` / `lean` verification via `fast-worker run --profile mem-heavy` (never bare local shells); "
        "declare realistic `--mem-gb` (via `--extra-fw-arg` on `hw-submit`/`hw-run`) for large models "
        "(`26B` >= `20-24`, `31B` >= `32-36`, never `5-6 GiB` defaults), "
        "omit wild hardcoded `--est-sec` guesses so `est_sec_auto` calibrates from history, "
        "and set `--timeout-sec >= 180` on `--profile ane` / Core ML jobs for first-run Core ML compilation."
    )


def load_rollback_guidance(
    node_dir: Path,
    *,
    repo_dir: Path | None = None,
    run_dir: Path | None = None,
    max_chars: int = 6000,
) -> str:
    """Safely read and leak-redact `<node_dir>/rollback_guidance.md` (strictly regular file, no symlinks)."""
    guidance_path = node_dir / ROLLBACK_GUIDANCE_FILENAME
    if guidance_path.is_symlink():
        raise DagValidationError(f"Rollback guidance must be a regular file, not a symlink: {guidance_path.name}")
    try:
        fd = os.open(guidance_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return ""
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DagValidationError(
                f"Rollback guidance must be a regular file, not a symlink: {guidance_path.name}"
            ) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise DagValidationError(f"Rollback guidance must be a regular file: {guidance_path.name}")
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
            fd = -1
            raw = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)
    cleaned = redact_leaks(raw, repo_dir=repo_dir, run_dir=run_dir).strip()
    if not cleaned:
        return ""
    if len(cleaned) > max_chars:
        cut = cleaned.rfind("\n", 0, max_chars)
        cleaned = cleaned[: cut if cut > max_chars // 2 else max_chars].rstrip()
        cleaned += "\n\n... (truncated)"
    return cleaned


def build_rollback_guidance_block(spec: DagSpec, node_dir: Path) -> str:
    """Render the clearly demarcated `## Rollback Repair Guidance` prompt section when present."""
    guidance = load_rollback_guidance(node_dir, repo_dir=spec.repo_dir, run_dir=spec.run_dir)
    if not guidance:
        return ""
    return (
        "\n## Rollback Repair Guidance\n"
        "This node was explicitly rolled back for a fresh rerun. "
        "Address the operator repair guidance below before writing `verdict.json`:\n\n"
        f"{guidance}\n"
    )


def build_exec_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    is_warm: bool,
    dep_tags: Mapping[str, str],
    plan_ready: bool = True,
) -> str:
    """Compose the concrete execution prompt for a node."""
    if node.prompt_file is not None:
        raw_body = node.prompt_file.read_text(encoding="utf-8")
    elif node.prompt_text is not None:
        raw_body = node.prompt_text
    else:
        raw_body = f"# Node {node.id} — {node.title}\n"

    node_dir = spec.run_dir / node.id
    fw_prio = spec.fast_worker_priority_for(node)
    values = {
        "NODE_ID": node.id,
        "LANE_ID": lane.id,
        "NODE_DIR": str(node_dir),
        "LANE_DIR": str(spec.run_dir / "lanes" / lane.id),
        "RUN_DIR": str(spec.run_dir),
        "BEACONS_DIR": str(spec.run_dir / "beacons"),
        "REPO_DIR": str(spec.repo_dir),
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "PRIO": str(node.priority),
        "FW_PRIO": str(fw_prio),
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "DEP_TAGS_JSON": json.dumps(dict(dep_tags), sort_keys=True),
        "VERDICT_JSON": str(node_dir / "verdict.json"),
    }
    body = render_template(raw_body, values)
    skill_block = build_skill_block(lane, spec.run_dir, is_warm=is_warm)
    if lane.fork_from and not is_warm:
        skill_block = (
            "This is a new task forked from a shared briefing. Use the inherited context as background. "
            "Check the current files and follow this task's instructions and output paths.\n"
            + skill_block
        )
    rollback_block = build_rollback_guidance_block(spec, node_dir)
    mini_plan_path = node_dir / "mini_plan.md"
    mini_plan_block = ""
    if plan_ready and mini_plan_path.is_file():
        mini_plan_text = mini_plan_path.read_text(encoding="utf-8", errors="replace").strip()
        if mini_plan_text:
            if len(mini_plan_text) > 6000:
                cut = mini_plan_text.rfind("\n", 0, 6000)
                snippet = mini_plan_text[: cut if cut > 3000 else 6000].rstrip()
                snippet += f"\n\n... (truncated; read full mini-plan at `{mini_plan_path}`)"
            else:
                snippet = mini_plan_text
            mini_plan_block = (
                f"\n## Pre-Computed `/deep-plan` Mini-Plan (`{mini_plan_path}`)\n"
                f"Prepared concurrently ahead of this step — follow its verified seams, upstream receipts, and negative controls:\n\n"
                f"{snippet}\n"
            )
    verdict = (
        f"Write a JSON object to `{node_dir}/verdict.json` with node_id={node.id!r}, tag "
        "(PROCEED, KILL or ERROR) and summary. For PROCEED, report hard_invariants_ok and "
        "negative_controls_passed as JSON booleans. Both checks must pass."
    )
    if spec.tickets.enabled and node.tickets and "ticket_note" not in body:
        tlist = ", ".join(node.tickets)
        if spec.tickets.sync_notes and not spec.tickets.allow_agent_edits:
            verdict += (
                f" Linked tk ticket(s): {tlist}. Include an optional concise, leak-free \"ticket_note\" "
                "string in verdict.json; the host runner updates tk status/notes automatically after review."
            )
        elif spec.tickets.allow_agent_edits:
            verdict += (
                f" Linked tk ticket(s): {tlist}. Keep any tk notes concise and free of personal home paths; "
                "do not run `tk close` before blind review passes."
            )
    hw_park_note = ""
    if not node.command:
        prio_line = _hw_priority_guidance(fw_prio, node.priority)
        routing_line = _hw_routing_guidance()
        if spec.hw_park.enabled:
            profiles_csv = ", ".join(spec.hw_park.park_profiles)
            scope_desc = f"`{profiles_csv}` or " if profiles_csv else ""
            hw_park_note = (
                "\n## Hardware Auto-Park (Default)\n"
                f"For {scope_desc}`est_sec > {int(spec.hw_park.sync_threshold_s)}s` `fast-worker` jobs, "
                "do **not** block waiting in the hardware queue: submit via `fast-agent hw-submit` (or `fast-agent hw-run`, "
                "which auto-parks when `FAST_AGENT_HW_PARK=1`, or `fast-worker submit` + `fast-agent hw-wait <job_id>`). "
                "Submit parallel jobs (e.g., M4 + M5) in the same turn, then end your turn without writing `verdict.json`; "
                "`fast-agent` will park this turn in `WAITING_HW` and automatically resume your warm session with receipts "
                "and log tails as soon as the jobs finish. Keep short `--profile express` / `<= 60s` CPU probes synchronous. "
                "Route heavy multi-file `pytest` suites, `lake`/`lean` builds, and multi-core CPU sweeps through `fast-worker` "
                "instead of bare host shells, and never poll `fast-worker status --all` "
                "(use `fast-worker job-states` or `fast-worker status --owner \"$FAST_WORKER_OWNER\"`). "
                f"{routing_line} {prio_line}\n"
            )
        else:
            hw_park_note = f"\n## Hardware Priority\n{prio_line} {routing_line}\n"
    return f"{skill_block}{rollback_block}{mini_plan_block}{hw_park_note}\n{body.strip()}\n\n{verdict}\n"


def build_planner_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    upstream_tags: Mapping[str, str],
    is_warm: bool,
) -> str:
    tmpl = (
        spec.planner_template_file.read_text(encoding="utf-8")
        if spec.planner_template_file is not None
        else DEFAULT_PLANNER_TEMPLATE
    )
    node_dir = spec.run_dir / node.id
    values = {
        "SKILL_BLOCK": build_skill_block(lane, spec.run_dir, is_warm=is_warm),
        "NODE_ID": node.id,
        "NODE_TITLE": node.title,
        "LANE_ID": lane.id,
        "NODE_DIR": str(node_dir),
        "LANE_DIR": str(spec.run_dir / "lanes" / lane.id),
        "RUN_DIR": str(spec.run_dir),
        "BEACONS_DIR": str(spec.run_dir / "beacons"),
        "REPO_DIR": str(spec.repo_dir),
        "PRIO": str(node.priority),
        "FW_PRIO": str(spec.fast_worker_priority_for(node)),
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "NODE_PROMPT_PATH": str(node.prompt_file) if node.prompt_file else (node.prompt_text or str(node.command)),
        "UPSTREAM_TAGS_JSON": json.dumps(dict(upstream_tags), sort_keys=True),
    }
    rendered = render_template(tmpl, values)
    rollback_block = build_rollback_guidance_block(spec, node_dir)
    if rollback_block:
        rendered = f"{rendered.rstrip()}\n{rollback_block}"
    return rendered


def build_review_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    exec_tag: str,
    pre_audit: dict[str, object],
    round_label: str,
    is_warm: bool,
) -> str:
    tmpl = (
        spec.review_template_file.read_text(encoding="utf-8")
        if spec.review_template_file is not None
        else DEFAULT_REVIEW_TEMPLATE
    )
    node_dir = spec.run_dir / node.id
    values = {
        "SKILL_BLOCK": build_skill_block(lane, spec.run_dir, is_warm=is_warm),
        "NODE_ID": node.id,
        "LANE_ID": lane.id,
        "NODE_DIR": str(node_dir),
        "RUN_DIR": str(spec.run_dir),
        "REPO_DIR": str(spec.repo_dir),
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "EXEC_TAG": exec_tag,
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "PRE_AUDIT_JSON": json.dumps(pre_audit, indent=2),
        "ROUND": round_label,
    }
    return render_template(tmpl, values)


def build_fresh_confirm_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    exec_tag: str,
    pre_audit: dict[str, object],
) -> str:
    """Unanchored single-pass confirmation prompt (T5): never reads prior review/fix/recheck history."""
    node_dir = spec.run_dir / node.id
    skill_block = build_skill_block(lane, spec.run_dir, is_warm=False)
    pre_json = json.dumps(pre_audit, indent=2)
    return (
        f"# Unanchored Confirmation Pass (Fresh Critic T5) — {node.id} (Lane {lane.id})\n"
        f"Exec tag: `{exec_tag}` | Tickets: {', '.join(node.tickets) if node.tickets else '(none)'}\n\n"
        f"{skill_block}\n"
        "You are a **brand-new single-pass unanchored critic** confirming an unchanged final snapshot. "
        "Do NOT read `review.md`, `review.json`, `fix.json`, `recheck.md`, `recheck.json`, provider logs, or transcripts. "
        "Audit ONLY the primary node outputs (`verdict.json`, `receipt.json`, `prereg.json`, generated scripts/data), "
        "the host `pre_audit.json` below, and the plan/spec from scratch.\n\n"
        f"## Files to Inspect\n- Plan / Spec: `{spec.plan_path or '(none)'}`\n- Node directory: `{node_dir}`\n"
        f"- Host deterministic pre-audit:\n```json\n{pre_json}\n```\n\n"
        "## Required Output\n"
        "Check hard invariants, boundary cleanliness, negative controls, arithmetic/verdict honesty, and simplicity/dominance. "
        "Every `PASS` or `PASS_WITH_NOTES` MUST include concrete `inspection_anchors` (`path:line` or artifact checks you verified). "
        "End with **EXACTLY ONE** fenced JSON block:\n"
        "```json\n"
        "{\n"
        f'  "node_id": "{node.id}",\n'
        '  "round": "confirm",\n'
        '  "verdict": "PASS | PASS_WITH_NOTES | NEEDS_FIX",\n'
        '  "summary": "One concise sentence (<= 160 chars)",\n'
        '  "recommended_beacon_tag": "PROCEED | KILL | ERROR",\n'
        '  "critical_errors": [],\n'
        '  "major_gaps": [],\n'
        '  "minor_gaps": [],\n'
        '  "p0_blockers": [],\n'
        '  "p1_findings": [],\n'
        '  "inspection_anchors": [],\n'
        '  "rerun_required": false\n'
        "}\n"
        "```\n"
    )


def build_fixer_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    fix_round: int,
    is_warm: bool,
    same_agent: bool = False,
    clean_slate_reset: bool = False,
    fix_reset_every: int = 0,
    fix_kind: str = "semantic",
) -> str:
    """Fix prompt: warm self-fix, independent fixer, or Hindsight-Anchoring clean-slate reset fixer."""
    node_dir = spec.run_dir / node.id
    review = "recheck" if fix_round > 1 else "review"
    fw_prio = spec.fast_worker_priority_for(node)
    if clean_slate_reset:
        if node.prompt_file is not None:
            brief_ref = f" `{node.prompt_file}`"
        elif node.prompt_text is not None:
            snippet = node.prompt_text.strip()
            if len(snippet) > 500:
                snippet = snippet[:497].rstrip() + "..."
            if "\n" in snippet:
                brief_ref = "\n" + "\n".join(f"  > {ln}" for ln in snippet.splitlines())
            else:
                brief_ref = f" {snippet}"
        else:
            brief_ref = f" `command: {' '.join(node.command)}`"
        cadence_label = str(fix_reset_every) if fix_reset_every >= 1 else "manual"
        cadence_key = (
            "det_fix_reset_every"
            if (fix_kind == "det" and spec.concurrency.fix_reset_scope != "all")
            else "fix_reset_every"
        )
        if spec.fixer_template_file is not None:
            tmpl = (
                f"## Clean-Slate Hindsight-Reset (Fix Round {fix_round}, {cadence_key}={cadence_label}, Trigger={fix_kind})\n"
                "Fresh cold session with zero prior executor/fix chat history. "
                "Re-read primary artifacts and diagnose from scratch.\n\n"
                + spec.fixer_template_file.read_text(encoding="utf-8")
            )
        else:
            tmpl = DEFAULT_CLEAN_SLATE_FIX_TEMPLATE
        values = {
            "SKILL_BLOCK": build_skill_block(lane, spec.run_dir, is_warm=False),
            "NODE_ID": node.id,
            "LANE_ID": lane.id,
            "NODE_DIR": str(node_dir),
            "RUN_DIR": str(spec.run_dir),
            "ROOT_DIR": str(spec.run_dir),
            "REPO_DIR": str(spec.repo_dir),
            "PRIO": str(node.priority),
            "FW_PRIO": str(fw_prio),
            "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
            "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
            "NODE_BRIEF_REF": brief_ref,
            "PRE_AUDIT_JSON": str(node_dir / "pre_audit.json"),
            "REVIEW_MD": str(node_dir / f"{review}.md"),
            "REVIEW_JSON": str(node_dir / f"{review}.json"),
            "FIX_JSON": str(node_dir / "fix.json"),
            "VERDICT_JSON": str(node_dir / "verdict.json"),
            "FIX_ROUND": str(fix_round),
            "FIX_RESET_KEY": cadence_key,
            "FIX_RESET_EVERY": cadence_label,
            "FIX_KIND": fix_kind,
        }
    else:
        if spec.fixer_template_file is not None:
            tmpl = spec.fixer_template_file.read_text(encoding="utf-8")
        else:
            tmpl = DEFAULT_SELF_FIX_TEMPLATE if same_agent else DEFAULT_FIXER_TEMPLATE
        values = {
            "SKILL_BLOCK": build_skill_block(lane, spec.run_dir, is_warm=is_warm),
            "NODE_ID": node.id,
            "LANE_ID": lane.id,
            "NODE_DIR": str(node_dir),
            "RUN_DIR": str(spec.run_dir),
            "ROOT_DIR": str(spec.run_dir),
            "REPO_DIR": str(spec.repo_dir),
            "PRIO": str(node.priority),
            "FW_PRIO": str(fw_prio),
            "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
            "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
            "REVIEW_MD": str(node_dir / f"{review}.md"),
            "REVIEW_JSON": str(node_dir / f"{review}.json"),
            "FIX_JSON": str(node_dir / "fix.json"),
            "VERDICT_JSON": str(node_dir / "verdict.json"),
            "FIX_ROUND": str(fix_round),
        }
    rendered = render_template(tmpl, values)
    prio_line = _hw_priority_guidance(fw_prio, node.priority)
    routing_line = _hw_routing_guidance()
    if spec.hw_park.enabled:
        profiles_csv = ", ".join(spec.hw_park.park_profiles)
        scope_desc = f"`{profiles_csv}` or " if profiles_csv else ""
        rendered += (
            "\n## Hardware Auto-Park (Default)\n"
            f"If your fix requires a {scope_desc}`>{int(spec.hw_park.sync_threshold_s)}s` `fast-worker` rerun, "
            "submit non-blocking (`fast-agent hw-submit` / auto-parked `fast-agent hw-run` / `fast-worker submit` + `fast-agent hw-wait`) "
            "and end your turn without writing `fix.json`; `fast-agent` will park in `WAITING_HW` and resume this session "
            "automatically with receipts and log tails once the rerun completes. Route heavy `pytest`/`lake`/CPU builds through `fast-worker` "
            f"and never poll `fast-worker status --all`. {routing_line} {prio_line}\n"
        )
    else:
        rendered += f"\n## Hardware Priority\n{prio_line} {routing_line}\n"
    return rendered


def build_steal_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    exec_tag: str,
    review_tag: str,
    fix_tag: str,
    is_warm: bool,
) -> str:
    """Compose the advisory `/steal` follow-up prompt (pass a lane view from `lane_for_role` to preload role skills)."""
    tmpl = (
        spec.steal.template_file.read_text(encoding="utf-8")
        if spec.steal.template_file is not None
        else DEFAULT_STEAL_TEMPLATE
    )
    node_dir = spec.run_dir / node.id
    steal_dir = node_dir / "steal"
    fw_prio = spec.fast_worker_priority_for(node)
    values = {
        "SKILL_BLOCK": build_skill_block(lane, spec.run_dir, is_warm=is_warm),
        "NODE_ID": node.id,
        "LANE_ID": lane.id,
        "NODE_DIR": str(node_dir),
        "STEAL_DIR": str(steal_dir),
        "STEAL_JSON": str(steal_dir / "steal.json"),
        "RUN_DIR": str(spec.run_dir),
        "BEACONS_DIR": str(spec.run_dir / "beacons"),
        "REPO_DIR": str(spec.repo_dir),
        "PRIO": str(node.priority),
        "FW_PRIO": str(fw_prio),
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "EXEC_TAG": exec_tag,
        "REVIEW_TAG": review_tag,
        "FIX_TAG": fix_tag,
        "TICKET_RULE": TICKET_RULE_CREATE if spec.steal.create_tickets else TICKET_RULE_PROPOSE,
    }
    rendered = render_template(tmpl, values)
    prio_line = _hw_priority_guidance(fw_prio, node.priority)
    cpu_spill_hint = "Use `--profile cpu --pausable --sync bundle` without chip/GPU pins for pure-CPU worker jobs."
    if spec.hw_park.enabled:
        rendered += (
            "\n## Hardware Auto-Park (Default)\n"
            f"Keep `/steal` micro-probes `<= {int(spec.hw_park.sync_threshold_s)}s` pure-CPU inline; if you must submit "
            "a longer `fast-worker` job, submit non-blocking (`fast-agent hw-submit` / `fast-worker submit` + `fast-agent hw-wait`) "
            "and end your turn without writing `steal.json` so `fast-agent` parks in `WAITING_HW` and resumes this session once done. "
            f"{cpu_spill_hint} {prio_line}\n"
        )
    else:
        rendered += f"\n## Hardware Priority\n{prio_line} {cpu_spill_hint}\n"
    return rendered


def build_continuation_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    role: str,
) -> str:
    """Compact prompt used when resuming a node that was checkpoint-paused mid-turn with its session intact."""
    node_dir = spec.run_dir / node.id
    if role == "exec":
        target = f"`{node_dir}/verdict.json` (and `receipt.json` / `items.ndjson` as specified)"
    elif role == "plan":
        target = f"your final `/deep-plan` brief and fenced JSON verdict block for `{node.id}`"
    elif role in {"review", "recheck"}:
        target = f"your error-finding audit and fenced JSON verdict block for `{node.id}`"
    elif role == "steal":
        target = f"`{node_dir}/steal/steal.json`, `steal.md`, and the fenced JSON block for `{node.id}`"
    else:
        target = f"`{node_dir}/fix.json` and updated `{node_dir}/verdict.json`"
    return (
        f"## Resuming After Operator Pause (Lane `{lane.id}`, Node `{node.id}`, Role `{role}`)\n"
        f"Your previous turn was paused by the operator, and your full conversation history and tool results "
        f"were preserved in this resumed session.\n"
        f"1. Inspect `{node_dir}` first to see what artifacts/logs already exist — **do NOT repeat completed work**.\n"
        f"2. The pause killed your in-flight command, so its last step may be incomplete: verify outputs before "
        f"trusting them. Check `fast-worker status` for jobs you submitted before the pause and reuse or cancel "
        f"them instead of submitting duplicates.\n"
        f"3. Continue from where you left off and finish {target}.\n"
    )


def build_hw_resume_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    role: str,
    jobs_summary: list[dict[str, object]],
    park_cycle: int = 1,
    interrupted_blocking: bool = False,
    timed_out: bool = False,
) -> str:
    """Compact resume prompt delivered automatically when parked fast-worker jobs reach terminal states."""
    node_dir = spec.run_dir / node.id
    if role == "exec":
        target = f"`{node_dir}/verdict.json` (and `receipt.json` / `items.ndjson` as specified)"
    elif role == "steal":
        target = f"`{node_dir}/steal/steal.json`, `steal.md`, and the fenced JSON block for `{node.id}`"
    else:
        target = f"`{node_dir}/fix.json` and updated `{node_dir}/verdict.json`"

    header_note = (
        "Your previous turn timed out waiting for hardware jobs to finish (`max_wait_s` exceeded); remaining jobs were cancelled."
        if timed_out
        else (
            "Your previous turn was automatically parked while waiting on blocking `fast-worker` job(s), and those job(s) have now finished."
            if interrupted_blocking
            else "The `fast-worker` hardware job(s) you submitted before parking have now finished."
        )
    )
    lines = [
        f"## Hardware Jobs Completed — Auto-Resuming (Lane `{lane.id}`, Node `{node.id}`, Role `{role}`, Park Cycle {park_cycle})",
        header_note,
        "Your warm conversation context and on-disk scripts/logs were preserved — **do NOT resubmit completed jobs**.",
        "",
        "### Job Receipts & Log Tails",
    ]
    for job in jobs_summary:
        jid = str(job.get("job_id") or "?")
        label = str(job.get("label") or jid)
        state = str(job.get("state") or "unknown")
        rc = job.get("exit_code")
        node_name = job.get("node_id") or "-"
        elapsed = job.get("elapsed_s")
        peak = job.get("peak_phys_gb")
        swap = job.get("swap_delta_mib")
        meta = [f"state=`{state}`", f"exit_code=`{rc}`", f"node=`{node_name}`"]
        if elapsed is not None:
            meta.append(f"elapsed=`{elapsed}s`")
        if peak is not None:
            meta.append(f"peak_phys_gb=`{peak}`")
        if swap is not None:
            meta.append(f"swap_delta_mib=`{swap}`")
        lines.append(f"- **`{jid}`** (`{label}`): " + ", ".join(meta))
        if job.get("error"):
            lines.append(f"  - Error: `{job['error']}`")
        tail = str(job.get("log_tail") or "").strip()
        if tail:
            lines.append("  ```text")
            lines.append(tail)
            lines.append("  ```")
    lines.extend(
        [
            "",
            "### Next Step",
            f"1. Inspect `{node_dir}` and full `fast-worker logs <job_id>` / `fast-worker receipt --json <job_id>` if you need more detail.",
            "2. If another hardware stage is required, submit it non-blocking and end your turn to park again.",
            f"3. Otherwise grade/analyze the results and finalize {target}.",
        ]
    )
    return "\n".join(lines) + "\n"


def _safe_markdown_fence(text: str) -> str:
    """Choose a backtick fence strictly longer than any contiguous backtick run in `text`."""
    longest = 0
    for m in re.finditer(r"`+", text):
        if len(m.group(0)) > longest:
            longest = len(m.group(0))
    return "`" * max(3, longest + 1)


def build_timeout_wip_block(
    *,
    node: NodeSpec,
    lane: LaneSpec,
    role: str,
    attempt: int,
    elapsed_s: float,
    timeout_s: int,
    session_mode: str,
    worktree_dir: Path | None,
    git_wip: Mapping[str, Any] | None,
    node_dir: Path,
    node_files: Sequence[Mapping[str, Any]] = (),
    lane_files: Sequence[Mapping[str, Any]] = (),
    log_tail: str = "",
    handoff_path: Path | None = None,
) -> str:
    """Format a bounded WIP-aware continuation header injected after a turn timeout."""
    lines = [
        f"## Timeout WIP Continuation Context (Lane `{lane.id}`, Node `{node.id}`, Role `{role}`, Attempt {attempt + 1})",
        f"- **Previous attempt timed out** after `{elapsed_s:.1f}s` (turn cap `{timeout_s}s`; continuation mode: `{session_mode}`).",
    ]
    if handoff_path is not None:
        lines.append(f"- **WIP snapshot packet:** `{handoff_path}`")
    lines.extend(
        [
            "",
            "### Mandatory WIP-Preservation Instructions (Do NOT Start Blind From Scratch)",
            "1. **Inspect existing uncommitted WIP first** (see git status/diff and file lists below). Do NOT rewrite working code, proofs, or scripts from scratch.",
            "2. **Continue from the last error or verification step** shown in the log tail below; fix remaining localized issues and finish verification.",
            f"3. Partial outputs in `{node_dir}` from the timed-out attempt are archived under `{node_dir.parent / 'history' / node.id}` before this retry starts so stale unverified verdicts cannot leak — re-run final verification and write fresh required deliverables (`verdict.json`, etc.).",
        ]
    )
    if worktree_dir is not None:
        branch = str((git_wip or {}).get("branch") or "")
        head = str((git_wip or {}).get("head") or "")
        head_info = f" (branch `{branch}`, HEAD `{head}`)" if (branch or head) else ""
        lines.extend(["", f"### Worktree State: `{worktree_dir}`{head_info}"])
        status_lines = list((git_wip or {}).get("status_short") or ())
        if status_lines:
            blob = "\n".join(str(x) for x in status_lines)
            fence = _safe_markdown_fence(blob)
            lines.append("**Uncommitted / Untracked Files (`git status --short`):**")
            lines.append(f"{fence}text")
            lines.extend(str(x) for x in status_lines)
            lines.append(fence)
        else:
            lines.append("- Worktree git status is clean (or not a git repository).")
        diff_stat = str((git_wip or {}).get("diff_stat") or "").strip()
        if diff_stat:
            fence = _safe_markdown_fence(diff_stat)
            lines.append("**Tracked Diff Summary (`git diff --stat`):**")
            lines.append(f"{fence}text")
            lines.append(diff_stat)
            lines.append(fence)
        diff_excerpt = str((git_wip or {}).get("diff_excerpt") or "").strip()
        if diff_excerpt:
            fence = _safe_markdown_fence(diff_excerpt)
            lines.append("**Bounded Tracked Diff Excerpt (`git diff --unified=2`):**")
            lines.append(f"{fence}diff")
            lines.append(diff_excerpt)
            lines.append(fence)
    if node_files:
        lines.extend(["", f"### Prior Attempt Files in `{node_dir}` (Archived Under `history/{node.id}/`)"])
        for entry in list(node_files)[:30]:
            lines.append(f"- `{entry.get('path')}` ({entry.get('bytes', '?')} B)")
    if lane_files:
        lines.extend(["", f"### Shared Lane Files (`lanes/{lane.id}`)"])
        for entry in list(lane_files)[:20]:
            lines.append(f"- `{entry.get('path')}` ({entry.get('bytes', '?')} B)")
    clean_tail = log_tail.strip()
    if clean_tail:
        fence = _safe_markdown_fence(clean_tail)
        lines.extend(["", "### Prior Attempt Tail (Output / Error Context)"])
        lines.append(f"{fence}text")
        lines.append(clean_tail)
        lines.append(fence)
    return "\n".join(lines) + "\n"


def build_dirty_worktree_handoff_block(
    *,
    node: NodeSpec,
    worktree_dir: Path,
    upstream_failures: Sequence[tuple[str, str, str | None]],
    status_lines: Sequence[str],
) -> str:
    """Warn a downstream node when a shared worktree still holds dirty WIP from a failed upstream node."""
    ups = ", ".join(
        f"`{nid}` ({tag}" + (f", WIP packet `{pkt}`" if pkt else "") + ")"
        for nid, tag, pkt in upstream_failures
    )
    blob = "\n".join(str(x) for x in status_lines)
    fence = _safe_markdown_fence(blob)
    lines = [
        f"## Dirty Worktree Quarantine Notice (Node `{node.id}`)",
        f"- Shared worktree `{worktree_dir}` contains uncommitted WIP left after non-PROCEED upstream node(s): {ups}.",
        "- Upstream review/fix has already settled. Before editing or resetting the worktree, inspect or quarantine these dirty files (e.g., into `lanes/<lane>/wip_backup/` or a git stash) so you neither lose salvageable WIP nor accidentally commit unrelated files into this node's diff.",
        "",
        "**Current `git status --short`:**",
        f"{fence}text",
        *(str(x) for x in status_lines),
        fence,
    ]
    return "\n".join(lines) + "\n"


def audit_policy_summary(policy: AuditPolicy) -> dict[str, object]:
    return {
        "forbid_repo_edits": policy.forbid_repo_edits,
        "allow_git_paths": list(policy.allow_git_paths),
        "required_artifacts": list(policy.required_artifacts),
        "check_python_syntax": policy.check_python_syntax,
        "fail_closed_on_hard_invariants": policy.fail_closed_on_hard_invariants,
    }
