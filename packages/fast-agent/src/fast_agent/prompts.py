"""Safe single-pass prompt templating, warm/cold skill preloading, and role templates."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
from typing import Mapping

from .models import AuditPolicy, DagSpec, LaneSpec, NodeSpec, RoleConfig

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

## Required Output Format
Write a concise error-finding report classifying each real issue as `CRITICAL_ERROR` (invalidates verdict -> `NEEDS_FIX`), `MAJOR_GAP` (serious fixable omission -> `NEEDS_FIX`), or `MINOR_GAP` (`PASS_WITH_NOTES`).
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
  "rerun_required": false
}
```
Use `NEEDS_FIX` ONLY for concrete, fixable harness/integrity/math/code defects inside `{{NODE_DIR}}` — NEVER mark `NEEDS_FIX` solely because an experiment honestly concluded `KILL`.
"""

DEFAULT_FIXER_TEMPLATE = """# Hindsight-Safe Fixer — {{NODE_ID}} (Lane {{LANE_ID}}, Fix Round {{FIX_ROUND}})
Tickets: {{TICKETS}}

{{SKILL_BLOCK}}

An independent blind review marked `{{NODE_ID}}` as `NEEDS_FIX`.
Per the Hindsight Anchoring Law, you are NOT shown the original executor's reasoning transcript. Repair ONLY the concrete `critical_errors` and `major_gaps` listed in the review.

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
5. Write `{{FIX_JSON}}`:
```json
{
  "node_id": "{{NODE_ID}}",
  "status": "FIXED | PARTIAL | FAILED",
  "summary": "One concise sentence (<= 160 chars) describing the fix",
  "addressed_errors": [],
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
1. Read `{{REVIEW_MD}}` and `{{REVIEW_JSON}}`. Repair ONLY the concrete `critical_errors` and `major_gaps`; do not expand scope.
2. Do not defend the original approach: if the reviewer is right, fix it; if a finding is wrong, say why in `fix.json` with evidence.
3. Respect repository boundaries: do NOT mutate tracked repo files outside allowed paths. Never move preregistered thresholds post-hoc to rescue a failed hypothesis.
4. If `rerun_required` is true (or measurement/eval code changed), rerun ONLY the affected experiment/slice and update `receipt.json`, `items.ndjson`, `summary.md`, and `{{VERDICT_JSON}}`.
5. Write `{{FIX_JSON}}`:
```json
{
  "node_id": "{{NODE_ID}}",
  "status": "FIXED | PARTIAL | FAILED",
  "summary": "One concise sentence (<= 160 chars) describing the fix",
  "addressed_errors": [],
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
    mini_plan_path = node_dir / "mini_plan.md"
    mini_plan_block = ""
    if plan_ready and mini_plan_path.is_file():
        mini_plan_text = mini_plan_path.read_text(encoding="utf-8", errors="replace").strip()
        if mini_plan_text:
            mini_plan_block = (
                f"\n## Pre-Computed `/deep-plan` Mini-Plan (`{mini_plan_path}`)\n"
                f"Prepared concurrently ahead of this step — follow its verified seams, upstream receipts, and negative controls:\n\n"
                f"{mini_plan_text[:6000]}\n"
            )
    verdict = (
        f"Write a JSON object to `{node_dir}/verdict.json` with node_id={node.id!r}, tag "
        "(PROCEED, KILL or ERROR) and summary. For PROCEED, report hard_invariants_ok and "
        "negative_controls_passed as JSON booleans. Both checks must pass."
    )
    return f"{skill_block}{mini_plan_block}\n{body.strip()}\n\n{verdict}\n"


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
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "NODE_PROMPT_PATH": str(node.prompt_file) if node.prompt_file else (node.prompt_text or str(node.command)),
        "UPSTREAM_TAGS_JSON": json.dumps(dict(upstream_tags), sort_keys=True),
    }
    return render_template(tmpl, values)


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


def build_fixer_prompt(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    fix_round: int,
    is_warm: bool,
    same_agent: bool = False,
) -> str:
    """Fix prompt: the executor fixing its own work in its session (`same_agent`), or an independent fixer."""
    if spec.fixer_template_file is not None:
        tmpl = spec.fixer_template_file.read_text(encoding="utf-8")
    else:
        tmpl = DEFAULT_SELF_FIX_TEMPLATE if same_agent else DEFAULT_FIXER_TEMPLATE
    node_dir = spec.run_dir / node.id
    review = "recheck" if fix_round > 1 else "review"
    values = {
        "SKILL_BLOCK": build_skill_block(lane, spec.run_dir, is_warm=is_warm),
        "NODE_ID": node.id,
        "LANE_ID": lane.id,
        "NODE_DIR": str(node_dir),
        "RUN_DIR": str(spec.run_dir),
        "ROOT_DIR": str(spec.run_dir),
        "REPO_DIR": str(spec.repo_dir),
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "REVIEW_MD": str(node_dir / f"{review}.md"),
        "REVIEW_JSON": str(node_dir / f"{review}.json"),
        "FIX_JSON": str(node_dir / "fix.json"),
        "VERDICT_JSON": str(node_dir / "verdict.json"),
        "FIX_ROUND": str(fix_round),
    }
    return render_template(tmpl, values)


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
        "TICKETS": ", ".join(node.tickets) if node.tickets else "(none)",
        "PLAN_PATH": str(spec.plan_path) if spec.plan_path else "(none)",
        "EXEC_TAG": exec_tag,
        "REVIEW_TAG": review_tag,
        "FIX_TAG": fix_tag,
        "TICKET_RULE": TICKET_RULE_CREATE if spec.steal.create_tickets else TICKET_RULE_PROPOSE,
    }
    return render_template(tmpl, values)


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


def audit_policy_summary(policy: AuditPolicy) -> dict[str, object]:
    return {
        "forbid_repo_edits": policy.forbid_repo_edits,
        "allow_git_paths": list(policy.allow_git_paths),
        "required_artifacts": list(policy.required_artifacts),
        "check_python_syntax": policy.check_python_syntax,
        "fail_closed_on_hard_invariants": policy.fail_closed_on_hard_invariants,
    }
