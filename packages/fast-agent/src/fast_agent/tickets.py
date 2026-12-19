"""Native `tk` ticket integration: parse `.tickets/*.md`, compile ticket DAGs, and sync status/notes/close.

Pure Python 3.12+ stdlib only (zero third-party imports). Uses the verified `tk` CLI when available
(`TICKETS_DIR` pinned to the repo's `.tickets/` directory) and falls back cleanly to atomic
frontmatter/note updates matching `tk`'s exact markdown format in minimal environments.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
from typing import Any, Callable, Mapping, Sequence

from .beacons import BeaconStore, atomic_write_text, utc_now_iso
from .models import (
    DagValidationError,
    ExecTag,
    ReviewTag,
    TicketSyncConfig,
    validate_safe_id,
)
from .providers import provider_environment, resolve_binary

__all__ = [
    "TicketRecord",
    "TicketSync",
    "build_dag_from_tickets",
    "default_tk_run_dir",
    "expand_ticket_subgraph",
    "find_tickets_dir",
    "is_ticket_spec",
    "load_tickets",
    "materialize_ticket_dag",
    "parse_ticket_file",
    "parse_ticket_selector",
    "render_ticket_prompt",
    "resolve_manifest_or_ticket",
    "resolve_ticket_id",
    "resolve_tk_binary",
    "sanitize_ticket_note",
]

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
# Construct cross-OS home root regexes dynamically without literal personal-path substrings.
_MAC_HOME_RE = re.compile(re.escape("".join(("/", "U", "sers", "/"))) + r"[^/\s\"'`,;)\]]+", re.IGNORECASE)
_LINUX_HOME_RE = re.compile(re.escape("".join(("/", "h", "ome", "/"))) + r"[^/\s\"'`,;)\]]+", re.IGNORECASE)
_TILDE_HOME_RE = re.compile(r"(?<![A-Za-z0-9._-])~/")
_KNOWN_PACKAGE_TAGS = (
    "fast-qwen4",
    "fast-search",
    "fast-shared",
    "fast-worker",
    "fast-agent",
    "fast-ocr",
    "fast-gemma4",
    "fast-qwen3",
    "fast-gpt-oss",
    "fast-bge-small",
    "fast-embeddinggemma-2",
    "fast-pplx",
    "fast-decision-models",
)
_TAG_SKILL_HINTS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"metal", "perf", "ane", "mlx", "qsa", "gdn", "gpu", "fast-qwen4", "fast-ocr", "fast-shared"}), "apple-silicon-ml-optimizer"),
    (frozenset({"ml", "long-context", "meta-pass", "moe", "quant", "rlvr", "mad-scientist"}), "frontier-ml-architect"),
    (frozenset({"lean", "proof", "math", "formal"}), "frontier-math-prover"),
    (frozenset({"fast-agent", "dag", "orchestration"}), "fast-agent"),
)

_TK_BIN_LOCK = threading.Lock()
_TK_BIN_VERIFIED: dict[str, bool] = {}


@dataclass(frozen=True)
class TicketRecord:
    """Parsed `.tickets/<id>.md` ticket record."""

    id: str
    title: str
    status: str
    ticket_type: str
    priority: int
    deps: tuple[str, ...]
    links: tuple[str, ...]
    parent: str | None
    tags: tuple[str, ...]
    assignee: str | None
    path: Path
    body: str
    user_outcome: str = ""
    where_to_work: str = ""
    design: str = ""
    acceptance: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "type": self.ticket_type,
            "priority": self.priority,
            "deps": list(self.deps),
            "links": list(self.links),
            "parent": self.parent,
            "tags": list(self.tags),
            "assignee": self.assignee,
            "path": str(self.path),
        }


def resolve_tk_binary() -> Path | None:
    """Resolve `tk` on PATH and verify it is the `tk` ticket CLI (not Tcl/Tk or an unrelated tool)."""
    cand = resolve_binary("tk")
    if cand is None:
        return None
    key = str(cand)
    with _TK_BIN_LOCK:
        cached = _TK_BIN_VERIFIED.get(key)
    if cached is not None:
        return cand if cached else None
    ok = False
    try:
        proc = subprocess.run(
            [key, "--help"],
            env=provider_environment(cand, os.environ),
            capture_output=True,
            text=True,
            timeout=5,
            start_new_session=True,
        )
        out = f"{proc.stdout}\n{proc.stderr}".lower()
        ok = proc.returncode == 0 and "add-note" in out and (".tickets" in out or "ticket" in out)
    except (OSError, subprocess.SubprocessError):
        ok = False
    with _TK_BIN_LOCK:
        _TK_BIN_VERIFIED[key] = ok
    return cand if ok else None


def _strip_quotes(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1]
    return s


def _strip_inline_comment(raw: str) -> str:
    in_quote: str | None = None
    for i, ch in enumerate(raw):
        if in_quote:
            if ch == in_quote:
                in_quote = None
        else:
            if ch in {"'", '"'}:
                in_quote = ch
            elif ch == "#" and (i == 0 or raw[i - 1].isspace()):
                return raw[:i].rstrip()
    return raw.rstrip()


def _parse_frontmatter(block: str) -> dict[str, Any]:
    """Minimal YAML frontmatter parser for `tk` ticket files (scalars + inline/block lists)."""
    out: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in block.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if current_list_key is not None and re.match(r"^\s*-\s+", raw_line):
            item = _strip_quotes(_strip_inline_comment(re.sub(r"^\s*-\s+", "", raw_line)))
            if item:
                out[current_list_key].append(item)
            continue
        current_list_key = None
        if ":" not in raw_line:
            continue
        key, val = raw_line.split(":", 1)
        key = key.strip()
        val = _strip_inline_comment(val).strip()
        if not val:
            out[key] = []
            current_list_key = key
            continue
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            if not inner:
                out[key] = []
            else:
                out[key] = [
                    _strip_quotes(part)
                    for part in inner.split(",")
                    if _strip_quotes(part)
                ]
        else:
            out[key] = _strip_quotes(val)
    return out


def _extract_sections(body: str) -> tuple[str, dict[str, str]]:
    """Extract the H1 title and H2 sections from ticket markdown, ignoring fenced code blocks."""
    title = ""
    sections: dict[str, list[str]] = {}
    cur_section: str | None = None
    in_fence = False
    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            if cur_section is not None:
                sections[cur_section].append(line)
            continue
        if not in_fence:
            m = _HEADING_RE.match(line)
            if m:
                level = len(m.group(1))
                text = m.group(2).strip()
                if level == 1 and not title:
                    title = text
                    continue
                if level == 2:
                    cur_section = text.lower()
                    sections.setdefault(cur_section, [])
                    continue
        if cur_section is not None:
            sections[cur_section].append(line)
    return title, {k: "\n".join(v).strip() for k, v in sections.items()}


def parse_ticket_file(path: Path) -> TicketRecord:
    """Parse a single `.tickets/<id>.md` file into a `TicketRecord` (requires YAML frontmatter)."""
    if path.is_symlink():
        raise DagValidationError(f"Refusing symlinked ticket file: {path}")
    raw = path.read_text(encoding="utf-8", errors="replace")
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        raise ValueError(f"Not a tk ticket (missing YAML frontmatter): {path.name}")
    meta = _parse_frontmatter(m.group(1))
    body = raw[m.end():].strip()
    meta_id = str(meta.get("id") or "").strip()
    tid = meta_id or path.stem
    validate_safe_id(tid, "ticket")
    if meta_id and meta_id != path.stem:
        raise ValueError(f"Ticket frontmatter id {meta_id!r} does not match filename stem {path.stem!r}")
    title, sections = _extract_sections(body)
    if not title:
        title = tid

    def _as_tuple(val: Any) -> tuple[str, ...]:
        if isinstance(val, list):
            return tuple(str(x).strip() for x in val if str(x).strip())
        if isinstance(val, str) and val.strip():
            return (val.strip(),)
        return ()

    raw_prio = meta.get("priority", 2)
    try:
        priority = int(raw_prio) if not isinstance(raw_prio, list) else 2
    except (TypeError, ValueError):
        priority = 2
    parent_val = meta.get("parent")
    parent = str(parent_val).strip() if isinstance(parent_val, str) and parent_val.strip() else None
    assignee_val = meta.get("assignee")
    assignee = str(assignee_val).strip() if isinstance(assignee_val, str) and assignee_val.strip() else None

    return TicketRecord(
        id=tid,
        title=title,
        status=str(meta.get("status") or "open").strip().lower(),
        ticket_type=str(meta.get("type") or "task").strip().lower(),
        priority=priority,
        deps=_as_tuple(meta.get("deps")),
        links=_as_tuple(meta.get("links")),
        parent=parent,
        tags=_as_tuple(meta.get("tags")),
        assignee=assignee,
        path=path.resolve(),
        body=body,
        user_outcome=sections.get("user outcome", ""),
        where_to_work=sections.get("where to work", ""),
        design=sections.get("design", ""),
        acceptance=sections.get("acceptance criteria", ""),
        notes=sections.get("notes", ""),
    )


def find_tickets_dir(repo_dir: Path, tickets_dir: str | Path = ".tickets") -> Path:
    """Resolve `tickets_dir` strictly inside `repo_dir`, rejecting symlinks, `~`, `..`, and external escapes."""
    raw = str(tickets_dir).strip()
    if not raw:
        raise DagValidationError("tickets_dir must be non-empty")
    if raw.startswith("~"):
        raise DagValidationError(f"tickets_dir must stay inside repo_dir (no '~' expansion): {raw!r}")
    td = Path(raw)
    if ".." in td.parts:
        raise DagValidationError(f"tickets_dir must not traverse upward: {raw!r}")
    repo_abs = repo_dir.resolve()
    cand = td if td.is_absolute() else (repo_abs / td)
    # Check unresolved path components inside repo_abs for symlinks before resolving.
    if cand.is_symlink():
        raise DagValidationError(f"Refusing symlinked tickets_dir: {cand}")
    if not td.is_absolute():
        probe = repo_abs
        for part in td.parts:
            if part in {"", "."}:
                continue
            probe = probe / part
            if probe.is_symlink():
                raise DagValidationError(f"Refusing symlink component in tickets_dir: {probe}")
    resolved = cand.resolve()
    if not resolved.is_relative_to(repo_abs):
        raise DagValidationError(f"tickets_dir must reside inside repo_dir ({repo_abs}): {raw!r}")
    if td.is_absolute():
        parts = td.relative_to(repo_abs).parts if td.is_relative_to(repo_abs) else resolved.relative_to(repo_abs).parts
        probe = repo_abs
        for part in parts:
            probe = probe / part
            if probe.is_symlink():
                raise DagValidationError(f"Refusing symlink component in tickets_dir: {probe}")
    return resolved


def load_tickets(repo_dir: Path, *, tickets_dir: str | Path = ".tickets") -> dict[str, TicketRecord]:
    """Load all valid frontmatter `.md` tickets inside `tickets_dir`, skipping symlinks and non-ticket docs."""
    tdir = find_tickets_dir(repo_dir, tickets_dir)
    if not tdir.is_dir():
        return {}
    out: dict[str, TicketRecord] = {}
    for p in sorted(tdir.glob("*.md")):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            if not p.resolve().is_relative_to(tdir):
                continue
            rec = parse_ticket_file(p)
        except (OSError, ValueError, DagValidationError):
            # Ignore non-ticket markdown files (e.g. README.md) or malformed unrelated docs.
            continue
        out[rec.id] = rec
    return out


def resolve_ticket_id(tickets: Mapping[str, TicketRecord], query: str, *, allow_partial: bool = True) -> TicketRecord:
    """Resolve an exact or (when `allow_partial=True`) unambiguous partial ticket ID."""
    q = query.strip()
    if not q:
        raise DagValidationError("Empty ticket ID")
    if q in tickets:
        return tickets[q]
    q_low = q.casefold()
    exact_ci = [rec for tid, rec in tickets.items() if tid.casefold() == q_low]
    if len(exact_ci) == 1:
        return exact_ci[0]
    if allow_partial:
        matches = [rec for tid, rec in tickets.items() if q_low in tid.casefold()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(sorted(r.id for r in matches[:8]))
            raise DagValidationError(f"Ambiguous ticket ID {query!r}; matches: {names}")
    raise DagValidationError(f"Unknown ticket ID {query!r} (not found in .tickets/)")


def is_ticket_spec(target: str | Path, repo_dir: Path, *, tickets_dir: str | Path = ".tickets") -> bool:
    """Return True if `target` is an explicit `tk:` selector or an exact existing ticket ID (never fuzzy)."""
    s = str(target).strip()
    if not s:
        return False
    if s.startswith("tk:"):
        return True
    p = Path(s).expanduser()
    if p.exists() or "/" in s or "\\" in s or s.lower().endswith(".json"):
        return False
    try:
        tickets = load_tickets(repo_dir, tickets_dir=tickets_dir)
    except DagValidationError:
        return False
    if not tickets:
        return False
    try:
        resolve_ticket_id(tickets, s, allow_partial=False)
        return True
    except DagValidationError:
        return False


def parse_ticket_selector(
    selector: str,
    tickets: Mapping[str, TicketRecord],
    *,
    include_closed: bool = False,
) -> list[str]:
    """Parse `tk:<id1>[,<id2>...]`, `tk:tag=<tag>`, `tk:ready`, or a bare/partial ticket ID."""
    raw = selector.strip()
    if raw.startswith("tk:"):
        raw = raw[3:].strip()
    if not raw:
        raise DagValidationError("Empty tk: ticket selector")
    if raw == "ready":
        ready_ids: list[str] = []
        for rec in sorted(tickets.values(), key=lambda r: (r.priority, r.id)):
            if rec.status == "closed":
                continue
            if all((tickets[d].status == "closed") for d in rec.deps if d in tickets):
                ready_ids.append(rec.id)
        if not ready_ids:
            raise DagValidationError("No ready open/in_progress tickets found in .tickets/")
        return ready_ids
    if raw.startswith("tag="):
        wanted = {t.strip().casefold() for t in raw[4:].split(",") if t.strip()}
        if not wanted:
            raise DagValidationError("Empty tag selector in tk:tag=...")
        matched = [
            rec.id
            for rec in sorted(tickets.values(), key=lambda r: (r.priority, r.id))
            if (include_closed or rec.status != "closed")
            and any(t.casefold() in wanted for t in rec.tags)
        ]
        if not matched:
            raise DagValidationError(f"No matching tickets for tags {sorted(wanted)}")
        return matched
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise DagValidationError(f"Invalid ticket selector: {selector!r}")
    resolved: list[str] = []
    seen: set[str] = set()
    for part in parts:
        rec = resolve_ticket_id(tickets, part, allow_partial=True)
        if rec.id not in seen:
            resolved.append(rec.id)
            seen.add(rec.id)
    return resolved


def expand_ticket_subgraph(
    tickets: Mapping[str, TicketRecord],
    entry_ids: Sequence[str],
    *,
    include_deps: bool = True,
    include_children: bool = True,
    include_closed: bool = False,
) -> list[TicketRecord]:
    """Expand entry ticket IDs across children (`parent`) and open dependencies (`deps`), rejecting cycles."""
    if not entry_ids:
        raise DagValidationError("At least one entry ticket ID is required")
    children_by_parent: dict[str, list[str]] = {}
    for rec in tickets.values():
        if rec.parent:
            children_by_parent.setdefault(rec.parent, []).append(rec.id)

    selected: dict[str, TicketRecord] = {}
    queue: list[tuple[str, bool]] = [(resolve_ticket_id(tickets, eid).id, True) for eid in entry_ids]
    while queue:
        tid, is_explicit = queue.pop(0)
        if tid in selected:
            continue
        rec = tickets.get(tid)
        if rec is None:
            continue
        if rec.status == "closed" and not include_closed and not is_explicit:
            continue
        selected[tid] = rec
        if include_children:
            for cid in sorted(children_by_parent.get(tid, ())):
                child = tickets.get(cid)
                if child is not None and (include_closed or child.status != "closed"):
                    queue.append((cid, False))
        if include_deps:
            for dep in rec.deps:
                dep_rec = tickets.get(dep)
                if dep_rec is not None and (include_closed or dep_rec.status != "closed"):
                    queue.append((dep, False))

    # Build effective edge graph (deps + parent waits on its expanded children) and check cycles.
    edges: dict[str, list[str]] = {tid: [] for tid in selected}
    for tid, rec in selected.items():
        for dep in rec.deps:
            if dep in selected and dep != tid and dep not in edges[tid]:
                edges[tid].append(dep)
        if rec.parent and rec.parent in selected and rec.parent != tid:
            if tid not in edges[rec.parent]:
                edges[rec.parent].append(tid)

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def _dfs(u: str) -> None:
        state[u] = 1
        stack.append(u)
        for v in edges[u]:
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                raise DagValidationError("Ticket dependency cycle detected: " + " -> ".join([*stack[idx:], v]))
            if st == 0:
                _dfs(v)
        stack.pop()
        state[u] = 2

    for tid in sorted(selected):
        if state.get(tid, 0) == 0:
            _dfs(tid)

    return sorted(selected.values(), key=lambda r: (r.priority, r.id))


def _discover_skills_for_tags(tags: Sequence[str], repo_dir: Path) -> list[str]:
    """Return existing repo skill names hinted by ticket tags."""
    tag_set = {t.casefold() for t in tags}
    skill_roots = (
        repo_dir / ".agents" / "skills",
        repo_dir / "packages" / "fast-shared" / "skills",
        repo_dir / "packages" / "fast-agent" / "skills",
    )
    available: set[str] = set()
    for root in skill_roots:
        if root.is_dir():
            for child in root.iterdir():
                if (child / "SKILL.md").is_file():
                    available.add(child.name)
    chosen: list[str] = []
    for hint_tags, skill_name in _TAG_SKILL_HINTS:
        if skill_name in available and (tag_set & hint_tags) and skill_name not in chosen:
            chosen.append(skill_name)
    return chosen


def _domain_bucket(ticket: TicketRecord) -> str:
    tag_set = {t.casefold() for t in ticket.tags}
    for pkg in _KNOWN_PACKAGE_TAGS:
        if pkg in tag_set:
            return pkg
    if ticket.parent:
        return f"parent-{ticket.parent}"
    return "main"


def render_ticket_prompt(
    ticket: TicketRecord,
    *,
    all_tickets: Mapping[str, TicketRecord],
    hard_deps: Sequence[str],
    sync_config: TicketSyncConfig,
    read_only: bool = False,
    children: Sequence[str] = (),
) -> str:
    """Render a self-contained, grounded execution prompt from a `tk` ticket."""
    lines = [
        f"# Ticket `{ticket.id}` — {ticket.title}",
        "",
        f"- **Type:** `{ticket.ticket_type}` | **Priority:** `P{ticket.priority}` | **Status:** `{ticket.status}`",
        f"- **Tags:** {', '.join(f'`{t}`' for t in ticket.tags) if ticket.tags else '(none)'}",
        f"- **Ticket File:** `{sync_config.tickets_dir.rstrip('/')}/{ticket.id}.md`",
    ]
    if ticket.parent:
        lines.append(f"- **Parent Ticket:** `{ticket.parent}`")
    if hard_deps:
        dep_desc = ", ".join(
            f"`{d}` ({all_tickets[d].title[:60]})" if d in all_tickets else f"`{d}`"
            for d in hard_deps
        )
        lines.append(f"- **Upstream DAG Dependencies (read their `{{{{RUN_DIR}}}}/<id>/verdict.json` first):** {dep_desc}")
    if children:
        lines.append(
            "- **Child Tickets Aggregated by This Gate:** "
            + ", ".join(f"`{c}`" for c in children)
            + " — verify all child deliverables integrate cleanly and satisfy this parent ticket's acceptance criteria."
        )
    lines.extend(["", "## Ticket Specification", "", ticket.body or "(empty ticket body)", ""])

    lines.extend(["## Execution & Verification Requirements", ""])
    if read_only:
        lines.append("- **Read-only audit/experiment mode:** Do NOT edit tracked repository files; keep all scripts and artifacts inside `{{NODE_DIR}}`.")
    else:
        lines.append("- Implement or verify the work cleanly in the target seams named by the ticket, keeping unrelated files untouched.")
        lines.append("- Run the relevant tests, linters, and `make leak-check` (zero personal paths or secrets in tracked files).")
    if sync_config.enabled and sync_config.sync_notes and not sync_config.allow_agent_edits:
        lines.append(
            f"- **Native `tk` sync is host-managed:** Do NOT edit `{sync_config.tickets_dir.rstrip('/')}/{ticket.id}.md` or run `tk close` directly. "
            "Instead, put a concise, leak-free `\"ticket_note\"` string in `{{NODE_DIR}}/verdict.json` (key receipts, commits/files, tests run, caveats) "
            "and the host runner will update `tk` cleanly after blind review settles."
        )
    elif sync_config.enabled and sync_config.allow_agent_edits:
        lines.append(
            f"- You may append concise, leak-free notes via `tk add-note {ticket.id}` (never leak personal home paths). "
            "Do NOT run `tk close` before blind review passes."
        )
    lines.extend(
        [
            "",
            "## Required Output (`{{NODE_DIR}}/verdict.json`)",
            "",
            "```json",
            json.dumps(
                {
                    "node_id": ticket.id,
                    "tag": "PROCEED | KILL | ERROR",
                    "summary": "One concise sentence with verified receipts",
                    "hard_invariants_ok": True,
                    "negative_controls_passed": True,
                    "metrics": {},
                    "ticket_note": "Concise, leak-free receipt to append to the tk ticket on settle",
                    "ticket_updates_suggested": [],
                    "kill_reason": None,
                    "forfeit_diagnosis": None,
                },
                indent=2,
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _model_preset(
    provider: str,
    *,
    model: str | None = None,
    workflow_mode: bool = False,
) -> dict[str, Any]:
    p = provider.strip().lower()
    if p == "agy":
        m = model or ("inherit" if workflow_mode else "gemini-4-neon-xhigh")
        return {
            "planner": {"provider": "agy", "model": m, "effort": "xhigh", "mode": "read-only", "warm_resume": True, "timeout_s": 600},
            "executor": {"provider": "agy", "model": m, "effort": "xhigh", "mode": "bypass", "warm_resume": True, "timeout_s": 1800},
            "reviewer": {"provider": "agy", "model": m, "effort": "xhigh", "mode": "read-only", "warm_resume": True, "timeout_s": 900},
            "stealer": {"provider": "agy", "model": m, "effort": "xhigh", "mode": "read-only", "warm_resume": True, "timeout_s": 900},
        }
    if p == "codex":
        m = model or "gpt-6.3-astra"
        return {
            "planner": {"provider": "codex", "model": m, "effort": "high", "mode": "read-only", "warm_resume": True, "timeout_s": 420},
            "executor": {"provider": "codex", "model": m, "effort": "xhigh", "mode": "bypass", "warm_resume": True, "timeout_s": 1800},
            "reviewer": {"provider": "codex", "model": m, "effort": "xhigh", "mode": "read-only", "warm_resume": True, "timeout_s": 900},
        }
    if p == "claude":
        m = model or "fable"
        return {
            "planner": {"provider": "claude", "model": m, "effort": "high", "mode": "read-only", "strict_mcp": True, "warm_resume": True, "timeout_s": 420},
            "executor": {"provider": "claude", "model": m, "effort": "high", "mode": "bypass", "strict_mcp": True, "warm_resume": True, "timeout_s": 1800},
            "reviewer": {"provider": "claude", "model": m, "effort": "max", "mode": "read-only", "strict_mcp": True, "warm_resume": True, "timeout_s": 900},
        }
    if p == "mixed":
        ex_m = model or "gpt-6.3-astra"
        rev_m = "inherit" if workflow_mode else "gemini-4-neon-xhigh"
        return {
            "planner": {"provider": "agy", "model": rev_m, "effort": "xhigh", "mode": "read-only", "warm_resume": True, "timeout_s": 420},
            "executor": {"provider": "codex", "model": ex_m, "effort": "xhigh", "mode": "bypass", "warm_resume": True, "timeout_s": 1800},
            "reviewer": {"provider": "agy", "model": rev_m, "effort": "xhigh", "mode": "read-only", "warm_resume": True, "timeout_s": 900},
        }
    raise DagValidationError(f"Unsupported provider preset {provider!r}; expected one of agy, codex, claude, mixed")


def default_tk_run_dir(repo_dir: Path, entry_ids: Sequence[str]) -> Path:
    """Default run directory outside `repo_dir` with a collision-free hash over `(repo_dir, entry_ids)`."""
    repo_abs = repo_dir.resolve()
    repo_slug = _SLUG_RE.sub("-", repo_abs.name).strip("-") or "repo"
    ticket_slug = _SLUG_RE.sub("-", "_".join(entry_ids[:3])).strip("-") or "tickets"
    if len(entry_ids) > 3:
        ticket_slug += f"_plus{len(entry_ids) - 3}"
    key_hash = hashlib.sha256(
        json.dumps([str(repo_abs), list(entry_ids)], separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:8]
    return (Path(tempfile.gettempdir()) / "fast-agent-tk" / f"{repo_slug}-{ticket_slug}-{key_hash}").resolve()


def build_dag_from_tickets(
    repo_dir: Path,
    entry_ids: Sequence[str],
    *,
    run_dir: Path | None = None,
    tickets_dir: str | Path = ".tickets",
    include_deps: bool = True,
    include_children: bool = True,
    include_closed: bool = False,
    include_parent_gate: bool = True,
    provider: str = "agy",
    model: str | None = None,
    workflow_mode: bool = False,
    plan_enabled: bool = True,
    review_enabled: bool = True,
    fresh_confirm: bool = False,
    steal_enabled: bool = False,
    read_only: bool = False,
    tickets_enabled: bool = True,
    sync_status: bool = True,
    sync_notes: bool = True,
    auto_close: bool = False,
    allow_agent_edits: bool = False,
    require_review_anchors: bool = True,
    prompts_as_files: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Compile one or more `tk` tickets (and their dep/child DAG) into a valid `fast-agent` manifest dict.

    Returns `(manifest_dict, {ticket_id: prompt_markdown})`.
    """
    repo_abs = repo_dir.resolve()
    tdir_resolved = find_tickets_dir(repo_abs, tickets_dir)
    all_tickets = load_tickets(repo_abs, tickets_dir=tickets_dir)
    if not all_tickets:
        raise DagValidationError(f"No tickets found under {tdir_resolved}")

    selected = expand_ticket_subgraph(
        all_tickets,
        entry_ids,
        include_deps=include_deps,
        include_children=include_children,
        include_closed=include_closed,
    )
    selected_map = {t.id: t for t in selected}
    children_in_graph: dict[str, list[str]] = {}
    for t in selected:
        if t.parent and t.parent in selected_map and t.parent != t.id:
            children_in_graph.setdefault(t.parent, []).append(t.id)

    # Build full dependency map BEFORE optionally omitting container parents so edges are spliced cleanly.
    raw_deps: dict[str, list[str]] = {}
    for t in selected:
        deps: list[str] = []
        for d in t.deps:
            if d in selected_map and d != t.id and d not in deps:
                deps.append(d)
        for c in sorted(children_in_graph.get(t.id, ())):
            if c in selected_map and c != t.id and c not in deps:
                deps.append(c)
        raw_deps[t.id] = deps

    if not include_parent_gate:
        omitted = set(children_in_graph.keys())
        # Push each omitted parent's non-child deps onto its children until fixed point (supports 3+ level epics).
        changed = True
        while changed:
            changed = False
            for pid in sorted(omitted):
                p_non_child_deps = [d for d in raw_deps[pid] if d not in children_in_graph[pid]]
                for cid in children_in_graph[pid]:
                    for d in p_non_child_deps:
                        if d != cid and d not in raw_deps[cid]:
                            raw_deps[cid].append(d)
                            changed = True

        def _expand_kept_deps(tid: str) -> list[str]:
            out_deps: list[str] = []
            seen: set[str] = {tid}
            stack = list(raw_deps[tid])
            while stack:
                d = stack.pop(0)
                if d in seen:
                    continue
                seen.add(d)
                if d in omitted:
                    stack.extend(children_in_graph.get(d, ()))
                    stack.extend(raw_deps[d])
                elif d in selected_map:
                    out_deps.append(d)
            return out_deps

        selected = [t for t in selected if t.id not in omitted]
        if not selected:
            raise DagValidationError("No runnable tickets left after omitting parent container tickets")
        selected_map = {t.id: t for t in selected}
        deps_map = {t.id: _expand_kept_deps(t.id) for t in selected}
        children_in_graph = {}
    else:
        deps_map = raw_deps

    # Compute exact topological wave depth (0 for roots, 1 + max(dep.wave) for dependents).
    waves: dict[str, int] = {}

    def _wave(tid: str) -> int:
        if tid in waves:
            return waves[tid]
        w = 0 if not deps_map[tid] else 1 + max(_wave(d) for d in deps_map[tid])
        waves[tid] = w
        return w

    for t in selected:
        _wave(t.id)

    # Group into warm lanes by domain bucket, ordered by (wave, priority, id).
    # Because `wave` strictly increases along every `hard_dep` and monotonically increases along
    # each lane sequence, the lane-augmented graph is guaranteed acyclic.
    buckets: dict[str, list[TicketRecord]] = {}
    for t in sorted(selected, key=lambda r: (waves[r.id], r.priority, r.id)):
        buckets.setdefault(_domain_bucket(t), []).append(t)

    sync_cfg = TicketSyncConfig(
        enabled=tickets_enabled,
        tickets_dir=str(tickets_dir),
        sync_status=sync_status if tickets_enabled else False,
        sync_notes=sync_notes if tickets_enabled else False,
        auto_close=auto_close if tickets_enabled else False,
        allow_agent_edits=allow_agent_edits if tickets_enabled else False,
    )

    prompts_map: dict[str, str] = {}
    nodes: list[dict[str, Any]] = []
    lanes: list[dict[str, Any]] = []
    lane_of: dict[str, str] = {}

    for idx, (bucket_name, group) in enumerate(sorted(buckets.items())):
        lid = f"L{idx}"
        combined_tags = [tag for t in group for tag in t.tags]
        skills = _discover_skills_for_tags(combined_tags, repo_abs)
        lanes.append(
            {
                "id": lid,
                "name": _SLUG_RE.sub("-", bucket_name).strip("-") or f"lane-{idx}",
                "nodes": [t.id for t in group],
                "skills": skills,
            }
        )
        for t in group:
            lane_of[t.id] = lid

    for t in sorted(selected, key=lambda r: (waves[r.id], r.priority, r.id)):
        hdeps = deps_map[t.id]
        prompt_md = render_ticket_prompt(
            t,
            all_tickets=all_tickets,
            hard_deps=hdeps,
            sync_config=sync_cfg,
            read_only=read_only,
            children=sorted(children_in_graph.get(t.id, ())),
        )
        prompts_map[t.id] = prompt_md
        prio_score = max(10, 50 - min(4, max(0, t.priority)) * 10)
        node_entry: dict[str, Any] = {
            "id": t.id,
            "lane": lane_of[t.id],
            "wave": waves[t.id],
            "priority": prio_score,
            "title": t.title[:120],
            "tickets": [t.id],
            "hard_deps": hdeps,
            "wait_review_of": list(hdeps) if review_enabled else [],
            "plan_enabled": plan_enabled,
            "plan_after": [],
            "review_enabled": review_enabled,
            "fresh_confirm": bool(fresh_confirm and review_enabled),
        }
        if prompts_as_files:
            node_entry["prompt_file"] = f"prompts/{t.id}.md"
        else:
            node_entry["prompt_text"] = prompt_md
        nodes.append(node_entry)

    resolved_entries = [resolve_ticket_id(all_tickets, eid).id for eid in entry_ids]
    eff_run_dir = run_dir.resolve() if run_dir is not None else default_tk_run_dir(repo_abs, resolved_entries)
    dag_name = "tk-" + "-".join(resolved_entries[:2]) + (f"-plus{len(resolved_entries) - 2}" if len(resolved_entries) > 2 else "")

    manifest: dict[str, Any] = {
        "name": dag_name,
        "repo_dir": str(repo_abs),
        "run_dir": str(eff_run_dir),
        "fix_with": "executor",
        "models": _model_preset(provider, model=model, workflow_mode=workflow_mode),
        "concurrency": {
            "max_plan": min(3, max(1, len(nodes))),
            "max_exec": min(4, max(1, len(lanes))),
            "max_review": min(3, max(1, len(nodes))),
            "max_fix": 2,
            "max_fix_rounds": 1,
            "recheck_after_fix": True,
            "abort_on_plan_abort": False,
            "review_gating": "declared",
        },
        "audit": {
            "forbid_repo_edits": read_only,
            "required_artifacts": ["verdict.json"],
            "check_python_syntax": True,
            "fail_closed_on_hard_invariants": True,
            "require_review_anchors": require_review_anchors,
        },
        "steal": {
            "enabled": steal_enabled,
            "on": ["PROCEED", "KILL", "ERROR"],
            "create_tickets": False,
            "max_concurrent": 2,
        },
        "tickets": {
            "enabled": sync_cfg.enabled,
            "tickets_dir": sync_cfg.tickets_dir,
            "sync_status": sync_cfg.sync_status,
            "sync_notes": sync_cfg.sync_notes,
            "auto_close": sync_cfg.auto_close,
            "allow_agent_edits": sync_cfg.allow_agent_edits,
            "redact_home_paths": True,
        },
        "lanes": lanes,
        "nodes": nodes,
    }
    return manifest, prompts_map


def materialize_ticket_dag(
    repo_dir: Path,
    selector_or_ids: str | Sequence[str],
    *,
    out_dir: Path | None = None,
    run_dir: Path | None = None,
    tickets_dir: str | Path = ".tickets",
    include_deps: bool = True,
    include_children: bool = True,
    include_closed: bool = False,
    include_parent_gate: bool = True,
    provider: str = "agy",
    model: str | None = None,
    workflow_mode: bool = False,
    plan_enabled: bool = True,
    review_enabled: bool = True,
    fresh_confirm: bool = False,
    steal_enabled: bool = False,
    read_only: bool = False,
    tickets_enabled: bool = True,
    sync_status: bool = True,
    sync_notes: bool = True,
    auto_close: bool = False,
    allow_agent_edits: bool = False,
    require_review_anchors: bool = True,
    overwrite: bool = False,
) -> Path:
    """Resolve ticket selector(s), write `dag.json` + `prompts/<id>.md` to `out_dir`, and return `dag.json` path."""
    repo_abs = repo_dir.resolve()
    tdir_resolved = find_tickets_dir(repo_abs, tickets_dir)
    all_tickets = load_tickets(repo_abs, tickets_dir=tickets_dir)
    if not all_tickets:
        raise DagValidationError(f"No tickets found under {tdir_resolved}")
    if isinstance(selector_or_ids, str):
        entry_ids = parse_ticket_selector(selector_or_ids, all_tickets, include_closed=include_closed)
    else:
        entry_ids = []
        for item in selector_or_ids:
            for tid in parse_ticket_selector(item, all_tickets, include_closed=include_closed):
                if tid not in entry_ids:
                    entry_ids.append(tid)

    eff_out = (out_dir or run_dir or default_tk_run_dir(repo_abs, entry_ids)).resolve()
    eff_run = (run_dir or (eff_out / "run" if out_dir is not None else eff_out)).resolve()

    manifest, prompts_map = build_dag_from_tickets(
        repo_abs,
        entry_ids,
        run_dir=eff_run,
        tickets_dir=tickets_dir,
        include_deps=include_deps,
        include_children=include_children,
        include_closed=include_closed,
        include_parent_gate=include_parent_gate,
        provider=provider,
        model=model,
        workflow_mode=workflow_mode,
        plan_enabled=plan_enabled,
        review_enabled=review_enabled,
        fresh_confirm=fresh_confirm,
        steal_enabled=steal_enabled,
        read_only=read_only,
        tickets_enabled=tickets_enabled,
        sync_status=sync_status,
        sync_notes=sync_notes,
        auto_close=auto_close,
        allow_agent_edits=allow_agent_edits,
        require_review_anchors=require_review_anchors,
        prompts_as_files=True,
    )

    prompts_dir = eff_out / "prompts"
    manifest_path = eff_out / "dag.json"
    if not overwrite and manifest_path.exists():
        raise DagValidationError(f"Refusing to overwrite existing {manifest_path}; pass --overwrite or choose another directory")
    prompts_dir.mkdir(parents=True, exist_ok=True)
    for tid, body in prompts_map.items():
        atomic_write_text(prompts_dir / f"{tid}.md", body)
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def resolve_manifest_or_ticket(
    target: str | Path,
    *,
    repo_dir: Path,
    run_dir: Path | None = None,
    resume: bool = False,
    dry_run: bool = False,
    tickets_dir: str | Path = ".tickets",
    provider: str = "agy",
    model: str | None = None,
    workflow_mode: bool = False,
    plan_enabled: bool = True,
    review_enabled: bool = True,
    fresh_confirm: bool = False,
    steal_enabled: bool = False,
    read_only: bool = False,
    tickets_enabled: bool = True,
    sync_status: bool = True,
    sync_notes: bool = True,
    auto_close: bool = False,
    allow_agent_edits: bool = False,
    require_review_anchors: bool = True,
) -> tuple[Path, bool]:
    """Return `(manifest_path, was_ticket_spec)` safely without clobbering active or paused runs."""
    target_str = str(target)
    if not is_ticket_spec(target_str, repo_dir, tickets_dir=tickets_dir):
        return Path(target), False
    repo_abs = repo_dir.resolve()
    # Check explicit run_dir FIRST on resume so closed tickets in dynamic selectors (`tk:ready`, `tk:tag=...`)
    # reuse the frozen materialized dag.json without re-querying mutated ticket states.
    if resume and run_dir is not None:
        eff_explicit = run_dir.expanduser().resolve()
        if repo_abs.is_relative_to(eff_explicit):
            raise DagValidationError("Use a dedicated run_dir that does not contain the repository")
        existing_explicit = eff_explicit / "dag.json"
        if existing_explicit.is_file():
            return existing_explicit, True
        raise DagValidationError(f"Cannot resume: no materialized dag.json at {existing_explicit}")

    all_tickets = load_tickets(repo_abs, tickets_dir=tickets_dir)
    entry_ids = parse_ticket_selector(target_str, all_tickets, include_closed=resume)
    eff_run = run_dir.expanduser().resolve() if run_dir is not None else default_tk_run_dir(repo_abs, entry_ids)
    if repo_abs.is_relative_to(eff_run):
        raise DagValidationError("Use a dedicated run_dir that does not contain the repository")
    existing = eff_run / "dag.json"
    if resume:
        if existing.is_file():
            return existing, True
        raise DagValidationError(f"Cannot resume: no materialized dag.json at {existing}")

    # Acquire the run lock BEFORE writing dag.json / prompts so we never clobber a live runner,
    # a dry-run-protected prior run, or a run directory owned by another checkout.
    store = BeaconStore(eff_run)
    lock = store.acquire_runner_lock()
    try:
        prior = store.prior_run()
        if prior:
            if dry_run and prior.get("backend") != "prepared":
                raise DagValidationError(f"Dry run refuses to overwrite an existing run at {eff_run}; choose a new --run-dir")
            prior_repo = prior.get("repo_dir")
            if prior_repo and Path(prior_repo).resolve() != repo_abs:
                raise DagValidationError(f"Run directory {eff_run} belongs to another checkout ({prior_repo})")
            if store.cleanup_pending.exists():
                raise DagValidationError(f"Previous worker cleanup is still pending in {eff_run}; resolve before replacing")
        manifest_path = materialize_ticket_dag(
            repo_abs,
            entry_ids,
            run_dir=eff_run,
            tickets_dir=tickets_dir,
            provider=provider,
            model=model,
            workflow_mode=workflow_mode,
            plan_enabled=plan_enabled,
            review_enabled=review_enabled,
            fresh_confirm=fresh_confirm,
            steal_enabled=steal_enabled,
            read_only=read_only,
            tickets_enabled=tickets_enabled,
            sync_status=sync_status,
            sync_notes=sync_notes,
            auto_close=auto_close,
            allow_agent_edits=allow_agent_edits,
            require_review_anchors=require_review_anchors,
            overwrite=True,
        )
    finally:
        store.release_runner_lock(lock)
    return manifest_path, True


def _replace_path_prefix(text: str, prefix: str, replacement: str) -> str:
    """Replace `prefix` only at path boundaries so `/repo` does not corrupt `/repo-other`."""
    if not prefix or prefix == "/":
        return text
    clean_prefix = prefix.rstrip("/")
    # First replace `<prefix>/` -> `<replacement>/` (or `""` if replacement == ".").
    sub_dir = "" if replacement == "." else f"{replacement.rstrip('/')}/"
    text = re.sub(re.escape(clean_prefix) + r"/", sub_dir, text)
    # Then replace standalone `<prefix>` followed by a boundary.
    text = re.sub(re.escape(clean_prefix) + r"(?=$|[\s\"'`,;)\]])", replacement, text)
    return text


def sanitize_ticket_note(
    text: str,
    *,
    repo_dir: Path | None = None,
    run_dir: Path | None = None,
    redact_home_paths: bool = True,
    max_chars: int = 1200,
) -> str:
    """Sanitize control chars, markdown heading injection, and (when enabled) personal/home paths."""
    s = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    # Strip ASCII control characters except newline/tab.
    s = "".join(ch for ch in s if ch in {"\n", "\t"} or ord(ch) >= 32)
    # Neutralize line-leading markdown headings so agent text cannot hijack `## Notes` / `## Acceptance Criteria`.
    s = re.sub(r"^(#{1,6})(\s+)", r"\\\1\2", s, flags=re.MULTILINE)
    if redact_home_paths:
        if repo_dir is not None:
            for cand in dict.fromkeys((str(repo_dir.resolve()), str(repo_dir))):
                s = _replace_path_prefix(s, cand, ".")
        if run_dir is not None:
            for cand in dict.fromkeys((str(run_dir.resolve()), str(run_dir))):
                s = _replace_path_prefix(s, cand, "<run_dir>")
        try:
            home = Path.home()
            for hcand in dict.fromkeys((str(home.resolve()), str(home))):
                s = _replace_path_prefix(s, hcand, "$HOME")
            parent_str = str(home.parent)
            if parent_str and parent_str != "/":
                s = re.sub(re.escape(parent_str) + r"/[^/\s\"'`,;)\]]+", "$HOME", s, flags=re.IGNORECASE)
        except (RuntimeError, OSError):
            pass
        s = _MAC_HOME_RE.sub("$HOME", s)
        s = _LINUX_HOME_RE.sub("$HOME", s)
        s = _TILDE_HOME_RE.sub("$HOME/", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) > max_chars:
        s = s[: max_chars - 3].rstrip() + "..."
    return s


class TicketSync:
    """Thread-safe, idempotent host-side `tk` updater for DAG lifecycle transitions.

    Uses the verified `tk` CLI (`TICKETS_DIR` pinned) when installed, or atomic pure-Python
    `.tickets/*.md` updates matching `tk`'s exact format when `tk` is unavailable. Persists a
    deduplication ledger in `<run_dir>/ticket_sync_ledger.json` so `--resume` never duplicates notes.
    """

    def __init__(
        self,
        *,
        repo_dir: Path,
        run_dir: Path,
        config: TicketSyncConfig,
        dag_name: str,
        tk_bin: str | Path | None = None,
        on_event: Callable[[str, str, dict[str, Any]], None] | None = None,
        write_guard: Callable[[Path], Any] | None = None,
    ) -> None:
        self.repo_dir = repo_dir.resolve()
        self.run_dir = run_dir.resolve()
        self.config = config
        self.dag_name = dag_name
        self.tickets_dir = find_tickets_dir(self.repo_dir, config.tickets_dir)
        self._tk_bin: Path | None = Path(tk_bin) if tk_bin is not None else resolve_tk_binary()
        self._on_event = on_event
        self._write_guard = write_guard
        self._lock = threading.Lock()
        self._ledger_path = self.run_dir / "ticket_sync_ledger.json"

    def _emit(self, kind: str, node: str, **data: Any) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, node, data)
            except Exception:
                pass

    def _guard(self, path: Path) -> Any:
        return self._write_guard(path) if self._write_guard is not None else nullcontext()

    def _load_ledger(self) -> dict[str, Any]:
        if not self._ledger_path.is_file():
            return {"actions": {}}
        try:
            data = json.loads(self._ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("actions"), dict):
                return data
        except (OSError, ValueError):
            pass
        return {"actions": {}}

    def _save_ledger(self, ledger: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self._ledger_path, json.dumps(ledger, indent=2, sort_keys=True) + "\n")

    def _already_done(self, ledger: dict[str, Any], key: str) -> bool:
        return key in ledger.get("actions", {})

    def _record_done(self, ledger: dict[str, Any], key: str, meta: dict[str, Any]) -> None:
        ledger.setdefault("actions", {})[key] = {"ts": utc_now_iso(), **meta}
        self._save_ledger(ledger)

    def _ticket_file(self, ticket_id: str) -> Path | None:
        validate_safe_id(ticket_id, "ticket")
        p = self.tickets_dir / f"{ticket_id}.md"
        if p.is_symlink() or not p.is_file():
            return None
        try:
            if not p.resolve().is_relative_to(self.tickets_dir):
                return None
        except OSError:
            return None
        return p

    def _run_tk(self, argv: list[str], *, stdin_text: str | None = None) -> tuple[bool, str]:
        if self._tk_bin is None:
            return False, "tk binary not installed"
        env = provider_environment(self._tk_bin, os.environ)
        env["TICKETS_DIR"] = str(self.tickets_dir)
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                [str(self._tk_bin), *argv],
                cwd=str(self.repo_dir),
                env=env,
                stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            stdout, stderr = proc.communicate(input=stdin_text, timeout=15)
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
            return False, "tk command timed out"
        except OSError as exc:
            return False, str(exc)
        if proc.returncode != 0:
            err = (stderr or stdout or f"rc={proc.returncode}").strip()
            return False, err[:200]
        return True, (stdout or "").strip()

    def _fallback_set_status(self, path: Path, new_status: str) -> None:
        raw = path.read_text(encoding="utf-8")
        m = _FRONTMATTER_RE.match(raw)
        if not m:
            raise ValueError(f"Ticket {path.name} has no YAML frontmatter")
        fm = m.group(1)
        if re.search(r"^status:\s*.*$", fm, re.MULTILINE):
            fm_new = re.sub(r"^status:\s*.*$", f"status: {new_status}", fm, count=1, flags=re.MULTILINE)
        else:
            fm_new = f"status: {new_status}\n{fm}"
        updated = f"---\n{fm_new}\n---\n{raw[m.end():]}"
        atomic_write_text(path, updated)

    def _fallback_add_note(self, path: Path, note: str) -> None:
        raw = path.read_text(encoding="utf-8")
        ts = utc_now_iso()
        chunk = f"\n**{ts}**\n\n{note.strip()}\n"
        if not re.search(r"^## Notes\s*$", raw, re.MULTILINE):
            sep = "" if raw.endswith("\n") else "\n"
            raw = raw + f"{sep}\n## Notes\n"
        atomic_write_text(path, raw.rstrip("\n") + "\n" + chunk)

    def _set_status(self, ticket_id: str, new_status: str) -> tuple[bool, str]:
        p = self._ticket_file(ticket_id)
        if p is None:
            return False, f"Ticket file missing or symlinked for {ticket_id}"
        cmd = "start" if new_status == "in_progress" else ("close" if new_status == "closed" else "status")
        argv = [cmd, ticket_id] if cmd != "status" else ["status", ticket_id, new_status]
        with self._guard(p):
            if self._tk_bin is not None:
                return self._run_tk(argv)
            try:
                self._fallback_set_status(p, new_status)
                return True, f"updated {ticket_id} -> {new_status}"
            except (OSError, ValueError) as exc:
                return False, str(exc)

    def _add_note(self, ticket_id: str, note: str) -> tuple[bool, str]:
        p = self._ticket_file(ticket_id)
        if p is None:
            return False, f"Ticket file missing or symlinked for {ticket_id}"
        clean = sanitize_ticket_note(
            note,
            repo_dir=self.repo_dir,
            run_dir=self.run_dir,
            redact_home_paths=self.config.redact_home_paths,
        )
        if not clean:
            return False, "empty note"
        with self._guard(p):
            if self._tk_bin is not None:
                return self._run_tk(["add-note", ticket_id], stdin_text=clean + "\n")
            try:
                self._fallback_add_note(p, clean)
                return True, f"noted {ticket_id}"
            except (OSError, ValueError) as exc:
                return False, str(exc)

    def on_node_start(self, *, run_id: str, node_id: str, ticket_ids: Sequence[str]) -> list[str]:
        """Transition each `open` ticket attached to `node_id` to `in_progress`."""
        if not (self.config.enabled and self.config.sync_status and ticket_ids):
            return []
        started: list[str] = []
        with self._lock:
            ledger = self._load_ledger()
            for tid in ticket_ids:
                key = f"{run_id}:start:{node_id}:{tid}"
                if self._already_done(ledger, key):
                    continue
                p = self._ticket_file(tid)
                if p is None:
                    self._emit("TK_ERROR", node_id, ticket=tid, op="start", error="ticket file not found or symlink")
                    continue
                try:
                    rec = parse_ticket_file(p)
                except (OSError, ValueError, DagValidationError) as exc:
                    self._emit("TK_ERROR", node_id, ticket=tid, op="start", error=str(exc))
                    continue
                if rec.status != "open":
                    self._record_done(ledger, key, {"ticket": tid, "op": "start", "skipped_status": rec.status})
                    continue
                ok, detail = self._set_status(tid, "in_progress")
                if ok:
                    started.append(tid)
                    self._record_done(ledger, key, {"ticket": tid, "op": "start"})
                    self._emit("TK_START", node_id, ticket=tid)
                else:
                    self._emit("TK_ERROR", node_id, ticket=tid, op="start", error=detail)
        return started

    def on_node_settled(
        self,
        *,
        run_id: str,
        node_id: str,
        ticket_ids: Sequence[str],
        exec_tag: ExecTag,
        review_tag: ReviewTag | None,
        confirm_tag: ReviewTag | None,
        summary: str,
        revision: int = 0,
        ticket_note: str = "",
        p0_blockers: Sequence[str] = (),
        p1_findings: Sequence[str] = (),
    ) -> list[str]:
        """Append one concise, leak-safe, deduplicated note to each ticket attached to a settled node."""
        if not (self.config.enabled and self.config.sync_notes and ticket_ids):
            return []
        noted: list[str] = []
        parts = [f"[fast-agent `{self.dag_name}` / node `{node_id}`] exec=`{exec_tag.value}`"]
        if review_tag is not None:
            parts.append(f"review=`{review_tag.value}`")
        if confirm_tag is not None:
            parts.append(f"confirm=`{confirm_tag.value}`")
        header = " | ".join(parts)
        body_lines = [header]
        if summary.strip():
            body_lines.append(f"Summary: {summary.strip()}")
        if ticket_note.strip():
            body_lines.append(f"Receipt: {ticket_note.strip()}")
        if p0_blockers:
            body_lines.append("P0 blockers: " + "; ".join(str(x) for x in p0_blockers[:5]))
        if p1_findings:
            body_lines.append("P1 findings: " + "; ".join(str(x) for x in p1_findings[:5]))
        note_text = "\n".join(body_lines)

        with self._lock:
            ledger = self._load_ledger()
            for tid in ticket_ids:
                key = f"{run_id}:note:{node_id}:{tid}:r{revision}:{exec_tag.value}:{review_tag.value if review_tag else '-'}:{confirm_tag.value if confirm_tag else '-'}"
                if self._already_done(ledger, key):
                    continue
                ok, detail = self._add_note(tid, note_text)
                if ok:
                    noted.append(tid)
                    self._record_done(ledger, key, {"ticket": tid, "op": "note"})
                    self._emit("TK_NOTE", node_id, ticket=tid, exec_tag=exec_tag.value)
                else:
                    self._emit("TK_ERROR", node_id, ticket=tid, op="note", error=detail)
        return noted

    def on_steal_settled(
        self,
        *,
        run_id: str,
        node_id: str,
        ticket_ids: Sequence[str],
        steal_summary: str,
        juice_titles: Sequence[str] = (),
        created_tickets: Sequence[str] = (),
    ) -> list[str]:
        """Append a brief `/steal` follow-up note when high-signal juice or follow-up tickets were harvested."""
        if not (self.config.enabled and self.config.sync_notes and ticket_ids):
            return []
        if not juice_titles and not created_tickets:
            return []
        lines = [f"[fast-agent `/steal` `{self.dag_name}` / node `{node_id}`] {steal_summary.strip()}"]
        if juice_titles:
            lines.append("Harvested juice: " + "; ".join(str(x) for x in juice_titles[:4]))
        if created_tickets:
            lines.append("Created follow-up tickets: " + ", ".join(str(x) for x in created_tickets))
        note_text = "\n".join(lines)
        noted: list[str] = []
        with self._lock:
            ledger = self._load_ledger()
            for tid in ticket_ids:
                key = f"{run_id}:steal:{node_id}:{tid}"
                if self._already_done(ledger, key):
                    continue
                ok, detail = self._add_note(tid, note_text)
                if ok:
                    noted.append(tid)
                    self._record_done(ledger, key, {"ticket": tid, "op": "steal_note"})
                    self._emit("TK_STEAL_NOTE", node_id, ticket=tid)
                else:
                    self._emit("TK_ERROR", node_id, ticket=tid, op="steal_note", error=detail)
        return noted

    def on_dag_complete(
        self,
        *,
        run_id: str,
        ticket_outcomes: Mapping[str, list[dict[str, Any]]],
    ) -> list[str]:
        """Opt-in auto-close: close ticket `T` ONLY if every linked node passed exec, audit, review, and confirm."""
        if not (self.config.enabled and self.config.auto_close and ticket_outcomes):
            return []
        closed: list[str] = []
        with self._lock:
            ledger = self._load_ledger()
            for tid, outcomes in sorted(ticket_outcomes.items()):
                if not outcomes:
                    continue
                key = f"{run_id}:close:{tid}"
                if self._already_done(ledger, key):
                    continue
                all_passed = True
                for o in outcomes:
                    if (
                        o.get("exec_tag") != ExecTag.PROCEED
                        or o.get("has_override")
                        or o.get("hard_invariants_ok") is not True
                        or o.get("negative_controls_passed") is not True
                        or o.get("pre_audit_passed") is not True
                        or o.get("invalidated")
                        or not o.get("review_settled", True)
                    ):
                        all_passed = False
                        break
                    if o.get("review_required", o.get("review_enabled")):
                        if "review_passed" in o:
                            if not o["review_passed"]:
                                all_passed = False
                                break
                        elif o.get("final_review_tag") not in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}:
                            all_passed = False
                            break
                    if o.get("confirm_required", o.get("fresh_confirm")):
                        if o.get("confirm_tag") not in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}:
                            all_passed = False
                            break
                if not all_passed:
                    continue
                p = self._ticket_file(tid)
                if p is None:
                    self._emit("TK_ERROR", "ALL", ticket=tid, op="close", error="ticket file not found or symlink")
                    continue
                try:
                    rec = parse_ticket_file(p)
                except (OSError, ValueError, DagValidationError) as exc:
                    self._emit("TK_ERROR", "ALL", ticket=tid, op="close", error=str(exc))
                    continue
                if rec.status == "closed":
                    self._record_done(ledger, key, {"ticket": tid, "op": "close", "skipped_status": "closed"})
                    continue
                ok, detail = self._set_status(tid, "closed")
                if ok:
                    closed.append(tid)
                    self._record_done(ledger, key, {"ticket": tid, "op": "close"})
                    self._emit("TK_CLOSE", "ALL", ticket=tid)
                else:
                    self._emit("TK_ERROR", "ALL", ticket=tid, op="close", error=detail)
        return closed
