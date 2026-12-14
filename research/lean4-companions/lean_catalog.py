#!/usr/bin/env python3
"""Lean 4 catalog generator and repo-wide inventory auditor (fs-277l).

Modes (pure Python stdlib, Python >= 3.11):

``--catalog``      Count frozen spec theorems, exported proof theorems, files, LOC, and
                   backend (pure Init vs cached Mathlib) for every suite in ``suites.toml``;
                   write ``catalog.json`` and, with ``--write-readme``, regenerate the table
                   between ``<!-- BEGIN:CATALOG -->`` / ``<!-- END:CATALOG -->`` in README.md.
``--inventory``    Walk every ``.lean`` file in the repo (excluding ``.lake/``, ``.venv/``,
                   ``.git/``) and classify it.  ``research/`` files must belong to a registered
                   suite.  ``scratch/`` files are classified against ``research/`` as
                   identical copy, comment-equivalent copy, superseded draft, audit/probe
                   artifact, protected source, dev/profiling, or UNPROMOTED.
                   ``--strict`` exits non-zero on unregistered research files or UNPROMOTED
                   scratch theorems.  ``--retire-plan`` lists scratch directories whose Lean
                   content is fully covered by ``research/`` (safe to archive).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_all_lean import REPO, HERE, THM, TMP_PROBE, Suite, is_spec, load_manifest, mask_lean, suite_lean_files  # noqa: E402

SKIP_DIRS = {".lake", ".venv", ".git", "node_modules", "__pycache__"}
PRIVATE = re.compile(r"[ \t]*(?:@\[[^\]]*\][ \t]*)?private\b")
AUDIT_ARTIFACT = re.compile(
    r"(stripped|_blind_audit|blind_review|blind_reverify|blind_referee|/verify/|/verification/|wrapper_probe|"
    r"(^|/)tmp[a-z0-9_]{6,}\.lean$|_AuditVac|[Vv]acuity|[Pp]robe|(^|/)check_|Check|Smoke|rehearsal)"
)


def norm(src: str) -> str:
    return "\n".join(l.rstrip() for l in mask_lean(src).splitlines() if l.strip())


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ catalog
def suite_stats(s: Suite) -> dict:
    files = suite_lean_files(s.path)
    spec_files = {(s.path / a["spec"]).resolve() for a in s.audits if a.get("spec")}
    spec_thms, proof_thms, loc = 0, 0, 0
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace")
        loc += txt.count("\n") + 1
        body = mask_lean(txt)
        names = [m for m in THM.finditer(body)]
        public = [m for m in names if not re.match(r"[ \t]*(?:@\[[^\]]*\][ \t]*)?private\b", m.group(0))]
        if f.resolve() in spec_files or is_spec(f):
            spec_thms += len(public)
        else:
            proof_thms += len(public)
    audited = sum(1 for a in s.audits if a.get("spec"))
    return {
        "id": s.id,
        "path": s.path.relative_to(REPO).as_posix(),
        "kind": s.kind,
        "group": s.group,
        "tier": s.tier,
        "backend": "Mathlib v4.36.0" if s.uses_mathlib() else "Pure Init",
        "lean_files": len(files),
        "loc": loc,
        "frozen_spec_theorems": spec_thms,
        "exported_proof_theorems": proof_thms,
        "spec_pairs": audited,
        "build_targets": s.build_targets(),
        "verifiers": [" ".join(v) for v in s.verifiers],
        "tickets": s.tickets,
        "summary": s.summary,
        "note": s.note,
    }


def render_table(rows: list[dict]) -> str:
    out = []
    for kind, title in (("companion", "Companion suites (`research/lean4-companions/`)"),
                        ("paper", "Paper artifacts (`research/0N-*/artifact/`, kept beside each manuscript)")):
        sel = [r for r in rows if r["kind"] == kind]
        tot_s = sum(r["frozen_spec_theorems"] for r in sel)
        tot_p = sum(r["exported_proof_theorems"] for r in sel)
        tot_f = sum(r["lean_files"] for r in sel)
        out.append(f"### {title}\n")
        out.append(f"{len(sel)} suites, {tot_f} Lean files, {tot_s} frozen spec theorems, "
                   f"{tot_p} exported proof theorems/lemmas.\n")
        out.append("| Group | Suite id | Directory | Backend | Tier | Spec thms | Proof thms | Files | Scope | Tickets |")
        out.append("| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | :--- | :--- |")
        for r in sel:
            rel = os.path.relpath(REPO / r["path"], HERE).replace(os.sep, "/") + "/"
            scope = r["summary"] + (f" *Note:* {r['note']}" if r["note"] else "")
            out.append(
                f"| {r['group']} | `{r['id']}` | [`{rel}`]({rel}) | {r['backend']} | {r['tier']} | "
                f"{r['frozen_spec_theorems']} | {r['exported_proof_theorems']} | {r['lean_files']} | "
                f"{scope} | {', '.join('`' + t + '`' for t in r['tickets'])} |"
            )
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def cmd_catalog(write_readme: bool) -> int:
    suites, _ = load_manifest()
    rows = [suite_stats(s) for s in suites]
    (HERE / "catalog.json").write_text(json.dumps({"suites": rows}, indent=1) + "\n", encoding="utf-8")
    table = render_table(rows)
    if write_readme:
        readme = HERE / "README.md"
        txt = readme.read_text(encoding="utf-8")
        a, b = "<!-- BEGIN:CATALOG -->", "<!-- END:CATALOG -->"
        if a not in txt or b not in txt:
            raise SystemExit("README.md lacks catalog markers")
        pre, rest = txt.split(a, 1)
        _, post = rest.split(b, 1)
        readme.write_text(pre + a + "\n" + table + b + post, encoding="utf-8")
    print(table)
    return 0


# ------------------------------------------------------------------ inventory
def walk_lean() -> list[Path]:
    out = []
    for dp, dns, fns in os.walk(REPO):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        out += [Path(dp) / f for f in fns if f.endswith(".lean") and not TMP_PROBE.match(f)]
    return sorted(out)


def cmd_inventory(strict: bool, retire_plan: bool, out_json: Path | None) -> int:
    suites, inv_cfg = load_manifest()
    protected = [p.rstrip("/") for p in inv_cfg.get("protected_scratch", [])]
    dev_globs = inv_cfg.get("dev_scratch", [])
    suite_roots = sorted(((s.path.relative_to(REPO).as_posix(), s.id) for s in suites), key=lambda x: -len(x[0]))

    recs = []
    for p in walk_lean():
        rel = p.relative_to(REPO).as_posix()
        b = p.read_bytes()
        txt = b.decode("utf-8", "replace")
        ms = list(THM.finditer(mask_lean(txt)))
        recs.append({"path": rel, "top": rel.split("/")[0], "sha": sha(b), "norm": sha(norm(txt).encode()),
                     "thms": sorted({m.group(1) for m in ms}),
                     "public": sorted({m.group(1) for m in ms if not PRIVATE.match(m.group(0))})})

    research = [r for r in recs if r["top"] == "research"]
    r_sha = {r["sha"] for r in research}
    r_norm = {r["norm"] for r in research}
    r_thm = set(t for r in research for t in r["thms"])

    for r in recs:
        rel = r["path"]
        if r["top"] == "research":
            sid = next((i for root, i in suite_roots if rel.startswith(root + "/")), None)
            r["class"] = f"suite:{sid}" if sid else "UNREGISTERED_RESEARCH"
            continue
        if r["top"] != "scratch":
            r["class"] = "outside_research_and_scratch"
            continue
        if any(rel == p or rel.startswith(p + "/") for p in protected):
            r["class"] = "protected_source"
        elif r["sha"] in r_sha:
            r["class"] = "identical_copy"
        elif r["norm"] in r_norm:
            r["class"] = "comment_equivalent_copy"
        elif any(Path(rel).match(g) for g in dev_globs):
            r["class"] = "dev_profiling"
        elif AUDIT_ARTIFACT.search(rel):
            r["class"] = "audit_or_probe_artifact"
        elif r["public"] and all(t in r_thm for t in r["public"]):
            # every exported theorem survives in research/ (private helpers may be refactored away)
            r["class"] = "superseded_draft"
        elif not r["public"]:
            r["class"] = "defs_or_driver_no_theorems"
        else:
            r["missing"] = [t for t in r["public"] if t not in r_thm]
            r["class"] = "UNPROMOTED"

    cls = Counter(r["class"].split(":")[0] if r["class"].startswith("suite:") else r["class"] for r in recs)
    per_suite = Counter(r["class"][6:] for r in recs if r["class"].startswith("suite:"))
    print(f"Total .lean files (excluding .lake/.venv/.git): {len(recs)}")
    for k, v in sorted(cls.items()):
        print(f"  {k:<32} {v:5d}")
    print(f"  registered suites covering research/: {len(per_suite)} / {len(suites)}")
    empty = [s.id for s in suites if s.id not in per_suite]
    if empty:
        print(f"  WARNING suites with no files: {empty}")

    bad = [r for r in recs if r["class"] in ("UNREGISTERED_RESEARCH", "UNPROMOTED")]
    for r in bad:
        print(f"  !! {r['class']}: {r['path']} {r.get('missing', [])[:5]}")

    # scratch directory rollup + retire plan
    roll: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        if r["top"] == "scratch":
            roll["/".join(r["path"].split("/")[:2])][r["class"]] += 1
    covered = {"identical_copy", "comment_equivalent_copy", "superseded_draft", "audit_or_probe_artifact",
               "defs_or_driver_no_theorems", "dev_profiling"}
    plan = []
    print("\nscratch/ Lean directories:")
    for d in sorted(roll):
        c = roll[d]
        retire = set(c) <= covered and c.get("identical_copy", 0) + c.get("comment_equivalent_copy", 0) > 0
        if retire:
            plan.append(d)
        print(f"  {'RETIRE' if retire else 'KEEP  '} {d:<48} " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    if retire_plan:
        print("\nretire-plan (archive, then delete):")
        for d in plan:
            print(f"  {d}")
    if out_json:
        out_json.write_text(json.dumps({"files": recs, "retire_plan": plan,
                                        "summary": dict(cls)}, indent=1) + "\n", encoding="utf-8")
        print(f"\ninventory JSON: {out_json}")
    return 1 if (strict and bad) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", action="store_true")
    ap.add_argument("--write-readme", action="store_true")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--retire-plan", action="store_true")
    ap.add_argument("--json", type=Path, help="write full inventory JSON (local use; may list scratch paths)")
    a = ap.parse_args()
    if not (a.catalog or a.inventory):
        ap.error("pass --catalog and/or --inventory")
    rc = 0
    if a.catalog:
        rc |= cmd_catalog(a.write_readme)
    if a.inventory:
        rc |= cmd_inventory(a.strict, a.retire_plan, a.json)
    return rc


if __name__ == "__main__":
    sys.exit(main())
