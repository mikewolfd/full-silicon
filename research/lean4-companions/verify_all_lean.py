#!/usr/bin/env python3
"""Unified pure-CPU verifier for every Lean 4 suite registered in `suites.toml`.

Stages per suite (pure Python stdlib, Python >= 3.11):

1. ``static``     toolchain pin, Mathlib manifest revision, and a comment-masked scan
                  for ``sorry``/``admit`` (outside frozen ``*Spec`` files),
                  ``native_decide``, ``ofReduceBool``, ``axiom`` declarations, and
                  ``debug.skipKernelTC`` across every ``.lean`` file in the suite.
2. ``build``      ``lake build --no-cache <targets>`` (Mathlib suites reuse a prebuilt
                  ``.lake/packages`` store; nothing is downloaded or rebuilt).
3. ``leanchecker`` independent kernel replay ``lake env leanchecker <module>`` for every
                  target root module (``--paranoid`` adds ``leanchecker-paranoid``).
4. ``audit``      ``audit_lean_proof.py <proof> --spec <spec> --run-lean`` (frozen
                  signature match + ``#print axioms`` allowlist); ``--vacuity`` adds an
                  opaque-conclusion probe for every frozen spec theorem.
5. ``verifiers``  exact-Q / numeric replay scripts listed for the suite.

Examples::

    python3 research/lean4-companions/verify_all_lean.py --list
    python3 research/lean4-companions/verify_all_lean.py --tier fast          # pure-Init only
    python3 research/lean4-companions/verify_all_lean.py                      # fast + standard
    python3 research/lean4-companions/verify_all_lean.py --tier all --vacuity --paranoid
    python3 research/lean4-companions/verify_all_lean.py --suite xor_trellis --suite so3_3dgs

Run heavy tiers through the hardware-aware scheduler, e.g.::

    .venv/bin/fast-worker run --profile mem-heavy --est-sec 7200 -- \\
        python3 research/lean4-companions/verify_all_lean.py --tier all --vacuity

Environment:
    LEAN_TOOLCHAIN_BIN  directory with lake/lean/leanchecker for v4.36.0
                        (default: $HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin)
    FS_LEAN_PACKAGES    prebuilt Mathlib v4.36.0 ``.lake/packages`` directory
                        (default: $HOME/.cache/fast-silicon/lean4-v4.36.0-packages, then
                        any existing ``.lake/packages`` symlink inside the repo)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = HERE / "suites.toml"
AUDIT = REPO / "packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py"
TOOLCHAIN = "leanprover/lean4:v4.36.0"
DEFAULT_BIN = Path.home() / ".elan/toolchains/leanprover--lean4---v4.36.0/bin"
DEFAULT_STORE = Path.home() / ".cache/fast-silicon/lean4-v4.36.0-packages"
TIERS = {"fast": ["fast"], "standard": ["fast", "standard"], "all": ["fast", "standard", "heavy"]}
STAGES = ("static", "build", "leanchecker", "audit", "verifiers")

FORBIDDEN = [
    ("admit", re.compile(r"\badmit\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("ofReduceBool", re.compile(r"\bofReduceBool\b")),
    ("axiom_decl", re.compile(r"(?m)^[ \t]*(?:private[ \t]+|protected[ \t]+)?axiom[ \t]")),
    ("skipKernelTC", re.compile(r"debug\.skipKernelTC")),
]
SORRY = re.compile(r"\bsorry\b")
TMP_PROBE = re.compile(r"^tmp[A-Za-z0-9_]{6,}\.lean$")  # audit_lean_proof.py vacuity-probe temp files
THM = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\]]*\][ \t]*)?(?:(?:private|protected|noncomputable)[ \t]+)*(?:theorem|lemma)[ \t]+(\S+)"
)
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# ------------------------------------------------------------------ Lean source helpers
def mask_lean(src: str) -> str:
    """Blank out comments (nested ``/- -/`` and ``--``) and string literals."""
    out: list[str] = []
    i, n, depth = 0, len(src), 0
    while i < n:
        c = src[i]
        if depth:
            if src.startswith("/-", i):
                depth += 1
                out.append("  ")
                i += 2
            elif src.startswith("-/", i):
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif src.startswith("/-", i):
            depth = 1
            out.append("  ")
            i += 2
        elif src.startswith("--", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            out.append('"' + " " * max(0, min(j, n) - i - 1) + '"')
            i = j + 1
        elif c == "'" and i + 2 < n and src[i + 2] == "'":
            out.append("' '")
            i += 3
        else:
            out.append(c)
            i += 1
    return "".join(out)


def theorem_names(path: Path, public_only: bool = False) -> list[str]:
    body = mask_lean(path.read_text(encoding="utf-8", errors="replace"))
    names = []
    for m in THM.finditer(body):
        if public_only and re.match(r"[ \t]*(?:@\[[^\]]*\][ \t]*)?private\b", m.group(0)):
            continue
        names.append(m.group(1))
    return names


def is_spec(path: Path) -> bool:
    return path.stem.endswith("Spec") or path.stem.endswith("_Spec")


def suite_lean_files(sdir: Path) -> list[Path]:
    """All `.lean` sources in a suite (skips `.lake/` and transient audit probe temp files)."""
    files = []
    for dp, dns, fns in os.walk(sdir):
        dns[:] = [d for d in dns if d not in {".lake", "__pycache__"}]
        files += [Path(dp) / f for f in fns if f.endswith(".lean") and not TMP_PROBE.match(f)]
    return sorted(files)


# ------------------------------------------------------------------ manifest
@dataclass
class Suite:
    id: str
    path: Path
    kind: str
    group: str
    tier: str
    audits: list[dict] = field(default_factory=list)
    verifiers: list[list[str]] = field(default_factory=list)
    targets: list[str] | None = None
    after: list[str] = field(default_factory=list)
    tickets: list[str] = field(default_factory=list)
    summary: str = ""
    note: str = ""

    @property
    def lakefile(self) -> dict:
        return tomllib.loads((self.path / "lakefile.toml").read_text(encoding="utf-8"))

    def uses_mathlib(self) -> bool:
        return any(r.get("name") == "mathlib" for r in self.lakefile.get("require", []))

    def build_targets(self) -> list[str]:
        return list(self.targets or self.lakefile.get("defaultTargets", []))

    def check_modules(self) -> list[str]:
        libs = {lib["name"]: lib for lib in self.lakefile.get("lean_lib", [])}
        mods: list[str] = []
        for t in self.build_targets():
            lib = libs.get(t, {})
            mods += lib.get("roots", [t])
        return mods


def load_manifest() -> tuple[list[Suite], dict]:
    data = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))
    suites = []
    for s in data["suite"]:
        s = dict(s)
        s["path"] = REPO / s["path"]
        suites.append(Suite(**s))
    ids = [s.id for s in suites]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate suite ids in {MANIFEST.name}: {sorted(dup)}")
    return suites, data.get("inventory", {})


# ------------------------------------------------------------------ environment
def toolchain_bin() -> Path:
    b = Path(os.environ.get("LEAN_TOOLCHAIN_BIN", DEFAULT_BIN))
    for exe in ("lake", "lean", "leanchecker"):
        if not (b / exe).exists():
            raise SystemExit(f"missing {exe} in {b}; install with `elan toolchain install {TOOLCHAIN}`")
    return b


def find_store(explicit: str | None) -> Path | None:
    cands: list[Path] = []
    for v in (explicit, os.environ.get("FS_LEAN_PACKAGES")):
        if v:
            cands.append(Path(v).expanduser())
    cands.append(DEFAULT_STORE)
    for root in (REPO / "research", REPO / "scratch"):
        if root.is_dir():
            for p in root.glob("**/.lake/packages"):
                if p.is_symlink():
                    cands.append(p.resolve())
    for c in cands:
        if (c / "mathlib").is_dir() and (c / "batteries").is_dir():
            return c.resolve()
    return None


def store_mathlib_rev(store: Path) -> str | None:
    head = store / "mathlib/.git/HEAD"
    try:
        out = subprocess.run(["git", "-C", str(store / "mathlib"), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return head.read_text().strip() if head.exists() else None


def env_for(bin_dir: Path) -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["ELAN_TOOLCHAIN"] = TOOLCHAIN
    env.setdefault("TMPDIR", "/private/tmp" if sys.platform == "darwin" else "/tmp")
    return env


def run(cmd: list[str], cwd: Path, env: dict, timeout: int) -> dict:
    timed = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    full = (["/usr/bin/time", "-l"] if timed else []) + cmd
    t0 = time.time()
    try:
        p = subprocess.run(full, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "TIMEOUT"
    rss = None
    if timed:
        m = re.search(r"(\d+)\s+maximum resident set size", err)
        rss = round(int(m.group(1)) / 2**30, 3) if m else None
        err = re.sub(r"(?s)\n?\s+\d+\.\d+ real.*", "", err)
    tail = (out + "\n" + err).strip().splitlines()[-25:]
    return {"cmd": " ".join(cmd), "rc": rc, "sec": round(time.time() - t0, 1), "peak_rss_gib": rss, "tail": tail}


def swap_used_mib() -> float | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)M", out)
        return float(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------ stages
def stage_static(s: Suite, expect_rev: str | None) -> dict:
    errors, warnings = [], []
    tc = (s.path / "lean-toolchain")
    if not tc.exists() or tc.read_text().strip() != TOOLCHAIN:
        errors.append(f"lean-toolchain != {TOOLCHAIN}")
    if not (s.path / "lakefile.toml").exists():
        errors.append("missing lakefile.toml")
    man = s.path / "lake-manifest.json"
    if s.uses_mathlib():
        if not man.exists():
            warnings.append("Mathlib suite without lake-manifest.json")
        elif expect_rev:
            revs = [p.get("rev") for p in json.loads(man.read_text()).get("packages", []) if p.get("name") == "mathlib"]
            if revs and revs[0] != expect_rev:
                errors.append(f"lake-manifest mathlib rev {revs[0][:12]} != store {expect_rev[:12]}")
    spec_names = {Path(a["spec"]).name for a in s.audits if a.get("spec")}
    files = suite_lean_files(s.path)
    counts = {"files": len(files), "spec_files": 0, "loc": 0}
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace")
        counts["loc"] += txt.count("\n") + 1
        body = mask_lean(txt)
        spec = f.name in spec_names or is_spec(f)
        counts["spec_files"] += spec
        rel = f.relative_to(s.path).as_posix()
        if not spec and SORRY.search(body):
            errors.append(f"{rel}: sorry outside frozen spec")
        for tag, rx in FORBIDDEN:
            if rx.search(body):
                errors.append(f"{rel}: forbidden `{tag}`")
    for a in s.audits:
        for k in ("proof", "spec"):
            if a.get(k) and not (s.path / a[k]).exists():
                errors.append(f"audit {k} missing: {a[k]}")
    return {"ok": not errors, "errors": errors, "warnings": warnings, **counts}


def ensure_packages(s: Suite, store: Path | None) -> str | None:
    if not s.uses_mathlib():
        return None
    pk = s.path / ".lake/packages"
    if pk.is_symlink() and not pk.exists():
        pk.unlink()
    if pk.exists():
        if not (pk / "mathlib/.lake/build/lib/lean/Mathlib.olean").exists():
            return (f"{pk.relative_to(REPO)} lacks prebuilt Mathlib oleans (would rebuild Mathlib); "
                    "remove it so the runner can link the prebuilt store")
        return None
    if store is None:
        return "no prebuilt Mathlib v4.36.0 store found (set FS_LEAN_PACKAGES)"
    pk.parent.mkdir(parents=True, exist_ok=True)
    pk.symlink_to(store, target_is_directory=True)
    return None


def stage_build(s: Suite, env: dict, store: Path | None, timeout: int) -> dict:
    err = ensure_packages(s, store)
    if err:
        return {"ok": False, "errors": [err]}
    r = run(["lake", "build", "--no-cache", *s.build_targets()], s.path, env, timeout)
    return {"ok": r["rc"] == 0, **r}


def stage_leanchecker(s: Suite, env: dict, paranoid: bool, timeout: int) -> dict:
    runs, ok = [], True
    for mod in s.check_modules():
        for exe in (["leanchecker", "leanchecker-paranoid"] if paranoid else ["leanchecker"]):
            r = run(["lake", "env", exe, mod], s.path, env, timeout)
            r["module"], r["checker"] = mod, exe
            ok &= r["rc"] == 0
            runs.append(r)
    return {"ok": ok, "runs": runs}


def stage_audit(s: Suite, env: dict, vacuity: bool, timeout: int, sample: int = 0) -> dict:
    runs, ok, n_thm = [], True, 0
    for a in s.audits:
        cmd = [sys.executable, str(AUDIT), a["proof"], "--run-lean", "--lake-dir", "."]
        if a.get("spec"):
            cmd += ["--spec", a["spec"]]
        if vacuity:
            # explicit headline list (suites.toml `vacuity_theorems`) for proof files without a frozen spec,
            # otherwise every public theorem of the spec (or proof) file. Pass `--vacuity-theorem` (not
            # `--theorem`) so `--spec` signature parity and `#print axioms` still cover 100% of theorems.
            names = a.get("vacuity_theorems") or theorem_names(s.path / (a.get("spec") or a["proof"]), public_only=True)
            if sample:
                names = names[:sample]
            n_thm += len(names)
            cmd += ["--vacuity-check"] + [x for t in names for x in ("--vacuity-theorem", t)]
        r = run(cmd, s.path, env, timeout)
        passed = r["rc"] == 0 and any("AUDIT PASSED" in line for line in r["tail"])
        r["pair"] = f"{a['proof']} vs {a.get('spec', '-')}"
        r["ok"] = passed
        ok &= passed
        runs.append(r)
    return {"ok": ok, "runs": runs, "vacuity_theorems": n_thm if vacuity else None}


def stage_verifiers(s: Suite, env: dict, timeout: int) -> dict:
    runs, ok = [], True
    for argv in s.verifiers:
        argv = [sys.executable if a == "python3" else a for a in argv]
        r = run(argv, s.path, env, timeout)
        ok &= r["rc"] == 0
        runs.append(r)
    return {"ok": ok, "runs": runs}


def verify_suite(s: Suite, opts, env: dict, store: Path | None, rev: str | None) -> dict:
    res: dict = {"id": s.id, "path": s.path.relative_to(REPO).as_posix(), "tier": s.tier, "stages": {}}
    t0 = time.time()
    plan = [st for st in STAGES if st in opts.stages]
    for st in plan:
        if st == "static":
            r = stage_static(s, rev)
        elif st == "build":
            r = stage_build(s, env, store, opts.timeout)
        elif st == "leanchecker":
            r = stage_leanchecker(s, env, opts.paranoid, opts.timeout)
        elif st == "audit":
            r = stage_audit(s, env, opts.vacuity, opts.timeout, opts.vacuity_sample) if s.audits else {"ok": True, "runs": []}
        else:
            r = stage_verifiers(s, env, opts.timeout)
        res["stages"][st] = r
        log(f"  [{s.id}] {st:<11} {'PASS' if r['ok'] else 'FAIL'}"
            + (f"  ({r.get('sec')}s)" if r.get("sec") is not None else ""))
        if not r["ok"] and st in ("static", "build") and not opts.keep_going:
            break
    res["ok"] = all(v["ok"] for v in res["stages"].values()) and len(res["stages"]) == len(plan)
    res["sec"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS), default="standard")
    ap.add_argument("--suite", action="append", default=[], help="suite id (repeatable); overrides --tier")
    ap.add_argument("--kind", choices=["companion", "paper", "all"], default="all")
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list of {STAGES}")
    ap.add_argument("--vacuity", action="store_true", help="opaque-conclusion probe for every spec theorem")
    ap.add_argument("--vacuity-sample", type=int, default=0, metavar="N",
                    help="with --vacuity, probe only the first N theorems per audit pair (smoke test)")
    ap.add_argument("--paranoid", action="store_true", help="also run leanchecker-paranoid")
    ap.add_argument("--jobs", type=int, default=1, help="suites in parallel (each Lean process uses -j1)")
    ap.add_argument("--timeout", type=int, default=4 * 3600, help="per-command timeout seconds")
    ap.add_argument("--packages", help="prebuilt Mathlib v4.36.0 .lake/packages directory")
    ap.add_argument("--receipt", type=Path, help="write JSON receipt here")
    ap.add_argument("--keep-going", action="store_true", help="continue later stages after static/build failure")
    ap.add_argument("--list", action="store_true")
    opts = ap.parse_args()
    opts.stages = [x.strip() for x in opts.stages.split(",") if x.strip()]
    bad = set(opts.stages) - set(STAGES)
    if bad:
        ap.error(f"unknown stages {sorted(bad)}")

    suites, _ = load_manifest()
    if opts.list:
        for s in suites:
            print(f"{s.id:<28} {s.tier:<9} {s.kind:<10} {s.path.relative_to(REPO)}")
        return 0
    by_id = {s.id: s for s in suites}
    if opts.suite:
        missing = [i for i in opts.suite if i not in by_id]
        if missing:
            ap.error(f"unknown suite ids {missing}")
        chosen = [by_id[i] for i in opts.suite]
    else:
        chosen = [s for s in suites if s.tier in TIERS[opts.tier] and opts.kind in ("all", s.kind)]

    bin_dir = toolchain_bin()
    env = env_for(bin_dir)
    need_ml = any(s.uses_mathlib() for s in chosen)
    store = find_store(opts.packages) if need_ml else None
    rev = store_mathlib_rev(store) if store else None
    log(f"Lean toolchain: {bin_dir}  |  Mathlib store: {'found' if store else 'n/a'}"
        + (f" (rev {rev[:12]})" if rev else "") + f"  |  suites: {len(chosen)}  stages: {','.join(opts.stages)}"
        + ("  +vacuity" if opts.vacuity else "") + ("  +paranoid" if opts.paranoid else ""))
    swap0 = swap_used_mib()
    t0 = time.time()

    results: dict[str, dict] = {}
    done_ok: dict[str, bool] = {}
    pending = list(chosen)
    chosen_ids = {s.id for s in chosen}
    with cf.ThreadPoolExecutor(max_workers=max(1, opts.jobs)) as pool:
        futs: dict[cf.Future, Suite] = {}
        while pending or futs:
            ready = [s for s in pending if all(d in done_ok or d not in chosen_ids for d in s.after)]
            for s in ready[: max(0, opts.jobs - len(futs))]:
                pending.remove(s)
                log(f"> {s.id}")
                futs[pool.submit(verify_suite, s, opts, env, store, rev)] = s
            if not futs:
                if pending:
                    raise SystemExit(f"unsatisfiable `after` deps: {[s.id for s in pending]}")
                break
            fin, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                s = futs.pop(f)
                results[s.id] = f.result()
                done_ok[s.id] = results[s.id]["ok"]

    ordered = [results[s.id] for s in chosen]
    swap1 = swap_used_mib()
    n_ok = sum(r["ok"] for r in ordered)
    receipt = {
        "tool": "research/lean4-companions/verify_all_lean.py",
        "toolchain": TOOLCHAIN,
        "mathlib_rev": rev,
        "host": {"machine": platform.machine(), "system": platform.system(), "release": platform.release()},
        "options": {"tier": opts.tier, "suites": [s.id for s in chosen], "stages": opts.stages,
                    "vacuity": opts.vacuity, "vacuity_sample": opts.vacuity_sample, "paranoid": opts.paranoid, "jobs": opts.jobs},
        "started_unix": round(t0), "wall_sec": round(time.time() - t0, 1),
        "swap_used_mib_before": swap0, "swap_used_mib_after": swap1,
        "summary": {"suites": len(ordered), "passed": n_ok, "failed": len(ordered) - n_ok},
        "results": ordered,
    }
    print("\n" + "=" * 78)
    for r in ordered:
        st = " ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in r["stages"].items())
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['id']:<28} {r['sec']:>8}s  {st}")
    print(f"{n_ok}/{len(ordered)} suites passed in {receipt['wall_sec']}s"
          + (f"; swap used {swap0} -> {swap1} MiB" if swap0 is not None else ""))
    if opts.receipt:
        opts.receipt.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(receipt, indent=1)
        text = text.replace(str(REPO), "<repo>").replace(str(Path.home()), "$HOME")
        opts.receipt.write_text(text + "\n", encoding="utf-8")
        print(f"receipt: {opts.receipt}")
    return 0 if n_ok == len(ordered) else 1


if __name__ == "__main__":
    sys.exit(main())
