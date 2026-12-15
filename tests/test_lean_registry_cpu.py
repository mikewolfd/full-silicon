"""Pure-CPU invariants for the unified Lean 4 registry (fs-277l).

No Lean toolchain needed: checks that every `.lean` file under `research/` belongs to a
registered suite in `research/lean4-companions/suites.toml`, that each suite is a pinned
standalone Lake project, that proof modules carry no `sorry`/`admit`/`native_decide`/
`ofReduceBool`/custom `axiom`, and that `catalog.json` matches the registry.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COMP = REPO / "research" / "lean4-companions"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, COMP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


val = _load("verify_all_lean")
SUITES, INV = val.load_manifest()


def test_manifest_ids_paths_and_deps():
    ids = [s.id for s in SUITES]
    assert len(ids) == len(set(ids))
    for s in SUITES:
        assert s.path.is_dir(), s.id
        assert (s.path / "lakefile.toml").is_file(), s.id
        assert (s.path / "lean-toolchain").read_text().strip() == val.TOOLCHAIN, s.id
        assert s.kind in {"companion", "paper"} and s.tier in {"fast", "standard", "heavy"}, s.id
        assert set(s.after) <= set(ids), s.id
        assert s.build_targets(), f"{s.id}: no build targets"
        for a in s.audits:
            assert (s.path / a["proof"]).is_file(), (s.id, a)
            if a.get("spec"):
                assert (s.path / a["spec"]).is_file(), (s.id, a)
        for argv in s.verifiers:
            script = next(x for x in argv if x.endswith(".py"))
            assert (s.path / script).is_file(), (s.id, script)
        if s.kind == "companion":
            assert s.path.is_relative_to(COMP), s.id
            assert s.path.parent == COMP, f"{s.id}: companion suites must be flat under research/lean4-companions/"
            assert s.path.name == f"lean4_{s.id}", f"{s.id}: folder must be lean4_{s.id}"
            assert s.lakefile["name"] == s.id, f"{s.id}: lakefile package name must match suite id"
        if s.tier == "fast":
            assert not s.uses_mathlib(), f"{s.id}: fast tier must be pure Init"


def test_every_research_lean_file_is_registered():
    roots = [s.path for s in SUITES]
    orphans = []
    for dp, dns, fns in os.walk(REPO / "research"):
        dns[:] = [d for d in dns if d not in {".lake", "__pycache__"}]
        for f in fns:
            if f.endswith(".lean") and not val.TMP_PROBE.match(f):
                p = Path(dp) / f
                if not any(p.is_relative_to(r) for r in roots):
                    orphans.append(p.relative_to(REPO).as_posix())
    assert not orphans, f"unregistered research Lean files: {orphans}"


@pytest.mark.parametrize("suite", SUITES, ids=lambda s: s.id)
def test_static_soundness_scan(suite):
    r = val.stage_static(suite, expect_rev=None)
    assert r["ok"], r["errors"]


def test_mask_lean_ignores_comments_and_strings():
    src = 'theorem a : True := by\n  -- sorry here\n  /- outer /- nested sorry -/ still -/\n  exact (by simp : "sorry" = "sorry") ▸ trivial\n'
    masked = val.mask_lean(src)
    assert "sorry" not in masked
    assert len(masked) == len(src)
    assert val.SORRY.search(val.mask_lean("theorem b : False := by sorry"))


def test_catalog_json_matches_manifest():
    cat = json.loads((COMP / "catalog.json").read_text())
    assert [r["id"] for r in cat["suites"]] == [s.id for s in SUITES]
