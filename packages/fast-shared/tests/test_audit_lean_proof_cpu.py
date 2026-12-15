"""Pure-CPU unit tests for frontier-math-prover/scripts/audit_lean_proof.py (fs-2w9u)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_audit_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "skills"
        / "frontier-math-prover"
        / "scripts"
        / "audit_lean_proof.py"
    )
    spec = importlib.util.spec_from_file_location("audit_lean_proof", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["audit_lean_proof"] = mod
    spec.loader.exec_module(mod)
    return mod


audit = _load_audit_module()


def test_find_decl_spans_top_level_single_and_nested_namespaces() -> None:
    src = """
theorem top_thm : 1 + 1 = 2 := rfl

namespace Alpha
section HelperSec
private lemma helper_₀ : 2 + 2 = 4 := rfl
theorem in_alpha : 2 + 2 = 4 := helper_₀
end HelperSec

namespace Beta.Gamma
theorem deep_thm' : 3 + 3 = 6 := rfl
end Gamma

theorem in_beta : 4 + 4 = 8 := rfl
end Beta
end Alpha

theorem after_all : 5 + 5 = 10 := rfl
"""
    decls = audit.find_decl_spans(audit.strip_lean_comments(src))
    assert list(decls.keys()) == [
        "top_thm",
        "Alpha.helper_₀",
        "Alpha.in_alpha",
        "Alpha.Beta.Gamma.deep_thm'",
        "Alpha.Beta.in_beta",
        "after_all",
    ]
    assert decls["Alpha.helper_₀"]["short_name"] == "helper_₀"
    assert decls["Alpha.helper_₀"]["is_private"] is True
    assert decls["Alpha.in_alpha"]["namespace"] == "Alpha"
    assert decls["Alpha.Beta.Gamma.deep_thm'"]["namespace"] == "Alpha.Beta.Gamma"
    assert decls["after_all"]["namespace"] == ""


def test_resolve_decl_name_short_qualified_root_and_ambiguous() -> None:
    src = """
namespace One
theorem shared : True := trivial
theorem unique_a : True := trivial
end One

namespace Two
theorem shared : True := trivial
namespace Sub
theorem deep_b : True := trivial
end Sub
end Two
"""
    decls = audit.find_decl_spans(audit.strip_lean_comments(src))
    assert audit.resolve_decl_name(decls, "unique_a") == "One.unique_a"
    assert audit.resolve_decl_name(decls, "One.unique_a") == "One.unique_a"
    assert audit.resolve_decl_name(decls, "_root_.One.unique_a") == "One.unique_a"
    assert audit.resolve_decl_name(decls, "Sub.deep_b") == "Two.Sub.deep_b"
    assert audit.resolve_decl_name(decls, "One.shared") == "One.shared"
    assert audit.resolve_decl_name(decls, "Two.shared") == "Two.shared"

    with pytest.raises(ValueError, match="Ambiguous"):
        audit.resolve_decl_name(decls, "shared")

    with pytest.raises(KeyError):
        audit.resolve_decl_name(decls, "does_not_exist")


def test_unicode_identifiers_in_decls_and_vacuity_probe() -> None:
    src = """
namespace UnicodeNS
private lemma setIntegral_biUnion_finset_₀ (n : Nat) : n = n := rfl
@[simp]
theorem α_bound_₁ (x : Nat) (h : x = x) : x + 0 = x := by
  exact Nat.add_zero x
end UnicodeNS
"""
    decls = audit.find_decl_spans(audit.strip_lean_comments(src))
    assert "UnicodeNS.setIntegral_biUnion_finset_₀" in decls
    assert "UnicodeNS.α_bound_₁" in decls

    probe_short = audit.build_vacuity_probe(src, "α_bound_₁")
    probe_qual = audit.build_vacuity_probe(src, "UnicodeNS.α_bound_₁")
    assert probe_short == probe_qual
    assert "opaque _AuditVacQ : Prop\n@[simp]\ntheorem α_bound_₁" in probe_short
    assert "_AuditVacQ" in probe_short


def test_same_line_attribute_decls_are_found_and_probed() -> None:
    # e.g. research/lean4-companions/lean4_nested_lattice: `@[simp] theorem tuple4_0 ... := rfl`
    src = """
def tuple2 {α} (a0 a1 : α) : Fin 2 → α := fun i => if i = 0 then a0 else a1
@[simp] theorem tuple2_0 {α} (a0 a1 : α) : tuple2 a0 a1 0 = a0 := rfl
@[simp, grind =] private theorem tuple2_1 {α} (a0 a1 : α) : tuple2 a0 a1 1 = a1 := rfl
theorem plain (n : Nat) : n = n := rfl
"""
    decls = audit.find_decl_spans(audit.strip_lean_comments(src))
    assert list(decls) == ["tuple2", "tuple2_0", "tuple2_1", "plain"]
    # attributes are matched but excluded from the compared signature
    assert decls["tuple2_0"]["norm_sig"].startswith("theorem tuple2_0")
    assert decls["tuple2_1"]["is_private"] is True
    # spec without the attribute still matches a proof that carries it
    spec = "theorem tuple2_0 {α} (a0 a1 : α) : tuple2 a0 a1 0 = a0 := by sorry\n"
    assert audit.compare_signatures(spec, src, ["tuple2_0"]) == []

    probe = audit.build_vacuity_probe(src, "tuple2_0")
    # the opaque is inserted before the attribute, never between `@[simp]` and `theorem`
    assert "opaque _AuditVacQ : Prop\n@[simp] theorem tuple2_0 {α} (a0 a1 : α) : _AuditVacQ" in probe
    assert "@[simp] opaque" not in probe


def test_vacuity_probe_drops_later_dependents() -> None:
    # A later proof using the target must not make the probe fail for an unrelated reason.
    src = """
theorem helper (n : Nat) : n + 0 = n := Nat.add_zero n
theorem uses_helper (n : Nat) : n + 0 + 0 = n := by rw [helper, helper]
"""
    probe = audit.build_vacuity_probe(src, "helper")
    assert "helper (n : Nat) : _AuditVacQ" in probe
    assert "uses_helper" not in probe
    # probing the last declaration keeps everything before it
    probe_last = audit.build_vacuity_probe(src, "uses_helper")
    assert "theorem helper (n : Nat) : n + 0 = n" in probe_last


def test_compare_signatures_accepts_short_and_qualified_and_catches_namespace_drift() -> None:
    spec = """
namespace Foo
theorem target (n : Nat) : n + 0 = n := by sorry
end Foo
"""
    good_cand = """
namespace Foo
theorem target (n : Nat) : n + 0 = n := Nat.add_zero n
end Foo
"""
    drifted_ns_cand = """
namespace Bar
theorem target (n : Nat) : n + 0 = n := Nat.add_zero n
end Bar
"""
    assert audit.compare_signatures(spec, good_cand, None) == []
    assert audit.compare_signatures(spec, good_cand, ["target"]) == []
    assert audit.compare_signatures(spec, good_cand, ["Foo.target"]) == []

    errs_all = audit.compare_signatures(spec, drifted_ns_cand, None)
    assert any("missing_decl" in e or "namespace_drift" in e for e in errs_all)

    errs_short = audit.compare_signatures(spec, drifted_ns_cand, ["target"])
    assert any("namespace_drift" in e for e in errs_short)

    bare_spec = "theorem target (n : Nat) : n + 0 = n := by sorry\n"
    assert audit.compare_signatures(bare_spec, good_cand, None) == []
    assert audit.compare_signatures(bare_spec, good_cand, ["target"]) == []
    assert audit.compare_signatures(bare_spec, good_cand, ["Foo.target"]) == []


def test_unclosed_namespace_and_root_prefix_decl() -> None:
    src = """
namespace Outer
theorem _root_.global_thm : True := trivial
theorem inner_thm : True := trivial
"""
    decls = audit.find_decl_spans(audit.strip_lean_comments(src))
    assert list(decls.keys()) == ["global_thm", "Outer.inner_thm"]


def test_live_lean_namespaced_and_unicode_if_available(tmp_path: Path) -> None:
    if audit._find_lean_tool("lean") is None:
        pytest.skip("lean binary not installed in this environment")

    (tmp_path / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n", encoding="utf-8")
    spec = tmp_path / "Spec.lean"
    cand = tmp_path / "Cand.lean"
    spec.write_text(
        """
namespace NsTest.Inner
theorem main_₁ (n : Nat) : n + 0 = n := by sorry
end NsTest.Inner
""",
        encoding="utf-8",
    )
    cand.write_text(
        """
namespace NsTest.Inner
private theorem aux_₀ (n : Nat) : n + 0 = n := Nat.add_zero n
theorem main_₁ (n : Nat) : n + 0 = n := aux_₀ n
end NsTest.Inner
""",
        encoding="utf-8",
    )

    assert audit.compare_signatures(spec.read_text(), cand.read_text(), ["main_₁"]) == []
    assert audit.compare_signatures(spec.read_text(), cand.read_text(), ["NsTest.Inner.main_₁"]) == []
    assert audit.run_axiom_check(cand, [], None) == []
    assert audit.run_axiom_check(cand, ["main_₁"], None) == []
    assert audit.run_axiom_check(cand, ["NsTest.Inner.main_₁"], None) == []

    probe = tmp_path / "Probe.lean"
    probe.write_text(audit.build_vacuity_probe(cand.read_text(), "NsTest.Inner.main_₁"), encoding="utf-8")
    rc, _ = audit.run_lean_file(probe, None)
    assert rc != 0


def test_equation_compiler_bar_headers_and_abs_value_not_confused() -> None:
    src = """
namespace EqTest
theorem abs_bound (a b : Int) :
    |a - b| = |a - b| := rfl

theorem eq_rec (n : Nat) : ∀ m : Nat, m + 0 = m
  | 0 => rfl
  | m + 1 => by
      have ih := eq_rec n m
      simpa using ih
end EqTest
"""
    clean = audit.strip_lean_comments(src)
    decls = audit.find_decl_spans(clean)
    assert list(decls.keys()) == ["EqTest.abs_bound", "EqTest.eq_rec"]
    assert "|a - b| = |a - b|" in str(decls["EqTest.abs_bound"]["norm_sig"])
    assert "∀ m : Nat, m + 0 = m" in str(decls["EqTest.eq_rec"]["norm_sig"])
    assert "| 0 =>" not in str(decls["EqTest.eq_rec"]["norm_sig"])

    probe = audit.build_vacuity_probe(src, "EqTest.eq_rec")
    assert "∀ m : Nat, _AuditVacQ" in probe
    assert "| 0 => rfl" in probe


def test_vacuity_probe_preserves_nested_binders_existentials_and_conjunctions() -> None:
    src = """
theorem ex_witness :
    ∃ k u : Fin 16 → Nat, k 0 = u 0 := by
  exact ⟨fun _ => 0, fun _ => 0, rfl⟩

theorem conj_with_forall_arrow (n : Nat) :
    n = n ∧ ∀ s : Fin 4 → Bool, s 0 = s 0 := by
  exact ⟨rfl, fun _ => rfl⟩

theorem outer_forall_with_arrow_binder :
    ∀ f : Nat → Nat, f 0 = f 0 → f 0 = f 0 := by
  intro f h; exact h
"""
    p_ex = audit.build_vacuity_probe(src, "ex_witness")
    assert "theorem ex_witness : _AuditVacQ :=" in p_ex

    p_conj = audit.build_vacuity_probe(src, "conj_with_forall_arrow")
    assert "theorem conj_with_forall_arrow (n : Nat) : _AuditVacQ :=" in p_conj

    p_outer = audit.build_vacuity_probe(src, "outer_forall_with_arrow_binder")
    assert "∀ f : Nat → Nat, f 0 = f 0 → _AuditVacQ :=" in p_outer


def test_vacuity_theorem_flag_does_not_restrict_spec_coverage(tmp_path: Path) -> None:
    import subprocess
    import sys

    spec = tmp_path / "Spec.lean"
    cand = tmp_path / "Cand.lean"
    spec.write_text(
        "theorem t1 : True := by sorry\ntheorem t2 : True := by sorry\n",
        encoding="utf-8",
    )
    # t2 signature intentionally mutated; passing --vacuity-theorem t1 must STILL catch t2 drift!
    cand.write_text(
        "theorem t1 : True := trivial\ntheorem t2 : False := by exact (by trivial)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(Path(audit.__file__)), str(cand), "--spec", str(spec), "--vacuity-theorem", "t1"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "signature_drift" in proc.stdout and "`t2`" in proc.stdout
