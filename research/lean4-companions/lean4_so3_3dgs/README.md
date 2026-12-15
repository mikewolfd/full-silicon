# SO(3)-Isotropic Spherical-$t$-Design Lattice Quantization for 3DGS Radiance Fields

Standalone pure-`Init` Lean 4.36 companion formalization validating Papers #1, #4, and #5 (`E_8`, `BW_16`, `D_4`, `Z^d`) on degree-$\ell \le 3$ 3D Gaussian Splatting (3DGS) spherical harmonics (`fs-alr2`).

## Contents

- [`SO3DesignQuantDefs.lean`](SO3DesignQuantDefs.lean) — Shared pure-`Init` definitions (lattice membership predicates `In2D4`, `In2E8`, `InSqrt2BW16`, integer/field automorphisms `H4`, `QE8`, `H16`, `RM(2,4)`, `GA(4,2)`, `USQ` polynomials, real spherical harmonics `shSq16`, `O(3)`/`YCoCg` operators, and the 240-root `E_8` shell) imported by both `SO3DesignQuantSpec.lean` and `SO3DesignQuantProofs.lean`.
- [`SO3DesignQuantSpec.lean`](SO3DesignQuantSpec.lean) — Compiling frozen specification locking the `SO3DesignQuant` namespace, shared kernel definitions, and all explicit `{K : Type} [Field K] [IsCharP K 0] [OrderedRing K]` signatures for all 53 headline theorems.
- [`SO3DesignQuantProofs.lean`](SO3DesignQuantProofs.lean) — Pure-`Init` Lean 4.36 (+ built-in `Lean.Grind`) proofs (**53 frozen headline theorems**, zero Mathlib dependencies, zero `sorry`, zero `native_decide`, zero custom axioms; all theorem axioms strictly within `[propext, Classical.choice, Quot.sound]`).
- [`verify_so3_exact_q.py`](verify_so3_exact_q.py) — AST-audited zero-float pure-stdlib exact-$\mathbb{Q}$ verifier re-deriving all five externally integrated Voronoi simplex moments (`929/12960`, `110567/8553600`, `15018865/4483454976`, `251/26880`, `173/20160`), lattice root shells, harmonic/orthonormal SH basis checks, and negative controls.
- [`lakefile.toml`](lakefile.toml) and [`lean-toolchain`](lean-toolchain) — Lake build config and pinned toolchain (`leanprover/lean4:v4.36.0`).

## One-Command Replay

Requires only Lean 4.36 (`$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin`) and Python 3 stdlib — zero Mathlib download required:

```bash
# Unified build + leanchecker + signature/axiom/vacuity audit across all 53 frozen theorems
python3 research/lean4-companions/verify_all_lean.py --suite so3_3dgs --vacuity

# Verify frozen specification module compiles independently against shared Defs
(cd research/lean4-companions/lean4_so3_3dgs && \
  PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH" \
  lake build --no-cache SO3DesignQuantSpec)

# Pure-stdlib zero-float exact-Q Voronoi & SH replay verifier
python3 -S -B research/lean4-companions/lean4_so3_3dgs/verify_so3_exact_q.py
```

Expected result: **0 errors, 0 warnings** on `SO3DesignQuantDefs`/`SO3DesignQuantProofs`, `leanchecker` PASS, `AUDIT PASSED (0 errors, 0 warning(s))` with all 53/53 vacuity probes passing, and `SO3_3DGS_EXACT_Q_VERIFIER_PASS`.

## Formalization Scope Summary

### 1. Machine-Checked in Lean 4.36 (53 Frozen Headline Theorems)
- **Symmetric Moment Reductions:** Exact degree-2, degree-4, and degree-6 normal forms (`moment{2,4,6}_of_even_trans`).
- **Concrete Integer Lattice Automorphisms & Isotropy Discharge (`D_4`, `E_8`, `BW_16`):**
  - `D_4` (`In2D4`): proves integer lattice preservation for all generators (`H4_orth`, `H4Int_preserves_D4`, `H4Int_involutive`, `signFlip_preserves_D4`, `swap_preserves_D4`), degree-4 isotropy from `(Sym4, EvenMult4, Trans2On4, H4)` (`d4_spherical_5_design_isotropy`), and an explicit `H4`-invariant degree-6 anisotropy witness (`d4_deg6_invariant_H4`, `d4_deg6_anisotropy_witness`).
  - `E_8` (`In2E8`): proves integer lattice preservation for all generators (`QE8_orth`, `QE8Int_preserves_E8`, `QE8Int_involutive`, `flipPairInt_preserves_E8`, `swapInt_preserves_E8`), degree-4 isotropy from `(Sym4, EvenMult4, Trans2On4, QE8)` (`e8_spherical_7_design_isotropy_deg4`), degree-6 isotropy discharging `EvenMult6` from weight-2 sign flips plus `(Sym6, Trans3On6, QE8)` (`e8_spherical_7_design_isotropy_deg6`), and direct 240-root first-shell exact even-moment isotropy (`e8_first_shell_240_spherical_7_design`: exact `60‖u‖²`, `36‖u‖⁴`, `30‖u‖⁶`; odd moments `p = 1, 3, 5, 7` vanish by central symmetry of the 240 roots).
  - `BW_16` (`InSqrt2BW16`): full generator-to-isotropy discharge — `H16_orth`, `H16Int_preserves_BW16`, `H16Int_involutive`, `RM(2,4)` sign flips deriving both `EvenMult4` and `EvenMult6`, AND `GA(4,2)` affine coordinate permutations (`ga42_preserves_BW16`, constructive 3-transitivity `ga42_is_3_transitive`, deriving `Trans2On4` and `Trans3On6`) → `bw16_spherical_7_design_isotropy_deg{4,6}_from_aut` with **zero unproved `BW_16` group-action hypotheses**.
- **Exact `USQ` (`Z^d`) Separation & Rational Certificates:** `usq_m2_isotropic_trap` ($L^2$ isotropy trap), `usq_m4_exact_bounds` & SOS-proved `usq_m6_exact_bounds` for all $d \ge 1$ on $S^{d-1}$, plus 12 exact rational inequalities (`e8_vs_usq_exact_moment_certificates`).
- **$SO(3)$ SH Radiance & `SO3-E8-16B` Foundations:** Diagonal ($u = v$, Unsöld) band-norm form of the real SH $\ell = 0 \dots 3$ addition theorem (`sh_addition_theorem_l0_to_3`: $\sum_m 4\pi (Y_\ell^m(\omega))^2 = 2\ell+1$), `SO(3)` $L^2/L^4/L^6$ invariance of `BW_16` and aligned `(0+3)|(1+2)` `E_8 × E_8`, `USQ` $L^4$ breaking, unconditional naive `[0..7]|[8..15]` `E_8` breaking (`naive_e8_blocking_breaks_so3_l4_isotropy_unconditional`), `O(3)_color × SO(3)_view` commutativity & `3×3` AC covariance invariance (`o3_color_so3_view_commutativity_and_cov_invariance`, `ycocg_not_orthogonal`), and the Finite-Rate Even-$M$ Central-Symmetry Impossibility Law (`even_cardinality_centrally_symmetric_with_zero_impossible`).
- **Concrete Non-Vacuity:** `rat_nonvacuity_witness` instantiating the abstract ordered-field typeclasses on `Rat`.

### 2. Externally Verified (Exact-$\mathbb{Q}$ Python Replay — Not Formalized in Pure-`Init` Lean)
- Exact Voronoi simplex integrations yielding the rational moment literals (`929/12960`, `110567/8553600`, `15018865/4483454976`, `251/26880`, `173/20160`) are independently replayed in pure-stdlib exact $\mathbb{Q}$ by [`verify_so3_exact_q.py`](verify_so3_exact_q.py) (affine Weyl alcove for `E_8`; 24-cell fundamental simplex for `D_4`).
- Measure-theoretic Lebesgue expectation bridge defining $V(\Lambda)$, inheritance of $\operatorname{Aut}(\Lambda)$-invariance by $T_{2m}$, and high-rate subtractive-dither independence.
- Monte Carlo / representation-theoretic constants for `BW_16`, `BW_32`, `L_5`, and `Lambda_24` (Paper #5).
