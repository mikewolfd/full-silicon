# SO(3)-Isotropic Spherical-$t$-Design Lattice Quantization for 3DGS Radiance Fields

Standalone pure-`Init` Lean 4.36 companion formalization validating Papers #1, #4, and #5 (`E_8`, `BW_16`, `D_4`, `Z^d`) on degree-$\ell \le 3$ 3D Gaussian Splatting (3DGS) spherical harmonics (`fs-alr2`).

## Contents

- [`SO3DesignQuantProofs.lean`](SO3DesignQuantProofs.lean) — Pure-`Init` Lean 4.36 (+ built-in `Lean.Grind`) formalization (**53 exported theorems**, zero Mathlib dependencies, zero `sorry`, zero `native_decide`, zero custom axioms; all 53 theorem axioms strictly within `[propext, Classical.choice, Quot.sound]`).
- [`SO3DesignQuantSpec.lean`](SO3DesignQuantSpec.lean) — Frozen specification signatures for all 53 exported theorems.
- [`lean-toolchain`](lean-toolchain) — Pinned toolchain (`leanprover/lean4:v4.36.0`).

## One-Command Replay

Requires only Lean 4.36 (`$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin/lean`) — zero Mathlib download or `lake` build required (~25–35 s on a single core):

```bash
PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH" \
  lean research/lean4-companions/lean4_so3_3dgs/SO3DesignQuantProofs.lean

PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH" \
  python3 packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py \
    research/lean4-companions/lean4_so3_3dgs/SO3DesignQuantProofs.lean \
    --spec research/lean4-companions/lean4_so3_3dgs/SO3DesignQuantSpec.lean \
    --run-lean
```

Expected result: **0 errors, 0 warnings**, `AUDIT PASSED (0 errors, 0 warning(s))`.

## Formalization Scope Summary

### 1. Machine-Checked in Lean 4.36 (53 Exported Theorems)
- **Symmetric Moment Reductions:** Exact degree-2, degree-4, and degree-6 normal forms (`moment{2,4,6}_of_even_trans`).
- **Concrete Integer Lattice Automorphisms & Full Group-Action Discharge (`D_4`, `E_8`, `BW_16`):**
  - `D_4` (`In2D4`): `H4_orth`, `H4Int_preserves_D4`, `H4Int_involutive`, sign flips & swaps; degree-4 isotropy (`d4_spherical_5_design_isotropy`) + explicit degree-6 anisotropy witness (`d4_deg6_anisotropy_witness`).
  - `E_8` (`In2E8`): `QE8_orth`, `QE8Int_preserves_E8`, `QE8Int_involutive`, weight-2 sign flips & swaps; degree-4/6 isotropy (`e8_spherical_7_design_isotropy_deg{4,6}`) + direct 240-root first-shell exact spherical 7-design isotropy (`e8_first_shell_240_spherical_7_design`: exact `60‖u‖²`, `36‖u‖⁴`, `30‖u‖⁶`).
  - `BW_16` (`InSqrt2BW16`): `H16_orth`, `H16Int_preserves_BW16`, `H16Int_involutive`, `RM(2,4)` sign flips deriving both `EvenMult4` and `EvenMult6`, AND `GA(4,2)` affine coordinate permutations (`ga42_preserves_BW16`, constructive 3-transitivity `ga42_is_3_transitive`, deriving `Trans2On4` and `Trans3On6`) → `bw16_spherical_7_design_isotropy_deg{4,6}_from_aut` with **zero unproved `BW_16` group-action hypotheses**.
- **Exact `USQ` (`Z^d`) Separation & Rational Certificates:** `usq_m2_isotropic_trap` ($L^2$ isotropy trap), `usq_m4_exact_bounds` & SOS-proved `usq_m6_exact_bounds` for all $d \ge 1$ on $S^{d-1}$, plus 12 exact rational inequalities (`e8_vs_usq_exact_moment_certificates`).
- **$SO(3)$ SH Radiance & `SO3-E8-16B` Foundations:** Real SH $\ell = 0 \dots 3$ addition theorem (`sh_addition_theorem_l0_to_3`), `SO(3)` $L^2/L^4/L^6$ invariance of `BW_16` and aligned `(0+3)|(1+2)` `E_8 × E_8`, `USQ` $L^4$ breaking, unconditional naive `[0..7]|[8..15]` `E_8` breaking (`naive_e8_blocking_breaks_so3_l4_isotropy_unconditional`), `O(3)_color × SO(3)_view` commutativity & `3×3` AC covariance invariance (`o3_color_so3_view_commutativity_and_cov_invariance`, `ycocg_not_orthogonal`), and the Finite-Rate Even-$M$ Central-Symmetry Impossibility Law (`even_cardinality_centrally_symmetric_with_zero_impossible`).
- **Concrete Non-Vacuity:** `rat_nonvacuity_witness` instantiating the abstract ordered-field typeclasses on `Rat`.

### 2. Externally Verified (Exact Rational Python/SymPy — Not Formalized in Pure-`Init` Lean)
- Exact Voronoi simplex integrations yielding the rational moment literals (`929/12960`, `110567/8553600`, `15018865/4483454976`, `251/26880`, `173/20160`).
- Measure-theoretic Lebesgue expectation bridge defining $V(\Lambda)$, inheritance of $\operatorname{Aut}(\Lambda)$-invariance by $T_{2m}$, and high-rate subtractive-dither independence.
- Monte Carlo / representation-theoretic constants for `BW_16`, `BW_32`, `L_5`, and `Lambda_24` (Paper #5).
