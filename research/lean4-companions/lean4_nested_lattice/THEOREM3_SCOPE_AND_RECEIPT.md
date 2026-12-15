# Theorem #3 — Formal Scope Boundaries, Canonical Artifacts, and Repaired Stage-0 Receipt

## Canonical Artifacts (Audited)
1. **Lean 4.36.0 Formal Proof (pure `Init`, zero Mathlib, zero `sorry`, zero `native_decide`, zero custom axioms; single-module layout with no separate frozen `*Spec.lean` file):**
   - `research/lean4-companions/lean4_nested_lattice/NestedLatticeProofs.lean`
2. **Deterministic Replay Verifier & Vacuity/Satisfiability Probes (pure Python stdlib + local Lean 4.36.0):**
   - `research/lean4-companions/lean4_nested_lattice/verify_theorem3_stdlib.py` (runs static hygiene, Lean compile, exhaustive `#print axioms`, `blind_audit/run_vacuity_v2.py` opaque-conclusion & hypothesis-satisfiability probes in a temp dir, and float-tolerance `>= -1e-6` receipt checks on the `finite_rate` block of `stage0_v2_results.json`; pure stdlib, not zero-float)
   - `research/lean4-companions/lean4_nested_lattice/blind_audit/run_vacuity_v2.py`
3. **Repaired Stage-0 Empirical Harness & JSON Receipt (strict zero-OOB, exact cardinality assertions `<= 2^{d*R}`, Newton-converged Lloyd–Max `< 1e-10`, exact basis-coordinate `A_2` Pareto deduplication, paired CRN Pareto, matched global scale):**
   - `research/lean4-companions/lean4_nested_lattice/stage0_v2_complete.py`
   - `research/lean4-companions/lean4_nested_lattice/stage0_v2_results.json`
4. **Exact Fraction & Strict Spill Verification Helper:**
   - `research/lean4-companions/lean4_nested_lattice/check_var_bounds_and_z8.py`

*(Note: `stage0_nested_lattices.py` and `stage0_results.json` were superseded legacy exploratory v1 drafts kept outside this promoted suite directory; do NOT cite finite-rate numbers from `stage0_results.json`. All canonical granular and finite-rate empirical numbers come exclusively from `stage0_v2_complete.py` / `stage0_v2_results.json`.)*

---

## Explicit Scope Boundaries of `NestedLatticeProofs.lean`

### A. Unconditionally Proved Inside Pure-`Init` Lean 4 (ZERO External Constants)
- **Ambient space:** Rational Euclidean space `Vec d := Fin d → Rat` ($\mathbb{Q}^d$), finite tile sets `C : List (Vec d)`.
- **Exact algebraic similarities & coset indices:**
  - `phi4_dot`, `phi4_normSq`, `phi4_preserves_D4`, `two_D4_subset_phi4_D4`, `phi4_D4_coset_index_eq_4` ($[D_4 : \phi_4 D_4] = 4$).
  - `phi8_dot`, `phi8_normSq`, `phi8_maps_E8_into_D8`, `phi8_preserves_E8`, `two_E8_subset_phi8_E8`, `phi8_E8_coset_index_eq_16` ($[E_8 : \phi_8 E_8] = 16$).
- **Explicit strict interior Voronoi-spill witness (at `s = 0`):**
  - `phi8_E8_strict_spill_witness` ($x^* = \frac{1}{16}(-3,-14,-7,7,-5,-5,5,5) \in \mathrm{int}(V(\phi_8 E_8))$, unique $E_8$ nearest neighbor $q_f^* = (-\frac{1}{2},-\frac{3}{2},-\frac{1}{2},\frac{1}{2},-\frac{1}{2},-\frac{1}{2},\frac{1}{2},\frac{1}{2})$ strictly closer to $c^* = (0,-2,0,0,0,0,0,0) \in \phi_8 E_8$ than to $0$).
- **Exact positive contrast for dyadic integer lattices on $\mathbb{Q}^d$:**
  - `zd_dyadic_voronoi_reptile` (exact shifted set-cover equivalence $\forall d$) and `zd_dyadic_voronoi_reptile_disjoint` (pairwise strict-interior disjointness).
- **Exact minimum norms & covering radii on $\mathbb{Q}^d$:**
  - `d4_min_normSq`, `e8_min_normSq` ($\lambda_1^2 \ge 2$), `d4_covering_radius_sq`, `e8_covering_radius_sq` ($R^2 \le 1$).
- **SHARP discrete variance lower bounds (ZERO external constants):**
  - `d4_4pt_variance_ge_three_fourths` ($\mathrm{Var}(C) \ge 3/4$ for EVERY 4 distinct points in $D_4$, SHARP via `phi4_D4_variance_sharp`).
  - `e8_16pt_variance_ge_one` ($\mathrm{Var}(C) \ge 1$ for EVERY 16 distinct points in $E_8$, proved via pure-Lean linear dependence in $\mathbb{Q}^8$ + Turán / $7 K_2 + 2 K_1$ 9-orthogonal-vectors obstruction; SHARP via `phi8_E8_cross_polytope_variance`).
- **Universal Voronoi non-rep-tile obstructions on $\mathbb{Q}^d$:**
  - `D4_any_sqrt2_sim_not_voronoi_reptile` & `E8_any_sqrt2_sim_not_voronoi_reptile`: for **EVERY** invertible rational linear $\sqrt{2}$-similarity $T$ preserving $D_4$ (resp. $E_8$), **EVERY** rational shift $s$, and **EVERY** nonempty finite `C : List Vec` (**NO** lattice-alignment precondition `hdiff` required!). Includes `phi4_D4_not_voronoi_reptile` & `phi8_E8_not_voronoi_reptile`.
  - `D4_scaled_not_voronoi_reptile` & `E8_scaled_not_voronoi_reptile`: for **EVERY** rational $\alpha > 1$ (including all integer scales $m \ge 2$ via `D4_int_nested_not_voronoi_reptile` & `E8_int_nested_not_voronoi_reptile`), **EVERY** rational shift $s$, and **EVERY** nonempty finite lattice-aligned `C` (`∀ r1 r2 ∈ C, L (vsub r1 r2)`, covering every $C \subset a + L$).

### B. External Classical Constants & Continuous Bridge (NOT Formalized via Lebesgue Measure in Pure-`Init` Lean)
- `sigmaVorSq_D4 := 13 / 30` and `sigmaVorSq_E8 := 929 / 1620` are the classical Conway–Sloane (1982) continuous Voronoi second moments ($G(\mathbb{Z}^d) = 1/12$).
- `phi4_D4_sharp_excess_mse` (`>= 71/52`, `+1.3526 dB`), `phi8_E8_sharp_excess_mse` (`>= 2549/1858`, `+1.3732 dB`, SHARP!), and `phi8_E8_excess_mse` (`>= 9791/7432`) combine our pure-Lean sharp discrete variance theorems with exact rational arithmetic under the classical high-rate uniform Fine-First parallel-axis identity $\mathbb{E}_{U \sim \mathrm{Unif}(S_0)}[\|U - \bar{C}\|^2] = \mathrm{Var}(C) + \sigma_{\mathrm{vor}}^2(\Lambda)$.

### C. Explicitly Outside Lean Formalization Scope
- Irrational shifts $s \in \mathbb{R}^d \setminus \mathbb{Q}^d$, irrational scaling factors $\alpha \in \mathbb{R}_{>1} \setminus \mathbb{Q}$ (beyond $\sqrt{2}$-similarities), non-$\sqrt{2}$ orthogonal similarities (e.g. $\sqrt{3}$-similarities), non-lattice-aligned tilings of $\alpha V(D_4)$ / $\alpha V(E_8)$, and $A_2 / BW_{32} / L_5$ (empirically evaluated via Monte Carlo / finite-rate Python scripts in `stage0_v2_complete.py`, neither formalized in `NestedLatticeProofs.lean` nor checked by `verify_theorem3_stdlib.py`; the $L_5$ 31/31 similarity belongs to sibling `fs-iu9u` deliverables outside this Lean suite).
- Non-lattice fine reconstruction (e.g. shrunk-coset residual decoding $q_c + \beta(r - \bar{r})$ cuts granular Coarse-First excess by `41%–47%`, explicitly reported as `cf_nonlattice_shrunk` in `stage0_v2_results.json`), companded/dithered/entropy-coded schemes, and non-nested residual VQ sit outside the pure-lattice deterministic nested-Voronoi barrier.
