# Formalization Scope & Epistemic Boundary (`Paper4Barriers`)

**Toolchain:** `leanprover/lean4:v4.36.0` + cached Mathlib `v4.36.0`
**Entry Points:** `Paper4BarriersDefs.lean`, `Paper4BarriersSpec.lean` (10 frozen theorem signatures), `Paper4BarriersProofs.lean` (zero `sorry`, zero `admit`, zero `native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only).
**Verdict:** `PASS WITH SCOPE NOTES` — all 10 declarations verify cleanly in Lean 4.36, `leanchecker`, `leanchecker-paranoid`, and `nanoda_bin`, with explicit scope boundaries documented below.

---

## 1. What Is Proved Unconditionally in Pure Lean 4.36 Kernel

1. **Two-Half Duality (`two_half_duality_sum_le_16`):** Exact coordinatewise identity `halfDist0 (X i) + halfDist1 (X i) = 1`, bounds in `[0, 1]`, and `min (∑ halfDist0) (∑ halfDist1) ≤ 16` for all `X : Fin 32 → ℝ` with `|X i| ≤ 2`.
2. **Coordinate Flip-Cost Inequalities (`flip_cost_lemmas_w3_w4_w5`):** Exact algebraic bounds for `flipCost3`, `flipCost4`, and `flipCost5` on sorted `0 ≤ z1 ≤ z2 ≤ z3 ≤ z4 ≤ z5 ≤ 1`.
3. **Pure $w \le 4$ Covering Bound (`thm_4a1_pure_w4_covering_radius_le_28`):** Algebraic bounds for every case $w \in \{0, 1, 2, 3, 4\}$ establishing $E \le 28$ (with $w \in \{0, 1, 2\} \le 24$ and $w = 4 \le 32 - 4\sqrt{2} < 28$).
4. **Sharpened Pure-$\mathbb{Q}$ Covering Reduction (`thm_4a1_sharpened_pure_q_certificate`, `thm_4a1_l5_and_ns_pure_q_bounds`):** Exact two-case rational reduction certifying `min (28 - 4 √(q1/15)) (20 + q1 + (1 - a) q2) ≤ B` for `(a, B) = (9/16, B_gold_cert)` and `(108/185, B_ns_cert)` whenever `q1, q2 ≥ 0` and `q1 + q2 ≤ 16`, plus `32 - 4√2 ≤ B`.
5. **Proper-Sublattice Monotonicity (`thm_4a3_proper_sublattice_floor`):** For `2 ≤ m` and `0 < G_B32 ≤ G_sub`, proves `2^{1/16} G_B32 ≤ m^{1/16} G_sub`.
6. **Trellis & $16+16$ Sequential Fiber Inequality (`thm_4a3_griesmer_trellis_and_seq16_floor`):** Proves `9 ≤ 11 - d_past - d_fut`, the exact $\cosh$ identity for `(2^{(43-e_fut)/8} + 2^{e_fut/8}) / (2 · 2^{43/16})`, and monotonicity `G_B16 cosh(11 ln 2 / 16) ≤ G_B16 cosh((e_fut - 43/2) ln 2 / 8)` for `27 ≤ e_fut`.
7. **$\mathrm{Aut}(L)$-Symmetrization $W_2$ Dominance (`aut_symmetrization_w2_dominance`):** Proves by finite-grid Cauchy–Schwarz / Jensen that `weightedSecondMoment w (orbitAvgKernel S) ≤ E2` and `I^2 / E2 ≤ I^2 / weightedSecondMoment w (orbitAvgKernel S)`.
8. **Markov–Krein Odd-Moment & $3$-Ball Collapse (`markov_krein_odd_moment_collapse`, `markov_krein_3ball_collapses_to_2ball`):** Full self-contained Mathlib IVT + polynomial factoring proof over `Polynomial ℝ` that any odd-degree $2d+1$ polynomial `q` with `q(0) = 1` and `q(n) ≥ 0` on `ℕ` factors as `(1 + α X) * r` (`α > 0`, `deg r = 2d`, `r(0) = 1`, `0 ≤ r(n) ≤ q(n)` for all `n : ℕ`).

---

## 2. Explicit Scope Notes (Externalized Hypotheses & Structural Boundaries)

To prevent any overstatement of what the Lean kernel checks vs. what is proved in the paper (Appendix B) and in the zero-float Python verifier (`artifact/thm_4a/verify_l5_algebraic_stdlib.py`):

- **`SC-1` (Externalized Syndrome & Code Combinatorics in Theorem 9(a)):**
  `thm_4a1_pure_w4_covering_radius_le_28`, `thm_4a1_sharpened_pure_q_certificate`, and `thm_4a1_l5_and_ns_pure_q_bounds` formalize the continuous/rational inequality engine after the syndrome combinatorics have been extracted. The finite code assertions—that $C_{\mathrm{gold}}$ and $C_{\mathrm{ns}}$ have covering radius $\rho = 4$, `40` uniform degree-$5$ weight-$4$ leaders per weight-$4$ coset, `5` pairwise-disjoint weight-$3$ leaders spanning $U_{15}$ per weight-$3$ coset, and weighted $w_5^{(\mathrm{ov}\le 1)}$ fractional coverage $\alpha_{\mathrm{gold}} = 15/64$ ($a = 9/16$) and $\alpha_{\mathrm{ns}} = 9/37$ ($a = 108/185$)—are certified externally in pure-$\mathbb{Z}/\mathbb{Q}$ Python (`artifact/thm_4a/verify_l5_algebraic_stdlib.py`), not reconstructed from $\mathbb{F}_{32}$ inside `Paper4Barriers`.
- **`SC-2` (Externalized Griesmer, Forney Trellis, Sphere-Bound, & Zador Comparison Hypotheses in Theorem 9(c)(i)–(ii)):**
  - `thm_4a3_proper_sublattice_floor` takes the 32D sphere bound `G_B32 ≤ G_sub` as a hypothesis; it does not formalize the continuous 32D Lebesgue volume minimization of the ball $B_{32}$, compute the 55-dps numerical lower bound `0.066485097442` (`certify_l5_deg12_50dps.py`), or formalize $G_{\mathrm{Zador}}(32)$ / the comparison `> G_Zador(32)`.
  - `thm_4a3_griesmer_trellis_and_seq16_floor` takes `hpast : d_past ≤ 1`, `hfut : d_fut ≤ 1`, and `hefut : 27 ≤ e_fut` as hypotheses (with the arithmetic conjunct `9 ≤ 11 - d_past - d_fut` independent of `e_fut` and `G_B16` inside Lean); the Griesmer bound $N(2, 12) = 18 > 16$, Forney's trellis identity $s_{16}(C^\perp) = 11 - d_{\mathrm{past}} - d_{\mathrm{fut}}$, the exact sequence $0 \to L_{\mathrm{fut}}(B) \to L \to \pi_A(L) \to 0$ yielding $\log_2 \det L_{\mathrm{fut}}(B) \ge 27$, the 16D sphere bound $G(B_{16})$, and the numerical comparison against $G_{\mathrm{Zador}}(32)$ are proved in `main.tex` Appendix B and checked in `verify_l5_algebraic_stdlib.py` / `certify_l5_deg12_50dps.py`.
- **`SC-3` (Unbound Scalar `I : ℝ` in `aut_symmetrization_w2_dominance`):**
  In `aut_symmetrization_w2_dominance`, the numerator parameter `I : ℝ` is an **unbound real scalar** rather than being tied to a first-moment sum `∑ y, w y * S g y`. Thus Lean certifies the finite-grid Jensen/Cauchy–Schwarz variance contraction `weightedSecondMoment w (orbitAvgKernel S) ≤ E2` and the resulting Rayleigh monotonicity `I^2 / E2 ≤ I^2 / weightedSecondMoment w (orbitAvgKernel S)` for any real `I`; the geometric fact that $\int_{B(0, r)} \bar{K} = \int_{B(0, r)} K$ (by $\mathrm{Aut}(L)$-invariance of $B(0, r)$ and Lebesgue measure) and the continuum $L^2(\mathbb{R}^{32}/L)$ extension are proved in `main.tex` Appendix B.
- **`SC-4` (Unformalized Parts of Theorem 9):**
  Theorem 9(b) (degree-$12$ $13$-harmonic $\mathbb{Q}$-isospectrality and dual-engine C `FE_UPWARD` / 55-dps `mpmath.iv` NSM records) and Theorem 9(c)(iv) (55-dps Poisson Charlier right-Riemann floors) are verified by the exact-$\mathbb{Q}$ and outward-rounded interval engines in `artifact/thm_4a/`, not inside `Paper4Barriers`.
- **`SC-5` (Unbounded-Support $\mathbb{N}$ Domain in Markov–Krein Odd-Moment Collapse):**
  `markov_krein_odd_moment_collapse` and `markov_krein_3ball_collapses_to_2ball` hold unconditionally for polynomials $q \in \mathbb{R}[X]$ nonnegative on **all** of $\mathbb{N}$ (`hnn : ∀ n : ℕ, 0 ≤ q.eval (n : ℝ)`), matching the unbounded-support moment-problem relaxation in `main.tex` Appendix B. They do not extend to bounded-support relaxations requiring $q(n) \ge 0$ only on $\{0, \dots, N_{\max}\}$ (for example, $q(x) = (1 - x/10)(1 - x/2)^2$ is nonnegative on $\{0, \dots, 10\}$ with no dominating nonnegative quadratic on $\{0, \dots, 10\}$).

---

## 3. Cross-Reference to Companion Suite `4C-Lean`

Paper #4's second Lean 4.36 suite is `../lean4_4c/` (`12/12` frozen theorems for the Leech lattice $\Lambda_{24}$, extended Golay code $G_{24}$, Conway group $|\mathrm{Co}_0|$, and McCullough Proposition 4 completeness squeeze). As detailed in `../lean4_4c/SCOPE.md`, `mccullough_prop4_completeness_squeeze` explicitly parameterizes:
- `htiling`: the geometric disjoint-tiling volume upper bound $\sum_{i=0}^{306} V_i \le 1$,
- `h286`: the 286 small-orbit stabilizers checked directly in McCullough's Python code, and
- `h21`: the textbook Conway–Sloane / Borcherds geometric-to-coding stabilizer injection for the **20 non-$A_1^{24}$ uncounted orbits** (orbit `#23 A_1^{24}` is discharged directly on `Leech24` inside Lean; for the remaining 20 orbits, Lean proves the exact upper bounds on the concrete glue-code / Steiner-system automorphism groups).

*(Note: Paper #5's unrelated `D4LiuW2M1Proofs` suite is excluded from Paper #4's formalization inventory.)*
