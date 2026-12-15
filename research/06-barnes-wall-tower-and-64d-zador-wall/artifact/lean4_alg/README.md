# Paper #6 Pure-Kernel Algebraic Lemmas (`Paper6Alg`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **15 frozen finite algebraic lemmas** supporting Paper #6 (*The Barnes–Wall Quantizer Tower Beyond Dimension 32*, see [`../SCOPE.md`](../SCOPE.md) and [`../../main.tex`](../../main.tex) Appendix B).

## Theorem Inventory (`15/15` Frozen Spec-to-Proof Match)

1. **Group 1 — Clifford $\mathrm{Cl}_{3,0}$ $4\times 4$ blocks & unimodularity (5 theorems):**
   - `clifford_A_symmetric_traceless_anticommute`: symmetry, tracelessness, involutivity, and pairwise anticommutation of $A_1, A_2, A_3 \in \mathbb{R}^{4\times 4}$.
   - `clifford_Sq_involution_traceless_symm`: per-block ($q \in \mathrm{Fin}\,16$) symmetry, $\operatorname{tr}(S_q)=0$, $S_q^2 = I_4$, $\operatorname{tr}(S_q^4)=4$, and $\|S_q\|_F^2 = 4$.
   - `clifford_block64_trace_frob_tr4`: 16-block sums $\sum_q \operatorname{tr}(S_q)=0$, $\sum_q \|S_q\|_F^2 = 64$, and $\sum_q \operatorname{tr}(S_q^4) = 64$.
   - `clifford_exp_closed_form_group_and_ode`: closed-form $A_q(\varepsilon) = \cosh(\varepsilon)I_4 + \sinh(\varepsilon)S_q$ satisfies $A_q(0)=I_4$, symmetry, 1-parameter group law, $A_q(\varepsilon)^2 = M_q(\varepsilon)$, $A_q(\varepsilon)A_q(-\varepsilon)=I_4$, and entrywise ODE $\frac{d}{dt}A_q(t) = S_q A_q(t)$.
   - `clifford_exp_exact_unimodular`: exact $\det(A_q(\varepsilon)) = 1$ for all $q \in \mathrm{Fin}\,16$ and $\varepsilon \in \mathbb{R}$.
2. **Group 2 — Block-swap antisymmetry, orthogonal isometry & empirical variance (2 theorems):**
   - `clifford_swap_antisymmetry`: $q \mapsto (q+8) \bmod 16$ is an involution flipping $S_{q+8} = -S_q$ and $A_{q+8}(\varepsilon) = A_q(-\varepsilon)$.
   - `antithetic_strain_isometry_and_variance`: abstract orthogonal conjugation distance isometry $\|Px - A(-\varepsilon)Pv\|^2 = \|x - A(\varepsilon)v\|^2$ (for $P^\top P = I_d$ and $PA(\varepsilon)=A(-\varepsilon)P$), together with finite-sample ($N > 0$) empirical mean, exact variance-covariance formula, and upper bound $\widehat{\mathrm{Var}}((X+Y)/2) \le (\widehat{\mathrm{Var}}(X)+\widehat{\mathrm{Var}}(Y))/2$.
3. **Group 3 — Eisenstein $\mathbb{Z}[\omega]$ carry laws, coprime CRT & Serre–Oesterlé arithmetic (5 theorems):**
   - `eisenstein_ring_and_norm_mult`: commutativity, left distributivity, norm multiplicativity, $\theta^2 = -3$, $N(\theta) = 3$, and $N(x) \ge 0$ ($N(x)=0 \iff x=0$) on `Eis`.
   - `eisenstein_mod2_frobenius_schur_carry`: exhaustive 16-pair carry congruence $\phi(a) + \phi(b) \equiv \phi(a \oplus b) + 2\phi((ab)^2) \pmod{4}$ for $\phi : \mathrm{Fin}\,4 \to \mathrm{Eis}$.
   - `eisenstein_mod_theta3_carry_skips_level1`: exact 9-pair carry identity $\psi(a) + \psi(b) = \psi(a +_{\mathbb{F}_3} b) + \theta^2 \psi(ab(a+b))$ skipping Level 1 ($\theta^1$).
   - `eisenstein_coprime_crt_intersection`: for $\mathbb{Z}$-submodules $L_3, L_4 \subseteq (\mathrm{Fin}\,n \to \mathrm{Eis})$ with $3\mathrm{Eis}^n \subseteq L_3$ and $2\mathrm{Eis}^n \subseteq L_4$, $x \in L_3 \cap L_4 \iff \exists u \in L_3, v \in L_4,\, x = 2u + 3v$.
   - `serre_oesterle_f4_genus_certificate`: degree-3 cosine sum-of-squares factorization $(2/130)(1+\cos\theta)(8\cos\theta+3)^2 \ge 0$ for coefficients $(21/26, 28/65, 8/65)$ and exact rational bound $1 + (12 + 281/65)/(137/260) = 4381/137 < 32$.
4. **Group 4 — Strain-curvature sign, Hadamard matrix identity & variational NSM sum bound (3 theorems):**
   - `bw_trace_zero_strain_curvature_and_quartic`: for $n \ge 2$, algebraic sign equivalence `bwStrainCurvature n rhoBarSq G < 0 ↔ rhoBarSq < bwRhoCritSq n G` (and `= 0 ↔ =`), plus $(1/\sqrt{2})^4 + (1/\sqrt{2})^4 = 1/2$.
   - `delta6_hadamard_isometry`: $H_2^\top H_2 = 2I_2$ and $(I_{32}\otimes H_2)^\top(I_{32}\otimes H_2) = 2I_{64}$.
   - `variational_nsm_one_sided_upper_bound`: finite-sum monotonicity under pointwise `hexact : ∀ i z, d_exact i ≤ p6QuadForm G₀ (u i - z)` for $N > 0$ and `normFactor > 0`.

## Explicit Formalization Scope & Trust Boundaries

Consistent with [`../SCOPE.md`](../SCOPE.md) and [`../../main.tex`](../../main.tex) (Appendix B), this suite certifies elementary finite algebraic lemmas and explicitly leaves the following outside Lean:

- **No Barnes–Wall irreducibility or Voronoi Hessian derivation:** Neither $BW_{2^m}$ / $\Lambda_m$, $\operatorname{Aut}(BW_{2^m})$ absolute irreducibility on $\operatorname{Sym}^2_0(\mathbb{R}^{2^m})$, nor the second-variation Hessian formula of Theorem 1 is formalized here; `bw_trace_zero_strain_curvature_and_quartic` proves only the scalar sign equivalence of the closed-form formula `bwStrainCurvature`.
- **Blockwise $4\times 4$ Clifford & uncoupled empirical variance:** `clifford_block64_trace_frob_tr4` sums over the 16 $4\times 4$ blocks without assembling a $64\times 64$ block-diagonal matrix. `antithetic_strain_isometry_and_variance` bundles the abstract orthogonal conjugation isometry and the general empirical variance identities on arbitrary $X, Y : \mathrm{Fin}\,N \to \mathbb{R}$ as independent conjuncts (without instantiating $P$ as the 64D block-swap on `cliffAq`, linking $X, Y$ to `p6NormSq`, or requiring $\widehat{\mathrm{Cov}}(X,Y) < 0$; its universal inequality bounds against the single-sample average variance $(\widehat{\mathrm{Var}}(X)+\widehat{\mathrm{Var}}(Y))/2$ rather than the independent two-sample variance $(\widehat{\mathrm{Var}}(X)+\widehat{\mathrm{Var}}(Y))/4$).
- **Eisenstein quotient & Serre–Oesterlé explicit formula:** `eisenstein_ring_and_norm_mult` verifies selected ring/norm identities rather than a full `CommRing` instance, and `eisenstein_mod2_frobenius_schur_carry` works on the explicit lift `phiF4` rather than a quotient ring isomorphism $\mathbb{Z}[\omega]/2 \cong \mathbb{F}_4$. `serre_oesterle_f4_genus_certificate` leaves algebraic curves over $\mathbb{F}_4$, Weil's explicit formula, and the evaluation step linking $(21/26, 28/65, 8/65)$ to $\Psi(2) = (21/26)\cdot 2 + (28/65)\cdot 4 + (8/65)\cdot 8 = 281/65$ and $\Psi(1/2) = (21/26)/2 + (28/65)/4 + (8/65)/8 = 137/260$ outside Lean (the latter two fractions appear as rational literals in the final inequality).
- **Lattice membership & Voronoi expectation:** `delta6_hadamard_isometry` proves $\Phi^\top \Phi = 2I_{64}$ without defining $\Lambda_6$ or $\Delta_6$ or proving $\Phi(\Lambda_6) = \Delta_6$. `variational_nsm_one_sided_upper_bound` abstracts exact CVP and volume normalization via `d_exact` and `normFactor > 0` without formalizing Voronoi cells or $(\det G_0)^{1/d}$.

## Status & Replay

- **Status:** `15/15` spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker` / `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**.
- **Shared Audit Receipts:** [`../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/verify_bi2s_all5_receipt.json`](../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/verify_bi2s_all5_receipt.json) and [`../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/WAVE2B_REFEREE_REPORT.md`](../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/WAVE2B_REFEREE_REPORT.md).
- **Replay:** `lake exe cache get && lake build Paper6AlgProofs && lake env leanchecker-paranoid Paper6AlgProofs`.
