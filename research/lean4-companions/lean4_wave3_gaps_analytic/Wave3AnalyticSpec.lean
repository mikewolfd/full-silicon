module

public import Wave3AnalyticDefs

@[expose] public section

/-!
# Wave3AnalyticSpec — Frozen Specifications for Wave 3 Analytic Theorems (`fs-f0eq`)

Frozen theorem signatures for all 21 headline theorems across the 5 cached-Mathlib Wave 3
analytic groups (`W3-13B`, `W3-11A`, `W3-3A`, `W3-9B`, `W3-5B`).
Matches `Wave3AnalyticProofs.lean` declaration-for-declaration up to `:=`.
-/

namespace Wave3Analytic

open scoped BigOperators

/-! ### Group 1 (`W3-13B`): Weyl-Golden `bf16_weyl_dwa` Optimal Phase Step `φ⁻¹` -/

/-- `W3-13B.1`: Exact sawtooth Parseval identity (`L²` variance `1/12 = (1/(2π²)) ∑ 1/k²`)
    and exact all-lag sawtooth Fourier autocorrelation identity for every shift `x : ℝ`. -/
theorem thm_W3_13B_1_sawtooth_parseval_and_autocov :
    HasSum (fun k : ℕ => if k = 0 then (0 : ℝ) else 1 / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2)) (1 / 12 : ℝ) ∧
    (∫ u in (0 : ℝ)..1, (u - 1 / 2) ^ 2 = (1 / 12 : ℝ)) ∧
    (∀ x : ℝ,
      HasSum
        (fun k : ℕ =>
          if k = 0 then (0 : ℝ) else Real.cos (2 * Real.pi * (k : ℝ) * x) / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2))
        (sawtoothAutocov x) ∧
      (∫ u in (0 : ℝ)..1, centeredSawtooth u * centeredSawtooth (u + x) = sawtoothAutocov x)) := by
  sorry

/-- `W3-13B.2`: Exact Fejér kernel positivity, trig-sum square identity, closed form
    `sin²(N θ/2) / (N sin²(θ/2))`, peak `F_N(0) = N`, and exact Weyl-sum `L²` Parseval–Fejér
    series for every `N ≥ 1` and phase step `α : ℝ`. -/
theorem thm_W3_13B_2_fejer_kernel_positivity_and_closed_form (N : ℕ) (hN : 1 ≤ N) :
    (∀ θ : ℝ,
      fejerKernel N θ = trigSumNormSq N θ / (N : ℝ) ∧
      0 ≤ fejerKernel N θ ∧
      fejerKernel N θ ≤ (N : ℝ)) ∧
    fejerKernel N 0 = (N : ℝ) ∧
    (∀ θ : ℝ, Real.sin (θ / 2) ≠ 0 →
      fejerKernel N θ =
        (Real.sin ((N : ℝ) * θ / 2)) ^ 2 / ((N : ℝ) * (Real.sin (θ / 2)) ^ 2)) ∧
    (∀ α : ℝ,
      HasSum
        (fun k : ℕ =>
          if k = 0 then (0 : ℝ)
          else fejerKernel N (2 * Real.pi * (k : ℝ) * α) / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2))
        ((1 / (N : ℝ)) *
          ∫ u in (0 : ℝ)..1, (∑ t ∈ Finset.range N, centeredSawtooth (u + (t : ℝ) * α)) ^ 2)) := by
  sorry

/-- `W3-13B.3`: Exact golden-ratio Diophantine lower bound (sharp and attained with exact
    equality at every even Fibonacci number `k = F_{2j}`), paired with the unconditional
    Hurwitz optimality upper bound (`∀ α ∉ ℚ, ∀ Q ≥ 1, ∃ q ≥ Q, p, |q α - p| < 1 / (√5 q)`). -/
theorem thm_W3_13B_3_golden_diophantine_and_hurwitz_optimality :
    (∀ k : ℕ, 1 ≤ k → ∀ m : ℤ,
      2 / (Real.sqrt 5 * (k : ℝ) + Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) ≤ |(k : ℝ) * phiInv - (m : ℝ)| ∧
      1 / (Real.sqrt 5 * (k : ℝ) + 1 / 2) ≤ |(k : ℝ) * phiInv - (m : ℝ)|) ∧
    (∀ j : ℕ, 1 ≤ j →
      |(Nat.fib (2 * j) : ℝ) * phiInv - (Nat.fib (2 * j - 1) : ℝ)| =
        2 / (Real.sqrt 5 * (Nat.fib (2 * j) : ℝ) + Real.sqrt (5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4))) ∧
    (∀ α : ℝ, Irrational α → ∀ Q : ℕ, 1 ≤ Q →
      ∃ (q : ℕ) (p : ℤ), Q ≤ q ∧ |(q : ℝ) * α - (p : ℝ)| < 1 / (Real.sqrt 5 * (q : ℝ))) := by
  sorry

/-- `W3-13B.4`: Exact Fibonacci–golden residual identity, Ostrowski/Zeckendorf logarithmic
    block-count bound, and unconditional `O((log N) / N)` Ostrowski interval discrepancy
    bound for the golden-ratio Weyl sequence `{x₀ + t φ⁻¹}` across all `N ≥ 1`, `x₀ : ℝ`,
    and intervals `[a, b) ⊆ [0, 1]`. -/
theorem thm_W3_13B_4_ostrowski_golden_discrepancy_bound :
    (∀ m : ℕ, 1 ≤ m →
      (Nat.fib m : ℝ) * phiInv - (Nat.fib (m - 1) : ℝ) = (-1 : ℝ) ^ (m + 1) * phiInv ^ m) ∧
    (∀ N : ℕ, 1 ≤ N →
      ((Nat.zeckendorf N).length : ℝ) ≤ 1 + Real.log (N : ℝ) / (2 * Real.log Real.goldenRatio)) ∧
    (∀ N : ℕ, 1 ≤ N → ∀ x0 a b : ℝ, 0 ≤ a → a ≤ b → b ≤ 1 →
      |(weylCount phiInv x0 a b N : ℝ) - (N : ℝ) * (b - a)| ≤
        2 + Real.log (N : ℝ) / Real.log Real.goldenRatio) := by
  sorry

/-- `W3-13B.5`: Three-tier stationary AR(1) spectral tracking-variance separation
    (`O(log(1/(1-ρ)))` Weyl-Golden vs. `Θ(1/(1-ρ))` matched-`1/12` i.i.d. uniform white noise
    `srAr1Var` and phase-averaged nonsubtractive i.i.d. stochastic rounding `nonsubSrAr1Var = 2 · srAr1Var`
    with `∫_0^1 v(1-v) dv = 1/6`, vs. `Ω(1/(q²(1-ρ)²))` rational & RTN), establishing strict
    asymptotic dominance of `α = φ⁻¹` over both baselines and every rational step `p / q`. -/
theorem thm_W3_13B_5_weyl_ar1_separation_rtn_rational_vs_golden :
    (∀ ρ : ℝ, 0 < ρ → ρ < 1 → weylAr1Var ρ 0 = rtnAr1Var ρ) ∧
    (∀ ρ : ℝ, 0 < ρ → ρ < 1 → ∀ (p : ℤ) (q : ℕ), 1 ≤ q →
      1 / (12 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) ≤ weylAr1Var ρ ((p : ℝ) / (q : ℝ))) ∧
    (∀ ρ : ℝ, (1 / 2 : ℝ) ≤ ρ → ρ < 1 →
      weylAr1Var ρ phiInv ≤
        (27 / (8 * Real.pi ^ 2 * ρ)) * (1 + 2 * Real.log (1 / (1 - ρ)) / Real.log 2) +
          1 / Real.pi ^ 2) ∧
    ((∫ v in (0 : ℝ)..1, v * (1 - v) = (1 / 6 : ℝ)) ∧
      ∃ ρ₀ : ℝ, 0 < ρ₀ ∧ ρ₀ < 1 ∧
        ∀ ρ : ℝ, ρ₀ < ρ → ρ < 1 →
          weylAr1Var ρ phiInv < srAr1Var ρ ∧ srAr1Var ρ < rtnAr1Var ρ ∧
          2 * weylAr1Var ρ phiInv < nonsubSrAr1Var ρ ∧ nonsubSrAr1Var ρ < rtnAr1Var ρ) ∧
    (∀ (p : ℤ) (q : ℕ), 1 ≤ q →
      ∃ ρq : ℝ, 0 < ρq ∧ ρq < 1 ∧
        ∀ ρ : ℝ, ρq < ρ → ρ < 1 → weylAr1Var ρ phiInv < weylAr1Var ρ ((p : ℝ) / (q : ℝ))) := by
  sorry

/-! ### Group 2 (`W3-11A`): Minimax 4-Dir Cauchy–Crofton `CC4_bool_xor` & Salt-and-Pepper Speckle -/

/-- `W3-11A.1`: Exact `D₈` dihedral symmetry and sharp global extrema of the 4-direction
    Cauchy–Crofton crossing density `cc4Density θ ∈ [1 + √2, √(4 + 2√2)]`. -/
theorem thm_W3_11A_1_cc4_density_global_extrema :
    (∀ θ : ℝ, cc4Density (-θ) = cc4Density θ ∧ cc4Density (θ + Real.pi / 4) = cc4Density θ) ∧
    cc4GMin = 2 * Real.sqrt 2 * (Real.cos (Real.pi / 8)) ^ 2 ∧
    cc4GMax = 2 * Real.sqrt 2 * Real.cos (Real.pi / 8) ∧
    cc4GMax = cc4GMin / Real.cos (Real.pi / 8) ∧
    (∀ θ : ℝ, cc4GMin ≤ cc4Density θ ∧ cc4Density θ ≤ cc4GMax) ∧
    cc4Density 0 = cc4GMin ∧
    cc4Density (Real.pi / 4) = cc4GMin ∧
    cc4Density (Real.pi / 8) = cc4GMax := by
  sorry

/-- `W3-11A.2`: Unique minimax directional-bias optimality of `cc4CPerimStar` (for perimeter)
    and `cc4CDeltaStar` (for reciprocal stroke width), both achieving exact worst-case
    relative error `cc4MinimaxErr = (1 - cos(π/8)) / (1 + cos(π/8))`. -/
theorem thm_W3_11A_2_cc4_minimax_perim_and_stroke_constants :
    cc4CDeltaStar = (1 / cc4GMin + 1 / cc4GMax) / 2 ∧
    (∀ θ : ℝ, |cc4CPerimStar * cc4Density θ - 1| ≤ cc4MinimaxErr) ∧
    (∀ c : ℝ, c ≠ cc4CPerimStar → ∃ θ : ℝ, cc4MinimaxErr < |c * cc4Density θ - 1|) ∧
    (∀ θ : ℝ, |1 / (cc4CDeltaStar * cc4Density θ) - 1| ≤ cc4MinimaxErr) ∧
    (∀ c : ℝ, 0 < c → c ≠ cc4CDeltaStar →
      ∃ θ : ℝ, cc4MinimaxErr < |1 / (c * cc4Density θ) - 1|) := by
  sorry

/-- `W3-11A.3`: Exact decimal brackets for `c_P* ≈ 0.397825` and `c_δ* ≈ 0.398448`,
    ordering `π/8 < c_P* < c_δ*`, `< 4%` worst-case bias, and strict `> 4×` separation over
    2-direction `P₄` (plus `+27.3%` axis-aligned overestimation of Cauchy-calibrated `P₄`). -/
theorem thm_W3_11A_3_cc4_numeric_brackets_and_p4_separation :
    ((397824 / 1000000 : ℝ) < cc4CPerimStar ∧ cc4CPerimStar < (397826 / 1000000 : ℝ)) ∧
    ((398448 / 1000000 : ℝ) < cc4CDeltaStar ∧ cc4CDeltaStar < (398449 / 1000000 : ℝ)) ∧
    (Real.pi / 8 < cc4CPerimStar ∧ cc4CPerimStar < cc4CDeltaStar) ∧
    cc4MinimaxErr < (4 / 100 : ℝ) ∧
    (∀ c : ℝ, ∃ θ : ℝ, 3 - 2 * Real.sqrt 2 ≤ |c * p4Density θ - 1|) ∧
    4 * cc4MinimaxErr < 3 - 2 * Real.sqrt 2 ∧
    (273 / 1000 : ℝ) < 1 / ((Real.pi / 4) * p4Density 0) - 1 := by
  sorry

/-- `W3-11A.4`: Exact salt-and-pepper speckle shift `2(A + m) / (P + 4m)` (and `CC4` analogue),
    closed-form negative bias and strict monotone collapse (`P4` toward `1/2`; `CC4` toward
    `2 / (c(4 + 2√2))`, which lies in `(0.735, 0.736)` at `c = c_δ*`), and exact restoration
    at `m = 0` (`despeckle_8nbr`). -/
theorem thm_W3_11A_4_salt_and_pepper_speckle_shift
    (A P P_cc4 c : ℝ) (hA : 0 < A) (hP : 0 < P) (hPcc4 : 0 < P_cc4) (hc : 0 < c) :
    speckleStrokeP4 A P 0 = 2 * A / P ∧
    speckleStrokeCC4 A P_cc4 c 0 = 2 * A / P_cc4 ∧
    (∀ m : ℝ, 0 < m →
      speckleStrokeP4 A P m - 2 * A / P =
        2 * m * (1 - 2 * (2 * A / P)) / (P + 4 * m)) ∧
    (∀ m : ℝ, 0 < m →
      speckleStrokeCC4 A P_cc4 c m - 2 * A / P_cc4 =
        2 * m * (1 - c * (2 + Real.sqrt 2) * (2 * A / P_cc4)) /
          (P_cc4 + c * (4 + 2 * Real.sqrt 2) * m)) ∧
    ((1 / 2 : ℝ) < 2 * A / P →
      (∀ m : ℝ, 0 < m → (1 / 2 : ℝ) < speckleStrokeP4 A P m ∧ speckleStrokeP4 A P m < 2 * A / P) ∧
      (∀ m₁ m₂ : ℝ, 0 < m₁ → m₁ < m₂ → speckleStrokeP4 A P m₂ < speckleStrokeP4 A P m₁)) ∧
    (2 / (c * (4 + 2 * Real.sqrt 2)) < 2 * A / P_cc4 →
      (∀ m : ℝ, 0 < m →
        2 / (c * (4 + 2 * Real.sqrt 2)) < speckleStrokeCC4 A P_cc4 c m ∧
        speckleStrokeCC4 A P_cc4 c m < 2 * A / P_cc4) ∧
      (∀ m₁ m₂ : ℝ, 0 < m₁ → m₁ < m₂ →
        speckleStrokeCC4 A P_cc4 c m₂ < speckleStrokeCC4 A P_cc4 c m₁)) ∧
    ((735 / 1000 : ℝ) < 2 / (cc4CDeltaStar * (4 + 2 * Real.sqrt 2)) ∧
      2 / (cc4CDeltaStar * (4 + 2 * Real.sqrt 2)) < (736 / 1000 : ℝ)) ∧
    Filter.Tendsto (speckleStrokeP4 A P) Filter.atTop (nhds (1 / 2 : ℝ)) ∧
    Filter.Tendsto (speckleStrokeCC4 A P_cc4 c) Filter.atTop
      (nhds (2 / (c * (4 + 2 * Real.sqrt 2)))) := by
  sorry

/-! ### Group 3 (`W3-3A`): 3-Action vs. 2-Action `H-Treeverse` & `2D-MCKP` NP-Hardness -/

/-- `W3-3A.1`: Soundness, global optimality, and infeasibility completeness of the exact
    heterogeneous 3-action `H-Treeverse` Bellman DP `htreeverseDP`. -/
theorem thm_W3_3A_1_htreeverse_dp_sound_and_optimal
    (f c a : ℕ → ℕ) (l r M : ℕ) (hlr : l < r) :
    (∀ opt : ℕ, htreeverseDP f c a l r M = some opt →
      ∃ S : Schedule3 l r, S.peakMem c a ≤ M ∧ S.recomputeCost f = opt) ∧
    (∀ S : Schedule3 l r, S.peakMem c a ≤ M →
      ∃ opt : ℕ, htreeverseDP f c a l r M = some opt ∧ opt ≤ S.recomputeCost f) ∧
    (htreeverseDP f c a l r M = none ↔ ∀ S : Schedule3 l r, M < S.peakMem c a) := by
  sorry

/-- `W3-3A.2`: Unconditional 2-action Revolve recompute floor: regardless of memory budget,
    every 2-action (`CKPT`/`DROP`) schedule over `[l, r)` recomputes every non-final layer
    at least once (`∑_{i=l}^{r-2} f i ≤ S.recomputeCost f`). -/
theorem thm_W3_3A_2_two_action_recompute_floor
    (f : ℕ → ℕ) (l r : ℕ) (S : Schedule3 l r) (h2 : S.IsTwoAction) :
    sumRange f l (r - 1) ≤ S.recomputeCost f := by
  sorry

/-- `W3-3A.3`: Strict 3-action vs. 2-action separation (extending the unconditional 3-action
    optimality of `thm_W3_3A_1`): full-memory zero-recompute collapse, and an explicit 4-layer
    tight-UMA heterogeneous witness where uniform `KEEP` OOMs (`50 > 32`), every 2-action
    schedule pays `≥ 20 K + 1`, and `H-Treeverse` achieves exact optimal recompute cost `1`
    (arbitrarily large `≥ 20 K + 1` separation ratio). -/
theorem thm_W3_3A_3_three_action_vs_two_action_separation :
    (∀ (f c a : ℕ → ℕ) (l r M : ℕ), l < r → sumRange a l r ≤ M →
      ∃ S : Schedule3 l r, S.peakMem c a ≤ M ∧ S.recomputeCost f = 0) ∧
    (∀ K : ℕ, 1 ≤ K →
      32 < sumRange heteroA 0 4 ∧
      (∀ S2 : Schedule3 0 4, S2.IsTwoAction → 20 * K + 1 ≤ S2.recomputeCost (heteroF K)) ∧
      ∃ opt : ℕ, htreeverseDP (heteroF K) heteroC heteroA 0 4 32 = some opt ∧ opt = 1) := by
  sorry

/-- `W3-3A.4`: Exact polynomial-size Karp reduction from `PARTITION` to strictly positive-cost
    `2D-MCKP` plus arbitrary multiplicative-ratio gap inapproximability (no FPTAS and no
    constant-factor approximation unless `P = NP`). -/
theorem thm_W3_3A_4_mckp2d_partition_reduction_and_inapprox
    {n : ℕ} (hn : 1 ≤ n) (s : Fin n → ℕ) (B : ℕ) (hsum : ∑ i : Fin n, s i = 2 * B) :
    (∀ pen : ℕ, 2 ≤ pen →
      (PartitionYes s ↔
        ∃ x : Fin n → Fin 3,
          MCKP2DFeasible (partitionToMCKP2D n s B pen) x ∧
          MCKP2DCost (partitionToMCKP2D n s B pen) x ≤ n)) ∧
    (∀ ρ : ℝ, 1 ≤ ρ →
      let pen := Nat.ceil (ρ * (n : ℝ)) + 2
      let inst := partitionToMCKP2D n s B pen
      (∀ i j, 1 ≤ inst.cost i j) ∧
      (∃ x_feas : Fin n → Fin 3, MCKP2DFeasible inst x_feas) ∧
      (PartitionYes s → ∃ x : Fin n → Fin 3, MCKP2DFeasible inst x ∧ MCKP2DCost inst x = n) ∧
      (¬ PartitionYes s →
        ∀ x : Fin n → Fin 3, MCKP2DFeasible inst x → ρ * (n : ℝ) < (MCKP2DCost inst x : ℝ))) := by
  sorry

/-! ### Group 4 (`W3-9B`): Quantized DeltaNet `Γ_c`, Scale-State Feedback & Multi-Head KKT `b_h*` -/

/-- `W3-9B.1`: Deterministic write-stagnation deadzone (`|u| < Δ/2` locks state forever) and
    Widrow–Kollár Gaussian self-dither bias (both signed Fourier series `widrowSignedBias`
    and unsigned amplitude envelope `widrowBiasEnvelope`): uniform envelope domination
    `|B(Γ; u)| ≤ widrowBiasEnvelope Γ`, strict antitonicity, geometric upper bound,
    closed-form threshold `Γ_c(ε)`, and genuine `> 33×` signed worst-case bias separation
    between self-dithered `Γ = 1/2` (`∀ u, |B(1/2; u)| < 0.3%`) and stagnating `Γ = 0.184`
    (`|B(0.184; 1/4)| > 10%`). -/
theorem thm_W3_9B_1_deadzone_and_widrow_self_dither_threshold :
    (∀ (Δ u : ℝ) (m : ℤ), 0 < Δ → |u| < Δ / 2 →
      ∀ t : ℕ, quantDriftIter Δ u (Δ * (m : ℝ)) t = Δ * (m : ℝ)) ∧
    (∀ Γ : ℝ, 0 < Γ →
      0 < widrowBiasEnvelope Γ ∧
      widrowBiasEnvelope Γ ≤
        Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2) /
          (Real.pi * (1 - Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2))) ∧
      ∀ u : ℝ, |widrowSignedBias Γ u| ≤ widrowBiasEnvelope Γ) ∧
    (∀ Γ₁ Γ₂ : ℝ, 0 < Γ₁ → Γ₁ < Γ₂ → widrowBiasEnvelope Γ₂ < widrowBiasEnvelope Γ₁) ∧
    (∀ ε Γ : ℝ, 0 < ε → gammaCritSelfDither ε ≤ Γ → widrowBiasEnvelope Γ ≤ ε) ∧
    widrowBiasEnvelope (1 / 2 : ℝ) < (3 / 1000 : ℝ) ∧
    (1 / 10 : ℝ) < |widrowSignedBias (184 / 1000 : ℝ) (1 / 4 : ℝ)| ∧
    (1 / 10 : ℝ) < widrowBiasEnvelope (184 / 1000 : ℝ) := by
  sorry

/-- `W3-9B.2`: Exact scale-state feedback stability threshold `(1 + α_q) g² < 1 ↔ α_q < g⁻² - 1`
    (bounded convergence vs. unbounded blowup) and co-blocked spiky scale-jitter needle MSE
    quadratic `CF²` collapse (`400×` at `CF = 20`, `2500×` at `CF = 50`). -/
theorem thm_W3_9B_2_scale_state_feedback_stability_and_spiky_needle :
    (∀ g α_q σu2 v0 : ℝ, 0 < g → g < 1 → 0 ≤ α_q → 0 < σu2 → 0 ≤ v0 →
      (((1 + α_q) * g ^ 2 < 1 ↔ α_q < (g ^ 2)⁻¹ - 1) ∧
       ((1 + α_q) * g ^ 2 < 1 →
         Filter.Tendsto (scaleFeedbackVar g α_q σu2 v0) Filter.atTop
           (nhds ((1 + α_q) * σu2 / (1 - (1 + α_q) * g ^ 2))) ∧
         ∀ t : ℕ, scaleFeedbackVar g α_q σu2 v0 t ≤
           max v0 ((1 + α_q) * σu2 / (1 - (1 + α_q) * g ^ 2))) ∧
       (1 ≤ (1 + α_q) * g ^ 2 →
         ∀ t : ℕ, v0 + (t : ℝ) * (1 + α_q) * σu2 ≤ scaleFeedbackVar g α_q σu2 v0 t))) ∧
    (∀ (g : ℝ) (T : ℕ), g ^ 2 ≠ 1 → finiteHorizonGain g T = (1 - g ^ (2 * T)) / (1 - g ^ 2)) ∧
    (∀ (g CF σ qmax : ℝ) (T : ℕ), 0 < σ → 0 < qmax →
      needleJitterMSE g CF σ qmax T = finiteHorizonGain g T * (CF ^ 2 / (12 * qmax ^ 2))) ∧
    (∀ (g CF₁ CF₂ σ qmax : ℝ) (T : ℕ), 1 ≤ T → 0 < σ → 0 < qmax → 0 < CF₁ → CF₁ < CF₂ →
      needleJitterMSE g CF₁ σ qmax T < needleJitterMSE g CF₂ σ qmax T) ∧
    (∀ (g σ qmax : ℝ) (T : ℕ), 1 ≤ T → 0 < σ → 0 < qmax →
      0 < needleJitterMSE g 1 σ qmax T ∧
      needleJitterMSE g 20 σ qmax T = 400 * needleJitterMSE g 1 σ qmax T ∧
      needleJitterMSE g 50 σ qmax T = 2500 * needleJitterMSE g 1 σ qmax T) := by
  sorry

/-- `W3-9B.3`: Exact global strict optimality of continuous multi-head KKT bit allocation
    `kktBitAlloc W bBar`: budget conservation, equal per-head distortion stationarity,
    strict unique minimization over all equal-budget allocations, and strict heterogeneity
    gain over uniform bit allocation whenever `W` is non-constant. -/
theorem thm_W3_9B_3_kkt_bit_alloc_global_optimality
    {H : ℕ} (hH : 1 ≤ H) (W : Fin H → ℝ) (hW : ∀ h, 0 < W h) (bBar : ℝ) :
    (∑ h : Fin H, kktBitAlloc W bBar h = (H : ℝ) * bBar) ∧
    (∀ h₁ h₂ : Fin H,
      W h₁ * (2 : ℝ) ^ (-2 * kktBitAlloc W bBar h₁) =
        W h₂ * (2 : ℝ) ^ (-2 * kktBitAlloc W bBar h₂)) ∧
    (∀ b : Fin H → ℝ, (∑ h : Fin H, b h = (H : ℝ) * bBar) →
      multiHeadDistortion W (kktBitAlloc W bBar) ≤ multiHeadDistortion W b ∧
      (multiHeadDistortion W (kktBitAlloc W bBar) = multiHeadDistortion W b ↔
        b = kktBitAlloc W bBar)) ∧
    ((∃ h₁ h₂ : Fin H, W h₁ ≠ W h₂) →
      multiHeadDistortion W (kktBitAlloc W bBar) < multiHeadDistortion W (fun _ => bBar)) := by
  sorry

/-- `W3-9B.4`: Strict monotonicity of `kktBitAlloc` in weight `W`, finite-horizon decay
    pole `g_h ∈ (0, 1)` (`T ≥ 2`), and crest factor `CF_h` (exact `+1` bit per `2×` `CF`). -/
theorem thm_W3_9B_4_kkt_bit_alloc_monotonicity_in_pole_and_cf
    {H : ℕ} (hH : 1 ≤ H) (bBar : ℝ) :
    (∀ (g₁ g₂ : ℝ) (T : ℕ), 2 ≤ T → 0 < g₁ → g₁ < g₂ →
      finiteHorizonGain g₁ T < finiteHorizonGain g₂ T) ∧
    (∀ (W : Fin H → ℝ), (∀ h, 0 < W h) → ∀ h₁ h₂ : Fin H,
      W h₁ < W h₂ ↔ kktBitAlloc W bBar h₁ < kktBitAlloc W bBar h₂) ∧
    (∀ (g : Fin H → ℝ) (w0 : ℝ) (T : ℕ), 0 < w0 → 2 ≤ T →
      (∀ h, 0 < g h) →
      ∀ h₁ h₂ : Fin H, g h₁ < g h₂ →
        kktBitAlloc (fun h => w0 * finiteHorizonGain (g h) T) bBar h₁ <
          kktBitAlloc (fun h => w0 * finiteHorizonGain (g h) T) bBar h₂) ∧
    (∀ (W : Fin H → ℝ), (∀ h, 0 < W h) → ∀ (h₁ h₂ : Fin H) (CF₁ CF₂ : ℝ),
      0 < CF₁ → 0 < CF₂ → W h₂ / W h₁ = (CF₂ / CF₁) ^ 2 →
      kktBitAlloc W bBar h₂ - kktBitAlloc W bBar h₁ = Real.log (CF₂ / CF₁) / Real.log 2) := by
  sorry

/-! ### Group 5 (`W3-5B`): Grammar-Masked Sparse Escape `|A_t|* = 64` `HPYP` vs. `PPM-C` / `Dirichlet` / `KT` -/

/-- `W3-5B.1`: Zero-leakage probability conservation and strict positivity under
    filter-to-`A_t`-before-escape across all five smoothers (`KT(1/2)`, `Dirichlet(α₀/|A|)`,
    `PPM-C`, interpolated `HPYP(d, θ)`, and exclusion-mode `hpypExclProb`), contrasted with
    strictly positive probability-mass leakage (`∑_{x ∈ A} est(c, V, x) < 1`) on every strict
    unfiltered superset `A ⊂ V`. -/
theorem thm_W3_5B_1_filtered_zero_leakage_and_unfiltered_violation
    {α : Type*} [DecidableEq α] (c : α → ℕ) (A : Finset α) (hA : 0 < A.card)
    (α₀ d θ : ℝ) (hα₀ : 0 < α₀) (hd0 : 0 < d) (hd1 : d < 1) (hθ : 0 < θ) :
    (∑ x ∈ A, ktProb c A x = 1 ∧ ∀ x ∈ A, 0 < ktProb c A x) ∧
    (∑ x ∈ A, dirProb α₀ c A x = 1 ∧ ∀ x ∈ A, 0 < dirProb α₀ c A x) ∧
    (∑ x ∈ A, ppmcProb c A x = 1 ∧ ∀ x ∈ A, 0 < ppmcProb c A x) ∧
    (∑ x ∈ A, hpypProb d θ c A x = 1 ∧ ∀ x ∈ A, 0 < hpypProb d θ c A x) ∧
    (∑ x ∈ A, hpypExclProb d θ c A x = 1 ∧ ∀ x ∈ A, 0 < hpypExclProb d θ c A x) ∧
    (∀ V : Finset α, A ⊂ V →
      ∑ x ∈ A, ktProb c V x < 1 ∧
      ∑ x ∈ A, dirProb α₀ c V x < 1 ∧
      ∑ x ∈ A, ppmcProb c V x < 1 ∧
      ∑ x ∈ A, hpypProb d θ c V x < 1 ∧
      ∑ x ∈ A, hpypExclProb d θ c V x < 1 ∧
      ∑ x ∈ A, dirProb α₀ c V x =
        ((activeTotalCount c A : ℝ) + α₀ * ((A.card : ℝ) / (V.card : ℝ))) /
          ((activeTotalCount c A : ℝ) + (∑ y ∈ V \ A, (c y : ℝ)) + α₀)) := by
  sorry

/-- `W3-5B.2`: Exact `Dirichlet(θ/|A|)` vs. interpolated `HPYP(d, θ)` novel-token NLL regret
    identity (`ln(1 + d u / θ) > 0` nats per unseen token at matched concentration `α₀ = θ`)
    and cumulative superlinear `Ω(K ln K)` regret (in nats) over `K ≥ 2` distinct novel tokens. -/
theorem thm_W3_5B_2_dirichlet_vs_hpyp_novel_regret_separation
    {α : Type*} [DecidableEq α] (d θ : ℝ) (hd0 : 0 < d) (hd1 : d < 1) (hθ : 0 < θ) :
    (∀ (c : α → ℕ) (A : Finset α) (x : α),
      0 < A.card → x ∈ A → c x = 0 → 1 ≤ (activeSeenTypes c A).card →
      -Real.log (dirProb θ c A x) - (-Real.log (hpypProb d θ c A x)) =
        Real.log (1 + d * ((activeSeenTypes c A).card : ℝ) / θ) ∧
      0 < Real.log (1 + d * ((activeSeenTypes c A).card : ℝ) / θ)) ∧
    (∀ K : ℕ, 2 ≤ K →
      ((K - K / 2 : ℕ) : ℝ) * Real.log (1 + d * ((K / 2 : ℕ) : ℝ) / θ) ≤
        ∑ u ∈ Finset.Ico 1 K, Real.log (1 + d * (u : ℝ) / θ) ∧
      ((K - 1 : ℕ) : ℝ) * Real.log (1 + d / θ) ≤
        ∑ u ∈ Finset.Ico 1 K, Real.log (1 + d * (u : ℝ) / θ)) := by
  sorry

/-- `W3-5B.3`: Exact `HPYP(d, θ)` vs. `PPM-C` heavy-hitter domination iff criterion
    (`c_x / (n + u) < (c_x - d) / (n + θ) ↔ d (n + u) < c_x (u - θ)`), exact apples-to-apples
    exclusion-mode unseen-mass identities for `ppmcProb` and `hpypExclProb`, singleton-context
    `PPM-C` hard `1/2` escape ceiling vs. exclusion-mode `HPYP` `d > 1/2`, and strictly positive
    binary KL separation in nats (`D_KL(0.65 ‖ 0.5) > 0.04` nats). -/
theorem thm_W3_5B_3_hpyp_vs_ppmc_heavy_hitter_and_escape_ceiling :
    (∀ d θ n u cx : ℝ, 0 < d → d < 1 → 0 < θ → 0 < n → 0 < u → 0 < cx →
      (cx / (n + u) < (cx - d) / (n + θ) ↔ d * (n + u) < cx * (u - θ))) ∧
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α) (x : α),
      0 < d → d < 1 → 0 < θ → 0 < A.card → x ∈ A → 0 < c x →
      (activeSeenTypes c A).card < A.card →
      d * ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ)) <
        (c x : ℝ) * (((activeSeenTypes c A).card : ℝ) - θ) →
      ppmcProb c A x < hpypProb d θ c A x) ∧
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α),
      0 < d → d < 1 → 0 < θ → 0 < activeTotalCount c A →
      (activeSeenTypes c A).card < A.card →
      ∑ x ∈ A.filter (fun x => c x = 0), ppmcProb c A x =
        ppmcEscape (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ) ∧
      ∑ x ∈ A.filter (fun x => c x = 0), hpypExclProb d θ c A x =
        hpypEscape d θ (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ)) ∧
    (∀ {α : Type*} [DecidableEq α] (c : α → ℕ) (A : Finset α),
      (activeSeenTypes c A).card ≤ activeTotalCount c A) ∧
    (∀ n u : ℝ, 0 < u → u ≤ n → ppmcEscape n u ≤ (1 / 2 : ℝ)) ∧
    (∀ d θ u : ℝ, (1 / 2 : ℝ) < d → d < 1 → 0 < θ → 0 < u →
      ppmcEscape u u = (1 / 2 : ℝ) ∧ (1 / 2 : ℝ) < d ∧ d < hpypEscape d θ u u) ∧
    (∀ p : ℝ, (1 / 2 : ℝ) < p → p < 1 → 0 < binaryKL p (1 / 2 : ℝ)) ∧
    (4 / 100 : ℝ) < binaryKL (13 / 20 : ℝ) (1 / 2 : ℝ) := by
  sorry

/-- `W3-5B.4`: Exact apples-to-apples `KT(1/2)` vs. `HPYP(d, θ)` sparse-mask unseen-mass
    identities and crossovers for BOTH exclusion-mode `hpypExclProb` (`escapeCrossoverM`:
    `64 < M* < 65` at `(n = 35, u = 18)`) and interpolated `hpypProb` (`escapeCrossoverMInterp`:
    strictly smaller than `escapeCrossoverM` for `u > 0`, giving `36 < M*_interp < 37` at
    `(35, 18)` and `64 < M*_interp < 65` at `(40, 27)`), plus prior-dominance threshold
    `2n < M` and unbounded `Θ(ln M)` (nats) per-repeat dilution regret directly linked to
    `hpypProb` and `ktProb`. -/
theorem thm_W3_5B_4_sparse_escape_crossover_64_kt_vs_hpyp :
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α),
      0 < A.card → 0 < θ →
      ∑ x ∈ A.filter (fun x => c x = 0), ktProb c A x =
        ktEscape (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ) (A.card : ℝ) ∧
      ∑ x ∈ A.filter (fun x => c x = 0), hpypProb d θ c A x =
        hpypInterpUnseen d θ (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ)
          (A.card : ℝ)) ∧
    (∀ d θ n u M : ℝ, 0 < d → d < 1 → 0 < θ → 0 ≤ u → d * u < n → u ≤ M →
      (hpypEscape d θ n u < ktEscape n u M ↔ escapeCrossoverM d θ n u < M)) ∧
    (∀ d θ n u M : ℝ, 0 < d → d < 1 → 0 < θ → 0 ≤ u → d * u < n → u < M →
      (hpypInterpUnseen d θ n u M < ktEscape n u M ↔ escapeCrossoverMInterp d θ n u < M) ∧
      (0 < u → escapeCrossoverMInterp d θ n u < escapeCrossoverM d θ n u)) ∧
    (∀ n M : ℝ, 0 < n → 0 < M → ((1 / 2 : ℝ) < (M / 2) / (n + M / 2) ↔ 2 * n < M)) ∧
    ((64 : ℝ) < escapeCrossoverM (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 ∧
      escapeCrossoverM (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 < (65 : ℝ) ∧
      ktEscape 35 18 64 < hpypEscape (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 ∧
      hpypEscape (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 < ktEscape 35 18 65 ∧
      (36 : ℝ) < escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 ∧
      escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 < (37 : ℝ) ∧
      (64 : ℝ) < escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 ∧
      escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 < (65 : ℝ) ∧
      ktEscape 40 27 64 < hpypInterpUnseen (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 64 ∧
      hpypInterpUnseen (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 65 < ktEscape 40 27 65) ∧
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α) (x : α),
      0 < d → d < 1 → 0 < θ → 0 < A.card → x ∈ A → 0 < c x →
      ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ) < hpypProb d θ c A x ∧
      Real.log (((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)) -
        Real.log (((c x : ℝ) + 1 / 2) / ((activeTotalCount c A : ℝ) + (A.card : ℝ) / 2)) <
        (-Real.log (ktProb c A x)) - (-Real.log (hpypProb d θ c A x)) ∧
      (-Real.log (ktProb c A x)) - (-Real.log (hpypProb d θ c A x)) ≤
        Real.log ((2 * (activeTotalCount c A : ℝ) + (A.card : ℝ)) / (2 * (c x : ℝ) + 1))) ∧
    (∀ d θ n cx : ℝ, 0 < d → d < 1 → 0 < θ → 1 ≤ cx → cx ≤ n →
      (∀ M : ℝ, 1 ≤ M →
        Real.log ((cx - d) / (n + θ)) - Real.log ((cx + 1 / 2) / (n + M / 2)) =
          Real.log (((cx - d) * (2 * n + M)) / ((2 * cx + 1) * (n + θ)))) ∧
      (∀ R : ℝ, ∃ M₀ : ℝ, 1 ≤ M₀ ∧ ∀ M : ℝ, M₀ ≤ M →
        R < Real.log ((cx - d) / (n + θ)) - Real.log ((cx + 1 / 2) / (n + M / 2)))) := by
  sorry

end Wave3Analytic
