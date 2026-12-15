/-
  AppleHijackSpec.lean
  ====================
  Frozen theorem signatures for the Apple9 / Apple10 / Apple11 Fixed-Function
  Silicon Hijack Theorem Suite (14 theorems across Groups A, B, C, D).

  Matches `AppleHijackProofs.lean` declaration-for-declaration up to `:=`.
-/

import AppleHijackDefs

open scoped BigOperators

namespace AppleHijack

/-! ### Group A: Texture Box-Envelope Obstruction vs. `D = 1` Exactness (`fs-t2z1`) -/

/-- Exact center-radius identity for a single coordinate: `max(q u, q l) = q c + |q| r`. -/
theorem thm_A1_box_center_radius_identity
    (q l u : ℝ) (hlu : l ≤ u) :
    max (q * u) (q * l) = q * ((u + l) / 2) + |q| * ((u - l) / 2) := by
  sorry

/-- Soundness of coordinate-wise box upper bound for every key `k` inside `[l, u]`. -/
theorem thm_A2_box_soundness
    {D : ℕ} (q k l u : Fin D → ℝ)
    (hl : ∀ i, l i ≤ k i) (hu : ∀ i, k i ≤ u i) :
    innerProd q k ≤ boxUpperBound q l u := by
  sorry

/-- Exactness at `D = 1`: when every key lies in `[l 0, u 0]` and endpoints `l 0`, `u 0`
    are attained in the block `B`, `boxUpperBound` equals the exact block maximum
    (upper bound for all `j` AND attained with zero gap at some `j`). -/
theorem thm_A3_box_exact_at_dim1
    {b : ℕ} (q : Fin 1 → ℝ) (K : Fin b → Fin 1 → ℝ) (l u : Fin 1 → ℝ)
    (hl : ∀ j : Fin b, l 0 ≤ K j 0) (hu : ∀ j : Fin b, K j 0 ≤ u 0)
    (jl ju : Fin b) (hjl : K jl 0 = l 0) (hju : K ju 0 = u 0) :
    (∀ j : Fin b, innerProd q (K j) ≤ boxUpperBound q l u) ∧
    (∃ j : Fin b, innerProd q (K j) = boxUpperBound q l u) := by
  sorry

/-- Universal deterministic `ℓ₁ / ℓ₂` overestimation lower bound on ANY coordinate-wise
    box `[l, u]` with half-widths `(u_i - l_i)/2 ≥ r_min` and key distance `‖k - c‖₂ ≤ R`
    from box center `c_i = (u_i + l_i)/2`. -/
theorem thm_A4_box_sqrtD_obstruction
    {D : ℕ} (q k l u : Fin D → ℝ) (r_min R : ℝ)
    (hr_min : 0 ≤ r_min)
    (hr : ∀ i, r_min ≤ (u i - l i) / 2)
    (hk : l2Norm (fun i => k i - (u i + l i) / 2) ≤ R) :
    r_min * l1Norm q - R * l2Norm q ≤
      boxUpperBound q l u - innerProd q k := by
  sorry

/-- Exact cross-polytope tightness witness (`{k : ‖k‖₁ ≤ 1}` with vertices `{±e_m}`,
    tight bounding box `[-1, 1]^D`, flat unit query `q_i = 1/√D`):
      - `‖q‖₂ = 1`;
      - Every `k` with `‖k‖₁ ≤ 1` lies in `[-1, 1]^D`, satisfies `‖k‖₂ ≤ 1` (linking
        directly to Cauchy–Schwarz `≤ 1`), and has `⟨q, k⟩ ≤ 1/√D`;
      - `[-1, 1]^D` is the TIGHT bounding box: every coordinate endpoint `±1` is attained
        by the unit-`ℓ₁` vertex `signedBasis i (±1)`;
      - Exact attainment `⟨q, e_m⟩ = 1/√D`, while `U_box(q, -1, 1) = √D` (exact `√D`
        inflation over Cauchy–Schwarz and exact `D` over the true cross-polytope maximum). -/
theorem thm_A5_cross_polytope_exact_gap
    {D : ℕ} (hD : 0 < D) (m : Fin D) :
    l2Norm (flatUnitQuery D) = 1 ∧
    (∀ k : Fin D → ℝ, l1Norm k ≤ 1 →
      (∀ i : Fin D, -1 ≤ k i ∧ k i ≤ 1) ∧
      l2Norm k ≤ 1 ∧
      innerProd (flatUnitQuery D) k ≤ 1 / Real.sqrt (D : ℝ)) ∧
    (∀ i : Fin D,
      l1Norm (signedBasis i 1) = 1 ∧
      l1Norm (signedBasis i (-1)) = 1 ∧
      signedBasis i 1 i = 1 ∧
      signedBasis i (-1) i = -1) ∧
    innerProd (flatUnitQuery D) (signedBasis m 1) = 1 / Real.sqrt (D : ℝ) ∧
    boxUpperBound (flatUnitQuery D) (fun _ => -1) (fun _ => 1) = Real.sqrt (D : ℝ) := by
  sorry

/-! ### Group B: Hardware Texture `filter::linear` RoPE Certificate (`fs-t2z1`) -/

/-- Exact trigonometric unit-circle chord contraction identity & `[cos²(h/2), 1]` bounds. -/
theorem thm_B1_unit_circle_chord_identity
    (x h α : ℝ) :
    unitCircleChordNormSq x h α = 1 - 4 * α * (1 - α) * (Real.sin (h / 2)) ^ 2 ∧
    (0 ≤ α → α ≤ 1 →
      (Real.cos (h / 2)) ^ 2 ≤ unitCircleChordNormSq x h α ∧
      unitCircleChordNormSq x h α ≤ 1) := by
  sorry

/-- Exact 3-term hardware `filter::linear` + `b`-bit weight quantization + texel storage
    error bound derived from `C²` regularity (`|f'| ≤ M1`, `|f''| ≤ M2`).
    Scope note: `linearInterp` is evaluated in exact `ℝ`; GPU blend/FMA output rounding is
    outside this theorem's formal boundary. -/
theorem thm_B2_hardware_linear_lut_error_bound
    (f f' f'' : ℝ → ℝ) (x0 h α αHat f0Tilde f1Tilde M1 M2 δα εs : ℝ)
    (hh : 0 ≤ h) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hαHat0 : 0 ≤ αHat) (hαHat1 : αHat ≤ 1)
    (hαErr : |αHat - α| ≤ δα)
    (hf' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f (f' t) t)
    (hf'' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f' (f'' t) t)
    (hb1 : ∀ t ∈ Set.Icc x0 (x0 + h), |f' t| ≤ M1)
    (hb2 : ∀ t ∈ Set.Icc x0 (x0 + h), |f'' t| ≤ M2)
    (hs0 : |f0Tilde - f x0| ≤ εs)
    (hs1 : |f1Tilde - f (x0 + h)| ≤ εs) :
    |linearInterp αHat f0Tilde f1Tilde - f (x0 + α * h)| ≤
      M2 * h ^ 2 / 8 + M1 * h * δα + εs := by
  sorry

/-- Concrete `N = 256` (`1 KiB` `half2` texture, round-to-nearest `b = 8` Apple GPU linear
    weight bits `δα = 1/512`, conservative FP16 storage `ε_s = 2⁻¹¹ ≥ 2⁻¹²`) RoPE worst-case
    certificate: strictly `< 6.2 × 10⁻⁴ < 2⁻¹⁰` across all real `(x0, α)`.
    Hardware Scope Card: `linearInterp` is exact in `ℝ`; GPU `half2` blend output rounding
    (≤ `2⁻¹² ≈ 2.44e-4` on `[-1, 1]`), periodic `mod 256` wrap-around / FP32 phase-reduction
    error at large `θ`, and Metal `(i + 0.5)/N` half-texel UV centering are outside formal scope. -/
theorem thm_B3_rope_n256_certificate
    (x0 α αHat c0Tilde c1Tilde s0Tilde s1Tilde : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hαHat0 : 0 ≤ αHat) (hαHat1 : αHat ≤ 1)
    (hαErr : |αHat - α| ≤ (1 : ℝ) / 512)
    (hc0 : |c0Tilde - Real.cos x0| ≤ (1 : ℝ) / 2048)
    (hc1 : |c1Tilde - Real.cos (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048)
    (hs0 : |s0Tilde - Real.sin x0| ≤ (1 : ℝ) / 2048)
    (hs1 : |s1Tilde - Real.sin (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048) :
    |linearInterp αHat c0Tilde c1Tilde - Real.cos (x0 + α * (2 * Real.pi / 256))| < (62 : ℝ) / 100000 ∧
    |linearInterp αHat s0Tilde s1Tilde - Real.sin (x0 + α * (2 * Real.pi / 256))| < (62 : ℝ) / 100000 := by
  sorry

/-! ### Group C: `AVE` `16×16` `SKIP` Local-vs-Global Attention Perturbation (`fs-82ts`) -/

/-- Exact total-variation bound `∑_j |a'_j - a_j| ≤ 2 max(α, α')` whenever unchanged
    (`isChg j = false`) tokens keep identical logits `z'_j = z_j`. -/
theorem thm_C1_global_softmax_tv_bound
    {P : ℕ} (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ)
    (hUnchg : ∀ j, isChg j = false → z' j = z j) :
    ∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j| ≤
      2 * max (changedMass isChg z) (changedMass isChg z') := by
  sorry

/-- Exact logistic mass amplification bound under `|z'_j - z_j| ≤ Δz` on changed tokens,
    plus exact attainment when `z'_j = z_j + Δz` for all changed tokens. -/
theorem thm_C2_logistic_mass_amplification
    {P : ℕ} (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ) (Δz : ℝ)
    (hΔz : 0 ≤ Δz)
    (hUnchg : ∀ j, isChg j = false → z' j = z j)
    (hChg : ∀ j, isChg j = true → |z' j - z j| ≤ Δz) :
    changedMass isChg z' ≤ logisticMassUB (changedMass isChg z) Δz ∧
    ((∀ j, isChg j = true → z' j = z j + Δz) →
      changedMass isChg z' = logisticMassUB (changedMass isChg z) Δz) := by
  sorry

/-- Full global self-attention output perturbation bound in any real normed vector space `E`,
    collapsing identically to `0` on local-window layers with zero changed tokens (`isChg = false`). -/
theorem thm_C3_global_attn_output_perturbation
    {P : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ) (V V' : Fin P → E)
    (Δz M_V Δ_V : ℝ)
    (hΔz : 0 ≤ Δz) (hMV : 0 ≤ M_V) (hΔV : 0 ≤ Δ_V)
    (hUnchgZ : ∀ j, isChg j = false → z' j = z j)
    (hChgZ : ∀ j, isChg j = true → |z' j - z j| ≤ Δz)
    (hUnchgV : ∀ j, isChg j = false → V' j = V j)
    (hNormV : ∀ j, ‖V j‖ ≤ M_V)
    (hDiffV : ∀ j, isChg j = true → ‖V' j - V j‖ ≤ Δ_V) :
    ‖attnOut z' V' - attnOut z V‖ ≤
      (2 * M_V + Δ_V) * logisticMassUB (changedMass isChg z) Δz ∧
    ((∀ j, isChg j = false) → attnOut z' V' = attnOut z V) := by
  sorry

/-- Exact global-sink catastrophe witness proving that `thm_C3`'s `O(1)` drift is genuinely
    attained (NOT a loose upper bound):
      (1) For any `P ≥ 2` tokens where only token `0` changes (`z' 0 = z 0 + Δz`, value flips
          from `v` to `-v`), the exact attention output drift is
          `‖attnOut z' V' - attnOut z V‖ = 2 * logisticMassUB (changedMass isChg z) Δz * ‖v‖`,
          achieving `Θ(‖v‖)` drift independent of `P` even as `1/P → 0`.
      (2) Concrete numerical catastrophe: a `0.1%` changed token (`α = 1/1000`) with logit
          surge `Δz = 10` captures strictly `> 95%` of global attention mass. -/
theorem thm_C4_global_sink_catastrophe_witness
    {P : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hP : 2 ≤ P) (z : Fin P → ℝ) (Δz : ℝ) (hΔz : 0 ≤ Δz) (v : E) :
    ‖attnOut (sinkLogits z Δz) (sinkVal' P v) - attnOut z (sinkVal P v)‖ =
      2 * logisticMassUB (changedMass (sinkIsChg P) z) Δz * ‖v‖ ∧
    logisticMassUB ((1 : ℝ) / 1000) 10 > (95 : ℝ) / 100 := by
  sorry

/-! ### Group D: Exact Pairwise `2δ` Margin & Top-`k` Shortlist Containment (`fs-ig7q`) -/

/-- Exact necessary and sufficient `2δ` pairwise ordering margin across all three regimes:
      (1) `s_i - s_j > 2δ` guarantees strict ordering `sHat_i > sHat_j`;
      (2) `s_i - s_j ≤ 2δ` admits a worst-case tie or reversal `sHat_j ≥ sHat_i`;
      (3) `s_i - s_j < 2δ` admits a strict adversarial inversion `sHat_j > sHat_i`. -/
theorem thm_D1_margin_invariance_iff
    (s_i s_j δ : ℝ) (hδ : 0 ≤ δ) :
    (s_i - s_j > 2 * δ →
      ∀ sHat_i sHat_j : ℝ, |sHat_i - s_i| ≤ δ → |sHat_j - s_j| ≤ δ → sHat_i > sHat_j) ∧
    (s_i - s_j ≤ 2 * δ →
      ∃ sHat_i sHat_j : ℝ, |sHat_i - s_i| ≤ δ ∧ |sHat_j - s_j| ≤ δ ∧ sHat_j ≥ sHat_i) ∧
    (s_i - s_j < 2 * δ →
      ∃ sHat_i sHat_j : ℝ, |sHat_i - s_i| ≤ δ ∧ |sHat_j - s_j| ≤ δ ∧ sHat_j > sHat_i) := by
  sorry

/-- Exact finite-set top-`k` order-statistic stability and inclusive shortlist containment:
    For any finite candidate set `Fin N`, cutoff `k`, and uniform error bound `δ ≥ 0`:
      (1) `|sHat j - s j| ≤ δ` for all `j` implies `|sHat_k - s_k| ≤ δ` for the `k`-th
          order statistics characterized by `isKthScore`.
      (2) Every true top-`k` item (`s i ≥ s_k`) survives the inclusive shortlist boundary
          `sHat i ≥ sHat_k - 2 * δ` (guaranteeing 100% Recall@`k`).
      (3) Sharp necessity with UNIQUE true top-`k` set (`isUniqueKthScore s k s_k`, zero ties
          at cutoff so dropping `i` forces genuine Recall@`k` ≤ `(k-1)/k < 1`): when `1 ≤ k < N`,
          for ANY tighter margin `τ < 2 * δ`, there exist `s, sHat : Fin N → ℝ` within `δ` and a
          unique true top-`k` item `i` missed by `sHat_k - τ`. -/
theorem thm_D2_topk_shortlist_containment
    {N : ℕ} (k : ℕ) (δ : ℝ) (hδ : 0 ≤ δ) :
    (∀ (s sHat : Fin N → ℝ) (s_k sHat_k : ℝ),
      (∀ j : Fin N, |sHat j - s j| ≤ δ) →
      isKthScore s k s_k → isKthScore sHat k sHat_k →
      |sHat_k - s_k| ≤ δ ∧
      (∀ i : Fin N, s_k ≤ s i → sHat_k - 2 * δ ≤ sHat i)) ∧
    (1 ≤ k → k < N → ∀ τ : ℝ, τ < 2 * δ →
      ∃ (s sHat : Fin N → ℝ) (s_k sHat_k : ℝ) (i : Fin N),
        (∀ j : Fin N, |sHat j - s j| ≤ δ) ∧
        isUniqueKthScore s k s_k ∧ isKthScore sHat k sHat_k ∧
        s_k ≤ s i ∧ sHat i < sHat_k - τ) := by
  sorry

end AppleHijack
