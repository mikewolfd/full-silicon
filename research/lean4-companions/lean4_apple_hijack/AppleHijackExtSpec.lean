/-
  AppleHijackExtSpec.lean
  =======================
  Frozen theorem signatures for Groups E, F, G, H (11 theorems extending the
  14-theorem Groups A–D suite in `AppleHijackSpec.lean` to 25 theorems total).

  Matches `AppleHijackExtProofs.lean` declaration-for-declaration up to `:=`.
-/

import AppleHijackExtDefs

open scoped BigOperators

namespace AppleHijack

/-! ### Group E: Hardware RT Inflated-AABB Straddle, Allen Intervals, & Paraboloid-Dual VQ (`fs-rmzy`) -/

/-- Soundness & 0-FN/0-FP exactness of the normalized `[0,1]³` inflated-AABB diagonal-straddle
    RT protocol under arbitrary bounded slab perturbation `|t̃ - t| ≤ ε_fp · √3` whenever
    `0 ≤ ε_fp < ε_b`, PLUS:
      - an un-inflated (`ε_b = 0`) mixed-corner failure witness explaining the live `44.2%`
        mixed-corner FN trap;
      - an `OutsideHalo` raw-FP witness proving the exact post-hit `inBox3` filter is strictly
        necessary.
    Hardware Scope Card: models exact real ray endpoints `t_min = 0`, `t_max = 2 * ε_r`
    (FP32 rounding of `2e-5` is `< 1e-12 ≪ ε_r`) under FP64→FP32 `[0,1]³` box normalization
    where hardware reciprocal-slab perturbation satisfies `ε_fp < ε_b`. -/
theorem thm_E1_rt_inflated_straddle_sound_and_exact
    (p lo hi : Fin 3 → ℝ) (ε_r ε_b ε_fp : ℝ)
    (hεr : 0 < ε_r) (hεfp : 0 ≤ ε_fp) (hεb : ε_fp < ε_b) :
    -- (1) Exact geometric grounding of `diagRayPoint`, `slabTLo`, and `slabTHi`
    (diagRayPoint p ε_r ε_r = p ∧
      ∀ i : Fin 3,
        diagRayPoint p ε_r (slabTLo p lo ε_r ε_b i) i = lo i - ε_b ∧
        diagRayPoint p ε_r (slabTHi p hi ε_r ε_b i) i = hi i + ε_b) ∧
    -- (2) Exact 0-FN strict interior hit under any perturbed hardware slab bounds within `± ε_fp * √3`
    (inBox3 p lo hi →
      ∀ tLoHat tHiHat : Fin 3 → ℝ,
        (∀ i : Fin 3, |tLoHat i - slabTLo p lo ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) →
        (∀ i : Fin 3, |tHiHat i - slabTHi p hi ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) →
        slabStrictHit tLoHat tHiHat ε_r) ∧
    -- (3) Exact 0-FN / 0-FP post-hit equivalence for ANY box & perturbed candidate hit
    (∀ tLoHat tHiHat : Fin 3 → ℝ,
      (∀ i : Fin 3, |tLoHat i - slabTLo p lo ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) →
      (∀ i : Fin 3, |tHiHat i - slabTHi p hi ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) →
      ((slabHit tLoHat tHiHat ε_r ∧ inBox3 p lo hi) ↔ inBox3 p lo hi)) ∧
    -- (4) Un-inflated (`ε_b = 0`) mixed-corner fragility witness: for any `δ > 0`, a non-degenerate
    --     box and mixed-boundary corner `pm` in the box admit a `δ`-perturbed slab that misses.
    (∀ δ : ℝ, 0 < δ →
      ∃ (pm lom him tLoHat tHiHat : Fin 3 → ℝ),
        inBox3 pm lom him ∧
        (∀ i : Fin 3, lom i < him i) ∧
        (∃ i j : Fin 3, pm i = lom i ∧ pm j = him j) ∧
        (∀ i : Fin 3, |tLoHat i - slabTLo pm lom ε_r 0 i| ≤ δ) ∧
        (∀ i : Fin 3, |tHiHat i - slabTHi pm him ε_r 0 i| ≤ δ) ∧
        ¬ slabHit tLoHat tHiHat ε_r) ∧
    -- (5) Outside-halo raw-FP witness: for any non-empty box `[lo, hi]`, unfiltered `slabStrictHit`
    --     fires strictly outside `[lo, hi]`, certifying that the post-hit `inBox3` check is necessary.
    ((∀ i : Fin 3, lo i ≤ hi i) →
      ∃ p_out : Fin 3 → ℝ,
        ¬ inBox3 p_out lo hi ∧
        slabStrictHit (slabTLo p_out lo ε_r ε_b) (slabTHi p_out hi ε_r ε_b) ε_r) := by
  sorry

/-- Exact Allen interval-overlap to 3D AABB membership equivalence (`↔`) and box well-formedness:
    for any intervals `[a, b]` and `[q_lo, q_hi]` inside `[M_lo, M_hi]`, the encoded AABB
    `[M_lo, b] × [a, M_hi]` is well-formed (`M_lo ≤ b ∧ a ≤ M_hi`) and non-empty interval
    overlap plus attribute range membership is equivalent to `(q_lo, q_hi, attr)` belonging to
    `[M_lo, b] × [a, M_hi] × [c_lo, c_hi]`. -/
theorem thm_E2_allen_interval_aabb_bijection
    (M_lo M_hi a b q_lo q_hi c_lo c_hi attr : ℝ)
    (haM : M_lo ≤ a) (hab : a ≤ b) (hbM : b ≤ M_hi)
    (hqM : M_lo ≤ q_lo) (hq : q_lo ≤ q_hi) (hqM' : q_hi ≤ M_hi) :
    (M_lo ≤ b ∧ a ≤ M_hi) ∧
    (((∃ x : ℝ, a ≤ x ∧ x ≤ b ∧ q_lo ≤ x ∧ x ≤ q_hi) ∧ (c_lo ≤ attr ∧ attr ≤ c_hi)) ↔
      inBox3 (fun i => match i with | 0 => q_lo | 1 => q_hi | 2 => attr)
             (fun i => match i with | 0 => M_lo | 1 => a    | 2 => c_lo)
             (fun i => match i with | 0 => b    | 1 => M_hi | 2 => c_hi)) := by
  sorry

/-- Exact Paraboloid-Dual weighted Voronoi / rate-distortion VQ equivalence:
    `rdDist x c_k (λ R_k) = ‖x‖₂² + dualPlane x c_k (λ R_k)`, so minimizing weighted squared
    distortion over a codebook `{c_k}` is identically equivalent to finding the minimum `z`-height
    (first vertical `+z` ray intersection) on the concave lower-envelope (convex hypograph, dual to
    the lower convex hull) of affine tangent planes. Note: `D = 2` lifts directly to a 3D Metal RT
    triangle mesh `(x_0, x_1, z) ∈ ℝ³`; `D = 3` lifts to a 4D polytope in `ℝ⁴`. -/
theorem thm_E3_paraboloid_dual_voronoi_equivalence
    {D K : ℕ} (x : Fin D → ℝ) (c : Fin K → (Fin D → ℝ)) (R : Fin K → ℝ) (lam : ℝ) :
    (∀ k : Fin K, rdDist x (c k) (lam * R k) = l2NormSq x + dualPlane x (c k) (lam * R k)) ∧
    (∀ i j : Fin K,
      rdDist x (c i) (lam * R i) ≤ rdDist x (c j) (lam * R j) ↔
      dualPlane x (c i) (lam * R i) ≤ dualPlane x (c j) (lam * R j)) ∧
    (∀ kStar : Fin K,
      (∀ k : Fin K, rdDist x (c kStar) (lam * R kStar) ≤ rdDist x (c k) (lam * R k)) ↔
      (∀ k : Fin K, dualPlane x (c kStar) (lam * R kStar) ≤ dualPlane x (c k) (lam * R k))) := by
  sorry

/-! ### Group F: Exact Bit-Packed NEON `despeckle_8nbr` & `CC4_bool_xor` (`fs-z8il`) -/

/-- Exact bit-for-bit equivalence of the byte-packed NEON shift-OR `despeckle_8nbr` step and
    the 2D scalar 8-neighbor despeckle oracle unconditionally across ALL dimensions `H, W : ℕ`,
    ALL rows `y : ℕ`, ALL bytes `bx : ℕ`, and ALL bit lanes `b : Fin 8`. -/
theorem thm_F1_bitpacked_despeckle_exact
    (img : ℕ → ℕ → Bool) (H W y bx : ℕ) (b : Fin 8) :
    (despecklePackedByte img H W y bx).getLsbD b.1 =
      despeckleScalar img H W y (bx * 8 + b.1) := by
  sorry

/-- Exact equivalence of the repaired bit-packed NEON + masked-tail `CC4_bool_xor` counter
    (`neonVecEnd W`) and the 2D scalar `CC4_bool_xor` oracle for EVERY `H ≥ 1`, `W ≥ 1`, and
    arbitrary binary image `cln` (both `packByte` and the scalar oracles ignore coordinates
    outside `[0, H) × [0, W)`). -/
theorem thm_F2_bitpacked_cc4_vec_tail_exact
    (cln : ℕ → ℕ → Bool) (H W : ℕ) (hH : 1 ≤ H) (hW : 1 ≤ W) :
    packedCC4WithVecEnd cln H W (neonVecEnd W) =
      (scalarInk cln H W, scalarH cln H W + scalarV cln H W,
       scalarD1 cln H W + scalarD2 cln H W) := by
  sorry

/-- Exact Stage-1-despeckle-reachable counterexample certifying the Round-1 BLOCKER bug in legacy
    `buggyVecEnd W = (rb / 16) * 16`: at `W = 125, H = 2` (`rb = 16, buggyVecEnd = 16`), the
    2-pixel right-border pair `bugW125Img` (`(1, 123)` & `(1, 124)`) is an exact fixed point of
    Stage-1 `despeckleScalar`, yet causes `packedCC4WithVecEnd` under `buggyVecEnd` to strictly
    overcount `dg` by `+1` (`4` vs exact `3`), while `neonVecEnd 125 = 0` matches exact `3`. -/
theorem thm_F3_unrepaired_vec_end_counterexample :
    (∀ y x : ℕ, despeckleScalar bugW125Img 2 125 y x = bugW125Img y x) ∧
    (scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125 = 3) ∧
    (packedCC4WithVecEnd bugW125Img 2 125 (buggyVecEnd 125)).2.2 =
      (scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125) + 1 ∧
    (packedCC4WithVecEnd bugW125Img 2 125 (neonVecEnd 125)).2.2 =
      (scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125) := by
  sorry

/-! ### Group G: Full W8 + Binary16/FTZ ANE Dot-Product Bound & Refutation of `√D · 2⁻¹⁰` (`fs-ig7q`) -/

/-- Sound deterministic W8 + binary16 normal-product + FP16-FTZ + accumulator ANE dot-product error
    bound: for any query `‖q‖₂ ≤ 1`, quantized centroid `‖ĉ‖₂ ≤ M_c` with W8 error `‖c - ĉ‖₂ ≤ δ_w8`,
    per-term product error `|pHat i - q i * ĉ i| ≤ ε_rel * |q i * ĉ i| + ε_ftz` (with `ε_rel ≥ 0`),
    and finite-precision accumulation error `|sHat - ∑ i, pHat i| ≤ δ_acc`, total score error is
    bounded by `δ_w8 + ε_rel * M_c + D * ε_ftz + δ_acc`.
    Hardware Scope Card:
      - Setting `ε_rel = 0, δ_acc = 0` recovers the exact pure-FTZ bound `δ_w8 + D * 2⁻¹⁴`
        (exact FP16×FP16→FP32 normal products with subnormal FTZ and exact `ℝ` summation).
      - Setting `ε_rel = 2⁻¹¹` captures binary16 normal-product half-ULP rounding (`≤ 2⁻¹¹ ‖q‖₂‖ĉ‖₂`),
        and `δ_acc` captures FP16/FP32 accumulator rounding.
      - Any FP32→FP16 query cast error `‖q - q̂‖₂` sits outside `hq` and folds linearly into `δ_w8`
        (via Cauchy–Schwarz `‖q - q̂‖₂ ‖c‖₂`). -/
theorem thm_G1_ane_w8_ftz_error_bound
    {D : ℕ} (q c cHat pHat : Fin D → ℝ) (sHat M_c δ_w8 ε_rel ε_ftz δ_acc : ℝ)
    (hq : l2Norm q ≤ 1)
    (hcHat : l2Norm cHat ≤ M_c)
    (hrel : 0 ≤ ε_rel)
    (hw8 : l2Norm (fun i => c i - cHat i) ≤ δ_w8)
    (hftz : ∀ i : Fin D, |pHat i - q i * cHat i| ≤ ε_rel * |q i * cHat i| + ε_ftz)
    (hacc : |sHat - ∑ i : Fin D, pHat i| ≤ δ_acc) :
    |sHat - innerProd q c| ≤ δ_w8 + ε_rel * M_c + (D : ℝ) * ε_ftz + δ_acc := by
  sorry

/-- End-to-end composition of `thm_G1` with Group D `thm_D2_topk_shortlist_containment`:
    under W8 centroid error `≤ δ_w8`, quantized norm `‖ĉ_j‖₂ ≤ M_c`, binary16 normal-product
    relative error `ε_rel ≥ 0`, binary16 subnormal FTZ `fp16MinNormal = 2⁻¹⁴`, and accumulator
    error `≤ δ_acc`, EVERY true top-`k` centroid survives the inclusive shortlist boundary
    `sHat_k - 2 * (δ_w8 + ε_rel * M_c + D / 16384 + δ_acc)`.
    Hardware Scope Card: inherits `thm_G1`'s exact scope (`ε_rel = 0, δ_acc = 0` for pure-FTZ
    exact-sum ANE model; nonzero `ε_rel, δ_acc` for full binary16 normal-multiply & accumulation
    rounding; any FP32→FP16 query cast error folds linearly into `δ_w8`). -/
theorem thm_G2_ane_w8_ftz_end_to_end_recall
    {N D : ℕ} (k : ℕ) (q : Fin D → ℝ) (C CHat pHat : Fin N → (Fin D → ℝ))
    (sHat : Fin N → ℝ) (M_c δ_w8 ε_rel δ_acc s_k sHat_k : ℝ)
    (hMc : 0 ≤ M_c) (hδ : 0 ≤ δ_w8) (hrel : 0 ≤ ε_rel) (hacc_nn : 0 ≤ δ_acc)
    (hq : l2Norm q ≤ 1)
    (hcHat : ∀ j : Fin N, l2Norm (CHat j) ≤ M_c)
    (hw8 : ∀ j : Fin N, l2Norm (fun i => C j i - CHat j i) ≤ δ_w8)
    (hftz : ∀ j : Fin N, ∀ i : Fin D,
      |pHat j i - q i * CHat j i| ≤ ε_rel * |q i * CHat j i| + fp16MinNormal)
    (hacc : ∀ j : Fin N, |sHat j - ∑ i : Fin D, pHat j i| ≤ δ_acc)
    (hsk : isKthScore (fun j => innerProd q (C j)) k s_k)
    (hsHatk : isKthScore sHat k sHat_k) :
    ∀ i : Fin N,
      s_k ≤ innerProd q (C i) →
      sHat_k - 2 * (δ_w8 + ε_rel * M_c + (D : ℝ) * fp16MinNormal + δ_acc) ≤ sHat i := by
  sorry

/-- Exact unit-vector FTZ counterexample at `D = 512` refuting the naive `√D · 2⁻¹⁰` ANE error
    claim EVEN WITH ZERO weight quantization error (`cHat = c`) and exact summation: there exist
    exact unit vectors `q, c : Fin 512 → ℝ` with `511` products strictly inside `(0, 2⁻¹⁴)` that
    flush to `0` under `ftzFlushProd`, creating total error strictly exceeding `√512 / 1024`. -/
theorem thm_G3_refute_naive_sqrtD_2m10_ftz_witness :
    ∃ (q c : Fin 512 → ℝ),
      l2Norm q = 1 ∧
      l2Norm c = 1 ∧
      (∀ i : Fin 512, |ftzFlushProd q c i - q i * c i| ≤ fp16MinNormal) ∧
      Real.sqrt (512 : ℝ) / 1024 < |(∑ i : Fin 512, ftzFlushProd q c i) - innerProd q c| := by
  sorry

/-! ### Group H: High-`D` Linear Projection / "3D Shadow" Obstruction & Multi-3D BVH Bloat (`fs-rmzy`) -/

/-- Universal rank obstruction on linear 3D projections / "3D shadows":
    for EVERY dimension `D ≥ 4` and EVERY linear map `P : (Fin D → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)`,
    there exist unit vectors `q, k_pos, k_neg` such that `k_pos` and `k_neg` cast the exact
    SAME 3D projection (`P k_pos = P k_neg`) yet have maximally opposite inner products
    (`⟨q, k_pos⟩ = 1` vs `⟨q, k_neg⟩ = -1`). -/
theorem thm_H1_linear_3d_projection_blind_spot
    {D : ℕ} (hD : 4 ≤ D) (P : (Fin D → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)) :
    ∃ (q k_pos k_neg : Fin D → ℝ),
      l2Norm q = 1 ∧
      l2Norm k_pos = 1 ∧
      l2Norm k_neg = 1 ∧
      P k_pos = P k_neg ∧
      innerProd q k_pos = 1 ∧
      innerProd q k_neg = -1 := by
  sorry

/-- Injectivity-derived multi-3D BVH (JUNO-style) memory bloat lower bound:
    (1) Any lossless (injective) linear map `P : ℝ^D →ₗ[ℝ] (Fin m → ℝ³)` into `m` 3D BVH spaces
        MUST satisfy `D ≤ 3 * m` (structurally unifying `thm_H1` and `thm_H2`).
    (2) Under `D ≤ 3 * m` and hardware footprint `B_box ≥ 0` bytes/3D-box, total storage costs at
        least `(B_box / 3) * D` bytes/vector; at live Apple9/Apple10 `B_box ≥ 80` bytes/box
        (`80.0 B` M5, `90.4 B` M4 Pro), this strictly exceeds `100×` a `2`-bit/dim `.vpack` raw
        payload (`D / 4` bytes/vector) for every `D ≥ 1`. -/
theorem thm_H2_juno_multi3d_bvh_memory_lower_bound
    (D m : ℕ) (B_box : ℝ) (hB : 0 ≤ B_box) :
    (∀ P : (Fin D → ℝ) →ₗ[ℝ] (Fin m → Fin 3 → ℝ), Function.Injective P → D ≤ 3 * m) ∧
    (D ≤ 3 * m →
      (B_box / 3) * (D : ℝ) ≤ (m : ℝ) * B_box ∧
      (1 ≤ D → 80 ≤ B_box → 100 * ((D : ℝ) / 4) < (m : ℝ) * B_box)) := by
  sorry

end AppleHijack
