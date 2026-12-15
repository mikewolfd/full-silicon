import Wave3GapsPureDefs

/-!
# Wave3GapsPureSpec

Frozen challenge theorem signatures (32 theorems across Groups 1–11, 100% Pure-`Init`, ZERO Mathlib)
covering all 10 theorem groups of `fs-7pa9` (Parts A & B) plus the 3 Wave-3 `/steal` theorem-boundary
lemmas (`L1`–`L3`).

Matches `Wave3GapsPureProofs.lean` declaration-for-declaration up to `:=`.
-/

open Wave3GapsPure

/-! ## Group 1 (`W3-2A + W3-2B`): Bit-Weaving `PrefixCode b_hi*` & Adaptive Q4 Impossibility -/

/-- `G1.1` (`W3-2A`): Exact Cauchy-Schwarz prefix-pruning soundness with upward-rounded residual
    norm `r_hat` and FP32 slack `δ ≥ 0`, exact squared-rational `b_hi*` partition-wall iff, and
    concrete `fs-l7rs` operating-point certificate (`D_eff = 2048, c_64 = 75/16, γ = 32/5`). -/
theorem thm_g1_prefix_code_soundness_and_bhi_wall :
    (∀ {D : Nat} (x w w_hi : Fin D → Rat) (x_norm r_hat δ τ : Rat),
      0 ≤ x_norm → 0 ≤ r_hat → 0 ≤ δ →
      normSq x ≤ x_norm * x_norm →
      normSq (fun i => w i - w_hi i) ≤ r_hat * r_hat →
      dot x w_hi + (1 + δ) * x_norm * r_hat < τ →
      dot x w < τ) ∧
    (∀ (D_eff c_g γ : Rat) (b_hi : Nat),
      0 < D_eff → 0 < c_g → 0 < γ →
      (D_eff * ((c_g / (2 * pow2Rat b_hi)) * (c_g / (2 * pow2Rat b_hi))) < γ * γ ↔
        D_eff * (c_g * c_g) < 4 * (γ * γ) * rpow 4 b_hi)) ∧
    (let D_eff : Rat := 2048
     let c_64 : Rat := (75 : Rat) / 16
     let γ : Rat := (32 : Rat) / 5
     let lhs : Rat := D_eff * (c_64 * c_64)
     17 * (4 * (γ * γ) * rpow 4 2) < lhs ∧
     4 * (γ * γ) * rpow 4 4 < lhs ∧
     lhs < 4 * (γ * γ) * rpow 4 5) := by sorry

/-- `G1.2` (`W3-2A`): Binary-reflected Gray code preserves the exact `b_lo`-MSB prefix partition
    of straight binary (`0` worst-case residual span gain for every codebook), and contiguous
    MSB buckets strictly bound intra-bucket integer span by `2^b_lo - 1` (tightly attained). -/
theorem thm_g1_gray_code_prefix_invariance_and_diameter :
    (∀ (b_lo k1 k2 : Nat),
      (k1 >>> b_lo = k2 >>> b_lo) ↔ (grayEncode k1 >>> b_lo = grayEncode k2 >>> b_lo)) ∧
    (∀ (b_lo k1 k2 : Nat),
      k1 >>> b_lo = k2 >>> b_lo →
      rabs ((k1 : Rat) - (k2 : Rat)) ≤ ((2 ^ b_lo - 1 : Nat) : Rat)) ∧
    (∀ (b_lo : Nat),
      ∃ k1 k2 : Nat, k1 >>> b_lo = k2 >>> b_lo ∧
        rabs ((k1 : Rat) - (k2 : Rat)) = ((2 ^ b_lo - 1 : Nat) : Rat)) ∧
    (∀ (b_lo : Nat) (q : Nat → Rat) (B : Rat),
      (∀ k1 k2 : Nat, grayEncode k1 >>> b_lo = grayEncode k2 >>> b_lo → rabs (q k1 - q k2) ≤ B) ↔
      (∀ k1 k2 : Nat, k1 >>> b_lo = k2 >>> b_lo → rabs (q k1 - q k2) ≤ B)) := by sorry

/-- `G1.3` (`W3-2B`): Pure-`Init` finite rational AM-GM inequality and the exact adaptive
    column-ranked bit-budget lower bound: any schedule `b : Fin D → Nat` achieving residual
    energy `≤ E` must spend `4^(∑ b_j) ≥ (D / E)^D * ∏ v_j`. -/
theorem thm_g1_finite_am_gm_and_adaptive_column_bit_wall :
    (∀ {D : Nat} (a : Fin D → Rat),
      (∀ i, 0 ≤ a i) →
      rpow (D : Rat) D * prodFin a ≤ rpow (sumFin a) D) ∧
    (∀ {D : Nat} (v : Fin D → Rat) (b : Fin D → Nat) (E : Rat),
      0 < E → (∀ j, 0 < v j) →
      adaptiveResidualEnergy v b ≤ E →
      rpow (D : Rat) D * prodFin v ≤ rpow E D * rpow 4 (sumNatFin b)) := by sorry

/-- `G1.4` (`W3-2B`): Exact Bulk-Tail Lower Bound (`Bulk-LB`) sealing adaptive column-ranked `Q4`
    even if all non-bulk outlier columns incur zero error, plus an explicit 8-column `2.00 bpw`
    impossibility witness (`48^6 > 4^16`). -/
theorem thm_g1_q4_adaptive_bulk_lb_impossibility :
    (∀ {D : Nat} (S : Fin D → Bool) (v : Fin D → Rat) (b : Fin D → Nat) (v_bulk E : Rat),
      0 < v_bulk → 0 < E → (∀ j, 0 ≤ v j) →
      (∀ j, S j = true → v_bulk ≤ v j) →
      adaptiveResidualEnergy v b ≤ E →
      rpow ((countTrue S : Rat) * v_bulk) (countTrue S) ≤
        rpow E (countTrue S) * rpow 4 (sumNatFinMask S b)) ∧
    (∀ (b : Fin 8 → Nat),
      let v : Fin 8 → Rat := fun j => if j.val < 6 then 1 else 64
      sumNatFin b ≤ 16 →
      (1 : Rat) / 8 < adaptiveResidualEnergy v b) := by sorry

/-! ## Group 2 (`W3-11B + P9A-2`): 2D M-RoPE Sign-Inversion, `VarB1` Shear, Clamping & Hard-Nyquist -/

/-- `G2.1` (`W3-11B`): Exact 2D M-RoPE vertical phase sign-inversion law and exact 32nd-power
    rational certification of OvisOCR3's `α_crit = 2.60` (`13/5`) against `π/2 ∈ (15707/10000, 3927/2500)`. -/
theorem thm_g2_mrope_vertical_sign_inversion_alpha_crit :
    (∀ ω0 θ_crit α : Rat, 0 < ω0 → 0 < θ_crit →
      (θ_crit < ω0 * α ↔ θ_crit / ω0 < α)) ∧
    (rpow ((3927 : Rat) / 2500) 32 < rpow ((13 : Rat) / 5) 32 * ((1 : Rat) / (10 ^ 7 : Nat))) ∧
    (rpow ((129 : Rat) / 50) 32 * ((1 : Rat) / (10 ^ 7 : Nat)) < rpow ((15707 : Rat) / 10000) 32) ∧
    (∀ α : Rat, (13 : Rat) / 5 ≤ α →
      rpow ((3927 : Rat) / 2500) 32 < rpow α 32 * ((1 : Rat) / (10 ^ 7 : Nat))) := by sorry

/-- `G2.2` (`W3-11B`): Repaired `VarB1` horizontal column shear lower bound
    `Δw(u) ≥ min(g_w1, g_w2) + sep > 0` across all `u ∈ [0, 1]`, sharp attainment at `u = 1`,
    and fine-to-coarse negative control refuting the unrepaired `g_w1` bound. -/
theorem thm_g2_varb1_repaired_column_shear_and_naive_ce :
    (∀ g_h1 g_w1 g_w2 sep u : Rat,
      0 < g_h1 → 0 < g_w1 → 0 < g_w2 → 0 ≤ sep → 0 ≤ u → u ≤ 1 →
      rmin g_w1 g_w2 + sep ≤ varB1Shear g_h1 g_w1 g_w2 sep u ∧
      0 < varB1Shear g_h1 g_w1 g_w2 sep u) ∧
    (∀ g_h1 g_w1 g_w2 sep : Rat,
      g_h1 ≤ g_w1 → g_w2 < g_w1 →
      varB1Shear g_h1 g_w1 g_w2 sep 1 = rmin g_w1 g_w2 + sep ∧
      varB1Shear g_h1 g_w1 g_w2 sep 1 < g_w1 + sep) ∧
    (varB1Shear 10 20 8 0 1 = 8 ∧ varB1Shear 10 20 8 0 1 < 20) := by sorry

/-- `G2.3` (`W3-11B`): Geometric M-RoPE frequency-clamping curvature catch-22: clamping the top `m`
    channels out of `M` leaves curvature fraction `< q^m`, collapsing OvisOCR3 vertical curvature
    by `> 20×` (`m = 1`), `> 417×` (`> 99.76%` loss, `m = 2`), and `> 160,000×` (`m = 4`). -/
theorem thm_g2_mrope_clamping_curvature_catch22 :
    (∀ (q : Rat) (n : Nat), (1 - q) * geomSum q n = 1 - rpow q n) ∧
    (∀ (q : Rat) (M m : Nat),
      0 < q → q < 1 → 0 < m → m < M →
      0 < clampedCurvatureFrac q M m ∧
      clampedCurvatureFrac q M m < rpow q m ∧
      (1 : Rat) / rpow q m < (1 : Rat) / clampedCurvatureFrac q M m) ∧
    (rpow 20 16 < (10 ^ 21 : Nat) ∧ rpow 421 8 < (10 ^ 21 : Nat)) ∧
    (∀ q : Rat, 0 < q → q ≤ (1 : Rat) / 20 → q * q ≤ (1 : Rat) / 421 →
      clampedCurvatureFrac q 11 1 < (1 : Rat) / 20 ∧
      clampedCurvatureFrac q 11 2 < (1 : Rat) / 417 ∧
      (9976 : Rat) / 10000 < 1 - clampedCurvatureFrac q 11 2 ∧
      clampedCurvatureFrac q 11 4 < (1 : Rat) / 160000) := by sorry

/-- `G2.4` (`P9A-2`): General Hard-Nyquist step-utility obstruction vs smooth inverse-height KKT
    spatial water-filling (`fs-b8d6`): binary snapping strictly dominates interior scales, smooth
    equal-legibility collapses to exact `0` utility under budget deficit, and a 2-band math-vs-ticks
    witness exhibits `0` smooth utility vs `100%` discrete math recovery. -/
theorem thm_g2_hard_nyquist_step_utility_vs_smooth_kkt :
    (∀ v h h_nyq s_min s : Rat,
      0 < h → 0 < h_nyq → 0 < s_min → s_min ≤ s → s_min ≤ h_nyq / h →
      hardNyquistUtil v h h_nyq (snapNyquistScale h h_nyq s_min s) = hardNyquistUtil v h h_nyq s ∧
      snapNyquistScale h h_nyq s_min s ≤ s ∧
      ((s_min < s ∧ s * h < h_nyq) ∨ h_nyq < s * h →
        snapNyquistScale h h_nyq s_min s < s)) ∧
    (∀ {K : Nat} (A v h : Fin K → Rat) (h_nyq P_max c : Rat),
      0 < h_nyq → 0 < P_max → 0 ≤ c →
      (∀ k, 0 < A k ∧ 0 < v k ∧ 0 < h k) →
      let s_smooth : Fin K → Rat := fun k => c / h k
      totalPixelCost A s_smooth = P_max →
      P_max < totalPixelCost A (fun k => h_nyq / h k) →
      totalHardNyquistUtil v h h_nyq s_smooth = 0) ∧
    (let A : Fin 2 → Rat := fun k => if k.val = 0 then 4 else 3
     let v : Fin 2 → Rat := fun k => if k.val = 0 then 100 else 1
     let h : Fin 2 → Rat := fun k => if k.val = 0 then 2 else 1
     let h_nyq : Rat := 2
     let P_max : Rat := 4
     let s_smooth : Fin 2 → Rat := fun k => (1 : Rat) / h k
     let s_disc : Fin 2 → Rat := fun k => if k.val = 0 then 1 else 0
     totalPixelCost A s_smooth = P_max ∧
     totalHardNyquistUtil v h h_nyq s_smooth = 0 ∧
     totalPixelCost A s_disc = P_max ∧
     totalHardNyquistUtil v h h_nyq s_disc = 100) := by sorry

/-! ## Group 3 (`W3-5A`): Top-`K` Superlevel Closure Trie & Distinct-Sibling Guard -/

/-- `G3.1` (`W3-5A`): Superlevel closure of path-monotone tries and unconstrained Top-`K` global
    optimality of greedy prefix selection (refuting need for `O(|V| K^2)` Tree Knapsack DP). -/
theorem thm_g3_top_k_superlevel_closure_and_greedy_opt :
    (∀ {N : Nat} (parent : Fin N → Option (Fin N)) (q : Fin N → Rat) (τ : Rat),
      (∀ u p, parent u = some p → q u ≤ q p) →
      IsPrefixClosed parent (superlevelGe q τ) ∧
      IsPrefixClosed parent (superlevelGt q τ)) ∧
    (∀ {N K : Nat} (parent : Fin N → Option (Fin N)) (q : Fin N → Rat)
      (ord rank : Fin N → Fin N),
      (∀ i, rank (ord i) = i) →
      (∀ u, ord (rank u) = u) →
      (∀ i j : Fin N, i.val ≤ j.val → q (ord j) ≤ q (ord i)) →
      (∀ u p : Fin N, parent u = some p → (rank p).val < (rank u).val) →
      K ≤ N →
      IsPrefixClosed parent (topKMask rank K) ∧
      countTrue (topKMask rank K) = K ∧
      (∀ S : Fin N → Bool, countTrue S = K →
        subsetReward q S ≤ subsetReward q (topKMask rank K))) := by sorry

/-- `G3.2` (`W3-5A`): Distinct-sibling path injectivity bounds matched nodes at every depth `d`
    by `≤ 1` (ensuring exact expected-length additivity), whereas duplicate siblings break both
    the depth-1 probability cap and exact expectation (`6/5 > 1`). -/
theorem thm_g3_distinct_sibling_guard_and_duplicate_ce :
    (∀ {N : Nat} (path : Fin N → List Nat) (d : Nat) (ω : List Nat),
      (∀ u v : Fin N, (path u).length = d → (path v).length = d → path u = path v → u = v) →
      countTrue (fun u => decide ((path u).length = d) && pathMatches ω (path u)) ≤ 1) ∧
    (let pathDup : Fin 2 → List Nat := fun _ => [7]
     let qDup : Fin 2 → Rat := fun _ => (3 : Rat) / 5
     countTrue (fun u : Fin 2 => decide ((pathDup u).length = 1) && pathMatches [7] (pathDup u)) = 2 ∧
     (1 : Rat) < sumFin qDup) := by sorry

/-- `G3.3` (`W3-5A`): Undiscounted Dinkelbach stopping numerator guard (`fs-g2w7`): depth discount
    `γ ∈ (0, 1)` strictly underestimates true expected accepted tokens whenever any depth `≥ 1`
    node has `q > 0`, and causes premature stopping at `k = 1` on a concrete `γ = 23/25` (`0.92`)
    trie where true undiscounted throughput is maximized at `k = 2`. -/
theorem thm_g3_undiscounted_dinkelbach_numerator_guard :
    (∀ {N : Nat} (q : Fin N → Rat) (depth : Fin N → Nat) (γ : Rat) (S : Fin N → Bool),
      0 < γ → γ < 1 → (∀ u, 0 ≤ q u) →
      discountedSubsetReward q depth γ S ≤ subsetReward q S ∧
      ((∃ u : Fin N, S u = true ∧ 1 ≤ depth u ∧ 0 < q u) →
        discountedSubsetReward q depth γ S < subsetReward q S)) ∧
    (let γ : Rat := (23 : Rat) / 25
     let q0 : Rat := 1
     let q1 : Rat := (3 : Rat) / 10
     let q2 : Rat := (1 : Rat) / 5
     let C1 : Rat := 1
     let C2 : Rat := (8 : Rat) / 7
     let R1_true : Rat := q0 + q1
     let R2_true : Rat := q0 + q1 + q2
     let R1_disc : Rat := q0 + γ * q1
     let R2_disc : Rat := q0 + γ * q1 + rpow γ 2 * q2
     R1_true / C1 < R2_true / C2 ∧
     R2_disc / C2 < R1_disc / C1) := by sorry

/-! ## Group 4 (`W3-9A`): `LogScaleIsometry` & Direct `log2_g` Bypass Half -/

/-- `G4.1` (`W3-9A`): Inductive `LogScaleIsometry` (`G_t * S_tilde_t = S_t` identically for all
    trajectories with `g_t > 0`), exact integer `+m` base-2 renormalization invariance, and
    zero-freeze preservation (`S_tilde' = S_tilde`) on idle steps (`β = 0`). -/
theorem thm_g4_log_scale_isometry_and_pow2_renorm :
    (∀ {d : Nat} (G0 : Rat) (St0 : Fin d → Fin d → Rat) (tr : List (GdnInput d)),
      0 < G0 → (∀ inp ∈ tr, 0 < inp.g) →
      let res := runGdnAbsorbed G0 St0 tr
      0 < res.1 ∧
      (∀ i j, scaleMat res.1 res.2 i j = runGdnDirect (scaleMat G0 St0) tr i j)) ∧
    (∀ {d : Nat} (G : Rat) (St : Fin d → Fin d → Rat) (m : Int) (i j : Fin d),
      0 < pow2Int m ∧
      scaleMat (G * pow2Int m) (fun r c => St r c / pow2Int m) i j = scaleMat G St i j) ∧
    (∀ {d : Nat} (g G : Rat) (k v : Fin d → Rat) (St : Fin d → Fin d → Rat) (i j : Fin d),
      0 < g → 0 < G →
      (gdnAbsorbedStep g 0 k v G St).2 i j = St i j) := by sorry

/-- `G4.2` (`W3-9A`): Division-free necessity of hard-flush `(G', S_tilde') = (1, β v k^T)` on
    zero-decay reset `g = 0` (`fs-rmfk` 2-reset `+inf/NaN` bug): multiplying the absorbed scale
    by `g = 0` forces `G' = 0 * G = 0`, so NO finite absorbed matrix `St'` can represent any
    nonzero reset write `β v_i k_j ≠ 0` under `scaleMat (0 * G) St'`, whereas hard-flush
    restores exact isometry with `G' = 1 > 0`. -/
theorem thm_g4_reset_hard_flush_necessity :
    (∀ {d : Nat} (β G : Rat) (k v : Fin d → Rat) (S : Fin d → Fin d → Rat),
      let res_ok := gdnResetFlushStep β k v
      0 * G = 0 ∧
      (∀ (St' : Fin d → Fin d → Rat) (i j : Fin d), scaleMat (0 * G) St' i j = 0) ∧
      (∀ (i j : Fin d), β * v i * k j ≠ 0 →
        ¬ ∃ St' : Fin d → Fin d → Rat,
          ∀ r c, scaleMat (0 * G) St' r c = gdnDirectStep 0 β k v S r c) ∧
      res_ok.1 = 1 ∧
      (∀ i j, scaleMat res_ok.1 res_ok.2 i j = gdnDirectStep 0 β k v S i j)) ∧
    (let k : Fin 1 → Rat := fun _ => 1
     let v : Fin 1 → Rat := fun _ => 1
     let S0 : Fin 1 → Fin 1 → Rat := fun _ _ => 0
     (∀ St' : Fin 1 → Fin 1 → Rat, scaleMat (0 * 1) St' 0 0 ≠ gdnDirectStep 0 1 k v S0 0 0) ∧
     scaleMat (gdnResetFlushStep 1 k v).1 (gdnResetFlushStep 1 k v).2 0 0 =
       gdnDirectStep 0 1 k v S0 0 0) := by sorry

/-- `G4.3` (`W3-9A`): Direct `log2_g` bypass vs `exp(log_g) → log2(g)` FP32 cancellation wall:
    (i) complete absorption onto `1` whenever `1 ≤ k` and `0 < η ≤ u / 2` (`100%` erasure),
    (ii) exact half-ULP `quantGrid` midpoint realization (`rabs (quantGrid u (1 - η) - (1 - η)) = u / 2`)
    and `1 / (2 η)` relative-error blowup in the unabsorbed regime `u / 2 ≤ η < 1 / 2` vs
    uniform `≤ u` direct scaling, and (iii) `5,000,000×` witness at `η = 10^{-7}`. -/
theorem thm_g4_direct_log2_g_bypass_cancellation_wall :
    (∀ (k : Nat) (η : Rat),
      1 ≤ k →
      let u : Rat := (1 : Rat) / pow2Rat k
      0 < η → η ≤ u / 2 →
      quantGrid u (1 - η) = 1 ∧
      rabs (quantGrid u (1 - η) - (1 - η)) / η = 1) ∧
    (∀ (k m : Nat),
      1 ≤ k → 1 ≤ m →
      let u : Rat := (1 : Rat) / pow2Rat k
      let η : Rat := ((2 * m - 1 : Nat) : Rat) * (u / 2)
      rabs (quantGrid u (1 - η) - (1 - η)) = u / 2 ∧
      rabs (quantGrid u (1 - η) - (1 - η)) / η = (u / 2) / η) ∧
    (∀ (u η c ε : Rat),
      0 < u → u / 2 ≤ η → η < (1 : Rat) / 2 → 0 < c → rabs ε ≤ u →
      let relRoundTrip : Rat := (u / 2) / η
      let relDirect : Rat := rabs (((-η) * c * (1 + ε)) - ((-η) * c)) / rabs ((-η) * c)
      relDirect ≤ u ∧
      u < relRoundTrip ∧
      relRoundTrip / u = (1 : Rat) / (2 * η)) ∧
    (((1 : Rat) / (2 * ((1 : Rat) / (10 ^ 7 : Nat)))) = 5000000) := by sorry

/-! ## Group 5 (`W3-1B`): `Roofline_C_bw` Scalar Self-Cancellation & `s_bw` Separation -/

/-- `G5.1` (`W3-1B`): Uniform scalar `bw_scale` `c > 0` on total step time `T(B)` cancels
    identically in every order comparison of `B / T(B)^p` (`p ≥ 1`, incl. Kleinrock `p = 2`). -/
theorem thm_g5_roofline_scalar_self_cancellation :
    (∀ (B1 B2 T1 T2 c : Rat) (p : Nat),
      0 < T1 → 0 < T2 → 0 < c →
      (kleinrockPow B1 (c * T1) p ≤ kleinrockPow B2 (c * T2) p ↔
        kleinrockPow B1 T1 p ≤ kleinrockPow B2 T2 p) ∧
      (kleinrockPow B1 (c * T1) p < kleinrockPow B2 (c * T2) p ↔
        kleinrockPow B1 T1 p < kleinrockPow B2 T2 p)) ∧
    (∀ {M : Nat} (B T : Fin M → Rat) (c : Rat) (bStar : Fin M),
      0 < c → (∀ i, 0 < T i) →
      ((∀ i, kleinrockPow (B i) (c * T i) 2 ≤ kleinrockPow (B bStar) (c * T bStar) 2) ↔
        (∀ i, kleinrockPow (B i) (T i) 2 ≤ kleinrockPow (B bStar) (T bStar) 2))) := by sorry

/-- `G5.2` (`W3-1B`): Repaired `Roofline_C_bw` squared-`hypot` exact dense knee
    `B* = (s_bw * a) / (s_comp * b)`, non-degenerate `(s_bw, s_comp)` separation on `B=8` vs `B=64`,
    and exact 2-point `(B1, B2)` algebraic identifiability of `(s_bw^2, s_comp^2)`. -/
theorem thm_g5_roofline_c_bw_knee_separation_and_identifiability :
    (∀ B s_bw s_comp a b : Rat,
      0 < B → 0 < s_bw → 0 < s_comp → 0 < a → 0 < b →
      denseRooflinePower B s_bw s_comp a b ≤ (1 : Rat) / (2 * s_bw * s_comp * a * b) ∧
      (denseRooflinePower B s_bw s_comp a b = (1 : Rat) / (2 * s_bw * s_comp * a * b) ↔
        B = (s_bw * a) / (s_comp * b))) ∧
    (denseRooflinePower 8 4 1 16 1 < denseRooflinePower 64 4 1 16 1 ∧
     denseRooflinePower 64 1 2 16 1 < denseRooflinePower 8 1 2 16 1) ∧
    (∀ (tb1 tc1 tb2 tc2 s_bw2 s_comp2 : Rat),
      let det : Rat := tb1 * tc2 - tb2 * tc1
      let y1 : Rat := s_bw2 * tb1 + s_comp2 * tc1
      let y2 : Rat := s_bw2 * tb2 + s_comp2 * tc2
      det ≠ 0 →
      (y1 * tc2 - y2 * tc1) / det = s_bw2 ∧
      (tb1 * y2 - tb2 * y1) / det = s_comp2) := by sorry

/-! ## Group 6 (`W3-12B + W3-6A`): `D16CW`/`RM(2,4)` LUT, Free True `E8` Parity & `H4` 600-Cell -/

/-- `G6.1` (`W3-12B`): Exact combinatorial LUT-size explosion refuting 16D `D16CW` (`≥ 1,024 B`
    at `1.5 bpd`, `≥ 4,096 B` at `1.625 bpd`) and `RM(2,4)` (`16,384 B` or `17/16 < 3/2` rate
    deficit) vs 8D `E8CW` (`32 B` / `64 B`), plus exact 8D mask-parity counts (`n_even = 29`). -/
theorem thm_g6_d16cw_rm24_lut_explosion_refutation :
    flatMaskLutBytes 8 12 7 = 32 ∧
    flatMaskLutBytes 8 13 7 = 64 ∧
    (∀ k_sign : Nat, k_sign ≤ 15 → 1024 ≤ flatMaskLutBytes 16 24 k_sign) ∧
    (∀ k_sign : Nat, k_sign ≤ 15 → 4096 ≤ flatMaskLutBytes 16 26 k_sign) ∧
    flatMaskLutBytes 16 24 11 = 16384 ∧
    (∀ k_mask : Nat, k_mask ≤ 6 → ((11 + k_mask : Nat) : Rat) / 16 < (3 : Rat) / 2) ∧
    (1 + 28 = 29 ∧ 29 + 35 = 64 ∧ 24 + 8 = 32) := by sorry

/-- `G6.2` (`W3-12B`): Free True `E8` Coset Parity Law: coupling `xorFin s = xorFin m` costs `0`
    extra bits, characterizes membership in `2 E_8` (`∑ y_i ≡ 0 (mod 4)`), strictly doubles
    `d_min^2` from `4` to `8`, attains `8` exactly, and fails (`4 < 8`) without mask coupling. -/
theorem thm_g6_free_true_e8_coset_parity_doubles_dmin_sq :
    (∀ (s m : Fin 8 → Bool),
      sumIntFin (e8cwVec s m) % 4 = 0 ↔ xorFin s = xorFin m) ∧
    (∀ (s1 m1 s2 m2 : Fin 8 → Bool),
      xorFin s1 = xorFin m1 → xorFin s2 = xorFin m2 →
      (∃ i : Fin 8, s1 i ≠ s2 i ∨ m1 i ≠ m2 i) →
      8 ≤ distSqInt (e8cwVec s1 m1) (e8cwVec s2 m2)) ∧
    (let z8 : Fin 8 → Bool := fun _ => false
     let s2 : Fin 8 → Bool := fun i => decide (i.val < 2)
     let m1 : Fin 8 → Bool := fun i => decide (i.val = 0)
     xorFin z8 = xorFin z8 ∧ xorFin s2 = xorFin z8 ∧
     distSqInt (e8cwVec z8 z8) (e8cwVec s2 z8) = 8 ∧
     distSqInt (e8cwVec z8 z8) (e8cwVec z8 m1) = 4) := by sorry

/-- `G6.3` (`W3-6A`): 600-cell `H4` exact `ℤ[φ]` enumeration (`h4Vertices600.length = 120`,
    `Nodup`, and squared norm `⟨4, 0⟩` for every one of the 120 `A_4` vertices), coordinate-swap
    invariance, ground Euler/incidence arithmetic (`120 - 720 + 1200 - 600 = 0`), unique 3-shell
    `H4-3Shell` packing (`16 + 120 + 120 = 256`, `128` pairs = `1 KiB`), and `QSA` `32 B` /
    `15 KiB` `char4` vs `30 KiB` `half4` TG-SRAM accounting. -/
theorem thm_g6_h4_600cell_golden_norm_and_3shell_accounting :
    (h4Vertices600.length = 120 ∧
      h4Vertices600.Nodup ∧
      (∀ v ∈ h4Vertices600, goldenNormSq4 v.1 v.2.1 v.2.2.1 v.2.2.2 = ⟨4, 0⟩)) ∧
    (∀ s : Bool, goldenNormSq4 (gSign s gTwo) gZero gZero gZero = ⟨4, 0⟩) ∧
    (∀ s0 s1 s2 s3 : Bool,
      goldenNormSq4 (gSign s0 gOne) (gSign s1 gOne) (gSign s2 gOne) (gSign s3 gOne) = ⟨4, 0⟩) ∧
    (∀ s0 s1 s2 : Bool,
      goldenNormSq4 (gSign s0 gPhi) (gSign s1 gOne) (gSign s2 gPhiInv) gZero = ⟨4, 0⟩) ∧
    (∀ x0 x1 x2 x3 : GoldenInt,
      goldenNormSq4 x1 x0 x2 x3 = goldenNormSq4 x0 x1 x2 x3 ∧
      goldenNormSq4 x0 x2 x1 x3 = goldenNormSq4 x0 x1 x2 x3 ∧
      goldenNormSq4 x0 x1 x3 x2 = goldenNormSq4 x0 x1 x2 x3) ∧
    (8 + 16 + 96 = 120 ∧ (120 : Int) - 720 + 1200 - 600 = 0 ∧
      2 * 720 = 12 * 120 ∧ 4 * 600 = 20 * 120) ∧
    (16 + 120 + 120 = 256 ∧ 8 + 60 + 60 = 128 ∧ 128 * 4 * 2 = 1024 ∧ 240 + 16 = 256) ∧
    (∀ a b c : Nat,
      (a = 8 ∨ a = 16 ∨ a = 24 ∨ a = 120) →
      (b = 8 ∨ b = 16 ∨ b = 24 ∨ b = 120) →
      (c = 8 ∨ c = 16 ∨ c = 24 ∨ c = 120) →
      a ≤ b → b ≤ c → a + b + c = 256 →
      a = 16 ∧ b = 120 ∧ c = 120) ∧
    (30 * 4 + 8 = 128 ∧ 30 + 1 + 1 = 32 ∧ 30 * 128 * 4 = 15360 ∧
      15360 ≤ 16384 ∧ 16384 < 30 * 128 * 8) := by sorry

/-! ## Group 7 (`P4A-1b`): `GDN-Fovea` Fast-Head Floor, Forget-Faster `κ > 1` & Memory Crossover -/

/-- `G7.1` (`P4A-1b`): Irreducible `g_h = 0` single-step distortion floor `c * 4^(-b)`, exact
    monotone scaling `4^(b2 - b1)`, and exact `256×` 4-bit vs 8-bit penalty (`int4_blk32` kill). -/
theorem thm_g7_gdn_fovea_fast_head_floor_and_256x_penalty :
    (∀ (c g : Rat) (b : Nat),
      0 < c → 0 ≤ g → g < 1 →
      gdnSteadyVar c 0 b = c / rpow 4 b ∧
      gdnSteadyVar c 0 b ≤ gdnSteadyVar c g b ∧
      (0 < g ↔ gdnSteadyVar c 0 b < gdnSteadyVar c g b)) ∧
    (∀ (c g : Rat) (b1 b2 : Nat),
      0 < c → 0 ≤ g → g < 1 → b1 ≤ b2 →
      gdnSteadyVar c g b1 = rpow 4 (b2 - b1) * gdnSteadyVar c g b2) ∧
    (∀ (c g : Rat),
      0 < c → 0 ≤ g → g < 1 →
      gdnSteadyVar c g 4 = 256 * gdnSteadyVar c g 8) := by sorry

/-- `G7.2` (`P4A-1b`): Global Forget-Faster pole compression `g → g^κ` (`κ > 1`) strictly worsens
    horizon-`T` impulse retention by exact factor `g^((κ - 1) * T)` (both integer `κ ≥ 2` and
    rational `κ = p / q > 1`), with concrete `fs-8dlb` collapse witnesses. -/
theorem thm_g7_forget_faster_kappa_collapse :
    (∀ (g : Rat) (κ T : Nat),
      0 < g → g < 1 → 2 ≤ κ → 1 ≤ T →
      rpow (rpow g κ) T = rpow g T * rpow g ((κ - 1) * T) ∧
      rpow (rpow g κ) T < rpow g T) ∧
    (∀ (g : Rat) (κ1 κ2 T : Nat),
      0 < g → g < 1 → κ1 < κ2 → 1 ≤ T →
      rpow (rpow g κ2) T < rpow (rpow g κ1) T) ∧
    (∀ (h : Rat) (p q T : Nat),
      0 < h → h < 1 → 1 ≤ q → q < p → 1 ≤ T →
      rpow (rpow h p) T = rpow (rpow h q) T * rpow h ((p - q) * T) ∧
      rpow (rpow h p) T < rpow (rpow h q) T) ∧
    (rpow ((9 : Rat) / 10) 10 < (2 : Rat) / 5 ∧
      rpow (rpow ((9 : Rat) / 10) 2) 10 < ((2 : Rat) / 5) * rpow ((9 : Rat) / 10) 10) := by sorry

/-- `G7.3` (`P4A-1b`): Exact GDN-vs-KV memory crossover `L ≤ m* = B_gdn / b_kv` and saving
    crossover `L ≤ ΔB / b_kv`, monotone fractional saving decay, and exact `fs-i88d` Qwen3.5-4B
    (`6400/3 ≈ 2133`) & Qwen4-35B (`12800/3 ≈ 4267`) crossovers. -/
theorem thm_g7_gdn_vs_kv_memory_crossover :
    (∀ B_gdn ΔB b_kv L : Rat,
      0 < B_gdn → 0 < ΔB → ΔB ≤ B_gdn → 0 < b_kv → 0 ≤ L →
      (L * b_kv ≤ B_gdn ↔ L ≤ B_gdn / b_kv) ∧
      ((1 : Rat) / 2 ≤ B_gdn / hybridSlotRam B_gdn b_kv L ↔ L ≤ B_gdn / b_kv) ∧
      (L * b_kv ≤ ΔB ↔ L ≤ ΔB / b_kv) ∧
      (L ≤ B_gdn / b_kv → ΔB / (2 * B_gdn) ≤ ΔB / hybridSlotRam B_gdn b_kv L)) ∧
    (∀ B_gdn ΔB b_kv L1 L2 : Rat,
      0 < B_gdn → 0 < ΔB → 0 < b_kv → 0 ≤ L1 → L1 < L2 →
      ΔB / hybridSlotRam B_gdn b_kv L2 < ΔB / hybridSlotRam B_gdn b_kv L1) ∧
    (let B_4b : Rat := (24 * 32 * 128 * 128 : Nat) * ((25 : Rat) / 16)
     let kv_4b : Rat := (8 * 2 * 4 * 256 : Nat) * ((9 : Rat) / 16)
     let B_35b : Rat := (30 * 32 * 128 * 128 : Nat) * ((25 : Rat) / 16)
     let kv_35b : Rat := (10 * 2 * 2 * 256 : Nat) * ((9 : Rat) / 16)
     B_4b / kv_4b = (6400 : Rat) / 3 ∧
     B_35b / kv_35b = (12800 : Rat) / 3) := by sorry

/-! ## Group 8 (`P5B-1`): Localized-Burst Blindness of Global Quantiles vs `min_window_margin` -/

/-- `G8.1` (`P5B-1`): Exact constructive order-statistic characterization `θ ≤ orderStat m k ↔
    countLt m θ ≤ k`, general clean-vs-corrupted `(k - |I|)`-th order-statistic lower bound
    `orderStat m_clean (k - |I|) ≤ orderStat m_corr k`, uniform-floor & constant-`I^c` exact
    blindness corollaries whenever `|I| ≤ k`, and `fs-li78`'s `16 / 1500 < 5%` certificate. -/
theorem thm_g8_global_quantile_localized_burst_blindness :
    (∀ {L : Nat} (m : Fin L → Rat) (k : Nat) (θ : Rat),
      k < L → (θ ≤ orderStat m k ↔ countLt m θ ≤ k)) ∧
    (∀ {L : Nat} (m_clean m_corr : Fin L → Rat) (I : Fin L → Bool) (k : Nat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → m_clean i ≤ m_corr i) →
      orderStat m_clean (k - countTrue I) ≤ orderStat m_corr k) ∧
    (∀ {L : Nat} (m : Fin L → Rat) (I : Fin L → Bool) (k : Nat) (c_clean : Rat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → c_clean ≤ m i) →
      c_clean ≤ orderStat m k) ∧
    (∀ {L : Nat} (m : Fin L → Rat) (I : Fin L → Bool) (k : Nat) (c_clean : Rat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → m i = c_clean) →
      (∀ i, I i = true → m i ≤ c_clean) →
      orderStat m k = c_clean) ∧
    (((16 : Rat) / 1500 < (1 : Rat) / 20) ∧ 16 ≤ 75) := by sorry

/-- `G8.2` (`P5B-1`): Sliding `min_window_margin` strictly separates every contiguous burst
    (`c_err < c_clean`), concrete simultaneous witness where `orderStat` is 100% blind (`10 = 10`)
    while `minWindowMargin` drops `-100 < 10`, plus scattered-error dilution negative control. -/
theorem thm_g8_sliding_min_window_margin_separation_and_scattered_ce :
    (∀ {L : Nat} (m_clean m_corr : Fin L → Rat) (w t0 : Nat) (c_clean c_err : Rat)
      (hwL : w ≤ L) (ht0 : t0 + w ≤ L),
      1 ≤ w → c_err < c_clean →
      (∀ i : Fin L, c_clean ≤ m_clean i) →
      (∀ j : Fin w, m_corr ⟨t0 + j.val, by omega⟩ ≤ c_err) →
      minWindowMargin m_corr w hwL ≤ c_err ∧
      c_clean ≤ minWindowMargin m_clean w hwL ∧
      minWindowMargin m_corr w hwL < minWindowMargin m_clean w hwL) ∧
    (let m_clean : Fin 20 → Rat := fun _ => 10
     let m_corr : Fin 20 → Rat := fun i => if 5 ≤ i.val ∧ i.val < 7 then -100 else 10
     orderStat m_corr 2 = 10 ∧
     orderStat m_clean 2 = 10 ∧
     minWindowMargin m_corr 2 (by decide) = -100 ∧
     minWindowMargin m_clean 2 (by decide) = 10) ∧
    (let m_scat : Fin 6 → Rat := fun i => if i.val = 0 ∨ i.val = 3 then 0 else 10
     let m_burst : Fin 6 → Rat := fun i => if i.val < 2 then 0 else 10
     minWindowMargin m_burst 2 (by decide) = 0 ∧
     minWindowMargin m_scat 2 (by decide) = 5 ∧
     minWindowMargin m_burst 2 (by decide) < minWindowMargin m_scat 2 (by decide)) := by sorry

/-! ## Group 9 (`P5B-3`): `PoTAS` Exceedance-Quantile Affine Equivariance -/

/-- `G9.1` (`P5B-3`): Exact pointwise affine equivariance of `interpTailQuantile`, exact
    positive-head protection (`ranks < skip` get `0` weight), exact `N`-independent recovery of
    linear tail quantile `Q_0(u) = c0 - c1 * u`, and exact WLS recovery of `(a, b)` independent
    of shard sizes `N_A ≠ N_B`. -/
theorem thm_g9_potas_exceedance_affine_equivariance :
    (∀ {M : Nat} (S : Fin (M + 1) → Rat) (N u a b : Rat),
      interpTailQuantile (fun r => a * S r + b) N u = a * interpTailQuantile S N u + b) ∧
    (∀ (skip : Nat) (N_A N_B u : Rat),
      0 < N_A → 0 < N_B → potasPLo skip N_A N_B ≤ u →
      (skip : Rat) ≤ u * N_A - (1 : Rat) / 2 ∧
      (skip : Rat) ≤ u * N_B - (1 : Rat) / 2) ∧
    (∀ {M : Nat} (N u c0 c1 : Rat),
      0 < N → (1 : Rat) / (2 * N) ≤ u → u ≤ ((M : Rat) + (1 : Rat) / 2) / N →
      interpTailQuantile (fun r : Fin (M + 1) => c0 - c1 * (((r.val : Rat) + (1 : Rat) / 2) / N)) N u =
        c0 - c1 * u) ∧
    (∀ {G : Nat} (w x : Fin G → Rat) (a b : Rat),
      0 < sumFin w → 0 < wlsVar w x →
      let y : Fin G → Rat := fun i => a * x i + b
      wlsSlope w x y = a ∧ wlsIntercept w x y = b) := by sorry

/-- `G9.2` (`P5B-3`): Explicit rational counterexample proving raw equal-rank matching fails
    whenever `N_A ≠ N_B` (fitting spurious slope `N_A / N_B ≠ 1` and intercept `1 - N_A / N_B ≠ 0`),
    while `PoTAS` shared exceedance-grid matching recovers exact `(1, 0)` (witnessed at `N_A = 1000, N_B = 100`). -/
theorem thm_g9_potas_raw_rank_matching_failure_ce :
    (∀ {G : Nat} (w : Fin G → Rat) (N_A N_B : Rat),
      0 < N_A → 0 < N_B → N_A ≠ N_B →
      let x_rank : Fin G → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / N_A
      let y_rank : Fin G → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / N_B
      0 < sumFin w → 0 < wlsVar w x_rank →
      wlsSlope w x_rank y_rank = N_A / N_B ∧
      wlsSlope w x_rank y_rank ≠ 1 ∧
      wlsIntercept w x_rank y_rank = 1 - N_A / N_B ∧
      wlsIntercept w x_rank y_rank ≠ 0) ∧
    (let w : Fin 4 → Rat := fun _ => 1
     let x_raw : Fin 4 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 1000
     let y_raw : Fin 4 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 100
     let u_grid : Fin 4 → Rat := fun m => ((m.val + 1 : Nat) : Rat) / 100
     let S_A : Fin 41 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 1000
     let S_B : Fin 10 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 100
     let x_potas : Fin 4 → Rat := fun m => interpTailQuantile S_A 1000 (u_grid m)
     let y_potas : Fin 4 → Rat := fun m => interpTailQuantile S_B 100 (u_grid m)
     wlsSlope w x_raw y_raw = 10 ∧
     wlsIntercept w x_raw y_raw = -9 ∧
     wlsSlope w x_potas y_potas = 1 ∧
     wlsIntercept w x_potas y_potas = 0) := by sorry

/-! ## Group 10 (`P6B`): Hyperbolic-Aging `BoPF` & Heterogeneous Comparative-Advantage Makespan -/

/-- `G10.1` (`P6B` `fast-worker`): Clamped linear aging collapses identically to FIFO once
    `w ≥ (e2 - e_min) / α`, whereas non-clamping hyperbolic aging `e / (1 + w/T)` remains strictly
    increasing in `e` at every age `w ≥ 0`, strictly decays in `w`, overtakes any fresh shorter job
    iff `w > T * (e_big / e_small - 1)`, and `BoPF` promotion enforces starvation-freedom. -/
theorem thm_g10_hyperbolic_aging_bopf_starvation_freedom :
    (∀ e1 e2 e_min α w : Rat,
      e_min ≤ e1 → e1 < e2 → 0 < α → (e2 - e_min) / α ≤ w →
      linAge e1 e_min α w = e_min ∧ linAge e2 e_min α w = e_min) ∧
    (∀ e1 e2 T w : Rat,
      0 < e1 → e1 < e2 → 0 < T → 0 ≤ w →
      0 < hypAge e1 T w ∧ hypAge e1 T w < hypAge e2 T w) ∧
    (∀ e T w1 w2 : Rat,
      0 < e → 0 < T → 0 ≤ w1 → w1 < w2 →
      hypAge e T w2 < hypAge e T w1) ∧
    (∀ e_small e_big T w : Rat,
      0 < e_small → e_small < e_big → 0 < T → 0 ≤ w →
      (hypAge e_big T w < hypAge e_small T 0 ↔ T * (e_big / e_small - 1) < w)) ∧
    (∀ (jumps max_jumps j_fresh : Nat) (w w_fresh max_wait : Rat),
      ((0 < max_jumps ∧ max_jumps ≤ jumps) ∨ (0 < max_wait ∧ max_wait ≤ w)) →
      ¬ (0 < max_jumps ∧ max_jumps ≤ j_fresh) →
      ¬ (0 < max_wait ∧ max_wait ≤ w_fresh) →
      bopfBand jumps max_jumps w max_wait = 0 ∧
      bopfBand j_fresh max_jumps w_fresh max_wait = 1 ∧
      bopfBand jumps max_jumps w max_wait < bopfBand j_fresh max_jumps w_fresh max_wait) := by sorry

/-- `G10.2` (`P6B` `LayaHetero`): Under strict comparative advantage `cG(j)/cA(j) < cG(i)/cA(i)`,
    every fractional schedule with an inversion can be strictly improved in BOTH `loadA` and `loadG`
    simultaneously; hence every makespan-optimal fractional schedule is inversion-free (exact prefix
    on `A`, at most one split boundary `k`, suffix on `G`), and rounding the boundary gives a discrete
    prefix-suffix split within `≤ min(cA k, cG k)` of fractional optimality. -/
theorem thm_g10_hetero_comparative_advantage_fractional_prefix_suffix :
    (∀ {N : Nat} (cA cG x : Fin N → Rat),
      (∀ i, 0 < cA i ∧ 0 < cG i) →
      (∀ i j : Fin N, i.val < j.val → cG j / cA j < cG i / cA i) →
      IsValidFrac x →
      (∀ x' : Fin N → Rat, IsValidFrac x' → heteroMakespan cA cG x ≤ heteroMakespan cA cG x') →
      ∀ i j : Fin N, i.val < j.val → x i = 1 ∨ x j = 0) ∧
    (∀ {N : Nat} (cA cG x : Fin N → Rat),
      (∀ i, 0 < cA i ∧ 0 < cG i) →
      IsValidFrac x →
      (∀ i j : Fin N, i.val < j.val → x i = 1 ∨ x j = 0) →
      (∃ k : Nat, k ≤ N ∧
        heteroMakespan cA cG (prefixAssign N k) = heteroMakespan cA cG x) ∨
      (∃ k : Fin N,
        rmin (heteroMakespan cA cG (prefixAssign N k.val))
          (heteroMakespan cA cG (prefixAssign N (k.val + 1))) ≤
          heteroMakespan cA cG x + rmin (cA k) (cG k))) := by sorry

/-- `G10.3` (`P6B` `LayaHetero`): Discrete 0-1 prefix-suffix optimality holds unconditionally under
    opposite monotonicity (`cA i ≤ cA j ∧ cG j < cG i`, incl. equal `cA`), whereas for general
    comparative advantage the explicit 3-job discrete instance `[(22,35), (29,38), (24,6)]` beats
    all 4 discrete prefix splits (`41 < 44`), proving fractional splitting or base-cost monotonicity
    is mathematically necessary. -/
theorem thm_g10_hetero_discrete_opposite_mono_and_binpack_ce :
    (∀ {N : Nat} (cA cG : Fin N → Rat) (s : Fin N → Bool) (i j : Fin N),
      i.val < j.val → cA i ≤ cA j → cG j < cG i →
      s i = false → s j = true →
      let s' : Fin N → Bool := fun r => if r = i then true else if r = j then false else s r
      loadA cA (boolToAssign s') ≤ loadA cA (boolToAssign s) ∧
      loadG cG (boolToAssign s') < loadG cG (boolToAssign s) ∧
      heteroMakespan cA cG (boolToAssign s') ≤ heteroMakespan cA cG (boolToAssign s)) ∧
    (let cA : Fin 3 → Rat := fun i => if i.val = 0 then 22 else if i.val = 1 then 29 else 24
     let cG : Fin 3 → Rat := fun i => if i.val = 0 then 35 else if i.val = 1 then 38 else 6
     let sNonPref : Fin 3 → Bool := fun i => decide (i.val = 1)
     (∀ i j : Fin 3, i.val < j.val → cG j / cA j < cG i / cA i) ∧
     heteroMakespan cA cG (boolToAssign sNonPref) = 41 ∧
     (∀ k : Fin 4, 44 ≤ heteroMakespan cA cG (prefixAssign 3 k.val))) := by sorry

/-! ## Group 11 (`fs-7pa9` Notes `L1`–`L3`): Wave-3 `/steal` Theorem-Boundary Closures -/

/-- `G11.1` (`L1`, `fs-ea3o` / `W11`): Exact rational piecewise cell-integral `int8_ef4` moments
    proving `1.00/14` over-restores (`393/392 > 1`) while `1.00/15` stays sub-unit (`224/225 < 1`),
    strict MSE chain `1/2700 < 29/68992 < 1/2352 < 269/470400`, and global MMSE optimality of
    `γ = 131/132` (`d = 14`) and `γ = 1` (`d = 15`) over all `γ : Rat`. -/
theorem thm_g11_l1_ef4_exact_rational_moments_and_dominance :
    ef4CellAlpha 1 14 = (393 : Rat) / 392 ∧
    (1 : Rat) < ef4CellAlpha 1 14 ∧
    ef4CellAlpha 1 15 = (224 : Rat) / 225 ∧
    ef4CellAlpha 1 15 < 1 ∧
    ef4CellMSE 1 15 = (1 : Rat) / 2700 ∧
    ef4CellMSE ((131 : Rat) / 132) 14 = (29 : Rat) / 68992 ∧
    ef4CellMSE 1 14 = (1 : Rat) / 2352 ∧
    ef4CellMSE ((19 : Rat) / 20) 14 = (269 : Rat) / 470400 ∧
    ef4CellMSE 1 15 < ef4CellMSE ((131 : Rat) / 132) 14 ∧
    ef4CellMSE ((131 : Rat) / 132) 14 < ef4CellMSE 1 14 ∧
    ef4CellMSE 1 14 < ef4CellMSE ((19 : Rat) / 20) 14 ∧
    (∀ γ : Rat, ef4CellMSE ((131 : Rat) / 132) 14 ≤ ef4CellMSE γ 14) ∧
    (∀ γ : Rat, ef4CellMSE 1 15 ≤ ef4CellMSE γ 15) := by sorry

/-- `G11.2` (`L2`, `BUG-GRAM-2`, `fs-fz57`): `llguidance` sticky-error monad reversibility:
    unguarded `unsafeConsume` irreversibly poisons the matcher on any invalid token (absorbing
    under arbitrary rollback counts), whereas `safeTryConsume` preserves exact undo-stack
    reversibility across arbitrary mixed valid/invalid token sequences. -/
theorem thm_g11_l2_llguidance_sticky_error_monad_reversibility :
    (∀ {Q Tok : Type} (G : GrammarAutomaton Q Tok) (q : Q) (undo : List Q) (t : Tok) (k : Nat),
      G.accept q t = false →
      unsafeConsume G (.ok q undo) t = .poisoned ∧
      stickyRollbackN k (unsafeConsume G (.ok q undo) t) = .poisoned ∧
      stickyRollbackN k (unsafeConsume G (.ok q undo) t) ≠ .ok q undo) ∧
    (∀ {Q Tok : Type} (G : GrammarAutomaton Q Tok) (q : Q) (undo : List Q) (ts : List Tok),
      let res := runSafeTryList G (.ok q undo) ts
      stickyRollbackN res.1 res.2 = .ok q undo) := by sorry

/-- `G11.3` (`L3`, `fs-e0dm` / `W2`): 0-byte 2-way `min(J_fwd, J_bwd)` zero-regret dominance over
    both fixed Block-LDLQ directions, exact 2-block difference identity, and explicit front-outlier
    vs anti-diagonal-reversed late-outlier SPD witnesses proving neither fixed direction dominates. -/
theorem thm_g11_l3_two_way_block_ldlq_zero_regret_dominance :
    (∀ h0 h1 c v0 v1 : Rat,
      0 < h0 → 0 < h1 →
      blockLdlqJFwd h0 h1 c v0 v1 - blockLdlqJBwd h0 h1 c v0 v1 =
        ((c * c) / (h0 * h1)) * (v1 * h1 - v0 * h0) ∧
      blockLdlqJTwoWay h0 h1 c v0 v1 ≤ blockLdlqJFwd h0 h1 c v0 v1 ∧
      blockLdlqJTwoWay h0 h1 c v0 v1 ≤ blockLdlqJBwd h0 h1 c v0 v1 ∧
      (c ≠ 0 → v0 * h0 < v1 * h1 →
        blockLdlqJTwoWay h0 h1 c v0 v1 < blockLdlqJFwd h0 h1 c v0 v1) ∧
      (c ≠ 0 → v1 * h1 < v0 * h0 →
        blockLdlqJTwoWay h0 h1 c v0 v1 < blockLdlqJBwd h0 h1 c v0 v1)) ∧
    (blockLdlqJTwoWay 4 1 1 4 1 < blockLdlqJBwd 4 1 1 4 1 ∧
     blockLdlqJTwoWay 1 4 1 1 4 < blockLdlqJFwd 1 4 1 1 4) := by sorry
