import QuantGeometryConvexDefs

/-!
# QuantGeometryConvexProofs
Complete, machine-checked Mathlib Convex / Transcendental proofs (ZERO `sorry`,
ZERO `native_decide`, ZERO custom axioms) matching `QuantGeometryConvexSpec.lean`
declaration-for-declaration.
-/

open scoped BigOperators

/-! ### Private Convex / Rearrangement Helpers -/

private lemma topKFinset_card {M k : ℕ} (hkM : k ≤ M) :
    (topKFinset M k).card = k := by
  unfold topKFinset
  have hbij : (Finset.univ.filter fun i : Fin M => i.val < k).card = (Finset.range k).card := by
    refine Finset.card_bij (fun i _ => i.val) ?_ ?_ ?_
    · intro i hi
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
      exact Finset.mem_range.mpr hi
    · intro a _ b _ hab
      exact Fin.ext hab
    · intro b hb
      have hbk : b < k := Finset.mem_range.mp hb
      refine ⟨⟨b, lt_of_lt_of_le hbk hkM⟩, ?_, rfl⟩
      simp [hbk]
  rw [hbij, Finset.card_range]

private lemma twoTierDist_decomp {M : ℕ} (s : Fin M → ℝ) (c R0 : ℝ) (T : Finset (Fin M)) :
    twoTierDist s c R0 T =
      c * ((4 : ℝ) ^ (-R0) * (∑ i : Fin M, s i) -
           ((4 : ℝ) ^ (-R0) - (4 : ℝ) ^ (-(R0 + 1))) * (∑ i ∈ T, s i)) := by
  unfold twoTierDist
  have hsplit : ∀ i : Fin M,
      c * s i * (4 : ℝ) ^ (-(if i ∈ T then R0 + 1 else R0)) =
      c * (4 : ℝ) ^ (-R0) * s i -
        if i ∈ T then c * ((4 : ℝ) ^ (-R0) - (4 : ℝ) ^ (-(R0 + 1))) * s i else 0 := by
    intro i
    split_ifs <;> ring
  simp_rw [hsplit, Finset.sum_sub_distrib, Finset.sum_ite_mem, Finset.univ_inter,
    ← Finset.mul_sum]
  ring

private lemma rpow_four_neg_succ (R0 : ℝ) :
    (4 : ℝ) ^ (-(R0 + 1)) = (4 : ℝ) ^ (-R0) / 4 := by
  have h1 : -(R0 + 1) = -R0 + (-1 : ℝ) := by ring
  rw [h1, Real.rpow_add (by norm_num : (0 : ℝ) < 4), Real.rpow_neg_one, div_eq_mul_inv]

/-! ### Group 9 (`U1.2(3)`) Proof -/

theorem thm_u1_2_uniform_half_bit_vs_two_tier_crossover {M k : ℕ}
    (hk0 : 0 < k) (hkM : k < M)
    (s : Fin M → ℝ) (hs_pos : ∀ i : Fin M, 0 < s i)
    (hs_anti : ∀ i j : Fin M, i ≤ j → s j ≤ s i)
    (c R0 : ℝ) (hc : 0 < c) :
    let topK := topKFinset M k
    let θ : ℝ := (k : ℝ) / (M : ℝ)
    let f_θ : ℝ := (∑ i ∈ topK, s i) / (∑ i : Fin M, s i)
    topK.card = k ∧
    (0 < θ ∧ θ < 1 ∧ θ * (M : ℝ) = (k : ℝ)) ∧
    (∀ T : Finset (Fin M), T.card = k →
      twoTierDist s c R0 topK ≤ twoTierDist s c R0 T) ∧
    (uniformDist s c R0 θ < twoTierDist s c R0 topK ↔
      f_θ < (4 - (4 : ℝ) ^ (1 - θ)) / 3) ∧
    (2 * k = M →
      (4 - (4 : ℝ) ^ (1 - θ)) / 3 = 2 / 3 ∧
      (uniformDist s c R0 θ < twoTierDist s c R0 topK ↔
        (∑ i ∈ topK, s i) / (∑ i ∈ topKᶜ, s i) < 2)) := by
  intro topK θ f_θ
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (lt_trans hk0 hkM)
  have hk_pos_r : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk0
  have hkM_r : (k : ℝ) < (M : ℝ) := Nat.cast_lt.mpr hkM
  have hcard : topK.card = k := topKFinset_card (le_of_lt hkM)
  have hθ0 : 0 < θ := div_pos hk_pos_r hM_pos
  have hθ1 : θ < 1 := (div_lt_one hM_pos).mpr hkM_r
  have hθM : θ * (M : ℝ) = (k : ℝ) := div_mul_cancel₀ _ (ne_of_gt hM_pos)
  have hS_pos : 0 < ∑ i : Fin M, s i :=
    Finset.sum_pos (fun i _ => hs_pos i) (Finset.univ_nonempty_iff.mpr ⟨⟨0, lt_trans hk0 hkM⟩⟩)
  have h4R0_pos : 0 < (4 : ℝ) ^ (-R0) := Real.rpow_pos_of_pos (by norm_num) _
  -- Rearrangement optimality: topK maximizes ∑_{i ∈ T} s i among all |T| = k
  have hrearr : ∀ T : Finset (Fin M), T.card = k →
      twoTierDist s c R0 topK ≤ twoTierDist s c R0 T := by
    intro T hTcard
    rw [twoTierDist_decomp s c R0 topK, twoTierDist_decomp s c R0 T]
    have hstep_pos : 0 < (4 : ℝ) ^ (-R0) - (4 : ℝ) ^ (-(R0 + 1)) := by
      rw [rpow_four_neg_succ]; linarith
    suffices hsum : ∑ i ∈ T, s i ≤ ∑ i ∈ topK, s i by
      have hmul : c * ((4 : ℝ) ^ (-R0) - (4 : ℝ) ^ (-(R0 + 1))) * (∑ i ∈ T, s i) ≤
          c * ((4 : ℝ) ^ (-R0) - (4 : ℝ) ^ (-(R0 + 1))) * (∑ i ∈ topK, s i) :=
        mul_le_mul_of_nonneg_left hsum (le_of_lt (mul_pos hc hstep_pos))
      linarith
    -- Split via sdiff: ∑_{T \ topK} s_i ≤ |T \ topK| * s(k) ≤ ∑_{topK \ T} s_i
    have hcard_eq : (T \ topK).card = (topK \ T).card := by
      have h1 := Finset.card_sdiff_add_card_inter T topK
      have h2 := Finset.card_sdiff_add_card_inter topK T
      rw [Finset.inter_comm] at h2
      omega
    have hsplitT : ∑ i ∈ T, s i = ∑ i ∈ T ∩ topK, s i + ∑ i ∈ T \ topK, s i :=
      (Finset.sum_inter_add_sum_sdiff T topK s).symm
    have hsplitK : ∑ i ∈ topK, s i = ∑ i ∈ topK ∩ T, s i + ∑ i ∈ topK \ T, s i :=
      (Finset.sum_inter_add_sum_sdiff topK T s).symm
    rw [hsplitT, hsplitK, Finset.inter_comm topK T]
    have hpiv_lo : ∑ i ∈ T \ topK, s i ≤ ((T \ topK).card : ℝ) * s ⟨k, hkM⟩ := by
      calc ∑ i ∈ T \ topK, s i ≤ ∑ _i ∈ T \ topK, s ⟨k, hkM⟩ := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hnot : i ∉ topK := (Finset.mem_sdiff.mp hi).2
            simp only [topK, topKFinset, Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hnot
            exact hs_anti ⟨k, hkM⟩ i (Fin.mk_le_mk.mpr hnot)
        _ = ((T \ topK).card : ℝ) * s ⟨k, hkM⟩ := by simp [Finset.sum_const, nsmul_eq_mul]
    have hpiv_hi : ((topK \ T).card : ℝ) * s ⟨k, hkM⟩ ≤ ∑ i ∈ topK \ T, s i := by
      calc ((topK \ T).card : ℝ) * s ⟨k, hkM⟩ = ∑ _i ∈ topK \ T, s ⟨k, hkM⟩ := by
            simp [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ i ∈ topK \ T, s i := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hin : i ∈ topK := (Finset.mem_sdiff.mp hi).1
            simp only [topK, topKFinset, Finset.mem_filter, Finset.mem_univ, true_and] at hin
            exact hs_anti i ⟨k, hkM⟩ (Fin.mk_le_mk.mpr (le_of_lt hin))
    rw [hcard_eq] at hpiv_lo
    linarith
  -- Exact crossover equivalence
  have hcross : uniformDist s c R0 θ < twoTierDist s c R0 topK ↔
      f_θ < (4 - (4 : ℝ) ^ (1 - θ)) / 3 := by
    have hunif_eq : uniformDist s c R0 θ =
        c * (4 : ℝ) ^ (-R0) * (∑ i : Fin M, s i) * (4 : ℝ) ^ (-θ) := by
      unfold uniformDist
      have hpow : (4 : ℝ) ^ (-(R0 + θ)) = (4 : ℝ) ^ (-R0) * (4 : ℝ) ^ (-θ) := by
        have : -(R0 + θ) = -R0 + -θ := by ring
        rw [this, Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
      simp_rw [hpow]
      rw [← Finset.sum_mul, ← Finset.mul_sum]
      ring
    have htwo_eq : twoTierDist s c R0 topK =
        c * (4 : ℝ) ^ (-R0) * (∑ i : Fin M, s i) * (1 - (3 / 4 : ℝ) * f_θ) := by
      rw [twoTierDist_decomp, rpow_four_neg_succ]
      dsimp only [f_θ]
      field_simp [ne_of_gt hS_pos]
      ring
    have hfac_pos : 0 < c * (4 : ℝ) ^ (-R0) * (∑ i : Fin M, s i) :=
      mul_pos (mul_pos hc h4R0_pos) hS_pos
    rw [hunif_eq, htwo_eq, mul_lt_mul_iff_right₀ hfac_pos]
    have h4pow : (4 : ℝ) ^ (1 - θ) = 4 * (4 : ℝ) ^ (-θ) := by
      have : 1 - θ = (1 : ℝ) + (-θ) := by ring
      rw [this, Real.rpow_add (by norm_num : (0 : ℝ) < 4), Real.rpow_one]
    rw [h4pow]
    constructor <;> intro h <;> linarith
  refine ⟨hcard, ⟨hθ0, hθ1, hθM⟩, hrearr, hcross, ?_⟩
  intro hhalf
  have hθ_half : θ = 1 / 2 := by
    dsimp only [θ]
    have hM_eq : (M : ℝ) = 2 * (k : ℝ) := by exact_mod_cast hhalf.symm
    rw [hM_eq]; field_simp [ne_of_gt hk_pos_r]
  have h4_half : (4 : ℝ) ^ (1 - θ) = 2 := by
    rw [hθ_half]
    have h1 : (1 - (1 / 2 : ℝ)) = (1 / 2 : ℝ) := by norm_num
    rw [h1, ← Real.sqrt_eq_rpow, show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have h23 : (4 - (4 : ℝ) ^ (1 - θ)) / 3 = 2 / 3 := by rw [h4_half]; norm_num
  refine ⟨h23, ?_⟩
  rw [hcross, h23]
  have hcomp_ne : topKᶜ.Nonempty := by
    refine ⟨⟨k, hkM⟩, ?_⟩
    simp [topK, topKFinset]
  have hcomp_pos : 0 < ∑ i ∈ topKᶜ, s i := Finset.sum_pos (fun i _ => hs_pos i) hcomp_ne
  have hsum_split : ∑ i : Fin M, s i = (∑ i ∈ topK, s i) + ∑ i ∈ topKᶜ, s i :=
    (Finset.sum_add_sum_compl topK s).symm
  dsimp only [f_θ]
  rw [hsum_split, div_lt_iff₀ (by linarith : 0 < (∑ i ∈ topK, s i) + ∑ i ∈ topKᶜ, s i),
      div_lt_iff₀ hcomp_pos]
  constructor <;> intro h <;> linarith

/-! ### Group 10 (`U2.3(3),(4)`) Proofs -/

theorem thm_u2_3_router_alignment_rpow
    (K σ_exp_sq η_tie_sq P_flip ΔP_flip R_exp ΔR : ℝ)
    (hK : 0 < K) (hσ : 0 < σ_exp_sq) :
    (K * σ_exp_sq * (2 : ℝ) ^ (-2 * (R_exp - ΔR)) + (P_flip - ΔP_flip) * η_tie_sq >
        K * σ_exp_sq * (2 : ℝ) ^ (-2 * R_exp) + P_flip * η_tie_sq ↔
      (2 : ℝ) ^ (-2 * R_exp) * ((2 : ℝ) ^ (2 * ΔR) - 1) >
        (ΔP_flip * η_tie_sq) / (K * σ_exp_sq)) ∧
    (0 < ΔR → 0 < ΔP_flip * η_tie_sq →
      let R_crit : ℝ :=
        (1 / 2 : ℝ) *
          Real.logb 2 ((K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (ΔP_flip * η_tie_sq))
      (K * σ_exp_sq * (2 : ℝ) ^ (-2 * (R_exp - ΔR)) + (P_flip - ΔP_flip) * η_tie_sq >
          K * σ_exp_sq * (2 : ℝ) ^ (-2 * R_exp) + P_flip * η_tie_sq ↔
        R_exp < R_crit)) := by
  have hKσ : 0 < K * σ_exp_sq := mul_pos hK hσ
  have hpow : (2 : ℝ) ^ (-2 * (R_exp - ΔR)) = (2 : ℝ) ^ (-2 * R_exp) * (2 : ℝ) ^ (2 * ΔR) := by
    have : -2 * (R_exp - ΔR) = -2 * R_exp + 2 * ΔR := by ring
    rw [this, Real.rpow_add (by norm_num : (0 : ℝ) < 2)]
  have hmain :
      K * σ_exp_sq * (2 : ℝ) ^ (-2 * (R_exp - ΔR)) + (P_flip - ΔP_flip) * η_tie_sq >
          K * σ_exp_sq * (2 : ℝ) ^ (-2 * R_exp) + P_flip * η_tie_sq ↔
        (2 : ℝ) ^ (-2 * R_exp) * ((2 : ℝ) ^ (2 * ΔR) - 1) >
          (ΔP_flip * η_tie_sq) / (K * σ_exp_sq) := by
    rw [hpow, gt_iff_lt, gt_iff_lt, div_lt_iff₀ hKσ]
    constructor <;> intro h <;> nlinarith
  refine ⟨hmain, ?_⟩
  intro hΔR hflip R_crit
  rw [hmain]
  have hpow2_gt1 : (1 : ℝ) < (2 : ℝ) ^ (2 * ΔR) := by
    have := (Real.rpow_lt_rpow_left_iff (by norm_num : (1 : ℝ) < 2)).mpr (show (0 : ℝ) < 2 * ΔR by linarith)
    simpa using this
  have hdiff_pos : 0 < (2 : ℝ) ^ (2 * ΔR) - 1 := by linarith
  have harg_pos : 0 < (K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (ΔP_flip * η_tie_sq) :=
    div_pos (mul_pos hKσ hdiff_pos) hflip
  have hpow_neg : (2 : ℝ) ^ (-2 * R_exp) = ((2 : ℝ) ^ (2 * R_exp))⁻¹ := by
    rw [show -2 * R_exp = -(2 * R_exp) by ring, Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2)]
  have hpow_pos : 0 < (2 : ℝ) ^ (2 * R_exp) := Real.rpow_pos_of_pos (by norm_num) _
  have hstep1 :
      (2 : ℝ) ^ (-2 * R_exp) * ((2 : ℝ) ^ (2 * ΔR) - 1) > (ΔP_flip * η_tie_sq) / (K * σ_exp_sq) ↔
      (2 : ℝ) ^ (2 * R_exp) < (K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (ΔP_flip * η_tie_sq) := by
    rw [hpow_neg, gt_iff_lt, div_lt_iff₀ hKσ, lt_div_iff₀ hflip]
    have hmul_inv : ((2 : ℝ) ^ (2 * R_exp))⁻¹ * ((2 : ℝ) ^ (2 * ΔR) - 1) * (K * σ_exp_sq) =
        (K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (2 : ℝ) ^ (2 * R_exp) := by
      field_simp [ne_of_gt hpow_pos]
    rw [hmul_inv, lt_div_iff₀ hpow_pos]
    constructor <;> intro h <;> linarith
  rw [hstep1]
  have hlog_iff :
      (2 : ℝ) ^ (2 * R_exp) < (K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (ΔP_flip * η_tie_sq) ↔
      2 * R_exp < Real.logb 2 ((K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (ΔP_flip * η_tie_sq)) := by
    have h1 := Real.logb_lt_logb_iff (b := 2) (by norm_num : (1 : ℝ) < 2) hpow_pos harg_pos
    rw [Real.logb_rpow (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≠ 1)] at h1
    exact h1.symm
  rw [hlog_iff]
  dsimp only [R_crit]
  constructor <;> intro h <;> linarith

theorem thm_u2_3_shape_free_convex_pullback {L : ℕ} (hL : 2 ≤ L)
    (D' : Fin L → ℝ → ℝ) (φ' : ℝ → ℝ)
    (hD'_mono : ∀ l : Fin L, StrictMono (D' l))
    (hφ'_neg : ∀ R : ℝ, φ' R < 0)
    (c : Fin L → ℝ) (hc_nn : ∀ l : Fin L, 0 ≤ c l)
    (hc_last : c ⟨L - 1, by omega⟩ = 0)
    (hc_pos : 0 < ∑ l : Fin L, c l)
    (R_add R_coup : Fin L → ℝ) (B lam_add lam_coup : ℝ)
    (hsum_add : ∑ l : Fin L, R_add l = B)
    (hsum_coup : ∑ l : Fin L, R_coup l = B)
    (hkkt_add : ∀ l : Fin L, D' l (R_add l) = -lam_add)
    (hkkt_coup : ∀ l : Fin L, D' l (R_coup l) + c l * φ' (R_coup l) = -lam_coup) :
    lam_add < lam_coup ∧
    (∀ l : Fin L, c l = 0 → R_coup l < R_add l) ∧
    (0 < ∑ l ∈ Finset.univ.filter (fun l : Fin L => 0 < c l), (R_coup l - R_add l)) ∧
    (∑ l ∈ Finset.univ.filter (fun l : Fin L => 0 < c l), (R_coup l - R_add l) =
      ∑ l ∈ Finset.univ.filter (fun l : Fin L => c l = 0), (R_add l - R_coup l)) := by
  -- Step 1: Strict Lagrange multiplier lift `lam_add < lam_coup`
  have hlam : lam_add < lam_coup := by
    by_contra hle
    push Not at hle
    have hex : ∃ l1 : Fin L, 0 < c l1 := by
      by_contra hall
      push Not at hall
      have := Finset.sum_nonpos (s := Finset.univ) (fun l _ => hall l)
      linarith
    obtain ⟨l1, hl1_pos⟩ := hex
    have hge_all : ∀ l : Fin L, R_add l ≤ R_coup l := by
      intro l
      have hD_le : D' l (R_add l) ≤ D' l (R_coup l) := by
        have hterm : c l * φ' (R_coup l) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (hc_nn l) (le_of_lt (hφ'_neg _))
        linarith [hkkt_add l, hkkt_coup l]
      exact (hD'_mono l).le_iff_le.mp hD_le
    have hlt_l1 : R_add l1 < R_coup l1 := by
      have hD_lt : D' l1 (R_add l1) < D' l1 (R_coup l1) := by
        have hterm : c l1 * φ' (R_coup l1) < 0 := mul_neg_of_pos_of_neg hl1_pos (hφ'_neg _)
        linarith [hkkt_add l1, hkkt_coup l1]
      exact (hD'_mono l1).lt_iff_lt.mp hD_lt
    have hsum_lt : ∑ l : Fin L, R_add l < ∑ l : Fin L, R_coup l :=
      Finset.sum_lt_sum (fun l _ => hge_all l) ⟨l1, Finset.mem_univ l1, hlt_l1⟩
    linarith
  -- Step 2: Every uncoupled layer (c l = 0) strictly loses bits
  have huncoupled : ∀ l : Fin L, c l = 0 → R_coup l < R_add l := by
    intro l hcl
    have hD_lt : D' l (R_coup l) < D' l (R_add l) := by
      have h1 := hkkt_coup l
      rw [hcl, zero_mul, add_zero] at h1
      linarith [hkkt_add l]
    exact (hD'_mono l).lt_iff_lt.mp hD_lt
  -- Step 3: Exact budget conservation between coupled (c l > 0) and uncoupled (c l = 0) layers
  have hpart :
      ∑ l ∈ Finset.univ.filter (fun l : Fin L => 0 < c l), (R_coup l - R_add l) =
      ∑ l ∈ Finset.univ.filter (fun l : Fin L => c l = 0), (R_add l - R_coup l) := by
    have hsum0 : ∑ l : Fin L, (R_coup l - R_add l) = 0 := by
      rw [Finset.sum_sub_distrib, hsum_coup, hsum_add, sub_self]
    have hsplit := (Finset.sum_filter_add_sum_filter_not Finset.univ (fun l : Fin L => 0 < c l)
      (fun l => R_coup l - R_add l)).symm
    have hnot_eq : Finset.univ.filter (fun l : Fin L => ¬ 0 < c l) =
        Finset.univ.filter (fun l : Fin L => c l = 0) := by
      ext l
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_lt]
      exact ⟨fun h => le_antisymm h (hc_nn l), fun h => le_of_eq h⟩
    rw [hnot_eq] at hsplit
    have hneg : ∑ l ∈ Finset.univ.filter (fun l : Fin L => c l = 0), (R_coup l - R_add l) =
        -(∑ l ∈ Finset.univ.filter (fun l : Fin L => c l = 0), (R_add l - R_coup l)) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun l _ => by ring
    linarith
  -- Step 4: Strict positive net pullback into coupled layers (funded by c_{L-1} = 0)
  have hnet_pos :
      0 < ∑ l ∈ Finset.univ.filter (fun l : Fin L => 0 < c l), (R_coup l - R_add l) := by
    rw [hpart]
    refine Finset.sum_pos' (fun l hl => ?_) ⟨⟨L - 1, by omega⟩, ?_, ?_⟩
    · have hcl : c l = 0 := (Finset.mem_filter.mp hl).2
      exact le_of_lt (sub_pos.mpr (huncoupled l hcl))
    · simp [hc_last]
    · exact sub_pos.mpr (huncoupled ⟨L - 1, by omega⟩ hc_last)
  exact ⟨hlam, huncoupled, hnet_pos, hpart⟩

theorem thm_u2_3_paper2_monotone_gain_and_r7_negative_control :
    (∀ {L : ℕ} (a c R_add R_coup : Fin L → ℝ) (lam_add lam_coup : ℝ),
      (∀ l, 0 < a l) → (∀ l, 0 ≤ c l) → 0 < lam_add → 0 < lam_coup →
      (∀ l, 2 * a l * ((2 : ℝ) ^ (-R_add l)) ^ 2 = lam_add) →
      (∀ l, 2 * a l * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c l * (2 : ℝ) ^ (-R_coup l) = lam_coup) →
      ∀ i j : Fin L,
        (R_coup i - R_add i > R_coup j - R_add j ↔
          c i / Real.sqrt (a i) > c j / Real.sqrt (a j))) ∧
    (∀ (R_coup : Fin 3 → ℝ) (lam_coup : ℝ),
      let c_r7 : Fin 3 → ℝ := fun l => if l = 0 then (1 / 100 : ℝ) else if l = 1 then 100 else 0
      ∑ l : Fin 3, R_coup l = 12 →
      0 < lam_coup →
      (∀ l : Fin 3, 2 * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c_r7 l * (2 : ℝ) ^ (-R_coup l) = lam_coup) →
      R_coup 0 < 4 ∧ R_coup 2 < 4 ∧ 8 < R_coup 0 + R_coup 1) ∧
    (let c_r7 : Fin 3 → ℝ := fun l => if l = 0 then (1 / 100 : ℝ) else if l = 1 then 100 else 0
      ∃ (R_coup : Fin 3 → ℝ) (lam_coup : ℝ),
        ∑ l : Fin 3, R_coup l = 12 ∧
        0 < lam_coup ∧
        (∀ l : Fin 3, 2 * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c_r7 l * (2 : ℝ) ^ (-R_coup l) = lam_coup) ∧
        R_coup 0 < 4 ∧ R_coup 2 < 4 ∧ 8 < R_coup 0 + R_coup 1) := by
  constructor
  · intro L a c R_add R_coup lam_add lam_coup ha hc hlam_a hlam_c hadd hcoup i j
    -- Let y_l := √(a_l) * 2^(-R_coup l) > 0, s_l := c_l / √(a_l) ≥ 0.
    -- Then 2 y_l^2 + s_l y_l = lam_coup, while √(a_l) * 2^(-R_add l) = √(lam_add / 2) is constant!
    let yi : ℝ := Real.sqrt (a i) * (2 : ℝ) ^ (-R_coup i)
    let yj : ℝ := Real.sqrt (a j) * (2 : ℝ) ^ (-R_coup j)
    let si : ℝ := c i / Real.sqrt (a i)
    let sj : ℝ := c j / Real.sqrt (a j)
    have hsqa_i : 0 < Real.sqrt (a i) := Real.sqrt_pos.mpr (ha i)
    have hsqa_j : 0 < Real.sqrt (a j) := Real.sqrt_pos.mpr (ha j)
    have hyi_pos : 0 < yi := mul_pos hsqa_i (Real.rpow_pos_of_pos (by norm_num) _)
    have hyj_pos : 0 < yj := mul_pos hsqa_j (Real.rpow_pos_of_pos (by norm_num) _)
    have hquad_i : 2 * yi ^ 2 + si * yi = lam_coup := by
      dsimp only [yi, si]
      rw [mul_pow, Real.sq_sqrt (le_of_lt (ha i))]
      have h1 : c i / Real.sqrt (a i) * (Real.sqrt (a i) * (2 : ℝ) ^ (-R_coup i)) =
          c i * (2 : ℝ) ^ (-R_coup i) := by field_simp [ne_of_gt hsqa_i]
      rw [h1]; linarith [hcoup i]
    have hquad_j : 2 * yj ^ 2 + sj * yj = lam_coup := by
      dsimp only [yj, sj]
      rw [mul_pow, Real.sq_sqrt (le_of_lt (ha j))]
      have h1 : c j / Real.sqrt (a j) * (Real.sqrt (a j) * (2 : ℝ) ^ (-R_coup j)) =
          c j * (2 : ℝ) ^ (-R_coup j) := by field_simp [ne_of_gt hsqa_j]
      rw [h1]; linarith [hcoup j]
    have hadd_eq : Real.sqrt (a i) * (2 : ℝ) ^ (-R_add i) = Real.sqrt (a j) * (2 : ℝ) ^ (-R_add j) := by
      have hsq_eq : (Real.sqrt (a i) * (2 : ℝ) ^ (-R_add i)) ^ 2 =
          (Real.sqrt (a j) * (2 : ℝ) ^ (-R_add j)) ^ 2 := by
        rw [mul_pow, mul_pow, Real.sq_sqrt (le_of_lt (ha i)), Real.sq_sqrt (le_of_lt (ha j))]
        linarith [hadd i, hadd j]
      have hp1 : 0 < Real.sqrt (a i) * (2 : ℝ) ^ (-R_add i) :=
        mul_pos hsqa_i (Real.rpow_pos_of_pos (by norm_num) _)
      have hp2 : 0 < Real.sqrt (a j) * (2 : ℝ) ^ (-R_add j) :=
        mul_pos hsqa_j (Real.rpow_pos_of_pos (by norm_num) _)
      nlinarith
    -- Relate (R_coup i - R_add i > R_coup j - R_add j) to (yi < yj)!
    have hgain_iff : R_coup i - R_add i > R_coup j - R_add j ↔ yi < yj := by
      have hpow_iff : R_coup j - R_add j < R_coup i - R_add i ↔
          (2 : ℝ) ^ (-(R_coup i - R_add i)) < (2 : ℝ) ^ (-(R_coup j - R_add j)) := by
        rw [Real.rpow_lt_rpow_left_iff (by norm_num : (1 : ℝ) < 2)]
        constructor <;> intro h <;> linarith
      rw [gt_iff_lt, hpow_iff]
      have hi_div : (2 : ℝ) ^ (-(R_coup i - R_add i)) = yi / (Real.sqrt (a i) * (2 : ℝ) ^ (-R_add i)) := by
        have h1 : -(R_coup i - R_add i) = -R_coup i - (-R_add i) := by ring
        rw [h1, Real.rpow_sub (by norm_num : (0 : ℝ) < 2)]
        dsimp only [yi]; field_simp [ne_of_gt hsqa_i]
      have hj_div : (2 : ℝ) ^ (-(R_coup j - R_add j)) = yj / (Real.sqrt (a j) * (2 : ℝ) ^ (-R_add j)) := by
        have h1 : -(R_coup j - R_add j) = -R_coup j - (-R_add j) := by ring
        rw [h1, Real.rpow_sub (by norm_num : (0 : ℝ) < 2)]
        dsimp only [yj]; field_simp [ne_of_gt hsqa_j]
      rw [hi_div, hj_div, ← hadd_eq]
      have hden_pos : 0 < Real.sqrt (a i) * (2 : ℝ) ^ (-R_add i) :=
        mul_pos hsqa_i (Real.rpow_pos_of_pos (by norm_num) _)
      exact div_lt_div_iff_of_pos_right hden_pos
    rw [hgain_iff, gt_iff_lt]
    have hsi_nn : 0 ≤ si := div_nonneg (hc i) (le_of_lt hsqa_i)
    have hsj_nn : 0 ≤ sj := div_nonneg (hc j) (le_of_lt hsqa_j)
    -- From 2 yi^2 + si yi = 2 yj^2 + sj yj: (sj - si) yi = (yj - yi) (2(yi + yj) + sj)
    have hdiff : (si - sj) * yi = (yj - yi) * (2 * (yi + yj) + sj) := by linarith
    have hfac_pos : 0 < 2 * (yi + yj) + sj := by linarith
    constructor
    · intro hlt
      have hpos : 0 < (si - sj) * yi := by rw [hdiff]; exact mul_pos (by linarith) hfac_pos
      have : 0 < si - sj := pos_of_mul_pos_left hpos (le_of_lt hyi_pos)
      linarith
    · intro hlt
      have hpos : 0 < (yj - yi) * (2 * (yi + yj) + sj) := by
        rw [← hdiff]; exact mul_pos (by linarith) hyi_pos
      have : 0 < yj - yi := pos_of_mul_pos_left hpos (le_of_lt hfac_pos)
      linarith
  · -- Explicit L=3 R7 negative control: universal implication + IVT existence proof!
    have huniv :
        ∀ (R_coup : Fin 3 → ℝ) (lam_coup : ℝ),
          let c_r7 : Fin 3 → ℝ := fun l => if l = 0 then (1 / 100 : ℝ) else if l = 1 then 100 else 0
          ∑ l : Fin 3, R_coup l = 12 →
          0 < lam_coup →
          (∀ l : Fin 3, 2 * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c_r7 l * (2 : ℝ) ^ (-R_coup l) = lam_coup) →
          R_coup 0 < 4 ∧ R_coup 2 < 4 ∧ 8 < R_coup 0 + R_coup 1 := by
      intro R_coup lam_coup c_r7 hsum hlam hkkt
      have hsum3 : R_coup 0 + R_coup 1 + R_coup 2 = 12 := by
        simpa [Fin.sum_univ_three] using hsum
      have hk0 : 2 * ((2 : ℝ) ^ (-R_coup 0)) ^ 2 + (1 / 100 : ℝ) * (2 : ℝ) ^ (-R_coup 0) = lam_coup := by
        simpa [c_r7] using hkkt 0
      have hk1 : 2 * ((2 : ℝ) ^ (-R_coup 1)) ^ 2 + 100 * (2 : ℝ) ^ (-R_coup 1) = lam_coup := by
        have h10 : (1 : Fin 3) ≠ 0 := by decide
        simpa [c_r7, h10] using hkkt 1
      have hk2 : 2 * ((2 : ℝ) ^ (-R_coup 2)) ^ 2 = lam_coup := by
        have h20 : (2 : Fin 3) ≠ 0 := by decide
        have h21 : (2 : Fin 3) ≠ 1 := by decide
        simpa [c_r7, h20, h21] using hkkt 2
      have hR0_lt4 : R_coup 0 < 4 := by
        by_contra hge
        push Not at hge
        have hu0_pos : 0 < (2 : ℝ) ^ (-R_coup 0) := Real.rpow_pos_of_pos (by norm_num) _
        have hu0_le : (2 : ℝ) ^ (-R_coup 0) ≤ 1 / 16 := by
          have h1 : (2 : ℝ) ^ (-R_coup 0) ≤ (2 : ℝ) ^ (-(4 : ℝ)) :=
            Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 2) (by linarith)
          have h2 : (2 : ℝ) ^ (-(4 : ℝ)) = 1 / 16 := by
            rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
                show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
            norm_num
          rw [← h2]; exact h1
        have hlam_lt : lam_coup < 1 / 100 := by nlinarith
        have hu1_lt : (2 : ℝ) ^ (-R_coup 1) < (2 : ℝ) ^ (-(13 : ℝ)) := by
          have hu1_1 : (2 : ℝ) ^ (-R_coup 1) < 1 / 10000 := by
            have : 0 ≤ 2 * ((2 : ℝ) ^ (-R_coup 1)) ^ 2 := by positivity
            linarith
          have h213 : (2 : ℝ) ^ (-(13 : ℝ)) = 1 / 8192 := by
            rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
                show (13 : ℝ) = ((13 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
            norm_num
          rw [h213]; linarith
        have hR1_gt13 : 13 < R_coup 1 := by
          have := (Real.rpow_lt_rpow_left_iff (by norm_num : (1 : ℝ) < 2)).mp hu1_lt
          linarith
        have hu2_lt : (2 : ℝ) ^ (-R_coup 2) < (2 : ℝ) ^ (-(3 : ℝ)) := by
          have h23 : (2 : ℝ) ^ (-(3 : ℝ)) = 1 / 8 := by
            rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
                show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
            norm_num
          rw [h23]
          have hu2_pos : 0 < (2 : ℝ) ^ (-R_coup 2) := Real.rpow_pos_of_pos (by norm_num) _
          nlinarith
        have hR2_gt3 : 3 < R_coup 2 := by
          have := (Real.rpow_lt_rpow_left_iff (by norm_num : (1 : ℝ) < 2)).mp hu2_lt
          linarith
        linarith
      have hR2_lt4 : R_coup 2 < 4 := by
        have hu0_pos : 0 < (2 : ℝ) ^ (-R_coup 0) := Real.rpow_pos_of_pos (by norm_num) _
        have hu2_pos : 0 < (2 : ℝ) ^ (-R_coup 2) := Real.rpow_pos_of_pos (by norm_num) _
        have hu_lt : (2 : ℝ) ^ (-R_coup 0) < (2 : ℝ) ^ (-R_coup 2) := by nlinarith
        have hR2_lt0 : R_coup 2 < R_coup 0 := by
          have := (Real.rpow_lt_rpow_left_iff (by norm_num : (1 : ℝ) < 2)).mp hu_lt
          linarith
        linarith
      exact ⟨hR0_lt4, hR2_lt4, by linarith⟩
    refine ⟨huniv, ?_⟩
    -- Non-vacuity / Existence via IVT on lam ∈ [1/10, 1]
    let c_r7 : Fin 3 → ℝ := fun l => if l = 0 then (1 / 100 : ℝ) else if l = 1 then 100 else 0
    let u_fn : Fin 3 → ℝ → ℝ := fun l lam => (-c_r7 l + Real.sqrt ((c_r7 l) ^ 2 + 8 * lam)) / 4
    let R_fn : Fin 3 → ℝ → ℝ := fun l lam => -Real.logb 2 (u_fn l lam)
    let Rsum : ℝ → ℝ := fun lam => ∑ l : Fin 3, R_fn l lam
    have hc_nn : ∀ l : Fin 3, 0 ≤ c_r7 l := fun l => by
      fin_cases l <;> simp [c_r7]
    have hu_pos : ∀ l : Fin 3, ∀ lam : ℝ, 0 < lam → 0 < u_fn l lam := by
      intro l lam hlam
      dsimp only [u_fn]
      have hlt : c_r7 l < Real.sqrt ((c_r7 l) ^ 2 + 8 * lam) := by
        calc c_r7 l = Real.sqrt ((c_r7 l) ^ 2) := (Real.sqrt_sq (hc_nn l)).symm
          _ < Real.sqrt ((c_r7 l) ^ 2 + 8 * lam) := Real.sqrt_lt_sqrt (sq_nonneg _) (by linarith)
      linarith
    have hu_quad : ∀ l : Fin 3, ∀ lam : ℝ, 0 < lam →
        2 * (u_fn l lam) ^ 2 + c_r7 l * u_fn l lam = lam := by
      intro l lam hlam
      dsimp only [u_fn]
      have hsq : (Real.sqrt ((c_r7 l) ^ 2 + 8 * lam)) ^ 2 = (c_r7 l) ^ 2 + 8 * lam :=
        Real.sq_sqrt (by nlinarith [sq_nonneg (c_r7 l)])
      linear_combination (1 / 8 : ℝ) * hsq
    have hcont_u : ∀ l : Fin 3, Continuous (u_fn l) := fun l => by
      dsimp only [u_fn]
      exact (continuous_const.add
        (Real.continuous_sqrt.comp (continuous_const.add (continuous_const.mul continuous_id)))).div_const 4
    have hcont_Rfn : ∀ l : Fin 3, ContinuousOn (R_fn l) (Set.Icc (1 / 10 : ℝ) 1) := by
      intro l
      dsimp only [R_fn, Real.logb]
      have hlog : ContinuousOn (fun lam => Real.log (u_fn l lam)) (Set.Icc (1 / 10 : ℝ) 1) :=
        Real.continuousOn_log.comp (hcont_u l).continuousOn fun lam hlam =>
          Set.mem_compl_singleton_iff.mpr (ne_of_gt (hu_pos l lam (by linarith [hlam.1])))
      exact (hlog.div_const (Real.log 2)).neg
    have hcont_Rsum : ContinuousOn Rsum (Set.Icc (1 / 10 : ℝ) 1) := by
      have hfun : Rsum = fun lam => R_fn 0 lam + R_fn 1 lam + R_fn 2 lam := by
        funext lam; simp [Rsum, Fin.sum_univ_three]
      rw [hfun]
      exact ((hcont_Rfn 0).add (hcont_Rfn 1)).add (hcont_Rfn 2)
    have hlogb_bound_upper : ∀ (x : ℝ) (k : ℕ), 0 < x → x < (2 : ℝ) ^ (-(k : ℝ)) →
        (k : ℝ) < -Real.logb 2 x := by
      intro x k hx hlt
      have h1 := Real.logb_lt_logb (b := 2) (by norm_num : (1 : ℝ) < 2) hx hlt
      rw [Real.logb_rpow (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≠ 1)] at h1
      linarith
    have hlogb_bound_lower : ∀ (x : ℝ) (k : ℕ), (2 : ℝ) ^ (-(k : ℝ)) < x →
        -Real.logb 2 x < (k : ℝ) := by
      intro x k hgt
      have hpow_pos : 0 < (2 : ℝ) ^ (-(k : ℝ)) := Real.rpow_pos_of_pos (by norm_num) _
      have h1 := Real.logb_lt_logb (b := 2) (by norm_num : (1 : ℝ) < 2) hpow_pos hgt
      rw [Real.logb_rpow (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≠ 1)] at h1
      linarith
    have hpow_neg_nat : ∀ k : ℕ, (2 : ℝ) ^ (-(k : ℝ)) = ((2 : ℝ) ^ k)⁻¹ := fun k => by
      rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2), Real.rpow_natCast]
    have hRsum_lo : 12 < Rsum (1 / 10 : ℝ) := by
      have h10 : (1 : Fin 3) ≠ 0 := by decide
      have h20 : (2 : Fin 3) ≠ 0 := by decide
      have h21 : (2 : Fin 3) ≠ 1 := by decide
      have hu0 : u_fn 0 (1 / 10 : ℝ) < (2 : ℝ) ^ (-((2 : ℕ) : ℝ)) := by
        rw [hpow_neg_nat]; dsimp only [u_fn, c_r7]; simp only [↓reduceIte]
        have hsq : Real.sqrt ((1 / 100 : ℝ) ^ 2 + 8 * (1 / 10)) < 1 + 1 / 100 := by
          rw [Real.sqrt_lt' (by norm_num)]; norm_num
        norm_num at hsq ⊢; linarith
      have hu1 : u_fn 1 (1 / 10 : ℝ) < (2 : ℝ) ^ (-((9 : ℕ) : ℝ)) := by
        rw [hpow_neg_nat]; dsimp only [u_fn, c_r7]; simp only [h10, ↓reduceIte]
        have hsq : Real.sqrt ((100 : ℝ) ^ 2 + 8 * (1 / 10)) < 100 + 4 / 512 := by
          rw [Real.sqrt_lt' (by norm_num)]; norm_num
        norm_num at hsq ⊢; linarith
      have hu2 : u_fn 2 (1 / 10 : ℝ) < (2 : ℝ) ^ (-((2 : ℕ) : ℝ)) := by
        rw [hpow_neg_nat]; dsimp only [u_fn, c_r7]; simp only [h20, h21, ↓reduceIte]
        have hsq : Real.sqrt ((0 : ℝ) ^ 2 + 8 * (1 / 10)) < 1 := by
          rw [Real.sqrt_lt' (by norm_num)]; norm_num
        norm_num at hsq ⊢; linarith
      have h0 := hlogb_bound_upper _ 2 (hu_pos 0 _ (by norm_num)) hu0
      have h1 := hlogb_bound_upper _ 9 (hu_pos 1 _ (by norm_num)) hu1
      have h2 := hlogb_bound_upper _ 2 (hu_pos 2 _ (by norm_num)) hu2
      have hsum_eq : Rsum (1 / 10 : ℝ) = R_fn 0 (1 / 10) + R_fn 1 (1 / 10) + R_fn 2 (1 / 10) := by
        simp [Rsum, Fin.sum_univ_three]
      dsimp only [R_fn] at hsum_eq
      norm_num at h0 h1 h2
      linarith
    have hRsum_hi : Rsum 1 < 12 := by
      have h10 : (1 : Fin 3) ≠ 0 := by decide
      have h20 : (2 : Fin 3) ≠ 0 := by decide
      have h21 : (2 : Fin 3) ≠ 1 := by decide
      have hu0 : (2 : ℝ) ^ (-((1 : ℕ) : ℝ)) < u_fn 0 1 := by
        rw [hpow_neg_nat]; dsimp only [u_fn, c_r7]; simp only [↓reduceIte]
        have hsq : (2 + 1 / 100 : ℝ) < Real.sqrt ((1 / 100 : ℝ) ^ 2 + 8 * 1) := by
          rw [Real.lt_sqrt (by norm_num)]; norm_num
        norm_num at hsq ⊢; linarith
      have hu1 : (2 : ℝ) ^ (-((7 : ℕ) : ℝ)) < u_fn 1 1 := by
        rw [hpow_neg_nat]; dsimp only [u_fn, c_r7]; simp only [h10, ↓reduceIte]
        have hsq : (100 + 4 / 128 : ℝ) < Real.sqrt ((100 : ℝ) ^ 2 + 8 * 1) := by
          rw [Real.lt_sqrt (by norm_num)]; norm_num
        norm_num at hsq ⊢; linarith
      have hu2 : (2 : ℝ) ^ (-((1 : ℕ) : ℝ)) < u_fn 2 1 := by
        rw [hpow_neg_nat]; dsimp only [u_fn, c_r7]; simp only [h20, h21, ↓reduceIte]
        have hsq : (2 : ℝ) < Real.sqrt ((0 : ℝ) ^ 2 + 8 * 1) := by
          rw [Real.lt_sqrt (by norm_num)]; norm_num
        norm_num at hsq ⊢; linarith
      have h0 := hlogb_bound_lower _ 1 hu0
      have h1 := hlogb_bound_lower _ 7 hu1
      have h2 := hlogb_bound_lower _ 1 hu2
      have hsum_eq : Rsum 1 = R_fn 0 1 + R_fn 1 1 + R_fn 2 1 := by
        simp [Rsum, Fin.sum_univ_three]
      dsimp only [R_fn] at hsum_eq
      norm_num at h0 h1 h2
      linarith
    have hivt := intermediate_value_Icc' (show (1 / 10 : ℝ) ≤ 1 by norm_num) hcont_Rsum
      ⟨le_of_lt hRsum_hi, le_of_lt hRsum_lo⟩
    obtain ⟨lamStar, hlam_mem, hlam_sum⟩ := hivt
    have hlam_pos : 0 < lamStar := by linarith [hlam_mem.1]
    let RStar : Fin 3 → ℝ := fun l => R_fn l lamStar
    have hkkt_star : ∀ l : Fin 3,
        2 * ((2 : ℝ) ^ (-RStar l)) ^ 2 + c_r7 l * (2 : ℝ) ^ (-RStar l) = lamStar := by
      intro l
      have hpow_u : (2 : ℝ) ^ (-RStar l) = u_fn l lamStar := by
        dsimp only [RStar, R_fn]
        rw [neg_neg]
        exact Real.rpow_logb (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≠ 1)
          (hu_pos l lamStar hlam_pos)
      rw [hpow_u]
      exact hu_quad l lamStar hlam_pos
    have hprops := huniv RStar lamStar hlam_sum hlam_pos hkkt_star
    exact ⟨RStar, lamStar, hlam_sum, hlam_pos, hkkt_star, hprops.1, hprops.2.1, hprops.2.2⟩

theorem thm_u2_3_concave_mm_monotone_descent {L : ℕ}
    (a c z0 z1 : Fin L → ℝ)
    (hc : ∀ l : Fin L, 0 ≤ c l)
    (hz0 : ∀ l : Fin L, 0 < z0 l)
    (hz1 : ∀ l : Fin L, 0 < z1 l) :
    concaveMMSurrogate a c z0 z0 = concaveMMObj a c z0 ∧
    concaveMMObj a c z1 ≤ concaveMMSurrogate a c z0 z1 ∧
    (concaveMMSurrogate a c z0 z1 ≤ concaveMMSurrogate a c z0 z0 →
      concaveMMObj a c z1 ≤ concaveMMObj a c z0) := by
  have htight : concaveMMSurrogate a c z0 z0 = concaveMMObj a c z0 := by
    unfold concaveMMSurrogate concaveMMObj
    refine Finset.sum_congr rfl fun l _ => ?_
    simp
  have hmaj : concaveMMObj a c z1 ≤ concaveMMSurrogate a c z0 z1 := by
    unfold concaveMMObj concaveMMSurrogate
    refine Finset.sum_le_sum fun l _ => ?_
    have hsq0 : 0 < Real.sqrt (z0 l) := Real.sqrt_pos.mpr (hz0 l)
    have hsqrt_ineq : Real.sqrt (z1 l) ≤ Real.sqrt (z0 l) + (z1 l - z0 l) / (2 * Real.sqrt (z0 l)) := by
      have hsq_nn : 0 ≤ (Real.sqrt (z1 l) - Real.sqrt (z0 l)) ^ 2 := sq_nonneg _
      have h0 := Real.sq_sqrt (le_of_lt (hz0 l))
      have h1 := Real.sq_sqrt (le_of_lt (hz1 l))
      have hnum : 0 ≤ 2 * Real.sqrt (z0 l) * (Real.sqrt (z0 l) - Real.sqrt (z1 l)) + (z1 l - z0 l) := by
        nlinarith
      have hdiv := div_nonneg hnum (le_of_lt (mul_pos (by norm_num : (0 : ℝ) < 2) hsq0))
      have hsimp : (2 * Real.sqrt (z0 l) * (Real.sqrt (z0 l) - Real.sqrt (z1 l)) + (z1 l - z0 l)) /
          (2 * Real.sqrt (z0 l)) =
          Real.sqrt (z0 l) + (z1 l - z0 l) / (2 * Real.sqrt (z0 l)) - Real.sqrt (z1 l) := by
        field_simp [ne_of_gt hsq0]; ring
      linarith
    have hmul := mul_le_mul_of_nonneg_left hsqrt_ineq (hc l)
    linarith
  refine ⟨htight, hmaj, ?_⟩
  intro hstep
  calc concaveMMObj a c z1 ≤ concaveMMSurrogate a c z0 z1 := hmaj
    _ ≤ concaveMMSurrogate a c z0 z0 := hstep
    _ = concaveMMObj a c z0 := htight
