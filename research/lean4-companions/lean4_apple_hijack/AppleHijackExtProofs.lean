/-
  AppleHijackExtProofs.lean
  =========================
  Complete, machine-checked Lean 4.36 proofs for Groups E, F, G, H (11 theorems
  extending the 14-theorem Groups A–D suite in `AppleHijackProofs.lean` to 25
  theorems total, matching `AppleHijackExtSpec.lean` declaration-for-declaration).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import AppleHijackExtDefs
import AppleHijackProofs
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

open scoped BigOperators

namespace AppleHijack

/-! ### Group E: Hardware RT Inflated-AABB Straddle, Allen Intervals, & Paraboloid-Dual VQ (`fs-rmzy`) -/

private lemma sqrt3_pos : (0 : ℝ) < Real.sqrt 3 :=
  Real.sqrt_pos.mpr (by norm_num)

private lemma slabTLo_eq (p lo : Fin 3 → ℝ) (ε_r ε_b : ℝ) (i : Fin 3) :
    slabTLo p lo ε_r ε_b i = (lo i - ε_b - p i) * Real.sqrt 3 + ε_r := by
  have hne : Real.sqrt 3 ≠ 0 := ne_of_gt sqrt3_pos
  unfold slabTLo diagDir
  field_simp [hne]
  ring

private lemma slabTHi_eq (p hi : Fin 3 → ℝ) (ε_r ε_b : ℝ) (i : Fin 3) :
    slabTHi p hi ε_r ε_b i = (hi i + ε_b - p i) * Real.sqrt 3 + ε_r := by
  have hne : Real.sqrt 3 ≠ 0 := ne_of_gt sqrt3_pos
  unfold slabTHi diagDir
  field_simp [hne]
  ring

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
  have hsq : (0 : ℝ) < Real.sqrt 3 := sqrt3_pos
  have hne : Real.sqrt 3 ≠ 0 := ne_of_gt hsq
  have hεb_pos : 0 < ε_b := lt_of_le_of_lt hεfp hεb
  have hStrict :
      inBox3 p lo hi →
        ∀ tLoHat tHiHat : Fin 3 → ℝ,
          (∀ i : Fin 3, |tLoHat i - slabTLo p lo ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) →
          (∀ i : Fin 3, |tHiHat i - slabTHi p hi ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) →
          slabStrictHit tLoHat tHiHat ε_r := by
    intro hbox tLoHat tHiHat hloErr hhiErr
    have hlo_lt : ∀ i : Fin 3, tLoHat i < ε_r := by
      intro i
      have h1 := (abs_le.mp (hloErr i)).2
      have h2 := slabTLo_eq p lo ε_r ε_b i
      have h3 := (hbox i).1
      nlinarith
    have hhi_gt : ∀ i : Fin 3, ε_r < tHiHat i := by
      intro i
      have h1 := (abs_le.mp (hhiErr i)).1
      have h2 := slabTHi_eq p hi ε_r ε_b i
      have h3 := (hbox i).2
      nlinarith
    unfold slabStrictHit max3 min3
    have hmax_lt : max 0 (max (max (tLoHat 0) (tLoHat 1)) (tLoHat 2)) < ε_r := by
      refine max_lt hεr (max_lt (max_lt (hlo_lt 0) (hlo_lt 1)) (hlo_lt 2))
    have hmin_gt : ε_r < min (2 * ε_r) (min (min (tHiHat 0) (tHiHat 1)) (tHiHat 2)) := by
      refine lt_min (by linarith) (lt_min (lt_min (hhi_gt 0) (hhi_gt 1)) (hhi_gt 2))
    exact lt_trans hmax_lt hmin_gt
  refine ⟨?_, hStrict, ?_, ?_, ?_⟩
  · constructor
    · funext i
      unfold diagRayPoint
      ring
    · intro i
      constructor
      · unfold diagRayPoint slabTLo diagDir
        field_simp [hne]
        ring
      · unfold diagRayPoint slabTHi diagDir
        field_simp [hne]
        ring
  · intro tLoHat tHiHat hloErr hhiErr
    refine ⟨fun h => h.2, fun hbox => ⟨le_of_lt (hStrict hbox tLoHat tHiHat hloErr hhiErr), hbox⟩⟩
  · intro δ hδ
    let lom : Fin 3 → ℝ := fun _ => 0
    let him : Fin 3 → ℝ := fun _ => 1
    let pm : Fin 3 → ℝ := fun i => if i = 0 then 0 else 1
    let tLoHat : Fin 3 → ℝ := fun i => slabTLo pm lom ε_r 0 i + δ
    let tHiHat : Fin 3 → ℝ := fun i => slabTHi pm him ε_r 0 i - δ
    refine ⟨pm, lom, him, tLoHat, tHiHat, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i
      fin_cases i <;> norm_num [pm, lom, him]
    · intro i
      norm_num [lom, him]
    · refine ⟨0, 1, ?_, ?_⟩
      · simp [pm, lom]
      · simp [pm, him]
    · intro i
      dsimp [tLoHat]
      rw [add_sub_cancel_left, abs_of_pos hδ]
    · intro i
      dsimp [tHiHat]
      rw [sub_sub_cancel_left, abs_neg, abs_of_pos hδ]
    · intro hhit
      unfold slabHit max3 min3 at hhit
      have htlo0 : tLoHat 0 = ε_r + δ := by
        dsimp [tLoHat]
        rw [slabTLo_eq]
        simp [pm, lom]
      have hthi1 : tHiHat 1 = ε_r - δ := by
        dsimp [tHiHat]
        rw [slabTHi_eq]
        simp [pm, him]
      have hle1 : tLoHat 0 ≤ max 0 (max (max (tLoHat 0) (tLoHat 1)) (tLoHat 2)) :=
        le_trans (le_trans (le_max_left _ _) (le_max_left _ _)) (le_max_right _ _)
      have hle2 : min (2 * ε_r) (min (min (tHiHat 0) (tHiHat 1)) (tHiHat 2)) ≤ tHiHat 1 :=
        le_trans (min_le_right _ _) (le_trans (min_le_left _ _) (min_le_right _ _))
      linarith
  · intro hlohi
    let p_out : Fin 3 → ℝ := fun i => if i = 0 then hi 0 + ε_b / 2 else lo i
    refine ⟨p_out, ?_, ?_⟩
    · intro hbox
      have h0 := (hbox 0).2
      dsimp [p_out] at h0
      linarith
    · have hlo_lt : ∀ i : Fin 3, slabTLo p_out lo ε_r ε_b i < ε_r := by
        intro i
        rw [slabTLo_eq]
        fin_cases i
        · dsimp [p_out]; have := hlohi 0; nlinarith
        · dsimp [p_out]; nlinarith
        · dsimp [p_out]; nlinarith
      have hhi_gt : ∀ i : Fin 3, ε_r < slabTHi p_out hi ε_r ε_b i := by
        intro i
        rw [slabTHi_eq]
        fin_cases i
        · dsimp [p_out]; nlinarith
        · dsimp [p_out]; have := hlohi 1; nlinarith
        · dsimp [p_out]; have := hlohi 2; nlinarith
      unfold slabStrictHit max3 min3
      exact lt_trans
        (max_lt hεr (max_lt (max_lt (hlo_lt 0) (hlo_lt 1)) (hlo_lt 2)))
        (lt_min (by linarith) (lt_min (lt_min (hhi_gt 0) (hhi_gt 1)) (hhi_gt 2)))

theorem thm_E2_allen_interval_aabb_bijection
    (M_lo M_hi a b q_lo q_hi c_lo c_hi attr : ℝ)
    (haM : M_lo ≤ a) (hab : a ≤ b) (hbM : b ≤ M_hi)
    (hqM : M_lo ≤ q_lo) (hq : q_lo ≤ q_hi) (hqM' : q_hi ≤ M_hi) :
    (M_lo ≤ b ∧ a ≤ M_hi) ∧
    (((∃ x : ℝ, a ≤ x ∧ x ≤ b ∧ q_lo ≤ x ∧ x ≤ q_hi) ∧ (c_lo ≤ attr ∧ attr ≤ c_hi)) ↔
      inBox3 (fun i => match i with | 0 => q_lo | 1 => q_hi | 2 => attr)
             (fun i => match i with | 0 => M_lo | 1 => a    | 2 => c_lo)
             (fun i => match i with | 0 => b    | 1 => M_hi | 2 => c_hi)) := by
  refine ⟨⟨le_trans haM hab, le_trans hab hbM⟩, ?_⟩
  constructor
  · rintro ⟨⟨x, hax, hxb, hqx, hxq⟩, hc⟩ i
    fin_cases i <;> dsimp <;> constructor <;> linarith
  · intro hbox
    have h0 := hbox 0
    have h1 := hbox 1
    have h2 := hbox 2
    dsimp at h0 h1 h2
    refine ⟨⟨max a q_lo, le_max_left _ _, max_le hab h0.2, le_max_right _ _, max_le h1.1 hq⟩, h2⟩

theorem thm_E3_paraboloid_dual_voronoi_equivalence
    {D K : ℕ} (x : Fin D → ℝ) (c : Fin K → (Fin D → ℝ)) (R : Fin K → ℝ) (lam : ℝ) :
    (∀ k : Fin K, rdDist x (c k) (lam * R k) = l2NormSq x + dualPlane x (c k) (lam * R k)) ∧
    (∀ i j : Fin K,
      rdDist x (c i) (lam * R i) ≤ rdDist x (c j) (lam * R j) ↔
      dualPlane x (c i) (lam * R i) ≤ dualPlane x (c j) (lam * R j)) ∧
    (∀ kStar : Fin K,
      (∀ k : Fin K, rdDist x (c kStar) (lam * R kStar) ≤ rdDist x (c k) (lam * R k)) ↔
      (∀ k : Fin K, dualPlane x (c kStar) (lam * R kStar) ≤ dualPlane x (c k) (lam * R k))) := by
  have heq : ∀ k : Fin K,
      rdDist x (c k) (lam * R k) = l2NormSq x + dualPlane x (c k) (lam * R k) := by
    intro k
    unfold rdDist dualPlane l2NormSq innerProd
    have hsum : (∑ d : Fin D, (x d - c k d) ^ 2) =
        (∑ d : Fin D, (x d) ^ 2) + (∑ d : Fin D, (c k d) ^ 2) -
        2 * (∑ d : Fin D, c k d * x d) := by
      have hexp : ∀ d : Fin D,
          (x d - c k d) ^ 2 = ((x d) ^ 2 + (c k d) ^ 2) - 2 * (c k d * x d) := fun d => by ring
      simp_rw [hexp, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hsum]
    ring
  refine ⟨heq, ?_, ?_⟩
  · intro i j
    rw [heq i, heq j]
    constructor <;> intro h <;> linarith
  · intro kStar
    constructor <;> intro h k
    · have hk := h k
      rw [heq kStar, heq k] at hk
      linarith
    · have hk := h k
      rw [heq kStar, heq k]
      linarith

/-! ### Group F: Exact Bit-Packed NEON `despeckle_8nbr` & `CC4_bool_xor` (`fs-z8il`) -/

private lemma testBit_bool_add_two_mul_zero (a : Bool) (n : ℕ) :
    (a.toNat + 2 * n).testBit 0 = a := by
  cases a <;> simp [Nat.testBit_zero]

private lemma testBit_bool_add_two_mul_succ (a : Bool) (n k : ℕ) :
    (a.toNat + 2 * n).testBit (k + 1) = n.testBit k := by
  rw [Nat.testBit_succ]
  have hdiv : (a.toNat + 2 * n) / 2 = n := by cases a <;> (simp only [Bool.toNat_false, Bool.toNat_true]; omega)
  rw [hdiv]

private lemma bv8OfFn_getLsbD (f : Fin 8 → Bool) (b : Fin 8) :
    (bv8OfFn f).getLsbD b.1 = f b := by
  unfold bv8OfFn
  rw [BitVec.getLsbD_ofNat]
  have hb : b.1 < 8 := b.2
  simp only [hb, decide_true, Bool.true_and]
  fin_cases b
  · exact testBit_bool_add_two_mul_zero _ _
  · rw [testBit_bool_add_two_mul_succ]; exact testBit_bool_add_two_mul_zero _ _
  · simp only [testBit_bool_add_two_mul_succ, testBit_bool_add_two_mul_zero]; rfl
  · simp only [testBit_bool_add_two_mul_succ, testBit_bool_add_two_mul_zero]; rfl
  · simp only [testBit_bool_add_two_mul_succ, testBit_bool_add_two_mul_zero]; rfl
  · simp only [testBit_bool_add_two_mul_succ, testBit_bool_add_two_mul_zero]; rfl
  · simp only [testBit_bool_add_two_mul_succ, testBit_bool_add_two_mul_zero]; rfl
  · simp only [testBit_bool_add_two_mul_succ]
    change (f 7).toNat.testBit 0 = f 7
    cases f 7 <;> rfl

private def imgInt (img : ℕ → ℕ → Bool) (H W : ℕ) (yi xi : Int) : Bool :=
  if 0 ≤ yi ∧ yi < (H : Int) ∧ 0 ≤ xi ∧ xi < (W : Int) then
    img yi.toNat xi.toNat
  else
    false

private lemma imgAt_eq_imgInt (img : ℕ → ℕ → Bool) (H W y x : ℕ) :
    imgAt img H W y x = imgInt img H W (y : Int) (x : Int) := by
  unfold imgAt imgInt
  simp

private lemma imgNbr_eq_imgInt (img : ℕ → ℕ → Bool) (H W y x : ℕ) (dy dx : Int) :
    imgNbr img H W y x dy dx = imgInt img H W ((y : Int) + dy) ((x : Int) + dx) := rfl

private lemma packByte_getLsbD (img : ℕ → ℕ → Bool) (H W : ℕ) (yi bi : Int) (b : Fin 8) :
    (packByte img H W yi bi).getLsbD b.1 = imgInt img H W yi (bi * 8 + (b.1 : Int)) := by
  unfold packByte
  rw [bv8OfFn_getLsbD]
  unfold imgAt imgInt
  have hb8 : b.1 < 8 := b.2
  by_cases hbi : 0 ≤ bi
  · have hxi_nn : 0 ≤ bi * 8 + (b.1 : Int) := by omega
    have hxi_toNat : (bi * 8 + (b.1 : Int)).toNat = bi.toNat * 8 + b.1 := by omega
    by_cases hy1 : 0 ≤ yi
    · by_cases hy2 : yi < (H : Int)
      · have hy_toNat : yi.toNat < H := by omega
        by_cases hx : bi.toNat * 8 + b.1 < W
        · have hxI : bi * 8 + (b.1 : Int) < (W : Int) := by omega
          simp [hbi, hy1, hy2, hy_toNat, hx, hxi_nn, hxI, hxi_toNat]
        · have hxI : ¬ (bi * 8 + (b.1 : Int) < (W : Int)) := by omega
          simp [hbi, hy1, hy2, hy_toNat, hx, hxI]
      · simp [hbi, hy1, hy2]
    · simp [hbi, hy1]
  · have hxi_neg : ¬ (0 ≤ bi * 8 + (b.1 : Int)) := by omega
    simp [hbi, hxi_neg]

private lemma shl1_or_shr7_getLsbD (v vl : BitVec 8) (b : Fin 8) :
    ((v <<< 1) ||| (vl >>> 7)).getLsbD b.1 =
      if b.1 = 0 then vl.getLsbD 7 else v.getLsbD (b.1 - 1) := by
  fin_cases b <;> simp

private lemma shr1_or_shl7_getLsbD (v vr : BitVec 8) (b : Fin 8) :
    ((v >>> 1) ||| (vr <<< 7)).getLsbD b.1 =
      if b.1 = 7 then vr.getLsbD 0 else v.getLsbD (b.1 + 1) := by
  fin_cases b <;> simp

private lemma packByte_shl1_shr7_getLsbD (img : ℕ → ℕ → Bool) (H W : ℕ) (yi bi : Int) (b : Fin 8) :
    ((packByte img H W yi bi <<< 1) ||| (packByte img H W yi (bi - 1) >>> 7)).getLsbD b.1 =
      imgInt img H W yi (bi * 8 + (b.1 : Int) - 1) := by
  rw [shl1_or_shr7_getLsbD]
  split_ifs with h0
  · rw [show (7 : ℕ) = (7 : Fin 8).1 from rfl, packByte_getLsbD]
    congr 1; omega
  · have hb_pos : 1 ≤ b.1 := by omega
    have hb_lt : b.1 - 1 < 8 := by omega
    rw [show b.1 - 1 = (⟨b.1 - 1, hb_lt⟩ : Fin 8).1 from rfl, packByte_getLsbD]
    congr 1
    dsimp only
    omega

private lemma packByte_shr1_shl7_getLsbD (img : ℕ → ℕ → Bool) (H W : ℕ) (yi bi : Int) (b : Fin 8) :
    ((packByte img H W yi bi >>> 1) ||| (packByte img H W yi (bi + 1) <<< 7)).getLsbD b.1 =
      imgInt img H W yi (bi * 8 + (b.1 : Int) + 1) := by
  rw [shr1_or_shl7_getLsbD]
  split_ifs with h7
  · rw [show (0 : ℕ) = (0 : Fin 8).1 from rfl, packByte_getLsbD]
    congr 1; omega
  · have hb_lt : b.1 + 1 < 8 := by omega
    rw [show b.1 + 1 = (⟨b.1 + 1, hb_lt⟩ : Fin 8).1 from rfl, packByte_getLsbD]
    congr 1
    dsimp only
    omega

private lemma tailMask_getLsbD (W : ℕ) (b : Fin 8) :
    (tailMask W).getLsbD b.1 = if W % 8 = 0 then true else decide (b.1 < W % 8) := by
  unfold tailMask
  split_ifs with h0
  · fin_cases b <;> decide
  · have hm : W % 8 ∈ ({1, 2, 3, 4, 5, 6, 7} : Finset ℕ) := by
      have hlt : W % 8 < 8 := Nat.mod_lt W (by decide)
      have hpos : 0 < W % 8 := Nat.pos_of_ne_zero h0
      simp; omega
    simp only [Finset.mem_insert, Finset.mem_singleton] at hm
    rcases hm with h | h | h | h | h | h | h <;> rw [h] <;> fin_cases b <;> decide

private lemma lastBitMask_getLsbD (W : ℕ) (b : Fin 8) :
    (lastBitMask W).getLsbD b.1 = decide (b.1 = (W - 1) % 8) := by
  unfold lastBitMask
  have hm : (W - 1) % 8 < 8 := Nat.mod_lt _ (by decide)
  have hmem : (W - 1) % 8 ∈ ({0, 1, 2, 3, 4, 5, 6, 7} : Finset ℕ) := by simp; omega
  simp only [Finset.mem_insert, Finset.mem_singleton] at hmem
  rcases hmem with h | h | h | h | h | h | h | h <;> rw [h] <;> fin_cases b <;> decide

theorem thm_F1_bitpacked_despeckle_exact
    (img : ℕ → ℕ → Bool) (H W y bx : ℕ) (b : Fin 8) :
    (despecklePackedByte img H W y bx).getLsbD b.1 =
      despeckleScalar img H W y (bx * 8 + b.1) := by
  have hrb : rowBytes W = (W + 7) / 8 := rfl
  let x : ℕ := bx * 8 + b.1
  have hxi : ((bx : Int) * 8 + (b.1 : Int)) = (x : Int) := by
    change (bx : Int) * 8 + (b.1 : Int) = ((bx * 8 + b.1 : ℕ) : Int)
    omega
  change (despecklePackedByte img H W y bx).getLsbD b.1 = despeckleScalar img H W y x
  unfold despecklePackedByte despeckleScalar
  dsimp only
  -- Strip the redundant `tailMask W` on `bx + 1 = rowBytes W` (`c` already zeroes `x ≥ W`)
  have hstrip : ∀ (nbr : BitVec 8),
      ((if bx + 1 = rowBytes W then (packByte img H W (y : Int) (bx : Int) &&& nbr) &&& tailMask W
        else packByte img H W (y : Int) (bx : Int) &&& nbr).getLsbD b.1) =
      (packByte img H W (y : Int) (bx : Int) &&& nbr).getLsbD b.1 := by
    intro nbr
    split_ifs with hlast
    · rw [BitVec.getLsbD_and, BitVec.getLsbD_and, packByte_getLsbD, tailMask_getLsbD]
      by_cases hxW : bx * 8 + b.1 < W
      · have htm : (if W % 8 = 0 then true else decide (b.1 < W % 8)) = true := by
          split_ifs with hm
          · rfl
          · have hb8 : b.1 < 8 := b.2
            have : bx = (W - 1) / 8 := by omega
            simp only [decide_eq_true_eq]
            omega
        rw [htm, Bool.and_true]
      · have hc0 : imgInt img H W (y : Int) ((bx : Int) * 8 + (b.1 : Int)) = false := by
          unfold imgInt
          have : ¬ ((bx : Int) * 8 + (b.1 : Int) < (W : Int)) := by omega
          simp [this]
        rw [hc0, Bool.false_and, Bool.false_and]
    · rfl
  rw [hstrip]
  -- Distribute `getLsbD` through `&&&`, `|||`, `<<<`, `>>>`
  have hshl :
      ((((packByte img H W ((y : Int) - 1) (bx : Int) |||
          packByte img H W ((y : Int) + 1) (bx : Int)) |||
          packByte img H W (y : Int) (bx : Int)) <<< 1) |||
        (((packByte img H W ((y : Int) - 1) ((bx : Int) - 1) |||
          packByte img H W ((y : Int) + 1) ((bx : Int) - 1)) |||
          packByte img H W (y : Int) ((bx : Int) - 1)) >>> 7)).getLsbD b.1 =
      (imgInt img H W ((y : Int) - 1) ((x : Int) - 1) ||
       imgInt img H W ((y : Int) + 1) ((x : Int) - 1) ||
       imgInt img H W (y : Int)       ((x : Int) - 1)) := by
    rw [shl1_or_shr7_getLsbD]
    split_ifs with h0
    · rw [BitVec.getLsbD_or, BitVec.getLsbD_or, show (7 : ℕ) = (7 : Fin 8).1 from rfl,
          packByte_getLsbD, packByte_getLsbD, packByte_getLsbD]
      have heq : ((bx : Int) - 1) * 8 + ((7 : Fin 8).1 : Int) = (x : Int) - 1 := by
        dsimp [x]; omega
      rw [heq]
    · have hb_lt : b.1 - 1 < 8 := by omega
      let bp : Fin 8 := ⟨b.1 - 1, hb_lt⟩
      rw [BitVec.getLsbD_or, BitVec.getLsbD_or, show b.1 - 1 = bp.1 from rfl,
          packByte_getLsbD, packByte_getLsbD, packByte_getLsbD]
      have heq : (bx : Int) * 8 + (bp.1 : Int) = (x : Int) - 1 := by
        dsimp [x, bp]; omega
      rw [heq]
  have hshr :
      ((((packByte img H W ((y : Int) - 1) (bx : Int) |||
          packByte img H W ((y : Int) + 1) (bx : Int)) |||
          packByte img H W (y : Int) (bx : Int)) >>> 1) |||
        (((packByte img H W ((y : Int) - 1) ((bx : Int) + 1) |||
          packByte img H W ((y : Int) + 1) ((bx : Int) + 1)) |||
          packByte img H W (y : Int) ((bx : Int) + 1)) <<< 7)).getLsbD b.1 =
      (imgInt img H W ((y : Int) - 1) ((x : Int) + 1) ||
       imgInt img H W ((y : Int) + 1) ((x : Int) + 1) ||
       imgInt img H W (y : Int)       ((x : Int) + 1)) := by
    rw [shr1_or_shl7_getLsbD]
    split_ifs with h7
    · rw [BitVec.getLsbD_or, BitVec.getLsbD_or, show (0 : ℕ) = (0 : Fin 8).1 from rfl,
          packByte_getLsbD, packByte_getLsbD, packByte_getLsbD]
      have heq : ((bx : Int) + 1) * 8 + ((0 : Fin 8).1 : Int) = (x : Int) + 1 := by
        dsimp [x]; omega
      rw [heq]
    · have hb_lt : b.1 + 1 < 8 := by omega
      let bn : Fin 8 := ⟨b.1 + 1, hb_lt⟩
      rw [BitVec.getLsbD_or, BitVec.getLsbD_or, show b.1 + 1 = bn.1 from rfl,
          packByte_getLsbD, packByte_getLsbD, packByte_getLsbD]
      have heq : (bx : Int) * 8 + (bn.1 : Int) = (x : Int) + 1 := by
        dsimp [x, bn]; omega
      rw [heq]
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_or, hshl, hshr, packByte_getLsbD, hxi,
             imgAt_eq_imgInt, imgNbr_eq_imgInt]
  have hsub1 : ((y : Int) + -1) = (y : Int) - 1 := by ring
  have hsub2 : ((x : Int) + -1) = (x : Int) - 1 := by ring
  have hadd0 : ((y : Int) + 0) = (y : Int) := by ring
  have hadd0x : ((x : Int) + 0) = (x : Int) := by ring
  simp only [hsub1, hsub2, hadd0, hadd0x]
  -- Normalize the 8-way Boolean disjunction
  generalize imgInt img H W (y : Int) (x : Int) = c0
  generalize imgInt img H W ((y : Int) - 1) ((x : Int) - 1) = a1
  generalize imgInt img H W ((y : Int) - 1) (x : Int) = a2
  generalize imgInt img H W ((y : Int) - 1) ((x : Int) + 1) = a3
  generalize imgInt img H W (y : Int) ((x : Int) - 1) = a4
  generalize imgInt img H W (y : Int) ((x : Int) + 1) = a5
  generalize imgInt img H W ((y : Int) + 1) ((x : Int) - 1) = a6
  generalize imgInt img H W ((y : Int) + 1) (x : Int) = a7
  generalize imgInt img H W ((y : Int) + 1) ((x : Int) + 1) = a8
  cases c0 <;> cases a1 <;> cases a2 <;> cases a3 <;> cases a4 <;>
    cases a5 <;> cases a6 <;> cases a7 <;> cases a8 <;> rfl

/-- Byte-to-pixel flattening: summing 8 lanes across `n` bytes equals summing over `[0, n*8)`. -/
private lemma sum_range_bytes_eq (n : ℕ) (f : ℕ → ℕ) :
    (∑ bx ∈ Finset.range n, ∑ b : Fin 8, f (bx * 8 + b.1)) =
      ∑ x ∈ Finset.range (n * 8), f x := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih, show (k + 1) * 8 = k * 8 + 8 from by ring,
        Finset.sum_range_add, Fin.sum_univ_eq_sum_range (fun b => f (k * 8 + b)) 8]

/-- Byte-to-pixel flattening over `rowBytes W` when `f` vanishes for `x ≥ W`. -/
private lemma sum_rowBytes_eq_of_zero_ge (W : ℕ) (f : ℕ → ℕ) (hf : ∀ x, W ≤ x → f x = 0) :
    (∑ bx ∈ Finset.range (rowBytes W), ∑ b : Fin 8, f (bx * 8 + b.1)) =
      ∑ x ∈ Finset.range W, f x := by
  rw [sum_range_bytes_eq]
  have hle : W ≤ rowBytes W * 8 := by unfold rowBytes; omega
  rw [← Finset.sum_range_add_sum_Ico f hle]
  have htail : ∑ x ∈ Finset.Ico W (rowBytes W * 8), f x = 0 := by
    apply Finset.sum_eq_zero
    intro x hx
    exact hf x (Finset.mem_Ico.mp hx).1
  rw [htail, add_zero]

private lemma neonVecEnd_le_rowBytes (W : ℕ) : neonVecEnd W ≤ rowBytes W := by
  unfold neonVecEnd rowBytes
  dsimp only
  split_ifs <;> omega

private lemma packByte_and_lastBitMask_ne_zero (cln : ℕ → ℕ → Bool) (H W y : ℕ)
    (hy : y < H) (hW : 1 ≤ W) :
    ((packByte cln H W (y : Int) (((W - 1) / 8 : ℕ) : Int) &&& lastBitMask W) ≠ 0#8) ↔
      cln y (W - 1) = true := by
  let lastByte := (W - 1) / 8
  let lastBit : Fin 8 := ⟨(W - 1) % 8, Nat.mod_lt _ (by decide)⟩
  have hcoord : (lastByte : Int) * 8 + (lastBit.1 : Int) = ((W - 1 : ℕ) : Int) := by
    dsimp [lastByte, lastBit]; omega
  constructor
  · intro hne
    by_contra hfalse
    have hcf : cln y (W - 1) = false := Bool.eq_false_iff.mpr hfalse
    apply hne
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have hi8 : i < 8 := hi
    let bf : Fin 8 := ⟨i, hi8⟩
    change (packByte cln H W (y : Int) (lastByte : Int) &&& lastBitMask W).getLsbD bf.1 =
      (0#8).getLsbD bf.1
    rw [BitVec.getLsbD_and, BitVec.getLsbD_zero, packByte_getLsbD, lastBitMask_getLsbD]
    by_cases heq : bf.1 = (W - 1) % 8
    · have hbi : (lastByte : Int) * 8 + (bf.1 : Int) = ((W - 1 : ℕ) : Int) := by
        rw [heq]; exact hcoord
      rw [hbi]
      unfold imgInt
      have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                (0 : Int) ≤ ((W - 1 : ℕ) : Int) ∧ ((W - 1 : ℕ) : Int) < (W : Int) := by omega
      simp [h1, hcf]
    · simp [heq]
  · intro htrue hzero
    have hbit := congrArg (fun v : BitVec 8 => v.getLsbD lastBit.1) hzero
    rw [BitVec.getLsbD_and, BitVec.getLsbD_zero, packByte_getLsbD, lastBitMask_getLsbD] at hbit
    rw [hcoord] at hbit
    unfold imgInt at hbit
    have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
              (0 : Int) ≤ ((W - 1 : ℕ) : Int) ∧ ((W - 1 : ℕ) : Int) < (W : Int) := by omega
    simp [h1, htrue, lastBit] at hbit

private lemma packByte_and_one_ne_zero (cln : ℕ → ℕ → Bool) (H W y : ℕ)
    (hy : y < H) (hW : 1 ≤ W) :
    ((packByte cln H W (y : Int) 0 &&& 1#8) ≠ 0#8) ↔ cln y 0 = true := by
  constructor
  · intro hne
    by_contra hfalse
    have hcf : cln y 0 = false := Bool.eq_false_iff.mpr hfalse
    apply hne
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_and, BitVec.getLsbD_zero]
    by_cases hi0 : i = 0
    · subst hi0
      rw [show (0 : ℕ) = (0 : Fin 8).1 from rfl, packByte_getLsbD]
      unfold imgInt
      have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                (0 : Int) ≤ (0 : Int) ∧ (0 : Int) < (W : Int) := by omega
      simp [h1, hcf]
    · have hbit1 : (1#8).getLsbD i = false := by
        have hmem : i ∈ ({1, 2, 3, 4, 5, 6, 7} : Finset ℕ) := by simp; omega
        simp only [Finset.mem_insert, Finset.mem_singleton] at hmem
        rcases hmem with h | h | h | h | h | h | h <;> rw [h] <;> decide
      rw [hbit1, Bool.and_false]
  · intro htrue hzero
    have hbit := congrArg (fun v : BitVec 8 => v.getLsbD 0) hzero
    rw [BitVec.getLsbD_and, BitVec.getLsbD_zero,
        show (0 : ℕ) = (0 : Fin 8).1 from rfl, packByte_getLsbD] at hbit
    unfold imgInt at hbit
    have h0eq : (0 : Int) * 8 + ((0 : Fin 8).1 : Int) = (0 : Int) := rfl
    rw [h0eq] at hbit
    have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
              (0 : Int) ≤ (0 : Int) ∧ (0 : Int) < (W : Int) := by omega
    have hone : (1#8).getLsbD (0 : Fin 8).1 = true := rfl
    rw [hone, Bool.and_true] at hbit
    simp only [h1, and_self, ↓reduceIte, Int.toNat_natCast, Int.toNat_zero, htrue] at hbit
    exact Bool.noConfusion hbit

private lemma hMask_lastByte_getLsbD (W : ℕ) (hW : 1 ≤ W) (b : Fin 8) :
    (tailMask W &&& ~~~lastBitMask W).getLsbD b.1 =
      decide (((W - 1) / 8) * 8 + b.1 < W - 1) := by
  rw [BitVec.getLsbD_and, BitVec.getLsbD_not, tailMask_getLsbD, lastBitMask_getLsbD]
  have hb8 : b.1 < 8 := b.2
  simp only [hb8, decide_true, Bool.true_and]
  split_ifs with h0
  · have hmod : (W - 1) % 8 = 7 := by omega
    rw [hmod]
    by_cases h7 : b.1 = 7
    · simp [h7]; omega
    · simp [h7]; omega
  · by_cases hlt : b.1 < W % 8
    · by_cases heq : b.1 = (W - 1) % 8
      · simp [heq]; omega
      · simp [hlt, heq]; omega
    · simp [hlt]; omega

private lemma sum_range_pred_if (H : ℕ) (hH : 1 ≤ H) (f : ℕ → ℕ) :
    (∑ y ∈ Finset.range H, if y + 1 < H then f y else 0) =
      ∑ y ∈ Finset.range (H - 1), f y := by
  have hH' : H = (H - 1) + 1 := by omega
  conv_lhs => arg 1; rw [hH']
  rw [Finset.sum_range_succ]
  have hlast : ¬ ((H - 1) + 1 < H) := by omega
  simp only [hlast, ↓reduceIte, add_zero]
  apply Finset.sum_congr rfl
  intro y hy
  have hy' : y < H - 1 := Finset.mem_range.mp hy
  have hlt : y + 1 < H := by omega
  simp only [hlt, ↓reduceIte]

theorem thm_F2_bitpacked_cc4_vec_tail_exact
    (cln : ℕ → ℕ → Bool) (H W : ℕ) (hH : 1 ≤ H) (hW : 1 ≤ W) :
    packedCC4WithVecEnd cln H W (neonVecEnd W) =
      (scalarInk cln H W, scalarH cln H W + scalarV cln H W,
       scalarD1 cln H W + scalarD2 cln H W) := by
  let rb := rowBytes W
  let vecEnd := neonVecEnd W
  let lastByte := (W - 1) / 8
  have hvec_le : vecEnd ≤ rb := neonVecEnd_le_rowBytes W
  have hlast_eq : lastByte = rb - 1 := by
    dsimp [lastByte, rb]; unfold rowBytes; omega
  have hrb_pos : 1 ≤ rb := by dsimp [rb]; unfold rowBytes; omega
  have hlast_lt_rb : lastByte < rb := by omega
  -- Key property of `neonVecEnd W`: whenever `W % 8 ≠ 0`, `lastByte` stays in the masked tail
  have hpartial_tail : W % 8 ≠ 0 → vecEnd ≤ lastByte := by
    intro hmod
    dsimp [vecEnd, lastByte]
    unfold neonVecEnd rowBytes
    dsimp only
    simp only [hmod, ↓reduceIte]
    omega
  -- Per-row exact identities for every `y < H`
  have hRowInk : ∀ y ∈ Finset.range H,
      (∑ x ∈ Finset.range vecEnd, popcnt8 (packByte cln H W (y : Int) (x : Int))) +
      (∑ x ∈ Finset.Ico vecEnd rb, popcnt8 (packByte cln H W (y : Int) (x : Int))) =
      ∑ x ∈ Finset.range W, (cln y x).toNat := by
    intro y hy
    have hyH : y < H := Finset.mem_range.mp hy
    rw [Finset.sum_range_add_sum_Ico _ hvec_le]
    unfold popcnt8
    simp_rw [packByte_getLsbD]
    have heq := sum_rowBytes_eq_of_zero_ge W (fun px => (imgInt cln H W (y : Int) (px : Int)).toNat)
      (fun px hpx => by
        unfold imgInt
        have hlt : ¬ ((px : Int) < (W : Int)) := by omega
        simp only [hlt, and_false, ↓reduceIte, Bool.toNat_false])
    have hcongr : (∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
        (imgInt cln H W (y : Int) ((bx : Int) * 8 + (b.1 : Int))).toNat) =
        ∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
          (imgInt cln H W (y : Int) ((bx * 8 + b.1 : ℕ) : Int)).toNat := by
      apply Finset.sum_congr rfl; intro bx _
      apply Finset.sum_congr rfl; intro b _
      have h1 : (bx : Int) * 8 + (b.1 : Int) = ((bx * 8 + b.1 : ℕ) : Int) := by omega
      rw [h1]
    rw [hcongr, heq]
    apply Finset.sum_congr rfl; intro px hpx
    have hpxW : px < W := Finset.mem_range.mp hpx
    unfold imgInt
    have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
              (0 : Int) ≤ (px : Int) ∧ (px : Int) < (W : Int) := by omega
    simp [h1]
  have hRowV : ∀ y ∈ Finset.range H,
      (if y + 1 < H then ∑ x ∈ Finset.range vecEnd,
        popcnt8 (packByte cln H W (y : Int) (x : Int) ^^^
                 packByte cln H W ((y : Int) + 1) (x : Int)) else 0) +
      (if y + 1 < H then ∑ x ∈ Finset.Ico vecEnd rb,
        popcnt8 (packByte cln H W (y : Int) (x : Int) ^^^
                 packByte cln H W ((y : Int) + 1) (x : Int)) else 0) =
      if y + 1 < H then ∑ x ∈ Finset.range W, (cln y x != cln (y + 1) x).toNat else 0 := by
    intro y hy
    have hyH : y < H := Finset.mem_range.mp hy
    by_cases hy1 : y + 1 < H
    · simp only [hy1, ↓reduceIte]
      rw [Finset.sum_range_add_sum_Ico _ hvec_le]
      unfold popcnt8
      simp_rw [BitVec.getLsbD_xor, packByte_getLsbD]
      have heq := sum_rowBytes_eq_of_zero_ge W
        (fun px => (imgInt cln H W (y : Int) (px : Int) !=
                    imgInt cln H W ((y : Int) + 1) (px : Int)).toNat)
        (fun px hpx => by
          unfold imgInt
          have : ¬ ((px : Int) < (W : Int)) := by omega
          simp [this])
      have hcongr : (∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
          (imgInt cln H W (y : Int) ((bx : Int) * 8 + (b.1 : Int)) !=
           imgInt cln H W ((y : Int) + 1) ((bx : Int) * 8 + (b.1 : Int))).toNat) =
          ∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
            (imgInt cln H W (y : Int) ((bx * 8 + b.1 : ℕ) : Int) !=
             imgInt cln H W ((y : Int) + 1) ((bx * 8 + b.1 : ℕ) : Int)).toNat := by
        apply Finset.sum_congr rfl; intro bx _
        apply Finset.sum_congr rfl; intro b _
        have h1 : (bx : Int) * 8 + (b.1 : Int) = ((bx * 8 + b.1 : ℕ) : Int) := by omega
        rw [h1]
      rw [hcongr, heq]
      apply Finset.sum_congr rfl; intro px hpx
      have hpxW : px < W := Finset.mem_range.mp hpx
      unfold imgInt
      have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                (0 : Int) ≤ (px : Int) ∧ (px : Int) < (W : Int) := by omega
      have h2 : (0 : Int) ≤ ((y : Int) + 1) ∧ ((y : Int) + 1) < (H : Int) ∧
                (0 : Int) ≤ (px : Int) ∧ (px : Int) < (W : Int) := by omega
      have hy_toNat : ((y : Int) + 1).toNat = y + 1 := by omega
      simp [h1, h2, hy_toNat]
    · simp [hy1]
  -- Helper for right-shifted XOR (`H` and `D1` share identical mask/fixup structure!)
  have hRightXor : ∀ (y y2 : ℕ), y < H → y2 < H →
      let rc (bi : Int) := packByte cln H W (y : Int) bi
      let rd (bi : Int) := packByte cln H W (y2 : Int) bi
      let vSum := ∑ x ∈ Finset.range vecEnd,
        popcnt8 (rc x ^^^ ((rd x >>> 1) ||| (rd ((x : Int) + 1) <<< 7)))
      let tSum := ∑ x ∈ Finset.Ico vecEnd rb,
        let hMask := if x = lastByte then tailMask W &&& ~~~lastBitMask W else BitVec.ofNat 8 0xFF
        popcnt8 ((rc x ^^^ ((rd x >>> 1) ||| (rd ((x : Int) + 1) <<< 7))) &&& hMask)
      let sub := if lastByte < vecEnd ∧ (rc lastByte &&& lastBitMask W) ≠ 0#8 then 1 else 0
      (vSum + tSum) - sub = ∑ x ∈ Finset.range (W - 1), (cln y x != cln y2 (x + 1)).toNat := by
    intro y y2 hyH hy2H
    dsimp only
    by_cases hlv : lastByte < vecEnd
    · -- `lastByte` is in `vecBytes`, so `tSum` has no `lastByte` masking (`x ≠ lastByte` on `Ico`)
      have ht_unmask :
          (∑ x ∈ Finset.Ico vecEnd rb,
            popcnt8 ((packByte cln H W (y : Int) (x : Int) ^^^
              ((packByte cln H W (y2 : Int) (x : Int) >>> 1) |||
               (packByte cln H W (y2 : Int) ((x : Int) + 1) <<< 7))) &&&
              if x = lastByte then tailMask W &&& ~~~lastBitMask W else BitVec.ofNat 8 0xFF)) =
          ∑ x ∈ Finset.Ico vecEnd rb,
            popcnt8 (packByte cln H W (y : Int) (x : Int) ^^^
              ((packByte cln H W (y2 : Int) (x : Int) >>> 1) |||
               (packByte cln H W (y2 : Int) ((x : Int) + 1) <<< 7))) := by
        apply Finset.sum_congr rfl; intro x hx
        have hne : x ≠ lastByte := by have := (Finset.mem_Ico.mp hx).1; omega
        simp only [hne, ↓reduceIte]
        unfold popcnt8
        apply Finset.sum_congr rfl; intro b _
        rw [BitVec.getLsbD_and]
        have hff : (BitVec.ofNat 8 0xFF).getLsbD b.1 = true := by fin_cases b <;> decide
        rw [hff, Bool.and_true]
      rw [ht_unmask, Finset.sum_range_add_sum_Ico _ hvec_le]
      unfold popcnt8
      simp_rw [BitVec.getLsbD_xor, packByte_getLsbD, packByte_shr1_shl7_getLsbD]
      have hflat := sum_rowBytes_eq_of_zero_ge W
        (fun px => (imgInt cln H W (y : Int) (px : Int) !=
                    imgInt cln H W (y2 : Int) ((px : Int) + 1)).toNat)
        (fun px hpx => by
          unfold imgInt
          have h1 : ¬ ((px : Int) < (W : Int)) := by omega
          have h2 : ¬ (((px : Int) + 1) < (W : Int)) := by omega
          simp [h1, h2])
      have hcongr : (∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
          (imgInt cln H W (y : Int) ((bx : Int) * 8 + (b.1 : Int)) !=
           imgInt cln H W (y2 : Int) ((bx : Int) * 8 + (b.1 : Int) + 1)).toNat) =
          ∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
            (imgInt cln H W (y : Int) ((bx * 8 + b.1 : ℕ) : Int) !=
             imgInt cln H W (y2 : Int) (((bx * 8 + b.1 : ℕ) : Int) + 1)).toNat := by
        apply Finset.sum_congr rfl; intro bx _
        apply Finset.sum_congr rfl; intro b _
        have h1 : (bx : Int) * 8 + (b.1 : Int) = ((bx * 8 + b.1 : ℕ) : Int) := by omega
        rw [h1]
      rw [hcongr, hflat]
      have hW_eq : W = (W - 1) + 1 := by omega
      have hsplit : (∑ px ∈ Finset.range W,
          (imgInt cln H W (y : Int) (px : Int) !=
           imgInt cln H W (y2 : Int) ((px : Int) + 1)).toNat) =
          (∑ px ∈ Finset.range (W - 1), (cln y px != cln y2 (px + 1)).toNat) +
          (cln y (W - 1)).toNat := by
        conv_lhs => arg 1; rw [hW_eq]
        rw [Finset.sum_range_succ]
        congr 1
        · apply Finset.sum_congr rfl; intro px hpx
          have hpx' : px < W - 1 := Finset.mem_range.mp hpx
          unfold imgInt
          have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                    (0 : Int) ≤ (px : Int) ∧ (px : Int) < (W : Int) := by omega
          have h2 : (0 : Int) ≤ (y2 : Int) ∧ (y2 : Int) < (H : Int) ∧
                    (0 : Int) ≤ ((px : Int) + 1) ∧ ((px : Int) + 1) < (W : Int) := by omega
          have hx1 : ((px : Int) + 1).toNat = px + 1 := by omega
          simp [h1, h2, hx1]
        · unfold imgInt
          have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                    (0 : Int) ≤ ((W - 1 : ℕ) : Int) ∧ ((W - 1 : ℕ) : Int) < (W : Int) := by omega
          have h2 : ¬ ((((W - 1 : ℕ) : Int) + 1) < (W : Int)) := by omega
          simp [h1, h2]
      rw [hsplit]
      have hsub_eq : (if lastByte < vecEnd ∧
          (packByte cln H W (y : Int) (lastByte : Int) &&& lastBitMask W) ≠ 0#8
          then 1 else 0) = (cln y (W - 1)).toNat := by
        have hiff := packByte_and_lastBitMask_ne_zero cln H W y hyH hW
        by_cases hc : cln y (W - 1) = true
        · have hcond : lastByte < vecEnd ∧
            (packByte cln H W (y : Int) (lastByte : Int) &&& lastBitMask W) ≠ 0#8 :=
            ⟨hlv, hiff.mpr hc⟩
          rw [ite_eq_left_iff.mpr (fun h => absurd hcond h), hc]; rfl
        · have hcf : cln y (W - 1) = false := Bool.eq_false_iff.mpr hc
          rw [ite_eq_right_iff.mpr (fun h => absurd (hiff.mp h.2) hc), hcf]; rfl
      rw [hsub_eq, Nat.add_sub_cancel]
    · -- `vecEnd ≤ lastByte`: `sub = 0`, and `lastByte` is masked in `tailBytes`!
      have hsub0 : (if lastByte < vecEnd ∧
          (packByte cln H W (y : Int) (lastByte : Int) &&& lastBitMask W) ≠ 0#8
          then 1 else 0) = 0 := by
        have hcond : ¬ (lastByte < vecEnd ∧
          (packByte cln H W (y : Int) (lastByte : Int) &&& lastBitMask W) ≠ 0#8) :=
          fun h => hlv h.1
        simp only [hcond, ↓reduceIte]
      rw [hsub0, Nat.sub_zero]
      -- Rewrite `vSum` with the exact same `hMask` expression (`x < vecEnd ≤ lastByte` so `x ≠ lastByte`)
      have hv_mask :
          (∑ x ∈ Finset.range vecEnd,
            popcnt8 (packByte cln H W (y : Int) (x : Int) ^^^
              ((packByte cln H W (y2 : Int) (x : Int) >>> 1) |||
               (packByte cln H W (y2 : Int) ((x : Int) + 1) <<< 7)))) =
          ∑ x ∈ Finset.range vecEnd,
            popcnt8 ((packByte cln H W (y : Int) (x : Int) ^^^
              ((packByte cln H W (y2 : Int) (x : Int) >>> 1) |||
               (packByte cln H W (y2 : Int) ((x : Int) + 1) <<< 7))) &&&
              if x = lastByte then tailMask W &&& ~~~lastBitMask W else BitVec.ofNat 8 0xFF) := by
        apply Finset.sum_congr rfl; intro x hx
        have hne : x ≠ lastByte := by have := Finset.mem_range.mp hx; omega
        simp only [hne, ↓reduceIte]
        unfold popcnt8
        apply Finset.sum_congr rfl; intro b _
        rw [BitVec.getLsbD_and]
        have hff : (BitVec.ofNat 8 0xFF).getLsbD b.1 = true := by fin_cases b <;> decide
        rw [hff, Bool.and_true]
      rw [hv_mask, Finset.sum_range_add_sum_Ico _ hvec_le]
      unfold popcnt8
      have hcongr :
          (∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
            (((packByte cln H W (y : Int) (bx : Int) ^^^
              ((packByte cln H W (y2 : Int) (bx : Int) >>> 1) |||
               (packByte cln H W (y2 : Int) ((bx : Int) + 1) <<< 7))) &&&
              if bx = lastByte then tailMask W &&& ~~~lastBitMask W
              else BitVec.ofNat 8 0xFF).getLsbD b.1).toNat) =
          ∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
            (if bx * 8 + b.1 < W - 1 then
              (cln y (bx * 8 + b.1) != cln y2 (bx * 8 + b.1 + 1)).toNat
             else 0) := by
        apply Finset.sum_congr rfl; intro bx hbx
        have hbx_rb : bx < rb := Finset.mem_range.mp hbx
        apply Finset.sum_congr rfl; intro b _
        have hb8 : b.1 < 8 := b.2
        rw [BitVec.getLsbD_and, BitVec.getLsbD_xor, packByte_getLsbD, packByte_shr1_shl7_getLsbD]
        have hmask_bit :
            (if bx = lastByte then tailMask W &&& ~~~lastBitMask W
             else BitVec.ofNat 8 0xFF).getLsbD b.1 = decide (bx * 8 + b.1 < W - 1) := by
          split_ifs with hlb
          · rw [hlb]; exact hMask_lastByte_getLsbD W hW b
          · have hlt : bx < lastByte := by omega
            have hpx : bx * 8 + b.1 < W - 1 := by dsimp [lastByte] at hlt; omega
            have hff : (BitVec.ofNat 8 0xFF).getLsbD b.1 = true := by fin_cases b <;> decide
            simp [hff, hpx]
        rw [hmask_bit]
        by_cases hpx : bx * 8 + b.1 < W - 1
        · simp only [hpx, decide_true, Bool.and_true, ↓reduceIte]
          unfold imgInt
          have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                    (0 : Int) ≤ ((bx : Int) * 8 + (b.1 : Int)) ∧
                    ((bx : Int) * 8 + (b.1 : Int)) < (W : Int) := by omega
          have h2 : (0 : Int) ≤ (y2 : Int) ∧ (y2 : Int) < (H : Int) ∧
                    (0 : Int) ≤ ((bx : Int) * 8 + (b.1 : Int) + 1) ∧
                    ((bx : Int) * 8 + (b.1 : Int) + 1) < (W : Int) := by omega
          have htn1 : ((bx : Int) * 8 + (b.1 : Int)).toNat = bx * 8 + b.1 := by omega
          have htn2 : ((bx : Int) * 8 + (b.1 : Int) + 1).toNat = bx * 8 + b.1 + 1 := by omega
          simp [h1, h2, htn1, htn2]
        · simp [hpx]
      rw [hcongr]
      have hflat := sum_rowBytes_eq_of_zero_ge W
        (fun px => if px < W - 1 then (cln y px != cln y2 (px + 1)).toNat else 0)
        (fun px hpx => by
          have hnot : ¬ (px < W - 1) := by omega
          simp only [hnot, ↓reduceIte])
      rw [hflat]
      have hW_eq : W = (W - 1) + 1 := by omega
      conv_lhs => arg 1; rw [hW_eq]
      rw [Finset.sum_range_succ]
      have hlast_not : ¬ (W - 1 < W - 1) := by omega
      simp only [hlast_not, ↓reduceIte, add_zero]
      apply Finset.sum_congr rfl; intro px hpx
      have hpx' : px < W - 1 := Finset.mem_range.mp hpx
      simp only [hpx', ↓reduceIte]
  -- Per-row `D2` identity using `hpartial_tail`!
  have hRowD2 : ∀ y ∈ Finset.range H,
      let rc (bi : Int) := packByte cln H W (y : Int) bi
      let rd (bi : Int) := packByte cln H W ((y : Int) + 1) bi
      let vD2 := if y + 1 < H then ∑ x ∈ Finset.range vecEnd,
        popcnt8 (rc x ^^^ ((rd x <<< 1) ||| (rd ((x : Int) - 1) >>> 7))) else 0
      let tD2 := if y + 1 < H then ∑ x ∈ Finset.Ico vecEnd rb,
        let d2m0 := if x = lastByte then tailMask W else BitVec.ofNat 8 0xFF
        let d2m := if x = 0 then d2m0 &&& BitVec.ofNat 8 0xFE else d2m0
        popcnt8 ((rc x ^^^ ((rd x <<< 1) ||| (rd ((x : Int) - 1) >>> 7))) &&& d2m) else 0
      let subD2 := if 0 < vecEnd ∧ y + 1 < H ∧ (rc 0 &&& 1#8) ≠ 0#8 then 1 else 0
      (vD2 + tD2) - subD2 =
        if y + 1 < H then ∑ x ∈ Finset.range (W - 1), (cln y (x + 1) != cln (y + 1) x).toNat else 0 := by
    intro y hy
    have hyH : y < H := Finset.mem_range.mp hy
    dsimp only
    by_cases hy1 : y + 1 < H
    · simp only [hy1, ↓reduceIte]
      -- For every byte `x < vecEnd`, EVERY bit `x * 8 + b < W` (thanks to `hpartial_tail`!)
      have hvec_inW : ∀ x, x < vecEnd → ∀ b : Fin 8, x * 8 + b.1 < W := by
        intro x hx b
        have hb8 : b.1 < 8 := b.2
        by_cases hmod : W % 8 = 0
        · have : rb * 8 = W := by dsimp [rb]; unfold rowBytes; omega
          omega
        · have hvl := hpartial_tail hmod
          dsimp [lastByte] at hvl
          omega
      by_cases hv0 : 0 < vecEnd
      · -- `0 < vecEnd`: byte `0` is in `vecBytes` (`subD2` corrects bit 0), all tail bytes have `x ≠ 0`
        have hv_rew :
            (∑ x ∈ Finset.range vecEnd,
              popcnt8 (packByte cln H W (y : Int) (x : Int) ^^^
                ((packByte cln H W ((y : Int) + 1) (x : Int) <<< 1) |||
                 (packByte cln H W ((y : Int) + 1) ((x : Int) - 1) >>> 7)))) =
            ∑ x ∈ Finset.range vecEnd,
              popcnt8 ((packByte cln H W (y : Int) (x : Int) ^^^
                ((packByte cln H W ((y : Int) + 1) (x : Int) <<< 1) |||
                 (packByte cln H W ((y : Int) + 1) ((x : Int) - 1) >>> 7))) &&&
                if x = lastByte then tailMask W else BitVec.ofNat 8 0xFF) := by
          apply Finset.sum_congr rfl; intro x hx
          have hx_lt : x < vecEnd := Finset.mem_range.mp hx
          unfold popcnt8
          apply Finset.sum_congr rfl; intro b _
          rw [BitVec.getLsbD_and]
          have htm : (if x = lastByte then tailMask W else BitVec.ofNat 8 0xFF).getLsbD b.1 = true := by
            split_ifs with hlb
            · rw [tailMask_getLsbD]
              split_ifs with hm
              · rfl
              · exact absurd hlb (by have := hpartial_tail hm; omega)
            · fin_cases b <;> decide
          rw [htm, Bool.and_true]
        have ht_rew :
            (∑ x ∈ Finset.Ico vecEnd rb,
              popcnt8 ((packByte cln H W (y : Int) (x : Int) ^^^
                ((packByte cln H W ((y : Int) + 1) (x : Int) <<< 1) |||
                 (packByte cln H W ((y : Int) + 1) ((x : Int) - 1) >>> 7))) &&&
                if x = 0 then (if x = lastByte then tailMask W else BitVec.ofNat 8 0xFF) &&&
                  BitVec.ofNat 8 0xFE
                else if x = lastByte then tailMask W else BitVec.ofNat 8 0xFF)) =
            ∑ x ∈ Finset.Ico vecEnd rb,
              popcnt8 ((packByte cln H W (y : Int) (x : Int) ^^^
                ((packByte cln H W ((y : Int) + 1) (x : Int) <<< 1) |||
                 (packByte cln H W ((y : Int) + 1) ((x : Int) - 1) >>> 7))) &&&
                if x = lastByte then tailMask W else BitVec.ofNat 8 0xFF) := by
          apply Finset.sum_congr rfl; intro x hx
          have hne0 : x ≠ 0 := by have := (Finset.mem_Ico.mp hx).1; omega
          simp only [hne0, ↓reduceIte]
        rw [hv_rew, ht_rew, Finset.sum_range_add_sum_Ico _ hvec_le]
        unfold popcnt8
        have hcongr :
            (∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
              (((packByte cln H W (y : Int) (bx : Int) ^^^
                ((packByte cln H W ((y : Int) + 1) (bx : Int) <<< 1) |||
                 (packByte cln H W ((y : Int) + 1) ((bx : Int) - 1) >>> 7))) &&&
                if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF).getLsbD b.1).toNat) =
            ∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
              (if bx * 8 + b.1 < W then
                (imgInt cln H W (y : Int) ((bx * 8 + b.1 : ℕ) : Int) !=
                 imgInt cln H W ((y : Int) + 1) (((bx * 8 + b.1 : ℕ) : Int) - 1)).toNat
               else 0) := by
          apply Finset.sum_congr rfl; intro bx hbx
          have hbx_rb : bx < rb := Finset.mem_range.mp hbx
          apply Finset.sum_congr rfl; intro b _
          have hb8 : b.1 < 8 := b.2
          rw [BitVec.getLsbD_and, BitVec.getLsbD_xor, packByte_getLsbD, packByte_shl1_shr7_getLsbD]
          have hmask_bit :
              (if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF).getLsbD b.1 =
                decide (bx * 8 + b.1 < W) := by
            split_ifs with hlb
            · rw [tailMask_getLsbD]
              split_ifs with hm
              · have : bx * 8 + b.1 < W := by dsimp [lastByte] at hlb; omega
                simp [this]
              · have hiff : b.1 < W % 8 ↔ bx * 8 + b.1 < W := by
                  dsimp [lastByte] at hlb; omega
                simp [hiff]
            · have hlt : bx < lastByte := by omega
              have hpx : bx * 8 + b.1 < W := by dsimp [lastByte] at hlt; omega
              have hff : (BitVec.ofNat 8 0xFF).getLsbD b.1 = true := by fin_cases b <;> decide
              simp [hff, hpx]
          rw [hmask_bit]
          by_cases hpx : bx * 8 + b.1 < W
          · simp only [hpx, decide_true, Bool.and_true, ↓reduceIte]
            have h1 : (bx : Int) * 8 + (b.1 : Int) = ((bx * 8 + b.1 : ℕ) : Int) := by omega
            rw [h1]
          · simp [hpx]
        rw [hcongr]
        have hflat := sum_rowBytes_eq_of_zero_ge W
          (fun px => if px < W then
            (imgInt cln H W (y : Int) (px : Int) !=
             imgInt cln H W ((y : Int) + 1) ((px : Int) - 1)).toNat else 0)
          (fun px hpx => by
            have hnot : ¬ (px < W) := by omega
            simp only [hnot, ↓reduceIte])
        rw [hflat]
        have hW_eq : W = (W - 1) + 1 := by omega
        have hsplit :
            (∑ px ∈ Finset.range W, if px < W then
              (imgInt cln H W (y : Int) (px : Int) !=
               imgInt cln H W ((y : Int) + 1) ((px : Int) - 1)).toNat else 0) =
            (cln y 0).toNat +
            ∑ px ∈ Finset.range (W - 1), (cln y (px + 1) != cln (y + 1) px).toNat := by
          conv_lhs => arg 1; rw [hW_eq]
          rw [Finset.sum_range_succ', add_comm]
          congr 1
          · have h0W : 0 < W := by omega
            simp only [h0W, ↓reduceIte]
            unfold imgInt
            have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                      (0 : Int) ≤ ((0 : ℕ) : Int) ∧ ((0 : ℕ) : Int) < (W : Int) := by omega
            have h2 : ¬ ((0 : Int) ≤ ((0 : ℕ) : Int) - 1) := by omega
            simp only [h1, h2, and_self, false_and, and_false, ↓reduceIte,
                       Int.toNat_natCast, Bool.bne_false]
          · apply Finset.sum_congr rfl; intro px hpx
            have hpx' : px < W - 1 := Finset.mem_range.mp hpx
            have hpxW : px + 1 < W := by omega
            simp only [hpxW, ↓reduceIte]
            unfold imgInt
            have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                      (0 : Int) ≤ ((px + 1 : ℕ) : Int) ∧ ((px + 1 : ℕ) : Int) < (W : Int) := by omega
            have h2 : (0 : Int) ≤ ((y : Int) + 1) ∧ ((y : Int) + 1) < (H : Int) ∧
                      (0 : Int) ≤ (((px + 1 : ℕ) : Int) - 1) ∧
                      (((px + 1 : ℕ) : Int) - 1) < (W : Int) := by omega
            have hy_tn : ((y : Int) + 1).toNat = y + 1 := by omega
            have hx_tn : (((px + 1 : ℕ) : Int) - 1).toNat = px := by omega
            simp only [h1, h2, and_self, ↓reduceIte, Int.toNat_natCast, hy_tn, hx_tn]
        rw [hsplit]
        simp only [true_and]
        have hsub_eq : (if 0 < vecEnd ∧
            (packByte cln H W (y : Int) 0 &&& 1#8) ≠ 0#8 then 1 else 0) = (cln y 0).toNat := by
          have hiff := packByte_and_one_ne_zero cln H W y hyH hW
          by_cases hc : cln y 0 = true
          · have hcond : 0 < vecEnd ∧ (packByte cln H W (y : Int) 0 &&& 1#8) ≠ 0#8 :=
              ⟨hv0, hiff.mpr hc⟩
            rw [ite_eq_left_iff.mpr (fun h => absurd hcond h), hc]; rfl
          · have hcf : cln y 0 = false := Bool.eq_false_iff.mpr hc
            rw [ite_eq_right_iff.mpr (fun h => absurd (hiff.mp h.2) hc), hcf]; rfl
        rw [hsub_eq, Nat.add_sub_cancel_left]
      · -- `vecEnd = 0`: `vD2 = 0`, `subD2 = 0`, `tD2` masks BOTH bit `x=0` and `x ≥ W`!
        have hvz : vecEnd = 0 := by omega
        rw [hvz]
        simp only [Finset.range_zero, Finset.sum_empty, zero_add, Nat.lt_irrefl, false_and,
                   ↓reduceIte, Nat.sub_zero]
        rw [Nat.Ico_zero_eq_range rb]
        unfold popcnt8
        have hcongr :
            (∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
              (((packByte cln H W (y : Int) (bx : Int) ^^^
                ((packByte cln H W ((y : Int) + 1) (bx : Int) <<< 1) |||
                 (packByte cln H W ((y : Int) + 1) ((bx : Int) - 1) >>> 7))) &&&
                if bx = 0 then (if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF) &&&
                  BitVec.ofNat 8 0xFE
                else if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF).getLsbD b.1).toNat) =
            ∑ bx ∈ Finset.range rb, ∑ b : Fin 8,
              (if 1 ≤ bx * 8 + b.1 ∧ bx * 8 + b.1 < W then
                (cln y (bx * 8 + b.1) != cln (y + 1) (bx * 8 + b.1 - 1)).toNat
               else 0) := by
          apply Finset.sum_congr rfl; intro bx hbx
          have hbx_rb : bx < rb := Finset.mem_range.mp hbx
          apply Finset.sum_congr rfl; intro b _
          have hb8 : b.1 < 8 := b.2
          rw [BitVec.getLsbD_and, BitVec.getLsbD_xor, packByte_getLsbD, packByte_shl1_shr7_getLsbD]
          have htm_bit :
              (if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF).getLsbD b.1 =
                decide (bx * 8 + b.1 < W) := by
            split_ifs with hlb
            · rw [tailMask_getLsbD]
              split_ifs with hm
              · have : bx * 8 + b.1 < W := by dsimp [lastByte] at hlb; omega
                simp [this]
              · have hiff : b.1 < W % 8 ↔ bx * 8 + b.1 < W := by
                  dsimp [lastByte] at hlb; omega
                simp [hiff]
            · have hlt : bx < lastByte := by omega
              have hpx : bx * 8 + b.1 < W := by dsimp [lastByte] at hlt; omega
              have hff : (BitVec.ofNat 8 0xFF).getLsbD b.1 = true := by fin_cases b <;> decide
              simp [hff, hpx]
          have hfe_bit : (BitVec.ofNat 8 0xFE).getLsbD b.1 = decide (1 ≤ b.1) := by
            fin_cases b <;> decide
          have hmask_bit :
              (if bx = 0 then (if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF) &&&
                BitVec.ofNat 8 0xFE
               else if bx = lastByte then tailMask W else BitVec.ofNat 8 0xFF).getLsbD b.1 =
                decide (1 ≤ bx * 8 + b.1 ∧ bx * 8 + b.1 < W) := by
            by_cases h0 : bx = 0
            · subst h0
              simp only [↓reduceIte]
              rw [BitVec.getLsbD_and, htm_bit, hfe_bit]
              by_cases h1 : 1 ≤ b.1 <;> by_cases h2 : b.1 < W <;> simp [h1, h2]
            · simp only [h0, ↓reduceIte]
              rw [htm_bit]
              have hge1 : 1 ≤ bx * 8 + b.1 := by omega
              simp [hge1]
          rw [hmask_bit]
          by_cases hpx : 1 ≤ bx * 8 + b.1 ∧ bx * 8 + b.1 < W
          · have hd : decide (1 ≤ bx * 8 + b.1 ∧ bx * 8 + b.1 < W) = true :=
              decide_eq_true hpx
            rw [hd, Bool.and_true]
            simp only [hpx, and_self, ↓reduceIte]
            unfold imgInt
            have h1 : (0 : Int) ≤ (y : Int) ∧ (y : Int) < (H : Int) ∧
                      (0 : Int) ≤ ((bx : Int) * 8 + (b.1 : Int)) ∧
                      ((bx : Int) * 8 + (b.1 : Int)) < (W : Int) := by omega
            have h2 : (0 : Int) ≤ ((y : Int) + 1) ∧ ((y : Int) + 1) < (H : Int) ∧
                      (0 : Int) ≤ ((bx : Int) * 8 + (b.1 : Int) - 1) ∧
                      ((bx : Int) * 8 + (b.1 : Int) - 1) < (W : Int) := by omega
            have hge1I : (1 : Int) ≤ (bx : Int) * 8 + (b.1 : Int) := by omega
            have hy_tn : ((y : Int) + 1).toNat = y + 1 := by omega
            have hx_tn1 : ((bx : Int) * 8 + (b.1 : Int)).toNat = bx * 8 + b.1 := by omega
            have hx_tn2 : ((bx : Int) * 8 + (b.1 : Int) - 1).toNat = bx * 8 + b.1 - 1 := by omega
            simp [h1, h2, hge1I, hy_tn, hx_tn1, hx_tn2]
          · simp [hpx]
        rw [hcongr]
        have hflat := sum_rowBytes_eq_of_zero_ge W
          (fun px => if 1 ≤ px ∧ px < W then (cln y px != cln (y + 1) (px - 1)).toNat else 0)
          (fun px hpx => by
            have hnot : ¬ (1 ≤ px ∧ px < W) := by omega
            simp only [hnot, ↓reduceIte])
        rw [hflat]
        have hW_eq : W = (W - 1) + 1 := by omega
        conv_lhs => arg 1; rw [hW_eq]
        rw [Finset.sum_range_succ']
        have h0not : ¬ (1 ≤ 0 ∧ 0 < W) := by omega
        simp only [h0not, ↓reduceIte, add_zero]
        apply Finset.sum_congr rfl; intro px hpx
        have hpx' : px < W - 1 := Finset.mem_range.mp hpx
        have hcond : 1 ≤ px + 1 ∧ px + 1 < W := by omega
        rw [ite_eq_left_iff.mpr (fun h => absurd hcond h), Nat.add_sub_cancel]
    · simp [hy1]
  -- Assemble all three tuple components of `packedCC4WithVecEnd`
  unfold packedCC4WithVecEnd scalarInk scalarH scalarV scalarD1 scalarD2
  dsimp only
  simp only [Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩
  · exact Finset.sum_congr rfl hRowInk
  · rw [Finset.sum_add_distrib]
    congr 1
    · apply Finset.sum_congr rfl; intro y hy
      exact hRightXor y y (Finset.mem_range.mp hy) (Finset.mem_range.mp hy)
    · rw [← sum_range_pred_if H hH (fun y => ∑ x ∈ Finset.range W, (cln y x != cln (y + 1) x).toNat)]
      exact Finset.sum_congr rfl hRowV
  · rw [Finset.sum_add_distrib]
    congr 1
    · rw [← sum_range_pred_if H hH
        (fun y => ∑ x ∈ Finset.range (W - 1), (cln y x != cln (y + 1) (x + 1)).toNat)]
      apply Finset.sum_congr rfl; intro y hy
      have hyH : y < H := Finset.mem_range.mp hy
      by_cases hy1 : y + 1 < H
      · simp only [hy1, true_and, ↓reduceIte]
        have hstep := hRightXor y (y + 1) hyH hy1
        have hy_cast : ((y + 1 : ℕ) : Int) = (y : Int) + 1 := by omega
        rw [hy_cast] at hstep
        exact hstep
      · simp [hy1]
    · rw [← sum_range_pred_if H hH
        (fun y => ∑ x ∈ Finset.range (W - 1), (cln y (x + 1) != cln (y + 1) x).toNat)]
      exact Finset.sum_congr rfl hRowD2

theorem thm_F3_unrepaired_vec_end_counterexample :
    (∀ y x : ℕ, despeckleScalar bugW125Img 2 125 y x = bugW125Img y x) ∧
    (scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125 = 3) ∧
    (packedCC4WithVecEnd bugW125Img 2 125 (buggyVecEnd 125)).2.2 =
      (scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125) + 1 ∧
    (packedCC4WithVecEnd bugW125Img 2 125 (neonVecEnd 125)).2.2 =
      (scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125) := by
  have hfp : ∀ y x : ℕ, despeckleScalar bugW125Img 2 125 y x = bugW125Img y x := by
    intro y x
    by_cases h1 : y = 1 ∧ x = 123
    · rcases h1 with ⟨rfl, rfl⟩; decide
    · by_cases h2 : y = 1 ∧ x = 124
      · rcases h2 with ⟨rfl, rfl⟩; decide
      · have h0 : bugW125Img y x = false := by
          unfold bugW125Img
          have hnot : ¬ (y = 1 ∧ (x = 123 ∨ x = 124)) := by omega
          simp [hnot]
        unfold despeckleScalar imgAt
        simp [h0]
  have hd1 : scalarD1 bugW125Img 2 125 = 2 := by
    unfold scalarD1
    rw [show (2 - 1 : ℕ) = 1 from rfl, Finset.sum_range_one]
    have hmem122 : (122 : ℕ) ∈ Finset.range 124 := Finset.mem_range.mpr (by decide)
    have hmem123 : (123 : ℕ) ∈ (Finset.range 124).erase 122 :=
      Finset.mem_erase.mpr ⟨by decide, Finset.mem_range.mpr (by decide)⟩
    rw [← Finset.add_sum_erase _ _ hmem122, ← Finset.add_sum_erase _ _ hmem123]
    have hrest : ∑ x ∈ ((Finset.range 124).erase 122).erase 123,
        (bugW125Img 0 x != bugW125Img 1 (x + 1)).toNat = 0 := by
      apply Finset.sum_eq_zero; intro x hx
      have hne123 : x ≠ 123 := (Finset.mem_erase.mp hx).1
      have hne122 : x ≠ 122 := (Finset.mem_erase.mp (Finset.mem_erase.mp hx).2).1
      unfold bugW125Img
      simp [hne122, hne123]
    rw [hrest, add_zero]
    decide
  have hd2 : scalarD2 bugW125Img 2 125 = 1 := by
    unfold scalarD2
    rw [show (2 - 1 : ℕ) = 1 from rfl, Finset.sum_range_one]
    rw [Finset.sum_eq_single 123]
    · decide
    · intro x hx hne
      have hx' : x < 124 := Finset.mem_range.mp hx
      have hnot : ¬ (x = 123 ∨ x = 124) := by omega
      unfold bugW125Img
      simp [hnot]
    · intro h; exact absurd (Finset.mem_range.mpr (by decide)) h
  have hfix : (packedCC4WithVecEnd bugW125Img 2 125 (neonVecEnd 125)).2.2 =
      scalarD1 bugW125Img 2 125 + scalarD2 bugW125Img 2 125 :=
    congrArg (fun t => t.2.2)
      (thm_F2_bitpacked_cc4_vec_tail_exact bugW125Img 2 125 (by decide) (by decide))
  have hrc0 : ∀ bi : Int, packByte bugW125Img 2 125 0 bi = 0#8 := by
    intro bi
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    let bf : Fin 8 := ⟨i, hi⟩
    change (packByte bugW125Img 2 125 0 bi).getLsbD bf.1 = (0#8).getLsbD bf.1
    rw [packByte_getLsbD, BitVec.getLsbD_zero]
    unfold imgInt bugW125Img
    split_ifs <;> simp
  have hrd_other : ∀ bi : Int, bi ≠ 15 → packByte bugW125Img 2 125 1 bi = 0#8 := by
    intro bi hne
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    let bf : Fin 8 := ⟨i, hi⟩
    change (packByte bugW125Img 2 125 1 bi).getLsbD bf.1 = (0#8).getLsbD bf.1
    rw [packByte_getLsbD, BitVec.getLsbD_zero]
    unfold imgInt bugW125Img
    split_ifs with h
    · have hb8 : bf.1 < 8 := bf.2
      have hnot : ¬ ((bi * 8 + (bf.1 : Int)).toNat = 123 ∨ (bi * 8 + (bf.1 : Int)).toNat = 124) := by
        omega
      simp [hnot]
    · rfl
  have hrd15 : packByte bugW125Img 2 125 1 15 = 24#8 := by decide
  have hbug : (packedCC4WithVecEnd bugW125Img 2 125 (buggyVecEnd 125)).2.2 = 4 := by
    unfold packedCC4WithVecEnd
    dsimp only
    rw [show buggyVecEnd 125 = 16 from by decide,
        show rowBytes 125 = 16 from by decide,
        show Finset.Ico 16 16 = ∅ from Finset.Ico_self 16]
    rw [Finset.sum_range_succ, Finset.sum_range_one]
    simp only [Nat.lt_irrefl, ↓reduceIte, add_zero, Finset.sum_empty]
    simp only [show (0 : ℕ) + 1 < 2 from by decide, ↓reduceIte,
               show ((0 : ℕ) : Int) = 0 from rfl,
               show (0 : Int) + 1 = 1 from rfl, hrc0]
    have hzero_and : (0#8 &&& lastBitMask 125) = 0#8 := by decide
    have hzero_and1 : (0#8 &&& 1#8) = 0#8 := by decide
    simp only [hzero_and, hzero_and1, ne_eq, not_true_eq_false, and_false, false_and, ↓reduceIte,
               Nat.sub_zero, add_zero]
    have hvD1 : (∑ x ∈ Finset.range 16,
        popcnt8 (0#8 ^^^ ((packByte bugW125Img 2 125 1 (x : Int) >>> 1) |||
          (packByte bugW125Img 2 125 1 ((x : Int) + 1) <<< 7)))) = 2 := by
      rw [Finset.sum_eq_single 15]
      · rw [show ((15 : ℕ) : Int) = 15 from rfl, hrd15,
            hrd_other (15 + 1) (by omega)]
        decide
      · intro x hx hne
        have hx16 : x < 16 := Finset.mem_range.mp hx
        have h1 : (x : Int) ≠ 15 := by omega
        rw [hrd_other (x : Int) h1]
        by_cases hx14 : x = 14
        · subst hx14
          rw [show ((14 : ℕ) : Int) + 1 = 15 from rfl, hrd15]
          decide
        · rw [hrd_other ((x : Int) + 1) (by omega)]
          decide
      · intro h; exact absurd (Finset.mem_range.mpr (by decide)) h
    have hvD2 : (∑ x ∈ Finset.range 16,
        popcnt8 (0#8 ^^^ ((packByte bugW125Img 2 125 1 (x : Int) <<< 1) |||
          (packByte bugW125Img 2 125 1 ((x : Int) - 1) >>> 7)))) = 2 := by
      rw [Finset.sum_eq_single 15]
      · rw [show ((15 : ℕ) : Int) = 15 from rfl, hrd15,
            hrd_other (15 - 1) (by omega)]
        decide
      · intro x hx hne
        have hx16 : x < 16 := Finset.mem_range.mp hx
        rw [hrd_other (x : Int) (by omega), hrd_other ((x : Int) - 1) (by omega)]
        decide
      · intro h; exact absurd (Finset.mem_range.mpr (by decide)) h
    rw [hvD1, hvD2]
  refine ⟨hfp, by rw [hd1, hd2], ?_, hfix⟩
  rw [hbug, hd1, hd2]

/-! ### Group G: Full W8 + Binary16/FTZ ANE Dot-Product Bound & Refutation of `√D · 2⁻¹⁰` (`fs-ig7q`) -/

private lemma abs_innerProd_le_l2Norm_mul {D : ℕ} (u v : Fin D → ℝ) :
    |innerProd u v| ≤ l2Norm u * l2Norm v := by
  have hcs : (innerProd u v) ^ 2 ≤ l2NormSq u * l2NormSq v :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have hnn : 0 ≤ l2NormSq u := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hsq : Real.sqrt ((innerProd u v) ^ 2) ≤ Real.sqrt (l2NormSq u * l2NormSq v) :=
    Real.sqrt_le_sqrt hcs
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul hnn] at hsq
  exact hsq

private lemma l2Norm_abs {D : ℕ} (v : Fin D → ℝ) :
    l2Norm (fun i => |v i|) = l2Norm v := by
  unfold l2Norm l2NormSq
  congr 1
  apply Finset.sum_congr rfl; intro i _
  exact sq_abs (v i)

theorem thm_G1_ane_w8_ftz_error_bound
    {D : ℕ} (q c cHat pHat : Fin D → ℝ) (sHat M_c δ_w8 ε_rel ε_ftz δ_acc : ℝ)
    (hq : l2Norm q ≤ 1)
    (hcHat : l2Norm cHat ≤ M_c)
    (hrel : 0 ≤ ε_rel)
    (hw8 : l2Norm (fun i => c i - cHat i) ≤ δ_w8)
    (hftz : ∀ i : Fin D, |pHat i - q i * cHat i| ≤ ε_rel * |q i * cHat i| + ε_ftz)
    (hacc : |sHat - ∑ i : Fin D, pHat i| ≤ δ_acc) :
    |sHat - innerProd q c| ≤ δ_w8 + ε_rel * M_c + (D : ℝ) * ε_ftz + δ_acc := by
  have hsplit1 : sHat - innerProd q c =
      (sHat - ∑ i : Fin D, pHat i) + ((∑ i : Fin D, pHat i) - innerProd q c) := by ring
  have htri1 : |sHat - innerProd q c| ≤
      |sHat - ∑ i : Fin D, pHat i| + |(∑ i : Fin D, pHat i) - innerProd q c| := by
    rw [hsplit1]; exact abs_add_le _ _
  have hsplit2 : (∑ i : Fin D, pHat i) - innerProd q c =
      ((∑ i : Fin D, pHat i) - innerProd q cHat) + (innerProd q cHat - innerProd q c) := by ring
  have htri2 : |(∑ i : Fin D, pHat i) - innerProd q c| ≤
      |(∑ i : Fin D, pHat i) - innerProd q cHat| + |innerProd q cHat - innerProd q c| := by
    rw [hsplit2]; exact abs_add_le _ _
  have hsum_abs_prod : (∑ i : Fin D, |q i * cHat i|) ≤ M_c := by
    have h1 : (∑ i : Fin D, |q i * cHat i|) =
        innerProd (fun i => |q i|) (fun i => |cHat i|) := by
      unfold innerProd
      apply Finset.sum_congr rfl; intro i _; exact abs_mul (q i) (cHat i)
    have hnn_sum : 0 ≤ innerProd (fun i => |q i|) (fun i => |cHat i|) :=
      Finset.sum_nonneg (fun i _ => mul_nonneg (abs_nonneg _) (abs_nonneg _))
    have hcs := abs_innerProd_le_l2Norm_mul (fun i => |q i|) (fun i => |cHat i|)
    rw [abs_of_nonneg hnn_sum, l2Norm_abs, l2Norm_abs] at hcs
    have hnn_cHat : 0 ≤ l2Norm cHat := Real.sqrt_nonneg _
    have hmul : l2Norm q * l2Norm cHat ≤ 1 * M_c :=
      mul_le_mul hq hcHat hnn_cHat (by norm_num)
    linarith
  have hterm1 : |(∑ i : Fin D, pHat i) - innerProd q cHat| ≤ ε_rel * M_c + (D : ℝ) * ε_ftz := by
    unfold innerProd
    rw [← Finset.sum_sub_distrib]
    calc |∑ i : Fin D, (pHat i - q i * cHat i)|
        ≤ ∑ i : Fin D, |pHat i - q i * cHat i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i : Fin D, (ε_rel * |q i * cHat i| + ε_ftz) :=
          Finset.sum_le_sum (fun i _ => hftz i)
      _ = ε_rel * (∑ i : Fin D, |q i * cHat i|) + (D : ℝ) * ε_ftz := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum]; simp
      _ ≤ ε_rel * M_c + (D : ℝ) * ε_ftz := by
          have := mul_le_mul_of_nonneg_left hsum_abs_prod hrel
          linarith
  have hterm2 : |innerProd q cHat - innerProd q c| ≤ δ_w8 := by
    have heq : innerProd q cHat - innerProd q c = - innerProd q (fun i => c i - cHat i) := by
      unfold innerProd
      rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [heq, abs_neg]
    have hcs := abs_innerProd_le_l2Norm_mul q (fun i => c i - cHat i)
    have hnn_d : 0 ≤ l2Norm (fun i => c i - cHat i) := Real.sqrt_nonneg _
    have h1 : l2Norm q * l2Norm (fun i => c i - cHat i) ≤ 1 * δ_w8 :=
      mul_le_mul hq hw8 hnn_d (by norm_num)
    linarith
  linarith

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
  have hδtot : 0 ≤ δ_w8 + ε_rel * M_c + (D : ℝ) * fp16MinNormal + δ_acc := by
    unfold fp16MinNormal
    positivity
  have herr : ∀ j : Fin N,
      |sHat j - innerProd q (C j)| ≤ δ_w8 + ε_rel * M_c + (D : ℝ) * fp16MinNormal + δ_acc :=
    fun j => thm_G1_ane_w8_ftz_error_bound q (C j) (CHat j) (pHat j) (sHat j)
      M_c δ_w8 ε_rel fp16MinNormal δ_acc hq (hcHat j) hrel (hw8 j) (hftz j) (hacc j)
  exact ((thm_D2_topk_shortlist_containment k
      (δ_w8 + ε_rel * M_c + (D : ℝ) * fp16MinNormal + δ_acc) hδtot).1
    (fun j => innerProd q (C j)) sHat s_k sHat_k herr hsk hsHatk).2

private noncomputable def ftzUnitVec (D : ℕ) (a : ℝ) : Fin D → ℝ :=
  fun i => if i.1 = 0 then Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2) else a

private lemma ftz_witness_core (D : ℕ) (hD : 2 ≤ D) (a : ℝ) (ha : 0 < a)
    (hrem : 0 < 1 - ((D - 1 : ℕ) : ℝ) * a ^ 2)
    (hflush : 1 / Real.sqrt (D : ℝ) * a < fp16MinNormal)
    (hkeep : fp16MinNormal ≤ 1 / Real.sqrt (D : ℝ) * Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2))
    (hgt : Real.sqrt (D : ℝ) / 1024 < ((D - 1 : ℕ) : ℝ) * (1 / Real.sqrt (D : ℝ) * a)) :
    ∃ (q c : Fin D → ℝ),
      l2Norm q = 1 ∧
      l2Norm c = 1 ∧
      (∀ i : Fin D, |ftzFlushProd q c i - q i * c i| ≤ fp16MinNormal) ∧
      Real.sqrt (D : ℝ) / 1024 < |(∑ i : Fin D, ftzFlushProd q c i) - innerProd q c| := by
  let q : Fin D → ℝ := flatUnitQuery D
  let c : Fin D → ℝ := ftzUnitVec D a
  have hDpos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast (show 0 < D by omega)
  have hsqrt_pos : (0 : ℝ) < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr hDpos
  have hsqrt_sq : Real.sqrt (D : ℝ) ^ 2 = (D : ℝ) := Real.sq_sqrt (le_of_lt hDpos)
  let h0fin : Fin D := ⟨0, by omega⟩
  have h0mem : h0fin ∈ (Finset.univ : Finset (Fin D)) := Finset.mem_univ h0fin
  have hq_norm : l2Norm q = 1 := by
    unfold l2Norm l2NormSq q flatUnitQuery
    have hsum : (∑ _i : Fin D, (1 / Real.sqrt (D : ℝ)) ^ 2) = 1 := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
                 div_pow, one_pow, hsqrt_sq]
      field_simp [ne_of_gt hDpos]
    rw [hsum, Real.sqrt_one]
  have hc_norm : l2Norm c = 1 := by
    unfold l2Norm l2NormSq c ftzUnitVec
    rw [← Finset.add_sum_erase _ _ h0mem]
    have hterm0 : (if h0fin.1 = 0 then Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2) else a) ^ 2 =
        1 - ((D - 1 : ℕ) : ℝ) * a ^ 2 := by
      simp only [h0fin, ↓reduceIte, Real.sq_sqrt (le_of_lt hrem)]
    have hrest : (∑ i ∈ Finset.univ.erase h0fin,
        (if i.1 = 0 then Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2) else a) ^ 2) =
        ((D - 1 : ℕ) : ℝ) * a ^ 2 := by
      have hcongr : (∑ i ∈ Finset.univ.erase h0fin,
          (if i.1 = 0 then Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2) else a) ^ 2) =
          ∑ _i ∈ Finset.univ.erase h0fin, a ^ 2 := by
        apply Finset.sum_congr rfl; intro i hi
        have hne : i ≠ h0fin := (Finset.mem_erase.mp hi).1
        have hval : i.1 ≠ 0 := fun h => hne (Fin.ext h)
        simp [hval]
      rw [hcongr, Finset.sum_const, Finset.card_erase_of_mem h0mem, Finset.card_univ,
          Fintype.card_fin, nsmul_eq_mul]
    rw [hterm0, hrest, sub_add_cancel, Real.sqrt_one]
  have hper_term : ∀ i : Fin D, |ftzFlushProd q c i - q i * c i| ≤ fp16MinNormal := by
    intro i
    unfold ftzFlushProd
    split_ifs with hlt
    · rw [zero_sub, abs_neg]; exact le_of_lt hlt
    · rw [sub_self, abs_zero]; unfold fp16MinNormal; norm_num
  have hflush_tail : ∀ i : Fin D, i ≠ h0fin → ftzFlushProd q c i = 0 := by
    intro i hne
    have hval : i.1 ≠ 0 := fun h => hne (Fin.ext h)
    unfold ftzFlushProd q c flatUnitQuery ftzUnitVec
    simp only [hval, ↓reduceIte]
    have hprod_pos : 0 < 1 / Real.sqrt (D : ℝ) * a := by positivity
    have hlt : |1 / Real.sqrt (D : ℝ) * a| < fp16MinNormal := by
      rw [abs_of_pos hprod_pos]; exact hflush
    simp only [hlt, ↓reduceIte]
  have hkeep_0 : ftzFlushProd q c h0fin = q h0fin * c h0fin := by
    unfold ftzFlushProd q c flatUnitQuery ftzUnitVec
    simp only [h0fin, ↓reduceIte]
    have hprod_pos : 0 < 1 / Real.sqrt (D : ℝ) * Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2) :=
      by positivity
    have hnot : ¬ (|1 / Real.sqrt (D : ℝ) * Real.sqrt (1 - ((D - 1 : ℕ) : ℝ) * a ^ 2)| <
        fp16MinNormal) := by
      rw [abs_of_pos hprod_pos]; exact not_lt_of_ge hkeep
    simp only [hnot, ↓reduceIte]
  have hgap : Real.sqrt (D : ℝ) / 1024 < |(∑ i : Fin D, ftzFlushProd q c i) - innerProd q c| := by
    have hdiff : (∑ i : Fin D, ftzFlushProd q c i) - innerProd q c =
        -(((D - 1 : ℕ) : ℝ) * (1 / Real.sqrt (D : ℝ) * a)) := by
      unfold innerProd
      rw [← Finset.sum_sub_distrib, ← Finset.add_sum_erase _ _ h0mem, hkeep_0, sub_self, zero_add]
      have htail : (∑ i ∈ Finset.univ.erase h0fin, (ftzFlushProd q c i - q i * c i)) =
          ∑ _i ∈ Finset.univ.erase h0fin, -(1 / Real.sqrt (D : ℝ) * a) := by
        apply Finset.sum_congr rfl; intro i hi
        have hne : i ≠ h0fin := (Finset.mem_erase.mp hi).1
        have hval : i.1 ≠ 0 := fun h => hne (Fin.ext h)
        rw [hflush_tail i hne]
        simp [q, c, flatUnitQuery, ftzUnitVec, hval]
      rw [htail, Finset.sum_const, Finset.card_erase_of_mem h0mem, Finset.card_univ,
          Fintype.card_fin, nsmul_eq_mul, mul_neg]
    rw [hdiff, abs_neg]
    have hpos : 0 < ((D - 1 : ℕ) : ℝ) * (1 / Real.sqrt (D : ℝ) * a) := by
      have hDm1 : (0 : ℝ) < ((D - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < D - 1 by omega)
      positivity
    rw [abs_of_pos hpos]
    exact hgt
  exact ⟨q, c, hq_norm, hc_norm, hper_term, hgap⟩

theorem thm_G3_refute_naive_sqrtD_2m10_ftz_witness :
    ∃ (q c : Fin 512 → ℝ),
      l2Norm q = 1 ∧
      l2Norm c = 1 ∧
      (∀ i : Fin 512, |ftzFlushProd q c i - q i * c i| ≤ fp16MinNormal) ∧
      Real.sqrt (512 : ℝ) / 1024 < |(∑ i : Fin 512, ftzFlushProd q c i) - innerProd q c| := by
  have hsqrt512_pos : (0 : ℝ) < Real.sqrt 512 := Real.sqrt_pos.mpr (by norm_num)
  have hsqrt512_sq : Real.sqrt 512 ^ 2 = 512 := Real.sq_sqrt (by norm_num)
  have h := ftz_witness_core 512 (by decide) ((1 : ℝ) / 730) (by norm_num)
    (by norm_num)
    (by
      unfold fp16MinNormal
      simp only [Nat.cast_ofNat]
      rw [div_mul_div_comm, one_mul, div_lt_div_iff₀ (by positivity) (by norm_num)]
      have hsq : (16384 : ℝ) ^ 2 < (Real.sqrt 512 * 730) ^ 2 := by
        rw [mul_pow, hsqrt512_sq]; norm_num
      nlinarith)
    (by
      unfold fp16MinNormal
      simp only [Nat.cast_ofNat]
      have hrad : (0 : ℝ) ≤ 1 - ((512 - 1 : ℕ) : ℝ) * ((1 : ℝ) / 730) ^ 2 := by norm_num
      have hprod : 0 ≤ 1 / Real.sqrt 512 * Real.sqrt (1 - ((512 - 1 : ℕ) : ℝ) * ((1 : ℝ) / 730) ^ 2) :=
        by positivity
      have hsq : ((1 : ℝ) / 16384) ^ 2 ≤
          (1 / Real.sqrt 512 * Real.sqrt (1 - ((512 - 1 : ℕ) : ℝ) * ((1 : ℝ) / 730) ^ 2)) ^ 2 := by
        have hrhs :
            (1 / Real.sqrt 512 * Real.sqrt (1 - ((512 - 1 : ℕ) : ℝ) * ((1 : ℝ) / 730) ^ 2)) ^ 2 =
            (1 - ((512 - 1 : ℕ) : ℝ) * ((1 : ℝ) / 730) ^ 2) / 512 := by
          rw [mul_pow, div_pow, one_pow, hsqrt512_sq, Real.sq_sqrt hrad]; ring
        rw [hrhs]; norm_num
      nlinarith)
    (by
      simp only [Nat.cast_ofNat]
      have hscale : 0 < Real.sqrt 512 * 730 := by positivity
      have hlhs : Real.sqrt 512 / 1024 * (Real.sqrt 512 * 730) = 512 * 730 / 1024 := by
        have : Real.sqrt 512 * Real.sqrt 512 = 512 := by rw [← sq, hsqrt512_sq]
        calc Real.sqrt 512 / 1024 * (Real.sqrt 512 * 730)
            = (Real.sqrt 512 * Real.sqrt 512) * 730 / 1024 := by ring
          _ = 512 * 730 / 1024 := by rw [this]
      have hrhs : ((512 - 1 : ℕ) : ℝ) * (1 / Real.sqrt 512 * ((1 : ℝ) / 730)) *
          (Real.sqrt 512 * 730) = 511 := by
        have hne : Real.sqrt 512 ≠ 0 := ne_of_gt hsqrt512_pos
        norm_num
        field_simp [hne]
      exact (mul_lt_mul_iff_left₀ hscale).mp (by rw [hlhs, hrhs]; norm_num))
  simpa only [Nat.cast_ofNat] using h

/-! ### Group H: High-`D` Linear Projection / "3D Shadow" Obstruction & Multi-3D BVH Bloat (`fs-rmzy`) -/

theorem thm_H1_linear_3d_projection_blind_spot
    {D : ℕ} (hD : 4 ≤ D) (P : (Fin D → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)) :
    ∃ (q k_pos k_neg : Fin D → ℝ),
      l2Norm q = 1 ∧
      l2Norm k_pos = 1 ∧
      l2Norm k_neg = 1 ∧
      P k_pos = P k_neg ∧
      innerProd q k_pos = 1 ∧
      innerProd q k_neg = -1 := by
  have hrank := LinearMap.finrank_range_add_finrank_ker P
  have hdom : Module.finrank ℝ (Fin D → ℝ) = D := Module.finrank_fin_fun ℝ
  have hcod : Module.finrank ℝ (Fin 3 → ℝ) = 3 := Module.finrank_fin_fun ℝ
  have hrng : Module.finrank ℝ (LinearMap.range P) ≤ 3 := by
    calc Module.finrank ℝ (LinearMap.range P)
        ≤ Module.finrank ℝ (Fin 3 → ℝ) := Submodule.finrank_le (LinearMap.range P)
      _ = 3 := hcod
  have hker_pos : 0 < Module.finrank ℝ (LinearMap.ker P) := by omega
  have hker_ne : LinearMap.ker P ≠ ⊥ := by
    intro hbot
    rw [hbot, finrank_bot] at hker_pos
    exact Nat.lt_irrefl 0 hker_pos
  obtain ⟨v, hv_ker, hv_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hker_ne
  have hv_sq_pos : 0 < l2NormSq v := by
    have hnn : 0 ≤ l2NormSq v := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    rcases lt_or_eq_of_le hnn with hpos | hzero
    · exact hpos
    · exfalso
      apply hv_ne
      funext i
      have hsq0 : (v i) ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (v j))).mp hzero.symm
          i (Finset.mem_univ i)
      exact sq_eq_zero_iff.mp hsq0
  have hv_norm_pos : 0 < l2Norm v := Real.sqrt_pos.mpr hv_sq_pos
  have hv_norm_ne : l2Norm v ≠ 0 := ne_of_gt hv_norm_pos
  let u : Fin D → ℝ := (1 / l2Norm v) • v
  have hu_sq : l2NormSq u = 1 := by
    unfold l2NormSq u
    simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]
    have hsq : l2Norm v ^ 2 = l2NormSq v := Real.sq_sqrt (le_of_lt hv_sq_pos)
    change (1 / l2Norm v) ^ 2 * l2NormSq v = 1
    rw [← hsq]
    field_simp [hv_norm_ne]
  have hu_norm : l2Norm u = 1 := by
    unfold l2Norm; rw [hu_sq, Real.sqrt_one]
  have hnegu_norm : l2Norm (-u) = 1 := by
    unfold l2Norm l2NormSq
    have : (∑ i : Fin D, ((-u) i) ^ 2) = l2NormSq u := by
      unfold l2NormSq
      apply Finset.sum_congr rfl; intro i _; simp
    rw [this, hu_sq, Real.sqrt_one]
  have hPu : P u = 0 := by
    dsimp [u]
    rw [map_smul, LinearMap.mem_ker.mp hv_ker, smul_zero]
  have hPneg : P (-u) = 0 := by
    rw [map_neg, hPu, neg_zero]
  have hdot_pos : innerProd u u = 1 := by
    unfold innerProd
    have : (∑ i : Fin D, u i * u i) = l2NormSq u := by
      unfold l2NormSq
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, hu_sq]
  have hdot_neg : innerProd u (-u) = -1 := by
    unfold innerProd
    have : (∑ i : Fin D, u i * (-u) i) = -l2NormSq u := by
      unfold l2NormSq
      rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl; intro i _; simp; ring
    rw [this, hu_sq]
  exact ⟨u, u, -u, hu_norm, hu_norm, hnegu_norm, by rw [hPu, hPneg], hdot_pos, hdot_neg⟩

theorem thm_H2_juno_multi3d_bvh_memory_lower_bound
    (D m : ℕ) (B_box : ℝ) (hB : 0 ≤ B_box) :
    (∀ P : (Fin D → ℝ) →ₗ[ℝ] (Fin m → Fin 3 → ℝ), Function.Injective P → D ≤ 3 * m) ∧
    (D ≤ 3 * m →
      (B_box / 3) * (D : ℝ) ≤ (m : ℝ) * B_box ∧
      (1 ≤ D → 80 ≤ B_box → 100 * ((D : ℝ) / 4) < (m : ℝ) * B_box)) := by
  constructor
  · intro P hP
    have hle := LinearMap.finrank_le_finrank_of_injective hP
    have hdom : Module.finrank ℝ (Fin D → ℝ) = D := Module.finrank_fin_fun ℝ
    have hcod : Module.finrank ℝ (Fin m → Fin 3 → ℝ) = 3 * m := by
      rw [Module.finrank_pi_fintype ℝ]
      simp [mul_comm]
    omega
  · intro hcov
    have hcovR : (D : ℝ) ≤ 3 * (m : ℝ) := by exact_mod_cast hcov
    constructor
    · nlinarith
    · intro hD hB80
      have hDR : (1 : ℝ) ≤ (D : ℝ) := by exact_mod_cast hD
      nlinarith

end AppleHijack
