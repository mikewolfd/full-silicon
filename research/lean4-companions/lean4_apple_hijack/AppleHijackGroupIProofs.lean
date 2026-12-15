/-
  AppleHijackGroupIProofs.lean
  ============================
  Complete, machine-checked Lean 4.36 proofs for Group I (3 theorems extending
  the 25-theorem Groups A–H suite to 28 theorems total, matching
  `AppleHijackGroupISpec.lean` declaration-for-declaration).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import AppleHijackGroupIDefs

open scoped BigOperators

namespace AppleHijack

/-! ### Group I1: Zero-Mask NEON `float32[1024]` BMMS Filter Soundness -/

/-- Unconditional Higham-Bernoulli inequality: `(1 - k * u) * (1 + u)^k ≤ 1` for all `k : ℕ, u ≥ 0`. -/
private lemma one_sub_mul_pow_le_one (k : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    (1 - (k : ℝ) * u) * (1 + u) ^ k ≤ 1 := by
  induction k with
  | zero => simp
  | succ n ih =>
    have hpow_nn : 0 ≤ (1 + u) ^ n := pow_nonneg (by linarith) n
    have hstep : (1 - ((n + 1 : ℕ) : ℝ) * u) * (1 + u) ≤ 1 - (n : ℝ) * u := by
      push_cast
      nlinarith [sq_nonneg u]
    calc (1 - ((n + 1 : ℕ) : ℝ) * u) * (1 + u) ^ (n + 1)
        = ((1 - ((n + 1 : ℕ) : ℝ) * u) * (1 + u)) * (1 + u) ^ n := by rw [pow_succ']; ring
      _ ≤ (1 - (n : ℝ) * u) * (1 + u) ^ n := mul_le_mul_of_nonneg_right hstep hpow_nn
      _ ≤ 1 := ih

/-- Inductive backward-error lower bound over any prefix `1 ≤ r ≤ m` of a sequential left fold. -/
private lemma leftFoldSumLB_prefix {m : ℕ} {u : ℝ} (hu : 0 ≤ u)
    (s : Fin m → ℝ) (hs : ∀ i : Fin m, 0 ≤ s i)
    (acc : ℕ → ℝ) (hacc : leftFoldSumLB u s acc) :
    ∀ r : ℕ, 1 ≤ r → r ≤ m →
      (∑ i ∈ Finset.univ.filter (fun i : Fin m => i.1 < r), s i) / (1 + u) ^ (r - 1) ≤ acc r := by
  intro r hr1 hrm
  induction r with
  | zero => omega
  | succ k ih =>
    by_cases hk0 : k = 0
    · subst hk0
      have h0 : 0 < m := by omega
      have hfilt : Finset.univ.filter (fun i : Fin m => i.1 < 1) = {⟨0, h0⟩} := by
        ext i
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
        constructor
        · intro hi; exact Fin.ext (by change i.1 = 0; omega)
        · intro hi; subst hi; simp
      rw [hfilt, Finset.sum_singleton]
      simp only [Nat.sub_self, pow_zero, div_one]
      exact hacc.2.1 h0
    · have hk1 : 1 ≤ k := by omega
      have hkm : k ≤ m := by omega
      have ihk := ih hk1 hkm
      let ik : Fin m := ⟨k, by omega⟩
      have hfilt_eq : Finset.univ.filter (fun i : Fin m => i.1 < k + 1) =
          insert ik (Finset.univ.filter (fun i : Fin m => i.1 < k)) := by
        ext i
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, ik]
        constructor
        · intro hlt
          by_cases heq : i.1 = k
          · left; exact Fin.ext heq
          · right; omega
        · rintro (rfl | hlt)
          · change k < k + 1; omega
          · omega
      have hnotmem : ik ∉ Finset.univ.filter (fun i : Fin m => i.1 < k) := by
        simp [ik]
      rw [hfilt_eq, Finset.sum_insert hnotmem]
      have h1u_pos : 0 < 1 + u := by linarith
      have hpow_ge1 : (1 : ℝ) ≤ (1 + u) ^ (k - 1) := one_le_pow₀ (by linarith)
      have hpow_pos : (0 : ℝ) < (1 + u) ^ (k - 1) := lt_of_lt_of_le one_pos hpow_ge1
      have hsk_le : s ik / (1 + u) ^ (k - 1) ≤ s ik :=
        div_le_self (hs ik) hpow_ge1
      have hstep := hacc.2.2 ik hk1
      have hadd : (s ik + ∑ i ∈ Finset.univ.filter (fun i : Fin m => i.1 < k), s i) /
          (1 + u) ^ (k - 1) ≤ acc k + s ik := by
        rw [add_div]
        linarith
      have hdiv := div_le_div_of_nonneg_right hadd (le_of_lt h1u_pos)
      have hpow_eq : (1 + u) ^ (k + 1 - 1) = (1 + u) ^ (k - 1) * (1 + u) := by
        have hk_eq : k + 1 - 1 = (k - 1) + 1 := by omega
        rw [hk_eq, pow_succ]
      rw [hpow_eq, ← div_div]
      exact le_trans hdiv hstep

theorem thm_I1_bm25_fp32_filter_zero_fn_soundness
    {m : ℕ} (hm : 1 ≤ m) (u32 γ64 : ℝ) (hu32 : 0 ≤ u32) (hγ64 : 0 ≤ γ64)
    (s : Fin m → ℝ) (hs : ∀ i : Fin m, 0 ≤ s i)
    (acc : ℕ → ℝ) (hacc : leftFoldSumLB u32 s acc)
    (S64 : ℝ) (hS64 : S64 ≤ (1 + γ64) * ∑ i : Fin m, s i)
    (τ U_ne cur_eps δ_cmp τ_neon : ℝ) (hδ_cmp : 0 ≤ δ_cmp)
    (hτ : τ_neon ≤ ((τ - U_ne - cur_eps - δ_cmp) / (1 + γ64)) / (1 + u32) ^ (m - 1)) :
    -- (1) Exact inductive backward-error bound & unconditional Higham linear lower bound
    ((∑ i : Fin m, s i) / (1 + u32) ^ (m - 1) ≤ acc m ∧
      (1 - ((m - 1 : ℕ) : ℝ) * u32) * (∑ i : Fin m, s i) ≤ acc m) ∧
    -- (2) Exact 0-FN soundness against BOTH exact-`ℝ` and `δ_cmp`-perturbed `double` BMMS threshold
    ((τ ≤ S64 + U_ne + cur_eps → τ_neon ≤ acc m) ∧
      (∀ S_cmp : ℝ, |S_cmp - (S64 + U_ne + cur_eps)| ≤ δ_cmp → τ ≤ S_cmp → τ_neon ≤ acc m)) ∧
    -- (3) Empty-slot clamp soundness (`max τ_neon δ_min > 0` rejects 100% of empty 0.0 slots with 0 FN)
    (∀ δ_min : ℝ, 0 < δ_min →
      (∃ i : Fin m, δ_min ≤ s i / (1 + u32) ^ (m - 1)) →
      0 < max τ_neon δ_min ∧
        (∀ S_cmp : ℝ, |S_cmp - (S64 + U_ne + cur_eps)| ≤ δ_cmp → τ ≤ S_cmp →
          max τ_neon δ_min ≤ acc m)) ∧
    -- (4) Genuine bit-exact IEEE-754 binary32 `m = 2` ARM64 `fmaf` counterexample at `u = 2⁻²⁴`:
    --     exact binary32 normals with unique strict-half-ULP RN on `(1, 2)` (`< 2⁻²⁴`) violating
    --     BOTH `(s0 + prod_f32) * (1 - γ_1)` and `(s0 + prod_f32) / (1 + γ_1)`.
    (∃ (s0 tf s1 prod_f32 S_fma : ℝ),
       0 < s0 ∧ 0 < tf ∧ 0 < s1 ∧
       isExactBin32Normal s0 ∧ isExactBin32Normal tf ∧ isExactBin32Normal s1 ∧
       isExactBin32Normal prod_f32 ∧ isExactBin32Normal S_fma ∧
       1 < prod_f32 ∧ prod_f32 < 2 ∧ 1 < S_fma ∧ S_fma < 2 ∧
       |prod_f32 - tf * s1| < f32UnitRoundoff ∧
       |S_fma - (s0 + tf * s1)| < f32UnitRoundoff ∧
       |prod_f32 - tf * s1| ≤ f32UnitRoundoff * (tf * s1) ∧
       |S_fma - (s0 + tf * s1)| ≤ f32UnitRoundoff * (s0 + tf * s1) ∧
       S_fma < (s0 + prod_f32) * (1 - f32UnitRoundoff / (1 - f32UnitRoundoff)) ∧
       S_fma < (s0 + prod_f32) / (1 + f32UnitRoundoff / (1 - f32UnitRoundoff))) := by
  have h1u_pos : 0 < 1 + u32 := by linarith
  have hpow_pos : 0 < (1 + u32) ^ (m - 1) := pow_pos h1u_pos (m - 1)
  have h1g_pos : 0 < 1 + γ64 := by linarith
  have hsum_nn : 0 ≤ ∑ i : Fin m, s i := Finset.sum_nonneg (fun i _ => hs i)
  have hback : (∑ i : Fin m, s i) / (1 + u32) ^ (m - 1) ≤ acc m := by
    have hpre := leftFoldSumLB_prefix hu32 s hs acc hacc m hm le_rfl
    have huniv : Finset.univ.filter (fun i : Fin m => i.1 < m) = Finset.univ := by
      ext i; simp
    rw [huniv] at hpre
    exact hpre
  have hlin : (1 - ((m - 1 : ℕ) : ℝ) * u32) * (∑ i : Fin m, s i) ≤ acc m := by
    have hhb := one_sub_mul_pow_le_one (m - 1) hu32
    have hratio : 1 - ((m - 1 : ℕ) : ℝ) * u32 ≤ 1 / (1 + u32) ^ (m - 1) := by
      rw [le_div_iff₀ hpow_pos]
      exact hhb
    have hmul := mul_le_mul_of_nonneg_right hratio hsum_nn
    rw [one_div_mul_eq_div] at hmul
    exact le_trans hmul hback
  have hzero_fn_cmp : ∀ S_cmp : ℝ, |S_cmp - (S64 + U_ne + cur_eps)| ≤ δ_cmp →
      τ ≤ S_cmp → τ_neon ≤ acc m := by
    intro S_cmp hScmp hpass
    have hScmp_ub : S_cmp - (S64 + U_ne + cur_eps) ≤ δ_cmp := (abs_le.mp hScmp).2
    have hS64_ge : τ - U_ne - cur_eps - δ_cmp ≤ S64 := by linarith
    have hsum_ge : (τ - U_ne - cur_eps - δ_cmp) / (1 + γ64) ≤ ∑ i : Fin m, s i := by
      rw [div_le_iff₀ h1g_pos]
      linarith
    have hdiv_ge : ((τ - U_ne - cur_eps - δ_cmp) / (1 + γ64)) / (1 + u32) ^ (m - 1) ≤
        (∑ i : Fin m, s i) / (1 + u32) ^ (m - 1) :=
      div_le_div_of_nonneg_right hsum_ge (le_of_lt hpow_pos)
    exact le_trans hτ (le_trans hdiv_ge hback)
  have hzero_fn_exact : τ ≤ S64 + U_ne + cur_eps → τ_neon ≤ acc m := by
    intro hpass
    exact hzero_fn_cmp (S64 + U_ne + cur_eps) (by simpa using hδ_cmp) hpass
  refine ⟨⟨hback, hlin⟩, ⟨hzero_fn_exact, hzero_fn_cmp⟩, ?_, ?_⟩
  · intro δ_min hδ_pos ⟨i0, hi0⟩
    refine ⟨lt_of_lt_of_le hδ_pos (le_max_right _ _), fun S_cmp hScmp hpass =>
      max_le (hzero_fn_cmp S_cmp hScmp hpass) ?_⟩
    have hle_sum : s i0 ≤ ∑ i : Fin m, s i :=
      Finset.single_le_sum (fun i _ => hs i) (Finset.mem_univ i0)
    have hle_div : s i0 / (1 + u32) ^ (m - 1) ≤ (∑ i : Fin m, s i) / (1 + u32) ^ (m - 1) :=
      div_le_div_of_nonneg_right hle_sum (le_of_lt hpow_pos)
    exact le_trans hi0 (le_trans hle_div hback)
  · refine ⟨(16769024 : ℝ) * (2 : ℝ) ^ ((-24 : ℤ) - 23),
            (8390657 : ℝ) * (2 : ℝ) ^ ((0 : ℤ) - 23),
            (8390656 : ℝ) * (2 : ℝ) ^ ((0 : ℤ) - 23),
            (8392706 : ℝ) * (2 : ℝ) ^ ((0 : ℤ) - 23),
            (8392706 : ℝ) * (2 : ℝ) ^ ((0 : ℤ) - 23),
            by norm_num, by norm_num, by norm_num,
            ⟨16769024, -24, by norm_num, by norm_num, by norm_num, by norm_num, rfl⟩,
            ⟨8390657, 0, by norm_num, by norm_num, by norm_num, by norm_num, rfl⟩,
            ⟨8390656, 0, by norm_num, by norm_num, by norm_num, by norm_num, rfl⟩,
            ⟨8392706, 0, by norm_num, by norm_num, by norm_num, by norm_num, rfl⟩,
            ⟨8392706, 0, by norm_num, by norm_num, by norm_num, by norm_num, rfl⟩,
            by norm_num, by norm_num, by norm_num, by norm_num, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · unfold f32UnitRoundoff; norm_num
    · unfold f32UnitRoundoff; norm_num
    · unfold f32UnitRoundoff; norm_num
    · unfold f32UnitRoundoff; norm_num
    · unfold f32UnitRoundoff; norm_num
    · unfold f32UnitRoundoff; norm_num

/-! ### Group I2: Greedy Prefix-Closed Tree-Knapsack & `M = 8` Caterpillar Dominance -/

private lemma pathWeightFuel_root {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (edgeProb : Fin N → ℝ) (k : ℕ) :
    pathWeightFuel hN parent edgeProb k ⟨0, hN⟩ = 1 := by
  cases k <;> simp [pathWeightFuel]

private lemma pathWeightFuel_eq_of_le {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (depth : Fin N → ℕ) (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) :
    ∀ d : ℕ, ∀ v : Fin N, depth v = d → ∀ k : ℕ, d ≤ k →
      pathWeightFuel hN parent edgeProb k v = pathWeightFuel hN parent edgeProb d v := by
  intro d
  induction d using Nat.strong_induction_on with
  | ind d ih =>
    intro v hdv k hdk
    by_cases hroot : v = ⟨0, hN⟩
    · subst hroot
      rw [pathWeightFuel_root, pathWeightFuel_root]
    · have hlt : depth (parent v) < depth v := htree.2.2 v hroot
      have hd_pos : 1 ≤ d := by omega
      have hk_pos : 1 ≤ k := by omega
      obtain ⟨d', rfl⟩ := Nat.exists_eq_succ_of_ne_zero (show d ≠ 0 by omega)
      obtain ⟨k', rfl⟩ := Nat.exists_eq_succ_of_ne_zero (show k ≠ 0 by omega)
      unfold pathWeightFuel
      simp only [hroot, ↓reduceIte]
      have hdp_lt : depth (parent v) < d' + 1 := by omega
      have h1 := ih (depth (parent v)) hdp_lt (parent v) rfl k' (by omega)
      have h2 := ih (depth (parent v)) hdp_lt (parent v) rfl d' (by omega)
      rw [h1, h2]

private lemma pathWeight_step {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (depth : Fin N → ℕ) (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (v : Fin N) (hroot : v ≠ ⟨0, hN⟩) :
    pathWeight hN parent depth edgeProb v =
      edgeProb v * pathWeight hN parent depth edgeProb (parent v) := by
  have hlt : depth (parent v) < depth v := htree.2.2 v hroot
  obtain ⟨d', hd'⟩ := Nat.exists_eq_succ_of_ne_zero (show depth v ≠ 0 by omega)
  unfold pathWeight
  conv_lhs => rw [hd', pathWeightFuel]
  simp only [hroot, ↓reduceIte]
  congr 1
  exact pathWeightFuel_eq_of_le hN parent depth htree edgeProb
    (depth (parent v)) (parent v) rfl d' (by omega)

private lemma pathWeight_nonneg {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (depth : Fin N → ℕ) (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (hprob : ∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1) :
    ∀ v : Fin N, 0 ≤ pathWeight hN parent depth edgeProb v := by
  have haux : ∀ d : ℕ, ∀ v : Fin N, depth v = d → 0 ≤ pathWeight hN parent depth edgeProb v := by
    intro d
    induction d using Nat.strong_induction_on with
    | ind d ih =>
      intro v hdv
      by_cases hroot : v = ⟨0, hN⟩
      · subst hroot; unfold pathWeight; rw [pathWeightFuel_root]; norm_num
      · rw [pathWeight_step hN parent depth htree edgeProb v hroot]
        have hlt : depth (parent v) < d := by rw [← hdv]; exact htree.2.2 v hroot
        exact mul_nonneg (hprob v).1 (ih (depth (parent v)) hlt (parent v) rfl)
  intro v
  exact haux (depth v) v rfl

private lemma pathWeight_le_parent {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (depth : Fin N → ℕ) (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (hprob : ∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1)
    (v : Fin N) :
    pathWeight hN parent depth edgeProb v ≤ pathWeight hN parent depth edgeProb (parent v) := by
  by_cases hroot : v = ⟨0, hN⟩
  · subst hroot; rw [htree.1]
  · rw [pathWeight_step hN parent depth htree edgeProb v hroot]
    have hp_nn := pathWeight_nonneg hN parent depth htree edgeProb hprob (parent v)
    calc edgeProb v * pathWeight hN parent depth edgeProb (parent v)
        ≤ 1 * pathWeight hN parent depth edgeProb (parent v) :=
          mul_le_mul_of_nonneg_right (hprob v).2 hp_nn
      _ = pathWeight hN parent depth edgeProb (parent v) := one_mul _

private lemma pathWeight_le_root {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (depth : Fin N → ℕ) (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (hprob : ∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1) :
    ∀ v : Fin N, pathWeight hN parent depth edgeProb v ≤
      pathWeight hN parent depth edgeProb ⟨0, hN⟩ := by
  have haux : ∀ d : ℕ, ∀ v : Fin N, depth v = d →
      pathWeight hN parent depth edgeProb v ≤ pathWeight hN parent depth edgeProb ⟨0, hN⟩ := by
    intro d
    induction d using Nat.strong_induction_on with
    | ind d ih =>
      intro v hdv
      by_cases hroot : v = ⟨0, hN⟩
      · subst hroot; exact le_rfl
      · have hlt : depth (parent v) < d := by rw [← hdv]; exact htree.2.2 v hroot
        exact le_trans (pathWeight_le_parent hN parent depth htree edgeProb hprob v)
          (ih (depth (parent v)) hlt (parent v) rfl)
  intro v
  exact haux (depth v) v rfl

/-- Any top-weight set `T` (`∀ u ∈ T, ∀ v ∉ T, w v ≤ w u`) maximizes `∑ v ∈ S, w v` over all
    subsets `S` of the same cardinality. -/
private lemma sum_le_of_top_weight {N : ℕ} (w : Fin N → ℝ) (T S : Finset (Fin N))
    (hcard : S.card = T.card) (htop : ∀ u ∈ T, ∀ v ∉ T, w v ≤ w u) :
    ∑ v ∈ S, w v ≤ ∑ v ∈ T, w v := by
  have hS_split : ∑ v ∈ S, w v = (∑ v ∈ S ∩ T, w v) + (∑ v ∈ S \ T, w v) := by
    have hsub : S ∩ T ⊆ S := Finset.inter_subset_left
    have h := Finset.sum_sdiff hsub (f := w)
    rw [Finset.sdiff_inter_self_left] at h
    linarith
  have hT_split : ∑ v ∈ T, w v = (∑ v ∈ T ∩ S, w v) + (∑ v ∈ T \ S, w v) := by
    have hsub : T ∩ S ⊆ T := Finset.inter_subset_left
    have h := Finset.sum_sdiff hsub (f := w)
    rw [Finset.sdiff_inter_self_left] at h
    linarith
  have hcard_eq : (S \ T).card = (T \ S).card := by
    have h1 : (S ∩ T).card + (S \ T).card = S.card := Finset.card_inter_add_card_sdiff S T
    have h2 : (T ∩ S).card + (T \ S).card = T.card := Finset.card_inter_add_card_sdiff T S
    rw [Finset.inter_comm] at h2
    omega
  rw [hS_split, hT_split, Finset.inter_comm T S]
  by_cases hemp : (T \ S).Nonempty
  · obtain ⟨u0, hu0_mem, hu0_min⟩ := Finset.exists_min_image (T \ S) w hemp
    have hu0_T : u0 ∈ T := (Finset.mem_sdiff.mp hu0_mem).1
    have hLHS : ∑ v ∈ S \ T, w v ≤ ((S \ T).card : ℝ) * w u0 := by
      calc ∑ v ∈ S \ T, w v
          ≤ ∑ _v ∈ S \ T, w u0 :=
            Finset.sum_le_sum (fun v hv => htop u0 hu0_T v (Finset.mem_sdiff.mp hv).2)
        _ = ((S \ T).card : ℝ) * w u0 := by simp
    have hRHS : ((T \ S).card : ℝ) * w u0 ≤ ∑ u ∈ T \ S, w u := by
      calc ((T \ S).card : ℝ) * w u0
          = ∑ _u ∈ T \ S, w u0 := by simp
        _ ≤ ∑ u ∈ T \ S, w u := Finset.sum_le_sum (fun u hu => hu0_min u hu)
    rw [hcard_eq] at hLHS
    linarith
  · rw [Finset.not_nonempty_iff_eq_empty] at hemp
    have hempS : S \ T = ∅ := Finset.card_eq_zero.mp (by rw [hcard_eq, hemp]; rfl)
    rw [hemp, hempS]

/-- Constructive greedy induction: for every `1 ≤ M ≤ N`, there exists a prefix-closed top-weight
    rooted subtree `T` of cardinality `M`. -/
private lemma exists_greedy_prefix_closed_subtree {N : ℕ} (hN : 0 < N)
    (parent : Fin N → Fin N) (depth : Fin N → ℕ)
    (htree : isRootedTree hN parent depth)
    (w : Fin N → ℝ)
    (hmono : ∀ v : Fin N, w v ≤ w (parent v))
    (hroot_max : ∀ v : Fin N, w v ≤ w ⟨0, hN⟩) :
    ∀ M : ℕ, 1 ≤ M → M ≤ N →
      ∃ T : Finset (Fin N),
        ⟨0, hN⟩ ∈ T ∧
        T.card = M ∧
        isPrefixClosed parent T ∧
        (∀ u ∈ T, ∀ v ∉ T, w v ≤ w u) := by
  intro M hM1 hMN
  induction M with
  | zero => omega
  | succ k ih =>
    by_cases hk0 : k = 0
    · subst hk0
      refine ⟨{⟨0, hN⟩}, Finset.mem_singleton_self _, Finset.card_singleton _, ?_, ?_⟩
      · intro v hv
        rw [Finset.mem_singleton.mp hv, htree.1]
        exact Finset.mem_singleton_self _
      · intro u hu v _
        rw [Finset.mem_singleton.mp hu]
        exact hroot_max v
    · obtain ⟨T, hrootT, hcardT, hpcT, htopT⟩ := ih (by omega) (by omega)
      -- Pick a maximum-weight node outside `T` of minimum `depth`
      let rem : Finset (Fin N) := Finset.univ \ T
      have hrem_ne : rem.Nonempty := by
        by_contra hemp
        rw [Finset.not_nonempty_iff_eq_empty] at hemp
        have hsub : (Finset.univ : Finset (Fin N)) ⊆ T := Finset.sdiff_eq_empty_iff_subset.mp hemp
        have hle : N ≤ T.card := by
          simpa [Finset.card_univ, Fintype.card_fin] using Finset.card_le_card hsub
        omega
      obtain ⟨vMax, hvMax_mem, hvMax_ge⟩ := Finset.exists_max_image rem w hrem_ne
      let tied : Finset (Fin N) := rem.filter (fun v => w v = w vMax)
      have htied_ne : tied.Nonempty :=
        ⟨vMax, Finset.mem_filter.mpr ⟨hvMax_mem, rfl⟩⟩
      obtain ⟨vStar, hvStar_tied, hvStar_minD⟩ := Finset.exists_min_image tied depth htied_ne
      have hvStar_rem : vStar ∈ rem := (Finset.mem_filter.mp hvStar_tied).1
      have hvStar_w : w vStar = w vMax := (Finset.mem_filter.mp hvStar_tied).2
      have hvStar_notT : vStar ∉ T := (Finset.mem_sdiff.mp hvStar_rem).2
      have hvStar_ne_root : vStar ≠ ⟨0, hN⟩ := fun h => hvStar_notT (h ▸ hrootT)
      -- Because `w (parent vStar) ≥ w vStar = w vMax` and `depth (parent vStar) < depth vStar`,
      -- `parent vStar` MUST already belong to `T`!
      have hpar_in_T : parent vStar ∈ T := by
        by_contra hpar_notT
        have hpar_rem : parent vStar ∈ rem := Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, hpar_notT⟩
        have hpar_le : w (parent vStar) ≤ w vMax := hvMax_ge (parent vStar) hpar_rem
        have hpar_ge : w vMax ≤ w (parent vStar) := by rw [← hvStar_w]; exact hmono vStar
        have hpar_eq : w (parent vStar) = w vMax := le_antisymm hpar_le hpar_ge
        have hpar_tied : parent vStar ∈ tied := Finset.mem_filter.mpr ⟨hpar_rem, hpar_eq⟩
        have hdepth_le : depth vStar ≤ depth (parent vStar) := hvStar_minD (parent vStar) hpar_tied
        have hdepth_lt : depth (parent vStar) < depth vStar := htree.2.2 vStar hvStar_ne_root
        omega
      refine ⟨insert vStar T, Finset.mem_insert_of_mem hrootT,
              by rw [Finset.card_insert_of_notMem hvStar_notT, hcardT], ?_, ?_⟩
      · intro v hv
        rcases Finset.mem_insert.mp hv with rfl | hvT
        · exact Finset.mem_insert_of_mem hpar_in_T
        · exact Finset.mem_insert_of_mem (hpcT v hvT)
      · intro u hu v hv_not
        have hv_notT : v ∉ T := fun hvT => hv_not (Finset.mem_insert_of_mem hvT)
        have hv_rem : v ∈ rem := Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, hv_notT⟩
        rcases Finset.mem_insert.mp hu with rfl | huT
        · rw [hvStar_w]; exact hvMax_ge v hv_rem
        · exact htopT u huT v hv_notT

theorem thm_I2_tree_knapsack_dominance_and_caterpillar
    {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N) (depth : Fin N → ℕ)
    (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (hprob : ∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1) :
    -- (1) Non-negativity and parent-monotonicity of path-product weights
    (∀ v : Fin N,
      0 ≤ pathWeight hN parent depth edgeProb v ∧
      pathWeight hN parent depth edgeProb v ≤ pathWeight hN parent depth edgeProb (parent v)) ∧
    -- (2) Global greedy prefix-closed tree-knapsack optimality for every budget `1 ≤ M ≤ N`
    (∀ M : ℕ, 1 ≤ M → M ≤ N →
      ∃ T : Finset (Fin N),
        ⟨0, hN⟩ ∈ T ∧
        T.card = M ∧
        isPrefixClosed parent T ∧
        (∀ S : Finset (Fin N), S.card = M →
          ∑ v ∈ S, pathWeight hN parent depth edgeProb v ≤
          ∑ v ∈ T, pathWeight hN parent depth edgeProb v)) ∧
    -- (3) Exact `M = 8` branching crossover (`p2 > p1^7`) & zero-extra-step caterpillar gain over `C_4`
    (∀ p1 p2 p3 : ℝ, 0 ≤ p3 →
      (branch1Of8Expected p1 p2 > linearC8Expected p1 ↔ p2 > p1 ^ 7) ∧
      caterpillar8Expected p1 p2 p3 - linearC4Expected p1 = p2 * (1 + p1 + p1 ^ 2) + p3 ∧
      p2 * (1 + p1 + p1 ^ 2) ≤ caterpillar8Expected p1 p2 p3 - linearC4Expected p1) := by
  have hmono : ∀ v : Fin N,
      pathWeight hN parent depth edgeProb v ≤ pathWeight hN parent depth edgeProb (parent v) :=
    fun v => pathWeight_le_parent hN parent depth htree edgeProb hprob v
  have hroot_max : ∀ v : Fin N,
      pathWeight hN parent depth edgeProb v ≤ pathWeight hN parent depth edgeProb ⟨0, hN⟩ :=
    pathWeight_le_root hN parent depth htree edgeProb hprob
  refine ⟨fun v => ⟨pathWeight_nonneg hN parent depth htree edgeProb hprob v, hmono v⟩, ?_, ?_⟩
  · intro M hM1 hMN
    obtain ⟨T, hrootT, hcardT, hpcT, htopT⟩ :=
      exists_greedy_prefix_closed_subtree hN parent depth htree
        (pathWeight hN parent depth edgeProb) hmono hroot_max M hM1 hMN
    refine ⟨T, hrootT, hcardT, hpcT, fun S hS =>
      sum_le_of_top_weight (pathWeight hN parent depth edgeProb) T S (by omega) htopT⟩
  · intro p1 p2 p3 hp3
    unfold branch1Of8Expected linearC8Expected caterpillar8Expected linearC4Expected
    refine ⟨⟨fun h => by linarith, fun h => by linarith⟩, by ring, by linarith⟩

/-! ### Group I3: Sparse-MoE Uniform Coupon-Collector Unique-Expert Read Ratio -/

theorem thm_I3_sparse_moe_coupon_collector_wall :
    (∀ E k : ℕ, 1 ≤ k → k ≤ E → moeReadRatio E k 1 = 1) ∧
    (∀ E k M1 M2 : ℕ, 1 ≤ k → k ≤ E → M1 ≤ M2 →
      moeReadRatio E k M1 ≤ moeReadRatio E k M2 ∧ moeReadRatio E k M2 ≤ (E : ℝ) / (k : ℝ)) ∧
    ((525 : ℝ) / 100 < moeReadRatio 32 4 8 ∧ moeReadRatio 32 4 8 < (526 : ℝ) / 100) ∧
    ((645 : ℝ) / 100 < moeReadRatio 128 8 8 ∧ moeReadRatio 128 8 8 < (646 : ℝ) / 100) ∧
    ((717 : ℝ) / 100 < moeReadRatio 256 8 8 ∧ moeReadRatio 256 8 8 < (718 : ℝ) / 100) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro E k hk1 hkE
    unfold moeReadRatio
    have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast (show 0 < k by omega)
    have hE_pos : (0 : ℝ) < (E : ℝ) := by exact_mod_cast (show 0 < E by omega)
    rw [pow_one, sub_sub_cancel]
    field_simp [ne_of_gt hk_pos, ne_of_gt hE_pos]
  · intro E k M1 M2 hk1 hkE hM
    unfold moeReadRatio
    have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast (show 0 < k by omega)
    have hE_pos : (0 : ℝ) < (E : ℝ) := by exact_mod_cast (show 0 < E by omega)
    have hkE_R : (k : ℝ) ≤ (E : ℝ) := by exact_mod_cast hkE
    have hfrac_le : (k : ℝ) / (E : ℝ) ≤ 1 := (div_le_one hE_pos).mpr hkE_R
    have hbase_nn : 0 ≤ 1 - (k : ℝ) / (E : ℝ) := by linarith
    have hbase_le : 1 - (k : ℝ) / (E : ℝ) ≤ 1 := by
      have : 0 < (k : ℝ) / (E : ℝ) := div_pos hk_pos hE_pos
      linarith
    have hpow_anti : (1 - (k : ℝ) / (E : ℝ)) ^ M2 ≤ (1 - (k : ℝ) / (E : ℝ)) ^ M1 :=
      pow_le_pow_of_le_one hbase_nn hbase_le hM
    have hpow_nn : 0 ≤ (1 - (k : ℝ) / (E : ℝ)) ^ M2 := pow_nonneg hbase_nn M2
    have hEk_nn : 0 ≤ (E : ℝ) / (k : ℝ) := le_of_lt (div_pos hE_pos hk_pos)
    constructor
    · exact mul_le_mul_of_nonneg_left (by linarith) hEk_nn
    · calc ((E : ℝ) / (k : ℝ)) * (1 - (1 - (k : ℝ) / (E : ℝ)) ^ M2)
          ≤ ((E : ℝ) / (k : ℝ)) * 1 := mul_le_mul_of_nonneg_left (by linarith) hEk_nn
        _ = (E : ℝ) / (k : ℝ) := mul_one _
  · unfold moeReadRatio; norm_num
  · unfold moeReadRatio; norm_num
  · unfold moeReadRatio; norm_num

end AppleHijack
