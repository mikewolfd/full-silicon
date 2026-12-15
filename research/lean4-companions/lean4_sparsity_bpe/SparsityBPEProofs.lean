/-
  SparsityBPEProofs.lean
  ======================
  Pure-kernel Lean 4.36 machine-checked proofs for all 14 frozen theorems in
  `SparsityBPESpec.lean` (Wave 2 Open-Math Clusters 5 & 6, ticket `fs-ohy7`):
    - Group 1 (Target 6A): Dense activation sparsity roofline & Amdahl bundle (`B > 0`)
    - Group 2 (Target 5B-alg): Exact symbol-bounded `r_Ψ = r_BWT` identity, chain
      lower bound, all-`m` inductive `2m + 2 ≤ r_Ψ(merge_aa(F_{2m})$)` theorem,
      and 12 pure-kernel `decide +kernel` Fibonacci BPE witnesses
    - Group 3 (Target 5C-alg): Independent batch-union monotonicity, exact
      convexity/concavity, exponential lower bound, `B = 16` collapse & IVF
      bandwidth floor, and closed-form `shannonIvfRhoSqMax` monotonicity

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import SparsityBPEDefs
import Mathlib.Algebra.BigOperators.Fin

open scoped BigOperators

private lemma sum_div_real {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-! ### Group 1: Target 6A — Dense Activation Sparsity Roofline & Amdahl Bundle (`B > 0`) -/

theorem thm_6a_amdahl_requirement (f_down s_down s_target : ℝ)
    (hf0 : 0 < f_down) (hf1 : f_down ≤ 1) (hs0 : 0 < s_down)
    (ht1 : 1 < s_target) (hfeas : 1 - 1 / s_target < f_down) :
    s_target ≤ amdahlE2E f_down s_down ↔ amdahlReqDown f_down s_target ≤ s_down := by
  unfold amdahlE2E amdahlReqDown
  have ht0 : 0 < s_target := by linarith
  have hden_pos : 0 < 1 - f_down * (1 - 1 / s_down) := by
    have h1 : 0 < f_down / s_down := div_pos hf0 hs0
    have h2 : 1 - f_down * (1 - 1 / s_down) = (1 - f_down) + f_down / s_down := by ring
    linarith
  have hgap_pos : 0 < f_down - (1 - 1 / s_target) := by linarith
  rw [le_div_iff₀ hden_pos, div_le_iff₀ hgap_pos]
  constructor
  · intro h
    have h1 : f_down / s_down ≤ f_down - (1 - 1 / s_target) := by
      have hmul : 1 - f_down * (1 - 1 / s_down) ≤ 1 / s_target := by
        rw [le_div_iff₀ ht0]
        linarith
      have heq : 1 - f_down * (1 - 1 / s_down) = 1 - f_down + f_down / s_down := by ring
      linarith
    have h2 : f_down ≤ (f_down - (1 - 1 / s_target)) * s_down := by
      rwa [div_le_iff₀ hs0] at h1
    linarith
  · intro h
    have h1 : f_down / s_down ≤ f_down - (1 - 1 / s_target) := by
      rw [div_le_iff₀ hs0]
      linarith
    have h2 : 1 - f_down * (1 - 1 / s_down) ≤ 1 / s_target := by
      have heq : 1 - f_down * (1 - 1 / s_down) = 1 - f_down + f_down / s_down := by ring
      linarith
    have h3 : (1 - f_down * (1 - 1 / s_down)) * s_target ≤ 1 := by
      rwa [le_div_iff₀ ht0] at h2
    linarith

theorem thm_6a_gemma4_qwen35_amdahl_gates (s_down : ℝ) (hs0 : 0 < s_down) :
    amdahlReqDown (269 / 1000 : ℝ) (115 / 100 : ℝ) = (6187 / 3187 : ℝ) ∧
    ((115 / 100 : ℝ) ≤ amdahlE2E (269 / 1000 : ℝ) s_down ↔ (6187 / 3187 : ℝ) ≤ s_down) ∧
    amdahlReqDown (189 / 1000 : ℝ) (115 / 100 : ℝ) = (1449 / 449 : ℝ) ∧
    ((115 / 100 : ℝ) ≤ amdahlE2E (189 / 1000 : ℝ) s_down ↔ (1449 / 449 : ℝ) ≤ s_down) := by
  have hg_eq : amdahlReqDown (269 / 1000 : ℝ) (115 / 100 : ℝ) = (6187 / 3187 : ℝ) := by
    unfold amdahlReqDown; norm_num
  have hq_eq : amdahlReqDown (189 / 1000 : ℝ) (115 / 100 : ℝ) = (1449 / 449 : ℝ) := by
    unfold amdahlReqDown; norm_num
  have hg_iff : (115 / 100 : ℝ) ≤ amdahlE2E (269 / 1000 : ℝ) s_down ↔ (6187 / 3187 : ℝ) ≤ s_down := by
    rw [← hg_eq]
    exact thm_6a_amdahl_requirement (269 / 1000) s_down (115 / 100)
      (by norm_num) (by norm_num) hs0 (by norm_num) (by norm_num)
  have hq_iff : (115 / 100 : ℝ) ≤ amdahlE2E (189 / 1000 : ℝ) s_down ↔ (1449 / 449 : ℝ) ≤ s_down := by
    rw [← hq_eq]
    exact thm_6a_amdahl_requirement (189 / 1000) s_down (115 / 100)
      (by norm_num) (by norm_num) hs0 (by norm_num) (by norm_num)
  exact ⟨hg_eq, hg_iff, hq_eq, hq_iff⟩

private lemma card_sum_le_cover_sum {B G : ℕ} (C : Fin G → Finset (Fin B))
    (hcov : ∀ b : Fin B, ∃ g : Fin G, b ∈ C g) (f : Fin B → ℕ) :
    (∑ b : Fin B, f b) ≤ ∑ g : Fin G, ∑ b ∈ C g, f b := by
  have h1 : ∀ b : Fin B, f b ≤ ∑ g : Fin G, if b ∈ C g then f b else 0 := by
    intro b
    obtain ⟨g0, hg0⟩ := hcov b
    calc
      f b = (if b ∈ C g0 then f b else 0) := by simp [hg0]
      _ ≤ ∑ g : Fin G, if b ∈ C g then f b else 0 :=
        Finset.single_le_sum (f := fun g => if b ∈ C g then f b else 0)
          (fun g _ => Nat.zero_le _) (Finset.mem_univ g0)
  calc
    (∑ b : Fin B, f b) ≤ ∑ b : Fin B, ∑ g : Fin G, if b ∈ C g then f b else 0 :=
      Finset.sum_le_sum (fun b _ => h1 b)
    _ = ∑ g : Fin G, ∑ b : Fin B, if b ∈ C g then f b else 0 := Finset.sum_comm
    _ = ∑ g : Fin G, ∑ b ∈ C g, f b := by
      refine Finset.sum_congr rfl fun g _ => ?_
      rw [← Finset.sum_filter]
      congr 1
      ext b
      simp

theorem thm_6a_dram_subadditivity_wall {B G I : ℕ}
    (M : Fin B → Finset (Fin I)) (C : Fin G → Finset (Fin B))
    (hcov : ∀ b : Fin B, ∃ g : Fin G, b ∈ C g)
    (S_hot : Finset (Fin I)) :
    (activeBatchUnion M).card ≤
      S_hot.card + ∑ g : Fin G, (clusterColdUnion M (C g) S_hot).card ∧
    (∑ b : Fin B, (M b).card) ≤
      B * S_hot.card + ∑ g : Fin G, (C g).card * (clusterColdUnion M (C g) S_hot).card ∧
    (0 < B → 0 < I → meanActiveDensity M ≤ batchUnionFrac M) := by
  refine ⟨?_, ?_, ?_⟩
  · -- Part 1: Deterministic DRAM-subadditivity wall via `Finset.card_biUnion_le`
    have hsub : activeBatchUnion M ⊆
        S_hot ∪ Finset.univ.biUnion (fun g : Fin G => clusterColdUnion M (C g) S_hot) := by
      intro i hi
      simp only [activeBatchUnion, Finset.mem_biUnion, Finset.mem_univ, true_and] at hi
      obtain ⟨b, hbi⟩ := hi
      obtain ⟨g, hbg⟩ := hcov b
      by_cases hih : i ∈ S_hot
      · exact Finset.mem_union_left _ hih
      · refine Finset.mem_union_right _ ?_
        simp only [Finset.mem_biUnion, Finset.mem_univ, true_and, clusterColdUnion, Finset.mem_sdiff]
        exact ⟨g, b, hbg, hbi, hih⟩
    calc
      (activeBatchUnion M).card
          ≤ (S_hot ∪ Finset.univ.biUnion (fun g : Fin G => clusterColdUnion M (C g) S_hot)).card :=
        Finset.card_le_card hsub
      _ ≤ S_hot.card + (Finset.univ.biUnion (fun g : Fin G => clusterColdUnion M (C g) S_hot)).card :=
        Finset.card_union_le _ _
      _ ≤ S_hot.card + ∑ g : Fin G, (clusterColdUnion M (C g) S_hot).card :=
        Nat.add_le_add_left Finset.card_biUnion_le _
  · -- Part 2: FLOP / active-channel mass conservation
    have hsplit : ∀ b : Fin B, (M b).card ≤ S_hot.card + (M b \ S_hot).card := by
      intro b
      have hsub : M b ⊆ S_hot ∪ (M b \ S_hot) := by
        intro i hi
        by_cases hih : i ∈ S_hot
        · exact Finset.mem_union_left _ hih
        · exact Finset.mem_union_right _ (Finset.mem_sdiff.mpr ⟨hi, hih⟩)
      exact (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)
    have hsum1 : (∑ b : Fin B, (M b).card) ≤ B * S_hot.card + ∑ b : Fin B, (M b \ S_hot).card := by
      calc
        (∑ b : Fin B, (M b).card)
            ≤ ∑ b : Fin B, (S_hot.card + (M b \ S_hot).card) :=
          Finset.sum_le_sum (fun b _ => hsplit b)
        _ = (∑ _b : Fin B, S_hot.card) + ∑ b : Fin B, (M b \ S_hot).card := Finset.sum_add_distrib
        _ = B * S_hot.card + ∑ b : Fin B, (M b \ S_hot).card := by simp
    have hsum2 : (∑ b : Fin B, (M b \ S_hot).card) ≤
        ∑ g : Fin G, (C g).card * (clusterColdUnion M (C g) S_hot).card := by
      calc
        (∑ b : Fin B, (M b \ S_hot).card)
            ≤ ∑ g : Fin G, ∑ b ∈ C g, (M b \ S_hot).card :=
          card_sum_le_cover_sum C hcov (fun b => (M b \ S_hot).card)
        _ ≤ ∑ g : Fin G, ∑ _b ∈ C g, (clusterColdUnion M (C g) S_hot).card := by
          refine Finset.sum_le_sum fun g _ => Finset.sum_le_sum fun b hb => ?_
          refine Finset.card_le_card ?_
          intro i hi
          simp only [clusterColdUnion, Finset.mem_biUnion]
          exact ⟨b, hb, hi⟩
        _ = ∑ g : Fin G, (C g).card * (clusterColdUnion M (C g) S_hot).card := by
          refine Finset.sum_congr rfl fun g _ => by simp
    exact hsum1.trans (Nat.add_le_add_left hsum2 _)
  · -- Part 3: Average per-token density ≤ batch union fraction
    intro hB hI
    unfold meanActiveDensity batchUnionFrac
    have hBpos : (0 : ℝ) < B := Nat.cast_pos.mpr hB
    have hIpos : (0 : ℝ) < I := Nat.cast_pos.mpr hI
    have hle_each : ∀ b : Fin B, ((M b).card : ℝ) ≤ ((activeBatchUnion M).card : ℝ) := by
      intro b
      exact_mod_cast Finset.card_le_card (Finset.subset_biUnion_of_mem M (Finset.mem_univ b))
    have hsum : (∑ b : Fin B, ((M b).card : ℝ)) ≤ (B : ℝ) * ((activeBatchUnion M).card : ℝ) := by
      calc
        (∑ b : Fin B, ((M b).card : ℝ))
            ≤ ∑ _b : Fin B, ((activeBatchUnion M).card : ℝ) :=
          Finset.sum_le_sum (fun b _ => hle_each b)
        _ = (B : ℝ) * ((activeBatchUnion M).card : ℝ) := by simp
    rw [div_le_div_iff₀ (mul_pos hBpos hIpos) hIpos]
    nlinarith

theorem thm_6a_balanced_cluster_roofline_hierarchy {B G I : ℕ}
    (hB : 0 < B) (hG : 0 < G) (hI : 0 < I)
    (M : Fin B → Finset (Fin I)) (hne : ∃ b : Fin B, (M b).Nonempty)
    (C : Fin G → Finset (Fin B)) (hcov : ∀ b : Fin B, ∃ g : Fin G, b ∈ C g)
    (M_ridge B_tilde : ℝ) (hMr : 0 < M_ridge) (hBt : (B : ℝ) ≤ B_tilde)
    (b_tilde : Fin G → ℝ) (hbt : ∀ g : Fin G, ((C g).card : ℝ) ≤ b_tilde g) :
    (∀ S_hot : Finset (Fin I),
      tGlobal M C S_hot B_tilde b_tilde M_ridge ≤ tSerial M C S_hot B_tilde b_tilde M_ridge ∧
      batchUnionFrac M ≤ tGlobal M C S_hot B_tilde b_tilde M_ridge ∧
      (B : ℝ) * meanActiveDensity M / M_ridge ≤ tGlobal M C S_hot B_tilde b_tilde M_ridge ∧
      sDownGlobal M C S_hot B_tilde b_tilde M_ridge ≤
        min (tDense B_tilde M_ridge / batchUnionFrac M)
            (tDense B_tilde M_ridge / ((B : ℝ) * meanActiveDensity M / M_ridge)) ∧
      sDownGlobal M C S_hot (B : ℝ) b_tilde M_ridge ≤
        min (max 1 ((B : ℝ) / M_ridge) / batchUnionFrac M) (1 / meanActiveDensity M)) ∧
    (∀ b_const : ℝ, (∀ g : Fin G, b_tilde g = b_const) →
      tPlain M C b_tilde M_ridge = tGlobal M C ∅ B_tilde b_tilde M_ridge ∧
      tPlain M C b_tilde M_ridge =
        (G : ℝ) * ((∑ g : Fin G, clusterUnionFrac M (C g)) / (G : ℝ)) *
          max 1 (b_const / M_ridge) ∧
      ∀ S_hot_opt : Finset (Fin I),
        tGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge ≤
          tGlobal M C ∅ (B : ℝ) b_tilde M_ridge →
        sDownPlain M C (B : ℝ) b_tilde M_ridge ≤
          sDownGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge ∧
        sDownGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge ≤
          min (max 1 ((B : ℝ) / M_ridge) / batchUnionFrac M) (1 / meanActiveDensity M)) := by
  have hBpos : (0 : ℝ) < B := Nat.cast_pos.mpr hB
  have hGpos : (0 : ℝ) < G := Nat.cast_pos.mpr hG
  have hIpos : (0 : ℝ) < I := Nat.cast_pos.mpr hI
  -- Positivity of `batchUnionFrac M` and `meanActiveDensity M` from `hne`
  obtain ⟨b0, i0, hi0⟩ := hne
  have hU_pos : 0 < batchUnionFrac M := by
    unfold batchUnionFrac
    apply div_pos _ hIpos
    have hmem : i0 ∈ activeBatchUnion M := by
      simp only [activeBatchUnion, Finset.mem_biUnion, Finset.mem_univ, true_and]
      exact ⟨b0, hi0⟩
    exact_mod_cast Finset.card_pos.mpr ⟨i0, hmem⟩
  have hp_pos : 0 < meanActiveDensity M := by
    unfold meanActiveDensity
    apply div_pos _ (mul_pos hBpos hIpos)
    have hpos0 : (0 : ℝ) < ((M b0).card : ℝ) := by
      exact_mod_cast Finset.card_pos.mpr ⟨i0, hi0⟩
    have hle : ((M b0).card : ℝ) ≤ ∑ b : Fin B, ((M b).card : ℝ) :=
      Finset.single_le_sum (f := fun b : Fin B => ((M b).card : ℝ))
        (fun b _ => Nat.cast_nonneg _) (Finset.mem_univ b0)
    linarith
  have hp_le_U : meanActiveDensity M ≤ batchUnionFrac M :=
    (thm_6a_dram_subadditivity_wall M C hcov ∅).2.2 hB hI
  -- Core per-`S_hot` bounds (parameterized over any `Bt ≥ B` so we reuse for both `B_tilde` and `B`)
  have h_core : ∀ (S_hot : Finset (Fin I)) (Bt : ℝ), (B : ℝ) ≤ Bt →
      tGlobal M C S_hot Bt b_tilde M_ridge ≤ tSerial M C S_hot Bt b_tilde M_ridge ∧
      batchUnionFrac M ≤ tGlobal M C S_hot Bt b_tilde M_ridge ∧
      (B : ℝ) * meanActiveDensity M / M_ridge ≤ tGlobal M C S_hot Bt b_tilde M_ridge := by
    intro S_hot Bt hBt'
    have hwall := thm_6a_dram_subadditivity_wall M C hcov S_hot
    have hh0 : 0 ≤ hotFrac S_hot := by unfold hotFrac; positivity
    have huc0 : ∀ g : Fin G, 0 ≤ clusterColdFrac M (C g) S_hot := by
      intro g; unfold clusterColdFrac; positivity
    have hG_le_S : tGlobal M C S_hot Bt b_tilde M_ridge ≤ tSerial M C S_hot Bt b_tilde M_ridge := by
      unfold tGlobal tSerial
      apply max_le
      · have h1 : hotFrac S_hot ≤ hotFrac S_hot * max 1 (Bt / M_ridge) :=
          le_mul_of_one_le_right hh0 (le_max_left _ _)
        have h2 : (∑ g : Fin G, clusterColdFrac M (C g) S_hot) ≤
            ∑ g : Fin G, clusterColdFrac M (C g) S_hot * max 1 (b_tilde g / M_ridge) :=
          Finset.sum_le_sum fun g _ => le_mul_of_one_le_right (huc0 g) (le_max_left _ _)
        linarith
      · have h1 : Bt * hotFrac S_hot / M_ridge ≤ hotFrac S_hot * max 1 (Bt / M_ridge) := by
          calc
            Bt * hotFrac S_hot / M_ridge = hotFrac S_hot * (Bt / M_ridge) := by ring
            _ ≤ hotFrac S_hot * max 1 (Bt / M_ridge) :=
              mul_le_mul_of_nonneg_left (le_max_right _ _) hh0
        have h2 : (∑ g : Fin G, b_tilde g * clusterColdFrac M (C g) S_hot) / M_ridge ≤
            ∑ g : Fin G, clusterColdFrac M (C g) S_hot * max 1 (b_tilde g / M_ridge) := by
          rw [sum_div_real]
          refine Finset.sum_le_sum fun g _ => ?_
          calc
            b_tilde g * clusterColdFrac M (C g) S_hot / M_ridge
                = clusterColdFrac M (C g) S_hot * (b_tilde g / M_ridge) := by ring
            _ ≤ clusterColdFrac M (C g) S_hot * max 1 (b_tilde g / M_ridge) :=
              mul_le_mul_of_nonneg_left (le_max_right _ _) (huc0 g)
        rw [add_div]
        linarith
    have hU_le_G : batchUnionFrac M ≤ tGlobal M C S_hot Bt b_tilde M_ridge := by
      unfold tGlobal
      apply le_trans _ (le_max_left _ _)
      unfold batchUnionFrac hotFrac clusterColdFrac
      rw [← sum_div_real, ← add_div]
      apply div_le_div_of_nonneg_right _ hIpos.le
      have hcast : ((activeBatchUnion M).card : ℝ) ≤
          (S_hot.card : ℝ) + ∑ g : Fin G, ((clusterColdUnion M (C g) S_hot).card : ℝ) := by
        exact_mod_cast hwall.1
      exact hcast
    have hF_le_G : (B : ℝ) * meanActiveDensity M / M_ridge ≤
        tGlobal M C S_hot Bt b_tilde M_ridge := by
      unfold tGlobal
      apply le_trans _ (le_max_right _ _)
      apply div_le_div_of_nonneg_right _ hMr.le
      have h_lhs : (B : ℝ) * meanActiveDensity M = (∑ b : Fin B, ((M b).card : ℝ)) / (I : ℝ) := by
        unfold meanActiveDensity
        field_simp [hBpos.ne', hIpos.ne']
      rw [h_lhs]
      have h_rhs : Bt * hotFrac S_hot + ∑ g : Fin G, b_tilde g * clusterColdFrac M (C g) S_hot =
          (Bt * (S_hot.card : ℝ) + ∑ g : Fin G, b_tilde g * ((clusterColdUnion M (C g) S_hot).card : ℝ)) /
            (I : ℝ) := by
        unfold hotFrac clusterColdFrac
        simp_rw [← mul_div_assoc]
        rw [← sum_div_real, ← add_div]
      rw [h_rhs]
      apply div_le_div_of_nonneg_right _ hIpos.le
      have hcast : (∑ b : Fin B, ((M b).card : ℝ)) ≤
          (B : ℝ) * (S_hot.card : ℝ) +
            ∑ g : Fin G, ((C g).card : ℝ) * ((clusterColdUnion M (C g) S_hot).card : ℝ) := by
        exact_mod_cast hwall.2.1
      have hterm1 : (B : ℝ) * (S_hot.card : ℝ) ≤ Bt * (S_hot.card : ℝ) :=
        mul_le_mul_of_nonneg_right hBt' (Nat.cast_nonneg _)
      have hterm2 : (∑ g : Fin G, ((C g).card : ℝ) * ((clusterColdUnion M (C g) S_hot).card : ℝ)) ≤
          ∑ g : Fin G, b_tilde g * ((clusterColdUnion M (C g) S_hot).card : ℝ) :=
        Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_right (hbt g) (Nat.cast_nonneg _)
      linarith
    exact ⟨hG_le_S, hU_le_G, hF_le_G⟩
  -- Unpadded `sDownGlobal` ceiling helper
  have h_unpadded_cap : ∀ S_hot : Finset (Fin I),
      sDownGlobal M C S_hot (B : ℝ) b_tilde M_ridge ≤
        min (max 1 ((B : ℝ) / M_ridge) / batchUnionFrac M) (1 / meanActiveDensity M) := by
    intro S_hot
    obtain ⟨_, hU_le, hF_le⟩ := h_core S_hot (B : ℝ) le_rfl
    have htd_nonneg : 0 ≤ tDense (B : ℝ) M_ridge := by
      unfold tDense; exact le_trans zero_le_one (le_max_left _ _)
    unfold sDownGlobal
    apply le_min
    · unfold tDense
      exact div_le_div_of_nonneg_left htd_nonneg hU_pos hU_le
    · rcases le_total ((B : ℝ) / M_ridge) 1 with hmem | hcomp
      · have htd : tDense (B : ℝ) M_ridge = 1 := by unfold tDense; exact max_eq_left hmem
        rw [htd]
        exact div_le_div_of_nonneg_left zero_le_one hp_pos (hp_le_U.trans hU_le)
      · have htd : tDense (B : ℝ) M_ridge = (B : ℝ) / M_ridge := by
          unfold tDense; exact max_eq_right hcomp
        rw [htd]
        have hF_pos : 0 < (B : ℝ) * meanActiveDensity M / M_ridge :=
          div_pos (mul_pos hBpos hp_pos) hMr
        calc
          ((B : ℝ) / M_ridge) / tGlobal M C S_hot (B : ℝ) b_tilde M_ridge
              ≤ ((B : ℝ) / M_ridge) / ((B : ℝ) * meanActiveDensity M / M_ridge) :=
            div_le_div_of_nonneg_left (by positivity) hF_pos hF_le
          _ = 1 / meanActiveDensity M := by
            field_simp [hBpos.ne', hMr.ne', hp_pos.ne']
  constructor
  · intro S_hot
    obtain ⟨hG_le_S, hU_le_G, hF_le_G⟩ := h_core S_hot B_tilde hBt
    have htd_nonneg : 0 ≤ tDense B_tilde M_ridge := by
      unfold tDense; exact le_trans zero_le_one (le_max_left _ _)
    have hF_pos : 0 < (B : ℝ) * meanActiveDensity M / M_ridge :=
      div_pos (mul_pos hBpos hp_pos) hMr
    refine ⟨hG_le_S, hU_le_G, hF_le_G, ?_, h_unpadded_cap S_hot⟩
    unfold sDownGlobal
    exact le_min
      (div_le_div_of_nonneg_left htd_nonneg hU_pos hU_le_G)
      (div_le_div_of_nonneg_left htd_nonneg hF_pos hF_le_G)
  · intro b_const hbal
    have hcold_empty : ∀ g : Fin G, clusterColdFrac M (C g) ∅ = clusterUnionFrac M (C g) := by
      intro g
      unfold clusterColdFrac clusterUnionFrac clusterColdUnion clusterUnion
      simp
    have hhot_empty : hotFrac (∅ : Finset (Fin I)) = 0 := by
      unfold hotFrac; simp
    have hsum_nonneg : 0 ≤ ∑ g : Fin G, clusterUnionFrac M (C g) :=
      Finset.sum_nonneg fun g _ => by unfold clusterUnionFrac; positivity
    have hplain_eq_sum : tPlain M C b_tilde M_ridge =
        (∑ g : Fin G, clusterUnionFrac M (C g)) * max 1 (b_const / M_ridge) := by
      unfold tPlain
      simp_rw [hbal, ← Finset.sum_mul]
    have hplain_eq_global : ∀ Bt : ℝ,
        tPlain M C b_tilde M_ridge = tGlobal M C ∅ Bt b_tilde M_ridge := by
      intro Bt
      rw [hplain_eq_sum]
      unfold tGlobal
      simp_rw [hhot_empty, hcold_empty, hbal]
      rw [mul_zero, zero_add, zero_add, ← Finset.mul_sum]
      rw [mul_max_of_nonneg _ _ hsum_nonneg]
      congr 1
      · ring
      · ring
    have hplain_eq_G : tPlain M C b_tilde M_ridge =
        (G : ℝ) * ((∑ g : Fin G, clusterUnionFrac M (C g)) / (G : ℝ)) *
          max 1 (b_const / M_ridge) := by
      rw [hplain_eq_sum]
      have hcancel : (G : ℝ) * ((∑ g : Fin G, clusterUnionFrac M (C g)) / (G : ℝ)) =
          ∑ g : Fin G, clusterUnionFrac M (C g) := mul_div_cancel₀ _ hGpos.ne'
      rw [hcancel]
    refine ⟨hplain_eq_global B_tilde, hplain_eq_G, ?_⟩
    intro S_hot_opt hopt
    refine ⟨?_, h_unpadded_cap S_hot_opt⟩
    unfold sDownPlain sDownGlobal
    rw [hplain_eq_global (B : ℝ)]
    have htd_nonneg : 0 ≤ tDense (B : ℝ) M_ridge := by
      unfold tDense; exact le_trans zero_le_one (le_max_left _ _)
    have hopt_pos : 0 < tGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge :=
      lt_of_lt_of_le hU_pos (h_core S_hot_opt (B : ℝ) le_rfl).2.1
    exact div_le_div_of_nonneg_left htd_nonneg hopt_pos hopt

theorem thm_6a_mixed_topic_threshold_and_m5_max_impossibility
    (B M_ridge U S_down S_req : ℝ)
    (hMr : 0 < M_ridge) (hSreq : 1 < S_req) :
    (U = 1 → S_down ≤ max 1 (B / M_ridge) / U → S_req ≤ S_down → S_req * M_ridge ≤ B) ∧
    ((128 : ℝ) / 66 < (6187 / 3187 : ℝ)) ∧
    (0 < S_down → B ≤ 128 → S_down ≤ max 1 (B / 66) →
      S_down < (6187 / 3187 : ℝ) ∧ amdahlE2E (269 / 1000 : ℝ) S_down < (115 / 100 : ℝ)) ∧
    (0 < S_down → B ≤ 32 → S_down ≤ max 1 (B / (227 / 10 : ℝ)) →
      S_down < (6187 / 3187 : ℝ) ∧ amdahlE2E (269 / 1000 : ℝ) S_down < (115 / 100 : ℝ)) := by
  refine ⟨?_, by norm_num, ?_, ?_⟩
  · intro hU hcap hreq
    rw [hU, div_one] at hcap
    have hmax : S_req ≤ max 1 (B / M_ridge) := hreq.trans hcap
    rcases le_max_iff.mp hmax with h1 | h2
    · linarith
    · rwa [le_div_iff₀ hMr] at h2
  · intro hs0 hB hcap
    have hlt : S_down < (6187 / 3187 : ℝ) := by
      have hmax : max 1 (B / 66) < (6187 / 3187 : ℝ) :=
        max_lt (by norm_num) (by linarith)
      exact lt_of_le_of_lt hcap hmax
    refine ⟨hlt, ?_⟩
    by_contra hge
    push Not at hge
    have hreq := (thm_6a_gemma4_qwen35_amdahl_gates S_down hs0).2.1.mp hge
    linarith
  · intro hs0 hB hcap
    have hlt : S_down < (6187 / 3187 : ℝ) := by
      have hmax : max 1 (B / (227 / 10 : ℝ)) < (6187 / 3187 : ℝ) :=
        max_lt (by norm_num) (by linarith)
      exact lt_of_le_of_lt hcap hmax
    refine ⟨hlt, ?_⟩
    by_contra hge
    push Not at hge
    have hreq := (thm_6a_gemma4_qwen35_amdahl_gates S_down hs0).2.1.mp hge
    linarith

theorem thm_6a_pigeonhole_topic_capacity {I K : ℕ}
    (hI : 0 < I) (hK : 0 < K)
    (S_core : Finset (Fin I)) (P : Fin K → Finset (Fin I))
    (hdisjP : Pairwise fun k₁ k₂ => Disjoint (P k₁) (P k₂))
    (hdisjCore : ∀ k : Fin K, Disjoint (P k) S_core)
    (q : Fin K → Fin I → ℝ)
    (hq0 : ∀ k i, 0 ≤ q k i) (hq1 : ∀ k i, q k i ≤ 1)
    (hsupp : ∀ k i, i ∉ S_core ∪ P k → q k i = 0)
    (p_bar ω : ℝ) (hω : ω = (S_core.card : ℝ) / (I : ℝ))
    (hmean : ∀ k : Fin K, p_bar ≤ (∑ i : Fin I, q k i) / (I : ℝ)) :
    p_bar ≤ ω + (1 - ω) / (K : ℝ) ∧
    (ω < p_bar → (K : ℝ) ≤ (1 - ω) / (p_bar - ω)) := by
  have hIpos : (0 : ℝ) < I := Nat.cast_pos.mpr hI
  have hKpos : (0 : ℝ) < K := Nat.cast_pos.mpr hK
  have _ : ∀ k i, 0 ≤ q k i := hq0
  -- Per-topic support ceiling: `p_bar * I ≤ |S_core| + |P k|`
  have htopic : ∀ k : Fin K, p_bar * (I : ℝ) ≤ (S_core.card : ℝ) + ((P k).card : ℝ) := by
    intro k
    have hm : p_bar * (I : ℝ) ≤ ∑ i : Fin I, q k i := (le_div_iff₀ hIpos).mp (hmean k)
    have hsum_eq : (∑ i : Fin I, q k i) = ∑ i ∈ S_core ∪ P k, q k i := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro i _ hnot
      exact hsupp k i hnot
    have hsum_le : (∑ i ∈ S_core ∪ P k, q k i) ≤ ((S_core ∪ P k).card : ℝ) := by
      calc
        (∑ i ∈ S_core ∪ P k, q k i) ≤ ∑ _i ∈ S_core ∪ P k, (1 : ℝ) :=
          Finset.sum_le_sum (fun i _ => hq1 k i)
        _ = ((S_core ∪ P k).card : ℝ) := by simp
    have hcard : ((S_core ∪ P k).card : ℝ) = (S_core.card : ℝ) + ((P k).card : ℝ) := by
      have hd : Disjoint S_core (P k) := (hdisjCore k).symm
      exact_mod_cast Finset.card_union_of_disjoint hd
    linarith
  -- Pigeonhole budget on pairwise-disjoint private pools: `|S_core| + ∑_k |P k| ≤ I`
  have hbudget_nat : S_core.card + ∑ k : Fin K, (P k).card ≤ I := by
    have hpd : ((Finset.univ : Finset (Fin K)) : Set (Fin K)).PairwiseDisjoint P := by
      intro k₁ _ k₂ _ hne
      exact hdisjP hne
    have hdisj_union : Disjoint S_core (Finset.univ.biUnion P) := by
      rw [Finset.disjoint_biUnion_right]
      intro k _
      exact (hdisjCore k).symm
    have hcard_eq : (S_core ∪ Finset.univ.biUnion P).card =
        S_core.card + ∑ k : Fin K, (P k).card := by
      rw [Finset.card_union_of_disjoint hdisj_union, Finset.card_biUnion hpd]
    calc
      S_core.card + ∑ k : Fin K, (P k).card
          = (S_core ∪ Finset.univ.biUnion P).card := hcard_eq.symm
      _ ≤ (Finset.univ : Finset (Fin I)).card := Finset.card_le_card (Finset.subset_univ _)
      _ = I := by simp
  have hbudget : (S_core.card : ℝ) + ∑ k : Fin K, ((P k).card : ℝ) ≤ (I : ℝ) := by
    exact_mod_cast hbudget_nat
  -- Sum per-topic bounds over `k : Fin K`
  have htotal : (K : ℝ) * (p_bar * (I : ℝ)) ≤
      (K : ℝ) * (S_core.card : ℝ) + ((I : ℝ) - (S_core.card : ℝ)) := by
    have hs : (∑ _k : Fin K, p_bar * (I : ℝ)) ≤
        ∑ k : Fin K, ((S_core.card : ℝ) + ((P k).card : ℝ)) :=
      Finset.sum_le_sum (fun k _ => htopic k)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul] at hs
    linarith
  have hmain : p_bar ≤ ω + (1 - ω) / (K : ℝ) := by
    rw [hω]
    have hKI : 0 < (K : ℝ) * (I : ℝ) := mul_pos hKpos hIpos
    have hdiv : p_bar ≤
        ((K : ℝ) * (S_core.card : ℝ) + ((I : ℝ) - (S_core.card : ℝ))) / ((K : ℝ) * (I : ℝ)) := by
      rw [le_div_iff₀ hKI]
      linarith
    have hident :
        ((K : ℝ) * (S_core.card : ℝ) + ((I : ℝ) - (S_core.card : ℝ))) / ((K : ℝ) * (I : ℝ)) =
        (S_core.card : ℝ) / (I : ℝ) + (1 - (S_core.card : ℝ) / (I : ℝ)) / (K : ℝ) := by
      field_simp [hIpos.ne', hKpos.ne']
    linarith
  refine ⟨hmain, ?_⟩
  intro hlt
  have hgap : 0 < p_bar - ω := by linarith
  rw [le_div_iff₀ hgap]
  have h1 : p_bar - ω ≤ (1 - ω) / (K : ℝ) := by linarith
  have h2 : (p_bar - ω) * (K : ℝ) ≤ 1 - ω := (le_div_iff₀ hKpos).mp h1
  linarith

/-! ### Group 2: Target 5B-alg — Symbol-Bounded BWT / `Ψ` Run Identity & Fibonacci BPE Growth -/

private lemma list_cons_lt_cons_iff {α : Type*} [LinearOrder α] (a b : α) (l₁ l₂ : List α) :
    (a :: l₁ < b :: l₂) ↔ a < b ∨ (a = b ∧ l₁ < l₂) := by
  constructor
  · intro h
    cases h with
    | rel hab => exact Or.inl hab
    | cons htail => exact Or.inr ⟨rfl, htail⟩
  · intro h
    rcases h with hab | ⟨rfl, htail⟩
    · exact List.Lex.rel hab
    · exact List.Lex.cons htail

private lemma list_ofFn_lt_iff {m : ℕ} {α : Type*} [LinearOrder α] (f g : Fin m → α) :
    List.ofFn f < List.ofFn g ↔
      ∃ k : Fin m, (∀ j : Fin m, j < k → f j = g j) ∧ f k < g k := by
  induction m with
  | zero =>
    simp [List.ofFn_zero]
  | succ m ih =>
    rw [List.ofFn_succ, List.ofFn_succ, list_cons_lt_cons_iff, ih]
    constructor
    · rintro (h0 | ⟨h0, ⟨k, hk_eq, hk_lt⟩⟩)
      · exact ⟨0, fun j hj => (Fin.not_lt_zero j hj).elim, h0⟩
      · refine ⟨k.succ, fun j hj => ?_, hk_lt⟩
        refine Fin.cases (fun _ => h0) (fun j' hj' => hk_eq j' (Fin.succ_lt_succ_iff.mp hj')) j hj
    · rintro ⟨k, hk_eq, hk_lt⟩
      refine Fin.cases ?_ ?_ k hk_eq hk_lt
      · intro _ h0; exact Or.inl h0
      · intro k' hk_eq' hk_lt'
        refine Or.inr ⟨hk_eq' 0 (Fin.succ_pos k'), ⟨k', fun j' hj' => ?_, hk_lt'⟩⟩
        exact hk_eq' j'.succ (Fin.succ_lt_succ_iff.mpr hj')

private lemma cyclicRot_injective_of_sentinel {n : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (hsent : HasUniqueMinSentinel S) :
    Function.Injective (cyclicRot S) := by
  intro p q hpq
  by_contra hne
  let t : Fin (n + 1) := Fin.last n - p
  have hp_t : p + t = Fin.last n := by
    show p + (Fin.last n - p) = Fin.last n
    abel
  have hq_t : q + t ≠ Fin.last n := by
    intro h
    apply hne
    have : p + t = q + t := by rw [hp_t, h]
    exact add_right_cancel this
  have hval_eq : S (p + t) = S (q + t) := by
    have hget := congrArg (fun l => l[t.val]?) hpq
    simp only [cyclicRot] at hget
    have hltp : t.val < (List.ofFn fun u : Fin (n + 1) => S (p + u)).length := by
      rw [List.length_ofFn]; exact t.isLt
    have hltq : t.val < (List.ofFn fun u : Fin (n + 1) => S (q + u)).length := by
      rw [List.length_ofFn]; exact t.isLt
    rw [List.getElem?_eq_getElem hltp, List.getElem?_eq_getElem hltq] at hget
    simp only [List.getElem_ofFn, Option.some.injEq] at hget
    exact hget
  have hlt : S (Fin.last n) < S (q + t) := hsent (q + t) hq_t
  rw [hp_t] at hval_eq
  exact ne_of_lt hlt hval_eq

private lemma strictMono_fin_id_le {m : ℕ} (g : Fin m → Fin m) (hg : StrictMono g) :
    ∀ i : Fin m, i.val ≤ (g i).val := by
  have haux : ∀ k : ℕ, ∀ hk : k < m, k ≤ (g ⟨k, hk⟩).val := by
    intro k
    induction k with
    | zero => intro _; exact Nat.zero_le _
    | succ k ih =>
      intro hk
      have hk' : k < m := by omega
      have h1 : k ≤ (g ⟨k, hk'⟩).val := ih hk'
      have h2 : (g ⟨k, hk'⟩).val < (g ⟨k + 1, hk⟩).val := hg (show (⟨k, hk'⟩ : Fin m) < ⟨k + 1, hk⟩ by
        show k < k + 1; omega)
      omega
  intro i
  exact haux i.val i.isLt

private lemma strictMono_perm_unique {m : ℕ} {β : Type*} [LinearOrder β]
    {f : Fin m → β} {e₁ e₂ : Equiv.Perm (Fin m)}
    (h₁ : StrictMono (f ∘ e₁)) (h₂ : StrictMono (f ∘ e₂)) : e₁ = e₂ := by
  let π : Equiv.Perm (Fin m) := e₁.trans e₂.symm
  have hπ_mono : StrictMono π := by
    intro a b hab
    have hlt : f (e₁ a) < f (e₁ b) := h₁ hab
    have hlt' : f (e₂ (π a)) < f (e₂ (π b)) := by simpa [π] using hlt
    exact h₂.lt_iff_lt.mp hlt'
  have hπ_symm_mono : StrictMono π.symm := by
    intro a b hab
    by_contra hnot
    have hle : π.symm b ≤ π.symm a := le_of_not_gt hnot
    have hba : b ≤ a := by simpa using hπ_mono.monotone hle
    exact not_lt_of_ge hba hab
  have hπ_id : ∀ i : Fin m, π i = i := by
    intro i
    have h1 : i.val ≤ (π i).val := strictMono_fin_id_le π hπ_mono i
    have h2 : (π i).val ≤ (π.symm (π i)).val := strictMono_fin_id_le π.symm hπ_symm_mono (π i)
    simp only [Equiv.symm_apply_apply] at h2
    exact Fin.ext (le_antisymm h2 h1)
  apply Equiv.ext
  intro r
  have h := hπ_id r
  simpa [π, Equiv.symm_apply_eq] using h

private lemma fin_strictMono_of_lt_succ {m : ℕ} {β : Type*} [Preorder β] (f : Fin (m + 1) → β)
    (hstep : ∀ i : Fin m, f i.castSucc < f i.succ) : StrictMono f := by
  intro a b hab
  have haux : ∀ d : ℕ, ∀ (a b : Fin (m + 1)), b.val - a.val = d → a < b → f a < f b := by
    intro d
    induction d with
    | zero =>
      intro a b hd hab'
      have : a.val < b.val := hab'
      omega
    | succ d ih =>
      intro a b hd hab'
      have ha_lt : a.val < m := by
        have : a.val < b.val := hab'
        have : b.val < m + 1 := b.isLt
        omega
      let i0 : Fin m := ⟨a.val, ha_lt⟩
      have hi0_cast : i0.castSucc = a := Fin.ext rfl
      have h1 : f a < f i0.succ := by rw [← hi0_cast]; exact hstep i0
      by_cases hlast : i0.succ = b
      · rwa [hlast] at h1
      · have hlt_next : i0.succ < b := by
          show a.val + 1 < b.val
          have hne_val : a.val + 1 ≠ b.val := fun heq => hlast (Fin.ext heq)
          have hlt : a.val < b.val := hab'
          omega
        exact lt_trans h1 (ih i0.succ b (by show b.val - (a.val + 1) = d; omega) hlt_next)
  exact haux (b.val - a.val) a b rfl hab

theorem thm_5b_sentinel_unique_suffix_array {n : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (hsent : HasUniqueMinSentinel S) :
    ∃! SA : Equiv.Perm (Fin (n + 1)), IsSuffixArray S SA := by
  have hinj : Function.Injective (cyclicRot S) := cyclicRot_injective_of_sentinel S hsent
  let img := Finset.image (cyclicRot S) (Finset.univ : Finset (Fin (n + 1)))
  have hcard : img.card = n + 1 := by
    rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_fin]
  let iso : Fin (n + 1) ≃o img := img.orderIsoOfFin hcard
  let toImg : Fin (n + 1) ≃ img :=
    Equiv.ofBijective (fun p => ⟨cyclicRot S p, Finset.mem_image_of_mem _ (Finset.mem_univ p)⟩)
      ⟨fun p q h => hinj (congrArg Subtype.val h),
       fun ⟨x, hx⟩ => by
         obtain ⟨p, _, rfl⟩ := Finset.mem_image.mp hx
         exact ⟨p, rfl⟩⟩
  let SA : Equiv.Perm (Fin (n + 1)) := iso.toEquiv.trans toImg.symm
  have hSA_apply : ∀ r : Fin (n + 1), cyclicRot S (SA r) = (iso r).val := by
    intro r
    have h1 : toImg (SA r) = iso r := by
      simp [SA]
    exact congrArg Subtype.val h1
  have hSA : IsSuffixArray S SA := by
    intro r₁ r₂ hr
    dsimp only
    rw [hSA_apply r₁, hSA_apply r₂]
    exact iso.strictMono hr
  refine ⟨SA, hSA, fun SA' hSA' => strictMono_perm_unique (f := cyclicRot S) hSA' hSA⟩

private lemma bwtFirst_mono_of_isSuffixArray {n : ℕ} {α : Type*} [LinearOrder α]
    {S : Fin (n + 1) → α} {SA : Equiv.Perm (Fin (n + 1))} (hSA : IsSuffixArray S SA)
    {r₁ r₂ : Fin (n + 1)} (hr : r₁ ≤ r₂) :
    bwtFirst S SA r₁ ≤ bwtFirst S SA r₂ := by
  rcases eq_or_lt_of_le hr with rfl | hlt
  · exact le_rfl
  · have hrot : cyclicRot S (SA r₁) < cyclicRot S (SA r₂) := hSA hlt
    rw [cyclicRot, cyclicRot, list_ofFn_lt_iff] at hrot
    obtain ⟨k, hk_eq, hk_lt⟩ := hrot
    by_cases hk0 : k = 0
    · subst hk0
      simpa [bwtFirst] using le_of_lt hk_lt
    · have h0lt : (0 : Fin (n + 1)) < k := Nat.pos_of_ne_zero (fun h => hk0 (Fin.ext h))
      have heq := hk_eq 0 h0lt
      simpa [bwtFirst] using le_of_eq heq

private lemma fin_last_eq_neg_one (n : ℕ) : (Fin.last n : Fin (n + 1)) = -1 := by
  apply Fin.ext
  have h1 : (Fin.last n + 1 : Fin (n + 1)) = 0 := by
    apply Fin.ext
    simp
  have h2 : (Fin.last n : Fin (n + 1)) = -1 := eq_neg_of_add_eq_zero_left h1
  exact congrArg Fin.val h2

private lemma lf_strictMono_of_bwtLast_eq {n : ℕ} {α : Type*} [LinearOrder α]
    {S : Fin (n + 1) → α} {SA : Equiv.Perm (Fin (n + 1))} (hSA : IsSuffixArray S SA)
    {r₁ r₂ : Fin (n + 1)} (hr : r₁ < r₂) (hlast : bwtLast S SA r₁ = bwtLast S SA r₂) :
    lfFunc SA r₁ < lfFunc SA r₂ := by
  have hrot : cyclicRot S (SA r₁) < cyclicRot S (SA r₂) := hSA hr
  rw [cyclicRot, cyclicRot, list_ofFn_lt_iff] at hrot
  obtain ⟨k, hk_eq, hk_lt⟩ := hrot
  have hk_ne_last : k ≠ Fin.last n := by
    intro hkl
    subst hkl
    rw [fin_last_eq_neg_one, ← sub_eq_add_neg, ← sub_eq_add_neg] at hk_lt
    exact ne_of_lt hk_lt hlast
  have hk_lt_n : k.val < n := lt_of_le_of_ne (Nat.lt_succ_iff.mp k.isLt) (fun h => hk_ne_last (Fin.ext h))
  let k' : Fin (n + 1) := ⟨k.val + 1, by omega⟩
  have hk'_eq : k' = k + 1 := by
    apply Fin.ext
    have h1 : (k + 1 : Fin (n + 1)).val = (k.val + 1) % (n + 1) := by
      cases n with
      | zero => omega
      | succ m =>
        simp [Fin.val_add, Nat.mod_eq_of_lt (by omega : 1 < m + 2)]
    rw [h1, Nat.mod_eq_of_lt (by omega)]
  have hrot_lf : cyclicRot S (SA (lfFunc SA r₁)) < cyclicRot S (SA (lfFunc SA r₂)) := by
    have hSA_lf : ∀ r, SA (lfFunc SA r) = SA r - 1 := by
      intro r
      simp [lfFunc, psiFunc, Equiv.addRight, sub_eq_add_neg]
    rw [hSA_lf r₁, hSA_lf r₂, cyclicRot, cyclicRot, list_ofFn_lt_iff]
    refine ⟨k', ?_, ?_⟩
    · intro j hj
      by_cases hj0 : j = 0
      · subst hj0
        simpa [bwtLast] using hlast
      · have hj_pos : 0 < j.val := Nat.pos_of_ne_zero (fun h => hj0 (Fin.ext h))
        let j₀ : Fin (n + 1) := ⟨j.val - 1, by omega⟩
        have hj₀_lt : j₀ < k := by
          show j.val - 1 < k.val
          have : j.val < k.val + 1 := hj
          omega
        have hj_eq : j = j₀ + 1 := by
          apply Fin.ext
          have h1 : (j₀ + 1 : Fin (n + 1)).val = (j₀.val + 1) % (n + 1) := by
            cases n with
            | zero => omega
            | succ m =>
              simp [Fin.val_add, Nat.mod_eq_of_lt (by omega : 1 < m + 2)]
          rw [h1]
          have : j₀.val + 1 = j.val := by dsimp [j₀]; omega
          rw [this, Nat.mod_eq_of_lt j.isLt]
        rw [hj_eq]
        have h_add : ∀ x : Fin (n + 1), x - 1 + (j₀ + 1) = x + j₀ := fun x => by abel
        rw [h_add, h_add]
        exact hk_eq j₀ hj₀_lt
    · rw [hk'_eq]
      have h_add : ∀ x : Fin (n + 1), x - 1 + (k + 1) = x + k := fun x => by abel
      rw [h_add, h_add]
      exact hk_lt
  exact hSA.lt_iff_lt.mp hrot_lf

private lemma psi_strictMono_of_bwtFirst_eq {n : ℕ} {α : Type*} [LinearOrder α]
    {S : Fin (n + 1) → α} {SA : Equiv.Perm (Fin (n + 1))} (hSA : IsSuffixArray S SA)
    {i₁ i₂ : Fin (n + 1)} (hi : i₁ < i₂) (hfirst : bwtFirst S SA i₁ = bwtFirst S SA i₂) :
    psiFunc SA i₁ < psiFunc SA i₂ := by
  have hrot : cyclicRot S (SA i₁) < cyclicRot S (SA i₂) := hSA hi
  rw [cyclicRot, cyclicRot, list_ofFn_lt_iff] at hrot
  obtain ⟨k, hk_eq, hk_lt⟩ := hrot
  have hk_ne_zero : k ≠ 0 := by
    intro hk0
    subst hk0
    rw [add_zero, add_zero] at hk_lt
    exact ne_of_lt hk_lt hfirst
  have hk_pos : 0 < k.val := Nat.pos_of_ne_zero (fun h => hk_ne_zero (Fin.ext h))
  let k' : Fin (n + 1) := ⟨k.val - 1, by omega⟩
  have hk'_add : (1 : Fin (n + 1)) + k' = k := by
    apply Fin.ext
    cases n with
    | zero => omega
    | succ m =>
      have h1 : ((1 : Fin (m + 2)) + k').val = (1 + k'.val) % (m + 2) := by
        simp [Fin.val_add, Nat.mod_eq_of_lt (by omega : 1 < m + 2)]
      rw [h1]
      have h2 : 1 + k'.val = k.val := by dsimp [k']; omega
      rw [h2, Nat.mod_eq_of_lt k.isLt]
  have hrot_psi : cyclicRot S (SA (psiFunc SA i₁)) < cyclicRot S (SA (psiFunc SA i₂)) := by
    have hSA_psi : ∀ i, SA (psiFunc SA i) = SA i + 1 := by
      intro i
      simp [psiFunc, Equiv.addRight]
    rw [hSA_psi i₁, hSA_psi i₂, cyclicRot, cyclicRot, list_ofFn_lt_iff]
    refine ⟨k', ?_, ?_⟩
    · intro j hj
      have hj_lt : j.val < k.val - 1 := hj
      let j' : Fin (n + 1) := ⟨j.val + 1, by omega⟩
      have hj'_lt : j' < k := by show j.val + 1 < k.val; omega
      have hj'_eq : (1 : Fin (n + 1)) + j = j' := by
        apply Fin.ext
        cases n with
        | zero => omega
        | succ m =>
          have h1 : ((1 : Fin (m + 2)) + j).val = (1 + j.val) % (m + 2) := by
            simp [Fin.val_add, Nat.mod_eq_of_lt (by omega : 1 < m + 2)]
          rw [h1]
          have h2 : 1 + j.val = j'.val := by dsimp [j']; omega
          rw [h2, Nat.mod_eq_of_lt j'.isLt]
      rw [add_assoc, add_assoc, hj'_eq]
      exact hk_eq j' hj'_lt
    · rw [add_assoc, add_assoc, hk'_add]
      exact hk_lt
  exact hSA.lt_iff_lt.mp hrot_psi

theorem thm_5b_r_psi_eq_r_bwt {n : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (SA : Equiv.Perm (Fin (n + 1))) (hSA : IsSuffixArray S SA) :
    rPsi S SA = rBWT S SA ∧
    psiContinuationCount S SA = bwtContinuationCount S SA ∧
    rPsi S SA + psiContinuationCount S SA = n + 1 ∧
    rBWT S SA + bwtContinuationCount S SA = n + 1 := by
  have hbwt_sum : rBWT S SA + bwtContinuationCount S SA = n + 1 := by
    unfold rBWT bwtContinuationCount
    have hpart := Finset.card_filter_add_card_filter_not
      (s := (Finset.univ : Finset (Fin n)))
      (p := fun r : Fin n => bwtLast S SA r.castSucc = bwtLast S SA r.succ)
    simp only [Finset.card_univ, Fintype.card_fin] at hpart
    change (Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc = bwtLast S SA r.succ)).card +
      (Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc ≠ bwtLast S SA r.succ)).card = n at hpart
    omega
  have hpsi_sum : rPsi S SA + psiContinuationCount S SA = n + 1 := by
    unfold rPsi psiContinuationCount
    have hpart := Finset.card_filter_add_card_filter_not
      (s := (Finset.univ : Finset (Fin n)))
      (p := fun i : Fin n =>
        bwtFirst S SA i.castSucc = bwtFirst S SA i.succ ∧
          (psiFunc SA i.succ).val = (psiFunc SA i.castSucc).val + 1)
    simp only [Finset.card_univ, Fintype.card_fin] at hpart
    omega
  -- Key symbol-preservation identities for `LF` and `Ψ`
  have hF_lf : ∀ r : Fin (n + 1), bwtFirst S SA (lfFunc SA r) = bwtLast S SA r := by
    intro r; simp [bwtFirst, bwtLast, lfFunc, psiFunc, Equiv.addRight, sub_eq_add_neg]
  have hB_psi : ∀ i : Fin (n + 1), bwtLast S SA (psiFunc SA i) = bwtFirst S SA i := by
    intro i; simp [bwtFirst, bwtLast, psiFunc, Equiv.addRight]
  -- Exact bijection between BWT continuations and `Ψ` continuations
  have hcont_eq : psiContinuationCount S SA = bwtContinuationCount S SA := by
    unfold psiContinuationCount bwtContinuationCount
    symm
    let Bset := Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc = bwtLast S SA r.succ)
    let Pset := Finset.univ.filter (fun i : Fin n =>
      bwtFirst S SA i.castSucc = bwtFirst S SA i.succ ∧
        (psiFunc SA i.succ).val = (psiFunc SA i.castSucc).val + 1)
    change Bset.card = Pset.card
    -- Forward map: `r ∈ Bset ↦ ⟨(lfFunc SA r.castSucc).val, _⟩ ∈ Pset`
    have h_fwd_lt : ∀ r ∈ Bset, (lfFunc SA r.castSucc).val < n := by
      intro r hr
      have hlast : bwtLast S SA r.castSucc = bwtLast S SA r.succ := (Finset.mem_filter.mp hr).2
      have hlt : lfFunc SA r.castSucc < lfFunc SA r.succ :=
        lf_strictMono_of_bwtLast_eq hSA Fin.castSucc_lt_succ hlast
      have hlt_val : (lfFunc SA r.castSucc).val < (lfFunc SA r.succ).val := hlt
      have hbd : (lfFunc SA r.succ).val < n + 1 := (lfFunc SA r.succ).isLt
      omega
    have h_fwd_succ : ∀ r (hr : r ∈ Bset),
        (lfFunc SA r.succ).val = (lfFunc SA r.castSucc).val + 1 := by
      intro r hr
      have hlast : bwtLast S SA r.castSucc = bwtLast S SA r.succ := (Finset.mem_filter.mp hr).2
      have hlt : lfFunc SA r.castSucc < lfFunc SA r.succ :=
        lf_strictMono_of_bwtLast_eq hSA Fin.castSucc_lt_succ hlast
      by_contra hne
      have hgap : (lfFunc SA r.castSucc).val + 1 < (lfFunc SA r.succ).val := by
        have hlt_val : (lfFunc SA r.castSucc).val < (lfFunc SA r.succ).val := hlt
        omega
      let k : Fin (n + 1) := ⟨(lfFunc SA r.castSucc).val + 1, by
        have := (lfFunc SA r.succ).isLt; omega⟩
      have h1 : lfFunc SA r.castSucc < k := by show (lfFunc SA r.castSucc).val < (lfFunc SA r.castSucc).val + 1; omega
      have h2 : k < lfFunc SA r.succ := hgap
      have hFk : bwtFirst S SA k = bwtFirst S SA (lfFunc SA r.castSucc) := by
        have hlo : bwtFirst S SA (lfFunc SA r.castSucc) ≤ bwtFirst S SA k :=
          bwtFirst_mono_of_isSuffixArray hSA (le_of_lt h1)
        have hhi : bwtFirst S SA k ≤ bwtFirst S SA (lfFunc SA r.succ) :=
          bwtFirst_mono_of_isSuffixArray hSA (le_of_lt h2)
        have heq : bwtFirst S SA (lfFunc SA r.castSucc) = bwtFirst S SA (lfFunc SA r.succ) := by
          rw [hF_lf, hF_lf, hlast]
        exact le_antisymm (heq ▸ hhi) hlo
      have hpsi1 : psiFunc SA (lfFunc SA r.castSucc) < psiFunc SA k :=
        psi_strictMono_of_bwtFirst_eq hSA h1 hFk.symm
      have hpsi2 : psiFunc SA k < psiFunc SA (lfFunc SA r.succ) :=
        psi_strictMono_of_bwtFirst_eq hSA h2 (by rw [hFk, hF_lf, hF_lf, hlast])
      have hc1 : psiFunc SA (lfFunc SA r.castSucc) = r.castSucc := by simp [lfFunc]
      have hc2 : psiFunc SA (lfFunc SA r.succ) = r.succ := by simp [lfFunc]
      rw [hc1] at hpsi1
      rw [hc2] at hpsi2
      have hv1 : r.val < (psiFunc SA k).val := hpsi1
      have hv2 : (psiFunc SA k).val < r.val + 1 := hpsi2
      omega
    -- Inverse map: `i ∈ Pset ↦ ⟨(psiFunc SA i.castSucc).val, _⟩ ∈ Bset`
    have h_bwd_lt : ∀ i ∈ Pset, (psiFunc SA i.castSucc).val < n := by
      intro i hi
      have hstep : (psiFunc SA i.succ).val = (psiFunc SA i.castSucc).val + 1 :=
        (Finset.mem_filter.mp hi).2.2
      have hbd : (psiFunc SA i.succ).val < n + 1 := (psiFunc SA i.succ).isLt
      omega
    refine Finset.card_bij'
      (fun r hr => ⟨(lfFunc SA r.castSucc).val, h_fwd_lt r hr⟩)
      (fun i hi => ⟨(psiFunc SA i.castSucc).val, h_bwd_lt i hi⟩)
      ?_ ?_ ?_ ?_
    · intro r hr
      have hlast : bwtLast S SA r.castSucc = bwtLast S SA r.succ := (Finset.mem_filter.mp hr).2
      have hstep := h_fwd_succ r hr
      set i : Fin n := ⟨(lfFunc SA r.castSucc).val, h_fwd_lt r hr⟩
      have hi_cast : i.castSucc = lfFunc SA r.castSucc := Fin.ext rfl
      have hi_succ : i.succ = lfFunc SA r.succ := Fin.ext hstep.symm
      rw [Finset.mem_filter]
      refine ⟨Finset.mem_univ i, ?_, ?_⟩
      · rw [hi_cast, hi_succ, hF_lf, hF_lf, hlast]
      · rw [hi_cast, hi_succ]
        simp [lfFunc]
    · intro i hi
      obtain ⟨hfirst, hstep⟩ := (Finset.mem_filter.mp hi).2
      set r : Fin n := ⟨(psiFunc SA i.castSucc).val, h_bwd_lt i hi⟩
      have hr_cast : r.castSucc = psiFunc SA i.castSucc := Fin.ext rfl
      have hr_succ : r.succ = psiFunc SA i.succ := Fin.ext hstep.symm
      rw [Finset.mem_filter]
      refine ⟨Finset.mem_univ r, ?_⟩
      rw [hr_cast, hr_succ, hB_psi, hB_psi, hfirst]
    · intro r hr
      apply Fin.ext
      show (psiFunc SA (⟨(lfFunc SA r.castSucc).val, h_fwd_lt r hr⟩ : Fin n).castSucc).val = r.val
      have hcast : (⟨(lfFunc SA r.castSucc).val, h_fwd_lt r hr⟩ : Fin n).castSucc =
          lfFunc SA r.castSucc := Fin.ext rfl
      rw [hcast]
      simp [lfFunc]
    · intro i hi
      apply Fin.ext
      show (lfFunc SA (⟨(psiFunc SA i.castSucc).val, h_bwd_lt i hi⟩ : Fin n).castSucc).val = i.val
      have hcast : (⟨(psiFunc SA i.castSucc).val, h_bwd_lt i hi⟩ : Fin n).castSucc =
          psiFunc SA i.castSucc := Fin.ext rfl
      rw [hcast]
      simp [lfFunc]
  exact ⟨by omega, hcont_eq, hpsi_sum, hbwt_sum⟩

private lemma exists_boundary_between {n : ℕ} {α : Type*} [DecidableEq α]
    (f : Fin (n + 1) → α) {a b : Fin (n + 1)} (hab : a < b) (hne : f a ≠ f b) :
    ∃ r : Fin n, a.val ≤ r.val ∧ r.val < b.val ∧ f r.castSucc ≠ f r.succ := by
  have haux : ∀ d : ℕ, ∀ (a b : Fin (n + 1)), b.val - a.val = d → a < b → f a ≠ f b →
      ∃ r : Fin n, a.val ≤ r.val ∧ r.val < b.val ∧ f r.castSucc ≠ f r.succ := by
    intro d
    induction d with
    | zero =>
      intro a b hd hab _
      have : a.val < b.val := hab
      omega
    | succ d ih =>
      intro a b hd hab hne'
      have ha_lt : a.val < n := by
        have : a.val < b.val := hab
        have : b.val < n + 1 := b.isLt
        omega
      let r0 : Fin n := ⟨a.val, ha_lt⟩
      have hr0_cast : r0.castSucc = a := Fin.ext rfl
      by_cases hstep : f r0.castSucc ≠ f r0.succ
      · exact ⟨r0, le_rfl, hab, hstep⟩
      · push Not at hstep
        have hr0_succ_lt : r0.succ < b := by
          by_contra hnot
          have hge : b.val ≤ r0.succ.val := Nat.le_of_not_lt hnot
          have hlt : a.val < b.val := hab
          have hr0_val : r0.succ.val = a.val + 1 := rfl
          have heq : r0.succ = b := Fin.ext (by omega)
          rw [hr0_cast, heq] at hstep
          exact hne' hstep
        have hne_next : f r0.succ ≠ f b := by
          rw [← hstep, hr0_cast]; exact hne'
        obtain ⟨r, hr1, hr2, hr3⟩ := ih r0.succ b (by show b.val - (a.val + 1) = d; omega) hr0_succ_lt hne_next
        exact ⟨r, by have : a.val + 1 ≤ r.val := hr1; omega, hr2, hr3⟩
  exact haux (b.val - a.val) a b rfl hab hne

theorem thm_5b_alternating_chain_lower_bound {n k : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (SA : Equiv.Perm (Fin (n + 1))) (hSA : IsSuffixArray S SA)
    (p : Fin (k + 1) → Fin (n + 1))
    (hinc : StrictMono (fun j : Fin (k + 1) => cyclicRot S (p j)))
    (halt : ∀ j : Fin k, S (p j.castSucc - 1) ≠ S (p j.succ - 1)) :
    k + 1 ≤ rBWT S SA ∧ k + 1 ≤ rPsi S SA := by
  have hr_eq : rPsi S SA = rBWT S SA := (thm_5b_r_psi_eq_r_bwt S SA hSA).1
  -- Map `p j` into suffix-array ranks `q j = SA⁻¹ (p j)`
  let q : Fin (k + 1) → Fin (n + 1) := fun j => SA.symm (p j)
  have hq_strict : StrictMono q := by
    intro j₁ j₂ hj
    have hrot : cyclicRot S (SA (q j₁)) < cyclicRot S (SA (q j₂)) := by
      simpa [q] using hinc hj
    exact hSA.lt_iff_lt.mp hrot
  -- Pick one boundary `b(j) ∈ [q j, q (j+1))` for each `j : Fin k`
  have hex : ∀ j : Fin k,
      ∃ r : Fin n, (q j.castSucc).val ≤ r.val ∧ r.val < (q j.succ).val ∧
        bwtLast S SA r.castSucc ≠ bwtLast S SA r.succ := by
    intro j
    apply exists_boundary_between (bwtLast S SA) (hq_strict Fin.castSucc_lt_succ)
    simpa [bwtLast, q] using halt j
  choose b hb_lo hb_hi hb_ne using hex
  have hb_inj : Function.Injective b := by
    intro j₁ j₂ heq
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hle : j₁.succ ≤ j₂.castSucc := by
        show j₁.val + 1 ≤ j₂.val
        exact hlt
      have hq_le : (q j₁.succ).val ≤ (q j₂.castSucc).val := hq_strict.monotone hle
      have h1 := hb_hi j₁
      have h2 := hb_lo j₂
      rw [heq] at h1
      omega
    · have hle : j₂.succ ≤ j₁.castSucc := by
        show j₂.val + 1 ≤ j₁.val
        exact hgt
      have hq_le : (q j₂.succ).val ≤ (q j₁.castSucc).val := hq_strict.monotone hle
      have h1 := hb_hi j₂
      have h2 := hb_lo j₁
      rw [← heq] at h1
      omega
  have hb_sub : Finset.image b Finset.univ ⊆
      Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc ≠ bwtLast S SA r.succ) := by
    intro r hr
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.mp hr
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hb_ne j⟩
  have hcard : k ≤
      (Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc ≠ bwtLast S SA r.succ)).card := by
    calc
      k = (Finset.image b (Finset.univ : Finset (Fin k))).card := by
        rw [Finset.card_image_of_injective _ hb_inj, Finset.card_univ, Fintype.card_fin]
      _ ≤ (Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc ≠ bwtLast S SA r.succ)).card :=
        Finset.card_le_card hb_sub
  have hrBWT : k + 1 ≤ rBWT S SA := by
    unfold rBWT; omega
  exact ⟨hrBWT, hr_eq ▸ hrBWT⟩

/-! #### General All-`m` Inductive Proof of Single-Rule Fibonacci BPE (`aa ↦ 3`) `Ω(m)` Growth -/

private def phiSq : List ℕ → List ℕ
  | [] => []
  | 1 :: rest => 1 :: 2 :: 1 :: phiSq rest
  | 2 :: rest => 1 :: 2 :: phiSq rest
  | _ :: rest => phiSq rest

private lemma phiSq_append (u v : List ℕ) : phiSq (u ++ v) = phiSq u ++ phiSq v := by
  induction u with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | zero => simp [phiSq, ih]
    | succ x' =>
      cases x' with
      | zero => simp [phiSq, ih]
      | succ x'' =>
        cases x'' with
        | zero => simp [phiSq, ih]
        | succ _ => simp [phiSq, ih]

private lemma fibWord_eq_phiSq (k : ℕ) : fibWord (k + 2) = phiSq (fibWord k) := by
  induction k using Nat.strong_induction_on with
  | ind k ih =>
    match k with
    | 0 => rfl
    | 1 => rfl
    | k + 2 =>
      change fibWord (k + 3) ++ fibWord (k + 2) = phiSq (fibWord (k + 1) ++ fibWord k)
      rw [phiSq_append, ← ih (k + 1) (by omega), ← ih k (by omega)]

private lemma fibWord_mem_one_two (k : ℕ) : ∀ x ∈ fibWord k, x = 1 ∨ x = 2 := by
  induction k using Nat.strong_induction_on with
  | ind k ih =>
    match k with
    | 0 => intro x hx; simp [fibWord] at hx; exact Or.inl hx
    | 1 => intro x hx; simp [fibWord] at hx; exact hx
    | k + 2 =>
      intro x hx
      change x ∈ fibWord (k + 1) ++ fibWord k at hx
      rcases List.mem_append.mp hx with h1 | h2
      · exact ih (k + 1) (by omega) x h1
      · exact ih k (by omega) x h2

private lemma fibWord_ends_parity (k : ℕ) :
    (k % 2 = 0 → ∃ p, fibWord k = p ++ [1]) ∧
    (k % 2 = 1 → ∃ p, fibWord k = p ++ [2]) := by
  induction k using Nat.strong_induction_on with
  | ind k ih =>
    match k with
    | 0 => exact ⟨fun _ => ⟨[], rfl⟩, fun h => by omega⟩
    | 1 => exact ⟨fun h => by omega, fun _ => ⟨[1], rfl⟩⟩
    | k + 2 =>
      constructor
      · intro he
        obtain ⟨p, hp⟩ := (ih k (by omega)).1 (by omega)
        exact ⟨fibWord (k + 1) ++ p, by
          change fibWord (k + 1) ++ fibWord k = _; rw [hp, List.append_assoc]⟩
      · intro ho
        obtain ⟨p, hp⟩ := (ih k (by omega)).2 (by omega)
        exact ⟨fibWord (k + 1) ++ p, by
          change fibWord (k + 1) ++ fibWord k = _; rw [hp, List.append_assoc]⟩

private def muBlock : List ℕ → List ℕ
  | [] => []
  | 1 :: rest => 2 :: 3 :: muBlock rest
  | 2 :: rest => 2 :: 1 :: muBlock rest
  | _ :: rest => muBlock rest

private lemma muBlock_append (u v : List ℕ) : muBlock (u ++ v) = muBlock u ++ muBlock v := by
  induction u with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | zero => simp [muBlock, ih]
    | succ x' =>
      cases x' with
      | zero => simp [muBlock, ih]
      | succ x'' =>
        cases x'' with
        | zero => simp [muBlock, ih]
        | succ _ => simp [muBlock, ih]

private lemma muBlock_pos (u : List ℕ) : ∀ x ∈ muBlock u, 0 < x := by
  induction u with
  | nil => intro x hx; cases hx
  | cons a as ih =>
    cases a with
    | zero => exact ih
    | succ a' =>
      cases a' with
      | zero =>
        intro x hx
        simp [muBlock] at hx
        rcases hx with rfl | rfl | h <;> [omega; omega; exact ih x h]
      | succ a'' =>
        cases a'' with
        | zero =>
          intro x hx
          simp [muBlock] at hx
          rcases hx with rfl | rfl | h <;> [omega; omega; exact ih x h]
        | succ _ => exact ih

private lemma phiSq_starts_12 (u : List ℕ) (hu : ∀ x ∈ u, x = 1 ∨ x = 2) :
    ∃ rest, phiSq (u ++ [1]) = 1 :: 2 :: rest := by
  cases u with
  | nil => exact ⟨[1], rfl⟩
  | cons a as =>
    rcases hu a (List.mem_cons_self ..) with rfl | rfl
    · exact ⟨1 :: phiSq (as ++ [1]), rfl⟩
    · exact ⟨phiSq (as ++ [1]), rfl⟩

private lemma mergePair_phiSq_end1 (u : List ℕ) (hu : ∀ x ∈ u, x = 1 ∨ x = 2) :
    mergePair 1 1 3 (phiSq (u ++ [1])) = 1 :: muBlock (u ++ [2]) := by
  induction u with
  | nil => rfl
  | cons a as ih =>
    have has : ∀ x ∈ as, x = 1 ∨ x = 2 := fun x hx => hu x (List.mem_cons_of_mem a hx)
    have hih := ih has
    obtain ⟨rest, hrest⟩ := phiSq_starts_12 as has
    have htail : mergePair 1 1 3 (2 :: rest) = muBlock (as ++ [2]) := by
      have h1 : mergePair 1 1 3 (1 :: 2 :: rest) = 1 :: mergePair 1 1 3 (2 :: rest) := by
        simp [mergePair]
      rw [hrest] at hih
      rw [h1] at hih
      exact List.cons.inj hih |>.2
    rcases hu a (List.mem_cons_self ..) with rfl | rfl
    · -- `a = 1`: `phiSq (1 :: as ++ [1]) = 1 :: 2 :: 1 :: (1 :: 2 :: rest)`
      change mergePair 1 1 3 (1 :: 2 :: 1 :: phiSq (as ++ [1])) = 1 :: 2 :: 3 :: muBlock (as ++ [2])
      rw [hrest]
      simp [mergePair, htail]
    · -- `a = 2`: `phiSq (2 :: as ++ [1]) = 1 :: 2 :: (1 :: 2 :: rest)`
      change mergePair 1 1 3 (1 :: 2 :: phiSq (as ++ [1])) = 1 :: 2 :: 1 :: muBlock (as ++ [2])
      rw [hrest]
      simp [mergePair, htail]

private def WEven : ℕ → List ℕ
  | 0 => [2]
  | t + 1 => fibWord (2 * t + 1) ++ WEven t

private lemma fibWord_even_eq_WEven_swap (n : ℕ) :
    ∃ p, fibWord (2 * n) = p ++ [1] ∧ WEven n = p ++ [2] := by
  induction n with
  | zero => exact ⟨[], rfl, rfl⟩
  | succ n ih =>
    obtain ⟨p, h1, h2⟩ := ih
    refine ⟨fibWord (2 * n + 1) ++ p, ?_, ?_⟩
    · change fibWord (2 * n + 1) ++ fibWord (2 * n) = _
      rw [h1, List.append_assoc]
    · change fibWord (2 * n + 1) ++ WEven n = _
      rw [h2, List.append_assoc]

private lemma mergePair_fibWord_even (n : ℕ) :
    mergePair 1 1 3 (fibWord (2 * (n + 1))) = 1 :: muBlock (WEven n) := by
  obtain ⟨p, hfib, hW⟩ := fibWord_even_eq_WEven_swap n
  have hp_mem : ∀ x ∈ p, x = 1 ∨ x = 2 := by
    intro x hx
    exact fibWord_mem_one_two (2 * n) x (by rw [hfib]; exact List.mem_append_left _ hx)
  have h1 : fibWord (2 * (n + 1)) = phiSq (fibWord (2 * n)) := fibWord_eq_phiSq (2 * n)
  rw [h1, hfib, mergePair_phiSq_end1 p hp_mem, hW]

private lemma fibWord_near_commute (k : ℕ) :
    ∃ P : List ℕ,
      (k % 2 = 0 →
        fibWord (k + 1) ++ fibWord k = P ++ [2, 1] ∧
        fibWord k ++ fibWord (k + 1) = P ++ [1, 2]) ∧
      (k % 2 = 1 →
        fibWord (k + 1) ++ fibWord k = P ++ [1, 2] ∧
        fibWord k ++ fibWord (k + 1) = P ++ [2, 1]) := by
  induction k with
  | zero =>
    refine ⟨[1], fun _ => ⟨rfl, rfl⟩, fun h => by omega⟩
  | succ k ih =>
    obtain ⟨P, heven, hodd⟩ := ih
    refine ⟨fibWord (k + 1) ++ P, ?_, ?_⟩
    · intro hk1_even
      obtain ⟨h1, h2⟩ := hodd (by omega)
      constructor
      · change (fibWord (k + 1) ++ fibWord k) ++ fibWord (k + 1) = _
        rw [List.append_assoc, h2, List.append_assoc]
      · change fibWord (k + 1) ++ (fibWord (k + 1) ++ fibWord k) = _
        rw [h1, List.append_assoc]
    · intro hk1_odd
      obtain ⟨h1, h2⟩ := heven (by omega)
      constructor
      · change (fibWord (k + 1) ++ fibWord k) ++ fibWord (k + 1) = _
        rw [List.append_assoc, h2, List.append_assoc]
      · change fibWord (k + 1) ++ (fibWord (k + 1) ++ fibWord k) = _
        rw [h1, List.append_assoc]

private def sufW (j : ℕ) : List ℕ :=
  if j % 2 = 0 then WEven (j / 2)
  else if j = 1 then [2, 2]
  else fibWord (j - 2) ++ WEven (j / 2)

private lemma sufW_even (t : ℕ) : sufW (2 * t) = WEven t := by
  simp [sufW]

private lemma sufW_one : sufW 1 = [2, 2] := rfl

private lemma sufW_odd_succ (t : ℕ) : sufW (2 * t + 3) = fibWord (2 * t + 1) ++ WEven (t + 1) := by
  have h2 : 2 * t + 3 ≠ 1 := by omega
  have h3 : 2 * t + 3 - 2 = 2 * t + 1 := by omega
  have h4 : (2 * t + 3) / 2 = t + 1 := by omega
  simp [sufW, h2, h3, h4]

private lemma WEven_split_sufW (n : ℕ) :
    ∀ j ≤ 2 * n, ∃ pref : List ℕ,
      WEven n = pref ++ sufW j ∧
      (j < 2 * n →
        (j % 2 = 0 → ∃ pref', pref = pref' ++ [2]) ∧
        (j % 2 = 1 → ∃ pref', pref = pref' ++ [1])) := by
  induction n with
  | zero =>
    intro j hj
    have hj0 : j = 0 := by omega
    subst hj0
    exact ⟨[], rfl, fun h => by omega⟩
  | succ n ih =>
    intro j hj
    by_cases hle : j ≤ 2 * n
    · obtain ⟨pref0, hW0, hend0⟩ := ih j hle
      refine ⟨fibWord (2 * n + 1) ++ pref0, ?_, ?_⟩
      · change fibWord (2 * n + 1) ++ WEven n = _
        rw [hW0, List.append_assoc]
      · intro _
        by_cases hlt : j < 2 * n
        · refine ⟨fun he => ?_, fun ho => ?_⟩
          · obtain ⟨p', hp'⟩ := (hend0 hlt).1 he
            exact ⟨fibWord (2 * n + 1) ++ p', by rw [hp', List.append_assoc]⟩
          · obtain ⟨p', hp'⟩ := (hend0 hlt).2 ho
            exact ⟨fibWord (2 * n + 1) ++ p', by rw [hp', List.append_assoc]⟩
        · have hjeq : j = 2 * n := by omega
          subst hjeq
          have hpref0 : pref0 = [] := by
            rw [sufW_even] at hW0
            have hlen : pref0.length + (WEven n).length = (WEven n).length := by
              simpa [List.length_append] using congrArg List.length hW0.symm
            exact List.eq_nil_of_length_eq_zero (by omega)
          rw [hpref0, List.append_nil]
          refine ⟨fun _ => (fibWord_ends_parity (2 * n + 1)).2 (by omega), fun ho => by omega⟩
    · by_cases hj1 : j = 2 * n + 1
      · subst hj1
        cases n with
        | zero =>
          refine ⟨[1], rfl, fun _ => ⟨fun h => by omega, fun _ => ⟨[], rfl⟩⟩⟩
        | succ t =>
          refine ⟨fibWord (2 * t + 2), ?_, fun _ =>
            ⟨fun h => by omega, fun _ => (fibWord_ends_parity (2 * t + 2)).1 (by omega)⟩⟩
          have hs : 2 * (t + 1) + 1 = 2 * t + 3 := by omega
          rw [hs, sufW_odd_succ t]
          change fibWord (2 * t + 3) ++ WEven (t + 1) = _
          change (fibWord (2 * t + 2) ++ fibWord (2 * t + 1)) ++ WEven (t + 1) = _
          rw [List.append_assoc]
      · have hjeq : j = 2 * (n + 1) := by omega
        subst hjeq
        exact ⟨[], by rw [sufW_even]; rfl, fun h => by omega⟩

private lemma list_append_lt_of_prefix_lt {α : Type*} [LinearOrder α]
    (p u v : List α) (h : u < v) : p ++ u < p ++ v := by
  induction p with
  | nil => simpa using h
  | cons a as ih =>
    rw [List.cons_append, List.cons_append, list_cons_lt_cons_iff]
    exact Or.inr ⟨rfl, ih⟩

private lemma muBlock_two_lt_one (p u v t₁ t₂ : List ℕ) :
    muBlock (p ++ 2 :: u) ++ t₁ < muBlock (p ++ 1 :: v) ++ t₂ := by
  rw [muBlock_append, muBlock_append, List.append_assoc, List.append_assoc]
  apply list_append_lt_of_prefix_lt
  change 2 :: 1 :: (muBlock u ++ t₁) < 2 :: 3 :: (muBlock v ++ t₂)
  rw [list_cons_lt_cons_iff]
  right
  refine ⟨rfl, ?_⟩
  rw [list_cons_lt_cons_iff]
  left
  omega

private lemma sufW_muBlock_step_lt (j : ℕ) (t₁ t₂ : List ℕ) :
    muBlock (sufW j) ++ 0 :: t₁ < muBlock (sufW (j + 1)) ++ 0 :: t₂ := by
  rcases Nat.mod_two_eq_zero_or_one j with hj | hj
  · -- Even `j = 2 * t`
    obtain ⟨t, rfl⟩ : ∃ t, j = 2 * t := ⟨j / 2, by omega⟩
    cases t with
    | zero =>
      -- `j = 0`: `sufW 0 = [2]`, `sufW 1 = [2, 2]`
      change 2 :: 1 :: 0 :: t₁ < 2 :: 1 :: 2 :: 1 :: 0 :: t₂
      rw [list_cons_lt_cons_iff]; right; refine ⟨rfl, ?_⟩
      rw [list_cons_lt_cons_iff]; right; refine ⟨rfl, ?_⟩
      rw [list_cons_lt_cons_iff]; left; omega
    | succ t =>
      -- `j = 2 * (t + 1) = 2 * t + 2`: `sufW (2*t+2) = WEven (t+1)` vs `sufW (2*t+3) = fibWord (2*t+1) ++ WEven (t+1)`
      have h1 : sufW (2 * (t + 1)) = fibWord (2 * t + 1) ++ WEven t := by
        rw [sufW_even (t + 1)]; rfl
      have h2 : sufW (2 * (t + 1) + 1) = fibWord (2 * t + 1) ++ fibWord (2 * t + 1) ++ WEven t := by
        have hstep : 2 * (t + 1) + 1 = 2 * t + 3 := by omega
        rw [hstep, sufW_odd_succ t]
        change fibWord (2 * t + 1) ++ (fibWord (2 * t + 1) ++ WEven t) = _
        rw [List.append_assoc]
      rw [h1, h2]
      cases t with
      | zero =>
        -- `fibWord 1 ++ [2]` vs `fibWord 1 ++ [1, 2] ++ [2]`
        change muBlock (fibWord 1 ++ 2 :: []) ++ (0 :: t₁) <
          muBlock (fibWord 1 ++ 1 :: [2, 2]) ++ (0 :: t₂)
        exact muBlock_two_lt_one (fibWord 1) [] [2, 2] (0 :: t₁) (0 :: t₂)
      | succ t' =>
        obtain ⟨p, hfib, hW⟩ := fibWord_even_eq_WEven_swap (t' + 1)
        have hfib_odd : fibWord (2 * (t' + 1) + 1) = fibWord (2 * (t' + 1)) ++ fibWord (2 * t' + 1) := rfl
        rw [hW]
        have hlhs : fibWord (2 * (t' + 1) + 1) ++ (p ++ [2]) =
            (fibWord (2 * (t' + 1) + 1) ++ p) ++ 2 :: [] := by
          simp [List.append_assoc]
        have hrhs : fibWord (2 * (t' + 1) + 1) ++ fibWord (2 * (t' + 1) + 1) ++ (p ++ [2]) =
            (fibWord (2 * (t' + 1) + 1) ++ p) ++ 1 :: (fibWord (2 * t' + 1) ++ (p ++ [2])) := by
          conv_lhs => arg 1; arg 2; rw [hfib_odd, hfib]
          simp [List.append_assoc]
        rw [hlhs, hrhs]
        exact muBlock_two_lt_one (fibWord (2 * (t' + 1) + 1) ++ p) [] _ (0 :: t₁) (0 :: t₂)
  · -- Odd `j = 2 * t + 1`
    obtain ⟨t, rfl⟩ : ∃ t, j = 2 * t + 1 := ⟨j / 2, by omega⟩
    cases t with
    | zero =>
      -- `j = 1`: `sufW 1 = [2, 2]`, `sufW 2 = [1, 2, 2]`
      change muBlock ([] ++ 2 :: [2]) ++ (0 :: t₁) < muBlock ([] ++ 1 :: [2, 2]) ++ (0 :: t₂)
      exact muBlock_two_lt_one [] [2] [2, 2] (0 :: t₁) (0 :: t₂)
    | succ t' =>
      -- `j = 2 * t' + 3` vs `j + 1 = 2 * (t' + 2)`
      have h1 : sufW (2 * (t' + 1) + 1) = fibWord (2 * t' + 1) ++ fibWord (2 * t' + 1) ++ WEven t' := by
        have hs : 2 * (t' + 1) + 1 = 2 * t' + 3 := by omega
        rw [hs, sufW_odd_succ t']
        change fibWord (2 * t' + 1) ++ (fibWord (2 * t' + 1) ++ WEven t') = _
        rw [List.append_assoc]
      have h2 : sufW (2 * (t' + 1) + 1 + 1) =
          fibWord (2 * t' + 1) ++ (fibWord (2 * t') ++ fibWord (2 * t' + 1)) ++ WEven (t' + 1) := by
        have hs : 2 * (t' + 1) + 1 + 1 = 2 * (t' + 2) := by omega
        rw [hs, sufW_even (t' + 2)]
        change fibWord (2 * t' + 3) ++ WEven (t' + 1) = _
        change ((fibWord (2 * t' + 1) ++ fibWord (2 * t')) ++ fibWord (2 * t' + 1)) ++ WEven (t' + 1) = _
        simp [List.append_assoc]
      rw [h1, h2]
      obtain ⟨p, hfib, hW⟩ := fibWord_even_eq_WEven_swap t'
      obtain ⟨P, hev, _⟩ := fibWord_near_commute (2 * t')
      obtain ⟨hcomm1, hcomm2⟩ := hev (by omega)
      have hP_lhs : fibWord (2 * t' + 1) ++ WEven t' = P ++ [2, 2] := by
        have hlen : (fibWord (2 * t' + 1) ++ p) ++ [1] = (P ++ [2]) ++ [1] := by
          rw [List.append_assoc, ← hfib, hcomm1]; simp [List.append_assoc]
        have hdrop : fibWord (2 * t' + 1) ++ p = P ++ [2] := List.append_inj_left' hlen rfl
        rw [hW, ← List.append_assoc, hdrop]
        simp [List.append_assoc]
      have hlhs : fibWord (2 * t' + 1) ++ fibWord (2 * t' + 1) ++ WEven t' =
          (fibWord (2 * t' + 1) ++ P) ++ 2 :: [2] := by
        rw [List.append_assoc, hP_lhs]
        simp [List.append_assoc]
      have hrhs : fibWord (2 * t' + 1) ++ (fibWord (2 * t') ++ fibWord (2 * t' + 1)) ++ WEven (t' + 1) =
          (fibWord (2 * t' + 1) ++ P) ++ 1 :: (2 :: WEven (t' + 1)) := by
        rw [hcomm2]
        simp [List.append_assoc]
      rw [hlhs, hrhs]
      exact muBlock_two_lt_one (fibWord (2 * t' + 1) ++ P) [2] (2 :: WEven (t' + 1)) (0 :: t₁) (0 :: t₂)

private lemma cyclicRot_withSentinel_split (u v : List ℕ) :
    cyclicRot (withSentinel (u ++ v)) ⟨u.length, by simp⟩ = v ++ 0 :: u := by
  apply List.ext_getElem
  · simp [cyclicRot]; omega
  · intro t ht1 ht2
    simp only [cyclicRot, List.getElem_ofFn]
    let p : Fin ((u ++ v).length + 1) := ⟨u.length, by simp⟩
    let idx : Fin ((u ++ v).length + 1) := ⟨t, by simpa [cyclicRot] using ht1⟩
    change withSentinel (u ++ v) (p + idx) = (v ++ 0 :: u)[t]
    have hadd_val : (p + idx).val = (u.length + t) % ((u ++ v).length + 1) := by
      simp [p, idx, Fin.val_add]
    by_cases h1 : t < v.length
    · have hlt : u.length + t < (u ++ v).length := by simp; omega
      have hmod : (p + idx).val = u.length + t := by
        rw [hadd_val, Nat.mod_eq_of_lt (by omega)]
      unfold withSentinel
      split_ifs with hcond
      · simp only [hmod]
        rw [List.getElem_append_right (by omega), List.getElem_append_left h1]
        congr 1; omega
      · omega
    · by_cases h2 : t = v.length
      · have hmod : (p + idx).val = (u ++ v).length := by
          rw [hadd_val, h2, List.length_append, Nat.mod_eq_of_lt (by omega)]
        unfold withSentinel
        split_ifs with hcond
        · omega
        · rw [List.getElem_append_right (by omega)]
          simp [h2]
      · have hgt : v.length < t := by omega
        have hlt_tot : t < (u ++ v).length + 1 := by simpa [cyclicRot] using ht1
        have hmod : (p + idx).val = t - v.length - 1 := by
          rw [hadd_val]
          have hsub : u.length + t = ((u ++ v).length + 1) + (t - v.length - 1) := by
            simp; omega
          rw [hsub, Nat.add_mod_left, Nat.mod_eq_of_lt (by simp; omega)]
        have hlt_u : t - v.length - 1 < u.length := by simp at hlt_tot; omega
        have hlt_uv : t - v.length - 1 < (u ++ v).length := by simp; omega
        unfold withSentinel
        split_ifs with hcond
        · simp only [hmod]
          rw [List.getElem_append_left hlt_u, List.getElem_append_right (by omega)]
          obtain ⟨k, hk⟩ : ∃ k, t - v.length = k + 1 := ⟨t - v.length - 1, by omega⟩
          simp only [hk, Nat.add_sub_cancel, List.getElem_cons_succ]
        · omega

private lemma withSentinel_pred_split (u' v : List ℕ) (c : ℕ) :
    withSentinel ((u' ++ [c]) ++ v) (⟨(u' ++ [c]).length, by simp⟩ - 1) = c := by
  let w := (u' ++ [c]) ++ v
  let p : Fin (w.length + 1) := ⟨(u' ++ [c]).length, by simp [w]⟩
  change withSentinel w (p - 1) = c
  have hpred : (p - 1).val = u'.length := by
    have hp1 : p = ⟨u'.length, by simp [w]⟩ + 1 := by
      apply Fin.ext
      have hlen : 1 < w.length + 1 := by simp [w]
      have hadd : (⟨u'.length, by simp [w]⟩ + (1 : Fin (w.length + 1))).val =
          (u'.length + 1) % (w.length + 1) := by
        simp [Fin.val_add, Nat.mod_eq_of_lt hlen]
      rw [hadd, Nat.mod_eq_of_lt (by simp [w])]
      simp [p]
    rw [hp1, add_sub_cancel_right]
  have hlt : u'.length < w.length := by simp [w]
  unfold withSentinel
  split_ifs with hcond
  · simp only [hpred]
    have h1 : w[u'.length]'hlt = (u' ++ [c])[u'.length]'(by simp) := by
      dsimp [w]
      rw [List.getElem_append_left (by simp)]
    rw [h1]
    simp
  · omega

private lemma WEven_ends_two (n : ℕ) : ∃ r, WEven n = r ++ [2] := by
  obtain ⟨p, _, hW⟩ := fibWord_even_eq_WEven_swap n
  exact ⟨p, hW⟩

private lemma hasUniqueMinSentinel_of_pos (w : List ℕ) (hpos : ∀ x ∈ w, 0 < x) :
    HasUniqueMinSentinel (withSentinel w) := by
  intro i hi
  have hlt : i.val < w.length := lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt)
    (fun h => hi (Fin.ext h))
  have hlast : withSentinel w (Fin.last w.length) = 0 := by
    simp [withSentinel]
  rw [hlast]
  simp only [withSentinel, hlt, dite_true]
  exact hpos w[i.val] (List.getElem_mem hlt)

theorem thm_5b_fibonacci_bpe_omega_m_growth (m : ℕ) (hm : 1 ≤ m) :
    HasUniqueMinSentinel (withSentinel (mergePair 1 1 3 (fibWord (2 * m)))) ∧
    (∀ SA : Equiv.Perm (Fin ((mergePair 1 1 3 (fibWord (2 * m))).length + 1)),
      IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord (2 * m)))) SA →
      2 * m + 2 ≤ rPsi (withSentinel (mergePair 1 1 3 (fibWord (2 * m)))) SA) := by
  obtain ⟨n, rfl⟩ : ∃ n, m = n + 1 := ⟨m - 1, by omega⟩
  have hM_eq : mergePair 1 1 3 (fibWord (2 * (n + 1))) = 1 :: muBlock (WEven n) :=
    mergePair_fibWord_even n
  set M := mergePair 1 1 3 (fibWord (2 * (n + 1)))
  have hpos : ∀ x ∈ M, 0 < x := by
    intro x hx
    rw [hM_eq] at hx
    rcases List.mem_cons.mp hx with rfl | hx'
    · omega
    · exact muBlock_pos (WEven n) x hx'
  refine ⟨hasUniqueMinSentinel_of_pos M hpos, ?_⟩
  intro SA hSA
  -- Build the exact `(2 * n + 4)`-element alternating chain `pos : Fin (2 * n + 4) → Fin (M.length + 1)`
  obtain ⟨rW, hrW⟩ := WEven_ends_two n
  have hM_end21 : M = (1 :: muBlock rW ++ [2]) ++ [1] := by
    rw [hM_eq, hrW, muBlock_append]
    simp [muBlock, List.append_assoc]
  have hM_start12 : ∃ rest, M = 1 :: 2 :: rest := by
    rw [hM_eq, hrW, muBlock_append]
    cases rW with
    | nil => exact ⟨[1], by simp [muBlock]⟩
    | cons a as =>
      have hmem : a = 1 ∨ a = 2 := by
        obtain ⟨p, hfib, hW⟩ := fibWord_even_eq_WEven_swap n
        have ha_in : a ∈ WEven n := by rw [hrW]; simp
        rw [hW] at ha_in
        rcases List.mem_append.mp ha_in with h1 | h2
        · exact fibWord_mem_one_two (2 * n) a (by rw [hfib]; exact List.mem_append_left _ h1)
        · simp at h2; exact Or.inr h2
      rcases hmem with rfl | rfl
      · exact ⟨3 :: (muBlock as ++ muBlock [2]), by simp [muBlock]⟩
      · exact ⟨1 :: (muBlock as ++ muBlock [2]), by simp [muBlock]⟩
  -- For each `j ≤ 2 * n`, pick the canonical prefix-suffix split of `WEven n`
  have hsplit_all : ∀ j : Fin (2 * n + 1), ∃ pref : List ℕ,
      WEven n = pref ++ sufW j.val ∧
      (j.val < 2 * n →
        (j.val % 2 = 0 → ∃ pref', pref = pref' ++ [2]) ∧
        (j.val % 2 = 1 → ∃ pref', pref = pref' ++ [1])) :=
    fun j => WEven_split_sufW n j.val (Nat.lt_succ_iff.mp j.isLt)
  choose prefW hprefW_eq hprefW_end using hsplit_all
  have hM_split_j : ∀ j : Fin (2 * n + 1),
      M = (1 :: muBlock (prefW j)) ++ muBlock (sufW j.val) := by
    intro j
    rw [hM_eq, hprefW_eq j, muBlock_append]
    rfl
  -- Define the `2 * n + 4 = (2 * (n + 1) + 1) + 1` chain positions
  let pos : Fin (2 * n + 4) → Fin (M.length + 1) := fun i =>
    if h0 : i.val = 0 then
      ⟨M.length, Nat.lt_succ_self _⟩
    else if h1 : i.val = 1 then
      ⟨(1 :: muBlock rW ++ [2]).length, by
        have hlen := congrArg List.length hM_end21; simp [List.length_cons] at hlen ⊢; omega⟩
    else if h2 : i.val = 2 then
      ⟨0, Nat.succ_pos _⟩
    else
      let j : Fin (2 * n + 1) := ⟨i.val - 3, by omega⟩
      ⟨(1 :: muBlock (prefW j)).length, by
        have hlen := congrArg List.length (hM_split_j j); simp [List.length_cons] at hlen ⊢; omega⟩
  -- Exact rotations at every chain index
  have hrot_congr : ∀ (w : List ℕ) (hw : M = w) (idx : Fin (M.length + 1)) (idx' : Fin (w.length + 1)),
      idx.val = idx'.val → cyclicRot (withSentinel M) idx = cyclicRot (withSentinel w) idx' := by
    intro w hw idx idx' hval
    subst hw
    congr 1
    exact Fin.ext hval
  have hrot_0 : cyclicRot (withSentinel M) (pos ⟨0, by omega⟩) = 0 :: M := by
    have hMnil : M = M ++ [] := (List.append_nil M).symm
    rw [hrot_congr _ hMnil _ ⟨M.length, by simp⟩ (by simp [pos])]
    exact cyclicRot_withSentinel_split M []
  have hrot_1 : cyclicRot (withSentinel M) (pos ⟨1, by omega⟩) =
      1 :: 0 :: (1 :: muBlock rW ++ [2]) := by
    rw [hrot_congr _ hM_end21 _ ⟨(1 :: muBlock rW ++ [2]).length, by simp⟩ (by simp [pos])]
    exact cyclicRot_withSentinel_split (1 :: muBlock rW ++ [2]) [1]
  have hrot_2 : cyclicRot (withSentinel M) (pos ⟨2, by omega⟩) = M ++ [0] := by
    have hsp := cyclicRot_withSentinel_split [] M
    simpa [pos] using hsp
  have hrot_j : ∀ j : Fin (2 * n + 1),
      cyclicRot (withSentinel M) (pos ⟨j.val + 3, by omega⟩) =
        muBlock (sufW j.val) ++ 0 :: (1 :: muBlock (prefW j)) := by
    intro j
    have hval : (pos ⟨j.val + 3, by omega⟩).val = (1 :: muBlock (prefW j)).length := by
      simp [pos]
    rw [hrot_congr _ (hM_split_j j) _ ⟨(1 :: muBlock (prefW j)).length, by simp⟩ hval]
    exact cyclicRot_withSentinel_split (1 :: muBlock (prefW j)) (muBlock (sufW j.val))
  -- Exact preceding character at every chain index
  have hprev_congr : ∀ (w : List ℕ) (hw : M = w) (idx : Fin (M.length + 1)) (idx' : Fin (w.length + 1)),
      idx.val = idx'.val → withSentinel M (idx - 1) = withSentinel w (idx' - 1) := by
    intro w hw idx idx' hval
    subst hw
    have : idx = idx' := Fin.ext hval
    rw [this]
  have hprev_0 : withSentinel M (pos ⟨0, by omega⟩ - 1) = 1 := by
    have hM_end21' : M = ((1 :: muBlock rW ++ [2]) ++ [1]) ++ [] := by simpa using hM_end21
    rw [hprev_congr _ hM_end21' _ ⟨((1 :: muBlock rW ++ [2]) ++ [1]).length, by simp⟩ (by
      have hlen := congrArg List.length hM_end21
      simpa [pos] using hlen)]
    exact withSentinel_pred_split (1 :: muBlock rW ++ [2]) [] 1
  have hprev_1 : withSentinel M (pos ⟨1, by omega⟩ - 1) = 2 := by
    rw [hprev_congr _ hM_end21 _ ⟨(1 :: muBlock rW ++ [2]).length, by simp⟩ (by simp [pos])]
    exact withSentinel_pred_split (1 :: muBlock rW) [1] 2
  have hprev_2 : withSentinel M (pos ⟨2, by omega⟩ - 1) = 0 := by
    have h0 : pos ⟨2, by omega⟩ = 0 := Fin.ext (by simp [pos])
    rw [h0, zero_sub, ← fin_last_eq_neg_one]
    simp [withSentinel]
  have hprev_j : ∀ j : Fin (2 * n + 1),
      (j.val % 2 = 0 → withSentinel M (pos ⟨j.val + 3, by omega⟩ - 1) = 1) ∧
      (j.val % 2 = 1 → withSentinel M (pos ⟨j.val + 3, by omega⟩ - 1) = 3) := by
    intro j
    have hval : (pos ⟨j.val + 3, by omega⟩).val = (1 :: muBlock (prefW j)).length := by
      simp [pos]
    by_cases hlt : j.val < 2 * n
    · constructor
      · intro he
        obtain ⟨p', hp'⟩ := (hprefW_end j hlt).1 he
        have hu : 1 :: muBlock (prefW j) = (1 :: muBlock p' ++ [2]) ++ [1] := by
          rw [hp', muBlock_append]; simp [muBlock, List.append_assoc]
        have hM' : M = ((1 :: muBlock p' ++ [2]) ++ [1]) ++ muBlock (sufW j.val) := by
          rw [hM_split_j j, hu]
        rw [hprev_congr _ hM' _ ⟨((1 :: muBlock p' ++ [2]) ++ [1]).length, by simp⟩ (by
          rw [hval, hu])]
        exact withSentinel_pred_split (1 :: muBlock p' ++ [2]) (muBlock (sufW j.val)) 1
      · intro ho
        obtain ⟨p', hp'⟩ := (hprefW_end j hlt).2 ho
        have hu : 1 :: muBlock (prefW j) = (1 :: muBlock p' ++ [2]) ++ [3] := by
          rw [hp', muBlock_append]; simp [muBlock, List.append_assoc]
        have hM' : M = ((1 :: muBlock p' ++ [2]) ++ [3]) ++ muBlock (sufW j.val) := by
          rw [hM_split_j j, hu]
        rw [hprev_congr _ hM' _ ⟨((1 :: muBlock p' ++ [2]) ++ [3]).length, by simp⟩ (by
          rw [hval, hu])]
        exact withSentinel_pred_split (1 :: muBlock p' ++ [2]) (muBlock (sufW j.val)) 3
    · have hjeq : j.val = 2 * n := by omega
      have hpref_nil : prefW j = [] := by
        have heq := hprefW_eq j
        rw [hjeq, sufW_even] at heq
        have hlen : (prefW j).length + (WEven n).length = (WEven n).length := by
          simpa [List.length_append] using congrArg List.length heq.symm
        exact List.eq_nil_of_length_eq_zero (by omega)
      constructor
      · intro _
        have hM' : M = ([] ++ [1]) ++ muBlock (sufW j.val) := by
          rw [hM_split_j j, hpref_nil]; rfl
        rw [hprev_congr _ hM' _ ⟨([] ++ [1]).length, by simp⟩ (by
          rw [hval, hpref_nil]; rfl)]
        exact withSentinel_pred_split [] (muBlock (sufW j.val)) 1
      · intro ho; omega
  -- Stepwise strict monotonicity of `cyclicRot (withSentinel M) ∘ pos`
  have hstep_lt : ∀ i : Fin (2 * n + 3),
      cyclicRot (withSentinel M) (pos i.castSucc) < cyclicRot (withSentinel M) (pos i.succ) := by
    intro i
    by_cases h0 : i.val = 0
    · have hc : i.castSucc = ⟨0, by omega⟩ := Fin.ext h0
      have hs : i.succ = ⟨1, by omega⟩ := Fin.ext (by simp [h0])
      rw [hc, hs, hrot_0, hrot_1, list_cons_lt_cons_iff]
      left; omega
    · by_cases h1 : i.val = 1
      · have hc : i.castSucc = ⟨1, by omega⟩ := Fin.ext h1
        have hs : i.succ = ⟨2, by omega⟩ := Fin.ext (by simp [h1])
        rw [hc, hs, hrot_1, hrot_2]
        obtain ⟨rest, h12⟩ := hM_start12
        rw [h12]
        change 1 :: 0 :: (1 :: muBlock rW ++ [2]) < 1 :: 2 :: (rest ++ [0])
        rw [list_cons_lt_cons_iff]; right; refine ⟨rfl, ?_⟩
        rw [list_cons_lt_cons_iff]; left; omega
      · by_cases h2 : i.val = 2
        · have hc : i.castSucc = ⟨2, by omega⟩ := Fin.ext h2
          have hs : i.succ = ⟨0 + 3, by omega⟩ := Fin.ext (by simp [h2])
          rw [hc, hs, hrot_2, hrot_j ⟨0, by omega⟩]
          obtain ⟨rest, h12⟩ := hM_start12
          rw [h12]
          have hsuf0 : muBlock (sufW 0) = [2, 1] := rfl
          change 1 :: 2 :: (rest ++ [0]) < muBlock (sufW 0) ++ (0 :: 1 :: muBlock (prefW ⟨0, by omega⟩))
          rw [hsuf0]
          change 1 :: 2 :: (rest ++ [0]) < 2 :: 1 :: (0 :: 1 :: muBlock (prefW ⟨0, by omega⟩))
          rw [list_cons_lt_cons_iff]; left; omega
        · let j : Fin (2 * n + 1) := ⟨i.val - 3, by omega⟩
          let j' : Fin (2 * n + 1) := ⟨i.val - 2, by omega⟩
          have hc : i.castSucc = ⟨j.val + 3, by omega⟩ := Fin.ext (by dsimp [j]; omega)
          have hs : i.succ = ⟨j'.val + 3, by omega⟩ := Fin.ext (by dsimp [j']; simp; omega)
          rw [hc, hs, hrot_j j, hrot_j j']
          have hj' : j'.val = j.val + 1 := by dsimp [j, j']; omega
          rw [hj']
          exact sufW_muBlock_step_lt j.val (1 :: muBlock (prefW j)) (1 :: muBlock (prefW j'))
  have hinc : StrictMono (fun i : Fin (2 * n + 4) => cyclicRot (withSentinel M) (pos i)) :=
    fin_strictMono_of_lt_succ _ hstep_lt
  have halt : ∀ i : Fin (2 * n + 3),
      withSentinel M (pos i.castSucc - 1) ≠ withSentinel M (pos i.succ - 1) := by
    intro i
    by_cases h0 : i.val = 0
    · have hc : i.castSucc = ⟨0, by omega⟩ := Fin.ext h0
      have hs : i.succ = ⟨1, by omega⟩ := Fin.ext (by simp [h0])
      rw [hc, hs, hprev_0, hprev_1]; decide
    · by_cases h1 : i.val = 1
      · have hc : i.castSucc = ⟨1, by omega⟩ := Fin.ext h1
        have hs : i.succ = ⟨2, by omega⟩ := Fin.ext (by simp [h1])
        rw [hc, hs, hprev_1, hprev_2]; decide
      · by_cases h2 : i.val = 2
        · have hc : i.castSucc = ⟨2, by omega⟩ := Fin.ext h2
          have hs : i.succ = ⟨0 + 3, by omega⟩ := Fin.ext (by simp [h2])
          rw [hc, hs, hprev_2, (hprev_j ⟨0, by omega⟩).1 rfl]; decide
        · let j : Fin (2 * n + 1) := ⟨i.val - 3, by omega⟩
          let j' : Fin (2 * n + 1) := ⟨i.val - 2, by omega⟩
          have hc : i.castSucc = ⟨j.val + 3, by omega⟩ := Fin.ext (by dsimp [j]; omega)
          have hs : i.succ = ⟨j'.val + 3, by omega⟩ := Fin.ext (by dsimp [j']; simp; omega)
          rw [hc, hs]
          by_cases hpar : j.val % 2 = 0
          · have hpar' : j'.val % 2 = 1 := by dsimp [j, j'] at *; omega
            rw [(hprev_j j).1 hpar, (hprev_j j').2 hpar']; decide
          · have hpar1 : j.val % 2 = 1 := by omega
            have hpar' : j'.val % 2 = 0 := by dsimp [j, j'] at *; omega
            rw [(hprev_j j).2 hpar1, (hprev_j j').1 hpar']; decide
  have hlb := (thm_5b_alternating_chain_lower_bound (withSentinel M) SA hSA pos hinc halt).2
  have hgoal : 2 * (n + 1) + 2 = (2 * n + 3) + 1 := by omega
  rw [hgoal]
  exact hlb

/-! #### Pure-Kernel `decide +kernel` Certificate Bridge for Exact Finite Witnesses -/

private def listRot (w : List ℕ) (p : ℕ) : List ℕ :=
  let s := w ++ [0]
  s.drop p ++ s.take p

private def listLtBool : List ℕ → List ℕ → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs =>
      if a < b then true else if a = b then listLtBool as bs else false

private def checkPermBool (n : ℕ) (sa isa : List ℕ) : Bool :=
  (sa.length == n) && (isa.length == n) &&
  (List.range n).all fun i =>
    let p := sa.getD i n
    let q := isa.getD i n
    (p < n) && (q < n) && (isa.getD p n == i) && (sa.getD q n == i)

private def checkSortedBool (w sa : List ℕ) : Bool :=
  (List.range w.length).all fun r =>
    listLtBool (listRot w (sa.getD r 0)) (listRot w (sa.getD (r + 1) 0))

private def bwtCharAt (w : List ℕ) (p : ℕ) : ℕ :=
  let s := w ++ [0]
  let n := s.length
  s.getD ((p + n - 1) % n) 0

private def countRunsBool (w sa : List ℕ) : ℕ :=
  1 + ((List.range w.length).filter fun r =>
    bwtCharAt w (sa.getD r 0) != bwtCharAt w (sa.getD (r + 1) 0)).length

private def checkSACert (w sa isa : List ℕ) (expectedRuns : ℕ) : Bool :=
  checkPermBool (w.length + 1) sa isa &&
  checkSortedBool w sa &&
  (countRunsBool w sa == expectedRuns)

private lemma listLtBool_sound {l₁ l₂ : List ℕ} (h : listLtBool l₁ l₂ = true) : l₁ < l₂ := by
  induction l₁ generalizing l₂ with
  | nil =>
    cases l₂ with
    | nil => simp [listLtBool] at h
    | cons b bs => exact List.Lex.nil
  | cons a as ih =>
    cases l₂ with
    | nil => simp [listLtBool] at h
    | cons b bs =>
      rw [list_cons_lt_cons_iff]
      unfold listLtBool at h
      split_ifs at h with h1 h2
      · exact Or.inl h1
      · exact Or.inr ⟨h2, ih h⟩

private lemma listRot_eq_cyclicRot (w : List ℕ) (p : Fin (w.length + 1)) :
    listRot w p.val = cyclicRot (withSentinel w) p := by
  unfold listRot cyclicRot
  set s := w ++ [0]
  have hs_len : s.length = w.length + 1 := by simp [s]
  have hs_get : ∀ idx : Fin (w.length + 1), s[idx.val]'(by omega) = withSentinel w idx := by
    intro idx
    by_cases h : idx.val < w.length
    · simp only [s, withSentinel, h, dite_true]
      exact List.getElem_append_left h
    · have heq : idx.val = w.length := by have := idx.isLt; omega
      simp only [s, withSentinel, h, dite_false]
      rw [List.getElem_append_right (by omega)]
      simp [heq]
  apply List.ext_getElem
  · simp [hs_len]
  · intro t ht1 ht2
    simp only [List.getElem_ofFn]
    have hpt : (p + ⟨t, by simpa using ht2⟩).val = (p.val + t) % (w.length + 1) := by
      simp [Fin.val_add]
    rw [← hs_get (p + ⟨t, by simpa using ht2⟩)]
    by_cases hdrop : t < (s.drop p.val).length
    · rw [List.getElem_append_left hdrop, List.getElem_drop]
      congr 1
      have hlt : p.val + t < w.length + 1 := by simp [hs_len] at hdrop; omega
      rw [hpt, Nat.mod_eq_of_lt hlt]
    · rw [List.getElem_append_right (Nat.le_of_not_lt hdrop), List.getElem_take]
      congr 1
      have hdlen : (s.drop p.val).length = w.length + 1 - p.val := by simp [hs_len]
      have ht_ge : w.length + 1 - p.val ≤ t := by omega
      have ht_lt : t < w.length + 1 := by simpa using ht2
      have hsum : p.val + t = (w.length + 1) + (t - (w.length + 1 - p.val)) := by omega
      rw [hpt, hsum, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega), hdlen]

private lemma bwtCharAt_eq_withSentinel_pred (w : List ℕ) (p : Fin (w.length + 1)) :
    bwtCharAt w p.val = withSentinel w (p - 1) := by
  unfold bwtCharAt
  dsimp only
  set s := w ++ [0]
  have hs_len : s.length = w.length + 1 := by simp [s]
  have hmod_eq : (p.val + s.length - 1) % s.length = (p - 1).val := by
    rw [hs_len]
    have h1 : (p - 1 : Fin (w.length + 1)) = p + Fin.last w.length := by
      rw [fin_last_eq_neg_one, sub_eq_add_neg]
    rw [h1]
    simp only [Fin.val_add, Fin.val_last]
    congr 1
  rw [hmod_eq]
  have hlt_s : (p - 1).val < s.length := by rw [hs_len]; exact (p - 1).isLt
  have hgetD : s.getD (p - 1).val 0 = s[(p - 1).val]'hlt_s := by
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt_s]
  rw [hgetD]
  by_cases hlt_w : (p - 1).val < w.length
  · simp only [s, withSentinel, hlt_w, dite_true]
    exact List.getElem_append_left hlt_w
  · have heq : (p - 1).val = w.length := by have := (p - 1).isLt; omega
    simp only [s, withSentinel, hlt_w, dite_false]
    rw [List.getElem_append_right (by omega)]
    simp [heq]

private lemma card_filter_fin_eq_list_range_filter {m : ℕ} (p : ℕ → Bool) :
    (Finset.univ.filter (fun r : Fin m => p r.val = true)).card = ((List.range m).filter p).length := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.card_filter, Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [← Finset.card_filter, ih, List.range_succ, List.filter_append, List.length_append]
    simp only [List.filter_cons, List.filter_nil]
    by_cases hpm : p m = true <;> simp [hpm]

private lemma checkSACert_sound (w sa isa : List ℕ) (expectedRuns : ℕ)
    (hcert : checkSACert w sa isa expectedRuns = true) :
    ∃ SA : Equiv.Perm (Fin (w.length + 1)),
      IsSuffixArray (withSentinel w) SA ∧ rPsi (withSentinel w) SA = expectedRuns := by
  simp only [checkSACert, Bool.and_eq_true, beq_iff_eq] at hcert
  obtain ⟨⟨hperm, hsorted⟩, hruns⟩ := hcert
  simp only [checkPermBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at hperm
  obtain ⟨⟨hsa_len, hisa_len⟩, hbij⟩ := hperm
  have hgetD_sa : ∀ i : Fin (w.length + 1), sa.getD i.val (w.length + 1) = sa.getD i.val 0 := by
    intro i
    have hi : i.val < sa.length := by rw [hsa_len]; exact i.isLt
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  let SA : Equiv.Perm (Fin (w.length + 1)) :=
    { toFun := fun i => ⟨sa.getD i.val (w.length + 1), by
        have h := hbij i.val i.isLt
        simp only [decide_eq_true_eq] at h
        exact h.1.1.1⟩
      invFun := fun i => ⟨isa.getD i.val (w.length + 1), by
        have h := hbij i.val i.isLt
        simp only [decide_eq_true_eq] at h
        exact h.1.1.2⟩
      left_inv := fun i => by
        apply Fin.ext
        exact (hbij i.val i.isLt).1.2
      right_inv := fun i => by
        apply Fin.ext
        exact (hbij i.val i.isLt).2 }
  have hSA_val : ∀ i : Fin (w.length + 1), (SA i).val = sa.getD i.val 0 := fun i => hgetD_sa i
  have hSA : IsSuffixArray (withSentinel w) SA := by
    apply fin_strictMono_of_lt_succ
    intro r
    simp only [checkSortedBool, List.all_eq_true, List.mem_range] at hsorted
    have hlt := listLtBool_sound (hsorted r.val r.isLt)
    rw [← listRot_eq_cyclicRot w (SA r.castSucc), ← listRot_eq_cyclicRot w (SA r.succ)]
    simpa [hSA_val] using hlt
  refine ⟨SA, hSA, ?_⟩
  rw [(thm_5b_r_psi_eq_r_bwt (withSentinel w) SA hSA).1]
  rw [← hruns]
  unfold rBWT countRunsBool
  congr 1
  rw [← card_filter_fin_eq_list_range_filter]
  congr 1
  ext r
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, bne_iff_ne]
  have h1 := hSA_val r.castSucc
  have h2 := hSA_val r.succ
  simp only [Fin.val_castSucc, Fin.val_succ] at h1 h2
  rw [← h1, ← h2, bwtCharAt_eq_withSentinel_pred, bwtCharAt_eq_withSentinel_pred]
  rfl

private def sa_fib4_byte : List ℕ := [8, 7, 2, 5, 0, 3, 6, 1, 4]
private def isa_fib4_byte : List ℕ := [4, 7, 2, 5, 8, 3, 6, 1, 0]
private def sa_fib6_byte : List ℕ := [21, 20, 7, 15, 2, 10, 18, 5, 13, 0, 8, 16, 3, 11, 19, 6, 14, 1, 9, 17, 4, 12]
private def isa_fib6_byte : List ℕ := [9, 17, 4, 12, 20, 7, 15, 2, 10, 18, 5, 13, 21, 8, 16, 3, 11, 19, 6, 14, 1, 0]
private def sa_fib8_byte : List ℕ := [55, 54, 20, 41, 7, 28, 49, 15, 36, 2, 23, 44, 10, 31, 52, 18, 39, 5, 26, 47, 13, 34, 0, 21, 42, 8, 29, 50, 16, 37, 3, 24, 45, 11, 32, 53, 19, 40, 6, 27, 48, 14, 35, 1, 22, 43, 9, 30, 51, 17, 38, 4, 25, 46, 12, 33]
private def isa_fib8_byte : List ℕ := [22, 43, 9, 30, 51, 17, 38, 4, 25, 46, 12, 33, 54, 20, 41, 7, 28, 49, 15, 36, 2, 23, 44, 10, 31, 52, 18, 39, 5, 26, 47, 13, 34, 55, 21, 42, 8, 29, 50, 16, 37, 3, 24, 45, 11, 32, 53, 19, 40, 6, 27, 48, 14, 35, 1, 0]
private def sa_fib4_aa_rank : List ℕ := [7, 6, 4, 0, 5, 3, 1, 2]
private def isa_fib4_aa_rank : List ℕ := [3, 6, 7, 5, 2, 4, 1, 0]
private def sa_fib6_aa_rank : List ℕ := [17, 16, 14, 10, 0, 4, 15, 13, 9, 3, 11, 7, 1, 5, 12, 8, 2, 6]
private def isa_fib6_aa_rank : List ℕ := [4, 12, 16, 9, 5, 13, 17, 11, 15, 8, 3, 10, 14, 7, 2, 6, 1, 0]
private def sa_fib8_aa_rank : List ℕ := [43, 42, 40, 36, 26, 0, 10, 30, 20, 4, 14, 41, 39, 35, 25, 9, 29, 19, 3, 13, 37, 33, 23, 7, 27, 17, 1, 11, 31, 21, 5, 15, 38, 34, 24, 8, 28, 18, 2, 12, 32, 22, 6, 16]
private def isa_fib8_aa_rank : List ℕ := [5, 26, 38, 18, 9, 30, 42, 23, 35, 15, 6, 27, 39, 19, 10, 31, 43, 25, 37, 17, 8, 29, 41, 22, 34, 14, 4, 24, 36, 16, 7, 28, 40, 21, 33, 13, 3, 20, 32, 12, 2, 11, 1, 0]
private def sa_fib6_aa_lex : List ℕ := [17, 16, 14, 10, 0, 4, 12, 8, 2, 6, 15, 13, 9, 3, 11, 7, 1, 5]
private def isa_fib6_aa_lex : List ℕ := [4, 16, 8, 13, 5, 17, 9, 15, 7, 12, 3, 14, 6, 11, 2, 10, 1, 0]
private def sa_fib8_aa_lex : List ℕ := [43, 42, 40, 36, 26, 0, 10, 30, 20, 4, 14, 38, 34, 24, 8, 28, 18, 2, 12, 32, 22, 6, 16, 41, 39, 35, 25, 9, 29, 19, 3, 13, 37, 33, 23, 7, 27, 17, 1, 11, 31, 21, 5, 15]
private def isa_fib8_aa_lex : List ℕ := [5, 38, 17, 30, 9, 42, 21, 35, 14, 27, 6, 39, 18, 31, 10, 43, 22, 37, 16, 29, 8, 41, 20, 34, 13, 26, 4, 36, 15, 28, 7, 40, 19, 33, 12, 25, 3, 32, 11, 24, 2, 23, 1, 0]
private def sa_fib8_4m_rank : List ℕ := [8, 7, 5, 2, 6, 4, 1, 3, 0]
private def isa_fib8_4m_rank : List ℕ := [8, 6, 3, 7, 5, 2, 4, 1, 0]
private def sa_fib8_4m_lex : List ℕ := [8, 0, 3, 6, 1, 4, 7, 2, 5]
private def isa_fib8_4m_lex : List ℕ := [1, 4, 7, 2, 5, 8, 3, 6, 0]
private def sa_fib10_4m_rank : List ℕ := [21, 20, 18, 13, 5, 15, 10, 2, 7, 19, 17, 12, 4, 14, 9, 1, 6, 16, 11, 3, 8, 0]
private def isa_fib10_4m_rank : List ℕ := [21, 15, 7, 19, 12, 4, 16, 8, 20, 14, 6, 18, 11, 3, 13, 5, 17, 10, 2, 9, 1, 0]
private def sa_fib10_4m_lex : List ℕ := [21, 0, 8, 16, 3, 11, 19, 6, 14, 1, 9, 17, 4, 12, 20, 7, 15, 2, 10, 18, 5, 13]
private def isa_fib10_4m_lex : List ℕ := [1, 9, 17, 4, 12, 20, 7, 15, 2, 10, 18, 5, 13, 21, 8, 16, 3, 11, 19, 6, 14, 0]

theorem thm_5b_fibonacci_bpe_exact_witnesses :
    (∃ SA, IsSuffixArray (withSentinel (fibWord 4)) SA ∧
      rPsi (withSentinel (fibWord 4)) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (fibWord 6)) SA ∧
      rPsi (withSentinel (fibWord 6)) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (fibWord 8)) SA ∧
      rPsi (withSentinel (fibWord 8)) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord 4))) SA ∧
      rPsi (withSentinel (mergePair 1 1 3 (fibWord 4))) SA = 7) ∧
    (∃ SA, IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord 6))) SA ∧
      rPsi (withSentinel (mergePair 1 1 3 (fibWord 6))) SA = 10) ∧
    (∃ SA, IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord 8))) SA ∧
      rPsi (withSentinel (mergePair 1 1 3 (fibWord 8))) SA = 12) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 6)))) SA ∧
      rPsi (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 6)))) SA = 9) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 8)))) SA ∧
      rPsi (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 8)))) SA = 11) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4MergeRank (fibWord 8))) SA ∧
      rPsi (withSentinel (bpe4MergeRank (fibWord 8))) SA = 6) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4Utf8Lex (fibWord 8))) SA ∧
      rPsi (withSentinel (bpe4Utf8Lex (fibWord 8))) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4MergeRank (fibWord 10))) SA ∧
      rPsi (withSentinel (bpe4MergeRank (fibWord 10))) SA = 8) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4Utf8Lex (fibWord 10))) SA ∧
      rPsi (withSentinel (bpe4Utf8Lex (fibWord 10))) SA = 4) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact checkSACert_sound _ sa_fib4_byte isa_fib4_byte 4 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib6_byte isa_fib6_byte 4 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib8_byte isa_fib8_byte 4 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib4_aa_rank isa_fib4_aa_rank 7 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib6_aa_rank isa_fib6_aa_rank 10 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib8_aa_rank isa_fib8_aa_rank 12 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib6_aa_lex isa_fib6_aa_lex 9 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib8_aa_lex isa_fib8_aa_lex 11 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib8_4m_rank isa_fib8_4m_rank 6 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib8_4m_lex isa_fib8_4m_lex 4 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib10_4m_rank isa_fib10_4m_rank 8 (by decide +kernel)
  · exact checkSACert_sound _ sa_fib10_4m_lex isa_fib10_4m_lex 4 (by decide +kernel)

/-! ### Group 3: Target 5C-alg — Batch-Union Screening Collapse & Exact Monotonicity -/

private lemma pow_le_pow_of_mem_unit {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1)
    {B₁ B₂ : ℕ} (hB : B₁ ≤ B₂) : x ^ B₂ ≤ x ^ B₁ := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hB
  rw [pow_add]
  have hd : x ^ d ≤ 1 := pow_le_one₀ hx0 hx1
  have h1 : 0 ≤ x ^ B₁ := pow_nonneg hx0 B₁
  nlinarith

private lemma pow_lt_pow_of_mem_unit_open {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1)
    {B₁ B₂ : ℕ} (hB : B₁ < B₂) : x ^ B₂ < x ^ B₁ := by
  obtain ⟨d, rfl⟩ : ∃ d, B₂ = B₁ + (d + 1) := ⟨B₂ - B₁ - 1, by omega⟩
  rw [pow_add]
  have hd : x ^ (d + 1) < 1 := by
    calc
      x ^ (d + 1) = x ^ d * x := pow_succ x d
      _ ≤ 1 * x := mul_le_mul_of_nonneg_right (pow_le_one₀ hx0.le hx1.le) hx0.le
      _ < 1 := by linarith
  have h1 : 0 < x ^ B₁ := pow_pos hx0 B₁
  nlinarith

theorem thm_5c_batch_union_monotonicity_and_bounds :
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ, 0 ≤ fUnion f B ∧ fUnion f B ≤ 1) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B₁ B₂ : ℕ, B₁ ≤ B₂ → fUnion f B₁ ≤ fUnion f B₂) ∧
    (∀ f : ℝ, 0 < f → f < 1 → ∀ B₁ B₂ : ℕ, B₁ < B₂ → fUnion f B₁ < fUnion f B₂) ∧
    (∀ f₁ f₂ : ℝ, 0 ≤ f₁ → f₁ ≤ f₂ → f₂ ≤ 1 → ∀ B : ℕ, fUnion f₁ B ≤ fUnion f₂ B) ∧
    (∀ f₁ f₂ : ℝ, 0 ≤ f₁ → f₁ < f₂ → f₂ ≤ 1 → ∀ B : ℕ, 1 ≤ B → fUnion f₁ B < fUnion f₂ B) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ, fUnion f B ≤ (B : ℝ) * f) ∧
    (∀ f : ℝ, ∀ B₁ B₂ : ℕ, 1 - fUnion f (B₁ + B₂) = (1 - fUnion f B₁) * (1 - fUnion f B₂)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro f hf0 hf1 B
    unfold fUnion
    have h1 : 0 ≤ (1 - f) ^ B := pow_nonneg (by linarith) B
    have h2 : (1 - f) ^ B ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    exact ⟨by linarith, by linarith⟩
  · intro f hf0 hf1 B₁ B₂ hB
    unfold fUnion
    have := pow_le_pow_of_mem_unit (x := 1 - f) (by linarith) (by linarith) hB
    linarith
  · intro f hf0 hf1 B₁ B₂ hB
    unfold fUnion
    have := pow_lt_pow_of_mem_unit_open (x := 1 - f) (by linarith) (by linarith) hB
    linarith
  · intro f₁ f₂ hf₁ hf12 hf₂ B
    unfold fUnion
    have := pow_le_pow_left₀ (a := 1 - f₂) (b := 1 - f₁) (by linarith) (by linarith) B
    linarith
  · intro f₁ f₂ hf₁ hf12 hf₂ B hB
    unfold fUnion
    have hne : B ≠ 0 := by omega
    have hlt : (1 - f₂) ^ B < (1 - f₁) ^ B := by
      obtain ⟨k, rfl⟩ : ∃ k, B = k + 1 := ⟨B - 1, by omega⟩
      induction k with
      | zero => simp; linarith
      | succ k ih =>
        have hbase := ih (by omega) (by omega)
        have h0a : 0 ≤ 1 - f₂ := by linarith
        have h0b : 0 < 1 - f₁ := by linarith
        have hpa : 0 ≤ (1 - f₂) ^ (k + 1) := pow_nonneg h0a _
        rw [pow_succ (1 - f₂) (k + 1), pow_succ (1 - f₁) (k + 1)]
        nlinarith
    linarith
  · intro f hf0 hf1 B
    unfold fUnion
    induction B with
    | zero => simp
    | succ B ih =>
      rw [pow_succ, Nat.cast_add, Nat.cast_one]
      have h0 : 0 ≤ (1 - f) ^ B := pow_nonneg (by linarith) B
      have h1 : (1 - f) ^ B ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
      nlinarith
  · intro f B₁ B₂
    unfold fUnion
    rw [pow_add]
    ring

private lemma convexOn_pow_nonneg (B : ℕ) : ConvexOn ℝ (Set.Ici (0 : ℝ)) (fun x => x ^ B) := by
  refine ⟨convex_Ici 0, ?_⟩
  intro x hx y hy a b ha hb hab
  simp only [Set.mem_Ici] at hx hy
  simp only [smul_eq_mul]
  induction B with
  | zero => simp; linarith
  | succ B ih =>
    have haxby : 0 ≤ a * x + b * y := by nlinarith
    have hstep : (a * x + b * y) ^ (B + 1) ≤ (a * x + b * y) * (a * x ^ B + b * y ^ B) := by
      rw [pow_succ']
      exact mul_le_mul_of_nonneg_left ih haxby
    have hdiff : (a * x ^ (B + 1) + b * y ^ (B + 1)) -
        (a * x + b * y) * (a * x ^ B + b * y ^ B) =
        a * b * (x - y) * (x ^ B - y ^ B) := by
      have ha_sub : a = 1 - b := by linarith
      rw [ha_sub]
      ring
    have hprod_nonneg : 0 ≤ (x - y) * (x ^ B - y ^ B) := by
      rcases le_total x y with hxy | hyx
      · have hp : x ^ B ≤ y ^ B := pow_le_pow_left₀ hx hxy B
        nlinarith
      · have hp : y ^ B ≤ x ^ B := pow_le_pow_left₀ hy hyx B
        nlinarith
    have hab_nonneg : 0 ≤ a * b := mul_nonneg ha hb
    have hmul_nonneg : 0 ≤ a * b * (x - y) * (x ^ B - y ^ B) := by
      rw [mul_assoc]
      exact mul_nonneg hab_nonneg hprod_nonneg
    linarith

theorem thm_5c_batch_union_convexity_and_exp_lower_bound :
    (∀ B : ℕ, ConvexOn ℝ (Set.Icc (0 : ℝ) 1) (fun f => (1 - f) ^ B) ∧
      ConcaveOn ℝ (Set.Icc (0 : ℝ) 1) (fun f => fUnion f B)) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ,
      fUnion f (B + 2) - fUnion f (B + 1) ≤ fUnion f (B + 1) - fUnion f B) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ, 1 - Real.exp (-(B : ℝ) * f) ≤ fUnion f B) := by
  refine ⟨?_, ?_, ?_⟩
  · intro B
    have hconv : ConvexOn ℝ (Set.Icc (0 : ℝ) 1) (fun f => (1 - f) ^ B) := by
      refine ⟨convex_Icc 0 1, ?_⟩
      intro x hx y hy a b ha hb hab
      simp only [Set.mem_Icc] at hx hy
      simp only [smul_eq_mul]
      have hlin : 1 - (a * x + b * y) = a * (1 - x) + b * (1 - y) := by
        have : a + b = 1 := hab
        nlinarith
      rw [hlin]
      have h := (convexOn_pow_nonneg B).2 (show (1 - x) ∈ Set.Ici (0 : ℝ) by simp; linarith)
        (show (1 - y) ∈ Set.Ici (0 : ℝ) by simp; linarith) ha hb hab
      simpa [smul_eq_mul] using h
    refine ⟨hconv, ⟨convex_Icc 0 1, ?_⟩⟩
    intro x hx y hy a b ha hb hab
    simp only [smul_eq_mul, fUnion]
    have h := hconv.2 hx hy ha hb hab
    simp only [smul_eq_mul] at h
    nlinarith
  · intro f hf0 hf1 B
    unfold fUnion
    have h1 : (1 - (1 - f) ^ (B + 2)) - (1 - (1 - f) ^ (B + 1)) = f * (1 - f) ^ (B + 1) := by
      rw [pow_succ]; ring
    have h2 : (1 - (1 - f) ^ (B + 1)) - (1 - (1 - f) ^ B) = f * (1 - f) ^ B := by
      rw [pow_succ]; ring
    rw [h1, h2, pow_succ]
    have hp : 0 ≤ (1 - f) ^ B := pow_nonneg (by linarith) B
    have hmul : 0 ≤ f * (1 - f) ^ B := mul_nonneg hf0 hp
    nlinarith
  · intro f hf0 hf1 B
    unfold fUnion
    have h1 : 1 - f ≤ Real.exp (-f) := by
      have := Real.add_one_le_exp (-f)
      linarith
    have hpow : (1 - f) ^ B ≤ Real.exp (-(B : ℝ) * f) := by
      calc
        (1 - f) ^ B ≤ (Real.exp (-f)) ^ B := pow_le_pow_left₀ (by linarith) h1 B
        _ = Real.exp ((B : ℝ) * (-f)) := (Real.exp_nat_mul (-f) B).symm
        _ = Real.exp (-(B : ℝ) * f) := by ring_nf
    linarith

theorem thm_5c_batch16_collapse_and_ivf_floor :
    (∀ f : ℝ, (1 / 2 : ℝ) ≤ f → f ≤ 1 →
      (65535 / 65536 : ℝ) ≤ fUnion f 16 ∧ (99998 / 100000 : ℝ) < fUnion f 16) ∧
    (∀ f : ℝ, (1 / 4 : ℝ) ≤ f → f ≤ 1 →
      1 - (3 / 4 : ℝ) ^ 16 ≤ fUnion f 16 ∧ (9899 / 10000 : ℝ) < fUnion f 16) ∧
    (∀ c_cent w_full f_probe : ℝ, 0 ≤ c_cent → 0 < w_full → (1 / 2 : ℝ) ≤ f_probe → f_probe ≤ 1 →
      (65535 / 65536 : ℝ) * (w_full / 16) ≤ ivfAmortizedBytes c_cent w_full f_probe 16) ∧
    (∀ K_c : ℕ, 1 ≤ K_c → ∀ D₁ D₂ : ℝ, 0 < D₁ → D₁ ≤ D₂ →
      0 ≤ shannonIvfRhoSqMax K_c D₂ ∧
      shannonIvfRhoSqMax K_c D₂ ≤ shannonIvfRhoSqMax K_c D₁ ∧
      shannonIvfRhoSqMax K_c D₁ < 1) := by
  have hmono_f := thm_5c_batch_union_monotonicity_and_bounds.2.2.2.1
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro f hf5 hf1
    have hle : fUnion (1 / 2 : ℝ) 16 ≤ fUnion f 16 :=
      hmono_f (1 / 2) f (by norm_num) hf5 hf1 16
    have heval : fUnion (1 / 2 : ℝ) 16 = (65535 / 65536 : ℝ) := by
      unfold fUnion; norm_num
    rw [heval] at hle
    exact ⟨hle, lt_of_lt_of_le (by norm_num) hle⟩
  · intro f hf25 hf1
    have hle : fUnion (1 / 4 : ℝ) 16 ≤ fUnion f 16 :=
      hmono_f (1 / 4) f (by norm_num) hf25 hf1 16
    have heval : fUnion (1 / 4 : ℝ) 16 = 1 - (3 / 4 : ℝ) ^ 16 := by
      unfold fUnion; norm_num
    rw [heval] at hle
    exact ⟨hle, lt_of_lt_of_le (by norm_num) hle⟩
  · intro c_cent w_full f_probe hc hw hf5 hf1
    have hfu : (65535 / 65536 : ℝ) ≤ fUnion f_probe 16 := by
      have hle := hmono_f (1 / 2) f_probe (by norm_num) hf5 hf1 16
      have heval : fUnion (1 / 2 : ℝ) 16 = (65535 / 65536 : ℝ) := by unfold fUnion; norm_num
      linarith
    unfold ivfAmortizedBytes
    norm_num
    nlinarith
  · intro K_c hK D₁ D₂ hD₁ hD12
    have hK1 : (1 : ℝ) ≤ (K_c : ℝ) := by exact_mod_cast hK
    have hKpos : (0 : ℝ) < (K_c : ℝ) := by linarith
    have hD₂ : 0 < D₂ := lt_of_lt_of_le hD₁ hD12
    unfold shannonIvfRhoSqMax
    have hexp_le : -(2 : ℝ) / D₁ ≤ -(2 : ℝ) / D₂ := by
      have hdiv : (2 : ℝ) / D₂ ≤ (2 : ℝ) / D₁ :=
        div_le_div_of_nonneg_left (by norm_num) hD₁ hD12
      rw [neg_div, neg_div]
      linarith
    have hexp_nonpos : -(2 : ℝ) / D₂ ≤ 0 := by
      have : 0 < (2 : ℝ) / D₂ := div_pos (by norm_num) hD₂
      rw [neg_div]
      linarith
    have hpow_le1 : (K_c : ℝ) ^ (-(2 : ℝ) / D₂) ≤ 1 := by
      calc
        (K_c : ℝ) ^ (-(2 : ℝ) / D₂) ≤ (K_c : ℝ) ^ (0 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le hK1 hexp_nonpos
        _ = 1 := Real.rpow_zero _
    have hpow_mono : (K_c : ℝ) ^ (-(2 : ℝ) / D₁) ≤ (K_c : ℝ) ^ (-(2 : ℝ) / D₂) :=
      Real.rpow_le_rpow_of_exponent_le hK1 hexp_le
    have hpow_pos : 0 < (K_c : ℝ) ^ (-(2 : ℝ) / D₁) := Real.rpow_pos_of_pos hKpos _
    exact ⟨by linarith, by linarith, by linarith⟩
