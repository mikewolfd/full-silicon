import HeteroMoESLCDefs
import Mathlib.Tactic

/-!
# HeteroMoESLCProofs
Complete Mathlib v4.36.0 proofs matching every frozen signature in `HeteroMoESLCSpec.lean`
(`fs-yyqg` Cluster C).

ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO `Lean.ofReduceBool`.
Axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/

open scoped BigOperators

namespace HeteroCompiler.MoESLC

/-! ## Theorem C1: `fs-b06y` Dense Collinearity Corollary -/

theorem fs_b06y_dense_collinearity_corollary {n : ℕ}
    (Lam delta S S' : Fin n → ℝ) (B_dram lamT mu M_cap : ℝ)
    (hB : 0 < B_dram)
    (hS : ∑ i : Fin n, S i = M_cap)
    (hS' : ∑ i : Fin n, S' i = M_cap) :
    rushtonLagrangian Lam delta (fun _ => 1) S B_dram lamT mu =
      rushtonLagrangian Lam delta (fun _ => 1) S B_dram 0 (mu + lamT / B_dram) ∧
    decodeLatency (fun _ => 1) S B_dram = M_cap / B_dram ∧
    decodeLatency (fun _ => 1) S' B_dram = M_cap / B_dram ∧
    decodeLatency (fun _ => 1) S B_dram = decodeLatency (fun _ => 1) S' B_dram := by
  have _ := hB
  have hlat : ∀ X : Fin n → ℝ,
      decodeLatency (fun _ => 1) X B_dram = (∑ i : Fin n, X i) / B_dram := by
    intro X
    unfold decodeLatency
    simp only [one_mul, ← Finset.sum_div]
  have hL1 : decodeLatency (fun _ => 1) S B_dram = M_cap / B_dram := by
    rw [hlat S, hS]
  have hL2 : decodeLatency (fun _ => 1) S' B_dram = M_cap / B_dram := by
    rw [hlat S', hS']
  refine ⟨?_, hL1, hL2, by rw [hL1, hL2]⟩
  unfold rushtonLagrangian
  simp only [one_mul, zero_mul, add_zero, ← Finset.sum_div]
  ring

/-! ## Theorem C2: MoE Inverted-Myelination Iso-UMA Speedup & Transfer -/

theorem moe_inverted_myelination_iso_uma_speedup_and_transfer
    (M_T M_E p_bar Δb : ℝ)
    (hMT : 0 < M_T) (hME : 0 ≤ M_E)
    (hp0 : 0 ≤ p_bar) (hp1 : p_bar < 1)
    (hdb0 : 0 < Δb) (hdbT : Δb < M_T) :
    (M_T - Δb) + (M_E + Δb) = M_T + M_E ∧
    moeActiveBytes (M_T - Δb) (M_E + Δb) p_bar =
      moeActiveBytes M_T M_E p_bar - Δb * (1 - p_bar) ∧
    0 < moeActiveBytes (M_T - Δb) (M_E + Δb) p_bar ∧
    1 < moeActiveBytes M_T M_E p_bar / moeActiveBytes (M_T - Δb) (M_E + Δb) p_bar ∧
    (142 / 100 : ℝ) <
      moeActiveBytes (287 / 100) (950 / 100) (1 / 32) /
        moeActiveBytes (287 / 100 - 97 / 100) (950 / 100 + 97 / 100) (1 / 32) := by
  have _ := hMT
  have hdiff : moeActiveBytes (M_T - Δb) (M_E + Δb) p_bar =
      moeActiveBytes M_T M_E p_bar - Δb * (1 - p_bar) := by
    unfold moeActiveBytes; ring
  have hpos_after : 0 < moeActiveBytes (M_T - Δb) (M_E + Δb) p_bar := by
    unfold moeActiveBytes
    have h1 : 0 < M_T - Δb := by linarith
    have h2 : 0 ≤ p_bar * (M_E + Δb) := mul_nonneg hp0 (by linarith)
    linarith
  have hsave : 0 < Δb * (1 - p_bar) := mul_pos hdb0 (by linarith)
  refine ⟨by ring, hdiff, hpos_after, ?_, ?_⟩
  · rw [one_lt_div hpos_after]
    linarith
  · unfold moeActiveBytes; norm_num

/-! ## Theorem C3: Batch-Max `p_cap_hit` Exact Finite-Sample Sandwich -/

private theorem pow_sub_pow_eq_sum {a b : ℝ} :
    ∀ B : ℕ, 1 ≤ B →
      a ^ B - b ^ B = (a - b) * ∑ j ∈ Finset.range B, a ^ j * b ^ (B - 1 - j) := by
  intro B hB
  cases B with
  | zero => omega
  | succ m =>
      induction m with
      | zero => simp
      | succ k ih =>
          have ih' := ih (Nat.succ_pos k)
          have hsplit : ∑ j ∈ Finset.range (k + 2), a ^ j * b ^ (k + 1 - j) =
              a ^ (k + 1) + b * ∑ j ∈ Finset.range (k + 1), a ^ j * b ^ (k - j) := by
            rw [Finset.sum_range_succ, Nat.sub_self, pow_zero, mul_one, add_comm]
            congr 1
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro j hj
            have hjk : j < k + 1 := Finset.mem_range.mp hj
            have hexp : k + 1 - j = (k - j) + 1 := by omega
            rw [hexp, pow_succ]
            ring
          simp only [Nat.add_sub_cancel] at ih' ⊢
          rw [hsplit]
          calc a ^ (k + 2) - b ^ (k + 2)
              = a ^ (k + 1) * (a - b) + b * (a ^ (k + 1) - b ^ (k + 1)) := by
                  rw [pow_succ a (k + 1), pow_succ b (k + 1)]; ring
            _ = a ^ (k + 1) * (a - b) +
                  b * ((a - b) * ∑ j ∈ Finset.range (k + 1), a ^ j * b ^ (k - j)) := by
                  rw [ih']
            _ = (a - b) * (a ^ (k + 1) +
                  b * ∑ j ∈ Finset.range (k + 1), a ^ j * b ^ (k - j)) := by ring

theorem batch_max_p_cap_hit_exact_sandwich_and_budget
    (p0 p1 ε : ℝ) (B : ℕ)
    (hB : 1 ≤ B) (hp0 : 0 ≤ p0) (h01 : p0 ≤ p1) (hp1 : p1 ≤ 1) :
    (B : ℝ) * (1 - p1) ^ (B - 1) * (p1 - p0) ≤ batchMaxProb p1 B - batchMaxProb p0 B ∧
    batchMaxProb p1 B - batchMaxProb p0 B ≤ (B : ℝ) * (1 - p0) ^ (B - 1) * (p1 - p0) ∧
    (0 < (1 - p0) ^ (B - 1) →
      p1 - p0 ≤ ε / ((B : ℝ) * (1 - p0) ^ (B - 1)) →
      batchMaxProb p1 B ≤ batchMaxProb p0 B + ε) ∧
    (76 / 1000 : ℝ) < batchMaxProb (1 / 200) 16 ∧
    batchMaxProb (1 / 3200) 16 ≤ (1 / 200 : ℝ) := by
  have _ := hp0
  set q0 : ℝ := 1 - p0
  set q1 : ℝ := 1 - p1
  have hq1_nn : 0 ≤ q1 := by linarith
  have hq_le : q1 ≤ q0 := by linarith
  have hdiff : batchMaxProb p1 B - batchMaxProb p0 B = q0 ^ B - q1 ^ B := by
    unfold batchMaxProb; ring
  have hfac := pow_sub_pow_eq_sum (a := q0) (b := q1) B hB
  have hq0_sub_q1 : q0 - q1 = p1 - p0 := by ring
  have hsum_lo : (B : ℝ) * q1 ^ (B - 1) ≤
      ∑ j ∈ Finset.range B, q0 ^ j * q1 ^ (B - 1 - j) := by
    have hconst : (B : ℝ) * q1 ^ (B - 1) = ∑ _j ∈ Finset.range B, q1 ^ (B - 1) := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [hconst]
    apply Finset.sum_le_sum
    intro j hj
    have hjB : j < B := Finset.mem_range.mp hj
    have h1 : q1 ^ j ≤ q0 ^ j := pow_le_pow_left₀ hq1_nn hq_le j
    have h2 : q1 ^ (B - 1) = q1 ^ j * q1 ^ (B - 1 - j) := by
      rw [← pow_add]; congr 1; omega
    rw [h2]
    exact mul_le_mul_of_nonneg_right h1 (pow_nonneg hq1_nn _)
  have hsum_hi : ∑ j ∈ Finset.range B, q0 ^ j * q1 ^ (B - 1 - j) ≤
      (B : ℝ) * q0 ^ (B - 1) := by
    have hconst : (B : ℝ) * q0 ^ (B - 1) = ∑ _j ∈ Finset.range B, q0 ^ (B - 1) := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [hconst]
    apply Finset.sum_le_sum
    intro j hj
    have hjB : j < B := Finset.mem_range.mp hj
    have h1 : q1 ^ (B - 1 - j) ≤ q0 ^ (B - 1 - j) := pow_le_pow_left₀ hq1_nn hq_le _
    have h2 : q0 ^ (B - 1) = q0 ^ j * q0 ^ (B - 1 - j) := by
      rw [← pow_add]; congr 1; omega
    rw [h2]
    exact mul_le_mul_of_nonneg_left h1 (pow_nonneg (by linarith) _)
  have hdp_nn : 0 ≤ p1 - p0 := by linarith
  have hlo : (B : ℝ) * q1 ^ (B - 1) * (p1 - p0) ≤ batchMaxProb p1 B - batchMaxProb p0 B := by
    rw [hdiff, hfac, hq0_sub_q1]
    have h := mul_le_mul_of_nonneg_left hsum_lo hdp_nn
    linarith
  have hhi : batchMaxProb p1 B - batchMaxProb p0 B ≤ (B : ℝ) * q0 ^ (B - 1) * (p1 - p0) := by
    rw [hdiff, hfac, hq0_sub_q1]
    have h := mul_le_mul_of_nonneg_left hsum_hi hdp_nn
    linarith
  refine ⟨hlo, hhi, ?_, ?_, ?_⟩
  · intro hq0_pos hbud
    have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast (show 0 < B by omega)
    have hden : 0 < (B : ℝ) * q0 ^ (B - 1) := mul_pos hBpos hq0_pos
    have hmul : (B : ℝ) * q0 ^ (B - 1) * (p1 - p0) ≤ ε := by
      have := (le_div_iff₀ hden).mp hbud
      linarith
    linarith
  · unfold batchMaxProb; norm_num
  · unfold batchMaxProb; norm_num

/-! ## Theorem C4: Multi-Domain MoE Mixed-Batch Dilution -/

private theorem pow_chebyshev_pair {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (B : ℕ) :
    0 ≤ (a - b) * (a ^ B - b ^ B) := by
  rcases le_total a b with hab | hba
  · have hpow : a ^ B ≤ b ^ B := pow_le_pow_left₀ ha hab B
    nlinarith
  · have hpow : b ^ B ≤ a ^ B := pow_le_pow_left₀ hb hba B
    nlinarith

private theorem pow_midpoint_convex {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    ∀ B : ℕ, ((a + b) / 2) ^ B ≤ (a ^ B + b ^ B) / 2 := by
  intro B
  induction B with
  | zero => simp
  | succ k ih =>
      have hmid_nn : 0 ≤ (a + b) / 2 := by linarith
      have hcheb : 0 ≤ (a - b) * (a ^ k - b ^ k) := pow_chebyshev_pair ha hb k
      have hstep : ((a + b) / 2) * ((a ^ k + b ^ k) / 2) ≤ (a ^ (k + 1) + b ^ (k + 1)) / 2 := by
        rw [pow_succ a k, pow_succ b k]
        nlinarith
      calc ((a + b) / 2) ^ (k + 1)
          = ((a + b) / 2) * ((a + b) / 2) ^ k := by rw [pow_succ']
        _ ≤ ((a + b) / 2) * ((a ^ k + b ^ k) / 2) := mul_le_mul_of_nonneg_left ih hmid_nn
        _ ≤ (a ^ (k + 1) + b ^ (k + 1)) / 2 := hstep

private theorem pow_strict_midpoint_convex {a b : ℝ} {B : ℕ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hne : a ≠ b) (hB : 2 ≤ B) :
    ((a + b) / 2) ^ B < (a ^ B + b ^ B) / 2 := by
  obtain ⟨m, rfl⟩ : ∃ m, B = m + 2 := ⟨B - 2, by omega⟩
  have hmid_pos : 0 < (a + b) / 2 := by
    by_contra hle
    have h0 : a = 0 := by linarith
    have h1 : b = 0 := by linarith
    exact hne (by linarith)
  induction m with
  | zero =>
      have hsq : 0 < ((a - b) / 2) ^ 2 := sq_pos_of_ne_zero (by intro h; apply hne; linarith)
      nlinarith
  | succ k ih =>
      have hcheb : 0 ≤ (a - b) * (a ^ (k + 2) - b ^ (k + 2)) :=
        pow_chebyshev_pair ha hb (k + 2)
      have hstep : ((a + b) / 2) * ((a ^ (k + 2) + b ^ (k + 2)) / 2) ≤
          (a ^ (k + 3) + b ^ (k + 3)) / 2 := by
        rw [pow_succ a (k + 2), pow_succ b (k + 2)]
        nlinarith
      calc ((a + b) / 2) ^ (k + 3)
          = ((a + b) / 2) * ((a + b) / 2) ^ (k + 2) := by rw [pow_succ']
        _ < ((a + b) / 2) * ((a ^ (k + 2) + b ^ (k + 2)) / 2) :=
            mul_lt_mul_of_pos_left (ih (by omega)) hmid_pos
        _ ≤ (a ^ (k + 3) + b ^ (k + 3)) / 2 := hstep

private theorem pow_uniform_jensen {M : ℕ} (hM : 1 ≤ M) (x : Fin M → ℝ) (hx : ∀ m, 0 ≤ x m) :
    ∀ B : ℕ, ((1 / (M : ℝ)) * ∑ m : Fin M, x m) ^ B ≤ (1 / (M : ℝ)) * ∑ m : Fin M, x m ^ B := by
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (show 0 < M by omega)
  have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
  intro B
  induction B with
  | zero =>
      simp only [pow_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hMne]; rfl
  | succ k ih =>
      have havg_nn : 0 ≤ (1 / (M : ℝ)) * ∑ m : Fin M, x m :=
        mul_nonneg (by positivity) (Finset.sum_nonneg (fun m _ => hx m))
      -- Chebyshev's sum inequality: `(∑ x_i) * (∑ x_j^k) ≤ M * ∑ x_i^(k+1)`
      have hcheb : (∑ i : Fin M, x i) * (∑ j : Fin M, x j ^ k) ≤
          (M : ℝ) * ∑ i : Fin M, x i ^ (k + 1) := by
        have hnn : 0 ≤ ∑ i : Fin M, ∑ j : Fin M, (x i - x j) * (x i ^ k - x j ^ k) :=
          Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ =>
            pow_chebyshev_pair (hx i) (hx j) k))
        have hexp : ∑ i : Fin M, ∑ j : Fin M, (x i - x j) * (x i ^ k - x j ^ k) =
            2 * ((M : ℝ) * ∑ i : Fin M, x i ^ (k + 1) -
              (∑ i : Fin M, x i) * (∑ j : Fin M, x j ^ k)) := by
          have h1 : ∀ i j : Fin M, (x i - x j) * (x i ^ k - x j ^ k) =
              x i ^ (k + 1) + x j ^ (k + 1) - x i * x j ^ k - x j * x i ^ k := by
            intro i j; rw [pow_succ' (x i) k, pow_succ' (x j) k]; ring
          simp_rw [h1, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const,
            Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
          rw [← Finset.mul_sum]
          ring
        linarith
      have hstep : ((1 / (M : ℝ)) * ∑ m : Fin M, x m) * ((1 / (M : ℝ)) * ∑ m : Fin M, x m ^ k) ≤
          (1 / (M : ℝ)) * ∑ m : Fin M, x m ^ (k + 1) := by
        have h1 : ((1 / (M : ℝ)) * ∑ m : Fin M, x m) * ((1 / (M : ℝ)) * ∑ m : Fin M, x m ^ k) =
            ((∑ i : Fin M, x i) * (∑ j : Fin M, x j ^ k)) / ((M : ℝ) * (M : ℝ)) := by
          field_simp [hMne]
        have h2 : (1 / (M : ℝ)) * ∑ m : Fin M, x m ^ (k + 1) =
            ((M : ℝ) * ∑ i : Fin M, x i ^ (k + 1)) / ((M : ℝ) * (M : ℝ)) := by
          field_simp [hMne]
        rw [h1, h2]
        exact div_le_div_of_nonneg_right hcheb (by positivity)
      calc ((1 / (M : ℝ)) * ∑ m : Fin M, x m) ^ (k + 1)
          = ((1 / (M : ℝ)) * ∑ m : Fin M, x m) * ((1 / (M : ℝ)) * ∑ m : Fin M, x m) ^ k := by
              rw [pow_succ']
        _ ≤ ((1 / (M : ℝ)) * ∑ m : Fin M, x m) * ((1 / (M : ℝ)) * ∑ m : Fin M, x m ^ k) :=
              mul_le_mul_of_nonneg_left ih havg_nn
        _ ≤ (1 / (M : ℝ)) * ∑ m : Fin M, x m ^ (k + 1) := hstep

theorem moe_multi_domain_mixed_batch_dilution
    {M E : ℕ} (hM : 1 ≤ M)
    (pi : Fin M → Fin E → ℝ)
    (hpi0 : ∀ m e, 0 ≤ pi m e) (hpi1 : ∀ m e, pi m e ≤ 1) :
    (∀ B : ℕ, 1 ≤ B →
      (1 / (M : ℝ)) * ∑ m : Fin M, expectedActiveExperts B (pi m) ≤
        expectedActiveExperts B (mixedRouting pi)) ∧
    (∀ (pi1 pi2 : Fin E → ℝ) (B : ℕ), 2 ≤ B →
      (∀ e, 0 ≤ pi1 e ∧ pi1 e ≤ 1) →
      (∀ e, 0 ≤ pi2 e ∧ pi2 e ≤ 1) →
      (∃ e : Fin E, pi1 e ≠ pi2 e) →
      (expectedActiveExperts B pi1 + expectedActiveExperts B pi2) / 2 <
        expectedActiveExperts B (fun e => (pi1 e + pi2 e) / 2)) ∧
    expectedActiveExperts 1 (mixedRouting pi) =
      (1 / (M : ℝ)) * ∑ m : Fin M, expectedActiveExperts 1 (pi m) := by
  have _ := hpi0
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (show 0 < M by omega)
  have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
  refine ⟨?_, ?_, ?_⟩
  · intro B _hB
    unfold expectedActiveExperts mixedRouting
    rw [Finset.sum_comm, Finset.mul_sum]
    apply Finset.sum_le_sum
    intro e _
    have hj := pow_uniform_jensen hM (fun m => 1 - pi m e) (fun m => by linarith [hpi1 m e]) B
    have havg_eq : (1 / (M : ℝ)) * ∑ m : Fin M, (1 - pi m e) =
        1 - (1 / (M : ℝ)) * ∑ m : Fin M, pi m e := by
      rw [Finset.sum_sub_distrib, mul_sub]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hMne]
    have hrhs_eq : (1 / (M : ℝ)) * ∑ m : Fin M, (1 - (1 - pi m e) ^ B) =
        1 - (1 / (M : ℝ)) * ∑ m : Fin M, (1 - pi m e) ^ B := by
      rw [Finset.sum_sub_distrib, mul_sub]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hMne]
    rw [havg_eq] at hj
    rw [hrhs_eq]
    linarith
  · intro pi1 pi2 B hB h1 h2 ⟨e0, hne⟩
    unfold expectedActiveExperts
    rw [← Finset.sum_add_distrib, Finset.sum_div]
    apply Finset.sum_lt_sum
    · intro e _
      have hle := pow_midpoint_convex (a := 1 - pi1 e) (b := 1 - pi2 e)
        (by linarith [(h1 e).2]) (by linarith [(h2 e).2]) B
      have hmid : ((1 - pi1 e) + (1 - pi2 e)) / 2 = 1 - (pi1 e + pi2 e) / 2 := by ring
      rw [hmid] at hle
      linarith
    · refine ⟨e0, Finset.mem_univ e0, ?_⟩
      have hne' : 1 - pi1 e0 ≠ 1 - pi2 e0 := by intro heq; apply hne; linarith
      have hlt := pow_strict_midpoint_convex (a := 1 - pi1 e0) (b := 1 - pi2 e0)
        (by linarith [(h1 e0).2]) (by linarith [(h2 e0).2]) hne' hB
      have hmid : ((1 - pi1 e0) + (1 - pi2 e0)) / 2 = 1 - (pi1 e0 + pi2 e0) / 2 := by ring
      rw [hmid] at hlt
      linarith
  · unfold expectedActiveExperts mixedRouting
    simp only [pow_one, sub_sub_cancel]
    rw [Finset.sum_comm, Finset.mul_sum]

/-! ## Theorem C5: Apple Silicon `16/24 MiB` SLC-Spill Monotonicity & Unique Crossover -/

theorem moe_slc_spill_monotonicity_and_crossover
    {E : ℕ} (W_trunk w_E C_SLC : ℝ)
    (pi : Fin E → ℝ)
    (hwE : 0 < w_E)
    (hpi0 : ∀ e, 0 ≤ pi e) (hpi1 : ∀ e, pi e ≤ 1) :
    (∀ B1 B2 : ℕ, B1 ≤ B2 →
      moeWorkingSet W_trunk w_E pi B1 ≤ moeWorkingSet W_trunk w_E pi B2) ∧
    ((∃ e : Fin E, 0 < pi e ∧ pi e < 1) →
      ∀ B1 B2 : ℕ, B1 < B2 →
        moeWorkingSet W_trunk w_E pi B1 < moeWorkingSet W_trunk w_E pi B2) ∧
    (moeWorkingSet W_trunk w_E pi 1 ≤ C_SLC →
      (∃ B_hi : ℕ, C_SLC < moeWorkingSet W_trunk w_E pi B_hi) →
      ∃! B_star : ℕ,
        1 ≤ B_star ∧
        (∀ B : ℕ, B ≤ B_star → moeWorkingSet W_trunk w_E pi B ≤ C_SLC) ∧
        (∀ B : ℕ, B_star < B → C_SLC < moeWorkingSet W_trunk w_E pi B)) ∧
    (moeWorkingSet 0 884736 (fun _ : Fin 8 => (1 : ℝ)) 1 < (16 * 1024 * 1024 : ℝ) ∧
      (16 * 1024 * 1024 : ℝ) < moeWorkingSet 0 884736 (fun _ : Fin 20 => (1 : ℝ)) 1 ∧
      moeWorkingSet 0 884736 (fun _ : Fin 20 => (1 : ℝ)) 1 < (24 * 1024 * 1024 : ℝ)) := by
  have hmono : ∀ B1 B2 : ℕ, B1 ≤ B2 →
      moeWorkingSet W_trunk w_E pi B1 ≤ moeWorkingSet W_trunk w_E pi B2 := by
    intro B1 B2 h12
    unfold moeWorkingSet expectedActiveExperts
    have hsum : ∑ e : Fin E, (1 - (1 - pi e) ^ B1) ≤ ∑ e : Fin E, (1 - (1 - pi e) ^ B2) := by
      apply Finset.sum_le_sum
      intro e _
      have hq0 : 0 ≤ 1 - pi e := by linarith [hpi1 e]
      have hq1 : 1 - pi e ≤ 1 := by linarith [hpi0 e]
      have hpow : (1 - pi e) ^ B2 ≤ (1 - pi e) ^ B1 := pow_le_pow_of_le_one hq0 hq1 h12
      linarith
    have hmul := mul_le_mul_of_nonneg_left hsum (le_of_lt hwE)
    linarith
  have hslc_op :
      moeWorkingSet 0 884736 (fun _ : Fin 8 => (1 : ℝ)) 1 < (16 * 1024 * 1024 : ℝ) ∧
      (16 * 1024 * 1024 : ℝ) < moeWorkingSet 0 884736 (fun _ : Fin 20 => (1 : ℝ)) 1 ∧
      moeWorkingSet 0 884736 (fun _ : Fin 20 => (1 : ℝ)) 1 < (24 * 1024 * 1024 : ℝ) := by
    unfold moeWorkingSet expectedActiveExperts
    simp only [sub_self, pow_one, sub_zero, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, zero_add]
    norm_num
  refine ⟨hmono, ?_, ?_, hslc_op⟩
  · intro ⟨e0, h0, h1⟩ B1 B2 h12
    unfold moeWorkingSet expectedActiveExperts
    have hsum : ∑ e : Fin E, (1 - (1 - pi e) ^ B1) < ∑ e : Fin E, (1 - (1 - pi e) ^ B2) := by
      apply Finset.sum_lt_sum
      · intro e _
        have hq0 : 0 ≤ 1 - pi e := by linarith [hpi1 e]
        have hq1 : 1 - pi e ≤ 1 := by linarith [hpi0 e]
        have hpow : (1 - pi e) ^ B2 ≤ (1 - pi e) ^ B1 := pow_le_pow_of_le_one hq0 hq1 (le_of_lt h12)
        linarith
      · refine ⟨e0, Finset.mem_univ e0, ?_⟩
        have hq0 : 0 < 1 - pi e0 := by linarith
        have hq1 : 1 - pi e0 < 1 := by linarith
        have hpow : (1 - pi e0) ^ B2 < (1 - pi e0) ^ B1 :=
          pow_lt_pow_right_of_lt_one₀ hq0 hq1 h12
        linarith
    have hmul := mul_lt_mul_of_pos_left hsum hwE
    linarith
  · intro hW1 hex
    classical
    let B_first := Nat.find hex
    have hfirst_gt : C_SLC < moeWorkingSet W_trunk w_E pi B_first := Nat.find_spec hex
    have hfirst_ne0 : B_first ≠ 0 := by
      intro h0
      have h0le1 := hmono 0 1 (by omega)
      rw [h0] at hfirst_gt
      linarith
    have hfirst_ne1 : B_first ≠ 1 := by
      intro h1
      rw [h1] at hfirst_gt
      linarith
    have hfirst_ge2 : 2 ≤ B_first := by omega
    refine ⟨B_first - 1, ⟨by omega, ?_, ?_⟩, ?_⟩
    · intro B hB
      have hlt : B < B_first := by omega
      have hnot := Nat.find_min hex hlt
      linarith
    · intro B hB
      have hle : B_first ≤ B := by omega
      exact lt_of_lt_of_le hfirst_gt (hmono B_first B hle)
    · intro B' ⟨_, hle', hgt'⟩
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have h1 := hgt' (B_first - 1) hlt
        have h2 := Nat.find_min hex (show B_first - 1 < B_first by omega)
        linarith
      · have h1 := hle' B_first (by omega)
        linarith

end HeteroCompiler.MoESLC
