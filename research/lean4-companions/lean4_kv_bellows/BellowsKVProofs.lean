import Init.Data.Rat

/-!
# Machine-Checked Proofs: BellowsKV Capacity & Decode-Compute Impossibility Theorem (+ xKV Separation) (`fs-bnu8`)

Self-contained pure-kernel Lean 4.36 formalization (`Init.Data.Rat` only, zero Mathlib,
zero `sorry`, zero `native_decide`, zero custom axioms).
Audited against frozen specification `BellowsKVSpec.lean`.
-/

/-- Matched-bitwidth theoretical compression ratio of sharing one `H`-dim hidden state across `n` KV layers,
    where each layer stores `kappa ∈ {1, 2}` tensors of width `n_kv * d_head`.
    `bellowsRatio < 1` means BellowsKV strictly EXPANDS KV-cache RAM. -/
def bellowsRatio (n kappa n_kv d_head H : Nat) : Rat :=
  ((n * kappa * n_kv * d_head : Nat) : Rat) / (H : Rat)

/-- Per-layer single-query (`q = 1`) full SDPA FLOPs across `L` cached tokens (`Q·K^T` + `P·V` = `4 * L * n_q * d_head`). -/
def sdpaFlops (L n_q d_head : Nat) : Rat :=
  ((4 * L * n_q * d_head : Nat) : Rat)

/-- Per-layer single-query (`q = 1`) K-only attention-score FLOPs across `L` cached tokens (`Q·K^T` = `2 * L * n_q * d_head`). -/
def sdpaKeyOnlyFlops (L n_q d_head : Nat) : Rat :=
  ((2 * L * n_q * d_head : Nat) : Rat)

/-- Per-layer on-demand `W_K` (+ `W_V` when `kappa = 2`) hidden-to-KV expansion FLOPs across `L` cached tokens. -/
def expandFlops (L kappa H n_kv d_head : Nat) : Rat :=
  ((2 * L * kappa * H * n_kv * d_head : Nat) : Rat)

/-- Total compute time (seconds) spent on on-demand hidden expansion across `n` layers and `L` cached tokens
    on hardware with peak compute `P` (FLOP/s), where `D_kv = kappa * n_kv * d_head`. -/
def expandComputeTime (n L D_kv H : Nat) (P : Rat) : Rat :=
  ((2 * n * L * H * D_kv : Nat) : Rat) / P

/-- Total DRAM read time (seconds) for direct KV-cache decode across `n` layers and `L` cached tokens
    at `b_kv` bytes/element on hardware with bandwidth `B_mem` (bytes/s). -/
def kvMemTime (n L D_kv : Nat) (b_kv B_mem : Rat) : Rat :=
  (((n * L * D_kv : Nat) : Rat) * b_kv) / B_mem

/-- Fused on-demand expansion arithmetic intensity (FLOP/byte) reading shared hidden state `X` once across `n` layers
    (`L * H * b_x` bytes) plus `n` projection weights `W` (`n * H * D_kv * b_w` bytes) with zero KV DRAM write-back. -/
def bellowsFusedAI (n L D_kv H : Nat) (b_x b_w : Rat) : Rat :=
  ((2 * n * L * H * D_kv : Nat) : Rat) /
    ((((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w))

/-- Asymptotic per-token storage compression ratio of a rank-`r` KV-space SVD latent (`xKV`) across `n` layers. -/
def xkvRatio (n kappa n_kv d_head r : Nat) : Rat :=
  ((n * kappa * n_kv * d_head : Nat) : Rat) / (r : Rat)

/-- Finite-context storage compression ratio of a rank-`r` KV-space SVD latent (`xKV`) including the basis matrix
    `r * (n * kappa * n_kv * d_head)` alongside `L * r` latent coordinates across `L` tokens. -/
def xkvFiniteRatio (L n kappa n_kv d_head r : Nat) : Rat :=
  ((L * n * kappa * n_kv * d_head : Nat) : Rat) /
    ((r * (L + n * kappa * n_kv * d_head) : Nat) : Rat)

/-- Single-pass reconstruction GEMM FLOPs (`2 * L * r * (n * kappa * n_kv * d_head)`) for `n` KV layers across
    `L` tokens from a rank-`r` SVD latent (omits SVD construction cost; applies to offline `.pfxd` reload or one online pass). -/
def xkvReloadFlops (L n kappa n_kv d_head r : Nat) : Rat :=
  ((2 * L * r * n * kappa * n_kv * d_head : Nat) : Rat)

/-- Offline `.pfxd` one-shot reload FLOPs amortized across `M` subsequent decode steps (applicable ONLY in the
    resting-disk regime where reconstructed KV is held uncompressed in live RAM during those `M` steps). -/
def xkvAmortizedReloadFlopsPerStep (L n kappa n_kv d_head r M : Nat) : Rat :=
  xkvReloadFlops L n kappa n_kv d_head r / (M : Rat)

/-! ### Private Rational & Natural-Cast Helpers -/

private theorem rat_natCast_succ (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  grind

private theorem rat_natCast_add (a b : Nat) : ((a + b : Nat) : Rat) = (a : Rat) + (b : Rat) := by
  induction b with
  | zero => simp; grind
  | succ k ih =>
    have h1 : a + (k + 1) = (a + k) + 1 := by omega
    rw [h1, rat_natCast_succ, ih, rat_natCast_succ]
    grind

private theorem rat_natCast_mul (a b : Nat) : ((a * b : Nat) : Rat) = (a : Rat) * (b : Rat) := by
  induction b with
  | zero => simp
  | succ k ih =>
    have h1 : a * (k + 1) = a * k + a := Nat.mul_succ a k
    rw [h1, rat_natCast_add, ih, rat_natCast_succ]
    grind

private theorem rat_natCast_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  match n with
  | 0 => omega
  | k + 1 =>
    induction k with
    | zero => decide
    | succ m ih =>
      rw [rat_natCast_succ (m + 1)]
      grind

private theorem rat_natCast_le {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  have hk : ∃ k : Nat, b = a + k := ⟨b - a, by omega⟩
  rcases hk with ⟨k, rfl⟩
  rw [rat_natCast_add]
  have hk0 : (0 : Rat) ≤ (k : Rat) := by
    cases k with
    | zero => decide
    | succ m =>
      have hp := rat_natCast_pos (Nat.succ_pos m)
      grind
  grind

private theorem rat_natCast_lt_iff (a b : Nat) : (a : Rat) < (b : Rat) ↔ a < b := by
  constructor
  · intro h
    by_cases hlt : a < b
    · exact hlt
    · have hle : b ≤ a := by omega
      have hr := rat_natCast_le hle
      grind
  · intro h
    have h1 : a + 1 ≤ b := by omega
    have hr := rat_natCast_le h1
    rw [rat_natCast_succ] at hr
    grind

private theorem rat_inv_pos {b : Rat} (hb : 0 < b) : 0 < b⁻¹ := by
  have hbne : b ≠ 0 := by grind
  have h1 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
  by_cases hle : b⁻¹ ≤ 0
  · have hneg : 0 ≤ -b⁻¹ := by grind
    have hprod : 0 ≤ b * (-b⁻¹) := Rat.mul_nonneg (by grind) hneg
    have : b * (-b⁻¹) = -1 := by grind
    grind
  · grind

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def]
  have h : b⁻¹ * b = 1 := Rat.inv_mul_cancel b hb
  calc a * b⁻¹ * b = a * (b⁻¹ * b) := by grind
    _ = a * 1 := by rw [h]
    _ = a := by grind

private theorem rat_div_eq_iff {a b c : Rat} (hb : b ≠ 0) : a / b = c ↔ a = c * b := by
  constructor
  · intro h
    rw [← h]
    exact (rat_div_mul_cancel hb).symm
  · intro h
    have h1 : (a / b) * b = c * b := by rw [rat_div_mul_cancel hb, h]
    have hdiff : (a / b - c) * b = 0 := by grind
    have hinv := Rat.mul_inv_cancel b hb
    have h0 : (a / b - c) * (b * b⁻¹) = 0 := by
      calc (a / b - c) * (b * b⁻¹) = ((a / b - c) * b) * b⁻¹ := by grind
        _ = 0 * b⁻¹ := by rw [hdiff]
        _ = 0 := by grind
    rw [hinv] at h0
    grind

private theorem rat_div_ge_iff {a b c : Rat} (hb : 0 < b) : a / b ≥ c ↔ a ≥ c * b := by
  have hbne : b ≠ 0 := by grind
  have hinv : 0 < b⁻¹ := rat_inv_pos hb
  constructor
  · intro h
    have h1 : 0 ≤ (a / b - c) * b := Rat.mul_nonneg (by grind) (by grind)
    have h2 : (a / b) * b = a := rat_div_mul_cancel hbne
    grind
  · intro h
    have h1 : 0 ≤ (a - c * b) * b⁻¹ := Rat.mul_nonneg (by grind) (by grind)
    have h2 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
    rw [Rat.div_def]
    have h3 : (a - c * b) * b⁻¹ = a * b⁻¹ - c * (b * b⁻¹) := by grind
    rw [h3, h2] at h1
    grind

private theorem rat_div_gt_iff {a b c : Rat} (hb : 0 < b) : a / b > c ↔ a > c * b := by
  have hbne : b ≠ 0 := by grind
  have hinv : 0 < b⁻¹ := rat_inv_pos hb
  constructor
  · intro h
    have h1 : 0 < (a / b - c) * b := Rat.mul_pos (by grind) hb
    have h2 : (a / b) * b = a := rat_div_mul_cancel hbne
    grind
  · intro h
    have h1 : 0 < (a - c * b) * b⁻¹ := Rat.mul_pos (by grind) hinv
    have h2 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
    rw [Rat.div_def]
    have h3 : (a - c * b) * b⁻¹ = a * b⁻¹ - c * (b * b⁻¹) := by grind
    rw [h3, h2] at h1
    grind

private theorem rat_div_lt_iff {a b c : Rat} (hb : 0 < b) : a / b < c ↔ a < c * b := by
  have hbne : b ≠ 0 := by grind
  have hinv : 0 < b⁻¹ := rat_inv_pos hb
  constructor
  · intro h
    have h1 : 0 < (c - a / b) * b := Rat.mul_pos (by grind) hb
    have h2 : (a / b) * b = a := rat_div_mul_cancel hbne
    grind
  · intro h
    have h1 : 0 < (c * b - a) * b⁻¹ := Rat.mul_pos (by grind) hinv
    have h2 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
    rw [Rat.div_def]
    have h3 : (c * b - a) * b⁻¹ = c * (b * b⁻¹) - a * b⁻¹ := by grind
    rw [h3, h2] at h1
    grind

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  exact (rat_div_gt_iff hb).mpr (by grind)

private theorem rat_div_div_eq {a b c d : Rat} (hb : b ≠ 0) (hc : c ≠ 0) (hd : d ≠ 0) :
    (a / b) / (c / d) = (a * d) / (b * c) := by
  have hcd_ne : c / d ≠ 0 := by
    intro h
    have := (rat_div_eq_iff hd).mp h
    grind
  have hbc_ne : b * c ≠ 0 := by
    intro h
    have h1 : b⁻¹ * (b * c) = 0 := by rw [h]; grind
    have h2 : b⁻¹ * b = 1 := Rat.inv_mul_cancel b hb
    have : c = 0 := by
      calc c = 1 * c := by grind
        _ = (b⁻¹ * b) * c := by rw [h2]
        _ = b⁻¹ * (b * c) := by grind
        _ = 0 := h1
    exact hc this
  have hbcd_ne : (b * c) * d ≠ 0 := by
    intro h
    have h1 : ((b * c) * d) * d⁻¹ = 0 := by rw [h]; grind
    have h2 : d * d⁻¹ = 1 := Rat.mul_inv_cancel d hd
    have : b * c = 0 := by
      calc b * c = (b * c) * 1 := by grind
        _ = (b * c) * (d * d⁻¹) := by rw [h2]
        _ = ((b * c) * d) * d⁻¹ := by grind
        _ = 0 := h1
    exact hbc_ne this
  rw [rat_div_eq_iff hcd_ne]
  have h1 : ((a * d) / (b * c)) * (c / d) = ((a * d) * c) / ((b * c) * d) := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]
    have hmul_inv : (b * c)⁻¹ * d⁻¹ = ((b * c) * d)⁻¹ := by
      have hprod : ((b * c) * d) * ((b * c)⁻¹ * d⁻¹) = 1 := by
        have hbc1 := Rat.mul_inv_cancel (b * c) hbc_ne
        have hd1 := Rat.mul_inv_cancel d hd
        calc ((b * c) * d) * ((b * c)⁻¹ * d⁻¹)
            = ((b * c) * (b * c)⁻¹) * (d * d⁻¹) := by grind
          _ = 1 * 1 := by rw [hbc1, hd1]
          _ = 1 := by grind
      have hprod2 := Rat.inv_mul_cancel ((b * c) * d) hbcd_ne
      calc (b * c)⁻¹ * d⁻¹ = 1 * ((b * c)⁻¹ * d⁻¹) := by grind
        _ = (((b * c) * d)⁻¹ * ((b * c) * d)) * ((b * c)⁻¹ * d⁻¹) := by rw [hprod2]
        _ = ((b * c) * d)⁻¹ * (((b * c) * d) * ((b * c)⁻¹ * d⁻¹)) := by grind
        _ = ((b * c) * d)⁻¹ * 1 := by rw [hprod]
        _ = ((b * c) * d)⁻¹ := by grind
    calc a * d * (b * c)⁻¹ * (c * d⁻¹) = (a * d * c) * ((b * c)⁻¹ * d⁻¹) := by grind
      _ = (a * d * c) * ((b * c) * d)⁻¹ := by rw [hmul_inv]
  rw [h1, eq_comm, rat_div_eq_iff hbcd_ne]
  have hab : (a / b) * b = a := rat_div_mul_cancel hb
  symm
  calc (a / b) * ((b * c) * d) = ((a / b) * b) * c * d := by grind
    _ = a * c * d := by rw [hab]
    _ = a * d * c := by grind

/-! ### Proofs of All Frozen Specification Theorems -/

/-- Theorem 1a: Exact Capacity Compression Ratio Equivalence. -/
theorem bellows_capacity_ratio_exact
    (n kappa n_kv d_head H : Nat) (hH : 0 < H) (rho : Rat) :
    bellowsRatio n kappa n_kv d_head H ≥ rho ↔
      ((n * kappa * n_kv * d_head : Nat) : Rat) ≥ rho * (H : Rat) := by
  simp only [bellowsRatio]
  exact rat_div_ge_iff (rat_natCast_pos hH)

/-- Theorem 1b: BellowsKV Strictly Expands RAM at `n = 2` on `k_eq_v = True` Gemma-4-26B-A4B and Gemma-4-31B Global Layers. -/
theorem bellows_expands_gemma4_26b_31b_n2 :
    bellowsRatio 2 1 2 512 2816 = 8 / 11 ∧
      bellowsRatio 2 1 2 512 2816 < 1 ∧
      bellowsRatio 2 1 4 512 5376 = 16 / 21 ∧
      bellowsRatio 2 1 4 512 5376 < 1 := by
  have h1 : bellowsRatio 2 1 2 512 2816 = 8 / 11 := by
    simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  have h2 : bellowsRatio 2 1 4 512 5376 = 16 / 21 := by
    simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  refine ⟨h1, ?_, h2, ?_⟩
  · rw [h1]; grind
  · rw [h2]; grind

/-- Theorem 1c: Exact `n = 2` Capacity Ratios on GQA Models
    (Llama-3.1-8B breaks even at `1`; Qwen2.5-7B strictly expands at `4/7 < 1`; E2B `4/3` & E4B `8/5` fall below `9/5`). -/
theorem bellows_expands_gqa_n2 :
    bellowsRatio 2 2 8 128 4096 = 1 ∧
      bellowsRatio 2 2 4 128 3584 = 4 / 7 ∧
      bellowsRatio 2 2 4 128 3584 < 1 ∧
      bellowsRatio 2 2 1 512 1536 = 4 / 3 ∧
      bellowsRatio 2 2 2 512 2560 = 8 / 5 := by
  have h1 : bellowsRatio 2 2 8 128 4096 = 1 := by
    simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  have h2 : bellowsRatio 2 2 4 128 3584 = 4 / 7 := by
    simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  have h3 : bellowsRatio 2 2 1 512 1536 = 4 / 3 := by
    simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  have h4 : bellowsRatio 2 2 2 512 2560 = 8 / 5 := by
    simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  refine ⟨h1, h2, ?_, h3, h4⟩
  rw [h2]; grind

/-- Theorem 1d: Exact Minimum Layer Sharing Span `n_min` Required to Reach the `1.8x` (`9/5`) Compression Gate Across All 6 Models. -/
theorem bellows_min_span_for_1p8x :
    ((∀ n : Nat, n < 5 → bellowsRatio n 1 2 512 2816 < 9 / 5) ∧
      bellowsRatio 5 1 2 512 2816 = 20 / 11 ∧ bellowsRatio 5 1 2 512 2816 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 5 → bellowsRatio n 1 4 512 5376 < 9 / 5) ∧
      bellowsRatio 5 1 4 512 5376 = 40 / 21 ∧ bellowsRatio 5 1 4 512 5376 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 4 → bellowsRatio n 2 8 128 4096 < 9 / 5) ∧
      bellowsRatio 4 2 8 128 4096 = 2 ∧ bellowsRatio 4 2 8 128 4096 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 7 → bellowsRatio n 2 4 128 3584 < 9 / 5) ∧
      bellowsRatio 7 2 4 128 3584 = 2 ∧ bellowsRatio 7 2 4 128 3584 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 3 → bellowsRatio n 2 1 512 1536 < 9 / 5) ∧
      bellowsRatio 3 2 1 512 1536 = 2 ∧ bellowsRatio 3 2 1 512 1536 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 3 → bellowsRatio n 2 2 512 2560 < 9 / 5) ∧
      bellowsRatio 3 2 2 512 2560 = 12 / 5 ∧ bellowsRatio 3 2 2 512 2560 ≥ 9 / 5) := by
  have hlt : ∀ (n kappa n_kv d_head H : Nat), 0 < H →
      (n * kappa * n_kv * d_head) * 5 < 9 * H →
      bellowsRatio n kappa n_kv d_head H < 9 / 5 := by
    intro n kappa n_kv d_head H hH hnat
    simp only [bellowsRatio]
    rw [rat_div_lt_iff (rat_natCast_pos hH)]
    have hnat' : (n * kappa * n_kv * d_head) * 5 + 1 ≤ 9 * H := by omega
    have hr := rat_natCast_le hnat'
    simp only [rat_natCast_add, rat_natCast_mul] at hr
    grind
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · intro n hn; exact hlt n 1 2 512 2816 (by omega) (by omega)
  · simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  · simp only [bellowsRatio]; rw [rat_div_ge_iff (by decide)]; grind
  · intro n hn; exact hlt n 1 4 512 5376 (by omega) (by omega)
  · simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  · simp only [bellowsRatio]; rw [rat_div_ge_iff (by decide)]; grind
  · intro n hn; exact hlt n 2 8 128 4096 (by omega) (by omega)
  · simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  · simp only [bellowsRatio]; rw [rat_div_ge_iff (by decide)]; grind
  · intro n hn; exact hlt n 2 4 128 3584 (by omega) (by omega)
  · simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  · simp only [bellowsRatio]; rw [rat_div_ge_iff (by decide)]; grind
  · intro n hn; exact hlt n 2 1 512 1536 (by omega) (by omega)
  · simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  · simp only [bellowsRatio]; rw [rat_div_ge_iff (by decide)]; grind
  · intro n hn; exact hlt n 2 2 512 2560 (by omega) (by omega)
  · simp only [bellowsRatio]; rw [rat_div_eq_iff (by grind)]; grind
  · simp only [bellowsRatio]; rw [rat_div_ge_iff (by decide)]; grind

/-- Theorem 2a: Exact PLE-Independent Single-Query (`q = 1`) Decode Compute-Blowup Identity (`d_head`, `L` Cancel).
    Conjunct 1 compares full `(W_K [+ W_V])` expansion against single-query `(Q·K^T + P·V)` SDPA;
    Conjunct 2 compares K-only (`W_K`, `kappa = 1`) expansion against single-query (`Q·K^T`) SDPA. -/
theorem bellows_mac_blowup_exact
    (L kappa H n_kv n_q d_head : Nat) (hL : 0 < L) (hd : 0 < d_head) (hnq : 0 < n_q) :
    expandFlops L kappa H n_kv d_head / sdpaFlops L n_q d_head =
      ((kappa * H * n_kv : Nat) : Rat) / ((2 * n_q : Nat) : Rat) ∧
    expandFlops L 1 H n_kv d_head / sdpaKeyOnlyFlops L n_q d_head =
      ((H * n_kv : Nat) : Rat) / (n_q : Rat) := by
  have hsdpa_pos : 0 < sdpaFlops L n_q d_head := by
    simp only [sdpaFlops]
    exact rat_natCast_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hL) hnq) hd)
  have hsdpa_ne : sdpaFlops L n_q d_head ≠ 0 := by grind
  have hkonly_pos : 0 < sdpaKeyOnlyFlops L n_q d_head := by
    simp only [sdpaKeyOnlyFlops]
    exact rat_natCast_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hL) hnq) hd)
  have hkonly_ne : sdpaKeyOnlyFlops L n_q d_head ≠ 0 := by grind
  have h2nq_ne : ((2 * n_q : Nat) : Rat) ≠ 0 := by
    have := rat_natCast_pos (Nat.mul_pos (by omega : 0 < 2) hnq); grind
  have hnq_ne : (n_q : Rat) ≠ 0 := by
    have := rat_natCast_pos hnq; grind
  constructor
  · rw [rat_div_eq_iff hsdpa_ne]
    have hmul : (((kappa * H * n_kv : Nat) : Rat) / ((2 * n_q : Nat) : Rat)) * sdpaFlops L n_q d_head =
        (((kappa * H * n_kv : Nat) : Rat) * sdpaFlops L n_q d_head) / ((2 * n_q : Nat) : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff h2nq_ne]
    simp only [expandFlops, sdpaFlops, rat_natCast_mul]
    grind
  · rw [rat_div_eq_iff hkonly_ne]
    have hmul : (((H * n_kv : Nat) : Rat) / (n_q : Rat)) * sdpaKeyOnlyFlops L n_q d_head =
        (((H * n_kv : Nat) : Rat) * sdpaKeyOnlyFlops L n_q d_head) / (n_q : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff hnq_ne]
    simp only [expandFlops, sdpaKeyOnlyFlops, rat_natCast_mul]
    grind

/-- Theorem 2b: Exact GQA-Form Compute-Blowup Identity (`kappa * H / (2 * G_gqa)` full, `H / G_gqa` K-only). -/
theorem bellows_mac_blowup_gqa
    (L kappa H n_kv G d_head : Nat)
    (hL : 0 < L) (hd : 0 < d_head) (hnkv : 0 < n_kv) (hG : 0 < G) :
    expandFlops L kappa H n_kv d_head / sdpaFlops L (G * n_kv) d_head =
      ((kappa * H : Nat) : Rat) / ((2 * G : Nat) : Rat) ∧
    expandFlops L 1 H n_kv d_head / sdpaKeyOnlyFlops L (G * n_kv) d_head =
      (H : Rat) / (G : Rat) := by
  have hsdpa_pos : 0 < sdpaFlops L (G * n_kv) d_head := by
    simp only [sdpaFlops]
    exact rat_natCast_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hL) (Nat.mul_pos hG hnkv)) hd)
  have hsdpa_ne : sdpaFlops L (G * n_kv) d_head ≠ 0 := by grind
  have hkonly_pos : 0 < sdpaKeyOnlyFlops L (G * n_kv) d_head := by
    simp only [sdpaKeyOnlyFlops]
    exact rat_natCast_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hL) (Nat.mul_pos hG hnkv)) hd)
  have hkonly_ne : sdpaKeyOnlyFlops L (G * n_kv) d_head ≠ 0 := by grind
  have h2G_ne : ((2 * G : Nat) : Rat) ≠ 0 := by
    have := rat_natCast_pos (Nat.mul_pos (by omega : 0 < 2) hG); grind
  have hG_ne : (G : Rat) ≠ 0 := by
    have := rat_natCast_pos hG; grind
  constructor
  · rw [rat_div_eq_iff hsdpa_ne]
    have hmul : (((kappa * H : Nat) : Rat) / ((2 * G : Nat) : Rat)) * sdpaFlops L (G * n_kv) d_head =
        (((kappa * H : Nat) : Rat) * sdpaFlops L (G * n_kv) d_head) / ((2 * G : Nat) : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff h2G_ne]
    simp only [expandFlops, sdpaFlops, rat_natCast_mul]
    grind
  · rw [rat_div_eq_iff hkonly_ne]
    have hmul : ((H : Rat) / (G : Rat)) * sdpaKeyOnlyFlops L (G * n_kv) d_head =
        ((H : Rat) * sdpaKeyOnlyFlops L (G * n_kv) d_head) / (G : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff hG_ne]
    simp only [expandFlops, sdpaKeyOnlyFlops, rat_natCast_mul]
    grind

/-- Theorem 2c: Exact Apples-to-Apples Operating-Point Decode MAC Blowups Across All 6 Production Architectures
    (full SDPA `W_K[+W_V] / (Q·K^T + P·V)` for all 6 models, plus true K-only `W_K / Q·K^T` for `k_eq_v = True` 26B/31B). -/
theorem bellows_mac_blowup_models (L : Nat) (hL : 0 < L) :
    expandFlops L 2 1536 1 512 / sdpaFlops L 8 512 = 192 ∧
      expandFlops L 2 2560 2 512 / sdpaFlops L 8 512 = 640 ∧
      expandFlops L 1 2816 2 512 / sdpaFlops L 16 512 = 176 ∧
      expandFlops L 1 5376 4 512 / sdpaFlops L 32 512 = 336 ∧
      expandFlops L 2 4096 8 128 / sdpaFlops L 32 128 = 1024 ∧
      expandFlops L 2 3584 4 128 / sdpaFlops L 28 128 = 512 ∧
      expandFlops L 1 2816 2 512 / sdpaKeyOnlyFlops L 16 512 = 352 ∧
      expandFlops L 1 5376 4 512 / sdpaKeyOnlyFlops L 32 512 = 672 := by
  have h1 := (bellows_mac_blowup_exact L 2 1536 1 8 512 hL (by omega) (by omega)).1
  have h2 := (bellows_mac_blowup_exact L 2 2560 2 8 512 hL (by omega) (by omega)).1
  have h3 := (bellows_mac_blowup_exact L 1 2816 2 16 512 hL (by omega) (by omega)).1
  have h4 := (bellows_mac_blowup_exact L 1 5376 4 32 512 hL (by omega) (by omega)).1
  have h5 := (bellows_mac_blowup_exact L 2 4096 8 32 128 hL (by omega) (by omega)).1
  have h6 := (bellows_mac_blowup_exact L 2 3584 4 28 128 hL (by omega) (by omega)).1
  have h7 := (bellows_mac_blowup_exact L 1 2816 2 16 512 hL (by omega) (by omega)).2
  have h8 := (bellows_mac_blowup_exact L 1 5376 4 32 512 hL (by omega) (by omega)).2
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [h1, rat_div_eq_iff (by grind)]; grind
  · rw [h2, rat_div_eq_iff (by grind)]; grind
  · rw [h3, rat_div_eq_iff (by grind)]; grind
  · rw [h4, rat_div_eq_iff (by grind)]; grind
  · rw [h5, rat_div_eq_iff (by grind)]; grind
  · rw [h6, rat_div_eq_iff (by grind)]; grind
  · rw [h7, rat_div_eq_iff (by grind)]; grind
  · rw [h8, rat_div_eq_iff (by grind)]; grind

/-- Theorem 2d: Exact Single-Query (`q = 1`) Compute-Wall vs KV-Bandwidth-Wall Slowdown (`n`/`L`/`D_kv` Cancel; independent-prompt `B`-invariant). -/
theorem bellows_compute_wall_exceeds_bw
    (n L D_kv H : Nat) (hn : 0 < n) (hL : 0 < L) (hD : 0 < D_kv)
    (b_kv P B_mem : Rat) (hb : 0 < b_kv) (hP : 0 < P) (hB : 0 < B_mem) :
    expandComputeTime n L D_kv H P / kvMemTime n L D_kv b_kv B_mem =
      ((2 * (H : Rat)) / b_kv) / (P / B_mem) ∧
    (expandComputeTime n L D_kv H P > kvMemTime n L D_kv b_kv B_mem ↔
      (2 * (H : Rat)) / b_kv > P / B_mem) := by
  have hP_ne : P ≠ 0 := by grind
  have hB_ne : B_mem ≠ 0 := by grind
  have hb_ne : b_kv ≠ 0 := by grind
  have hnLD_pos : (0 : Rat) < ((n * L * D_kv : Nat) : Rat) :=
    rat_natCast_pos (Nat.mul_pos (Nat.mul_pos hn hL) hD)
  have hnum_pos : 0 < ((n * L * D_kv : Nat) : Rat) * b_kv := Rat.mul_pos hnLD_pos hb
  have hnum_ne : ((n * L * D_kv : Nat) : Rat) * b_kv ≠ 0 := by grind
  have hkv_pos : 0 < kvMemTime n L D_kv b_kv B_mem := by
    simp only [kvMemTime]
    exact rat_div_pos hnum_pos hB
  have hPB_pos : 0 < P / B_mem := rat_div_pos hP hB
  have hratio : expandComputeTime n L D_kv H P / kvMemTime n L D_kv b_kv B_mem =
      ((2 * (H : Rat)) / b_kv) / (P / B_mem) := by
    simp only [expandComputeTime, kvMemTime]
    rw [rat_div_div_eq hP_ne hnum_ne hB_ne, rat_div_div_eq hb_ne hP_ne hB_ne]
    have hden1_ne : P * (((n * L * D_kv : Nat) : Rat) * b_kv) ≠ 0 := by
      have := Rat.mul_pos hP hnum_pos; grind
    have hden2_ne : b_kv * P ≠ 0 := by
      have := Rat.mul_pos hb hP; grind
    rw [rat_div_eq_iff hden1_ne]
    have hmul : (2 * (H : Rat) * B_mem / (b_kv * P)) * (P * (((n * L * D_kv : Nat) : Rat) * b_kv)) =
        (2 * (H : Rat) * B_mem * (P * (((n * L * D_kv : Nat) : Rat) * b_kv))) / (b_kv * P) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff hden2_ne]
    simp only [rat_natCast_mul]
    grind
  refine ⟨hratio, ?_⟩
  have h1 : expandComputeTime n L D_kv H P > kvMemTime n L D_kv b_kv B_mem ↔
      expandComputeTime n L D_kv H P / kvMemTime n L D_kv b_kv B_mem > 1 := by
    rw [rat_div_gt_iff hkv_pos]
    grind
  have h2 : ((2 * (H : Rat)) / b_kv) / (P / B_mem) > 1 ↔ (2 * (H : Rat)) / b_kv > P / B_mem := by
    rw [rat_div_gt_iff hPB_pos]
    grind
  rw [h1, hratio, h2]

/-- Theorem 2e: Parameterized Compute-Roof Bound (`H ≥ 1536`, `b_kv ≤ 4`, `ridge ≤ 180 FLOP/B`; Apple Silicon M4/M5 ridges grounded externally). -/
theorem bellows_exceeds_apple_silicon_ridge
    (H : Nat) (hH : 1536 ≤ H)
    (b_kv ridge : Rat) (hb0 : 0 < b_kv) (hb4 : b_kv ≤ 4) (hr0 : 0 < ridge) (hr180 : ridge ≤ 180) :
    ((2 * (H : Rat)) / b_kv) / ridge ≥ 64 / 15 ∧
      (b_kv ≤ 2 → ((2 * (H : Rat)) / b_kv) / ridge ≥ 128 / 15) ∧
      (b_kv ≤ 1 / 2 → ((2 * (H : Rat)) / b_kv) / ridge ≥ 512 / 15) := by
  have hHr : (1536 : Rat) ≤ (H : Rat) := rat_natCast_le hH
  have hgen : ∀ (b_max c : Rat), b_kv ≤ b_max → c * b_max * 180 ≤ 2 * 1536 → 0 ≤ c →
      ((2 * (H : Rat)) / b_kv) / ridge ≥ c := by
    intro b_max c hbm hconst hc0
    rw [rat_div_ge_iff hr0, rat_div_ge_iff hb0]
    have hcr : c * ridge ≤ c * 180 := by
      have h := Rat.mul_nonneg hc0 (show 0 ≤ 180 - ridge by grind)
      grind
    have hcr0 : 0 ≤ c * ridge := Rat.mul_nonneg hc0 (by grind)
    have hstep1 : (c * ridge) * b_kv ≤ (c * ridge) * b_max := by
      have h := Rat.mul_nonneg hcr0 (show 0 ≤ b_max - b_kv by grind)
      grind
    have hbm0 : 0 ≤ b_max := by grind
    have hstep2 : (c * ridge) * b_max ≤ (c * 180) * b_max := by
      have h := Rat.mul_nonneg (show 0 ≤ c * 180 - c * ridge by grind) hbm0
      grind
    grind
  refine ⟨?_, ?_, ?_⟩
  · exact hgen 4 (64 / 15) hb4 (by grind) (by grind)
  · intro hb2; exact hgen 2 (128 / 15) hb2 (by grind) (by grind)
  · intro hbq; exact hgen (1 / 2) (512 / 15) hbq (by grind) (by grind)

/-- Theorem 2f: Fused Zero-Writeback On-Demand Expansion Arithmetic Intensity Lower Bound (`H` Cancels; `AI ≥ n * D_kv / 2` for `L ≥ n * D_kv`). -/
theorem bellows_fused_ai_lower_bound
    (n L D_kv H : Nat) (hn : 0 < n) (hL : 0 < L) (hD : 0 < D_kv) (hH : 0 < H)
    (b_x b_w : Rat) (hbx0 : 0 < b_x) (hbw0 : 0 < b_w) (hbx2 : b_x ≤ 2) (hbw2 : b_w ≤ 2)
    (hL_ge : n * D_kv ≤ L) :
    bellowsFusedAI n L D_kv H b_x b_w =
      ((2 * n * L * D_kv : Nat) : Rat) / (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)) ∧
    bellowsFusedAI n L D_kv H b_x b_w ≥ ((n * D_kv : Nat) : Rat) / 2 := by
  have hHr_pos : (0 : Rat) < (H : Rat) := rat_natCast_pos hH
  have hLr_pos : (0 : Rat) < (L : Rat) := rat_natCast_pos hL
  have hnD_pos : (0 : Rat) < ((n * D_kv : Nat) : Rat) := rat_natCast_pos (Nat.mul_pos hn hD)
  have hden2_pos : 0 < ((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w) := by
    have h1 := Rat.mul_pos hLr_pos hbx0
    have h2 := Rat.mul_pos hnD_pos hbw0
    grind
  have hden2_ne : ((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w) ≠ 0 := by grind
  have hden1_eq : (((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w) =
      (H : Rat) * (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)) := by
    simp only [rat_natCast_mul]; grind
  have hden1_pos : 0 < (((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w) := by
    rw [hden1_eq]; exact Rat.mul_pos hHr_pos hden2_pos
  have hden1_ne : (((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w) ≠ 0 := by grind
  have heq : bellowsFusedAI n L D_kv H b_x b_w =
      ((2 * n * L * D_kv : Nat) : Rat) / (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)) := by
    simp only [bellowsFusedAI]
    rw [rat_div_eq_iff hden1_ne]
    have hmul : (((2 * n * L * D_kv : Nat) : Rat) / (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w))) *
        ((((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w)) =
        (((2 * n * L * D_kv : Nat) : Rat) *
          ((((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w))) /
          (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff hden2_ne]
    simp only [rat_natCast_mul]
    grind
  refine ⟨heq, ?_⟩
  rw [heq, rat_div_ge_iff hden2_pos]
  have hL_ge_r : ((n * D_kv : Nat) : Rat) ≤ (L : Rat) := rat_natCast_le hL_ge
  have h1 : (L : Rat) * b_x ≤ (L : Rat) * 2 := by
    have := Rat.mul_nonneg (by grind : (0 : Rat) ≤ (L : Rat)) (by grind : 0 ≤ 2 - b_x)
    grind
  have h2 : ((n * D_kv : Nat) : Rat) * b_w ≤ ((n * D_kv : Nat) : Rat) * 2 := by
    have := Rat.mul_nonneg (by grind : (0 : Rat) ≤ ((n * D_kv : Nat) : Rat)) (by grind : 0 ≤ 2 - b_w)
    grind
  have h3 : ((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w) ≤ 4 * (L : Rat) := by grind
  have h4 : (((n * D_kv : Nat) : Rat) / 2) * (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)) ≤
      (((n * D_kv : Nat) : Rat) / 2) * (4 * (L : Rat)) := by
    have hhalf_pos : 0 < ((n * D_kv : Nat) : Rat) / 2 := rat_div_pos hnD_pos (by decide)
    have := Rat.mul_nonneg (by grind : 0 ≤ ((n * D_kv : Nat) : Rat) / 2)
      (by grind : 0 ≤ 4 * (L : Rat) - (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)))
    grind
  have h5 : (((n * D_kv : Nat) : Rat) / 2) * (4 * (L : Rat)) = ((2 * n * L * D_kv : Nat) : Rat) := by
    have h2ne : (2 : Rat) ≠ 0 := by decide
    have hmul : (((n * D_kv : Nat) : Rat) / 2) * (4 * (L : Rat)) =
        ((((n * D_kv : Nat) : Rat) / 2) * 2) * (2 * (L : Rat)) := by grind
    rw [hmul, rat_div_mul_cancel h2ne]
    simp only [rat_natCast_mul]
    grind
  grind

/-- Theorem 3a: Exact Iso-Regime Low-Rank `xKV` Separation Boundary.
    Conjunct 1 gives the exact asymptotic storage compression threshold decoupled from `H`;
    Conjuncts 2–3 give the exact iso-regime single-pass reconstruction compute ratio `r / H`
    (`L, n, kappa, n_kv, d_head` cancel identically, strictly beating BellowsKV iff `r < H`). -/
theorem low_rank_xkv_escapes_barrier
    (L n kappa H n_kv d_head r : Nat)
    (hL : 0 < L) (hn : 0 < n) (hk : 0 < kappa) (hH : 0 < H) (hnkv : 0 < n_kv) (hd : 0 < d_head) (hr : 0 < r)
    (rho : Rat) (hrho : 0 < rho) :
    (xkvRatio n kappa n_kv d_head r ≥ rho ↔
      (r : Rat) ≤ ((n * kappa * n_kv * d_head : Nat) : Rat) / rho) ∧
    (xkvReloadFlops L n kappa n_kv d_head r / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      (r : Rat) / (H : Rat)) ∧
    (xkvReloadFlops L n kappa n_kv d_head r < (n : Rat) * expandFlops L kappa H n_kv d_head ↔ r < H) := by
  have hHr_pos : (0 : Rat) < (H : Rat) := rat_natCast_pos hH
  have hHr_ne : (H : Rat) ≠ 0 := by grind
  have hn_pos : (0 : Rat) < (n : Rat) := rat_natCast_pos hn
  have hexp_pos : 0 < expandFlops L kappa H n_kv d_head := by
    simp only [expandFlops]
    exact rat_natCast_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hL) hk) hH) hnkv) hd)
  have hnexp_pos : 0 < (n : Rat) * expandFlops L kappa H n_kv d_head := Rat.mul_pos hn_pos hexp_pos
  have hnexp_ne : (n : Rat) * expandFlops L kappa H n_kv d_head ≠ 0 := by grind
  have hratio : xkvReloadFlops L n kappa n_kv d_head r / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      (r : Rat) / (H : Rat) := by
    rw [rat_div_eq_iff hnexp_ne]
    have hmul : ((r : Rat) / (H : Rat)) * ((n : Rat) * expandFlops L kappa H n_kv d_head) =
        ((r : Rat) * ((n : Rat) * expandFlops L kappa H n_kv d_head)) / (H : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff hHr_ne]
    simp only [xkvReloadFlops, expandFlops, rat_natCast_mul]
    grind
  refine ⟨?_, hratio, ?_⟩
  · simp only [xkvRatio]
    have h1 := rat_div_ge_iff (a := ((n * kappa * n_kv * d_head : Nat) : Rat)) (b := (r : Rat)) (c := rho) (rat_natCast_pos hr)
    have h2 := rat_div_ge_iff (a := ((n * kappa * n_kv * d_head : Nat) : Rat)) (b := rho) (c := (r : Rat)) hrho
    grind
  · have hlt1 : xkvReloadFlops L n kappa n_kv d_head r < (n : Rat) * expandFlops L kappa H n_kv d_head ↔
        xkvReloadFlops L n kappa n_kv d_head r / ((n : Rat) * expandFlops L kappa H n_kv d_head) < 1 := by
      rw [rat_div_lt_iff hnexp_pos]; grind
    have hlt2 : (r : Rat) / (H : Rat) < 1 ↔ (r : Rat) < (H : Rat) := by
      rw [rat_div_lt_iff hHr_pos]; grind
    rw [hlt1, hratio, hlt2, rat_natCast_lt_iff]

/-- Theorem 3b: Exact Finite-Context `xKV` Threshold Including Projection Basis Matrix Overhead. -/
theorem xkv_finite_context_ratio_exact
    (L n kappa n_kv d_head r : Nat) (hL : 0 < L) (hr : 0 < r) (rho : Rat) (hrho : 0 < rho) :
    xkvFiniteRatio L n kappa n_kv d_head r ≥ rho ↔
      (r : Rat) ≤ ((L * n * kappa * n_kv * d_head : Nat) : Rat) /
        (rho * ((L + n * kappa * n_kv * d_head : Nat) : Rat)) := by
  have hS_pos : (0 : Rat) < ((L + n * kappa * n_kv * d_head : Nat) : Rat) :=
    rat_natCast_pos (by omega)
  have hden1_pos : (0 : Rat) < ((r * (L + n * kappa * n_kv * d_head) : Nat) : Rat) :=
    rat_natCast_pos (Nat.mul_pos hr (by omega))
  have hden2_pos : 0 < rho * ((L + n * kappa * n_kv * d_head : Nat) : Rat) :=
    Rat.mul_pos hrho hS_pos
  simp only [xkvFiniteRatio]
  have h1 := rat_div_ge_iff
    (a := ((L * n * kappa * n_kv * d_head : Nat) : Rat))
    (b := ((r * (L + n * kappa * n_kv * d_head) : Nat) : Rat))
    (c := rho) hden1_pos
  have h2 := rat_div_ge_iff
    (a := ((L * n * kappa * n_kv * d_head : Nat) : Rat))
    (b := rho * ((L + n * kappa * n_kv * d_head : Nat) : Rat))
    (c := (r : Rat)) hden2_pos
  simp only [rat_natCast_mul] at h1 h2 ⊢
  grind

/-- Theorem 3c: Factored Cross-Regime Compute Ratio Between One-Shot Resting-Disk `.pfxd` `xKV` Reload
    (reconstructed once into uncompressed live KV RAM before `M` decode steps) and Online Per-Step BellowsKV:
    explicitly factors into intrinsic rank separation `(r / H)` times serving-regime amortization `(1 / M)`. -/
theorem xkv_amortized_compute_separation
    (L n kappa H n_kv d_head r M : Nat)
    (hL : 0 < L) (hn : 0 < n) (hk : 0 < kappa) (hH : 0 < H) (hnkv : 0 < n_kv) (hd : 0 < d_head) (hM : 0 < M) :
    xkvAmortizedReloadFlopsPerStep L n kappa n_kv d_head r M / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      ((r : Rat) / (H : Rat)) * (1 / (M : Rat)) ∧
    xkvAmortizedReloadFlopsPerStep L n kappa n_kv d_head r M / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      (r : Rat) / ((M * H : Nat) : Rat) := by
  have hMr_ne : (M : Rat) ≠ 0 := by have := rat_natCast_pos hM; grind
  have hHr_ne : (H : Rat) ≠ 0 := by have := rat_natCast_pos hH; grind
  have hMH_ne : ((M * H : Nat) : Rat) ≠ 0 := by have := rat_natCast_pos (Nat.mul_pos hM hH); grind
  have hn_pos : (0 : Rat) < (n : Rat) := rat_natCast_pos hn
  have hexp_pos : 0 < expandFlops L kappa H n_kv d_head := by
    simp only [expandFlops]
    exact rat_natCast_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hL) hk) hH) hnkv) hd)
  have hnexp_ne : (n : Rat) * expandFlops L kappa H n_kv d_head ≠ 0 := by
    have := Rat.mul_pos hn_pos hexp_pos; grind
  have hcompact :
      xkvAmortizedReloadFlopsPerStep L n kappa n_kv d_head r M / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
        (r : Rat) / ((M * H : Nat) : Rat) := by
    simp only [xkvAmortizedReloadFlopsPerStep]
    rw [rat_div_eq_iff hnexp_ne]
    have hmul : ((r : Rat) / ((M * H : Nat) : Rat)) * ((n : Rat) * expandFlops L kappa H n_kv d_head) =
        ((r : Rat) * ((n : Rat) * expandFlops L kappa H n_kv d_head)) / ((M * H : Nat) : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, rat_div_eq_iff hMr_ne]
    have hmul2 : ((r : Rat) * ((n : Rat) * expandFlops L kappa H n_kv d_head) / ((M * H : Nat) : Rat)) * (M : Rat) =
        ((r : Rat) * ((n : Rat) * expandFlops L kappa H n_kv d_head) * (M : Rat)) / ((M * H : Nat) : Rat) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul2, eq_comm, rat_div_eq_iff hMH_ne]
    simp only [xkvReloadFlops, expandFlops, rat_natCast_mul]
    grind
  have hfactor : ((r : Rat) / (H : Rat)) * (1 / (M : Rat)) = (r : Rat) / ((M * H : Nat) : Rat) := by
    rw [eq_comm, rat_div_eq_iff hMH_ne]
    have hMH : ((M * H : Nat) : Rat) = (M : Rat) * (H : Rat) := rat_natCast_mul M H
    rw [hMH]
    have h1 : (r : Rat) / (H : Rat) * (H : Rat) = (r : Rat) := rat_div_mul_cancel hHr_ne
    have h2 : (1 / (M : Rat)) * (M : Rat) = 1 := rat_div_mul_cancel hMr_ne
    symm
    calc (r : Rat) / (H : Rat) * (1 / (M : Rat)) * ((M : Rat) * (H : Rat))
        = ((r : Rat) / (H : Rat) * (H : Rat)) * ((1 / (M : Rat)) * (M : Rat)) := by grind
      _ = (r : Rat) * 1 := by rw [h1, h2]
      _ = (r : Rat) := by grind
  exact ⟨hcompact.trans hfactor.symm, hcompact⟩
