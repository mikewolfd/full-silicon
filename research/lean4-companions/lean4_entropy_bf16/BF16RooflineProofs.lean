import Init.Data.Rat

/-!
# Package 2 (`fs-ppfk` & `fs-8mfo`): Machine-Checked Pure-Kernel Lean 4.36 Proofs
# GAAC blk64 Framed Bit-Budget / Zero-Exponent Cliff & SplitZip Top-16 vs LoomKV v1 Pipelined NVMe Dominance

Self-contained pure-kernel Lean 4.36 (`Init.Data.Rat` only, zero Mathlib,
zero `sorry`, zero `native_decide`, zero custom axioms).
Matches `BF16RooflineSpec.lean` declaration-for-declaration up to `:=`.

## Explicit Modeling Scope
- BF16 exponents are 8-bit unsigned integers `exps k < 256` (`0` for `±0.0`/subnormals, `120..254` for
  normal magnitudes `≥ 2^{-7}`, `128..254` for `|x| ≥ 2.0`), so lossless base+offset bitwidths satisfy `bw ≤ 8`.
- In `gaac_zero_fraction_critical_threshold`, the contamination formula `q = 1 - (1 - p)^64` assumes
  **i.i.d. uniform zero placement** across the 64 elements of each block (structured/clustered zeros can
  produce smaller `q`). In Lean, both `bwZero = 8` (`∃ j, exps j ≥ 128` per zero block, `p ≥ 1/1600`)
  and `bwZero = 7` (`∃ j, exps j ≥ 120` per zero block, `p ≥ 1/1450` via Bernoulli bound) are proved;
  the tighter `bwZero = 7` exact point `p = 1/1500` is additionally checked in `verify_bf16_exact_q.py`.
- `loomBytes` and `splitzipBytes` model asymptotic per-element payload bytes (omitting fixed per-slab
  palette/header overhead, negligible on multi-MiB slabs).
- `tPipe` models steady-state double-buffered pipelined I/O + decode wall time (omitting 1-chunk
  pipeline startup/drain latency).
-/

/-- Exact rational natural-number power. -/
def rpow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * rpow x n

/-- Rational maximum (explicit pure-`Init` definition for transparent case analysis). -/
def rmax (a b : Rat) : Rat :=
  if a ≤ b then b else a

/-- Exact total bit size of one 64-element GAAC BF16 block with header `hdr`, offset `off`, and
    exponent-delta bitwidth `bw` (`8` bits/elem for sign+mantissa plus `bw` bits/elem for deltas). -/
def gaacBlkBits (bw hdr off : Nat) : Nat :=
  hdr + off + 64 * (bw + 8)

/-- Mean block bit size across blocks with mean exponent-delta bitwidth `bwBar` and framing `(hdr, off)`. -/
def gaacMeanBlkBits (bwBar hdr off : Rat) : Rat :=
  hdr + off + 64 * (bwBar + 8)

/-- Power-of-two SIMD-aligned exponent-delta bitwidth rounding into `{0, 1, 2, 4, 8}` (valid for BF16 `bw ≤ 8`). -/
def pow2Bw (bw : Nat) : Nat :=
  if bw = 0 then 0
  else if bw ≤ 1 then 1
  else if bw ≤ 2 then 2
  else if bw ≤ 4 then 4
  else 8

/-- Asymptotic per-element payload of `LoomKV v1` (3-bit Top-7 + inline 1-byte raw-exponent escape) in bytes/element. -/
def loomBytes (e7 : Rat) : Rat :=
  (11 : Rat) / 8 + e7

/-- Asymptotic per-element payload of `SplitZip Top-16` (4-bit uniform nibble + 3-byte `(uint16 pos, uint8 exp)`
    sparse escape) in bytes/element. -/
def splitzipBytes (e16 : Rat) : Rat :=
  (3 : Rat) / 2 + 3 * e16

/-- Steady-state pipelined end-to-end read+decode wall time for `N` uncompressed bytes, compression ratio `c`,
    backing source bandwidth `R_src`, and decoder throughput `R_dec`. -/
def tPipe (N c R_src R_dec : Rat) : Rat :=
  rmax (N / (c * R_src)) (N / R_dec)

/-! ## Private Pure-Kernel `Rat`, `rpow`, and `rmax` Helpers -/

private theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have h := Rat.mul_nonneg hnx hnx
    grind

private theorem rat_pos_of_nat_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  have h1 : ((1 : Nat) : Rat) ≤ (n : Rat) := Rat.natCast_le_natCast.mpr hn
  grind

private theorem rat_nonneg_of_nat (n : Nat) : (0 : Rat) ≤ (n : Rat) := by
  have h0 : ((0 : Nat) : Rat) ≤ (n : Rat) := Rat.natCast_le_natCast.mpr (Nat.zero_le n)
  grind

private theorem rat_ne_zero_of_pos {x : Rat} (hx : 0 < x) : x ≠ 0 := by
  intro h; rw [h] at hx; exact (by decide : ¬ ((0 : Rat) < 0)) hx

private theorem rat_inv_pos {b : Rat} (hb : 0 < b) : 0 < b⁻¹ := by
  have hne : b ≠ 0 := rat_ne_zero_of_pos hb
  have hc : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hne
  by_cases hi : 0 < b⁻¹
  · exact hi
  · exfalso
    have hni : 0 ≤ -b⁻¹ := by grind
    have hprod := Rat.mul_nonneg (by grind : 0 ≤ b) hni
    grind

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.mul_one]

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hcne : c ≠ 0 := rat_ne_zero_of_pos hc
  constructor
  · intro h
    have hm := Rat.mul_le_mul_of_nonneg_right h (by grind : 0 ≤ c)
    rw [rat_div_mul_cancel hcne] at hm
    exact hm
  · intro h
    have hinv : 0 ≤ c⁻¹ := by grind [rat_inv_pos hc]
    have hm := Rat.mul_le_mul_of_nonneg_right h hinv
    rw [Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one, ← Rat.div_def] at hm
    exact hm

private theorem rat_div_lt_iff {a b c : Rat} (hb : 0 < b) : a / b < c ↔ a < c * b := by
  have hbne : b ≠ 0 := rat_ne_zero_of_pos hb
  constructor
  · intro h
    have hd : 0 < c - a / b := by grind
    have hm : 0 < (c - a / b) * b := Rat.mul_pos hd hb
    have hid : (c - a / b) * b = c * b - (a / b) * b := by grind
    rw [hid, rat_div_mul_cancel hbne] at hm
    grind
  · intro h
    have hd : 0 < c * b - a := by grind
    have hm : 0 < (c * b - a) * b⁻¹ := Rat.mul_pos hd (rat_inv_pos hb)
    have hid : (c * b - a) * b⁻¹ = c * (b * b⁻¹) - a * b⁻¹ := by grind
    rw [hid, Rat.mul_inv_cancel b hbne, Rat.mul_one, ← Rat.div_def] at hm
    grind

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hcne : c ≠ 0 := rat_ne_zero_of_pos hc
  constructor
  · intro h
    have hd : 0 < b / c - a := by grind
    have hm : 0 < (b / c - a) * c := Rat.mul_pos hd hc
    have hid : (b / c - a) * c = (b / c) * c - a * c := by grind
    rw [hid, rat_div_mul_cancel hcne] at hm
    grind
  · intro h
    have hd : 0 < b - a * c := by grind
    have hm : 0 < (b - a * c) * c⁻¹ := Rat.mul_pos hd (rat_inv_pos hc)
    have hid : (b - a * c) * c⁻¹ = b * c⁻¹ - a * (c * c⁻¹) := by grind
    rw [hid, Rat.mul_inv_cancel c hcne, Rat.mul_one, ← Rat.div_def] at hm
    grind

private theorem rat_div_le_iff {a b c : Rat} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  have hbne : b ≠ 0 := rat_ne_zero_of_pos hb
  constructor
  · intro h
    have hm := Rat.mul_le_mul_of_nonneg_right h (by grind : 0 ≤ b)
    rw [rat_div_mul_cancel hbne] at hm
    exact hm
  · intro h
    have hinv : 0 ≤ b⁻¹ := by grind [rat_inv_pos hb]
    have hm := Rat.mul_le_mul_of_nonneg_right h hinv
    rw [Rat.mul_assoc, Rat.mul_inv_cancel b hbne, Rat.mul_one, ← Rat.div_def] at hm
    exact hm

private theorem rat_div_lt_div_left_iff {N a b : Rat} (hN : 0 < N) (ha : 0 < a) (hb : 0 < b) :
    N / a < N / b ↔ b < a := by
  rw [rat_div_lt_iff ha]
  have hmul : (N / b) * a = (N * a) / b := by rw [Rat.div_def, Rat.div_def]; grind
  rw [hmul, rat_lt_div_iff hb]
  constructor
  · intro h
    have hd : 0 < N * (a - b) := by grind
    by_cases hba : b < a
    · exact hba
    · exfalso
      have hle : a - b ≤ 0 := by grind
      have hnp : N * (a - b) ≤ 0 := by
        have := Rat.mul_le_mul_of_nonneg_left hle (by grind : 0 ≤ N)
        grind
      grind
  · intro hba
    have hp : 0 < N * (a - b) := Rat.mul_pos hN (by grind)
    grind

private theorem rat_div_le_div_left {N a b : Rat} (hN : 0 ≤ N) (ha : 0 < a) (hab : a ≤ b) :
    N / b ≤ N / a := by
  have hb : 0 < b := by grind
  rw [rat_div_le_iff hb]
  have hmul : (N / a) * b = (N * b) / a := by rw [Rat.div_def, Rat.div_def]; grind
  rw [hmul, rat_le_div_iff ha]
  exact Rat.mul_le_mul_of_nonneg_left hab hN

private theorem rpow_zero (x : Rat) : rpow x 0 = 1 := rfl
private theorem rpow_succ (x : Rat) (n : Nat) : rpow x (n + 1) = x * rpow x n := rfl

private theorem rpow_nonneg {x : Rat} (hx : 0 ≤ x) (n : Nat) : 0 ≤ rpow x n := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih => simp only [rpow_succ]; exact Rat.mul_nonneg hx ih

private theorem rpow_le_one {x : Rat} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (n : Nat) : rpow x n ≤ 1 := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih =>
    simp only [rpow_succ]
    have h1 := Rat.mul_le_mul_of_nonneg_left ih hx0
    grind

private theorem rmax_lt_iff (a b c : Rat) : rmax a b < c ↔ a < c ∧ b < c := by
  unfold rmax; split <;> constructor <;> intro h <;> grind

private theorem lt_rmax_iff (a b c : Rat) : c < rmax a b ↔ c < a ∨ c < b := by
  unfold rmax; split <;> constructor <;> intro h <;> grind

private theorem nat_pow_two_mono {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih =>
    rw [Nat.pow_succ]
    omega

/-! ## Section 1: `GAAC blk64` Framed Bit-Budget & `1.30x` Kill Gate -/

/-- Exact rational criterion: compression ratio `1024 / B ≥ 13/10` iff `13 * B ≤ 10240`
    (integer `B : Nat` corollary `B ≤ 787` is proved separately in `gaac_nat_blk_bits_le_787_iff`). -/
theorem gaac_ratio_ge_1p30_iff (B : Rat) (hB : 0 < B) :
    ((13 : Rat) / 10 ≤ (1024 : Rat) / B ↔ 13 * B ≤ 10240) := by
  rw [rat_le_div_iff hB]
  constructor <;> intro h <;> grind

/-- Exact integer block-bit ceiling for `1.30x`: `1024 / B ≥ 13/10 ↔ B ≤ 787` for `B > 0`. -/
theorem gaac_nat_blk_bits_le_787_iff (B : Nat) (hB : 0 < B) :
    ((13 : Rat) / 10 ≤ (1024 : Rat) / (B : Rat) ↔ B ≤ 787) := by
  rw [gaac_ratio_ge_1p30_iff (B : Rat) (rat_pos_of_nat_pos hB)]
  constructor
  · intro h
    by_cases hle : B ≤ 787
    · exact hle
    · exfalso
      have hge : 788 ≤ B := by omega
      have hgeR : ((788 : Nat) : Rat) ≤ (B : Rat) := Rat.natCast_le_natCast.mpr hge
      grind
  · intro hle
    have hleR : (B : Rat) ≤ ((787 : Nat) : Rat) := Rat.natCast_le_natCast.mpr hle
    grind

/-- Framed `GAAC blk64` `1.30x` kill-gate theorem with `16b` header + `32b` offset (`48b/blk`):
    - Integer ceiling `B ≤ 787` requires `bwBar ≤ 227/64` (`3.546875`);
    - Exact rational `1.30x` ceiling requires `bwBar ≤ 185/52` (`3.55769...`);
    - Real Qwen3.5-4B operating points (`bwBar = 367/100` from K `1.349x` probe and `bwBar = 386/100`)
      strictly fail `1.30x`;
    - Any workload whose zero-offset `12b`-header probe ratio is `≤ 1349/1000` (Qwen3.5-4B K/V)
      strictly fails `1.30x` once `16b` header + `32b` offset framing is charged. -/
theorem gaac_blk64_ratio_lt_1p30_with_u32_offset (bwBar : Rat) (hbw : 0 ≤ bwBar) :
    (gaacMeanBlkBits bwBar 16 32 ≤ 787 ↔ bwBar ≤ (227 : Rat) / 64) ∧
    ((13 : Rat) / 10 ≤ (1024 : Rat) / gaacMeanBlkBits bwBar 16 32 ↔ bwBar ≤ (185 : Rat) / 52) ∧
    ((1024 : Rat) / gaacMeanBlkBits ((367 : Rat) / 100) 16 32 < (13 : Rat) / 10) ∧
    ((1024 : Rat) / gaacMeanBlkBits ((386 : Rat) / 100) 16 32 < (13 : Rat) / 10) ∧
    ((1024 : Rat) / gaacMeanBlkBits bwBar 12 0 ≤ (1349 : Rat) / 1000 →
      (1024 : Rat) / gaacMeanBlkBits bwBar 16 32 < (13 : Rat) / 10) := by
  have hB48_pos : 0 < gaacMeanBlkBits bwBar 16 32 := by unfold gaacMeanBlkBits; grind
  have hB12_pos : 0 < gaacMeanBlkBits bwBar 12 0 := by unfold gaacMeanBlkBits; grind
  have h367_pos : 0 < gaacMeanBlkBits ((367 : Rat) / 100) 16 32 := by unfold gaacMeanBlkBits; grind
  have h386_pos : 0 < gaacMeanBlkBits ((386 : Rat) / 100) 16 32 := by unfold gaacMeanBlkBits; grind
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold gaacMeanBlkBits; constructor <;> intro h <;> grind
  · rw [gaac_ratio_ge_1p30_iff _ hB48_pos]
    unfold gaacMeanBlkBits; constructor <;> intro h <;> grind
  · rw [rat_div_lt_iff h367_pos]; unfold gaacMeanBlkBits; grind
  · rw [rat_div_lt_iff h386_pos]; unfold gaacMeanBlkBits; grind
  · intro hprobe
    rw [rat_div_le_iff hB12_pos] at hprobe
    rw [rat_div_lt_iff hB48_pos]
    unfold gaacMeanBlkBits at hprobe ⊢
    grind

/-- Power-of-two SIMD bitwidth ceiling for valid BF16 bitwidths (`bw ≤ 8`): whenever exponent
    span `≥ 4` (`≥ 5` distinct exponent levels), any lossless `bw` (`span < 2^bw`) satisfies
    `3 ≤ bw ≤ pow2Bw bw` and `4 ≤ pow2Bw bw`, giving `B ≥ 816` (`≤ 64/51 < 1.30`) with `48b`
    framing and `B ≥ 800` (`≤ 32/25 < 1.30`) even with `32b` superblock framing. -/
theorem gaac_pow2_bw_fails_1p30 (span bw : Nat) (hspan : 4 ≤ span) (hfit : span < 2 ^ bw) (hbw8 : bw ≤ 8) :
    3 ≤ bw ∧
    bw ≤ pow2Bw bw ∧
    4 ≤ pow2Bw bw ∧
    816 ≤ gaacBlkBits (pow2Bw bw) 16 32 ∧
    (1024 : Rat) / (gaacBlkBits (pow2Bw bw) 16 32 : Rat) ≤ (64 : Rat) / 51 ∧
    (64 : Rat) / 51 < (13 : Rat) / 10 ∧
    800 ≤ gaacBlkBits (pow2Bw bw) 16 16 ∧
    (1024 : Rat) / (gaacBlkBits (pow2Bw bw) 16 16 : Rat) ≤ (32 : Rat) / 25 ∧
    (32 : Rat) / 25 < (13 : Rat) / 10 := by
  have hbw3 : 3 ≤ bw := by
    by_cases h : 3 ≤ bw
    · exact h
    · exfalso
      have hle2 : bw ≤ 2 := by omega
      have hpow := nat_pow_two_mono hle2
      have h22 : 2 ^ 2 = 4 := by decide
      omega
  have hbw_le_p2 : bw ≤ pow2Bw bw := by
    unfold pow2Bw
    split <;> try omega
    split <;> try omega
    split <;> try omega
    split <;> omega
  have hpow2 : 4 ≤ pow2Bw bw := by
    unfold pow2Bw
    split <;> try omega
    split <;> try omega
    split <;> try omega
    split <;> omega
  have hB48 : 816 ≤ gaacBlkBits (pow2Bw bw) 16 32 := by unfold gaacBlkBits; omega
  have hB32 : 800 ≤ gaacBlkBits (pow2Bw bw) 16 16 := by unfold gaacBlkBits; omega
  have hR48 : (1024 : Rat) / (gaacBlkBits (pow2Bw bw) 16 32 : Rat) ≤ (64 : Rat) / 51 := by
    have hle := rat_div_le_div_left (N := (1024 : Rat)) (a := ((816 : Nat) : Rat))
      (b := (gaacBlkBits (pow2Bw bw) 16 32 : Rat)) (by grind) (by grind)
      (Rat.natCast_le_natCast.mpr hB48)
    have heq : (1024 : Rat) / ((816 : Nat) : Rat) = (64 : Rat) / 51 := by grind
    grind
  have hR32 : (1024 : Rat) / (gaacBlkBits (pow2Bw bw) 16 16 : Rat) ≤ (32 : Rat) / 25 := by
    have hle := rat_div_le_div_left (N := (1024 : Rat)) (a := ((800 : Nat) : Rat))
      (b := (gaacBlkBits (pow2Bw bw) 16 16 : Rat)) (by grind) (by grind)
      (Rat.natCast_le_natCast.mpr hB32)
    have heq : (1024 : Rat) / ((800 : Nat) : Rat) = (32 : Rat) / 25 := by grind
    grind
  exact ⟨hbw3, hbw_le_p2, hpow2, hB48, hR48, by grind, hB32, hR32, by grind⟩

/-! ## Section 2: `GAAC blk64` Exact Zero-Exponent Cliff & Critical Contamination Fraction -/

/-- Exact zero-exponent cliff for valid 8-bit BF16 exponents (`exps k < 256`, `bw ≤ 8`):
    if a 64-element block contains at least one exact zero/subnormal (`exp = 0`) and at least one
    normal value (`exp ≥ 120`), any lossless base+offset encoding forces `minE = 0`, `7 ≤ bw ≤ pow2Bw bw = 8`,
    and `B ≥ 1008` bits (`≤ 64/63 < 1.016x`); if any element has `exp ≥ 128` (`|x| ≥ 2.0`), then
    `bw = 8` and `B ≥ 1072 > 1024` (strict expansion, and `B ≥ 1036 > 1024` even at `12b` zero-offset). -/
theorem gaac_zero_exponent_cliff (exps : Fin 64 → Nat) (minE bw : Nat)
    (hbf16 : ∀ k : Fin 64, exps k < 256)
    (hbw8 : bw ≤ 8)
    (hvalid : ∀ k : Fin 64, minE ≤ exps k ∧ exps k - minE < 2 ^ bw)
    (hzero : ∃ i : Fin 64, exps i = 0)
    (hnorm : ∃ j : Fin 64, 120 ≤ exps j) :
    minE = 0 ∧
    7 ≤ bw ∧
    bw ≤ pow2Bw bw ∧
    pow2Bw bw = 8 ∧
    1008 ≤ gaacBlkBits bw 16 32 ∧
    (1024 : Rat) / (gaacBlkBits bw 16 32 : Rat) ≤ (64 : Rat) / 63 ∧
    ((∃ j : Fin 64, 128 ≤ exps j) →
      bw = 8 ∧ 1072 ≤ gaacBlkBits bw 16 32 ∧ 1036 ≤ gaacBlkBits bw 12 0) := by
  rcases hzero with ⟨i, hi⟩
  have _ : exps i < 256 := hbf16 i
  have hmin0 : minE = 0 := by
    have hvi := (hvalid i).1
    omega
  rcases hnorm with ⟨j, hj⟩
  have hfit120 : 120 < 2 ^ bw := by
    have hvj := (hvalid j).2
    omega
  have hbw7 : 7 ≤ bw := by
    by_cases h : 7 ≤ bw
    · exact h
    · exfalso
      have hle6 : bw ≤ 6 := by omega
      have hpow := nat_pow_two_mono hle6
      have h26 : 2 ^ 6 = 64 := by decide
      omega
  have hp8 : pow2Bw bw = 8 := by
    unfold pow2Bw
    split <;> try omega
    split <;> try omega
    split <;> try omega
    split <;> omega
  have hbw_le_p2 : bw ≤ pow2Bw bw := by rw [hp8]; exact hbw8
  have hB1008 : 1008 ≤ gaacBlkBits bw 16 32 := by unfold gaacBlkBits; omega
  have hR1008 : (1024 : Rat) / (gaacBlkBits bw 16 32 : Rat) ≤ (64 : Rat) / 63 := by
    have hle := rat_div_le_div_left (N := (1024 : Rat)) (a := ((1008 : Nat) : Rat))
      (b := (gaacBlkBits bw 16 32 : Rat)) (by grind) (by grind)
      (Rat.natCast_le_natCast.mpr hB1008)
    have heq : (1024 : Rat) / ((1008 : Nat) : Rat) = (64 : Rat) / 63 := by grind
    grind
  refine ⟨hmin0, hbw7, hbw_le_p2, hp8, hB1008, hR1008, ?_⟩
  intro h128
  rcases h128 with ⟨j2, hj2⟩
  have hfit128 : 128 < 2 ^ bw := by
    have hvj2 := (hvalid j2).2
    omega
  have hbw_ge8 : 8 ≤ bw := by
    by_cases h : 8 ≤ bw
    · exact h
    · exfalso
      have hle7 : bw ≤ 7 := by omega
      have hpow := nat_pow_two_mono hle7
      have h27 : 2 ^ 7 = 128 := by decide
      omega
  have hbw_eq8 : bw = 8 := by omega
  refine ⟨hbw_eq8, by unfold gaacBlkBits; omega, by unfold gaacBlkBits; omega⟩

private theorem bernoulli_sub_mul_le_one (n : Nat) (p : Rat) (hp1 : p < 1) :
    rpow (1 - p) n * (1 + (n : Rat) * p) ≤ 1 := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih =>
    rw [rpow_succ]
    have hsq : 0 ≤ p * p := sq_nonneg p
    have hk1 : (0 : Rat) ≤ ((k + 1 : Nat) : Rat) := rat_nonneg_of_nat (k + 1)
    have hdrop : 0 ≤ ((k + 1 : Nat) : Rat) * (p * p) := Rat.mul_nonneg hk1 hsq
    have hstep : (1 - p) * (1 + ((k + 1 : Nat) : Rat) * p) ≤ 1 + (k : Rat) * p := by
      have hid : (1 - p) * (1 + ((k + 1 : Nat) : Rat) * p) =
          (1 + (k : Rat) * p) - ((k + 1 : Nat) : Rat) * (p * p) := by grind
      grind
    have hmul := Rat.mul_le_mul_of_nonneg_left hstep (rpow_nonneg (by grind : 0 ≤ 1 - p) k)
    have hassoc : (1 - p) * rpow (1 - p) k * (1 + ((k + 1 : Nat) : Rat) * p) =
        rpow (1 - p) k * ((1 - p) * (1 + ((k + 1 : Nat) : Rat) * p)) := by grind
    rw [hassoc]
    grind

/-- Exact rational Bernoulli lower bound on block-contamination probability:
    for all `n : Nat` and `0 ≤ p < 1`, `(n * p) / (1 + n * p) ≤ 1 - (1 - p)^n`. -/
theorem one_sub_rpow_ge_bernoulli (n : Nat) (p : Rat) (hp0 : 0 ≤ p) (hp1 : p < 1) :
    ((n : Rat) * p) / (1 + (n : Rat) * p) ≤ 1 - rpow (1 - p) n := by
  have hnp_nn : 0 ≤ (n : Rat) * p := Rat.mul_nonneg (rat_nonneg_of_nat n) hp0
  have hden_pos : 0 < 1 + (n : Rat) * p := by grind
  have hden_ne : 1 + (n : Rat) * p ≠ 0 := rat_ne_zero_of_pos hden_pos
  have hbern := bernoulli_sub_mul_le_one n p hp1
  have hdiv : rpow (1 - p) n ≤ 1 / (1 + (n : Rat) * p) :=
    (rat_le_div_iff hden_pos).mpr hbern
  have hident : 1 - 1 / (1 + (n : Rat) * p) = ((n : Rat) * p) / (1 + (n : Rat) * p) := by
    have hmul : (1 - 1 / (1 + (n : Rat) * p)) * (1 + (n : Rat) * p) =
        (((n : Rat) * p) / (1 + (n : Rat) * p)) * (1 + (n : Rat) * p) := by
      rw [rat_div_mul_cancel hden_ne]
      have hL : (1 - 1 / (1 + (n : Rat) * p)) * (1 + (n : Rat) * p) =
          (1 + (n : Rat) * p) - (1 / (1 + (n : Rat) * p)) * (1 + (n : Rat) * p) := by grind
      rw [hL, rat_div_mul_cancel hden_ne]
      grind
    have h4 := congrArg (fun z => z * (1 + (n : Rat) * p)⁻¹) hmul
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hden_ne, Rat.mul_one] at h4
    grind
  grind

/-- Exact critical fraction `q*` of zero-contaminated blocks (with bitwidth `bwZero > bw0`) above
    which mixture compression drops strictly below `1.30x`, plus BOTH concrete `32b` superblock
    framing (`F = 32`, Qwen3.5-4B clean `bw0 = 367/100`) i.i.d. zero-placement regimes:
    - `bwZero = 8` (`∃ j, exp ≥ 128` per zero block): `q* = 179/5629 ≈ 3.18%`, killed for all `p ≥ 1/1600`;
    - `bwZero = 7` (`∃ j, exp ≥ 120` per zero block): `q* = 179/4329 ≈ 4.135%`, killed for all `p ≥ 1/1450`. -/
theorem gaac_zero_fraction_critical_threshold (F bw0 bwZero q : Rat)
    (hF : 0 ≤ F) (hbw0_lo : 0 ≤ bw0) (hbw0_hi : bw0 < bwZero) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    ((1024 : Rat) / (F + 512 + 64 * ((1 - q) * bw0 + q * bwZero)) < (13 : Rat) / 10 ↔
      ((10240 : Rat) - 13 * (F + 512 + 64 * bw0)) / (832 * (bwZero - bw0)) < q) ∧
    (∀ p : Rat, (1 : Rat) / 1600 ≤ p → p < 1 →
      (1024 : Rat) / (32 + 512 + 64 * ((1 - (1 - rpow (1 - p) 64)) * ((367 : Rat) / 100) +
        (1 - rpow (1 - p) 64) * 8)) < (13 : Rat) / 10) ∧
    (∀ p : Rat, (1 : Rat) / 1450 ≤ p → p < 1 →
      (1024 : Rat) / (32 + 512 + 64 * ((1 - (1 - rpow (1 - p) 64)) * ((367 : Rat) / 100) +
        (1 - rpow (1 - p) 64) * 7)) < (13 : Rat) / 10) := by
  have hbwZero_nn : 0 ≤ bwZero := by grind
  have hmix_nn : 0 ≤ (1 - q) * bw0 + q * bwZero := by
    have h1 := Rat.mul_nonneg (by grind : 0 ≤ 1 - q) hbw0_lo
    have h2 := Rat.mul_nonneg hq0 hbwZero_nn
    grind
  have hB_pos : 0 < F + 512 + 64 * ((1 - q) * bw0 + q * bwZero) := by grind
  have hden_pos : 0 < 832 * (bwZero - bw0) := by grind
  have hiff :
      ((1024 : Rat) / (F + 512 + 64 * ((1 - q) * bw0 + q * bwZero)) < (13 : Rat) / 10 ↔
        ((10240 : Rat) - 13 * (F + 512 + 64 * bw0)) / (832 * (bwZero - bw0)) < q) := by
    rw [rat_div_lt_iff hB_pos, rat_div_lt_iff hden_pos]
    constructor <;> intro h <;> grind
  refine ⟨hiff, ?_, ?_⟩
  · intro p hp_lo hp_hi
    have hp0 : 0 ≤ p := by grind
    let qp := 1 - rpow (1 - p) 64
    have hrp_nn : 0 ≤ rpow (1 - p) 64 := rpow_nonneg (by grind : 0 ≤ 1 - p) 64
    have hrp_le1 : rpow (1 - p) 64 ≤ 1 := rpow_le_one (by grind : 0 ≤ 1 - p) (by grind) 64
    have hqp0 : 0 ≤ qp := by grind
    have hB_pos_p : 0 < 32 + 512 + 64 * ((1 - qp) * ((367 : Rat) / 100) + qp * 8) := by
      have h1 := Rat.mul_nonneg (by grind : 0 ≤ 1 - qp) (by grind : (0 : Rat) ≤ 367 / 100)
      have h2 := Rat.mul_nonneg hqp0 (by grind : (0 : Rat) ≤ 8)
      grind
    have hbern := one_sub_rpow_ge_bernoulli 64 p hp0 hp_hi
    have h64p_den_pos : 0 < 1 + ((64 : Nat) : Rat) * p := by grind
    have hqstar_lt_bern :
        ((10240 : Rat) - 13 * (32 + 512 + 64 * ((367 : Rat) / 100))) /
          (832 * (8 - ((367 : Rat) / 100))) <
        (((64 : Nat) : Rat) * p) / (1 + ((64 : Nat) : Rat) * p) := by
      have hqval :
          ((10240 : Rat) - 13 * (32 + 512 + 64 * ((367 : Rat) / 100))) /
            (832 * (8 - ((367 : Rat) / 100))) = (179 : Rat) / 5629 := by grind
      rw [hqval, rat_lt_div_iff h64p_den_pos]
      grind
    have hqstar_lt_qp :
        ((10240 : Rat) - 13 * (32 + 512 + 64 * ((367 : Rat) / 100))) /
          (832 * (8 - ((367 : Rat) / 100))) < qp := by grind
    have hden367 : 0 < 832 * (8 - ((367 : Rat) / 100)) := by grind
    rw [rat_div_lt_iff hden367] at hqstar_lt_qp
    rw [rat_div_lt_iff hB_pos_p]
    grind
  · intro p hp_lo hp_hi
    have hp0 : 0 ≤ p := by grind
    let qp := 1 - rpow (1 - p) 64
    have hrp_nn : 0 ≤ rpow (1 - p) 64 := rpow_nonneg (by grind : 0 ≤ 1 - p) 64
    have hrp_le1 : rpow (1 - p) 64 ≤ 1 := rpow_le_one (by grind : 0 ≤ 1 - p) (by grind) 64
    have hqp0 : 0 ≤ qp := by grind
    have hB_pos_p : 0 < 32 + 512 + 64 * ((1 - qp) * ((367 : Rat) / 100) + qp * 7) := by
      have h1 := Rat.mul_nonneg (by grind : 0 ≤ 1 - qp) (by grind : (0 : Rat) ≤ 367 / 100)
      have h2 := Rat.mul_nonneg hqp0 (by grind : (0 : Rat) ≤ 7)
      grind
    have hbern := one_sub_rpow_ge_bernoulli 64 p hp0 hp_hi
    have h64p_den_pos : 0 < 1 + ((64 : Nat) : Rat) * p := by grind
    have hqstar_lt_bern :
        ((10240 : Rat) - 13 * (32 + 512 + 64 * ((367 : Rat) / 100))) /
          (832 * (7 - ((367 : Rat) / 100))) <
        (((64 : Nat) : Rat) * p) / (1 + ((64 : Nat) : Rat) * p) := by
      have hqval :
          ((10240 : Rat) - 13 * (32 + 512 + 64 * ((367 : Rat) / 100))) /
            (832 * (7 - ((367 : Rat) / 100))) = (179 : Rat) / 4329 := by grind
      rw [hqval, rat_lt_div_iff h64p_den_pos]
      grind
    have hqstar_lt_qp :
        ((10240 : Rat) - 13 * (32 + 512 + 64 * ((367 : Rat) / 100))) /
          (832 * (7 - ((367 : Rat) / 100))) < qp := by grind
    have hden367 : 0 < 832 * (7 - ((367 : Rat) / 100)) := by grind
    rw [rat_div_lt_iff hden367] at hqstar_lt_qp
    rw [rat_div_lt_iff hB_pos_p]
    grind

/-! ## Section 3: `SplitZip Top-16` vs `LoomKV v1` Storage Crossover -/

/-- Exact storage crossover: `SplitZip Top-16` uses fewer bytes/element than `LoomKV v1`
    if and only if `e7 - 3 * e16 > 1/8` (`top7_cov < 87.5%` when `e16 = 0`). -/
theorem splitzip_vs_loomkv_storage_crossover (e7 e16 : Rat) :
    (splitzipBytes e16 < loomBytes e7 ↔ e7 - 3 * e16 > (1 : Rat) / 8) ∧
    (splitzipBytes 0 < loomBytes e7 ↔ e7 > (1 : Rat) / 8) := by
  unfold splitzipBytes loomBytes
  constructor
  · constructor <;> intro h <;> grind
  · constructor <;> intro h <;> grind

/-- On narrow real KV slabs (Qwen3.5-4B & Gemma-4-E2B, where `0 ≤ e7 ≤ 6/100` and `0 ≤ e16`),
    `LoomKV v1` reads strictly fewer bytes and achieves a strictly higher compression ratio. -/
theorem loomkv_strictly_smaller_on_narrow_slabs (e7 e16 : Rat)
    (he7_0 : 0 ≤ e7) (he7_hi : e7 ≤ (6 : Rat) / 100) (he16_0 : 0 ≤ e16) :
    loomBytes e7 < splitzipBytes e16 ∧
    (2 : Rat) / splitzipBytes e16 < (2 : Rat) / loomBytes e7 := by
  have hlt : loomBytes e7 < splitzipBytes e16 := by unfold loomBytes splitzipBytes; grind
  have hloom_pos : 0 < loomBytes e7 := by unfold loomBytes; grind
  have hsz_pos : 0 < splitzipBytes e16 := by unfold splitzipBytes; grind
  refine ⟨hlt, ?_⟩
  rw [rat_div_lt_div_left_iff (by grind : (0 : Rat) < 2) hsz_pos hloom_pos]
  exact hlt

/-! ## Section 4: Pipelined NVMe E2E Dominance & Exact Converse -/

/-- Exact characterization of when codec 2 strictly beats codec 1 in pipelined E2E read+decode time. -/
theorem pipelined_strict_win_iff (N c1 c2 R_src R_dec1 R_dec2 : Rat)
    (hN : 0 < N) (hc1 : 0 < c1) (hc2 : 0 < c2)
    (hRsrc : 0 < R_src) (hRdec1 : 0 < R_dec1) (hRdec2 : 0 < R_dec2) :
    tPipe N c2 R_src R_dec2 < tPipe N c1 R_src R_dec1 ↔
      (c1 < c2 ∧ c1 * R_src < R_dec2) ∨ (R_dec1 < c2 * R_src ∧ R_dec1 < R_dec2) := by
  have hc1R : 0 < c1 * R_src := Rat.mul_pos hc1 hRsrc
  have hc2R : 0 < c2 * R_src := Rat.mul_pos hc2 hRsrc
  unfold tPipe
  rw [rmax_lt_iff, lt_rmax_iff, lt_rmax_iff]
  rw [rat_div_lt_div_left_iff hN hc2R hc1R,
      rat_div_lt_div_left_iff hN hc2R hRdec1,
      rat_div_lt_div_left_iff hN hRdec2 hc1R,
      rat_div_lt_div_left_iff hN hRdec2 hRdec1]
  have hc12 : c1 * R_src < c2 * R_src ↔ c1 < c2 := by
    constructor
    · intro h
      by_cases hlt : c1 < c2
      · exact hlt
      · exfalso
        have hle : c2 - c1 ≤ 0 := by grind
        have hnp : (c2 - c1) * R_src ≤ 0 := by
          have := Rat.mul_le_mul_of_nonneg_right hle (by grind : 0 ≤ R_src)
          grind
        grind
    · intro h
      have hp : 0 < (c2 - c1) * R_src := Rat.mul_pos (by grind) hRsrc
      grind
  rw [hc12]
  constructor
  · rintro ⟨h1 | h2, h3 | h4⟩
    · exact Or.inl ⟨h1, h3⟩
    · by_cases hcmp : c1 * R_src ≤ R_dec1
      · exact Or.inl ⟨h1, by grind⟩
      · exact Or.inr ⟨by
          have : c1 * R_src < c2 * R_src := hc12.mpr h1
          grind, h4⟩
    · by_cases hcmp : R_dec1 ≤ c1 * R_src
      · exact Or.inr ⟨h2, by grind⟩
      · exact Or.inl ⟨hc12.mp (by grind), h3⟩
    · exact Or.inr ⟨h2, h4⟩
  · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
    · exact ⟨Or.inl h1, Or.inl h2⟩
    · exact ⟨Or.inr h1, Or.inr h2⟩

/-- Pipelined NVMe E2E Dominance (Part A NVMe KILL on narrow slabs):
    if decoder 1 already outruns NVMe (`c1 * R_ssd ≤ R_dec1`) and codec 2 compresses strictly less
    (`c2 < c1`), then for ALL `R_dec2 > 0` (even arbitrarily fast CPU decode), codec 2 is strictly
    slower E2E (`tPipe 1 < tPipe 2`). -/
theorem pipelined_nvme_dominance (N c1 c2 R_ssd R_dec1 R_dec2 : Rat)
    (hN : 0 < N) (hc1 : 0 < c1) (hc2 : 0 < c2)
    (hRssd : 0 < R_ssd) (hRdec1 : 0 < R_dec1) (hRdec2 : 0 < R_dec2)
    (hFast1 : c1 * R_ssd ≤ R_dec1) (hRatio : c2 < c1) :
    tPipe N c1 R_ssd R_dec1 < tPipe N c2 R_ssd R_dec2 := by
  have _ : 0 < R_dec1 ∧ 0 < R_dec2 := ⟨hRdec1, hRdec2⟩
  have hc1R : 0 < c1 * R_ssd := Rat.mul_pos hc1 hRssd
  have hc2R : 0 < c2 * R_ssd := Rat.mul_pos hc2 hRssd
  have hio_lt : c2 * R_ssd < c1 * R_ssd := by
    have hp : 0 < (c1 - c2) * R_ssd := Rat.mul_pos (by grind) hRssd
    grind
  have h1 : N / R_dec1 ≤ N / (c1 * R_ssd) := rat_div_le_div_left (by grind) hc1R hFast1
  have h2 : N / (c1 * R_ssd) < N / (c2 * R_ssd) :=
    (rat_div_lt_div_left_iff hN hc1R hc2R).mpr hio_lt
  unfold tPipe
  rw [rmax_lt_iff, lt_rmax_iff, lt_rmax_iff]
  exact ⟨Or.inl h2, Or.inl (by grind)⟩

/-- Exact Converse (the two minimal winning regimes for `SplitZip Top-16`):
    (i) Broad-exponent slabs (`c1 < c2` and `c1 * R_src < R_dec2`);
    (ii) RAM / 1T-CPU-bound regime (`R_dec1 < R_dec2` and `R_dec1 < c2 * R_src`). -/
theorem pipelined_nvme_converse (N c1 c2 R_src R_dec1 R_dec2 : Rat)
    (hN : 0 < N) (hc1 : 0 < c1) (hc2 : 0 < c2)
    (hRsrc : 0 < R_src) (hRdec1 : 0 < R_dec1) (hRdec2 : 0 < R_dec2) :
    ((c1 < c2 ∧ c1 * R_src < R_dec2) →
      tPipe N c2 R_src R_dec2 < tPipe N c1 R_src R_dec1) ∧
    ((R_dec1 < R_dec2 ∧ R_dec1 < c2 * R_src) →
      tPipe N c2 R_src R_dec2 < tPipe N c1 R_src R_dec1) := by
  have hiff := pipelined_strict_win_iff N c1 c2 R_src R_dec1 R_dec2 hN hc1 hc2 hRsrc hRdec1 hRdec2
  constructor
  · intro h; exact hiff.mpr (Or.inl h)
  · rintro ⟨h2, h3⟩; exact hiff.mpr (Or.inr ⟨h3, h2⟩)

/-- Concrete real M5 NVMe (`4.1 GB/s`) operating point on Qwen3.5-4B K slabs
    (`LoomKV v1`: `c1 = 1.414`, `R_dec1 = 6.15 GB/s` 1T; `SplitZip Top-16`: `c2 = 1.332`, `R_dec2 = 30.31 GB/s` 1T):
    `SplitZip Top-16` is strictly slower E2E and exceeds the `1.02x` E2E reload regression kill gate. -/
theorem pipelined_nvme_qwen35_real_kill (N : Rat) (hN : 0 < N) :
    tPipe N ((1414 : Rat) / 1000) ((41 : Rat) / 10) ((615 : Rat) / 100) <
      tPipe N ((1332 : Rat) / 1000) ((41 : Rat) / 10) ((3031 : Rat) / 100) ∧
    ((102 : Rat) / 100) * tPipe N ((1414 : Rat) / 1000) ((41 : Rat) / 10) ((615 : Rat) / 100) <
      tPipe N ((1332 : Rat) / 1000) ((41 : Rat) / 10) ((3031 : Rat) / 100) := by
  have hdom := pipelined_nvme_dominance N
    ((1414 : Rat) / 1000) ((1332 : Rat) / 1000) ((41 : Rat) / 10)
    ((615 : Rat) / 100) ((3031 : Rat) / 100)
    hN (by grind) (by grind) (by grind) (by grind) (by grind) (by grind) (by grind)
  refine ⟨hdom, ?_⟩
  have h1_io_le : N / ((615 : Rat) / 100) ≤ N / (((1414 : Rat) / 1000) * ((41 : Rat) / 10)) :=
    rat_div_le_div_left (by grind) (by grind) (by grind)
  have h2_io_le : N / ((3031 : Rat) / 100) ≤ N / (((1332 : Rat) / 1000) * ((41 : Rat) / 10)) :=
    rat_div_le_div_left (by grind) (by grind) (by grind)
  have ht1 : tPipe N ((1414 : Rat) / 1000) ((41 : Rat) / 10) ((615 : Rat) / 100) =
      N / (((1414 : Rat) / 1000) * ((41 : Rat) / 10)) := by
    unfold tPipe rmax
    split
    · grind
    · rfl
  have ht2 : tPipe N ((1332 : Rat) / 1000) ((41 : Rat) / 10) ((3031 : Rat) / 100) =
      N / (((1332 : Rat) / 1000) * ((41 : Rat) / 10)) := by
    unfold tPipe rmax
    split
    · grind
    · rfl
  rw [ht1, ht2]
  have hLHS : ((102 : Rat) / 100) * (N / (((1414 : Rat) / 1000) * ((41 : Rat) / 10))) =
      N * (((102 : Rat) / 100) / (((1414 : Rat) / 1000) * ((41 : Rat) / 10))) := by
    rw [Rat.div_def, Rat.div_def]; grind
  have hRHS : N / (((1332 : Rat) / 1000) * ((41 : Rat) / 10)) =
      N * (1 / (((1332 : Rat) / 1000) * ((41 : Rat) / 10))) := by
    rw [Rat.div_def, Rat.div_def]; grind
  rw [hLHS, hRHS]
  have hcoef : ((102 : Rat) / 100) / (((1414 : Rat) / 1000) * ((41 : Rat) / 10)) <
      1 / (((1332 : Rat) / 1000) * ((41 : Rat) / 10)) := by grind
  have hdiff := Rat.mul_pos hN (by grind :
      0 < 1 / (((1332 : Rat) / 1000) * ((41 : Rat) / 10)) -
          ((102 : Rat) / 100) / (((1414 : Rat) / 1000) * ((41 : Rat) / 10)))
  grind
