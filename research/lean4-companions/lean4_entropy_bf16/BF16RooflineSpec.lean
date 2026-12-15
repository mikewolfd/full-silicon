import Init.Data.Rat

/-!
# Frozen Specification: Package 2 (`fs-ppfk` & `fs-8mfo`)
# GAAC blk64 Framed Bit-Budget / Zero-Exponent Cliff & SplitZip Top-16 vs LoomKV v1 Pipelined NVMe Dominance

Pure-kernel Lean 4.36 specification (`Init.Data.Rat` only, zero Mathlib).
Matches `BF16RooflineProofs.lean` declaration-for-declaration up to `:=`.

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

/-! ### Theorem 1: `GAAC blk64` Framed Bit-Budget & `1.30x` Kill Gate -/

/-- Exact rational criterion: compression ratio `1024 / B ≥ 13/10` iff `13 * B ≤ 10240`. -/
theorem gaac_ratio_ge_1p30_iff (B : Rat) (hB : 0 < B) :
    ((13 : Rat) / 10 ≤ (1024 : Rat) / B ↔ 13 * B ≤ 10240) := by
  sorry

/-- Exact integer block-bit ceiling for `1.30x`: `1024 / B ≥ 13/10 ↔ B ≤ 787` for `B > 0`. -/
theorem gaac_nat_blk_bits_le_787_iff (B : Nat) (hB : 0 < B) :
    ((13 : Rat) / 10 ≤ (1024 : Rat) / (B : Rat) ↔ B ≤ 787) := by
  sorry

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
  sorry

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
  sorry

/-! ### Theorem 2: `GAAC blk64` Exact Zero-Exponent Cliff & Critical Contamination Fraction -/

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
  sorry

/-- Exact rational Bernoulli lower bound on i.i.d. block-contamination probability:
    for all `n : Nat` and `0 ≤ p < 1`, `(n * p) / (1 + n * p) ≤ 1 - (1 - p)^n`. -/
theorem one_sub_rpow_ge_bernoulli (n : Nat) (p : Rat) (hp0 : 0 ≤ p) (hp1 : p < 1) :
    ((n : Rat) * p) / (1 + (n : Rat) * p) ≤ 1 - rpow (1 - p) n := by
  sorry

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
  sorry

/-! ### Theorem 3: `SplitZip Top-16` vs `LoomKV v1` Storage Crossover -/

/-- Exact storage crossover: `SplitZip Top-16` uses fewer bytes/element than `LoomKV v1`
    if and only if `e7 - 3 * e16 > 1/8` (`top7_cov < 87.5%` when `e16 = 0`). -/
theorem splitzip_vs_loomkv_storage_crossover (e7 e16 : Rat) :
    (splitzipBytes e16 < loomBytes e7 ↔ e7 - 3 * e16 > (1 : Rat) / 8) ∧
    (splitzipBytes 0 < loomBytes e7 ↔ e7 > (1 : Rat) / 8) := by
  sorry

/-- On narrow real KV slabs (Qwen3.5-4B & Gemma-4-E2B, where `0 ≤ e7 ≤ 6/100` and `0 ≤ e16`),
    `LoomKV v1` reads strictly fewer bytes and achieves a strictly higher compression ratio. -/
theorem loomkv_strictly_smaller_on_narrow_slabs (e7 e16 : Rat)
    (he7_0 : 0 ≤ e7) (he7_hi : e7 ≤ (6 : Rat) / 100) (he16_0 : 0 ≤ e16) :
    loomBytes e7 < splitzipBytes e16 ∧
    (2 : Rat) / splitzipBytes e16 < (2 : Rat) / loomBytes e7 := by
  sorry

/-! ### Theorem 4: Pipelined NVMe E2E Dominance & Exact Converse -/

/-- Exact characterization of when codec 2 strictly beats codec 1 in steady-state pipelined E2E wall time. -/
theorem pipelined_strict_win_iff (N c1 c2 R_src R_dec1 R_dec2 : Rat)
    (hN : 0 < N) (hc1 : 0 < c1) (hc2 : 0 < c2)
    (hRsrc : 0 < R_src) (hRdec1 : 0 < R_dec1) (hRdec2 : 0 < R_dec2) :
    tPipe N c2 R_src R_dec2 < tPipe N c1 R_src R_dec1 ↔
      (c1 < c2 ∧ c1 * R_src < R_dec2) ∨ (R_dec1 < c2 * R_src ∧ R_dec1 < R_dec2) := by
  sorry

/-- Pipelined NVMe E2E Dominance (Part A NVMe KILL on narrow slabs):
    if decoder 1 already outruns NVMe (`c1 * R_ssd ≤ R_dec1`) and codec 2 compresses strictly less
    (`c2 < c1`), then for ALL `R_dec2 > 0` (even arbitrarily fast CPU decode), codec 2 is strictly
    slower E2E (`tPipe 1 < tPipe 2`). -/
theorem pipelined_nvme_dominance (N c1 c2 R_ssd R_dec1 R_dec2 : Rat)
    (hN : 0 < N) (hc1 : 0 < c1) (hc2 : 0 < c2)
    (hRssd : 0 < R_ssd) (hRdec1 : 0 < R_dec1) (hRdec2 : 0 < R_dec2)
    (hFast1 : c1 * R_ssd ≤ R_dec1) (hRatio : c2 < c1) :
    tPipe N c1 R_ssd R_dec1 < tPipe N c2 R_ssd R_dec2 := by
  sorry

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
  sorry

/-- Concrete real M5 NVMe (`4.1 GB/s`) operating point on Qwen3.5-4B K slabs
    (`LoomKV v1`: `c1 = 1.414`, `R_dec1 = 6.15 GB/s` 1T; `SplitZip Top-16`: `c2 = 1.332`, `R_dec2 = 30.31 GB/s` 1T):
    `SplitZip Top-16` is strictly slower E2E and exceeds the `1.02x` E2E reload regression kill gate. -/
theorem pipelined_nvme_qwen35_real_kill (N : Rat) (hN : 0 < N) :
    tPipe N ((1414 : Rat) / 1000) ((41 : Rat) / 10) ((615 : Rat) / 100) <
      tPipe N ((1332 : Rat) / 1000) ((41 : Rat) / 10) ((3031 : Rat) / 100) ∧
    ((102 : Rat) / 100) * tPipe N ((1414 : Rat) / 1000) ((41 : Rat) / 10) ((615 : Rat) / 100) <
      tPipe N ((1332 : Rat) / 1000) ((41 : Rat) / 10) ((3031 : Rat) / 100) := by
  sorry
