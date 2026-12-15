import XORTrellisDefs

/-!
# XORTrellisSpec
Frozen challenge theorem signatures for Flagship `XOR-Trellis` (`fs-nf8i`):
  - Part 1: Finite-block causal & cyclic rate-1/1 convolutional filter bijectivity and zero
            coding gain, standalone `8×` state-count arithmetic, cyclic obstructions (`N = 3`
            witness for `1 + X + X^2`), hex mask identities, `256/256` occupancy, and wire rates.
  - Part 2: Universal rational lane-cycle roofline & scale invariance, evaluated on external
            Apple Silicon `M = 1` (`XOR-Trellis` vs. `CPTC-63`) and high-`ℓ_max` GPU constants.
  - Part 3: Two-level `FP16 + UFP8_E4M4` scale overhead reduction (`8/g - 16/K`, `-0.125 bpw`
            asymptotic on `g = 64`) and single-binade `[1, 2]` vs. `{1, 2}` precision separation.

See `README.md` for the explicit Formalization Scope Card (proved vs. external assumptions).
100% Pure-`Init` (`Init.Data.Rat` only — ZERO Mathlib).
Matches `XORTrellisProofs.lean` declaration-for-declaration up to `:=`.
-/

namespace XORTrellis

/-! ## Part 1: Rate-1/1 Convolutional Filter Bijectivity, Zero Gain, & Production Masks -/

/-- **Theorem 1 (Causal Rate-1/1 Bijection over `F_2^N`):**
    For every block length `N`, memory `m`, tap polynomial with `taps 0 = true`, and fixed
    initial boundary state `init : Fin m → Bool`, `causalFilter taps init` and
    `causalInv taps init` are exact two-sided inverses on `Fin N → Bool`. -/
theorem causal_rate11_filter_bijection_F2N
    {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = true) :
    (∀ (x : Fin N → Bool) (t : Fin N),
      causalInv taps init (causalFilter taps init x) t = x t) ∧
    (∀ (y : Fin N → Bool) (t : Fin N),
      causalFilter taps init (causalInv taps init y) t = y t) := by sorry

/-- **Theorem 2 (Causal Rate-1/1 Zero Coding Gain & `8×` State-Count Arithmetic Identity):**
    For any block length `N`, memory `m`, unit-leading causal filter (`taps 0 = true`), boundary
    state `init`, objective `J : (Fin N → Bool) → β → Rat`, and unconstrained `s_c01 : Nat`:
      (i) exact and sublevel attainability sets of `J (causalFilter taps init x) c` and `J x c`
          are identical (zero coding gain over uncoded `x`);
      (ii) standalone `Nat` arithmetic `2 ^ (s_c01 + 3) = 8 * 2 ^ s_c01` and
           `s_c01 + 3 = 10 → 2 ^ s_c01 = 128 ∧ 8 * 2 ^ s_c01 = 1024`.
    *Scope:* Clause (ii) proves only power-of-two arithmetic (motivated by folding a 3-bit MSB
    state into a `10`-bit budget); no Viterbi trellis or joint state-space product linked to `m`
    is formalized in Lean. -/
theorem causal_rate11_zero_coding_gain_and_8x_state_waste
    {N m : Nat} {β : Type} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = true)
    (J : (Fin N → Bool) → β → Rat)
    (s_c01 : Nat) :
    (∀ r : Rat,
      (∃ (x : Fin N → Bool) (c : β), J (causalFilter taps init x) c = r) ↔
      (∃ (x : Fin N → Bool) (c : β), J x c = r)) ∧
    (∀ r : Rat,
      (∃ (x : Fin N → Bool) (c : β), J (causalFilter taps init x) c ≤ r) ↔
      (∃ (x : Fin N → Bool) (c : β), J x c ≤ r)) ∧
    2 ^ (s_c01 + 3) = 8 * 2 ^ s_c01 ∧
    (s_c01 + 3 = 10 → 2 ^ s_c01 = 128 ∧ 8 * 2 ^ s_c01 = 1024) := by sorry

/-- **Theorem 3 (Negative Control — Delayed Filter `taps 0 = false` Fails Injectivity):**
    When `taps 0 = false` and `N = k + 1 ≥ 1`, flipping the final input bit `x (N - 1)` leaves
    the causal filter output completely unchanged, proving `taps 0 = true` is strictly required. -/
theorem causal_delayed_filter_negctrl
    {k m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = false) :
    let N := k + 1
    let x0 : Fin N → Bool := fun _ => false
    let x1 : Fin N → Bool := fun i => decide (i.val = k)
    x0 ≠ x1 ∧
    (∀ t : Fin N, causalFilter taps init x0 t = causalFilter taps init x1 t) := by sorry

/-- **Theorem 4 (Cyclic Boundary Obstruction — Even-Weight Taps Collapse `1^N` to `0^N`):**
    For every block length `N ≥ 1` and every cyclic FIR filter over `F_2^N` whose tap vector
    has even Hamming weight (`xorFin taps = false`), the all-ones vector and all-zeros vector
    map identically to `0^N`, breaking rate-1/1 injectivity. -/
theorem cyclic_even_weight_obstruction
    {N L : Nat} (hN : 0 < N) (taps : Fin L → Bool)
    (heven : xorFin taps = false) :
    let x0 : Fin N → Bool := fun _ => false
    let x1 : Fin N → Bool := fun _ => true
    x0 ≠ x1 ∧
    (∀ t : Fin N, cyclicFilter hN taps x0 t = false) ∧
    (∀ t : Fin N, cyclicFilter hN taps x1 t = false) ∧
    (∀ t : Fin N, cyclicFilter hN taps x0 t = cyclicFilter hN taps x1 t) := by sorry

/-- **Theorem 5 (Cyclic `1 + X + X^2` Exact Inverse & Zero Gain on Every `N = 3q + 2`, incl. `N = 128`):**
    For every `N = 3q + 2` (specializing at `q = 42` to `xort3_g128`'s `N = 128`), the cyclic
    filter `p(X) = 1 + X + X^2` has exact closed-form two-sided inverse `cyclicInv3q2 q` and
    identical attainability (zero coding gain) for every objective `J`. *Scope:* Proves the
    `N = 3q + 2` residue class only; `N = 3q + 1` is not formalized here. -/
theorem cyclic_1_x_x2_bijection_and_zero_gain_for_3q_plus_2
    {β : Type} (q : Nat)
    (J : (Fin (3 * q + 2) → Bool) → β → Rat) :
    (∀ (x : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)),
      cyclicInv3q2 q (cyclicFilter1XX2 (by omega) x) t = x t) ∧
    (∀ (y : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)),
      cyclicFilter1XX2 (by omega) (cyclicInv3q2 q y) t = y t) ∧
    (∀ r : Rat,
      (∃ (x : Fin (3 * q + 2) → Bool) (c : β),
        J (cyclicFilter1XX2 (by omega) x) c = r) ↔
      (∃ (x : Fin (3 * q + 2) → Bool) (c : β), J x c = r)) ∧
    3 * 42 + 2 = 128 := by sorry

/-- **Theorem 6 (Negative Control — Concrete `N = 3` Non-Injectivity Witness for Cyclic `1 + X + X^2`):**
    At `N = 3`, `cyclicFilter1XX2` maps `(true, true, false)` and `(false, false, false)` both
    to `(false, false, false)`. *Scope:* Concrete `N = 3` witness; general `3 ∣ N` is not formalized. -/
theorem cyclic_1_x_x2_div3_negctrl :
    let x0 : Fin 3 → Bool := fun _ => false
    let x1 : Fin 3 → Bool := fun i => decide (i.val < 2)
    x0 ≠ x1 ∧
    (∀ t : Fin 3, cyclicFilter1XX2 (by omega) x0 t = false) ∧
    (∀ t : Fin 3, cyclicFilter1XX2 (by omega) x1 t = false) := by sorry

/-- **Theorem 7 (Live `xort_g128` & `xort3_g128` Mask Identities, `256/256` Occupancy & Wire Rates):**
    Certifies via pure kernel reduction and algebraic proof (zero `native_decide`):
      (i) five `xort_g128` hex shift/XOR mask identities (`L ∈ {16, 14, 12}`) matching `MASKS_BY_L`
          in `packages/fast-shared/src/fast_shared/xor_trellis_metal.py:82-86`;
      (ii) `xort3_g128` `ub2_L12` (`4,096` transitions) exact uniform `256/256` occupancy across
           all `16` cosets (`countCoset`) and `32` `PAL32_SP` levels (`countPal`, `xort3_metal.py`);
      (iii) wire-rate fractions `36 B / 128w = 9/4` and `52 B / 128w = 13/4` bpw.
    *Scope:* No bit-sliced decoder circuit or `9/16`/`3/8` bit-op/w count is formalized here. -/
theorem xort_production_masks_and_ub2_uniform_occupancy :
    (0x2112 = (0x1089 <<< 1)) ∧
    (0x0112 = (0x0089 <<< 1)) ∧
    (0x0A24 = ((0x0089 <<< 2) ^^^ 0x0800)) ∧
    (0x0246 = (0x0123 <<< 1)) ∧
    (0x0292 = (0x0149 <<< 1)) ∧
    (∀ c : Fin 16, countCoset c.val 4096 = 256) ∧
    (∀ idx : Fin 32, countPal idx.val 4096 = 256) ∧
    (((36 * 8 : Nat) : Rat) / 128 = (9 : Rat) / 4) ∧
    (((52 * 8 : Nat) : Rat) / 128 = (13 : Rat) / 4) := by sorry

/-! ## Part 2: Apple Silicon `M = 1` Zero-IMUL Lane-Cycle Roofline Separation -/

/-- **Theorem 8 (Universal DRAM-Hidden Lane-Cycle Ceiling & Core/BW Scale Invariance):**
    For any positive hardware parameters `(lanes, freq, B_dram, bpw, ell)`:
      (i) ALU saturates DRAM (`aluWeightRate ≥ dramReqWeightRate`) iff `ell ≤ ellMax`;
      (ii) when `ell ≤ ellMax`, `effBandwidth = B_dram`;
      (iii) when `ell > ellMax`, `effBandwidth = aluBandwidth < B_dram` with exact bottleneck
            ratio `effBandwidth / B_dram = ellMax / ell < 1`;
      (iv) scaling `lanes` and `B_dram` together by any `k > 0` leaves `ellMax` invariant. -/
theorem dram_hidden_lane_cycle_ceiling_iff
    (lanes freq B_dram bpw ell k : Rat)
    (hL : 0 < lanes) (hF : 0 < freq) (hB : 0 < B_dram)
    (hb : 0 < bpw) (he : 0 < ell) (hk : 0 < k) :
    (dramReqWeightRate B_dram bpw ≤ aluWeightRate lanes freq ell ↔
      ell ≤ ellMax lanes freq B_dram bpw) ∧
    (ell ≤ ellMax lanes freq B_dram bpw →
      effBandwidth lanes freq B_dram bpw ell = B_dram) ∧
    (ellMax lanes freq B_dram bpw < ell →
      effBandwidth lanes freq B_dram bpw ell = aluBandwidth lanes freq bpw ell ∧
      effBandwidth lanes freq B_dram bpw ell < B_dram ∧
      effBandwidth lanes freq B_dram bpw ell / B_dram =
        ellMax lanes freq B_dram bpw / ell ∧
      ellMax lanes freq B_dram bpw / ell < 1) ∧
    ellMax (k * lanes) freq (k * B_dram) bpw = ellMax lanes freq B_dram bpw := by sorry

/-- **Theorem 9 (Parameterized Apple Silicon `M = 1` `XOR-Trellis` vs. `CPTC-63` Roofline Evaluation):**
    Evaluates Theorem 8's rational model on parameterized Base M5 constants (`1,280` lanes @
    `1.62 GHz`, `120 GB/s`, `9/4 bpw`) and proportional scalings `(k * lanes, k * B_dram)` (`k > 0`):
      (i) `dramReqWeightRate = 1280/3` Gw/s and `ℓ_max = 243/50 = 4.86 lc/w` (invariant in `k`);
      (ii) ratios `ℓ_max / (9/16) = 216/25` (`8.64×`), `ℓ_max / (3/8) = 324/25` (`12.96×`), and
           `effBandwidth(..., 7/2) = 120 GB/s`;
      (iii) `pipeBandwidth 95 (9/4) = 855/32 < 31` (`4× < 120`, modeling `simd_shuffle`);
      (iv) `pipeBandwidth 207.8 = 9351/160` and `pipeBandwidth 246 = 1107/16 < 105` (shortfalls
           `> 1.73×` and `> 2.05×`, modeling `CPTC-63` `2×16b IMUL`).
    *Scope:* Hardware specs (`1280`, `1.62`, `120`), decoder op/lc inputs (`9/16`, `3/8`, `7/2`),
    pipe caps (`95`, `207.8`, `246` Gw/s), and constant `lanes/B_dram` + `freq` SKU scaling are
    external empirical inputs, not Lean-proved Metal ISA or hardware properties. -/
theorem apple_silicon_m1_xort_vs_cptc_roofline_separation (k : Rat) (hk : 0 < k) :
    let lanes : Rat := 1280
    let freq : Rat := (162 : Rat) / 100
    let B_dram : Rat := 120
    let bpw : Rat := (9 : Rat) / 4
    let lmax := ellMax lanes freq B_dram bpw
    dramReqWeightRate B_dram bpw = (1280 : Rat) / 3 ∧
    lmax = (243 : Rat) / 50 ∧
    ellMax (k * lanes) freq (k * B_dram) bpw = (243 : Rat) / 50 ∧
    lmax / ((9 : Rat) / 16) = (216 : Rat) / 25 ∧
    lmax / ((3 : Rat) / 8) = (324 : Rat) / 25 ∧
    effBandwidth lanes freq B_dram bpw ((7 : Rat) / 2) = 120 ∧
    pipeBandwidth 95 bpw = (855 : Rat) / 32 ∧
    pipeBandwidth 95 bpw < 31 ∧
    4 * pipeBandwidth 95 bpw < B_dram ∧
    pipeBandwidth ((2078 : Rat) / 10) bpw = (9351 : Rat) / 160 ∧
    pipeBandwidth 246 bpw = (1107 : Rat) / 16 ∧
    pipeBandwidth 246 bpw < 105 ∧
    (173 : Rat) / 100 < dramReqWeightRate B_dram bpw / 246 ∧
    (205 : Rat) / 100 < dramReqWeightRate B_dram bpw / ((2078 : Rat) / 10) := by sorry

/-- **Theorem 10 (Negative Control — High-Compute-to-BW Parameter Regime Evaluation):**
    Evaluates Theorem 8 at `(16,384 lanes, 2.5 GHz, 810 GB/s, 9/4 bpw, 10 lc/w)`: `ℓ_max = 128/9`,
    `10 ≤ ℓ_max`, and `effBandwidth = 810`. *Scope:* Illustrative constants; ISA scheduling external. -/
theorem nvidia_high_lc_regime_negctrl :
    let lanes : Rat := 16384
    let freq : Rat := (5 : Rat) / 2
    let B_dram : Rat := 810
    let bpw : Rat := (9 : Rat) / 4
    ellMax lanes freq B_dram bpw = (128 : Rat) / 9 ∧
    (10 : Rat) ≤ ellMax lanes freq B_dram bpw ∧
    effBandwidth lanes freq B_dram bpw 10 = 810 := by sorry

/-! ## Part 3: Two-Level `FP16 Row Super-Scale + UFP8_E4M4 Block Scale` Companion Bounds -/

/-- **Theorem 11 (Exact Two-Level `FP16 + UFP8_E4M4` Scale Overhead Reduction & Negative Controls):**
    Replacing per-block `FP16` scales (`16/g bpw`) with `FP16` row super-scale + `UFP8_E4M4`
    block scale (`16/K + 8/g bpw`) yields exact net savings `8/g - 16/K`, strictly positive iff
    `K > 2g`. On `g = 64`: asymptotic savings is `1/8 = 0.125 bpw`; for every `K ≥ 2048` net
    savings lies in `[15/128, 1/8)` (`19/160` at `K = 2560`, `43/360` at `K = 2880`); and at
    `K = 128 = 2g` savings is `0` (`K < 128` regresses). -/
theorem two_level_ufp8_scale_overhead_exact
    (g K : Rat) (hg : 0 < g) (hK : 0 < K) :
    scaleOverhead1 16 g - scaleOverhead2 16 8 g K = 8 / g - 16 / K ∧
    (0 < scaleOverhead1 16 g - scaleOverhead2 16 8 g K ↔ 2 * g < K) ∧
    scaleOverhead1 16 64 - scaleOverhead1 8 64 = (1 : Rat) / 8 ∧
    (2048 ≤ K →
      (15 : Rat) / 128 ≤ scaleOverhead1 16 64 - scaleOverhead2 16 8 64 K ∧
      scaleOverhead1 16 64 - scaleOverhead2 16 8 64 K < (1 : Rat) / 8) ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 2560 = (19 : Rat) / 160 ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 2880 = (43 : Rat) / 360 ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 128 = 0 ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 64 < 0 := by sorry

/-- **Theorem 12 (Single-Binade `UFP8_E4M4` vs. `{1, 2}` `E8M0` Relative Precision Separation):**
    For any `m : Nat` and `x ∈ [ufp8Grid m, ufp8Grid (m + 1)]` (covering the normal binade `[1, 2]`
    for `m < 16`), one endpoint achieves `|x - q| / x ≤ 1/32` (conservative vs. exact `1/33`), while
    `x = 3/2` against `{1, 2}` has exact error `1/3` on both endpoints (ratio `32/3`). *Scope:*
    Exponent range, subnormals, clamping, and universal `2^k` (`k : Int`) E8M0 lie outside Lean. -/
theorem ufp8_e4m4_vs_e8m0_relative_error_separation
    (m : Nat) (x : Rat)
    (hlo : ufp8Grid m ≤ x) (hhi : x ≤ ufp8Grid (m + 1)) :
    (∃ q : Rat, (q = ufp8Grid m ∨ q = ufp8Grid (m + 1)) ∧
      rabs (x - q) / x ≤ (1 : Rat) / 32) ∧
    rabs ((3 : Rat) / 2 - 1) / ((3 : Rat) / 2) = (1 : Rat) / 3 ∧
    rabs ((3 : Rat) / 2 - 2) / ((3 : Rat) / 2) = (1 : Rat) / 3 ∧
    ((1 : Rat) / 3) / ((1 : Rat) / 32) = (32 : Rat) / 3 := by sorry

end XORTrellis
