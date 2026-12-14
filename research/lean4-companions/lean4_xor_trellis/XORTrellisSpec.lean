import XORTrellisDefs

/-!
# XORTrellisSpec
Frozen challenge theorem signatures for Flagship `XOR-Trellis` (`fs-nf8i`):
  - Part 1: Finite-block causal & cyclic rate-1/1 convolutional filter bijectivity,
            zero coding gain, exact `8×` Viterbi state waste (`ub2_L12`), cyclic boundary
            obstructions, and exact production mask / `256/256` occupancy certificates.
  - Part 2: Apple Silicon `M = 1` zero-IMUL lane-cycle roofline separation (`XOR-Trellis` vs.
            `CPTC-63` `simd_shuffle` / `2×16b IMUL`), core/BW scale invariance, and high-`ℓ_max`
            NVIDIA negative control.
  - Part 3: Companion two-level `FP16 Row Super-Scale + UFP8_E4M4 Block Scale` overhead
            reduction (`-0.125 bpw` on `g = 64`) and `1/32` vs. `1/3` relative precision bound.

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

/-- **Theorem 2 (Ungerboeck Decoupled-MSB Zero Coding Gain & Exact `8×` State Waste):**
    For any finite block length `N`, any unit-leading causal rate-1/1 filter (`taps 0 = true`)
    on the decoupled MSB plane `b2` with any boundary state `init`, and any product-codebook
    distortion `J : (Fin N → Bool) → β → Rat`:
      (i) exact and sublevel distortion attainability sets are identical to uncoded `b2`
          (zero coding gain);
      (ii) absorbing `m_b2 = 3` MSB memory bits (`bnd_b2[2:0]`) into a joint Viterbi trellis
           multiplies total state count by exact `8×` (`2^(s_c01 + 3) = 8 * 2^s_c01`), and
           under a fixed `10`-bit state budget (`S = 10`, `1,024` states) shrinks coded `c01`
           states `8×` (`1,024 → 128`). -/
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
    For every block length `N = 3q + 2` (specializing at `q = 42` to `xort3_g128`'s `N = 128`),
    the cyclic rate-1/1 filter `p(X) = 1 + X + X^2` has exact closed-form two-sided inverse
    `cyclicInv3q2 q` and yields identical distortion attainability (zero coding gain) for every
    product-codebook objective `J`. -/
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

/-- **Theorem 6 (Negative Control — Cyclic `1 + X + X^2` Fails Injectivity When `3 ∣ N`):**
    At `N = 3`, `cyclicFilter1XX2` maps `(true, true, false)` and `(false, false, false)`
    both to `(false, false, false)`, showing the boundary condition `3 ∤ N` is sharp. -/
theorem cyclic_1_x_x2_div3_negctrl :
    let x0 : Fin 3 → Bool := fun _ => false
    let x1 : Fin 3 → Bool := fun i => decide (i.val < 2)
    x0 ≠ x1 ∧
    (∀ t : Fin 3, cyclicFilter1XX2 (by omega) x0 t = false) ∧
    (∀ t : Fin 3, cyclicFilter1XX2 (by omega) x1 t = false) := by sorry

/-- **Theorem 7 (Live `xort_g128` & `xort3_g128` Production Mask Identities, `256/256` Occupancy & ABI Rates):**
    Certifies via pure kernel reduction (zero `native_decide`):
      (i) `xort_g128` bit-slice mask identities at `L = 16`, `L = 14` (`9` ops / `16` w = `9/16`
          = `0.5625` bit-ops/w), and `L = 12` (`6` ops / `16` w = `3/8` = `0.375` bit-ops/w);
      (ii) `xort3_g128` `ub2_L12` (`L_c01 = 12`, `4,096` transitions) exact uniform `256/256`
           occupancy across all `16` cosets and all `32` Ungerboeck `PAL32_SP` levels;
      (iii) exact wire rates `36 B / 128w = 9/4 bpw` (`xort_g128`) and `52 B / 128w = 13/4 bpw`
            (`xort3_g128`). -/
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

/-- **Theorem 9 (Apple Silicon `M = 1` `XOR-Trellis` vs. `CPTC-63` Roofline Separation):**
    At Base M5 (`Apple10`: `1,280` ALU lanes @ `1.62 GHz`, `120 GB/s` DRAM, `2.25 bpw`) and
    every proportional Apple Silicon SKU (`k > 0`, e.g. `20`-core M4 Pro `240 GB/s`, `40`-core
    Max `480 GB/s`):
      (i) DRAM requires `1280/3` Gw/s (`426.67 Gw/s`), yielding ceiling `ℓ_max = 243/50 = 4.86 lc/w`;
      (ii) `XOR-Trellis` `L = 14` (`9/16 = 0.5625` bit-ops/w → `216/25 = 8.64×` headroom),
           `L = 12` (`3/8 = 0.375` bit-ops/w → `324/25 = 12.96×` headroom), and full fused
           bit-slice + `half2` LUT + `float4` FMA decode (`≤ 7/2 = 3.5 lc/w`) saturate `120 GB/s`;
      (iii) `CPTC-63` `simd_shuffle` (`95 Gshuffles/s`) caps at `855/32 = 26.71875 GB/s < 31 GB/s`
            (`< 1/4` of `120 GB/s`);
      (iv) `CPTC-63` LUT-free `2×16b IMUL` (`207.8–246 Gw/s`) caps at `9351/160 = 58.44375 GB/s`
           to `1107/16 = 69.1875 GB/s` (`< 105 GB/s` kill gate, `> 1.73×` to `> 2.05×` shortfall). -/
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

/-- **Theorem 10 (Negative Control — High-Compute-to-BW GPU Regime Flips `CPTC` Feasibility):**
    On a GPU with `16,384` ALU lanes @ `2.5 GHz` and `810 GB/s` DRAM at `2.25 bpw`,
    `ℓ_max = 128/9 > 14`, so a `10 lc/w` `2×IMUL` trellis saturates DRAM cleanly (`810 GB/s`). -/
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

/-- **Theorem 12 (`UFP8_E4M4` vs. `E8M0` Normal-Binade Relative Precision Separation):**
    For every `x ∈ [1, 2)` lying in sub-interval `[ufp8Grid m, ufp8Grid (m + 1)]`, rounding `x`
    to the nearer `UFP8_E4M4` endpoint guarantees exact relative error `≤ 1/32` (`3.125%`),
    whereas `E8M0` (`{1, 2}`) incurs exact relative error `1/3` (`33.33%`) on BOTH endpoints at
    `x = 3/2` — an exact `32/3 > 10×` relative scale-precision advantage at `0` LUT bytes. -/
theorem ufp8_e4m4_vs_e8m0_relative_error_separation
    (m : Nat) (x : Rat)
    (hlo : ufp8Grid m ≤ x) (hhi : x ≤ ufp8Grid (m + 1)) :
    (∃ q : Rat, (q = ufp8Grid m ∨ q = ufp8Grid (m + 1)) ∧
      rabs (x - q) / x ≤ (1 : Rat) / 32) ∧
    rabs ((3 : Rat) / 2 - 1) / ((3 : Rat) / 2) = (1 : Rat) / 3 ∧
    rabs ((3 : Rat) / 2 - 2) / ((3 : Rat) / 2) = (1 : Rat) / 3 ∧
    ((1 : Rat) / 3) / ((1 : Rat) / 32) = (32 : Rat) / 3 := by sorry

end XORTrellis
