# `lean4_xor_trellis` — `XOR-Trellis` Pure-`Init` Lean 4.36 Companion (`fs-nf8i`)

Standalone pure-`Init` Lean 4.36 (`Init.Data.Rat` only — zero Mathlib, zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms) formalization of the finite-block $\mathbb{F}_2^N$ filter identities, `xort3_g128` uniform occupancy certificates, rational lane-cycle roofline model, and two-level `FP16 + UFP8_E4M4` scale-overhead / single-binade precision bounds backing [`xor_trellis_metal.py`](../../../packages/fast-shared/src/fast_shared/xor_trellis_metal.py) and [`xort3_metal.py`](../../../packages/fast-shared/src/fast_shared/xort3_metal.py).

## Contents

- [`XORTrellisDefs.lean`](XORTrellisDefs.lean) — Shared pure-`Init` definitions (`causalFilter`, `causalInv`, `cyclicFilter`, `cyclicFilter1XX2`, `cyclicInv3q2`, `xort3CosetIdx16`, `xort3PalIdx32`, `countCoset`, `countPal`, exact rational roofline functions, `scaleOverhead1`/`scaleOverhead2`, and `ufp8Grid`).
- [`XORTrellisSpec.lean`](XORTrellisSpec.lean) — Frozen specification signatures for all **12 exported theorems**.
- [`XORTrellisProofs.lean`](XORTrellisProofs.lean) — Complete proofs matching `XORTrellisSpec.lean` declaration-for-declaration (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`).
- [`verify_xor_trellis_exact_q.py`](verify_xor_trellis_exact_q.py) — Zero-float pure-stdlib (`python3 -S -B`, exact `Fraction`/`int`, AST-checked) independent replay and negative-control harness.
- [`lean-toolchain`](lean-toolchain) — Pinned toolchain (`leanprover/lean4:v4.36.0`).

## One-Command Replay

Run the unified verifier from the repository root (builds, runs `leanchecker`, checks frozen signatures + axioms + opaque-conclusion vacuity across all 12 theorems, and executes the exact-$\mathbb{Q}$ Python verifier):

```bash
python3 research/lean4-companions/verify_all_lean.py --suite xor_trellis --vacuity
```

Or run the exact-$\mathbb{Q}$ Python replay directly:

```bash
python3 -S -B research/lean4-companions/lean4_xor_trellis/verify_xor_trellis_exact_q.py
```

## Formalization Scope Card

### 1. Machine-Checked in Pure-`Init` Lean 4.36 (12 Frozen Theorems)

| # | Theorem (`XORTrellis.*`) | Exact Statement Proved in Lean |
| ---: | :--- | :--- |
| 1 | `causal_rate11_filter_bijection_F2N` | For all `N`, `m`, `taps` with `taps 0 = true`, and `init : Fin m → Bool`, `causalFilter taps init` and `causalInv taps init` are two-sided inverses on `Fin N → Bool`. |
| 2 | `causal_rate11_zero_coding_gain_and_8x_state_waste` | Equal exact and sublevel value attainability for `J (causalFilter taps init x) c` vs. `J x c` (zero coding gain), plus standalone `Nat` identities `2 ^ (s_c01 + 3) = 8 * 2 ^ s_c01` and `s_c01 + 3 = 10 → 2 ^ s_c01 = 128 ∧ 8 * 2 ^ s_c01 = 1024`. |
| 3 | `causal_delayed_filter_negctrl` | Negative control: when `taps 0 = false` and `N = k + 1`, flipping the last input bit leaves `causalFilter` unchanged (`x0 ≠ x1` collide). |
| 4 | `cyclic_even_weight_obstruction` | For all `N > 0` and even-weight cyclic taps (`xorFin taps = false`), `0^N` and `1^N` both map to `0^N`. |
| 5 | `cyclic_1_x_x2_bijection_and_zero_gain_for_3q_plus_2` | For every `N = 3q + 2` (with `3 * 42 + 2 = 128`), `cyclicFilter1XX2` and `cyclicInv3q2 q` are two-sided inverses on `Fin N → Bool`, giving identical attainability for any objective `J`. |
| 6 | `cyclic_1_x_x2_div3_negctrl` | Concrete `N = 3` non-injectivity witness: `(true, true, false)` and `(false, false, false)` both map to `(false, false, false)` under `cyclicFilter1XX2`. |
| 7 | `xort_production_masks_and_ub2_uniform_occupancy` | Five hex shift/XOR identities matching `MASKS_BY_L` in `xor_trellis_metal.py:82-86`, exact uniform `256/256` occupancy of `countCoset` (`Fin 16`) and `countPal` (`Fin 32`) over `4,096` transitions matching `xort3_metal.py:125-139`, and exact wire-rate fractions `36*8/128 = 9/4` and `52*8/128 = 13/4`. |
| 8 | `dram_hidden_lane_cycle_ceiling_iff` | Universal rational roofline equivalence `dramReqWeightRate ≤ aluWeightRate ↔ ell ≤ ellMax`, exact bandwidth clamping `effBandwidth`, bottleneck ratio `effBandwidth / B_dram = ellMax / ell < 1` when `ell > ellMax`, and scale invariance `ellMax (k * lanes) freq (k * B_dram) bpw = ellMax lanes freq B_dram bpw` for all positive rationals. |
| 9 | `apple_silicon_m1_xort_vs_cptc_roofline_separation` | Exact rational evaluation of Theorem 8 at `(1280, 162/100, 120, 9/4)` (and proportional `k > 0` scalings): `dramReqWeightRate = 1280/3`, `ellMax = 243/50`, ratios against `9/16` (`216/25`) and `3/8` (`324/25`), `effBandwidth(..., 7/2) = 120`, and `pipeBandwidth` bounds for `95`, `207.8`, and `246` Gw/s. |
| 10 | `nvidia_high_lc_regime_negctrl` | Negative control evaluating Theorem 8 at `(16384, 5/2, 810, 9/4, 10)`: `ellMax = 128/9 ≥ 10` and `effBandwidth = 810`. |
| 11 | `two_level_ufp8_scale_overhead_exact` | Exact rational net savings `scaleOverhead1 16 g - scaleOverhead2 16 8 g K = 8/g - 16/K`, strict positivity iff `2 * g < K`, and concrete `g = 64` values (`K ≥ 2048`, `2560`, `2880`, `128`, `64`). |
| 12 | `ufp8_e4m4_vs_e8m0_relative_error_separation` | For any `m : Nat` and `x ∈ [ufp8Grid m, ufp8Grid (m + 1)]`, one grid endpoint achieves `rabs (x - q) / x ≤ 1/32`; at `x = 3/2`, both `1` and `2` incur exact relative error `1/3` (ratio `32/3`). |

### 2. Explicit Modeling & Empirical Boundaries Outside Lean

The following aspects are **not** formalized inside Lean and remain external engineering, implementation, or modeling assumptions:

1. **Viterbi trellis state-space semantics (Theorem 2):** Theorem 2 proves zero coding gain via $\mathbb{F}_2^N$ filter bijectivity, but its `8×` conjuncts (`2 ^ (s_c01 + 3) = 8 * 2 ^ s_c01` and `s_c01 + 3 = 10 → 2 ^ s_c01 = 128 ∧ 8 * 2 ^ s_c01 = 1024`) are standalone `Nat` arithmetic identities on an unconstrained variable `s_c01`. No Viterbi trellis or joint product state space linked to the filter memory `m` is formalized.
2. **Bit-sliced Metal decoder op counts (Theorem 7):** Theorem 7 proves five hex shift/XOR identities (`MASKS_BY_L`), exact `256/256` coset and palette occupancy on the `xort3_metal.py:125-139` bit formulas, and wire-rate fractions `9/4` and `13/4`. It does **not** formalize a bit-sliced decoder circuit or formally derive the `L = 14` (`9/16` bit-ops/w) or `L = 12` (`3/8` bit-ops/w) instruction counts from `xor_trellis_metal.py`.
3. **Hardware specifications, microbenchmark pipe ceilings, and SKU scaling (Theorems 9–10):** Theorems 9 and 10 evaluate Theorem 8's proved rational roofline model on hardcoded parameter tuples (`1280` lanes, `1.62 GHz`, `120 GB/s`, `9/16`, `3/8`, `7/2 lc/w`, `95 / 207.8 / 246 Gw/s`; illustrative high-compute tuple `16384 / 2.5 / 810 / 10`). Actual Metal ISA instruction costs, hardware pipe ceilings, discrete GPU scheduling, and the assumption of constant `lanes / B_dram` and `freq` across Apple Silicon SKUs are external empirical inputs.
4. **Cyclic residue classes (Theorems 5–6):** Theorem 5 formally proves cyclic `1 + X + X^2` invertibility for the `N = 3q + 2` residue class (covering `xort3_g128`'s `N = 128`) and omits `N = 3q + 1`. Theorem 6 formally proves non-injectivity via a concrete `N = 3` witness rather than universally for all `3 ∣ N`.
5. **Full floating-point scale format semantics (Theorem 12):** Theorem 12 abstracts `UFP8_E4M4` on a single normalized binade via `ufp8Grid m = (16 + m) / 16` (proving the slightly conservative `≤ 1/32` bound rather than the exact round-to-nearest worst case `1/33`) and evaluates `E8M0` at `x = 3/2` against `{1, 2}`. Full 4-bit exponent dynamic range, subnormals, overflow/underflow clamping, and universal quantification over all $2^k$ ($k \in \mathbb{Z}$) for `E8M0` lie outside the formal model.
