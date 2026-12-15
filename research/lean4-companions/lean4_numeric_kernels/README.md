# `lean4_numeric_kernels` — Numeric Kernels, BitVec/MSL Contracts, Grammar/BPE & Tree-WY Companion (`numeric_kernels`)

Lean `v4.36.0` formalization (zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms; `relaxedAutoImplicit = false`) covering **22 frozen theorems** across two cleanly split proof modules (`fs-qj6e`):

- **Pure-`Init` core (20 frozen theorems):** depends only on [`../lean4_exact_prelude/`](../lean4_exact_prelude/) (zero Mathlib imports) for rounding grids, IEEE-754 `BitVec 16`/`BitVec 32`/`BitVec 8` contracts, SWAR/`FP4 E2M1`, MSL `ExtFloat`, bounded undo-stack DFA bisimulation, greedy `CanonBPE`, `EarlyExit14`/`YOCO` DAG invariance, 2-hop XOR obstruction, SWA modulo-scatter collision, and division-free branching `Tree-WY` / `ReplaySSM`.
- **Mathlib `ExpLeaf` module (2 frozen theorems):** depends on Mathlib `v4.36.0` (`Real.exp`, `Finset.sum`) for masked-softmax `lse` `expm1` tail-mass bounds and finite `-M` mask attention-mass leakage vs. exact `-∞`.

## Contents

- [`NumericKernelsDefs.lean`](NumericKernelsDefs.lean) — Pure-`Init` rational, integer, `BitVec`, `ExtFloat`, DFA, BPE, `EarlyExitNet`, and `Tree-WY` definitions.
- [`NumericKernelsSpec.lean`](NumericKernelsSpec.lean) — Frozen specification signatures for the **20 pure-`Init` theorems**.
- [`NumericKernelsProofs.lean`](NumericKernelsProofs.lean) — Complete proofs matching `NumericKernelsSpec.lean` declaration-for-declaration (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`; 3 theorems use only `[propext, Quot.sound]`).
- [`NumericKernelsExpSpec.lean`](NumericKernelsExpSpec.lean) — Frozen specification signatures for the **2 Mathlib `Real.exp` theorems**.
- [`NumericKernelsExpProofs.lean`](NumericKernelsExpProofs.lean) — Complete proofs matching `NumericKernelsExpSpec.lean` declaration-for-declaration (`#print axioms` strictly `[propext, Classical.choice, Quot.sound]`).
- [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json), [`lean-toolchain`](lean-toolchain) — Lake project pinned to `leanprover/lean4:v4.36.0`, Mathlib `fc4f59e577fe`, and path dependency `../lean4_exact_prelude`.

## One-Command Replay

Run the unified verifier from the repository root via `fast-worker` (static scan, `lake build`, `leanchecker`, frozen spec/axiom audit, and opaque-conclusion vacuity probes):

```bash
.venv/bin/fast-worker run --profile mem-heavy --est-sec 900 -- \
  python3 research/lean4-companions/verify_all_lean.py --suite numeric_kernels --vacuity
```

## Formalization Scope Card

### 1. Machine-Checked Frozen Theorems (22 Total)

#### Pure-`Init` Core (`NumericKernelsSpec.lean`, 20 Theorems)

| Group | # | Theorem | Exact Statement Proved in Lean |
| :--- | ---: | :--- | :--- |
| `U8.1` | 1 | `thm_u8_1_ceil_f16_soundness_and_rtn_counterexample` | For uniform grid step `Δ > 0`: `x ≤ ceilGrid Δ x < x + Δ`, sound upper-bound pruning (`s_true ≤ s_hat + r ∧ s_hat + ceilGrid Δ r < τ → s_true < τ`), strict downward RTN rounding on `(kΔ, (k + 1/2)Δ)`, and a false-pruning RTN witness at `Δ = 1/1024`. |
| `U8.1` | 2 | `thm_u8_1_perturbed_topk_boundary_band` | Under `|s_hat i - s i| ≤ ε i`, boundary-band polishing (`τ_K ≤ s_hat i + ε i`) preserves the exact tie-inclusive Top-`K` set (`strictAboveCount · i < K`), both for per-item lower-bound cutoff `τ_K` and uniform cutoff `τ_K_hat - ε_max`. |
| `U8.1` | 3 | `thm_u8_1_stage2_rerank_recall_ceiling` | For `1 ≤ k`, `k + m < R`, `0 < ε_q`, `0 < δ < 2 ε_q`, constructs `s, s_hat : Fin R → Rat` with `|s_hat i - s i| ≤ ε_q`, exact perturbed Top-`k` cardinality `k`, and Recall@`k` equal to `1 - min(k, m) / k`. |
| `U8.1` | 4 | `thm_u8_1_l2_vs_l1_crest_iff` | Rational Cauchy–Schwarz, `L₁–L∞` Hölder bound, exact squared `L₂`-vs-`L₁` dominance iff (`‖e‖₂² / e_∞² < ‖h‖₁² / ‖h‖₂²`), constant-magnitude `L₁` dominance, and a `Fin 4` strict `L₂`-win witness. |
| `U8.2` | 5 | `thm_u8_2_symbolic_binade_freeze_escape` | Symbolic precision-`p` (`p ≥ 2`) ties-to-even integer-grid decay `qRoundEven ((1 - η) * m)`: normal lower endpoint `2^p` (`e > e_min`) freezes iff `η ≤ 1 / 2^(p+1)`, all normal mantissas `e > e_min` escape iff `η ≥ 1 / (2^p + 2)`, upper endpoint `2^p - 1` freezes iff `η < 1 / (2^(p+1) - 2)`, min-normal `2^(p-1)` freezes iff `η ≤ 1 / 2^p` (and freezes at `η = 1 / (2^p + 2)`), and all subnormals `1 ≤ m ≤ 2^(p-1) - 1` freeze for `η < 1 / (2^p - 2)` (exact iff at `2^(p-1) - 1`). |
| `U8.2` | 6 | `thm_u8_2_binade_bf16_fp16_instantiations` | Exact BF16 (`p = 8`, `1/258`, min-normal `128` freezes) and FP16 (`p = 11`, `1/2050`, min-normal `1024` freezes) instantiations. |
| `U8.2` | 7 | `thm_u8_2_hist11_bitvec32_order_iso` | Exact `BitVec 32` bijection (`float32ToOrderedUInt` / `orderedUIntToFloat32`), IEEE-754 `totalOrder` isomorphism on non-NaNs (including `-0.0 < +0.0`), and 11-bit `hist11Bucket` order preservation/reflection. |
| `U8.2` | 8 | `thm_u8_2_maxabs_rmsnorm_pow2_shift_and_fp16_2048` | Max-abs normalization bounds (`1 ≤ ‖u‖₂² ≤ D`), exact normal `BitVec 16` exponent decrement `f16ShiftPow2Neg b k` (`f16Val / 2^k` for `1 ≤ exp ≤ 30`, `k < exp`), and `rtnGrid 2 (2048 + δ) = 2048` for `0 ≤ δ ≤ 1`. |
| `U8.2` | 9 | `thm_u8_2_swar_carry_split_and_fp4_e2m1` | Carry-canceling SWAR difference (exact in `Nat` and mod `2^(P * w)` when per-lane differences `< 2^w`), lane-extraction iff, concrete 4-bit carry-overflow split witness, exact 3-op `FP4 E2M1` formulas `(5 >>> (7 - m)) + m` and `(5 >>> (7 ^^^ m)) + m`, and exhaustive `decide +kernel` 2-op impossibility over `Circuit2OpImm4`. |
| `S0` | 10 | `thm_s0_ane_fp16_ftz_floor` | For finite `BitVec 16` (`exp < 31`), `exp = 0 ↔ |f16Val b| < 1/16384`; `61/1000000 < 1/16384`; and `|f16Val b| ≤ 61/1000000 → exp = 0 ∧ f16ValFTZ b = 0`. |
| `S0` | 11 | `thm_s0_mxfp4_e8m0_overflow` | For non-NaN `BitVec 8` (`e < 255`), `65504 < e8m0Val e ↔ 143 ≤ e`, `255 ≤ e + 14 ↔ 241 ≤ e` (exact count `14`), `e = 241` maps `(e + 14) << 23` to `+Inf`, and `242 ≤ e < 255` overflows into the FP32 sign bit (`f32Sign = true`). |
| `S0` | 12 | `thm_s0_magic_bitor_q4_unpack` | For all `n : Fin 16`, `bits := 0x6400#16 ||| n` has `f16Exp = 25`, `f16Val = 1024 + n`, and `f16Val - 1032 = n - 8`. |
| `S0` | 13 | `thm_s0_msl_inf_zero_guard_and_maxnum_nan` | On `ExtFloat`: `efGuardedMul` matches `efMul` by `0`/`1` on finite rationals but returns `0` instead of `NaN` on `±Inf`; `efReduceMaxProp` propagates any `NaN`, while `efReduceMaxNum` never returns `NaN` if any element is non-`NaN`. |
| `U8.3` | 14 | `thm_u8_3_zeroclone_gaad_bisim_and_mutating_peek_ce` | Exact single-cycle bisimulation of bounded undo-stack DFA (`spec_ts.length ≤ h_buf`) against fresh-clone `dfaRun`, overflow counterexample (`h_buf = 1`, length `2`), and 3-state `MutatingPeekMatcher` counterexample. |
| `U8.3` | 15 | `thm_u8_3_canon_bpe_iff_r14a_ce_and_infinite_ripple` | Exact raw-concatenation canonicality `bpeEncode (u ++ v) = bpeEncode u ++ bpeEncode v ↔ NoCrossSeamAlongTrace u v = true` under additive positive `tokLen`, normal-form seam-mergeability iff, `rulesR14` and `rulesPreempt` counterexamples, and unbounded left-ripple family `ruleAA` (`0 :: 0^(2k)`). |
| `U8.3` | 16 | `thm_u8_3_early_exit_dag_invariance_and_neg_control` | Exact prefix-skipping invariance of `EarlyExitNet` for lower layers `ℓ ≤ L_s` and positions `P ≤ t + 1` under arbitrary `dummy` upper-layer prefix values, paired with recurrent negative control `evalRecFull` vs. `evalRecSkip`. |
| `U8.3` | 17 | `thm_u8_3_multihop_xor_1plus1_obstruction` | Uniform distribution on `Fin 4 ≅ {0, 1}²`: every single-coordinate randomized/deterministic predictor has exact risk/error `1/2`, while the joint XOR predictor achieves `0`. |
| `S0` | 18 | `thm_s0_swa_modulo_scatter_collision` | Ring-buffer slot map `i ↦ (pos + i) % swa_cap` (`swa_cap > 0`) collides on `Fin l_q` iff `swa_cap < l_q`, and is injective on `Fin (min l_q swa_cap)`. |
| `U4.1` | 19 | `thm_u4_1_tree_wy_division_free_equivalence` | On any topologically ordered forest `IsTopoTree par`: `treeWYM` is unit-lower-triangular with `treeWYDiagProd = 1`, division-free forward substitution satisfies `M * T = diag(β)`, `treeWYState` equals `seqGDNState` identically (including at `g u = 0`), plus `β = 1, ‖k‖² = 1` projection annihilation. |
| `U4.1` | 20 | `thm_u4_1_replay_ssm_compression_iff` | For `d_k + d_v + 2 < d_k * d_v` and `1 ≤ W`, checkpoint-plus-replay storage `< W` full state snapshots iff `1 + (d_k + d_v + 2) / (d_k * d_v - (d_k + d_v + 2)) < W`. |

#### Mathlib `ExpLeaf` (`NumericKernelsExpSpec.lean`, 2 Theorems)

| Group | # | Theorem | Exact Statement Proved in Lean |
| :--- | ---: | :--- | :--- |
| `U8.2` | 21 | `thm_u8_2_lse_expm1_upper_bound` | Exact identity `exp(ℓ - m) - exp(ℓ_hat - m) = (exp(ℓ - ℓ_hat) - 1) exp(ℓ_hat - m)`, one-sided bound under `ℓ - ℓ_hat ≤ ε_l`, and two-sided bound `|exp(ℓ - m) - exp(ℓ_hat - m)| ≤ (exp ε_l - 1) * exp(ℓ - m)` (and `* max(exp(ℓ - m), 1)`) under `|ℓ - ℓ_hat| ≤ ε_l` (`0 ≤ ε_l`). |
| `U8.2` | 22 | `thm_u8_2_finite_mask_leakage_vs_neg_inf` | Lower bounds on softmax attention mass leaked to `N_mask > 0` positions masked by finite `-M` (replacement or additive `z_m j - M`) against `N_vis > 0` visible logits `≤ z_max`, collapse floor `N_mask / (N_mask + N_vis)` when `z_max ≤ -M`, and `0` leakage under exact `-∞` (`0` mass). |

### 2. Explicit Modeling & Scope Boundaries Outside Lean

1. **Uniform-grid `ceilGrid` / `rtnGrid` (`thm_u8_1_ceil_f16_soundness_and_rtn_counterexample`, `thm_u8_2_maxabs_rmsnorm_pow2_shift_and_fp16_2048`):** Upward and ties-to-even rounding are formalized on a fixed uniform dyadic grid `Δ > 0` with exact rational addition `s_hat + ceilGrid Δ r`. Multi-binade `BitVec 16` rounding, FP16 overflow past `65504`, and floating-point rounding of additions lie outside scope.
2. **Scoped 2-op `FP4 E2M1` impossibility (`thm_u8_2_swar_carry_split_and_fp4_e2m1`):** The 2-op impossibility is proved over `Circuit2OpImm4` — straight-line 2-instruction circuits using `{add, sub, shl, shr, band, bor, bxor}` (32-bit unsigned) restricted to 4-bit unsigned immediates `Fin 16` (`0..15`). Circuits using `mul`, `div`, `select`, lookup tables, or wider immediates are outside `Circuit2OpImm4`.
3. **Idealized hardware and architectural models:**
   - `thm_u8_2_symbolic_binade_freeze_escape` models IEEE-754 binade decay via exact `Rat` ties-to-even integer rounding `qRoundEven ((1 - η) * m)` (correctly separating normal binades `e > e_min` via `m = 2^p` from min-normal `m = 2^(p-1)` and subnormals `1 ≤ m < 2^(p-1)`).
   - `thm_s0_ane_fp16_ftz_floor` and `thm_s0_msl_inf_zero_guard_and_maxnum_nan` prove exact properties of the idealized `f16ValFTZ` and signed-zero-free `ExtFloat` models; hardware silicon and compiler conformance lie outside Lean.
   - `thm_u8_3_early_exit_dag_invariance_and_neg_control` proves invariance for `EarlyExitNet` architectures whose upper layers structurally read only lower-layer KV states `0..L_s` plus same-position `hPrev` (not standard full self-attention upper layers, as contrasted by the `evalRecFull`/`evalRecSkip` negative control).
   - `thm_u4_1_tree_wy_division_free_equivalence` proves exact algebraic equivalence over `Rat` with zero initial root state (`S_init = 0`); floating-point forward-substitution rounding error is outside scope.
4. **Harmless domain preconditions & standalone verifiers (`verifiers = []`):** Several theorems retain harmless unused domain preconditions (`hK1`, `hKN` in `thm_u8_1_perturbed_topk_boundary_band`; `hη1` in `thm_u8_2_symbolic_binade_freeze_escape`; `¬ f32IsNaN` inside `hiso` of `thm_u8_2_hist11_bitvec32_order_iso`; `hW` in `thm_u4_1_replay_ssm_compression_iff`) or a strict filler slot (`k + m < R` in `thm_u8_1_stage2_rerank_recall_ceiling`); none cause vacuity. No external Python replay verifier is registered because all 22 theorems are proved directly inside Lean (`decide +kernel` is used only for finite `Circuit2OpImm4` enumeration, with zero `native_decide`).
