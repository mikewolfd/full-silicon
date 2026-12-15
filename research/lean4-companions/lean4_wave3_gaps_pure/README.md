# `lean4_wave3_gaps_pure` — Pure-`Init` Wave-3 Gap Closure Companion (`wave3_gaps_pure`)

Standalone pure-`Init` Lean `v4.36.0` formalization (zero Mathlib, zero external Lake dependencies, zero `sorry`, zero `admit`, zero `native_decide`, zero `Lean.ofReduceBool`, zero custom axioms; `-DwarningAsError=true`, `relaxedAutoImplicit = false`) closing all 10 theorem groups of ticket `fs-7pa9` (Parts A & B) plus the 3 Wave-3 `/steal` theorem-boundary lemmas (`L1`–`L3`) in **32 exported frozen theorems**, accompanied by a zero-float exact-rational (`Q`) Python verifier with negative controls.

> **Registry:** Registered as `wave3_gaps_pure` in [`research/lean4-companions/suites.toml`](../suites.toml), [`catalog.json`](../catalog.json), and [`research/lean4-companions/README.md`](../README.md).

## Contents

- [`Wave3GapsPureDefs.lean`](Wave3GapsPureDefs.lean) — Pure-`Init` rational, integer, golden-integer `ℤ[φ]`, explicit 120-vertex `A_4` 600-cell enumeration (`h4Vertices600`), lattice, trie, quantile, scheduling, and grammar-monad definitions.
- [`Wave3GapsPureSpec.lean`](Wave3GapsPureSpec.lean) — Frozen specification signatures for all **32 exported theorems** across Groups 1–11.
- [`Wave3GapsPureProofs.lean`](Wave3GapsPureProofs.lean) — Complete proofs matching `Wave3GapsPureSpec.lean` declaration-for-declaration (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`, offline build `< 20 s`), plus kernel-checked non-vacuity instantiation witnesses across all 11 groups.
- [`verify_wave3_gaps_pure_exact_q.py`](verify_wave3_gaps_pure_exact_q.py) — Zero-float pure-stdlib (`python3 -S -B`) exact-`Fraction` verifier with AST zero-float self-audit and explicit negative controls across all 11 groups.
- [`SCOPE.md`](SCOPE.md) — Explicit formalization scope card separating proved Lean invariants from modeling boundaries outside Lean.
- [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json), [`lean-toolchain`](lean-toolchain) — Standalone Lake project pinned to `leanprover/lean4:v4.36.0`.

## Deterministic 4-Layer Replay

Run from the repository root (with Lean `v4.36.0` on `PATH`, e.g., `export PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH"`):

```bash
# 1. Offline Pure-Init Lake build (-DwarningAsError=true)
(cd research/lean4-companions/lean4_wave3_gaps_pure && lake --offline build)

# 2. Independent kernel type-check (leanchecker)
(cd research/lean4-companions/lean4_wave3_gaps_pure && lake --offline env leanchecker Wave3GapsPureProofs)

# 3. Spec-conformance, axiom-whitelist, and all-32-theorem vacuity audit
python3 -c '
import re, subprocess, sys
txt = open("research/lean4-companions/lean4_wave3_gaps_pure/Wave3GapsPureSpec.lean").read()
names = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", txt, re.M)
cmd = [
    sys.executable,
    "packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py",
    "research/lean4-companions/lean4_wave3_gaps_pure/Wave3GapsPureProofs.lean",
    "--spec", "research/lean4-companions/lean4_wave3_gaps_pure/Wave3GapsPureSpec.lean",
    "--run-lean", "--vacuity-check",
    "--lake-dir", "research/lean4-companions/lean4_wave3_gaps_pure",
]
for n in names:
    cmd += ["--theorem", n]
sys.exit(subprocess.run(cmd).returncode)
'

# 4. Zero-float exact-Q verifier & negative controls
python3 -S -B research/lean4-companions/lean4_wave3_gaps_pure/verify_wave3_gaps_pure_exact_q.py
```

## Theorem Index (32 Frozen Theorems across 11 Groups)

| Group | Ticket(s) | # | Theorem | Summary |
| :--- | :--- | ---: | :--- | :--- |
| `1` (`W3-2A+2B`) | `fs-l7rs` | 1 | `thm_g1_prefix_code_soundness_and_bhi_wall` | Exact Cauchy-Schwarz prefix pruning soundness, `b_hi*` wall equivalence, and `b_hi=2` (`>17×` fail) / `b_hi=4` (fail) / `b_hi=5` (pass) certificates. |
| `1` (`W3-2A+2B`) | `fs-l7rs` | 2 | `thm_g1_gray_code_prefix_invariance_and_diameter` | Exact `grayEncode k >>> b_lo` partition equivalence to binary MSB prefixes, sharp `2^{b_lo} - 1` cell diameter, and worst-case error equivalence. |
| `1` (`W3-2A+2B`) | `fs-l7rs` | 3 | `thm_g1_finite_am_gm_and_adaptive_column_bit_wall` | Pure-`Init` finite rational AM-GM `D^D ∏ a_j ≤ (∑ a_j)^D` and full-dimension column-ranked bit-allocation lower bound. |
| `1` (`W3-2A+2B`) | `fs-l7rs` | 4 | `thm_g1_q4_adaptive_bulk_lb_impossibility` | Subset bulk lower bound and concrete 8D `[1×6, 64×2]` Q4 `b_hi`-prefix budget (avg `2` b/col, `∑ b ≤ 16`) impossibility `E > 1/8`. |
| `2` (`W3-11B+P9A-2`) | `fs-b8d6` | 5 | `thm_g2_mrope_vertical_sign_inversion_alpha_crit` | Exact 32nd-power OvisOCR3 vertical sign-inversion threshold `2.58 < α_crit < 2.60`. |
| `2` (`W3-11B+P9A-2`) | `fs-b8d6` | 6 | `thm_g2_varb1_repaired_column_shear_and_naive_ce` | Repaired `VarB1` shear lower bound `≥ min(g_w1, g_w2) + sep` and explicit refutation of the naive `g_w1` bound (`8 < 20`). |
| `2` (`W3-11B+P9A-2`) | `fs-b8d6` | 7 | `thm_g2_mrope_clamping_curvature_catch22` | Exact geometric-series curvature identity and OvisOCR3 clamping collapse (`> 417×` for `m=2`, `> 160,000×` for `m=4`). |
| `2` (`W3-11B+P9A-2`) | `fs-b8d6` | 8 | `thm_g2_hard_nyquist_step_utility_vs_smooth_kkt` | Binary `{s_min, h_nyq/h}` dominance, universal `0`-utility failure of budget-exhausted inverse-height allocations `c / h_k`, and `0` vs `100` witness. |
| `3` (`W3-5A`) | `fs-g2w7` | 9 | `thm_g3_top_k_superlevel_closure_and_greedy_opt` | Superlevel prefix closure and exact cardinality-`K` global optimality of the Top-`K` greedy trie under parent-first ordering. |
| `3` (`W3-5A`) | `fs-g2w7` | 10 | `thm_g3_distinct_sibling_guard_and_duplicate_ce` | Distinct-sibling `≤ 1` match-per-depth guard and duplicate-sibling probability-inflation (`6/5 > 1`) counterexample. |
| `3` (`W3-5A`) | `fs-g2w7` | 11 | `thm_g3_undiscounted_dinkelbach_numerator_guard` | Strict downward bias of `γ^depth`-discounted numerators and `γ = 23/25` optimal-action reversal witness. |
| `4` (`W3-9A`) | `fs-rmfk` | 12 | `thm_g4_log_scale_isometry_and_pow2_renorm` | Multi-step exact `LogScaleIsometry` invariance (`g_t > 0`), base-2 `+m` exponent renorm invariance, and `β = 0` invariance (`g, G > 0`). |
| `4` (`W3-9A`) | `fs-rmfk` | 13 | `thm_g4_reset_hard_flush_necessity` | Division-free representation impossibility under `G' = 0 * G = 0` for any `β v_i k_j ≠ 0` vs exact hard-flush `G' = 1` isometry. |
| `4` (`W3-9A`) | `fs-rmfk` | 14 | `thm_g4_direct_log2_g_bypass_cancellation_wall` | Total absorption (`100%` erasure for `k ≥ 1, 0 < η ≤ u/2`), exact `quantGrid` half-ULP midpoint error `u/2` & `1/(2η)` blowup (`u/2 ≤ η < 1/2`), and `5,000,000×` witness. |
| `5` (`W3-1B`) | `fs-d1e7` | 15 | `thm_g5_roofline_scalar_self_cancellation` | Exact scale invariance of `B / (c T)^p` for any `c > 0` and all `p : Nat`, preserving `argmax` identically. |
| `5` (`W3-1B`) | `fs-d1e7` | 16 | `thm_g5_roofline_c_bw_knee_separation_and_identifiability` | Exact Kleinrock `p = 2` `hypot` knee `B* = (s_bw a)/(s_comp b)`, non-degenerate `(s_bw, s_comp)` reversal witness, and 2-point Cramer identifiability. |
| `6` (`W3-12B+6A`) | `fs-8au6` | 17 | `thm_g6_d16cw_rm24_lut_explosion_refutation` | Exact flat mask-LUT size bounds (`32 B`, `64 B`, `≥ 1,024 B`, `≥ 4,096 B`, `16,384 B` at `RM(2,4)` `k_sign=11`) and `b_tot/16 < 1.5`. |
| `6` (`W3-12B+6A`) | `fs-8au6` | 18 | `thm_g6_free_true_e8_coset_parity_doubles_dmin_sq` | Exact `∑ y_i ≡ 0 (mod 4) ↔ xor s = xor m` iff and 0-bit `d_min^2` doubling from `4` to `8`. |
| `6` (`W3-12B+6A`) | `fs-8au6` | 19 | `thm_g6_h4_600cell_golden_norm_and_3shell_accounting` | Explicit 120-vertex `A_4` `h4Vertices600` (`length = 120`, `Nodup`, `goldenNormSq4 = ⟨4, 0⟩`), ground Euler/incidence arithmetic, unique `(16, 120, 120)` 3-shell partition, and `15,360 ≤ 16,384` tile fit. |
| `7` (`P4A-1b`) | `fs-i88d`, `fs-8dlb` | 20 | `thm_g7_gdn_fovea_fast_head_floor_and_256x_penalty` | Irreducible `g = 0` single-step floor, `4^(b2 - b1)` scaling, and exact `256×` 4-bit vs 8-bit penalty. |
| `7` (`P4A-1b`) | `fs-8dlb` | 21 | `thm_g7_forget_faster_kappa_collapse` | Exact `g^((κ - 1) T)` retention collapse for integer & rational `κ > 1` with `(9/10)^10 < 2/5` witness. |
| `7` (`P4A-1b`) | `fs-i88d` | 22 | `thm_g7_gdn_vs_kv_memory_crossover` | Exact `L ≤ B_gdn / b_kv` crossover equivalence, monotone saving decay, and Qwen3.5-4B (`6400/3`) & Qwen4-35B (`12800/3`) crossovers. |
| `8` (`P5B-1`) | `fs-li78` | 23 | `thm_g8_global_quantile_localized_burst_blindness` | Constructive order-statistic iff `θ ≤ orderStat m k ↔ countLt m θ ≤ k`, general `(k - |I|)`-th clean-sequence lower bound `orderStat m_clean (k - |I|) ≤ orderStat m_corr k`, uniform/constant blindness corollaries, and `16/1500 < 5%`. |
| `8` (`P5B-1`) | `fs-li78` | 24 | `thm_g8_sliding_min_window_margin_separation_and_scattered_ce` | Universal contiguous-burst separation of `minWindowMargin`, `Fin 20` simultaneous blindness/separation witness, and `Fin 6` scattered-dilution CE. |
| `9` (`P5B-3`) | `fs-0hyg` | 25 | `thm_g9_potas_exceedance_affine_equivariance` | Pointwise affine equivariance of `interpTailQuantile`, `potasPLo` positive-head protection, linear tail recovery, and exact WLS `(a, b)` recovery. |
| `9` (`P5B-3`) | `fs-0hyg` | 26 | `thm_g9_potas_raw_rank_matching_failure_ce` | Spurious `(N_A/N_B, 1 - N_A/N_B)` slope/intercept under raw rank matching vs exact `(1, 0)` under `PoTAS` (`N_A = 1000, N_B = 100`). |
| `10` (`P6B`) | `fast-worker` | 27 | `thm_g10_hyperbolic_aging_bopf_starvation_freedom` | Clamped linear FIFO collapse vs hyperbolic strict monotonicity, exact `T(e_big/e_small - 1)` overtaking iff, and `BoPF` jump-or-wait starvation-freedom. |
| `10` (`P6B`) | `LayaHetero` | 28 | `thm_g10_hetero_comparative_advantage_fractional_prefix_suffix` | Inversion-free optimality of fractional comparative-advantage schedules and `≤ min(cA k, cG k)` 1-item rounding bound. |
| `10` (`P6B`) | `LayaHetero` | 29 | `thm_g10_hetero_discrete_opposite_mono_and_binpack_ce` | Unconditional discrete 0-1 single-swap dominance under opposite monotonicity vs 3-job discrete bin-packing counterexample (`41 < 44`). |
| `11` (`Note L1`) | `fs-ea3o` | 30 | `thm_g11_l1_ef4_exact_rational_moments_and_dominance` | Exact `int8_ef4` rational moments (`393/392 > 1`, `224/225 < 1`), strict MSE chain (`1/2700 < 29/68992 < 1/2352 < 269/470400`), and global MMSE optimality. |
| `11` (`Note L2`) | `fs-fz57` | 31 | `thm_g11_l2_llguidance_sticky_error_monad_reversibility` | Absorbing `.poisoned` irreversibility of `unsafeConsume` vs exact undo-stack reversibility of `safeTryConsume` across arbitrary token lists. |
| `11` (`Note L3`) | `fs-e0dm` | 32 | `thm_g11_l3_two_way_block_ldlq_zero_regret_dominance` | Exact 2-block Schur difference, zero-regret dominance of `min(J_fwd, J_bwd)`, and front- vs late-outlier SPD witnesses. |
