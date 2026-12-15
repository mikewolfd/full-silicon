# `lean4_serving_control` — Serving Control, Anytime-Valid Statistics, Two-Cap UMA & Cyclic LRU Companion (`serving_control`)

Lean `v4.36.0` formalization (zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms; `relaxedAutoImplicit = false`) covering **29 frozen theorems** across two cleanly split proof modules (`fs-qj6e`):

- **Pure-`Init` core (`ServingControlCore`, 23 frozen theorems):** depends only on [`../lean4_exact_prelude/`](../lean4_exact_prelude/) (zero Mathlib imports) for finite-horizon discrete Ville anytime-valid e-values, convex e-merge, Berger IUT, `Pareto-LTT-FST` exact finite-sample FWER, Dinkelbach fractional renewal & convex-cost marginal stopping, uniform-ceiling MoE fan-out, speculative decoding speedups, inverted-U retry optimality, `Int`-safe two-cap 5-bucket UMA admission safety, and deterministic cyclic sub-`kL` LRU zero-hit-rate thrashing.
- **Mathlib analytic leaf (`ServingControlAnalytic`, 6 frozen theorems):** depends on Mathlib `v4.36.0` (`Real.rpow`, `Real.exp`, `Real.log`, `HasDerivAt`) for the split-sample FST vs. Bonferroni crossover `M_crit^FST` and the discrete Zipfian Kleinrock-Power batch-size bifurcation.

## Contents

- [`ServingControlCoreDefs.lean`](ServingControlCoreDefs.lean) — Pure-`Init` definitions (filtrations/supermartingales on `Fin n`, FST/IUT, discrete concavity/convexity, `UmaConfig`/`UmaState`/`UmaAction`/`umaStep`, and list-recency `lruStep`).
- [`ServingControlCoreSpec.lean`](ServingControlCoreSpec.lean) — Frozen specification signatures for the **23 pure-`Init` theorems**.
- [`ServingControlCoreProofs.lean`](ServingControlCoreProofs.lean) — Complete proofs matching `ServingControlCoreSpec.lean` declaration-for-declaration (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`; 3 theorems use only `[propext, Quot.sound]` and `u7_2_uma_negative_controls` uses zero axioms).
- [`ServingControlAnalyticDefs.lean`](ServingControlAnalyticDefs.lean) — Mathlib definitions for `fstExponent`, `gridExponent`, `mCritFst`, `mCritCyclic`, `psi`, `rCritUniform`, `zipfLam`, `activeFrac`, `zipfPsiAvg`, `kleinrockPower`, and `zipf6to1`.
- [`ServingControlAnalyticSpec.lean`](ServingControlAnalyticSpec.lean) — Frozen specification signatures for the **6 Mathlib analytic theorems**.
- [`ServingControlAnalyticProofs.lean`](ServingControlAnalyticProofs.lean) — Complete proofs matching `ServingControlAnalyticSpec.lean` declaration-for-declaration (`#print axioms` strictly `[propext, Classical.choice, Quot.sound]`).
- [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json), [`lean-toolchain`](lean-toolchain) — Lake project pinned to `leanprover/lean4:v4.36.0`, Mathlib `fc4f59e577fe`, and path dependency `../lean4_exact_prelude`.

## One-Command Replay

Run the unified verifier from the repository root via `fast-worker` (static scan, `lake build`, `leanchecker`, frozen spec/axiom audit, and opaque-conclusion vacuity probes):

```bash
.venv/bin/fast-worker run --profile mem-heavy --est-sec 900 -- \
  python3 research/lean4-companions/verify_all_lean.py --suite serving_control --vacuity
```

## Formalization Scope Card

### 1. Machine-Checked Frozen Theorems (29 Total)

#### Pure-`Init` Core (`ServingControlCoreSpec.lean`, 23 Theorems)

| Group | # | Theorem | Exact Statement Proved in Lean |
| :--- | ---: | :--- | :--- |
| `U5.1` | 1 | `u5_1_supermartingale_expect_le` | For any finite-horizon discrete supermartingale `IsSupermartingale obs p E T`, `expect p (E t) ≤ expect p (E 0)` for all `t ≤ T`. |
| `U5.1` | 2 | `u5_1_ville_anytime_valid` | Finite-horizon discrete Ville's inequality on `Fin n` over `Rat`: for `IsProbDist p`, refining `obs`, nonnegative supermartingale `E`, `expect p (E 0) ≤ 1`, and `α > 0`, `probEvent p (hitsBy E (1 / α) T) ≤ α`. |
| `U5.1` | 3 | `u5_1_convex_e_merge_ville` | Convex combination `convexMerge w E` (`IsProbDist w`) preserves `IsSupermartingale`, `expect ≤ 1`, and Ville's bound `≤ α`. |
| `U5.1` | 4 | `u5_1_supermartingale_nonvacuous_witness` | Concrete 2-step fair-coin filtration witness on `Fin 4` inhabiting `IsProbDist`, `IsRefining`, and `IsSupermartingale` with `expect p (E 0) = 1`. |
| `U5.1` | 5 | `u5_1_r11_markov_onestep_breakdown` | Closed-form scalar one-step expectation identity `markovOneStepCondExp ρ lam = 1 + lam * (2ρ - 1) > 1` for `ρ ∈ (1/2, 1]`, `lam ∈ (0, 1)`, neutrality at `ρ = 1/2`, plus concrete rational product witnesses (`27/32 < 1` at `lam = 1/2` vs. `3456/3125 > 1` at `lam = 1/5`). |
| `U5.1` | 6 | `u5_1_bounded_betting_and_beta_mixture_floor` | Product bound `eProd e k ≤ M^k` (`≤ 2^k` for `e s ∈ [0, 2]`), and exact small-`k` threshold on `betaMixMax k := 2^k / (k + 1)`: `< 20` for `k ≤ 7`, `256/9 > 20` at `k = 8`, and `≥ 20` for all `k ≥ 8`. |
| `U5.1` | 7 | `u5_1_unbeatable_majority_stopping` | Exact majority-lock arithmetic: `2 * a > k ∧ a ≤ a_final ∧ a_final + b_final ≤ k → b_final < a_final`, specialized at `a = 5, k = 8`. |
| `U5.2` | 8 | `u5_2_berger_iut_superuniform` | Berger Intersection–Union Test: if `∃ j : Fin (J + 1), P(pvals j ≤ α) ≤ α`, then `P(max_j pvals j ≤ α) ≤ α` with zero Bonferroni penalty. |
| `U5.2` | 9 | `u5_2_pareto_ltt_fst_exact_fwer` | Fixed-Sequence Testing (`Pareto-LTT-FST`) on any `Fin M` and arbitrary dependence structure: super-uniform null `p`-values imply `P(fstFwerEvent) ≤ α` and `P(selectorNullEvent) ≤ α` for any data-dependent selector choosing within the FST-rejected set. |
| `U5.2` | 10 | `u5_2_unadjusted_fwer_inflation` | Closed-form `unadjFwer α K := 1 - (1 - α)^K`: equals `α` at `K = 1`, strictly increases in `K` for `α ∈ (0, 1)`, strictly exceeds `α` for `K ≥ 2`, and lies in `(459/1000, 460/1000)` at `α = 1/20, K = 12`. |
| `U7.1` | 11 | `u7_1_dinkelbach_equivalence` | Discrete Dinkelbach fractional equivalence for `C w > 0`: weak/strict level-set equivalences and global argmax iff `∀ w, R w - (R wStar / C wStar) * C w ≤ 0`. |
| `U7.1` | 12 | `u7_1_convex_cost_marginal_stopping_global_opt` | For `R ≥ 0` concave and `C > 0` strictly increasing and convex: `throughput R C` is quasiconcave, and the first index `wStar` where marginal ratio `ΔR/ΔC ≤ Θ` (with strict `>` before `wStar`) is a global maximum. |
| `U7.1` | 13 | `u7_1_nonmonotone_cost_counterexample` | Negative control (`Fin 4`, `R = (1, 1, 1, 1)`, `C = (10, 5, 5, 10)`): dropping `IsStrictIncSeq C` causes marginal stopping at `w = 0` to miss `Θ(1) > Θ(0)`. |
| `U7.1` | 14 | `u7_1_concave_moe_nonunimodality_witness` | Negative control (`Fin 4`, strictly concave `C_moe`): `Θ(0) < Θ(1)`, `Θ(2) < Θ(1)`, and `Θ(1) < Θ(3)` — strictly suboptimal interior local peak. |
| `U7.1` | 15 | `u7_1_schur_concave_zipf_fanout` | Jensen uniform-maximum active-expert fan-out for `E > 0`, `p ∈ (0, 1)^E`, `T ≥ 2`: `∑ p < activeExperts p T ≤ E * (1 - (1 - ∑ p / E)^T)`, with strict right inequality whenever `∃ e₁ e₂, p e₁ ≠ p e₂`. |
| `U7.1` | 16 | `u7_1_spec_speedup_universal_bound_and_iff` | For `α ∈ (0, 1)`, `r > 0`, `K ≥ 1`: `specSpeedup α K r < (K + 1) / (K r + 1)`, exact quantifier iff `(∀ α ∈ (0, 1), ∀ K ≥ 1, specSpeedup α K r < 1 / r) ↔ r ≤ 1`, and `r ≥ 1 → specSpeedup α K r < 1`. |
| `U7.2` | 17 | `u7_2_retry_inverted_u_optimality` | For `k ≥ 1`: discrete retry gain `p (1 - p)^k` equals `(1 - (1 - p)^(k+1)) - (1 - (1 - p)^k)`, is strictly increasing on `[0, 1/(k+1)]`, strictly decreasing on `[1/(k+1), 1]`, and uniquely maximized at `p* = 1/(k+1)`. |
| `U7.2` | 18 | `u7_2_two_cap_uma_ceilings_and_separation` | Exact byte ceilings across all 5 decimal buckets (`8/16/24/36/48 GB` × `78%/80%`), exact binary GiB `wiredPolicyBytes` at `24/36/48 GiB`, bucket monotonicity, and 3-way separation witnesses among `wiredCap`, `bucketCap`, and `hDyn`. |
| `U7.2` | 19 | `u7_2_two_cap_uma_inductive_safety` | Inductive preservation of `UmaSafeInv cfg` over every finite action trace `tr : List UmaAction` under `umaStep cfg` (floored watermark `wHiFloor`, sticky `sFix`, Band-2 `uNonRecl` accounting). |
| `U7.2` | 20 | `u7_2_two_cap_uma_band2_and_reachability` | Band-2 accounting laws (`uNonRecl = uTotal - uRecl`, `.reclaimCache` invariance, admission when `uTotal > hDyn`), plus a concrete `24 GiB` 7-action reachability trace exercising every `UmaAction` and watermark-excursion gating/recovery. |
| `U7.2` | 21 | `u7_2_uma_negative_controls` | Two negative controls: `wHiCeil = wHiFloor + 1` breaches `hDyn` via `umaStepWith` on the same `24 GiB` config; dropping `B: 8 → 7` while upgrading `gdnPerSlot` from `40 MB` to `70 MB` adds `+170 MB` and breaches `hDyn` in `combinedPeakBytes`. |
| `H7.2` | 22 | `h7_2_lru_distinct_window_state` | After `S` pairwise distinct accesses starting at `t₀` from any capacity-valid cache `c₀` (`c₀.length ≤ S`), `lruStateAt S c₀ trace (t₀ + S) = revWindow trace t₀ S`. |
| `H7.2` | 23 | `h7_2_cyclic_sub_kL_lru_zero_hit_rate` | For any periodic distinct stream of period `P > S` (and concretely `moeCyclicTrace L k expertAt` with `S < k * L`), every post-warmup access `t ≥ S` is an LRU miss (`0` hits), and starting from `[]` every access `t ≥ 0` is a miss. |

#### Mathlib Analytic Leaf (`ServingControlAnalyticSpec.lean`, 6 Theorems)

| Group | # | Theorem | Exact Statement Proved in Lean |
| :--- | ---: | :--- | :--- |
| `U5.2` | 24 | `u5_2_fst_split_crossover_iff` | For `α, ρ ∈ (0, 1)`, `M > 0`, and `fstExponent ρ S α = 0`: exact trichotomy `gridExponent S M α ⋚ fstExponent ρ S α ↔ mCritFst α ρ ⋚ M`. |
| `U5.2` | 25 | `u5_2_fst_crossover_numeric_and_cyclic` | `(mCritFst (1/20) (1/4))^3 = 20`, `271/100 < mCritFst (1/20) (1/4) < 272/100`, and `mCritFst α ρ < mCritCyclic α ρ L` for `L > 1`. |
| `U7.2` | 26 | `u7_2_psi_deriv_and_unique_max` | `HasDerivAt psi ((1 - 2x) exp(-x)) x`, `psi (1/2) = rCritUniform = 2/√e - 1`, unique strict global max at `x = 1/2`, strict monotonicity on `(-∞, 1/2]`, and strict antitonicity on `[1/2, ∞)`. |
| `U7.2` | 27 | `u7_2_zipf_kleinrock_deriv_and_stationarity` | For `E > 0`, `p ∈ (0, 1)^E`, `r > 0`, `B ≥ 0`: `0 < r + activeFrac p B`, `HasDerivAt (kleinrockPower p r) ((r - zipfPsiAvg p B) / (r + activeFrac p B)^3) B`, and exact zero/positivity equivalences. |
| `U7.2` | 28 | `u7_2_zipf_kleinrock_universal_envelope_and_strict_drop` | Universal upper bound `zipfPsiAvg p B ≤ rCritUniform` (hence `StrictMonoOn (kleinrockPower p r) [0, ∞)` for `r > rCritUniform`), exact attainment `∃ B > 0, zipfPsiAvg p B = rCritUniform` for uniform `p`, and strict supremum drop `∃ r_max < rCritUniform, ∀ B ≥ 0, zipfPsiAvg p B ≤ r_max` for any non-uniform `p`. |
| `U7.2` | 29 | `u7_2_zipf_6to1_witness_below_013` | For `c > 0`, the two-tier 6:1 skewed 5-expert witness `zipf6to1 c` lies in `(0, 1)^5`, satisfies `zipfPsiAvg (zipf6to1 c) B < 13 / 100` for all `B ≥ 0`, and satisfies `1148 / 10000 < zipfPsiAvg (zipf6to1 c) (17 / (100 * c))`. |

### 2. Explicit Modeling & Scope Boundaries Outside Lean

1. **Finite-horizon discrete Ville & closed-form scalar formulas (`U5.1`, `U5.2`):** `u5_1_ville_anytime_valid` and `u5_1_convex_e_merge_ville` prove finite-horizon discrete-time Ville's inequality on finite sample spaces `Fin n` over `Rat` (universally quantified over every finite horizon `T : Nat`), rather than infinite-horizon measure-theoretic Ville on general probability spaces. `u5_1_r11_markov_onestep_breakdown`, `u5_1_bounded_betting_and_beta_mixture_floor` (`betaMixMax`), and `u5_2_unadjusted_fwer_inflation` reason over the closed-form scalar expressions (`markovOneStepCondExp`, `2^k/(k+1)`, `1 - (1 - α)^K`) rather than constructing Markov chains, `Beta(1,1)` integrals, or `K`-fold product probability spaces in pure `Init`.
2. **Uniform-maximum fan-out vs. general Schur-concavity (`u7_1_schur_concave_zipf_fanout`):** The theorem proves the Jensen uniform-maximum inequality (`activeExperts p T ≤ E * (1 - (1 - sumFin p / E)^T)`, strict for non-uniform `p`)—an extreme-point corollary of Schur-concavity—rather than general Hardy–Littlewood–Pólya majorization (`p ≺ q`) between arbitrary non-uniform routing vectors.
3. **Explicitly defined `mCritCyclic` & two-tier `zipf6to1` witness (`ServingControlAnalytic`):**
   - Unlike `mCritFst` (which is derived via `↔` from `fstExponent` vs. `gridExponent` at `fstExponent ρ S α = 0`), `mCritCyclic` is defined directly as `L^(1/(1 - ρ)) * mCritFst α ρ`, and `u5_2_fst_crossover_numeric_and_cyclic` proves only its strict growth for `L > 1` without deriving the cyclic crossover from an underlying exponent.
   - `zipf6to1 c` is a two-tier 5-expert witness (1 hot expert [20% of experts] at hazard rate `6c`, 4 cold [80%] at `c`), so the hot expert carries `6/(6+4) = 60%` of total hazard rate (`< 60%` of routing probability mass) rather than an 80/20 Pareto traffic split (`16:1`) or a power-law Zipf sequence. External empirical model overhead comparisons (`0.2034` vs. `0.1148`) lie outside Lean.
4. **Abstract static-`hDyn` UMA transition model & deterministic cyclic LRU (`U7.2(4)`, `H7.2(1)`):**
   - `u7_2_two_cap_uma_inductive_safety` verifies budget invariants (`wiredPeak ≤ wiredCap`, `combinedPeak ≤ bucketCap`, `uPeak ≤ hDyn`) on an abstract `Int` transition system with static `hDyn`, constant `nonWiredBytes`, and Band-2 non-reclaimable accounting (`uPeak` tracks `uNonRecl (+ mPf)`, excluding `uRecl`). Mid-trace external drops in `hDyn`, OS-level XNU swap behavior, and direct verification of the Python runtime lie outside Lean (though `wiredPolicyBytes` matches `recommended_safe_wired_limit_bytes` in `packages/fast-shared/src/fast_shared/runtime_lessons.py` bit-for-bit across `1..128 GiB`).
   - `h7_2_cyclic_sub_kL_lru_zero_hit_rate` proves exact `0%` LRU hit rate on deterministic periodic / layer-cyclic MoE streams (`S < k * L`), not stochastic Zipf-distributed cache eviction.
5. **Harmless domain preconditions & standalone verifiers (`verifiers = []`):** `u5_2_fst_split_crossover_iff` retains harmless statistical domain preconditions `hα1 : α < 1`, `hρ0 : 0 < ρ`, and `u7_2_zipf_kleinrock_deriv_and_stationarity` retains `hE : 0 < E`; none cause vacuity (verified by opaque-conclusion probes and explicit witnesses). No external Python replay script is registered in `suites.toml` because all 29 theorems are proved directly in Lean with zero external certificates or precomputed lookup tables.
