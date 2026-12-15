# Formalization Scope Card — `lean4_sparsity_bpe` (`fs-ohy7`, `fs-l7rs`)

This document states the exact trust boundary between what is machine-checked in Lean `v4.36.0` ([`SparsityBPEDefs.lean`](SparsityBPEDefs.lean), [`SparsityBPESpec.lean`](SparsityBPESpec.lean), [`SparsityBPEProofs.lean`](SparsityBPEProofs.lean)), how this suite maps to manuscripts and sibling suites, and what modeling, asymptotic, or empirical assumptions lie outside Lean.

## 1. Machine-Checked Scope (14 Frozen Theorems, `v4.36.0`)

All 14 theorems use only Lean's standard axioms `[Classical.choice, Quot.sound, propext]`, pass `leanchecker` and `leanchecker-paranoid`, and reject opaque-conclusion vacuity probes (14/14).

### Group 1: Target 6A — Dense Activation Sparsity Roofline, Amdahl Gates & Topic Capacity

| # | Theorem | Exact Statement Proved in Lean |
| ---: | :--- | :--- |
| 6A.1 | `thm_6a_amdahl_requirement` | For `0 < f_down ≤ 1`, `0 < s_down`, `1 < s_target`, and `1 - 1 / s_target < f_down`: `s_target ≤ amdahlE2E f_down s_down ↔ amdahlReqDown f_down s_target ≤ s_down`. |
| 6A.2 | `thm_6a_gemma4_qwen35_amdahl_gates` | For `0 < s_down`: exact rational Amdahl thresholds `amdahlReqDown (269/1000) (115/100) = 6187/3187` and `amdahlReqDown (189/1000) (115/100) = 1449/449`, with exact `↔` equivalence to `115/100 ≤ amdahlE2E`. |
| 6A.3 | `thm_6a_dram_subadditivity_wall` | For any `M : Fin B → Finset (Fin I)`, covering clusters `C : Fin G → Finset (Fin B)` (`∀ b, ∃ g, b ∈ C g`), and hot cache `S_hot`: `|⋃_b M_b| ≤ |S_hot| + ∑_g |cold_g|`, `∑_b |M_b| ≤ B |S_hot| + ∑_g |C_g| |cold_g|`, and (`0 < B → 0 < I →`) `meanActiveDensity M ≤ batchUnionFrac M`. |
| 6A.4 | `thm_6a_balanced_cluster_roofline_hierarchy` | For `0 < B, G, I`, nonempty union (`∃ b, (M b).Nonempty`), cover `C`, `0 < M_ridge`, `B ≤ B_tilde`, `∀ g, |C_g| ≤ b_tilde g`: for every `S_hot`, `tGlobal ≤ tSerial`, `batchUnionFrac M ≤ tGlobal`, `B * meanActiveDensity M / M_ridge ≤ tGlobal`, padded ceiling `sDownGlobal ... B_tilde ≤ min (tDense / U) (tDense / (B p̄ / M_ridge))`, and unpadded (`B_tilde = B`) ceiling `sDownGlobal ... B ≤ min (max 1 (B / M_ridge) / U) (1 / p̄)`. When `∀ g, b_tilde g = b_const`, `tPlain = tGlobal(..., ∅) = G * ū * max 1 (b_const / M_ridge)` and any `S_hot_opt` with `tGlobal(S_hot_opt, B) ≤ tGlobal(∅, B)` satisfies `sDownPlain ≤ sDownGlobal(S_hot_opt, B) ≤ min (max 1 (B / M_ridge) / U) (1 / p̄)`. |
| 6A.5 | `thm_6a_mixed_topic_threshold_and_m5_max_impossibility` | For `0 < M_ridge`, `1 < S_req`: if `U = 1`, `S_down ≤ max 1 (B / M_ridge) / U`, and `S_req ≤ S_down`, then `S_req * M_ridge ≤ B`. Numerically, `128 / 66 < 6187 / 3187`; for `0 < S_down`, (`B ≤ 128 ∧ S_down ≤ max 1 (B / 66)`) or (`B ≤ 32 ∧ S_down ≤ max 1 (B / (227 / 10))`) implies `S_down < 6187 / 3187` and `amdahlE2E (269 / 1000) S_down < 115 / 100`. |
| 6A.6 | `thm_6a_pigeonhole_topic_capacity` | For `0 < I, K`, `S_core`, pairwise-disjoint `P : Fin K → Finset (Fin I)` disjoint from `S_core`, `q k i ∈ [0, 1]` supported on `S_core ∪ P k`, `ω = |S_core| / I`, and `∀ k, p_bar ≤ (∑_i q k i) / I`: `p_bar ≤ ω + (1 - ω) / K` and (`ω < p_bar →`) `K ≤ (1 - ω) / (p_bar - ω)`. |

### Group 2: Target 5B-alg — Symbol-Bounded BWT / `Ψ` Run Identity & Fibonacci BPE Growth

| # | Theorem | Exact Statement Proved in Lean |
| ---: | :--- | :--- |
| 5B.1 | `thm_5b_sentinel_unique_suffix_array` | Any `S : Fin (n + 1) → α` (`[LinearOrder α]`) satisfying `HasUniqueMinSentinel S` admits a unique permutation `SA : Equiv.Perm (Fin (n + 1))` with `IsSuffixArray S SA` (`StrictMono (cyclicRot S ∘ SA)`). |
| 5B.2 | `thm_5b_r_psi_eq_r_bwt` | For any `S` and `SA` with `IsSuffixArray S SA`: `rPsi S SA = rBWT S SA`, `psiContinuationCount S SA = bwtContinuationCount S SA`, and both run+continuation pairs sum to `n + 1`. |
| 5B.3 | `thm_5b_alternating_chain_lower_bound` | Any strictly increasing rotation chain `p : Fin (k + 1) → Fin (n + 1)` with alternating cyclic predecessors `S (p j - 1) ≠ S (p (j+1) - 1)` certifies `k + 1 ≤ rBWT S SA` and `k + 1 ≤ rPsi S SA`. |
| 5B.4 | `thm_5b_fibonacci_bpe_omega_m_growth` | For all `m ≥ 1`: `withSentinel (mergePair 1 1 3 (fibWord (2 * m)))` has a unique minimum sentinel, and every suffix array `SA` for it satisfies `2 * m + 2 ≤ rPsi ... SA`. |
| 5B.5 | `thm_5b_fibonacci_bpe_exact_witnesses` | Pure-kernel `decide +kernel` certificates of exact `rPsi` on 12 finite words: unmerged `fibWord` `k = 4, 6, 8` (`rPsi = 4, 4, 4`); single-rule `mergePair 1 1 3` merge-rank `k = 4, 6, 8` (`7, 10, 12`) and UTF-8 lex `k = 6, 8` (`9, 11`); frequency-driven 4-merge `bpe4MergeRank` vs. `bpe4Utf8Lex` at `k = 8` (`6` vs. `4`) and `k = 10` (`8` vs. `4`). |

### Group 3: Target 5C-alg — Independent Batch-Union Screening & IVF Floor

| # | Theorem | Exact Statement Proved in Lean |
| ---: | :--- | :--- |
| 5C.1 | `thm_5c_batch_union_monotonicity_and_bounds` | For `fUnion f B := 1 - (1 - f)^B` on `f ∈ [0, 1]`: range `[0, 1]`, weak and strict monotonicity in `B` and `f`, subadditivity `fUnion f B ≤ B * f`, and survival semigroup `1 - fUnion f (B₁ + B₂) = (1 - fUnion f B₁) * (1 - fUnion f B₂)`. |
| 5C.2 | `thm_5c_batch_union_convexity_and_exp_lower_bound` | `ConvexOn ℝ [0, 1] (fun f => (1 - f)^B)`, `ConcaveOn ℝ [0, 1] (fun f => fUnion f B)`, discrete concavity `Δ²_B fUnion ≤ 0`, and exponential lower bound `1 - exp (-B * f) ≤ fUnion f B`. |
| 5C.3 | `thm_5c_batch16_collapse_and_ivf_floor` | For `B = 16`: `f ≥ 1/2 → 65535/65536 ≤ fUnion f 16` (`> 0.99998`); `f ≥ 1/4 → 1 - (3/4)^16 ≤ fUnion f 16` (`> 0.9899`); `0 ≤ c_cent, 0 < w_full, 1/2 ≤ f_probe ≤ 1 → (65535/65536) * (w_full / 16) ≤ ivfAmortizedBytes c_cent w_full f_probe 16`; and for `1 ≤ K_c`, `0 < D₁ ≤ D₂`, `0 ≤ shannonIvfRhoSqMax K_c D₂ ≤ shannonIvfRhoSqMax K_c D₁ < 1`. |

## 2. Manuscript & Sibling-Suite Mapping

- **Paper 10 (`Theorem 6`, [`../../10-exact-obstructions-sub-4-bit-compression/main.tex`](../../10-exact-obstructions-sub-4-bit-compression/main.tex), [`../../10-exact-obstructions-sub-4-bit-compression/SCOPE.md`](../../10-exact-obstructions-sub-4-bit-compression/SCOPE.md)):** Directly backed by 8/14 theorems (`6A.1`–`6A.5` and `5C.1`–`5C.3`). `thm_6a_pigeonhole_topic_capacity` (`6A.6`) and the five `5B` Fibonacci-BPE theorems (`5B.1`–`5B.5`) are out of Paper 10's scope and maintained here as standalone companion results.
- **Sibling reuse (`lean4_serving_control`):** [`../lean4_serving_control/ServingControlCoreSpec.lean`](../lean4_serving_control/ServingControlCoreSpec.lean) references `thm_5c_batch_union_monotonicity_and_bounds` rather than duplicating it.

## 3. Explicit Modeling, Asymptotic & Empirical Boundaries Outside Lean

1. **Idealized zero-overhead roofline & empirical operating points (Target 6A):**
   - `tDense`, `tPlain`, `tSerial`, and `tGlobal` formalize a normalized zero-overhead DRAM/compute roofline for all `B > 0`; no literal `B > 8` threshold appears as a Lean constant (`B = 16` appears in `5C.3`, `B ≤ 32` and `B ≤ 128` in `6A.5`).
   - The `1 / meanActiveDensity M` speedup cap in `6A.4` is proved specifically for unpadded `B_tilde = B` (padded `B_tilde > B` can exceed `1 / p̄`, as demonstrated by the negative control in [`verify_suite2.py`](verify_suite2.py)).
   - The constants `f_down = 0.269` (Gemma 4), `f_down = 0.189` (Qwen 3.5), `s_target = 1.15`, `M_ridge = 66` (M5 Max), and `M_ridge = 22.7` (M4 Pro) are external empirical profiling inputs.
   - The `B ≤ 128` (M5 Max) and `B ≤ 32` (M4 Pro) impossibility clauses in `6A.5` take `S_down ≤ max 1 (B / M_ridge)` as a hypothesis, which corresponds to saturated batch union `U = 1` (if `U < 1`, e.g. `U = 1/2`, `B = 128` is not blocked by the roofline bound).
2. **Fibonacci BPE asymptotic bridge, merge rule & `rPsi` convention (Target 5B-alg):**
   - `thm_5b_fibonacci_bpe_omega_m_growth` proves `2m + 2 ≤ rPsi` in the Fibonacci index `m`, without formally proving the length bound `(mergePair 1 1 3 (fibWord (2 * m))).length ≤ F_{2m+2} = O(φ^{2m})` that translates `Ω(m)` into `Ω(log N)` inside Lean.
   - The unmerged baseline `rPsi (withSentinel (fibWord (2 * m))) SA = 4` is certified only on finite witnesses `k = 4, 6, 8` (`5B.5`), not universally for all `m`.
   - The all-`m` lower bound (`5B.4`) applies to the fixed single rule `mergePair 1 1 3` (`aa ↦ 3`), which is **not** the most frequent pair on `fibWord (2 * m)` (single-merging the most frequent pairs `(1, 2)` or `(2, 1)` preserves `rPsi = 4`, verified as a negative control in [`verify_suite2.py`](verify_suite2.py)); moreover, `mergePair 1 1 3` also grows under UTF-8 lex order (`rPsi = 9, 11` at `k = 6, 8`). By contrast, the frequency-driven 4-merge separation (`bpe4MergeRank` growing `6, 8` vs. `bpe4Utf8Lex` staying `4`) is certified only on finite witnesses `k = 8, 10` (`5B.5`), where `bpe4MergeRank (fibWord k)` uses strictly the alphabet `{5, 6}` (so swapping `5 ↔ 6` coincides with exact UTF-8 lex order).
   - `rPsi` (`SparsityBPEDefs.lean:159-163`) counts **symbol-bounded** (`F`-character-segmented) unit-step `Ψ`-runs (`F[i] = F[i+1] ∧ Ψ(i+1) = Ψ(i) + 1`), which gives exact equality `rPsi = rBWT` (`5B.2`). Unsegmented `Ψ`-runs (omitting `F[i] = F[i+1]`) can be smaller by at most `|Σ| - 1` and coincide identically with `rPsi` on `mergePair 1 1 3 (fibWord (2 * m))`.
3. **Direct i.i.d. union formula & closed-form `shannonIvfRhoSqMax` (Target 5C-alg):**
   - `fUnion f B := 1 - (1 - f)^B` encodes the independent-query union probability directly rather than deriving an expectation over a probability space.
   - `thm_5c_batch16_collapse_and_ivf_floor` certifies only `[0, 1)` bounds and antitone monotonicity in `D_eff` for the closed-form function `shannonIvfRhoSqMax K_c D_eff := 1 - K_c^{-2 / D_eff}`; deriving this formula from Shannon isotropic Gaussian rate-distortion theory or linking it to `f_probe` is outside Lean.
