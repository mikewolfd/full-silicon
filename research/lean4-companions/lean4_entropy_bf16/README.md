# `lean4_entropy_bf16` — EC-E8 / Pair-tANS Rate-Distortion & BF16 Lossless Roofline Formalization (`fs-ihlv`, `fs-ppfk`, `fs-8mfo`, `fs-7dpm`)

Pure-`Init` (`Init.Data.Rat` only — zero Mathlib, zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms) Lean `v4.36.0` companion suite paired with two AST-audited zero-float pure-stdlib Python exact-$\mathbb{Q}$ replay checkers backing:

- **Package 1 (`fs-ihlv`):** Finite-sample plug-in entropy collision ceiling, Jacobi $E_8$ shell cardinalities and net-rate kill gate, and finite-table `Pair-tANS` frequency-floor binary-KL waste and optimal-escape kill gate.
- **Package 2 (`fs-ppfk`, `fs-8mfo`, `fs-7dpm`):** `GAAC blk64` framed bit-budget ceiling, power-of-two bitwidth and zero-exponent cliffs, Bernoulli i.i.d. zero-contamination thresholds, `SplitZip Top-16` vs. `LoomKV v1` asymptotic storage crossover, and steady-state pipelined NVMe end-to-end dominance and exact converse.

## Contents

| Module / Script | Frozen Spec | Public Theorems / Controls | Role |
| :--- | :--- | ---: | :--- |
| [`ECE8Proofs.lean`](ECE8Proofs.lean) | [`ECE8Spec.lean`](ECE8Spec.lean) | 13 theorems | Log-free weighted AM-GM plug-in entropy ceilings (`M = 327,680` Gaussian RD witness), Jacobi $240\,\sigma_3(k)$ exact shell values (`k = 0..10`) and cubic lower bounds, `EC-E8` net-rate kill gate, full-alphabet binary-KL `Pair-tANS` floor waste (`L = 512`, `K_rare ∈ {130, 150}`), and optimal-escape kill gate. |
| [`BF16RooflineProofs.lean`](BF16RooflineProofs.lean) | [`BF16RooflineSpec.lean`](BF16RooflineSpec.lean) | 13 theorems | `GAAC blk64` `1.30x` framed bit-budget iff (`B ≤ 787`, `bwBar ≤ 185/52`), power-of-two bitwidth failure, exact zero-exponent cliff (`minE = 0`, `bw ≥ 7` / `bw = 8`), Bernoulli contamination bound (`p ≥ 1/1600` for `bwZero = 8`, `p ≥ 1/1450` for `bwZero = 7`), `SplitZip` vs. `LoomKV v1` crossover (`e7 - 3*e16 > 1/8`), and pipelined NVMe strict-win iff, dominance, converse, and Qwen3.5-4B kill point. |
| [`verify_ec_e8_exact_q.py`](verify_ec_e8_exact_q.py) | — | 5 negative controls | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay: plug-in ceiling brackets, direct pure-integer $E_8$ lattice DP parity (`k = 0..6`), Qwen3.5-4B shell+index and `Pair-tANS` histograms, KKT-certified global integer optimal `F_i ≥ 1` allocation, and 5 failing negative controls. |
| [`verify_bf16_exact_q.py`](verify_bf16_exact_q.py) | — | 5 negative controls | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay: `GAAC blk64` framing on Qwen3.5-4B & 8 Gemma-4-E2B slabs, exact `bwZero ∈ {7, 8}` zero-cliff thresholds (including `bwZero = 7` passing at `p = 1/1600` and failing at `p = 1/1500`), storage crossovers, pipelined NVMe dominance/converse, and 5 failing negative controls. |
| [`lean-toolchain`](lean-toolchain), [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json) | — | — | Pinned toolchain (`leanprover/lean4:v4.36.0`) and zero-dependency pure-`Init` Lake targets (`ECE8Proofs`, `BF16RooflineProofs`). |

All 26 frozen theorems compile with zero `sorry`/`admit`/`native_decide`/custom axioms (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`, with `e8_shell_count_exact` axiom-free), pass `leanchecker`, and reject opaque-conclusion vacuity probes across all 26 theorems.

## One-Command Verification

From the repository root:

```bash
python3 research/lean4-companions/verify_all_lean.py --suite entropy_bf16 --vacuity
```

Or run the zero-float pure-stdlib Python verifiers directly:

```bash
python3 -S -B research/lean4-companions/lean4_entropy_bf16/verify_ec_e8_exact_q.py
python3 -S -B research/lean4-companions/lean4_entropy_bf16/verify_bf16_exact_q.py
```

## Formalization Scope Card

### 1. Machine-Checked in Pure-`Init` Lean 4.36 (26 Frozen Theorems)

| Module | Theorem | Exact Statement Proved in Lean |
| :--- | :--- | :--- |
| `ECE8` | `active_card_le_samples` | `finActiveCount c ≤ finSum c` for all `c : Fin K → Nat`. |
| `ECE8` | `plugin_entropy_le_alphabet_ceiling` | Log-free weighted AM-GM ceiling `∏_{c_i > 0} (M / c_i)^(c_i) ≤ (finActiveCount c)^M` for `∑ c_i = M > 0`. |
| `ECE8` | `plugin_entropy_le_log2_samples` | `finProdInvFreq M c ≤ M^M` for `∑ c_i = M > 0`. |
| `ECE8` | `plugin_entropy_strict_lt_of_collision` | Strict inequality `finProdInvFreq M c < M^M` whenever `∃ i, 2 ≤ c i`. |
| `ECE8` | `plugin_ceiling_violates_shannon_rd_327680` | Exact rational/power chain `327680^3 < 2^55`, `2^93 < 10^28`, `55/24 < 253/100 < (381/500)*(93/28)`, and `(finProdInvFreq 327680 c)^3 < (2^55)^327680`. |
| `ECE8` | `e8_shell_count_exact` | Pure-kernel evaluation of `e8ShellCount k` (`if k = 0 then 1 else 240 * sigma3 k`) for `k = 0..10` and strict power-of-two lower bounds `2^7 < N_1, ..., 2^18 < N_10`. |
| `ECE8` | `e8_shell_count_cubic_lower` | `240 * k^3 ≤ e8ShellCount k` for `k ≥ 1`, and `240 * (k^3 + 1) ≤ e8ShellCount k` for `k ≥ 2`. |
| `ECE8` | `ec_e8_net_rate_exceeds_kill_gate` | Parametric rational net-rate bounds (`rawRate + 16/g + hdrOverhead`) for `g ∈ {64, 128}` against `3.00 bpw` and the `2.70 bpw` (`0.30 bpw` savings) gate. |
| `ECE8` | `pair_tans_floor_waste_states` | State-space theft: `K_rare ≤ L_rare`, `L_useful + K_rare ≤ L`, and `L_useful / L ≤ 1 - K_rare / L` under `F_i ≥ 1` on `isRare`. |
| `ECE8` | `pair_tans_floor_waste` | Full-alphabet log-free binary-KL floor-waste lower bound: `2^(M * D_KL(Bern(C_u/M) || Bern((L - K_r)/L))) * finProdInvFreq M c ≤ finProdCodeLen L (fun _ => true) c F` when `M * (L - K_r) ≤ C_u * L`. |
| `ECE8` | `pair_tans_L512_K150_waste_gt_0p15` | Operating-point composition (`L = 512, K_rare = 150, P_u ≥ 24/25`): `2^(15*M) * (finProdInvFreq M c)^50 < (finProdCodeLen 512 true c F)^50` (`> 0.30` bits/pair = `> 0.15` bpw). |
| `ECE8` | `pair_tans_L512_K130_qwen35_waste_gt_0p13` | Operating-point composition (`L = 512, K_rare = 130, P_u ≥ 29/30`): `2^(39*M) * (finProdInvFreq M c)^150 < (finProdCodeLen 512 true c F)^150` (`> 0.26` bits/pair = `> 0.13` bpw). |
| `ECE8` | `optimal_pair_tans_fails_gate` | Parametric rational bound: `rawRate ≥ 2807/1000` and `hdrOverhead ≥ 0` with `g = 128` FP16 scales yields net rate `> 2.70 bpw` (`< 0.30 bpw` savings vs. `3.00 bpw`). |
| `BF16Roofline` | `gaac_ratio_ge_1p30_iff` | `13/10 ≤ 1024 / B ↔ 13 * B ≤ 10240` for `B : Rat`, `B > 0`. |
| `BF16Roofline` | `gaac_nat_blk_bits_le_787_iff` | `13/10 ≤ 1024 / B ↔ B ≤ 787` for `B : Nat`, `B > 0`. |
| `BF16Roofline` | `gaac_blk64_ratio_lt_1p30_with_u32_offset` | Exact `48b` framing thresholds (`≤ 787 ↔ bwBar ≤ 227/64`; `≥ 1.30x ↔ bwBar ≤ 185/52`), failures at `bwBar ∈ {3.67, 3.86}`, and universal `12b` probe `≤ 1.349x → 48b < 1.30x`. |
| `BF16Roofline` | `gaac_pow2_bw_fails_1p30` | For `4 ≤ span < 2^bw` and `bw ≤ 8`, `3 ≤ bw ≤ pow2Bw bw`, `4 ≤ pow2Bw bw`, capping ratios at `≤ 64/51 < 1.30` (`48b`) and `≤ 32/25 < 1.30` (`32b`). |
| `BF16Roofline` | `gaac_zero_exponent_cliff` | Any valid BF16 block (`exps k < 256`, `bw ≤ 8`) with `∃ i, exps i = 0` and `∃ j, 120 ≤ exps j` forces `minE = 0`, `7 ≤ bw ≤ pow2Bw bw = 8`, `B ≥ 1008` (`≤ 64/63`), and if `∃ j, 128 ≤ exps j` forces `bw = 8`, `B ≥ 1072` (`48b`) and `B ≥ 1036` (`12b`). |
| `BF16Roofline` | `one_sub_rpow_ge_bernoulli` | Exact rational Bernoulli bound `(n * p) / (1 + n * p) ≤ 1 - (1 - p)^n` for all `n : Nat` and `0 ≤ p < 1`. |
| `BF16Roofline` | `gaac_zero_fraction_critical_threshold` | Exact critical block-contamination iff for general `(F, bw0, bwZero, q)`, plus `F = 32, bw0 = 3.67` i.i.d. kills for all `p ∈ [1/1600, 1)` (`bwZero = 8`) and `p ∈ [1/1450, 1)` (`bwZero = 7`). |
| `BF16Roofline` | `splitzip_vs_loomkv_storage_crossover` | `splitzipBytes e16 < loomBytes e7 ↔ e7 - 3 * e16 > 1/8` (and `e7 > 1/8` at `e16 = 0`). |
| `BF16Roofline` | `loomkv_strictly_smaller_on_narrow_slabs` | For `0 ≤ e7 ≤ 6/100` and `0 ≤ e16`, `loomBytes e7 < splitzipBytes e16` and `2 / splitzipBytes e16 < 2 / loomBytes e7`. |
| `BF16Roofline` | `pipelined_strict_win_iff` | Exact steady-state pipelined strict-win iff: `tPipe N c2 R_src R_dec2 < tPipe N c1 R_src R_dec1 ↔ (c1 < c2 ∧ c1 * R_src < R_dec2) ∨ (R_dec1 < c2 * R_src ∧ R_dec1 < R_dec2)`. |
| `BF16Roofline` | `pipelined_nvme_dominance` | If `c1 * R_ssd ≤ R_dec1` and `c2 < c1`, then `tPipe N c1 R_ssd R_dec1 < tPipe N c2 R_ssd R_dec2` for every `R_dec2 > 0`. |
| `BF16Roofline` | `pipelined_nvme_converse` | Both sufficient regimes (`c1 < c2 ∧ c1 * R_src < R_dec2` and `R_dec1 < R_dec2 ∧ R_dec1 < c2 * R_src`) strictly beat codec 1. |
| `BF16Roofline` | `pipelined_nvme_qwen35_real_kill` | Concrete operating point (`c1 = 1.414, R_dec1 = 6.15` vs. `c2 = 1.332, R_dec2 = 30.31` at `R_ssd = 4.1`): strict slowdown exceeding `1.02x` for all `N > 0`. |

### 2. Verified Outside Lean in Zero-Float Exact-$\mathbb{Q}$ Python

The following checks run in the AST-audited pure-stdlib Python exact-$\mathbb{Q}$ verifiers (`python3 -S -B`, zero floats, zero `/` operators), **not** inside the Lean kernel:

- **Direct $E_8$ lattice shell enumeration DP (`verify_ec_e8_exact_q.py`):** Pure-integer DP enumerating `|{v ∈ E₈ : ‖v‖² = 2k}|` directly from $E_8 = D_8 \cup (D_8 + (\tfrac12)^8)$ for `k = 0..6` (`[1, 240, 2160, 6720, 17520, 30240, 60480]`), confirming exact parity with `240 * σ₃(k)`.
- **KKT-certified global integer optimal `Pair-tANS` floor allocation (`verify_ec_e8_exact_q.py`):** Exact zero-float discrete KKT certification across all `(i, j)` pairs on the embedded Qwen3.5-4B 191-pair histogram (`L = 512`), certifying global waste `≥ +0.158228 bpw` above `H/2` (strictly above the `> +0.132296 bpw` binary-KL lower bound).
- **Sharp `bwZero = 7` exact boundary (`verify_bf16_exact_q.py`):** Verifies that at `F = 32, bw0 = 3.67, bwZero = 7`, exact `1 - (1 - p)^64` **passes** `1.30x` at `p = 1/1600` (`1.300748x`, checked as Negative Control 5) and **fails** `1.30x` at `p = 1/1500` (`1.299847x`), whereas Lean proves the universal Bernoulli threshold `p ≥ 1/1450`.
- **10/10 deliberate negative controls (`5` in `verify_ec_e8_exact_q.py` + `5` in `verify_bf16_exact_q.py`):** Each false claim or boundary overclaim raises `AssertionError` as required.

### 3. Explicit Modeling, Packaging, and Provenance Boundaries

1. **Jacobi formula definition of `e8ShellCount` (`ECE8Spec.lean`):** `e8ShellCount k` is defined as `if k = 0 then 1 else 240 * sigma3 k`, encoding the classical modular-forms identity $\Theta_{E_8}(q) = E_4(q)$ rather than enumerating $E_8$ vectors inside Lean (cross-checked directly for `k = 0..6` via lattice DP in `verify_ec_e8_exact_q.py`).
2. **Pure-`Init` log-free rational boundary (`ECE8Spec.lean`):** Because the suite uses `Init.Data.Rat` without `Real.log`, `plugin_ceiling_violates_shannon_rd_327680` proves exact rational/power inequalities whose $\log_2$ interpretation uses the classical **i.i.d. Gaussian** rate-distortion lower bound $R_{\mathcal{N}}(15.24\text{ dB}) = \tfrac{381}{500}\log_2(10)$ (for non-Gaussian or correlated weights, the violation holds whenever $D_{\text{KL}}(p_X \| \mathcal{N}) + I_{\text{corr}} < \tfrac{143}{600} \approx 0.238\text{ bpw}$). Similarly, per-weight `Pair-tANS` waste bounds (`> 0.15` / `> 0.13` bpw) divide the Lean per-pair-symbol bounds (`15/50 = 0.30` and `39/150 = 0.26` bits/pair) by `2` weights per pair.
3. **Idealized quantized-frequency ANS cross-entropy (`ECE8Spec.lean`):** `finProdCodeLen` (`∏ (L / F_i)^(c_i)`) models the idealized / Benford-stationary quantized-frequency cross-entropy $\sum_i (c_i / M)\log_2(L / F_i)$ (exact for rANS and asymptotic tANS), omitting the $O(1/L)$ finite-state spread-permutation stationary-distribution residual (`< 0.002 bpw` at `L = 512`).
4. **BF16 roofline model abstractions (`BF16RooflineSpec.lean`):**
   - `gaac_zero_fraction_critical_threshold` models **i.i.d. uniform zero placement** with at least one normal element (`exp ≥ 128` for `bwZero = 8`, `exp ≥ 120` for `bwZero = 7`) in every zero-containing block; clustered zeros can produce smaller block contamination `q`.
   - `loomBytes` and `splitzipBytes` model asymptotic per-element payload bytes, omitting fixed per-slab palette/header overhead (negligible on multi-MiB slabs).
   - `tPipe` models steady-state double-buffered pipelined I/O + decode wall time, omitting 1-chunk pipeline startup/drain latency.
5. **External empirical provenance (`verify_ec_e8_exact_q.py`, `verify_bf16_exact_q.py`):** Operating-point kill theorems (`ec_e8_net_rate_exceeds_kill_gate`, `optimal_pair_tans_fails_gate`, `gaac_blk64_ratio_lt_1p30_with_u32_offset`, `pipelined_nvme_qwen35_real_kill`) take empirical rates/probe constants as parameters, and both Python replay scripts embed hardcoded integer histograms (`Qwen/Qwen3.5-4B` `layers.3.self_attn.q_proj.weight[:1024]`) and rational probe constants from untracked scratch JSON receipts (`receipt_gpu_qwen35_kv_gdn.json`, `receipt_gpu_gemma4_bellows.json`) rather than re-extracting live model checkpoints.
6. **Separate-import packaging note (root-namespace `def rpow`):** Both `ECE8Proofs` (`ECE8Spec`) and `BF16RooflineProofs` (`BF16RooflineSpec`) define `def rpow (x : Rat) : Nat → Rat` in the global root namespace to remain self-contained pure-`Init` modules with stable short theorem names. Import `ECE8Proofs` and `BF16RooflineProofs` in separate Lean files rather than together in the same environment.
