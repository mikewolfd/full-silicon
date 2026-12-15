# Paper #10 Scope & Epistemic Verification Contract

**Title:** *Exact Obstructions in Sub-4-Bit Neural Compression: Lattices, Trellises, Entropy, and Memory*
**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC)
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (theorem exploration, Lean 4 proof engineering, exact-$\Q$ / numerical verifier scripting, and manuscript drafting; human author directed and verified all results)
**Target Venue Style:** IEEE TIT / JMLR / Mathematics of Computation Track A (single-column `10pt`)
**Package Directory:** `research/10-exact-obstructions-sub-4-bit-compression/`
**Companion Lean Suites:** `research/lean4-companions/{lean4_nested_lattice,lean4_quant_geometry,lean4_entropy_bf16,lean4_xor_trellis,lean4_kv_memory,lean4_sparsity_bpe,lean4_hetero_compiler}/` (`70` directly backing headline theorems + `63` supporting public `NestedLatticeProofs` lemmas within `187` cataloged declarations across 7 Lean `v4.36.0` suites)

---

## 1. Epistemic Class Matrix (Class A / Class B / Class C)

### Class A — Pure-Kernel Lean 4.36 Formal Theorems (`70` Headline + `63` Supporting Lemmas / `187` Cataloged)

All seven companion suites compile cleanly under `leanprover/lean4:v4.36.0` with zero `sorry`/`admit`/`native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, independent `leanchecker` replay, and frozen spec-signature checks across all six spec-backed suites (recorded in `research/lean4-companions/receipts/standard.json` together with `receipts/sparsity_bpe.json` which supersedes the repaired `sparsity_bpe` verifier path in `standard.json`). Opaque-conclusion vacuity coverage is sampled/suite-specific: `receipts/smoke_vacuity.json` samples 1 theorem per module across all 7 suites, `lean4_sparsity_bpe/verification_receipt.json` probes `14/14`, `lean4_kv_memory/verification_receipt.json` probes `24/24`, and `lean4_nested_lattice/blind_audit/run_vacuity_v2.py` probes `6` of the `12` headline `NestedLatticeProofs` theorems.

| Paper Result | Companion Suite | Headline / Suite | Exact Scope Notes |
| --- | --- | :---: | --- |
| **Theorem 1** (Voronoi Non-Rep-Tile & Variance Floors) | `lean4_nested_lattice/` | `12 (+63) / 75` | Pure `Init`. Proves $\Q^d$ rep-tile cover and pairwise strict-interior disjointness for $2\Z^d \subset \Z^d$, non-rep-tile for $D_4, E_8$ under all rational $\sqrt{2}$-similarities and rational $\alpha > 1$ (lattice-aligned $C$), and sharp $\Var(C) \ge 3/4, 1$ (via 10-point simplex vs. $7K_2+2K_1$ heavy-edge dichotomy). Conway–Sloane Voronoi second moments enter as classical rational constants. |
| **Theorem 2** ($BW_{16}$ Collapse & $L_5/16\phi_{32}(D_8^4)$ Escape) | `lean4_quant_geometry/` | `4 / 24` | Pure `Init` + Mathlib. Proves $10{,}321{,}920$ symmetries, $2^{-11}$ truncation survival, $[\Z^{32}:L_5]=2^{43}$, $[L_5:16\phi_{32}(D_8^4)]=2^{105}$, single-flip pair-centered optimality (`<=`, ties possible at $w_r = -16$), and $f_\theta < (4-4^{1-\theta})/3$. Remaining 20 suite theorems are out of scope. |
| **Theorem 3(i–iii)** (Plug-In Ceiling, $E_8$ Shells, Pair-tANS Waste) | `lean4_entropy_bf16/` (`ECE8Spec.lean`) | `13 / 26` | Pure `Init`. Idealized quantized-frequency ANS model (omitting $<0.002\text{ bpw}$ $O(1/L)$ spread residual); $\DKLtwo$ in bits; includes optimal-escape `Pair-tANS` kill gate (`>= 2.807 + 1/8 > 2.70 bpw`); Jacobi $\Theta_{E_8}=E_4$ cross-checked by DP in `verify_ec_e8_exact_q.py`. 13 `BF16RooflineSpec` theorems are out of scope. |
| **Theorem 3(iv), Theorem 4** (`UFP8_E4M4`, Rate-1/1 Trellis, Roofline) | `lean4_xor_trellis/` | `12 / 12` | Pure `Init`. Hardware specs (`1280`, `1.62`, `120`, `95`, `207.8`, `246`) and decoder bit-op counts (`0.5625`, `0.375`) are external parameterized inputs to the rational roofline; `8x` proves standalone `Nat` arithmetic `2^(s+3) = 8 * 2^s`; Lean certifies the $N=3$ cyclic witness (`3 | N` generalizes via $(1,1,0)^{N/3}$). |
| **Theorem 5** (Half-Bit KV Floor, $\sinh^2(\eta_0)$, Causal-Fano) | `lean4_kv_memory/` | `13 / 24` | Mathlib. Proves `4b`, `4a` (`max` box duality), and `4c2` (concavity of $H_2$) groups in full. 11 `5a` Ward–RAHT/Ky Fan theorems are out of scope. |
| **Theorem 6** (Universal $B > 8$ Dense Sparsity Collapse) | `lean4_sparsity_bpe/` | `8 / 14` | Mathlib. Proves `6a` (5 theorems) and `5c` (3 theorems). `thm_6a_pigeonhole_topic_capacity` and 5 `5b` Fibonacci-BPE theorems are out of scope. |
| **Theorems 7–8** (Cascaded Repack, MoE SLC, Anti-Lobotomy, Domain Wall) | `lean4_hetero_compiler/` | `8 / 12` | Pure `Init` + Mathlib. Lean certifies $8 w_E < 16\,\mathrm{MiB} < 20 w_E < 24\,\mathrm{MiB}$ and unique $B^\star$ under $W(1) \le C_{\mathrm{SLC}} < \lim W(B)$, $\DKL$ in nats for Pinsker, and proportional $\Rightarrow$ equality for waterfilling. Tier-2 `verify_hetero_compiler_1e5.py` instantiates Zipf($s=1.0$) giving $B^\star=3$ (M5) and $B^\star=5$ (M4 Pro). 4 EvoPress/mixed-batch theorems are out of scope. |

### Class B — Tier-2 Exact-$\Q$ / Float64 Verifiers & Tier-3 Archived LLM Receipts

- **Standalone zero-float exact-$\Q$ checkers (`python3 -S -B`):** `verify_ec_e8_exact_q.py` (`EC-E8`/`Pair-tANS`, 5/5 + 5 negative controls) and `verify_xor_trellis_exact_q.py` (`XOR-Trellis`, Parts 1–3 + 5 negative controls).
- **Tier-2 float64 numerical / Monte Carlo replay checkers:** `verify_theorem3_stdlib.py` (Lean audit + float64 `stage0_v2_results.json` receipt invariant checker) and `verify_hetero_compiler_1e5.py` ($10^5$ float64 trials/cluster, `0` violations, archived in `nonvacuity_1e5_receipt.json`).
- **Tier-3 Archived LLM Receipts (`artifact/`):**
  - `artifact/stage0_gpu_all32_kl_receipt.json`: 32-layer `Qwen3.5-4B` disjoint FP64 KL on `cal_score_32x256` and `cal_score_8x256` under `Block-LDLQ(128)`, `0.0000%` wrap rate, `0.0` GPU–CPU parity MSE diff, `0.0 MiB` swap delta.
  - `artifact/stage0_fs_iu9u_10layer_receipt.json`: 10-layer `Qwen3.5-4B` Stage-0 receipt certifying `69.99%` zero-flip blocks (`mean_zero_flip_blk_frac = 0.6999`) and `0.0%` wrap rate.
  - `artifact/receipt_w3_qwen4_f12.json`: 40-layer `Qwen4-35B-A3B` MoE sensitivity receipt certifying `0/40` layers satisfy $f_{1/2} < 2/3$ (minimum frequency share `0.7666`).

### Class C — Explicit Non-Claims & Honest Boundaries

1. **Shrunk-coset & irrational-dilation scope:** Theorem 1 rules out pure-lattice rep-tiles over $\Q^d$ under rational $\sqrt{2}$-similarities and rational $\alpha > 1$ (lattice-aligned $C$); non-lattice shrunk-coset decoding cuts Coarse-First dB excess by $41\%$--$45\%$ on $+0.5$-bit $\phi D_4 / \phi E_8$ ($6\%$--$23\%$ on dyadic $2\Lambda$) and sits outside pure-lattice coding; irrational dilations remain open.
2. **Non-Gaussian entropy escape:** Heavily non-Gaussian/ultra-sparse sources with $\DKLtwo(p_X\|\mathcal{N}) + I_{\mathrm{corr}} > 0.238\text{ bpw}$ can escape Theorem 3(i) if table sizes scale past $L=512$.
3. **High-compute GPU flip:** Theorem 4(iii) explicitly demonstrates via its $\ell_{\max} = 128/9$ negative control that multiply-based trellises become DRAM-bound on GPUs with $3\times$ higher compute-to-bandwidth ratio than Apple Silicon.
4. **Dense vs. Zipfian MoE scope:** Uniform $3.500\text{-bpw}$ $L_5/16\phi_{32}(D_8^4)$ paired with `Block-LDLQ(128)` wins on equalized dense projections ($f_{1/2} < 2/3$), whereas bare uncompensated RTN and strongly Zipfian MoE layers ($0/40$ `Qwen4-35B-A3B` layers satisfy $f_{1/2} < 2/3$) remain 2-tier domains.
