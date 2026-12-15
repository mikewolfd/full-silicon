# Paper #9 Scope & Epistemic Verification Contract

**Title:** *Splats Spin, Codebooks Break: $\mathrm{SO}(3)$-Isotropic Lattice Quantization for 3DGS*
**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC)
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (theorem exploration, Lean 4 proof engineering, shader benchmarking scripts, and manuscript drafting; human author directed and verified all results)
**Target Venue Style:** NeurIPS / SIGGRAPH / MLSys Track B (2-column `10pt`)
**Package Directory:** `research/09-so3-isotropic-lattice-3dgs/`
**Companion Lean Suite:** `research/lean4-companions/lean4_so3_3dgs/` (`53/53` frozen spec theorems, Pure `Init`, Lean `v4.36.0`)

---

## 1. Epistemic Class Matrix (Class A / Class B / Class C)

### Class A — Pure-Kernel Lean 4.36 Formal Theorems (`../lean4-companions/lean4_so3_3dgs/`)

All **53** frozen specification theorems across the three-module suite (`SO3DesignQuantDefs.lean`, `SO3DesignQuantSpec.lean`, `SO3DesignQuantProofs.lean`) compile cleanly under `leanprover/lean4:v4.36.0` (Pure `Init`, zero Mathlib, zero `sorry`/`admit`/`native_decide`, axioms strictly within `[propext, Classical.choice, Quot.sound]`), verified 53/53 via `static`, `lake build`, `leanchecker`, and `audit_lean_proof.py` (frozen spec signature match, `#print axioms` allowlist, and **53/53** opaque-conclusion vacuity probes, SHA-256-pinned in `artifact/lean4_so3_3dgs_receipt.json`), complemented by `rat_nonvacuity_witness` and pure-stdlib zero-float exact-$\mathbb{Q}$ Voronoi/SH replay in `verify_so3_exact_q.py`:

| Paper Theorem | Lean Groups (`SO3DesignQuantSpec.lean`) | Count | Exact Scope & Boundaries |
| --- | --- | :---: | --- |
| **Theorem 1** (Spherical-$t$-Design $\mathrm{SO}(3)$ Hierarchy) | Normal forms (`3`), $D_4$ $5$-design (`8`), $E_8$ $7$-design (`7`), $BW_{16}$ $7$-design (`19`), $\Z^d$ bounds & exact moment certs (`4`) | `41` | Proves even-transitivity normal forms, $D_4$ $5$-design with degree-$6$ counterexample (`I6_F4 = 4 S_6 - 5 ||u||^2 S_4`), $E_8$ and $BW_{16}$ $7$-designs (`BW16` closes all group-action obligations constructively from generators; $D_4$/$E_8$ take `EvenMult4` and coordinate transitivity as hypotheses alongside explicit generator-preservation theorems, with $E_8$ `EvenMult6` discharged constructively from pairwise sign flips), and exact $\Z^d$ $M_2/M_4/M_6$ bounds (`1.63x`/`3.60x` at $d=16$; `1.65x`/`3.79x` at $d=48$). Continuous Voronoi integrals (`929/12960`, `110567/8553600`, `15018865/4483454976`, `251/26880`, `173/20160`) are independently replayed in exact $\mathbb{Q}$ (zero floats) by `verify_so3_exact_q.py`. |
| **Theorem 2** (SH Isotropy & Band-Splitting Obstruction) | SH addition ($\ell \le 3$) & band-splitting obstruction | `5` | Proves real SH addition theorem through $\ell \le 3$, $\mathrm{SO}(3)$ isotropy of $BW_{16}$ and irrep-aligned $E_8 \times E_8$, $\Z^{16}$ $L^4$ failure, and unconditional naive $[0..7]\,|\,[8..15]$ band-splitting failure via witness ray $(\tfrac{3}{5}, \tfrac{4}{5}, 0)$ (shift $-\tfrac{147}{250}s_2^2$). |
| **Theorem 3** ($O(3)_{\mathrm{color}} \times \mathrm{SO}(3)_{\mathrm{view}}$ Commutativity) | $O(3)$ color commutativity, covariance invariance & YCoCg failure | `2` | Proves exact Kronecker commutativity, AC covariance invariance $C_{\mathrm{ac}} C_{\mathrm{ac}}^\top$ under $D(R)$, Frobenius norm preservation, and non-orthogonality of linear YCoCg (`(U^T U)_{00} = 3/8 != 1`). |
| **Theorem 4** (240-Root $E_8$ First-Shell $7$-Design) | `e8_first_shell_240_spherical_7_design` | `1` | Proves all 240 roots of $E_8$ satisfy $\sum \langle r,u\rangle^{2m} = (60, 36, 30)\|u\|_2^{2m}$ for $m=1,2,3$. (128-bit wire-rate layout is a codec specification verified by bit-exact CPU/GPU tests, not a Lean theorem.) |
| **Theorem 5** (Even-$M$ Central-Symmetry Impossibility) | Involution parity, even-power parity, impossibility | `3` | Proves no injective even-cardinality codebook ($M^d$ for even $M \ge 2, d \ge 1$) can both contain $0$ and be centrally symmetric. |
| **Non-Vacuity** | `rat_nonvacuity_witness` | `1` | Instantiates the ordered-field typeclass hypotheses concretely over $\mathbb{Q}$. |
| **Total** | `SO3DesignQuantSpec.lean` | **`53`** | 1-to-1 match with Table 8 of `main.tex`. |

### Class B — Archived Empirical & Hardware Receipts (`artifact/*.json`)

- **Real-scene `.ply` compression & rigid $\mathrm{SO}(3)$ rotation (`artifact/real_ply_results.json`):** `mipnerf360_bonsai`, `tnt_truck`, and `db_playroom` ($50{,}000$ strided splats each, canonical + $64$ random $\mathrm{SO}(3)$ rotations).
- **End-to-end Zwicker EWA rendering (`artifact/rendered_3dgs_ssim_results.json`):** `mipnerf360_bonsai` ($64{,}552$ visible splats, 8-view $360^\circ$ orbit): frozen $k$-means RVQ drops $-3.23\,\mathrm{dB}$ ($44.68 \to 41.45\,\mathrm{dB}$) while `SO3-E8-16B` stays invariant ($45.41 \to 45.17\,\mathrm{dB}$ opponent, $45.98 \to 45.78\,\mathrm{dB}$ Legal-Voronoi KLT, beating rotated RVQ by $+3.72$ to $+4.33\,\mathrm{dB}$).
- **Paired-ABBA Metal GPU benchmarks (`artifact/metal_16b_receipt.json` Apple M4 Pro; `artifact/metal_16b_receipt_m5.json` Apple M5):** Timed `FullDeg3` (`33_11_11`) kernel achieving $3.23\times$–$3.88\times$ vs. FP32 ($2.14\times$–$2.33\times$ vs. FP16) at $N=1\mathrm{M}$ splats, $\max|\Delta\mathrm{RGB}| = 2.980\times 10^{-7}$ on both profiles (`mean 2.782e-8` logged on `33_11_11`), and $0.00\,\mathrm{MiB}$ swap delta.
- **Synthetic 100K PBR, Voronoi boundary-tie audit, & analytical shader roofline (`artifact/high_rate_100k_results.json`, `artifact/bench_results.json`, `artifact/bench_dc_ac_results.json`, `artifact/so3_e8_16b_v2_results.json`, `artifact/voronoi_tie_audit_receipt.json`, `artifact/probe3_16b_and_disagg_results.json`):** Includes `462,144/462,144` bit-exact roundtrip verification per `43_11_10` variant on the 100K PBR v2 suite (plus separate 100K `FullDeg3` parity/roundtrip verification in the Metal harness), exact $E_8/4E_8$ unshifted `cvp(y/4)==0` tie inflation (`1.98x`, `+1.34/+1.43 dB` on 15K PBR), and the analytical `BW16` ALU roofline estimate (`15,360` lc/splat, `3.74x–4.03x` slower than FP32).

### Class C — Explicit Non-Claims & Honest Boundaries

1. **Low-KLT scenes:** On low-KLT `db_playroom` ($+1.89\,\mathrm{dB}$ KLT gain, `73.53%` luma share), `DC10 + XORT-2.25b AC-Sort` ($38.59\,\mathrm{dB}$) beats `SO3-E8-16B Legal-Vor KLT` ($38.01\,\mathrm{dB}$).
2. **`BW16` analytical shader roofline kill:** Analytical ALU roofline modeling (`artifact/probe3_16b_and_disagg_results.json`) estimates `BW16-V2b` at $\sim 15{,}360\text{ lc/splat}$ ($3.74\times$--$4.03\times$ slower than FP32 full preprocessing on Apple M4 Pro / M5), making inline $BW_{16}$ CVP unsuitable for real-time shaders despite optimal 16D spherical $7$-design geometry.
3. **Frozen vs. re-fitted $k$-means RVQ:** Frozen codebooks (`[frozen-xfer]`) drop $-3.93\,\mathrm{dB}$ on `bonsai` ($-3.79\,\mathrm{dB}$ on `truck`; $-3.23\,\mathrm{dB}$ EWA-rendered `bonsai`), leaving `SO3-E8-16B` ahead by up to $+5.94\,\mathrm{dB}$ view-sampled ($+4.33\,\mathrm{dB}$ rendered); per-scene re-clustering restores static accuracy at a $4.0$--$4.4\,\mathrm{s}$ (50K splats) training cost.
4. **Small-$N$ Metal launch floor:** At $N=100\mathrm{K}$ splats on Apple M4 Pro ($0.279\,\mathrm{ms}$, $0.89\times$ vs. FP32), kernel dispatch overhead dominates DRAM savings.
