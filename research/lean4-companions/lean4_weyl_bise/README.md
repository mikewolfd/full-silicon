# `lean4_weyl_bise` — Affine Weyl Alcove Global Optimality, Construction-A BISE Minimality & 16D HiDM Formalization

Mathlib `v4.36.0` (pinned commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`) companion suite backing `fs-ohy7` and `fs-2tsy` (Open-Math Cluster 1: Groups `1A-(i)`, `1A-(ii)`, `1B-a`, and `1C-alg`). All 18 frozen specification theorems compile with zero `sorry`, zero `admit`, zero `native_decide`, zero `Lean.ofReduceBool`, and `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`, passing `lake env leanchecker` and `audit_lean_proof.py` signature/axiom/vacuity verification.

## Contents

| File | Frozen Spec | Public Theorems | Role |
| :--- | :--- | ---: | :--- |
| [`WeylBISECertData.lean`](WeylBISECertData.lean) | — | 39 (36 `decide +kernel` + 3 inductive) | Pure-`Init` (zero Mathlib imports) exact integer tables and kernel-checked certificates: 22 for `2D_4 ⊂ D_4`, `4D_4 ⊂ D_4`, and `2E_8 ⊂ E_8`; 4 for BISE Diophantine bounds (`q = 3, 5, 7`); 10 for the Depth-3 16D HiDM schedule and SRAM budget; plus 3 structural-induction soundness lemmas (`checkIndexed_getElem`, `strictlyIncNat_lt`, `checkBiseRange_sound`). |
| [`WeylBISEDefs.lean`](WeylBISEDefs.lean) | — | 2 (`mem_D4Lattice`, `mem_E8Lattice`) | Pure mathematical definitions for Euclidean fundamental-domain variance (`fdVar`, `avgDistSq`, `IsCosetEnergy`, `reflectWall`, `openAlcove`/`closedAlcove`, `IntegralLattice`, `IsLatticeCosetPartition`), concrete `D_d` / `D_4 / s D_4` / `E_8 / 2 E_8` / `e8DeepHole`, Construction-A boxes and BISE packing (`ConstructionABox`, `biseFeasible`, `biseRate`, `biseGpuLutBytes`), and 16D HiDM glue cosets and schedules (`d4GlueCoset`, `concat44`, `hidmSuperShell`, `hidmCodebook16`). |
| [`WeylBISESpec.lean`](WeylBISESpec.lean) | Frozen spec | 18 theorems | Frozen declaration signatures for Groups `1A-(i)` (7), `1A-(ii)` (5), `1B-a` (4), and `1C-alg` (2). |
| [`WeylBISEProofs.lean`](WeylBISEProofs.lean) | [`WeylBISESpec.lean`](WeylBISESpec.lean) | 18 theorems | Machine-checked Lean 4 proofs matching `WeylBISESpec.lean` declaration-for-declaration (59 total exported proof theorems/lemmas across all modules). |
| [`verification_receipt.json`](verification_receipt.json) | — | 18/18 audited | SHA-256 checksums, axiom summary across all 59 public theorems, vacuity probe results, exact rational outputs, and explicit scope boundaries. |
| [`lean-toolchain`](lean-toolchain) | — | — | Pinned toolchain (`leanprover/lean4:v4.36.0`). |

## Theorem Groups

1. **Group `1A-(i)` — Abstract 4-Step Affine Weyl Alcove Global Optimality (7 theorems):**
   `fdVar_paraboloid_identity`, `cosetEnergy_exists_unique`, `min_fdVar_eq_min_cosetEnergy`, `voronoi_bisector_integral_root`, `affine_root_reflection_preserves_cosetEnergy`, `alcove_wall_centroid_ineq`, `affine_weyl_alcove_global_optimality`.
   Proves the paraboloid / bias-variance identity, existence and uniqueness of the coset-distance energy $F(t)$, the duality $\min_{R \in \mathrm{FD}} \operatorname{Var}(R) = \min_{t \in \mathbb{R}^d} F(t)$, integrality of root Voronoi bisectors, affine root-reflection invariance of $F$, the wall reflection centroid inequality, and global optimality over all fundamental domains whenever an alcove has a constant nearest-coset selector and reflection-invariant walls whose orbit covers $\mathbb{R}^d$.
2. **Group `1A-(ii)` — Infinite Voronoi Characterizations & Exact Global Optimality Certificates (5 theorems):**
   `voronoi_D_lattice`, `voronoi_E8_lattice`, `d4_s2_global_optimality_cert`, `d4_s4_global_optimality_cert`, `e8_s2_global_optimality_and_deep_hole_cert`.
   Proves biconditional Voronoi cell characterizations for $D_d$ ($d \ge 2$) and $E_8$, constructs complete coset partitions and finite automorphism-group orbit coverings, and proves unconditional global optimality over all fundamental domains for $2D_4 \subset D_4$ ($53/32 < 9/4$), $4D_4 \subset D_4$ ($3521/512 < 117/16$), and $2E_8 \subset E_8$ ($9231/4096 < 19/8 < 195/64$, with $\|\mu\|^2 = (57/64)^2 = 3249/4096$ and deep-hole distance $\min_{w \in E_8}\|\tau_{\mathrm{dh}} - w\|^2 = 1$, refuting deep-hole optimality).
3. **Group `1B-a` — Construction-A Parity Decoupling & BISE Diophantine Minimality (4 theorems):**
   `constructionA_parity_decoupling_bijection`, `bise_diophantine_q3_unique_min`, `bise_diophantine_q5_unique_min`, `bise_diophantine_q7_no_beat_le_16`.
   Proves the exact bijection $\Lambda(C) \cap \{0, \dots, 2q - 1\}^d \simeq C \times (\mathrm{Fin}\,d \to \mathrm{Fin}\,q)$ with cardinality $|C| q^d$, unique rate minimality of $(m=5, W=8)$ ($8/5$, $512\text{ B} \le 1\text{ KiB}$) for $q=3$ over $W \le 10$ (unbeatable for $W \le 26$, first beat at $(17, 27)$), unique minimality of $(m=3, W=7)$ ($7/3$, $256\text{ B} \le 1\text{ KiB}$) for $q=5$ over $W \le 10$, and no strict beat of $3$ bits/digit for $q=7$ over $W \le 16$ (sharp at $(6, 17)$).
4. **Group `1C-alg` — Depth-3 16D `HiDM` (`Full E_8 ⊕ E_8`) Exact Cardinality, SRAM Model & Glue Embedding (2 theorems):**
   `hidm_depth3_16d_exact_cardinality_and_sram`, `hidm_e8_glue_embedding_and_witness`.
   Proves pairwise disjointness of the 9 L1 super-shells of sizes $2^{c_u}$, exact $2^{40}$ codebook cardinality, zero-remainder L1/L2 slot divisibility, schedule-derived table accounting (`T1 + T2 = 704 + 512 = 1,216 B`, honest signed-`u16` `L0 = 4,080 B`, total `5,296 B > 4,096 B`), exact $D_4^*/D_4$ diagonal glue characterization of $E_8$, the $8 + 8$ sign-orbit split of odd 4-tuples between `d4GlueCoset 2` and `d4GlueCoset 3`, injective embedding into $E_8 \times E_8$, and an explicit $2^{40}$-element witness subset $S \subseteq E_8 \times E_8$.

## Formalization & Modeling Scope Boundaries

This suite formalizes the exact Euclidean, finite-combinatorial, Diophantine, and algebraic glue-embedding theorems above. The following boundaries sit explicitly outside the Lean artifact (also recorded in [`verification_receipt.json`](verification_receipt.json)):

1. **Discrete fundamental-domain variance vs. continuous $G(\Lambda)$ (`WeylBISESpec.lean:129-166`):**
   `d4_s2_global_optimality_cert`, `d4_s4_global_optimality_cert`, and `e8_s2_global_optimality_and_deep_hole_cert` certify global optimality of discrete finite-set fundamental-domain variance `fdVar R` and coset-distance energy `F(t)` over all coset representative selections. Continuous Voronoi second moments $G(\Lambda)$ and uniqueness of the minimizer up to affine Weyl symmetry are outside the concrete certificate conclusions.
2. **16D `HiDM` existential witness vs. spherical-shell energy and hardware microarchitecture (`WeylBISEProofs.lean:3976-4060`, `WeylBISECertData.lean:1015-1026`):**
   `hidm_e8_glue_embedding_and_witness` proves existence of a $2^{40}$-element subset $S \subseteq E_8 \times E_8$ using the 1D-ray glue-coset witness `gluePt c k = glueBase c + (2k, 0, 0, 0)` rather than the 960 minimum-norm spherical-shell vectors of each $D_4 + g_c$. `hidmL0HonestSignedBytes = 4080` and `hidmTotalHonestBytes = 5296 > 4096` formalize the algebraic 2-byte/entry SRAM budget (backed by the proved $8 + 8$ odd-tuple sign-orbit split and exact L1/L2 slot divisibility), while spherical-shell quantization MSE/energy, coordinate bit-width fit, and GPU microarchitectural effects (`u = 0` collapse, LSU load chains) remain outside Lean.
3. **Full vs. sampled vacuity checks (`verify_all_lean.py`):**
   Running `verify_all_lean.py --suite weyl_bise --vacuity --vacuity-sample 3` samples the first 3/18 spec theorems. Full 18/18 spec-signature matching, 59/59 `#print axioms` checks, and opaque-conclusion vacuity probes across all 11 hypothesis-bearing spec theorems (the remaining 7 spec theorems are unconditional) were verified independently and are recorded in [`verification_receipt.json`](verification_receipt.json).

## Verification

From the repository root:

```bash
python3 research/lean4-companions/verify_all_lean.py --suite weyl_bise --vacuity --vacuity-sample 3
```
