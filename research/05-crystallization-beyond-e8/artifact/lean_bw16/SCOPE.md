# Formalization & Verification Scope Card (`lean_bw16`)

**Toolchain:** `leanprover/lean4:v4.36.0` (Lake `5.0.0`, cached `Mathlib v4.36.0`, pinned rev `fc4f59e5`)  
**Trusted Computing Base (Proved Suites):** Lean 4.36 kernel (cross-checked by `leanchecker`, plus `leanchecker-paranoid` and Rust kernel `nanoda_bin 0.4.17` on archived Wave-2 M1 receipts) + standard axioms strictly within `{propext, Classical.choice, Quot.sound}`. **Zero** `sorry` / `admit` in all built targets (`defaultTargets`), **zero** `native_decide` (`Lean.ofReduceBool` / `Lean.trustCompiler`), **zero** custom axioms, **zero** `unsafe` / `implemented_by` / `extern`.

*(Note: Paper #2/#3 `Thm4D1` formalizations live in their own sibling suites `../../../02-routers-cut-your-bits-in-half/artifact/lean/` and `../../../03-keys-arent-spheres/artifact/lean/`, not in `lean_bw16/`.)*

---

## 1. Executive Status Matrix

| Suite | Lean Modules | Proved vs. Open | Verification Status |
| :--- | :--- | :--- | :--- |
| **Suite A (`BW16FarkasAll1007` — 1,007-Dual / 10-Shard Farkas Suite)** | `BW16FarkasShardDefs.lean`, `BW16FarkasNormals.lean`, `BW16FarkasS00.lean`–`S09.lean`, `BW16FarkasAll1007{Data,Spec,}.lean` | **4 frozen master theorems + 10 shard soundness suites + geometric/algebraic soundness bridges** (`0 sorry`) | **PASS** — binds all `1,007` exact-integer Farkas duals (`14` `parallelEmpty`, `5` `emptyFace`, `988` `lowerDimFace`) directly to first-principles `BW₁₆ = RM(1,4) + 2 D₁₆` and `InBW16VoronoiFacetF12`; pure-kernel `decide +kernel`; standard axioms only; `leanchecker`, `leanchecker-paranoid`, Rust `nanoda_bin` (`623,383` NDJSON lines, `0` errors), and `audit_lean_proof.py --vacuity-check` PASS (`SC-A1`–`SC-A3` below). |
| **Suite A-Legacy (`BW16FarkasShard` — Wave-1 100-Dual Canary Subset)** | `BW16FarkasShard{Defs,Data,Spec,}.lean` | **3 frozen shard theorems** (`0 sorry`; all 100 certs verbatim in `S00`–`S09`) | **PASS** — retained for continuity and included in `defaultTargets`; `lake build` and `leanchecker` PASS (`SC-A3` below). |
| **Suite B (`D4LiuW2M1Proofs` — $D_4$ Exact NSM & Minkowski Upper Bound)** | `D4LiuDefs.lean`, `D4LiuW2M1Spec.lean`, `D4LiuW2M1Proofs.lean` | **4 frozen theorems** (`0 sorry`; closes `D4LiuSpec` #1, #2, #8 + upper half of #5) | **PASS** — exact $D_4$ characterization & covolume `2`, genuine 4D Lebesgue NSM $G(D_4) = \frac{13}{120\sqrt{2}}$, 2D hexagonal recovery $G(A_2) = \frac{5}{36\sqrt{3}}$, and finite-cardinality Minkowski upper bound `voronoiFacetCount B ≤ 2 * (2 ^ d - 1)`; standard axioms only; `leanchecker`, `leanchecker-paranoid`, and `audit_lean_proof.py --vacuity-check` PASS (`SC-B1`, `SC-B3` below). |
| **Suite C (`D4LiuW2M2Proofs` — Minkowski Two-Sided, Ajjanagadde & Liu Theorem B)** | `D4LiuDefs.lean`, `D4LiuMinkowski.lean`, `D4LiuAjjanagadde.lean`, `D4LiuThmB.lean`, `D4LiuW2M2Spec.lean`, `D4LiuW2M2Proofs.lean` | **4 frozen theorems** (`0 sorry`; closes `D4LiuSpec` #4, #5, #6, #7 verbatim) | **PASS** — proves `ajjanagadde_circular_cone_concavity`, two-sided `minkowski_voronoi_facet_bound` (`2 * d ≤ m ≤ 2 * (2 ^ d - 1)`), general-$d$ `liu_theorem_B_facet_lower_bound`, and `liu_theorem_B_universal_lower_bound` (`G_sphere d < G_liu_univ d ≤ latticeNSM d B`); standard axioms only; `leanchecker` and `audit_lean_proof.py --vacuity-check` PASS (`SC-B1`–`SC-B3` below). |
| **Challenge Spec (`D4LiuSpec.lean`)** | `D4LiuDefs.lean`, `D4LiuSpec.lean` | **7/8 theorems proved verbatim** in Suites B & C; **1/8 open stub** (`liu_theorem_A_d4_global_optimality`) | **ISOLATED OPEN STUB (`fs-xmhb` Part C)** — `D4LiuSpec.lean` is excluded from `defaultTargets`; only Liu's external SOS Theorem A (`liu_theorem_A_d4_global_optimality`) remains unproved (`SC-B2` below). |
| **Half-2 Exterior & Interior Positivity (`../lean_bw16_half2/`)** | Separate sibling suite `../lean_bw16_half2/` (`BW16Half2Proofs`, `BW16InteriorBall`, `BW16InteriorGlue`; external `~607 MiB` bundle for `BW16Half2Master` / `BW16InteriorMaster`) | **Initial $T_8$ 12,922-leaf gate KILLED; superseded by `L_5` 538-orbit + interior global stack** | **SUPERSEDED BY `../lean_bw16_half2/`** — `../lean_bw16_half2/` proves `H2-0..H2-3`, `cov_BW16_le_6`, `L_5` tiling with `2^{40}` Burnside checksum, `H2-4` reduction, `34`-module punctured interior ball (`../lean_bw16_half2/BW16InteriorBall.lean`), and periodicity join (`../lean_bw16_half2/verify/positivity/BW16InteriorGlue.lean`) in-repo, with the `67`-shard `529/529`-orbit discharge of `H2-4` (`../lean_bw16_half2/verify/positivity/H2-4.json`) and global join `bw16_nondual_pos` (`../lean_bw16_half2/verify/positivity/BW16-positivity.json`) archived in external source bundle [`BW16-global-positivity-source.tar.gz`](https://github.com/mikewolfd/full-silicon/releases/download/paper-5-bw16-positivity-v1/BW16-global-positivity-source.tar.gz) (GitHub Release [`paper-5-bw16-positivity-v1`](https://github.com/mikewolfd/full-silicon/releases/tag/paper-5-bw16-positivity-v1), SHA-256 `d4e0973f...1471` in `../lean_bw16_half2/verify/positivity/BW16-global-positivity-source.sha256`). |

---

## 2. Complete Inventory of Proved & Open Declarations

### 2.1 Suite A — `BW16FarkasAll1007` (1,007 Farkas Duals across 10 Shards)

First-principles definitions and soundness bridges in `BW16FarkasShardDefs.lean`:
- **`rm14Bit`, `rm14Codeword`, `InD16`, `InBW16`, `isInBW16`, `isInBW16_sound`:** Barnes–Wall lattice $\mathrm{BW}_{16} = \mathrm{RM}(1,4) + 2 D_{16} \subset \mathbb{Z}^{16}$ (minimal squared norm $8$, kissing number $4{,}320$, covolume $2^{12} = 4{,}096$).
- **`v12BW16`, `v12BW16_in_BW16`, `v12BW16_norm_sq`:** Explicit norm-12 lattice vector $(-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, \dots, 0) \in \mathrm{BW}_{16}$.
- **`InBW16VoronoiFacetF12`, `zero_in_BW16VoronoiFacetF12`:** Translated norm-12 Voronoi facet $F_{v_{12}} - \tfrac{1}{2}v_{12} = \{y \in v_{12}^\perp : \forall w \in \mathrm{BW}_{16},\ \langle w, y + \tfrac{1}{2}v_{12}\rangle \le \tfrac{1}{2}\|w\|^2\}$, with explicit non-vacuity witness $y = 0$.
- **`IsBW16F12Halfspace`, `checkBW16F12Halfspace_sound`, `isBW16F12Halfspace_valid_on_facet`:** Characterizes the three $\mathrm{BW}_{16}$ neighbor families ($6w - 3v_{12}$ for $\|w\|^2=8, \langle w,v_{12}\rangle=6$; $3w - v_{12}$ for $\|w\|^2=8, \langle w,v_{12}\rangle=4$; $3w - 2v_{12}$ for $\|w\|^2=12, \langle w,v_{12}\rangle=8$, RHS $6$) and proves $\langle N, y\rangle \le 6$ for every $y \in F_{v_{12}} - \tfrac{1}{2}v_{12}$.
- **`FarkasCertSound`, `checkFarkasCert_sound`:** Transfers exact integer Farkas checks directly to geometric non-existence (`parallelEmpty`, `emptyFace`) or strict dimension drop with independent `forcedNormal` and `nullWitness` (`lowerDimFace`) on `InBW16VoronoiFacetF12`.

Frozen master theorems in `BW16FarkasAll1007Spec.lean` / `BW16FarkasAll1007.lean` (backed by 387 valid normals in `BW16FarkasNormals.lean` and 10 pure-kernel `decide +kernel` shards `BW16FarkasS00.lean`–`S09.lean`):
1. `bw16_farkas_all1007_all_valid`: `bw16FarkasAll1007.length = 1007 ∧ bw16FarkasAll1007.all checkFarkasCert = true`.
2. `bw16_farkas_all1007_all_f12_bound`: `bw16FarkasAll1007.all checkBW16F12Binding = true`.
3. `bw16_farkas_all1007_type_counts`: `14` `isParallelEmpty`, `5` `isEmptyFace`, `988` `isLowerDimFace` (matching `../receipts/bw16_f12_farkas_receipt.json`).
4. `bw16_farkas_all1007_sound`: `∀ c ∈ bw16FarkasAll1007, FarkasCertSound c`.

Legacy Wave-1 100-dual subset in `BW16FarkasShardSpec.lean` / `BW16FarkasShard.lean`:
- `bw16_farkas_shard100_all_valid`, `bw16_farkas_shard100_all_f12_bound`, `bw16_farkas_shard100_sound` (all 100 certificates appear verbatim inside `BW16FarkasS00`–`S09`).

### 2.2 Suites B & C — `D4LiuSpec.lean` Closure Status (7/8 Proved Verbatim, 1/8 Open)

Shared `0 sorry` definitions live in `D4LiuDefs.lean` (lattice points, covolume, Voronoi cell, Lebesgue NSM, similarity, strict Voronoi-relevant vectors, facet count, $D_4$ basis, unit ball volume, sphere area, $G_{\mathrm{sphere}}$, circular-cone solid angle/volume/NSM/radius, `gCone`, `liuFacetBound`, `G_liu_univ`).

| # | `D4LiuSpec.lean` Theorem | Status | Proving Module | Mathematical Statement |
|---:|---|---|---|---|
| 1 | `d4_lattice_characterization` | **PROVED** | `D4LiuW2M1Proofs.lean` | $|\det(\mathrm{D4Basis})| = 2$ and $\Lambda(\mathrm{D4Basis}) = \{x \in \mathbb{Z}^4 : \sum x_i \in 2\mathbb{Z}\}$. |
| 2 | `d4_nsm_exact` | **PROVED** | `D4LiuW2M1Proofs.lean` | `latticeNSM 4 D4Basis = 13 / (120 * √2)` via 4D Lebesgue integration of the 24-cell Voronoi region. |
| 3 | `liu_theorem_A_d4_global_optimality` | **OPEN (`sorry` stub)** | `D4LiuSpec.lean` only (`fs-xmhb` Part C) | $G_{D_4} \le G(\Lambda)$ for every full-rank 4D lattice, with equality iff `IsSimilarLattice D4Basis B`. |
| 4 | `ajjanagadde_circular_cone_concavity` | **PROVED** | `D4LiuW2M2Proofs.lean` (`D4LiuAjjanagadde.lean`) | For $d \ge 2$, $\Omega \mapsto (g_{\mathrm{cone}}(d, \Omega))^{-d/2}$ is concave on $(0, \mathrm{Area}(S^{d-1})/2)$. |
| 5 | `minkowski_voronoi_facet_bound` | **PROVED** | `D4LiuW2M2Proofs.lean` (`D4LiuMinkowski.lean` + `D4LiuW2M1Proofs.lean`) | For $d \ge 1$ and $\det B \ne 0$, $2d \le \mathrm{voronoiFacetCount}\ B \le 2(2^d - 1)$. |
| 6 | `liu_theorem_B_facet_lower_bound` | **PROVED** | `D4LiuW2M2Proofs.lean` (`D4LiuThmB.lean`) | For $d \ge 2$ and $\det B \ne 0$, $\mathrm{liuFacetBound}(d, \mathrm{voronoiFacetCount}\ B) \le \mathrm{latticeNSM}\ d\ B$. |
| 7 | `liu_theorem_B_universal_lower_bound` | **PROVED** | `D4LiuW2M2Proofs.lean` (`D4LiuThmB.lean` + `D4LiuAjjanagadde.lean`) | For $d \ge 2$ and $\det B \ne 0$, $G_{\mathrm{sphere}}(d) < G_{\mathrm{liu,univ}}(d) \le \mathrm{latticeNSM}\ d\ B$. |
| 8 | `liu_theorem_B_recovers_hexagon_2d` | **PROVED** | `D4LiuW2M1Proofs.lean` | $\mathrm{liuFacetBound}\ 2\ 6 = \frac{5}{36\sqrt{3}}$. |

*(Suite B also exports the upper-bound milestone signature `minkowski_voronoi_facet_upper_bound` in `D4LiuW2M1Spec.lean` / `D4LiuW2M1Proofs.lean`, which Suite C combines with `minkowski_voronoi_facet_lower_bound` in `D4LiuMinkowski.lean` to prove `minkowski_voronoi_facet_bound`.)*

---

## 3. Explicit Scope Card Disclosures

Every boundary between what Lean proves and what remains external or open is recorded below:

| ID | Scope Item | Exact Formalization Boundary & What Is NOT Claimed |
| :--- | :--- | :--- |
| **`SC-A1`** | `BW16FarkasAll1007` uniqueness & receipt bijection | Lean proves `length = 1007`, type counts `(14, 5, 988)`, `checkBW16F12Binding`, and `∀ c ∈ bw16FarkasAll1007, FarkasCertSound c`, without asserting `List.Nodup` inside Lean. External Layer-3 exact-$\mathbb{Z}$ parsing confirms all `1,007` certificates have pairwise distinct ordered `eqs` tuples (`985` distinct unordered `eqs` sets, reflecting distinct BFS `(parent_orbit, candidate_child)` orderings) across `387/387` valid $F_{v_{12}}$ normals and match `../receipts/bw16_f12_farkas_receipt.json` counts (`14` / `5` / `988`). |
| **`SC-A2`** | BFS completeness, primal witnesses, symmetry & moments | `BW16FarkasAll1007` proves geometric soundness of the 1,007 Farkas pruning duals on `InBW16VoronoiFacetF12` ($F_{v_{12}} \subseteq P_{828}$ via `isBW16F12Halfspace_valid_on_facet`). **Outside Lean:** BFS tree completeness, the `33,558` primal interior witnesses, $|\mathrm{Sym}(F_{v_{12}})| = 2{,}903{,}040$ orbit completeness (`4,427` orbits), reverse inclusion $P_{828} \subseteq F_{v_{12}}$, and exact face-lattice moment integration (verified in exact-$\mathbb{Q}$ Python `../exact_f12_bfs_farkas.py`, receipt `../receipts/bw16_f12_farkas_receipt.json`). |
| **`SC-A3`** | Legacy 100-dual canary `BW16FarkasShard` | Retained for continuity alongside `BW16FarkasAll1007` and included in `defaultTargets`; all 100 certificates appear verbatim in `BW16FarkasS00`–`S09`. |
| **`SC-B1`** | Valid domain of `coneRadiusOfSolidAngle` (`D4LiuDefs.lean`) | `coneRadiusOfSolidAngle d Ω := sSup { r | 0 ≤ r ∧ coneSolidAngle d r ≤ Ω }` equals the true inverse radius for $d \ge 2$ and $0 \le \Omega < \tfrac{1}{2}\mathrm{Area}(S^{d-1})$ (equivalently $m \ge 3$ in `liuFacetBound d m`). Outside that domain ($d \le 1$ or $m \le 2$), the set is unbounded above and `Real.sSup` returns Lean's junk value `0`. Every proved theorem in Suites B and C enforces `2 ≤ d` and evaluates `gCone` strictly inside `(0, unitSphereArea d / 2)` ($m \ge 2d \ge 4$, or $d=2, m=6$). |
| **`SC-B2`** | Open `D4LiuSpec.lean` stub (Liu Theorem A, 1/8) | `liu_theorem_A_d4_global_optimality` remains intentionally unproved (`sorry` stub in `D4LiuSpec.lean`, tracked in `fs-xmhb` Part C). `D4LiuSpec.lean` is excluded from `defaultTargets` so every built library target is strictly `0 sorry`. |
| **`SC-B3`** | Unused helper & retained full-rank hypotheses | Private lemma `int_coords_unique` in `D4LiuW2M1Proofs.lean` is unused; `hd : 1 ≤ d` and `hdet : B.det ≠ 0` in `minkowski_voronoi_facet_upper_bound` (and `_hd : 1 ≤ d` in `minkowski_voronoi_facet_lower_bound`) are retained in public signatures to match the standard full-rank statement in `D4LiuSpec.lean`. |

---

## 4. Verification Receipts & Audits

- **Unified Suite Verifier (`research/lean4-companions/verify_all_lean.py --suite paper5_bw16 --vacuity`):** Static forbidden-token scan across all 27 `.lean` files (`0` errors, `0` warnings; `sorry` confined strictly to the 5 frozen `*Spec.lean` files), `lake build --no-cache` on all `defaultTargets`, `lake env leanchecker` on every built target, and `audit_lean_proof.py --spec ... --run-lean --vacuity-check` across the registered proof/spec pairs (`BW16FarkasAll1007`, `D4LiuW2M1Proofs`, `D4LiuW2M2Proofs`) — all **PASS** with standard axioms `[Classical.choice, Quot.sound, propext]`.
- **Archived Wave-2 M1 Receipts (`verify/`):**
  - `verify/bw16_all1007_build_receipt.json` & `verify/bw16_all1007_verify_receipt.json`: sequential shard builds (`-j1`), `leanchecker`, `leanchecker-paranoid`, and independent Rust kernel `nanoda_bin` (`623,383` NDJSON lines, `0` errors) for `BW16FarkasAll1007`.
  - `verify/d4_w2m1_verify_receipt.json`: Archived historical Wave-2 M1 `leanchecker`, `leanchecker-paranoid`, and kernel `Expr` diff receipt for `D4LiuW2M1Proofs` (predates the `D4LiuW2M2Proofs` closures and recorded host swap movement during that earlier run; current verification of all four `defaultTargets` including `D4LiuW2M2Proofs` and `BW16FarkasShard` runs cleanly with `swap_delta_mib ≤ 0` via `research/lean4-companions/verify_all_lean.py --suite paper5_bw16 --vacuity`).
  - `verify/WAVE2_REFEREE_REPORT.md`: Fresh-context comment-stripped Layer D blind-referee audit for `BW16FarkasAll1007` and `D4LiuW2M1Proofs` (`ACCEPT_WITH_SCOPE_NOTES`, `0 P0`, `0 P1`).
