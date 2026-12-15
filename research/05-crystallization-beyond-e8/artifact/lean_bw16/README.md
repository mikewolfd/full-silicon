# Paper #5 Pure-Kernel Lean 4.36 Formalization (`BW16FarkasAll1007`, `D4LiuW2M1Proofs`, & `D4LiuW2M2Proofs`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`, pinned rev `fc4f59e5`) formalization and audit receipts for three certified theorem suites supporting **Paper #5 (*Crystallization Beyond $E_8$*)**:

1. **Suite A — `BW16FarkasAll1007` (All 1,007 / 1,007 Exact-$\mathbb{Q}$ $BW_{16}$ $F_{v_{12}}$ Farkas Duals across 10 Shards):**
   - Formalizes $BW_{16} = \mathrm{RM}(1,4) + 2 D_{16}$, the translated norm-12 Voronoi facet `InBW16VoronoiFacetF12`, its non-vacuity (`zero_in_BW16VoronoiFacetF12`), the 3 exact integer halfspace families (`IsBW16F12Halfspace`), and `FarkasCertSound`.
   - Discharges **all 1,007 Farkas pruning certificates** across 10 shards (`BW16FarkasS00`–`S09`: `14` `parallelEmpty` + `5` `emptyFace` + `988` `lowerDimFace`) using pure-kernel `decide +kernel` (`0 sorry`, `0 native_decide`, `0 Lean.ofReduceBool`).
   - Also retains and builds the legacy Wave-1 100-certificate subset (`BW16FarkasShard*.lean`, all 100 certificates verbatim in `S00`–`S09`) for continuity.
2. **Suite B — `D4LiuW2M1Proofs` (4 Frozen Milestone W2-M1 Theorems for $D_4$ & Liu's Cone Bound):**
   - `d4_lattice_characterization`: exact $D_4$ column basis, checkerboard lattice characterization, and covolume `2`.
   - `d4_nsm_exact`: genuine 4D Lebesgue integration over the 24-cell Voronoi region via Core + 4-Cap decomposition and 16-orthant symmetry proving $G(D_4) = \frac{13}{120\sqrt{2}}$.
   - `liu_theorem_B_recovers_hexagon_2d`: non-circular evaluation recovering $G(A_2) = \frac{5}{36\sqrt{3}}$.
   - `minkowski_voronoi_facet_upper_bound`: genuine finite-cardinality proof that every full-rank $d$-dimensional lattice has at most $2(2^d - 1)$ Voronoi-relevant vectors.
3. **Suite C — `D4LiuW2M2Proofs` (4 Frozen `D4LiuSpec.lean` Closures — `7/8` of `D4LiuSpec.lean` Complete, `1/8` Open):**
   - `D4LiuMinkowski.lean`, `D4LiuAjjanagadde.lean`, `D4LiuThmB.lean`, `D4LiuW2M2Spec.lean`, and `D4LiuW2M2Proofs.lean` discharge `minkowski_voronoi_facet_bound`, `ajjanagadde_circular_cone_concavity`, `liu_theorem_B_facet_lower_bound`, and `liu_theorem_B_universal_lower_bound` verbatim against untouched `D4LiuSpec.lean`.
   - Together with `D4LiuW2M1Proofs`, **7 of 8** challenge signatures in `D4LiuSpec.lean` are proved verbatim; only `liu_theorem_A_d4_global_optimality` (Liu's external SOS Theorem A, tracked in `fs-xmhb` Part C) remains an explicitly separated open `sorry` stub in `D4LiuSpec.lean` (excluded from `defaultTargets`).

## Verification Status

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all 4 frozen `BW16FarkasAll1007` theorems, all 10 shard soundness theorems, all 3 legacy `BW16FarkasShard` theorems, all 4 frozen `D4LiuW2M1Proofs` theorems, and all 4 frozen `D4LiuW2M2Proofs` theorems (`0 sorry`, `0 admit`, `0 native_decide`).
- **Independent Kernel Verification:**
  - `BW16FarkasAll1007`: `leanchecker` **PASS**, `leanchecker-paranoid` **PASS**, AND independent Rust kernel `nanoda_bin 0.4.17` **PASS** across all `623,383` exported NDJSON lines (`0` errors; see `verify/bw16_all1007_verify_receipt.json`).
  - `BW16FarkasShard`: `leanchecker` **PASS** (legacy Wave-1 100-dual subset, built in `defaultTargets`).
  - `D4LiuW2M1Proofs`: `leanchecker` **PASS** and `leanchecker-paranoid` **PASS** (see `verify/d4_w2m1_verify_receipt.json`).
  - `D4LiuW2M2Proofs`: `leanchecker` **PASS**, `audit_lean_proof.py --spec D4LiuW2M2Spec.lean --run-lean --vacuity-check` **PASS**.
- **Blind-Referee Audit & Scope Boundaries:** All scope boundaries for Suites A, B, and C (plus the Half-2 pointer to `../lean_bw16_half2/`) are documented in `SCOPE.md`; the historical Wave-2 M1 blind-referee report for Suites A & B is archived in `verify/WAVE2_REFEREE_REPORT.md`.

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`). Build shards sequentially on single-core/constrained-RAM hosts (`moreLeanArgs = ["-j1"]`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans (or use verify_all_lean.py with a prebuilt store)
lake exe cache get

# 2. Build all four pure-kernel proof targets (defaultTargets)
lake build BW16FarkasAll1007
lake build BW16FarkasShard
lake build D4LiuW2M1Proofs
lake build D4LiuW2M2Proofs

# 3. Replay independent kernel checkers
lake env leanchecker BW16FarkasAll1007
lake env leanchecker BW16FarkasShard
lake env leanchecker D4LiuW2M1Proofs
lake env leanchecker D4LiuW2M2Proofs
```

From the repository root, the unified suite verifier replays static checks, build, `leanchecker`, and `audit_lean_proof.py` (with `--vacuity`):

```bash
python3 research/lean4-companions/verify_all_lean.py --suite paper5_bw16 --vacuity
```

## Directory Layout

- `BW16FarkasShardDefs.lean`, `BW16FarkasNormals.lean`, `BW16FarkasS00.lean`–`S09.lean`, `BW16FarkasAll1007{Data,Spec,}.lean`: Full 1,007-dual (10-shard) pure-kernel Farkas proof suite.
- `BW16FarkasShard{Defs,Data,Spec,}.lean`: Legacy Wave-1 100-dual subset proof suite (all 100 duals appear verbatim in `S00`–`S09`).
- `D4LiuDefs.lean`, `D4LiuW2M1Spec.lean`, `D4LiuW2M1Proofs.lean`: Complete W2-M1 $D_4$ + 2D hexagon + Minkowski upper-bound proofs.
- `D4LiuMinkowski.lean`, `D4LiuAjjanagadde.lean`, `D4LiuThmB.lean`, `D4LiuW2M2Spec.lean`, `D4LiuW2M2Proofs.lean`: Complete W2-M2 Minkowski lower/two-sided facet bound, Ajjanagadde circular-cone concavity, and general-$d$ Liu Theorem B proofs.
- `D4LiuSpec.lean`: Full 8-theorem challenge specification (7/8 closed verbatim in `D4LiuW2M1Proofs` + `D4LiuW2M2Proofs`; 1/8 open stub for Liu Theorem A, excluded from `defaultTargets`).
- `SCOPE.md`: Exact scope card documenting proved declarations vs. external boundaries.
- `verify/`: Archived Wave-2 M1 build/verify receipts (`bw16_all1007_build_receipt.json`, `bw16_all1007_verify_receipt.json`, `d4_w2m1_verify_receipt.json`) and Wave-2 M1 blind-referee audit (`WAVE2_REFEREE_REPORT.md`).
