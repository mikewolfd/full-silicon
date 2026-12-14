# Paper #5 Half-2 Pure-Kernel Lean 4.36 Bridge, Pure-`Nat` Kernel & Canary Stack (`lean_bw16_half2`, `fs-qq05`)

This directory contains the unified, self-contained pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization, 67-shard manifest, 4-layer mechanical audit receipts, and Fresh-Context Blind Referee reports for **Paper #5 Half-2 ($BW_{16}$ 16D Exterior Bloch–Hessian PSD Certification, `fs-qq05`)**.

## Interior, Exterior, and In-Repo vs. Archival-Bundle Boundary

All 529 exterior orbits passed across 67 shards (`verify/positivity/H2-4.json`). The punctured interior has an independent 34-module Lean 4.36 proof (`BW16InteriorBall.lean`, $\ge 61.689747281677\,\|k\|_2^2\|u\|_2^2$ on $0 < \|k\|_2 \le 47/100$), and the reciprocal-lattice periodicity join (`verify/positivity/BW16InteriorGlue.lean`, theorem `interior_exterior_join`) combines any interior ball proof and exterior proof into strict positivity for every non-reciprocal wavevector $k \notin BW_{16}^*$ and nonzero direction $u \neq 0$.

- **Directly buildable in this git repository (`lake build`):** `BW16Half2Proofs` (`H2-0`–`H2-3`, `cov_BW16_le_6`, `L_5` tiling/`2^{40}` Burnside checksum, and `H2-4` reduction), `BW16Half2CanaryVerified` (pure-`Nat` kernel, `Nat ↔ Int` bridge, 9-slice closure, and end-to-end exterior canaries `oid = 192, 235`), `BW16Interior` (`34`-module punctured interior ball `BW16InteriorBall` + non-vacuity `BW16InteriorWitness`), and `BW16InteriorGlue` (`interior_exterior_join`).
- **External archival source bundle (`BW16-global-positivity-source.tar.gz`, `~607 MB`, SHA-256 archived in [`verify/positivity/BW16-global-positivity-source.sha256`](verify/positivity/BW16-global-positivity-source.sha256)):** Because the 67 generated exterior shard `.lean` files (`529` orbits) and `BW16Half2Master.lean` exceed standard git object-size budgets, they are archived outside git (a permanent public archival DOI/release mirror will be linked here upon release); the top-level join file [`verify/positivity/BW16InteriorMaster.lean`](verify/positivity/BW16InteriorMaster.lean) (which imports `BW16Half2Master`) and the verification receipts ([`H2-4.json`](verify/positivity/H2-4.json), [`BW16-positivity.json`](verify/positivity/BW16-positivity.json), [`semantic-review.md`](verify/positivity/semantic-review.md)) are checked into git. Accordingly, compiling `BW16Half2Master` and `BW16InteriorMaster` (`H2-4` and `bw16_nondual_pos`) from scratch requires unpacking that external source bundle, while independent 100% zero-MC exterior verification of Theorem 1 is directly replayable in-repo via `../verify_bw16_16d_unconditional.py` and `../bw16_cert_iv.c` (`17,765` leaves, hardware directed-rounding C Rump–Gershgorin).
- **Independent checker scope (exact receipt boundaries):** `BW16Half2Proofs` and `BW16Half2CanaryVerified` passed `leanchecker`, `leanchecker-paranoid`, and Rust `nanoda_bin` (`verify_bridge_receipt.json`, `verify_nat_receipt.json`); `H2-4` passed `leanchecker-paranoid` on list assembly, domain witness, 529-orbit coverage, and master, with Rust `nanoda_bin` verified on each orbit certificate (`H2-4.json`); `BW16Interior` (`34` modules), `BW16InteriorGlue`, and `BW16InteriorMaster` passed `leanchecker-paranoid`, opaque-conclusion vacuity rejection, and blind semantic review (`BW16-positivity.json`, `semantic-review.md`; no separate `nanoda_bin` run is recorded in `BW16-positivity.json`).

[Interior theorem](BW16InteriorBall.lean) · [Periodicity join](verify/positivity/BW16InteriorGlue.lean) · [Global theorem (requires external bundle)](verify/positivity/BW16InteriorMaster.lean) · [Verification record](verify/positivity/BW16-positivity.json) · [Bundle checksum](verify/positivity/BW16-global-positivity-source.sha256)

## Baseline verification status (`ALL_4_LAYERS_AND_BLIND_REFEREE_ACCEPTED`)

- **Frozen Specification (`BW16Half2Spec.lean`, `BW16Half2CoreSpec.lean`) & Foundation (`BW16Half2Core`, `BW16Half2Defs`, `BW16Half2Envelopes`, `BW16Half2InnerBallData`):** `BW16Half2Spec.lean` is 100% byte-identical to the frozen full `H2-0..H2-4` challenge specification (`0` signature drift; the separate 529-orbit assembly discharges `H2-4`), while `BW16Half2CoreSpec.lean` mirrors the four proved spec theorems (`H2-0..H2-3`) directly so `audit_lean_proof.py BW16Half2Proofs.lean --spec BW16Half2CoreSpec.lean` passes with `0` errors.
- **Track 1 — Complete Algebraic, Analytic & `L_5` Tiling Bridge (`BW16Half2Proofs.lean`, `4/5` frozen spec theorems `H2-0..H2-3` proved + `H2-4` reduction; `12` Track-1 modules with `96` public theorems across Track 1 and `399` public theorems across all `26` compiled Track 1 + Track 2 modules, all strictly within `[propext, Classical.choice, Quot.sound]`):**
  - **`H2-0` (`BW16Half2Shells.lean`):** Exact duplicate-free, sign-disjoint, exhaustive canonical half-shells `bw16R8Half` (`2,160`) and `bw16R12Half` (`30,720`).
  - **`H2-1` (`BW16Half2EnvelopesProof.lean`):** Unconditional formal proof in Mathlib `ℝ` of all `20` universal exact-dyadic (`D_env = 16,384`) quadratic trigonometric envelopes (`32` `Fin 8` bounds on `[-1/4, +1/4]` and `[-3/8, +3/8]`).
  - **`H2-2` (`BW16Half2Shells.lean` / `BW16Half2InnerBallData.lean`):** Exact coverage of all `9/9` inner-ball `L_5` orbits (`‖k_0 + δ‖^2 ≤ 27/128 < (47/100)^2`).
  - **`H2-3` (`BW16Half2Bridge.lean`):** Bit-exact frozen single-orbit soundness bridge `bw16_half2_orbit_cert_sound` (zero unbound hypotheses: `checkOrbitCertFWHT cert = true → 0 < blochHessianQuad bw16R8Half bw16R12Half (k_0 + δ) u`).
  - **`H2-4` Reduction (`BW16Half2CoveringRadius.lean`, `BW16Half2TilingData.lean`, `BW16Half2Tiling.lean`, `BW16Half2Proofs.lean`; the global source bundle includes the full `529`-orbit discharge):** Formal proofs of `cov_BW16_le_6`, `inVoronoiL5_normSqR_le_3_128`, all `39` `Aut(BW_16)` generators, `3,783`-node orbit DAG, `L_4` (`4^{16} = 4,294,967,296`) and `L_5` (`2^{40} = 1,099,511,627,776 = [L_5 : BW_{16}^*]`) Burnside checksums, canonical `529`-orbit list `bw16L5ExteriorOrbits`, and `bw16_half2_master_exterior_psd_of_map_eq` reducing frozen `H2-4` (`bw16_half2_master_exterior_psd`) directly to `all529Certs.map OrbitCert.k0Num32 = bw16L5ExteriorOrbits` and `∀ c ∈ all529Certs, checkOrbitCertFWHT c = true`.
- **Track 2 — Pure-`Nat` Kernel, `Nat ↔ Int` Soundness Bridge & 9-Slice Canaries (`BW16Half2CanaryVerified.lean`, `13` pure-`Init` modules, `0` Mathlib imports):**
  - `BW16Half2CertKernelNat.lean` (`1,466` lines) + 5-module 0-`sorry` soundness bridge (`BW16Half2NatBridge{,Kron,Body,Base,Final}.lean`, `9,073` lines) proving `BW16Half2.checkOrbitCertFWHT_of_nat : checkOrbitCertNat cert = true → checkOrbitCertFWHT cert = true`.
  - 9-slice RSS-bounded closure (`BW16Half2NatSlices.lean`) proving `checkOrbitCertFWHT_of_nat_sliced` and both exterior canary theorems `orbitCert192_fwht_valid` and `orbitCert235_fwht_valid` (which compose directly with `H2-1` + `H2-3` to prove strict Bloch–Hessian PSD on `oid = 192` and `oid = 235` end-to-end in Lean).
  - Note: `BW16Half2CertKernel.lean` unifies Track 2's visibility export (removing `private ` from `296` internal helpers with `0` body/type/constant changes) with Track 1's pure-`Init` spec appendix (`checkOrbitCertFWHT_spec`, `assembleBaseBlocks34FWHT_spec`, `matMulATA16Opt_spec`).
- **4-Layer Independent Verification & Blind Referees (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` custom axioms, `0` swaps):**
  - **Track 1 (`verify/verify_bridge_receipt.json`):** `12/12` `audit_lean_proof.py` PASS + `4/4` `--spec` PASS (`BW16Half2CoreSpec.lean` & `H2-0..H2-3` of `BW16Half2Spec.lean`), all `39` original Track-1 core bridge theorems verified standard-axiom in receipt (and all public re-exports in `BW16Half2Proofs` re-audited via `--run-lean`), `9/9` vacuity probes rejected, `8/8` `leanchecker` & `leanchecker-paranoid` PASS, `10/10` `leanexport` + Rust `nanoda_bin` (`RAYON_NUM_THREADS=1`) PASS (`BW16Half2Proofs`: `6,710,968` NDJSON lines, `33,756` decls, `0` errors, `351.7 s`, `7.57 GiB` RSS, `0` swaps), Fresh-Context Blind Referee **`ACCEPT`** (`0 P0`, `0 P1`).
  - **Track 2 (`verify/verify_nat_receipt.json`):** `13/13` `audit_lean_proof.py`, `leanchecker`, and `leanchecker-paranoid` PASS, `4/4` vacuity probes rejected, `4/4` `leanexport` + Rust `nanoda_bin` PASS (`<= 2.84 GiB` RSS, `0` swaps, `1.95×` net speedup `188.3 s → 96.78 s/orbit`; `2.04×–3.38×` unsliced), Fresh-Context Blind Referee **`ACCEPT`** (`0 P0`, `0 P1`).
  - **Phase-C Canary Baseline (`verify/verify_bw16_half2_receipt.json`, `verify/BLIND_REFEREE_PHASE_C_REPORT.md`):** Preserved verbatim (`BW16Half2CertCanary.lean`).

## 67-Shard (`529`-Orbit) Scaling Telemetry (`bw16_half2_67shard_manifest.json`)

- **Total $L_5$ Orbit Decomposition:** `538` orbits = `9` inner-ball orbits (`BW16Half2InnerBallData.lean`, proved in `H2-2`) + `529` exterior orbits (`bw16L5ExteriorOrbits` in `BW16Half2TilingData.lean`) partitioned into `67` shards (`8` orbits/shard).
- **Pure-`Nat` WHNF Scaling Floor:** Eliminating `Int` arithmetic achieves `2.04×–3.38×` unsliced speedup (`40–57 s/orbit` at `> 5.5 GiB` RSS) and `1.95×` net `nanoda_bin` speedup under the verified 9-slice `<= 2.84 GiB` RSS pipeline (`107.34 s` Lean + `96.78 s` net `nanoda_bin` per orbit → `29.99 core-hours` across all `529` orbits, or `~5.0 h` across 6 multi-Mac slots). The completed sweep discharged all `529` exterior orbits in `67` shards using this kernel and bridge.

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build all in-repo targets: Track 1 bridge, Track 2 pure-Nat canaries, 34-module interior ball, and periodicity glue (-j1)
lake build BW16Half2Proofs BW16Half2CanaryVerified BW16Interior BW16InteriorGlue

# 3. Replay independent kernel checkers on in-repo targets
lake env leanchecker BW16Half2Proofs BW16Half2CanaryVerified BW16InteriorBall BW16InteriorWitness BW16InteriorGlue
lake env leanchecker-paranoid BW16Half2Proofs BW16Half2CanaryVerified BW16InteriorBall BW16InteriorWitness BW16InteriorGlue
```
*(Compiling `BW16Half2Master` and `verify/positivity/BW16InteriorMaster.lean` additionally requires unpacking `BW16-global-positivity-source.tar.gz` matching `verify/positivity/BW16-global-positivity-source.sha256`.)*
