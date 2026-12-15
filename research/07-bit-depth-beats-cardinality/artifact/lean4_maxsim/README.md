# Paper #7 Pure-Kernel MaxSim Geometry Theorems (`Paper7MaxSim`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **19 frozen theorems** (**8 Paper #7 core lemmas** covering spherical-cap pruning, centroid distortion, Bhatia–Davis/Popoviciu spectral wall, and shifted-$L^p$ submodularity, plus **11 companion T2A theorems** covering min-trace ellipsoid weak duality/KKT objective, INT8/FP16 quantized-frame re-enclosure, DC-MaxSim separation, and $Q=4$ Jensen/DRAM rooflines) for Paper #7 (*Bit-Depth Beats Cardinality*).

- **Status:** `19/19` bit-for-bit spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **PASS WITH SCOPE NOTES** (see `SCOPE.md`).
- **Formalization Scope Card:** `SCOPE.md` (separates the 8 Paper #7 core lemmas from the 11 companion T2A theorems and documents `min_trace_ellipsoid_duality_and_kkt` primal-feasibility scope and `bhatiaDavisInlierLB`'s `0/0 = 0` convention).
- **Shared Audit Receipts:** `research/04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/{verify_bi2s_all5_receipt.json,WAVE2B_REFEREE_REPORT.md}`.
- **Replay:** `lake exe cache get && lake build Paper7MaxSimProofs && lake env leanchecker-paranoid Paper7MaxSimProofs`.
