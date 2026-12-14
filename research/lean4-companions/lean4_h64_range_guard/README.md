# `lean4_h64_range_guard` — FP16 range guard for the H64 dequant path

Pure `Init`/`Std` Lean `v4.36.0` proofs that a BW16 applied-path H64 output stays inside the FP16 range, written during the BW16 applied campaign (2026-12-12) and recovered into the repository by `fs-277l`.

| Module | Frozen spec | Theorems | What it proves |
| :--- | :--- | :--- | :--- |
| `H64RangeEntry.lean` | `H64RangeEntrySpec.lean` | `entry_range`, `tree_cap`, `witness` | Binary32/BF16 product and pairwise-sum enclosures over a 64-leaf tree, then a `Scale8` step, bound every output by `4192·U < 65504·U` (`U = 2^149`). |
| `H64RangeNorm.lean` | `H64RangeNormSpec.lean` | `normalized_entry`, `normalized_witness`, `tree_of_block` | FP32 `ε = 1e-6` mean, correctly rounded inverse square root, and 64-wide blocks feed the same bound. |
| `H64RangeGuard.lean` | `H64RangeGuardSpec.lean` | `same_decision`, `covered_witness`, `tail_reject` | A certificate-covered row can skip the live read-back without changing the accept/reject decision; a non-finite tail value is always rejected. |

`#print axioms` stays within `[propext, Quot.sound]`. The applied BW16 path is closed (`fs-botd`), so this suite certifies a retired guard; its reusable pattern (integer units of `2^-149`, exact rational enclosure, explicit tail reject) is summarized in `fs-yyqg`.

Verify: `python3 research/lean4-companions/verify_all_lean.py --suite h64_range_guard --vacuity`.
