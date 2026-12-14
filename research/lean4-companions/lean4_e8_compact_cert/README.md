# `lean4_e8_compact_cert` — ultra-compact `E_8` alcove coercivity certificate (μ = 1000)

Pure-kernel Lean `v4.36.0` discharge of a 25-leaf (2 ball + 23 Loewner, 207 `8×8` matrices) exact-rational certificate for `E_8` Bloch-Hessian alcove coercivity at μ = 1000, produced for `fs-oi9i` (2026-12-07) alongside the μ = 15000 certificate that Paper 1 ships, and recovered into the repository by `fs-277l`.

- `E8CompactCertProofs.lean` — certificate data, checkers, soundness lemmas, and the headline theorems `E8Unconditional.e8_cert_tree_valid_mu1000`, `E8Unconditional.e8_alcove_coercivity_unconditional_mu1000`, `E8Unconditional.e8_alcove_strict_pd_unconditional_mu1000` (no hypotheses). Zero `sorry`/`native_decide`; axioms within `[propext, Classical.choice, Quot.sound]`.
- `e8_compact_cert_mu1000.json` — the exact rational certificate the Lean file encodes.

Relation to Paper 1: the paper's frozen statement uses μ = 15000 (`../../01-quantization-locks-what-covering-breaks/artifact/E8UnconditionalCert.lean`, 180 leaves). μ = 1000 is a weaker coercivity constant with a 7× smaller certificate (`220×` compression from the 5,510-leaf baseline, about 140 s and 5.2 GiB to check). This suite imports Paper 1's `E8LocalOptimality` through a Lake path dependency; the paper artifact is not modified.

Verify (heavy tier): `python3 research/lean4-companions/verify_all_lean.py --suite e8_compact_cert --vacuity`.
