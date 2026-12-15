# `lean4_sparsity_bpe` — Dense Sparsity Roofline & BPE/MIPS Barriers Lean 4.36 Companion (`fs-ohy7`, `fs-l7rs`)

Standalone Lean 4.36 (`leanprover/lean4:v4.36.0`, Mathlib revision `fc4f59e5`) companion suite certifying **14 frozen specification theorems** across three groups:

- **Group 1 (Target 6A, 6 theorems):** Idealized zero-overhead dense activation sparsity roofline, Amdahl end-to-end speedup gates (with empirical Gemma 4 / Qwen 3.5 / M4 Pro / M5 Max operating points under `U = 1` saturation), and pigeonhole topic-capacity bounds.
- **Group 2 (Target 5B-alg, 5 theorems):** Unique suffix-array existence under a unique minimum sentinel, exact symbol-bounded `r_Ψ = r_BWT` identity, alternating-chain run lower bound, all-`m` inductive `2m + 2 ≤ r_Ψ(merge_aa(F_{2m})$)` lower bound, and 12 pure-kernel `decide +kernel` finite Fibonacci/BPE witnesses.
- **Group 3 (Target 5C-alg, 3 theorems):** Monotonicity, subadditivity, concavity, and exponential lower bound for the independent batch-union fraction `fUnion f B = 1 - (1 - f)^B`, `B = 16` collapse and IVF amortized byte floor, and range/monotonicity of the closed-form expression `shannonIvfRhoSqMax`.

All proof declarations compile with zero `sorry`, zero `admit`, zero `native_decide`, zero `Lean.ofReduceBool`, and zero custom axioms (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`), pass independent `leanchecker` and `leanchecker-paranoid` replay, and pass 14/14 exhaustive opaque-conclusion vacuity probes.

See [`SCOPE.md`](SCOPE.md) for the exact theorem-by-theorem ledger and explicit boundaries outside Lean.

## Contents

- [`SparsityBPEDefs.lean`](SparsityBPEDefs.lean) — Pure-math definitions for Targets 6A, 5B-alg, and 5C-alg.
- [`SparsityBPESpec.lean`](SparsityBPESpec.lean) — 14 frozen theorem signatures (`sorry` challenge stubs).
- [`SparsityBPEProofs.lean`](SparsityBPEProofs.lean) — Pure-kernel Lean 4.36 proofs matching `SparsityBPESpec.lean` signature-for-signature.
- [`verify_suite2.py`](verify_suite2.py) — Pure-stdlib verifier running independent exact-$\mathbb{Q}$ / numerical / negative-control checks plus `audit_lean_proof.py`, `#print axioms`, 14/14 exhaustive vacuity probes, `leanchecker`, and `leanchecker-paranoid`. Read-only by default; pass `--only-numerical` for the sub-second exact-$\mathbb{Q}$/numerical gate alone, or `--write-receipt` to regenerate [`verification_receipt.json`](verification_receipt.json).
- [`SCOPE.md`](SCOPE.md) — Formalization Scope Card (machine-checked theorems, paper/sibling mapping, and explicit modeling/asymptotic/empirical boundaries).
- [`lakefile.toml`](lakefile.toml), [`lean-toolchain`](lean-toolchain), [`lake-manifest.json`](lake-manifest.json) — Pinned Lake configuration (`leanprover/lean4:v4.36.0`, Mathlib `fc4f59e5`).

## One-Command Replay

Run the unified companion verifier from the repository root (static scan, `lake build`, `leanchecker`, frozen-spec + axiom + vacuity audit, and `verify_suite2.py`):

```bash
python3 research/lean4-companions/verify_all_lean.py --suite sparsity_bpe --vacuity
```

Or run the fast standalone exact-$\mathbb{Q}$ / numerical / negative-control gate directly (read-only):

```bash
python3 -S -B research/lean4-companions/lean4_sparsity_bpe/verify_suite2.py --only-numerical
```
