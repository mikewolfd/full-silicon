# `lean4_exact_prelude` — Shared Pure-`Init` Prelude (`exact_prelude`)

Shared pure-`Init` Lean `v4.36.0` foundation library (zero Mathlib dependencies, empty `lake-manifest.json`, `relaxedAutoImplicit = false`) imported by downstream companion suites (`quant_geometry`, `numeric_kernels`, `runtime_guardrails`, `serving_control`).

## Modules (52 theorems, 21 defs/structures)

| Module | Theorems | Defs / Structures | What is proved here |
| :--- | ---: | ---: | :--- |
| [`ExactPrelude/RatCore.lean`](ExactPrelude/RatCore.lean) | 17 | 2 | Rational `rabs`, nonnegativity/positivity of squares, natural-number `rpow` (positivity, multiplicativity, strict base monotonicity), `rat_mul_div_cancel`, completion-of-square `quad_vertex_identity` (`a ≠ 0`), `quad_vertex_min` (`0 < a`), `quad_vertex_attained`, and rational AM-GM (`two_mul_le_sq_add_sq`). |
| [`ExactPrelude/FinVec.lean`](ExactPrelude/FinVec.lean) | 16 | 5 | Finite sums `sumFin` on `Fin n → Rat`, `dot`, `normSq` linearity/expansion identities, and exact rational Cauchy–Schwarz (`cauchy_schwarz`). |
| [`ExactPrelude/DiscreteSimplex.lean`](ExactPrelude/DiscreteSimplex.lean) | 7 | 8 | `IsProbDist` on `Fin n`, `expect` additivity/constants, `probEvent` nonnegativity/monotonicity/`≤ 1`, and exact `EAR`/`TV` coupling (`ear_eq_one_sub_tv`). |
| [`ExactPrelude/BitVecOrder.lean`](ExactPrelude/BitVecOrder.lean) | 10 | 3 | Rational ties-to-even rounding `qRoundEven` (`qRoundEven_err_le_half`, half-integer tie rule, `|x| ≤ 1/2 → 0`) and two-sided bijectivity (`float32ToOrderedUInt_inv`, `orderedUIntToFloat32_inv`) of the Herf (2001) `BitVec 32` sign-magnitude bit-flip encoding. |
| [`ExactPrelude/TransitionBisim.lean`](ExactPrelude/TransitionBisim.lean) | 2 | 3 | `ReversibleMatcher` rollback cancellation (`rollbackN_applyTokens`) and polymorphic `List.foldl` invariant induction (`invariant_induction`). |
| [`ExactPrelude.lean`](ExactPrelude.lean) | 0 | 0 | Root re-export module importing all five submodules. |

## Explicit Scope & Boundaries

- **No variance in `DiscreteSimplex`:** `DiscreteSimplex.lean` covers finite distributions, expectation, indicator event probabilities, `L₁`/TV distance, and `EAR` overlap; it does not define variance.
- **Bijection only in `BitVecOrder`:** `BitVecOrder.lean` proves only the two-sided `BitVec 32` inverse bijection for `float32ToOrderedUInt` / `orderedUIntToFloat32`. IEEE-754 floating-point total ordering, monotonicity, and `-0`/NaN semantics are formalized in downstream suites (e.g. `numeric_kernels`). Similarly, `qRoundEven` models ties-to-even integer rounding on exact `Rat` (not IEEE-754 NaN/Inf/signed-zero arithmetic).
- **Rollback cancellation & generic `foldl` induction in `TransitionBisim`:** Despite the module name, `TransitionBisim.lean` defines no two-system bisimulation relation or bisimulation theorem (those live in downstream suites), and `invariant_induction` is polymorphic over arbitrary `S Act : Type`. The `ReversibleMatcher.pop_push` field law quantifies over all `s : State`; callers restricting rollback to reachable states bundle reachability into `State`.
- **Exported prelude helpers without internal lemmas:** `FinVec.distSq`, `FinVec.l1Norm`, `DiscreteSimplex.rmax`, and `ReversibleMatcher.{init, peek}` are exported definitions/fields consumed by downstream suites and intentionally have no standalone lemmas in this prelude.
- **Axioms & trust boundary:** Zero `sorry`, `admit`, `native_decide`, or custom axioms; all 52 theorems depend only on Lean's standard axioms `[propext, Classical.choice, Quot.sound]`.

## Verification

```bash
python3 research/lean4-companions/verify_all_lean.py --suite exact_prelude --vacuity
```
