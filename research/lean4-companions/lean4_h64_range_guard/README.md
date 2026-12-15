# `lean4_h64_range_guard` — FP16 range guard for the H64 dequant path

Pure `Init`/`Std` Lean `v4.36.0` proofs that a BW16 applied-path H64 output stays inside the FP16 range under abstract `Nat`-scaled rounding enclosures, written during the BW16 applied campaign (2026-12-12) and recovered into the repository by `fs-277l`.

## Modules

| Module | Frozen spec template | Theorems (spec in **bold**) | What it proves |
| :--- | :--- | :--- | :--- |
| [`H64RangeEntry.lean`](H64RangeEntry.lean) | [`H64RangeEntrySpec.lean`](H64RangeEntrySpec.lean) | **`entry_range`**, `tree_cap`, `witness` | Binary32/BF16 product (`Product`) and FP32 pairwise-sum (`Pair`) enclosures over a 64-leaf tree with hardcoded leaf caps (`|x| ≤ 197/1024`, `r ≤ 1024`, `|g| ≤ 85/32`), followed by an FP32 `Scale8` step, bound every output by `4192·U < 65504·U` (`U = 2^149`). |
| [`H64RangeNorm.lean`](H64RangeNorm.lean) | [`H64RangeNormSpec.lean`](H64RangeNormSpec.lean) | **`normalized_entry`**, `normalized_witness`, `tree_of_block` | FP32 `ε = float32(1e-6) = 8796093·2^-43` addition (`EpsAdd`), a correctly rounded inverse square root (`Reciprocal`), and 64-wide blocks (`Block`) discharge `r ≤ 1024·U` and feed the same `4192·U < 65504·U` bound. |
| [`H64RangeGuard.lean`](H64RangeGuard.lean) | [`H64RangeGuardSpec.lean`](H64RangeGuardSpec.lean) | **`same_decision`**, `covered_witness`, `tail_reject` | Given `readback` and `certificate` hypotheses on `Rows n` (hardcoded width `2560`), a certificate-covered row skips live read-back without changing the accept/reject decision (`proposed = checked`); `tail_reject` (non-spec) proves `¬ InRange y` for a concrete `Rows 33` matrix with `y 32 2559 = none`. |

## Formalization Scope & Caveats

- **Retired guard:** The applied BW16 path is closed (`fs-botd`), so this suite certifies a retired guard; its reusable pattern (integer units of `2^-149`, exact rational enclosure, explicit tail rejection) is summarized in `fs-yyqg`.
- **Abstract relational enclosures & unformalized hardware bridge:** `Product`, `Pair`, `Scale8`, `EpsAdd`, and `Reciprocal` are abstract `Prop` predicates over scaled `Nat` magnitudes (`U = 2^149`), and `same_decision` takes `readback : live = true ↔ InRange y` and `certificate : known = true → Covered y` as hypotheses. Hardcoded BW16-envelope caps (`|x| ≤ 197/1024`, `|g| ≤ 85/32`) and row width `2560` are baked into `Tree.leaf`/`Block.leaf`/`Rows`. In `EpsAdd`, `mean` is unlinked from leaf inputs `x` (the proof only uses `mean ≥ 0`). Intermediate `Inf`/`NaN`, signed cancellation, and the IEEE-754/Metal kernel bridge to these predicates are outside the formal model.
- **Binary32 vs. BF16 precision scope:** `Product` thresholds `m·2^s` (`m ≤ 255`, `s ≤ 16`) are exact in both binary32 and BF16 (all 4,352 thresholds), whereas `Pair` and `Scale8` quantify over all integers `k ≤ 2^24` (binary32-only; e.g., `tree_cap` instantiates `Pair` at `524·3 = 1572` for unbalanced 3-leaf trees, which is not BF16-representable, although balanced power-of-2 trees use `131·2^(p+2)` which is BF16-exact and `4192 = 131·2^5` is exact in FP16, BF16, and binary32).
- **`Reciprocal` single-rounding assumption:** `Reciprocal` universally requires a single-rounded (correctly rounded) inverse square root for every `1 ≤ k ≤ 2^24`. Standard two-step IEEE-754 binary32 `1.0f / sqrtf(d)` violates this universal predicate (e.g., at `k = 497` with `d = 4.0484356e-6`, `1.0f / sqrtf(d) = 497.0000305 > 497`) as does approximate Metal `rsqrt` (`≤ 4 ULP`). However, `normalized_entry` only instantiates `Reciprocal` at `k = 1024`, where `d ≥ float32(1e-6) > 2^-20` leaves ~2.4% headroom (`1/√(1e-6) ≈ 1000 < 1024`).
- **Concrete non-spec helpers (`tail_reject`, `normalized_witness`):**
  - `tail_reject` sits outside `H64RangeGuardSpec.lean`, is specialized to concrete `n = 33` and the single coordinate `(32, 2559)`, and proves `¬ InRange y` directly rather than chaining with `readback`/`certificate` to `checked = false`.
  - `normalized_witness` proves logical non-vacuity of `normalized_entry`'s hypotheses using `mean = 137430157379·2^-43` (a 37-bit odd dyadic rational, not a binary32 float, chosen so `mean + float32(1e-6) = 2^-6` exactly); genuine binary32 witnesses (such as `mean = 0`, `d = float32(1e-6)`) also satisfy `EpsAdd`.
- **Frozen spec templates & axioms:** `H64RangeEntrySpec.lean`, `H64RangeNormSpec.lean`, and `H64RangeGuardSpec.lean` end with bare `:= by` (no `sorry`) and act strictly as textual frozen-signature templates for `audit_lean_proof.py --spec` (not registered as `[[lean_lib]]` targets in [`lakefile.toml`](lakefile.toml)). Every theorem in the suite stays strictly within `[propext, Quot.sound]` (zero `Classical.choice`, zero `sorry`, zero `native_decide`); `H64RangeNorm.lean` prints `#print axioms` for `normalized_entry` and `normalized_witness` (omitting `tree_of_block`, which uses zero axioms `[]` and is transitively checked via `normalized_entry`).

## Verification

```bash
python3 research/lean4-companions/verify_all_lean.py --suite h64_range_guard --vacuity
```
