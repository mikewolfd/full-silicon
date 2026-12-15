# `lean4_bm25_ntq` — BM25 Per-List Dominance & NTQ Centered-Cone / LUT Formalization (`fs-u9va`, `fs-sh6e`)

Pure-`Init` (`Init.Data.Rat` only — zero Mathlib, zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms) Lean `v4.36.0` companion suite paired with two AST-audited zero-float pure-stdlib Python exact-$\mathbb{Q}$ replay checkers backing `fs-u9va` (BM25 per-list short-list padding waste and `OptPFD128` vs. `AdaptiveGap-16` vs. `BP128` cluster-jump dominance) and `fs-sh6e` (deterministic centered-cone `alpha*(q)` vector algebra, zero-norm sentinel gating and leakage, 2-byte FP16 LUT footprints, sign-XOR error preservation, single-code byte footprints, plus exact-$\mathbb{Q}$ Gaussian SQNR and FP16/FP32 LUT-vs-Horner replay).

## Contents

| Module / File | Frozen Spec | Public Theorems / Controls | Role |
| :--- | :--- | ---: | :--- |
| [`BM25DominanceProofs.lean`](BM25DominanceProofs.lean) | [`BM25DominanceSpec.lean`](BM25DominanceSpec.lean) | 7 theorems | Per-list block-padding waste identity, corpus-wide short-list lower bound, rational arithmetic on hardcoded FiQA snapshot literals, scoped VByte dominance, and `OptPFD128` vs. `BP128` / `AdaptiveGap-16` cluster-jump dominance. |
| [`NTQConeLUTProofs.lean`](NTQConeLUTProofs.lean) | [`NTQConeLUTSpec.lean`](NTQConeLUTSpec.lean) | 9 theorems | Deterministic `List Rat` centered-cone `alpha*(q)` vector algebra, orthogonal-projection query-energy minimization, `zero_mask` interface + unmasked `⟨q, μ⟩` / `alpha/2` leakage proofs, 2-byte FP16 LUT P-core L1D footprints, sign-invariance of absolute rational error, and `NTQ-(4+4)` / `NTQ-(4+6)` single-code byte footprints. |
| [`verify_bm25_exact_q.py`](verify_bm25_exact_q.py) | — | 4 negative controls | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay of BM25 padding/VByte/cluster-jump grids, exact FiQA histogram conservation against bundled receipts, and 4 counterexample negative controls (`NC1`–`NC4`). |
| [`verify_ntq_exact_q.py`](verify_ntq_exact_q.py) | — | 4 negative controls | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay of vector identities, FP16/FP32 IEEE-754 rounding vs. bundled Horner max errors, 3 empirical receipts, unconditional 596-leaf exact-$\mathbb{Q}$ 16-level Lloyd-Max vs. symmetric uniform Gaussian SQNR (`> 0.83 dB`), and 4 negative controls (`NC1`–`NC4`). |
| [`fiqa_exact_histogram.json`](fiqa_exact_histogram.json), [`receipts/`](receipts/) | — | 6 snapshots | Bundled FiQA corpus histogram and empirical measurement receipts (`audit_2_u9va.json`, `audit_3_sh6e_tae7.json`, `blind_audit_bcde_receipt.json`, `receipt_fs_sh6e.json`, `u9va_wire_check.json`) parsed strictly via `parse_float=Fraction`. |
| [`lean-toolchain`](lean-toolchain), [`lakefile.toml`](lakefile.toml) | — | — | Pinned toolchain (`leanprover/lean4:v4.36.0`) and pure-`Init` Lake targets. |

All 16 frozen theorems compile with zero `sorry`/`admit`/`native_decide`/custom axioms (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`), pass `leanchecker`, and reject opaque-conclusion vacuity probes.

## One-Command Verification

From the repository root:

```bash
python3 research/lean4-companions/verify_all_lean.py --suite bm25_ntq --vacuity
```

Or run the zero-float pure-stdlib Python verifiers directly:

```bash
python3 -S -B research/lean4-companions/lean4_bm25_ntq/verify_bm25_exact_q.py
python3 -S -B research/lean4-companions/lean4_bm25_ntq/verify_ntq_exact_q.py
```

## Formalization Scope Card

### 1. Machine-Checked in Pure-`Init` Lean 4.36 (16 Frozen Theorems)

| Module | Theorem | Exact Statement Proved in Lean |
| :--- | :--- | :--- |
| `BM25Dominance` | `perlist_pad_waste_exact` | Exact partition `exactPayloadBits + padWasteBits = padBlockBits`, lower bounds (`h + 2*(B - df)`, `h + b`), and singleton (`df = 1`) worst case for `1 ≤ df < B`, `b ≥ 2`. |
| `BM25Dominance` | `corpus_pad16_waste_lower_bound` | For any `AllShortLists b_min lists` and `P_tot > 0`, `totalPostings ≤ 15 * lists.length`, exact header+payload split, and rational waste-per-posting lower bounds at `b_min` and any certified `b_avg`. |
| `BM25Dominance` | `fiqa_pad16_bloat_certificate` | Pure rational arithmetic (`decide +kernel` + monotonicity in `b_avg ≥ 12`) on hardcoded FiQA snapshot integer literals (`N_short = 66373`, `P_short = 170499`, `P_tot = 4849319`, histogram sums, `10.629` vs. `7.384` b/id). |
| `BM25Dominance` | `naive_pad16_exceeds_vbyte_on_short_lists` | Pointwise `df * vbyteBits b < padBlockBits 16 4 b` strictly on `(1 ≤ df ≤ 4, b ≥ 2)` and `(1 ≤ df ≤ 8, b ≥ 8)`, plus rational arithmetic on hardcoded FiQA snapshot totals (`> 2.65` and `> 2.97` b/id savings). |
| `BM25Dominance` | `bp128_jump_amplification` | Exact `BP128` jump overhead `128 * (b_out - b)` and `(128 - e) * (b_out - b)` (`127 * (b_out - b)` for `e = 1`). |
| `BM25Dominance` | `optpfd128_beats_bp128_on_jump` | Exact iff `optpfd128Bits b b_exc e < bp128Bits b_out ↔ e * (8 + b_exc) + 8 < 128 * (b_out - b)`, and `≥ 80`-bit single-jump savings for `e = 1, b < b_out, b_exc ≤ 32`. |
| `BM25Dominance` | `optpfd128_beats_ag16_on_jumps` | Exact iff characterizations for equal-skip and asymmetric `+32b` skip comparisons (with 16-bit packed `OptPFD128` header), plus strict dominance when `1 ≤ e = s ≤ 8` under `b_exc ≤ 16, b_out - b ≥ 2` or byte-aligned `b_exc`. |
| `NTQConeLUT` | `centered_cone_alpha_identity` | Deterministic `List Rat` unit-sphere (`‖q‖² = ‖d‖² = 1`) vector decomposition `q = (q - alpha μ) + alpha μ` and exact centered-cone inner-product identity (with `alpha = 1` and `alpha ≠ 0` forms). |
| `NTQConeLUT` | `alpha_star_minimizes_query_energy` | Exact orthogonal-projection identity over `List Rat` proving `alpha*(q) = ⟨q, μ⟩ / ‖μ‖²` minimizes `‖q - alpha μ‖²` over all `alpha : Rat` (including `alpha = 1`). |
| `NTQConeLUT` | `centered_beats_uncentered_on_narrow_cone` | Over `List Rat`, `‖q - alpha*(q) μ‖² ≤ ‖q‖²`, strict when `⟨q, μ⟩ ≠ 0`, and exact rational upper bounds `≤ 36/61` (when `‖q‖² = 1, ⟨q, μ⟩ ≥ 1/2, ‖μ‖² ≤ 61/100`) and `≤ 11/60` (when `⟨q, μ⟩ ≥ 7/10, ‖μ‖² ≤ 6/10`). |
| `NTQConeLUT` | `zero_mask_preserves_exact_zero` | Interface conservation check: `vdot q (vzero n) = 0` and `maskedCenteredScore true ... = 0` (paired with Theorem 6.3b for necessity). |
| `NTQConeLUT` | `unmasked_interior_zero_leaks_q_const` | Substantive proof of `zero_mask` necessity: unmasked `d = 0` leaks exact `⟨q, μ⟩` (zero-encoded path, nonzero whenever `⟨q, μ⟩ ≠ 0`) or exact `alpha / 2` (unit-norm centered identity applied to `d = 0`). |
| `NTQConeLUT` | `ntq_lut_exact_bytes` | Exact positive-half 2-byte FP16 LUT byte sizes `ntqPosTableBytes 4 = 256` and `ntqPosTableBytes 6 = 1024`. |
| `NTQConeLUT` | `ntq_lut_under_1pct_l1d` | Ratios of 2-byte FP16 LUT sizes (`256 B`, `1024 B`) against `128 KiB` Apple P-core L1D are `< 0.2%`, `< 0.8%`, and `< 1%`. |
| `NTQConeLUT` | `ntq_lut_zero_poly_error` | Sign-invariance of rational absolute difference (`|±a - ±b| = |a - b|`) for arbitrary uninterpreted `exactTable, storedTable, poly : Nat → Rat`: preserves pointwise error bound `≤ eps_lut`, gives `0` when `storedTable idx = exactTable idx`, and reduces signed error comparison iff to unsigned error comparison. |
| `NTQConeLUT` | `ntq_bytes_beat_osq_fp16_and_g9` | Exact per-vector byte formulas at `D = 1024` (`1032, 1288, 1416, 1796, 2564`), saving ratios (`> 42%`, `> 27%`, `> 28%`, `> 9%`, `≥ 1.99×`), and strict ordering for all `D = 16m` (`m ≥ 1`). |

### 2. Verified Outside Lean in Zero-Float Exact-$\mathbb{Q}$ Python

The following quantitative and statistical results live in the AST-audited pure-stdlib Python exact-$\mathbb{Q}$ verifiers (`verify_ntq_exact_q.py` and `verify_bm25_exact_q.py`), **not** inside the Lean kernel:

- **16-level Lloyd-Max vs. symmetric uniform Gaussian SQNR (`verify_ntq_exact_q.py`):** Unconditional 596-leaf outward-rounded exact-$\mathbb{Q}$ interval branch-and-bound proof that both the explicit 6-decimal 16-level codebook `(c_lm, b_lm)` and optimal 16-level Lloyd-Max (`D_LM* ≤ D(c_lm, b_lm)`) beat every 16-level symmetric uniform quantizer on $Z \sim \mathcal{N}(0, 1)$ by `> 0.83 dB` SQNR (`D(c_lm, b_lm) < 0.00951`, `inf_Delta D_unif(Delta) ≥ 0.01152`), and that the explicit codebook `(c_lm, b_lm)` itself lies strictly in `(0.83, 0.85) dB` (with `NC3` rejecting `> 0.85 dB`).
- **IEEE-754 FP16 / FP32 rounding vs. Horner polynomial error (`verify_ntq_exact_q.py` + [`receipts/receipt_fs_sh6e.json`](receipts/receipt_fs_sh6e.json)):** Exact rational IEEE-754 round-half-to-even checks on positive centroids in `(0, 8)` against bundled `horner_max_err` bounds, verifying both FP16 half-ULP error (`≤ 1/512`; `6.59e-4` on sample, worse than FP32 Horner `6.582e-4`, explicitly caught by `NC4`) and FP32 LUT (`512 B` / `2048 B`, half-ULP `≤ 2^-22 < 3e-7`, beating all four Horner bounds by `> 200×`).
- **Empirical receipt cross-checks & negative controls (`verify_bm25_exact_q.py`, `verify_ntq_exact_q.py`):** Exact-$\mathbb{Q}$ (`parse_float=Fraction`) consistency checks across all 6 bundled JSON snapshots and 8/8 deliberate negative controls (`4` BM25 + `4` NTQ).

### 3. Explicit Modeling, Hardware, and Empirical Boundaries Outside Lean

1. **Uninterpreted LUT / polynomial functions (`NTQConeLUTSpec.lean`, Theorem 6.4c):** `ntq_lut_zero_poly_error` proves only sign-invariance of absolute rational difference (`|±a - ±b| = |a - b|`) for arbitrary uninterpreted `exactTable, storedTable, poly : Nat → Rat`. Lean formalizes no Horner polynomial, no IEEE-754 rounding bound, and no concrete LUT-beats-Horner inequality; all concrete LUT-vs-Horner comparisons live in [`verify_ntq_exact_q.py`](verify_ntq_exact_q.py) against sample centroids and [`receipts/receipt_fs_sh6e.json`](receipts/receipt_fs_sh6e.json).
2. **FP16 vs. FP32 LUT footprint and cache scope (`NTQConeLUTSpec.lean`, Theorems 6.4a–6.4b):** `ntqPosTableBytes`, `ntq_lut_exact_bytes` (`256 B` / `1024 B`), and `ntq_lut_under_1pct_l1d` apply strictly to 2-byte FP16 positive-half tables against `128 KiB` Apple P-core L1D (failing `< 1%` on `64 KiB` E-core L1D at `k_fine = 6`: `1024 / 65536 = 1.5625%`). As `verify_ntq_exact_q.py` `NC4` catches, FP16 LUT rounding (`≤ 1/512`; `6.59e-4` on sample) is worse than FP32 Horner max error (`6.582e-4`), so strict accuracy dominance over Horner requires a 4-byte FP32 LUT (`512 B` / `2048 B`), whose `k_fine = 6` footprint (`2048 B = 1.5625%` of `128 KiB` P-core L1D) exceeds the Lean-certified `< 1%` bound.
3. **Deterministic vector algebra vs. stochastic unbiasedness / 4-bit quantizer (`NTQConeLUTSpec.lean`, Theorems 6.1–6.2b):** `centered_cone_alpha_identity`, `alpha_star_minimizes_query_energy`, and `centered_beats_uncentered_on_narrow_cone` formalize exact deterministic unit-sphere and orthogonal-projection algebra over `List Rat`. Lean formalizes no 4-bit quantizer, statistical unbiasedness ($\mathbb{E}[Q(d - \mu)] = d - \mu$), Lloyd-Max codebook, or Gaussian SQNR (the `> 0.83 dB` Gaussian SQNR proof lives in [`verify_ntq_exact_q.py`](verify_ntq_exact_q.py), and empirical recall/unbiasedness checks rely on bundled JSON receipts).
4. **Interface check vs. substantive `zero_mask` necessity (`NTQConeLUTSpec.lean`, Theorems 6.3a–6.3b):** `zero_mask_preserves_exact_zero` proves `vdot q (vzero n) = 0` and then unfolds `maskedCenteredScore true ...` (`if true then 0 else ...`) to `0` by `simp`. The substantive mathematical proof of `zero_mask` necessity is the companion theorem `unmasked_interior_zero_leaks_q_const` (Theorem 6.3b), which proves exact `⟨q, μ⟩` and `alpha / 2` leakages for `d = 0`.
5. **External empirical FiQA snapshot boundary (`BM25DominanceSpec.lean`, Theorems 5.1c–5.1d):** `fiqa_pad16_bloat_certificate` and conjuncts 3–4 of `naive_pad16_exceeds_vbyte_on_short_lists` certify pure rational arithmetic (`decide +kernel`) on hardcoded FiQA integer literals (`N_short = 66373`, `P_short = 170499`, `P_tot = 4849319`, histogram sums, `10.629` vs. `7.384` b/id) backed by bundled JSON snapshots ([`fiqa_exact_histogram.json`](fiqa_exact_histogram.json) and [`receipts/`](receipts/)) rather than re-derived from the raw FiQA corpus inside Lean.
6. **Scoped BM25 dominance regimes and `vbyteBits 0` edge behavior (`BM25DominanceSpec.lean`, Theorems 5.1d & 5.2c):**
   - Pointwise VByte dominance over `padBlockBits 16 4 b` holds only on `(1 ≤ df ≤ 4, b ≥ 2)` and `(1 ≤ df ≤ 8, b ≥ 8)` (0-bit VByte header, docID gaps only; fails on 119 `(df, b)` pairs in `[1..15] × [2..32]` starting at `df = 5, b = 2`, verified by `NC1` in [`verify_bm25_exact_q.py`](verify_bm25_exact_q.py)).
   - Strict `OptPFD128` dominance over `AdaptiveGap-16` in conjuncts 3–4 of `optpfd128_beats_ag16_on_jumps` requires distinct sub-blocks (`1 ≤ e = s ≤ 8`) and the 16-bit packed header (vs. the 24-bit wire prototype), failing when exceptions cluster (`s < e`, verified by `NC2` in [`verify_bm25_exact_q.py`](verify_bm25_exact_q.py)).
   - `vbyteBits 0` evaluates to `0` (undercounting a 0-bit gap vs. an 8-bit real VByte byte), though every theorem safely guards `b ≥ 2`.
