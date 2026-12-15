# `lean4_kv_bellows` — Pre-RoPE CarrierKV, Opus Water-Filling & BellowsKV / xKV Roofline Formalization

Pure-`Init` (`Init.Data.Rat` only, zero Mathlib) Lean `v4.36.0` companion suite backing `fs-xt2u` (Pre-RoPE CarrierKV + Opus/SpectrumQuant reverse water-filling barrier) and `fs-bnu8` (BellowsKV cross-layer hidden-state sharing capacity & decode-compute impossibility + low-rank `xKV` separation).

## Contents

| Module / Script | Frozen Spec | Public Theorems / Controls | Role |
| :--- | :--- | ---: | :--- |
| [`CarrierKVOpusProofs.lean`](CarrierKVOpusProofs.lean) | [`CarrierKVOpusSpec.lean`](CarrierKVOpusSpec.lean) | 14 theorems | Partial-RoPE pre-rotation carrier decomposition, positive-scale invariance of rational normalization, 2D rational rotation/phasor recurrence, value-centering epilogue, finite-sample mean-subtraction optimality, and 4-block uniform affine MSE-proxy thresholds (`99/13`, `10571/2254`, equal-variance blowups). |
| [`BellowsKVProofs.lean`](BellowsKVProofs.lean) | [`BellowsKVSpec.lean`](BellowsKVSpec.lean) | 13 theorems | Matched-bitwidth BellowsKV capacity ratios and `1.8x` minimum layer spans across 6 model configs, single-query (`q = 1`) decode MAC blowup and compute-vs-bandwidth slowdown, parameterized `ridge <= 180 FLOP/B` bound, fused zero-writeback arithmetic intensity lower bound, and iso-regime / factored cross-regime low-rank `xKV` reconstruction-FLOP separation. |
| [`verify_kv_exact_q.py`](verify_kv_exact_q.py) | — | 4 negative controls | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay of all 14 `CarrierKVOpus` identities plus Qwen3.5-4B empirical MSE/KL proxy replay. |
| [`verify_bellows_exact_q.py`](verify_bellows_exact_q.py) | — | 5 negative controls | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay of all 13 `BellowsKV` / `xKV` bounds across the 6 model tuples and Apple Silicon reference ridges. |
| [`lean-toolchain`](lean-toolchain) | — | — | Pinned toolchain (`leanprover/lean4:v4.36.0`). |

All 27 proof theorems compile with zero `sorry`/`admit`/`native_decide`/custom axioms (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`), pass `leanchecker`, and pass opaque-conclusion vacuity checks.

## Formalization & Modeling Scope Boundaries

Because this suite targets zero-dependency pure `Init.Data.Rat` verification, the following abstraction boundaries live outside Lean and are stated explicitly rather than conflated with kernel-checked theorems:

1. **Positive rational scale invariance vs. real `exp`-softmax (`CarrierKVOpusSpec.lean`, Theorems 2a–2b):**
   `nope_carrier_cancels_in_softmax` and `nope_carrier_cancels_in_softmax_vec` operate over `Init.Data.Rat` (no `Real.exp`) and prove multiplicative positive-scale invariance of rational list normalization (`(a * w_i) / ∑(a * w_j) = w_i / ∑ w_j` for `a > 0`) together with unit-sum normalization (`listSum (softmaxWeights w) = 1`). They do not formally compose with the additive `dotList q.nope c_pre.nope` term in `partial_rope_carrier_decomp`; applying them to additive NoPE logit-shift cancellation in real attention softmax relies on the unformalized real exponential homomorphism $\exp(z + \Delta) = \exp(\Delta)\exp(z)$ (with $a = \exp(\Delta) > 0$, or after $1/\sqrt{d}$ scaling).
2. **Rational unit-circle domain (`CarrierKVOpusSpec.lean`, Theorems 1 & 3a–3c):**
   `rot2`, `phasorPow`, and `partial_rope_carrier_decomp` operate over `Rat`, so `h_unit : c * c + s * s = 1` quantifies over rational (Pythagorean) unit-circle pairs rather than irrational $(\cos\theta, \sin\theta)$. Because these theorems are purely polynomial identities over a field, they lift verbatim to $\mathbb{R}$, while trigonometric RoPE angles remain external to Lean.
3. **4-equal-block uniform affine MSE proxy (`CarrierKVOpusSpec.lean`, Theorems 6a–6e):**
   The `opus_*` theorems certify exact rational ratios and thresholds (`99/13`, `10571/2254`, and equal-variance blowups `1129/441`, `1525/441`, `80357/47089`, `181/49`) for the definitional proxy `totalMSE4 = ∑ w_k / (2^{b_k} - 1)^2`. Equal block widths, shared dynamic-range-to-std proportionality across bit-widths, and the empirical KL-to-MSE inversion in `verify_kv_exact_q.py` are external modeling assumptions. Note also that `qDenom 0 = 0` gives totalized `blockMSE w 0 = 0` in `Rat`; all theorems restrict to `b ∈ {3, 4, 5, 6}`.
4. **Idealized single-query (`q = 1`) matched-bitwidth roofline (`BellowsKVSpec.lean`, Theorems 1a–3c):**
   - `bellows_exceeds_apple_silicon_ridge` takes `ridge ≤ 180 FLOP/B` (alongside `H ≥ 1536`, `b_kv ≤ 4`) as an explicit hypothesis grounded externally in empirical Apple Silicon measurements (M4 Pro `38.4 FLOP/B`, Base M5 `94.5 FLOP/B`).
   - Architecture-specific theorems (`bellows_expands_gemma4_26b_31b_n2`, `bellows_expands_gqa_n2`, `bellows_min_span_for_1p8x`, `bellows_mac_blowup_models`) hardcode integer config tuples for 6 production models, verified externally against model configs.
   - `bellows_mac_blowup_*` and `bellows_compute_wall_exceeds_bw` formalize single-query (`q = 1`) decode (invariant in independent-prompt batch size `B`) and do not model shared-prefix multi-query (`q > 1`) SDPA amortization.
   - `xkvReloadFlops` models reconstruction GEMM FLOPs only and omits SVD construction cost.
   - `xkv_amortized_compute_separation` explicitly factors the cross-regime ratio `(r / H) * (1 / M)` between one-shot resting-disk `.pfxd` reload into uncompressed live KV RAM and online per-step BellowsKV.

## Verification

From the repository root:

```bash
python3 research/lean4-companions/verify_all_lean.py --suite kv_bellows --vacuity
```
