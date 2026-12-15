# Paper #8 Pure-Kernel Lean 4.36 Suite (`Paper8OCR` + `Paper8T2BCompanion`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization partitioned cleanly into two specification-locked suites with zero deleted proofs:

## 1. Published Paper #8 Suite (`Paper8OCRSpec.lean` / `Paper8OCRProofs.lean`, 12/12 theorems)

Aligned **1-to-1** with Section 2 and Appendix A of `research/08-gated-vlms-attention-hallucination/main.tex`:

| # | Theorem | Paper #8 Mapping |
| --- | --- | --- |
| 1 | `phi_envelope_boundary_and_monotone` | Theorem 1 boundary values ($\Phi(0,\Delta_z)=\Phi(\alpha,0)=0$, $\Phi(1,\Delta_z)=\tanh(\Delta_z/2)$) & monotonicity |
| 2 | `softmax_subset_tv_le_phi_envelope` | Theorem 1 Eq. (1)–(2) sharp softmax TV perturbation envelope $\mathrm{TV}(p',p)\le\Phi(\alpha,\Delta_z)$ |
| 3 | `phi_envelope_two_point_attainment` | Theorem 1(1) exact 2-point attainment witness + strict Branch-1 dominance $g(y_2^\star)<f(x_1^\star)$ on $(0,1)\times(0,\infty)$ |
| 4 | `phi_envelope_small_alpha_bound` | Theorem 1(2) global bound $\Phi(\alpha,\Delta_z)\le\alpha(e^{\Delta_z}-1)$, explicit $O(\alpha^2)$ sandwich, and $\alpha\to 0^+$ limit |
| 5 | `gated_attention_output_perturbation_bound` | Theorem 1(3) Eq. (3) fixed-gate attention output perturbation bound |
| 6 | `gated_attention_output_perturbation_with_gate_drift` | Theorem 1(3) full softmax + widened $M_V$ + $+\Delta_g M_V$ gate-drift output bound |
| 7 | `split_crc_finite_sample_exchangeable_bound` | Theorem 2 exact finite-sample exchangeable Split-CRC (`+B/(n+1)`, left-continuous strict `<`) under arbitrary ties |
| 8 | `split_crc_negative_controls_violate` | Theorem 2 negative controls: omitting `+B/(n+1)` and right-continuous non-strict `<=` under ties |
| 9 | `scrc_i_dkw_event_reduction` | Proposition 2.1(1) exact finite-event reduction of tightened `SCRC-I-DKW` (Appendix A.2) |
| 10 | `scrc_pac_rcps_event_reduction` | Proposition 2.1(2a) exact event & union-bound PAC reduction of `SCRC-PAC-RCPS` without monotonicity |
| 11 | `scrc_pac_dkw_layer_cake_and_ratio` | Proposition 2.1(2b) exact $M$-slice layer-cake upper step quantization & uniform ratio bound of `SCRC-PAC-DKW` |
| 12 | `oracle_selective_risk_impossibility` | Proposition 2.2 exact oracle selective-risk floor $\max(0, 1-(1-p_{\mathrm{err}})/\xi)$ & impossibility threshold |

- **Honest Formalization Boundary:** All 12 algebraic, finite-sample exchangeable, and event-level reductions above are machine-checked directly in the Lean 4.36 kernel. Specifically, Theorem 2 (`split_crc_finite_sample_exchangeable_bound`) formalizes the exact deterministic leave-one-out bag average over `Fin (n + 1)` (the combinatorial core of exchangeability), Proposition 2.2 (`oracle_selective_risk_impossibility`) is over finite `Fin Ω`, and measure-theoretic i.i.d. concentration primitives (Massart–DKW uniform CDF tail bounds and Clopper–Pearson / Hoeffding–Chernoff KL conditional tail bounds) enter Lean theorems 9–11 (Proposition 2.1) as explicit finite-`Ω` event-probability hypotheses; numerical and exact-rational verification lives in `artifact/verify_stdlib.py --check` (AST-audited zero-float Tier-1 verifier) and `artifact/test_wave2b_pipeline_cpu.py`.

## 2. Companion T2B Track Suite (`Paper8T2BCompanionSpec.lean` / `Paper8T2BCompanionProofs.lean`, 9/9 theorems)

Preserves the 9 companion T2B-track theorems (`le_cam_silent_recall_floor`, `emitted_token_blindness_auroc_ceiling`, `emitted_token_blindness_3point_attainment`, `emitted_token_blindness_mixture_ceiling`, `emitted_token_blindness_fpr_and_escalation_floor`, `single_head_softmax_tv_perturbation`, `async_ane_overlap_roofline`, `raw_multiset_deficit_antitone`, `catalan_dyck_subcritical_bound`) that lie outside Paper #8's published `main.tex`.

- **Companion Scope Notes:** `async_ane_overlap_roofline` proves algebraic identities and inequalities directly on the `asyncANELatency` roofline formula (not a hardware execution model); `catalan_dyck_subcritical_bound` proves the scalar central-binomial upper bound (not the graph/tree cluster-counting bijection); `le_cam_silent_recall_floor` is named `_recall_floor` while stating the equivalent recall ceiling `E_Q[φ] ≤ min 1 (E_{P₀}[φ] + η)` (FPR floor).

## 3. Audit Status & Replay

- **Status:** `12/12` Paper #8 theorems + `9/9` Companion T2B theorems: bit-for-bit spec-to-proof match, `0 sorry`, `0 admit`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `21/21` opaque-conclusion vacuity probes rejected (`audit_lean_proof.py --run-lean --vacuity-check` **AUDIT PASSED, 0 errors, 0 warnings**).
- **Replay (via `fast-worker` `mem-heavy` lane):**
  ```bash
  .venv/bin/fast-worker run --profile mem-heavy --label "lean-p8-replay" \
    -e PATH="$HOME/.elan/bin:/usr/bin:/bin:/usr/local/bin" -- \
    bash -c "cd research/08-gated-vlms-attention-hallucination/artifact/lean4_ocr && lake exe cache get && lake build Paper8OCRProofs Paper8T2BCompanionProofs"
  ```
