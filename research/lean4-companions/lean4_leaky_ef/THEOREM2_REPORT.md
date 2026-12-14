# Theorem #2: Stability, Non-Normal Limit Cycles, & Optimal Decay $\gamma^\star$ for Double-Quantized Leaky Error Feedback (`int8_ef4` / `int6_ef4`)

## 1. Epistemic & Verification Status Certificate

- **Mathematical Status:** **Complete (Post-Blind-Audit Reconciled)** — all worst-case, exact piecewise-integral RMS, 2×2 Loewner PSD & Lyapunov trace-duality/congruence, steady-state Lyapunov $\gamma_{\mathrm{SS, II}}^\star$, IEEE-754 `qRoundEven` decay-deadband threshold & tie-parity dichotomy, mid-riser vs. symmetric total-bit dichotomy, and rounding-mode-invariant non-normal limit-cycle / 10-step extinction / high-$g$ Model-I boundary theorems are proved and formally machine-checked in Lean 4.36. All empirical checks use authentic `Qwen3.5-4B` production semantics (`bf16_exact=False`, exact `rms_eps = 1e-6 / 128`, `bfloat16` activations, `tokenizers.Tokenizer` BPE on non-repeating text), apples-to-apples state metrics (`U_SNR`, `S12`, `S8`), and exact integer-byte decimal UMA accounting.
- **Lean 4 Formalization Artifact:** [`LeakyEFProofs.lean`](LeakyEFProofs.lean)
  - **Toolchain:** Lean `v4.36.0` (`ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0`, pure `Init.Data.Rat`, zero Mathlib, zero external packages, compiles cleanly with `0` errors and `0` warnings under `lean -M 3072`).
  - **Deterministic Audit (`audit_lean_proof.py --run-lean --vacuity-check`):** **`AUDIT PASSED (0 errors, 0 warning(s))`** across all **26 named main theorems** cited in Section 3 (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` custom axioms, **26/26 opaque-conclusion vacuity probes rejected compilation**).
  - **`#print axioms` Certificate ([`axioms_receipt.txt`](axioms_receipt.txt)):** Checked across all **61 public theorems** in `LeakyEFProofs.lean` — every theorem depends strictly on a subset of `[propext, Classical.choice, Quot.sound]`.
- **Numerical & Real-Checkpoint Receipts (archived in `research/lean4-companions/lean4_leaky_ef/`):**
  - [`phase1_probe.py`](phase1_probe.py) / [`phase1_results.json`](phase1_results.json): $10^5$ scalar trajectories $\times 40$ steps ($4\times 10^6$ trajectory-steps) + $2\times 10^4$ non-normal $2\times 2$ exact-identity checks (`max_id_err = 6.38e-16 / 8.61e-16 / 3.65e-13`, `0` bound violations), $\gamma$-sweep, $T=1024$ $128\times 128$ GDN bit-width sweep, Ruiz $\kappa=73.5$ & non-normal witnesses.
  - [`phase1b_deep_falsification.py`](phase1b_deep_falsification.py) / [`phase1b_results.json`](phase1b_results.json): `500k` normal-range (`amax >= qmax * 2^-126`) vs `50k` subnormal-edge BF16 scale boundary checks, complex rotation $A = 0.98 R(\theta)$ ($0^\circ\text{–}180^\circ$), $T=4096$ 3-regime GDN stress (standard / crest-spiky / sparse-small updates), exact integer-byte decimal UMA RAM bucket table (`B=1..64` across `8/16/24/36/48 GB` at `78%`/`80%`, separating `BF16 KV` vs `Q4-QuaRot KV`).
  - [`phase1c_parity_and_anomalies.py`](phase1c_parity_and_anomalies.py) / [`phase1c_results.json`](phase1c_results.json): Production bit-level parity vs `fast_shared.gdn_kernels` (`max_codec_abs_diff = 2.38e-7`, `max_recurrence_y_diff = 2.78e-6`).
  - [`phase1d_real_qwen35_cpu.py`](phase1d_real_qwen35_cpu.py) / [`phase1d_real_qwen35.json`](phase1d_real_qwen35.json): Authentic `Qwen3.5-4B` Stage-0 audit (`T=384` non-repeating BPE corpus, `216` unique tokens, `bfloat16` activations, `bf16_exact=False`, exact `rms_eps = 1e-6 / 128` matching `packages/fast-qwen3/src/fast_qwen3/model.py:2644, 2774-2775, 2824-2825`) covering isolated Layers `0, 1, 2`, apples-to-apples `U_SNR` / `S12` / `S8` metrics, FP16 block-scale subnormal/FTZ counts, AND chained `L0 (FP32) -> L1 (quant) -> MLP1 -> L2 (quant)` propagation.
  - [`phase1e_receipts.py`](phase1e_receipts.py) / [`phase1e_receipts.json`](phase1e_receipts.json): Full static pole census (`768` heads of `Qwen3.5-4B` + `960` heads of `Qwen4-35B-A3B`), idle-block BF16 vs FP16 scale ratchet (`sigma in {1.0, 1e-3}`, `g=0.99`, `T=512`), Model-II Lyapunov vs 1-step MSE + Loewner PSD eigenvalue audit, `_blk32_state` zero-init `ef` sentinel corruption check, and mid-riser vs symmetric bit-conservation dichotomy.
  - [`steal_probes/reconcile_probe.py`](steal_probes/reconcile_probe.py) / [`steal_probes/reconciled_probe_results.json`](steal_probes/reconciled_probe_results.json): Authentic full-depth `Qwen3.5-4B` `L0 / L1 / L12 / L20 / L30` (`T=256`, `bfloat16` + `tokenizers` + `bf16_exact=False` + `rms_eps = 1e-6/128`).
- **Scope Caveats (Honest Separation of Formal vs. Empirical):**
  - Lean 4 verifies over $\mathbb{Q}$ (`Rat`) all exact scalar and $2\times 2$ identities, worst-case contraction bounds, exact IEEE-754 `qRoundEven` (ties-to-even, matching Metal `precise::rint`) and `qRound` bounds, exact piecewise-polynomial moment integrals for `/14` and `/15`, $2\times 2$ Loewner PSD innovation dominance, $2\times 2$ algebraic Lyapunov trace-duality `P = A P Aᵀ + Q ∧ M = Aᵀ M A + I → tr(P) = tr(M Q)` & PSD congruence preservation, $2\times 2$ steady-state Lyapunov $\gamma_{\mathrm{SS, II}}^\star$, exact `qRoundEven` decay deadband & tie-parity dichotomy, mid-riser vs. symmetric total-bit dichotomy, $\gamma=0$ deadband lock, and explicit infinite parametric non-normal limit cycles / 10-step full extinction / high-$g$ Model-I fixed-point boundary.
  - General $D\times D$ Lyapunov/Loewner extensions follow by the identical quadratic factorization $v^\top (Q_{\mathrm{II}}(\gamma) - Q_{\mathrm{I}}(\alpha_{\mathrm{ef}})) v = \sigma_e^2 \|(\alpha_{\mathrm{ef}} A - \gamma I)^\top v\|_2^2 \ge 0$ and trace duality $\operatorname{tr}(P) = \operatorname{tr}(M Q)$ (verified numerically on 2×2 and 8×8 systems), while the white-noise quantization covariance model ($\mathbb{E}[\eta_t \eta_s^\top] = \sigma_b^2 \delta_{ts} I$, $\mathbb{E}[\eta_t e_t^\top] = \rho I$) is a standard Bennett high-rate quantization model tested empirically on real activations.
  - BF16 scale dynamics (`amax >= qmax * 2^-126` normal-range boundary vs. subnormal regime) and full-model GPU benchmarks (`MATH-500`, `Cat-4 JSON`, `16K NoLiMa`) sit outside the Lean kernel; GPU E2E validation is gated in Ticket `[S1]`. External prior-art citation [Joint KV+Recurrent Quantization (arXiv:2611.38968v1)](https://arxiv.org/abs/2611.38968v1) is cited solely as external literature context from the prior-art sprint, not as an internal proof dependency.

---

## 2. Core Architectural Discovery: Model I (Pre-Transition) vs. Model II (Post-Transition $\Sigma\Delta$)

Inspecting `packages/fast-shared/src/fast_shared/gdn_kernels.py` (lines 39–41, 312–345, 375–376, 512–554, 707–817) reveals a critical mismatch with `research/ARCHITECTURE_MATH.md` (§1.3, lines 98–104):

- **Model I — Pre-Transition Residual Restoration (EXACT shipped `gdn_kernels.py` `int8_ef4`):**
  $$\tilde{S}_{t-1} = \hat{X}_{t-1} + \gamma e_{t-1}, \qquad U_t = A_t \tilde{S}_{t-1} + B_t, \qquad \hat{X}_t = Q_b(U_t), \qquad e_t = Q_{b_{\mathrm{ef}}}(U_t - \hat{X}_t).$$
  `gdn_kernels.py` restores $\tilde{S}_{t-1} = \hat{X}_{t-1} + \gamma e_{t-1}$ **before** multiplying by $A_t = g_t(I - \beta_t k_t k_t^\top)$. It is **not** a post-transition $\Sigma\Delta$ noise-shaper with $H_e(z) = 1 - \gamma z^{-1}$; it is a two-stage hierarchical $(b + b_{\mathrm{ef}})$-bit state quantizer with an accidental 5% residual shrinkage (`GDN_EF4_DECAY = 0.95`) and a boundary-overshooting `/14.0` denominator (`{-7..7}/14`) on the 4-bit residual nibble.
  - **Critical Sentinel Invariant (`gdn_kernels.py:375–376`):** `_blk32_state` upgrades a 2-tuple `(q, sc)` by setting `ef = mx.zeros_like(q_nib)` (`nib == 0` encodes exact `0.0`, while nonzero codes `1..15` map to `-7..+7`). Any drop-in replacement MUST preserve the `nib == 0 -> 0.0` sentinel invariant!
- **Model II — Post-Transition Leaky Error Feedback ($\Sigma\Delta$):**
  $$\tilde{U}_t = A_t \hat{X}_{t-1} + B_t + \gamma e_{t-1}, \qquad \hat{X}_t = Q_b(\tilde{U}_t), \qquad e_t = Q_{b_{\mathrm{ef}}}(\tilde{U}_t - \hat{X}_t).$$
  Here $A_t$ acts only on coarse $\hat{X}_{t-1}$, and $\gamma e_{t-1}$ is injected *after* $A_t$.

---

## 3. Exact Proved Theorems & Closed-Form $\gamma^\star$

Let $\eta_t := (\text{pre-quant}) - \hat{X}_t$ ($|\eta_t| \le \varepsilon_b = \Delta_b/2$) and $\zeta_t := \eta_t - e_t$ ($|\zeta_t| \le \varepsilon_{\mathrm{ef}} = \Delta_{\mathrm{ef}}/2$, with $0 \le \varepsilon_{\mathrm{ef}} < \varepsilon_b$). Under IEEE-754 round-half-to-even `qRoundEven` (`qRoundEven_err_le_half`, `qEf4Even_err_le_one_twenty_eighth`, `qEf4C15_err_le_one_thirtieth`, `qEf4C15_zero`):
- Shipped `/14` (`qEf4Even`): $|\eta - e| \le 1/28$ on $|\eta| \le 1/2$.
- Centered `/15` (`qEf4C15`): $|\eta - e| \le \mathbf{1/30}$ on $|\eta| \le 1/2$, AND `qEf4C15(0) = 0` (exact zero + `nib == 0` sentinel preserved!).

### Theorem 2.1 — Exact Telescoping Identities & Non-Asymptotic Worst-Case Bounds
*Lean 4 (7 theorems):* `model1_step_identity`, `model1_unrolled_bound`, `model1_minimax_gamma_star`, `model2_telescoping_identity`, `model2_telescoping_2x2_identity`, `model2_unrolled_bound`, `model2_minimax_gamma_star`.

- **Model I:** $d_t := \tilde{S}_t - S_t^\star$ obeys $d_t = A_t d_{t-1} - (1-\gamma)\eta_t - \gamma\zeta_t$. Under $|A_j| \le g < 1$:
  $$|d_t| \le g^t |d_0| + \frac{1 - g^t}{1 - g}\Bigl(|1 - \gamma|\,\varepsilon_b + |\gamma|\,\varepsilon_{\mathrm{ef}}\Bigr).$$
  Unique minimax optimal decay: **$\gamma_{\mathrm{wc, I}}^\star = 1$** (independent of $A_t, g$), strictly beating `0.95`.
- **Model II:** With $\xi_t := \tilde{U}_t - S_t^\star = (\hat{X}_t - S_t^\star) + \eta_t$, the exact matrix telescoping identity is:
  $$\xi_t = A_t \xi_{t-1} + (\gamma I - A_t)\eta_{t-1} - \gamma\zeta_{t-1}, \qquad \hat{X}_t - S_t^\star = \xi_t - \eta_t.$$
  For scalar $A_t = g I$ ($0 \le g < 1$):
  $$|\xi_t| \le g^t|\xi_0| + \frac{1 - g^t}{1 - g}\Bigl(|\gamma - g|\,\varepsilon_b + |\gamma|\,\varepsilon_{\mathrm{ef}}\Bigr), \qquad |\hat{X}_t - S_t^\star| \le |\xi_t| + \varepsilon_b.$$
  Unique minimax optimal decay: **$\gamma_{\mathrm{wc, II}}^\star(g) = g$**, beating $\gamma = 0$ by $g(\varepsilon_b - \varepsilon_{\mathrm{ef}})/(1-g)$ and beating $\gamma = 1$ by $\varepsilon_b + \varepsilon_{\mathrm{ef}}$.

### Theorem 2.2 — Exact Piecewise-Integral Moments, Loewner PSD & Lyapunov Trace-Duality, & Exact $\gamma_{\mathrm{SS, II}}^\star$
*Lean 4 (7 theorems):* `quadratic_unique_min`, `exact_piecewise_ef4_moments_and_hierarchy`, `pre_vs_post_loewner_psd_2x2`, `lyapunov_trace_duality_2x2`, `model2_lyapunov_ss_gamma_star_2x2`, `model2_lyapunov_isotropic_reduction`, `model2_rms_additive_dither_gamma_star`.

Let $\sigma_b^2 = \mathbb{E}[\eta^2] = 1/12$, $\sigma_e^2 = \mathbb{E}[e^2]$, $\rho = \mathbb{E}[\eta e]$, $\alpha_{\mathrm{ef}} := \rho/\sigma_e^2$, and $\sigma_{\mathrm{eff}}^2 := \sigma_b^2 - \rho^2/\sigma_e^2$ (evaluated directly from exact piecewise-polynomial antiderivatives over `uniformOddCells` — zero hardcoded formulas!):

1. **Exact Cell-Integral Moments & Model-I Hierarchy (`exact_piecewise_ef4_moments_and_hierarchy`):**
   - **Model I RMS optimal:** $\gamma_{\mathrm{RMS, I}}^\star = \alpha_{\mathrm{ef}}$ (independent of $A_t, g_t$!).
   - **Shipped `/14` (`M=7`, `denom=14`):** $\sigma_e^2 = 33/392$, $\rho = 131/1568$, $\operatorname{Cov}(\eta,\zeta) = -1/4704 \neq 0$, so **$\gamma_{\mathrm{RMS, I}}^\star = \alpha_{\mathrm{ef}} = \mathbf{131/132 \approx 0.992424}$**.
   - **Centered `/15` (`M=7`, `denom=15`, sentinel-safe):** $\sigma_e^2 = \rho = 56/675$, so **$\gamma_{\mathrm{RMS, I}}^\star = \alpha_{\mathrm{ef}} = \mathbf{1}$** and $\mathrm{MSE}_{15}(1) = \mathbf{1/2700}$.
   - **Strict Ordering:** $\mathrm{MSE}_{15}(1) < \mathrm{MSE}_{14}(131/132) < \mathrm{MSE}_{14}(1) < \mathrm{MSE}_{14}(0.95)$.
2. **Exact Loewner PSD Dominance & Lyapunov Congruence (`pre_vs_post_loewner_psd_2x2`, `lyapunov_trace_duality_2x2`):**
   Under white quantization noise, Model I at $\gamma = \alpha_{\mathrm{ef}}$ has pre-quantization innovation covariance $Q_{\mathrm{I}}(\alpha_{\mathrm{ef}}) = \sigma_{\mathrm{eff}}^2 A A^\top$, whereas Model II at ANY $\gamma \in \mathbb{R}$ has $Q_{\mathrm{II}}(\gamma) = \sigma_b^2 A A^\top - \rho\gamma(A + A^\top) + \sigma_e^2 \gamma^2 I$. Their exact difference factors as a PSD square:
   $$Q_{\mathrm{II}}(\gamma) - Q_{\mathrm{I}}(\alpha_{\mathrm{ef}}) = \sigma_e^2 (\alpha_{\mathrm{ef}} A - \gamma I)(\alpha_{\mathrm{ef}} A - \gamma I)^\top \succeq 0 \qquad \forall \gamma \in \mathbb{R}, \;\forall A.$$
   By congruence preservation (`lyapunov_trace_duality_2x2`: $D \succeq 0 \implies B D B^\top \succeq 0$), every term $A^k (Q_{\mathrm{II}}(\gamma) - Q_{\mathrm{I}}(\alpha_{\mathrm{ef}})) (A^k)^\top \succeq 0$, so the steady-state pre-quantization error covariance satisfies **$P_{\mathrm{II}}(\gamma) \succeq P_{\mathrm{I}}(\alpha_{\mathrm{ef}})$ in Loewner PSD order for EVERY $\gamma \in \mathbb{R}$ and EVERY stable $A$**, with strict inequality unless $\alpha_{\mathrm{ef}} A = \gamma I$ (scalar $A$ only!).
3. **Exact Steady-State Lyapunov Minimizer for Model II (`lyapunov_trace_duality_2x2`, `model2_lyapunov_ss_gamma_star_2x2`, `model2_lyapunov_isotropic_reduction`):**
   For any $P = A P A^\top + Q$ and symmetric observability Gramian $M = A^\top M A + I$ ($\operatorname{tr}(M) > 0$), exact algebraic trace duality proves $\operatorname{tr}(P) = \operatorname{tr}(M Q)$, so the steady-state Model-II pre-quantization MSE $\operatorname{tr}(P_{\mathrm{II}}(\gamma)) = \operatorname{tr}(M Q_{\mathrm{II}}(\gamma))$ is uniquely minimized at:
   $$\gamma_{\mathrm{SS, II}}^\star(A) = \alpha_{\mathrm{ef}} \cdot \frac{\operatorname{tr}(M A)}{\operatorname{tr}(M)}.$$
   - **Scope Correction vs. One-Step Innovation:** The trace-average $\alpha_{\mathrm{ef}}\operatorname{tr}(A)/D$ minimizes **1-step innovation** $\operatorname{tr}(Q_{\mathrm{II}}(\gamma))$ ONLY; on heterogeneous or non-normal $A$ it can lose **`+4.4 to +9.8 dB`** steady-state MSE vs. $\gamma_{\mathrm{SS, II}}^\star(A)$ (e.g., `diag(0.99, 0.20)`: 1-step `0.595` vs Lyapunov `0.9740`, `+9.82 dB`; Ruiz-like `[[0.95, 4],[0, 0.50]]`: 1-step `0.725` vs Lyapunov `0.9815`, `+4.37 dB`, `phase1e_receipts.json`).
   - **Isotropic Reduction (`model2_lyapunov_isotropic_reduction`):** When $M = c I$ — in particular for scaled orthogonal/rotational operators $A = g R(\theta)$ ($M = (1-g^2)^{-1} I$, relevant to Mamba-3 / RWKV-7 / wave PDEs) — $\gamma_{\mathrm{SS, II}}^\star$ collapses identically to $\alpha_{\mathrm{ef}} \frac{\operatorname{tr}(A)}{D} = \alpha_{\mathrm{ef}}\,g\cos\theta$ (**negative** for $\theta > 90^\circ$!).

### Theorem 2.3 — $\gamma = 0$ Deadband Lock, IEEE-754 `qRoundEven` Decay Deadband & Tie-Parity Dichotomy, & Mid-Riser vs. Symmetric Bit Dichotomy
*Lean 4 (4 theorems):* `gamma0_deadband_lock`, `decay_deadband_exact_threshold`, `total_bit_midriser_conservation`, `total_bit_midriser_vs_symmetric_dichotomy`.

- **$\gamma = 0$ Deadband Lock (`gamma0_deadband_lock`):** Any constant sub-LSB input $0 < c < \Delta_b/2$ locks $\hat{X}_t \equiv 0$ while $S_t^\star = c\frac{1-g^t}{1-g} \to \frac{c}{1-g} = \Omega((1-g)^{-1}\Delta_b)$.
- **Exact `qRoundEven` Decay Deadband & Tie-Parity Dichotomy (`decay_deadband_exact_threshold`):**
  On a uniform integer grid with extremal peak $N \in \mathbb{Z}_{>0}$ and decay $g < 1$:
  - **Strict deadband (`2 N (1 - g) < 1`):** `qRoundEven(g * N) = N` (extremal peak freezes).
  - **Exact half-ULP tie (`2 N (1 - g) = 1`):** `qRoundEven(g * N) = if (N - 1) % 2 = 0 then N - 1 else N` — **even $N$ (`508, 496, 434, 254`) deadbands at the tie, while odd $N$ (`127, 381, 465`) escapes to $N - 1$!**
  - **Strict escape (`1 < 2 N (1 - g) < 3`):** `qRoundEven(g * N) = N - 1`.
  - **Idealized bit-width rule (`2 N = 2^{b + b_ef}`):** $2 N (1 - g) < 1 \iff b + b_{\mathrm{ef}} < \log_2\frac{1}{1-g}$ (**NO `+1`!**). For finite symmetric grids where $2 N_{\mathrm{eff}} < 2^{b + b_{\mathrm{ef}}}$, the exact criterion is $2 N_{\mathrm{eff}} < \frac{1}{1-g}$ (e.g., at $g = 0.999$, $\log_2(1000) = 9.966 < 10$, yet `int6_ef4 c15` has $2 N_{\mathrm{eff}} = 930 < 1000$ and still strictly deadbands!).
  - **Real Checkpoint Census (`phase1e_receipts.json`):** `Qwen3.5-4B` has **`69/768 (8.98%)`** heads at $g_0 \ge 0.999$ (`L0 max_g0 = 0.999886` requiring **`13.10` bits**, `L1 max_g0 = 0.999819` requiring **`12.43` bits**); `Qwen4-35B-A3B` has **`156/960 (16.25%)`** heads at $g_0 \ge 0.999$ (`L0 max_g0 = 1.000000` requiring **`22.32` bits**, `L1 max_g0 = 0.999989` requiring **`16.48` bits**).
- **Mid-Riser vs. Symmetric Total-Bit Dichotomy (`total_bit_midriser_vs_symmetric_dichotomy`):**
  At fixed total bits $b + b_{\mathrm{ef}} = 10$ (`1.3125 B/elem`):
  - **Mid-riser EF (`2^{b_ef}` levels, NO exact zero/sentinel):** $N_{\mathrm{eff}} = (2^{b-1}-1)2^{b_{\mathrm{ef}}}$ is strictly increasing in $b$, so **`int8_ef2` ($127\times 4 = 508$) $>$ `int6_ef4` ($31\times 16 = 496$)** (and at $8$ total bits, `int8_blk32` $127 >$ `int6_ef2` $124 >$ `int4_ef4` $112$).
  - **Sentinel-preserving symmetric EF (`2^{b_ef}-1` centered odd OR `2^{b_ef}-2` shipped `2M`):** the ordering **REVERSES**:
    - Centered odd: `int8_ef2` ($127\times 3 = 381$) $<$ `int6_ef4` ($31\times 15 = 465$);
    - Shipped `2M`: `int8_ef2` ($127\times 2 = 254$) $<$ `int6_ef4` ($31\times 14 = 434$).
  Regardless of layout, **every** 10-bit uniform format (`<= 508` levels) sits on or below the $N_{\mathrm{crit}} = 500$ ($g = 0.999$) cliff!

### Theorem 2.4 — IEEE-754 `qRoundEven` Non-Normal Limit Cycle, Full Extinction, & High-$g$ Model-I Boundary
*Lean 4 (4 theorems):* `jordan_pow_formula`, `nonnormal_ef4_period2_invariant_gamma1`, `nonnormal_ef4_even_full_extinction`, `nonnormal_model1_c15_high_g_deadband_fixed_point`.

1. **Rounding-Mode-Invariant Full 4-Bit `ef4` Non-Normal Limit Cycle (`nonnormal_ef4_period2_invariant_gamma1`):**
   For the strictly contractive non-normal Jordan matrix $A_m = \begin{pmatrix} -1/2 & 3m \\ 0 & -1/2 \end{pmatrix}$ ($\rho(A_m) = 1/2 < 1$, $B_t \equiv 0$, $A_m^t \to 0$) and initial state $s_0 = ((-12m, 2), (0, -1/2))$ ($m \in \mathbb{Z}$), Model II with $\gamma = 1$ traps $s_0$ in an **exact period-2 limit cycle** $(-12m, 2) \leftrightarrow (+12m, -2)$ of unbounded amplitude $12|m|$ under **BOTH IEEE-754 ties-to-even (`qRoundEven`, `qEf4Even`) AND ties-away-from-zero (`qRound`, `qEf4Away`)**.
2. **Full 10-Step Extinction at Optimal $\gamma^\star = -1/2$ (`nonnormal_ef4_even_full_extinction`):**
   Starting from the exact same initial state $s_0 = ((-12, 2), (0, -1/2))$ ($m=1$), Model II at $\gamma^\star = g = -1/2$ under IEEE-754 `qRoundEven` + `qEf4Even` reaches **exact zero `((0, 0), (0, 0))` in 10 steps** and stays exact zero for all $t \ge 10$.
3. **Honest High-$g$ Model-I Deadband Fixed Point (`nonnormal_model1_c15_high_g_deadband_fixed_point`):**
   Model I at $\gamma = 1$ eliminates Model II's oscillatory $\gamma = 1$ instability, **but does NOT abolish quantization deadbands at high $g$**: for $A_k = \begin{pmatrix} 19/20 & 3k \\ 0 & 19/20 \end{pmatrix}$ ($g = 19/20 > 15/16$), even optimal Model I `1.00/c15` (`qRoundEven`, `qEf4C15`) admits the exact non-normal fixed point $s_0 = ((32k, 1), (0, -7/15))$ of unbounded amplitude $32|k|$ because $\frac{19}{20}(1 - \frac{7}{15}) = \frac{38}{75} > \frac{1}{2}$! (Absorbed-decay log-scale updates such as `fs-rmfk` Part A `log_int12_blk32` target this high-$g$ fixed-point regime.)

---

## 4. Surprising Findings & Reconciled Production Guardrails

1. **Sentinel-Safe `1.00/c15` (`GDN_EF4_DECAY = 1.0`, `/15` Centered Odd, `BF16` Scales) — Zero-Byte Real Lift (`+3.6 dB` Chained `L1 -> L2`, `+4.2..+7.9 dB` on Active Layers):**
   On authentic `Qwen3.5-4B` (`T=384` non-repeating BPE, `bfloat16` activations, `bf16_exact=False`, exact `rms_eps = 1e-6/128`, `phase1d_real_qwen35.json`):
   - **Isolated `AggY` / `U_SNR` (`L0 / L1 / L2`):** Shipped `0.95/14` (`AggY 53.39 / 43.35 / 49.66 dB`, `U_SNR 41.90 / 38.20 / 41.55 dB`) jumps to **`1.00/c15`: `AggY 53.87 / 51.25 / 53.60 dB` (`+0.48 / +7.90 / +3.94 dB`) and `U_SNR 44.86 / 42.69 / 45.50 dB` (`+2.96 / +4.49 / +3.95 dB`)** — beating `bf16` state (`34.53 / 30.68 / 34.59 dB` `U_SNR`) by **`+10.3 to +12.0 dB`** at **`-21.9%` per quantized layer** (`-16.8%` whole-model GDN RAM on 4B / `-17.8%` on 35B with L0 FP32)!
   - **Chained `L1 -> L2` (`L0 FP32`):** `1.00/c15` hits **`49.01 dB`** L2 output (**`+3.63 dB`** over shipped `0.95/14` `45.38 dB`!), edging out `1.00/mr16` (`48.65 dB`) and `1.00/c15_fp16` (`48.51 dB`) while preserving the `nib == 0` sentinel & exact `0.0`.
   - **Full-depth `L0..L30` (`steal_probes/reconciled_probe_results.json`, `T=256`, `bf16_exact=False`):** `1.00/c15` gains **`+4.2 to +5.0 dB` `AggY`** on `L1 / L12 / L20 / L30` (`54.3 / 52.5 / 54.8 / 49.5 dB` vs shipped `49.5 / 48.2 / 50.7 / 44.6 dB`, rescuing `L30` from trailing `bf16` `48.3 dB`).
2. **`1.00/mr16` Mid-Riser Breaks `_blk32_state` Zero-Init Sentinel (`-5.66 dB` Corruption):**
   `gdn_kernels.py:375–376` synthesizes `ef = mx.zeros_like(q_nib)` when upgrading 2-tuple states. Under raw mid-riser `(nib - 7.5)/16`, `nib == 0` decodes to `-0.46875 * sc`, injecting **`-5.66 dB`** state corruption (`45.35 -> 39.69 dB`, `phase1e_receipts.json`) and mapping exact `0.0` residuals to `+1/32 * sc`. **`1.00/c15` centered odd is Primary Drop-In `Part A`**, while `1.00/mr16` is gated to optional `Part B` only if sentinel coercion is removed.
3. **`FP16` Block Scales Are KILLED (`RIND`) on Live GDN (`43%–97%` Subnormal + FTZ Zero-Erasure):**
   Live `Qwen3.5-4B` block scales `sc = amax / 127` fall inside FP16 subnormals (`< 6.10e-5`) on **`51.0%` (L0), `96.0%` (L1), `94.0%` (L2)** (`0` FTZ blocks on `phase1d` `T=384` where `L0` isolated `AggY` is slightly higher [`57.81` vs `53.87`] but `L1` drops **`-1.57 dB`** [`49.68` vs `51.25`], `L2` drops **`-1.99 dB`** [`51.61` vs `53.60`], and chained `L1->L2` drops `-0.50 dB` [`48.51` vs `49.01`]); on full-depth `L0..L30` (`reconciled_probe_results.json`), `43.2%–96.8%` enter FP16 subnormals with **`21` blocks (`0.128%`) on L1 and `3` blocks (`0.018%`) on L30 flushed to exact `0.0`**, and `sigma = 1e-3` idle decay collapses to **`0.04 dB`** (`8,099` FTZ block-steps vs `40.91 dB` `BF16`, `phase1e_receipts.json`). **`BF16` block scales stay mandatory** (normal-range `|rem| <= 0.500` holds for `amax >= 127 * 2^-126` with `0.0%` violations across `500k` trials; subnormal BF16 edge `amax < 127 * 2^-126` breaks `|rem| <= 0.5` on `33.5%` of draws, `phase1b_results.json`).
4. **Apples-to-Apples Model II vs. Model I on Real GDN (`U_SNR` / `FastY`) vs. Literal `g_t * ef` Double-Decay (`-11.8 to -15.5 dB` Fast-Head Crash):**
   - Multiplying `ef` by `g_t` inside Model I double-decays residuals to $g_t^2$, crushing authentic `Qwen3.5-4B` Fast heads (`g < 0.80`) from `71.56 / 67.78 / 69.92 dB` down to **`56.09 / 55.66 / 58.16 dB`** (`-15.47 / -12.12 / -11.76 dB` on L0/L1/L2).
   - **Apples-to-apples Model II (`M2_i8_ef4_g_c15`) vs. Model I (`M1_i8_ef4_1.00_c15`):** On real `Qwen3.5-4B`, pre-quantization `U_SNR` differs modestly (**`-0.87 dB` L0, `+0.33 dB` L1, `-0.74 dB` L2**) — and 12-bit reconstructed `S12` tracks `U_SNR` identically (`-0.87 / +0.39 / -0.70 dB`) — because GDN's $A_t = g_t(I - \beta_t k_t k_t^\top)$ is a rank-1 perturbation of scalar $g_t I$ in $D=128$ ($\|A_t - \bar{\lambda} I\|_F^2 / D = O(g_t^2 \beta_t^2 / 128) \ll 1$). Even so, Model II loses **`-1.86 to -2.91 dB` on Fast heads** (`69.34 / 65.92 / 67.01` vs `71.56 / 67.78 / 69.92 dB`), collapses Fast heads by `-20..-25 dB` if fixed `gamma` is used instead of dynamic per-head `g_t`, and leaves its coarse stored `S8 = X` `-3.86 to -5.02 dB` below its own `S12 = X + E` (`-3.66 to -5.72 dB` below Model I `S12`) unless reconstructed on read.
5. **Complex/Oscillatory Mode Inversion in Model II (`Mamba-3` / `RWKV-7`):**
   On $A = 0.98 R(\theta)$ (`phase1b_results.json`), Model II fixed $\gamma = 1.0$ or $0.95$ becomes **worse than $\gamma = 0$** for $\theta > 60^\circ$ (`16.91 dB` vs `22.98 dB` at $180^\circ$), while signed $\gamma_{\mathrm{SS, II}}^\star = g\cos\theta$ recovers `46.51 dB` at $180^\circ$, and Model I (`1.00/c15`) stays flat at **`46.5 dB` across all $0^\circ\text{–}180^\circ$** (`+22.28 dB` over optimal Model II at $60^\circ$, `phase1e_receipts.json`).

---

## 5. Stage-0 Verdicts & Exact Integer-Byte Decimal UMA Buckets (`B = 1..64`, `8/16/24/36/48 GB`)

Exact integer-byte accounting (`bucket_GB * 1_000_000_000 * pct // 100`, `78%`/`80%` caps, true `GiB -> GB` weights + `0.50 GiB` runtime + Conv1d/logits, separating **`BF16 KV`** [`128.00 MiB/sl` 4B / `80.31 MiB/sl` 35B] from exact production **`Q4-QuaRot KV`** [`36.90 MiB/sl` = `38,690,816 B` 4B / `23.37 MiB/sl` = `24,509,440 B` 35B], `phase1b_results.json`):

| Candidate | Bytes/elem | Authentic `Qwen3.5-4B` L1/L2 `AggY` (`U_SNR`) | Chained `L1->L2` `Y` / `H` | `T=4096` Sparse `g=.999` | Decimal UMA Bucket Impact vs `int8_ef4` (`B=1..64`, `8..48 GB` @ `78%/80%`) | Stage-0 Verdict |
|---|---|---|---|---|---|---|
| **`M1 int8_ef4` `1.00/c15` (`BF16` sc, L0 `FP32`)** | `1.5625` (`0%`) | **`51.25 / 53.60 dB`** (`42.69 / 45.50 dB`) | **`49.01 / 43.61 dB`** | **`40.64 dB`** (`0.99978`) | **Unlocks `Qwen4-35B B=16` in `24G@78%` (`18.34G`) & `B=32` in `24G@80%` (`19.18G`)** under `Q4-QuaRot` KV (vs `fp32 20.36G`, `bf16 19.36G`); `Qwen3.5-4B B=32` fits `8G` under `Q4-QuaRot` (`4.97G`), `16G` under `BF16 KV` (`8.03G`) | **`PROMOTE` (`Part A` Primary)** — `+3.6 dB` chained / `+3.9..+7.9 dB` active at `0 B`/`0` ops, sentinel-safe; sets fair baseline for `fs-rmfk` `log_int12_blk32` |
| **`M1 int8_ef4` `131/132 /14` (wire-compat)** | `1.5625` (`0%`) | `49.83 / 51.55 dB` (`42.09 / 44.65 dB`) | `48.16 / 43.40 dB` | `39.44 dB` (`0.99972`) | Identical to above | **Wire-compat comparator** (1-constant fallback) |
| `M1 int8_ef4` `1.00/mr16` (mid-riser) | `1.5625` (`0%`) | `51.48 / 52.93 dB` (`43.29 / 45.92 dB`) | `48.65 / 43.97 dB` | `41.63 dB` (`0.99981`) | Identical; **breaks `nib==0` sentinel (`-5.66 dB`)** & biases exact `0.0` | **Gated `Part B` screen** (only if sentinel removed & E2E `>= +0.5 dB`) |
| `FP16` block scales on live GDN | `1.5625` (`0%`) | `49.68 / 51.61 dB` (`-1.57/-1.99 dB`) | `48.51 / 43.61 dB` | `0.04 dB` (`sigma=1e-3`) | `43%–97%` subnormal + L1/L30 FTZ zero-erasure | **`KILL` (`RIND`)** — keep `BF16` scales |
| `M1 int6_ef4` (`6+4` bits, `fs-rmfk Part C`) | **`1.3125`** (`-16%`) | `36.10 / 42.56 dB` (`31.08 / 33.64 dB`) | **`40.99 / 40.79 dB`** (`< bf16!`) | **`12.78 dB`** (deadband!) | **`0/56` bucket shifts** across all 4 regimes (`0/28` under `Q4-QuaRot` KV); external ref `arXiv:2611.38968v1` `-4.5 pp` GSM8K | **`KILL`** (kills `fs-rmfk Part C`; use `fs-i88d` tiering instead!) |
| `M1 int8_ef2` (`8+2` bits) | `1.3125` (`-16%`) | `37.07 / 42.91 dB` (`32.00 / 34.35 dB`) | `< bf16` on `4/5` L | **`15.45 dB`** (deadband!) | **`0/56` bucket shifts** | **`KILL`** (deadband cliff at $g \ge 0.999$) |
| `M1 int6_ef2` (`6+2` bits) | `1.0625` (`-32%`) | `30.66 / 34.19 dB` (`20.85 / 23.40 dB`) | Dominated by `int8_blk32` | **`12.10 dB`** (deadband!) | **`2/56` bucket shifts** (`0/28` `Q4-QuaRot`; `2/28` `BF16 KV`: 4B `B=64@80%` `13.04->12.66G` & 35B `B=16@80%` `19.29->19.17G`) — identical footprint to `int8_blk32` & `fs-i88d 3-tier`! | **`KILL`** (strictly dominated by `int8_blk32` and `fs-i88d` at identical `1.0625 B/elem`!) |
| Literal `g_t * ef` inside Model I | `1.5625` (`0%`) | Crushes Fast heads **`-11.8..-15.5 dB`** | `48.62 / 43.76 dB` | — | `0` | **`KILL`** (double-decays residuals to $g_t^2$) |
| Model II $\gamma_{\mathrm{SS, II}}^\star = \alpha_{\mathrm{ef}}\frac{\operatorname{tr}(MA)}{\operatorname{tr}(M)}$ | `1.5625` | `U_SNR -0.87 / +0.33 / -0.74 dB`; Fast heads `-1.9..-2.9 dB` | `49.22 / 43.57 dB` | `40.56 dB` | `0` | **`KILL` for GDN** (extra dynamic $\gamma$ + Fast loss vs Model I); **`PROMOTE` strictly for post-transition $\Sigma\Delta$ / inline PDE / Mamba-3/RWKV-7** |
