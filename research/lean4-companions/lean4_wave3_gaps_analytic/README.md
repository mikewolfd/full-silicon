# Wave 3 Analytic Theorems (`lean4_wave3_gaps_analytic`)

Cached-Mathlib Lean 4.36.0 formalization of the 5 analytic Wave 3 theorem groups split cleanly out of Pure-Init `fs-7pa9` (ticket `fs-f0eq`).

## Contents

- [`Wave3AnalyticDefs.lean`](Wave3AnalyticDefs.lean) — Self-contained definitions for all 5 theorem groups.
- [`Wave3AnalyticSpec.lean`](Wave3AnalyticSpec.lean) — Frozen specification signatures for all **21 exported theorems**.
- [`Wave3AnalyticProofs.lean`](Wave3AnalyticProofs.lean) — Complete machine-checked proofs (**21/21 theorems**, `0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` warnings; `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`).
- [`verify_wave3_analytic_exact_q.py`](verify_wave3_analytic_exact_q.py) — Pure-stdlib (`python3 -S -B`) exact-`Fraction` + 60-digit `Decimal` sanity verifier with negative controls covering all 5 groups and edge branches.
- [`SCOPE.md`](SCOPE.md) — Explicit Formalization Scope Card, zero-overlap boundaries, prior-art attributions, coordinator integration notes, and excluded items.
- [`lean-toolchain`](lean-toolchain), [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json) — Pinned `leanprover/lean4:v4.36.0` cached-Mathlib package (`moreLeanArgs = ["-j1"]`, zero Mathlib rebuilds via `.lake/packages` symlink to `$HOME/.cache/fast-silicon/lean4-v4.36.0-packages`).

## Theorem Inventory (21 Exported Theorems)

| Group | Tickets | Exported Theorems | Core Mathematical Results |
| :--- | :--- | :--- | :--- |
| **1. `W3-13B` Weyl-Golden `bf16_weyl_dwa`** | `fs-cizv`, `fs-9uc1` | `thm_W3_13B_1` – `thm_W3_13B_5` (5) | Exact sawtooth $L^2$ Parseval (`1/12`) & all-lag autocorrelation (with guarded `k = 0`); Fejér kernel positivity, closed form & Weyl Parseval–Fejér series; sharp golden Diophantine lower bound (exact attainment at $F_{2j}$) + unconditional Hurwitz optimality; Ostrowski/Zeckendorf $O((\log N)/N)$ golden discrepancy; three-tier stationary AR(1) spectral variance separation ($O(\log\frac{1}{1-\rho})$ Golden vs. $\Theta(\frac{1}{1-\rho})$ matched-`1/12` i.i.d. uniform white noise `srAr1Var` and phase-averaged nonsubtractive i.i.d. stochastic rounding `nonsubSrAr1Var = 1/(6(1-ρ²))` with $\int_0^1 v(1-v)\,dv = 1/6$, vs. $\Omega(\frac{1}{q^2(1-\rho)^2})$ rational/RTN), with strict asymptotic dominance of $\phi^{-1}$ over both baselines and every rational step $p/q$. |
| **2. `W3-11A` Minimax 4-Dir Cauchy–Crofton** | `fs-z8il` | `thm_W3_11A_1` – `thm_W3_11A_4` (4) | Exact $D_8$ symmetry & extrema $[1+\sqrt{2}, \sqrt{4+2\sqrt{2}}]$; unique minimax directional-bias constants $c_P^\star \in (0.397824, 0.397826)$ and $c_\delta^\star = \frac{1+\cos(\pi/8)}{4\sqrt{2}\cos^2(\pi/8)} \in (0.398448, 0.398449)$ (`< 4%` error, $> 4\times$ sharper than 2-dir $P_4$ and curing $+27.3\%$ axis-aligned bias); exact salt-and-pepper speckle shifts, strict monotone decrease, and proved `Filter.Tendsto` $m \to \infty$ limits (`P4` $2(A+m)/(P+4m) \to 1/2$; `CC4` $2(A+m)/(P_{\mathrm{cc4}} + c(4+2\sqrt{2})m) \to 2/(c(4+2\sqrt{2})) \in (0.735, 0.736)$ at $c = c_\delta^\star$), with exact restoration at $m = 0$. |
| **3. `W3-3A` 3-Action `H-Treeverse` & `2D-MCKP`** | `fs-rahx` | `thm_W3_3A_1` – `thm_W3_3A_4` (4) | Soundness, global optimality (unconditional 3-action dominance) & infeasibility completeness of heterogeneous 3-action `htreeverseDP`; unconditional 2-action Revolve floor $\sum_{i=l}^{r-2} f_i$; full-memory zero-recompute collapse + tight-UMA heterogeneous separation (`≥ 20K + 1` vs. exact optimal cost `= 1`); exact polynomial-size Karp reduction from `PARTITION` to strictly positive-cost `2D-MCKP` with arbitrary multiplicative gap (no FPTAS unless `P = NP`). |
| **4. `W3-9B` DeltaNet $\Gamma_c$ & KKT $b_h^\star$** | `fs-rmfk`, `fs-i88d` | `thm_W3_9B_1` – `thm_W3_9B_4` (4) | Deterministic write-stagnation deadzone (`|u| < Δ/2`); Widrow–Kollár Gaussian self-dither signed Fourier bias `widrowSignedBias` & unsigned envelope `widrowBiasEnvelope` (`|B(Γ; u)| ≤ widrowBiasEnvelope Γ`), closed-form $\Gamma_c(\varepsilon)$, and genuine $> 33\times$ signed worst-case bias separation (`Γ=0.5`: `∀ u, |B(1/2; u)| < 0.3%` vs. `Γ=0.184`: `|B(0.184; 1/4)| > 10%`); exact scale-state feedback stability threshold $(1+\alpha_q)g^2 < 1 \iff \alpha_q < g^{-2}-1$ + shared-block step $\Delta = \mathrm{CF}\cdot\sigma/q_{\max}$ quadratic $\mathrm{CF}^2$ needle MSE collapse (`400×`/`2500×`, $\sigma$-invariant); global strict KKT optimality of $b_h^\star$, strict heterogeneity gain, and strict monotonicity in pole $g_h$ and crest factor $\mathrm{CF}_h$ (`+1` bit per `2×` `CF`). |
| **5. `W3-5B` Grammar-Masked Sparse Escape** | `fs-g2w7` | `thm_W3_5B_1` – `thm_W3_5B_4` (4) | Filter-to-$A_t$-before-escape zero-leakage conservation & strict positivity across `KT(1/2)`, `Dirichlet(α₀/|A|)`, `PPM-C`, interpolated `HPYP(d,θ)`, and exclusion-mode `hpypExclProb` vs. strict leakage (`< 1`) on every strict unfiltered superset $A \subset V$; exact `Dirichlet(θ/|A|)` vs. interpolated `HPYP(d,θ)` (matched $\alpha_0 = \theta$) novel-token NLL gap $\ln(1+du/\theta)$ (nats) and $\Omega(K\ln K)$ (nats) cumulative regret; `HPYP` vs. `PPM-C` heavy-hitter iff, exact exclusion-mode unseen-mass identities, singleton `1/2` escape ceiling vs. $d > 1/2$, and $D_{\mathrm{KL}}(0.65\|0.5) > 0.04$ nats ($\approx 0.0457$ nats $\approx 0.0659$ bits); exact apples-to-apples `KT(1/2)` vs. `HPYP` unseen-mass crossovers for both exclusion-mode ($64 < M^\star < 65$ at $(35, 18)$) and interpolated `HPYP` ($36 < M^\star_{\mathrm{interp}} < 37$ at $(35, 18)$; $64 < M^\star_{\mathrm{interp}} < 65$ at $(40, 27)$), prior-dominance $2n < M$, and unbounded $\Theta(\ln M)$ (nats) `KT` repeat-dilution regret linked directly to `hpypProb`/`ktProb`. |

## One-Command Replay

Requires cached Mathlib v4.36.0 at `$HOME/.cache/fast-silicon/lean4-v4.36.0-packages` and Lean v4.36.0 at `$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin`:

```bash
.venv/bin/fast-worker run --profile mem-heavy --est-sec 600 -- /bin/sh -c '
  export PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH"
  lake --dir research/lean4-companions/lean4_wave3_gaps_analytic --offline build &&
  lake --dir research/lean4-companions/lean4_wave3_gaps_analytic --offline env leanchecker Wave3AnalyticProofs &&
  python3 packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py \
    research/lean4-companions/lean4_wave3_gaps_analytic/Wave3AnalyticProofs.lean \
    --spec research/lean4-companions/lean4_wave3_gaps_analytic/Wave3AnalyticSpec.lean \
    --run-lean --lake-dir research/lean4-companions/lean4_wave3_gaps_analytic
'

python3 -S -B research/lean4-companions/lean4_wave3_gaps_analytic/verify_wave3_analytic_exact_q.py
```

## Prior-Art & Scope Attribution

- **`W3-13B`:** Builds on classical Hurwitz/Ostrowski theory and formalizes the golden-ratio Weyl dither optimality underlying `bf16_weyl_dwa` (`fs-cizv`, `fs-9uc1`; cf. empirical golden-ratio Weyl dither in `arXiv:2609.39185`, Niederreiter 1988, and Mayero's Coq Three-Gap work `inria-00072808`).
- **`W3-11A`:** Local 4-direction Cauchy–Crofton estimators are **not** multigrid-convergent (Coeurjolly & Klette, *IEEE TPAMI* 2004, `doi:10.1109/tpami.2004.1262194`); accordingly `c_P*` and `c_δ*` are proved strictly as exact **minimax directional-bias constants** for straight line segments at arbitrary orientation $\theta \in \mathbb{R}$.
- **`W3-3A`:** Extends heterogeneous-chain checkpointing DP (`doi:10.1145/3648633` / `arXiv:1911.13214`) to the 3-action (`KEEP`/`CKPT`/`DROP`) Apple Silicon UMA model and proves positive-cost `2D-MCKP` NP-hardness/inapproximability via `PARTITION`, grounding the permanent skip of the refuted 4-action lossy-GDN FPTAS (`fs-rahx`).
- **`W3-9B`:** Complements DAMP (`arXiv:2608.27513`, decay-aware per-head bit allocation), Scale-State Feedback (`arXiv:2610.15139`), and Coherent Lost-Update analysis (`arXiv:2610.15709`) with closed-form Widrow self-dither $\Gamma_c(\varepsilon)$, exact scale-feedback stability threshold $\alpha_q < g^{-2}-1$, shared-block quadratic $\mathrm{CF}^2$ needle collapse, and continuous finite-$T$ KKT $b_h^\star$ strict optimality/monotonicity.
- **`W3-5B`:** Formalizes grammar-masked sparse-escape regret separations complementing the Sequence Memoizer / Pitman–Yor language-model literature (`doi:10.1109/dcc.2010.36`, Moffat 1990 `PPM-C`), explicitly distinguishing interpolated `hpypProb` from exclusion-mode `hpypExclProb`.
