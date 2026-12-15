# Paper #6 Pure-Kernel Lean 4.36 Zero-MC Zador & 64D/128D Suite (`lean4_zador`, `fs-s5jq`)

Self-contained pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of Paper #6's exact Barnes–Wall pair spectrum (Theorem 2), 128-bit outward-rounded zero-MC 64D/128D Zador bounds (Theorems 3(a)–(c) and 7(c)), and 64D algebraic landscape certificates (Theorem 4).

## Verification Status (`ALL_4_LAYERS_PASS`)

- **Modules (`4`):** `Paper6ZadorDefs.lean`, `Paper6ZadorInterval.lean`, `Paper6ZadorSpec.lean` (`17` frozen signatures), `Paper6ZadorProofs.lean` (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `partial def`, `0` custom axioms).
- **All `17/17` Frozen Theorems Verified (`Paper6ZadorSpec` ≡ `Paper6ZadorProofs`, bit-for-bit kernel `Expr` match, strictly within `[Classical.choice, Quot.sound, propext]`):**
  - **Group 1 — Theorem 2 (`5` theorems):** `qBinom2_mul_denom`, `bw_m3_to_m7_pair_spectrum_and_7design`, `bw64_bw128_7design_unique_and_norm40_obstruction`, `bw64_r32_r48_table_moments_and_bh_invariant_collapse`, `modular_qseries_bw64_n64_ne64`.
  - **Group 2 — Theorems 3(a)–(c) and 7(c) (`8` theorems):** `iv_engine_core_sound` (128-bit outward-rounded pure-`Int` interval engine + Machin `3.14159265358979323846 < Real.pi < 3.14159265358979323847` + `sinhOverZ`), `sphereCapI_bernstein_and_p2_calculus` (including unconditional 1D calculus proof `∀ m cosTh, PrekopaLogConcave m cosTh`), `dawson_sankoff_chung_erdos_boros_prekopa`, `bw64_zero_mc_lb_062240544` (`PrekopaLogConcave`-free `62240544/10^9 ≤ M.G`, beating formally anchored `G_Liu(64) < 617619195/10^10`), `bw128_zero_mc_lb_and_vol_scaling_lemma` (`PrekopaLogConcave`-free `60495/10^6 ≤ M.G` beating both anchored `G(B_128)` and `G_Liu(128)`, `PrekopaLogConcave`-free sharper `60579/10^6 ≤ M.G`, and Volume Scaling Lemma), `sub_poisson_64d_all_shell_e1_bounds`, `n64_2modular_zero_mc_beats_gliu64` (`PrekopaLogConcave`-free `61763/10^6` beating anchored `G_Liu(64)`), `ne64_3modular_zero_mc_beats_gb64` (`PrekopaLogConcave`-free `61689/10^6` beating anchored `G(B_64)`).
  - **Group 3 — Theorem 4 (`4` theorems):** `bw_tower_det_and_bw64_cols_in_lambda6`, `pz4_hensel_and_minkowski_collapse_32_to_8`, `ebch_k6_codes_ratio_31_15_and_cstar_density`, `ne64_gram_3elementary_level3_spd_det_and_tl32` (byte-matched `ne64_gram.json`).
- **4-Layer Independent Kernel Verification (`verify_paper6_zador_receipt.json`, `0` swaps across every stage):**
  - **Layer 1 (Static + Axioms + `Expr` Match + Batched Vacuity):** `audit_lean_proof.py --spec` PASS (`0` errors, `0` warnings, `17/17`); `17/17` bit-for-bit raw kernel `Expr` identity; `17/17` standard axioms only; `17/17` exhaustive opaque-conclusion vacuity probes rejected (`rc=1`, `0` swaps).
  - **Layer 2 (`lake --offline env leanchecker Paper6ZadorProofs`):** PASS (`404.43 s`, `10.64 GiB` RSS, `0` swaps).
  - **Layer 3 (`lake --offline env leanchecker-paranoid`):** PASS across `Defs` (`5.22 s`, `2.14 GiB`), `Interval` (`7.26 s`, `2.20 GiB`), and `Proofs` (`529.97 s`, `12.33 GiB` RSS, `0` swaps).
  - **Layer 4 (`leanexport` + Rust `nanoda_bin`, `RAYON_NUM_THREADS=1`):** PASS across all `17/17` theorems (`6,202,692` NDJSON lines / `316.82 MiB`; `leanexport` `11.83 s` / `3.09 GiB`, `nanoda_bin` `333.18 s` / `9.80 GiB` RSS, `0` unpermitted axioms, `0` swaps).
- **Fresh-Context Blind Referee (Post-Discharge):** Audited all 4 comment-stripped modules (`Paper6Zador{Defs,Interval,Spec,Proofs}`), `PrekopaLogConcave` 1D calculus proof (`prekopaLogConcave_uncond`), and the `6,202,692`-line receipt — mathematical & formal kernel verdict **PASS (`0 CRITICAL`)**, with all documentation/scope-wording parity notes resolved.

## Explicit Trust Boundaries

- `VoronoiCDFModel`, `HasMinimalShellSpectrum`, and `HasMinimalShellDesignBound` interface $2d$-dimensional Voronoi cells to the proved 1D radial/moment calculus inside Lean.
- `PrekopaLogConcave m cosTh` is proved unconditionally in `Paper6ZadorInterval.lean` (`prekopaLogConcave_uncond`, exported via `sphereCapI_bernstein_and_p2_calculus`) for all `m : ℕ` and `-1 < cosTh < 1` via elementary 1D calculus (`log(p2Marginal) = (m + 1/2) log(1 - ξ^2) + log(sphereCapI m (t ξ))` with the 1D FTC bound `2 m t * sphereCapI m t ≤ (1 - t^2)^{m+1}`), discharging `hLC` from Theorems 9, 10's sharper `0.060579` branch (joining its already `PrekopaLogConcave`-free `0.060495` branch), 12, and 13. Zero `PrekopaLogConcave` hypothesis remains in any frozen spec theorem (`Paper6ZadorSpec.lean`/`Paper6ZadorProofs.lean`; the four internal engine helpers in `Paper6ZadorInterval.lean` are instantiated by `prekopaLogConcave_uncond`).
- Theorem 9 proves `62240544/10^9 ≤ M.G` and formally anchored `G_Liu(64) < 617619195/10^10 < 62240544/10^9` inside Lean; comparison against the 90/120-dps complex saddle-point constant $G_{\mathrm{CS}}(64) = 0.062160593475\dots$ stays outside Lean (zero unanchored hardcoded $G_{\mathrm{CS}}$ literal inside Lean).
- Theorem 17 certifies 3-elementary, even level-3, SPD over $\mathbb{Q}$, $\det = 3^{32}$, top-left unimodular $32\times 32$ block, and basis diagonal norms $\in [12, 18]$ achieving $12$ without overclaiming SVP $\min = 12$ (proved in `../thm_4b/comp/verify_ne64_exact_z.py`) or a $\mathrm{GL}_{64}(\mathbb{Z})$ 3-modular isometry.

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build all 4 modules sequentially (-j1)
lake build Paper6ZadorProofs

# 3. Replay independent kernel checkers
lake env leanchecker Paper6ZadorProofs
lake env leanchecker-paranoid Paper6ZadorProofs
```
