# `lean4_steal_pivots` — Post-Audit `/steal` Pivot Formalization (`fs-eb77`)

Pure-`Init` (`Init.Data.Rat` only — zero Mathlib, zero `sorry`, zero `admit`, zero `native_decide`, zero `Lean.ofReduceBool`, zero custom axioms) Lean `v4.36.0` companion suite paired with an AST-audited, zero-float pure-stdlib Python exact-$\mathbb{Q}$ verifier covering all 6 post-audit `/steal` pivot theorem families tracked in `fs-eb77`.

## Contents

| File | Role | Public Theorems / Controls |
| :--- | :--- | ---: |
| [`StealPivotsDefs.lean`](StealPivotsDefs.lean) | Shared pure-`Init` rational, integer, vector, bit-plane, codec, finite-corpus, and Kronecker rotation definitions (zero `sorry`, zero `partial def`). | — |
| [`StealPivotsSpec.lean`](StealPivotsSpec.lean) | Frozen challenge specification (`sorry` appears ONLY in this file). | 24 frozen theorems |
| [`StealPivotsProofs.lean`](StealPivotsProofs.lean) | Machine-checked proofs matching `StealPivotsSpec.lean` declaration-for-declaration (`-DwarningAsError=true`, axioms strictly within `[propext, Classical.choice, Quot.sound]`). | 24 proved theorems (incl. 6 Lean negative controls) |
| [`verify_steal_pivots_exact_q.py`](verify_steal_pivots_exact_q.py) | Pure-stdlib (`python3 -S -B`), AST-audited zero-float exact-$\mathbb{Q}$ replay across all 6 families (including exact $2^{12}$ sign-hypercube Rademacher enumeration and explicit matrix-vector negative controls). | 9 deliberate negative controls (`1a, 1b, 2, 3, 4, 5, 6a, 6b, 6c`) |
| [`SCOPE.md`](SCOPE.md) | Formalization Scope Card separating Lean-checked theorems, exact-$\mathbb{Q}$ Python checks, prior-art framing, and explicit external/modeling boundaries. | — |
| [`lean-toolchain`](lean-toolchain), [`lakefile.toml`](lakefile.toml) | Pinned `leanprover/lean4:v4.36.0` toolchain and pure-`Init` Lake build manifest (`-j1 -DwarningAsError=true`). | — |

## Theorem Families & Zero-Overlap Boundaries

| # | Family | Linked Tickets | Exported Theorems (`StealPivots.*`) | Zero-Overlap Boundary vs. Existing Suites |
| :-: | :--- | :--- | :--- | :--- |
| 1 | TurboQuant (`Q3_LM + 1b QJL`) vs. 0-Bit `gamma_K*` | `fs-59y2` | `thm1a_lloyd_max_orth_decomposition_and_unbiased_gamma`, `thm1b_qjl_vs_gammaK_distractor_variance_crossover`, `thm1c_q3_turboquant_kill_and_q4_isobit_dominance`, `thm1d_turboquant_high_distortion_negctrl` | Disjoint from `lean4_kv_bellows` and `lean4_quant_geometry` (does not re-prove `thm_u2_1_three_scale_trichotomy`; formalizes exact-$\mathbb{Q}$ orthogonal-distractor & needle MSE separation `varTQ0` / `mseTQ` vs. `varGammaStar0` / `mseGammaStar` with finite-$d$ radial variance $\sigma^2$). |
| 2 | Positive `SplitZip-Top15-Sentinel` Lossless BF16 Codec | `fs-8mfo` (Part B), `fs-ppfk` | `thm2a_splitzip15_lossless_roundtrip_exact`, `thm2b_splitzip15_zero_immunity_and_1p30_preservation`, `thm2c_splitzip15_storage_crossovers`, `thm2d_splitzip15_missing_zero_promotion_negctrl` | Disjoint from `lean4_entropy_bf16` (`BF16RooflineSpec` proves `GAAC blk64` kills and `SplitZip Top-16` vs. `LoomKV v1` storage/NVMe dominance; `ECE8Spec` proves finite-sample plug-in entropy collision ceilings, $E_8$ shell counts, and `Pair-tANS` waste; this family adds strictly disjoint positive `SplitZip-Top15-Sentinel` lossless round-trip / left-inverse, wire-width bounds, zero-injection immunity, and crossovers vs. `LoomKV v1` and `SplitZip Top-16`). |
| 3 | Zero-LUT Progressive `OSQ-(4+4+2)` 2-Term `SDOT` & Rep-Tile | `fs-sh6e` | `thm3a_osq442_bitplane_sdot_exact_identity`, `thm3b_split_query_2term_vs_1term_error_separation`, `thm3c_osq_uniform_reptile_nested_refinement`, `thm3d_osq_pointwise_midpoint_negctrl` | Disjoint from `lean4_bm25_ntq/NTQConeLUTSpec.lean` (which covers centered-cone $\alpha^*(q)$, `zero_mask`, and 2-byte FP16 LUT footprints; this family covers zero-LUT uniform bit-planes `4 -> 4+4 -> 4+4+2`, 2-term `int8 × int8` `SDOT`, rep-tile nesting, and all-8-bit-cell coarse-midpoint lower bounds). |
| 4 | BM25 Per-Block `min(EF128, OptPFD128)` Crossover | `fs-u9va` | `thm4a_ef128_exact_bits_and_optpfd128_crossover`, `thm4b_ef128_wins_spread_and_optpfd128_wins_jumps`, `thm4c_one_bit_selector_dominates_both_monolithic_codecs`, `thm4d_ef128_tight_constant_gap_negctrl` | Disjoint from `lean4_bm25_ntq/BM25DominanceSpec.lean` (which covers short-list padding waste, VByte, and `OptPFD128` vs. `BP128`/`AdaptiveGap-16`; this family adds `EF128` span sandwiches, spread-vs-jump separation against `OptPFD128`, and finite-corpus 1-bit selector conservation). |
| 5 | `CELT` Closed-Form Excess $(1-s)^2$, PLE Neg-Ctrl, & FP32 Cap | `fs-8mfo`, `fs-5s1e`, `fs-u342` | `thm5a_celt_closed_form_excess_one_minus_s_sq`, `thm5b_layer1_ple_variance_amplification_negctrl`, `thm5c_fp32_exponent_only_compression_cap` | Strictly DRY vs. `lean4_quant_geometry/QuantGeometryCoreSpec.lean` (`thm_u2_1_three_scale_trichotomy` proves general $\gamma_{\mathrm{norm}} > \gamma_{\mathrm{MMSE}}$; this family proves exact closed-form excess $(1-s)^2$, bracket $(\frac{1}{4}\varepsilon^2, \varepsilon^2)$, cosine invariance, Layer-1 PLE variance/sub-block peak amplification, and IEEE-754 FP32 $8 \to 4\text{b}$ ceiling $8/7$). |
| 6 | 1-Pass Zero-Pad Odd-$r$ Rotations $R_{r,\ell}$ & Paley $H_{12}$ | `fs-tae7`, `fs-8ah3`, `fs-e3gd` | `thm6a_paley_h12_exact_orthogonality_and_flatness`, `thm6b_exact_rademacher_4th_moment_master_identity`, `thm6c_ksparse_kurtosis_bounds_q3_q5_paley_vs_haar_and_unmixed`, `thm6d_unified_ksparse_linf_flattening_q5_paley_vs_unmixed`, `thm6e_unsigned_dc_spike_collapse_negctrl` | Disjoint from `lean4_flat_orth` (`FlatOrthO3Spec` proves $O(3)$ minimax $\ell_\infty$ coherence $2/3$ for $Q_3$ and `FlatOrthOddRSpec` proves universal odd-$r$ Stiefel/$O(2k+1)$ coherence lower bounds, the full-$O(5)$ $> 1/2$ lower bound, and exact orthogonality/coherence of `Q5_circ`, with $Q_7, Q_9$ exact symbolic algebraic (`SymPy` `DomainMatrix` + KKT Farkas dual) and 50-dps outward-rounded interval local-minimality witnesses outside Lean in `exact_algebra_r579.py`; this family adds exact Paley $H_{12}$, `Q5_hh` orthogonality, first-principles $2^m$-sign Rademacher 4th-moment induction & Kronecker $\ell_2$ isometry, $k$-sparse kurtosis excess & unmixed attainment vs. Haar $O(d)$, unified 1-sparse sharp $\ell_\infty$ flattening for `Q5_circ` vs. `I_5`, and the unsigned `S ≡ +1` DC-spike collapse negative control). |

## Prior Art & Acronym Disambiguation

- **Family 1 Literature Context & Reconciliation Framing:** Prior literature has analyzed the tension between TurboQuant's 1-bit QJL unbiasedness guarantees and scalar/geometric alternatives: Ben-Basat et al. (`arXiv:2604.18555v1`, EDEN scalar scaling strictly dominates QJL), D'Alberto (`arXiv:2605.08114v1`, exact $\pi/2$ softmax-amplified QJL variance), Gao et al. (`arXiv:2604.19528v2`, RaBitQ > TurboQuant), UltraQuant (`arXiv:2606.20474`), and a 58-theorem zero-sorry Lean 4 formalization of TurboQuant (`doi:10.5281/zenodo.19332524`). Family 1 does **not** claim novelty for the high-level conclusion that scalar scaling can beat QJL; it is framed strictly as **reconciling that tension via exact-$\mathbb{Q}$ orthogonal-distractor variance separation** (`varGammaStar0` vs. `varTQ0`), finite-$d$ radial-fluctuation ($\sigma^2$) monotonicity, and exact needle-vs-distractor MSE crossovers (`mseGammaStar` vs. `mseTQ` and `mseBare`), paired with the high-distortion negative control (`thm1d`) showing where 1-bit QJL reclaims the lead above $D > 1 - 2/\pi$. Note also that Family 1 formalizes **static** 0-bit $\gamma_K^* = 1/(1 - D)$ (which retains finite-$d$ radial-variance needle error $\sigma^2/(1 - D)^2$); when a per-group FP16 scale is already stored, folding data-adaptive per-group EDEN/RaBitQ unbiased scaling $S_{\mathrm{unb}}(k) = \|k\|^2 / \langle k, \hat{k} \rangle$ (`arXiv:2604.18555v1`; deterministic projection identity in `lean4_quant_geometry/QuantGeometryCoreSpec.lean` `thm_u3_1_rabitq_crossover`) eliminates correlated-query radial-fluctuation error $\sigma^2$ with zero orthogonal-distractor penalty.
- **Acronym Disambiguation (`NTQ`):** Google GINGER (`arXiv:2611.08306`) uses `NTQ` to denote *Nested TurboQuant*. Within `fast-silicon`, `NTQ` (`lean4_bm25_ntq`, `fs-sh6e`) denotes *Normal-Transform Quantizer* (`NTQ-(4+4)` / `NTQ-(4+6)`), distinct from both Nested TurboQuant and the zero-LUT progressive `OSQ-(4+4+2)` bit-plane codec formalized in Family 3.
- **Registry Integration:** Registered as `steal_pivots` in [`research/lean4-companions/suites.toml`](../suites.toml), [`catalog.json`](../catalog.json), and [`research/lean4-companions/README.md`](../README.md).

## Four-Layer Deterministic Verification

Run from the repository root (with Lean `v4.36.0` on `PATH`):

```bash
export PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH"

# Layer 1: Pure-Init Lake build (0 errors, 0 warnings under -DwarningAsError=true)
(cd research/lean4-companions/lean4_steal_pivots && lake --offline build)

# Layer 2: Spec-vs-Proof audit + axiom check + ALL 24 opaque-conclusion vacuity checks (0 errors, 0 warnings)
THM_ARGS=()
while IFS= read -r thm; do
  THM_ARGS+=(--theorem "StealPivots.${thm}")
done < <(sed -n 's/^theorem \([A-Za-z0-9_]*\).*/\1/p' research/lean4-companions/lean4_steal_pivots/StealPivotsSpec.lean)

python3 packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py \
  research/lean4-companions/lean4_steal_pivots/StealPivotsProofs.lean \
  --spec research/lean4-companions/lean4_steal_pivots/StealPivotsSpec.lean \
  "${THM_ARGS[@]}" \
  --run-lean --vacuity-check \
  --lake-dir research/lean4-companions/lean4_steal_pivots

# Layer 3: Independent Lean kernel typechecker (leanchecker)
(cd research/lean4-companions/lean4_steal_pivots && lake --offline env leanchecker StealPivotsProofs)

# Layer 4: AST-audited zero-float pure-stdlib Python exact-Q verifier (9 negative controls)
python3 -S -B research/lean4-companions/lean4_steal_pivots/verify_steal_pivots_exact_q.py
```

See [`SCOPE.md`](SCOPE.md) for the full theorem-by-theorem Formalization Scope Card and explicit external modeling boundaries.
