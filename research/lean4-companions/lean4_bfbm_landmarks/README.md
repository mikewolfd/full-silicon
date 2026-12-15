# `lean4_bfbm_landmarks` — Lean 4.36 Machine-Checked Landmarks for `fs-bfbm` Item 6

Machine-checked Lean 4.36 (`v4.36.0`) proofs closing two open pure-mathematics targets tracked under `fs-bfbm` Item 6 (extending `../lean4_flat_orth/FlatOrthOddRSpec.lean` and `../lean4_nested_lattice/NestedLatticeProofs.lean`):

1. **`FlatOrthGlobalSpec.lean` / `FlatOrthGlobalProofs.lean` (`BFBMFlatOrth`, 7 frozen theorems):**
   - **Exact global minimax coherence of $O(5)$:** $\mu^*(O(5)) = 6/11$ (`minimax_flat_orth_O5_exact` + `Q5_circ_orthogonal_and_flat`), closing the entire open interval $(1/2, 6/11]$ left open by `FlatOrthOddRSpec.lean` with a completely elementary, zero-interval, zero-SOS/SDP proof.
   - **Exact global uniqueness on $O(5)$:** every $Q \in O(5)$ attaining $\max_{i,j}|Q_{ij}| \le 6/11$ equals $Q_{5,\mathrm{circ}} = \operatorname{circ}(-6, 3, 2, 6, 6)/11$ up to row/column permutations and row/column sign flips (`minimax_flat_orth_O5_unique`).
   - **Exact `(4, 1)` sign-split bound on $V_2(\mathbb{R}^5)$ & zero-entry obstruction on $O(5)$:** $4 \le 13 M^2$ ($M \ge 2/\sqrt{13} > 6/11$) with sharp attainment witness (`minimax_two_orthonormal_five_41_split`, `minimax_two_orthonormal_five_41_attained`, `o5_no_zero_below_two_div_sqrt13`).
   - **Universal all-odd-$r \ge 5$ strict Stiefel separation:** for every $k \ge 2$ ($r = 2k + 1 \ge 5$, covering $O(5), O(7), O(9), \dots$) and every $Q \in O(2k+1)$ with $|Q_{ij}| \le M$, $2/\sqrt{8k+1} < M$ strictly (`minimax_flat_orth_odd_strict_gt_stiefel`), proving that among odd dimensions $r = 2k+1 \ge 3$ ($k \ge 1$), the Stiefel lower bound is attained in $O(2k+1)$ if and only if $k = 1$ ($O(3)$, attainment witness $Q_3 = (3I_3 - 2J_3)/3$ with $M = 2/3$, proved in `../lean4_flat_orth/FlatOrthO3Proofs.lean` and checked in `verify_bfbm_exact_q.py`).

2. **`NestedLatticeRealSpec.lean` / `NestedLatticeRealProofs.lean` (`BFBMNestedLattice`, 20 frozen theorems):**
   - **Full-$\mathbb{R}$ hexagonal lattice $A_2$ (zero-$\sqrt{3}$ hyperplane model $H_2 \subset \mathbb{R}^3$):** exact $\sqrt{3}$-similarity $\phi_{A_2}$, coset index $3$, $\lambda_1^2(A_2) \ge 2$, sharp 3-point variance floor $\operatorname{Var}(C) \ge 2/3$, universal full-$\mathbb{R}$ non-rep-tile obstruction for $\phi_{A_2}(A_2) \subset A_2$ over EVERY real shift $s \in \mathbb{R}^3$ and EVERY nonempty finite $C \subseteq \mathbb{R}^3$ (`A2_phiA2_not_voronoi_reptile`), and universal full-$\mathbb{R}$ arbitrary-scale non-rep-tile obstruction for EVERY real $\alpha > 1$ with pairwise-interior-disjoint finite tile sets $C \subseteq H_2$ and zero lattice-alignment precondition (`A2_real_scaled_not_voronoi_reptile`).
   - **Full-$\mathbb{R}^{32}$ Barnes–Wall $BW_{32}$ and Zador-breaking $L_5$ via exact $\mathbb{F}_{32} = \mathbb{F}_2[t]/(t^5+t^2+1)$:** algebraic proof of $d_{\min}(\mathrm{eBCH}[32,21,6]) \ge 6$ (`ebch32_min_weight_ge_6`), Möbius-inversion proof of $\mathrm{RM}(2,5) \subseteq \mathrm{eBCH}[32,21,6]$ (`rm25_subset_ebch32`, `bw32_subset_l5`), Frobenius proof that $\phi_{32} = I_{16} \otimes R_2$ ($R_2 = \begin{pmatrix}1 & -1\\ 1 & 1\end{pmatrix}$) preserves both $L_5$ and $BW_{32}$ (`phi32_preserves_L5`, `phi32_preserves_BW32`), $\lambda_1^2(L_5) \ge 24$ (`l5_min_normSq`), and universal full-$\mathbb{R}^{32}$ non-rep-tile obstructions for both $L_5$ and $BW_{32}$ (`L5_phi32_not_voronoi_reptile`, `BW32_phi32_not_voronoi_reptile`).
   - **True Mathlib `MeasureTheory.volume` continuous Lebesgue-measure theorems on $\mathbb{R}^d$:** exact continuous parallel-axis identity (`continuous_parallel_axis_identity`), exact continuous symmetric-difference excess distortion identity (`continuous_symm_diff_excess_identity`), and strict Voronoi-folding excess distortion $\Delta D_{\mathrm{nest}} > 0$ (`continuous_voronoi_folding_strict_excess`).

## Reproducible Verification

All commands are run from the repository root with zero Mathlib rebuilds (on a fresh checkout where `.lake/` is absent, first symlink `.lake/packages` to `$HOME/.cache/fast-silicon/lean4-v4.36.0-packages` or run `lake exe cache get`):

```bash
# 0. Clean-checkout prerequisite (once per fresh clone, if .lake/packages is missing)
mkdir -p research/lean4-companions/lean4_bfbm_landmarks/.lake
ln -sfn "$HOME/.cache/fast-silicon/lean4-v4.36.0-packages" research/lean4-companions/lean4_bfbm_landmarks/.lake/packages

# 1. Layer 1: Lean 4.36 build via fast-worker mem-heavy queue
.venv/bin/fast-worker run --profile mem-heavy --est-sec 180 \
  -e TMPDIR=/private/tmp \
  -e PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:/usr/bin:/bin" \
  -- /bin/sh -c 'cd research/lean4-companions/lean4_bfbm_landmarks && lake --offline build FlatOrthGlobalProofs NestedLatticeRealProofs'

# 2. Layer 2: Frozen spec + axiom allowlist (all 27 theorems) + 9 opaque-conclusion vacuity probes
.venv/bin/fast-worker run --profile mem-heavy --est-sec 420 \
  -e TMPDIR=/private/tmp \
  -e PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:/usr/bin:/bin" \
  -- /bin/sh -c '
    python3 .agents/skills/frontier-math-prover/scripts/audit_lean_proof.py \
      research/lean4-companions/lean4_bfbm_landmarks/FlatOrthGlobalProofs.lean \
      --spec research/lean4-companions/lean4_bfbm_landmarks/FlatOrthGlobalSpec.lean \
      --lake-dir research/lean4-companions/lean4_bfbm_landmarks --run-lean && \
    python3 .agents/skills/frontier-math-prover/scripts/audit_lean_proof.py \
      research/lean4-companions/lean4_bfbm_landmarks/FlatOrthGlobalProofs.lean \
      --spec research/lean4-companions/lean4_bfbm_landmarks/FlatOrthGlobalSpec.lean \
      --lake-dir research/lean4-companions/lean4_bfbm_landmarks --run-lean --vacuity-check \
      --theorem minimax_flat_orth_O5_exact \
      --theorem minimax_flat_orth_O5_unique \
      --theorem minimax_flat_orth_odd_strict_gt_stiefel && \
    python3 .agents/skills/frontier-math-prover/scripts/audit_lean_proof.py \
      research/lean4-companions/lean4_bfbm_landmarks/NestedLatticeRealProofs.lean \
      --spec research/lean4-companions/lean4_bfbm_landmarks/NestedLatticeRealSpec.lean \
      --lake-dir research/lean4-companions/lean4_bfbm_landmarks --run-lean && \
    python3 .agents/skills/frontier-math-prover/scripts/audit_lean_proof.py \
      research/lean4-companions/lean4_bfbm_landmarks/NestedLatticeRealProofs.lean \
      --spec research/lean4-companions/lean4_bfbm_landmarks/NestedLatticeRealSpec.lean \
      --lake-dir research/lean4-companions/lean4_bfbm_landmarks --run-lean --vacuity-check \
      --theorem A2_phiA2_not_voronoi_reptile \
      --theorem A2_real_scaled_not_voronoi_reptile \
      --theorem L5_phi32_not_voronoi_reptile \
      --theorem BW32_phi32_not_voronoi_reptile \
      --theorem continuous_parallel_axis_identity \
      --theorem continuous_voronoi_folding_strict_excess'

# 3. Layer 3: Independent kernel replay (leanchecker)
.venv/bin/fast-worker run --profile mem-heavy --est-sec 180 \
  -e TMPDIR=/private/tmp \
  -e PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:/usr/bin:/bin" \
  -- /bin/sh -c 'cd research/lean4-companions/lean4_bfbm_landmarks && lake --offline env leanchecker FlatOrthGlobalProofs && lake --offline env leanchecker NestedLatticeRealProofs'

# 4. Layer 4: Pure-stdlib zero-float exact-Q independent verifier + negative controls
python3 -S -B research/lean4-companions/lean4_bfbm_landmarks/verify_bfbm_exact_q.py
```

See [SCOPE.md](SCOPE.md) for the exact scope boundary, axiom profile, and non-claims.
