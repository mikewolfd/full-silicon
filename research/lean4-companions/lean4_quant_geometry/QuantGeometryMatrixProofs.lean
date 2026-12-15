import QuantGeometryMatrixDefs

/-!
# QuantGeometryMatrixProofs
Complete, machine-checked Mathlib Matrix-leaf proofs (ZERO `sorry`, ZERO `native_decide`,
ZERO custom axioms, ZERO `Spectrum`/`MeasureTheory`) matching `QuantGeometryMatrixSpec.lean`
declaration-for-declaration.
-/

open scoped BigOperators Matrix

/-! ### Private Matrix & Euclidean Helpers -/

private lemma matFrobSqR_eq_trace_mul_transpose {m n : Type*} [Fintype m] [Fintype n]
    (A : Matrix m n ℝ) : matFrobSqR A = (A * Aᵀ).trace := by
  unfold matFrobSqR
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

private lemma dotProduct_self_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ dotProduct x x := by
  unfold dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

private lemma dotProduct_self_eq_zero_iff {d : ℕ} (x : Fin d → ℝ) :
    dotProduct x x = 0 ↔ x = 0 := by
  constructor
  · intro h
    ext i
    have hnn : ∀ j ∈ (Finset.univ : Finset (Fin d)), 0 ≤ x j * x j :=
      fun j _ => mul_self_nonneg (x j)
    have h0 := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h i (Finset.mem_univ i)
    exact mul_self_eq_zero.mp h0
  · intro h; subst h; simp

private lemma dotProduct_self_pos_of_ne_zero {d : ℕ} {x : Fin d → ℝ} (hx : x ≠ 0) :
    0 < dotProduct x x := by
  rcases lt_or_eq_of_le (dotProduct_self_nonneg x) with h | h
  · exact h
  · exact absurd ((dotProduct_self_eq_zero_iff x).mp h.symm) hx

private lemma dotProduct_cauchy_schwarz {d : ℕ} (x y : Fin d → ℝ) :
    (dotProduct x y) ^ 2 ≤ dotProduct x x * dotProduct y y := by
  by_cases hy : y = 0
  · subst hy; simp
  · have hypos : 0 < dotProduct y y := dotProduct_self_pos_of_ne_zero hy
    let t : ℝ := dotProduct x y / dotProduct y y
    have hnn : 0 ≤ dotProduct (x - t • y) (x - t • y) := dotProduct_self_nonneg _
    have hexp : dotProduct (x - t • y) (x - t • y) =
        dotProduct x x - 2 * t * dotProduct x y + t ^ 2 * dotProduct y y := by
      simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
        smul_eq_mul, dotProduct_comm y x]
      ring
    rw [hexp] at hnn
    have hmul : 0 ≤ (dotProduct x x - 2 * t * dotProduct x y + t ^ 2 * dotProduct y y) *
        dotProduct y y := mul_nonneg hnn (le_of_lt hypos)
    have hsimp : (dotProduct x x - 2 * t * dotProduct x y + t ^ 2 * dotProduct y y) *
        dotProduct y y = dotProduct x x * dotProduct y y - (dotProduct x y) ^ 2 := by
      dsimp only [t]
      field_simp [ne_of_gt hypos]
      ring
    linarith

private lemma dotProduct_add_expand {d : ℕ} (a b : ℝ) (x y : Fin d → ℝ) :
    dotProduct (a • x + b • y) (a • x + b • y) =
      a ^ 2 * dotProduct x x + 2 * a * b * dotProduct x y + b ^ 2 * dotProduct y y := by
  simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct,
    smul_eq_mul, dotProduct_comm y x]
  ring

private lemma dotProduct_sub_expand {d : ℕ} (a b : ℝ) (x y : Fin d → ℝ) :
    dotProduct (a • x - b • y) (a • x - b • y) =
      a ^ 2 * dotProduct x x - 2 * a * b * dotProduct x y + b ^ 2 * dotProduct y y := by
  simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
    smul_eq_mul, dotProduct_comm y x]
  ring

private lemma dotProduct_sub_smul_self {d : ℕ} (u v : Fin d → ℝ) (t : ℝ) :
    dotProduct (u - t • v) (u - t • v) =
      dotProduct u u - 2 * t * dotProduct u v + t ^ 2 * dotProduct v v := by
  simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
    smul_eq_mul, dotProduct_comm v u]
  ring

private lemma finset_prod_le_prod_nonneg {ι : Type*} [DecidableEq ι] (s : Finset ι)
    (f g : ι → ℝ) (hf : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a t ha ih =>
      rw [Finset.prod_insert ha, Finset.prod_insert ha]
      have hfa : 0 ≤ f a := hf a (Finset.mem_insert_self a t)
      have hga : f a ≤ g a := hfg a (Finset.mem_insert_self a t)
      have hpt : 0 ≤ ∏ i ∈ t, f i :=
        Finset.prod_nonneg fun i hi => hf i (Finset.mem_insert_of_mem hi)
      have hih : ∏ i ∈ t, f i ≤ ∏ i ∈ t, g i :=
        ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
           (fun i hi => hfg i (Finset.mem_insert_of_mem hi))
      exact mul_le_mul hga hih hpt (le_trans hfa hga)

private lemma vecMulVec_mulVec_eq {d : ℕ} (u v x : Fin d → ℝ) :
    (Matrix.vecMulVec u v) *ᵥ x = (dotProduct v x) • u := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

private lemma vecMulVec_mul_vecMulVec_eq {d : ℕ} (a b c e : Fin d → ℝ) :
    Matrix.vecMulVec a b * Matrix.vecMulVec c e =
      (dotProduct b c) • Matrix.vecMulVec a e := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.vecMulVec_apply, Matrix.smul_apply, smul_eq_mul,
    dotProduct, Finset.sum_mul]
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

private lemma geomMeanFin_pos {D : ℕ} (_hD : 0 < D) {f : Fin D → ℝ} (hf : ∀ i, 0 < f i) :
    0 < geomMeanFin f := by
  unfold geomMeanFin
  exact Real.rpow_pos_of_pos (Finset.prod_pos fun i _ => hf i) _

private lemma geomMeanFin_div {D : ℕ} {f g : Fin D → ℝ}
    (hf : ∀ i, 0 < f i) (hg : ∀ i, 0 < g i) :
    geomMeanFin (fun i => f i / g i) = geomMeanFin f / geomMeanFin g := by
  unfold geomMeanFin
  rw [Finset.prod_div_distrib,
    Real.div_rpow (le_of_lt (Finset.prod_pos fun i _ => hf i))
      (le_of_lt (Finset.prod_pos fun i _ => hg i))]

private lemma matrix_isUnit_transpose {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : IsUnit A) : IsUnit Aᵀ := by
  rw [Matrix.isUnit_iff_isUnit_det] at hA ⊢
  rw [Matrix.det_transpose]
  exact hA

/-! ### Group 6 (`U2.2(1)`) Proofs -/

theorem thm_u2_2_reverse_cholesky_block_schur :
    (∀ {ι_p ι_b ι_f : Type*} [Fintype ι_p] [DecidableEq ι_p]
        [Fintype ι_b] [DecidableEq ι_b] [Fintype ι_f] [DecidableEq ι_f]
        (L_pp : Matrix ι_p ι_p ℝ) (L_bp : Matrix ι_b ι_p ℝ) (L_bb : Matrix ι_b ι_b ℝ)
        (L_fp : Matrix ι_f ι_p ℝ) (L_fb : Matrix ι_f ι_b ℝ) (L_ff : Matrix ι_f ι_f ℝ),
      IsUnit L_ff →
      let L_rev : Matrix (ι_p ⊕ (ι_b ⊕ ι_f)) (ι_p ⊕ (ι_b ⊕ ι_f)) ℝ :=
        Matrix.fromBlocks L_pp 0 (Sum.elim L_bp L_fp) (Matrix.fromBlocks L_bb 0 L_fb L_ff)
      let H := L_revᵀ * L_rev
      let H_bb := L_bbᵀ * L_bb + L_fbᵀ * L_fb
      let H_bf := L_fbᵀ * L_ff
      let H_fb := L_ffᵀ * L_fb
      let H_ff := L_ffᵀ * L_ff
      (∀ i j, H (Sum.inr (Sum.inl i)) (Sum.inr (Sum.inl j)) = H_bb i j) ∧
      (∀ i j, H (Sum.inr (Sum.inl i)) (Sum.inr (Sum.inr j)) = H_bf i j) ∧
      (∀ i j, H (Sum.inr (Sum.inr i)) (Sum.inr (Sum.inl j)) = H_fb i j) ∧
      (∀ i j, H (Sum.inr (Sum.inr i)) (Sum.inr (Sum.inr j)) = H_ff i j) ∧
      H_bb - H_bf * H_ff⁻¹ * H_fb = L_bbᵀ * L_bb) ∧
    (∀ {n : ℕ} (H : Matrix (Fin n) (Fin n) ℝ), H.PosDef →
      ∃ L_rev : Matrix (Fin n) (Fin n) ℝ,
        IsLowerTri L_rev ∧ (∀ i : Fin n, 0 < L_rev i i) ∧ L_revᵀ * L_rev = H) := by
  constructor
  · intro ι_p ι_b ι_f _ _ _ _ _ _ L_pp L_bp L_bb L_fp L_fb L_ff hUnit L_rev H H_bb H_bf H_fb H_ff
    let L22 : Matrix (ι_b ⊕ ι_f) (ι_b ⊕ ι_f) ℝ := Matrix.fromBlocks L_bb 0 L_fb L_ff
    have h22 :
        L22ᵀ * L22 = Matrix.fromBlocks H_bb H_bf H_fb H_ff := by
      dsimp only [L22]
      rw [Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply]
      simp [H_bb, H_bf, H_fb, H_ff, Matrix.transpose_zero]
    have hH22 : ∀ x y : ι_b ⊕ ι_f,
        H (Sum.inr x) (Sum.inr y) = Matrix.fromBlocks H_bb H_bf H_fb H_ff x y := by
      intro x y
      rw [← h22]
      dsimp only [H, L_rev, L22]
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Fintype.sum_sum_type,
        Matrix.fromBlocks, Matrix.of_apply, Sum.elim_inl, Sum.elim_inr, Matrix.zero_apply,
        zero_mul, Finset.sum_const_zero, zero_add]
    refine ⟨fun i j => hH22 (Sum.inl i) (Sum.inl j),
            fun i j => hH22 (Sum.inl i) (Sum.inr j),
            fun i j => hH22 (Sum.inr i) (Sum.inl j),
            fun i j => hH22 (Sum.inr i) (Sum.inr j), ?_⟩
    have hUnitT : IsUnit L_ffᵀ := matrix_isUnit_transpose hUnit
    have hInv_ff : (L_ffᵀ * L_ff)⁻¹ = L_ff⁻¹ * (L_ffᵀ)⁻¹ := Matrix.mul_inv_rev L_ffᵀ L_ff
    have hmul_inv : L_ff * L_ff⁻¹ = 1 :=
      Matrix.mul_nonsing_inv L_ff ((Matrix.isUnit_iff_isUnit_det L_ff).mp hUnit)
    have hinv_mulT : (L_ffᵀ)⁻¹ * L_ffᵀ = 1 :=
      Matrix.nonsing_inv_mul L_ffᵀ ((Matrix.isUnit_iff_isUnit_det L_ffᵀ).mp hUnitT)
    dsimp only [H_bb, H_bf, H_fb, H_ff]
    rw [hInv_ff]
    calc (L_bbᵀ * L_bb + L_fbᵀ * L_fb) - (L_fbᵀ * L_ff) * (L_ff⁻¹ * (L_ffᵀ)⁻¹) * (L_ffᵀ * L_fb)
        = (L_bbᵀ * L_bb + L_fbᵀ * L_fb) - L_fbᵀ * ((L_ff * L_ff⁻¹) * ((L_ffᵀ)⁻¹ * L_ffᵀ)) * L_fb := by
            simp only [Matrix.mul_assoc]
      _ = (L_bbᵀ * L_bb + L_fbᵀ * L_fb) - L_fbᵀ * L_fb := by
            rw [hmul_inv, hinv_mulT, Matrix.mul_one, Matrix.mul_one]
      _ = L_bbᵀ * L_bb := add_sub_cancel_right _ _
  · intro n H hH
    -- Reverse-index H_rev = P_rev H P_rev (PosDef via Fin.rev_injective)
    let H_rev : Matrix (Fin n) (Fin n) ℝ := H.submatrix Fin.rev Fin.rev
    have hH_rev : H_rev.PosDef := hH.submatrix Fin.rev_injective
    let L0 : Matrix (Fin n) (Fin n) ℝ := LDL.lower hH_rev
    let d0 : Fin n → ℝ := LDL.diagEntries hH_rev
    have hL0_tri : L0.IsLowerTriangular := LDL.isLowerTriangular_lower hH_rev
    have hFac0 : L0 * Matrix.diagonal d0 * L0ᵀ = H_rev := by
      have h := LDL.lower_conj_diag hH_rev
      simpa [L0, d0, LDL.diag, Matrix.conjTranspose_eq_transpose_of_trivial] using h
    have hd0_pos : ∀ i : Fin n, 0 < d0 i := by
      intro i
      -- LDL.diag hH_rev = lowerInv * H_rev * lowerInvᵀ; since lowerInv is invertible, row i ≠ 0
      have hdiag := LDL.diag_eq_lowerInv_conj hH_rev
      have hrow_ne : LDL.lowerInv hH_rev i ≠ 0 := by
        intro hzero
        let _inst : Invertible (LDL.lowerInv hH_rev) := LDL.invertibleLowerInv hH_rev
        have h1 : (LDL.lowerInv hH_rev * ⅟(LDL.lowerInv hH_rev)) i i = 1 := by
          rw [mul_invOf_self]; simp
        have h0 : (LDL.lowerInv hH_rev * ⅟(LDL.lowerInv hH_rev)) i i = 0 := by
          simp [Matrix.mul_apply, hzero]
        linarith
      have hpos := hH_rev.dotProduct_mulVec_pos hrow_ne
      have heq : d0 i = dotProduct (LDL.lowerInv hH_rev i) (H_rev *ᵥ LDL.lowerInv hH_rev i) := by
        have hEntry := congrFun (congrFun hdiag i) i
        dsimp only [d0]
        simp only [LDL.diag, Matrix.diagonal_apply_eq, Matrix.conjTranspose_eq_transpose_of_trivial,
          Matrix.mul_apply, Matrix.transpose_apply, dotProduct, Matrix.mulVec] at hEntry ⊢
        rw [hEntry]
        simp only [Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [heq]; exact hpos
    let R0 : Matrix (Fin n) (Fin n) ℝ := L0 * Matrix.diagonal (fun i => Real.sqrt (d0 i))
    have hR0_fac : R0 * R0ᵀ = H_rev := by
      dsimp only [R0]
      rw [Matrix.transpose_mul, Matrix.diagonal_transpose]
      calc L0 * Matrix.diagonal (fun i => Real.sqrt (d0 i)) *
            (Matrix.diagonal (fun i => Real.sqrt (d0 i)) * L0ᵀ)
          = L0 * (Matrix.diagonal (fun i => Real.sqrt (d0 i)) *
              Matrix.diagonal (fun i => Real.sqrt (d0 i))) * L0ᵀ := by
                simp only [Matrix.mul_assoc]
        _ = L0 * Matrix.diagonal d0 * L0ᵀ := by
              rw [Matrix.diagonal_mul_diagonal]
              have hd_eq : (fun i => Real.sqrt (d0 i) * Real.sqrt (d0 i)) = d0 := by
                funext i; exact Real.mul_self_sqrt (le_of_lt (hd0_pos i))
              rw [hd_eq]
        _ = H_rev := hFac0
    have hR0_tri : R0.IsLowerTriangular := by
      intro i j hij
      dsimp only [R0]
      rw [Matrix.mul_diagonal]
      have h0 : L0 i j = 0 := hL0_tri hij
      rw [h0, zero_mul]
    -- Since R0 * R0ᵀ = H_rev is PosDef, R0 is invertible, hence diagonal entries of lower-tri R0 are nonzero!
    have hR0_diag_ne : ∀ i : Fin n, R0 i i ≠ 0 := by
      have hdet_pos : 0 < H_rev.det := hH_rev.det_pos
      have hdet_eq : H_rev.det = (∏ i : Fin n, R0 i i) ^ 2 := by
        rw [← hR0_fac, Matrix.det_mul, Matrix.det_transpose,
          Matrix.det_of_isLowerTriangular R0 hR0_tri]
        ring
      intro i hzero
      have hprod0 : ∏ j : Fin n, R0 j j = 0 :=
        Finset.prod_eq_zero (Finset.mem_univ i) hzero
      rw [hprod0] at hdet_eq
      linarith
    -- Flip signs of columns of R0 so every diagonal entry is strictly positive
    let s : Fin n → ℝ := fun i => if 0 < R0 i i then 1 else -1
    let R_pos : Matrix (Fin n) (Fin n) ℝ := R0 * Matrix.diagonal s
    have hRpos_diag : ∀ i : Fin n, 0 < R_pos i i := by
      intro i
      dsimp only [R_pos, s]
      rw [Matrix.mul_diagonal]
      split_ifs with hpos
      · linarith
      · have hne := hR0_diag_ne i
        have hlt : R0 i i < 0 := lt_of_le_of_ne (le_of_not_gt hpos) hne
        linarith
    have hRpos_tri : R_pos.IsLowerTriangular := by
      intro i j hij
      dsimp only [R_pos]
      rw [Matrix.mul_diagonal, hR0_tri hij, zero_mul]
    have hRpos_fac : R_pos * R_posᵀ = H_rev := by
      dsimp only [R_pos]
      rw [Matrix.transpose_mul, Matrix.diagonal_transpose]
      calc R0 * Matrix.diagonal s * (Matrix.diagonal s * R0ᵀ)
          = R0 * (Matrix.diagonal s * Matrix.diagonal s) * R0ᵀ := by simp only [Matrix.mul_assoc]
        _ = R0 * 1 * R0ᵀ := by
              rw [Matrix.diagonal_mul_diagonal]
              have hs1 : (fun i => s i * s i) = fun _ => (1 : ℝ) := by
                funext i; dsimp only [s]; split_ifs <;> ring
              rw [hs1, Matrix.diagonal_one]
        _ = H_rev := by rw [Matrix.mul_one]; exact hR0_fac
    -- Define L_rev := P_rev R_posᵀ P_rev (submatrix Fin.rev Fin.rev)
    let L_rev : Matrix (Fin n) (Fin n) ℝ := (R_posᵀ).submatrix Fin.rev Fin.rev
    refine ⟨L_rev, ?_, ?_, ?_⟩
    · intro i j hij
      dsimp only [L_rev]
      simp only [Matrix.submatrix_apply, Matrix.transpose_apply]
      have hrev_lt : j.rev < i.rev := Fin.rev_lt_rev.mpr hij
      exact hRpos_tri hrev_lt
    · intro i
      dsimp only [L_rev]
      simp only [Matrix.submatrix_apply, Matrix.transpose_apply]
      exact hRpos_diag i.rev
    · ext i j
      dsimp only [L_rev]
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.submatrix_apply]
      have hbi : ∑ k : Fin n, R_pos i.rev k.rev * R_pos j.rev k.rev =
          ∑ k : Fin n, R_pos i.rev k * R_pos j.rev k :=
        Fintype.sum_equiv Fin.revPerm _ _ (fun _ => rfl)
      rw [hbi]
      have hEntry := congrFun (congrFun hRpos_fac i.rev) j.rev
      simp only [Matrix.mul_apply, Matrix.transpose_apply, H_rev, Matrix.submatrix_apply,
        Fin.rev_rev] at hEntry
      exact hEntry

theorem thm_u2_2_hii_vs_dii_separation_and_waterfilling_regret {D : ℕ} (hD : 0 < D)
    (H L : Matrix (Fin D) (Fin D) ℝ) (d : Fin D → ℝ)
    (hL : IsUnitLowerTri L) (hd : ∀ i : Fin D, 0 < d i)
    (hFac : H = L * Matrix.diagonal d * Lᵀ) :
    (∀ i : Fin D, H i i = d i + ∑ j : Fin D, if j < i then (L i j) ^ 2 * d j else 0) ∧
    (∀ i : Fin D, d i ≤ H i i) ∧
    (∀ i : Fin D, d i < H i i ↔ ∃ j : Fin D, j < i ∧ L i j ≠ 0) ∧
    (∀ (η δ : Fin D → ℝ), Lᵀ *ᵥ η = δ →
      dotProduct η (H *ᵥ η) = ∑ i : Fin D, d i * (δ i) ^ 2) ∧
    (∀ C : ℝ, 0 < C →
      let σ2_H : Fin D → ℝ := fun i => C * (geomMeanFin (fun j => H j j) / H i i)
      let σ2_D : Fin D → ℝ := fun i => C * (geomMeanFin d / d i)
      (∑ i : Fin D, H i i * σ2_H i) ≤ (∑ i : Fin D, H i i * σ2_D i) ∧
      ((∑ i : Fin D, H i i * σ2_H i) < (∑ i : Fin D, H i i * σ2_D i) ↔
        ∃ j k : Fin D, H j j / d j ≠ H k k / d k)) ∧
    (1 ≤ geomMeanFin (fun j => H j j) / geomMeanFin d ∧
      (1 < geomMeanFin (fun j => H j j) / geomMeanFin d ↔
        ∃ i j : Fin D, j < i ∧ L i j ≠ 0)) := by
  have hdiag : ∀ i : Fin D, H i i = d i + ∑ j : Fin D, if j < i then (L i j) ^ 2 * d j else 0 := by
    intro i
    rw [hFac, Matrix.mul_apply]
    have hmul_diag : ∀ j : Fin D, (L * Matrix.diagonal d) i j = L i j * d j := fun j => by
      simp [Matrix.mul_apply, Matrix.diagonal_apply]
    simp_rw [hmul_diag, Matrix.transpose_apply]
    have hsplit : ∑ j : Fin D, L i j * d j * L i j =
        (L i i * d i * L i i) + ∑ j ∈ Finset.univ.erase i, L i j * d j * L i j :=
      (Finset.add_sum_erase Finset.univ (fun j => L i j * d j * L i j) (Finset.mem_univ i)).symm
    rw [hsplit, hL.1 i, one_mul, mul_one]
    congr 1
    have hsum_eq : ∑ j ∈ Finset.univ.erase i, L i j * d j * L i j =
        ∑ j : Fin D, if j = i then 0 else L i j * d j * L i j := by
      rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)]
      simp only [↓reduceIte, add_zero]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hne : j ≠ i := Finset.ne_of_mem_erase hj
      simp [hne]
    rw [hsum_eq]
    refine Finset.sum_congr rfl fun j _ => ?_
    rcases lt_trichotomy j i with hlt | rfl | hgt
    · simp only [hlt, ↓reduceIte, ne_of_lt hlt]; ring
    · simp
    · have h0 : L i j = 0 := hL.2 i j hgt
      have hnotlt : ¬ j < i := not_lt.mpr (le_of_lt hgt)
      simp [h0, hnotlt, ne_of_gt hgt]
  have hge : ∀ i : Fin D, d i ≤ H i i := by
    intro i
    rw [hdiag i]
    have hnn : 0 ≤ ∑ j : Fin D, if j < i then (L i j) ^ 2 * d j else 0 :=
      Finset.sum_nonneg fun j _ => by
        split_ifs
        · exact mul_nonneg (sq_nonneg _) (le_of_lt (hd j))
        · exact le_rfl
    linarith
  have hH_pos : ∀ i : Fin D, 0 < H i i := fun i => lt_of_lt_of_le (hd i) (hge i)
  have hlt_iff : ∀ i : Fin D, d i < H i i ↔ ∃ j : Fin D, j < i ∧ L i j ≠ 0 := by
    intro i
    rw [hdiag i]
    have hnn : ∀ j ∈ (Finset.univ : Finset (Fin D)),
        0 ≤ (if j < i then (L i j) ^ 2 * d j else 0) := fun j _ => by
      split_ifs
      · exact mul_nonneg (sq_nonneg _) (le_of_lt (hd j))
      · exact le_rfl
    constructor
    · intro hlt
      have hpos : 0 < ∑ j : Fin D, if j < i then (L i j) ^ 2 * d j else 0 := by linarith
      have hex : ∃ j : Fin D, 0 < (if j < i then (L i j) ^ 2 * d j else 0) := by
        by_contra hall
        push Not at hall
        have := Finset.sum_nonpos (s := Finset.univ) (fun j _ => hall j)
        linarith
      obtain ⟨j, hjpos⟩ := hex
      split_ifs at hjpos with hji
      · refine ⟨j, hji, ?_⟩
        intro hz; rw [hz] at hjpos; norm_num at hjpos
      · linarith
    · rintro ⟨j, hji, hne⟩
      have hjpos : 0 < (if j < i then (L i j) ^ 2 * d j else 0) := by
        simp only [hji, ↓reduceIte]
        exact mul_pos (sq_pos_of_ne_zero hne) (hd j)
      have hsum_pos : 0 < ∑ k : Fin D, if k < i then (L i k) ^ 2 * d k else 0 :=
        lt_of_lt_of_le hjpos (Finset.single_le_sum hnn (Finset.mem_univ j))
      linarith
  have hldlq : ∀ (η δ : Fin D → ℝ), Lᵀ *ᵥ η = δ →
      dotProduct η (H *ᵥ η) = ∑ i : Fin D, d i * (δ i) ^ 2 := by
    intro η δ hη
    rw [hFac, Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hη]
    simp only [dotProduct, Matrix.mulVec_diagonal]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  have hD_pos_r : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  have hD_ne : (D : ℝ) ≠ 0 := ne_of_gt hD_pos_r
  have hw_pos : ∀ i ∈ (Finset.univ : Finset (Fin D)), (0 : ℝ) < 1 / (D : ℝ) :=
    fun _ _ => div_pos one_pos hD_pos_r
  have hw_sum : ∑ _i ∈ (Finset.univ : Finset (Fin D)), (1 / (D : ℝ)) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one_div_cancel hD_ne]
  have hz_pos : ∀ i : Fin D, 0 < H i i / d i := fun i => div_pos (hH_pos i) (hd i)
  have hGM_ratio : ∏ i : Fin D, (H i i / d i) ^ (1 / (D : ℝ)) =
      geomMeanFin (fun j => H j j) / geomMeanFin d := by
    rw [← geomMeanFin_div hH_pos hd]
    unfold geomMeanFin
    rw [← Real.finsetProd_rpow _ _ (fun i _ => le_of_lt (hz_pos i))]
  refine ⟨hdiag, hge, hlt_iff, hldlq, ?_, ?_⟩
  · intro C hC σ2_H σ2_D
    have hgmd_pos : 0 < geomMeanFin d := geomMeanFin_pos hD hd
    have hLHS : ∑ i : Fin D, H i i * σ2_H i =
        (D : ℝ) * C * geomMeanFin d * (∏ i : Fin D, (H i i / d i) ^ (1 / (D : ℝ))) := by
      rw [hGM_ratio]
      have hterm : ∀ i : Fin D, H i i * σ2_H i = C * geomMeanFin (fun j => H j j) := by
        intro i; dsimp only [σ2_H]; field_simp [ne_of_gt (hH_pos i)]
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [ne_of_gt hgmd_pos]
    have hRHS : ∑ i : Fin D, H i i * σ2_D i =
        (D : ℝ) * C * geomMeanFin d * (∑ i : Fin D, (1 / (D : ℝ)) * (H i i / d i)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [σ2_D]
      field_simp [hD_ne, ne_of_gt (hd i)]
    have hfac_pos : 0 < (D : ℝ) * C * geomMeanFin d :=
      mul_pos (mul_pos hD_pos_r hC) hgmd_pos
    rw [hLHS, hRHS]
    constructor
    · exact mul_le_mul_of_nonneg_left
        (Real.geom_mean_le_arith_mean_weighted Finset.univ (fun _ => 1 / (D : ℝ))
          (fun i => H i i / d i) (fun i hi => le_of_lt (hw_pos i hi)) hw_sum
          (fun i _ => le_of_lt (hz_pos i)))
        (le_of_lt hfac_pos)
    · rw [mul_lt_mul_iff_right₀ hfac_pos,
        Real.geom_mean_lt_arith_mean_weighted_iff_of_pos Finset.univ (fun _ => 1 / (D : ℝ))
          (fun i => H i i / d i) hw_pos hw_sum (fun i _ => le_of_lt (hz_pos i))]
      simp only [Finset.mem_univ, true_and]
  · have hgmd_pos : 0 < geomMeanFin d := geomMeanFin_pos hD hd
    have hprod_le : ∏ i : Fin D, d i ≤ ∏ i : Fin D, H i i :=
      finset_prod_le_prod_nonneg Finset.univ d (fun i => H i i)
        (fun i _ => le_of_lt (hd i)) (fun i _ => hge i)
    have hgm_le : geomMeanFin d ≤ geomMeanFin (fun j => H j j) :=
      Real.rpow_le_rpow (le_of_lt (Finset.prod_pos fun i _ => hd i)) hprod_le
        (le_of_lt (div_pos one_pos hD_pos_r))
    constructor
    · exact (one_le_div hgmd_pos).mpr hgm_le
    · rw [one_lt_div hgmd_pos]
      constructor
      · intro hlt
        by_contra hall
        push Not at hall
        have heq : ∀ i : Fin D, d i = H i i := by
          intro i
          rcases lt_or_eq_of_le (hge i) with hlt_i | heq_i
          · obtain ⟨j, hji, hne⟩ := (hlt_iff i).mp hlt_i
            exact absurd (hall i j hji) hne
          · exact heq_i
        have hgm_eq : geomMeanFin d = geomMeanFin (fun j => H j j) := by
          unfold geomMeanFin; congr 1; exact Finset.prod_congr rfl fun i _ => heq i
        linarith
      · rintro ⟨i, j, hji, hne⟩
        have hlt_i : d i < H i i := (hlt_iff i).mpr ⟨j, hji, hne⟩
        have hprod_lt : ∏ k : Fin D, d k < ∏ k : Fin D, H k k := by
          have hrest_pos : 0 < ∏ k ∈ Finset.univ.erase i, d k :=
            Finset.prod_pos fun k _ => hd k
          have hrest_le : ∏ k ∈ Finset.univ.erase i, d k ≤ ∏ k ∈ Finset.univ.erase i, H k k :=
            finset_prod_le_prod_nonneg (Finset.univ.erase i) d (fun k => H k k)
              (fun k _ => le_of_lt (hd k)) (fun k _ => hge k)
          rw [← Finset.mul_prod_erase Finset.univ d (Finset.mem_univ i),
              ← Finset.mul_prod_erase Finset.univ (fun k => H k k) (Finset.mem_univ i)]
          exact lt_of_lt_of_le (mul_lt_mul_of_pos_right hlt_i hrest_pos)
            (mul_le_mul_of_nonneg_left hrest_le (le_of_lt (hH_pos i)))
        exact Real.rpow_lt_rpow (le_of_lt (Finset.prod_pos fun k _ => hd k))
          hprod_lt (div_pos one_pos hD_pos_r)

/-! ### Group 7 (`U4.1(1),(2)`) Proofs -/

private theorem diagD_mul_eq_sqrt_of_collinear {d : ℕ}
    (k diagD : Fin d → ℝ) (b2 : ℝ) (hb2_pos : 0 < b2) (hdiag : ∀ i : Fin d, 0 < diagD i)
    (huv_eq : (fun i => k i / diagD i) = (1 / b2) • (fun i => diagD i * k i)) (i : Fin d) :
    diagD i * k i = Real.sqrt b2 * k i := by
  have hi := congrFun huv_eq i
  dsimp only [Pi.smul_apply, smul_eq_mul] at hi
  by_cases hki : k i = 0
  · simp [hki]
  · have hsq : (diagD i) ^ 2 = b2 := by
      have h2 := congrArg (fun t => t * (diagD i * b2)) hi
      have hL : (k i / diagD i) * (diagD i * b2) = k i * b2 := by
        field_simp [ne_of_gt (hdiag i)]
      have hR : (1 / b2 * (diagD i * k i)) * (diagD i * b2) = (diagD i) ^ 2 * k i := by
        field_simp [ne_of_gt hb2_pos]
      rw [hL, hR] at h2
      exact (mul_right_cancel₀ hki (by linarith)).symm
    rw [← hsq, Real.sqrt_sq (le_of_lt (hdiag i))]

private theorem ruiz_non_eigenvector_bound_and_attainment {d : ℕ}
    (u v : Fin d → ℝ) (β σ : ℝ)
    (huv : dotProduct u v = 1) (hb2_pos : 0 < dotProduct v v)
    (hlt : 1 < dotProduct u u * dotProduct v v)
    (hσ_gt1 : 1 < σ)
    (hp_root : ruizCharPoly β (dotProduct u u) (dotProduct v v) (σ ^ 2) = 0) :
    let P_tilde : Matrix (Fin d) (Fin d) ℝ := 1 - β • Matrix.vecMulVec u v
    (∀ x : Fin d → ℝ, dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) ≤ σ ^ 2 * dotProduct x x) ∧
    (∃ x : Fin d → ℝ, x ≠ 0 ∧ dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) = σ ^ 2 * dotProduct x x) := by
  intro P_tilde
  let a2 : ℝ := dotProduct u u
  let b2 : ℝ := dotProduct v v
  have hb2_ne : b2 ≠ 0 := ne_of_gt hb2_pos
  have hlam_gt1 : 1 < σ ^ 2 := by nlinarith
  let b : ℝ := Real.sqrt b2
  have hb_pos : 0 < b := Real.sqrt_pos.mpr hb2_pos
  have hb_sq : b ^ 2 = b2 := Real.sq_sqrt (le_of_lt hb2_pos)
  let e1 : Fin d → ℝ := b⁻¹ • v
  have he1_norm : dotProduct e1 e1 = 1 := by
    dsimp only [e1]; rw [dotProduct_smul, smul_dotProduct, smul_eq_mul]
    change b⁻¹ * (b⁻¹ * b2) = 1
    rw [← hb_sq]; field_simp [ne_of_gt hb_pos]
  let g : ℝ := Real.sqrt (a2 * b2 - 1)
  have hg_pos : 0 < g := Real.sqrt_pos.mpr (by linarith)
  have hg_sq : g ^ 2 = a2 * b2 - 1 := Real.sq_sqrt (by linarith)
  let e2 : Fin d → ℝ := (b / g) • (u - b2⁻¹ • v)
  have he12 : dotProduct e1 e2 = 0 := by
    dsimp only [e1, e2]
    simp only [dotProduct_smul, smul_dotProduct, dotProduct_sub, smul_eq_mul,
      dotProduct_comm v u, huv]
    have hvv : dotProduct v v = b2 := rfl
    rw [hvv]; field_simp [ne_of_gt hb_pos, hb2_ne, ne_of_gt hg_pos]; ring
  have he2_norm : dotProduct e2 e2 = 1 := by
    dsimp only [e2]
    rw [dotProduct_smul, smul_dotProduct, dotProduct_sub_smul_self u v b2⁻¹, huv]
    simp only [smul_eq_mul]
    have huu : dotProduct u u = a2 := rfl
    have hvv : dotProduct v v = b2 := rfl
    rw [huu, hvv]
    have hnum : a2 - 2 * b2⁻¹ * 1 + b2⁻¹ ^ 2 * b2 = (a2 * b2 - 1) / b2 := by
      field_simp [hb2_ne]; ring
    rw [hnum, ← hg_sq, ← hb_sq]
    field_simp [ne_of_gt hb_pos, ne_of_gt hg_pos]
  have hv_e : v = b • e1 := by
    ext i; dsimp only [e1, Pi.smul_apply, smul_eq_mul]; field_simp [ne_of_gt hb_pos]
  have hu_e : u = b⁻¹ • e1 + (g / b) • e2 := by
    ext i; dsimp only [e1, e2, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    have : b2 = b ^ 2 := hb_sq.symm
    rw [this]; field_simp [ne_of_gt hb_pos, ne_of_gt hg_pos]; ring
  have hpoly : (σ ^ 2) ^ 2 - (2 - 2 * β + β ^ 2 * a2 * b2) * σ ^ 2 + (1 - β) ^ 2 = 0 := hp_root
  constructor
  · intro x
    let c1 : ℝ := dotProduct e1 x
    let c2 : ℝ := dotProduct e2 x
    let z : Fin d → ℝ := x - c1 • e1 - c2 • e2
    have hz1 : dotProduct e1 z = 0 := by
      dsimp only [z, c1, c2]
      simp only [dotProduct_sub, dotProduct_smul, smul_eq_mul, he1_norm, he12]; ring
    have hz2 : dotProduct e2 z = 0 := by
      dsimp only [z, c1, c2]
      simp only [dotProduct_sub, dotProduct_smul, smul_eq_mul, he2_norm, dotProduct_comm e2 e1, he12]
      ring
    have hx_norm : dotProduct x x = c1 ^ 2 + c2 ^ 2 + dotProduct z z := by
      have hx_eq : x = c1 • e1 + c2 • e2 + z := by
        ext i; simp only [z, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
      conv_lhs => rw [hx_eq]
      simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
        he1_norm, he2_norm, he12, hz1, hz2, dotProduct_comm e2 e1,
        dotProduct_comm z e1, dotProduct_comm z e2]
      ring
    have hPtx : P_tilde *ᵥ x = ((1 - β) * c1) • e1 + (c2 - β * g * c1) • e2 + z := by
      dsimp only [P_tilde]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec_eq, smul_smul]
      have hvx : dotProduct v x = b * c1 := by
        rw [hv_e, smul_dotProduct, smul_eq_mul]
      rw [hvx, hu_e]
      ext i; dsimp only [z, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      field_simp [ne_of_gt hb_pos]; ring
    have hPtx_norm : dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) =
        ((1 - β) * c1) ^ 2 + (c2 - β * g * c1) ^ 2 + dotProduct z z := by
      rw [hPtx]
      simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
        he1_norm, he2_norm, he12, hz1, hz2, dotProduct_comm e2 e1,
        dotProduct_comm z e1, dotProduct_comm z e2]
      ring
    rw [hPtx_norm, hx_norm]
    have hquad_id :
        (σ ^ 2 * (c1 ^ 2 + c2 ^ 2 + dotProduct z z) -
          (((1 - β) * c1) ^ 2 + (c2 - β * g * c1) ^ 2 + dotProduct z z)) * (σ ^ 2 - 1) =
        ((σ ^ 2 - 1) * c2 + β * g * c1) ^ 2 + (σ ^ 2 - 1) ^ 2 * dotProduct z z := by
      have h1 : (σ ^ 2 - (1 - β) ^ 2 - β ^ 2 * g ^ 2) * (σ ^ 2 - 1) - (β * g) ^ 2 = 0 := by
        linear_combination hpoly - β ^ 2 * σ ^ 2 * hg_sq
      linear_combination c1 ^ 2 * h1
    have hnn : 0 ≤ ((σ ^ 2 - 1) * c2 + β * g * c1) ^ 2 + (σ ^ 2 - 1) ^ 2 * dotProduct z z :=
      add_nonneg (sq_nonneg _) (mul_nonneg (sq_nonneg _) (dotProduct_self_nonneg z))
    have hmul_nn : 0 ≤ (σ ^ 2 * (c1 ^ 2 + c2 ^ 2 + dotProduct z z) -
        (((1 - β) * c1) ^ 2 + (c2 - β * g * c1) ^ 2 + dotProduct z z)) * (σ ^ 2 - 1) := by
      rw [hquad_id]; exact hnn
    have hsub_nn : 0 ≤ σ ^ 2 * (c1 ^ 2 + c2 ^ 2 + dotProduct z z) -
        (((1 - β) * c1) ^ 2 + (c2 - β * g * c1) ^ 2 + dotProduct z z) :=
      nonneg_of_mul_nonneg_left hmul_nn (by linarith)
    linarith
  · let c1 : ℝ := σ ^ 2 - 1
    let c2 : ℝ := -(β * g)
    let xStar : Fin d → ℝ := c1 • e1 + c2 • e2
    have hx_norm : dotProduct xStar xStar = c1 ^ 2 + c2 ^ 2 := by
      dsimp only [xStar]; rw [dotProduct_add_expand, he1_norm, he2_norm, he12]; ring
    have hx_ne : xStar ≠ 0 := by
      intro hz
      have h0 : dotProduct xStar xStar = 0 := by rw [hz]; simp
      rw [hx_norm] at h0
      have hc1_sq : 0 < c1 ^ 2 := sq_pos_of_pos (show 0 < c1 by dsimp only [c1]; linarith)
      have hc2_sq : 0 ≤ c2 ^ 2 := sq_nonneg c2
      linarith
    have hPtx : P_tilde *ᵥ xStar = ((1 - β) * c1) • e1 + (c2 - β * g * c1) • e2 := by
      dsimp only [P_tilde]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec_eq, smul_smul]
      have hvx : dotProduct v xStar = b * c1 := by
        rw [hv_e]; dsimp only [xStar]
        simp only [smul_dotProduct, dotProduct_add, dotProduct_smul, smul_eq_mul, he1_norm, he12]
        ring
      rw [hvx, hu_e]
      ext i; dsimp only [xStar, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      field_simp [ne_of_gt hb_pos]; ring
    refine ⟨xStar, hx_ne, ?_⟩
    rw [hPtx, dotProduct_add_expand, he1_norm, he2_norm, he12, hx_norm]
    dsimp only [c1, c2]
    linear_combination -(σ ^ 2 - 1) * hpoly + β ^ 2 * σ ^ 2 * (σ ^ 2 - 1) * hg_sq

theorem thm_u4_1_ruiz_exact_spectral_norm {d : ℕ}
    (k diagD : Fin d → ℝ) (β : ℝ)
    (hk : dotProduct k k = 1) (hβ0 : 0 < β) (hβ2 : β < 2)
    (hdiag : ∀ i : Fin d, 0 < diagD i) :
    let P : Matrix (Fin d) (Fin d) ℝ := 1 - β • Matrix.vecMulVec k k
    let u : Fin d → ℝ := fun i => k i / diagD i
    let v : Fin d → ℝ := fun i => diagD i * k i
    let P_tilde : Matrix (Fin d) (Fin d) ℝ := 1 - β • Matrix.vecMulVec u v
    let a2 : ℝ := dotProduct u u
    let b2 : ℝ := dotProduct v v
    let σ : ℝ := ruizSigmaMax β a2 b2
    P_tilde = (Matrix.diagonal diagD)⁻¹ * P * Matrix.diagonal diagD ∧
    dotProduct u v = 1 ∧
    1 ≤ a2 * b2 ∧
    (∀ x : Fin d → ℝ, dotProduct (P *ᵥ x) (P *ᵥ x) ≤ dotProduct x x) ∧
    ruizCharPoly β a2 b2 1 = -(β ^ 2) * (a2 * b2 - 1) ∧
    ruizCharPoly β a2 b2 1 ≤ 0 ∧
    ruizCharPoly β a2 b2 (σ ^ 2) = 0 ∧
    1 ≤ σ ∧
    (1 < a2 * b2 ↔ ¬ ∃ c : ℝ, ∀ i : Fin d, diagD i * k i = c * k i) ∧
    (1 < a2 * b2 → 1 < σ) ∧
    (∀ x : Fin d → ℝ, dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) ≤ σ ^ 2 * dotProduct x x) ∧
    ((1 < a2 * b2 ∨ 2 ≤ d) →
      ∃ x : Fin d → ℝ, x ≠ 0 ∧ dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) = σ ^ 2 * dotProduct x x) := by
  intro P u v P_tilde a2 b2 σ
  have hdiag_ne : ∀ i : Fin d, diagD i ≠ 0 := fun i => ne_of_gt (hdiag i)
  have hinv_diag : (Matrix.diagonal diagD)⁻¹ = Matrix.diagonal (fun i => (diagD i)⁻¹) := by
    apply Matrix.inv_eq_right_inv
    rw [Matrix.diagonal_mul_diagonal]
    have h1 : (fun i => diagD i * (diagD i)⁻¹) = fun _ => (1 : ℝ) := by
      funext i; exact mul_inv_cancel₀ (hdiag_ne i)
    rw [h1, Matrix.diagonal_one]
  have hPt_eq : P_tilde = (Matrix.diagonal diagD)⁻¹ * P * Matrix.diagonal diagD := by
    rw [hinv_diag]
    ext i j
    simp only [P_tilde, P, u, v, Matrix.sub_apply, Matrix.one_apply, Matrix.smul_apply,
      Matrix.vecMulVec_apply, Matrix.mul_diagonal, Matrix.diagonal_mul, smul_eq_mul]
    by_cases hij : i = j
    · subst hij; simp only [↓reduceIte]; field_simp [hdiag_ne i]
    · simp only [hij, ↓reduceIte, zero_sub]; field_simp [hdiag_ne i]
  have huv : dotProduct u v = 1 := by
    have : dotProduct u v = dotProduct k k := by
      unfold dotProduct; refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [u, v]; field_simp [hdiag_ne i]
    rw [this, hk]
  have hab1 : 1 ≤ a2 * b2 := by
    have hcs := dotProduct_cauchy_schwarz u v
    rw [huv] at hcs; linarith
  have ha2_pos : 0 < a2 := by
    have hnn := dotProduct_self_nonneg u
    have hne : a2 ≠ 0 := fun hz => by rw [hz, zero_mul] at hab1; linarith
    exact lt_of_le_of_ne hnn hne.symm
  have hb2_pos : 0 < b2 := by
    have hnn := dotProduct_self_nonneg v
    have hne : b2 ≠ 0 := fun hz => by rw [hz, mul_zero] at hab1; linarith
    exact lt_of_le_of_ne hnn hne.symm
  have hP_contr : ∀ x : Fin d → ℝ, dotProduct (P *ᵥ x) (P *ᵥ x) ≤ dotProduct x x := by
    intro x
    have hPx : P *ᵥ x = x - (β * dotProduct k x) • k := by
      dsimp only [P]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec_eq, smul_smul]
    rw [hPx]
    have hexp : dotProduct (x - (β * dotProduct k x) • k) (x - (β * dotProduct k x) • k) =
        dotProduct x x - β * (2 - β) * (dotProduct k x) ^ 2 := by
      simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
        smul_eq_mul, hk, dotProduct_comm x k]
      ring
    rw [hexp]
    have hnn : 0 ≤ β * (2 - β) * (dotProduct k x) ^ 2 :=
      mul_nonneg (mul_nonneg (le_of_lt hβ0) (by linarith)) (sq_nonneg _)
    linarith
  have hp1 : ruizCharPoly β a2 b2 1 = -(β ^ 2) * (a2 * b2 - 1) := by
    unfold ruizCharPoly; ring
  have hp1_le : ruizCharPoly β a2 b2 1 ≤ 0 := by
    rw [hp1]; nlinarith
  let S : ℝ := β * Real.sqrt (a2 * b2)
  have hS_sq : S ^ 2 = β ^ 2 * (a2 * b2) := by
    dsimp only [S]
    rw [mul_pow, Real.sq_sqrt (by linarith)]
  have hdisc_pos : 0 < S ^ 2 + 4 * (1 - β) := by
    rw [hS_sq]
    have h1 : β ^ 2 * (a2 * b2) + 4 * (1 - β) = β ^ 2 * (a2 * b2 - 1) + (2 - β) ^ 2 := by ring
    rw [h1]
    have : 0 < (2 - β) ^ 2 := sq_pos_of_pos (by linarith)
    nlinarith
  have hS_ge_β : β ≤ S := by
    dsimp only [S]
    have h1 : 1 ≤ Real.sqrt (a2 * b2) := by
      rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt hab1
    nlinarith
  have hσ_ge1 : 1 ≤ σ := by
    dsimp only [σ, ruizSigmaMax]
    change 1 ≤ (S + Real.sqrt (S ^ 2 + 4 * (1 - β))) / 2
    have h1 : 2 - β ≤ Real.sqrt (S ^ 2 + 4 * (1 - β)) := by
      have hsq : (2 - β) ^ 2 ≤ S ^ 2 + 4 * (1 - β) := by rw [hS_sq]; nlinarith
      calc 2 - β = Real.sqrt ((2 - β) ^ 2) := (Real.sqrt_sq (by linarith)).symm
        _ ≤ Real.sqrt (S ^ 2 + 4 * (1 - β)) := Real.sqrt_le_sqrt hsq
    linarith
  have hσ_sq : σ ^ 2 = (2 - 2 * β + S ^ 2 + S * Real.sqrt (S ^ 2 + 4 * (1 - β))) / 2 := by
    dsimp only [σ, ruizSigmaMax]
    change ((S + Real.sqrt (S ^ 2 + 4 * (1 - β))) / 2) ^ 2 = _
    have hsq := Real.sq_sqrt (le_of_lt hdisc_pos)
    nlinarith
  have hp_root : ruizCharPoly β a2 b2 (σ ^ 2) = 0 := by
    unfold ruizCharPoly
    rw [hσ_sq]
    have hsq := Real.sq_sqrt (le_of_lt hdisc_pos)
    have hS_eq : β ^ 2 * a2 * b2 = S ^ 2 := by rw [mul_assoc, ← hS_sq]
    rw [hS_eq]
    nlinarith
  have heig_iff : 1 < a2 * b2 ↔ ¬ ∃ c : ℝ, ∀ i : Fin d, diagD i * k i = c * k i := by
    constructor
    · rintro hlt ⟨c, hc⟩
      have hc_pos : 0 < c := by
        have hv_eq : v = c • k := funext hc
        have hb2_c : b2 = c ^ 2 := by
          dsimp only [b2]; rw [hv_eq, dotProduct_smul, smul_dotProduct, smul_eq_mul, hk]; ring
        have hdot_vk : dotProduct v k = c := by
          rw [hv_eq, smul_dotProduct, smul_eq_mul, hk, mul_one]
        have hdot_pos : 0 < dotProduct v k := by
          have : dotProduct v k = ∑ i : Fin d, diagD i * (k i) ^ 2 := by
            unfold dotProduct; refine Finset.sum_congr rfl fun i _ => ?_; dsimp only [v]; ring
          rw [this]
          have hk_ne : k ≠ 0 := fun hz => by rw [hz] at hk; simp at hk
          obtain ⟨i0, hi0⟩ : ∃ i0 : Fin d, k i0 ≠ 0 := Function.ne_iff.mp hk_ne
          have hterm : 0 < diagD i0 * (k i0) ^ 2 := mul_pos (hdiag i0) (sq_pos_of_ne_zero hi0)
          exact lt_of_lt_of_le hterm (Finset.single_le_sum
            (fun i _ => mul_nonneg (le_of_lt (hdiag i)) (sq_nonneg _)) (Finset.mem_univ i0))
        linarith
      have hu_eq : u = c⁻¹ • k := by
        ext i; dsimp only [u, Pi.smul_apply, smul_eq_mul]
        have hi := hc i
        by_cases hki : k i = 0
        · simp [hki]
        · have hdi : diagD i = c := mul_right_cancel₀ hki hi
          rw [hdi]; ring
      have hv_eq : v = c • k := funext hc
      have ha2_eq : a2 = c⁻¹ ^ 2 := by
        dsimp only [a2]; rw [hu_eq, dotProduct_smul, smul_dotProduct, smul_eq_mul, hk]; ring
      have hb2_eq : b2 = c ^ 2 := by
        dsimp only [b2]; rw [hv_eq, dotProduct_smul, smul_dotProduct, smul_eq_mul, hk]; ring
      rw [ha2_eq, hb2_eq] at hlt
      have h1 : c⁻¹ ^ 2 * c ^ 2 = 1 := by field_simp [ne_of_gt hc_pos]
      linarith
    · intro hneig
      rcases lt_or_eq_of_le hab1 with hlt | heq
      · exact hlt
      · exfalso; apply hneig
        -- When a2 * b2 = 1, u - (1/b2) v has zero norm, so u = (1/b2) v => diagD i * k i = √b2 * k i!
        have hzero : dotProduct (u - (1 / b2) • v) (u - (1 / b2) • v) = 0 := by
          rw [dotProduct_sub_smul_self u v (1 / b2), huv]
          change a2 - 2 * (1 / b2) * 1 + (1 / b2) ^ 2 * b2 = 0
          field_simp [ne_of_gt hb2_pos]
          linarith
        have huv_eq : u = (1 / b2) • v := sub_eq_zero.mp ((dotProduct_self_eq_zero_iff _).mp hzero)
        exact ⟨Real.sqrt b2, fun i =>
          diagD_mul_eq_sqrt_of_collinear k diagD b2 hb2_pos hdiag huv_eq i⟩
  have hgt1 : 1 < a2 * b2 → 1 < σ := by
    intro hlt
    dsimp only [σ, ruizSigmaMax]
    change 1 < (S + Real.sqrt (S ^ 2 + 4 * (1 - β))) / 2
    have hS_gt : β < S := by
      dsimp only [S]
      have h1 : 1 < Real.sqrt (a2 * b2) := by
        rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt zero_le_one hlt
      nlinarith
    have h2 : 2 - β < Real.sqrt (S ^ 2 + 4 * (1 - β)) := by
      have hsq : (2 - β) ^ 2 < S ^ 2 + 4 * (1 - β) := by rw [hS_sq]; nlinarith
      calc 2 - β = Real.sqrt ((2 - β) ^ 2) := (Real.sqrt_sq (by linarith)).symm
        _ < Real.sqrt (S ^ 2 + 4 * (1 - β)) := Real.sqrt_lt_sqrt (sq_nonneg _) hsq
    linarith
  have hupper : ∀ x : Fin d → ℝ,
      dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) ≤ σ ^ 2 * dotProduct x x := by
    intro x
    rcases lt_or_eq_of_le hab1 with hlt | heq
    · exact (ruiz_non_eigenvector_bound_and_attainment u v β σ huv hb2_pos hlt (hgt1 hlt) hp_root).1 x
    · have hzero : dotProduct (u - (1 / b2) • v) (u - (1 / b2) • v) = 0 := by
        rw [dotProduct_sub_smul_self u v (1 / b2), huv]
        change a2 - 2 * (1 / b2) * 1 + (1 / b2) ^ 2 * b2 = 0
        field_simp [ne_of_gt hb2_pos]; linarith
      have huv_eq : u = (1 / b2) • v := sub_eq_zero.mp ((dotProduct_self_eq_zero_iff _).mp hzero)
      have hPt_P : P_tilde = P := by
        ext i j
        dsimp only [P_tilde, P]
        simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
        have hdi : diagD i * k i = Real.sqrt b2 * k i :=
          diagD_mul_eq_sqrt_of_collinear k diagD b2 hb2_pos hdiag huv_eq i
        have hdj : diagD j * k j = Real.sqrt b2 * k j :=
          diagD_mul_eq_sqrt_of_collinear k diagD b2 hb2_pos hdiag huv_eq j
        have huv_ij : (k i / diagD i) * (diagD j * k j) = k i * k j := by
          rw [hdj]
          have : k i / diagD i = k i / Real.sqrt b2 := by
            by_cases hki : k i = 0
            · simp [hki]
            · have : diagD i = Real.sqrt b2 := mul_right_cancel₀ hki hdi
              rw [this]
          rw [this]
          field_simp [ne_of_gt (Real.sqrt_pos.mpr hb2_pos)]
        dsimp only [u, v]
        rw [huv_ij]
      rw [hPt_P]
      have hσ2_ge1 : 1 ≤ σ ^ 2 := by nlinarith
      calc dotProduct (P *ᵥ x) (P *ᵥ x) ≤ dotProduct x x := hP_contr x
        _ ≤ σ ^ 2 * dotProduct x x := by nlinarith [dotProduct_self_nonneg x]
  refine ⟨hPt_eq, huv, hab1, hP_contr, hp1, hp1_le, hp_root, hσ_ge1, heig_iff, hgt1, hupper, ?_⟩
  intro hcase
  rcases lt_or_eq_of_le hab1 with hlt | heq
  · exact (ruiz_non_eigenvector_bound_and_attainment u v β σ huv hb2_pos hlt (hgt1 hlt) hp_root).2
  · -- Eigenvector case with 2 ≤ d: σ = 1, pick any nonzero x ⊥ v!
    have hd2 : 2 ≤ d := hcase.elim (fun h1 => by linarith) id
    have hσ_eq1 : σ = 1 := by
      dsimp only [σ, ruizSigmaMax]
      have hS1 : β * Real.sqrt (a2 * b2) = β := by rw [← heq, Real.sqrt_one, mul_one]
      rw [hS1]
      have hsq : β ^ 2 + 4 * (1 - β) = (2 - β) ^ 2 := by ring
      rw [hsq, Real.sqrt_sq (by linarith)]; ring
    -- Build nonzero x orthogonal to v using coordinates 0 and 1 (since 2 ≤ d)
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, by omega⟩
    have hi01 : i0 ≠ i1 := by
      intro h; have hval := congrArg Fin.val h; dsimp only [i0, i1] at hval; omega
    let x : Fin d → ℝ :=
      if v i0 = 0 ∧ v i1 = 0 then
        fun i => if i = i0 then 1 else 0
      else
        fun i => if i = i0 then v i1 else if i = i1 then -(v i0) else 0
    have hvx : dotProduct v x = 0 := by
      unfold dotProduct; dsimp only [x]
      split_ifs with h00
      · rw [Finset.sum_eq_single i0]
        · simp [h00.1]
        · intro j _ hj; simp [hj]
        · intro h; exact absurd (Finset.mem_univ i0) h
      · have hterm : ∀ j : Fin d, v j * (if j = i0 then v i1 else if j = i1 then -v i0 else 0) =
            (if j = i0 then v i0 * v i1 else 0) + (if j = i1 then -(v i1 * v i0) else 0) := by
          intro j
          by_cases h0 : j = i0
          · subst h0; simp [hi01]
          · by_cases h1 : j = i1
            · subst h1; simp [hi01.symm]
            · simp [h0, h1]
        simp_rw [hterm, Finset.sum_add_distrib]
        simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        ring
    have hx_ne : x ≠ 0 := by
      intro hz
      dsimp only [x] at hz
      split_ifs at hz with h00
      · have := congrFun hz i0; simp at this
      · have h0 := congrFun hz i0
        have h1 := congrFun hz i1
        simp only [↓reduceIte, hi01.symm, Pi.zero_apply] at h0 h1
        exact h00 ⟨by linarith, h0⟩
    have hPtx : P_tilde *ᵥ x = x := by
      dsimp only [P_tilde]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec_eq,
        hvx, zero_smul, smul_zero, sub_zero]
    refine ⟨x, hx_ne, ?_⟩
    rw [hPtx, hσ_eq1, one_pow, one_mul]

theorem thm_u4_1_gdn_rank2_commutator_norm {d : ℕ}
    (g1 g2 β1 β2 : ℝ) (k1 k2 : Fin d → ℝ)
    (hg1 : 0 ≤ g1) (hg2 : 0 ≤ g2) (hβ1 : 0 ≤ β1) (hβ2 : 0 ≤ β2)
    (hk1 : k1 ≠ 0) (hk2 : k2 ≠ 0) :
    let A1 := gdnOp g1 β1 k1
    let A2 := gdnOp g2 β2 k2
    let C := A1 * A2 - A2 * A1
    let n1sq := dotProduct k1 k1
    let n2sq := dotProduct k2 k2
    let ip := dotProduct k1 k2
    let σ := g1 * g2 * β1 * β2 * |ip| * Real.sqrt (n1sq * n2sq - ip ^ 2)
    C = (g1 * g2 * β1 * β2 * ip) • (Matrix.vecMulVec k1 k2 - Matrix.vecMulVec k2 k1) ∧
    (∀ θ : ℝ, Real.cos θ = ip / Real.sqrt (n1sq * n2sq) →
      σ = (1 / 2 : ℝ) * g1 * g2 * β1 * β2 * n1sq * n2sq * |Real.sin (2 * θ)|) ∧
    (∀ x : Fin d → ℝ, dotProduct (C *ᵥ x) (C *ᵥ x) ≤ σ ^ 2 * dotProduct x x) ∧
    (∃ x : Fin d → ℝ, x ≠ 0 ∧ dotProduct (C *ᵥ x) (C *ᵥ x) = σ ^ 2 * dotProduct x x) ∧
    matFrobSqR C = 2 * σ ^ 2 ∧
    (0 < g1 * g2 * β1 * β2 → (σ = 0 ↔ (ip = 0 ∨ ip ^ 2 = n1sq * n2sq))) := by
  intro A1 A2 C n1sq n2sq ip σ
  have _ := hg1; have _ := hg2; have _ := hβ1; have _ := hβ2
  have hn1_pos : 0 < n1sq := dotProduct_self_pos_of_ne_zero hk1
  have hn2_pos : 0 < n2sq := dotProduct_self_pos_of_ne_zero hk2
  have hcs : ip ^ 2 ≤ n1sq * n2sq := dotProduct_cauchy_schwarz k1 k2
  have hdet_nn : 0 ≤ n1sq * n2sq - ip ^ 2 := by linarith
  have hC_eq : C = (g1 * g2 * β1 * β2 * ip) • (Matrix.vecMulVec k1 k2 - Matrix.vecMulVec k2 k1) := by
    dsimp only [C, A1, A2, gdnOp]
    simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.sub_mul, Matrix.mul_sub,
      Matrix.one_mul, Matrix.mul_one, vecMulVec_mul_vecMulVec_eq, dotProduct_comm k2 k1]
    ext i j
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
    ring
  have hσ_sq : σ ^ 2 = (g1 * g2 * β1 * β2 * ip) ^ 2 * (n1sq * n2sq - ip ^ 2) := by
    dsimp only [σ]
    rw [mul_pow, mul_pow, sq_abs, Real.sq_sqrt hdet_nn]
    ring
  let M : Matrix (Fin d) (Fin d) ℝ := Matrix.vecMulVec k1 k2 - Matrix.vecMulVec k2 k1
  have hMx : ∀ x : Fin d → ℝ, M *ᵥ x = (dotProduct k2 x) • k1 - (dotProduct k1 x) • k2 := by
    intro x; dsimp only [M]
    rw [Matrix.sub_mulVec, vecMulVec_mulVec_eq, vecMulVec_mulVec_eq]
  have hMx_norm : ∀ x : Fin d → ℝ,
      dotProduct (M *ᵥ x) (M *ᵥ x) ≤ (n1sq * n2sq - ip ^ 2) * dotProduct x x := by
    intro x
    -- Orthogonal decomposition: w := k2 - (ip / n1sq) • k1 (w ⊥ k1, ‖w‖² = (n1sq*n2sq - ip²)/n1sq)
    let w : Fin d → ℝ := k2 - (ip / n1sq) • k1
    have hwk1 : dotProduct k1 w = 0 := by
      dsimp only [w]
      simp only [dotProduct_sub, dotProduct_smul, smul_eq_mul]
      change ip - (ip / n1sq) * n1sq = 0
      field_simp [ne_of_gt hn1_pos]; ring
    have hw_norm : dotProduct w w = (n1sq * n2sq - ip ^ 2) / n1sq := by
      dsimp only [w]
      rw [dotProduct_sub_smul_self k2 k1 (ip / n1sq), dotProduct_comm k2 k1]
      have h1 : dotProduct k1 k1 = n1sq := rfl
      have h2 : dotProduct k2 k2 = n2sq := rfl
      have h12 : dotProduct k1 k2 = ip := rfl
      rw [h1, h2, h12]
      field_simp [ne_of_gt hn1_pos]; ring
    have hMx_w : M *ᵥ x = (dotProduct w x) • k1 - (dotProduct k1 x) • w := by
      rw [hMx x]
      have hk2x : dotProduct k2 x = (ip / n1sq) * dotProduct k1 x + dotProduct w x := by
        dsimp only [w]
        simp only [sub_dotProduct, smul_dotProduct, smul_eq_mul]; ring
      rw [hk2x]
      ext i; dsimp only [w, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
    have hnorm_eq : dotProduct (M *ᵥ x) (M *ᵥ x) =
        (dotProduct w x) ^ 2 * n1sq + (dotProduct k1 x) ^ 2 * dotProduct w w := by
      rw [hMx_w, dotProduct_sub_expand, hwk1]; ring
    rw [hnorm_eq]
    by_cases hw0 : w = 0
    · rw [hw0]
      have hdet0 : n1sq * n2sq - ip ^ 2 = 0 := by
        have h0 : dotProduct w w = 0 := by rw [hw0]; simp
        rw [hw_norm] at h0
        exact (div_eq_zero_iff.mp h0).resolve_right (ne_of_gt hn1_pos)
      rw [hdet0, zero_mul]; simp
    · have hw_pos : 0 < dotProduct w w := dotProduct_self_pos_of_ne_zero hw0
      -- Bessel inequality on orthogonal pair (k1, w):
      -- 0 ≤ ‖x - (k1·x / n1sq) k1 - (w·x / ‖w‖²) w‖²
      let z : Fin d → ℝ := x - (dotProduct k1 x / n1sq) • k1 - (dotProduct w x / dotProduct w w) • w
      have hz_nn : 0 ≤ dotProduct z z := dotProduct_self_nonneg z
      have hz_exp : dotProduct z z =
          dotProduct x x - (dotProduct k1 x) ^ 2 / n1sq - (dotProduct w x) ^ 2 / dotProduct w w := by
        dsimp only [z]
        simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
          hwk1, dotProduct_comm w k1, dotProduct_comm x k1, dotProduct_comm x w]
        have h1 : dotProduct k1 k1 = n1sq := rfl
        rw [h1]
        field_simp [ne_of_gt hn1_pos, ne_of_gt hw_pos]
        ring
      have hbessel : (dotProduct k1 x) ^ 2 / n1sq + (dotProduct w x) ^ 2 / dotProduct w w ≤
          dotProduct x x := by linarith
      have hmul := mul_le_mul_of_nonneg_left hbessel (le_of_lt (mul_pos hn1_pos hw_pos))
      have hLHS_eq : (n1sq * dotProduct w w) *
          ((dotProduct k1 x) ^ 2 / n1sq + (dotProduct w x) ^ 2 / dotProduct w w) =
          (dotProduct w x) ^ 2 * n1sq + (dotProduct k1 x) ^ 2 * dotProduct w w := by
        field_simp [ne_of_gt hn1_pos, ne_of_gt hw_pos]; ring
      have hRHS_eq : n1sq * dotProduct w w = n1sq * n2sq - ip ^ 2 := by
        rw [hw_norm]; field_simp [ne_of_gt hn1_pos]
      rw [hLHS_eq, hRHS_eq] at hmul
      exact hmul
  refine ⟨hC_eq, ?_, ?_, ?_, ?_, ?_⟩
  · -- Trigonometric form: ½ g1 g2 β1 β2 n1sq n2sq |sin(2θ)|
    intro θ hcos
    have hprod_pos : 0 < n1sq * n2sq := mul_pos hn1_pos hn2_pos
    have hsqrt_pos : 0 < Real.sqrt (n1sq * n2sq) := Real.sqrt_pos.mpr hprod_pos
    have hsin_sq : Real.sin θ ^ 2 = (n1sq * n2sq - ip ^ 2) / (n1sq * n2sq) := by
      have h1 := Real.sin_sq_add_cos_sq θ
      rw [hcos, div_pow, Real.sq_sqrt (le_of_lt hprod_pos)] at h1
      field_simp [ne_of_gt hprod_pos] at h1 ⊢
      linarith
    have hsin_abs : |Real.sin θ| = Real.sqrt (n1sq * n2sq - ip ^ 2) / Real.sqrt (n1sq * n2sq) := by
      rw [← Real.sqrt_sq_eq_abs, hsin_sq, Real.sqrt_div hdet_nn]
    rw [Real.sin_two_mul, abs_mul, abs_mul, abs_of_pos (show (0 : ℝ) < 2 by norm_num),
      hsin_abs, hcos, abs_div, abs_of_pos hsqrt_pos]
    dsimp only [σ]
    have hsq : Real.sqrt (n1sq * n2sq) * Real.sqrt (n1sq * n2sq) = n1sq * n2sq :=
      Real.mul_self_sqrt (le_of_lt hprod_pos)
    field_simp [ne_of_gt hsqrt_pos]
    rw [show Real.sqrt (n1sq * n2sq) ^ 2 = n1sq * n2sq from Real.sq_sqrt (le_of_lt hprod_pos)]
    ring
  · intro x
    have hC_M : C = (g1 * g2 * β1 * β2 * ip) • M := hC_eq
    rw [hC_M, Matrix.smul_mulVec, dotProduct_smul, smul_dotProduct, hσ_sq]
    simp only [smul_eq_mul]
    have h1 : (g1 * g2 * β1 * β2 * ip) * ((g1 * g2 * β1 * β2 * ip) * dotProduct (M *ᵥ x) (M *ᵥ x)) =
        (g1 * g2 * β1 * β2 * ip) ^ 2 * dotProduct (M *ᵥ x) (M *ᵥ x) := by ring
    rw [h1]
    have hle := mul_le_mul_of_nonneg_left (hMx_norm x) (sq_nonneg (g1 * g2 * β1 * β2 * ip))
    linarith
  · -- Attained at x = k1 ≠ 0!
    refine ⟨k1, hk1, ?_⟩
    have hC_M : C = (g1 * g2 * β1 * β2 * ip) • M := hC_eq
    rw [hC_M, Matrix.smul_mulVec, dotProduct_smul, smul_dotProduct, hσ_sq, hMx k1]
    simp only [smul_eq_mul]
    have hnorm_k1 : dotProduct (dotProduct k2 k1 • k1 - dotProduct k1 k1 • k2)
        (dotProduct k2 k1 • k1 - dotProduct k1 k1 • k2) = (n1sq * n2sq - ip ^ 2) * n1sq := by
      rw [dotProduct_sub_expand, dotProduct_comm k2 k1]
      change ip ^ 2 * n1sq - 2 * ip * n1sq * ip + n1sq ^ 2 * n2sq = _
      ring
    rw [hnorm_k1]; ring
  · -- Frobenius norm: ‖C‖_F² = 2 σ²
    have hC_M : C = (g1 * g2 * β1 * β2 * ip) • M := hC_eq
    rw [hC_M, hσ_sq]
    have hfrob_smul : ∀ (c : ℝ) (A : Matrix (Fin d) (Fin d) ℝ),
        matFrobSqR (c • A) = c ^ 2 * matFrobSqR A := by
      intro c A; unfold matFrobSqR
      simp_rw [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]
    rw [hfrob_smul]
    have hfrob_M : matFrobSqR M = 2 * (n1sq * n2sq - ip ^ 2) := by
      unfold matFrobSqR
      simp only [M, Matrix.sub_apply, Matrix.vecMulVec_apply]
      have hexp : ∀ i j : Fin d, (k1 i * k2 j - k2 i * k1 j) ^ 2 =
          (k1 i * k1 i) * (k2 j * k2 j) - 2 * ((k1 i * k2 i) * (k1 j * k2 j)) +
          (k2 i * k2 i) * (k1 j * k1 j) := fun i j => by ring
      simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.sum_mul]
      have h1 : ∑ i : Fin d, k1 i * k1 i = n1sq := rfl
      have h2 : ∑ i : Fin d, k2 i * k2 i = n2sq := rfl
      have h12 : ∑ i : Fin d, k1 i * k2 i = ip := rfl
      rw [h1, h2, h12]; ring
    rw [hfrob_M]; ring
  · intro hcoef
    dsimp only [σ]
    have hmul0 : g1 * g2 * β1 * β2 * |ip| * Real.sqrt (n1sq * n2sq - ip ^ 2) = 0 ↔
        |ip| = 0 ∨ Real.sqrt (n1sq * n2sq - ip ^ 2) = 0 := by
      rw [mul_eq_zero, mul_eq_zero]
      have hne : g1 * g2 * β1 * β2 ≠ 0 := ne_of_gt hcoef
      tauto
    rw [hmul0, abs_eq_zero, Real.sqrt_eq_zero hdet_nn, sub_eq_zero]
    constructor <;> rintro (h | h)
    · exact Or.inl h
    · exact Or.inr h.symm
    · exact Or.inl h
    · exact Or.inr h.symm

/-! ### Group 8 (`U6.3(1)`) Proof -/

theorem thm_u6_3_proud_woodbury_anchor_drift {n D m : ℕ} (hn : 1 ≤ n)
    (X0 : Matrix (Fin n) (Fin D) ℝ) (ρ : ℝ) (hρ : 0 < ρ)
    (P : Matrix (Fin D) (Fin D) ℝ) (hPsym : Pᵀ = P)
    (hPsq : P * P = ((1 / (n : ℝ)) • (X0ᵀ * X0) + ρ • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹) :
    let C : Matrix (Fin D) (Fin D) ℝ := (1 / (n : ℝ)) • (X0ᵀ * X0)
    (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)).PosDef ∧
    (((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ).PosDef ∧
    (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹ =
      ρ⁻¹ • ((1 : Matrix (Fin D) (Fin D) ℝ) -
        X0ᵀ * (((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ)⁻¹ * X0) ∧
    IsUnit P ∧
    Pᵀ * (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)) * P = 1 ∧
    (P⁻¹)ᵀ * P⁻¹ = C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ) ∧
    (∀ ΔW : Matrix (Fin m) (Fin D) ℝ,
      (1 / (n : ℝ)) * matFrobSqR (ΔW * X0ᵀ) =
        matFrobSqR (ΔW * P⁻¹) - ρ * matFrobSqR ΔW) ∧
    (∃ L : Matrix (Fin D) (Fin D) ℝ,
      IsLowerTri L ∧ (∀ i : Fin D, 0 < L i i) ∧
      IsUnit L ∧ Lᵀ * L = (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹ ∧
      L⁻¹ * (L⁻¹)ᵀ = C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ) ∧
      (∀ ΔW : Matrix (Fin m) (Fin D) ℝ,
        (1 / (n : ℝ)) * matFrobSqR (ΔW * X0ᵀ) =
          matFrobSqR (ΔW * L⁻¹) - ρ * matFrobSqR ΔW)) := by
  intro C
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
  have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
  have hρ_ne : ρ ≠ 0 := ne_of_gt hρ
  have hC_psd : C.PosSemidef := by
    have hX : (X0ᵀ * X0).PosSemidef := by
      simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
        Matrix.posSemidef_conjTranspose_mul_self X0
    exact hX.smul (div_nonneg zero_le_one (le_of_lt hn_pos))
  have hA_pd : (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)).PosDef :=
    Matrix.PosDef.posSemidef_add hC_psd (Matrix.PosDef.one.smul hρ)
  have hB_pd : (((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ).PosDef := by
    have hXX : (X0 * X0ᵀ).PosSemidef := by
      simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
        Matrix.posSemidef_self_mul_conjTranspose X0
    exact (Matrix.PosDef.one.smul (mul_pos hn_pos hρ)).add_posSemidef hXX
  have hA_unit : IsUnit (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)) := hA_pd.isUnit
  have hB_unit : IsUnit (((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ) := hB_pd.isUnit
  -- Exact Woodbury Identity: verify (C + ρ I) * W = 1 directly!
  let A : Matrix (Fin D) (Fin D) ℝ := C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)
  let B : Matrix (Fin n) (Fin n) ℝ := ((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ
  let W : Matrix (Fin D) (Fin D) ℝ := ρ⁻¹ • ((1 : Matrix (Fin D) (Fin D) ℝ) - X0ᵀ * B⁻¹ * X0)
  have hA_det : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp hA_unit
  have hB_det : IsUnit B.det := (Matrix.isUnit_iff_isUnit_det B).mp hB_unit
  have hAW : A * W = 1 := by
    have hBB : B * B⁻¹ = 1 := Matrix.mul_nonsing_inv B hB_det
    have h1 : A * ((1 : Matrix (Fin D) (Fin D) ℝ) - X0ᵀ * B⁻¹ * X0) =
        ρ • (1 : Matrix (Fin D) (Fin D) ℝ) := by
      have hfactor : (1 / (n : ℝ)) • (X0ᵀ * X0) * (X0ᵀ * B⁻¹ * X0) +
          ρ • (1 : Matrix (Fin D) (Fin D) ℝ) * (X0ᵀ * B⁻¹ * X0) =
          (1 / (n : ℝ)) • (X0ᵀ * (B * B⁻¹) * X0) := by
        dsimp only [B]
        simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
          Matrix.one_mul, Matrix.mul_assoc]
        ext i j
        simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
        field_simp [hn_ne]; ring
      dsimp only [A, C]
      calc ((1 / (n : ℝ)) • (X0ᵀ * X0) + ρ • 1) * (1 - X0ᵀ * B⁻¹ * X0)
          = (1 / (n : ℝ)) • (X0ᵀ * X0) + ρ • 1 -
            ((1 / (n : ℝ)) • (X0ᵀ * X0) * (X0ᵀ * B⁻¹ * X0) + ρ • 1 * (X0ᵀ * B⁻¹ * X0)) := by
              simp only [Matrix.mul_sub, Matrix.add_mul, Matrix.mul_one]
        _ = (1 / (n : ℝ)) • (X0ᵀ * X0) + ρ • 1 - (1 / (n : ℝ)) • (X0ᵀ * (B * B⁻¹) * X0) := by
              rw [hfactor]
        _ = (1 / (n : ℝ)) • (X0ᵀ * X0) + ρ • 1 - (1 / (n : ℝ)) • (X0ᵀ * X0) := by
              rw [hBB, Matrix.mul_one]
        _ = ρ • 1 := by abel
    dsimp only [W]
    rw [Matrix.mul_smul, h1, smul_smul, inv_mul_cancel₀ hρ_ne, one_smul]
  have hWoodbury : A⁻¹ = W := by
    have hAA : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hA_det
    calc A⁻¹ = A⁻¹ * 1 := (Matrix.mul_one _).symm
      _ = A⁻¹ * (A * W) := by rw [hAW]
      _ = (A⁻¹ * A) * W := (Matrix.mul_assoc _ _ _).symm
      _ = W := by rw [hAA, Matrix.one_mul]
  -- Algebraic whitener properties from Pᵀ = P and P * P = A⁻¹
  have hAinv_unit : IsUnit A⁻¹ := hA_pd.inv.isUnit
  have hP_unit : IsUnit P := by
    rw [Matrix.isUnit_iff_isUnit_det] at hAinv_unit ⊢
    have hdet : P.det * P.det = A⁻¹.det := by
      rw [← Matrix.det_mul, hPsq]
    rw [isUnit_iff_ne_zero] at hAinv_unit ⊢
    intro hz; rw [hz, zero_mul] at hdet; exact hAinv_unit hdet.symm
  have hP_det : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP_unit
  have hP_iso : Pᵀ * A * P = 1 := by
    have hPA_comm : P * A = A * P := by
      -- Since P * P = A⁻¹, P * A⁻¹ = P * (P * P) = (P * P) * P = A⁻¹ * P
      have hP_Ainv : P * A⁻¹ = A⁻¹ * P := by
        calc P * A⁻¹ = P * (P * P) := by rw [← hPsq]
          _ = (P * P) * P := (Matrix.mul_assoc _ _ _).symm
          _ = A⁻¹ * P := by rw [hPsq]
      have hAA1 : A * A⁻¹ = 1 := Matrix.mul_nonsing_inv A hA_det
      have hAA2 : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hA_det
      calc P * A = 1 * (P * A) := (Matrix.one_mul _).symm
        _ = (A * A⁻¹) * (P * A) := by rw [hAA1]
        _ = A * ((A⁻¹ * P) * A) := by simp only [Matrix.mul_assoc]
        _ = A * ((P * A⁻¹) * A) := by rw [← hP_Ainv]
        _ = A * (P * (A⁻¹ * A)) := by simp only [Matrix.mul_assoc]
        _ = A * P := by rw [hAA2, Matrix.mul_one]
    rw [hPsym, Matrix.mul_assoc, ← hPA_comm, ← Matrix.mul_assoc, hPsq]
    exact Matrix.nonsing_inv_mul A hA_det
  have hPinv_sq : (P⁻¹)ᵀ * P⁻¹ = A := by
    have hPinvT : (P⁻¹)ᵀ = P⁻¹ := by
      rw [Matrix.transpose_nonsing_inv, hPsym]
    rw [hPinvT]
    have hPinvP : P⁻¹ * P = 1 := Matrix.nonsing_inv_mul P hP_det
    have hmul : (P⁻¹ * P⁻¹) * A⁻¹ = 1 := by
      rw [← hPsq]
      calc P⁻¹ * P⁻¹ * (P * P) = P⁻¹ * ((P⁻¹ * P) * P) := by simp only [Matrix.mul_assoc]
        _ = 1 := by rw [hPinvP, Matrix.one_mul, hPinvP]
    have hAA : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hA_det
    calc P⁻¹ * P⁻¹ = (P⁻¹ * P⁻¹) * 1 := (Matrix.mul_one _).symm
      _ = (P⁻¹ * P⁻¹) * (A⁻¹ * A) := by rw [hAA]
      _ = ((P⁻¹ * P⁻¹) * A⁻¹) * A := (Matrix.mul_assoc _ _ _).symm
      _ = A := by rw [hmul, Matrix.one_mul]
  have hdrift_of : ∀ Q : Matrix (Fin D) (Fin D) ℝ, Q * Qᵀ = A →
      ∀ ΔW : Matrix (Fin m) (Fin D) ℝ,
        (1 / (n : ℝ)) * matFrobSqR (ΔW * X0ᵀ) =
          matFrobSqR (ΔW * Q) - ρ * matFrobSqR ΔW := by
    intro Q hQ ΔW
    rw [matFrobSqR_eq_trace_mul_transpose (ΔW * X0ᵀ),
        matFrobSqR_eq_trace_mul_transpose (ΔW * Q),
        matFrobSqR_eq_trace_mul_transpose ΔW]
    have h1 : ΔW * Q * (ΔW * Q)ᵀ = ΔW * A * ΔWᵀ := by
      rw [Matrix.transpose_mul, ← Matrix.mul_assoc, Matrix.mul_assoc ΔW, hQ, Matrix.mul_assoc]
    have h2 : ΔW * A * ΔWᵀ = (1 / (n : ℝ)) • (ΔW * X0ᵀ * (ΔW * X0ᵀ)ᵀ) + ρ • (ΔW * ΔWᵀ) := by
      dsimp only [A, C]
      rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
        Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.transpose_mul, Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    rw [h1, h2, Matrix.trace_add, Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul]
    ring
  refine ⟨hA_pd, hB_pd, hWoodbury, hP_unit, hP_iso, hPinv_sq, ?_, ?_⟩
  · have hPinvT : (P⁻¹)ᵀ = P⁻¹ := by
      rw [Matrix.transpose_nonsing_inv, hPsym]
    have hPinv_mul_T : P⁻¹ * (P⁻¹)ᵀ = A := by
      rw [hPinvT]; simpa [hPinvT] using hPinv_sq
    exact hdrift_of P⁻¹ hPinv_mul_T
  · -- Unconditional lower-triangular Cholesky whitener corollary via `thm_u2_2_reverse_cholesky_block_schur`
    obtain ⟨L, hL_tri, hL_diag, hL_fac⟩ := thm_u2_2_reverse_cholesky_block_schur.{0, 0, 0}.2 A⁻¹ hA_pd.inv
    have hL_unit : IsUnit L := by
      rw [Matrix.isUnit_iff_isUnit_det] at hAinv_unit ⊢
      have hdet : L.det * L.det = A⁻¹.det := by
        calc L.det * L.det = Lᵀ.det * L.det := by rw [Matrix.det_transpose]
          _ = (Lᵀ * L).det := (Matrix.det_mul Lᵀ L).symm
          _ = A⁻¹.det := by rw [hL_fac]
      rw [isUnit_iff_ne_zero] at hAinv_unit ⊢
      intro hz; rw [hz, zero_mul] at hdet; exact hAinv_unit hdet.symm
    have hL_det : IsUnit L.det := (Matrix.isUnit_iff_isUnit_det L).mp hL_unit
    have hLinv_mul : L⁻¹ * (L⁻¹)ᵀ = A := by
      have hLL : L⁻¹ * L = 1 := Matrix.nonsing_inv_mul L hL_det
      have hLT : (L⁻¹)ᵀ * Lᵀ = 1 := by
        rw [← Matrix.transpose_mul, Matrix.mul_nonsing_inv L hL_det, Matrix.transpose_one]
      have hmul : (L⁻¹ * (L⁻¹)ᵀ) * A⁻¹ = 1 := by
        rw [← hL_fac]
        calc L⁻¹ * (L⁻¹)ᵀ * (Lᵀ * L) = L⁻¹ * (((L⁻¹)ᵀ * Lᵀ) * L) := by simp only [Matrix.mul_assoc]
          _ = 1 := by rw [hLT, Matrix.one_mul, hLL]
      have hAA : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hA_det
      calc L⁻¹ * (L⁻¹)ᵀ = (L⁻¹ * (L⁻¹)ᵀ) * 1 := (Matrix.mul_one _).symm
        _ = (L⁻¹ * (L⁻¹)ᵀ) * (A⁻¹ * A) := by rw [hAA]
        _ = ((L⁻¹ * (L⁻¹)ᵀ) * A⁻¹) * A := (Matrix.mul_assoc _ _ _).symm
        _ = A := by rw [hmul, Matrix.one_mul]
    exact ⟨L, hL_tri, hL_diag, hL_unit, hL_fac, hLinv_mul, hdrift_of L⁻¹ hLinv_mul⟩
