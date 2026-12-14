/-
  D4LiuThmB.lean
  ==============
  Complete pure-kernel Lean 4.36 proof of Tianle Liu's Theorem B (`arXiv:2611.00100v2`):
    1. `volume_voronoiCell_eq_covolume`: exact Lebesgue measure `Vol(V_L(0)) = |det B|`.
    2. `liu_theorem_B_facet_lower_bound` (exact `D4LiuSpec` signature #6):
       For every `d ≥ 2` and full-rank `B : Matrix (Fin d) (Fin d) ℝ`,
       `liuFacetBound d (voronoiFacetCount B) ≤ latticeNSM d B`.
    3. `liu_theorem_B_universal_lower_bound` (exact `D4LiuSpec` signature #7):
       For every `d ≥ 2` and full-rank `B : Matrix (Fin d) (Fin d) ℝ`,
       `G_sphere d < G_liu_univ d ∧ G_liu_univ d ≤ latticeNSM d B`.

  Proof architecture (zero differential geometry on `S^(d-1)`):
    - Fundamental-domain equivalence (`IsAddFundamentalDomain.measure_eq`) between `V_L(0)`
      and the half-open parallelepiped `B([0, 1)^d)` gives `Vol(V_L(0)) = |det B|`.
    - Pairwise a.e.-disjoint Voronoi cones `C_v`, pyramids `P_v`, and unit-ball sectors
      `K_v = C_v ∩ B_d(0, 1)` partition `ℝ^d \ {0}`, `V_L(0) \ {0}`, and `B_d(0, 1) \ {0}`.
    - Strict Voronoi relevance implies `a_v(w) = 2/‖v‖ - 2⟪e_v, w⟫/‖w‖^2 > 0` for every
      `w ∈ S_rel \ {v}`, giving a continuous strictly positive radial function
      `ρ_v : S^(d-2) → (0, ∞)` on the compact unit sphere of `v⊥ ≃ ℝ^(d-1)`.
    - Orthogonal rotation + Fubini (`lintegral_prod`) + `HaarToSphere` polar coordinates on
      `ℝ^(d-1)` + 1D linear scaling `s = z * u` + 1D FTC express `Vol(P_v)`,
      `∫_{P_v} ‖x‖^2`, and `d · Vol(K_v)` as averages over `ω ∈ S^(d-2)` of
      `h_v^d V_d(ρ_v(ω))`, `d · h_v^(d+2) V_d(ρ_v(ω))^(1+2/d) g_d(Ω_v(ω))`, and `Ω_v(ω)`.
    - Young's inequality (`Real.geom_mean_le_arith_mean2_weighted`) + Ajjanagadde concavity
      (`psiExt_concaveOn_Ico`, `ConcaveOn.le_map_average`, `ConcaveOn.le_map_sum`) close
      `liu_theorem_B_facet_lower_bound`, and Minkowski's cap + `liuFacetBound_antitone` +
      `G_sphere_lt_G_liu_univ` close `liu_theorem_B_universal_lower_bound`.

  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
-/

import D4LiuDefs
import D4LiuMinkowski
import D4LiuAjjanagadde
import D4LiuW2M1Proofs
import Mathlib.MeasureTheory.Constructions.HaarToSphere
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
import Mathlib.MeasureTheory.Measure.Lebesgue.VolumeOfBalls
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.MeasureTheory.Group.FundamentalDomain
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.MeanInequalities
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open scoped BigOperators Matrix RealInnerProductSpace ENNReal NNReal Pointwise
open MeasureTheory Set Filter Topology

/-! ### 1. Exact Volume of the Voronoi Cell `Vol(V_L(0)) = |det B|` -/

/-- Additive subgroup of `EuclideanSpace ℝ (Fin d)` formed by `latticePoints B`. -/
def latticeSubgroup {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    AddSubgroup (EuclideanSpace ℝ (Fin d)) where
  carrier := latticePoints B
  zero_mem' := zero_mem_latticePoints B
  add_mem' := fun ha hb => add_mem_latticePoints B ha hb
  neg_mem' := fun ha => neg_mem_latticePoints B ha

private lemma latticeSubgroup_countable {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    Countable (latticeSubgroup B) := by
  have hu : IsUnit B.det := isUnit_iff_ne_zero.mpr hdet
  let f : latticeSubgroup B → (Fin d → ℤ) := fun v => Classical.choose v.2
  have hf : Function.Injective f := by
    intro v₁ v₂ hEq
    ext i
    have h1 := Classical.choose_spec v₁.2 i
    have h2 := Classical.choose_spec v₂.2 i
    change v₁.1 i = v₂.1 i
    rw [h1, h2]
    refine Finset.sum_congr rfl fun j _ => ?_
    congr 1
    exact congrArg (fun g => (g j : ℝ)) hEq
  exact hf.countable

private lemma isClosed_voronoiCell {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    IsClosed (voronoiCell B) := by
  have hEq : voronoiCell B = ⋂ v ∈ latticePoints B, { x : EuclideanSpace ℝ (Fin d) | ‖x‖ ≤ ‖x - v‖ } := by
    ext x; simp [voronoiCell]
  rw [hEq]
  refine isClosed_biInter fun v _ => ?_
  exact isClosed_le continuous_norm (continuous_norm.comp (continuous_id.sub continuous_const))

private lemma volume_inner_eq_zero {d : ℕ} {w : EuclideanSpace ℝ (Fin d)} (hw : w ≠ 0) (c : ℝ) :
    volume { x : EuclideanSpace ℝ (Fin d) | ⟪x, w⟫ = c } = 0 := by
  let H : Submodule ℝ (EuclideanSpace ℝ (Fin d)) :=
    LinearMap.ker (innerSL ℝ w).toLinearMap
  have hH_ne : H ≠ ⊤ := by
    intro htop
    have hw_mem : w ∈ H := htop.symm ▸ Submodule.mem_top
    have h0 : ⟪w, w⟫ = 0 := by simpa [H, innerSL_apply_apply] using hw_mem
    have hpos : 0 < ⟪w, w⟫ := real_inner_self_pos.mpr hw
    linarith
  have hH_vol : volume (H : Set (EuclideanSpace ℝ (Fin d))) = 0 :=
    Measure.addHaar_submodule volume H hH_ne
  let x₀ : EuclideanSpace ℝ (Fin d) := (c / ‖w‖ ^ 2) • w
  have hx₀ : ⟪x₀, w⟫ = c := by
    simp only [x₀, inner_smul_left, real_inner_self_eq_norm_sq, RCLike.conj_to_real]
    have hwn : ‖w‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hw)
    field_simp [hwn]
  have hset : { x : EuclideanSpace ℝ (Fin d) | ⟪x, w⟫ = c } = x₀ +ᵥ (H : Set (EuclideanSpace ℝ (Fin d))) := by
    ext x
    simp only [Set.mem_ofPred_eq, Set.mem_vadd_set, SetLike.mem_coe, H, LinearMap.mem_ker,
      ContinuousLinearMap.coe_coe, innerSL_apply_apply, vadd_eq_add]
    constructor
    · intro hx
      refine ⟨x - x₀, ?_, by abel⟩
      rw [real_inner_comm, inner_sub_left, hx, hx₀, sub_self]
    · rintro ⟨y, hy, rfl⟩
      rw [inner_add_left, hx₀, real_inner_comm w y, hy, add_zero]
  rw [hset, measure_vadd, hH_vol]

private lemma isAddFundamentalDomain_voronoiCell {d : ℕ}
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    IsAddFundamentalDomain (latticeSubgroup B) (voronoiCell B) volume := by
  refine IsAddFundamentalDomain.mk'' (isClosed_voronoiCell B).measurableSet.nullMeasurableSet ?_ ?_ ?_
  · refine Eventually.of_forall fun x => ?_
    obtain ⟨R, hR, hcov⟩ := lattice_covering_radius B hdet
    obtain ⟨w₀, hw₀L, hw₀d⟩ := hcov x
    have hfin := latticePoints_inter_ball_finite B hdet (‖x‖ + R)
    let F := hfin.toFinset
    have hw₀_mem : w₀ ∈ F := by
      rw [Set.Finite.mem_toFinset]
      refine ⟨hw₀L, ?_⟩
      have htri : ‖w₀‖ ≤ ‖x‖ + ‖x - w₀‖ := by
        calc ‖w₀‖ = ‖x - (x - w₀)‖ := by abel_nf
        _ ≤ ‖x‖ + ‖x - w₀‖ := norm_sub_le _ _
      linarith
    obtain ⟨w₁, hw₁F, hw₁min⟩ := F.exists_min_image (fun w => ‖x - w‖) ⟨w₀, hw₀_mem⟩
    have hw₁L : w₁ ∈ latticePoints B := (hfin.mem_toFinset.mp hw₁F).1
    have hw₁le : ‖x - w₁‖ ≤ R := le_trans (hw₁min w₀ hw₀_mem) hw₀d
    refine ⟨⟨-w₁, neg_mem_latticePoints B hw₁L⟩, ?_⟩
    change (-w₁) + x ∈ voronoiCell B
    intro v hv
    have hvL : w₁ + v ∈ latticePoints B := add_mem_latticePoints B hw₁L hv
    have hadd : (-w₁) + x = x - w₁ := by abel
    have hsub : x - w₁ - v = x - (w₁ + v) := by abel
    rw [hadd, hsub]
    by_cases hball : ‖w₁ + v‖ ≤ ‖x‖ + R
    · have hmem : w₁ + v ∈ F := hfin.mem_toFinset.mpr ⟨hvL, hball⟩
      exact hw₁min (w₁ + v) hmem
    · push_neg at hball
      have htri : ‖w₁ + v‖ ≤ ‖x‖ + ‖x - (w₁ + v)‖ := by
        calc ‖w₁ + v‖ = ‖x - (x - (w₁ + v))‖ := by abel_nf
        _ ≤ ‖x‖ + ‖x - (w₁ + v)‖ := norm_sub_le _ _
      linarith
  · intro g hg
    have hg0 : (g : EuclideanSpace ℝ (Fin d)) ≠ 0 := by
      intro h; apply hg; exact Subtype.ext h
    have hsub : (g +ᵥ voronoiCell B) ∩ voronoiCell B ⊆
        { x : EuclideanSpace ℝ (Fin d) | ⟪x, (g : EuclideanSpace ℝ (Fin d))⟫ = ‖(g : EuclideanSpace ℝ (Fin d))‖ ^ 2 / 2 } := by
      rintro x ⟨hxg, hxV⟩
      rcases hxg with ⟨y, hyV, rfl⟩
      have h1 : ‖(g : EuclideanSpace ℝ (Fin d)) + y‖ ≤ ‖y‖ := by
        have hgy : (g : EuclideanSpace ℝ (Fin d)) + y ∈ voronoiCell B := hxV
        have := hgy (g : EuclideanSpace ℝ (Fin d)) g.2
        simpa [add_sub_cancel_left] using this
      have h2 : ‖y‖ ≤ ‖(g : EuclideanSpace ℝ (Fin d)) + y‖ := by
        have := hyV (-(g : EuclideanSpace ℝ (Fin d))) (neg_mem_latticePoints B g.2)
        simpa [sub_neg_eq_add, add_comm] using this
      have heq : ‖(g : EuclideanSpace ℝ (Fin d)) + y‖ = ‖(g : EuclideanSpace ℝ (Fin d)) + y - (g : EuclideanSpace ℝ (Fin d))‖ := by
        rw [add_sub_cancel_left]; exact le_antisymm h1 h2
      have hinner := (norm_eq_norm_sub_iff_inner_eq ((g : EuclideanSpace ℝ (Fin d)) + y) g.1).mp heq
      show ⟪(g : EuclideanSpace ℝ (Fin d)) + y, g.1⟫ = ‖g.1‖ ^ 2 / 2
      linarith
    exact measure_mono_null hsub (volume_inner_eq_zero hg0 _)
  · intro g
    exact (measurePreserving_add_left volume (g : EuclideanSpace ℝ (Fin d))).quasiMeasurePreserving

private lemma volume_voronoiCell_eq_covolume {d : ℕ}
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    volume (voronoiCell B) = ENNReal.ofReal (latticeCovolume B) := by
  haveI : Countable (latticeSubgroup B) := latticeSubgroup_countable B hdet
  have hu : IsUnit B.det := isUnit_iff_ne_zero.mpr hdet
  have hBinv : B * B⁻¹ = 1 := Matrix.mul_nonsing_inv B hu
  have hinvB : B⁻¹ * B = 1 := Matrix.nonsing_inv_mul B hu
  let Q0 : Set (Fin d → ℝ) := Set.pi Set.univ (fun _ : Fin d => Set.Ico (0 : ℝ) 1)
  let eB : (Fin d → ℝ) ≃ₗ[ℝ] (Fin d → ℝ) :=
    LinearEquiv.ofLinear (Matrix.toLin' B) (Matrix.toLin' B⁻¹)
      (by rw [← Matrix.toLin'_mul, hBinv, Matrix.toLin'_one])
      (by rw [← Matrix.toLin'_mul, hinvB, Matrix.toLin'_one])
  let P : Set (EuclideanSpace ℝ (Fin d)) :=
    (WithLp.toLp 2) '' (eB '' Q0)
  have hP_meas : MeasurableSet P := by
    have hQ0 : MeasurableSet Q0 := MeasurableSet.univ_pi (fun _ => measurableSet_Ico)
    have h1 : MeasurableSet (eB '' Q0) := by
      rw [eB.image_eq_preimage_symm]
      exact eB.symm.toContinuousLinearEquiv.continuous.measurable hQ0
    have h2 : P = (MeasurableEquiv.toLp 2 (Fin d → ℝ)).symm ⁻¹' (eB '' Q0) := by
      ext x
      simp only [P, Set.mem_image, Set.mem_preimage, MeasurableEquiv.coe_toLp_symm]
      constructor
      · rintro ⟨y, hy, rfl⟩; exact hy
      · intro hx; exact ⟨x.ofLp, hx, rfl⟩
    rw [h2]
    exact (MeasurableEquiv.toLp 2 (Fin d → ℝ)).symm.measurable h1
  have hP_fd : IsAddFundamentalDomain (latticeSubgroup B) P volume := by
    refine IsAddFundamentalDomain.mk' hP_meas.nullMeasurableSet fun x => ?_
    let u : Fin d → ℝ := B⁻¹.mulVec x.ofLp
    let z : Fin d → ℤ := fun j => -⌊u j⌋
    let g₀ : EuclideanSpace ℝ (Fin d) :=
      WithLp.toLp 2 (fun i => ∑ j : Fin d, B i j * (z j : ℝ))
    have hg₀L : g₀ ∈ latticePoints B := ⟨z, fun i => rfl⟩
    have hmem : (⟨g₀, hg₀L⟩ : latticeSubgroup B) +ᵥ x ∈ P := by
      refine ⟨fun i => ∑ j : Fin d, B i j * (u j - (⌊u j⌋ : ℝ)), ?_, ?_⟩
      · refine ⟨fun j => u j - (⌊u j⌋ : ℝ), ?_, ?_⟩
        · intro j _
          exact ⟨sub_nonneg.mpr (Int.floor_le (u j)), sub_lt_iff_lt_add'.mpr (Int.lt_floor_add_one (u j))⟩
        · ext i; simp [eB, Matrix.toLin'_apply, Matrix.mulVec, dotProduct]
      · ext i
        change ∑ j : Fin d, B i j * (u j - (⌊u j⌋ : ℝ)) = g₀ i + x i
        have hBx : (B.mulVec u) i = x.ofLp i := by
          simp only [u, Matrix.mulVec_mulVec, hBinv, Matrix.one_mulVec]
        have hsum : (∑ j : Fin d, B i j * u j) = x i := hBx
        have hgz : g₀ i = ∑ j : Fin d, B i j * (-(⌊u j⌋ : ℝ)) := by
          simp [g₀, z]
        rw [hgz, ← hsum, ← Finset.sum_add_distrib]
        congr 1; ext j; ring
    refine ⟨⟨g₀, hg₀L⟩, hmem, ?_⟩
    rintro ⟨g, hgL⟩ hgP
    rcases hgL with ⟨z', hz'⟩
    rcases hgP with ⟨_, ⟨y, hyQ0, rfl⟩, hgx⟩
    have hEq_ofLp : (B.mulVec y) = (B.mulVec (fun j => (z' j : ℝ))) + x.ofLp := by
      ext i
      have hi := congrArg (fun v : EuclideanSpace ℝ (Fin d) => v i) hgx
      change (eB y) i = g i + x i at hi
      rw [hz' i] at hi
      simpa [eB, Matrix.toLin'_apply, Matrix.mulVec, dotProduct] using hi
    have hy_eq : y = (fun j => (z' j : ℝ)) + u := by
      have := congrArg (B⁻¹.mulVec) hEq_ofLp
      simp only [Matrix.mulVec_add, Matrix.mulVec_mulVec, hinvB, Matrix.one_mulVec] at this
      exact this
    have hz'_eq : z' = z := by
      ext j
      have hyj := hyQ0 j (Set.mem_univ j)
      have hj : y j = (z' j : ℝ) + u j := congrFun hy_eq j
      rw [hj] at hyj
      have hfl : ⌊u j⌋ = -z' j := by
        rw [Int.floor_eq_iff]
        constructor <;> push_cast <;> linarith [hyj.1, hyj.2]
      simp [z, hfl]
    apply Subtype.ext
    ext i
    change g i = g₀ i
    rw [hz' i, hz'_eq]
  have hV_fd := isAddFundamentalDomain_voronoiCell B hdet
  rw [hV_fd.measure_eq hP_fd]
  have hP_pre : P = (MeasurableEquiv.toLp 2 (Fin d → ℝ)).symm ⁻¹' (eB '' Q0) := by
    ext x
    simp only [P, Set.mem_image, Set.mem_preimage, MeasurableEquiv.coe_toLp_symm]
    constructor
    · rintro ⟨y, hy, rfl⟩; exact hy
    · intro hx; exact ⟨x.ofLp, hx, rfl⟩
  rw [hP_pre]
  have hmp := EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp (Fin d)
  have heB_meas : MeasurableSet (eB '' Q0) := by
    rw [eB.image_eq_preimage_symm]
    exact eB.symm.toContinuousLinearEquiv.continuous.measurable
      (MeasurableSet.univ_pi fun _ => measurableSet_Ico)
  rw [hmp.measure_preimage heB_meas.nullMeasurableSet]
  change volume ((Matrix.toLin' B) '' Q0) = ENNReal.ofReal (latticeCovolume B)
  rw [Measure.addHaar_image_linearMap volume (Matrix.toLin' B) Q0, LinearMap.det_toLin']
  have hQ0_vol : volume Q0 = 1 := by
    rw [show Q0 = Set.pi Set.univ (fun _ : Fin d => Set.Ico (0 : ℝ) 1) from rfl,
      volume_pi_pi]
    simp [Real.volume_Ico]
  rw [hQ0_vol, mul_one, latticeCovolume]

private lemma volume_real_voronoiCell_eq_covolume {d : ℕ}
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    volume.real (voronoiCell B) = latticeCovolume B := by
  rw [Measure.real, volume_voronoiCell_eq_covolume B hdet]
  unfold latticeCovolume
  rw [ENNReal.toReal_ofReal (abs_nonneg B.det)]

/-! ### 2. Unit-Ball Volume Connection to `unitBallVol` -/

private lemma volume_ball_euclidean_eq_unitBallVol (k : ℕ) (hk : 1 ≤ k) :
    volume (Metric.ball (0 : EuclideanSpace ℝ (Fin k)) 1) = ENNReal.ofReal (unitBallVol k) := by
  haveI : Nonempty (Fin k) := ⟨⟨0, by omega⟩⟩
  rw [EuclideanSpace.volume_ball (Fin k) 0 1]
  simp only [ENNReal.ofReal_one, one_pow, one_mul, Fintype.card_fin]
  congr 1
  unfold unitBallVol
  have hsq : Real.sqrt Real.pi ^ k = Real.pi ^ ((k : ℝ) / 2) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul Real.pi_pos.le]
    congr 1; ring
  rw [hsq, add_comm ((k : ℝ) / 2) 1]

private lemma volume_real_ball_euclidean_eq_unitBallVol (k : ℕ) (hk : 1 ≤ k) :
    volume.real (Metric.ball (0 : EuclideanSpace ℝ (Fin k)) 1) = unitBallVol k := by
  rw [Measure.real, volume_ball_euclidean_eq_unitBallVol k hk,
    ENNReal.toReal_ofReal (unitBallVol_pos k).le]

/-! ### 3. Pairwise A.E.-Disjoint Set Integrals and Cone Partition -/

private lemma setIntegral_biUnion_finset_aux {X ι : Type*} [MeasurableSpace X] {μ : Measure X}
    {f : X → ℝ} (t : Finset ι) {s : ι → Set X}
    (hs : ∀ i ∈ t, MeasurableSet (s i))
    (hdisj : Set.Pairwise (↑t) (fun i j => AEDisjoint μ (s i) (s j)))
    (hf : ∀ i ∈ t, IntegrableOn f (s i) μ) :
    ∫ x in ⋃ i ∈ t, s i, f x ∂μ = ∑ i ∈ t, ∫ x in s i, f x ∂μ := by
  classical
  induction t using Finset.induction_on with
  | empty => simp
  | insert a t hat ih =>
    simp only [Finset.coe_insert, Finset.forall_mem_insert, Set.pairwise_insert,
      Finset.set_biUnion_insert] at hs hdisj hf ⊢
    have hdisj_union : AEDisjoint μ (s a) (⋃ i ∈ t, s i) := by
      have h1 : s a ∩ (⋃ i ∈ t, s i) = ⋃ i ∈ t, (s a ∩ s i) := Set.inter_iUnion₂ _ _
      rw [AEDisjoint, h1]
      exact measure_biUnion_null_iff t.countable_toSet |>.mpr fun i hi =>
        (hdisj.2 i hi (ne_of_mem_of_not_mem hi hat).symm).1
    have hmeas_t : MeasurableSet (⋃ i ∈ t, s i) := Finset.measurableSet_biUnion t hs.2
    rw [setIntegral_union₀ hdisj_union hmeas_t.nullMeasurableSet hf.1
      (integrableOn_finset_iUnion.mpr hf.2)]
    rw [Finset.sum_insert hat, ih hs.2 hdisj.1 hf.2]

/-- Open-apex Voronoi cone associated with a facet `v ∈ S_rel`. -/
private noncomputable def voronoiCone {d : ℕ} (S_rel : Finset (EuclideanSpace ℝ (Fin d)))
    (v : EuclideanSpace ℝ (Fin d)) : Set (EuclideanSpace ℝ (Fin d)) :=
  { x | 0 < ⟪x, v⟫ ∧ ∀ w ∈ S_rel, 2 * ⟪x, w⟫ / ‖w‖ ^ 2 ≤ 2 * ⟪x, v⟫ / ‖v‖ ^ 2 }

private noncomputable def voronoiPyr {d : ℕ} (S_rel : Finset (EuclideanSpace ℝ (Fin d)))
    (v : EuclideanSpace ℝ (Fin d)) : Set (EuclideanSpace ℝ (Fin d)) :=
  voronoiCone S_rel v ∩ { x | 2 * ⟪x, v⟫ ≤ ‖v‖ ^ 2 }

private noncomputable def voronoiCap {d : ℕ} (S_rel : Finset (EuclideanSpace ℝ (Fin d)))
    (v : EuclideanSpace ℝ (Fin d)) : Set (EuclideanSpace ℝ (Fin d)) :=
  voronoiCone S_rel v ∩ Metric.ball 0 1

private lemma measurableSet_voronoiCone {d : ℕ} (S_rel : Finset (EuclideanSpace ℝ (Fin d)))
    (v : EuclideanSpace ℝ (Fin d)) : MeasurableSet (voronoiCone S_rel v) := by
  have hEq : voronoiCone S_rel v =
      { x | 0 < ⟪x, v⟫ } ∩ ⋂ w ∈ S_rel, { x | 2 * ⟪x, w⟫ / ‖w‖ ^ 2 ≤ 2 * ⟪x, v⟫ / ‖v‖ ^ 2 } := by
    ext x; simp [voronoiCone]
  rw [hEq]
  refine (isOpen_lt continuous_const (continuous_id.inner continuous_const)).measurableSet.inter ?_
  refine Finset.measurableSet_biInter S_rel fun w _ => ?_
  exact (isClosed_le
    ((continuous_const.mul (continuous_id.inner continuous_const)).div_const _)
    ((continuous_const.mul (continuous_id.inner continuous_const)).div_const _)).measurableSet

private lemma measurableSet_voronoiPyr {d : ℕ} (S_rel : Finset (EuclideanSpace ℝ (Fin d)))
    (v : EuclideanSpace ℝ (Fin d)) : MeasurableSet (voronoiPyr S_rel v) :=
  (measurableSet_voronoiCone S_rel v).inter
    (isClosed_le (continuous_const.mul (continuous_id.inner continuous_const))
      continuous_const).measurableSet

private lemma measurableSet_voronoiCap {d : ℕ} (S_rel : Finset (EuclideanSpace ℝ (Fin d)))
    (v : EuclideanSpace ℝ (Fin d)) : MeasurableSet (voronoiCap S_rel v) :=
  (measurableSet_voronoiCone S_rel v).inter measurableSet_ball

private lemma pairwise_aedisjoint_voronoiCone {d : ℕ}
    {S_rel : Finset (EuclideanSpace ℝ (Fin d))}
    (h0 : ∀ v ∈ S_rel, v ≠ 0) :
    Set.Pairwise (↑S_rel) (fun v₁ v₂ => AEDisjoint volume (voronoiCone S_rel v₁) (voronoiCone S_rel v₂)) := by
  intro v₁ hv₁ v₂ hv₂ hne
  have hv₁0 : v₁ ≠ 0 := h0 v₁ hv₁
  have hv₂0 : v₂ ≠ 0 := h0 v₂ hv₂
  let u : EuclideanSpace ℝ (Fin d) := (2 / ‖v₁‖ ^ 2) • v₁ - (2 / ‖v₂‖ ^ 2) • v₂
  have hu0 : u ≠ 0 := by
    intro h
    have hEq : (2 / ‖v₁‖ ^ 2) • v₁ = (2 / ‖v₂‖ ^ 2) • v₂ := sub_eq_zero.mp h
    have hnorm := congrArg norm hEq
    have h1 : 0 < ‖v₁‖ := norm_pos_iff.mpr hv₁0
    have h2 : 0 < ‖v₂‖ := norm_pos_iff.mpr hv₂0
    simp only [norm_smul, Real.norm_of_nonneg (by positivity : (0 : ℝ) ≤ 2 / ‖v₁‖ ^ 2),
      Real.norm_of_nonneg (by positivity : (0 : ℝ) ≤ 2 / ‖v₂‖ ^ 2)] at hnorm
    have hinv : 2 / ‖v₁‖ = 2 / ‖v₂‖ := by
      have ha : 2 / ‖v₁‖ ^ 2 * ‖v₁‖ = 2 / ‖v₁‖ := by field_simp [h1.ne']
      have hb : 2 / ‖v₂‖ ^ 2 * ‖v₂‖ = 2 / ‖v₂‖ := by field_simp [h2.ne']
      linarith
    have hne_norm : ‖v₁‖ = ‖v₂‖ := by
      have : 2 * ‖v₂‖ = 2 * ‖v₁‖ := by
        have := (div_eq_div_iff h1.ne' h2.ne').mp hinv
        linarith
      linarith
    rw [hne_norm] at hEq
    have hc : (2 / ‖v₂‖ ^ 2 : ℝ) ≠ 0 := by positivity
    exact hne (smul_right_injective _ hc hEq)
  have hsub : voronoiCone S_rel v₁ ∩ voronoiCone S_rel v₂ ⊆ { x | ⟪x, u⟫ = 0 } := by
    rintro x ⟨hx1, hx2⟩
    have hle1 := hx1.2 v₂ hv₂
    have hle2 := hx2.2 v₁ hv₁
    have heq : 2 * ⟪x, v₁⟫ / ‖v₁‖ ^ 2 = 2 * ⟪x, v₂⟫ / ‖v₂‖ ^ 2 := le_antisymm hle2 hle1
    show ⟪x, u⟫ = 0
    simp only [u, inner_sub_right, inner_smul_right]
    ring_nf at heq ⊢
    linarith
  exact measure_mono_null hsub (volume_inner_eq_zero hu0 0)

private lemma biUnion_voronoiCone_eq {d : ℕ} (hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    let S_rel := (voronoiRelevant_finite B hdet).toFinset
    (⋃ v ∈ S_rel, voronoiCone S_rel v) = ({0} : Set (EuclideanSpace ℝ (Fin d)))ᶜ := by
  intro S_rel
  have hcard : 2 * d ≤ S_rel.card := by
    have h1 := minkowski_voronoi_facet_lower_bound d hd B hdet
    unfold voronoiFacetCount at h1
    rwa [Set.ncard_eq_toFinset_card _ (voronoiRelevant_finite B hdet)] at h1
  have hne : S_rel.Nonempty := Finset.card_pos.mp (by omega)
  have hV_eq := voronoiCell_eq_iInter_relevant B hdet
  obtain ⟨R, hR, hcov⟩ := lattice_covering_radius B hdet
  ext x
  simp only [Set.mem_iUnion, exists_prop, Set.mem_compl_iff, Set.mem_singleton_iff]
  constructor
  · rintro ⟨v, _, hx, _⟩ h0
    rw [h0, inner_zero_left] at hx
    exact lt_irrefl 0 hx
  · intro hx0
    obtain ⟨v, hvS, hvmax⟩ := S_rel.exists_max_image (fun w => 2 * ⟪x, w⟫ / ‖w‖ ^ 2) hne
    have hpos : 0 < ⟪x, v⟫ := by
      by_contra hle
      push_neg at hle
      have hv_rel : IsVoronoiRelevant B v := (voronoiRelevant_finite B hdet).mem_toFinset.mp hvS
      have hv_norm_pos : 0 < ‖v‖ ^ 2 := pow_pos (norm_pos_iff.mpr hv_rel.2.1) 2
      have hmax_le : 2 * ⟪x, v⟫ / ‖v‖ ^ 2 ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hv_norm_pos.le
      have hray : ∀ t : ℝ, 0 ≤ t → t • x ∈ voronoiCell B := by
        intro t ht
        rw [hV_eq, Set.mem_iInter₂]
        intro w hw
        have hwS : w ∈ S_rel := (voronoiRelevant_finite B hdet).mem_toFinset.mpr hw
        have hw_norm_pos : 0 < ‖w‖ ^ 2 := pow_pos (norm_pos_iff.mpr hw.2.1) 2
        have hwx : 2 * ⟪x, w⟫ / ‖w‖ ^ 2 ≤ 0 := le_trans (hvmax w hwS) hmax_le
        have hwx' : ⟪x, w⟫ ≤ 0 := by
          by_contra hgt; push_neg at hgt
          have : 0 < 2 * ⟪x, w⟫ / ‖w‖ ^ 2 := div_pos (by linarith) hw_norm_pos
          linarith
        show ‖t • x‖ ≤ ‖t • x - w‖
        rw [norm_le_norm_sub_iff_inner_le, inner_smul_left, RCLike.conj_to_real]
        have : 2 * (t * ⟪x, w⟫) ≤ 0 := by nlinarith
        linarith [hw_norm_pos]
      have hx_pos : 0 < ‖x‖ := norm_pos_iff.mpr hx0
      let t := (R + 1) / ‖x‖
      have ht : 0 ≤ t := by positivity
      have hmem := hray t ht
      have hbd := voronoiCell_norm_le B hcov hmem
      rw [norm_smul, Real.norm_of_nonneg ht] at hbd
      have ht_norm : t * ‖x‖ = R + 1 := div_mul_cancel₀ _ hx_pos.ne'
      linarith
    exact ⟨v, hvS, hpos, hvmax⟩

private lemma biUnion_voronoiPyr_eq {d : ℕ} (hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    let S_rel := (voronoiRelevant_finite B hdet).toFinset
    (⋃ v ∈ S_rel, voronoiPyr S_rel v) = voronoiCell B \ {0} := by
  intro S_rel
  have hV_eq := voronoiCell_eq_iInter_relevant B hdet
  have hcone := biUnion_voronoiCone_eq hd B hdet
  ext x
  simp only [Set.mem_iUnion, exists_prop, voronoiPyr, Set.mem_inter_iff, Set.mem_setOf_eq,
    Set.mem_diff, Set.mem_singleton_iff]
  constructor
  · rintro ⟨v, hvS, ⟨hpos, hmax⟩, hle⟩
    have hx0 : x ≠ 0 := by intro h; rw [h, inner_zero_left] at hpos; exact lt_irrefl 0 hpos
    refine ⟨?_, hx0⟩
    rw [hV_eq, Set.mem_iInter₂]
    intro w hw
    have hwS : w ∈ S_rel := (voronoiRelevant_finite B hdet).mem_toFinset.mpr hw
    have hv_rel : IsVoronoiRelevant B v := (voronoiRelevant_finite B hdet).mem_toFinset.mp hvS
    have hv_pos : 0 < ‖v‖ ^ 2 := pow_pos (norm_pos_iff.mpr hv_rel.2.1) 2
    have hw_pos : 0 < ‖w‖ ^ 2 := pow_pos (norm_pos_iff.mpr hw.2.1) 2
    have h1 : 2 * ⟪x, v⟫ / ‖v‖ ^ 2 ≤ 1 := (div_le_one hv_pos).mpr hle
    have h2 : 2 * ⟪x, w⟫ / ‖w‖ ^ 2 ≤ 1 := le_trans (hmax w hwS) h1
    show ‖x‖ ≤ ‖x - w‖
    rw [norm_le_norm_sub_iff_inner_le]
    exact (div_le_one hw_pos).mp h2
  · rintro ⟨hxV, hx0⟩
    have hx_mem : x ∈ (⋃ v ∈ S_rel, voronoiCone S_rel v) := by
      rw [hcone]; exact hx0
    simp only [Set.mem_iUnion, exists_prop] at hx_mem
    rcases hx_mem with ⟨v, hvS, hcone_x⟩
    have hv_rel : IsVoronoiRelevant B v := (voronoiRelevant_finite B hdet).mem_toFinset.mp hvS
    have hle : 2 * ⟪x, v⟫ ≤ ‖v‖ ^ 2 :=
      (norm_le_norm_sub_iff_inner_le x v).mp (hxV v hv_rel.1)
    exact ⟨v, hvS, hcone_x, hle⟩

private lemma biUnion_voronoiCap_eq {d : ℕ} (hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    let S_rel := (voronoiRelevant_finite B hdet).toFinset
    (⋃ v ∈ S_rel, voronoiCap S_rel v) = Metric.ball 0 1 \ {0} := by
  intro S_rel
  have hcone := biUnion_voronoiCone_eq hd B hdet
  ext x
  simp only [Set.mem_iUnion, exists_prop, voronoiCap, Set.mem_inter_iff, Set.mem_diff,
    Set.mem_singleton_iff]
  constructor
  · rintro ⟨v, hvS, hcx, hbx⟩
    have hx0 : x ≠ 0 := by
      intro h
      have h1 : 0 < ⟪x, v⟫ := hcx.1
      rw [h, inner_zero_left] at h1
      exact lt_irrefl 0 h1
    exact ⟨hbx, hx0⟩
  · rintro ⟨hbx, hx0⟩
    have hx_mem : x ∈ (⋃ v ∈ S_rel, voronoiCone S_rel v) := by
      rw [hcone]; exact hx0
    simp only [Set.mem_iUnion, exists_prop] at hx_mem
    rcases hx_mem with ⟨v, hvS, hcx⟩
    exact ⟨v, hvS, hcx, hbx⟩

/-! ### 4. Single-Facet Polar Coordinate Decomposition via `HaarToSphere` -/

/-- Strict separation `2/‖v‖ - 2⟪e₀, w⟫/‖w‖^2 > 0` for distinct Voronoi-relevant vectors
(from central symmetry of each Voronoi facet around `v / 2`). -/
private lemma voronoiRelevant_a_pos {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v w : EuclideanSpace ℝ (Fin d)}
    (hv : IsVoronoiRelevant B v) (hw : IsVoronoiRelevant B w) (hne : w ≠ v) :
    0 < 2 / ‖v‖ - 2 * ⟪‖v‖⁻¹ • v, w⟫ / ‖w‖ ^ 2 := by
  rcases hv with ⟨hvL, hv0, x, hxeq, hxstrict⟩
  have hw0 : w ≠ 0 := hw.2.1
  have h1 : 2 * ⟪x, w⟫ < ‖w‖ ^ 2 :=
    (norm_lt_norm_sub_iff_inner_lt x w).mp (hxstrict w hw.1 hw0 hne)
  have hvwL : v - w ∈ latticePoints B := sub_mem_latticePoints B hvL hw.1
  have hvw0 : v - w ≠ 0 := sub_ne_zero.mpr hne.symm
  have hvwv' : v - w ≠ v := by
    intro h
    have : -w = 0 := by simpa using congrArg (fun u => u - v) h
    exact hw0 (neg_eq_zero.mp this)
  have h2_norm : ‖v - x‖ < ‖(v - x) - w‖ := by
    have hleft : ‖v - x‖ = ‖x‖ := by rw [norm_sub_rev, ← hxeq]
    have hright : (v - x) - w = -(x - (v - w)) := by abel
    rw [hleft, hright, norm_neg]
    exact hxstrict (v - w) hvwL hvw0 hvwv'
  have h2 : 2 * ⟪v - x, w⟫ < ‖w‖ ^ 2 := (norm_lt_norm_sub_iff_inner_lt (v - x) w).mp h2_norm
  have hsum : ⟪v, w⟫ < ‖w‖ ^ 2 := by
    rw [inner_sub_left] at h2
    linarith
  have hv_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv0
  have hw_pos : 0 < ‖w‖ ^ 2 := pow_pos (norm_pos_iff.mpr hw0) 2
  rw [inner_smul_left, RCLike.conj_to_real]
  have hnum : 2 * (‖v‖⁻¹ * ⟪v, w⟫) / ‖w‖ ^ 2 < 2 / ‖v‖ := by
    rw [div_lt_div_iff₀ hw_pos hv_pos]
    have hmul : ‖v‖⁻¹ * ⟪v, w⟫ * ‖v‖ = ⟪v, w⟫ := by field_simp [hv_pos.ne']
    nlinarith
  linarith

/-- Master Tonelli + `HaarToSphere` polar slice formula on `ℝ × ℝ^n` (`n ≥ 1`). -/
private lemma lintegral_prod_polar {n : ℕ} (hn : 1 ≤ n)
    (G : ℝ → Metric.sphere (0 : EuclideanSpace ℝ (Fin n)) 1 → ℝ → ℝ≥0∞)
    (hG : Measurable (fun p : ℝ × (Metric.sphere (0 : EuclideanSpace ℝ (Fin n)) 1 × Ioi (0 : ℝ)) =>
      G p.1 p.2.1 p.2.2.1)) :
    (∫⁻ p : ℝ × EuclideanSpace ℝ (Fin n),
      if h : p.2 = 0 then 0 else G p.1 (homeomorphUnitSphereProd (EuclideanSpace ℝ (Fin n)) ⟨p.2, h⟩).1 ‖p.2‖
      ∂(volume.prod volume)) =
    ∫⁻ ω : Metric.sphere (0 : EuclideanSpace ℝ (Fin n)) 1,
      (∫⁻ z : ℝ, ∫⁻ s in Ioi (0 : ℝ), ENNReal.ofReal (s ^ (n - 1)) * G z ω s)
      ∂((volume : Measure (EuclideanSpace ℝ (Fin n))).toSphere) := by
  let E' := EuclideanSpace ℝ (Fin n)
  haveI : Nontrivial E' := Module.nontrivial_of_finrank_pos (R := ℝ) (by rw [finrank_euclideanSpace_fin]; omega)
  have hfinrank : Module.finrank ℝ E' = n := finrank_euclideanSpace_fin
  let F : ℝ × E' → ℝ≥0∞ := fun p =>
    if h : p.2 = 0 then 0 else G p.1 (homeomorphUnitSphereProd E' ⟨p.2, h⟩).1 ‖p.2‖
  have hF_meas : Measurable F := by
    have hcompl : MeasurableSet ({0}ᶜ : Set E') := (measurableSet_singleton 0).compl
    have hprod_compl : MeasurableSet ((Set.univ : Set ℝ) ×ˢ ({0}ᶜ : Set E')) := MeasurableSet.univ.prod hcompl
    let g_sub : ℝ × ({0}ᶜ : Set E') → ℝ≥0∞ := fun p =>
      G p.1 (homeomorphUnitSphereProd E' p.2).1 (homeomorphUnitSphereProd E' p.2).2.1
    have hg_meas : Measurable g_sub :=
      hG.comp (measurable_fst.prodMk ((homeomorphUnitSphereProd E').measurable.comp measurable_snd))
    -- Use piecewise on `p.2 ∈ {0}ᶜ`
    have hF_eq : F = Set.indicator ((Set.univ : Set ℝ) ×ˢ ({0}ᶜ : Set E')) (fun p =>
        if h : p.2 ∈ ({0}ᶜ : Set E') then g_sub (p.1, ⟨p.2, h⟩) else 0) := by
      ext ⟨z, y⟩
      by_cases hy : y = 0
      · simp [F, hy]
      · have hyc : y ∈ ({0}ᶜ : Set E') := hy
        simp only [F, g_sub, hy, ↓reduceDIte, Set.indicator_of_mem (Set.mk_mem_prod (Set.mem_univ z) hyc),
          hyc, homeomorphUnitSphereProd_apply_snd_coe]
    rw [hF_eq]
    refine Measurable.indicator ?_ hprod_compl
    -- Measurability of the subtype-lifted function
    let e_sub : { p : ℝ × E' // p ∈ (Set.univ : Set ℝ) ×ˢ ({0}ᶜ : Set E') } ≃ᵐ ℝ × ({0}ᶜ : Set E') :=
      { toFun := fun p => (p.1.1, ⟨p.1.2, p.2.2⟩)
        invFun := fun q => ⟨(q.1, q.2.1), Set.mk_mem_prod (Set.mem_univ _) q.2.2⟩
        left_inv := fun ⟨⟨_, _⟩, _⟩ => rfl
        right_inv := fun ⟨_, ⟨_, _⟩⟩ => rfl
        measurable_toFun := (measurable_fst.comp measurable_subtype_coe).prodMk
          ((measurable_snd.comp measurable_subtype_coe).subtype_mk)
        measurable_invFun := (measurable_fst.prodMk (measurable_subtype_coe.comp measurable_snd)).subtype_mk }
    classical
    intro s hs
    have hpre : (fun p : ℝ × E' => if h : p.2 ∈ ({0}ᶜ : Set E') then g_sub (p.1, ⟨p.2, h⟩) else 0) ⁻¹' s =
        (Subtype.val '' (e_sub ⁻¹' (g_sub ⁻¹' s))) ∪
          (if (0 : ℝ≥0∞) ∈ s then ((Set.univ : Set ℝ) ×ˢ ({0} : Set E')) else ∅) := by
      ext ⟨z, y⟩
      by_cases hy : y ∈ ({0}ᶜ : Set E')
      · have hy0 : y ≠ 0 := hy
        simp [e_sub, hy, hy0]
      · have hy0 : y = 0 := not_not.mp hy
        by_cases h0s : (0 : ℝ≥0∞) ∈ s <;> simp [e_sub, hy, hy0, h0s]
    rw [hpre]
    refine MeasurableSet.union ?_ ?_
    · exact (MeasurableEmbedding.subtype_coe hprod_compl).measurableSet_image.mpr
        (e_sub.measurable (hg_meas hs))
    · split_ifs
      · exact MeasurableSet.univ.prod (measurableSet_singleton 0)
      · exact MeasurableSet.empty
  rw [lintegral_prod _ hF_meas.aemeasurable]
  have hinner_pow : ∀ z : ℝ,
      (∫⁻ y : E', F (z, y)) =
        ∫⁻ ω : Metric.sphere (0 : E') 1,
          (∫⁻ s : Ioi (0 : ℝ), G z ω s.1 ∂(Measure.volumeIoiPow (n - 1)))
          ∂((volume : Measure E').toSphere) := by
    intro z
    have h1 : (∫⁻ y : E', F (z, y)) = ∫⁻ y in ({0}ᶜ : Set E'), F (z, y) := by
      rw [restrict_compl_singleton]
    rw [h1]
    have h2 : (∫⁻ y in ({0}ᶜ : Set E'), F (z, y)) =
        ∫⁻ y : ({0}ᶜ : Set E'), F (z, y.1) ∂(volume.comap Subtype.val) :=
      (lintegral_subtype_comap (measurableSet_singleton (0 : E')).compl (fun y => F (z, y))).symm
    rw [h2]
    have hFz : ∀ y : ({0}ᶜ : Set E'),
        F (z, y.1) = G z (homeomorphUnitSphereProd E' y).1 (homeomorphUnitSphereProd E' y).2.1 := by
      rintro ⟨y, hy⟩
      have hy0 : y ≠ 0 := hy
      simp [F, hy0, homeomorphUnitSphereProd_apply_snd_coe]
    simp_rw [hFz]
    have hmp := (volume : Measure E').measurePreserving_homeomorphUnitSphereProd
    have hG_z : Measurable (fun q : Metric.sphere (0 : E') 1 × Ioi (0 : ℝ) => G z q.1 q.2.1) :=
      hG.comp (measurable_const.prodMk measurable_id)
    rw [hmp.lintegral_comp_emb (Homeomorph.measurableEmbedding _) (fun q => G z q.1 q.2.1)]
    rw [lintegral_prod _ hG_z.aemeasurable, hfinrank]
  simp_rw [hinner_pow]
  have hmeas_sub : Measurable (fun p : ℝ × Metric.sphere (0 : E') 1 =>
      ∫⁻ s : Ioi (0 : ℝ), G p.1 p.2 s.1 ∂(Measure.volumeIoiPow (n - 1))) :=
    Measurable.lintegral_prod_right'
      (f := fun q : (ℝ × Metric.sphere (0 : E') 1) × Ioi (0 : ℝ) => G q.1.1 q.1.2 q.2.1)
      (hG.comp ((measurable_fst.comp measurable_fst).prodMk
        ((measurable_snd.comp measurable_fst).prodMk measurable_snd)))
  rw [lintegral_lintegral_swap hmeas_sub.aemeasurable]
  refine lintegral_congr fun ω => lintegral_congr fun z => ?_
  unfold Measure.volumeIoiPow
  have hG_zω : Measurable (fun s : Ioi (0 : ℝ) => G z ω s.1) :=
    hG.comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))
  have hdens : Measurable (fun s : Ioi (0 : ℝ) => ENNReal.ofReal (s.1 ^ (n - 1))) :=
    (measurable_subtype_coe.pow_const _).ennreal_ofReal
  rw [lintegral_withDensity_eq_lintegral_mul _ hdens hG_zω]
  exact lintegral_subtype_comap measurableSet_Ioi (fun s => ENNReal.ofReal (s ^ (n - 1)) * G z ω s)

/-- Exact 1D `lintegral` evaluation for a pyramid radial slice (volume). -/
private lemma lintegral_slice_vol {n : ℕ} (hn : 1 ≤ n) {h r : ℝ} (hh : 0 < h) (hr : 0 < r) :
    (∫⁻ z : ℝ, ∫⁻ s in Ioi (0 : ℝ),
      ENNReal.ofReal (s ^ (n - 1)) *
        (if 0 < z ∧ z ≤ h ∧ s ≤ z * r then (1 : ℝ≥0∞) else 0)) =
    ENNReal.ofReal (h ^ (n + 1) * r ^ n / ((n : ℝ) * ((n : ℝ) + 1))) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by linarith
  have hinner : ∀ z : ℝ,
      (∫⁻ s in Ioi (0 : ℝ),
        ENNReal.ofReal (s ^ (n - 1)) * (if 0 < z ∧ z ≤ h ∧ s ≤ z * r then (1 : ℝ≥0∞) else 0)) =
      if 0 < z ∧ z ≤ h then ENNReal.ofReal ((z * r) ^ n / (n : ℝ)) else 0 := by
    intro z
    by_cases hz : 0 < z ∧ z ≤ h
    · rw [if_pos hz]
      have hzr : 0 ≤ z * r := mul_nonneg hz.1.le hr.le
      have hset : (∫⁻ s in Ioi (0 : ℝ),
          ENNReal.ofReal (s ^ (n - 1)) * (if 0 < z ∧ z ≤ h ∧ s ≤ z * r then (1 : ℝ≥0∞) else 0)) =
          ∫⁻ s in Ioc 0 (z * r), ENNReal.ofReal (s ^ (n - 1)) := by
        rw [← lintegral_indicator measurableSet_Ioi, ← lintegral_indicator measurableSet_Ioc]
        refine lintegral_congr fun s => ?_
        by_cases hs1 : 0 < s
        · by_cases hs2 : s ≤ z * r
          · simp [Set.mem_Ioi, Set.mem_Ioc, hs1, hs2, hz]
          · simp [Set.mem_Ioi, Set.mem_Ioc, hs1, hs2, hz]
        · simp [Set.mem_Ioi, Set.mem_Ioc, hs1]
      rw [hset]
      have hint : IntegrableOn (fun s : ℝ => s ^ (n - 1)) (Ioc 0 (z * r)) volume :=
        (continuous_pow (n - 1)).integrableOn_Ioc
      have hnn : 0 ≤ᵐ[volume.restrict (Ioc 0 (z * r))] (fun s : ℝ => s ^ (n - 1)) := by
        filter_upwards [ae_restrict_mem measurableSet_Ioc] with s hs
        exact pow_nonneg hs.1.le _
      rw [← ofReal_integral_eq_lintegral_ofReal hint hnn,
        ← intervalIntegral.integral_of_le hzr, integral_pow]
      have hn_sub : n - 1 + 1 = n := Nat.sub_add_cancel hn
      have hn_cast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by
        rw [Nat.cast_sub hn]; push_cast; ring
      rw [hn_sub, hn_cast, zero_pow (by omega : n ≠ 0), sub_zero]
    · rw [if_neg hz]
      have h0 : ∀ s : ℝ, ¬ (0 < z ∧ z ≤ h ∧ s ≤ z * r) := fun s ⟨h1, h2, _⟩ => hz ⟨h1, h2⟩
      simp [h0]
  simp_rw [hinner]
  have houter : (∫⁻ z : ℝ, if 0 < z ∧ z ≤ h then ENNReal.ofReal ((z * r) ^ n / (n : ℝ)) else 0) =
      ∫⁻ z in Ioc 0 h, ENNReal.ofReal ((z * r) ^ n / (n : ℝ)) := by
    rw [← lintegral_indicator measurableSet_Ioc]
    refine lintegral_congr fun z => ?_
    by_cases hz : 0 < z ∧ z ≤ h <;> simp [Set.mem_Ioc, hz]
  rw [houter]
  have hint : IntegrableOn (fun z : ℝ => (z * r) ^ n / (n : ℝ)) (Ioc 0 h) volume :=
    (((continuous_id.mul continuous_const).pow n).div_const _).integrableOn_Ioc
  have hnn : 0 ≤ᵐ[volume.restrict (Ioc 0 h)] (fun z : ℝ => (z * r) ^ n / (n : ℝ)) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with z hz
    exact div_nonneg (pow_nonneg (mul_nonneg hz.1.le hr.le) n) hn_pos.le
  rw [← ofReal_integral_eq_lintegral_ofReal hint hnn, ← intervalIntegral.integral_of_le hh.le]
  congr 1
  have hfac : (fun z : ℝ => (z * r) ^ n / (n : ℝ)) = fun z => (r ^ n / (n : ℝ)) * z ^ n := by
    ext z; rw [mul_pow]; ring
  rw [hfac, intervalIntegral.integral_const_mul, integral_pow, zero_pow (Nat.succ_ne_zero n), sub_zero]
  push_cast
  field_simp [hn_pos.ne', hn1_pos.ne']

/-- Exact 1D `lintegral` evaluation for a pyramid radial slice (second moment `∫ (z^2 + s^2)`). -/
private lemma lintegral_slice_mom2 {n : ℕ} (hn : 1 ≤ n) {h r : ℝ} (hh : 0 < h) (hr : 0 < r) :
    (∫⁻ z : ℝ, ∫⁻ s in Ioi (0 : ℝ),
      ENNReal.ofReal (s ^ (n - 1)) *
        (if 0 < z ∧ z ≤ h ∧ s ≤ z * r then ENNReal.ofReal (z ^ 2 + s ^ 2) else 0)) =
    ENNReal.ofReal ((h ^ (n + 3) / ((n : ℝ) + 3)) *
      (r ^ n / (n : ℝ) + r ^ (n + 2) / ((n : ℝ) + 2))) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
  have hn2_pos : (0 : ℝ) < (n : ℝ) + 2 := by linarith
  have hn3_pos : (0 : ℝ) < (n : ℝ) + 3 := by linarith
  have hinner : ∀ z : ℝ,
      (∫⁻ s in Ioi (0 : ℝ),
        ENNReal.ofReal (s ^ (n - 1)) *
          (if 0 < z ∧ z ≤ h ∧ s ≤ z * r then ENNReal.ofReal (z ^ 2 + s ^ 2) else 0)) =
      if 0 < z ∧ z ≤ h then
        ENNReal.ofReal (z ^ (n + 2) * (r ^ n / (n : ℝ) + r ^ (n + 2) / ((n : ℝ) + 2)))
      else 0 := by
    intro z
    by_cases hz : 0 < z ∧ z ≤ h
    · rw [if_pos hz]
      have hzr : 0 ≤ z * r := mul_nonneg hz.1.le hr.le
      have hset : (∫⁻ s in Ioi (0 : ℝ),
          ENNReal.ofReal (s ^ (n - 1)) *
            (if 0 < z ∧ z ≤ h ∧ s ≤ z * r then ENNReal.ofReal (z ^ 2 + s ^ 2) else 0)) =
          ∫⁻ s in Ioc 0 (z * r), ENNReal.ofReal (s ^ (n - 1) * (z ^ 2 + s ^ 2)) := by
        rw [← lintegral_indicator measurableSet_Ioi, ← lintegral_indicator measurableSet_Ioc]
        refine lintegral_congr fun s => ?_
        by_cases hs1 : 0 < s
        · by_cases hs2 : s ≤ z * r
          · simp [Set.mem_Ioi, Set.mem_Ioc, hs1, hs2, hz,
              ENNReal.ofReal_mul (pow_nonneg hs1.le _)]
          · simp [Set.mem_Ioi, Set.mem_Ioc, hs1, hs2, hz]
        · simp [Set.mem_Ioi, Set.mem_Ioc, hs1]
      rw [hset]
      have hint : IntegrableOn (fun s : ℝ => s ^ (n - 1) * (z ^ 2 + s ^ 2)) (Ioc 0 (z * r)) volume :=
        ((continuous_pow (n - 1)).mul (continuous_const.add (continuous_pow 2))).integrableOn_Ioc
      have hnn : 0 ≤ᵐ[volume.restrict (Ioc 0 (z * r))] (fun s : ℝ => s ^ (n - 1) * (z ^ 2 + s ^ 2)) := by
        filter_upwards [ae_restrict_mem measurableSet_Ioc] with s hs
        exact mul_nonneg (pow_nonneg hs.1.le _) (by positivity)
      rw [← ofReal_integral_eq_lintegral_ofReal hint hnn,
        ← intervalIntegral.integral_of_le hzr]
      congr 1
      have hsplit : (fun s : ℝ => s ^ (n - 1) * (z ^ 2 + s ^ 2)) =
          fun s => z ^ 2 * s ^ (n - 1) + s ^ (n + 1) := by
        ext s
        have hpow : s ^ (n - 1) * s ^ 2 = s ^ (n + 1) := by
          rw [← pow_add]; congr 1; omega
        linarith [mul_add (s ^ (n - 1)) (z ^ 2) (s ^ 2)]
      have hci1 : IntervalIntegrable (fun s : ℝ => z ^ 2 * s ^ (n - 1)) volume 0 (z * r) :=
        Continuous.intervalIntegrable (by fun_prop) _ _
      have hci2 : IntervalIntegrable (fun s : ℝ => s ^ (n + 1)) volume 0 (z * r) :=
        Continuous.intervalIntegrable (by fun_prop) _ _
      rw [hsplit, intervalIntegral.integral_add hci1 hci2,
        intervalIntegral.integral_const_mul, integral_pow, integral_pow]
      have hn_sub : n - 1 + 1 = n := Nat.sub_add_cancel hn
      have hn_cast : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by
        rw [Nat.cast_sub hn]; push_cast; ring
      rw [hn_sub, hn_cast, zero_pow (by omega : n ≠ 0), zero_pow (by omega : n + 1 + 1 ≠ 0),
        sub_zero, sub_zero]
      have hpow1 : (z * r) ^ n = z ^ n * r ^ n := mul_pow z r n
      have hpow2 : (z * r) ^ (n + 1 + 1) = z ^ (n + 2) * r ^ (n + 2) := by
        have : n + 1 + 1 = n + 2 := by omega
        rw [this, mul_pow]
      rw [hpow1, hpow2]
      have hzpow : z ^ 2 * z ^ n = z ^ (n + 2) := by rw [← pow_add, add_comm]
      push_cast
      have hcast : ((n : ℝ) + 1 + 1) = (n : ℝ) + 2 := by ring
      rw [hcast, mul_div_assoc, ← mul_assoc, hzpow]
      ring
    · rw [if_neg hz]
      have h0 : ∀ s : ℝ, ¬ (0 < z ∧ z ≤ h ∧ s ≤ z * r) := fun s ⟨h1, h2, _⟩ => hz ⟨h1, h2⟩
      simp [h0]
  simp_rw [hinner]
  have houter : (∫⁻ z : ℝ, if 0 < z ∧ z ≤ h then
        ENNReal.ofReal (z ^ (n + 2) * (r ^ n / (n : ℝ) + r ^ (n + 2) / ((n : ℝ) + 2))) else 0) =
      ∫⁻ z in Ioc 0 h,
        ENNReal.ofReal (z ^ (n + 2) * (r ^ n / (n : ℝ) + r ^ (n + 2) / ((n : ℝ) + 2))) := by
    rw [← lintegral_indicator measurableSet_Ioc]
    refine lintegral_congr fun z => ?_
    by_cases hz : 0 < z ∧ z ≤ h <;> simp [Set.mem_Ioc, hz]
  rw [houter]
  let C := r ^ n / (n : ℝ) + r ^ (n + 2) / ((n : ℝ) + 2)
  have hC : 0 ≤ C := by positivity
  have hint : IntegrableOn (fun z : ℝ => z ^ (n + 2) * C) (Ioc 0 h) volume :=
    ((continuous_pow (n + 2)).mul continuous_const).integrableOn_Ioc
  have hnn : 0 ≤ᵐ[volume.restrict (Ioc 0 h)] (fun z : ℝ => z ^ (n + 2) * C) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with z hz
    exact mul_nonneg (pow_nonneg hz.1.le _) hC
  rw [← ofReal_integral_eq_lintegral_ofReal hint hnn, ← intervalIntegral.integral_of_le hh.le,
    intervalIntegral.integral_mul_const, integral_pow, zero_pow (by omega : n + 2 + 1 ≠ 0), sub_zero]
  congr 1
  have h3 : n + 2 + 1 = n + 3 := by omega
  rw [h3]
  push_cast
  ring

/-- Exact 1D `lintegral` evaluation for a unit-ball sector radial slice (`volume (capOf v)`). -/
private lemma lintegral_slice_cap {n : ℕ} (hn : 1 ≤ n) {r : ℝ} (hr : 0 < r) :
    (∫⁻ z : ℝ, ∫⁻ s in Ioi (0 : ℝ),
      ENNReal.ofReal (s ^ (n - 1)) *
        (if 0 < z ∧ s ≤ z * r ∧ z ^ 2 + s ^ 2 < 1 then (1 : ℝ≥0∞) else 0)) =
    ENNReal.ofReal ((1 / ((n : ℝ) + 1)) * ∫ θ in (0 : ℝ)..(Real.arctan r), Real.sin θ ^ (n - 1)) := by
  have hd : 2 ≤ n + 1 := by omega
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  -- Step 1: linear scaling `s = z * u` for each `z > 0`
  have hstep1 : ∀ z : ℝ,
      (∫⁻ s in Ioi (0 : ℝ),
        ENNReal.ofReal (s ^ (n - 1)) *
          (if 0 < z ∧ s ≤ z * r ∧ z ^ 2 + s ^ 2 < 1 then (1 : ℝ≥0∞) else 0)) =
      ∫⁻ u in Ioc 0 r,
        ENNReal.ofReal (u ^ (n - 1)) *
          (if 0 < z ∧ z < (1 + u ^ 2) ^ (-(1 : ℝ) / 2) then ENNReal.ofReal (z ^ n) else 0) := by
    intro z
    by_cases hz : 0 < z
    · -- Rewrite LHS as full `lintegral` over `ℝ`, apply `Real.smul_map_volume_mul_left`
      let f : ℝ → ℝ≥0∞ := fun s =>
        if 0 < s ∧ s ≤ z * r ∧ z ^ 2 + s ^ 2 < 1 then ENNReal.ofReal (s ^ (n - 1)) else 0
      have hf_meas : Measurable f := by
        refine Measurable.ite ?_ ((measurable_id.pow_const _).ennreal_ofReal) measurable_const
        have h1 : MeasurableSet { s : ℝ | 0 < s } := measurableSet_Ioi
        have h2 : MeasurableSet { s : ℝ | s ≤ z * r } :=
          (isClosed_le continuous_id continuous_const).measurableSet
        have h3 : MeasurableSet { s : ℝ | z ^ 2 + s ^ 2 < 1 } :=
          (isOpen_lt (continuous_const.add (continuous_pow 2 : Continuous fun s : ℝ => s ^ 2))
            continuous_const).measurableSet
        simpa only [Set.setOf_and] using h1.inter (h2.inter h3)
      have hLHS : (∫⁻ s in Ioi (0 : ℝ),
          ENNReal.ofReal (s ^ (n - 1)) *
            (if 0 < z ∧ s ≤ z * r ∧ z ^ 2 + s ^ 2 < 1 then (1 : ℝ≥0∞) else 0)) =
          ∫⁻ s : ℝ, f s := by
        rw [← lintegral_indicator measurableSet_Ioi]
        refine lintegral_congr fun s => ?_
        by_cases hs : 0 < s
        · by_cases hc : s ≤ z * r ∧ z ^ 2 + s ^ 2 < 1 <;> simp [f, Set.mem_Ioi, hs, hz, hc]
        · simp [f, Set.mem_Ioi, hs]
      rw [hLHS]
      have hscale : (∫⁻ s : ℝ, f s) = ENNReal.ofReal z * ∫⁻ u : ℝ, f (z * u) := by
        conv_lhs => rw [← Real.smul_map_volume_mul_left hz.ne']
        rw [lintegral_smul_measure, lintegral_map hf_meas (measurable_const_mul z),
          abs_of_pos hz, smul_eq_mul]
      rw [hscale, ← lintegral_const_mul' (ENNReal.ofReal z) (fun u => f (z * u)) ENNReal.ofReal_ne_top,
        ← lintegral_indicator measurableSet_Ioc]
      refine lintegral_congr fun u => ?_
      by_cases hu : 0 < u ∧ u ≤ r
      · have hcond : z ^ 2 + (z * u) ^ 2 < 1 ↔ z < (1 + u ^ 2) ^ (-(1 : ℝ) / 2) := by
          have h1u : 0 < 1 + u ^ 2 := by positivity
          have hrhs_pos : 0 < (1 + u ^ 2) ^ (-(1 : ℝ) / 2) := Real.rpow_pos_of_pos h1u _
          have hsq : ((1 + u ^ 2) ^ (-(1 : ℝ) / 2)) ^ 2 = (1 + u ^ 2)⁻¹ := by
            rw [← Real.rpow_natCast, ← Real.rpow_mul h1u.le]
            norm_num
            exact Real.rpow_neg_one (1 + u ^ 2)
          constructor
          · intro hlt
            have hsq_lt : z ^ 2 < ((1 + u ^ 2) ^ (-(1 : ℝ) / 2)) ^ 2 := by
              rw [hsq, ← mul_lt_mul_iff_right₀ h1u, mul_inv_cancel₀ h1u.ne']
              nlinarith
            nlinarith [hz, hrhs_pos]
          · intro hlt
            have hsq_lt : z ^ 2 < ((1 + u ^ 2) ^ (-(1 : ℝ) / 2)) ^ 2 := by
              nlinarith [hz, hrhs_pos]
            rw [hsq, ← mul_lt_mul_iff_right₀ h1u, mul_inv_cancel₀ h1u.ne'] at hsq_lt
            nlinarith
        have hzu_pos : 0 < z * u := mul_pos hz hu.1
        have hzu_le : z * u ≤ z * r := mul_le_mul_of_nonneg_left hu.2 hz.le
        have hpow : z * (z * u) ^ (n - 1) = u ^ (n - 1) * z ^ n := by
          rw [mul_pow, ← mul_assoc, mul_comm z (z ^ (n - 1)), ← pow_succ, Nat.sub_add_cancel hn]
          ring
        by_cases hlt : z < (1 + u ^ 2) ^ (-(1 : ℝ) / 2)
        · have hlt' : z ^ 2 + (z * u) ^ 2 < 1 := hcond.mpr hlt
          simp only [f, hzu_pos, hzu_le, hlt', and_self, ↓reduceIte, Set.mem_Ioc, hu,
            Set.indicator_of_mem, hz, hlt]
          rw [← ENNReal.ofReal_mul hz.le, ← ENNReal.ofReal_mul (pow_nonneg hu.1.le _), hpow]
        · have hlt' : ¬ (z ^ 2 + (z * u) ^ 2 < 1) := fun h => hlt (hcond.mp h)
          simp [f, hzu_pos, hzu_le, hlt', Set.mem_Ioc, hu, hz, hlt]
      · have hnot : ¬ (0 < z * u ∧ z * u ≤ z * r ∧ z ^ 2 + (z * u) ^ 2 < 1) := by
          rintro ⟨h1, h2, _⟩
          have hu1 : 0 < u := pos_of_mul_pos_right h1 hz.le
          have hu2 : u ≤ r := le_of_mul_le_mul_left h2 hz
          exact hu ⟨hu1, hu2⟩
        simp [f, hnot, Set.mem_Ioc, hu]
    · simp [hz]
  simp_rw [hstep1]
  -- Step 2: swap `z` and `u` by Tonelli (`lintegral_lintegral_swap`)
  have hswap_meas : Measurable (fun p : ℝ × ℝ =>
      ENNReal.ofReal (p.2 ^ (n - 1)) *
        (if 0 < p.1 ∧ p.1 < (1 + p.2 ^ 2) ^ (-(1 : ℝ) / 2) then ENNReal.ofReal (p.1 ^ n) else 0)) := by
    refine ((measurable_snd.pow_const _).ennreal_ofReal).mul ?_
    refine Measurable.ite ?_ ((measurable_fst.pow_const _).ennreal_ofReal) measurable_const
    have h1 : MeasurableSet { p : ℝ × ℝ | 0 < p.1 } :=
      (isOpen_lt continuous_const continuous_fst).measurableSet
    have h2 : MeasurableSet { p : ℝ × ℝ | p.1 < (1 + p.2 ^ 2) ^ (-(1 : ℝ) / 2) } :=
      (isOpen_lt continuous_fst
        ((continuous_const.add (continuous_snd.pow 2)).rpow_const
          (fun p => Or.inl (by positivity : (1 + p.2 ^ 2) ≠ 0)))).measurableSet
    simpa only [Set.setOf_and] using h1.inter h2
  rw [lintegral_lintegral_swap hswap_meas.aemeasurable]
  -- Step 3: evaluate inner `z`-integral for each `u ∈ Ioc 0 r`
  have hinner_u : ∀ u ∈ Ioc (0 : ℝ) r,
      (∫⁻ z : ℝ, ENNReal.ofReal (u ^ (n - 1)) *
        (if 0 < z ∧ z < (1 + u ^ 2) ^ (-(1 : ℝ) / 2) then ENNReal.ofReal (z ^ n) else 0)) =
      ENNReal.ofReal ((1 / ((n : ℝ) + 1)) * (u ^ (n - 1) * (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2))) := by
    intro u hu
    let b : ℝ := (1 + u ^ 2) ^ (-(1 : ℝ) / 2)
    have h1u : 0 < 1 + u ^ 2 := by positivity
    have hb_pos : 0 < b := Real.rpow_pos_of_pos h1u _
    rw [lintegral_const_mul' (ENNReal.ofReal (u ^ (n - 1))) _ ENNReal.ofReal_ne_top]
    have hz_int : (∫⁻ z : ℝ, if 0 < z ∧ z < b then ENNReal.ofReal (z ^ n) else 0) =
        ∫⁻ z in Ioo 0 b, ENNReal.ofReal (z ^ n) := by
      rw [← lintegral_indicator measurableSet_Ioo]
      refine lintegral_congr fun z => ?_
      by_cases hz : 0 < z ∧ z < b <;> simp [Set.mem_Ioo, hz]
    rw [hz_int, Measure.restrict_congr_set Ioo_ae_eq_Ioc]
    have hint : IntegrableOn (fun z : ℝ => z ^ n) (Ioc 0 b) volume :=
      (continuous_pow n).integrableOn_Ioc
    have hnn : 0 ≤ᵐ[volume.restrict (Ioc 0 b)] (fun z : ℝ => z ^ n) := by
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with z hz
      exact pow_nonneg hz.1.le _
    rw [← ofReal_integral_eq_lintegral_ofReal hint hnn,
      ← intervalIntegral.integral_of_le hb_pos.le, integral_pow,
      zero_pow (Nat.succ_ne_zero n), sub_zero]
    rw [← ENNReal.ofReal_mul (pow_nonneg hu.1.le _)]
    congr 1
    have hb_pow : b ^ (n + 1) = (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2) := by
      dsimp [b]
      rw [← Real.rpow_natCast, ← Real.rpow_mul h1u.le]
      congr 1; ring
    rw [hb_pow]
    push_cast
    ring
  rw [setLIntegral_congr_fun measurableSet_Ioc hinner_u]
  -- Step 4: evaluate `u`-integral by 1D FTC (`coneSolidAngle_hasDerivAt`)
  have hcont_u : Continuous (fun u : ℝ =>
      (1 / ((n : ℝ) + 1)) * (u ^ (n - 1) * (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2))) := by
    refine continuous_const.mul ((continuous_pow (n - 1)).mul ?_)
    have hbase : Continuous (fun u : ℝ => 1 + u ^ 2) := by fun_prop
    exact hbase.rpow_const (fun u => Or.inl (by positivity : (1 + u ^ 2) ≠ 0))
  have hnn_u : 0 ≤ᵐ[volume.restrict (Ioc 0 r)] (fun u : ℝ =>
      (1 / ((n : ℝ) + 1)) * (u ^ (n - 1) * (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2))) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with u hu
    have h1u : 0 < 1 + u ^ 2 := by positivity
    have hpow : 0 ≤ (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2) := (Real.rpow_pos_of_pos h1u _).le
    have hun : 0 ≤ u ^ (n - 1) := pow_nonneg hu.1.le _
    positivity
  rw [← ofReal_integral_eq_lintegral_ofReal hcont_u.integrableOn_Ioc hnn_u,
    ← intervalIntegral.integral_of_le hr.le, intervalIntegral.integral_const_mul]
  congr 2
  have hFTC : ∀ u ∈ Set.uIcc (0 : ℝ) r,
      HasDerivAt (fun x : ℝ => ∫ θ in (0 : ℝ)..(Real.arctan x), Real.sin θ ^ (n - 1))
        (u ^ (n - 1) * (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2)) u := by
    intro u hu
    rw [Set.uIcc_of_le hr.le] at hu
    have hcont_s : Continuous (fun θ : ℝ => Real.sin θ ^ (n - 1)) := by fun_prop
    have hd1 : HasDerivAt (fun x : ℝ => ∫ θ in (0 : ℝ)..(Real.arctan x), Real.sin θ ^ (n - 1))
        (Real.sin (Real.arctan u) ^ (n - 1) * (1 / (1 + u ^ 2))) u :=
      (intervalIntegral.integral_hasDerivAt_right (hcont_s.intervalIntegrable _ _)
        hcont_s.stronglyMeasurable.stronglyMeasurableAtFilter hcont_s.continuousAt).comp u
        (Real.hasDerivAt_arctan u)
    convert hd1 using 1
    have h1u : 0 < 1 + u ^ 2 := by positivity
    rw [Real.sin_arctan, div_pow]
    have hsq : Real.sqrt (1 + u ^ 2) ^ (n - 1) = (1 + u ^ 2) ^ (((n - 1 : ℕ) : ℝ) / 2) := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul h1u.le]
      congr 1; ring
    rw [hsq]
    have hpow : (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2) =
        ((1 + u ^ 2) ^ (((n - 1 : ℕ) : ℝ) / 2))⁻¹ * (1 + u ^ 2)⁻¹ := by
      rw [← Real.rpow_neg h1u.le, ← Real.rpow_neg_one (1 + u ^ 2), ← Real.rpow_add h1u]
      congr 1
      have hcast : ((n - 1 : ℕ) : ℝ) = (n : ℝ) - 1 := Nat.cast_sub hn
      rw [hcast]; push_cast; ring
    rw [hpow]; ring
  have hcont_d : Continuous (fun u : ℝ => u ^ (n - 1) * (1 + u ^ 2) ^ (-((n + 1 : ℕ) : ℝ) / 2)) := by
    have hbase : Continuous (fun u : ℝ => 1 + u ^ 2) := by fun_prop
    exact (continuous_pow (n - 1)).mul
      (hbase.rpow_const (fun u => Or.inl (by positivity : (1 + u ^ 2) ≠ 0)))
  have heval := intervalIntegral.integral_eq_sub_of_hasDerivAt hFTC (hcont_d.intervalIntegrable 0 r)
  simpa [Real.arctan_zero] using heval

/-- Per-facet radial-slice representation: for each Voronoi-relevant `v ∈ S_rel` in dimension
`d = n + 1` (`n ≥ 1`), there exists a continuous strictly positive radial function `ρ` on
`S^(n-1)` representing `Vol(P_v)`, `∫_{P_v} ‖x‖^2`, and `(n+1) Vol(K_v)` as averages over
`μS = volume.toSphere` on `E' = EuclideanSpace ℝ (Fin n)`. -/
private lemma facet_radial_representation {n : ℕ} (hn : 1 ≤ n)
    (B : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ) (hdet : B.det ≠ 0)
    {v : EuclideanSpace ℝ (Fin (n + 1))}
    (hv : v ∈ (voronoiRelevant_finite B hdet).toFinset) :
    let E' := EuclideanSpace ℝ (Fin n)
    let μS : Measure (Metric.sphere (0 : E') 1) := (volume : Measure E').toSphere
    let S_rel := (voronoiRelevant_finite B hdet).toFinset
    let h := ‖v‖ / 2
    ∃ ρ : Metric.sphere (0 : E') 1 → ℝ,
      Continuous ρ ∧
      (∀ ω, 0 < ρ ω) ∧
      volume.real (voronoiPyr S_rel v) = h ^ (n + 1) * ⨍ ω, coneVol (n + 1) (ρ ω) ∂μS ∧
      (∫ x in voronoiPyr S_rel v, ‖x‖ ^ 2) =
        ((n + 1 : ℕ) : ℝ) * h ^ (n + 3) *
          ⨍ ω, (coneVol (n + 1) (ρ ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
            coneNSMByRadius (n + 1) (ρ ω) ∂μS ∧
      ((n + 1 : ℕ) : ℝ) * volume.real (voronoiCap S_rel v) =
        ⨍ ω, coneSolidAngle (n + 1) (ρ ω) ∂μS := by
  intro E' μS S_rel h
  have hd : 2 ≤ n + 1 := by omega
  have hv_rel : IsVoronoiRelevant B v := (voronoiRelevant_finite B hdet).mem_toFinset.mp hv
  have hv0 : v ≠ 0 := hv_rel.2.1
  have hv_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv0
  have hh_pos : 0 < h := by dsimp [h]; positivity
  haveI : Nontrivial E' := Module.nontrivial_of_finrank_pos (R := ℝ) (by rw [finrank_euclideanSpace_fin]; omega)
  have hμS_univ : μS.real Set.univ = (n : ℝ) * unitBallVol n := by
    dsimp [μS]
    rw [Measure.toSphere_real_apply_univ, finrank_euclideanSpace_fin,
      volume_real_ball_euclidean_eq_unitBallVol n hn]
  have hμS_pos : 0 < μS.real Set.univ := by
    rw [hμS_univ]
    have : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
    exact mul_pos this (unitBallVol_pos n)
  have hμS_ne : μS Set.univ ≠ 0 := by
    intro h0; simp [Measure.real, h0] at hμS_pos
  haveI : NeZero μS := ⟨by intro h0; exact hμS_ne (by simp [h0])⟩
  -- Step 1: Extend `e₀ = ‖v‖⁻¹ • v` to an orthonormal basis `b` of `ℝ^(n+1)`
  let e₀ : EuclideanSpace ℝ (Fin (n + 1)) := ‖v‖⁻¹ • v
  have he₀_norm : ‖e₀‖ = 1 := by
    simp [e₀, norm_smul, hv_pos.ne']
  have horth : Orthonormal ℝ (({(0 : Fin (n + 1))} : Set (Fin (n + 1))).domRestrict
      (fun _ : Fin (n + 1) => e₀)) := by
    rw [orthonormal_iff_ite]
    intro ⟨i, hi⟩ ⟨j, hj⟩
    simp only [Set.mem_singleton_iff] at hi hj
    have hij' : i = j := hi.trans hj.symm
    have hij : (⟨i, hi⟩ : ({(0 : Fin (n + 1))} : Set (Fin (n + 1)))) = ⟨j, hj⟩ :=
      Subtype.ext hij'
    simp [hij, real_inner_self_eq_norm_sq, he₀_norm]
  obtain ⟨b, hb0⟩ := horth.exists_orthonormalBasis_extension_of_card_eq
    (by simp [finrank_euclideanSpace_fin])
  have hb_zero : b 0 = e₀ := hb0 0 (Set.mem_singleton 0)
  -- Step 2: Construct measure-preserving coordinate equivalence `Φ : ℝ × E' ≃ᵐ ℝ^(n+1)`
  let e1 : ℝ × E' ≃ᵐ ℝ × (Fin n → ℝ) :=
    (MeasurableEquiv.refl ℝ).prodCongr (MeasurableEquiv.toLp 2 (Fin n → ℝ)).symm
  let e2 : ℝ × (Fin n → ℝ) ≃ᵐ (Fin (n + 1) → ℝ) :=
    (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm
  let e3 : (Fin (n + 1) → ℝ) ≃ᵐ EuclideanSpace ℝ (Fin (n + 1)) :=
    MeasurableEquiv.toLp 2 (Fin (n + 1) → ℝ)
  let e4 : EuclideanSpace ℝ (Fin (n + 1)) ≃ᵐ EuclideanSpace ℝ (Fin (n + 1)) :=
    b.measurableEquiv.symm
  let Φ : ℝ × E' ≃ᵐ EuclideanSpace ℝ (Fin (n + 1)) :=
    ((e1.trans e2).trans e3).trans e4
  have hΦ_mp : MeasurePreserving Φ (volume.prod volume) volume := by
    have h1 : MeasurePreserving e1 (volume.prod volume) (volume.prod volume) :=
      (MeasurePreserving.id volume).prod (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp (Fin n))
    have h2 : MeasurePreserving e2 (volume.prod volume) volume :=
      (volume_preserving_piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm
    have h3 : MeasurePreserving e3 volume volume :=
      (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp (Fin (n + 1))).symm
    have h4 : MeasurePreserving e4 volume volume := b.measurePreserving_repr_symm
    exact h4.comp (h3.comp (h2.comp h1))
  -- Exact formulas for `Φ (z, y)`
  let L_v_lin : E' →ₗ[ℝ] EuclideanSpace ℝ (Fin (n + 1)) :=
    { toFun := fun y => ∑ j : Fin n, y j • b j.succ
      map_add' := fun x y => by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [PiLp.add_apply, add_smul]
      map_smul' := fun s y => by
        rw [RingHom.id_apply, Finset.smul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [PiLp.smul_apply, smul_eq_mul, smul_smul] }
  let L_v : E' → EuclideanSpace ℝ (Fin (n + 1)) := L_v_lin
  have hrepr_symm : ∀ x : EuclideanSpace ℝ (Fin (n + 1)), b.repr.symm x = ∑ i, x i • b i := by
    intro x
    apply b.repr.injective
    rw [LinearIsometryEquiv.apply_symm_apply, map_sum]
    ext j
    simp [b.repr_self, Pi.single_apply]
  have hΦ_eq : ∀ (z : ℝ) (y : E'),
      Φ (z, y) = b.repr.symm (WithLp.toLp 2 (Fin.cons z y.ofLp)) := by
    intro z y
    have h321 : e3 (e2 (e1 (z, y))) = WithLp.toLp 2 (Fin.cons z y.ofLp) := by
      change WithLp.toLp 2 ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm (z, y.ofLp)) =
        WithLp.toLp 2 (Fin.cons z y.ofLp)
      simp only [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv,
        Equiv.coe_fn_mk, Fin.insertNth_zero, cast_eq]
    rw [show Φ (z, y) = e4 (e3 (e2 (e1 (z, y)))) from rfl, h321]
    rfl
  have hΦ_apply : ∀ (z : ℝ) (y : E'),
      Φ (z, y) = z • e₀ + L_v y := by
    intro z y
    rw [hΦ_eq, hrepr_symm, Fin.sum_univ_succ]
    simp [hb_zero, L_v, L_v_lin]
  have hΦ_norm_sq : ∀ (z : ℝ) (y : E'), ‖Φ (z, y)‖ ^ 2 = z ^ 2 + ‖y‖ ^ 2 := by
    intro z y
    rw [hΦ_eq, LinearIsometryEquiv.norm_map, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq,
      Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ, Real.norm_eq_abs, sq_abs]
  have hΦ_inner_v : ∀ (z : ℝ) (y : E'), ⟪Φ (z, y), v⟫ = ‖v‖ * z := by
    intro z y
    have hv_eq : v = ‖v‖ • b 0 := by
      rw [hb_zero]; simp [e₀, hv_pos.ne']
    rw [hΦ_apply, hv_eq, real_inner_smul_right, inner_add_left, real_inner_smul_left e₀ (b 0) z]
    have hsum0 : ⟪L_v y, b 0⟫ = 0 := by
      dsimp [L_v, L_v_lin]
      rw [sum_inner]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [real_inner_smul_left, b.orthonormal.2 (Fin.succ_ne_zero j), mul_zero]
    rw [hsum0, add_zero, hb_zero, real_inner_self_eq_norm_sq, he₀_norm, one_pow, mul_one,
      norm_smul, Real.norm_of_nonneg hv_pos.le, he₀_norm, mul_one, mul_comm]
  have hL_cont : Continuous L_v := L_v_lin.continuous_of_finiteDimensional
  have hL_smul : ∀ (s : ℝ) (y : E'), L_v (s • y) = s • L_v y := fun s y => L_v_lin.map_smul s y
  -- Step 3: Define `σ` and `ρ = σ⁻¹` on `S^(n-1)`
  have hcard : 2 * (n + 1) ≤ S_rel.card := by
    have h1 := minkowski_voronoi_facet_lower_bound (n + 1) (by omega) B hdet
    unfold voronoiFacetCount at h1
    rwa [Set.ncard_eq_toFinset_card _ (voronoiRelevant_finite B hdet)] at h1
  have herase_ne : (S_rel.erase v).Nonempty := by
    have hadd : (S_rel.erase v).card + 1 = S_rel.card := Finset.card_erase_add_one hv
    exact Finset.card_pos.mp (by omega)
  let a_w : EuclideanSpace ℝ (Fin (n + 1)) → ℝ := fun w => 2 / ‖v‖ - 2 * ⟪e₀, w⟫ / ‖w‖ ^ 2
  have ha_pos : ∀ w ∈ S_rel.erase v, 0 < a_w w := by
    intro w hw
    have hwS : w ∈ S_rel := Finset.mem_of_mem_erase hw
    have hwne : w ≠ v := Finset.ne_of_mem_erase hw
    exact voronoiRelevant_a_pos B hv_rel ((voronoiRelevant_finite B hdet).mem_toFinset.mp hwS) hwne
  let σ : Metric.sphere (0 : E') 1 → ℝ := fun ω =>
    (S_rel.erase v).sup' herase_ne (fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w)
  have hσ_cont : Continuous σ := by
    have hcont_sup : ∀ (T : Finset (EuclideanSpace ℝ (Fin (n + 1)))) (hT : T.Nonempty),
        Continuous (fun ω : Metric.sphere (0 : E') 1 =>
          T.sup' hT (fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w)) := by
      intro T
      induction T using Finset.induction_on with
      | empty => intro hT; exact absurd hT Finset.not_nonempty_empty
      | insert a s has ih =>
        intro hT
        by_cases hs : s.Nonempty
        · have hEq : (fun ω : Metric.sphere (0 : E') 1 =>
              (insert a s).sup' hT (fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w)) =
              fun ω => max ((2 * ⟪L_v ω.1, a⟫ / ‖a‖ ^ 2) / a_w a)
                (s.sup' hs (fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w)) := by
            ext ω; exact Finset.sup'_insert hs _
          rw [hEq]
          exact (((continuous_const.mul ((hL_cont.comp continuous_subtype_val).inner continuous_const)).div_const _).div_const _).max (ih hs)
        · rw [Finset.not_nonempty_iff_eq_empty] at hs
          subst hs
          have hEq : (fun ω : Metric.sphere (0 : E') 1 =>
              (insert a ∅ : Finset _).sup' hT (fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w)) =
              fun ω => (2 * ⟪L_v ω.1, a⟫ / ‖a‖ ^ 2) / a_w a := by
            ext ω; exact Finset.sup'_singleton _
          rw [hEq]
          exact (((continuous_const.mul ((hL_cont.comp continuous_subtype_val).inner continuous_const)).div_const _).div_const _)
    exact hcont_sup (S_rel.erase v) herase_ne
  have hσ_pos : ∀ ω : Metric.sphere (0 : E') 1, 0 < σ ω := by
    intro ω
    by_contra hle
    push_neg at hle
    obtain ⟨R, _, hcov⟩ := lattice_covering_radius B hdet
    have hV_eq := voronoiCell_eq_iInter_relevant B hdet
    have hray : ∀ r : ℝ, 0 ≤ r → Φ (h, (h * r) • ω.1) ∈ voronoiCell B := by
      intro r hr
      rw [hV_eq, Set.mem_iInter₂]
      intro w hw_rel
      have hwS : w ∈ S_rel := (voronoiRelevant_finite B hdet).mem_toFinset.mpr hw_rel
      show ‖Φ (h, (h * r) • ω.1)‖ ≤ ‖Φ (h, (h * r) • ω.1) - w‖
      rw [norm_le_norm_sub_iff_inner_le]
      by_cases hwv : w = v
      · subst hwv
        rw [hΦ_inner_v]
        dsimp [h]; ring_nf; exact le_rfl
      · have hwE : w ∈ S_rel.erase v := Finset.mem_erase.mpr ⟨hwv, hwS⟩
        have haw : 0 < a_w w := ha_pos w hwE
        have hbw : (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w ≤ 0 :=
          le_trans (Finset.le_sup' (f := fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w) hwE) hle
        have hbw_le : 2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2 ≤ 0 := by
          by_contra hgt; push_neg at hgt
          have : 0 < (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w := div_pos hgt haw
          linarith
        have hhw : 0 < ‖w‖ ^ 2 := pow_pos (norm_pos_iff.mpr hw_rel.2.1) 2
        have hinner_eq : 2 * ⟪Φ (h, (h * r) • ω.1), w⟫ / ‖w‖ ^ 2 =
            h * (2 * ⟪e₀, w⟫ / ‖w‖ ^ 2 + r * (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2)) := by
          rw [hΦ_apply, hL_smul, inner_add_left, real_inner_smul_left e₀ w,
            real_inner_smul_left (L_v ω.1) w]
          ring
        have hle1 : 2 * ⟪Φ (h, (h * r) • ω.1), w⟫ / ‖w‖ ^ 2 ≤ 1 := by
          rw [hinner_eq]
          have h1 : 2 * ⟪e₀, w⟫ / ‖w‖ ^ 2 < 2 / ‖v‖ := by dsimp [a_w] at haw; linarith
          have h2 : r * (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hr hbw_le
          have h3 : h * (2 / ‖v‖) = 1 := by dsimp [h]; field_simp [hv_pos.ne']
          nlinarith [hh_pos]
        exact (div_le_one hhw).mp hle1
    let r := (R + 1) / h
    have hr : 0 ≤ r := by positivity
    have hbd := voronoiCell_norm_le B hcov (hray r hr)
    have hnsq := hΦ_norm_sq h ((h * r) • ω.1)
    have hω_norm : ‖ω.1‖ = 1 := mem_sphere_zero_iff_norm.mp ω.2
    have hnorm_ge : h * r ≤ ‖Φ (h, (h * r) • ω.1)‖ := by
      have hsq_le : (h * r) ^ 2 ≤ ‖Φ (h, (h * r) • ω.1)‖ ^ 2 := by
        rw [hnsq, norm_smul, hω_norm, mul_one, Real.norm_of_nonneg (by positivity)]
        nlinarith
      nlinarith [norm_nonneg (Φ (h, (h * r) • ω.1)), mul_nonneg hh_pos.le hr]
    have hhr : h * r = R + 1 := mul_div_cancel₀ _ hh_pos.ne'
    linarith
  let ρ : Metric.sphere (0 : E') 1 → ℝ := fun ω => (σ ω)⁻¹
  have hρ_cont : Continuous ρ := hσ_cont.inv₀ (fun ω => (hσ_pos ω).ne')
  have hρ_pos : ∀ ω, 0 < ρ ω := fun ω => inv_pos.mpr (hσ_pos ω)
  -- Step 4: Exact membership characterization of `Φ (z, s • ω.1)` in `voronoiCone S_rel v`
  have hcone_iff : ∀ (z : ℝ) (ω : Metric.sphere (0 : E') 1) (s : ℝ), 0 < z → 0 < s →
      (Φ (z, s • ω.1) ∈ voronoiCone S_rel v ↔ s ≤ z * ρ ω) := by
    intro z ω s hz hs
    have hxv : 0 < ⟪Φ (z, s • ω.1), v⟫ := by rw [hΦ_inner_v]; exact mul_pos hv_pos hz
    have hxv_val : 2 * ⟪Φ (z, s • ω.1), v⟫ / ‖v‖ ^ 2 = z * (2 / ‖v‖) := by
      rw [hΦ_inner_v]; field_simp [hv_pos.ne']
    constructor
    · intro hmem
      have hle_σ : σ ω ≤ z / s := by
        refine Finset.sup'_le herase_ne _ fun w hwE => ?_
        have hwS : w ∈ S_rel := Finset.mem_of_mem_erase hwE
        have haw : 0 < a_w w := ha_pos w hwE
        have hmw := hmem.2 w hwS
        rw [hxv_val] at hmw
        have hlhs : 2 * ⟪Φ (z, s • ω.1), w⟫ / ‖w‖ ^ 2 =
            z * (2 * ⟪e₀, w⟫ / ‖w‖ ^ 2) + s * (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) := by
          rw [hΦ_apply, hL_smul, inner_add_left, real_inner_smul_left e₀ w,
            real_inner_smul_left (L_v ω.1) w]
          ring
        rw [hlhs] at hmw
        have hineq : s * (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) ≤ z * a_w w := by
          dsimp [a_w]; linarith
        rw [div_le_div_iff₀ haw hs]
        linarith
      dsimp [ρ]
      rw [le_mul_inv_iff₀ (hσ_pos ω)]
      have := (le_div_iff₀ hs).mp hle_σ
      linarith
    · intro hs_le
      refine ⟨hxv, fun w hwS => ?_⟩
      by_cases hwv : w = v
      · subst hwv; exact le_rfl
      · have hwE : w ∈ S_rel.erase v := Finset.mem_erase.mpr ⟨hwv, hwS⟩
        have haw : 0 < a_w w := ha_pos w hwE
        have hbw_le : (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w ≤ σ ω :=
          Finset.le_sup' (f := fun w => (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w) hwE
        have hσ_le : σ ω ≤ z / s := by
          rw [le_div_iff₀ hs]
          have := (le_mul_inv_iff₀ (hσ_pos ω)).mp hs_le
          linarith
        have h1 : (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) / a_w w ≤ z / s := le_trans hbw_le hσ_le
        have h2 : s * (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) ≤ z * a_w w := by
          have := (div_le_div_iff₀ haw hs).mp h1
          linarith
        rw [hxv_val]
        have hlhs : 2 * ⟪Φ (z, s • ω.1), w⟫ / ‖w‖ ^ 2 =
            z * (2 * ⟪e₀, w⟫ / ‖w‖ ^ 2) + s * (2 * ⟪L_v ω.1, w⟫ / ‖w‖ ^ 2) := by
          rw [hΦ_apply, hL_smul, inner_add_left, real_inner_smul_left e₀ w,
            real_inner_smul_left (L_v ω.1) w]
          ring
        rw [hlhs]
        dsimp [a_w] at h2
        linarith
  -- Step 5: Compute the three integrals using `hΦ_mp` and `lintegral_prod_polar`
  refine ⟨ρ, hρ_cont, hρ_pos, ?_, ?_, ?_⟩
  · -- (a) Volume of `voronoiPyr S_rel v`
    have hvol_lint : volume (voronoiPyr S_rel v) =
        ∫⁻ ω : Metric.sphere (0 : E') 1,
          ENNReal.ofReal (h ^ (n + 1) * (ρ ω) ^ n / ((n : ℝ) * ((n : ℝ) + 1))) ∂μS := by
      rw [← hΦ_mp.measure_preimage (measurableSet_voronoiPyr S_rel v).nullMeasurableSet,
        ← lintegral_indicator_one (Φ.measurable (measurableSet_voronoiPyr S_rel v))]
      let G : ℝ → Metric.sphere (0 : E') 1 → ℝ → ℝ≥0∞ := fun z ω s =>
        if 0 < z ∧ z ≤ h ∧ s ≤ z * ρ ω then 1 else 0
      have hG_meas : Measurable (fun p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) =>
          G p.1 p.2.1 p.2.2.1) := by
        refine Measurable.ite ?_ measurable_const measurable_const
        have h1 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | 0 < p.1 } :=
          (isOpen_lt continuous_const continuous_fst).measurableSet
        have h2 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | p.1 ≤ h } :=
          (isClosed_le continuous_fst continuous_const).measurableSet
        have h3 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | p.2.2.1 ≤ p.1 * ρ p.2.1 } :=
          (isClosed_le (continuous_subtype_val.comp (continuous_snd.comp continuous_snd))
            (continuous_fst.mul (hρ_cont.comp (continuous_fst.comp continuous_snd)))).measurableSet
        simpa only [Set.setOf_and] using h1.inter (h2.inter h3)
      have h_ae : (Φ ⁻¹' voronoiPyr S_rel v).indicator 1 =ᵐ[volume.prod volume]
          fun p : ℝ × E' =>
            if hy : p.2 = 0 then 0 else G p.1 (homeomorphUnitSphereProd E' ⟨p.2, hy⟩).1 ‖p.2‖ := by
        have hzero : (volume.prod volume : Measure (ℝ × E')) (Set.univ ×ˢ ({0} : Set E')) = 0 := by
          rw [Measure.prod_prod, measure_singleton, mul_zero]
        filter_upwards [compl_mem_ae_iff.mpr hzero] with ⟨z, y⟩ hy_mem
        have hy0 : y ≠ 0 := by simpa using hy_mem
        simp only [hy0, ↓reduceDIte]
        set ω := (homeomorphUnitSphereProd E' ⟨y, hy0⟩).1
        set s := ‖y‖
        have hs : 0 < s := norm_pos_iff.mpr hy0
        have hy_eq : y = s • ω.1 := by
          have hω : ω.1 = ‖y‖⁻¹ • y := by simp [ω, homeomorphUnitSphereProd_apply_fst_coe]
          rw [hω, smul_inv_smul₀ hs.ne']
        have hiff : Φ (z, y) ∈ voronoiPyr S_rel v ↔ 0 < z ∧ z ≤ h ∧ s ≤ z * ρ ω := by
          rw [hy_eq]
          constructor
          · rintro ⟨hcx, hle⟩
            have hz : 0 < z := by
              have h1 := hcx.1; rw [hΦ_inner_v] at h1
              exact pos_of_mul_pos_right h1 hv_pos.le
            have hzh : z ≤ h := by
              have hle' : 2 * ⟪Φ (z, s • ω.1), v⟫ ≤ ‖v‖ ^ 2 := hle
              rw [hΦ_inner_v] at hle'
              dsimp [h]; nlinarith [hv_pos]
            exact ⟨hz, hzh, (hcone_iff z ω s hz hs).mp hcx⟩
          · rintro ⟨hz, hzh, hsle⟩
            refine ⟨(hcone_iff z ω s hz hs).mpr hsle, ?_⟩
            show 2 * ⟪Φ (z, s • ω.1), v⟫ ≤ ‖v‖ ^ 2
            rw [hΦ_inner_v]
            dsimp [h] at hzh; nlinarith [hv_pos]
        by_cases hm : Φ (z, y) ∈ voronoiPyr S_rel v
        · simp [G, hm, hiff.mp hm]
        · have hnot : ¬ (0 < z ∧ z ≤ h ∧ s ≤ z * ρ ω) := fun h' => hm (hiff.mpr h')
          simp [G, hm, hnot]
      rw [lintegral_congr_ae h_ae, lintegral_prod_polar hn G hG_meas]
      refine lintegral_congr fun ω => ?_
      exact lintegral_slice_vol hn hh_pos (hρ_pos ω)
    rw [Measure.real, hvol_lint]
    have hcont_f : Continuous (fun ω : Metric.sphere (0 : E') 1 =>
        h ^ (n + 1) * (ρ ω) ^ n / ((n : ℝ) * ((n : ℝ) + 1))) :=
      (continuous_const.mul (hρ_cont.pow n)).div_const _
    have hint_f : Integrable (fun ω : Metric.sphere (0 : E') 1 =>
        h ^ (n + 1) * (ρ ω) ^ n / ((n : ℝ) * ((n : ℝ) + 1))) μS :=
      hcont_f.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hnn_f : 0 ≤ᵐ[μS] fun ω => h ^ (n + 1) * (ρ ω) ^ n / ((n : ℝ) * ((n : ℝ) + 1)) :=
      Eventually.of_forall fun ω => by
        have := hρ_pos ω; positivity
    rw [← ofReal_integral_eq_lintegral_ofReal hint_f hnn_f,
      ENNReal.toReal_ofReal (integral_nonneg fun ω => by have := hρ_pos ω; positivity)]
    rw [average_eq, smul_eq_mul, inv_mul_eq_div, ← integral_div, ← integral_const_mul]
    refine integral_congr_ae (Eventually.of_forall fun ω => ?_)
    unfold coneVol
    rw [hμS_univ]
    have hne_n : (n : ℝ) ≠ 0 := by exact_mod_cast (by omega : n ≠ 0)
    have hne_n1 : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    have hne_v : unitBallVol n ≠ 0 := (unitBallVol_pos n).ne'
    have hsub : n + 1 - 1 = n := Nat.add_sub_cancel n 1
    rw [hsub]
    push_cast
    field_simp [hne_n, hne_v]
  · -- (b) Second moment `∫ x in voronoiPyr S_rel v, ‖x‖^2`
    have hmom_lint : (∫⁻ x in voronoiPyr S_rel v, ENNReal.ofReal (‖x‖ ^ 2)) =
        ∫⁻ ω : Metric.sphere (0 : E') 1,
          ENNReal.ofReal ((h ^ (n + 3) / ((n : ℝ) + 3)) *
            ((ρ ω) ^ n / (n : ℝ) + (ρ ω) ^ (n + 2) / ((n : ℝ) + 2))) ∂μS := by
      rw [← lintegral_indicator (measurableSet_voronoiPyr S_rel v),
        ← hΦ_mp.lintegral_comp_emb Φ.measurableEmbedding]
      let G : ℝ → Metric.sphere (0 : E') 1 → ℝ → ℝ≥0∞ := fun z ω s =>
        if 0 < z ∧ z ≤ h ∧ s ≤ z * ρ ω then ENNReal.ofReal (z ^ 2 + s ^ 2) else 0
      have hG_meas : Measurable (fun p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) =>
          G p.1 p.2.1 p.2.2.1) := by
        refine Measurable.ite ?_ ?_ measurable_const
        · have h1 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | 0 < p.1 } :=
            (isOpen_lt continuous_const continuous_fst).measurableSet
          have h2 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | p.1 ≤ h } :=
            (isClosed_le continuous_fst continuous_const).measurableSet
          have h3 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | p.2.2.1 ≤ p.1 * ρ p.2.1 } :=
            (isClosed_le (continuous_subtype_val.comp (continuous_snd.comp continuous_snd))
              (continuous_fst.mul (hρ_cont.comp (continuous_fst.comp continuous_snd)))).measurableSet
          simpa only [Set.setOf_and] using h1.inter (h2.inter h3)
        · exact ((measurable_fst.pow_const 2).add
            ((measurable_subtype_coe.comp (measurable_snd.comp measurable_snd)).pow_const 2)).ennreal_ofReal
      have h_ae : (fun p : ℝ × E' => (voronoiPyr S_rel v).indicator (fun x => ENNReal.ofReal (‖x‖ ^ 2)) (Φ p)) =ᵐ[volume.prod volume]
          fun p : ℝ × E' =>
            if hy : p.2 = 0 then 0 else G p.1 (homeomorphUnitSphereProd E' ⟨p.2, hy⟩).1 ‖p.2‖ := by
        have hzero : (volume.prod volume : Measure (ℝ × E')) (Set.univ ×ˢ ({0} : Set E')) = 0 := by
          rw [Measure.prod_prod, measure_singleton, mul_zero]
        filter_upwards [compl_mem_ae_iff.mpr hzero] with ⟨z, y⟩ hy_mem
        have hy0 : y ≠ 0 := by simpa using hy_mem
        simp only [hy0, ↓reduceDIte]
        set ω := (homeomorphUnitSphereProd E' ⟨y, hy0⟩).1
        set s := ‖y‖
        have hs : 0 < s := norm_pos_iff.mpr hy0
        have hy_eq : y = s • ω.1 := by
          have hω : ω.1 = ‖y‖⁻¹ • y := by simp [ω, homeomorphUnitSphereProd_apply_fst_coe]
          rw [hω, smul_inv_smul₀ hs.ne']
        have hiff : Φ (z, y) ∈ voronoiPyr S_rel v ↔ 0 < z ∧ z ≤ h ∧ s ≤ z * ρ ω := by
          rw [hy_eq]
          constructor
          · rintro ⟨hcx, hle⟩
            have hz : 0 < z := by
              have h1 := hcx.1; rw [hΦ_inner_v] at h1
              exact pos_of_mul_pos_right h1 hv_pos.le
            have hzh : z ≤ h := by
              have hle' : 2 * ⟪Φ (z, s • ω.1), v⟫ ≤ ‖v‖ ^ 2 := hle
              rw [hΦ_inner_v] at hle'
              dsimp [h]; nlinarith [hv_pos]
            exact ⟨hz, hzh, (hcone_iff z ω s hz hs).mp hcx⟩
          · rintro ⟨hz, hzh, hsle⟩
            refine ⟨(hcone_iff z ω s hz hs).mpr hsle, ?_⟩
            show 2 * ⟪Φ (z, s • ω.1), v⟫ ≤ ‖v‖ ^ 2
            rw [hΦ_inner_v]
            dsimp [h] at hzh; nlinarith [hv_pos]
        by_cases hm : Φ (z, y) ∈ voronoiPyr S_rel v
        · have hcond := hiff.mp hm
          simp only [Set.indicator_of_mem hm, G, hcond, and_self, ↓reduceIte, hΦ_norm_sq, s]
        · have hnot : ¬ (0 < z ∧ z ≤ h ∧ s ≤ z * ρ ω) := fun h' => hm (hiff.mpr h')
          simp [G, hm, hnot]
      rw [lintegral_congr_ae h_ae, lintegral_prod_polar hn G hG_meas]
      refine lintegral_congr fun ω => ?_
      exact lintegral_slice_mom2 hn hh_pos (hρ_pos ω)
    rw [integral_eq_lintegral_of_nonneg_ae (Eventually.of_forall fun x => sq_nonneg ‖x‖)
      (continuous_norm.pow 2).aestronglyMeasurable, hmom_lint]
    have hcont_f : Continuous (fun ω : Metric.sphere (0 : E') 1 =>
        (h ^ (n + 3) / ((n : ℝ) + 3)) *
          ((ρ ω) ^ n / (n : ℝ) + (ρ ω) ^ (n + 2) / ((n : ℝ) + 2))) :=
      continuous_const.mul (((hρ_cont.pow n).div_const _).add ((hρ_cont.pow (n + 2)).div_const _))
    have hint_f : Integrable (fun ω : Metric.sphere (0 : E') 1 =>
        (h ^ (n + 3) / ((n : ℝ) + 3)) *
          ((ρ ω) ^ n / (n : ℝ) + (ρ ω) ^ (n + 2) / ((n : ℝ) + 2))) μS :=
      hcont_f.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hnn_f : 0 ≤ᵐ[μS] fun ω =>
        (h ^ (n + 3) / ((n : ℝ) + 3)) *
          ((ρ ω) ^ n / (n : ℝ) + (ρ ω) ^ (n + 2) / ((n : ℝ) + 2)) :=
      Eventually.of_forall fun ω => by have := hρ_pos ω; positivity
    rw [← ofReal_integral_eq_lintegral_ofReal hint_f hnn_f,
      ENNReal.toReal_ofReal (integral_nonneg fun ω => by have := hρ_pos ω; positivity)]
    rw [average_eq, smul_eq_mul, inv_mul_eq_div, ← integral_div, ← integral_const_mul]
    refine integral_congr_ae (Eventually.of_forall fun ω => ?_)
    have hρp : 0 < ρ ω := hρ_pos ω
    have hvol_pos : 0 < coneVol (n + 1) (ρ ω) := by
      unfold coneVol
      have hsub : n + 1 - 1 = n := Nat.add_sub_cancel n 1
      rw [hsub]
      have := unitBallVol_pos n
      positivity
    have hpow_cancel : (coneVol (n + 1) (ρ ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) /
        (coneVol (n + 1) (ρ ω)) ^ (2 / ((n + 1 : ℕ) : ℝ)) = coneVol (n + 1) (ρ ω) := by
      rw [Real.rpow_add hvol_pos, Real.rpow_one,
        mul_div_cancel_right₀ _ (Real.rpow_pos_of_pos hvol_pos _).ne']
    unfold coneNSMByRadius
    have hcalc : (coneVol (n + 1) (ρ ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
        ((1 + (((n + 1 : ℕ) : ℝ) - 1) / (((n + 1 : ℕ) : ℝ) + 1) * (ρ ω) ^ 2) /
          ((((n + 1 : ℕ) : ℝ) + 2) * (coneVol (n + 1) (ρ ω)) ^ (2 / ((n + 1 : ℕ) : ℝ)))) =
        coneVol (n + 1) (ρ ω) *
          (1 + (((n + 1 : ℕ) : ℝ) - 1) / (((n + 1 : ℕ) : ℝ) + 1) * (ρ ω) ^ 2) /
          (((n + 1 : ℕ) : ℝ) + 2) := by
      have hne_c : (coneVol (n + 1) (ρ ω)) ^ (2 / ((n + 1 : ℕ) : ℝ)) ≠ 0 :=
        (Real.rpow_pos_of_pos hvol_pos _).ne'
      have hne_3 : (((n + 1 : ℕ) : ℝ) + 2) ≠ 0 := by positivity
      calc _ = ((coneVol (n + 1) (ρ ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) /
              (coneVol (n + 1) (ρ ω)) ^ (2 / ((n + 1 : ℕ) : ℝ))) *
            (1 + (((n + 1 : ℕ) : ℝ) - 1) / (((n + 1 : ℕ) : ℝ) + 1) * (ρ ω) ^ 2) /
            (((n + 1 : ℕ) : ℝ) + 2) := by field_simp [hne_c, hne_3]
        _ = _ := by rw [hpow_cancel]
    dsimp only
    rw [hcalc]
    unfold coneVol
    rw [hμS_univ]
    have hsub : n + 1 - 1 = n := Nat.add_sub_cancel n 1
    rw [hsub]
    have hne_n : (n : ℝ) ≠ 0 := by exact_mod_cast (by omega : n ≠ 0)
    have hne_v : unitBallVol n ≠ 0 := (unitBallVol_pos n).ne'
    have hpow2 : (ρ ω) ^ (n + 2) = (ρ ω) ^ n * (ρ ω) ^ 2 := pow_add (ρ ω) n 2
    rw [hpow2]
    push_cast
    have hne1 : (n : ℝ) + 1 ≠ 0 := by positivity
    have hne2 : (n : ℝ) + 1 + 1 ≠ 0 := by positivity
    have hne2' : (n : ℝ) + 2 ≠ 0 := by positivity
    have hne3 : (n : ℝ) + 3 ≠ 0 := by positivity
    field_simp [hne_n, hne_v, hne1, hne2, hne2', hne3]
    ring
  · -- (c) Solid angle `(n + 1) * Vol(voronoiCap S_rel v)`
    have hcap_lint : volume (voronoiCap S_rel v) =
        ∫⁻ ω : Metric.sphere (0 : E') 1,
          ENNReal.ofReal ((1 / ((n : ℝ) + 1)) *
            ∫ θ in (0 : ℝ)..(Real.arctan (ρ ω)), Real.sin θ ^ (n - 1)) ∂μS := by
      rw [← hΦ_mp.measure_preimage (measurableSet_voronoiCap S_rel v).nullMeasurableSet,
        ← lintegral_indicator_one (Φ.measurable (measurableSet_voronoiCap S_rel v))]
      let G : ℝ → Metric.sphere (0 : E') 1 → ℝ → ℝ≥0∞ := fun z ω s =>
        if 0 < z ∧ s ≤ z * ρ ω ∧ z ^ 2 + s ^ 2 < 1 then 1 else 0
      have hG_meas : Measurable (fun p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) =>
          G p.1 p.2.1 p.2.2.1) := by
        refine Measurable.ite ?_ measurable_const measurable_const
        have h1 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | 0 < p.1 } :=
          (isOpen_lt continuous_const continuous_fst).measurableSet
        have h2 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | p.2.2.1 ≤ p.1 * ρ p.2.1 } :=
          (isClosed_le (continuous_subtype_val.comp (continuous_snd.comp continuous_snd))
            (continuous_fst.mul (hρ_cont.comp (continuous_fst.comp continuous_snd)))).measurableSet
        have h3 : MeasurableSet { p : ℝ × (Metric.sphere (0 : E') 1 × Ioi (0 : ℝ)) | p.1 ^ 2 + p.2.2.1 ^ 2 < 1 } :=
          (isOpen_lt ((continuous_fst.pow 2).add
            ((continuous_subtype_val.comp (continuous_snd.comp continuous_snd)).pow 2))
            continuous_const).measurableSet
        simpa only [Set.setOf_and] using h1.inter (h2.inter h3)
      have h_ae : (Φ ⁻¹' voronoiCap S_rel v).indicator 1 =ᵐ[volume.prod volume]
          fun p : ℝ × E' =>
            if hy : p.2 = 0 then 0 else G p.1 (homeomorphUnitSphereProd E' ⟨p.2, hy⟩).1 ‖p.2‖ := by
        have hzero : (volume.prod volume : Measure (ℝ × E')) (Set.univ ×ˢ ({0} : Set E')) = 0 := by
          rw [Measure.prod_prod, measure_singleton, mul_zero]
        filter_upwards [compl_mem_ae_iff.mpr hzero] with ⟨z, y⟩ hy_mem
        have hy0 : y ≠ 0 := by simpa using hy_mem
        simp only [hy0, ↓reduceDIte]
        set ω := (homeomorphUnitSphereProd E' ⟨y, hy0⟩).1
        set s := ‖y‖
        have hs : 0 < s := norm_pos_iff.mpr hy0
        have hy_eq : y = s • ω.1 := by
          have hω : ω.1 = ‖y‖⁻¹ • y := by simp [ω, homeomorphUnitSphereProd_apply_fst_coe]
          rw [hω, smul_inv_smul₀ hs.ne']
        have hball_iff : Φ (z, y) ∈ Metric.ball 0 1 ↔ z ^ 2 + s ^ 2 < 1 := by
          rw [Metric.mem_ball, dist_zero_right]
          constructor
          · intro hlt; rw [← hΦ_norm_sq z y]; nlinarith [norm_nonneg (Φ (z, y))]
          · intro hlt; rw [← hΦ_norm_sq z y] at hlt; nlinarith [norm_nonneg (Φ (z, y))]
        have hiff : Φ (z, y) ∈ voronoiCap S_rel v ↔ 0 < z ∧ s ≤ z * ρ ω ∧ z ^ 2 + s ^ 2 < 1 := by
          constructor
          · rintro ⟨hcx, hbx⟩
            have hz : 0 < z := by
              have h1 := hcx.1; rw [hΦ_inner_v] at h1
              exact pos_of_mul_pos_right h1 hv_pos.le
            rw [hy_eq] at hcx
            exact ⟨hz, (hcone_iff z ω s hz hs).mp hcx, hball_iff.mp hbx⟩
          · rintro ⟨hz, hsle, hlt⟩
            refine ⟨?_, hball_iff.mpr hlt⟩
            rw [hy_eq]
            exact (hcone_iff z ω s hz hs).mpr hsle
        by_cases hm : Φ (z, y) ∈ voronoiCap S_rel v
        · simp [G, hm, hiff.mp hm]
        · have hnot : ¬ (0 < z ∧ s ≤ z * ρ ω ∧ z ^ 2 + s ^ 2 < 1) := fun h' => hm (hiff.mpr h')
          simp [G, hm, hnot]
      rw [lintegral_congr_ae h_ae, lintegral_prod_polar hn G hG_meas]
      refine lintegral_congr fun ω => ?_
      exact lintegral_slice_cap hn (hρ_pos ω)
    rw [Measure.real, hcap_lint]
    have hcont_int : Continuous (fun r : ℝ => ∫ θ in (0 : ℝ)..(Real.arctan r), Real.sin θ ^ (n - 1)) := by
      have hc : Continuous (fun θ : ℝ => Real.sin θ ^ (n - 1)) := by fun_prop
      have hu : Continuous (fun u : ℝ => ∫ θ in (0 : ℝ)..u, Real.sin θ ^ (n - 1)) :=
        continuous_iff_continuousAt.mpr fun u =>
          (intervalIntegral.integral_hasDerivAt_right (hc.intervalIntegrable _ _)
            hc.stronglyMeasurable.stronglyMeasurableAtFilter hc.continuousAt).continuousAt
      exact hu.comp Real.continuous_arctan
    have hcont_f : Continuous (fun ω : Metric.sphere (0 : E') 1 =>
        (1 / ((n : ℝ) + 1)) * ∫ θ in (0 : ℝ)..(Real.arctan (ρ ω)), Real.sin θ ^ (n - 1)) :=
      continuous_const.mul (hcont_int.comp hρ_cont)
    have hint_f : Integrable (fun ω : Metric.sphere (0 : E') 1 =>
        (1 / ((n : ℝ) + 1)) * ∫ θ in (0 : ℝ)..(Real.arctan (ρ ω)), Real.sin θ ^ (n - 1)) μS :=
      hcont_f.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hnn_int : ∀ ω, 0 ≤ ∫ θ in (0 : ℝ)..(Real.arctan (ρ ω)), Real.sin θ ^ (n - 1) := by
      intro ω
      have harc : 0 ≤ Real.arctan (ρ ω) := Real.arctan_nonneg.mpr (hρ_pos ω).le
      refine intervalIntegral.integral_nonneg harc fun θ hθ => ?_
      have hθ_lt : θ ≤ Real.pi := le_trans hθ.2 (le_trans (Real.arctan_lt_pi_div_two _).le (by linarith [Real.pi_pos]))
      exact pow_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi hθ.1 hθ_lt) _
    have hnn_f : 0 ≤ᵐ[μS] fun ω =>
        (1 / ((n : ℝ) + 1)) * ∫ θ in (0 : ℝ)..(Real.arctan (ρ ω)), Real.sin θ ^ (n - 1) :=
      Eventually.of_forall fun ω => mul_nonneg (by positivity) (hnn_int ω)
    rw [← ofReal_integral_eq_lintegral_ofReal hint_f hnn_f,
      ENNReal.toReal_ofReal (integral_nonneg fun ω => mul_nonneg (by positivity) (hnn_int ω))]
    rw [average_eq, smul_eq_mul, inv_mul_eq_div, ← integral_const_mul, ← integral_div]
    refine integral_congr_ae (Eventually.of_forall fun ω => ?_)
    unfold coneSolidAngle
    rw [hμS_univ]
    have hsub1 : n + 1 - 1 = n := Nat.add_sub_cancel n 1
    have hsub2 : n + 1 - 2 = n - 1 := by omega
    rw [hsub1, hsub2]
    have hne_n : (n : ℝ) ≠ 0 := by exact_mod_cast (by omega : n ≠ 0)
    have hne_v : unitBallVol n ≠ 0 := (unitBallVol_pos n).ne'
    push_cast
    have hne1 : (n : ℝ) + 1 ≠ 0 := by positivity
    field_simp [hne_n, hne_v, hne1]
    ring

/-! ### 5. Tianle Liu's Theorem B (Facet-Count & Universal Lower Bounds) -/

/-- **Tianle Liu Theorem B (Facet-Count Lower Bound):**
Every full-rank lattice `L ⊂ ℝ^d` (`d ≥ 2`) with `m = voronoiFacetCount B` Voronoi facets
obeys `G(L) ≥ m^(-2/d) g_d(A_d / m)`. -/
theorem liu_theorem_B_facet_lower_bound_proof (d : ℕ) (hd : 2 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    liuFacetBound d (voronoiFacetCount B) ≤ latticeNSM d B := by
  classical
  -- Write `d = n + 1` with `1 ≤ n`
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : d ≠ 0)
  have hn : 1 ≤ n := by omega
  let E' := EuclideanSpace ℝ (Fin n)
  let μS : Measure (Metric.sphere (0 : E') 1) := (volume : Measure E').toSphere
  haveI : Nontrivial E' := Module.nontrivial_of_finrank_pos (R := ℝ) (by rw [finrank_euclideanSpace_fin]; omega)
  have hμS_univ : μS.real Set.univ = (n : ℝ) * unitBallVol n := by
    dsimp [μS]
    rw [Measure.toSphere_real_apply_univ, finrank_euclideanSpace_fin,
      volume_real_ball_euclidean_eq_unitBallVol n hn]
  have hμS_pos : 0 < μS.real Set.univ := by
    rw [hμS_univ]
    have : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
    exact mul_pos this (unitBallVol_pos n)
  have hμS_ne : μS Set.univ ≠ 0 := by
    intro h0; simp [Measure.real, h0] at hμS_pos
  haveI : NeZero μS := ⟨by intro h0; exact hμS_ne (by simp [h0])⟩
  let S_rel := (voronoiRelevant_finite B hdet).toFinset
  set m : ℕ := voronoiFacetCount B
  have hm_eq : S_rel.card = m := by
    dsimp [m, S_rel, voronoiFacetCount]
    exact (Set.ncard_eq_toFinset_card _ (voronoiRelevant_finite B hdet)).symm
  have hm_ge : 2 * (n + 1) ≤ m := minkowski_voronoi_facet_lower_bound (n + 1) (by omega) B hdet
  have hm_ge3 : 3 ≤ m := by omega
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hd_pos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  -- Choose radial representation `ρ_v` for every `v ∈ S_rel`
  have hrep : ∀ v ∈ S_rel,
      ∃ ρ : Metric.sphere (0 : E') 1 → ℝ,
        Continuous ρ ∧
        (∀ ω, 0 < ρ ω) ∧
        volume.real (voronoiPyr S_rel v) = (‖v‖ / 2) ^ (n + 1) * ⨍ ω, coneVol (n + 1) (ρ ω) ∂μS ∧
        (∫ x in voronoiPyr S_rel v, ‖x‖ ^ 2) =
          ((n + 1 : ℕ) : ℝ) * (‖v‖ / 2) ^ (n + 3) *
            ⨍ ω, (coneVol (n + 1) (ρ ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
              coneNSMByRadius (n + 1) (ρ ω) ∂μS ∧
        ((n + 1 : ℕ) : ℝ) * volume.real (voronoiCap S_rel v) =
          ⨍ ω, coneSolidAngle (n + 1) (ρ ω) ∂μS :=
    fun v hv => facet_radial_representation hn B hdet hv
  choose ρ hρ_cont hρ_pos hρ_vol hρ_mom hρ_cap using hrep
  -- Sum identities from pairwise a.e.-disjointness
  have hS0 : ∀ v ∈ S_rel, v ≠ 0 := fun v hv =>
    ((voronoiRelevant_finite B hdet).mem_toFinset.mp hv).2.1
  have hdisj_cone := pairwise_aedisjoint_voronoiCone hS0
  have hdisj_pyr : Set.Pairwise (↑S_rel) (fun v₁ v₂ =>
      AEDisjoint volume (voronoiPyr S_rel v₁) (voronoiPyr S_rel v₂)) := by
    intro v₁ hv₁ v₂ hv₂ hne
    exact measure_mono_null (Set.inter_subset_inter Set.inter_subset_left Set.inter_subset_left)
      (hdisj_cone hv₁ hv₂ hne)
  have hdisj_cap : Set.Pairwise (↑S_rel) (fun v₁ v₂ =>
      AEDisjoint volume (voronoiCap S_rel v₁) (voronoiCap S_rel v₂)) := by
    intro v₁ hv₁ v₂ hv₂ hne
    exact measure_mono_null (Set.inter_subset_inter Set.inter_subset_left Set.inter_subset_left)
      (hdisj_cone hv₁ hv₂ hne)
  have hsum_vol : ∑ v ∈ S_rel, volume.real (voronoiPyr S_rel v) = latticeCovolume B := by
    have hV_fin : volume (voronoiCell B) ≠ ∞ := by
      rw [volume_voronoiCell_eq_covolume B hdet]; exact ENNReal.ofReal_ne_top
    have hpyr_fin : ∀ v ∈ S_rel, volume (voronoiPyr S_rel v) ≠ ∞ := fun v hv => by
      have hsub : voronoiPyr S_rel v ⊆ voronoiCell B := by
        intro x hx
        have : x ∈ ⋃ w ∈ S_rel, voronoiPyr S_rel w := Set.mem_biUnion hv hx
        rw [biUnion_voronoiPyr_eq (by omega) B hdet] at this
        exact this.1
      exact ne_top_of_le_ne_top hV_fin (measure_mono hsub)
    rw [← volume_real_voronoiCell_eq_covolume B hdet]
    have hsdiff : volume.real (voronoiCell B) = volume.real (voronoiCell B \ {0}) := by
      rw [Measure.real, Measure.real, measure_diff_null (measure_singleton 0)]
    rw [hsdiff, ← biUnion_voronoiPyr_eq (by omega) B hdet, Measure.real,
      measure_biUnion_finset₀ hdisj_pyr (fun v _ => (measurableSet_voronoiPyr S_rel v).nullMeasurableSet),
      ENNReal.toReal_sum hpyr_fin]
    rfl
  have hsum_mom : ∑ v ∈ S_rel, (∫ x in voronoiPyr S_rel v, ‖x‖ ^ 2) =
      ∫ x in voronoiCell B, ‖x‖ ^ 2 := by
    obtain ⟨R, _, hcov⟩ := lattice_covering_radius B hdet
    have hV_bdd : Bornology.IsBounded (voronoiCell B) :=
      (Metric.isBounded_closedBall (x := (0 : EuclideanSpace ℝ (Fin (n + 1)))) (r := R)).subset
        (fun x hx => by simpa [Metric.mem_closedBall, dist_zero_right] using voronoiCell_norm_le B hcov hx)
    have hV_int : IntegrableOn (fun x : EuclideanSpace ℝ (Fin (n + 1)) => ‖x‖ ^ 2) (voronoiCell B) volume :=
      (continuous_norm.pow 2).continuousOn.integrableOn_compact
        (IsCompact.of_isClosed_subset (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin (n + 1))) R)
          (isClosed_voronoiCell B)
          (fun x hx => by simpa [Metric.mem_closedBall, dist_zero_right] using voronoiCell_norm_le B hcov hx))
    have hpyr_int : ∀ v ∈ S_rel, IntegrableOn (fun x => ‖x‖ ^ 2) (voronoiPyr S_rel v) volume := fun v hv =>
      hV_int.mono_set (fun x hx => by
        have : x ∈ ⋃ w ∈ S_rel, voronoiPyr S_rel w := Set.mem_biUnion hv hx
        rw [biUnion_voronoiPyr_eq (by omega) B hdet] at this
        exact this.1)
    have hdiff : (∫ x in voronoiCell B, ‖x‖ ^ 2) = ∫ x in voronoiCell B \ {0}, ‖x‖ ^ 2 := by
      rw [setIntegral_congr_set (diff_ae_eq_self.mpr
        (measure_mono_null Set.inter_subset_right (measure_singleton 0))).symm]
    rw [hdiff, ← biUnion_voronoiPyr_eq (by omega) B hdet,
      setIntegral_biUnion_finset_aux S_rel (fun v _ => measurableSet_voronoiPyr S_rel v) hdisj_pyr hpyr_int]
  have hsum_cap : ∑ v ∈ S_rel, ((n + 1 : ℕ) : ℝ) * volume.real (voronoiCap S_rel v) =
      unitSphereArea (n + 1) := by
    rw [← Finset.mul_sum, unitSphereArea]
    congr 1
    have hB_fin : volume (Metric.ball (0 : EuclideanSpace ℝ (Fin (n + 1))) 1) ≠ ∞ :=
      measure_ball_lt_top.ne
    have hcap_fin : ∀ v ∈ S_rel, volume (voronoiCap S_rel v) ≠ ∞ := fun v _ =>
      ne_top_of_le_ne_top hB_fin (measure_mono Set.inter_subset_right)
    rw [← volume_real_ball_euclidean_eq_unitBallVol (n + 1) (by omega)]
    have hsdiff : volume.real (Metric.ball (0 : EuclideanSpace ℝ (Fin (n + 1))) 1) =
        volume.real (Metric.ball (0 : EuclideanSpace ℝ (Fin (n + 1))) 1 \ {0}) := by
      rw [Measure.real, Measure.real, measure_diff_null (measure_singleton 0)]
    rw [hsdiff, ← biUnion_voronoiCap_eq (by omega) B hdet, Measure.real,
      measure_biUnion_finset₀ hdisj_cap (fun v _ => (measurableSet_voronoiCap S_rel v).nullMeasurableSet),
      ENNReal.toReal_sum hcap_fin]
    rfl
  -- Define averages over `(v, ω) ∈ S_rel × S^(n-1)`:
  --   `EX = (1/m) * covolume`, `EY = (1/(m*d)) * ∫_{V} ‖x‖^2`, `EΩ = A_d / m`
  let EX : ℝ := latticeCovolume B / (m : ℝ)
  let EY : ℝ := (∫ x in voronoiCell B, ‖x‖ ^ 2) / ((m : ℝ) * ((n + 1 : ℕ) : ℝ))
  let Epsi : ℝ := (1 / (m : ℝ)) * ∑ v ∈ S_rel.attach,
    ⨍ ω, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) ∂μS
  have hcov_pos : 0 < latticeCovolume B := abs_pos.mpr hdet
  have hEX_pos : 0 < EX := div_pos hcov_pos hm_pos
  -- Show `coneSolidAngle (n+1) (ρ v hv ω) ∈ Ioo 0 (A_d / 2)` and uniform upper bound `M < A_d / 2`
  have hΩ_mem : ∀ (v : { v // v ∈ S_rel }) (ω : Metric.sphere (0 : E') 1),
      coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∈ Ioo 0 (unitSphereArea (n + 1) / 2) := by
    intro v ω
    have hr := hρ_pos v.1 v.2 ω
    constructor
    · rw [← coneSolidAngle_zero (n + 1)]
      exact coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr le_rfl) (mem_Ici.mpr hr.le) hr
    · have htend := coneSolidAngle_tendsto_half_area hd
      have h1 : coneSolidAngle (n + 1) (ρ v.1 v.2 ω) < coneSolidAngle (n + 1) (ρ v.1 v.2 ω + 1) :=
        coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr hr.le) (mem_Ici.mpr (by linarith)) (by linarith)
      have hle_lim : coneSolidAngle (n + 1) (ρ v.1 v.2 ω + 1) ≤ unitSphereArea (n + 1) / 2 :=
        ge_of_tendsto htend ((eventually_gt_atTop (ρ v.1 v.2 ω + 1)).mono fun R hR =>
          (coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr (by linarith))
            (mem_Ici.mpr (by linarith)) hR).le)
      linarith
  -- Uniform compact upper bound `M < A_d / 2` across all `v ∈ S_rel` and `ω ∈ S^(n-1)`
  have hM_exists : ∃ M : ℝ, 0 < M ∧ M < unitSphereArea (n + 1) / 2 ∧
      ∀ (v : { v // v ∈ S_rel }) (ω : Metric.sphere (0 : E') 1),
        coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∈ Icc 0 M := by
    have hne_sph : (Set.univ : Set (Metric.sphere (0 : E') 1)).Nonempty := by
      exact ⟨⟨EuclideanSpace.single ⟨0, by omega⟩ (1 : ℝ),
        by rw [mem_sphere_zero_iff_norm, PiLp.norm_single, norm_one]⟩, Set.mem_univ _⟩
    have hmax_v : ∀ v (hv : v ∈ S_rel), ∃ R_v : ℝ, 0 < R_v ∧ ∀ ω, ρ v hv ω ≤ R_v := by
      intro v hv
      obtain ⟨ω₀, _, hω₀⟩ := isCompact_univ.exists_isMaxOn hne_sph (hρ_cont v hv).continuousOn
      exact ⟨ρ v hv ω₀, hρ_pos v hv ω₀, fun ω => hω₀ (Set.mem_univ ω)⟩
    choose Rv hRv_pos hRv_le using hmax_v
    have hSne : S_rel.Nonempty := Finset.card_pos.mp (by omega)
    let Rmax : ℝ := S_rel.attach.sup' (Finset.attach_nonempty_iff.mpr hSne) (fun v => Rv v.1 v.2)
    have hRmax_pos : 0 < Rmax := by
      obtain ⟨v₀, hv₀⟩ := hSne
      exact lt_of_lt_of_le (hRv_pos v₀ hv₀)
        (Finset.le_sup' (f := fun v : { v // v ∈ S_rel } => Rv v.1 v.2) (Finset.mem_attach _ ⟨v₀, hv₀⟩))
    refine ⟨coneSolidAngle (n + 1) Rmax, ?_, ?_, ?_⟩
    · rw [← coneSolidAngle_zero (n + 1)]
      exact coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr le_rfl) (mem_Ici.mpr hRmax_pos.le) hRmax_pos
    · have htend := coneSolidAngle_tendsto_half_area hd
      have h1 := coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr hRmax_pos.le)
        (mem_Ici.mpr (by linarith)) (by linarith : Rmax < Rmax + 1)
      have hle_lim : coneSolidAngle (n + 1) (Rmax + 1) ≤ unitSphereArea (n + 1) / 2 :=
        ge_of_tendsto htend ((eventually_gt_atTop (Rmax + 1)).mono fun R hR =>
          (coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr (by linarith))
            (mem_Ici.mpr (by linarith)) hR).le)
      linarith
    · intro v ω
      have hρ_le : ρ v.1 v.2 ω ≤ Rmax := le_trans (hRv_le v.1 v.2 ω)
        (Finset.le_sup' (f := fun u : { u // u ∈ S_rel } => Rv u.1 u.2) (Finset.mem_attach _ v))
      exact ⟨(hΩ_mem v ω).1.le, (coneSolidAngle_strictMonoOn_Ici hd).monotoneOn
        (mem_Ici.mpr (hρ_pos v.1 v.2 ω).le) (mem_Ici.mpr hRmax_pos.le) hρ_le⟩
  obtain ⟨M, hM_pos, hM_lt, hΩ_Icc⟩ := hM_exists
  -- Step A: Jensen's inequality (`Epsi ≤ psiExt (n + 1) (A_d / m)`)
  have hIcc_sub : Icc 0 M ⊆ Ico 0 (unitSphereArea (n + 1) / 2) :=
    fun x hx => ⟨hx.1, lt_of_le_of_lt hx.2 hM_lt⟩
  have hpsi_conc : ConcaveOn ℝ (Icc 0 M) (psiExt (n + 1)) :=
    (psiExt_concaveOn_Ico hd).subset hIcc_sub (convex_Icc 0 M)
  have hpsi_cont : ContinuousOn (psiExt (n + 1)) (Icc 0 M) :=
    (psiExt_continuousOn_Ico hd).mono hIcc_sub
  have hEpsi_le : Epsi ≤ psiExt (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) := by
    have hper_v : ∀ v ∈ S_rel.attach,
        (⨍ ω, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) ∂μS) ≤
          psiExt (n + 1) (⨍ ω, coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∂μS) := by
      intro v _
      have hcont_Ω : Continuous (fun ω => coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) :=
        (coneSolidAngle_continuous hd).comp (hρ_cont v.1 v.2)
      have hint_Ω : Integrable (fun ω => coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) μS :=
        hcont_Ω.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      have hcont_psi : Continuous (fun ω => psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω))) :=
        hpsi_cont.comp_continuous hcont_Ω (fun ω => hΩ_Icc v ω)
      have hint_psi : Integrable (fun ω => psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω))) μS :=
        hcont_psi.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      exact hpsi_conc.le_map_average hpsi_cont isClosed_Icc
        (Eventually.of_forall fun ω => hΩ_Icc v ω) hint_Ω hint_psi
    have havg_mem : ∀ v ∈ S_rel.attach,
        (⨍ ω, coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∂μS) ∈ Icc 0 M := by
      intro v _
      have hcont_Ω : Continuous (fun ω => coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) :=
        (coneSolidAngle_continuous hd).comp (hρ_cont v.1 v.2)
      exact (convex_Icc 0 M).average_mem isClosed_Icc
        (Eventually.of_forall fun ω => hΩ_Icc v ω)
        (hcont_Ω.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _))
    have hsum_w : ∑ _v ∈ S_rel.attach, (1 / (m : ℝ)) = 1 := by
      rw [Finset.sum_const, Finset.card_attach, hm_eq, nsmul_eq_mul]
      field_simp [hm_pos.ne']
    have hsum_avg : ∑ v ∈ S_rel.attach, (1 / (m : ℝ)) •
        (⨍ ω, coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∂μS) = unitSphereArea (n + 1) / (m : ℝ) := by
      simp_rw [smul_eq_mul, ← Finset.mul_sum]
      have hEq : ∑ v ∈ S_rel.attach, (⨍ ω, coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∂μS) =
          ∑ v ∈ S_rel, ((n + 1 : ℕ) : ℝ) * volume.real (voronoiCap S_rel v) := by
        rw [← Finset.sum_attach S_rel]
        refine Finset.sum_congr rfl fun v _ => (hρ_cap v.1 v.2).symm
      rw [hEq, hsum_cap]
      ring
    calc Epsi = ∑ v ∈ S_rel.attach, (1 / (m : ℝ)) •
            (⨍ ω, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) ∂μS) := by
          dsimp only [Epsi]; simp_rw [smul_eq_mul]; rw [Finset.mul_sum]
      _ ≤ ∑ v ∈ S_rel.attach, (1 / (m : ℝ)) •
            psiExt (n + 1) (⨍ ω, coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∂μS) := by
          refine Finset.sum_le_sum fun v hv => ?_
          rw [smul_eq_mul, smul_eq_mul]
          exact mul_le_mul_of_nonneg_left (hper_v v hv) (by positivity)
      _ ≤ psiExt (n + 1) (∑ v ∈ S_rel.attach, (1 / (m : ℝ)) •
            (⨍ ω, coneSolidAngle (n + 1) (ρ v.1 v.2 ω) ∂μS)) :=
          hpsi_conc.le_map_sum (fun _ _ => by positivity) hsum_w havg_mem
      _ = psiExt (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) := by rw [hsum_avg]
  -- Positivity of `Epsi` and `EY`
  have hpsi_val_pos : ∀ (v : { v // v ∈ S_rel }) (ω : Metric.sphere (0 : E') 1),
      0 < psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) := by
    intro v ω
    have hΩ := hΩ_mem v ω
    unfold psiExt
    rw [if_neg (not_le.mpr hΩ.1)]
    exact Real.rpow_pos_of_pos (gCone_pos hd hΩ) _
  have hEpsi_pos : 0 < Epsi := by
    have hSne : S_rel.Nonempty := Finset.card_pos.mp (by omega)
    dsimp [Epsi]
    refine mul_pos (by positivity) ?_
    refine Finset.sum_pos (fun v _ => ?_) (Finset.attach_nonempty_iff.mpr hSne)
    rw [average_eq, smul_eq_mul]
    refine mul_pos (inv_pos.mpr hμS_pos) ?_
    have hcont_psi : Continuous (fun ω => psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω))) :=
      hpsi_cont.comp_continuous ((coneSolidAngle_continuous hd).comp (hρ_cont v.1 v.2)) (fun ω => hΩ_Icc v ω)
    have hne_sph : (Set.univ : Set (Metric.sphere (0 : E') 1)).Nonempty := by
      exact ⟨⟨EuclideanSpace.single ⟨0, by omega⟩ (1 : ℝ),
        by rw [mem_sphere_zero_iff_norm, PiLp.norm_single, norm_one]⟩, Set.mem_univ _⟩
    obtain ⟨ω₀, _, hω₀⟩ := isCompact_univ.exists_isMinOn hne_sph hcont_psi.continuousOn
    have hmin_pos : 0 < psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω₀)) := hpsi_val_pos v ω₀
    have hle : (∫ _ : Metric.sphere (0 : E') 1, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω₀)) ∂μS) ≤
        ∫ ω, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) ∂μS :=
      integral_mono (integrable_const _)
        (hcont_psi.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _))
        (fun ω => hω₀ (Set.mem_univ ω))
    rw [integral_const, smul_eq_mul] at hle
    exact lt_of_lt_of_le (mul_pos hμS_pos hmin_pos) hle
  have hEY_pos : 0 < EY := by
    have hSne : S_rel.Nonempty := Finset.card_pos.mp (by omega)
    dsimp [EY]
    refine div_pos ?_ (mul_pos hm_pos hd_pos)
    rw [← hsum_mom]
    refine Finset.sum_pos (fun v hv => ?_) hSne
    rw [hρ_mom v hv]
    have hv_pos : 0 < ‖v‖ / 2 := by
      have := norm_pos_iff.mpr (hS0 v hv); positivity
    refine mul_pos (mul_pos hd_pos (pow_pos hv_pos _)) ?_
    rw [average_eq, smul_eq_mul]
    refine mul_pos (inv_pos.mpr hμS_pos) ?_
    let fY : Metric.sphere (0 : E') 1 → ℝ := fun ω =>
      (coneVol (n + 1) (ρ v hv ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
        coneNSMByRadius (n + 1) (ρ v hv ω)
    have hfY_pos : ∀ ω, 0 < fY ω := by
      intro ω
      have hr := hρ_pos v hv ω
      have hΩ := hΩ_mem ⟨v, hv⟩ ω
      have hcv : 0 < coneVol (n + 1) (ρ v hv ω) := by
        unfold coneVol; rw [Nat.add_sub_cancel]; have := unitBallVol_pos n; positivity
      have hgc : coneNSMByRadius (n + 1) (ρ v hv ω) = gCone (n + 1) (coneSolidAngle (n + 1) (ρ v hv ω)) := by
        unfold gCone; rw [coneRadiusOfSolidAngle_eq_of_eq hd hr rfl]
      dsimp only [fY]
      rw [hgc]
      exact mul_pos (Real.rpow_pos_of_pos hcv _) (gCone_pos hd hΩ)
    have hfY_cont : Continuous fY := by
      have hcv_cont : Continuous (fun ω => coneVol (n + 1) (ρ v hv ω)) := by
        unfold coneVol; exact (continuous_const.mul ((hρ_cont v hv).pow _)).div_const _
      have hcv_ne : ∀ ω, coneVol (n + 1) (ρ v hv ω) ≠ 0 := by
        intro ω; unfold coneVol; rw [Nat.add_sub_cancel]; have := unitBallVol_pos n; have := hρ_pos v hv ω; positivity
      have h1 : Continuous (fun ω => (coneVol (n + 1) (ρ v hv ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ))) :=
        hcv_cont.rpow_const (fun ω => Or.inl (hcv_ne ω))
      have h2 : Continuous (fun ω => coneNSMByRadius (n + 1) (ρ v hv ω)) := by
        unfold coneNSMByRadius
        refine (continuous_const.add (continuous_const.mul ((hρ_cont v hv).pow 2))).div
          (continuous_const.mul (hcv_cont.rpow_const (fun ω => Or.inl (hcv_ne ω)))) ?_
        intro ω
        have hcv_pos : 0 < coneVol (n + 1) (ρ v hv ω) := by
          unfold coneVol; rw [Nat.add_sub_cancel]; have := unitBallVol_pos n; have := hρ_pos v hv ω; positivity
        exact (mul_pos (by positivity) (Real.rpow_pos_of_pos hcv_pos _)).ne'
      exact h1.mul h2
    have hne_sph : (Set.univ : Set (Metric.sphere (0 : E') 1)).Nonempty := by
      exact ⟨⟨EuclideanSpace.single ⟨0, by omega⟩ (1 : ℝ),
        by rw [mem_sphere_zero_iff_norm, PiLp.norm_single, norm_one]⟩, Set.mem_univ _⟩
    obtain ⟨ω₀, _, hω₀⟩ := isCompact_univ.exists_isMinOn hne_sph hfY_cont.continuousOn
    have hle : (∫ _ : Metric.sphere (0 : E') 1, fY ω₀ ∂μS) ≤ ∫ ω, fY ω ∂μS :=
      integral_mono (integrable_const _)
        (hfY_cont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _))
        (fun ω => hω₀ (Set.mem_univ ω))
    rw [integral_const, smul_eq_mul] at hle
    exact lt_of_lt_of_le (mul_pos hμS_pos (hfY_pos ω₀)) hle
  -- Step B: Hölder via pointwise Young (`Real.geom_mean_le_arith_mean2_weighted`):
  --   `EX ≤ EY ^ (d / (d + 2)) * Epsi ^ (2 / (d + 2))`
  let w₁ : ℝ := ((n + 1 : ℕ) : ℝ) / (((n + 1 : ℕ) : ℝ) + 2)
  let w₂ : ℝ := 2 / (((n + 1 : ℕ) : ℝ) + 2)
  have hw₁ : 0 ≤ w₁ := by positivity
  have hw₂ : 0 ≤ w₂ := by positivity
  have hw12 : w₁ + w₂ = 1 := by
    dsimp [w₁, w₂]
    have : (((n + 1 : ℕ) : ℝ) + 2) ≠ 0 := by positivity
    field_simp [this]
  have hHolder : EX / (EY ^ w₁ * Epsi ^ w₂) ≤ 1 := by
    have hEX_eq : EX = (1 / (m : ℝ)) * ∑ v ∈ S_rel.attach,
        ⨍ ω, (‖v.1‖ / 2) ^ (n + 1) * coneVol (n + 1) (ρ v.1 v.2 ω) ∂μS := by
      dsimp [EX]
      rw [div_eq_inv_mul, ← one_div, ← hsum_vol, ← Finset.sum_attach S_rel]
      congr 1
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [hρ_vol v.1 v.2, average_const_mul]
    have hEY_eq : EY = (1 / (m : ℝ)) * ∑ v ∈ S_rel.attach,
        ⨍ ω, (‖v.1‖ / 2) ^ (n + 3) *
          ((coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
            coneNSMByRadius (n + 1) (ρ v.1 v.2 ω)) ∂μS := by
      dsimp [EY]
      rw [← hsum_mom, ← Finset.sum_attach S_rel]
      have hfactor : (∑ v ∈ S_rel.attach, ∫ x in voronoiPyr S_rel v.1, ‖x‖ ^ 2) /
          ((m : ℝ) * ((n + 1 : ℕ) : ℝ)) =
          (1 / (m : ℝ)) * ∑ v ∈ S_rel.attach,
            ((∫ x in voronoiPyr S_rel v.1, ‖x‖ ^ 2) / ((n + 1 : ℕ) : ℝ)) := by
        rw [← Finset.sum_div]; field_simp [hm_pos.ne', hd_pos.ne']
      rw [hfactor]
      congr 1
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [hρ_mom v.1 v.2]
      have hdiv : ((n + 1 : ℕ) : ℝ) * (‖v.1‖ / 2) ^ (n + 3) *
            (⨍ ω, (coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
              coneNSMByRadius (n + 1) (ρ v.1 v.2 ω) ∂μS) / ((n + 1 : ℕ) : ℝ) =
          (‖v.1‖ / 2) ^ (n + 3) *
            (⨍ ω, (coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
              coneNSMByRadius (n + 1) (ρ v.1 v.2 ω) ∂μS) := by
        field_simp [hd_pos.ne']
      rw [hdiv, average_const_mul]
    have hdenom_pos : 0 < EY ^ w₁ * Epsi ^ w₂ :=
      mul_pos (Real.rpow_pos_of_pos hEY_pos _) (Real.rpow_pos_of_pos hEpsi_pos _)
    have hper_v_young : ∀ v ∈ S_rel.attach,
        (⨍ ω, (‖v.1‖ / 2) ^ (n + 1) * coneVol (n + 1) (ρ v.1 v.2 ω) ∂μS) / (EY ^ w₁ * Epsi ^ w₂) ≤
        w₁ * ((⨍ ω, (‖v.1‖ / 2) ^ (n + 3) *
          ((coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
            coneNSMByRadius (n + 1) (ρ v.1 v.2 ω)) ∂μS) / EY) +
        w₂ * ((⨍ ω, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) ∂μS) / Epsi) := by
      intro v _
      let hv_h : ℝ := ‖v.1‖ / 2
      have hvh_pos : 0 < hv_h := by
        have := norm_pos_iff.mpr (hS0 v.1 v.2); dsimp [hv_h]; positivity
      let Xf : Metric.sphere (0 : E') 1 → ℝ := fun ω =>
        hv_h ^ (n + 1) * coneVol (n + 1) (ρ v.1 v.2 ω)
      let Yf : Metric.sphere (0 : E') 1 → ℝ := fun ω =>
        hv_h ^ (n + 3) * ((coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
          coneNSMByRadius (n + 1) (ρ v.1 v.2 ω))
      let Pf : Metric.sphere (0 : E') 1 → ℝ := fun ω =>
        psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω))
      have hX_cont : Continuous Xf := by
        dsimp [Xf, coneVol]; exact continuous_const.mul ((continuous_const.mul ((hρ_cont v.1 v.2).pow _)).div_const _)
      have hY_cont : Continuous Yf := by
        have hcv_cont : Continuous (fun ω => coneVol (n + 1) (ρ v.1 v.2 ω)) := by
          unfold coneVol; exact (continuous_const.mul ((hρ_cont v.1 v.2).pow _)).div_const _
        have hcv_ne : ∀ ω, coneVol (n + 1) (ρ v.1 v.2 ω) ≠ 0 := by
          intro ω; unfold coneVol; rw [Nat.add_sub_cancel]; have := unitBallVol_pos n; have := hρ_pos v.1 v.2 ω; positivity
        have h1 : Continuous (fun ω => (coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ))) :=
          hcv_cont.rpow_const (fun ω => Or.inl (hcv_ne ω))
        have h2 : Continuous (fun ω => coneNSMByRadius (n + 1) (ρ v.1 v.2 ω)) := by
          unfold coneNSMByRadius
          refine (continuous_const.add (continuous_const.mul ((hρ_cont v.1 v.2).pow 2))).div
            (continuous_const.mul (hcv_cont.rpow_const (fun ω => Or.inl (hcv_ne ω)))) ?_
          intro ω
          have hcv_pos : 0 < coneVol (n + 1) (ρ v.1 v.2 ω) := by
            unfold coneVol; rw [Nat.add_sub_cancel]; have := unitBallVol_pos n; have := hρ_pos v.1 v.2 ω; positivity
          exact (mul_pos (by positivity) (Real.rpow_pos_of_pos hcv_pos _)).ne'
        exact continuous_const.mul (h1.mul h2)
      have hP_cont : Continuous Pf :=
        hpsi_cont.comp_continuous ((coneSolidAngle_continuous hd).comp (hρ_cont v.1 v.2)) (fun ω => hΩ_Icc v ω)
      have hX_int : Integrable Xf μS := hX_cont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      have hY_int : Integrable Yf μS := hY_cont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      have hP_int : Integrable Pf μS := hP_cont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      -- Pointwise Young inequality at every `ω`:
      have hpt : ∀ ω, Xf ω / (EY ^ w₁ * Epsi ^ w₂) ≤ w₁ * (Yf ω / EY) + w₂ * (Pf ω / Epsi) := by
        intro ω
        have hr := hρ_pos v.1 v.2 ω
        have hΩ := hΩ_mem v ω
        have hcv_pos : 0 < coneVol (n + 1) (ρ v.1 v.2 ω) := by
          unfold coneVol; rw [Nat.add_sub_cancel]; have := unitBallVol_pos n; positivity
        have hgc_eq : coneNSMByRadius (n + 1) (ρ v.1 v.2 ω) =
            gCone (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) := by
          unfold gCone; rw [coneRadiusOfSolidAngle_eq_of_eq hd hr rfl]
        have hgc_pos : 0 < gCone (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) := gCone_pos hd hΩ
        have hPf_eq : Pf ω = (gCone (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω))) ^ (-((n + 1 : ℕ) : ℝ) / 2) := by
          dsimp [Pf, psiExt]; rw [if_neg (not_le.mpr hΩ.1)]
        have hYf_pos : 0 < Yf ω := by
          dsimp [Yf]; rw [hgc_eq]; exact mul_pos (pow_pos hvh_pos _) (mul_pos (Real.rpow_pos_of_pos hcv_pos _) hgc_pos)
        have hPf_pos : 0 < Pf ω := hpsi_val_pos v ω
        have hprod : (Yf ω / EY) ^ w₁ * (Pf ω / Epsi) ^ w₂ = Xf ω / (EY ^ w₁ * Epsi ^ w₂) := by
          rw [Real.div_rpow hYf_pos.le hEY_pos.le, Real.div_rpow hPf_pos.le hEpsi_pos.le,
            div_mul_div_comm]
          congr 1
          dsimp [Xf, Yf]
          rw [hgc_eq, hPf_eq, Real.mul_rpow (pow_nonneg hvh_pos.le _)
              (mul_nonneg (Real.rpow_pos_of_pos hcv_pos _).le hgc_pos.le),
            Real.mul_rpow (Real.rpow_pos_of_pos hcv_pos _).le hgc_pos.le,
            ← Real.rpow_natCast hv_h (n + 3), ← Real.rpow_mul hvh_pos.le,
            ← Real.rpow_mul hcv_pos.le, ← Real.rpow_mul hgc_pos.le, mul_assoc, mul_assoc,
            ← Real.rpow_add hgc_pos]
          have he1 : ((n + 3 : ℕ) : ℝ) * w₁ = ((n + 1 : ℕ) : ℝ) := by
            dsimp [w₁]; push_cast
            have : (n : ℝ) + 1 + 2 ≠ 0 := by positivity
            have h3 : (n : ℝ) + 3 = (n : ℝ) + 1 + 2 := by ring
            rw [h3]; field_simp [this]
          have he2 : (1 + 2 / ((n + 1 : ℕ) : ℝ)) * w₁ = 1 := by
            dsimp [w₁]
            have h1 : ((n + 1 : ℕ) : ℝ) ≠ 0 := hd_pos.ne'
            have h2 : ((n + 1 : ℕ) : ℝ) + 2 ≠ 0 := by positivity
            field_simp [h1, h2]
          have he3 : w₁ + (-((n + 1 : ℕ) : ℝ) / 2) * w₂ = 0 := by
            dsimp [w₁, w₂]
            have h2 : ((n + 1 : ℕ) : ℝ) + 2 ≠ 0 := by positivity
            field_simp [h2]; ring
          rw [he1, he2, he3, Real.rpow_natCast, Real.rpow_one, Real.rpow_zero, mul_one]
        rw [← hprod]
        exact Real.geom_mean_le_arith_mean2_weighted hw₁ hw₂
          (div_nonneg hYf_pos.le hEY_pos.le) (div_nonneg hPf_pos.le hEpsi_pos.le) hw12
      -- Average the pointwise inequality over `μS`
      have havg_le : (⨍ ω, Xf ω / (EY ^ w₁ * Epsi ^ w₂) ∂μS) ≤
          ⨍ ω, (w₁ * (Yf ω / EY) + w₂ * (Pf ω / Epsi)) ∂μS := by
        rw [average_eq, average_eq, smul_eq_mul, smul_eq_mul]
        exact mul_le_mul_of_nonneg_left
          (integral_mono (hX_int.div_const _)
            (((hY_int.div_const _).const_mul _).add ((hP_int.div_const _).const_mul _)) hpt)
          (inv_nonneg.mpr hμS_pos.le)
      have hL : (⨍ ω, Xf ω / (EY ^ w₁ * Epsi ^ w₂) ∂μS) = (⨍ ω, Xf ω ∂μS) / (EY ^ w₁ * Epsi ^ w₂) := by
        simp_rw [div_eq_mul_inv, average_mul_const]
      have hR : (⨍ ω, (w₁ * (Yf ω / EY) + w₂ * (Pf ω / Epsi)) ∂μS) =
          w₁ * ((⨍ ω, Yf ω ∂μS) / EY) + w₂ * ((⨍ ω, Pf ω ∂μS) / Epsi) := by
        rw [average_eq, average_eq, average_eq, smul_eq_mul, smul_eq_mul, smul_eq_mul,
          integral_add ((hY_int.div_const _).const_mul _) ((hP_int.div_const _).const_mul _),
          integral_const_mul, integral_const_mul, integral_div, integral_div]
        ring
      rw [← hL, ← hR]
      exact havg_le
    -- Average over `v ∈ S_rel.attach`
    have hsum_le := Finset.sum_le_sum hper_v_young
    rw [Finset.sum_add_distrib, ← Finset.sum_div, ← Finset.mul_sum, ← Finset.mul_sum,
      ← Finset.sum_div, ← Finset.sum_div] at hsum_le
    have hmul := mul_le_mul_of_nonneg_left hsum_le (by positivity : (0 : ℝ) ≤ 1 / (m : ℝ))
    have hL2 : (1 / (m : ℝ)) * ((∑ v ∈ S_rel.attach,
        ⨍ ω, (‖v.1‖ / 2) ^ (n + 1) * coneVol (n + 1) (ρ v.1 v.2 ω) ∂μS) / (EY ^ w₁ * Epsi ^ w₂)) =
        EX / (EY ^ w₁ * Epsi ^ w₂) := by
      rw [hEX_eq]; ring
    have hR2 : (1 / (m : ℝ)) * (w₁ * ((∑ v ∈ S_rel.attach,
        ⨍ ω, (‖v.1‖ / 2) ^ (n + 3) *
          ((coneVol (n + 1) (ρ v.1 v.2 ω)) ^ (1 + 2 / ((n + 1 : ℕ) : ℝ)) *
            coneNSMByRadius (n + 1) (ρ v.1 v.2 ω)) ∂μS) / EY) +
        w₂ * ((∑ v ∈ S_rel.attach,
        ⨍ ω, psiExt (n + 1) (coneSolidAngle (n + 1) (ρ v.1 v.2 ω)) ∂μS) / Epsi)) =
        w₁ * (EY / EY) + w₂ * (Epsi / Epsi) := by
      rw [hEY_eq]; dsimp [Epsi]; ring
    rw [hL2, hR2, div_self hEY_pos.ne', div_self hEpsi_pos.ne', mul_one, mul_one, hw12] at hmul
    exact hmul
  -- Step C: Combine Hölder + Jensen and algebraically unwrap `liuFacetBound ≤ latticeNSM`
  have hEX_le : EX ≤ EY ^ w₁ * Epsi ^ w₂ :=
    (div_le_one (mul_pos (Real.rpow_pos_of_pos hEY_pos _) (Real.rpow_pos_of_pos hEpsi_pos _))).mp hHolder
  have hΩ_avg_mem : unitSphereArea (n + 1) / (m : ℝ) ∈ Ioo 0 (unitSphereArea (n + 1) / 2) := by
    have hA := unitSphereArea_pos (d := n + 1) (by omega)
    constructor
    · exact div_pos hA hm_pos
    · have hm2 : (2 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 2 < m)
      exact div_lt_div_of_pos_left hA (by positivity) hm2
  have hpsi_avg_eq : psiExt (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) =
      (gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ))) ^ (-((n + 1 : ℕ) : ℝ) / 2) := by
    unfold psiExt; rw [if_neg (not_le.mpr hΩ_avg_mem.1)]
  rw [hpsi_avg_eq] at hEpsi_le
  have hEX_le2 : EX ≤ EY ^ w₁ *
      ((gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ))) ^ (-((n + 1 : ℕ) : ℝ) / 2)) ^ w₂ := by
    refine le_trans hEX_le ?_
    exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hEpsi_pos.le hEpsi_le hw₂)
      (Real.rpow_pos_of_pos hEY_pos _).le
  -- Raise both sides to power `p = (d + 2) / d = 1 + 2 / d > 0`
  let p : ℝ := 1 + 2 / ((n + 1 : ℕ) : ℝ)
  have hp_pos : 0 < p := by positivity
  have hpow := Real.rpow_le_rpow hEX_pos.le hEX_le2 hp_pos.le
  have hg_pos : 0 < gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) := gCone_pos hd hΩ_avg_mem
  have hRHS_simp : (EY ^ w₁ *
      ((gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ))) ^ (-((n + 1 : ℕ) : ℝ) / 2)) ^ w₂) ^ p =
      EY * (gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ)))⁻¹ := by
    rw [Real.mul_rpow (Real.rpow_pos_of_pos hEY_pos _).le
        (Real.rpow_pos_of_pos (Real.rpow_pos_of_pos hg_pos _) _).le,
      ← Real.rpow_mul hEY_pos.le, ← Real.rpow_mul hg_pos.le, ← Real.rpow_mul hg_pos.le]
    have h1 : w₁ * p = 1 := by
      dsimp [w₁, p]
      have h1' : ((n + 1 : ℕ) : ℝ) ≠ 0 := hd_pos.ne'
      have h2' : ((n + 1 : ℕ) : ℝ) + 2 ≠ 0 := by positivity
      field_simp [h1', h2']
    have h2 : (-((n + 1 : ℕ) : ℝ) / 2) * w₂ * p = -1 := by
      dsimp [w₂, p]
      have h1' : ((n + 1 : ℕ) : ℝ) ≠ 0 := hd_pos.ne'
      have h2' : ((n + 1 : ℕ) : ℝ) + 2 ≠ 0 := by positivity
      field_simp [h1', h2']
    rw [h1, h2, Real.rpow_one, Real.rpow_neg_one]
  rw [hRHS_simp] at hpow
  have hmul_g : EX ^ p * gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) ≤ EY := by
    have := mul_le_mul_of_nonneg_right hpow hg_pos.le
    rwa [mul_assoc, inv_mul_cancel₀ hg_pos.ne', mul_one] at this
  -- Substitute `EX = covolume / m` and `EY = (∫ ‖x‖^2) / (m * d)`
  unfold liuFacetBound latticeNSM
  have hEX_split : EX ^ p = (latticeCovolume B) ^ p * (m : ℝ) ^ (-p) := by
    dsimp [EX]
    rw [Real.div_rpow hcov_pos.le hm_pos.le, div_eq_mul_inv, Real.rpow_neg hm_pos.le]
  rw [hEX_split] at hmul_g
  have hm_split : (m : ℝ) ^ (-p) = (m : ℝ)⁻¹ * (m : ℝ) ^ (-(2 : ℝ) / ((n + 1 : ℕ) : ℝ)) := by
    rw [← Real.rpow_neg_one (m : ℝ), ← Real.rpow_add hm_pos]
    congr 1; dsimp [p]; ring
  rw [hm_split] at hmul_g
  have hfinal : (m : ℝ) ^ (-(2 : ℝ) / ((n + 1 : ℕ) : ℝ)) *
        gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) ≤
      (∫ x in voronoiCell B, ‖x‖ ^ 2) /
        (((n + 1 : ℕ) : ℝ) * (latticeCovolume B) ^ p) := by
    rw [le_div_iff₀ (mul_pos hd_pos (Real.rpow_pos_of_pos hcov_pos _))]
    have hmul_md := mul_le_mul_of_nonneg_left hmul_g (mul_pos hm_pos hd_pos).le
    have hL : (m : ℝ) * ((n + 1 : ℕ) : ℝ) *
        ((latticeCovolume B) ^ p * ((m : ℝ)⁻¹ * (m : ℝ) ^ (-(2 : ℝ) / ((n + 1 : ℕ) : ℝ))) *
          gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ))) =
        (m : ℝ) ^ (-(2 : ℝ) / ((n + 1 : ℕ) : ℝ)) *
          gCone (n + 1) (unitSphereArea (n + 1) / (m : ℝ)) *
          (((n + 1 : ℕ) : ℝ) * (latticeCovolume B) ^ p) := by
      field_simp [hm_pos.ne']
    have hR : (m : ℝ) * ((n + 1 : ℕ) : ℝ) * EY = ∫ x in voronoiCell B, ‖x‖ ^ 2 := by
      dsimp [EY]; field_simp [hm_pos.ne', hd_pos.ne']
    linarith
  exact hfinal

/-- **Tianle Liu Theorem B (Universal Lattice Lower Bound Strictly Above Sphere):**
For every dimension `d ≥ 2` and every full-rank lattice `L ⊂ ℝ^d`,
`G(B_d) < G_liu_univ(d) ≤ G(L)`. -/
theorem liu_theorem_B_universal_lower_bound_proof (d : ℕ) (hd : 2 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    G_sphere d < G_liu_univ d ∧ G_liu_univ d ≤ latticeNSM d B := by
  constructor
  · exact G_sphere_lt_G_liu_univ d hd
  · have hm_low : 2 * d ≤ voronoiFacetCount B :=
      minkowski_voronoi_facet_lower_bound d (by omega) B hdet
    have hm_high : voronoiFacetCount B ≤ 2 * (2 ^ d - 1) :=
      minkowski_voronoi_facet_upper_bound d (by omega) B hdet
    have hm3 : 3 ≤ voronoiFacetCount B := by omega
    calc G_liu_univ d
        = liuFacetBound d (2 * (2 ^ d - 1)) := rfl
      _ ≤ liuFacetBound d (voronoiFacetCount B) :=
          liuFacetBound_antitone hd hm3 hm_high
      _ ≤ latticeNSM d B :=
          liu_theorem_B_facet_lower_bound_proof d hd B hdet
