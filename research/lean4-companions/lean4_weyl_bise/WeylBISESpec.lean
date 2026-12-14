/-
  WeylBISESpec.lean
  =================
  Frozen pure-math challenge specification for Suite 3 (`fs-ohy7`, Open-Math Cluster 1):
    - Group 1A-(i): Abstract 4-Step Affine Weyl Alcove Global Optimality Theorem
    - Group 1A-(ii): Infinite Voronoi Characterizations of `D_d` and `E_8`, coset partitions,
      and exact unconditional global optimality rational certificates for `2D_4 ⊂ D_4`
      (`53/32 < 9/4`), `4D_4 ⊂ D_4` (`3521/512 < 117/16`), and `2E_8 ⊂ E_8`
      (`9231/4096 < 19/8 < 195/64`, with `‖μ‖² = (57/64)² = 3249/4096`, refuting deep-hole
      optimality and certifying deep-hole distance `1`)
    - Group 1B-a: Even-cardinality Construction-A parity-decoupling bijection and pure-kernel
      ASTC `BISE` Diophantine minimality (`q = 3, 5, 7`)
    - Group 1C-alg: Depth-3 `16D` `HiDM` (`Full E_8 ⊕ E_8`) exact disjointness, exact `2^40`
      cardinality, schedule-derived zero-remainder L1/L2/honest-L0 table budget (`1,216 B`
      L1+L2; `4,080 B` honest signed-`u16` L0; `5,296 B > 4,096 B` total), and formal
      `D_4^* / D_4` glue-coset `E_8 ⊕ E_8` embedding with concrete `2^40`-element witness

  Matches `WeylBISEProofs.lean` declaration-for-declaration up to `:=`.
-/

import WeylBISEDefs

open scoped BigOperators
open WeylBISE

/-! ### Group 1A-(i): Abstract 4-Step Affine Weyl Alcove Global Optimality Theorem -/

/-- Step 1a (Paraboloid / Bias-Variance Identity):
    `avgDistSq R t = fdVar R + ‖t - μ(R)‖²`, minimized uniquely at `t = μ(R)`. -/
theorem fdVar_paraboloid_identity {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : ι → Vec d) (t : Vec d) :
    avgDistSq R t = fdVar R + vnormSq (t - fdCentroid R) ∧
    fdVar R ≤ avgDistSq R t ∧
    (fdVar R = avgDistSq R t ↔ t = fdCentroid R) := by sorry

/-- Existence and uniqueness of the coset-distance energy `F(t)` whenever every coset
    attains its closest point to every `t ∈ ℝ^d`. -/
theorem cosetEnergy_exists_unique {d : ℕ} {ι : Type*} [Fintype ι]
    (C : ι → Set (Vec d))
    (hmin : ∀ c : ι, ∀ t : Vec d, ∃ v ∈ C c, ∀ w ∈ C c, vdistSq v t ≤ vdistSq w t) :
    (∃ F : Vec d → ℝ, IsCosetEnergy C F) ∧
    (∀ F₁ F₂ : Vec d → ℝ, IsCosetEnergy C F₁ → IsCosetEnergy C F₂ → F₁ = F₂) := by sorry

/-- Step 1b (Variance Minimization Equivalence):
    `min_{R ∈ FD} Var(R) = min_{t ∈ ℝ^d} F(t)`. -/
theorem min_fdVar_eq_min_cosetEnergy {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F) :
    (∀ R : ι → Vec d, IsFD C R → F (fdCentroid R) ≤ fdVar R) ∧
    (∀ t : Vec d, ∃ R : ι → Vec d, IsFD C R ∧ fdVar R ≤ F t) ∧
    (∀ tStar : Vec d, ∀ RStar : ι → Vec d,
      (∀ t : Vec d, F tStar ≤ F t) →
      IsFD C RStar →
      F tStar = avgDistSq RStar tStar →
      fdVar RStar = F tStar ∧ ∀ R : ι → Vec d, IsFD C R → fdVar RStar ≤ fdVar R) := by sorry

/-- Step 2 (Integral Root-Lattice Voronoi Bisector):
    For `v₂, α ∈ L` (`‖α‖² = 2`, `L` integral), the bisector between `v₂` and `v₂ + s α`
    is the integral affine root hyperplane `⟨t, α⟩ = ⟨v₂, α⟩ + s ∈ ℤ`. -/
theorem voronoi_bisector_integral_root {d : ℕ}
    (L : IntegralLattice d) (s : ℤ) (hs : s ≠ 0)
    (v₂ α t : Vec d) (hv₂ : v₂ ∈ L.mem) (hα : α ∈ L.mem) (hα2 : vnormSq α = 2) :
    (vdistSq t v₂ = vdistSq t (v₂ + (s : ℝ) • α) ↔ vdot t α = vdot v₂ α + (s : ℝ)) ∧
    (∃ k : ℤ, vdot v₂ α + (s : ℝ) = (k : ℝ)) := by sorry

/-- Step 3a (Affine Root Reflection Symmetry):
    Every affine root reflection `σ_{α, k}` (`α ∈ L`, `‖α‖² = 2`, `k ∈ ℤ`) is an involutive
    isometry preserving `L` and `L / s L`, hence preserving the coset-distance energy `F`. -/
theorem affine_root_reflection_preserves_cosetEnergy {d : ℕ} {ι : Type*} [Fintype ι]
    (L : IntegralLattice d) (s : ℕ) (C : ι → Set (Vec d)) (F : Vec d → ℝ)
    (hpart : IsLatticeCosetPartition L s C) (hF : IsCosetEnergy C F)
    (α : Vec d) (hα : α ∈ L.mem) (hα2 : vnormSq α = 2) (k : ℤ) :
    (∀ x : Vec d, reflectWall α (k : ℝ) (reflectWall α (k : ℝ) x) = x) ∧
    (∀ x y : Vec d, vdistSq (reflectWall α (k : ℝ) x) (reflectWall α (k : ℝ) y) = vdistSq x y) ∧
    (∀ t : Vec d, F (reflectWall α (k : ℝ) t) = F t) := by sorry

/-- Step 3b (Reflection-Invariance Wall Lemma):
    If `F` is reflection-invariant across hyperplane `H = {x | ⟨x, n⟩ = b}` and equals the
    paraboloid `avgDistSq R_Δ` at an interior point `t₀ + ε n` (`ε > 0`, `t₀ ∈ H`), then
    `⟨μ(R_Δ) - t₀, n⟩ ≥ 0` (i.e., `b ≤ ⟨μ(R_Δ), n⟩`). -/
theorem alcove_wall_centroid_ineq {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F)
    (RΔ : ι → Vec d) (hRΔ : IsFD C RΔ)
    (n t₀ : Vec d) (b ε : ℝ)
    (hn : 0 < vnormSq n) (ht₀ : vdot t₀ n = b) (hε : 0 < ε)
    (hparab : F (t₀ + ε • n) = avgDistSq RΔ (t₀ + ε • n))
    (hrefl : F (reflectWall n b (t₀ + ε • n)) = F (t₀ + ε • n)) :
    b ≤ vdot (fdCentroid RΔ) n ∧ 0 ≤ vdot (fdCentroid RΔ - t₀) n := by sorry

/-- Step 4 (Affine Weyl Alcove Global Optimality Theorem):
    If `R_Δ` is a constant nearest-coset selector on the nonempty open alcove `Δ°`, `F` is
    reflection-invariant across every bounding wall of `Δ`, and `F`-preserving symmetries map
    all of `ℝ^d` into `Δ̄`, then `μ(R_Δ) ∈ Δ̄` and `R_Δ` achieves the exact global minimum of
    `Var(R)` over ALL fundamental domains `R ∈ FD(C)`. -/
theorem affine_weyl_alcove_global_optimality {d : ℕ} {ι K : Type*} [Fintype ι] [Nonempty ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F)
    (n : K → Vec d) (b : K → ℝ)
    (hn : ∀ k : K, 0 < vnormSq (n k))
    (hopen_ne : (openAlcove n b).Nonempty)
    (RΔ : ι → Vec d) (hRΔ : IsFD C RΔ)
    (hnear : IsNearestOn C RΔ (openAlcove n b))
    (hwalls : ∀ k : K, ∃ t₀ : Vec d, ∃ ε : ℝ,
      vdot t₀ (n k) = b k ∧ 0 < ε ∧ t₀ + ε • n k ∈ openAlcove n b ∧
      F (reflectWall (n k) (b k) (t₀ + ε • n k)) = F (t₀ + ε • n k))
    (hfund : ∀ t : Vec d, ∃ t' ∈ closedAlcove n b, F t = F t') :
    (∀ t ∈ closedAlcove n b, F t = fdVar RΔ + vnormSq (t - fdCentroid RΔ)) ∧
    fdCentroid RΔ ∈ closedAlcove n b ∧
    F (fdCentroid RΔ) = fdVar RΔ ∧
    (∀ t : Vec d, fdVar RΔ ≤ F t) ∧
    (∀ R : ι → Vec d, IsFD C R → fdVar RΔ ≤ fdVar R) := by sorry

/-! ### Group 1A-(ii): Infinite Voronoi Characterizations & Exact Rational Certificates -/

/-- Exact infinite Voronoi cell characterization for `D_d` (`d ≥ 2`):
    `y ∈ V(D_d) ↔ ∀ i ≠ j, |y_i| + |y_j| ≤ 1`. -/
theorem voronoi_D_lattice {d : ℕ} (hd : 2 ≤ d) (y : Vec d) :
    (∀ i j : Fin d, i ≠ j → |y i| + |y j| ≤ 1) ↔
    (∀ w : Vec d, IsDn w → 2 * vdot y w ≤ vnormSq w) := by sorry

/-- Exact infinite Voronoi cell characterization for `E_8`:
    `y ∈ V(E_8)` iff `y` satisfies all 112 Type-1 and 128 Type-2 root inequalities. -/
theorem voronoi_E8_lattice (y : Vec 8) :
    ((∀ i j : Fin 8, i ≠ j → |y i| + |y j| ≤ 1) ∧
     (∀ σ : Fin 8 → Bool, Even (countTrue σ) → (∑ i : Fin 8, signBool (σ i) * y i) ≤ 2)) ↔
    (∀ w : Vec 8, IsE8 w → 2 * vdot y w ≤ vnormSq w) := by sorry

/-- Exact rational global optimality certificate for `2D_4 ⊂ D_4` (`M = 16`):
    complete coset partition of `D_4 / 2D_4`, unshifted `9/4`, alcove global optimum
    `53/32 < 9/4` over ALL fundamental domains. -/
theorem d4_s2_global_optimality_cert :
    IsLatticeCosetPartition D4Lattice 2 (d4Coset 2) ∧
    IsFD (d4Coset 2) d4s2AlcoveFD ∧
    fdVar d4s2AlcoveFD = 53 / 32 ∧
    (53 / 32 : ℝ) < 9 / 4 ∧
    (∃ F : Vec 4 → ℝ, IsCosetEnergy (d4Coset 2) F ∧ F 0 = 9 / 4 ∧ ∀ t : Vec 4, 53 / 32 ≤ F t) ∧
    (∀ R : Fin 16 → Vec 4, IsFD (d4Coset 2) R → 53 / 32 ≤ fdVar R) := by sorry

/-- Exact rational global optimality certificate for `4D_4 ⊂ D_4` (`M = 256`):
    complete coset partition of `D_4 / 4D_4`, unshifted `117/16`, alcove global optimum
    `3521/512 < 117/16` over ALL fundamental domains. -/
theorem d4_s4_global_optimality_cert :
    IsLatticeCosetPartition D4Lattice 4 (d4Coset 4) ∧
    IsFD (d4Coset 4) d4s4AlcoveFD ∧
    fdVar d4s4AlcoveFD = 3521 / 512 ∧
    (3521 / 512 : ℝ) < 117 / 16 ∧
    (∃ F : Vec 4 → ℝ, IsCosetEnergy (d4Coset 4) F ∧ F 0 = 117 / 16 ∧ ∀ t : Vec 4, 3521 / 512 ≤ F t) ∧
    (∀ R : Fin 256 → Vec 4, IsFD (d4Coset 4) R → 3521 / 512 ≤ fdVar R) := by sorry

/-- Exact rational global optimality & deep-hole refutation certificate for `2E_8 ⊂ E_8` (`M = 256`):
    complete coset partition of `E_8 / 2E_8`, deep-hole distance `min_{w ∈ E_8} ‖τ_dh - w‖² = 1`,
    unshifted average norm² `195/64`, deep hole `F(τ_dh) = 19/8`, centroid
    `‖μ‖² = (57/64)² = 3249/4096`, and alcove global optimum
    `9231/4096 = 195/64 - 3249/4096 < 19/8 < 195/64` over ALL fundamental domains. -/
theorem e8_s2_global_optimality_and_deep_hole_cert :
    IsLatticeCosetPartition E8Lattice 2 e8Coset2 ∧
    (∀ w : Vec 8, IsE8 w → 1 ≤ vdistSq e8DeepHole w) ∧
    vdistSq e8DeepHole 0 = 1 ∧
    IsFD e8Coset2 e8s2AlcoveFD ∧
    avgDistSq e8s2AlcoveFD 0 = 195 / 64 ∧
    vnormSq (fdCentroid e8s2AlcoveFD) = (57 / 64 : ℝ) ^ 2 ∧
    vnormSq (fdCentroid e8s2AlcoveFD) = 3249 / 4096 ∧
    fdVar e8s2AlcoveFD = 9231 / 4096 ∧
    (9231 / 4096 : ℝ) < 19 / 8 ∧
    (19 / 8 : ℝ) < 195 / 64 ∧
    (∃ F : Vec 8 → ℝ, IsCosetEnergy e8Coset2 F ∧
      F 0 = 195 / 64 ∧ F e8DeepHole = 19 / 8 ∧ ∀ t : Vec 8, 9231 / 4096 ≤ F t) ∧
    (∀ R : Fin 256 → Vec 8, IsFD e8Coset2 R → 9231 / 4096 ≤ fdVar R) := by sorry

/-! ### Group 1B-a: Construction-A Parity-Decoupling Bijection & BISE Diophantine Minimality -/

/-- Exact parity-decoupling bijection between `Λ(C) ∩ {0, ..., 2q - 1}^d` and
    `C × (Fin d → Fin q)` via `c_i = p_i + 2 u_i`, plus exact cardinality `|C| · q^d`. -/
theorem constructionA_parity_decoupling_bijection {d q : ℕ}
    (C : Set (Fin d → ZMod 2)) [DecidablePred (· ∈ C)] :
    (∃ e : ConstructionABox C q ≃ {p : Fin d → ZMod 2 // p ∈ C} × (Fin d → Fin q),
      ∀ x : ConstructionABox C q, ∀ i : Fin d,
        (x.val i).val = ((e x).1.val i).val + 2 * ((e x).2 i).val) ∧
    Fintype.card (ConstructionABox C q) =
      Fintype.card {p : Fin d → ZMod 2 // p ∈ C} * q ^ d := by sorry

/-- Pure-kernel Diophantine minimality for `q = 3`:
    `(m = 5, W = 8)` (`8/5`, `512 B ≤ 1 KiB` LUT) uniquely minimizes `W/m` across all `W ≤ 10`,
    and remains unbeatable for all `W ≤ 26`, with exact first strict beat `(m = 17, W = 27)`. -/
theorem bise_diophantine_q3_unique_min :
    biseFeasible 3 5 8 ∧
    biseGpuLutBytes 3 5 8 = 512 ∧
    biseGpuLutBytes 3 5 8 ≤ 1024 ∧
    (∀ m W : ℕ, biseFeasible 3 m W → W ≤ 10 →
      (8 / 5 : ℚ) ≤ biseRate m W ∧ (biseRate m W = 8 / 5 ↔ m = 5 ∧ W = 8)) ∧
    (∀ m W : ℕ, biseFeasible 3 m W → W ≤ 26 → (8 / 5 : ℚ) ≤ biseRate m W) ∧
    biseFeasible 3 17 27 ∧
    biseRate 17 27 < 8 / 5 := by sorry

/-- Pure-kernel Diophantine minimality for `q = 5`:
    `(m = 3, W = 7)` (`7/3`, `256 B ≤ 1 KiB` LUT) uniquely minimizes `W/m` across all `W ≤ 10`. -/
theorem bise_diophantine_q5_unique_min :
    biseFeasible 5 3 7 ∧
    biseGpuLutBytes 5 3 7 = 256 ∧
    biseGpuLutBytes 5 3 7 ≤ 1024 ∧
    (∀ m W : ℕ, biseFeasible 5 m W → W ≤ 10 →
      (7 / 3 : ℚ) ≤ biseRate m W ∧ (biseRate m W = 7 / 3 ↔ m = 3 ∧ W = 7)) := by sorry

/-- Pure-kernel Diophantine lower bound for `q = 7`:
    for ALL `1 ≤ W ≤ 16` and `m ≥ 1` with `7^m ≤ 2^W`, `W/m ≥ 3` (no strict beat below `W = 17`),
    with exact sharpness witness `(m = 6, W = 17)`. -/
theorem bise_diophantine_q7_no_beat_le_16 :
    (∀ m W : ℕ, biseFeasible 7 m W → W ≤ 16 → (3 : ℚ) ≤ biseRate m W) ∧
    biseFeasible 7 6 17 ∧
    biseRate 6 17 < 3 := by sorry

/-! ### Group 1C-alg: Exact Depth-3 `16D` `HiDM` Disjointness, `2^40` Cardinality & `E_8 ⊕ E_8` Realization -/

/-- For any pairwise-disjoint family of 4D glue-class shells `Shell c i` of sizes
    `[32, 32, 64, 64, 128, 128, 256, 256]`, the Depth-3 `16D` `HiDM` schedule forms
    9 pairwise-disjoint 8D L1 super-shells of exact sizes `2^{c_u}`
    (`c = [16,16,17,17,18,18,19,19,20]`), yields exact `2^40` distinct 16D codewords,
    satisfies exact positivity, attainment, and zero-remainder divisibility at both L1 and L2,
    and yields schedule-derived `T1 + T2 = 704 + 512 = 1,216 B` and honest signed-`u16`
    total `4,080 + 1,216 = 5,296 B > 4,096 B`. -/
theorem hidm_depth3_16d_exact_cardinality_and_sram {α : Type*} [DecidableEq α]
    (Shell : Fin 4 → Fin 8 → Finset α)
    (hdisj : ∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
      (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂))
    (hcard : ∀ c : Fin 4, ∀ i : Fin 8, (Shell c i).card = WeylBISECert.hidmShSize i.val) :
    (∀ u₁ u₂ : Fin 9, u₁ ≠ u₂ → Disjoint (hidmSuperShell Shell u₁) (hidmSuperShell Shell u₂)) ∧
    (∀ u : Fin 9, (hidmSuperShell Shell u).card = 2 ^ WeylBISECert.hidmL1Bit u.val) ∧
    (hidmCodebook16 Shell).card = 2 ^ 40 ∧
    (∀ u : Fin 9,
      0 < WeylBISECert.hidmL1MinSz u.val ∧
      WeylBISECert.hidmL1MinSz u.val ∣ (hidmSuperShell Shell u).card ∧
      (∃ t ∈ WeylBISECert.hidmL1Schedule.getD u.val [],
        WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 =
          WeylBISECert.hidmL1MinSz u.val) ∧
      (∀ t ∈ WeylBISECert.hidmL1Schedule.getD u.val [],
        WeylBISECert.hidmL1MinSz u.val ≤
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 ∧
        WeylBISECert.hidmL1MinSz u.val ∣
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2)) ∧
    (0 < WeylBISECert.hidmL2MinSz ∧
      WeylBISECert.hidmL2MinSz = 2 ^ 32 ∧
      WeylBISECert.hidmL2MinSz ∣ (hidmCodebook16 Shell).card ∧
      (∃ p ∈ WeylBISECert.hidmL2Schedule,
        2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 =
          WeylBISECert.hidmL2MinSz) ∧
      (∀ p ∈ WeylBISECert.hidmL2Schedule,
        WeylBISECert.hidmL2MinSz ≤
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 ∧
        WeylBISECert.hidmL2MinSz ∣
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2)) ∧
    (WeylBISECert.hidmPtsPerGlue = 960 ∧
      8 ∣ WeylBISECert.hidmPtsPerGlue ∧
      WeylBISECert.hidmT1Entries = 352 ∧
      WeylBISECert.hidmT2Entries = 256 ∧
      WeylBISECert.hidmT1Bytes = 704 ∧
      WeylBISECert.hidmT2Bytes = 512 ∧
      WeylBISECert.hidmT1Bytes + WeylBISECert.hidmT2Bytes = 1216 ∧
      WeylBISECert.hidmL0HonestSignedBytes = 4080 ∧
      WeylBISECert.hidmTotalHonestBytes = 5296 ∧
      4096 < WeylBISECert.hidmTotalHonestBytes) := by sorry

/-- Formal `Full E_8 ⊕ E_8` lattice realization via `D_4^* / D_4` glue cosets:
    (1) the 4 glue cosets `d4GlueCoset c` are pairwise disjoint in `ℝ^4`;
    (2) diagonal gluing characterizes `E_8`: `concat44 x y ∈ E_8 ↔ ∃ c, x, y ∈ d4GlueCoset c`;
    (3) every odd-integer 4-tuple's 16 sign patterns split exactly 8 in `d4GlueCoset 2` and 8 in
        `d4GlueCoset 3` (certifying the exact `/ 8` shared half-integer L0 orbit count);
    (4) the 16D embedding `((x, y), (z, w)) ↦ (concat44 x y, concat44 z w)` is injective, and
        any within-coset-disjoint family `Shell c i ⊆ d4GlueCoset c` automatically has
        cross-coset disjointness and embeds `hidmSuperShell` into `E_8` and `hidmCodebook16`
        into `E_8 × E_8`;
    (5) there exists a concrete glue-class shell family realizing `[32,32,64,64,128,128,256,256]`
        and yielding an explicit `2^40`-element finite subset `S ⊆ E_8 × E_8`. -/
theorem hidm_e8_glue_embedding_and_witness :
    (∀ c₁ c₂ : Fin 4, ∀ v : Vec 4,
      v ∈ d4GlueCoset c₁ → v ∈ d4GlueCoset c₂ → c₁ = c₂) ∧
    (∀ x y : Vec 4,
      IsE8 (concat44 x y) ↔ ∃ c : Fin 4, x ∈ d4GlueCoset c ∧ y ∈ d4GlueCoset c) ∧
    (∀ a : Fin 4 → ℤ, (∀ i : Fin 4, a i % 2 = 1) →
      let pt : (Fin 4 → Bool) → Vec 4 := fun σ i => (signBool (σ i) * (a i : ℝ)) / 2
      Function.Injective pt ∧
      (Finset.univ.filter (fun σ : Fin 4 → Bool =>
        (∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 0)).card = 8 ∧
      (Finset.univ.filter (fun σ : Fin 4 → Bool =>
        (∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 2)).card = 8 ∧
      (∀ σ : Fin 4 → Bool,
        ((∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 0 ↔ pt σ ∈ d4GlueCoset 2) ∧
        ((∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 2 ↔ pt σ ∈ d4GlueCoset 3))) ∧
    Function.Injective (fun q : (Vec 4 × Vec 4) × (Vec 4 × Vec 4) =>
      (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)) ∧
    (∀ [DecidableEq (Vec 4)] (Shell : Fin 4 → Fin 8 → Finset (Vec 4)),
      (∀ c : Fin 4, ∀ i : Fin 8, ∀ v ∈ Shell c i, v ∈ d4GlueCoset c) →
      (∀ c : Fin 4, ∀ i₁ i₂ : Fin 8, i₁ ≠ i₂ → Disjoint (Shell c i₁) (Shell c i₂)) →
      (∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
        (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂)) ∧
      (∀ u : Fin 9, ∀ p ∈ hidmSuperShell Shell u, IsE8 (concat44 p.1 p.2)) ∧
      (∀ q ∈ hidmCodebook16 Shell,
        IsE8 (concat44 q.1.1 q.1.2) ∧ IsE8 (concat44 q.2.1 q.2.2))) ∧
    (∃ Shell : Fin 4 → Fin 8 → Finset (Vec 4),
      (∀ c : Fin 4, ∀ i : Fin 8, ∀ v ∈ Shell c i, v ∈ d4GlueCoset c) ∧
      (∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
        (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂)) ∧
      (∀ c : Fin 4, ∀ i : Fin 8, (Shell c i).card = WeylBISECert.hidmShSize i.val) ∧
      (∃ S : Finset (Vec 8 × Vec 8),
        S.card = 2 ^ 40 ∧
        (∀ w ∈ S, IsE8 w.1 ∧ IsE8 w.2) ∧
        (∀ [DecidableEq (Vec 4)], ∀ w : Vec 8 × Vec 8,
          w ∈ S ↔ ∃ q ∈ hidmCodebook16 Shell,
            w = (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)))) := by sorry
