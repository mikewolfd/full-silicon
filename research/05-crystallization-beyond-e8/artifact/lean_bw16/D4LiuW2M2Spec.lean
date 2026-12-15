/-
  D4LiuW2M2Spec.lean
  ==================
  Frozen Milestone W2-M2 specification extracted VERBATIM from `D4LiuSpec.lean`
  for the 4 newly closed Theorem B / Minkowski / Ajjanagadde theorems:
    1. `ajjanagadde_circular_cone_concavity`
    2. `minkowski_voronoi_facet_bound` (both lower `2 * d ≤ m` and upper `m ≤ 2(2^d - 1)`)
    3. `liu_theorem_B_facet_lower_bound`
    4. `liu_theorem_B_universal_lower_bound`

  Together with `D4LiuW2M1Spec.lean` (`d4_lattice_characterization`, `d4_nsm_exact`,
  `liu_theorem_B_recovers_hexagon_2d`), this closes 7 of 8 theorems (4 of 5 previously
  open `sorry`s) in `D4LiuSpec.lean`, leaving ONLY `liu_theorem_A_d4_global_optimality`.
-/

import D4LiuDefs

open scoped BigOperators Matrix

/-- **Ajjanagadde Circular-Cone Concavity Conjecture (proved in Liu `arXiv:2611.00100v2`):**
For every dimension `d ≥ 2`, `Ω ↦ g_d(Ω)^(-d / 2)` is concave on `(0, A_d / 2)`. -/
theorem ajjanagadde_circular_cone_concavity (d : ℕ) (hd : 2 ≤ d) :
    ConcaveOn ℝ (Set.Ioo (0 : ℝ) (unitSphereArea d / 2))
      (fun Ω => (gCone d Ω) ^ (-(d : ℝ) / 2)) := by sorry

/-- **Minkowski's Voronoi Facet Bound:**
Every full-rank `d`-dimensional lattice Voronoi cell (`d ≥ 1`) has between `2 d` and
`2 (2^d - 1)` facets. -/
theorem minkowski_voronoi_facet_bound (d : ℕ) (hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    2 * d ≤ voronoiFacetCount B ∧ voronoiFacetCount B ≤ 2 * (2 ^ d - 1) := by sorry

/-- **Tianle Liu Theorem B (Facet-Count Lower Bound):**
Every full-rank lattice `L ⊂ ℝ^d` (`d ≥ 2`) with `m = voronoiFacetCount B` Voronoi facets
obeys `G(L) ≥ m^(-2/d) g_d(A_d / m)`. -/
theorem liu_theorem_B_facet_lower_bound (d : ℕ) (hd : 2 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    liuFacetBound d (voronoiFacetCount B) ≤ latticeNSM d B := by sorry

/-- **Tianle Liu Theorem B (Universal Lattice Lower Bound Strictly Above Sphere):**
For every dimension `d ≥ 2` and every full-rank lattice `L ⊂ ℝ^d`,
`G(B_d) < G_liu_univ(d) ≤ G(L)`. -/
theorem liu_theorem_B_universal_lower_bound (d : ℕ) (hd : 2 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    G_sphere d < G_liu_univ d ∧ G_liu_univ d ≤ latticeNSM d B := by sorry
