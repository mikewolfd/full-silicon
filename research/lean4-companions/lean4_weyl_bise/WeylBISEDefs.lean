/-
  WeylBISEDefs.lean
  =================
  Pure mathematical definitions for Suite 3 (`fs-ohy7`, Open-Math Cluster 1):
    - Section 1A: Abstract Euclidean fundamental-domain variance, coset-distance energy `F(t)`,
      orthogonal hyperplane reflections, affine Weyl alcoves, integral lattices, concrete `D_d`,
      `D_4 / s D_4`, `E_8 / 2 E_8`, deep hole `τ_dh = (1, 0, ..., 0)`, and concrete certificate FDs
    - Section 1B-a: Even-cardinality Construction-A box `Λ ∩ {0, ..., 2q - 1}^d` and ASTC `BISE`
      feasibility, rate `W / m`, and GPU LUT byte count
    - Section 1C-alg: Depth-3 `16D` `HiDM` (`Full E_8 ⊕ E_8`) hierarchical super-shell and
      codebook construction over arbitrary disjoint 4D glue-class shells

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import WeylBISECertData
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Rat.Lemmas
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Nat.Log
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Finset.Prod
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Int.Cast.Lemmas
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace WeylBISE

/-! ### Section 1A: Abstract Euclidean & Affine Weyl Alcove Framework -/

/-- `d`-dimensional Euclidean vectors over `ℝ`. -/
abbrev Vec (d : ℕ) := Fin d → ℝ

/-- Standard Euclidean inner product on `Vec d`. -/
def vdot {d : ℕ} (u v : Vec d) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Standard squared Euclidean norm on `Vec d`. -/
def vnormSq {d : ℕ} (u : Vec d) : ℝ :=
  ∑ i : Fin d, (u i) ^ 2

/-- Squared Euclidean distance `‖u - v‖²`. -/
def vdistSq {d : ℕ} (u v : Vec d) : ℝ :=
  vnormSq (u - v)

/-- A fundamental domain (system of coset representatives) for coset family `C`. -/
def IsFD {d : ℕ} {ι : Type*} (C : ι → Set (Vec d)) (R : ι → Vec d) : Prop :=
  ∀ c : ι, R c ∈ C c

/-- Arithmetic centroid `μ(R) = (1 / |ι|) ∑_c R(c)`. -/
noncomputable def fdCentroid {d : ℕ} {ι : Type*} [Fintype ι] (R : ι → Vec d) : Vec d :=
  fun j => (∑ c : ι, R c j) / (Fintype.card ι : ℝ)

/-- Average squared distance `(1 / |ι|) ∑_c ‖R(c) - t‖²` from representatives to shift `t`. -/
noncomputable def avgDistSq {d : ℕ} {ι : Type*} [Fintype ι] (R : ι → Vec d) (t : Vec d) : ℝ :=
  (∑ c : ι, vdistSq (R c) t) / (Fintype.card ι : ℝ)

/-- Discrete variance `Var(R) = (1 / |ι|) ∑_c ‖R(c) - μ(R)‖²`. -/
noncomputable def fdVar {d : ℕ} {ι : Type*} [Fintype ι] (R : ι → Vec d) : ℝ :=
  avgDistSq R (fdCentroid R)

/-- Coset-distance energy `F(t) = (1 / |ι|) ∑_c dist(t, C c)²`:
    lower-bounds `avgDistSq R t` for every FD `R`, and is attained by some FD at every `t`. -/
def IsCosetEnergy {d : ℕ} {ι : Type*} [Fintype ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) : Prop :=
  (∀ t : Vec d, ∀ R : ι → Vec d, IsFD C R → F t ≤ avgDistSq R t) ∧
  (∀ t : Vec d, ∃ R : ι → Vec d, IsFD C R ∧ F t = avgDistSq R t)

/-- Nearest-coset optimality of a fixed representative family `R` on a set `S ⊆ ℝ^d`. -/
def IsNearestOn {d : ℕ} {ι : Type*}
    (C : ι → Set (Vec d)) (R : ι → Vec d) (S : Set (Vec d)) : Prop :=
  ∀ t ∈ S, ∀ c : ι, ∀ v ∈ C c, vdistSq (R c) t ≤ vdistSq v t

/-- Orthogonal reflection across the affine hyperplane `{x | ⟨x, n⟩ = b}`. -/
noncomputable def reflectWall {d : ℕ} (n : Vec d) (b : ℝ) (x : Vec d) : Vec d :=
  x - ((2 * (vdot x n - b)) / vnormSq n) • n

/-- Open polyhedral alcove `{t | ∀ k, b k < ⟨t, n k⟩}`. -/
def openAlcove {d : ℕ} {K : Type*} (n : K → Vec d) (b : K → ℝ) : Set (Vec d) :=
  {t : Vec d | ∀ k : K, b k < vdot t (n k)}

/-- Closed polyhedral alcove `{t | ∀ k, b k ≤ ⟨t, n k⟩}`. -/
def closedAlcove {d : ℕ} {K : Type*} (n : K → Vec d) (b : K → ℝ) : Set (Vec d) :=
  {t : Vec d | ∀ k : K, b k ≤ vdot t (n k)}

/-- An integral lattice `L ⊂ ℝ^d`: additive subgroup with integer pairwise inner products. -/
structure IntegralLattice (d : ℕ) where
  mem : Set (Vec d)
  zero_mem : (0 : Vec d) ∈ mem
  add_mem : ∀ {u v : Vec d}, u ∈ mem → v ∈ mem → u + v ∈ mem
  neg_mem : ∀ {u : Vec d}, u ∈ mem → -u ∈ mem
  integral_dot : ∀ {u v : Vec d}, u ∈ mem → v ∈ mem → ∃ z : ℤ, vdot u v = (z : ℝ)

/-- Complete coset partition of `L / s L` indexed by `ι`. -/
def IsLatticeCosetPartition {d : ℕ} {ι : Type*}
    (L : IntegralLattice d) (s : ℕ) (C : ι → Set (Vec d)) : Prop :=
  (∀ c : ι, ∃ u ∈ L.mem, C c = {v : Vec d | v ∈ L.mem ∧ ∃ w ∈ L.mem, v - u = (s : ℝ) • w}) ∧
  (∀ u ∈ L.mem, ∃ c : ι, u ∈ C c) ∧
  (∀ c₁ c₂ : ι, ∀ u : Vec d, u ∈ C c₁ → u ∈ C c₂ → c₁ = c₂)

/-! ### Section 1A Concrete Lattices: `D_d`, `D_4 / s D_4`, `E_8 / 2 E_8` -/

/-- Standard root lattice `D_d = {v ∈ ℤ^d | ∑ v_i is even}`. -/
def IsDn {d : ℕ} (v : Vec d) : Prop :=
  ∃ z : Fin d → ℤ, (∀ i, v i = (z i : ℝ)) ∧ Even (∑ i : Fin d, z i)

/-- Standard root lattice `E_8 = D_8 ∪ (D_8 + (1/2)^8)` in doubled integer coordinates:
    `v ∈ E_8` iff `2 v ∈ ℤ^8` with uniform coordinate parity and sum divisible by 4. -/
def IsE8 (v : Vec 8) : Prop :=
  ∃ w : Fin 8 → ℤ,
    (∀ i, v i = (w i : ℝ) / 2) ∧
    (∀ i, (w i).emod 2 = (w 0).emod 2) ∧
    (∑ i : Fin 8, w i).emod 4 = 0

private lemma dvd4_mul_even_defs (a b : ℤ) (ha : a % 2 = 0) (hb : b % 2 = 0) : (4 : ℤ) ∣ a * b :=
  ⟨(a / 2) * (b / 2), by
    have h1 : a = 2 * (a / 2) := by omega
    have h2 : b = 2 * (b / 2) := by omega
    calc a * b = (2 * (a / 2)) * (2 * (b / 2)) := by rw [← h1, ← h2]
      _ = 4 * ((a / 2) * (b / 2)) := by ring⟩

/-- `D_4` bundled as an `IntegralLattice 4`. -/
def D4Lattice : IntegralLattice 4 where
  mem := {v : Vec 4 | IsDn v}
  zero_mem := ⟨0, fun _ => by simp, by simp⟩
  add_mem := by
    rintro u v ⟨zu, hzu, heu⟩ ⟨zv, hzv, hev⟩
    refine ⟨zu + zv, fun i => by simp [hzu i, hzv i], ?_⟩
    simpa [Finset.sum_add_distrib] using heu.add hev
  neg_mem := by
    rintro u ⟨zu, hzu, heu⟩
    refine ⟨-zu, fun i => by simp [hzu i], ?_⟩
    simpa [Finset.sum_neg_distrib] using heu.neg
  integral_dot := by
    rintro u v ⟨zu, hzu, _⟩ ⟨zv, hzv, _⟩
    refine ⟨∑ i : Fin 4, zu i * zv i, ?_⟩
    simp only [vdot, hzu, hzv, Int.cast_sum, Int.cast_mul]

lemma mem_D4Lattice (v : Vec 4) : v ∈ D4Lattice.mem ↔ IsDn v := Iff.rfl

/-- `E_8` bundled as an `IntegralLattice 8`. -/
def E8Lattice : IntegralLattice 8 where
  mem := {v : Vec 8 | IsE8 v}
  zero_mem := ⟨0, fun _ => by simp, fun _ => rfl, by decide⟩
  add_mem := by
    rintro u v ⟨wu, hwu, hpu, hsu⟩ ⟨wv, hwv, hpv, hsv⟩
    refine ⟨wu + wv, fun i => by simp [hwu i, hwv i]; ring, ?_, ?_⟩
    · intro i
      have h1 := hpu i; have h2 := hpv i
      change (wu i + wv i) % 2 = (wu 0 + wv 0) % 2
      change wu i % 2 = wu 0 % 2 at h1
      change wv i % 2 = wv 0 % 2 at h2
      omega
    · change (∑ i : Fin 8, (wu i + wv i)) % 4 = 0
      change (∑ i : Fin 8, wu i) % 4 = 0 at hsu
      change (∑ i : Fin 8, wv i) % 4 = 0 at hsv
      rw [Finset.sum_add_distrib]; omega
  neg_mem := by
    rintro u ⟨wu, hwu, hpu, hsu⟩
    refine ⟨-wu, fun i => by simp [hwu i]; ring, ?_, ?_⟩
    · intro i
      have h1 := hpu i
      change (-wu i) % 2 = (-wu 0) % 2
      change wu i % 2 = wu 0 % 2 at h1
      omega
    · change (∑ i : Fin 8, (-wu i)) % 4 = 0
      change (∑ i : Fin 8, wu i) % 4 = 0 at hsu
      rw [Finset.sum_neg_distrib]; omega
  integral_dot := by
    rintro u v ⟨wu, hwu, hpu, hsu⟩ ⟨wv, hwv, hpv, hsv⟩
    change ∀ i, wu i % 2 = wu 0 % 2 at hpu
    change ∀ i, wv i % 2 = wv 0 % 2 at hpv
    change (∑ i : Fin 8, wu i) % 4 = 0 at hsu
    change (∑ i : Fin 8, wv i) % 4 = 0 at hsv
    have h4 : (∑ i : Fin 8, wu i * wv i) % 4 = 0 := by
      have hpar_cases :
          (wu 0 % 2 = 0 ∨ wu 0 % 2 = 1) ∧ (wv 0 % 2 = 0 ∨ wv 0 % 2 = 1) := by
        omega
      rcases hpar_cases with ⟨hu0 | hu0, hv0 | hv0⟩
      · have hdvd : (4 : ℤ) ∣ ∑ i : Fin 8, wu i * wv i :=
          Finset.dvd_sum (fun i _ => dvd4_mul_even_defs (wu i) (wv i)
            (by have := hpu i; omega) (by have := hpv i; omega))
        rcases hdvd with ⟨q, hq⟩; omega
      · have heq : ∑ i : Fin 8, wu i * wv i =
            (∑ i : Fin 8, wu i * (wv i - 1)) + ∑ i : Fin 8, wu i := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun i _ => by ring)
        have hdvd : (4 : ℤ) ∣ ∑ i : Fin 8, wu i * (wv i - 1) :=
          Finset.dvd_sum (fun i _ => dvd4_mul_even_defs (wu i) (wv i - 1)
            (by have := hpu i; omega) (by have := hpv i; omega))
        rcases hdvd with ⟨q, hq⟩; omega
      · have heq : ∑ i : Fin 8, wu i * wv i =
            (∑ i : Fin 8, (wu i - 1) * wv i) + ∑ i : Fin 8, wv i := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun i _ => by ring)
        have hdvd : (4 : ℤ) ∣ ∑ i : Fin 8, (wu i - 1) * wv i :=
          Finset.dvd_sum (fun i _ => dvd4_mul_even_defs (wu i - 1) (wv i)
            (by have := hpu i; omega) (by have := hpv i; omega))
        rcases hdvd with ⟨q, hq⟩; omega
      · have heq : ∑ i : Fin 8, wu i * wv i =
            (∑ i : Fin 8, (wu i - 1) * (wv i - 1)) +
              (∑ i : Fin 8, wu i) + (∑ i : Fin 8, wv i) - 8 := by
          have h8 : (8 : ℤ) = ∑ _i : Fin 8, (1 : ℤ) := by decide
          rw [h8, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl (fun i _ => by ring)
        have hdvd : (4 : ℤ) ∣ ∑ i : Fin 8, (wu i - 1) * (wv i - 1) :=
          Finset.dvd_sum (fun i _ => dvd4_mul_even_defs (wu i - 1) (wv i - 1)
            (by have := hpu i; omega) (by have := hpv i; omega))
        rcases hdvd with ⟨q, hq⟩; omega
    refine ⟨(∑ i : Fin 8, wu i * wv i) / 4, ?_⟩
    have hmul : (∑ i : Fin 8, wu i * wv i) = 4 * ((∑ i : Fin 8, wu i * wv i) / 4) := by omega
    have hdot : vdot u v = ((∑ i : Fin 8, wu i * wv i : ℤ) : ℝ) / 4 := by
      simp only [vdot, hwu, hwv, Int.cast_sum, Int.cast_mul]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hdot]; conv_lhs => rw [hmul]
    rw [Int.cast_mul, Int.cast_ofNat]; ring

lemma mem_E8Lattice (v : Vec 8) : v ∈ E8Lattice.mem ↔ IsE8 v := Iff.rfl

/-- Map `Bool` to `{+1, -1} ⊂ ℝ` (`true ↦ -1`, `false ↦ +1`). -/
def signBool (b : Bool) : ℝ :=
  if b then -1 else 1

/-- Number of `true` entries in `σ : Fin d → Bool`. -/
def countTrue {d : ℕ} (σ : Fin d → Bool) : ℕ :=
  (Finset.univ.filter (fun i => σ i = true)).card

/-- Canonical basis representative of the `k`-th coset in `D_4 / s D_4`
    (with Bourbaki `D_4` basis `(1,-1,0,0), (0,1,-1,0), (0,0,1,-1), (0,0,1,1)`). -/
def d4CosetBase (s : ℕ) (k : Fin (s ^ 4)) : Vec 4 :=
  let m3 : ℤ := (k.val % s : ℕ)
  let m2 : ℤ := ((k.val / s) % s : ℕ)
  let m1 : ℤ := ((k.val / (s * s)) % s : ℕ)
  let m0 : ℤ := ((k.val / (s * s * s)) % s : ℕ)
  ![(m0 : ℝ), ((-m0 + m1 : ℤ) : ℝ), ((-m1 + m2 + m3 : ℤ) : ℝ), ((-m2 + m3 : ℤ) : ℝ)]

/-- The `k`-th coset `u_k + s D_4` of `D_4 / s D_4`. -/
def d4Coset (s : ℕ) (k : Fin (s ^ 4)) : Set (Vec 4) :=
  {v : Vec 4 | IsDn v ∧ ∃ w : Vec 4, IsDn w ∧ v - d4CosetBase s k = (s : ℝ) • w}

/-- Canonical basis representative of the `k`-th coset in `E_8 / 2 E_8`
    (using standard `E_8` basis with doubled rows `(4,0..0), (-2,2,0..0), ..., (1^8)`). -/
noncomputable def e8CosetBase2 (k : Fin 256) : Vec 8 :=
  let b0 : ℤ := (k.val % 2 : ℕ)
  let b1 : ℤ := ((k.val / 2) % 2 : ℕ)
  let b2 : ℤ := ((k.val / 4) % 2 : ℕ)
  let b3 : ℤ := ((k.val / 8) % 2 : ℕ)
  let b4 : ℤ := ((k.val / 16) % 2 : ℕ)
  let b5 : ℤ := ((k.val / 32) % 2 : ℕ)
  let b6 : ℤ := ((k.val / 64) % 2 : ℕ)
  let b7 : ℤ := ((k.val / 128) % 2 : ℕ)
  ![((4 * b0 - 2 * b1 + b7 : ℤ) : ℝ) / 2,
    ((2 * b1 - 2 * b2 + b7 : ℤ) : ℝ) / 2,
    ((2 * b2 - 2 * b3 + b7 : ℤ) : ℝ) / 2,
    ((2 * b3 - 2 * b4 + b7 : ℤ) : ℝ) / 2,
    ((2 * b4 - 2 * b5 + b7 : ℤ) : ℝ) / 2,
    ((2 * b5 - 2 * b6 + b7 : ℤ) : ℝ) / 2,
    ((2 * b6 + b7 : ℤ) : ℝ) / 2,
    (b7 : ℝ) / 2]

/-- The `k`-th coset `u_k + 2 E_8` of `E_8 / 2 E_8`. -/
def e8Coset2 (k : Fin 256) : Set (Vec 8) :=
  {v : Vec 8 | IsE8 v ∧ ∃ w : Vec 8, IsE8 w ∧ v - e8CosetBase2 k = (2 : ℝ) • w}

/-- Embedding of `Vec4Z` into `Vec 4`. -/
def vec4ZToReal (v : WeylBISECert.Vec4Z) : Vec 4 :=
  ![(v.x0 : ℝ), (v.x1 : ℝ), (v.x2 : ℝ), (v.x3 : ℝ)]

/-- Embedding of doubled-integer `Vec8Z` into `Vec 8` via `v ↦ v / 2`. -/
noncomputable def vec8ZToHalfReal (v : WeylBISECert.Vec8Z) : Vec 8 :=
  ![(v.x0 : ℝ) / 2, (v.x1 : ℝ) / 2, (v.x2 : ℝ) / 2, (v.x3 : ℝ) / 2,
    (v.x4 : ℝ) / 2, (v.x5 : ℝ) / 2, (v.x6 : ℝ) / 2, (v.x7 : ℝ) / 2]

/-- Certified alcove-optimal fundamental domain for `2 D_4 ⊂ D_4` (`M = 16`). -/
def d4s2AlcoveFD (k : Fin 16) : Vec 4 :=
  vec4ZToReal (WeylBISECert.d4s2AlcoveList[k.val]'(by
    rw [WeylBISECert.d4s2AlcoveList_len]; exact k.isLt))

/-- Certified alcove-optimal fundamental domain for `4 D_4 ⊂ D_4` (`M = 256`). -/
def d4s4AlcoveFD (k : Fin 256) : Vec 4 :=
  vec4ZToReal (WeylBISECert.d4s4AlcoveList[k.val]'(by
    rw [WeylBISECert.d4s4AlcoveList_len]; exact k.isLt))

/-- Certified alcove-optimal fundamental domain for `2 E_8 ⊂ E_8` (`M = 256`). -/
noncomputable def e8s2AlcoveFD (k : Fin 256) : Vec 8 :=
  vec8ZToHalfReal (WeylBISECert.e8s2AlcoveList[k.val]'(by
    rw [WeylBISECert.e8s2AlcoveList_len]; exact k.isLt))

/-- Exact `E_8` deep hole `τ_dh = (1, 0, 0, 0, 0, 0, 0, 0)`. -/
def e8DeepHole : Vec 8 :=
  ![1, 0, 0, 0, 0, 0, 0, 0]

/-! ### Section 1B-a: Construction-A Parity Decoupling & BISE Diophantine Definitions -/

/-- Even-cardinality Construction-A box `Λ(C) ∩ {0, ..., 2q - 1}^d`:
    vectors `c : Fin d → Fin (2 * q)` whose coordinatewise mod-2 reduction lies in binary code `C`. -/
abbrev ConstructionABox {d : ℕ} (C : Set (Fin d → ZMod 2)) (q : ℕ) : Type :=
  {c : Fin d → Fin (2 * q) // (fun i => ((c i).val : ZMod 2)) ∈ C}

/-- Feasibility of packing `m ≥ 1` base-`q` digits into `W ≥ 1` bits (`q^m ≤ 2^W`). -/
def biseFeasible (q m W : ℕ) : Prop :=
  1 ≤ m ∧ 1 ≤ W ∧ q ^ m ≤ 2 ^ W

/-- Exact rational packing rate `W / m` (bits per base-`q` digit). -/
def biseRate (m W : ℕ) : ℚ :=
  (W : ℚ) / (m : ℚ)

/-- Bit width `⌈log₂ q⌉` per base-`q` digit for `q ≥ 2`. -/
def bitsPerDigit (q : ℕ) : ℕ :=
  if q ≤ 2 then 1
  else if q ≤ 4 then 2
  else if q ≤ 8 then 3
  else if q ≤ 16 then 4
  else Nat.log 2 (q - 1) + 1

/-- Power-of-2 GPU LUT entry byte width to unpack `m` base-`q` digits. -/
def gpuEntryBytes (q m : ℕ) : ℕ :=
  let packedBytes := (m * bitsPerDigit q + 7) / 8
  if packedBytes ≤ 1 then 1
  else if packedBytes ≤ 2 then 2
  else if packedBytes ≤ 4 then 4
  else if packedBytes ≤ 8 then 8
  else 2 ^ (Nat.log 2 (packedBytes - 1) + 1)

/-- GPU LUT footprint in bytes (`2^W * gpuEntryBytes q m`) for `(q, m, W)` BISE decoding. -/
def biseGpuLutBytes (q m W : ℕ) : ℕ :=
  2 ^ W * gpuEntryBytes q m

/-! ### Section 1C-alg: Depth-3 `16D` `HiDM` (`Full E_8 ⊕ E_8`, `2^40` Codewords) -/

/-- The 4 `D_4^* / D_4` glue cosets in `ℝ^4` (in doubled integer coordinates `v = w / 2`):
    - `c = 0`: `D_4` (`w_i` even, `∑ w_i ≡ 0 (mod 4)`)
    - `c = 1`: `D_4 + e_1` (`w_i` even, `∑ w_i ≡ 2 (mod 4)`)
    - `c = 2`: `D_4 + (1/2)^4` (`w_i` odd, `∑ w_i ≡ 0 (mod 4)`)
    - `c = 3`: `D_4 + (-1/2, 1/2, 1/2, 1/2)` (`w_i` odd, `∑ w_i ≡ 2 (mod 4)`) -/
def d4GlueCoset (c : Fin 4) : Set (Vec 4) :=
  {v : Vec 4 | ∃ w : Fin 4 → ℤ,
    (∀ i, v i = (w i : ℝ) / 2) ∧
    (∀ i, (w i).emod 2 = ((c.val / 2 : ℕ) : ℤ)) ∧
    (∑ i : Fin 4, w i).emod 4 = ((2 * (c.val % 2) : ℕ) : ℤ)}

/-- Concatenation of two `4D` vectors into an `8D` vector. -/
def concat44 (x y : Vec 4) : Vec 8 :=
  fun i => if h : i.val < 4 then x ⟨i.val, h⟩ else y ⟨i.val - 4, by omega⟩

/-- Safe 4D glue-class shell lookup (`c < 4`, `i < 8`), returning `∅` out of range. -/
def hidmShellAt {α : Type*} (Shell : Fin 4 → Fin 8 → Finset α) (c i : ℕ) : Finset α :=
  if hc : c < 4 then
    if hi : i < 8 then Shell ⟨c, hc⟩ ⟨i, hi⟩ else ∅
  else ∅

/-- `u`-th 8D L1 super-shell (`u : Fin 9`) in the Depth-3 `Full E_8 ⊕ E_8` schedule. -/
def hidmSuperShell {α : Type*} [DecidableEq α]
    (Shell : Fin 4 → Fin 8 → Finset α) (u : Fin 9) : Finset (α × α) :=
  let ts := WeylBISECert.hidmL1Schedule[u.val]'(by
    rw [WeylBISECert.hidmL1Schedule_len]; exact u.isLt)
  ts.toFinset.biUnion (fun t => hidmShellAt Shell t.1 t.2.1 ×ˢ hidmShellAt Shell t.1 t.2.2)

/-- Complete Depth-3 16D `HiDM` (`Full E_8 ⊕ E_8`) codebook (union of 43 L2 super-shell pairs). -/
def hidmCodebook16 {α : Type*} [DecidableEq α]
    (Shell : Fin 4 → Fin 8 → Finset α) : Finset ((α × α) × (α × α)) :=
  WeylBISECert.hidmL2Schedule.toFinset.biUnion (fun p =>
    if hu : p.1 < 9 then
      if hv : p.2 < 9 then
        hidmSuperShell Shell ⟨p.1, hu⟩ ×ˢ hidmSuperShell Shell ⟨p.2, hv⟩
      else ∅
    else ∅)

end WeylBISE
