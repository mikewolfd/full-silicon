/-
  E8CompactCertProofs.lean
  ========================
  Unconditional Pure-Kernel Lean 4.36 Discharge of E_8 Bloch-Hessian Alcove Coercivity (mu = 1000)
  (ZERO `native_decide`, ZERO `sorry`, ZERO `admit`, ZERO custom `axiom`,
   axioms strictly within `[propext, Classical.choice, Quot.sound]`).
-/
import E8LocalOptimality
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Convex.Deriv

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

open E8LocalOptimality
open scoped BigOperators

namespace E8Unconditional

/-! ### Part 1: Concrete E_8 Positive Roots & Bourbaki Fundamental Alcove -/

/-- All 28 ordered pairs (i, j) with 0 ≤ i < j < 8. -/
def d8PairsList : List (Nat × Nat) :=
  [(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7),
   (1,2),(1,3),(1,4),(1,5),(1,6),(1,7),
   (2,3),(2,4),(2,5),(2,6),(2,7),
   (3,4),(3,5),(3,6),(3,7),
   (4,5),(4,6),(4,7),
   (5,6),(5,7),
   (6,7)]

def d8Pair (idx : Fin 28) : Nat × Nat :=
  d8PairsList.getD idx.1 (0, 1)

/-- Sign in {-1, +1} of bit k in a 6-bit mask `m : Fin 64` (0 -> +1, 1 -> -1). -/
def bitSign (m k : Nat) : Int :=
  if (m / (2 ^ k)) % 2 == 0 then 1 else -1

/-- Coordinate `c ∈ Fin 8` of the `m`-th half-integer positive root (scaled by 2, entries in {-1, +1}). -/
def halfIntRoot2 (m : Fin 64) (c : Fin 8) : Int :=
  if c.1 < 6 then bitSign m.1 c.1
  else if c.1 == 6 then
    bitSign m.1 0 * bitSign m.1 1 * bitSign m.1 2 *
    bitSign m.1 3 * bitSign m.1 4 * bitSign m.1 5
  else 1

/-- Coordinate `c ∈ Fin 8` of the `v`-th positive root of E_8 (scaled by 2, entries in {-2,-1,0,1,2}):
    - 0..27:   e_j + e_i  (2 at i, 2 at j)
    - 28..55:  e_j - e_i  (-2 at i, 2 at j)
    - 56..119: half-integer roots with last coord +1 and even number of -1s. -/
def e8Root2 (v : Fin 120) (c : Fin 8) : Int :=
  if h1 : v.1 < 28 then
    let (i, j) := d8Pair ⟨v.1, h1⟩
    if c.1 == i then 2 else if c.1 == j then 2 else 0
  else if h2 : v.1 < 56 then
    let (i, j) := d8Pair ⟨v.1 - 28, by omega⟩
    if c.1 == i then -2 else if c.1 == j then 2 else 0
  else
    halfIntRoot2 ⟨v.1 - 56, by omega⟩ c

/-- Concrete 120 positive roots of E_8 in `EuclideanSpace ℝ (Fin 8)`. -/
noncomputable def E8PhiPos (v : Fin 120) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (e8Root2 v c : ℝ) / 2)

lemma e8Root2_norm_sq_int : ∀ v : Fin 120, ∑ c : Fin 8, (e8Root2 v c) ^ 2 = 8 := by
  decide

theorem e8PhiPos_norm_sq (v : Fin 120) : ‖E8PhiPos v‖ ^ 2 = 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  have hcoord : ∀ c : Fin 8, ‖(E8PhiPos v).ofLp c‖ ^ 2 = ((e8Root2 v c : ℝ) ^ 2) / 4 := by
    intro c
    simp only [E8PhiPos, Real.norm_eq_abs, sq_abs]
    ring
  simp_rw [hcoord, ← Finset.sum_div]
  have hint : (∑ c : Fin 8, (e8Root2 v c : ℝ) ^ 2) = 8 := by
    have h := e8Root2_norm_sq_int v
    have hcast : ((∑ c : Fin 8, (e8Root2 v c) ^ 2 : Int) : ℝ) = (8 : Int) := by exact_mod_cast h
    simpa using hcast
  rw [hint]
  norm_num

/-- Numerators of the 9 Bourbaki alcove vertices scaled by `ALCOVE_DEN = 120`. -/
def e8AlcoveNum : Fin 9 → Fin 8 → Int
  | ⟨0, _⟩, _ => 0
  | ⟨1, _⟩, ⟨7, _⟩ => 120
  | ⟨1, _⟩, _ => 0
  | ⟨2, _⟩, ⟨7, _⟩ => 100
  | ⟨2, _⟩, _ => 20
  | ⟨3, _⟩, ⟨0, _⟩ => -15
  | ⟨3, _⟩, ⟨7, _⟩ => 105
  | ⟨3, _⟩, _ => 15
  | ⟨4, _⟩, ⟨0, _⟩ => 0
  | ⟨4, _⟩, ⟨1, _⟩ => 0
  | ⟨4, _⟩, ⟨7, _⟩ => 100
  | ⟨4, _⟩, _ => 20
  | ⟨5, _⟩, ⟨0, _⟩ => 0
  | ⟨5, _⟩, ⟨1, _⟩ => 0
  | ⟨5, _⟩, ⟨2, _⟩ => 0
  | ⟨5, _⟩, ⟨7, _⟩ => 96
  | ⟨5, _⟩, _ => 24
  | ⟨6, _⟩, ⟨4, _⟩ => 30
  | ⟨6, _⟩, ⟨5, _⟩ => 30
  | ⟨6, _⟩, ⟨6, _⟩ => 30
  | ⟨6, _⟩, ⟨7, _⟩ => 90
  | ⟨6, _⟩, _ => 0
  | ⟨7, _⟩, ⟨5, _⟩ => 40
  | ⟨7, _⟩, ⟨6, _⟩ => 40
  | ⟨7, _⟩, ⟨7, _⟩ => 80
  | ⟨7, _⟩, _ => 0
  | ⟨8, _⟩, ⟨6, _⟩ => 60
  | ⟨8, _⟩, ⟨7, _⟩ => 60
  | ⟨8, _⟩, _ => 0

/-- Concrete Bourbaki fundamental alcove simplex `E8Alcove : Simplex8`. -/
noncomputable def E8Alcove (r : Fin 9) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (e8AlcoveNum r c : ℝ) / 120)

lemma e8AlcoveNum_norm_sq_le : ∀ r : Fin 9, ∑ c : Fin 8, (e8AlcoveNum r c) ^ 2 ≤ 14400 := by
  decide

theorem e8Alcove_vertex_norm_le_one (r : Fin 9) : ‖E8Alcove r‖ ≤ 1 := by
  have hsq : ‖E8Alcove r‖ ^ 2 ≤ 1 := by
    rw [EuclideanSpace.norm_sq_eq]
    have hcoord : ∀ c : Fin 8, ‖(E8Alcove r).ofLp c‖ ^ 2 = ((e8AlcoveNum r c : ℝ) ^ 2) / 14400 := by
      intro c
      simp only [E8Alcove, Real.norm_eq_abs, sq_abs]
      ring
    simp_rw [hcoord, ← Finset.sum_div]
    have hle : (∑ c : Fin 8, (e8AlcoveNum r c : ℝ) ^ 2) ≤ 14400 := by
      have h := e8AlcoveNum_norm_sq_le r
      have hcast : ((∑ c : Fin 8, (e8AlcoveNum r c) ^ 2 : Int) : ℝ) ≤ (14400 : Int) := by exact_mod_cast h
      simpa using hcast
    linarith
  nlinarith [norm_nonneg (E8Alcove r)]

theorem e8Alcove_norm_le_one (k : Vec8) (hk : InSimplex E8Alcove k) : ‖k‖ ≤ 1 := by
  rcases hk with ⟨α, hα_nn, hα_sum, hα_comb⟩
  rw [← hα_comb]
  calc
    ‖∑ r : Fin 9, α r • E8Alcove r‖
        ≤ ∑ r : Fin 9, ‖α r • E8Alcove r‖ := norm_sum_le _ _
    _ = ∑ r : Fin 9, α r * ‖E8Alcove r‖ := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hα_nn r)]
    _ ≤ ∑ r : Fin 9, α r * 1 := by
        refine Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (e8Alcove_vertex_norm_le_one r) (hα_nn r)
    _ = 1 := by simp [hα_sum]

/-! ### Part 2: Exact E_8 Spherical 2-, 4-, and 6-Design Identities -/

def deltaI (a b : Fin 8) : Int := if a = b then 1 else 0

def iso2 (a b : Fin 8) : Int := 30 * deltaI a b

def iso4 (a b c d : Fin 8) : Int :=
  6 * (deltaI a b * deltaI c d + deltaI a c * deltaI b d + deltaI a d * deltaI b c)

def iso6 (a b c d e f : Fin 8) : Int :=
  deltaI a b * (deltaI c d * deltaI e f + deltaI c e * deltaI d f + deltaI c f * deltaI d e) +
  deltaI a c * (deltaI b d * deltaI e f + deltaI b e * deltaI d f + deltaI b f * deltaI d e) +
  deltaI a d * (deltaI b c * deltaI e f + deltaI b e * deltaI c f + deltaI b f * deltaI c e) +
  deltaI a e * (deltaI b c * deltaI d f + deltaI b d * deltaI c f + deltaI b f * deltaI c d) +
  deltaI a f * (deltaI b c * deltaI d e + deltaI b d * deltaI c e + deltaI b e * deltaI c d)

def sumD8_6 (a b c d e f : Fin 8) : Int :=
  ∑ idx : Fin 28,
    let (i, j) := d8Pair idx
    let f_plus (x : Fin 8) : Int := if x.1 == i then 2 else if x.1 == j then 2 else 0
    let f_minus (x : Fin 8) : Int := if x.1 == i then -2 else if x.1 == j then 2 else 0
    f_plus a * f_plus b * f_plus c * f_plus d * f_plus e * f_plus f +
    f_minus a * f_minus b * f_minus c * f_minus d * f_minus e * f_minus f

def countIn6 (r a b c d e f : Fin 8) : Nat :=
  (if a == r then 1 else 0) + (if b == r then 1 else 0) + (if c == r then 1 else 0) +
  (if d == r then 1 else 0) + (if e == r then 1 else 0) + (if f == r then 1 else 0)

def allEven6 (a b c d e f : Fin 8) : Bool :=
  (countIn6 0 a b c d e f % 2 == 0) && (countIn6 1 a b c d e f % 2 == 0) &&
  (countIn6 2 a b c d e f % 2 == 0) && (countIn6 3 a b c d e f % 2 == 0) &&
  (countIn6 4 a b c d e f % 2 == 0) && (countIn6 5 a b c d e f % 2 == 0) &&
  (countIn6 6 a b c d e f % 2 == 0) && (countIn6 7 a b c d e f % 2 == 0)

lemma bitSign_sq (m k : Nat) : bitSign m k * bitSign m k = 1 := by
  unfold bitSign
  split_ifs <;> norm_num

lemma bitSign_pow_mod2 (m k n : Nat) :
    (bitSign m k) ^ n = if n % 2 == 0 then 1 else bitSign m k := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, ih]
    by_cases h : n % 2 == 0
    · have h1 : (n + 1) % 2 == 0 ↔ False := by simp at h ⊢; omega
      simp [h, h1]
    · have h1 : (n + 1) % 2 == 0 := by simp at h ⊢; omega
      simp [h, h1, bitSign_sq]

lemma halfInt_prod6_eq (m : Fin 64) (a b c d e f : Fin 8) :
    halfIntRoot2 m a * halfIntRoot2 m b * halfIntRoot2 m c *
    halfIntRoot2 m d * halfIntRoot2 m e * halfIntRoot2 m f =
    (bitSign m.1 0) ^ (countIn6 0 a b c d e f + countIn6 6 a b c d e f) *
    (bitSign m.1 1) ^ (countIn6 1 a b c d e f + countIn6 6 a b c d e f) *
    (bitSign m.1 2) ^ (countIn6 2 a b c d e f + countIn6 6 a b c d e f) *
    (bitSign m.1 3) ^ (countIn6 3 a b c d e f + countIn6 6 a b c d e f) *
    (bitSign m.1 4) ^ (countIn6 4 a b c d e f + countIn6 6 a b c d e f) *
    (bitSign m.1 5) ^ (countIn6 5 a b c d e f + countIn6 6 a b c d e f) := by
  have h1 : ∀ x : Fin 8, halfIntRoot2 m x =
      (bitSign m.1 0) ^ ((if x == 0 then 1 else 0) + (if x == 6 then 1 else 0)) *
      (bitSign m.1 1) ^ ((if x == 1 then 1 else 0) + (if x == 6 then 1 else 0)) *
      (bitSign m.1 2) ^ ((if x == 2 then 1 else 0) + (if x == 6 then 1 else 0)) *
      (bitSign m.1 3) ^ ((if x == 3 then 1 else 0) + (if x == 6 then 1 else 0)) *
      (bitSign m.1 4) ^ ((if x == 4 then 1 else 0) + (if x == 6 then 1 else 0)) *
      (bitSign m.1 5) ^ ((if x == 5 then 1 else 0) + (if x == 6 then 1 else 0)) := by
    intro x
    fin_cases x <;> simp [halfIntRoot2]
  rw [h1 a, h1 b, h1 c, h1 d, h1 e, h1 f]
  simp only [countIn6, pow_add]
  ring

lemma sum_bitSign_fin64 (p0 p1 p2 p3 p4 p5 : Bool) :
    (∑ m : Fin 64,
      (if p0 then (1 : Int) else bitSign m.1 0) *
      (if p1 then (1 : Int) else bitSign m.1 1) *
      (if p2 then (1 : Int) else bitSign m.1 2) *
      (if p3 then (1 : Int) else bitSign m.1 3) *
      (if p4 then (1 : Int) else bitSign m.1 4) *
      (if p5 then (1 : Int) else bitSign m.1 5)) =
    if p0 && p1 && p2 && p3 && p4 && p5 then 64 else 0 := by
  cases p0 <;> cases p1 <;> cases p2 <;> cases p3 <;> cases p4 <;> cases p5 <;> decide

lemma countIn6_sum (a b c d e f : Fin 8) :
    countIn6 0 a b c d e f + countIn6 1 a b c d e f + countIn6 2 a b c d e f +
    countIn6 3 a b c d e f + countIn6 4 a b c d e f + countIn6 5 a b c d e f +
    countIn6 6 a b c d e f + countIn6 7 a b c d e f = 6 := by
  have h1 : ∀ x : Fin 8,
      (if x == 0 then 1 else 0) + (if x == 1 then 1 else 0) + (if x == 2 then 1 else 0) +
      (if x == 3 then 1 else 0) + (if x == 4 then 1 else 0) + (if x == 5 then 1 else 0) +
      (if x == 6 then 1 else 0) + (if x == 7 then 1 else 0) = 1 := by
    intro x; fin_cases x <;> decide
  simp only [countIn6]
  have ha := h1 a; have hb := h1 b; have hc := h1 c
  have hd := h1 d; have he := h1 e; have hf := h1 f
  omega

lemma parity6_iff_allEven6 (a b c d e f : Fin 8) :
    ((((countIn6 0 a b c d e f + countIn6 6 a b c d e f) % 2 == 0) &&
      ((countIn6 1 a b c d e f + countIn6 6 a b c d e f) % 2 == 0) &&
      ((countIn6 2 a b c d e f + countIn6 6 a b c d e f) % 2 == 0) &&
      ((countIn6 3 a b c d e f + countIn6 6 a b c d e f) % 2 == 0) &&
      ((countIn6 4 a b c d e f + countIn6 6 a b c d e f) % 2 == 0) &&
      ((countIn6 5 a b c d e f + countIn6 6 a b c d e f) % 2 == 0))) =
    allEven6 a b c d e f := by
  have hsum := countIn6_sum a b c d e f
  unfold allEven6
  generalize countIn6 0 a b c d e f = m0 at *
  generalize countIn6 1 a b c d e f = m1 at *
  generalize countIn6 2 a b c d e f = m2 at *
  generalize countIn6 3 a b c d e f = m3 at *
  generalize countIn6 4 a b c d e f = m4 at *
  generalize countIn6 5 a b c d e f = m5 at *
  generalize countIn6 6 a b c d e f = m6 at *
  generalize countIn6 7 a b c d e f = m7 at *
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true, beq_iff_eq]
  constructor <;> intro h <;> omega

theorem sumHalf6_exact (a b c d e f : Fin 8) :
    (∑ m : Fin 64,
      halfIntRoot2 m a * halfIntRoot2 m b * halfIntRoot2 m c *
      halfIntRoot2 m d * halfIntRoot2 m e * halfIntRoot2 m f) =
    if allEven6 a b c d e f then 64 else 0 := by
  simp_rw [halfInt_prod6_eq, bitSign_pow_mod2]
  rw [sum_bitSign_fin64, parity6_iff_allEven6]

lemma sum_e8Root2_6_split (a b c d e f : Fin 8) :
    (∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v f) =
    sumD8_6 a b c d e f +
    (∑ m : Fin 64, halfIntRoot2 m a * halfIntRoot2 m b * halfIntRoot2 m c *
                   halfIntRoot2 m d * halfIntRoot2 m e * halfIntRoot2 m f) := by
  have h120 : ∀ g : Fin 120 → Int,
      (∑ v : Fin 120, g v) =
      (∑ i : Fin 28, (g ⟨i.1, by omega⟩ + g ⟨28 + i.1, by omega⟩)) +
      (∑ m : Fin 64, g ⟨56 + m.1, by omega⟩) := by
    intro g
    have hsplit1 : (∑ v : Fin 120, g v) =
        (∑ v : Fin 56, g ⟨v.1, by omega⟩) + (∑ m : Fin 64, g ⟨56 + m.1, by omega⟩) := by
      simpa [Fin.natAdd] using (Fin.sum_univ_add (a := 56) (b := 64) (f := fun v : Fin (56 + 64) => g ⟨v.1, v.2⟩))
    have hsplit2 : (∑ v : Fin 56, g ⟨v.1, by omega⟩) =
        (∑ i : Fin 28, g ⟨i.1, by omega⟩) + (∑ i : Fin 28, g ⟨28 + i.1, by omega⟩) := by
      simpa [Fin.natAdd] using (Fin.sum_univ_add (a := 28) (b := 28) (f := fun v : Fin (28 + 28) => g ⟨v.1, by omega⟩))
    rw [hsplit1, hsplit2, Finset.sum_add_distrib]
  rw [h120]
  refine congrArg₂ (· + ·) ?_ ?_
  · unfold sumD8_6
    refine Finset.sum_congr rfl fun idx _ => ?_
    have h1 : idx.1 < 28 := idx.2
    have h2 : ¬ (28 + idx.1 < 28) := by omega
    have h3 : 28 + idx.1 < 56 := by omega
    have hsub : 28 + idx.1 - 28 = idx.1 := by omega
    simp only [e8Root2, h1, h2, h3, ↓reduceDIte, hsub]
  · refine Finset.sum_congr rfl fun m _ => ?_
    have h1 : ¬ (56 + m.1 < 28) := by omega
    have h2 : ¬ (56 + m.1 < 56) := by omega
    have hsub : 56 + m.1 - 56 = m.1 := by omega
    simp only [e8Root2, h1, h2, ↓reduceDIte, hsub]

lemma d8_pair_contrib (i j : Nat) (hij : i < j) (hj8 : j < 8) (a b c d e f : Fin 8) :
    let fp (x : Fin 8) : Int := if x.1 == i then 2 else if x.1 == j then 2 else 0
    let fm (x : Fin 8) : Int := if x.1 == i then -2 else if x.1 == j then 2 else 0
    fp a * fp b * fp c * fp d * fp e * fp f + fm a * fm b * fm c * fm d * fm e * fm f =
    if (countIn6 ⟨i, by omega⟩ a b c d e f + countIn6 ⟨j, by omega⟩ a b c d e f == 6) &&
       (countIn6 ⟨i, by omega⟩ a b c d e f % 2 == 0)
    then 128 else 0 := by
  intro fp fm
  have hne : i ≠ j := by omega
  have hne' : j ≠ i := by omega
  by_cases hall : (a.1 = i ∨ a.1 = j) ∧ (b.1 = i ∨ b.1 = j) ∧ (c.1 = i ∨ c.1 = j) ∧
                  (d.1 = i ∨ d.1 = j) ∧ (e.1 = i ∨ e.1 = j) ∧ (f.1 = i ∨ f.1 = j)
  · have hci : ∀ x : Fin 8, (x.1 = i ∨ x.1 = j) →
        (if x == (⟨i, by omega⟩ : Fin 8) then 1 else 0) + (if x == (⟨j, hj8⟩ : Fin 8) then 1 else 0) = 1 := by
      intro x hx
      rcases hx with hxi | hxj
      · have h1 : x = ⟨i, by omega⟩ := Fin.ext hxi
        simp [h1, hne]
      · have h1 : x = ⟨j, hj8⟩ := Fin.ext hxj
        simp [h1, hne']
    rcases hall with ⟨ha, hb, hc, hd, he, hf⟩
    have hsum6 : countIn6 ⟨i, by omega⟩ a b c d e f + countIn6 ⟨j, hj8⟩ a b c d e f = 6 := by
      simp only [countIn6]
      have := hci a ha; have := hci b hb; have := hci c hc
      have := hci d hd; have := hci e he; have := hci f hf
      omega
    have hfp : ∀ x : Fin 8, (x.1 = i ∨ x.1 = j) → fp x = 2 := by
      intro x hx; rcases hx with h | h <;> simp [fp, h]
    have hfm : ∀ x : Fin 8, (x.1 = i ∨ x.1 = j) →
        fm x = (-1 : Int) ^ (if x == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2 := by
      intro x hx
      rcases hx with hxi | hxj
      · have h1 : x = ⟨i, by omega⟩ := Fin.ext hxi
        simp [fm, h1]
      · have h1 : x = ⟨j, hj8⟩ := Fin.ext hxj
        simp [fm, h1, hne']
    rw [hfp a ha, hfp b hb, hfp c hc, hfp d hd, hfp e he, hfp f hf,
        hfm a ha, hfm b hb, hfm c hc, hfm d hd, hfm e he, hfm f hf]
    have hpow : (-1 : Int) ^ (if a == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2 *
                ((-1 : Int) ^ (if b == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2) *
                ((-1 : Int) ^ (if c == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2) *
                ((-1 : Int) ^ (if d == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2) *
                ((-1 : Int) ^ (if e == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2) *
                ((-1 : Int) ^ (if f == (⟨i, by omega⟩ : Fin 8) then 1 else 0) * 2) =
                (-1 : Int) ^ (countIn6 ⟨i, by omega⟩ a b c d e f) * 64 := by
      simp only [countIn6, pow_add]; ring
    rw [hpow, hsum6]
    by_cases hev : countIn6 ⟨i, by omega⟩ a b c d e f % 2 = 0
    · have hq : countIn6 ⟨i, by omega⟩ a b c d e f = 2 * (countIn6 ⟨i, by omega⟩ a b c d e f / 2) := by omega
      rw [hq]; simp [pow_mul]
    · have hq : countIn6 ⟨i, by omega⟩ a b c d e f = 2 * (countIn6 ⟨i, by omega⟩ a b c d e f / 2) + 1 := by omega
      rw [hq]; simp [pow_add, pow_mul]
  · have hle1 : ∀ x : Fin 8,
        (if x == (⟨i, by omega⟩ : Fin 8) then 1 else 0) + (if x == (⟨j, hj8⟩ : Fin 8) then 1 else 0) ≤ 1 := by
      intro x
      by_cases hxi : x = ⟨i, by omega⟩
      · simp [hxi, hne]
      · by_cases hxj : x = ⟨j, hj8⟩ <;> simp [hxi, hxj, hne']
    have hzero : ∀ x : Fin 8, ¬ (x.1 = i ∨ x.1 = j) →
        fp x = 0 ∧ fm x = 0 ∧
        (if x == (⟨i, by omega⟩ : Fin 8) then 1 else 0) + (if x == (⟨j, hj8⟩ : Fin 8) then 1 else 0) = 0 := by
      intro x hx
      have hx1 : x.1 ≠ i := fun h => hx (Or.inl h)
      have hx2 : x.1 ≠ j := fun h => hx (Or.inr h)
      have h1 : x ≠ ⟨i, by omega⟩ := fun h => hx1 (congrArg Fin.val h)
      have h2 : x ≠ ⟨j, hj8⟩ := fun h => hx2 (congrArg Fin.val h)
      simp [fp, fm, hx1, hx2, h1, h2]
    have hlt : countIn6 ⟨i, by omega⟩ a b c d e f + countIn6 ⟨j, hj8⟩ a b c d e f ≠ 6 ∧
               fp a * fp b * fp c * fp d * fp e * fp f + fm a * fm b * fm c * fm d * fm e * fm f = 0 := by
      by_cases ha : a.1 = i ∨ a.1 = j
      · by_cases hb : b.1 = i ∨ b.1 = j
        · by_cases hc : c.1 = i ∨ c.1 = j
          · by_cases hd : d.1 = i ∨ d.1 = j
            · by_cases he : e.1 = i ∨ e.1 = j
              · have hf : ¬ (f.1 = i ∨ f.1 = j) := fun hf => hall ⟨ha, hb, hc, hd, he, hf⟩
                rcases hzero f hf with ⟨h1, h2, h3⟩
                refine ⟨?_, by simp [h1, h2]⟩
                simp only [countIn6]
                have := hle1 a; have := hle1 b; have := hle1 c; have := hle1 d; have := hle1 e; omega
              · rcases hzero e he with ⟨h1, h2, h3⟩
                refine ⟨?_, by simp [h1, h2]⟩
                simp only [countIn6]
                have := hle1 a; have := hle1 b; have := hle1 c; have := hle1 d; have := hle1 f; omega
            · rcases hzero d hd with ⟨h1, h2, h3⟩
              refine ⟨?_, by simp [h1, h2]⟩
              simp only [countIn6]
              have := hle1 a; have := hle1 b; have := hle1 c; have := hle1 e; have := hle1 f; omega
          · rcases hzero c hc with ⟨h1, h2, h3⟩
            refine ⟨?_, by simp [h1, h2]⟩
            simp only [countIn6]
            have := hle1 a; have := hle1 b; have := hle1 d; have := hle1 e; have := hle1 f; omega
        · rcases hzero b hb with ⟨h1, h2, h3⟩
          refine ⟨?_, by simp [h1, h2]⟩
          simp only [countIn6]
          have := hle1 a; have := hle1 c; have := hle1 d; have := hle1 e; have := hle1 f; omega
      · rcases hzero a ha with ⟨h1, h2, h3⟩
        refine ⟨?_, by simp [h1, h2]⟩
        simp only [countIn6]
        have := hle1 b; have := hle1 c; have := hle1 d; have := hle1 e; have := hle1 f; omega
    rw [hlt.2]
    simp [hlt.1]

lemma d8Pair_bounds (idx : Fin 28) : (d8Pair idx).1 < (d8Pair idx).2 ∧ (d8Pair idx).2 < 8 := by
  revert idx; decide

theorem e8_tensor2 (a b : Fin 8) :
    (∑ v : Fin 120, e8Root2 v a * e8Root2 v b) = 4 * iso2 a b := by
  revert a b; decide

def fastLHS6 (a b c d e f : Fin 8) : Int :=
  (∑ idx : Fin 28,
    let p := d8Pair idx
    if h : p.1 < p.2 ∧ p.2 < 8 then
      if (countIn6 ⟨p.1, by omega⟩ a b c d e f + countIn6 ⟨p.2, by omega⟩ a b c d e f == 6) &&
         (countIn6 ⟨p.1, by omega⟩ a b c d e f % 2 == 0)
      then 128 else 0
    else 0) +
  (if allEven6 a b c d e f then 64 else 0)

lemma e8_tensor6_eq_fastLHS6 (a b c d e f : Fin 8) :
    (∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v f) =
    fastLHS6 a b c d e f := by
  rw [sum_e8Root2_6_split, sumHalf6_exact]
  unfold fastLHS6 sumD8_6
  congr 1
  refine Finset.sum_congr rfl fun idx _ => ?_
  have hb := d8Pair_bounds idx
  simp only [hb]
  exact d8_pair_contrib (d8Pair idx).1 (d8Pair idx).2 hb.1 hb.2 a b c d e f

lemma fastLHS6_symm_ab (a b c d e f : Fin 8) : fastLHS6 a b c d e f = fastLHS6 b a c d e f := by
  have hc : ∀ r, countIn6 r a b c d e f = countIn6 r b a c d e f := fun r => by unfold countIn6; omega
  simp only [fastLHS6, allEven6, hc]; rfl

lemma fastLHS6_symm_bc (a b c d e f : Fin 8) : fastLHS6 a b c d e f = fastLHS6 a c b d e f := by
  have hc : ∀ r, countIn6 r a b c d e f = countIn6 r a c b d e f := fun r => by unfold countIn6; omega
  simp only [fastLHS6, allEven6, hc]; rfl

lemma fastLHS6_symm_cd (a b c d e f : Fin 8) : fastLHS6 a b c d e f = fastLHS6 a b d c e f := by
  have hc : ∀ r, countIn6 r a b c d e f = countIn6 r a b d c e f := fun r => by unfold countIn6; omega
  simp only [fastLHS6, allEven6, hc]; rfl

lemma fastLHS6_symm_de (a b c d e f : Fin 8) : fastLHS6 a b c d e f = fastLHS6 a b c e d f := by
  have hc : ∀ r, countIn6 r a b c d e f = countIn6 r a b c e d f := fun r => by unfold countIn6; omega
  simp only [fastLHS6, allEven6, hc]; rfl

lemma fastLHS6_symm_ef (a b c d e f : Fin 8) : fastLHS6 a b c d e f = fastLHS6 a b c d f e := by
  have hc : ∀ r, countIn6 r a b c d e f = countIn6 r a b c d f e := fun r => by unfold countIn6; omega
  simp only [fastLHS6, allEven6, hc]; rfl

lemma deltaI_comm (x y : Fin 8) : deltaI x y = deltaI y x := by
  unfold deltaI; by_cases h : x = y <;> simp [h, eq_comm]

lemma iso6_symm_ab (a b c d e f : Fin 8) : iso6 a b c d e f = iso6 b a c d e f := by
  unfold iso6; rw [deltaI_comm a b]; ring

lemma iso6_symm_bc (a b c d e f : Fin 8) : iso6 a b c d e f = iso6 a c b d e f := by
  unfold iso6; rw [deltaI_comm b c]; ring

lemma iso6_symm_cd (a b c d e f : Fin 8) : iso6 a b c d e f = iso6 a b d c e f := by
  unfold iso6; rw [deltaI_comm c d]; ring

lemma iso6_symm_de (a b c d e f : Fin 8) : iso6 a b c d e f = iso6 a b c e d f := by
  unfold iso6; rw [deltaI_comm d e]; ring

lemma iso6_symm_ef (a b c d e f : Fin 8) : iso6 a b c d e f = iso6 a b c d f e := by
  unfold iso6; rw [deltaI_comm e f]; ring

def fin8List : List (Fin 8) := [0, 1, 2, 3, 4, 5, 6, 7]

def checkSorted6Fin : Bool :=
  fin8List.all fun a =>
  fin8List.all fun b => if b < a then true else
  fin8List.all fun c => if c < b then true else
  fin8List.all fun d => if d < c then true else
  fin8List.all fun e => if e < d then true else
  fin8List.all fun f => if f < e then true else
    fastLHS6 a b c d e f == 64 * iso6 a b c d e f

lemma checkSorted6Fin_ok : checkSorted6Fin = true := by decide +kernel

lemma mem_fin8List (x : Fin 8) : x ∈ fin8List := by fin_cases x <;> decide

lemma fastLHS6_eq_iso6_sorted (a b c d e f : Fin 8)
    (hab : a ≤ b) (hbc : b ≤ c) (hcd : c ≤ d) (hde : d ≤ e) (hef : e ≤ f) :
    fastLHS6 a b c d e f = 64 * iso6 a b c d e f := by
  have h := List.all_eq_true.mp checkSorted6Fin_ok a (mem_fin8List a)
  have h := List.all_eq_true.mp h b (mem_fin8List b)
  rw [ite_eq_right (not_lt.mpr hab)] at h
  have h := List.all_eq_true.mp h c (mem_fin8List c)
  rw [ite_eq_right (not_lt.mpr hbc)] at h
  have h := List.all_eq_true.mp h d (mem_fin8List d)
  rw [ite_eq_right (not_lt.mpr hcd)] at h
  have h := List.all_eq_true.mp h e (mem_fin8List e)
  rw [ite_eq_right (not_lt.mpr hde)] at h
  have h := List.all_eq_true.mp h f (mem_fin8List f)
  rw [ite_eq_right (not_lt.mpr hef)] at h
  exact beq_iff_eq.mp h

lemma lift_sorted6 (P : Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → Prop)
    (h1 : ∀ a b c d e f, P a b c d e f ↔ P b a c d e f)
    (h2 : ∀ a b c d e f, P a b c d e f ↔ P a c b d e f)
    (h3 : ∀ a b c d e f, P a b c d e f ↔ P a b d c e f)
    (h4 : ∀ a b c d e f, P a b c d e f ↔ P a b c e d f)
    (h5 : ∀ a b c d e f, P a b c d e f ↔ P a b c d f e)
    (hsorted : ∀ a b c d e f, a ≤ b → b ≤ c → c ≤ d → d ≤ e → e ≤ f → P a b c d e f) :
    ∀ a b c d e f, P a b c d e f := by
  have step5 : ∀ a b c d e f, (∀ x y z w u v, x ≤ y → y ≤ z → z ≤ w → w ≤ u → u ≤ v → P x y z w u v) →
      a ≤ b → b ≤ c → c ≤ d → d ≤ e → P a b c d e f := by
    intro a b c d e f hs hab hbc hcd hde
    by_cases hef : e ≤ f; · exact hs a b c d e f hab hbc hcd hde hef
    rw [h5]; have hfe : f ≤ e := le_of_not_ge hef
    by_cases hdf : d ≤ f; · exact hs a b c d f e hab hbc hcd hdf hfe
    rw [h4]; have hfd : f ≤ d := le_of_not_ge hdf
    by_cases hcf : c ≤ f; · exact hs a b c f d e hab hbc hcf hfd hde
    rw [h3]; have hfc : f ≤ c := le_of_not_ge hcf
    by_cases hbf : b ≤ f; · exact hs a b f c d e hab hbf hfc hcd hde
    rw [h2]; have hfb : f ≤ b := le_of_not_ge hbf
    by_cases haf : a ≤ f; · exact hs a f b c d e haf hfb hbc hcd hde
    rw [h1]; exact hs f a b c d e (le_of_not_ge haf) hab hbc hcd hde
  have step4 : ∀ a b c d e f, a ≤ b → b ≤ c → c ≤ d → P a b c d e f := by
    intro a b c d e f hab hbc hcd
    by_cases hde : d ≤ e; · exact step5 a b c d e f hsorted hab hbc hcd hde
    rw [h4]; have hed : e ≤ d := le_of_not_ge hde
    by_cases hce : c ≤ e; · exact step5 a b c e d f hsorted hab hbc hce hed
    rw [h3]; have hec : e ≤ c := le_of_not_ge hce
    by_cases hbe : b ≤ e; · exact step5 a b e c d f hsorted hab hbe hec hcd
    rw [h2]; have heb : e ≤ b := le_of_not_ge hbe
    by_cases hae : a ≤ e; · exact step5 a e b c d f hsorted hae heb hbc hcd
    rw [h1]; exact step5 e a b c d f hsorted (le_of_not_ge hae) hab hbc hcd
  have step3 : ∀ a b c d e f, a ≤ b → b ≤ c → P a b c d e f := by
    intro a b c d e f hab hbc
    by_cases hcd : c ≤ d; · exact step4 a b c d e f hab hbc hcd
    rw [h3]; have hdc : d ≤ c := le_of_not_ge hcd
    by_cases hbd : b ≤ d; · exact step4 a b d c e f hab hbd hdc
    rw [h2]; have hdb : d ≤ b := le_of_not_ge hbd
    by_cases had : a ≤ d; · exact step4 a d b c e f had hdb hbc
    rw [h1]; exact step4 d a b c e f (le_of_not_ge had) hab hbc
  have step2 : ∀ a b c d e f, a ≤ b → P a b c d e f := by
    intro a b c d e f hab
    by_cases hbc : b ≤ c; · exact step3 a b c d e f hab hbc
    rw [h2]; have hcb : c ≤ b := le_of_not_ge hbc
    by_cases hac : a ≤ c; · exact step3 a c b d e f hac hcb
    rw [h1]; exact step3 c a b d e f (le_of_not_ge hac) hab
  intro a b c d e f
  by_cases hab : a ≤ b
  · exact step2 a b c d e f hab
  · rw [h1]; exact step2 b a c d e f (le_of_not_ge hab)

theorem e8_tensor6 (a b c d e f : Fin 8) :
    (∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v f) =
    64 * iso6 a b c d e f := by
  rw [e8_tensor6_eq_fastLHS6]
  exact lift_sorted6 (fun a b c d e f => fastLHS6 a b c d e f = 64 * iso6 a b c d e f)
    (fun a b c d e f => by rw [fastLHS6_symm_ab, iso6_symm_ab])
    (fun a b c d e f => by rw [fastLHS6_symm_bc, iso6_symm_bc])
    (fun a b c d e f => by rw [fastLHS6_symm_cd, iso6_symm_cd])
    (fun a b c d e f => by rw [fastLHS6_symm_de, iso6_symm_de])
    (fun a b c d e f => by rw [fastLHS6_symm_ef, iso6_symm_ef])
    fastLHS6_eq_iso6_sorted a b c d e f

lemma sum_delta_pair (x y : Fin 8) : (∑ e : Fin 8, deltaI x e * deltaI y e) = deltaI x y := by
  rw [Finset.sum_eq_single x]
  · simp [deltaI, eq_comm]
  · intro e _ hex; simp [deltaI, Ne.symm hex]
  · intro hx; exact absurd (Finset.mem_univ x) hx

lemma sum_delta_pair'' (x y : Fin 8) : (∑ e : Fin 8, deltaI x e * deltaI e y) = deltaI x y := by
  have h : ∀ e : Fin 8, deltaI x e * deltaI e y = deltaI x e * deltaI y e := fun e => by rw [deltaI_comm e y]
  simp_rw [h]; exact sum_delta_pair x y

theorem e8_tensor4 (a b c d : Fin 8) :
    (∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d) =
    16 * iso4 a b c d := by
  have h8 : 8 * (∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d) =
            ∑ e : Fin 8, ∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v e := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun v _ => ?_
    have hnv : (∑ e : Fin 8, e8Root2 v e * e8Root2 v e) = 8 := by
      simpa [sq] using e8Root2_norm_sq_int v
    calc
      8 * (e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d)
          = (e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d) * (∑ e : Fin 8, e8Root2 v e * e8Root2 v e) := by rw [hnv, mul_comm]
      _ = ∑ e : Fin 8, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v e := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun e _ => by ring
  have htrace : (∑ e : Fin 8, iso6 a b c d e e) = 2 * iso4 a b c d := by
    have hsum1 : (∑ e : Fin 8, deltaI e e) = 8 := by simp [deltaI]
    simp only [iso6, iso4, mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hm : ∀ (c1 : Int) (x y : Fin 8), (∑ e : Fin 8, deltaI x e * deltaI y e) = deltaI x y :=
      fun _ x y => sum_delta_pair x y
    -- Re-associate products where `e` appears in the first factor:
    have hp1 : ∀ x y z : Fin 8, (∑ e : Fin 8, deltaI x e * (deltaI y z * deltaI e x)) =
        deltaI y z * deltaI x x := fun x y z => by
      have : ∀ e : Fin 8, deltaI x e * (deltaI y z * deltaI e x) = deltaI y z * (deltaI x e * deltaI e x) := by intros; ring
      simp_rw [this, ← Finset.mul_sum, sum_delta_pair'']
    have h_all : ∀ (w x y z : Fin 8),
        (∑ e : Fin 8, deltaI w e * (deltaI x y * deltaI z e)) = deltaI x y * deltaI w z := fun w x y z => by
      have : ∀ e : Fin 8, deltaI w e * (deltaI x y * deltaI z e) = deltaI x y * (deltaI w e * deltaI z e) := by intros; ring
      simp_rw [this, ← Finset.mul_sum, sum_delta_pair]
    have h_all2 : ∀ (w x y z : Fin 8),
        (∑ e : Fin 8, deltaI w e * (deltaI x e * deltaI y z)) = deltaI y z * deltaI w x := fun w x y z => by
      have : ∀ e : Fin 8, deltaI w e * (deltaI x e * deltaI y z) = deltaI y z * (deltaI w e * deltaI x e) := by intros; ring
      simp_rw [this, ← Finset.mul_sum, sum_delta_pair]
    rw [hsum1, sum_delta_pair c d, sum_delta_pair b d, sum_delta_pair b c,
        h_all a b c d, h_all2 a b c d, h_all a b d c]
    ring
  have h6 : (∑ e : Fin 8, ∑ v : Fin 120, e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v e) =
            64 * (∑ e : Fin 8, iso6 a b c d e e) := by
    simp_rw [e8_tensor6, ← Finset.mul_sum]
  rw [h6, htrace] at h8
  omega

/-- Helper lemmas for contracting 4-fold and 6-fold real sums over `Fin 8`. -/
lemma inner_E8PhiPos (x : Vec8) (v : Fin 120) :
    inner ℝ x (E8PhiPos v) = (1 / 2 : ℝ) * ∑ c : Fin 8, x.ofLp c * (e8Root2 v c : ℝ) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [E8PhiPos, star_trivial]
  ring

lemma norm_sq_vec8 (x : Vec8) : ‖x‖ ^ 2 = ∑ c : Fin 8, x.ofLp c * x.ofLp c := by
  rw [EuclideanSpace.norm_sq_eq]
  refine Finset.sum_congr rfl fun c _ => by simp [sq]

lemma inner_vec8 (x y : Vec8) : inner ℝ x y = ∑ c : Fin 8, x.ofLp c * y.ofLp c := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
  refine Finset.sum_congr rfl fun c _ => by simp [mul_comm]

lemma sum_mul_sum_eq (f g : Fin 8 → ℝ) :
    (∑ a : Fin 8, f a) * (∑ b : Fin 8, g b) = ∑ a : Fin 8, ∑ b : Fin 8, f a * g b := by
  rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ _

lemma prod4_sum (f1 f2 f3 f4 : Fin 8 → ℝ) :
    (∑ a : Fin 8, f1 a) * (∑ b : Fin 8, f2 b) * (∑ c : Fin 8, f3 c) * (∑ d : Fin 8, f4 d) =
    ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8, f1 a * f2 b * f3 c * f4 d := by
  have step3 : (∑ a : Fin 8, ∑ b : Fin 8, f1 a * f2 b) * (∑ c : Fin 8, f3 c) =
      ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, f1 a * f2 b * f3 c := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun b _ => Finset.mul_sum _ _ _
  rw [sum_mul_sum_eq, step3, Finset.sum_mul]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun c _ => Finset.mul_sum _ _ _

lemma prod6_sum (f1 f2 f3 f4 f5 f6 : Fin 8 → ℝ) :
    (∑ a : Fin 8, f1 a) * (∑ b : Fin 8, f2 b) * (∑ c : Fin 8, f3 c) *
    (∑ d : Fin 8, f4 d) * (∑ e : Fin 8, f5 e) * (∑ f : Fin 8, f6 f) =
    ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8, ∑ e : Fin 8, ∑ f : Fin 8,
      f1 a * f2 b * f3 c * f4 d * f5 e * f6 f := by
  have step5 : (∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8, f1 a * f2 b * f3 c * f4 d) * (∑ e : Fin 8, f5 e) =
      ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8, ∑ e : Fin 8, f1 a * f2 b * f3 c * f4 d * f5 e := by
    rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun b _ => ?_
    rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun d _ => Finset.mul_sum _ _ _
  rw [prod4_sum, step5, Finset.sum_mul]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun b _ => ?_
  rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun c _ => ?_
  rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun d _ => ?_
  rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun e _ => Finset.mul_sum _ _ _

lemma deltaR_sum (f : Fin 8 → ℝ) (i : Fin 8) :
    (∑ j : Fin 8, f j * (deltaI i j : ℝ)) = f i := by
  rw [Finset.sum_eq_single i]
  · simp [deltaI]
  · intro j _ hji; simp [deltaI, Ne.symm hji]
  · intro h; exact absurd (Finset.mem_univ i) h

lemma deltaR_sum' (f : Fin 8 → ℝ) (i : Fin 8) :
    (∑ j : Fin 8, f j * (deltaI j i : ℝ)) = f i := by
  simp_rw [deltaI_comm _ i]; exact deltaR_sum f i

theorem e8_design2 (k : Vec8) :
    ∑ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 2 = 30 * ‖k‖ ^ 2 := by
  simp_rw [inner_E8PhiPos, mul_pow, ← Finset.mul_sum]
  have hexp : ∀ v : Fin 120, (∑ c : Fin 8, k.ofLp c * (e8Root2 v c : ℝ)) ^ 2 =
      ∑ a : Fin 8, ∑ b : Fin 8, (k.ofLp a * k.ofLp b) * ((e8Root2 v a * e8Root2 v b : Int) : ℝ) := by
    intro v
    rw [sq, sum_mul_sum_eq]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by push_cast; ring
  simp_rw [hexp]
  rw [Finset.sum_comm]
  simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin 120)))]
  simp_rw [← Finset.mul_sum]
  have hcast2 : ∀ a b : Fin 8, (∑ v : Fin 120, ((e8Root2 v a * e8Root2 v b : Int) : ℝ)) = 4 * (iso2 a b : ℝ) := by
    intro a b; have h := e8_tensor2 a b; exact_mod_cast h
  simp_rw [hcast2, iso2]
  have hclean : ∀ a b : Fin 8, (k.ofLp a * k.ofLp b) * (4 * ((30 * deltaI a b : Int) : ℝ)) =
      (120 * (k.ofLp a * k.ofLp b)) * (deltaI a b : ℝ) := by
    intro a b; push_cast; ring
  simp_rw [hclean, deltaR_sum]
  rw [norm_sq_vec8, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => by ring

theorem e8_design22 (k u : Vec8) :
    ∑ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 2 * (inner ℝ u (E8PhiPos v)) ^ 2 =
    6 * (‖k‖ ^ 2 * ‖u‖ ^ 2 + 2 * (inner ℝ k u) ^ 2) := by
  simp_rw [inner_E8PhiPos]
  have hfac : ∀ v : Fin 120,
      ((1 / 2 : ℝ) * ∑ c : Fin 8, k.ofLp c * (e8Root2 v c : ℝ)) ^ 2 *
      ((1 / 2 : ℝ) * ∑ c : Fin 8, u.ofLp c * (e8Root2 v c : ℝ)) ^ 2 =
      (1 / 16 : ℝ) * ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8,
        (k.ofLp a * k.ofLp b * u.ofLp c * u.ofLp d) *
        ((e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d : Int) : ℝ) := by
    intro v
    have h1 : (∑ c : Fin 8, k.ofLp c * (e8Root2 v c : ℝ)) ^ 2 * (∑ c : Fin 8, u.ofLp c * (e8Root2 v c : ℝ)) ^ 2 =
        ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8,
          (k.ofLp a * k.ofLp b * u.ofLp c * u.ofLp d) *
          ((e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d : Int) : ℝ) := by
      have hp : ∀ x y : ℝ, x ^ 2 * y ^ 2 = x * x * y * y := by intros; ring
      rw [hp, prod4_sum]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ =>
             Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun d _ => by push_cast; ring
    rw [← h1]; ring
  simp_rw [hfac, ← Finset.mul_sum]
  rw [Finset.sum_comm]
  simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin 120)))]
  simp_rw [← Finset.mul_sum]
  have hcast4 : ∀ a b c d : Fin 8,
      (∑ v : Fin 120, ((e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d : Int) : ℝ)) =
      16 * (iso4 a b c d : ℝ) := by
    intro a b c d; have h := e8_tensor4 a b c d; exact_mod_cast h
  simp_rw [hcast4]
  have h1 : ∀ a b c d : Fin 8,
      (k.ofLp a * k.ofLp b * u.ofLp c * u.ofLp d) * (16 * (iso4 a b c d : ℝ)) =
      96 * ((k.ofLp a * k.ofLp b * (deltaI a b : ℝ)) * (u.ofLp c * u.ofLp d * (deltaI c d : ℝ)) +
            (k.ofLp a * u.ofLp c * (deltaI a c : ℝ)) * (k.ofLp b * u.ofLp d * (deltaI b d : ℝ)) +
            (k.ofLp a * u.ofLp d * (deltaI a d : ℝ)) * (k.ofLp b * u.ofLp c * (deltaI b c : ℝ))) := by
    intro a b c d; unfold iso4; push_cast; ring
  simp_rw [h1, ← Finset.mul_sum, Finset.sum_add_distrib]
  have s1 : (∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8,
      (k.ofLp a * k.ofLp b * (deltaI a b : ℝ)) * (u.ofLp c * u.ofLp d * (deltaI c d : ℝ))) =
      ‖k‖ ^ 2 * ‖u‖ ^ 2 := by
    simp_rw [← Finset.mul_sum, deltaR_sum, ← Finset.sum_mul, deltaR_sum, norm_sq_vec8]
  have s2 : (∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8,
      (k.ofLp a * u.ofLp c * (deltaI a c : ℝ)) * (k.ofLp b * u.ofLp d * (deltaI b d : ℝ))) =
      (inner ℝ k u) ^ 2 := by
    simp_rw [← Finset.mul_sum, deltaR_sum]
    simp_rw [← Finset.sum_mul, deltaR_sum]
    rw [← sum_mul_sum_eq, inner_vec8, sq]
  have s3 : (∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8,
      (k.ofLp a * u.ofLp d * (deltaI a d : ℝ)) * (k.ofLp b * u.ofLp c * (deltaI b c : ℝ))) =
      (inner ℝ k u) ^ 2 := by
    have hsw : ∀ a b : Fin 8,
        (∑ c : Fin 8, ∑ d : Fin 8, (k.ofLp a * u.ofLp d * (deltaI a d : ℝ)) * (k.ofLp b * u.ofLp c * (deltaI b c : ℝ))) =
        (k.ofLp a * u.ofLp a) * (k.ofLp b * u.ofLp b) := by
      intro a b
      simp_rw [← Finset.sum_mul, deltaR_sum, ← Finset.mul_sum, deltaR_sum]
    simp_rw [hsw, ← Finset.mul_sum, ← Finset.sum_mul, inner_vec8, sq]
  rw [s1, s2, s3]
  ring

theorem e8_design4 (k : Vec8) :
    ∑ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 4 = 18 * ‖k‖ ^ 4 := by
  have h := e8_design22 k k
  have h1 : ∀ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 2 * (inner ℝ k (E8PhiPos v)) ^ 2 = (inner ℝ k (E8PhiPos v)) ^ 4 :=
    fun v => by ring
  simp_rw [h1] at h
  rw [real_inner_self_eq_norm_sq] at h
  linarith

/-- Permute 6 nested sums over `Fin 8` cleanly to contract ANY pairing `(p1,p2)(p3,p4)(p5,p6)` in 1 line! -/
theorem e8_design42 (k u : Vec8) :
    ∑ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 4 * (inner ℝ u (E8PhiPos v)) ^ 2 =
    3 * ‖k‖ ^ 2 * (‖k‖ ^ 2 * ‖u‖ ^ 2 + 4 * (inner ℝ k u) ^ 2) := by
  simp_rw [inner_E8PhiPos]
  have hfac : ∀ v : Fin 120,
      ((1 / 2 : ℝ) * ∑ c : Fin 8, k.ofLp c * (e8Root2 v c : ℝ)) ^ 4 *
      ((1 / 2 : ℝ) * ∑ c : Fin 8, u.ofLp c * (e8Root2 v c : ℝ)) ^ 2 =
      (1 / 64 : ℝ) * ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8, ∑ e : Fin 8, ∑ f : Fin 8,
        (k.ofLp a * k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f) *
        ((e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v f : Int) : ℝ) := by
    intro v
    have h1 : (∑ c : Fin 8, k.ofLp c * (e8Root2 v c : ℝ)) ^ 4 * (∑ c : Fin 8, u.ofLp c * (e8Root2 v c : ℝ)) ^ 2 =
        ∑ a : Fin 8, ∑ b : Fin 8, ∑ c : Fin 8, ∑ d : Fin 8, ∑ e : Fin 8, ∑ f : Fin 8,
          (k.ofLp a * k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f) *
          ((e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v f : Int) : ℝ) := by
      have hp : ∀ x y : ℝ, x ^ 4 * y ^ 2 = x * x * x * x * y * y := by intros; ring
      rw [hp, prod6_sum]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ =>
             Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun d _ =>
             Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun f _ => by push_cast; ring
    rw [← h1]; ring
  simp_rw [hfac, ← Finset.mul_sum]
  rw [Finset.sum_comm]
  simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin 120)))]
  simp_rw [← Finset.mul_sum]
  have hcast6 : ∀ a b c d e f : Fin 8,
      (∑ v : Fin 120, ((e8Root2 v a * e8Root2 v b * e8Root2 v c * e8Root2 v d * e8Root2 v e * e8Root2 v f : Int) : ℝ)) =
      64 * (iso6 a b c d e f : ℝ) := by
    intro a b c d e f; have h := e8_tensor6 a b c d e f; exact_mod_cast h
  simp_rw [hcast6]
  have h64 : ∀ a b c d e f : Fin 8,
      (k.ofLp a * k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f) * (64 * (iso6 a b c d e f : ℝ)) =
      64 * ((k.ofLp a * k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f) * (iso6 a b c d e f : ℝ)) := by
    intros; ring
  simp_rw [h64, ← Finset.mul_sum]
  have hcancel : ∀ S : ℝ, (1 / 64 : ℝ) * (64 * S) = S := fun S => by ring
  rw [hcancel]
  -- Evaluate the inner 4-fold sum for a fixed (a, b, ...) by factoring the 3-pair products!
  have h2 : ∀ (p q : Fin 8 → ℝ), (∑ x : Fin 8, ∑ y : Fin 8, p x * q y * (deltaI x y : ℝ)) = ∑ x : Fin 8, p x * q x := by
    intro p q; refine Finset.sum_congr rfl fun x _ => deltaR_sum (fun y => p x * q y) x
  have hK : ∑ x : Fin 8, k.ofLp x * k.ofLp x = ‖k‖ ^ 2 := (norm_sq_vec8 k).symm
  have hU : ∑ x : Fin 8, u.ofLp x * u.ofLp x = ‖u‖ ^ 2 := (norm_sq_vec8 u).symm
  have hKU : ∑ x : Fin 8, k.ofLp x * u.ofLp x = inner ℝ k u := (inner_vec8 k u).symm
  -- Helper: evaluate a 4-fold sum of `f1 a * f2 b * f3 c * f4 d * (δac δbd + δad δbc)`!
  have h4pair : ∀ (g1 g2 g3 g4 : Fin 8 → ℝ),
      (∑ c : Fin 8, ∑ d : Fin 8, ∑ e : Fin 8, ∑ f : Fin 8,
        g1 c * g2 d * g3 e * g4 f *
          ((deltaI c d : ℝ) * (deltaI e f : ℝ) + (deltaI c e : ℝ) * (deltaI d f : ℝ) + (deltaI c f : ℝ) * (deltaI d e : ℝ))) =
      (∑ x, g1 x * g2 x) * (∑ x, g3 x * g4 x) +
      (∑ x, g1 x * g3 x) * (∑ x, g2 x * g4 x) +
      (∑ x, g1 x * g4 x) * (∑ x, g2 x * g3 x) := by
    intro g1 g2 g3 g4
    have hsp : ∀ c d e f : Fin 8,
        g1 c * g2 d * g3 e * g4 f *
          ((deltaI c d : ℝ) * (deltaI e f : ℝ) + (deltaI c e : ℝ) * (deltaI d f : ℝ) + (deltaI c f : ℝ) * (deltaI d e : ℝ)) =
        (g1 c * g2 d * (deltaI c d : ℝ)) * (g3 e * g4 f * (deltaI e f : ℝ)) +
        (g1 c * g3 e * (deltaI c e : ℝ)) * (g2 d * g4 f * (deltaI d f : ℝ)) +
        (g1 c * g4 f * (deltaI c f : ℝ)) * (g2 d * g3 e * (deltaI d e : ℝ)) := by intros; ring
    simp_rw [hsp, Finset.sum_add_distrib]
    have t1 : (∑ c, ∑ d, ∑ e, ∑ f, (g1 c * g2 d * (deltaI c d : ℝ)) * (g3 e * g4 f * (deltaI e f : ℝ))) =
        (∑ x, g1 x * g2 x) * (∑ x, g3 x * g4 x) := by
      simp_rw [← Finset.mul_sum, deltaR_sum, ← Finset.sum_mul, deltaR_sum]
    have t2 : (∑ c, ∑ d, ∑ e, ∑ f, (g1 c * g3 e * (deltaI c e : ℝ)) * (g2 d * g4 f * (deltaI d f : ℝ))) =
        (∑ x, g1 x * g3 x) * (∑ x, g2 x * g4 x) := by
      simp_rw [← Finset.mul_sum, deltaR_sum]
      simp_rw [← Finset.sum_mul, deltaR_sum]
      exact (sum_mul_sum_eq _ _).symm
    have t3 : (∑ c, ∑ d, ∑ e, ∑ f, (g1 c * g4 f * (deltaI c f : ℝ)) * (g2 d * g3 e * (deltaI d e : ℝ))) =
        (∑ x, g1 x * g4 x) * (∑ x, g2 x * g3 x) := by
      have hsw : ∀ c d : Fin 8,
          (∑ e, ∑ f, (g1 c * g4 f * (deltaI c f : ℝ)) * (g2 d * g3 e * (deltaI d e : ℝ))) =
          (g1 c * g4 c) * (g2 d * g3 d) := fun c d => by
        simp_rw [← Finset.sum_mul, deltaR_sum, ← Finset.mul_sum, deltaR_sum]
      simp_rw [hsw, ← Finset.mul_sum, ← Finset.sum_mul]
    rw [t1, t2, t3]
  -- Now split `iso6` into its 5 blocks of 3 pairings and apply `h4pair` to each!
  have h5blk : ∀ a b c d e f : Fin 8,
      (k.ofLp a * k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f) * (iso6 a b c d e f : ℝ) =
      (k.ofLp a * k.ofLp b * (deltaI a b : ℝ)) * (k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f * ((deltaI c d : ℝ) * (deltaI e f : ℝ) + (deltaI c e : ℝ) * (deltaI d f : ℝ) + (deltaI c f : ℝ) * (deltaI d e : ℝ))) +
      (k.ofLp a * k.ofLp c * (deltaI a c : ℝ)) * (k.ofLp b * k.ofLp d * u.ofLp e * u.ofLp f * ((deltaI b d : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI d f : ℝ) + (deltaI b f : ℝ) * (deltaI d e : ℝ))) +
      (k.ofLp a * k.ofLp d * (deltaI a d : ℝ)) * (k.ofLp b * k.ofLp c * u.ofLp e * u.ofLp f * ((deltaI b c : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c e : ℝ))) +
      (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ))) +
      (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ))) := by
    intro a b c d e f; unfold iso6; push_cast; ring
  simp_rw [h5blk, Finset.sum_add_distrib]
  -- Block 1: (a, b) paired, inner (c, d, e, f)
  have b1 : (∑ a, ∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
      (k.ofLp a * k.ofLp b * (deltaI a b : ℝ)) * (k.ofLp c * k.ofLp d * u.ofLp e * u.ofLp f * ((deltaI c d : ℝ) * (deltaI e f : ℝ) + (deltaI c e : ℝ) * (deltaI d f : ℝ) + (deltaI c f : ℝ) * (deltaI d e : ℝ)))) =
      ‖k‖ ^ 2 * (‖k‖ ^ 2 * ‖u‖ ^ 2 + 2 * (inner ℝ k u) ^ 2) := by
    simp_rw [← Finset.mul_sum, h4pair, hK, hU, hKU, ← Finset.sum_mul, deltaR_sum, hK]; ring
  -- Block 2: (a, c) paired -> swap b & c!
  have b2 : (∑ a, ∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
      (k.ofLp a * k.ofLp c * (deltaI a c : ℝ)) * (k.ofLp b * k.ofLp d * u.ofLp e * u.ofLp f * ((deltaI b d : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI d f : ℝ) + (deltaI b f : ℝ) * (deltaI d e : ℝ)))) =
      ‖k‖ ^ 2 * (‖k‖ ^ 2 * ‖u‖ ^ 2 + 2 * (inner ℝ k u) ^ 2) := by
    have hsw : ∀ a : Fin 8,
        (∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
          (k.ofLp a * k.ofLp c * (deltaI a c : ℝ)) * (k.ofLp b * k.ofLp d * u.ofLp e * u.ofLp f * ((deltaI b d : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI d f : ℝ) + (deltaI b f : ℝ) * (deltaI d e : ℝ)))) =
        (∑ c, (k.ofLp a * k.ofLp c * (deltaI a c : ℝ)) * (∑ b, ∑ d, ∑ e, ∑ f, k.ofLp b * k.ofLp d * u.ofLp e * u.ofLp f * ((deltaI b d : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI d f : ℝ) + (deltaI b f : ℝ) * (deltaI d e : ℝ)))) := by
      intro a; rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun c _ => by simp_rw [← Finset.mul_sum]
    simp_rw [hsw, h4pair, hK, hU, hKU, ← Finset.sum_mul, deltaR_sum, hK]; ring
  -- Block 3: (a, d) paired -> bring d out to second sum!
  have b3 : (∑ a, ∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
      (k.ofLp a * k.ofLp d * (deltaI a d : ℝ)) * (k.ofLp b * k.ofLp c * u.ofLp e * u.ofLp f * ((deltaI b c : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c e : ℝ)))) =
      ‖k‖ ^ 2 * (‖k‖ ^ 2 * ‖u‖ ^ 2 + 2 * (inner ℝ k u) ^ 2) := by
    have hsw : ∀ a : Fin 8,
        (∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
          (k.ofLp a * k.ofLp d * (deltaI a d : ℝ)) * (k.ofLp b * k.ofLp c * u.ofLp e * u.ofLp f * ((deltaI b c : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c e : ℝ)))) =
        (∑ d, (k.ofLp a * k.ofLp d * (deltaI a d : ℝ)) * (∑ b, ∑ c, ∑ e, ∑ f, k.ofLp b * k.ofLp c * u.ofLp e * u.ofLp f * ((deltaI b c : ℝ) * (deltaI e f : ℝ) + (deltaI b e : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c e : ℝ)))) := by
      intro a
      simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin 8))) (t := (Finset.univ : Finset (Fin 8)))
        (f := fun c d => ∑ e, ∑ f, (k.ofLp a * k.ofLp d * (deltaI a d : ℝ)) * (k.ofLp _ * k.ofLp c * u.ofLp e * u.ofLp f * ((deltaI _ c : ℝ) * (deltaI e f : ℝ) + (deltaI _ e : ℝ) * (deltaI c f : ℝ) + (deltaI _ f : ℝ) * (deltaI c e : ℝ))))]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => ?_
      simp_rw [← Finset.mul_sum]
    simp_rw [hsw, h4pair, hK, hU, hKU, ← Finset.sum_mul, deltaR_sum, hK]; ring
  -- Block 4: (a, e) paired -> bring e out!
  have b4 : (∑ a, ∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
      (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ)))) =
      (inner ℝ k u) * (3 * ‖k‖ ^ 2 * inner ℝ k u) := by
    have hsw : ∀ a : Fin 8,
        (∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
          (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ)))) =
        (∑ e, (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (∑ b, ∑ c, ∑ d, ∑ f, k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ)))) := by
      intro a
      calc
        ∑ b, ∑ c, ∑ d, ∑ e, ∑ f, (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ)))
            = ∑ b, ∑ c, ∑ e, ∑ d, ∑ f, (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ))) := by
              refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun c _ => Finset.sum_comm
        _ = ∑ b, ∑ e, ∑ c, ∑ d, ∑ f, (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ))) := by
              refine Finset.sum_congr rfl fun b _ => Finset.sum_comm
        _ = ∑ e, ∑ b, ∑ c, ∑ d, ∑ f, (k.ofLp a * u.ofLp e * (deltaI a e : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp f * ((deltaI b c : ℝ) * (deltaI d f : ℝ) + (deltaI b d : ℝ) * (deltaI c f : ℝ) + (deltaI b f : ℝ) * (deltaI c d : ℝ))) :=
              Finset.sum_comm
        _ = _ := by refine Finset.sum_congr rfl fun e _ => by simp_rw [← Finset.mul_sum]
    simp_rw [hsw, h4pair, hK, hKU, ← Finset.sum_mul, deltaR_sum, hKU]; ring
  -- Block 5: (a, f) paired -> bring f out!
  have b5 : (∑ a, ∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
      (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ)))) =
      (inner ℝ k u) * (3 * ‖k‖ ^ 2 * inner ℝ k u) := by
    have hsw : ∀ a : Fin 8,
        (∑ b, ∑ c, ∑ d, ∑ e, ∑ f,
          (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ)))) =
        (∑ f, (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (∑ b, ∑ c, ∑ d, ∑ e, k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ)))) := by
      intro a
      calc
        ∑ b, ∑ c, ∑ d, ∑ e, ∑ f, (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ)))
            = ∑ b, ∑ c, ∑ d, ∑ f, ∑ e, (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ))) := by
              refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun d _ => Finset.sum_comm
        _ = ∑ b, ∑ c, ∑ f, ∑ d, ∑ e, (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ))) := by
              refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun c _ => Finset.sum_comm
        _ = ∑ b, ∑ f, ∑ c, ∑ d, ∑ e, (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ))) := by
              refine Finset.sum_congr rfl fun b _ => Finset.sum_comm
        _ = ∑ f, ∑ b, ∑ c, ∑ d, ∑ e, (k.ofLp a * u.ofLp f * (deltaI a f : ℝ)) * (k.ofLp b * k.ofLp c * k.ofLp d * u.ofLp e * ((deltaI b c : ℝ) * (deltaI d e : ℝ) + (deltaI b d : ℝ) * (deltaI c e : ℝ) + (deltaI b e : ℝ) * (deltaI c d : ℝ))) :=
              Finset.sum_comm
        _ = _ := by refine Finset.sum_congr rfl fun f _ => by simp_rw [← Finset.mul_sum]
    simp_rw [hsw, h4pair, hK, hKU, ← Finset.sum_mul, deltaR_sum, hKU]; ring
  rw [b1, b2, b3, b4, b5]
  ring

theorem e8_design6 (k : Vec8) :
    ∑ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 6 = 15 * ‖k‖ ^ 6 := by
  have h := e8_design42 k k
  have h1 : ∀ v : Fin 120, (inner ℝ k (E8PhiPos v)) ^ 4 * (inner ℝ k (E8PhiPos v)) ^ 2 = (inner ℝ k (E8PhiPos v)) ^ 6 :=
    fun v => by ring
  simp_rw [h1] at h
  rw [real_inner_self_eq_norm_sq] at h
  linarith

/-! ### Part 3: Alternating Taylor Bounds & Lemma 3.2 (Analytic Ball `r0 = 11/20, c_ball = 86620`) -/

noncomputable def cosTaylor (n : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range n, (-1 : ℝ) ^ k * x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ)

noncomputable def sinTaylor (n : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range n, (-1 : ℝ) ^ k * x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)

lemma hasDerivAt_sinTaylor (n : ℕ) (x : ℝ) :
    HasDerivAt (sinTaylor n) (cosTaylor n x) x := by
  unfold sinTaylor cosTaylor
  exact HasDerivAt.fun_sum (u := Finset.range n)
    (A := fun k y => (-1 : ℝ) ^ k * y ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ))
    (A' := fun k => (-1 : ℝ) ^ k * x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ))
    fun k _ => by
      have hd := (hasDerivAt_pow (2 * k + 1) x).const_mul ((-1 : ℝ) ^ k) |>.div_const (Nat.factorial (2 * k + 1) : ℝ)
      convert hd using 1
      have hfac : (Nat.factorial (2 * k + 1) : ℝ) = ((2 * k + 1 : ℕ) : ℝ) * (Nat.factorial (2 * k) : ℝ) := by
        rw [Nat.factorial_succ]; push_cast; ring
      have hne : ((2 * k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
      have hexp : 2 * k + 1 - 1 = 2 * k := Nat.add_sub_cancel (2 * k) 1
      rw [hexp, hfac]; field_simp

lemma hasDerivAt_cosTaylor_succ (n : ℕ) (x : ℝ) :
    HasDerivAt (cosTaylor (n + 1)) (-sinTaylor n x) x := by
  have hsplit : ∀ y : ℝ, cosTaylor (n + 1) y =
      1 + ∑ k ∈ Finset.range n, (-1 : ℝ) ^ (k + 1) * y ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1)) : ℝ) := by
    intro y
    unfold cosTaylor
    rw [Finset.sum_range_succ']
    simp [add_comm]
  have hf : cosTaylor (n + 1) = fun y => 1 + ∑ k ∈ Finset.range n, (-1 : ℝ) ^ (k + 1) * y ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1)) : ℝ) :=
    funext hsplit
  rw [hf]
  have hsum := HasDerivAt.fun_sum (u := Finset.range n)
    (A := fun k y => (-1 : ℝ) ^ (k + 1) * y ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1)) : ℝ))
    (A' := fun k => -((-1 : ℝ) ^ k * x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)))
    fun k _ => by
      have hd := (hasDerivAt_pow (2 * (k + 1)) x).const_mul ((-1 : ℝ) ^ (k + 1)) |>.div_const (Nat.factorial (2 * (k + 1)) : ℝ)
      convert hd using 1
      have hfac : (Nat.factorial (2 * (k + 1)) : ℝ) = ((2 * (k + 1) : ℕ) : ℝ) * (Nat.factorial (2 * k + 1) : ℝ) := by
        have : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
        rw [this, Nat.factorial_succ]; push_cast; ring
      have hne : ((2 * (k + 1) : ℕ) : ℝ) ≠ 0 := by positivity
      have hexp : 2 * (k + 1) - 1 = 2 * k + 1 := by omega
      rw [hexp, hfac, pow_succ]
      field_simp
      ring
  have h0 := (hasDerivAt_const x (1 : ℝ)).add hsum
  convert h0 using 1
  unfold sinTaylor
  simp [Finset.sum_neg_distrib]

lemma cosTaylor_zero (n : ℕ) (hn : 1 ≤ n) : cosTaylor n 0 = 1 := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : n ≠ 0)
  unfold cosTaylor
  rw [Finset.sum_range_succ']
  simp

lemma sinTaylor_zero (n : ℕ) : sinTaylor n 0 = 0 := by
  unfold sinTaylor
  refine Finset.sum_eq_zero fun k _ => by simp

lemma nonneg_of_hasDerivAt_nonneg {g g' : ℝ → ℝ} (h0 : g 0 = 0)
    (hd : ∀ y, HasDerivAt g (g' y) y) (hnn : ∀ y, 0 ≤ y → 0 ≤ g' y) {x : ℝ} (hx : 0 ≤ x) :
    0 ≤ g x := by
  have hmono : MonotoneOn g (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun y _ => (hd y).continuousAt.continuousWithinAt)
      (fun y _ => (hd y).differentiableAt.differentiableWithinAt)
      (fun y hy => by
        rw [(hd y).deriv]
        exact hnn y (interior_subset hy))
  have h0mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr le_rfl
  have hxmem : x ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr hx
  have := hmono h0mem hxmem hx
  linarith

theorem trig_taylor_alternating (m : ℕ) :
    (∀ x, 0 ≤ x → Real.cos x ≤ cosTaylor (2 * m + 1) x) ∧
    (∀ x, 0 ≤ x → Real.sin x ≤ sinTaylor (2 * m + 1) x) ∧
    (∀ x, 0 ≤ x → cosTaylor (2 * m + 2) x ≤ Real.cos x) ∧
    (∀ x, 0 ≤ x → sinTaylor (2 * m + 2) x ≤ Real.sin x) := by
  induction m with
  | zero =>
    have hc1 : ∀ x, 0 ≤ x → Real.cos x ≤ cosTaylor 1 x := fun x _ => by
      simp [cosTaylor, Real.cos_le_one]
    have hs1 : ∀ x, 0 ≤ x → Real.sin x ≤ sinTaylor 1 x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => sinTaylor 1 y - Real.sin y)
        (g' := fun y => cosTaylor 1 y - Real.cos y)
        (by simp [sinTaylor_zero])
        (fun y => (hasDerivAt_sinTaylor 1 y).sub (Real.hasDerivAt_sin y))
        (fun y hy => by linarith [hc1 y hy]) hx
      linarith
    have hc2 : ∀ x, 0 ≤ x → cosTaylor 2 x ≤ Real.cos x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => Real.cos y - cosTaylor 2 y)
        (g' := fun y => -Real.sin y - (-sinTaylor 1 y))
        (by simp [cosTaylor_zero 2 (by omega)])
        (fun y => (Real.hasDerivAt_cos y).sub (hasDerivAt_cosTaylor_succ 1 y))
        (fun y hy => by linarith [hs1 y hy]) hx
      linarith
    have hs2 : ∀ x, 0 ≤ x → sinTaylor 2 x ≤ Real.sin x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => Real.sin y - sinTaylor 2 y)
        (g' := fun y => Real.cos y - cosTaylor 2 y)
        (by simp [sinTaylor_zero])
        (fun y => (Real.hasDerivAt_sin y).sub (hasDerivAt_sinTaylor 2 y))
        (fun y hy => by linarith [hc2 y hy]) hx
      linarith
    exact ⟨hc1, hs1, hc2, hs2⟩
  | succ m ih =>
    rcases ih with ⟨_, _, _, ihs2⟩
    have hn3 : 2 * (m + 1) + 1 = 2 * m + 3 := by omega
    have hn4 : 2 * (m + 1) + 2 = 2 * m + 4 := by omega
    rw [hn3, hn4]
    have hc1 : ∀ x, 0 ≤ x → Real.cos x ≤ cosTaylor (2 * m + 3) x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => cosTaylor (2 * m + 3) y - Real.cos y)
        (g' := fun y => -sinTaylor (2 * m + 2) y - (-Real.sin y))
        (by simp [cosTaylor_zero (2 * m + 3) (by omega)])
        (fun y => (hasDerivAt_cosTaylor_succ (2 * m + 2) y).sub (Real.hasDerivAt_cos y))
        (fun y hy => by linarith [ihs2 y hy]) hx
      linarith
    have hs1 : ∀ x, 0 ≤ x → Real.sin x ≤ sinTaylor (2 * m + 3) x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => sinTaylor (2 * m + 3) y - Real.sin y)
        (g' := fun y => cosTaylor (2 * m + 3) y - Real.cos y)
        (by simp [sinTaylor_zero])
        (fun y => (hasDerivAt_sinTaylor (2 * m + 3) y).sub (Real.hasDerivAt_sin y))
        (fun y hy => by linarith [hc1 y hy]) hx
      linarith
    have hc2 : ∀ x, 0 ≤ x → cosTaylor (2 * m + 4) x ≤ Real.cos x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => Real.cos y - cosTaylor (2 * m + 4) y)
        (g' := fun y => -Real.sin y - (-sinTaylor (2 * m + 3) y))
        (by simp [cosTaylor_zero (2 * m + 4) (by omega)])
        (fun y => (Real.hasDerivAt_cos y).sub (hasDerivAt_cosTaylor_succ (2 * m + 3) y))
        (fun y hy => by linarith [hs1 y hy]) hx
      linarith
    have hs2 : ∀ x, 0 ≤ x → sinTaylor (2 * m + 4) x ≤ Real.sin x := fun x hx => by
      have h := nonneg_of_hasDerivAt_nonneg (g := fun y => Real.sin y - sinTaylor (2 * m + 4) y)
        (g' := fun y => Real.cos y - cosTaylor (2 * m + 4) y)
        (by simp [sinTaylor_zero])
        (fun y => (Real.hasDerivAt_sin y).sub (hasDerivAt_sinTaylor (2 * m + 4) y))
        (fun y hy => by linarith [hc2 y hy]) hx
      linarith
    exact ⟨hc1, hs1, hc2, hs2⟩

lemma one_sub_cos_ge_deg4 (x : ℝ) : x ^ 2 / 2 - x ^ 4 / 24 ≤ 1 - Real.cos x := by
  have h : ∀ y, 0 ≤ y → Real.cos y ≤ 1 - y ^ 2 / 2 + y ^ 4 / 24 := by
    intro y hy
    have h1 := (trig_taylor_alternating 1).1 y hy
    unfold cosTaylor at h1
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at h1
    linarith
  by_cases hx : 0 ≤ x
  · linarith [h x hx]
  · have hnx := h (-x) (by linarith)
    rw [Real.cos_neg] at hnx
    have hp2 : (-x) ^ 2 = x ^ 2 := by ring
    have hp4 : (-x) ^ 4 = x ^ 4 := by ring
    rw [hp2, hp4] at hnx
    linarith

lemma one_sub_cos_le_deg6 (x : ℝ) : 1 - Real.cos x ≤ x ^ 2 / 2 - x ^ 4 / 24 + x ^ 6 / 720 := by
  have h : ∀ y, 0 ≤ y → 1 - y ^ 2 / 2 + y ^ 4 / 24 - y ^ 6 / 720 ≤ Real.cos y := by
    intro y hy
    have h1 := (trig_taylor_alternating 1).2.2.1 y hy
    unfold cosTaylor at h1
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at h1
    linarith
  by_cases hx : 0 ≤ x
  · linarith [h x hx]
  · have hnx := h (-x) (by linarith)
    rw [Real.cos_neg] at hnx
    have hp2 : (-x) ^ 2 = x ^ 2 := by ring
    have hp4 : (-x) ^ 4 = x ^ 4 := by ring
    have hp6 : (-x) ^ 6 = x ^ 6 := by ring
    rw [hp2, hp4, hp6] at hnx
    linarith

theorem e8_analytic_ball_bound (k u : Vec8) (hk : ‖k‖ ≤ 11 / 20) (hkne : k ≠ 0) :
    (86620 : ℝ) * ‖k‖ ^ 2 * ‖u‖ ^ 2 ≤ blochForm E8PhiPos k u := by
  unfold blochForm
  have hterm : ∀ v : Fin 120,
      let x := 2 * Real.pi * inner ℝ k (E8PhiPos v)
      (x ^ 2 / 2 - x ^ 4 / 24) * (4817 * (inner ℝ u (E8PhiPos v)) ^ 2) -
      (x ^ 2 / 2 - x ^ 4 / 24 + x ^ 6 / 720) * (562 * ‖u‖ ^ 2) ≤
      (1 - Real.cos x) * (4817 * (inner ℝ u (E8PhiPos v)) ^ 2 - 562 * ‖u‖ ^ 2) := by
    intro v
    dsimp only
    set x := 2 * Real.pi * inner ℝ k (E8PhiPos v)
    have hlo := one_sub_cos_ge_deg4 x
    have hhi := one_sub_cos_le_deg6 x
    have hpos1 : 0 ≤ 4817 * (inner ℝ u (E8PhiPos v)) ^ 2 := by positivity
    have hpos2 : 0 ≤ 562 * ‖u‖ ^ 2 := by positivity
    have h1 := mul_le_mul_of_nonneg_right hlo hpos1
    have h2 := mul_le_mul_of_nonneg_right hhi hpos2
    linarith
  have hsum_le :
      (∑ v : Fin 120,
        let x := 2 * Real.pi * inner ℝ k (E8PhiPos v)
        ((x ^ 2 / 2 - x ^ 4 / 24) * (4817 * (inner ℝ u (E8PhiPos v)) ^ 2) -
         (x ^ 2 / 2 - x ^ 4 / 24 + x ^ 6 / 720) * (562 * ‖u‖ ^ 2))) ≤
      ∑ v : Fin 120,
        (1 - Real.cos (2 * Real.pi * inner ℝ k (E8PhiPos v))) *
          (4817 * (inner ℝ u (E8PhiPos v)) ^ 2 - 562 * ‖u‖ ^ 2) :=
    Finset.sum_le_sum fun v _ => hterm v
  have hsum_eq :
      (∑ v : Fin 120,
        let x := 2 * Real.pi * inner ℝ k (E8PhiPos v)
        ((x ^ 2 / 2 - x ^ 4 / 24) * (4817 * (inner ℝ u (E8PhiPos v)) ^ 2) -
         (x ^ 2 / 2 - x ^ 4 / 24 + x ^ 6 / 720) * (562 * ‖u‖ ^ 2))) =
      2 * Real.pi ^ 2 * (12042 - 1445 * Real.pi ^ 2 * ‖k‖ ^ 2 - (1124 / 3) * Real.pi ^ 4 * ‖k‖ ^ 4) * ‖k‖ ^ 2 * ‖u‖ ^ 2 +
      2 * Real.pi ^ 2 * 57804 * (1 - Real.pi ^ 2 / 3 * ‖k‖ ^ 2) * (inner ℝ k u) ^ 2 := by
    have hsplit : ∀ v : Fin 120,
        let x := 2 * Real.pi * inner ℝ k (E8PhiPos v)
        ((x ^ 2 / 2 - x ^ 4 / 24) * (4817 * (inner ℝ u (E8PhiPos v)) ^ 2) -
         (x ^ 2 / 2 - x ^ 4 / 24 + x ^ 6 / 720) * (562 * ‖u‖ ^ 2)) =
        (9634 * Real.pi ^ 2) * ((inner ℝ k (E8PhiPos v)) ^ 2 * (inner ℝ u (E8PhiPos v)) ^ 2) -
        (9634 / 3 * Real.pi ^ 4) * ((inner ℝ k (E8PhiPos v)) ^ 4 * (inner ℝ u (E8PhiPos v)) ^ 2) -
        (1124 * Real.pi ^ 2 * ‖u‖ ^ 2) * (inner ℝ k (E8PhiPos v)) ^ 2 +
        (1124 / 3 * Real.pi ^ 4 * ‖u‖ ^ 2) * (inner ℝ k (E8PhiPos v)) ^ 4 -
        (2248 / 45 * Real.pi ^ 6 * ‖u‖ ^ 2) * (inner ℝ k (E8PhiPos v)) ^ 6 := by
      intro v; dsimp only; ring
    simp_rw [hsplit]
    simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [e8_design22, e8_design42, e8_design2, e8_design4, e8_design6]
    ring
  have hpi_lo : (3.141592 : ℝ) < Real.pi := Real.pi_gt_d6
  have hpi_hi : Real.pi < (3.141593 : ℝ) := Real.pi_lt_d6
  have hk_nn : 0 ≤ ‖k‖ := norm_nonneg k
  have hk2_le : ‖k‖ ^ 2 ≤ (11 / 20 : ℝ) ^ 2 := by nlinarith
  have hk4_le : ‖k‖ ^ 4 ≤ (11 / 20 : ℝ) ^ 4 := by
    have : 0 ≤ ‖k‖ ^ 2 := sq_nonneg _
    nlinarith
  have hpi2_lo : (3.141592 : ℝ) ^ 2 ≤ Real.pi ^ 2 := by nlinarith
  have hpi2_hi : Real.pi ^ 2 ≤ (3.141593 : ℝ) ^ 2 := by nlinarith
  have hpi4_hi : Real.pi ^ 4 ≤ (3.141593 : ℝ) ^ 4 := by nlinarith
  have hc2_pos : 0 ≤ 1 - Real.pi ^ 2 / 3 * ‖k‖ ^ 2 := by nlinarith
  have hc2_term : 0 ≤ 2 * Real.pi ^ 2 * 57804 * (1 - Real.pi ^ 2 / 3 * ‖k‖ ^ 2) * (inner ℝ k u) ^ 2 := by
    have := sq_nonneg (inner ℝ k u)
    have := sq_nonneg Real.pi
    positivity
  have hbr_ge : (86620 : ℝ) ≤ 2 * Real.pi ^ 2 * (12042 - 1445 * Real.pi ^ 2 * ‖k‖ ^ 2 - (1124 / 3) * Real.pi ^ 4 * ‖k‖ ^ 4) := by
    have hinner : 12042 - 1445 * (3.141593 : ℝ) ^ 2 * (11 / 20 : ℝ) ^ 2 - (1124 / 3) * (3.141593 : ℝ) ^ 4 * (11 / 20 : ℝ) ^ 4 ≤
        12042 - 1445 * Real.pi ^ 2 * ‖k‖ ^ 2 - (1124 / 3) * Real.pi ^ 4 * ‖k‖ ^ 4 := by
      have h1 : Real.pi ^ 2 * ‖k‖ ^ 2 ≤ (3.141593 : ℝ) ^ 2 * (11 / 20 : ℝ) ^ 2 :=
        mul_le_mul hpi2_hi hk2_le (sq_nonneg _) (by norm_num)
      have h2 : Real.pi ^ 4 * ‖k‖ ^ 4 ≤ (3.141593 : ℝ) ^ 4 * (11 / 20 : ℝ) ^ 4 :=
        mul_le_mul hpi4_hi hk4_le (by positivity) (by norm_num)
      linarith
    have hbr_pos : (0 : ℝ) ≤ 12042 - 1445 * (3.141593 : ℝ) ^ 2 * (11 / 20 : ℝ) ^ 2 - (1124 / 3) * (3.141593 : ℝ) ^ 4 * (11 / 20 : ℝ) ^ 4 := by
      norm_num
    nlinarith
  have hku_nn : 0 ≤ ‖k‖ ^ 2 * ‖u‖ ^ 2 := mul_nonneg (sq_nonneg _) (sq_nonneg _)
  have hmain : (86620 : ℝ) * ‖k‖ ^ 2 * ‖u‖ ^ 2 ≤
      2 * Real.pi ^ 2 * (12042 - 1445 * Real.pi ^ 2 * ‖k‖ ^ 2 - (1124 / 3) * Real.pi ^ 4 * ‖k‖ ^ 4) * ‖k‖ ^ 2 * ‖u‖ ^ 2 := by
    have := mul_le_mul_of_nonneg_right hbr_ge hku_nn
    linarith
  linarith


/-! ### Part 4A: Curvature of `f(t) = 1 - cos(2πt)` & Zero-Arcsin 1D Witness Soundness -/

noncomputable def fCos (t : ℝ) : ℝ := 1 - Real.cos (2 * Real.pi * t)
noncomputable def fpCos (t : ℝ) : ℝ := 2 * Real.pi * Real.sin (2 * Real.pi * t)

lemma hasDerivAt_fCos (t : ℝ) : HasDerivAt fCos (fpCos t) t := by
  have h1 : HasDerivAt (fun y : ℝ => 2 * Real.pi * y) (2 * Real.pi) t := by
    simpa using (hasDerivAt_id t).const_mul (2 * Real.pi)
  have h2 : HasDerivAt (fun y : ℝ => Real.cos (2 * Real.pi * y)) (-Real.sin (2 * Real.pi * t) * (2 * Real.pi)) t :=
    (Real.hasDerivAt_cos (2 * Real.pi * t)).comp t h1
  have h3 : HasDerivAt (fun y : ℝ => 1 - Real.cos (2 * Real.pi * y)) (0 - -Real.sin (2 * Real.pi * t) * (2 * Real.pi)) t :=
    (hasDerivAt_const t (1 : ℝ)).sub h2
  change HasDerivAt (fun y : ℝ => 1 - Real.cos (2 * Real.pi * y)) (2 * Real.pi * Real.sin (2 * Real.pi * t)) t
  convert h3 using 1
  ring

lemma hasDerivAt_fpCos (t : ℝ) : HasDerivAt fpCos (4 * Real.pi ^ 2 * Real.cos (2 * Real.pi * t)) t := by
  have h1 : HasDerivAt (fun y : ℝ => 2 * Real.pi * y) (2 * Real.pi) t := by
    simpa using (hasDerivAt_id t).const_mul (2 * Real.pi)
  have h2 : HasDerivAt (fun y : ℝ => 2 * Real.pi * Real.sin (2 * Real.pi * y))
      (2 * Real.pi * (Real.cos (2 * Real.pi * t) * (2 * Real.pi))) t :=
    ((Real.hasDerivAt_sin (2 * Real.pi * t)).comp t h1).const_mul (2 * Real.pi)
  change HasDerivAt (fun y : ℝ => 2 * Real.pi * Real.sin (2 * Real.pi * y)) (4 * Real.pi ^ 2 * Real.cos (2 * Real.pi * t)) t
  convert h2 using 1
  ring

lemma deriv_fCos_eq : deriv fCos = fpCos :=
  funext fun t => (hasDerivAt_fCos t).deriv

lemma deriv2_fCos_eq (t : ℝ) : deriv^[2] fCos t = 4 * Real.pi ^ 2 * Real.cos (2 * Real.pi * t) := by
  simp only [Function.iterate_succ, Function.iterate_zero, Function.comp_apply, id_eq, deriv_fCos_eq]
  exact (hasDerivAt_fpCos t).deriv

lemma cos_2pi_nonneg_I1 {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) (1 / 4)) :
    0 ≤ Real.cos (2 * Real.pi * t) := by
  have hpi := Real.pi_pos
  apply Real.cos_nonneg_of_mem_Icc
  constructor <;> nlinarith [ht.1, ht.2]

lemma cos_2pi_nonpos_I2 {t : ℝ} (ht : t ∈ Set.Icc (1 / 4 : ℝ) (3 / 4)) :
    Real.cos (2 * Real.pi * t) ≤ 0 := by
  have hpi := Real.pi_pos
  have h1 : Real.pi / 2 ≤ 2 * Real.pi * t := by nlinarith [ht.1]
  have h2 : 2 * Real.pi * t ≤ 3 * Real.pi / 2 := by nlinarith [ht.2]
  have hsub : Real.cos (2 * Real.pi * t) = -Real.cos (2 * Real.pi * t - Real.pi) := by
    rw [Real.cos_sub_pi]; ring
  rw [hsub]
  have hnn : 0 ≤ Real.cos (2 * Real.pi * t - Real.pi) := by
    apply Real.cos_nonneg_of_mem_Icc
    constructor <;> linarith
  linarith

lemma cos_2pi_nonneg_I3 {t : ℝ} (ht : t ∈ Set.Icc (3 / 4 : ℝ) 1) :
    0 ≤ Real.cos (2 * Real.pi * t) := by
  have hpi := Real.pi_pos
  have hper : Real.cos (2 * Real.pi * t) = Real.cos (2 * Real.pi * (1 - t)) := by
    have : 2 * Real.pi * (1 - t) = 2 * Real.pi - 2 * Real.pi * t := by ring
    rw [this, Real.cos_two_pi_sub]
  rw [hper]
  exact cos_2pi_nonneg_I1 ⟨by linarith [ht.2], by linarith [ht.1]⟩

theorem fCos_convex_I1 : ConvexOn ℝ (Set.Icc (0 : ℝ) (1 / 4)) fCos := by
  apply convexOn_of_deriv2_nonneg (convex_Icc _ _)
  · exact fun x _ => (hasDerivAt_fCos x).continuousAt.continuousWithinAt
  · exact fun x _ => (hasDerivAt_fCos x).differentiableAt.differentiableWithinAt
  · rw [deriv_fCos_eq]
    exact fun x _ => (hasDerivAt_fpCos x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [deriv2_fCos_eq]
    exact mul_nonneg (by positivity) (cos_2pi_nonneg_I1 (interior_subset hx))

theorem fCos_concave_I2 : ConcaveOn ℝ (Set.Icc (1 / 4 : ℝ) (3 / 4)) fCos := by
  apply concaveOn_of_deriv2_nonpos (convex_Icc _ _)
  · exact fun x _ => (hasDerivAt_fCos x).continuousAt.continuousWithinAt
  · exact fun x _ => (hasDerivAt_fCos x).differentiableAt.differentiableWithinAt
  · rw [deriv_fCos_eq]
    exact fun x _ => (hasDerivAt_fpCos x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [deriv2_fCos_eq]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (cos_2pi_nonpos_I2 (interior_subset hx))

theorem fCos_convex_I3 : ConvexOn ℝ (Set.Icc (3 / 4 : ℝ) 1) fCos := by
  apply convexOn_of_deriv2_nonneg (convex_Icc _ _)
  · exact fun x _ => (hasDerivAt_fCos x).continuousAt.continuousWithinAt
  · exact fun x _ => (hasDerivAt_fCos x).differentiableAt.differentiableWithinAt
  · rw [deriv_fCos_eq]
    exact fun x _ => (hasDerivAt_fpCos x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [deriv2_fCos_eq]
    exact mul_nonneg (by positivity) (cos_2pi_nonneg_I3 (interior_subset hx))

/-- Tangent supporting inequality on any interval where `fpCos` is monotone (i.e. `fCos` convex)! -/
lemma fCos_tan_le_of_monotoneOn {a b c t : ℝ}
    (hmono : MonotoneOn fpCos (Set.Icc a b))
    (hc : c ∈ Set.Icc a b) (ht : t ∈ Set.Icc a b) :
    fCos c + fpCos c * (t - c) ≤ fCos t := by
  let g : ℝ → ℝ := fun x => fCos x - (fCos c + fpCos c * (x - c))
  have hg_deriv : ∀ x, HasDerivAt g (fpCos x - fpCos c) x := fun x => by
    have h1 := hasDerivAt_fCos x
    have h2 : HasDerivAt (fun y : ℝ => fCos c + fpCos c * (y - c)) (fpCos c) x := by
      have ha : HasDerivAt (fun y : ℝ => fpCos c * (y - c)) (fpCos c * 1) x :=
        ((hasDerivAt_id x).sub_const c).const_mul (fpCos c)
      simpa [mul_one] using ha.const_add (fCos c)
    exact h1.sub h2
  have hgc : g c = 0 := by simp [g]
  by_cases hct : c ≤ t
  · have hm : MonotoneOn g (Set.Icc c b) :=
      monotoneOn_of_deriv_nonneg (convex_Icc c b)
        (fun x _ => (hg_deriv x).continuousAt.continuousWithinAt)
        (fun x _ => (hg_deriv x).differentiableAt.differentiableWithinAt)
        (fun x hx => by
          rw [(hg_deriv x).deriv]
          have hxm : x ∈ Set.Icc a b := ⟨le_trans hc.1 (interior_subset hx).1, (interior_subset hx).2⟩
          linarith [hmono hc hxm (interior_subset hx).1])
    have := hm ⟨le_rfl, hc.2⟩ ⟨hct, ht.2⟩ hct
    dsimp [g] at this; linarith
  · have htc : t ≤ c := le_of_not_ge hct
    have ha : AntitoneOn g (Set.Icc a c) :=
      antitoneOn_of_deriv_nonpos (convex_Icc a c)
        (fun x _ => (hg_deriv x).continuousAt.continuousWithinAt)
        (fun x _ => (hg_deriv x).differentiableAt.differentiableWithinAt)
        (fun x hx => by
          rw [(hg_deriv x).deriv]
          have hxm : x ∈ Set.Icc a b := ⟨(interior_subset hx).1, le_trans (interior_subset hx).2 hc.2⟩
          linarith [hmono hxm hc (interior_subset hx).2])
    have := ha ⟨ht.1, htc⟩ ⟨hc.1, le_rfl⟩ htc
    dsimp [g] at this; linarith

/-- Dual tangent inequality on any interval where `fpCos` is antitone (i.e. `fCos` concave)! -/
lemma fCos_le_tan_of_antitoneOn {a b d t : ℝ}
    (hanti : AntitoneOn fpCos (Set.Icc a b))
    (hd : d ∈ Set.Icc a b) (ht : t ∈ Set.Icc a b) :
    fCos t ≤ fCos d + fpCos d * (t - d) := by
  let g : ℝ → ℝ := fun x => (fCos d + fpCos d * (x - d)) - fCos x
  have hg_deriv : ∀ x, HasDerivAt g (fpCos d - fpCos x) x := fun x => by
    have h1 := hasDerivAt_fCos x
    have h2 : HasDerivAt (fun y : ℝ => fCos d + fpCos d * (y - d)) (fpCos d) x := by
      have ha : HasDerivAt (fun y : ℝ => fpCos d * (y - d)) (fpCos d * 1) x :=
        ((hasDerivAt_id x).sub_const d).const_mul (fpCos d)
      simpa [mul_one] using ha.const_add (fCos d)
    exact h2.sub h1
  have hgd : g d = 0 := by simp [g]
  by_cases hdt : d ≤ t
  · have hm : MonotoneOn g (Set.Icc d b) :=
      monotoneOn_of_deriv_nonneg (convex_Icc d b)
        (fun x _ => (hg_deriv x).continuousAt.continuousWithinAt)
        (fun x _ => (hg_deriv x).differentiableAt.differentiableWithinAt)
        (fun x hx => by
          rw [(hg_deriv x).deriv]
          have hxm : x ∈ Set.Icc a b := ⟨le_trans hd.1 (interior_subset hx).1, (interior_subset hx).2⟩
          linarith [hanti hd hxm (interior_subset hx).1])
    have := hm ⟨le_rfl, hd.2⟩ ⟨hdt, ht.2⟩ hdt
    dsimp [g] at this; linarith
  · have htd : t ≤ d := le_of_not_ge hdt
    have ha : AntitoneOn g (Set.Icc a d) :=
      antitoneOn_of_deriv_nonpos (convex_Icc a d)
        (fun x _ => (hg_deriv x).continuousAt.continuousWithinAt)
        (fun x _ => (hg_deriv x).differentiableAt.differentiableWithinAt)
        (fun x hx => by
          rw [(hg_deriv x).deriv]
          have hxm : x ∈ Set.Icc a b := ⟨(interior_subset hx).1, le_trans (interior_subset hx).2 hd.2⟩
          linarith [hanti hxm hd (interior_subset hx).2])
    have := ha ⟨ht.1, htd⟩ ⟨hd.1, le_rfl⟩ htd
    dsimp [g] at this; linarith

lemma fpCos_monotoneOn_I1 : MonotoneOn fpCos (Set.Icc (0 : ℝ) (1 / 4)) :=
  monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    (fun x _ => (hasDerivAt_fpCos x).continuousAt.continuousWithinAt)
    (fun x _ => (hasDerivAt_fpCos x).differentiableAt.differentiableWithinAt)
    (fun x hx => by
      rw [(hasDerivAt_fpCos x).deriv]
      exact mul_nonneg (by positivity) (cos_2pi_nonneg_I1 (interior_subset hx)))

lemma fpCos_antitoneOn_I2 : AntitoneOn fpCos (Set.Icc (1 / 4 : ℝ) (3 / 4)) :=
  antitoneOn_of_deriv_nonpos (convex_Icc _ _)
    (fun x _ => (hasDerivAt_fpCos x).continuousAt.continuousWithinAt)
    (fun x _ => (hasDerivAt_fpCos x).differentiableAt.differentiableWithinAt)
    (fun x hx => by
      rw [(hasDerivAt_fpCos x).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (cos_2pi_nonpos_I2 (interior_subset hx)))

lemma fpCos_monotoneOn_I3 : MonotoneOn fpCos (Set.Icc (3 / 4 : ℝ) 1) :=
  monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    (fun x _ => (hasDerivAt_fpCos x).continuousAt.continuousWithinAt)
    (fun x _ => (hasDerivAt_fpCos x).differentiableAt.differentiableWithinAt)
    (fun x hx => by
      rw [(hasDerivAt_fpCos x).deriv]
      exact mul_nonneg (by positivity) (cos_2pi_nonneg_I3 (interior_subset hx)))

lemma affine_le_of_endpoints {u v t p1 q1 p2 q2 : ℝ} (hut : u ≤ t) (htv : t ≤ v)
    (hu : p1 * u + q1 ≤ p2 * u + q2) (hv : p1 * v + q1 ≤ p2 * v + q2) :
    p1 * t + q1 ≤ p2 * t + q2 := by
  by_cases huv : u = v
  · have : t = u := le_antisymm (by linarith) hut
    rw [this]; exact hu
  · have hpos : 0 < v - u := sub_pos.mpr (lt_of_le_of_ne (le_trans hut htv) huv)
    have h1 := mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr htv)
    have h2 := mul_le_mul_of_nonneg_left hv (sub_nonneg.mpr hut)
    have hcomb : (v - u) * (p1 * t + q1) ≤ (v - u) * (p2 * t + q2) := by nlinarith
    exact le_of_mul_le_mul_left hcomb hpos

lemma affine_le_concave_of_endpoints {I : Set ℝ} (hconc : ConcaveOn ℝ I fCos)
    {u v t p q : ℝ} (huI : u ∈ I) (hvI : v ∈ I) (hut : u ≤ t) (htv : t ≤ v)
    (hu : p * u + q ≤ fCos u) (hv : p * v + q ≤ fCos v) :
    p * t + q ≤ fCos t := by
  by_cases huv : u = v
  · have : t = u := le_antisymm (by linarith) hut
    rw [this]; exact hu
  · have hpos : 0 < v - u := sub_pos.mpr (lt_of_le_of_ne (le_trans hut htv) huv)
    set θ := (t - u) / (v - u)
    have hθ0 : 0 ≤ θ := div_nonneg (sub_nonneg.mpr hut) hpos.le
    have h1θ0 : 0 ≤ 1 - θ := by
      have : θ ≤ 1 := (div_le_one hpos).mpr (by linarith)
      linarith
    have hsum : (1 - θ) + θ = 1 := by ring
    have ht_eq : (1 - θ) • u + θ • v = t := by
      simp only [smul_eq_mul, θ]; field_simp; ring
    have hcc := hconc.2 huI hvI h1θ0 hθ0 hsum
    rw [ht_eq] at hcc
    simp only [smul_eq_mul] at hcc
    have hlin : p * t + q = (1 - θ) * (p * u + q) + θ * (p * v + q) := by
      simp only [θ]; field_simp; ring
    nlinarith

lemma convex_le_affine_of_endpoints {I : Set ℝ} (hconv : ConvexOn ℝ I fCos)
    {u v t p q : ℝ} (huI : u ∈ I) (hvI : v ∈ I) (hut : u ≤ t) (htv : t ≤ v)
    (hu : fCos u ≤ p * u + q) (hv : fCos v ≤ p * v + q) :
    fCos t ≤ p * t + q := by
  by_cases huv : u = v
  · have : t = u := le_antisymm (by linarith) hut
    rw [this]; exact hu
  · have hpos : 0 < v - u := sub_pos.mpr (lt_of_le_of_ne (le_trans hut htv) huv)
    set θ := (t - u) / (v - u)
    have hθ0 : 0 ≤ θ := div_nonneg (sub_nonneg.mpr hut) hpos.le
    have h1θ0 : 0 ≤ 1 - θ := by
      have : θ ≤ 1 := (div_le_one hpos).mpr (by linarith)
      linarith
    have hsum : (1 - θ) + θ = 1 := by ring
    have ht_eq : (1 - θ) • u + θ • v = t := by
      simp only [smul_eq_mul, θ]; field_simp; ring
    have hcv := hconv.2 huI hvI h1θ0 hθ0 hsum
    rw [ht_eq] at hcv
    simp only [smul_eq_mul] at hcv
    have hlin : p * t + q = (1 - θ) * (p * u + q) + θ * (p * v + q) := by
      simp only [θ]; field_simp; ring
    nlinarith

/-- Master zero-arcsin 1D affine lower-bound soundness on `[a, b] ⊆ [0, 1]`! -/
theorem affine_lower_sound {a b p q c1 c3 : ℝ}
    (ha0 : 0 ≤ a) (hab : a < b) (hb1 : b ≤ 1)
    (hp1 : a < 1 / 4 →
      c1 ∈ Set.Icc (0 : ℝ) (1 / 4) ∧
      p * a + q ≤ fCos c1 + fpCos c1 * (a - c1) ∧
      p * min b (1 / 4) + q ≤ fCos c1 + fpCos c1 * (min b (1 / 4) - c1))
    (hp2 : a < 3 / 4 → 1 / 4 < b →
      p * max a (1 / 4) + q ≤ fCos (max a (1 / 4)) ∧
      p * min b (3 / 4) + q ≤ fCos (min b (3 / 4)))
    (hp3 : 3 / 4 < b →
      c3 ∈ Set.Icc (3 / 4 : ℝ) 1 ∧
      p * max a (3 / 4) + q ≤ fCos c3 + fpCos c3 * (max a (3 / 4) - c3) ∧
      p * b + q ≤ fCos c3 + fpCos c3 * (b - c3))
    {t : ℝ} (hat : a ≤ t) (htb : t ≤ b) :
    p * t + q ≤ fCos t := by
  by_cases ht1 : t ≤ 1 / 4
  · by_cases ha_lt : a < 1 / 4
    · rcases hp1 ha_lt with ⟨hc1, hu, hv⟩
      have hlin := affine_le_of_endpoints (p1 := p) (q1 := q) (p2 := fpCos c1) (q2 := fCos c1 - fpCos c1 * c1)
        hat (le_min htb ht1) (by linarith) (by linarith)
      have htan := fCos_tan_le_of_monotoneOn fpCos_monotoneOn_I1 hc1 ⟨le_trans ha0 hat, ht1⟩
      linarith
    · have ht_eq : t = 1 / 4 := by linarith
      have ha_eq : a = 1 / 4 := by linarith
      have h2 := (hp2 (by linarith) (by linarith)).1
      have hm : max a (1 / 4) = 1 / 4 := by rw [ha_eq, max_self]
      rw [hm] at h2; rw [ht_eq]; exact h2
  · push Not at ht1
    by_cases ht2 : t < 3 / 4
    · rcases hp2 (by linarith) (by linarith) with ⟨hu, hv⟩
      exact affine_le_concave_of_endpoints fCos_concave_I2
        ⟨le_max_right _ _, max_le (by linarith) (by norm_num)⟩
        ⟨le_min (by linarith) (by norm_num), min_le_right _ _⟩
        (max_le hat ht1.le) (le_min htb ht2.le) hu hv
    · push Not at ht2
      by_cases hb3 : 3 / 4 < b
      · rcases hp3 hb3 with ⟨hc3, hu, hv⟩
        have hlin := affine_le_of_endpoints (p1 := p) (q1 := q) (p2 := fpCos c3) (q2 := fCos c3 - fpCos c3 * c3)
          (max_le hat ht2) htb (by linarith) (by linarith)
        have htan := fCos_tan_le_of_monotoneOn fpCos_monotoneOn_I3 hc3 ⟨ht2, le_trans htb hb1⟩
        linarith
      · have ht_eq : t = 3 / 4 := by linarith
        have hb_eq : b = 3 / 4 := by linarith
        have h2 := (hp2 (by linarith) (by linarith)).2
        have hm : min b (3 / 4) = 3 / 4 := by rw [hb_eq, min_self]
        rw [hm] at h2; rw [ht_eq]; exact h2

/-- Master zero-arcsin 1D affine upper-bound soundness on `[a, b] ⊆ [0, 1]` (assuming `a < b`)! -/
theorem affine_upper_sound {a b p q d2 : ℝ}
    (ha0 : 0 ≤ a) (hab : a < b) (hb1 : b ≤ 1)
    (hp1 : a < 1 / 4 →
      fCos a ≤ p * a + q ∧ fCos (min b (1 / 4)) ≤ p * min b (1 / 4) + q)
    (hp2 : a < 3 / 4 → 1 / 4 < b →
      d2 ∈ Set.Icc (1 / 4 : ℝ) (3 / 4) ∧
      fCos d2 + fpCos d2 * (max a (1 / 4) - d2) ≤ p * max a (1 / 4) + q ∧
      fCos d2 + fpCos d2 * (min b (3 / 4) - d2) ≤ p * min b (3 / 4) + q)
    (hp3 : 3 / 4 < b →
      fCos (max a (3 / 4)) ≤ p * max a (3 / 4) + q ∧ fCos b ≤ p * b + q)
    {t : ℝ} (hat : a ≤ t) (htb : t ≤ b) :
    fCos t ≤ p * t + q := by
  by_cases ht1 : t ≤ 1 / 4
  · by_cases ha_lt : a < 1 / 4
    · rcases hp1 ha_lt with ⟨hu, hv⟩
      exact convex_le_affine_of_endpoints fCos_convex_I1
        ⟨ha0, ha_lt.le⟩ ⟨le_min (le_trans ha0 hab.le) (by norm_num), min_le_right _ _⟩
        hat (le_min htb ht1) hu hv
    · have ha_eq : a = 1 / 4 := by linarith
      have ht_eq : t = 1 / 4 := by linarith
      rcases hp2 (by linarith) (by linarith) with ⟨hd2, hu, _⟩
      have hm : max a (1 / 4) = 1 / 4 := by rw [ha_eq, max_self]
      rw [hm] at hu
      have htan := fCos_le_tan_of_antitoneOn fpCos_antitoneOn_I2 hd2 ⟨le_rfl, by norm_num⟩
      rw [ht_eq]; linarith
  · push Not at ht1
    by_cases ht2 : t < 3 / 4
    · rcases hp2 (by linarith) (by linarith) with ⟨hd2, hu, hv⟩
      have hlin := affine_le_of_endpoints (p1 := fpCos d2) (q1 := fCos d2 - fpCos d2 * d2) (p2 := p) (q2 := q)
        (max_le hat ht1.le) (le_min htb ht2.le) (by linarith) (by linarith)
      have htan := fCos_le_tan_of_antitoneOn fpCos_antitoneOn_I2 hd2 ⟨ht1.le, ht2.le⟩
      linarith
    · push Not at ht2
      by_cases hb3 : 3 / 4 < b
      · rcases hp3 hb3 with ⟨hu, hv⟩
        exact convex_le_affine_of_endpoints fCos_convex_I3
          ⟨le_max_right _ _, max_le (le_trans hab.le hb1) (by norm_num)⟩ ⟨by linarith, hb1⟩
          (max_le hat ht2) htb hu hv
      · have ht_eq : t = 3 / 4 := by linarith
        have hb_eq : b = 3 / 4 := by linarith
        rcases hp2 (by linarith) (by linarith) with ⟨hd2, _, hv⟩
        have hm : min b (3 / 4) = 3 / 4 := by rw [hb_eq, min_self]
        rw [hm] at hv
        have htan := fCos_le_tan_of_antitoneOn fpCos_antitoneOn_I2 hd2 ⟨by norm_num, le_rfl⟩
        rw [ht_eq]; linarith

/-! ### Part 4B: Pure-`Nat`/`Int` Outward-Rounded 8-Term Taylor Trig Soundness -/

def SCALE_N : Nat := 274877906944  -- 2^38
def SCALE : Int := 274877906944
def FOUR_SCALE : Int := 1099511627776 -- 2^40 = (2^20)^2

-- Exact 38-bit dyadic enclosure of π directly from Mathlib's `Real.pi_gt_d20` / `Real.pi_lt_d20`:
def PI_LO_N : Nat := 863554413089
def PI_HI_N : Nat := 863554413090

lemma scale_pos : (0 : ℝ) < (SCALE_N : ℝ) := by norm_num [SCALE_N]

lemma pi_lo_le : (PI_LO_N : ℝ) / (SCALE_N : ℝ) ≤ Real.pi := by
  have h1 := Real.pi_gt_d20
  have h2 : (PI_LO_N : ℝ) / (SCALE_N : ℝ) ≤ 3.14159265358979323846 := by norm_num [PI_LO_N, SCALE_N]
  linarith

lemma pi_le_hi : Real.pi ≤ (PI_HI_N : ℝ) / (SCALE_N : ℝ) := by
  have h1 := Real.pi_lt_d20
  have h2 : (3.14159265358979323847 : ℝ) ≤ (PI_HI_N : ℝ) / (SCALE_N : ℝ) := by norm_num [PI_HI_N, SCALE_N]
  linarith

lemma nat_div_le_real (a b : Nat) (hb : 0 < b) : ((a / b : Nat) : ℝ) ≤ (a : ℝ) / (b : ℝ) := by
  have hb' : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr hb
  rw [le_div_iff₀ hb']
  have h := Nat.div_mul_le_self a b
  exact_mod_cast h

lemma real_le_nat_cdiv (a b : Nat) (hb : 0 < b) : (a : ℝ) / (b : ℝ) ≤ (((a + b - 1) / b : Nat) : ℝ) := by
  have hb' : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr hb
  rw [div_le_iff₀ hb']
  have h : a ≤ ((a + b - 1) / b) * b := by
    have hmod := Nat.div_add_mod (a + b - 1) b
    rw [mul_comm] at hmod
    have hlt := Nat.mod_lt (a + b - 1) hb
    omega
  exact_mod_cast h

lemma int_fdiv_le_real (a : Int) (b : Nat) (hb : 0 < b) :
    ((Int.ediv a (Int.ofNat b) : Int) : ℝ) ≤ (a : ℝ) / (b : ℝ) := by
  have hb' : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr hb
  rw [le_div_iff₀ hb']
  have h : Int.ediv a (Int.ofNat b) * (Int.ofNat b) ≤ a :=
    Int.ediv_mul_le a (Int.ofNat_ne_zero.mpr hb.ne')
  exact_mod_cast h

lemma real_le_int_cdiv (a : Int) (b : Nat) (hb : 0 < b) :
    (a : ℝ) / (b : ℝ) ≤ ((-(Int.ediv (-a) (Int.ofNat b)) : Int) : ℝ) := by
  have h := int_fdiv_le_real (-a) b hb
  push_cast at h ⊢
  rw [neg_div] at h
  linarith

/-- Loop-based 8-term lower / 9-term upper Nat Taylor evaluators matching `export_cert_data.py` 1-to-1! -/
def cosNatLoop (u2Lo u2Hi : Nat) (isLo : Bool) : Nat → Nat → Nat → Nat → Int → Int
  | _, 0, _, _, acc => acc
  | k, r + 1, tLo, tHi, acc =>
    let den := (2 * k - 1) * (2 * k)
    let tLo' := ((tLo * u2Lo) / SCALE_N) / den
    let tHi' := (((tHi * u2Hi + SCALE_N - 1) / SCALE_N) + den - 1) / den
    let acc' :=
      if isLo then
        if k % 2 == 1 then acc - Int.ofNat tHi' else acc + Int.ofNat tLo'
      else
        if k % 2 == 1 then acc - Int.ofNat tLo' else acc + Int.ofNat tHi'
    cosNatLoop u2Lo u2Hi isLo (k + 1) r tLo' tHi' acc'

def cosNatLo (u : Nat) : Int :=
  cosNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) true 1 7 SCALE_N SCALE_N (Int.ofNat SCALE_N)

def cosNatHi (u : Nat) : Int :=
  cosNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) false 1 8 SCALE_N SCALE_N (Int.ofNat SCALE_N)

def sinNatLoop (u2Lo u2Hi : Nat) (isLo : Bool) : Nat → Nat → Nat → Nat → Int → Int
  | _, 0, _, _, acc => acc
  | k, r + 1, tLo, tHi, acc =>
    let den := (2 * k) * (2 * k + 1)
    let tLo' := ((tLo * u2Lo) / SCALE_N) / den
    let tHi' := (((tHi * u2Hi + SCALE_N - 1) / SCALE_N) + den - 1) / den
    let acc' :=
      if isLo then
        if k % 2 == 1 then acc - Int.ofNat tHi' else acc + Int.ofNat tLo'
      else
        if k % 2 == 1 then acc - Int.ofNat tLo' else acc + Int.ofNat tHi'
    sinNatLoop u2Lo u2Hi isLo (k + 1) r tLo' tHi' acc'

def sinNatLo (u : Nat) : Int :=
  sinNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) true 1 7 u u (Int.ofNat u)

def sinNatHi (u : Nat) : Int :=
  sinNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) false 1 8 u u (Int.ofNat u)

lemma cosNatLoop_sound (u : Nat) (isLo : Bool) :
    ∀ (r k tLo tHi : Nat) (acc : Int),
      1 ≤ k →
      ((tLo : ℝ) / (SCALE_N : ℝ) ≤ ((u : ℝ) / (SCALE_N : ℝ)) ^ (2 * (k - 1)) / (Nat.factorial (2 * (k - 1)) : ℝ) ∧
       ((u : ℝ) / (SCALE_N : ℝ)) ^ (2 * (k - 1)) / (Nat.factorial (2 * (k - 1)) : ℝ) ≤ (tHi : ℝ) / (SCALE_N : ℝ)) →
      (if isLo then (acc : ℝ) / (SCALE_N : ℝ) ≤ cosTaylor k ((u : ℝ) / (SCALE_N : ℝ))
       else cosTaylor k ((u : ℝ) / (SCALE_N : ℝ)) ≤ (acc : ℝ) / (SCALE_N : ℝ)) →
      (if isLo then
          (cosNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) true k r tLo tHi acc : ℝ) / (SCALE_N : ℝ) ≤ cosTaylor (k + r) ((u : ℝ) / (SCALE_N : ℝ))
       else
          cosTaylor (k + r) ((u : ℝ) / (SCALE_N : ℝ)) ≤ (cosNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) false k r tLo tHi acc : ℝ) / (SCALE_N : ℝ)) := by
  intro r
  induction r with
  | zero =>
    intro k tLo tHi acc _ _ hacc
    simpa [cosNatLoop] using hacc
  | succ r ih =>
    intro k tLo tHi acc hk ht hacc
    set x : ℝ := (u : ℝ) / (SCALE_N : ℝ)
    set u2Lo := (u * u) / SCALE_N
    set u2Hi := (u * u + SCALE_N - 1) / SCALE_N
    have hSpos : 0 < SCALE_N := by norm_num [SCALE_N]
    have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
    have hu2_lo : (u2Lo : ℝ) / (SCALE_N : ℝ) ≤ x ^ 2 := by
      have h1 := nat_div_le_real (u * u) SCALE_N hSpos
      have h2 : ((u * u : Nat) : ℝ) / (SCALE_N : ℝ) / (SCALE_N : ℝ) = x ^ 2 := by
        simp only [x, Nat.cast_mul]; ring
      rw [← h2]; exact div_le_div_of_nonneg_right h1 hSR.le
    have hu2_hi : x ^ 2 ≤ (u2Hi : ℝ) / (SCALE_N : ℝ) := by
      have h1 := real_le_nat_cdiv (u * u) SCALE_N hSpos
      have h2 : ((u * u : Nat) : ℝ) / (SCALE_N : ℝ) / (SCALE_N : ℝ) = x ^ 2 := by
        simp only [x, Nat.cast_mul]; ring
      rw [← h2]; exact div_le_div_of_nonneg_right h1 hSR.le
    set den := (2 * k - 1) * (2 * k)
    have hden_pos : 0 < den := by
      have h1 : 0 < 2 * k - 1 := by omega
      have h2 : 0 < 2 * k := by omega
      exact Nat.mul_pos h1 h2
    have hdenR : (0 : ℝ) < (den : ℝ) := Nat.cast_pos.mpr hden_pos
    -- Relate term k = term (k-1) * x^2 / den!
    have hterm_rec : x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ) =
        (x ^ (2 * (k - 1)) / (Nat.factorial (2 * (k - 1)) : ℝ)) * x ^ 2 / (den : ℝ) := by
      have hk2 : 2 * k = 2 * (k - 1) + 2 := by omega
      have hfac : (Nat.factorial (2 * k) : ℝ) = (den : ℝ) * (Nat.factorial (2 * (k - 1)) : ℝ) := by
        have h1 : Nat.factorial (2 * k) = (2 * k) * Nat.factorial (2 * k - 1) := by
          have heq : 2 * k = (2 * k - 1) + 1 := by omega
          conv_lhs => rw [heq]
          rw [Nat.factorial_succ, ← heq]
        have h2 : Nat.factorial (2 * k - 1) = (2 * k - 1) * Nat.factorial (2 * (k - 1)) := by
          have heq : 2 * k - 1 = 2 * (k - 1) + 1 := by omega
          conv_lhs => rw [heq]
          rw [Nat.factorial_succ, ← heq]
        have hnat : Nat.factorial (2 * k) = den * Nat.factorial (2 * (k - 1)) := by
          rw [h1, h2]; simp only [den]; ring
        exact_mod_cast hnat
      have hfac_ne : (Nat.factorial (2 * (k - 1)) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _)
      rw [hfac, hk2, pow_add]; field_simp
    set tLo' := ((tLo * u2Lo) / SCALE_N) / den
    set tHi' := (((tHi * u2Hi + SCALE_N - 1) / SCALE_N) + den - 1) / den
    have htLo' : (tLo' : ℝ) / (SCALE_N : ℝ) ≤ x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ) := by
      rw [hterm_rec]
      have h1 := nat_div_le_real ((tLo * u2Lo) / SCALE_N) den hden_pos
      have h2 := nat_div_le_real (tLo * u2Lo) SCALE_N hSpos
      have hmul : ((tLo : ℝ) / (SCALE_N : ℝ)) * ((u2Lo : ℝ) / (SCALE_N : ℝ)) ≤
          (x ^ (2 * (k - 1)) / (Nat.factorial (2 * (k - 1)) : ℝ)) * x ^ 2 :=
        mul_le_mul ht.1 hu2_lo (by positivity) (by positivity)
      have h3 : (tLo' : ℝ) / (SCALE_N : ℝ) ≤ ((tLo : ℝ) / (SCALE_N : ℝ)) * ((u2Lo : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) := by
        have h1' : (tLo' : ℝ) ≤ (((tLo * u2Lo) / SCALE_N : Nat) : ℝ) / (den : ℝ) := h1
        have h2' : (((tLo * u2Lo) / SCALE_N : Nat) : ℝ) / (den : ℝ) ≤ ((tLo * u2Lo : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) :=
          div_le_div_of_nonneg_right h2 hdenR.le
        have hcomb := le_trans h1' h2'
        have hdiv := div_le_div_of_nonneg_right hcomb hSR.le
        have heq : ((tLo * u2Lo : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) / (SCALE_N : ℝ) =
            ((tLo : ℝ) / (SCALE_N : ℝ)) * ((u2Lo : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) := by
          push_cast; ring
        linarith
      exact le_trans h3 (div_le_div_of_nonneg_right hmul hdenR.le)
    have htHi' : x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ) ≤ (tHi' : ℝ) / (SCALE_N : ℝ) := by
      rw [hterm_rec]
      have h1 := real_le_nat_cdiv ((tHi * u2Hi + SCALE_N - 1) / SCALE_N) den hden_pos
      have h2 := real_le_nat_cdiv (tHi * u2Hi) SCALE_N hSpos
      have hmul : (x ^ (2 * (k - 1)) / (Nat.factorial (2 * (k - 1)) : ℝ)) * x ^ 2 ≤
          ((tHi : ℝ) / (SCALE_N : ℝ)) * ((u2Hi : ℝ) / (SCALE_N : ℝ)) :=
        mul_le_mul ht.2 hu2_hi (by positivity) (by positivity)
      have h3 : ((tHi : ℝ) / (SCALE_N : ℝ)) * ((u2Hi : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) ≤ (tHi' : ℝ) / (SCALE_N : ℝ) := by
        have h2' : ((tHi * u2Hi : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) ≤ (((tHi * u2Hi + SCALE_N - 1) / SCALE_N : Nat) : ℝ) / (den : ℝ) :=
          div_le_div_of_nonneg_right h2 hdenR.le
        have hcomb := le_trans h2' h1
        have hdiv := div_le_div_of_nonneg_right hcomb hSR.le
        have heq : ((tHi * u2Hi : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) / (SCALE_N : ℝ) =
            ((tHi : ℝ) / (SCALE_N : ℝ)) * ((u2Hi : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) := by
          push_cast; ring
        linarith
      exact le_trans (div_le_div_of_nonneg_right hmul hdenR.le) h3
    have hsucc : cosTaylor (k + 1) x = cosTaylor k x + (-1 : ℝ) ^ k * x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ) := by
      unfold cosTaylor; rw [Finset.sum_range_succ]
    have hidx : k + (r + 1) = (k + 1) + r := by omega
    rw [hidx]
    have htLo'_e : ((tLo * u2Lo / SCALE_N / ((2 * k - 1) * (2 * k)) : Nat) : ℝ) / (SCALE_N : ℝ) ≤ x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ) := htLo'
    have htHi'_e : x ^ (2 * k) / (Nat.factorial (2 * k) : ℝ) ≤ ((((tHi * u2Hi + SCALE_N - 1) / SCALE_N + (2 * k - 1) * (2 * k) - 1) / ((2 * k - 1) * (2 * k)) : Nat) : ℝ) / (SCALE_N : ℝ) := htHi'
    cases isLo
    · -- isLo = false (upper bound)
      simp only [Bool.false_eq_true, ↓reduceIte, cosNatLoop] at hacc ⊢
      apply ih (k + 1) tLo' tHi' _ (by omega) (by simpa [Nat.add_sub_cancel] using And.intro htLo' htHi')
      rw [hsucc]
      by_cases hodd : k % 2 = 1
      · have hpow : (-1 : ℝ) ^ k = -1 := by
          have : k = 2 * (k / 2) + 1 := by omega
          rw [this, pow_add, pow_mul]; norm_num
        simp only [Bool.false_eq_true, hodd, beq_self_eq_true, ↓reduceIte, Int.cast_sub, Int.ofNat_eq_natCast, Int.cast_natCast, sub_div]
        rw [hpow, neg_one_mul, neg_div]; linarith [htLo'_e]
      · have hev : k % 2 = 0 := by omega
        have hpow : (-1 : ℝ) ^ k = 1 := by
          have : k = 2 * (k / 2) := by omega
          rw [this, pow_mul]; norm_num
        have hne : (k % 2 == 1) = false := by simp [hev]
        simp only [hne, Bool.false_eq_true, ↓reduceIte, Int.cast_add, Int.ofNat_eq_natCast, Int.cast_natCast, add_div]
        rw [hpow, one_mul]; linarith [htHi'_e]
    · -- isLo = true (lower bound)
      simp only [↓reduceIte, cosNatLoop] at hacc ⊢
      apply ih (k + 1) tLo' tHi' _ (by omega) (by simpa [Nat.add_sub_cancel] using And.intro htLo' htHi')
      rw [hsucc]
      by_cases hodd : k % 2 = 1
      · have hpow : (-1 : ℝ) ^ k = -1 := by
          have : k = 2 * (k / 2) + 1 := by omega
          rw [this, pow_add, pow_mul]; norm_num
        simp only [hodd, beq_self_eq_true, ↓reduceIte, Int.cast_sub, Int.ofNat_eq_natCast, Int.cast_natCast, sub_div]
        rw [hpow, neg_one_mul, neg_div]; linarith [htHi'_e]
      · have hev : k % 2 = 0 := by omega
        have hpow : (-1 : ℝ) ^ k = 1 := by
          have : k = 2 * (k / 2) := by omega
          rw [this, pow_mul]; norm_num
        have hne : (k % 2 == 1) = false := by simp [hev]
        simp only [hne, Bool.false_eq_true, ↓reduceIte, Int.cast_add, Int.ofNat_eq_natCast, Int.cast_natCast, add_div]
        rw [hpow, one_mul]; linarith [htLo'_e]

lemma sinNatLoop_sound (u : Nat) (isLo : Bool) :
    ∀ (r k tLo tHi : Nat) (acc : Int),
      1 ≤ k →
      ((tLo : ℝ) / (SCALE_N : ℝ) ≤ ((u : ℝ) / (SCALE_N : ℝ)) ^ (2 * (k - 1) + 1) / (Nat.factorial (2 * (k - 1) + 1) : ℝ) ∧
       ((u : ℝ) / (SCALE_N : ℝ)) ^ (2 * (k - 1) + 1) / (Nat.factorial (2 * (k - 1) + 1) : ℝ) ≤ (tHi : ℝ) / (SCALE_N : ℝ)) →
      (if isLo then (acc : ℝ) / (SCALE_N : ℝ) ≤ sinTaylor k ((u : ℝ) / (SCALE_N : ℝ))
       else sinTaylor k ((u : ℝ) / (SCALE_N : ℝ)) ≤ (acc : ℝ) / (SCALE_N : ℝ)) →
      (if isLo then
          (sinNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) true k r tLo tHi acc : ℝ) / (SCALE_N : ℝ) ≤ sinTaylor (k + r) ((u : ℝ) / (SCALE_N : ℝ))
       else
          sinTaylor (k + r) ((u : ℝ) / (SCALE_N : ℝ)) ≤ (sinNatLoop ((u * u) / SCALE_N) ((u * u + SCALE_N - 1) / SCALE_N) false k r tLo tHi acc : ℝ) / (SCALE_N : ℝ)) := by
  intro r
  induction r with
  | zero =>
    intro k tLo tHi acc _ _ hacc
    simpa [sinNatLoop] using hacc
  | succ r ih =>
    intro k tLo tHi acc hk ht hacc
    set x : ℝ := (u : ℝ) / (SCALE_N : ℝ)
    set u2Lo := (u * u) / SCALE_N
    set u2Hi := (u * u + SCALE_N - 1) / SCALE_N
    have hSpos : 0 < SCALE_N := by norm_num [SCALE_N]
    have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
    have hu2_lo : (u2Lo : ℝ) / (SCALE_N : ℝ) ≤ x ^ 2 := by
      have h1 := nat_div_le_real (u * u) SCALE_N hSpos
      have h2 : ((u * u : Nat) : ℝ) / (SCALE_N : ℝ) / (SCALE_N : ℝ) = x ^ 2 := by
        simp only [x, Nat.cast_mul]; ring
      rw [← h2]; exact div_le_div_of_nonneg_right h1 hSR.le
    have hu2_hi : x ^ 2 ≤ (u2Hi : ℝ) / (SCALE_N : ℝ) := by
      have h1 := real_le_nat_cdiv (u * u) SCALE_N hSpos
      have h2 : ((u * u : Nat) : ℝ) / (SCALE_N : ℝ) / (SCALE_N : ℝ) = x ^ 2 := by
        simp only [x, Nat.cast_mul]; ring
      rw [← h2]; exact div_le_div_of_nonneg_right h1 hSR.le
    set den := (2 * k) * (2 * k + 1)
    have hden_pos : 0 < den := by
      have : 1 ≤ 2 * k := by omega
      have : 1 ≤ 2 * k + 1 := by omega
      exact Nat.mul_pos ‹_› this
    have hdenR : (0 : ℝ) < (den : ℝ) := Nat.cast_pos.mpr hden_pos
    have hterm_rec : x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) =
        (x ^ (2 * (k - 1) + 1) / (Nat.factorial (2 * (k - 1) + 1) : ℝ)) * x ^ 2 / (den : ℝ) := by
      have hk2 : 2 * k + 1 = (2 * (k - 1) + 1) + 2 := by omega
      have hfac : (Nat.factorial (2 * k + 1) : ℝ) = (den : ℝ) * (Nat.factorial (2 * (k - 1) + 1) : ℝ) := by
        have h1 : Nat.factorial (2 * k + 1) = (2 * k + 1) * Nat.factorial (2 * k) := Nat.factorial_succ (2 * k)
        have h2 : Nat.factorial (2 * k) = (2 * k) * Nat.factorial (2 * (k - 1) + 1) := by
          have heq : 2 * k = (2 * (k - 1) + 1) + 1 := by omega
          conv_lhs => rw [heq]
          rw [Nat.factorial_succ, ← heq]
        have hnat : Nat.factorial (2 * k + 1) = den * Nat.factorial (2 * (k - 1) + 1) := by
          rw [h1, h2]; simp only [den]; ring
        exact_mod_cast hnat
      have hfac_ne : (Nat.factorial (2 * (k - 1) + 1) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _)
      rw [hfac, hk2, pow_add]; field_simp
    set tLo' := ((tLo * u2Lo) / SCALE_N) / den
    set tHi' := (((tHi * u2Hi + SCALE_N - 1) / SCALE_N) + den - 1) / den
    have htLo' : (tLo' : ℝ) / (SCALE_N : ℝ) ≤ x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) := by
      rw [hterm_rec]
      have h1 := nat_div_le_real ((tLo * u2Lo) / SCALE_N) den hden_pos
      have h2 := nat_div_le_real (tLo * u2Lo) SCALE_N hSpos
      have hmul : ((tLo : ℝ) / (SCALE_N : ℝ)) * ((u2Lo : ℝ) / (SCALE_N : ℝ)) ≤
          (x ^ (2 * (k - 1) + 1) / (Nat.factorial (2 * (k - 1) + 1) : ℝ)) * x ^ 2 :=
        mul_le_mul ht.1 hu2_lo (by positivity) (by positivity)
      have h3 : (tLo' : ℝ) / (SCALE_N : ℝ) ≤ ((tLo : ℝ) / (SCALE_N : ℝ)) * ((u2Lo : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) := by
        have h1' : (tLo' : ℝ) ≤ (((tLo * u2Lo) / SCALE_N : Nat) : ℝ) / (den : ℝ) := h1
        have h2' : (((tLo * u2Lo) / SCALE_N : Nat) : ℝ) / (den : ℝ) ≤ ((tLo * u2Lo : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) :=
          div_le_div_of_nonneg_right h2 hdenR.le
        have hdiv := div_le_div_of_nonneg_right (le_trans h1' h2') hSR.le
        have heq : ((tLo * u2Lo : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) / (SCALE_N : ℝ) =
            ((tLo : ℝ) / (SCALE_N : ℝ)) * ((u2Lo : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) := by
          push_cast; ring
        linarith
      exact le_trans h3 (div_le_div_of_nonneg_right hmul hdenR.le)
    have htHi' : x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) ≤ (tHi' : ℝ) / (SCALE_N : ℝ) := by
      rw [hterm_rec]
      have h1 := real_le_nat_cdiv ((tHi * u2Hi + SCALE_N - 1) / SCALE_N) den hden_pos
      have h2 := real_le_nat_cdiv (tHi * u2Hi) SCALE_N hSpos
      have hmul : (x ^ (2 * (k - 1) + 1) / (Nat.factorial (2 * (k - 1) + 1) : ℝ)) * x ^ 2 ≤
          ((tHi : ℝ) / (SCALE_N : ℝ)) * ((u2Hi : ℝ) / (SCALE_N : ℝ)) :=
        mul_le_mul ht.2 hu2_hi (by positivity) (by positivity)
      have h3 : ((tHi : ℝ) / (SCALE_N : ℝ)) * ((u2Hi : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) ≤ (tHi' : ℝ) / (SCALE_N : ℝ) := by
        have h2' : ((tHi * u2Hi : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) ≤ (((tHi * u2Hi + SCALE_N - 1) / SCALE_N : Nat) : ℝ) / (den : ℝ) :=
          div_le_div_of_nonneg_right h2 hdenR.le
        have hdiv := div_le_div_of_nonneg_right (le_trans h2' h1) hSR.le
        have heq : ((tHi * u2Hi : Nat) : ℝ) / (SCALE_N : ℝ) / (den : ℝ) / (SCALE_N : ℝ) =
            ((tHi : ℝ) / (SCALE_N : ℝ)) * ((u2Hi : ℝ) / (SCALE_N : ℝ)) / (den : ℝ) := by
          push_cast; ring
        linarith
      exact le_trans (div_le_div_of_nonneg_right hmul hdenR.le) h3
    have hsucc : sinTaylor (k + 1) x = sinTaylor k x + (-1 : ℝ) ^ k * x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) := by
      unfold sinTaylor; rw [Finset.sum_range_succ]
    have hidx : k + (r + 1) = (k + 1) + r := by omega
    rw [hidx]
    have htLo'_e : ((tLo * u2Lo / SCALE_N / ((2 * k) * (2 * k + 1)) : Nat) : ℝ) / (SCALE_N : ℝ) ≤ x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) := htLo'
    have htHi'_e : x ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) ≤ ((((tHi * u2Hi + SCALE_N - 1) / SCALE_N + (2 * k) * (2 * k + 1) - 1) / ((2 * k) * (2 * k + 1)) : Nat) : ℝ) / (SCALE_N : ℝ) := htHi'
    cases isLo
    · simp only [Bool.false_eq_true, ↓reduceIte, sinNatLoop] at hacc ⊢
      apply ih (k + 1) tLo' tHi' _ (by omega) (by simpa [Nat.add_sub_cancel] using And.intro htLo' htHi')
      rw [hsucc]
      by_cases hodd : k % 2 = 1
      · have hpow : (-1 : ℝ) ^ k = -1 := by
          have : k = 2 * (k / 2) + 1 := by omega
          rw [this, pow_add, pow_mul]; norm_num
        simp only [Bool.false_eq_true, hodd, beq_self_eq_true, ↓reduceIte, Int.cast_sub, Int.ofNat_eq_natCast, Int.cast_natCast, sub_div]
        rw [hpow, neg_one_mul, neg_div]; linarith [htLo'_e]
      · have hev : k % 2 = 0 := by omega
        have hpow : (-1 : ℝ) ^ k = 1 := by
          have : k = 2 * (k / 2) := by omega
          rw [this, pow_mul]; norm_num
        have hne : (k % 2 == 1) = false := by simp [hev]
        simp only [hne, Bool.false_eq_true, ↓reduceIte, Int.cast_add, Int.ofNat_eq_natCast, Int.cast_natCast, add_div]
        rw [hpow, one_mul]; linarith [htHi'_e]
    · simp only [↓reduceIte, sinNatLoop] at hacc ⊢
      apply ih (k + 1) tLo' tHi' _ (by omega) (by simpa [Nat.add_sub_cancel] using And.intro htLo' htHi')
      rw [hsucc]
      by_cases hodd : k % 2 = 1
      · have hpow : (-1 : ℝ) ^ k = -1 := by
          have : k = 2 * (k / 2) + 1 := by omega
          rw [this, pow_add, pow_mul]; norm_num
        simp only [hodd, beq_self_eq_true, ↓reduceIte, Int.cast_sub, Int.ofNat_eq_natCast, Int.cast_natCast, sub_div]
        rw [hpow, neg_one_mul, neg_div]; linarith [htHi'_e]
      · have hev : k % 2 = 0 := by omega
        have hpow : (-1 : ℝ) ^ k = 1 := by
          have : k = 2 * (k / 2) := by omega
          rw [this, pow_mul]; norm_num
        have hne : (k % 2 == 1) = false := by simp [hev]
        simp only [hne, Bool.false_eq_true, ↓reduceIte, Int.cast_add, Int.ofNat_eq_natCast, Int.cast_natCast, add_div]
        rw [hpow, one_mul]; linarith [htLo'_e]

theorem cosNatLo_le_cos (u : Nat) : (cosNatLo u : ℝ) / (SCALE_N : ℝ) ≤ Real.cos ((u : ℝ) / (SCALE_N : ℝ)) := by
  have h1 := cosNatLoop_sound u true 7 1 SCALE_N SCALE_N (Int.ofNat SCALE_N) le_rfl
    (by simp [div_self scale_pos.ne']) (by simp [cosTaylor, div_self scale_pos.ne'])
  have h2 := (trig_taylor_alternating 3).2.2.1 ((u : ℝ) / (SCALE_N : ℝ)) (by positivity)
  exact le_trans h1 h2

theorem cos_le_cosNatHi (u : Nat) : Real.cos ((u : ℝ) / (SCALE_N : ℝ)) ≤ (cosNatHi u : ℝ) / (SCALE_N : ℝ) := by
  have h1 := cosNatLoop_sound u false 8 1 SCALE_N SCALE_N (Int.ofNat SCALE_N) le_rfl
    (by simp [div_self scale_pos.ne']) (by simp [cosTaylor, div_self scale_pos.ne'])
  have h2 := (trig_taylor_alternating 4).1 ((u : ℝ) / (SCALE_N : ℝ)) (by positivity)
  exact le_trans h2 h1

theorem sinNatLo_le_sin (u : Nat) : (sinNatLo u : ℝ) / (SCALE_N : ℝ) ≤ Real.sin ((u : ℝ) / (SCALE_N : ℝ)) := by
  have h1 := sinNatLoop_sound u true 7 1 u u (Int.ofNat u) le_rfl
    (by simp) (by simp [sinTaylor])
  have h2 := (trig_taylor_alternating 3).2.2.2 ((u : ℝ) / (SCALE_N : ℝ)) (by positivity)
  exact le_trans h1 h2

theorem sin_le_sinNatHi (u : Nat) : Real.sin ((u : ℝ) / (SCALE_N : ℝ)) ≤ (sinNatHi u : ℝ) / (SCALE_N : ℝ) := by
  have h1 := sinNatLoop_sound u false 8 1 u u (Int.ofNat u) le_rfl
    (by simp) (by simp [sinTaylor])
  have h2 := (trig_taylor_alternating 4).2.1 ((u : ℝ) / (SCALE_N : ℝ)) (by positivity)
  exact le_trans h2 h1

/-! ### Part 5A: Point-Integer Cholesky-Residual Diagonal Dominance Soundness -/

/-- Elementary Gershgorin SOS inequality: any symmetric diagonally dominant matrix is PSD! -/
theorem gershgorin_dd_nonneg (Δ : Fin 8 → Fin 8 → ℝ)
    (hsym : ∀ i j, Δ i j = Δ j i)
    (hdd : ∀ i, ∑ j ∈ Finset.univ.erase i, |Δ i j| ≤ Δ i i)
    (u : Fin 8 → ℝ) :
    0 ≤ ∑ i : Fin 8, ∑ j : Fin 8, Δ i j * u i * u j := by
  have hsplit : (∑ i : Fin 8, ∑ j : Fin 8, Δ i j * u i * u j) =
      (∑ i : Fin 8, Δ i i * u i ^ 2) +
      (∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, Δ i j * u i * u j) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    ring
  have hoff : ∀ i j : Fin 8, -(|Δ i j| * (u i ^ 2 + u j ^ 2) / 2) ≤ Δ i j * u i * u j := by
    intro i j
    have h1 : 0 ≤ |Δ i j| * (|u i| - |u j|) ^ 2 := by positivity
    have h2 : |Δ i j| * |u i| * |u j| ≥ -(Δ i j * u i * u j) := by
      have habs : |Δ i j * u i * u j| = |Δ i j| * |u i| * |u j| := by rw [abs_mul, abs_mul]
      linarith [neg_abs_le (Δ i j * u i * u j)]
    have hsq1 : |u i| ^ 2 = u i ^ 2 := sq_abs _
    have hsq2 : |u j| ^ 2 = u j ^ 2 := sq_abs _
    have hexp : |Δ i j| * (|u i| - |u j|) ^ 2 = |Δ i j| * u i ^ 2 + |Δ i j| * u j ^ 2 - 2 * (|Δ i j| * |u i| * |u j|) := by
      rw [sub_sq, hsq1, hsq2]; ring
    linarith
  have hoff_sum :
      -(∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, |Δ i j| * (u i ^ 2 + u j ^ 2) / 2) ≤
      ∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, Δ i j * u i * u j := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun j _ => hoff i j
  have hsym_sum :
      (∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, |Δ i j| * (u i ^ 2 + u j ^ 2) / 2) =
      ∑ i : Fin 8, (∑ j ∈ Finset.univ.erase i, |Δ i j|) * u i ^ 2 := by
    have hsp : ∀ i j : Fin 8, |Δ i j| * (u i ^ 2 + u j ^ 2) / 2 =
        (|Δ i j| * u i ^ 2) / 2 + (|Δ i j| * u j ^ 2) / 2 := by intros; ring
    simp_rw [hsp, Finset.sum_add_distrib]
    have hswap : (∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, (|Δ i j| * u j ^ 2) / 2) =
        ∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, (|Δ i j| * u i ^ 2) / 2 := by
      have hite : ∀ f : Fin 8 → Fin 8 → ℝ,
          (∑ i : Fin 8, ∑ j ∈ Finset.univ.erase i, f i j) =
          ∑ i : Fin 8, ∑ j : Fin 8, if j = i then 0 else f i j := by
        intro f; refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        simp only [↓reduceIte, zero_add]
        refine Finset.sum_congr rfl fun j hj => by simp [(Finset.mem_erase.mp hj).1]
      rw [hite, hite, Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      by_cases h : i = j
      · subst h; simp
      · have h' : j ≠ i := Ne.symm h
        simp [h, h', hsym j i]
    rw [hswap, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hdiag : 0 ≤ ∑ i : Fin 8, (Δ i i - ∑ j ∈ Finset.univ.erase i, |Δ i j|) * u i ^ 2 :=
    Finset.sum_nonneg fun i _ => mul_nonneg (sub_nonneg.mpr (hdd i)) (sq_nonneg _)
  have hcomb : (∑ i : Fin 8, Δ i i * u i ^ 2) -
      (∑ i : Fin 8, (∑ j ∈ Finset.univ.erase i, |Δ i j|) * u i ^ 2) =
      ∑ i : Fin 8, (Δ i i - ∑ j ∈ Finset.univ.erase i, |Δ i j|) * u i ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- Cholesky-Residual Diagonal Dominance Theorem (ZERO division, 100% SOS!):
    If `A - R^T R` is diagonally dominant, then `A` is positive semidefinite! -/
theorem cholesky_residual_dd_nonneg (A R : Fin 8 → Fin 8 → Int)
    (hsym : ∀ i j, A i j = A j i)
    (hdd : ∀ i,
      (∑ j ∈ Finset.univ.erase i, Int.ofNat (Int.natAbs (A i j - ∑ k : Fin 8, R k i * R k j))) ≤
      A i i - ∑ k : Fin 8, R k i * R k i)
    (u : Fin 8 → ℝ) :
    0 ≤ ∑ i : Fin 8, ∑ j : Fin 8, (A i j : ℝ) * u i * u j := by
  let Δ : Fin 8 → Fin 8 → ℝ := fun i j => ((A i j - ∑ k : Fin 8, R k i * R k j : Int) : ℝ)
  have hΔ_sym : ∀ i j, Δ i j = Δ j i := by
    intro i j
    simp only [Δ, hsym i j]
    congr 1; congr 1
    refine Finset.sum_congr rfl fun k _ => mul_comm _ _
  have hΔ_dd : ∀ i, ∑ j ∈ Finset.univ.erase i, |Δ i j| ≤ Δ i i := by
    intro i
    have h1 := hdd i
    have hcast : ((∑ j ∈ Finset.univ.erase i, Int.ofNat (Int.natAbs (A i j - ∑ k : Fin 8, R k i * R k j)) : Int) : ℝ) ≤
        ((A i i - ∑ k : Fin 8, R k i * R k i : Int) : ℝ) := by exact_mod_cast h1
    have habs : ∀ j, |(Δ i j)| = ((Int.ofNat (Int.natAbs (A i j - ∑ k : Fin 8, R k i * R k j)) : Int) : ℝ) := by
      intro j
      dsimp only [Δ]
      rw [← Int.cast_abs, Int.abs_eq_natAbs, Int.ofNat_eq_natCast]
    simp_rw [habs]
    simpa only [Int.cast_sum] using hcast
  have hgersh := gershgorin_dd_nonneg Δ hΔ_sym hΔ_dd u
  have hsos : 0 ≤ ∑ k : Fin 8, (∑ i : Fin 8, (R k i : ℝ) * u i) ^ 2 :=
    Finset.sum_nonneg fun k _ => sq_nonneg _
  have hdecomp : (∑ i : Fin 8, ∑ j : Fin 8, (A i j : ℝ) * u i * u j) =
      (∑ k : Fin 8, (∑ i : Fin 8, (R k i : ℝ) * u i) ^ 2) +
      (∑ i : Fin 8, ∑ j : Fin 8, Δ i j * u i * u j) := by
    have hRTR : (∑ k : Fin 8, (∑ i : Fin 8, (R k i : ℝ) * u i) ^ 2) =
        ∑ i : Fin 8, ∑ j : Fin 8, ((∑ k : Fin 8, R k i * R k j : Int) : ℝ) * u i * u j := by
      have hexp : ∀ k : Fin 8, (∑ i : Fin 8, (R k i : ℝ) * u i) ^ 2 =
          ∑ i : Fin 8, ∑ j : Fin 8, ((R k i * R k j : Int) : ℝ) * u i * u j := fun k => by
        rw [sq, sum_mul_sum_eq]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by push_cast; ring
      simp_rw [hexp]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Int.cast_sum, Finset.sum_mul]
    rw [hRTR, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Δ, Int.cast_sub]; ring
  linarith

/-! ### Part 5B: Lemma 3.4 — Soundness of Outward-Rounded Dyadic `LDL^T` (Arbitrary Dimension `n`) -/

/-- Outward-rounded dyadic interval `[lo / scale, hi / scale]`. -/
structure DyadIv where
  lo : Int
  hi : Int
  deriving DecidableEq, Inhabited

def InDyadIv (scale : ℝ) (iv : DyadIv) (x : ℝ) : Prop :=
  (iv.lo : ℝ) / scale ≤ x ∧ x ≤ (iv.hi : ℝ) / scale

def dyadSub (a b : DyadIv) : DyadIv := ⟨a.lo - b.hi, a.hi - b.lo⟩

def dyadMul (scaleN : Nat) (a b : DyadIv) : DyadIv :=
  let p1 := a.lo * b.lo; let p2 := a.lo * b.hi
  let p3 := a.hi * b.lo; let p4 := a.hi * b.hi
  let mn := min (min p1 p2) (min p3 p4)
  let mx := max (max p1 p2) (max p3 p4)
  ⟨Int.ediv mn (Int.ofNat scaleN), -(Int.ediv (-mx) (Int.ofNat scaleN))⟩

def dyadDivPos (scaleN : Nat) (a b : DyadIv) : DyadIv :=
  let lo := if a.lo ≥ 0 then Int.ediv (a.lo * Int.ofNat scaleN) b.hi else Int.ediv (a.lo * Int.ofNat scaleN) b.lo
  let hi := if a.hi ≥ 0 then -(Int.ediv (-(a.hi * Int.ofNat scaleN)) b.lo) else -(Int.ediv (-(a.hi * Int.ofNat scaleN)) b.hi)
  ⟨lo, hi⟩

lemma dyadSub_sound {s : ℝ} (_hs : 0 < s) {a b : DyadIv} {x y : ℝ}
    (hx : InDyadIv s a x) (hy : InDyadIv s b y) :
    InDyadIv s (dyadSub a b) (x - y) := by
  constructor <;> simp only [dyadSub, Int.cast_sub, sub_div] <;> linarith [hx.1, hx.2, hy.1, hy.2]

lemma prod_mem_corners {a1 a2 b1 b2 x y : ℝ}
    (ha1 : a1 ≤ x) (ha2 : x ≤ a2) (hb1 : b1 ≤ y) (hb2 : y ≤ b2) :
    min (min (a1 * b1) (a1 * b2)) (min (a2 * b1) (a2 * b2)) ≤ x * y ∧
    x * y ≤ max (max (a1 * b1) (a1 * b2)) (max (a2 * b1) (a2 * b2)) := by
  have hx_lo : min (a1 * y) (a2 * y) ≤ x * y := by
    by_cases hy : 0 ≤ y
    · exact le_trans (min_le_left _ _) (by nlinarith)
    · exact le_trans (min_le_right _ _) (by nlinarith)
  have hx_hi : x * y ≤ max (a1 * y) (a2 * y) := by
    by_cases hy : 0 ≤ y
    · exact le_trans (by nlinarith) (le_max_right _ _)
    · exact le_trans (by nlinarith) (le_max_left _ _)
  have ha1_lo : min (a1 * b1) (a1 * b2) ≤ a1 * y := by
    by_cases ha : 0 ≤ a1
    · exact le_trans (min_le_left _ _) (by nlinarith)
    · exact le_trans (min_le_right _ _) (by nlinarith)
  have ha1_hi : a1 * y ≤ max (a1 * b1) (a1 * b2) := by
    by_cases ha : 0 ≤ a1
    · exact le_trans (by nlinarith) (le_max_right _ _)
    · exact le_trans (by nlinarith) (le_max_left _ _)
  have ha2_lo : min (a2 * b1) (a2 * b2) ≤ a2 * y := by
    by_cases ha : 0 ≤ a2
    · exact le_trans (min_le_left _ _) (by nlinarith)
    · exact le_trans (min_le_right _ _) (by nlinarith)
  have ha2_hi : a2 * y ≤ max (a2 * b1) (a2 * b2) := by
    by_cases ha : 0 ≤ a2
    · exact le_trans (by nlinarith) (le_max_right _ _)
    · exact le_trans (by nlinarith) (le_max_left _ _)
  constructor
  · exact le_trans (min_le_min ha1_lo ha2_lo) hx_lo
  · exact le_trans hx_hi (max_le_max ha1_hi ha2_hi)

lemma dyadMul_sound {sN : Nat} (hsN : 0 < sN) {a b : DyadIv} {x y : ℝ}
    (hx : InDyadIv (sN : ℝ) a x) (hy : InDyadIv (sN : ℝ) b y) :
    InDyadIv (sN : ℝ) (dyadMul sN a b) (x * y) := by
  have hs : (0 : ℝ) < (sN : ℝ) := Nat.cast_pos.mpr hsN
  have ha1 : (a.lo : ℝ) ≤ x * (sN : ℝ) := (div_le_iff₀ hs).mp hx.1
  have ha2 : x * (sN : ℝ) ≤ (a.hi : ℝ) := (le_div_iff₀ hs).mp hx.2
  have hb1 : (b.lo : ℝ) ≤ y * (sN : ℝ) := (div_le_iff₀ hs).mp hy.1
  have hb2 : y * (sN : ℝ) ≤ (b.hi : ℝ) := (le_div_iff₀ hs).mp hy.2
  rcases prod_mem_corners ha1 ha2 hb1 hb2 with ⟨hlo, hhi⟩
  set mn : Int := min (min (a.lo * b.lo) (a.lo * b.hi)) (min (a.hi * b.lo) (a.hi * b.hi))
  set mx : Int := max (max (a.lo * b.lo) (a.lo * b.hi)) (max (a.hi * b.lo) (a.hi * b.hi))
  have hmn_cast : (mn : ℝ) = min (min ((a.lo : ℝ) * (b.lo : ℝ)) ((a.lo : ℝ) * (b.hi : ℝ)))
                                 (min ((a.hi : ℝ) * (b.lo : ℝ)) ((a.hi : ℝ) * (b.hi : ℝ))) := by
    simp only [mn, Int.cast_min, Int.cast_mul]
  have hmx_cast : (mx : ℝ) = max (max ((a.lo : ℝ) * (b.lo : ℝ)) ((a.lo : ℝ) * (b.hi : ℝ)))
                                 (max ((a.hi : ℝ) * (b.lo : ℝ)) ((a.hi : ℝ) * (b.hi : ℝ))) := by
    simp only [mx, Int.cast_max, Int.cast_mul]
  have hxy_s2 : (x * (sN : ℝ)) * (y * (sN : ℝ)) = (x * y) * ((sN : ℝ) * (sN : ℝ)) := by ring
  constructor
  · simp only [dyadMul]
    have h1 := int_fdiv_le_real mn sN hsN
    have h2 : ((Int.ediv mn (Int.ofNat sN) : Int) : ℝ) / (sN : ℝ) ≤ (mn : ℝ) / ((sN : ℝ) * (sN : ℝ)) := by
      rw [← div_div]; exact div_le_div_of_nonneg_right h1 hs.le
    have h3 : (mn : ℝ) / ((sN : ℝ) * (sN : ℝ)) ≤ x * y := by
      rw [div_le_iff₀ (mul_pos hs hs), ← hxy_s2, hmn_cast]; exact hlo
    exact le_trans h2 h3
  · simp only [dyadMul]
    have h1 := real_le_int_cdiv mx sN hsN
    have h2 : (mx : ℝ) / ((sN : ℝ) * (sN : ℝ)) ≤ ((-(Int.ediv (-mx) (Int.ofNat sN)) : Int) : ℝ) / (sN : ℝ) := by
      rw [← div_div]; exact div_le_div_of_nonneg_right h1 hs.le
    have h3 : x * y ≤ (mx : ℝ) / ((sN : ℝ) * (sN : ℝ)) := by
      rw [le_div_iff₀ (mul_pos hs hs), ← hxy_s2, hmx_cast]; exact hhi
    exact le_trans h3 h2

lemma int_ediv_pos_le_real (a b : Int) (hb : 0 < b) :
    ((Int.ediv a b : Int) : ℝ) ≤ (a : ℝ) / (b : ℝ) := by
  have hb' : (0 : ℝ) < (b : ℝ) := Int.cast_pos.mpr hb
  rw [le_div_iff₀ hb']
  have h : Int.ediv a b * b ≤ a := Int.ediv_mul_le a (by omega : b ≠ 0)
  exact_mod_cast h

lemma real_le_int_cdiv_pos (a b : Int) (hb : 0 < b) :
    (a : ℝ) / (b : ℝ) ≤ ((-(Int.ediv (-a) b) : Int) : ℝ) := by
  have h := int_ediv_pos_le_real (-a) b hb
  push_cast at h ⊢
  rw [neg_div] at h
  linarith

lemma dyadDivPos_sound {sN : Nat} (hsN : 0 < sN) {a b : DyadIv} {x y : ℝ}
    (hx : InDyadIv (sN : ℝ) a x) (hy : InDyadIv (sN : ℝ) b y) (hbpos : 0 < b.lo) :
    InDyadIv (sN : ℝ) (dyadDivPos sN a b) (x / y) := by
  have hs : (0 : ℝ) < (sN : ℝ) := Nat.cast_pos.mpr hsN
  have hblo_pos : (0 : ℝ) < (b.lo : ℝ) := Int.cast_pos.mpr hbpos
  have hy_pos : 0 < y := lt_of_lt_of_le (div_pos hblo_pos hs) hy.1
  have hb_le : b.lo ≤ b.hi := by
    have : (b.lo : ℝ) / (sN : ℝ) ≤ (b.hi : ℝ) / (sN : ℝ) := le_trans hy.1 hy.2
    have : (b.lo : ℝ) ≤ (b.hi : ℝ) := (div_le_div_iff_of_pos_right hs).mp this
    exact_mod_cast this
  have hbhi_pos : 0 < b.hi := lt_of_lt_of_le hbpos hb_le
  have hbhi_R : (0 : ℝ) < (b.hi : ℝ) := Int.cast_pos.mpr hbhi_pos
  have ha1 : (a.lo : ℝ) ≤ x * (sN : ℝ) := (div_le_iff₀ hs).mp hx.1
  have ha2 : x * (sN : ℝ) ≤ (a.hi : ℝ) := (le_div_iff₀ hs).mp hx.2
  have hb1 : (b.lo : ℝ) ≤ y * (sN : ℝ) := (div_le_iff₀ hs).mp hy.1
  have hb2 : y * (sN : ℝ) ≤ (b.hi : ℝ) := (le_div_iff₀ hs).mp hy.2
  have hys_pos : 0 < y * (sN : ℝ) := mul_pos hy_pos hs
  constructor
  · simp only [dyadDivPos]
    split_ifs with ha0
    · have h1 := int_ediv_pos_le_real (a.lo * Int.ofNat sN) b.hi hbhi_pos
      have h2 : ((Int.ediv (a.lo * Int.ofNat sN) b.hi : Int) : ℝ) / (sN : ℝ) ≤ (a.lo : ℝ) / (b.hi : ℝ) := by
        have h1' : ((Int.ediv (a.lo * Int.ofNat sN) b.hi : Int) : ℝ) ≤ (a.lo : ℝ) * (sN : ℝ) / (b.hi : ℝ) := by
          simpa using h1
        have := div_le_div_of_nonneg_right h1' hs.le
        have heq : (a.lo : ℝ) * (sN : ℝ) / (b.hi : ℝ) / (sN : ℝ) = (a.lo : ℝ) / (b.hi : ℝ) := by field_simp
        linarith
      have h3 : (a.lo : ℝ) / (b.hi : ℝ) ≤ x / y := by
        rw [div_le_div_iff₀ hbhi_R hy_pos]
        have ha0R : (0 : ℝ) ≤ (a.lo : ℝ) := by exact_mod_cast ha0
        have : (a.lo : ℝ) * (y * (sN : ℝ)) ≤ (x * (sN : ℝ)) * (b.hi : ℝ) := by nlinarith
        nlinarith
      exact le_trans h2 h3
    · have h1 := int_ediv_pos_le_real (a.lo * Int.ofNat sN) b.lo hbpos
      have h2 : ((Int.ediv (a.lo * Int.ofNat sN) b.lo : Int) : ℝ) / (sN : ℝ) ≤ (a.lo : ℝ) / (b.lo : ℝ) := by
        have h1' : ((Int.ediv (a.lo * Int.ofNat sN) b.lo : Int) : ℝ) ≤ (a.lo : ℝ) * (sN : ℝ) / (b.lo : ℝ) := by
          simpa using h1
        have := div_le_div_of_nonneg_right h1' hs.le
        have heq : (a.lo : ℝ) * (sN : ℝ) / (b.lo : ℝ) / (sN : ℝ) = (a.lo : ℝ) / (b.lo : ℝ) := by field_simp
        linarith
      have h3 : (a.lo : ℝ) / (b.lo : ℝ) ≤ x / y := by
        rw [div_le_div_iff₀ hblo_pos hy_pos]
        have ha0R : (a.lo : ℝ) ≤ 0 := by
          have : a.lo ≤ 0 := by omega
          exact_mod_cast this
        have : (a.lo : ℝ) * (y * (sN : ℝ)) ≤ (x * (sN : ℝ)) * (b.lo : ℝ) := by nlinarith
        nlinarith
      exact le_trans h2 h3
  · simp only [dyadDivPos]
    split_ifs with ha0
    · have h1 := real_le_int_cdiv_pos (a.hi * Int.ofNat sN) b.lo hbpos
      have h2 : (a.hi : ℝ) / (b.lo : ℝ) ≤ ((-(Int.ediv (-(a.hi * Int.ofNat sN)) b.lo) : Int) : ℝ) / (sN : ℝ) := by
        have h1' : (a.hi : ℝ) * (sN : ℝ) / (b.lo : ℝ) ≤ ((-(Int.ediv (-(a.hi * Int.ofNat sN)) b.lo) : Int) : ℝ) := by
          simpa using h1
        have := div_le_div_of_nonneg_right h1' hs.le
        have heq : (a.hi : ℝ) * (sN : ℝ) / (b.lo : ℝ) / (sN : ℝ) = (a.hi : ℝ) / (b.lo : ℝ) := by field_simp
        linarith
      have h3 : x / y ≤ (a.hi : ℝ) / (b.lo : ℝ) := by
        rw [div_le_div_iff₀ hy_pos hblo_pos]
        have ha0R : (0 : ℝ) ≤ (a.hi : ℝ) := by exact_mod_cast ha0
        have : (x * (sN : ℝ)) * (b.lo : ℝ) ≤ (a.hi : ℝ) * (y * (sN : ℝ)) := by nlinarith
        nlinarith
      exact le_trans h3 h2
    · have h1 := real_le_int_cdiv_pos (a.hi * Int.ofNat sN) b.hi hbhi_pos
      have h2 : (a.hi : ℝ) / (b.hi : ℝ) ≤ ((-(Int.ediv (-(a.hi * Int.ofNat sN)) b.hi) : Int) : ℝ) / (sN : ℝ) := by
        have h1' : (a.hi : ℝ) * (sN : ℝ) / (b.hi : ℝ) ≤ ((-(Int.ediv (-(a.hi * Int.ofNat sN)) b.hi) : Int) : ℝ) := by
          simpa using h1
        have := div_le_div_of_nonneg_right h1' hs.le
        have heq : (a.hi : ℝ) * (sN : ℝ) / (b.hi : ℝ) / (sN : ℝ) = (a.hi : ℝ) / (b.hi : ℝ) := by field_simp
        linarith
      have h3 : x / y ≤ (a.hi : ℝ) / (b.hi : ℝ) := by
        rw [div_le_div_iff₀ hy_pos hbhi_R]
        have ha0R : (a.hi : ℝ) ≤ 0 := by
          have : a.hi ≤ 0 := by omega
          exact_mod_cast this
        have : (x * (sN : ℝ)) * (b.hi : ℝ) ≤ (a.hi : ℝ) * (y * (sN : ℝ)) := by nlinarith
        nlinarith
      exact le_trans h3 h2

/-- Structural recursive outward-rounded dyadic `LDL^T` (retained general lemma; unused by the `mu = 1000` checker, which uses Part 5A's `checkSym8DD`). -/
def ldltSchurCheck (scaleN : Nat) : ∀ {n : Nat}, (Fin n → Fin n → DyadIv) → Bool
  | 0, _ => true
  | _ + 1, B =>
    let d := B 0 0
    if d.lo ≤ 0 then false
    else
      ldltSchurCheck scaleN (fun i j =>
        let w_i := B i.succ 0
        let l_i := dyadDivPos scaleN w_i d
        let w_j := B j.succ 0
        dyadSub (B i.succ j.succ) (dyadMul scaleN l_i w_j))

/-- Lemma 3.4 (Kernel-Verified Soundness of Outward-Rounded Dyadic `LDL^T` for ANY dimension `n`):
    If all Schur pivots satisfy `D_i.lo > 0`, then EVERY real symmetric matrix `B` in `B_iv` is strictly PD! -/
theorem ldlt_outward_sound (scaleN : Nat) (hsN : 0 < scaleN) :
    ∀ {n : Nat} (B_iv : Fin n → Fin n → DyadIv) (B : Fin n → Fin n → ℝ),
      (∀ i j, InDyadIv (scaleN : ℝ) (B_iv i j) (B i j)) →
      (∀ i j, B i j = B j i) →
      ldltSchurCheck scaleN B_iv = true →
      ∀ u : Fin n → ℝ, u ≠ 0 → 0 < ∑ i : Fin n, ∑ j : Fin n, B i j * u i * u j := by
  intro n
  induction n with
  | zero =>
    intro _ _ _ _ _ u hu
    exact absurd (funext fun i => Fin.elim0 i) hu
  | succ n ih =>
    intro B_iv B hmem hsym hchk u hu
    unfold ldltSchurCheck at hchk
    by_cases hd0 : (B_iv 0 0).lo ≤ 0
    · simp [hd0] at hchk
    · simp only [hd0, ↓reduceIte] at hchk
      have hd_pos_int : 0 < (B_iv 0 0).lo := by omega
      have hs : (0 : ℝ) < (scaleN : ℝ) := Nat.cast_pos.mpr hsN
      have hd_pos : 0 < B 0 0 :=
        lt_of_lt_of_le (div_pos (Int.cast_pos.mpr hd_pos_int) hs) (hmem 0 0).1
      let S_real : Fin n → Fin n → ℝ := fun i j =>
        B i.succ j.succ - (B i.succ 0 / B 0 0) * B j.succ 0
      have hS_mem : ∀ i j, InDyadIv (scaleN : ℝ)
          (dyadSub (B_iv i.succ j.succ) (dyadMul scaleN (dyadDivPos scaleN (B_iv i.succ 0) (B_iv 0 0)) (B_iv j.succ 0)))
          (S_real i j) := fun i j =>
        dyadSub_sound hs (hmem i.succ j.succ)
          (dyadMul_sound hsN (dyadDivPos_sound hsN (hmem i.succ 0) (hmem 0 0) hd_pos_int) (hmem j.succ 0))
      have hS_sym : ∀ i j, S_real i j = S_real j i := fun i j => by
        simp only [S_real, hsym i.succ j.succ]; ring
      let v : Fin n → ℝ := fun i => u i.succ
      -- Exact Schur-complement quadratic form identity:
      --   u^T B u = B_{00} (u_0 + (1/B_{00}) ∑_i B_{i+1,0} v_i)^2 + v^T S_real v
      have hschur : (∑ i : Fin (n + 1), ∑ j : Fin (n + 1), B i j * u i * u j) =
          B 0 0 * (u 0 + (∑ i : Fin n, B i.succ 0 * v i) / B 0 0) ^ 2 +
          ∑ i : Fin n, ∑ j : Fin n, S_real i j * v i * v j := by
        rw [Fin.sum_univ_succ]
        simp_rw [Fin.sum_univ_succ]
        have hcross : (∑ j : Fin n, B 0 j.succ * u 0 * v j) = ∑ i : Fin n, B i.succ 0 * v i * u 0 := by
          refine Finset.sum_congr rfl fun i _ => by rw [hsym 0 i.succ]; ring
        have hSexp : (∑ i : Fin n, ∑ j : Fin n, S_real i j * v i * v j) =
            (∑ i : Fin n, ∑ j : Fin n, B i.succ j.succ * v i * v j) -
            (∑ i : Fin n, B i.succ 0 * v i) ^ 2 / B 0 0 := by
          have h1 : ∀ i j : Fin n, S_real i j * v i * v j =
              B i.succ j.succ * v i * v j - (B i.succ 0 * v i) * (B j.succ 0 * v j) / B 0 0 := fun i j => by
            simp only [S_real]; ring
          simp_rw [h1, Finset.sum_sub_distrib, ← Finset.sum_div]
          congr 1
          have hsq : (∑ i : Fin n, ∑ j : Fin n, (B i.succ 0 * v i) * (B j.succ 0 * v j)) =
              (∑ i : Fin n, B i.succ 0 * v i) ^ 2 := by
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
          rw [hsq]
        have hrow0 : (∑ i : Fin n, (B i.succ 0 * v i * u 0 + ∑ j : Fin n, B i.succ j.succ * v i * v j)) =
            (∑ i : Fin n, B i.succ 0 * v i * u 0) + (∑ i : Fin n, ∑ j : Fin n, B i.succ j.succ * v i * v j) :=
          Finset.sum_add_distrib
        have hpull : (∑ i : Fin n, B i.succ 0 * v i * u 0) = (∑ i : Fin n, B i.succ 0 * v i) * u 0 :=
          (Finset.sum_mul _ _ _).symm
        rw [hrow0, hcross, hpull, hSexp]
        have hd_ne : B 0 0 ≠ 0 := hd_pos.ne'
        field_simp
        ring
      rw [hschur]
      by_cases hv : v = 0
      · have hu0 : u 0 ≠ 0 := by
          intro h0
          apply hu
          funext i
          refine Fin.cases h0 (fun j => ?_) i
          exact congrFun hv j
        have hS0 : (∑ i : Fin n, ∑ j : Fin n, S_real i j * v i * v j) = 0 := by
          simp [hv]
        have hvsum : (∑ i : Fin n, B i.succ 0 * v i) = 0 := by simp [hv]
        rw [hS0, hvsum, zero_div, add_zero, add_zero]
        exact mul_pos hd_pos (sq_pos_of_ne_zero hu0)
      · have hSpos := ih _ S_real hS_mem hS_sym hchk v hv
        have h1nn : 0 ≤ B 0 0 * (u 0 + (∑ i : Fin n, B i.succ 0 * v i) / B 0 0) ^ 2 := by positivity
        linarith

/-! ### Part 4C: Quadrant-Reduced `f_fp_iv_nat` & Point-Integer Simplex Soundness -/

lemma cos_antitoneOn_zero_pi_div_two : AntitoneOn Real.cos (Set.Icc 0 (Real.pi / 2)) :=
  antitoneOn_of_deriv_nonpos (convex_Icc _ _)
    (fun x _ => (Real.hasDerivAt_cos x).continuousAt.continuousWithinAt)
    (fun x _ => (Real.hasDerivAt_cos x).differentiableAt.differentiableWithinAt)
    (fun x hx => by
      rw [(Real.hasDerivAt_cos x).deriv]
      have hmem := interior_subset hx
      have hsin : 0 ≤ Real.sin x := Real.sin_nonneg_of_nonneg_of_le_pi hmem.1 (by linarith [hmem.2, Real.pi_pos])
      linarith)

lemma sin_monotoneOn_zero_pi_div_two : MonotoneOn Real.sin (Set.Icc 0 (Real.pi / 2)) :=
  monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    (fun x _ => (Real.hasDerivAt_sin x).continuousAt.continuousWithinAt)
    (fun x _ => (Real.hasDerivAt_sin x).differentiableAt.differentiableWithinAt)
    (fun x hx => by
      rw [(Real.hasDerivAt_sin x).deriv]
      have hmem := interior_subset hx
      exact Real.cos_nonneg_of_mem_Icc ⟨by linarith [hmem.1, Real.pi_pos], hmem.2⟩)

def cosSinQuad (D_T yNum : Nat) : DyadIv × DyadIv :=
  let uLo := (2 * PI_LO_N * yNum) / D_T
  let uHi := (2 * PI_HI_N * yNum + D_T - 1) / D_T
  let rcLo := max (-SCALE) (cosNatLo uHi)
  let rcHi := min SCALE (cosNatHi uLo)
  let rsLo := max 0 (sinNatLo uLo)
  let rsHi := min SCALE (sinNatHi uHi)
  (⟨rcLo, rcHi⟩, ⟨rsLo, rsHi⟩)

/-- Quadrant-reduced 38-bit outward-rounded `(cos(2πt), sin(2πt))` for `t = t_num / D_T ∈ [0, 1]`. -/
def cosSin2PiNat (D_T t_num : Nat) : DyadIv × DyadIv :=
  let q1 := D_T / 4
  let q2 := D_T / 2
  let q3 := 3 * q1
  if t_num == 0 || t_num == D_T then (⟨SCALE, SCALE⟩, ⟨0, 0⟩)
  else if t_num == q1 then (⟨0, 0⟩, ⟨SCALE, SCALE⟩)
  else if t_num == q2 then (⟨-SCALE, -SCALE⟩, ⟨0, 0⟩)
  else if t_num == q3 then (⟨0, 0⟩, ⟨-SCALE, -SCALE⟩)
  else
    let (yNum, cs, ss) : Nat × Bool × Bool :=
      if t_num < q1 then (t_num, true, true)
      else if t_num < q2 then (q2 - t_num, false, true)
      else if t_num < q3 then (t_num - q2, false, false)
      else (D_T - t_num, true, false)
    let (rc, rs) := cosSinQuad D_T yNum
    let cIv : DyadIv := if cs then rc else ⟨-rc.hi, -rc.lo⟩
    let sIv : DyadIv := if ss then rs else ⟨-rs.hi, -rs.lo⟩
    (cIv, sIv)

def fFpIvNat (D_T t_num : Nat) : DyadIv × DyadIv :=
  let (cIv, sIv) := cosSin2PiNat D_T t_num
  let fIv : DyadIv := ⟨SCALE - cIv.hi, SCALE - cIv.lo⟩
  let fpIv : DyadIv := dyadMul SCALE_N ⟨Int.ofNat (2 * PI_LO_N), Int.ofNat (2 * PI_HI_N)⟩ sIv
  (fIv, fpIv)

lemma cosSin_quad_helper {D_T yNum : Nat} (hDpos : 0 < D_T)
    (huHi_le : 2 * ((2 * PI_HI_N * yNum + D_T - 1) / D_T) ≤ PI_LO_N) :
    let θ : ℝ := 2 * Real.pi * ((yNum : ℝ) / (D_T : ℝ))
    InDyadIv (SCALE_N : ℝ) (cosSinQuad D_T yNum).1 (Real.cos θ) ∧
    InDyadIv (SCALE_N : ℝ) (cosSinQuad D_T yNum).2 (Real.sin θ) := by
  unfold cosSinQuad
  dsimp only
  set uLo := (2 * PI_LO_N * yNum) / D_T
  set uHi := (2 * PI_HI_N * yNum + D_T - 1) / D_T
  set θ : ℝ := 2 * Real.pi * ((yNum : ℝ) / (D_T : ℝ))
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hDR : (0 : ℝ) < (D_T : ℝ) := Nat.cast_pos.mpr hDpos
  have hS_eq : (SCALE : ℝ) = (SCALE_N : ℝ) := by norm_num [SCALE, SCALE_N]
  have huLo_le_θ : (uLo : ℝ) / (SCALE_N : ℝ) ≤ θ := by
    have h1 := nat_div_le_real (2 * PI_LO_N * yNum) D_T hDpos
    have h2 : (uLo : ℝ) / (SCALE_N : ℝ) ≤ (2 * ((PI_LO_N : ℝ) / (SCALE_N : ℝ))) * ((yNum : ℝ) / (D_T : ℝ)) := by
      have h1' := div_le_div_of_nonneg_right h1 hSR.le
      have heq : ((2 * PI_LO_N * yNum : Nat) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
          (2 * ((PI_LO_N : ℝ) / (SCALE_N : ℝ))) * ((yNum : ℝ) / (D_T : ℝ)) := by push_cast; ring
      linarith
    have h3 : (2 * ((PI_LO_N : ℝ) / (SCALE_N : ℝ))) * ((yNum : ℝ) / (D_T : ℝ)) ≤ θ := by
      simp only [θ]
      exact mul_le_mul_of_nonneg_right (by linarith [pi_lo_le]) (by positivity)
    exact le_trans h2 h3
  have hθ_le_uHi : θ ≤ (uHi : ℝ) / (SCALE_N : ℝ) := by
    have h1 := real_le_nat_cdiv (2 * PI_HI_N * yNum) D_T hDpos
    have h2 : (2 * ((PI_HI_N : ℝ) / (SCALE_N : ℝ))) * ((yNum : ℝ) / (D_T : ℝ)) ≤ (uHi : ℝ) / (SCALE_N : ℝ) := by
      have h1' := div_le_div_of_nonneg_right h1 hSR.le
      have heq : ((2 * PI_HI_N * yNum : Nat) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
          (2 * ((PI_HI_N : ℝ) / (SCALE_N : ℝ))) * ((yNum : ℝ) / (D_T : ℝ)) := by push_cast; ring
      linarith
    have h3 : θ ≤ (2 * ((PI_HI_N : ℝ) / (SCALE_N : ℝ))) * ((yNum : ℝ) / (D_T : ℝ)) := by
      simp only [θ]
      exact mul_le_mul_of_nonneg_right (by linarith [pi_le_hi]) (by positivity)
    exact le_trans h3 h2
  have huHi_le_pi2 : (uHi : ℝ) / (SCALE_N : ℝ) ≤ Real.pi / 2 := by
    have h1 : (2 * uHi : ℝ) ≤ (PI_LO_N : ℝ) := by exact_mod_cast huHi_le
    have h2 : (uHi : ℝ) / (SCALE_N : ℝ) ≤ ((PI_LO_N : ℝ) / (SCALE_N : ℝ)) / 2 := by
      rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 2)]
      have : (uHi : ℝ) / (SCALE_N : ℝ) * 2 = (2 * (uHi : ℝ)) / (SCALE_N : ℝ) := by ring
      rw [this]
      exact div_le_div_of_nonneg_right h1 hSR.le
    linarith [pi_lo_le]
  have hθ_nn : 0 ≤ θ := by positivity
  have huLo_nn : (0 : ℝ) ≤ (uLo : ℝ) / (SCALE_N : ℝ) := by positivity
  have hcos_lo : Real.cos ((uHi : ℝ) / (SCALE_N : ℝ)) ≤ Real.cos θ :=
    cos_antitoneOn_zero_pi_div_two ⟨hθ_nn, le_trans hθ_le_uHi huHi_le_pi2⟩ ⟨le_trans hθ_nn hθ_le_uHi, huHi_le_pi2⟩ hθ_le_uHi
  have hcos_hi : Real.cos θ ≤ Real.cos ((uLo : ℝ) / (SCALE_N : ℝ)) :=
    cos_antitoneOn_zero_pi_div_two ⟨huLo_nn, le_trans (le_trans huLo_le_θ hθ_le_uHi) huHi_le_pi2⟩ ⟨hθ_nn, le_trans hθ_le_uHi huHi_le_pi2⟩ huLo_le_θ
  have hsin_lo : Real.sin ((uLo : ℝ) / (SCALE_N : ℝ)) ≤ Real.sin θ :=
    sin_monotoneOn_zero_pi_div_two ⟨huLo_nn, le_trans (le_trans huLo_le_θ hθ_le_uHi) huHi_le_pi2⟩ ⟨hθ_nn, le_trans hθ_le_uHi huHi_le_pi2⟩ huLo_le_θ
  have hsin_hi : Real.sin θ ≤ Real.sin ((uHi : ℝ) / (SCALE_N : ℝ)) :=
    sin_monotoneOn_zero_pi_div_two ⟨hθ_nn, le_trans hθ_le_uHi huHi_le_pi2⟩ ⟨le_trans hθ_nn hθ_le_uHi, huHi_le_pi2⟩ hθ_le_uHi
  have hsin_nn : 0 ≤ Real.sin θ :=
    Real.sin_nonneg_of_nonneg_of_le_pi hθ_nn (by linarith [le_trans hθ_le_uHi huHi_le_pi2, Real.pi_pos])
  have hmax_div : ∀ x y z : ℝ, x / (SCALE_N : ℝ) ≤ z → y / (SCALE_N : ℝ) ≤ z → max x y / (SCALE_N : ℝ) ≤ z := by
    intro x y z hx hy
    rw [div_le_iff₀ hSR] at hx hy ⊢
    exact max_le hx hy
  have hmin_div : ∀ x y z : ℝ, z ≤ x / (SCALE_N : ℝ) → z ≤ y / (SCALE_N : ℝ) → z ≤ min x y / (SCALE_N : ℝ) := by
    intro x y z hx hy
    rw [le_div_iff₀ hSR] at hx hy ⊢
    exact le_min hx hy
  constructor
  · constructor
    · rw [Int.cast_max]
      apply hmax_div
      · rw [Int.cast_neg, hS_eq, neg_div, div_self hSR.ne']; exact Real.neg_one_le_cos θ
      · exact le_trans (cosNatLo_le_cos uHi) hcos_lo
    · rw [Int.cast_min]
      apply hmin_div
      · rw [hS_eq, div_self hSR.ne']; exact Real.cos_le_one θ
      · exact le_trans hcos_hi (cos_le_cosNatHi uLo)
  · constructor
    · rw [Int.cast_max]
      apply hmax_div
      · simp [hsin_nn]
      · exact le_trans (sinNatLo_le_sin uLo) hsin_lo
    · rw [Int.cast_min]
      apply hmin_div
      · rw [hS_eq, div_self hSR.ne']; exact Real.sin_le_one θ
      · exact le_trans hsin_hi (sin_le_sinNatHi uHi)

lemma inDyadIv_neg {s : ℝ} {iv : DyadIv} {x : ℝ} (h : InDyadIv s iv x) :
    InDyadIv s ⟨-iv.hi, -iv.lo⟩ (-x) := by
  constructor <;> simp only [Int.cast_neg, neg_div] <;> linarith [h.1, h.2]

theorem cosSin2PiNat_sound (D_T t_num : Nat) (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T) (ht : t_num ≤ D_T)
    (hguard :
      let q1 := D_T / 4; let q2 := D_T / 2; let q3 := 3 * q1
      let yNum := if t_num < q1 then t_num else if t_num < q2 then q2 - t_num
                  else if t_num < q3 then t_num - q2 else D_T - t_num
      t_num ≠ 0 → t_num ≠ D_T → t_num ≠ q1 → t_num ≠ q2 → t_num ≠ q3 →
      2 * ((2 * PI_HI_N * yNum + D_T - 1) / D_T) ≤ PI_LO_N) :
    let (cIv, sIv) := cosSin2PiNat D_T t_num
    let t : ℝ := (t_num : ℝ) / (D_T : ℝ)
    InDyadIv (SCALE_N : ℝ) cIv (Real.cos (2 * Real.pi * t)) ∧
    InDyadIv (SCALE_N : ℝ) sIv (Real.sin (2 * Real.pi * t)) := by
  unfold cosSin2PiNat
  set q1 := D_T / 4
  set q2 := D_T / 2
  set q3 := 3 * q1
  have hD_eq : D_T = 4 * q1 := by omega
  have hq2_eq : q2 = 2 * q1 := by omega
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hDR : (0 : ℝ) < (D_T : ℝ) := Nat.cast_pos.mpr hDpos
  have hS_eq : (SCALE : ℝ) = (SCALE_N : ℝ) := by norm_num [SCALE, SCALE_N]
  by_cases h0 : t_num = 0 ∨ t_num = D_T
  · have hb : (t_num == 0 || t_num == D_T) = true := by rcases h0 with rfl | rfl <;> simp
    simp only [hb, ↓reduceIte]
    rcases h0 with ht0 | htD
    · rw [ht0]; constructor <;> constructor <;> simp [hS_eq, div_self hSR.ne']
    · rw [htD, div_self hDR.ne']; constructor <;> constructor <;> simp [hS_eq, div_self hSR.ne']
  · push Not at h0
    have hb0 : (t_num == 0 || t_num == D_T) = false := by
      simp [beq_eq_false_iff_ne, h0.1, h0.2]
    simp only [hb0, Bool.false_eq_true, ↓reduceIte]
    by_cases h1 : t_num = q1
    · subst h1
      have harg : 2 * Real.pi * ((q1 : ℝ) / (D_T : ℝ)) = Real.pi / 2 := by
        have hD' : (D_T : ℝ) = 4 * (q1 : ℝ) := by exact_mod_cast hD_eq
        have hq1_ne : (q1 : ℝ) ≠ 0 := by
          have : 0 < q1 := by omega
          exact_mod_cast this.ne'
        rw [hD']; field_simp; ring
      simp only [beq_self_eq_true, ↓reduceIte, harg, Real.cos_pi_div_two, Real.sin_pi_div_two]
      constructor <;> constructor <;> simp [hS_eq, div_self hSR.ne']
    · have hb1 : (t_num == q1) = false := beq_false_of_ne h1
      simp only [hb1, Bool.false_eq_true, ↓reduceIte]
      by_cases h2 : t_num = q2
      · subst h2
        have harg : 2 * Real.pi * ((q2 : ℝ) / (D_T : ℝ)) = Real.pi := by
          have hD' : (D_T : ℝ) = 2 * (q2 : ℝ) := by
            have : D_T = 2 * q2 := by omega
            exact_mod_cast this
          have hq2_ne : (q2 : ℝ) ≠ 0 := by
            have : 0 < q2 := by omega
            exact_mod_cast this.ne'
          rw [hD']; field_simp
        simp only [beq_self_eq_true, ↓reduceIte, harg, Real.cos_pi, Real.sin_pi]
        constructor <;> constructor <;> simp [hS_eq, neg_div, div_self hSR.ne']
      · have hb2 : (t_num == q2) = false := beq_false_of_ne h2
        simp only [hb2, Bool.false_eq_true, ↓reduceIte]
        by_cases h3 : t_num = q3
        · have hb3 : (t_num == 3 * q1) = true := by simp [h3, q3]
          simp only [hb3, ↓reduceIte]
          have harg : 2 * Real.pi * ((t_num : ℝ) / (D_T : ℝ)) = 3 * Real.pi / 2 := by
            have hD' : (D_T : ℝ) = 4 * (q1 : ℝ) := by exact_mod_cast hD_eq
            have ht3' : (t_num : ℝ) = 3 * (q1 : ℝ) := by
              have : t_num = 3 * q1 := h3
              exact_mod_cast this
            have hq1_ne : (q1 : ℝ) ≠ 0 := by
              have : 0 < q1 := by omega
              exact_mod_cast this.ne'
            rw [hD', ht3']; field_simp; ring
          rw [harg]
          have hc3 : Real.cos (3 * Real.pi / 2) = 0 := by
            have : 3 * Real.pi / 2 = Real.pi / 2 + Real.pi := by ring
            rw [this, Real.cos_add_pi, Real.cos_pi_div_two, neg_zero]
          have hs3 : Real.sin (3 * Real.pi / 2) = -1 := by
            have : 3 * Real.pi / 2 = Real.pi / 2 + Real.pi := by ring
            rw [this, Real.sin_add_pi, Real.sin_pi_div_two]
          rw [hc3, hs3]
          constructor <;> constructor <;> simp [hS_eq, neg_div, div_self hSR.ne']
        · have hb3 : (t_num == 3 * q1) = false := beq_false_of_ne h3
          simp only [hb3, Bool.false_eq_true, ↓reduceIte]
          have hg := hguard h0.1 h0.2 h1 h2 h3
          by_cases lt1 : t_num < q1
          · simp only [lt1, ↓reduceIte] at hg ⊢
            exact cosSin_quad_helper hDpos hg
          · simp only [lt1, ↓reduceIte] at hg ⊢
            by_cases lt2 : t_num < q2
            · simp only [lt2, ↓reduceIte] at hg ⊢
              rcases cosSin_quad_helper hDpos hg with ⟨hc, hs⟩
              have hang : 2 * Real.pi * ((t_num : ℝ) / (D_T : ℝ)) = Real.pi - 2 * Real.pi * (((q2 - t_num : Nat) : ℝ) / (D_T : ℝ)) := by
                rw [Nat.cast_sub (le_of_lt lt2)]
                have hD2 : (D_T : ℝ) = 2 * (q2 : ℝ) := by
                  have : D_T = 2 * q2 := by omega
                  exact_mod_cast this
                have hne : (D_T : ℝ) ≠ 0 := hDR.ne'
                field_simp; linarith
              rw [hang, Real.cos_pi_sub, Real.sin_pi_sub]
              exact ⟨inDyadIv_neg hc, hs⟩
            · simp only [lt2, ↓reduceIte] at hg ⊢
              by_cases lt3 : t_num < 3 * q1
              · simp only [lt3, ↓reduceIte] at hg ⊢
                rcases cosSin_quad_helper hDpos hg with ⟨hc, hs⟩
                have hang : 2 * Real.pi * ((t_num : ℝ) / (D_T : ℝ)) = 2 * Real.pi * (((t_num - q2 : Nat) : ℝ) / (D_T : ℝ)) + Real.pi := by
                  rw [Nat.cast_sub (by omega : q2 ≤ t_num)]
                  have hD2 : (D_T : ℝ) = 2 * (q2 : ℝ) := by
                    have : D_T = 2 * q2 := by omega
                    exact_mod_cast this
                  have hne : (D_T : ℝ) ≠ 0 := hDR.ne'
                  field_simp; linarith
                rw [hang, Real.cos_add_pi, Real.sin_add_pi]
                exact ⟨inDyadIv_neg hc, inDyadIv_neg hs⟩
              · simp only [lt3, ↓reduceIte] at hg ⊢
                rcases cosSin_quad_helper hDpos hg with ⟨hc, hs⟩
                have hang : 2 * Real.pi * ((t_num : ℝ) / (D_T : ℝ)) = 2 * Real.pi - 2 * Real.pi * (((D_T - t_num : Nat) : ℝ) / (D_T : ℝ)) := by
                  rw [Nat.cast_sub ht]
                  have hne : (D_T : ℝ) ≠ 0 := hDR.ne'
                  field_simp; ring
                rw [hang, Real.cos_two_pi_sub, Real.sin_two_pi_sub]
                exact ⟨hc, inDyadIv_neg hs⟩

theorem fFpIvNat_sound (D_T t_num : Nat) (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T) (ht : t_num ≤ D_T)
    (hguard :
      let q1 := D_T / 4; let q2 := D_T / 2; let q3 := 3 * q1
      let yNum := if t_num < q1 then t_num else if t_num < q2 then q2 - t_num
                  else if t_num < q3 then t_num - q2 else D_T - t_num
      t_num ≠ 0 → t_num ≠ D_T → t_num ≠ q1 → t_num ≠ q2 → t_num ≠ q3 →
      2 * ((2 * PI_HI_N * yNum + D_T - 1) / D_T) ≤ PI_LO_N) :
    let (fIv, fpIv) := fFpIvNat D_T t_num
    let t : ℝ := (t_num : ℝ) / (D_T : ℝ)
    InDyadIv (SCALE_N : ℝ) fIv (fCos t) ∧ InDyadIv (SCALE_N : ℝ) fpIv (fpCos t) := by
  unfold fFpIvNat
  have hcs := cosSin2PiNat_sound D_T t_num hD4 hDpos ht hguard
  set cIv := (cosSin2PiNat D_T t_num).1
  set sIv := (cosSin2PiNat D_T t_num).2
  rcases hcs with ⟨hc, hs⟩
  have hSpos : 0 < SCALE_N := by norm_num [SCALE_N]
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hS_eq : (SCALE : ℝ) = (SCALE_N : ℝ) := by norm_num [SCALE, SCALE_N]
  have h2pi : InDyadIv (SCALE_N : ℝ) ⟨Int.ofNat (2 * PI_LO_N), Int.ofNat (2 * PI_HI_N)⟩ (2 * Real.pi) := by
    constructor
    · have h : ((Int.ofNat (2 * PI_LO_N) : Int) : ℝ) / (SCALE_N : ℝ) = 2 * ((PI_LO_N : ℝ) / (SCALE_N : ℝ)) := by
        rw [Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_mul, Nat.cast_ofNat, mul_div_assoc]
      rw [h]; linarith [pi_lo_le]
    · have h : ((Int.ofNat (2 * PI_HI_N) : Int) : ℝ) / (SCALE_N : ℝ) = 2 * ((PI_HI_N : ℝ) / (SCALE_N : ℝ)) := by
        rw [Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_mul, Nat.cast_ofNat, mul_div_assoc]
      rw [h]; linarith [pi_le_hi]
  constructor
  · constructor
    · simp only [fCos, Int.cast_sub, sub_div, hS_eq, div_self hSR.ne']
      linarith [hc.2]
    · simp only [fCos, Int.cast_sub, sub_div, hS_eq, div_self hSR.ne']
      linarith [hc.1]
  · exact dyadMul_sound hSpos h2pi hs

/-- Master Point-Integer Bloch-Hessian Loewner Leaf Soundness Theorem! -/
lemma bloch_loewner_point_int_sound_aux
    (Phi : Fin 120 → Vec8) (r2 : Fin 120 → Fin 8 → Int)
    (S_R : ℝ) (FOUR_S : Int) (hSR : 0 < S_R) (h4S : (FOUR_S : ℝ) = 4 * S_R)
    (hPhi_norm : ∀ v, ‖Phi v‖ ^ 2 = 2)
    (hPhi_inner : ∀ u v, inner ℝ u (Phi v) = (∑ c : Fin 8, u.ofLp c * (r2 v c : ℝ)) / 2)
    (S : Simplex8) (mu : Int)
    (L_lo U_hi : Fin 9 → Fin 120 → Int)
    (hbounds : ∀ (v : Fin 120) (α : Fin 9 → ℝ),
      (∀ j, 0 ≤ α j) → (∑ j, α j = 1) →
      (∑ j : Fin 9, α j * ((L_lo j v : ℝ) / S_R)) ≤
        fCos (inner ℝ (∑ j : Fin 9, α j • S j) (Phi v)) ∧
      fCos (inner ℝ (∑ j : Fin 9, α j • S j) (Phi v)) ≤
        ∑ j : Fin 9, α j * ((U_hi j v : ℝ) / S_R))
    (hmat : ∀ (j : Fin 9) (u : Fin 8 → ℝ),
      let A : Fin 8 → Fin 8 → Int := fun a b =>
        (∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * r2 v a * r2 v b) -
        (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_S * mu else 0)
      0 ≤ ∑ a : Fin 8, ∑ b : Fin 8, (A a b : ℝ) * u a * u b) :
    ∀ k u : Vec8, InSimplex S k → (mu : ℝ) * ‖u‖ ^ 2 ≤ blochForm Phi k u := by
  intro k u hk
  rcases hk with ⟨α, hα_nn, hα_sum, hα_comb⟩
  rw [← hα_comb]
  unfold blochForm
  have h4S_pos : (0 : ℝ) < (4 * S_R) := by positivity
  have hroot_le : ∀ v : Fin 120,
      (∑ j : Fin 9, α j * ((L_lo j v : ℝ) / S_R)) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
      (∑ j : Fin 9, α j * ((U_hi j v : ℝ) / S_R)) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)) ≤
      (1 - Real.cos (2 * Real.pi * inner ℝ (∑ j : Fin 9, α j • S j) (Phi v))) *
        (4817 * (inner ℝ u (Phi v)) ^ 2 - 562 * ‖u‖ ^ 2) := by
    intro v
    rcases hbounds v α hα_nn hα_sum with ⟨hL, hU⟩
    have hcs : (inner ℝ u (Phi v)) ^ 2 ≤ 2 * ‖u‖ ^ 2 := by
      have h1 : |inner ℝ u (Phi v)| ≤ ‖u‖ * ‖Phi v‖ := abs_real_inner_le_norm u (Phi v)
      have h2 : (inner ℝ u (Phi v)) ^ 2 ≤ (‖u‖ * ‖Phi v‖) ^ 2 := by
        rw [← sq_abs (inner ℝ u (Phi v))]
        exact pow_le_pow_left₀ (abs_nonneg _) h1 2
      rw [mul_pow, hPhi_norm v] at h2
      linarith
    have hP_nn : 0 ≤ 4536 * (inner ℝ u (Phi v)) ^ 2 := by positivity
    have hQ_nn : 0 ≤ 562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2) := by linarith
    have h1 := mul_le_mul_of_nonneg_right hL hP_nn
    have h2 := mul_le_mul_of_nonneg_right hU hQ_nn
    unfold fCos at h1 h2
    linarith
  have hsum_v := Finset.sum_le_sum fun v (_ : v ∈ Finset.univ) => hroot_le v
  have hlhs_eq :
      (∑ v : Fin 120,
        ((∑ j : Fin 9, α j * ((L_lo j v : ℝ) / S_R)) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
         (∑ j : Fin 9, α j * ((U_hi j v : ℝ) / S_R)) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
      (mu : ℝ) * ‖u‖ ^ 2 =
      (1 / (4 * S_R)) * ∑ j : Fin 9, α j *
        (∑ a : Fin 8, ∑ b : Fin 8,
          (((∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * r2 v a * r2 v b) -
            (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_S * mu else 0) : Int) : ℝ) *
          u.ofLp a * u.ofLp b) := by
    have hper_j : ∀ j : Fin 9,
        (∑ a : Fin 8, ∑ b : Fin 8,
          (((∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * r2 v a * r2 v b) -
            (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_S * mu else 0) : Int) : ℝ) *
          u.ofLp a * u.ofLp b) =
        4 * S_R *
          ((∑ v : Fin 120,
              (((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
               ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
           (mu : ℝ) * ‖u‖ ^ 2) := by
      intro j
      have hterm_ab : ∀ a b : Fin 8,
          (((∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * r2 v a * r2 v b) -
            (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_S * mu else 0) : Int) : ℝ) *
          u.ofLp a * u.ofLp b =
          (∑ v : Fin 120, (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * ((r2 v a : ℝ) * u.ofLp a) * ((r2 v b : ℝ) * u.ofLp b)) -
          (if a = b then (2248 * (∑ v : Fin 120, (U_hi j v : ℝ)) + 4 * S_R * (mu : ℝ)) * (u.ofLp a * u.ofLp b) else 0) := by
        intro a b
        split_ifs with hab
        · simp only [Int.cast_sub, Int.cast_sum, Int.cast_add, Int.cast_mul, Int.cast_ofNat, h4S, sub_mul, Finset.sum_mul]
          congr 1
          · refine Finset.sum_congr rfl fun v _ => by ring
          · ring
        · simp only [sub_zero, Int.cast_sum, Int.cast_add, Int.cast_mul, Int.cast_ofNat, Finset.sum_mul]
          refine Finset.sum_congr rfl fun v _ => by ring
      simp_rw [hterm_ab, Finset.sum_sub_distrib]
      have hdiag_part : (∑ a : Fin 8, ∑ b : Fin 8,
          if a = b then (2248 * (∑ v : Fin 120, (U_hi j v : ℝ)) + 4 * S_R * (mu : ℝ)) * (u.ofLp a * u.ofLp b) else 0) =
          (2248 * (∑ v : Fin 120, (U_hi j v : ℝ)) + 4 * S_R * (mu : ℝ)) * ‖u‖ ^ 2 := by
        simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, ← Finset.mul_sum, norm_sq_vec8]
      have hroot_part : (∑ a : Fin 8, ∑ b : Fin 8, ∑ v : Fin 120,
          (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * ((r2 v a : ℝ) * u.ofLp a) * ((r2 v b : ℝ) * u.ofLp b)) =
          ∑ v : Fin 120, (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * (4 * (inner ℝ u (Phi v)) ^ 2) := by
        calc
          ∑ a : Fin 8, ∑ b : Fin 8, ∑ v : Fin 120,
              (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * ((r2 v a : ℝ) * u.ofLp a) * ((r2 v b : ℝ) * u.ofLp b)
              = ∑ a : Fin 8, ∑ v : Fin 120, ∑ b : Fin 8,
                  (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * ((r2 v a : ℝ) * u.ofLp a) * ((r2 v b : ℝ) * u.ofLp b) :=
                Finset.sum_congr rfl fun a _ => Finset.sum_comm
          _ = ∑ v : Fin 120, ∑ a : Fin 8, ∑ b : Fin 8,
                (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * ((r2 v a : ℝ) * u.ofLp a) * ((r2 v b : ℝ) * u.ofLp b) :=
                Finset.sum_comm
          _ = ∑ v : Fin 120, (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * (4 * (inner ℝ u (Phi v)) ^ 2) := by
                refine Finset.sum_congr rfl fun v _ => ?_
                have hinner2 : 4 * (inner ℝ u (Phi v)) ^ 2 = (∑ c : Fin 8, (r2 v c : ℝ) * u.ofLp c) ^ 2 := by
                  rw [hPhi_inner]
                  have hcomm : (∑ c : Fin 8, u.ofLp c * (r2 v c : ℝ)) = ∑ c : Fin 8, (r2 v c : ℝ) * u.ofLp c :=
                    Finset.sum_congr rfl fun c _ => mul_comm _ _
                  rw [hcomm]; ring
                rw [hinner2, sq, sum_mul_sum_eq, Finset.mul_sum]
                refine Finset.sum_congr rfl fun a _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun b _ => by ring
      rw [hroot_part, hdiag_part]
      have hsub_eq :
          (∑ v : Fin 120, (4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * (4 * (inner ℝ u (Phi v)) ^ 2)) -
          (2248 * (∑ v : Fin 120, (U_hi j v : ℝ)) + 4 * S_R * (mu : ℝ)) * ‖u‖ ^ 2 =
          (∑ v : Fin 120,
            ((4536 * (L_lo j v : ℝ) + 281 * (U_hi j v : ℝ)) * (4 * (inner ℝ u (Phi v)) ^ 2) -
             2248 * (U_hi j v : ℝ) * ‖u‖ ^ 2)) -
          4 * S_R * ((mu : ℝ) * ‖u‖ ^ 2) := by
        rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
        ring
      rw [hsub_eq, mul_sub]
      refine congrArg (· - _) ?_
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      have halg : ∀ (L U p n S : ℝ), S ≠ 0 →
          (4536 * L + 281 * U) * (4 * p) - 2248 * U * n =
          4 * S * (L / S * (4536 * p) - U / S * (562 * (n - p / 2))) := by
        intro L U p n S hS; field_simp; ring
      exact Finset.sum_congr rfl fun v _ => halg _ _ _ _ _ hSR.ne'
    simp_rw [hper_j]
    have hpull : (1 / (4 * S_R)) *
        ∑ j : Fin 9, α j * (4 * S_R *
          ((∑ v : Fin 120,
              (((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
               ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
           (mu : ℝ) * ‖u‖ ^ 2)) =
        ∑ j : Fin 9, α j *
          ((∑ v : Fin 120,
              (((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
               ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
           (mu : ℝ) * ‖u‖ ^ 2) := by
      rw [Finset.mul_sum]
      have hmul : ∀ (C a X : ℝ), C ≠ 0 → (1 / C) * (a * (C * X)) = a * X := by
        intro C a X hC; field_simp
      exact Finset.sum_congr rfl fun j _ => hmul _ _ _ h4S_pos.ne'
    rw [hpull]
    have hdist : (∑ j : Fin 9, α j *
          ((∑ v : Fin 120,
              (((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
               ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
           (mu : ℝ) * ‖u‖ ^ 2)) =
        (∑ j : Fin 9, ∑ v : Fin 120,
          (α j * ((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
           α j * ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
        (∑ j : Fin 9, α j) * ((mu : ℝ) * ‖u‖ ^ 2) := by
      have hsub1 : ∀ j : Fin 9, α j *
          ((∑ v : Fin 120,
              (((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
               ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
           (mu : ℝ) * ‖u‖ ^ 2) =
          (∑ v : Fin 120,
            (α j * ((L_lo j v : ℝ) / S_R) * (4536 * (inner ℝ u (Phi v)) ^ 2) -
             α j * ((U_hi j v : ℝ) / S_R) * (562 * (‖u‖ ^ 2 - (inner ℝ u (Phi v)) ^ 2 / 2)))) -
          α j * ((mu : ℝ) * ‖u‖ ^ 2) := by
        intro j
        rw [mul_sub, Finset.mul_sum]
        have hterm : ∀ (a l w p n : ℝ),
            a * (l * (4536 * p) - w * (562 * (n - p / 2))) =
            a * l * (4536 * p) - a * w * (562 * (n - p / 2)) := by
          intro a l w p n; ring
        exact congrArg (· - _) (Finset.sum_congr rfl fun v _ => hterm _ _ _ _ _)
      simp_rw [hsub1]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [hdist, hα_sum, one_mul]
    refine congrArg (· - _) ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
  have hrhs_nn : 0 ≤ (1 / (4 * S_R)) * ∑ j : Fin 9, α j *
      (∑ a : Fin 8, ∑ b : Fin 8,
        (((∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * r2 v a * r2 v b) -
          (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_S * mu else 0) : Int) : ℝ) *
        u.ofLp a * u.ofLp b) := by
    apply mul_nonneg (by positivity)
    exact Finset.sum_nonneg fun j _ => mul_nonneg (hα_nn j) (hmat j u.ofLp)
  exact le_trans (sub_nonneg.mp (hlhs_eq.symm ▸ hrhs_nn)) hsum_v

theorem bloch_loewner_point_int_sound
    (S : Simplex8) (mu : Int)
    (L_lo U_hi : Fin 9 → Fin 120 → Int)
    (hbounds : ∀ (v : Fin 120) (α : Fin 9 → ℝ),
      (∀ j, 0 ≤ α j) → (∑ j, α j = 1) →
      (∑ j : Fin 9, α j * ((L_lo j v : ℝ) / (SCALE_N : ℝ))) ≤
        fCos (inner ℝ (∑ j : Fin 9, α j • S j) (E8PhiPos v)) ∧
      fCos (inner ℝ (∑ j : Fin 9, α j • S j) (E8PhiPos v)) ≤
        ∑ j : Fin 9, α j * ((U_hi j v : ℝ) / (SCALE_N : ℝ)))
    (hmat : ∀ (j : Fin 9) (u : Fin 8 → ℝ),
      let A : Fin 8 → Fin 8 → Int := fun a b =>
        (∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * e8Root2 v a * e8Root2 v b) -
        (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_SCALE * mu else 0)
      0 ≤ ∑ a : Fin 8, ∑ b : Fin 8, (A a b : ℝ) * u a * u b) :
    ∀ k u : Vec8, InSimplex S k → (mu : ℝ) * ‖u‖ ^ 2 ≤ blochForm E8PhiPos k u :=
  bloch_loewner_point_int_sound_aux E8PhiPos e8Root2 (SCALE_N : ℝ) FOUR_SCALE
    scale_pos (by norm_num [FOUR_SCALE, SCALE_N]) e8PhiPos_norm_sq
    (fun u v => by rw [inner_E8PhiPos]; ring)
    S mu L_lo U_hi hbounds hmat

/-! ### Part 6: Fast Pure-Kernel Certificate Checker (VertexBST + Closed-Form D_8 + 64-pt FWHT) -/

/-! #### 6A. Balanced Binary Search Tree (Nat keys) -/

inductive BST (α : Type) where
  | leaf : BST α
  | node (k : Nat) (v : α) (l r : BST α) : BST α

def BST.lookup {α : Type} : BST α → Nat → Option α
  | .leaf, _ => none
  | .node k v l r, x =>
    if x == k then some v
    else if x < k then BST.lookup l x
    else BST.lookup r x

def BST.all {α : Type} (p : Nat → α → Bool) : BST α → Bool
  | .leaf => true
  | .node k v l r => p k v && BST.all p l && BST.all p r

lemma BST.lookup_spec {α : Type} {p : Nat → α → Bool} {t : BST α} {x : Nat} {v : α}
    (hall : BST.all p t = true) (hlook : BST.lookup t x = some v) :
    p x v = true := by
  induction t with
  | leaf => simp [BST.lookup] at hlook
  | node k w l r ihl ihr =>
    simp only [BST.all, Bool.and_eq_true] at hall
    simp only [BST.lookup] at hlook
    split_ifs at hlook with h1 h2
    · cases hlook; rw [eq_of_beq h1]; exact hall.1.1
    · exact ihl hall.1.2 hlook
    · exact ihr hall.2 hlook

/-! #### 6B. Exact Integer Tangent & Linear Evaluators -/

def evalTanLo (fcLo fpLo fpHi dt : Int) (D_T : Nat) : Int :=
  let term := if 0 ≤ dt then Int.ediv (fpLo * dt) (Int.ofNat D_T)
              else Int.ediv (fpHi * dt) (Int.ofNat D_T)
  fcLo + term

def evalTanHi (fcHi fpLo fpHi dt : Int) (D_T : Nat) : Int :=
  let term := if 0 ≤ dt then -(Int.ediv (-(fpHi * dt)) (Int.ofNat D_T))
              else -(Int.ediv (-(fpLo * dt)) (Int.ofNat D_T))
  fcHi + term

def evalLinLo (p q : Int) (t_num D_T : Nat) : Int :=
  Int.ediv (p * Int.ofNat t_num) (Int.ofNat D_T) + q

def evalLinHi (p q : Int) (t_num D_T : Nat) : Int :=
  -(Int.ediv (-(p * Int.ofNat t_num)) (Int.ofNat D_T)) + q

lemma evalTanLo_sound {fcLo fcHi fpLo fpHi : Int} {fc fp : ℝ}
    {D_T t_num c_num : Nat} (hDpos : 0 < D_T)
    (hfc : InDyadIv (SCALE_N : ℝ) ⟨fcLo, fcHi⟩ fc)
    (hfp : InDyadIv (SCALE_N : ℝ) ⟨fpLo, fpHi⟩ fp) :
    (evalTanLo fcLo fpLo fpHi ((Int.ofNat t_num) - (Int.ofNat c_num)) D_T : ℝ) / (SCALE_N : ℝ) ≤
      fc + fp * ((t_num : ℝ) / (D_T : ℝ) - (c_num : ℝ) / (D_T : ℝ)) := by
  unfold evalTanLo
  set dt : Int := Int.ofNat t_num - Int.ofNat c_num
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hDR : (0 : ℝ) < (D_T : ℝ) := Nat.cast_pos.mpr hDpos
  have hdtR : (dt : ℝ) / (D_T : ℝ) = (t_num : ℝ) / (D_T : ℝ) - (c_num : ℝ) / (D_T : ℝ) := by
    simp only [dt, Int.cast_sub, Int.ofNat_eq_natCast, Int.cast_natCast, sub_div]
  rw [← hdtR]
  split_ifs with h0
  · have hdt_nn : (0 : ℝ) ≤ (dt : ℝ) := by exact_mod_cast h0
    have hdiv := int_fdiv_le_real (fpLo * dt) D_T hDpos
    have h1 : ((Int.ediv (fpLo * dt) (Int.ofNat D_T) : Int) : ℝ) / (SCALE_N : ℝ) ≤
        ((fpLo : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) := by
      have hdiv' := div_le_div_of_nonneg_right hdiv hSR.le
      have heq : ((fpLo * dt : Int) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
          ((fpLo : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) := by push_cast; ring
      linarith
    have h2 : ((fpLo : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) ≤ fp * ((dt : ℝ) / (D_T : ℝ)) :=
      mul_le_mul_of_nonneg_right hfp.1 (div_nonneg hdt_nn hDR.le)
    simp only [Int.cast_add, add_div]; linarith [hfc.1]
  · have hdt_np : (dt : ℝ) ≤ 0 := by
      have hdt0 : dt ≤ 0 := by omega
      exact_mod_cast hdt0
    have hdiv := int_fdiv_le_real (fpHi * dt) D_T hDpos
    have h1 : ((Int.ediv (fpHi * dt) (Int.ofNat D_T) : Int) : ℝ) / (SCALE_N : ℝ) ≤
        ((fpHi : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) := by
      have hdiv' := div_le_div_of_nonneg_right hdiv hSR.le
      have heq : ((fpHi * dt : Int) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
          ((fpHi : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) := by push_cast; ring
      linarith
    have h2 : ((fpHi : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) ≤ fp * ((dt : ℝ) / (D_T : ℝ)) :=
      mul_le_mul_of_nonpos_right hfp.2 (div_nonpos_of_nonpos_of_nonneg hdt_np hDR.le)
    simp only [Int.cast_add, add_div]; linarith [hfc.1]

lemma evalTanHi_sound {fcLo fcHi fpLo fpHi : Int} {fc fp : ℝ}
    {D_T t_num c_num : Nat} (hDpos : 0 < D_T)
    (hfc : InDyadIv (SCALE_N : ℝ) ⟨fcLo, fcHi⟩ fc)
    (hfp : InDyadIv (SCALE_N : ℝ) ⟨fpLo, fpHi⟩ fp) :
    fc + fp * ((t_num : ℝ) / (D_T : ℝ) - (c_num : ℝ) / (D_T : ℝ)) ≤
      (evalTanHi fcHi fpLo fpHi ((Int.ofNat t_num) - (Int.ofNat c_num)) D_T : ℝ) / (SCALE_N : ℝ) := by
  unfold evalTanHi
  set dt : Int := Int.ofNat t_num - Int.ofNat c_num
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hDR : (0 : ℝ) < (D_T : ℝ) := Nat.cast_pos.mpr hDpos
  have hdtR : (dt : ℝ) / (D_T : ℝ) = (t_num : ℝ) / (D_T : ℝ) - (c_num : ℝ) / (D_T : ℝ) := by
    simp only [dt, Int.cast_sub, Int.ofNat_eq_natCast, Int.cast_natCast, sub_div]
  rw [← hdtR]
  split_ifs with h0
  · have hdt_nn : (0 : ℝ) ≤ (dt : ℝ) := by exact_mod_cast h0
    have hdiv := real_le_int_cdiv (fpHi * dt) D_T hDpos
    have h1 : ((fpHi : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) ≤
        ((-(Int.ediv (-(fpHi * dt)) (Int.ofNat D_T)) : Int) : ℝ) / (SCALE_N : ℝ) := by
      have hdiv' := div_le_div_of_nonneg_right hdiv hSR.le
      have heq : ((fpHi * dt : Int) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
          ((fpHi : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) := by push_cast; ring
      linarith
    have h2 : fp * ((dt : ℝ) / (D_T : ℝ)) ≤ ((fpHi : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) :=
      mul_le_mul_of_nonneg_right hfp.2 (div_nonneg hdt_nn hDR.le)
    simp only [Int.cast_add, add_div]; linarith [hfc.2]
  · have hdt_np : (dt : ℝ) ≤ 0 := by
      have hdt0 : dt ≤ 0 := by omega
      exact_mod_cast hdt0
    have hdiv := real_le_int_cdiv (fpLo * dt) D_T hDpos
    have h1 : ((fpLo : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) ≤
        ((-(Int.ediv (-(fpLo * dt)) (Int.ofNat D_T)) : Int) : ℝ) / (SCALE_N : ℝ) := by
      have hdiv' := div_le_div_of_nonneg_right hdiv hSR.le
      have heq : ((fpLo * dt : Int) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
          ((fpLo : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) := by push_cast; ring
      linarith
    have h2 : fp * ((dt : ℝ) / (D_T : ℝ)) ≤ ((fpLo : ℝ) / (SCALE_N : ℝ)) * ((dt : ℝ) / (D_T : ℝ)) :=
      mul_le_mul_of_nonpos_right hfp.1 (div_nonpos_of_nonpos_of_nonneg hdt_np hDR.le)
    simp only [Int.cast_add, add_div]; linarith [hfc.2]

lemma evalLinLo_sound (p q : Int) (t_num D_T : Nat) (hDpos : 0 < D_T) :
    (evalLinLo p q t_num D_T : ℝ) / (SCALE_N : ℝ) ≤
      ((p : ℝ) / (SCALE_N : ℝ)) * ((t_num : ℝ) / (D_T : ℝ)) + (q : ℝ) / (SCALE_N : ℝ) := by
  unfold evalLinLo
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hdiv := div_le_div_of_nonneg_right (int_fdiv_le_real (p * Int.ofNat t_num) D_T hDpos) hSR.le
  have heq : ((p * Int.ofNat t_num : Int) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
      ((p : ℝ) / (SCALE_N : ℝ)) * ((t_num : ℝ) / (D_T : ℝ)) := by
    simp only [Int.cast_mul, Int.ofNat_eq_natCast, Int.cast_natCast]; ring
  simp only [Int.cast_add, add_div]; linarith

lemma evalLinHi_sound (p q : Int) (t_num D_T : Nat) (hDpos : 0 < D_T) :
    ((p : ℝ) / (SCALE_N : ℝ)) * ((t_num : ℝ) / (D_T : ℝ)) + (q : ℝ) / (SCALE_N : ℝ) ≤
      (evalLinHi p q t_num D_T : ℝ) / (SCALE_N : ℝ) := by
  unfold evalLinHi
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hdiv := div_le_div_of_nonneg_right (real_le_int_cdiv (p * Int.ofNat t_num) D_T hDpos) hSR.le
  have heq : ((p * Int.ofNat t_num : Int) : ℝ) / (D_T : ℝ) / (SCALE_N : ℝ) =
      ((p : ℝ) / (SCALE_N : ℝ)) * ((t_num : ℝ) / (D_T : ℝ)) := by
    simp only [Int.cast_mul, Int.ofNat_eq_natCast, Int.cast_natCast]; ring
  simp only [Int.cast_add, add_div]; linarith

/-! #### 6C. Deduplicated Trig & Mixed-Interval BST Checkers + Soundness -/

structure TrigVal where
  fLo : Int
  fHi : Int
  fpLo : Int
  fpHi : Int

def cosSinGuard (D_T t_num : Nat) : Bool :=
  let q1 := D_T / 4; let q2 := D_T / 2; let q3 := 3 * q1
  if t_num == 0 || t_num == D_T || t_num == q1 || t_num == q2 || t_num == q3 then true
  else
    let yNum := if t_num < q1 then t_num else if t_num < q2 then q2 - t_num
                else if t_num < q3 then t_num - q2 else D_T - t_num
    decide (2 * ((2 * PI_HI_N * yNum + D_T - 1) / D_T) ≤ PI_LO_N)

def checkTrigEntry (D_T t_num : Nat) (tv : TrigVal) : Bool :=
  let (fIv, fpIv) := fFpIvNat D_T t_num
  decide (t_num ≤ D_T) && cosSinGuard D_T t_num &&
  fIv.lo == tv.fLo && fIv.hi == tv.fHi && fpIv.lo == tv.fpLo && fpIv.hi == tv.fpHi

theorem checkTrigBST_sound {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T)
    {trig : BST TrigVal} (hall : BST.all (checkTrigEntry D_T) trig = true)
    {t_num : Nat} {tv : TrigVal} (hlook : BST.lookup trig t_num = some tv) :
    t_num ≤ D_T ∧
    InDyadIv (SCALE_N : ℝ) ⟨tv.fLo, tv.fHi⟩ (fCos ((t_num : ℝ) / (D_T : ℝ))) ∧
    InDyadIv (SCALE_N : ℝ) ⟨tv.fpLo, tv.fpHi⟩ (fpCos ((t_num : ℝ) / (D_T : ℝ))) := by
  have h := BST.lookup_spec hall hlook
  unfold checkTrigEntry at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨ht_le, hguardB⟩, hfLo⟩, hfHi⟩, hfpLo⟩, hfpHi⟩
  have hguard :
      let q1 := D_T / 4; let q2 := D_T / 2; let q3 := 3 * q1
      let yNum := if t_num < q1 then t_num else if t_num < q2 then q2 - t_num
                  else if t_num < q3 then t_num - q2 else D_T - t_num
      t_num ≠ 0 → t_num ≠ D_T → t_num ≠ q1 → t_num ≠ q2 → t_num ≠ q3 →
      2 * ((2 * PI_HI_N * yNum + D_T - 1) / D_T) ≤ PI_LO_N := by
    dsimp only
    intro hne0 hneD hneq1 hneq2 hneq3
    unfold cosSinGuard at hguardB
    have hb : (t_num == 0 || t_num == D_T || t_num == D_T / 4 || t_num == D_T / 2 || t_num == 3 * (D_T / 4)) = false := by
      simp [beq_eq_false_iff_ne, hne0, hneD, hneq1, hneq2, hneq3]
    simp only [hb, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hguardB
    exact hguardB
  have hsound := fFpIvNat_sound D_T t_num hD4 hDpos ht_le hguard
  generalize hpair : fFpIvNat D_T t_num = ivs at hfLo hfHi hfpLo hfpHi hsound
  rcases ivs with ⟨⟨fLo', fHi'⟩, ⟨fpLo', fpHi'⟩⟩
  dsimp only at hfLo hfHi hfpLo hfpHi hsound
  rw [← hfLo, ← hfHi, ← hfpLo, ← hfpHi]
  exact ⟨ht_le, hsound.1, hsound.2⟩

structure MixVal where
  p : Int
  qL : Int
  qU : Int
  c1 : Nat
  d2 : Nat
  c3 : Nat

def checkMixPtLoTan (D_T : Nat) (p qL : Int) (c : Nat) (cv : TrigVal) (pt : Nat) : Bool :=
  decide (evalLinHi p qL pt D_T ≤ evalTanLo cv.fLo cv.fpLo cv.fpHi (Int.ofNat pt - Int.ofNat c) D_T)

def checkMixPtHiTan (D_T : Nat) (p qU : Int) (d : Nat) (dv : TrigVal) (pt : Nat) : Bool :=
  decide (evalTanHi dv.fHi dv.fpLo dv.fpHi (Int.ofNat pt - Int.ofNat d) D_T ≤ evalLinLo p qU pt D_T)

def checkMixEntry (D_T : Nat) (trig : BST TrigVal) (key : Nat) (mv : MixVal) : Bool :=
  let a := key / (D_T + 1)
  let b := key % (D_T + 1)
  let q1 := D_T / 4
  let q3 := 3 * q1
  if a < b ∧ b ≤ D_T then
    let ok1 :=
      if a < q1 then
        if mv.c1 ≤ q1 then
          let pt2 := min b q1
          match BST.lookup trig mv.c1, BST.lookup trig a, BST.lookup trig pt2 with
          | some cv, some av, some p2v =>
            checkMixPtLoTan D_T mv.p mv.qL mv.c1 cv a &&
            checkMixPtLoTan D_T mv.p mv.qL mv.c1 cv pt2 &&
            decide (av.fHi ≤ evalLinLo mv.p mv.qU a D_T) &&
            decide (p2v.fHi ≤ evalLinLo mv.p mv.qU pt2 D_T)
          | _, _, _ => false
        else false
      else true
    let ok2 :=
      if a < q3 ∧ q1 < b then
        if q1 ≤ mv.d2 ∧ mv.d2 ≤ q3 then
          let pt1 := max a q1
          let pt2 := min b q3
          match BST.lookup trig mv.d2, BST.lookup trig pt1, BST.lookup trig pt2 with
          | some dv, some p1v, some p2v =>
            decide (evalLinHi mv.p mv.qL pt1 D_T ≤ p1v.fLo) &&
            decide (evalLinHi mv.p mv.qL pt2 D_T ≤ p2v.fLo) &&
            checkMixPtHiTan D_T mv.p mv.qU mv.d2 dv pt1 &&
            checkMixPtHiTan D_T mv.p mv.qU mv.d2 dv pt2
          | _, _, _ => false
        else false
      else true
    let ok3 :=
      if q3 < b then
        if q3 ≤ mv.c3 ∧ mv.c3 ≤ D_T then
          let pt1 := max a q3
          match BST.lookup trig mv.c3, BST.lookup trig pt1, BST.lookup trig b with
          | some cv, some p1v, some bv =>
            checkMixPtLoTan D_T mv.p mv.qL mv.c3 cv pt1 &&
            checkMixPtLoTan D_T mv.p mv.qL mv.c3 cv b &&
            decide (p1v.fHi ≤ evalLinLo mv.p mv.qU pt1 D_T) &&
            decide (bv.fHi ≤ evalLinLo mv.p mv.qU b D_T)
          | _, _, _ => false
        else false
      else true
    ok1 && ok2 && ok3
  else false

lemma nat_div_q1_eq {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T) :
    ((D_T / 4 : Nat) : ℝ) / (D_T : ℝ) = 1 / 4 := by
  have hD : (D_T : ℝ) = 4 * ((D_T / 4 : Nat) : ℝ) := by
    have : D_T = 4 * (D_T / 4) := by omega
    exact_mod_cast this
  have hq1 : ((D_T / 4 : Nat) : ℝ) ≠ 0 := by
    have : 0 < D_T / 4 := by omega
    exact_mod_cast this.ne'
  rw [hD]; field_simp

lemma nat_div_q3_eq {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T) :
    ((3 * (D_T / 4) : Nat) : ℝ) / (D_T : ℝ) = 3 / 4 := by
  have hD : (D_T : ℝ) = 4 * ((D_T / 4 : Nat) : ℝ) := by
    have : D_T = 4 * (D_T / 4) := by omega
    exact_mod_cast this
  have hq1 : ((D_T / 4 : Nat) : ℝ) ≠ 0 := by
    have : 0 < D_T / 4 := by omega
    exact_mod_cast this.ne'
  push_cast; rw [hD]; field_simp

lemma nat_min_div {x y D_T : Nat} (hDpos : 0 < D_T) :
    ((min x y : Nat) : ℝ) / (D_T : ℝ) = min ((x : ℝ) / (D_T : ℝ)) ((y : ℝ) / (D_T : ℝ)) := by
  have hDR : (0 : ℝ) ≤ (D_T : ℝ) := (Nat.cast_pos.mpr hDpos).le
  rcases le_total x y with h | h
  · have hR : (x : ℝ) / (D_T : ℝ) ≤ (y : ℝ) / (D_T : ℝ) := div_le_div_of_nonneg_right (Nat.cast_le.mpr h) hDR
    rw [min_eq_left h, min_eq_left hR]
  · have hR : (y : ℝ) / (D_T : ℝ) ≤ (x : ℝ) / (D_T : ℝ) := div_le_div_of_nonneg_right (Nat.cast_le.mpr h) hDR
    rw [min_eq_right h, min_eq_right hR]

lemma nat_max_div {x y D_T : Nat} (hDpos : 0 < D_T) :
    ((max x y : Nat) : ℝ) / (D_T : ℝ) = max ((x : ℝ) / (D_T : ℝ)) ((y : ℝ) / (D_T : ℝ)) := by
  have hDR : (0 : ℝ) ≤ (D_T : ℝ) := (Nat.cast_pos.mpr hDpos).le
  rcases le_total x y with h | h
  · have hR : (x : ℝ) / (D_T : ℝ) ≤ (y : ℝ) / (D_T : ℝ) := div_le_div_of_nonneg_right (Nat.cast_le.mpr h) hDR
    rw [max_eq_right h, max_eq_right hR]
  · have hR : (y : ℝ) / (D_T : ℝ) ≤ (x : ℝ) / (D_T : ℝ) := div_le_div_of_nonneg_right (Nat.cast_le.mpr h) hDR
    rw [max_eq_left h, max_eq_left hR]

theorem checkMixBST_sound {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T)
    {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    {mix : BST MixVal} (hmix : BST.all (checkMixEntry D_T trig) mix = true)
    {a b : Nat} (hab : a < b) (hbD : b ≤ D_T)
    {mv : MixVal} (hlook : BST.lookup mix (a * (D_T + 1) + b) = some mv) :
    ∀ t : ℝ, (a : ℝ) / (D_T : ℝ) ≤ t → t ≤ (b : ℝ) / (D_T : ℝ) →
      ((mv.p : ℝ) / (SCALE_N : ℝ)) * t + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤ fCos t ∧
      fCos t ≤ ((mv.p : ℝ) / (SCALE_N : ℝ)) * t + (mv.qU : ℝ) / (SCALE_N : ℝ) := by
  have hspec := BST.lookup_spec hmix hlook
  unfold checkMixEntry at hspec
  have hkey_div : (a * (D_T + 1) + b) / (D_T + 1) = a := by
    rw [Nat.mul_comm a (D_T + 1), Nat.mul_add_div (by omega : 0 < D_T + 1), Nat.div_eq_of_lt (by omega : b < D_T + 1), Nat.add_zero]
  have hkey_mod : (a * (D_T + 1) + b) % (D_T + 1) = b := by
    rw [Nat.mul_comm a (D_T + 1), Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega : b < D_T + 1)]
  simp only [hkey_div, hkey_mod, hab, hbD, and_self, ↓reduceIte, Bool.and_eq_true] at hspec
  set q1 := D_T / 4
  set q3 := 3 * q1
  rcases hspec with ⟨⟨hok1, hok2⟩, hok3⟩
  have hSR : (0 : ℝ) < (SCALE_N : ℝ) := scale_pos
  have hDR : (0 : ℝ) < (D_T : ℝ) := Nat.cast_pos.mpr hDpos
  have hq1R : (q1 : ℝ) / (D_T : ℝ) = 1 / 4 := nat_div_q1_eq hD4 hDpos
  have hq3R : (q3 : ℝ) / (D_T : ℝ) = 3 / 4 := nat_div_q3_eq hD4 hDpos
  have ha0 : (0 : ℝ) ≤ (a : ℝ) / (D_T : ℝ) := by positivity
  have habR : (a : ℝ) / (D_T : ℝ) < (b : ℝ) / (D_T : ℝ) := div_lt_div_of_pos_right (Nat.cast_lt.mpr hab) hDR
  have hb1 : (b : ℝ) / (D_T : ℝ) ≤ 1 := by rw [div_le_one hDR]; exact Nat.cast_le.mpr hbD
  have hpt_lo_tan : ∀ (c : Nat) (cv : TrigVal) (pt : Nat),
      BST.lookup trig c = some cv → checkMixPtLoTan D_T mv.p mv.qL c cv pt = true →
      ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((pt : ℝ) / (D_T : ℝ)) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤
        fCos ((c : ℝ) / (D_T : ℝ)) + fpCos ((c : ℝ) / (D_T : ℝ)) * ((pt : ℝ) / (D_T : ℝ) - (c : ℝ) / (D_T : ℝ)) := by
    intro c cv pt hlc hchk
    rcases checkTrigBST_sound hD4 hDpos htrig hlc with ⟨_, hfc, hfp⟩
    unfold checkMixPtLoTan at hchk; rw [decide_eq_true_eq] at hchk
    have hle := div_le_div_of_nonneg_right (Int.cast_le.mpr hchk) hSR.le
    exact le_trans (evalLinHi_sound mv.p mv.qL pt D_T hDpos) (le_trans hle (evalTanLo_sound hDpos hfc hfp))
  have hpt_hi_tan : ∀ (d : Nat) (dv : TrigVal) (pt : Nat),
      BST.lookup trig d = some dv → checkMixPtHiTan D_T mv.p mv.qU d dv pt = true →
      fCos ((d : ℝ) / (D_T : ℝ)) + fpCos ((d : ℝ) / (D_T : ℝ)) * ((pt : ℝ) / (D_T : ℝ) - (d : ℝ) / (D_T : ℝ)) ≤
        ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((pt : ℝ) / (D_T : ℝ)) + (mv.qU : ℝ) / (SCALE_N : ℝ) := by
    intro d dv pt hld hchk
    rcases checkTrigBST_sound hD4 hDpos htrig hld with ⟨_, hfd, hfp⟩
    unfold checkMixPtHiTan at hchk; rw [decide_eq_true_eq] at hchk
    have hle := div_le_div_of_nonneg_right (Int.cast_le.mpr hchk) hSR.le
    exact le_trans (evalTanHi_sound hDpos hfd hfp) (le_trans hle (evalLinLo_sound mv.p mv.qU pt D_T hDpos))
  have hpt_lo_f : ∀ (pt : Nat) (pv : TrigVal),
      BST.lookup trig pt = some pv → evalLinHi mv.p mv.qL pt D_T ≤ pv.fLo →
      ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((pt : ℝ) / (D_T : ℝ)) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤
        fCos ((pt : ℝ) / (D_T : ℝ)) := by
    intro pt pv hlp hle
    rcases checkTrigBST_sound hD4 hDpos htrig hlp with ⟨_, hfp, _⟩
    have h1 := evalLinHi_sound mv.p mv.qL pt D_T hDpos
    have h2 : (evalLinHi mv.p mv.qL pt D_T : ℝ) / (SCALE_N : ℝ) ≤ (pv.fLo : ℝ) / (SCALE_N : ℝ) :=
      div_le_div_of_nonneg_right (Int.cast_le.mpr hle) hSR.le
    linarith [hfp.1]
  have hpt_hi_f : ∀ (pt : Nat) (pv : TrigVal),
      BST.lookup trig pt = some pv → pv.fHi ≤ evalLinLo mv.p mv.qU pt D_T →
      fCos ((pt : ℝ) / (D_T : ℝ)) ≤
        ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((pt : ℝ) / (D_T : ℝ)) + (mv.qU : ℝ) / (SCALE_N : ℝ) := by
    intro pt pv hlp hle
    rcases checkTrigBST_sound hD4 hDpos htrig hlp with ⟨_, hfp, _⟩
    have h1 := evalLinLo_sound mv.p mv.qU pt D_T hDpos
    have h2 : (pv.fHi : ℝ) / (SCALE_N : ℝ) ≤ (evalLinLo mv.p mv.qU pt D_T : ℝ) / (SCALE_N : ℝ) :=
      div_le_div_of_nonneg_right (Int.cast_le.mpr hle) hSR.le
    linarith [hfp.2]
  have hp1_both : (a : ℝ) / (D_T : ℝ) < 1 / 4 →
      ((mv.c1 : ℝ) / (D_T : ℝ) ∈ Set.Icc (0 : ℝ) (1 / 4) ∧
       ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((a : ℝ) / (D_T : ℝ)) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤
         fCos ((mv.c1 : ℝ) / (D_T : ℝ)) + fpCos ((mv.c1 : ℝ) / (D_T : ℝ)) * ((a : ℝ) / (D_T : ℝ) - (mv.c1 : ℝ) / (D_T : ℝ)) ∧
       ((mv.p : ℝ) / (SCALE_N : ℝ)) * min ((b : ℝ) / (D_T : ℝ)) (1 / 4) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤
         fCos ((mv.c1 : ℝ) / (D_T : ℝ)) + fpCos ((mv.c1 : ℝ) / (D_T : ℝ)) * (min ((b : ℝ) / (D_T : ℝ)) (1 / 4) - (mv.c1 : ℝ) / (D_T : ℝ))) ∧
      (fCos ((a : ℝ) / (D_T : ℝ)) ≤ ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((a : ℝ) / (D_T : ℝ)) + (mv.qU : ℝ) / (SCALE_N : ℝ) ∧
       fCos (min ((b : ℝ) / (D_T : ℝ)) (1 / 4)) ≤ ((mv.p : ℝ) / (SCALE_N : ℝ)) * min ((b : ℝ) / (D_T : ℝ)) (1 / 4) + (mv.qU : ℝ) / (SCALE_N : ℝ)) := by
    intro ha_ltR
    have ha_lt : a < q1 := by rw [← hq1R] at ha_ltR; exact Nat.cast_lt.mp ((div_lt_div_iff_of_pos_right hDR).mp ha_ltR)
    simp only [ha_lt, ↓reduceIte] at hok1
    by_cases hc1 : mv.c1 ≤ q1
    · simp only [hc1, ↓reduceIte] at hok1
      cases hlc : BST.lookup trig mv.c1 with | none => simp [hlc] at hok1 | some cv =>
      cases hla : BST.lookup trig a with | none => simp [hlc, hla] at hok1 | some av =>
      cases hlp2 : BST.lookup trig (min b q1) with | none => simp [hlc, hla, hlp2] at hok1 | some p2v =>
        simp only [hlc, hla, hlp2, Bool.and_eq_true, decide_eq_true_eq] at hok1
        rcases hok1 with ⟨⟨⟨hlo1, hlo2⟩, hhi1⟩, hhi2⟩
        have hmin_eq : ((min b q1 : Nat) : ℝ) / (D_T : ℝ) = min ((b : ℝ) / (D_T : ℝ)) (1 / 4) := by rw [nat_min_div hDpos, hq1R]
        refine ⟨⟨⟨by positivity, ?_⟩, hpt_lo_tan mv.c1 cv a hlc hlo1, ?_⟩, hpt_hi_f a av hla hhi1, ?_⟩
        · rw [← hq1R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hc1) hDR.le
        · rw [← hmin_eq]; exact hpt_lo_tan mv.c1 cv (min b q1) hlc hlo2
        · rw [← hmin_eq]; exact hpt_hi_f (min b q1) p2v hlp2 hhi2
    · simp [hc1] at hok1
  have hp2_both : (a : ℝ) / (D_T : ℝ) < 3 / 4 → 1 / 4 < (b : ℝ) / (D_T : ℝ) →
      (((mv.p : ℝ) / (SCALE_N : ℝ)) * max ((a : ℝ) / (D_T : ℝ)) (1 / 4) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤ fCos (max ((a : ℝ) / (D_T : ℝ)) (1 / 4)) ∧
       ((mv.p : ℝ) / (SCALE_N : ℝ)) * min ((b : ℝ) / (D_T : ℝ)) (3 / 4) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤ fCos (min ((b : ℝ) / (D_T : ℝ)) (3 / 4))) ∧
      ((mv.d2 : ℝ) / (D_T : ℝ) ∈ Set.Icc (1 / 4 : ℝ) (3 / 4) ∧
       fCos ((mv.d2 : ℝ) / (D_T : ℝ)) + fpCos ((mv.d2 : ℝ) / (D_T : ℝ)) * (max ((a : ℝ) / (D_T : ℝ)) (1 / 4) - (mv.d2 : ℝ) / (D_T : ℝ)) ≤
         ((mv.p : ℝ) / (SCALE_N : ℝ)) * max ((a : ℝ) / (D_T : ℝ)) (1 / 4) + (mv.qU : ℝ) / (SCALE_N : ℝ) ∧
       fCos ((mv.d2 : ℝ) / (D_T : ℝ)) + fpCos ((mv.d2 : ℝ) / (D_T : ℝ)) * (min ((b : ℝ) / (D_T : ℝ)) (3 / 4) - (mv.d2 : ℝ) / (D_T : ℝ)) ≤
         ((mv.p : ℝ) / (SCALE_N : ℝ)) * min ((b : ℝ) / (D_T : ℝ)) (3 / 4) + (mv.qU : ℝ) / (SCALE_N : ℝ)) := by
    intro ha3R hb1R
    have ha3 : a < q3 := by rw [← hq3R] at ha3R; exact Nat.cast_lt.mp ((div_lt_div_iff_of_pos_right hDR).mp ha3R)
    have hb1' : q1 < b := by rw [← hq1R] at hb1R; exact Nat.cast_lt.mp ((div_lt_div_iff_of_pos_right hDR).mp hb1R)
    have hcond2 : (a < q3 ∧ q1 < b) := ⟨ha3, hb1'⟩
    simp only [hcond2, and_self, ↓reduceIte] at hok2
    by_cases hd2 : q1 ≤ mv.d2 ∧ mv.d2 ≤ q3
    · simp only [hd2, and_self, ↓reduceIte] at hok2
      cases hld : BST.lookup trig mv.d2 with | none => simp [hld] at hok2 | some dv =>
      cases hlp1 : BST.lookup trig (max a q1) with | none => simp [hld, hlp1] at hok2 | some p1v =>
      cases hlp2 : BST.lookup trig (min b q3) with | none => simp [hld, hlp1, hlp2] at hok2 | some p2v =>
        simp only [hld, hlp1, hlp2, Bool.and_eq_true, decide_eq_true_eq] at hok2
        rcases hok2 with ⟨⟨⟨hlo1, hlo2⟩, hhi1⟩, hhi2⟩
        have hmax_eq : ((max a q1 : Nat) : ℝ) / (D_T : ℝ) = max ((a : ℝ) / (D_T : ℝ)) (1 / 4) := by rw [nat_max_div hDpos, hq1R]
        have hmin_eq : ((min b q3 : Nat) : ℝ) / (D_T : ℝ) = min ((b : ℝ) / (D_T : ℝ)) (3 / 4) := by rw [nat_min_div hDpos, hq3R]
        refine ⟨⟨?_, ?_⟩, ⟨⟨?_, ?_⟩, ?_, ?_⟩⟩
        · rw [← hmax_eq]; exact hpt_lo_f (max a q1) p1v hlp1 hlo1
        · rw [← hmin_eq]; exact hpt_lo_f (min b q3) p2v hlp2 hlo2
        · rw [← hq1R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hd2.1) hDR.le
        · rw [← hq3R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hd2.2) hDR.le
        · rw [← hmax_eq]; exact hpt_hi_tan mv.d2 dv (max a q1) hld hhi1
        · rw [← hmin_eq]; exact hpt_hi_tan mv.d2 dv (min b q3) hld hhi2
    · simp [hd2] at hok2
  have hp3_both : 3 / 4 < (b : ℝ) / (D_T : ℝ) →
      ((mv.c3 : ℝ) / (D_T : ℝ) ∈ Set.Icc (3 / 4 : ℝ) 1 ∧
       ((mv.p : ℝ) / (SCALE_N : ℝ)) * max ((a : ℝ) / (D_T : ℝ)) (3 / 4) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤
         fCos ((mv.c3 : ℝ) / (D_T : ℝ)) + fpCos ((mv.c3 : ℝ) / (D_T : ℝ)) * (max ((a : ℝ) / (D_T : ℝ)) (3 / 4) - (mv.c3 : ℝ) / (D_T : ℝ)) ∧
       ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((b : ℝ) / (D_T : ℝ)) + (mv.qL : ℝ) / (SCALE_N : ℝ) ≤
         fCos ((mv.c3 : ℝ) / (D_T : ℝ)) + fpCos ((mv.c3 : ℝ) / (D_T : ℝ)) * ((b : ℝ) / (D_T : ℝ) - (mv.c3 : ℝ) / (D_T : ℝ))) ∧
      (fCos (max ((a : ℝ) / (D_T : ℝ)) (3 / 4)) ≤ ((mv.p : ℝ) / (SCALE_N : ℝ)) * max ((a : ℝ) / (D_T : ℝ)) (3 / 4) + (mv.qU : ℝ) / (SCALE_N : ℝ) ∧
       fCos ((b : ℝ) / (D_T : ℝ)) ≤ ((mv.p : ℝ) / (SCALE_N : ℝ)) * ((b : ℝ) / (D_T : ℝ)) + (mv.qU : ℝ) / (SCALE_N : ℝ)) := by
    intro hb3R
    have hb3 : q3 < b := by rw [← hq3R] at hb3R; exact Nat.cast_lt.mp ((div_lt_div_iff_of_pos_right hDR).mp hb3R)
    simp only [hb3, ↓reduceIte] at hok3
    by_cases hc3 : q3 ≤ mv.c3 ∧ mv.c3 ≤ D_T
    · simp only [hc3, and_self, ↓reduceIte] at hok3
      cases hlc : BST.lookup trig mv.c3 with | none => simp [hlc] at hok3 | some cv =>
      cases hlp1 : BST.lookup trig (max a q3) with | none => simp [hlc, hlp1] at hok3 | some p1v =>
      cases hlb : BST.lookup trig b with | none => simp [hlc, hlp1, hlb] at hok3 | some bv =>
        simp only [hlc, hlp1, hlb, Bool.and_eq_true, decide_eq_true_eq] at hok3
        rcases hok3 with ⟨⟨⟨hlo1, hlo2⟩, hhi1⟩, hhi2⟩
        have hmax_eq : ((max a q3 : Nat) : ℝ) / (D_T : ℝ) = max ((a : ℝ) / (D_T : ℝ)) (3 / 4) := by rw [nat_max_div hDpos, hq3R]
        refine ⟨⟨⟨?_, ?_⟩, ?_, hpt_lo_tan mv.c3 cv b hlc hlo2⟩, ?_, hpt_hi_f b bv hlb hhi2⟩
        · rw [← hq3R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hc3.1) hDR.le
        · rw [div_le_one hDR]; exact Nat.cast_le.mpr hc3.2
        · rw [← hmax_eq]; exact hpt_lo_tan mv.c3 cv (max a q3) hlc hlo1
        · rw [← hmax_eq]; exact hpt_hi_f (max a q3) p1v hlp1 hhi1
    · simp [hc3] at hok3
  intro t hat htb
  exact ⟨affine_lower_sound ha0 habR hb1
      (fun h => (hp1_both h).1) (fun h1 h2 => (hp2_both h1 h2).1) (fun h => (hp3_both h).1) hat htb,
    affine_upper_sound ha0 habR hb1
      (fun h => (hp1_both h).2) (fun h1 h2 => (hp2_both h1 h2).2) (fun h => (hp3_both h).2) hat htb⟩

/-! #### 6D. Flat Structures (`Vec8I`, `Vec9I`, `SimpI`, `Sym8`, `R36`) & `BTree` 64-pt FWHT -/

structure Vec8I where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  c4 : Int
  c5 : Int
  c6 : Int
  c7 : Int

def Vec8I.get (v : Vec8I) : Fin 8 → Int
  | ⟨0, _⟩ => v.c0 | ⟨1, _⟩ => v.c1 | ⟨2, _⟩ => v.c2 | ⟨3, _⟩ => v.c3
  | ⟨4, _⟩ => v.c4 | ⟨5, _⟩ => v.c5 | ⟨6, _⟩ => v.c6 | ⟨7, _⟩ => v.c7

def Vec8I.getNat (v : Vec8I) : Nat → Int
  | 0 => v.c0 | 1 => v.c1 | 2 => v.c2 | 3 => v.c3
  | 4 => v.c4 | 5 => v.c5 | 6 => v.c6 | _ => v.c7

lemma Vec8I.getNat_eq (v : Vec8I) (c : Fin 8) : v.getNat c.1 = v.get c := by
  fin_cases c <;> rfl

def Vec8I.beq (u v : Vec8I) : Bool :=
  u.c0 == v.c0 && u.c1 == v.c1 && u.c2 == v.c2 && u.c3 == v.c3 &&
  u.c4 == v.c4 && u.c5 == v.c5 && u.c6 == v.c6 && u.c7 == v.c7

lemma Vec8I.eq_of_beq {u v : Vec8I} (h : u.beq v = true) : u = v := by
  cases u; cases v
  unfold Vec8I.beq at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩
  rfl

def Vec8I.normSq (v : Vec8I) : Int :=
  v.c0*v.c0 + v.c1*v.c1 + v.c2*v.c2 + v.c3*v.c3 +
  v.c4*v.c4 + v.c5*v.c5 + v.c6*v.c6 + v.c7*v.c7

lemma Vec8I.normSq_eq (v : Vec8I) : v.normSq = ∑ c : Fin 8, v.get c * v.get c := by
  simp [Vec8I.normSq, Vec8I.get, Fin.sum_univ_eight]

def Vec8I.mid? (u v : Vec8I) : Option Vec8I :=
  let s0 := u.c0 + v.c0; let s1 := u.c1 + v.c1; let s2 := u.c2 + v.c2; let s3 := u.c3 + v.c3
  let s4 := u.c4 + v.c4; let s5 := u.c5 + v.c5; let s6 := u.c6 + v.c6; let s7 := u.c7 + v.c7
  if s0 % 2 == 0 && s1 % 2 == 0 && s2 % 2 == 0 && s3 % 2 == 0 &&
     s4 % 2 == 0 && s5 % 2 == 0 && s6 % 2 == 0 && s7 % 2 == 0 then
    some ⟨s0 / 2, s1 / 2, s2 / 2, s3 / 2, s4 / 2, s5 / 2, s6 / 2, s7 / 2⟩
  else none

lemma int_div2_real_of_mod2 (s : Int) (h : s % 2 = 0) : ((s / 2 : Int) : ℝ) = (s : ℝ) / 2 := by
  have hmul : 2 * (s / 2) = s := by omega
  have hR : (2 : ℝ) * ((s / 2 : Int) : ℝ) = (s : ℝ) := by exact_mod_cast hmul
  linarith

lemma Vec8I.mid?_spec {u v m : Vec8I} (h : Vec8I.mid? u v = some m) (c : Fin 8) :
    (m.get c : ℝ) = ((u.get c : ℝ) + (v.get c : ℝ)) / 2 := by
  unfold Vec8I.mid? at h; dsimp only at h
  split_ifs at h with hev
  cases h
  simp only [Bool.and_eq_true, beq_iff_eq] at hev
  rcases hev with ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
  fin_cases c <;> simp only [Vec8I.get]
  · rw [int_div2_real_of_mod2 _ h0]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h1]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h2]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h3]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h4]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h5]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h6]; push_cast; rfl
  · rw [int_div2_real_of_mod2 _ h7]; push_cast; rfl

structure SimpI where
  v0 : Vec8I
  v1 : Vec8I
  v2 : Vec8I
  v3 : Vec8I
  v4 : Vec8I
  v5 : Vec8I
  v6 : Vec8I
  v7 : Vec8I
  v8 : Vec8I

def SimpI.get (S : SimpI) : Fin 9 → Vec8I
  | ⟨0, _⟩ => S.v0 | ⟨1, _⟩ => S.v1 | ⟨2, _⟩ => S.v2 | ⟨3, _⟩ => S.v3 | ⟨4, _⟩ => S.v4
  | ⟨5, _⟩ => S.v5 | ⟨6, _⟩ => S.v6 | ⟨7, _⟩ => S.v7 | ⟨8, _⟩ => S.v8

def SimpI.set (S : SimpI) (idx : Fin 9) (w : Vec8I) : SimpI :=
  match idx with
  | ⟨0, _⟩ => { S with v0 := w } | ⟨1, _⟩ => { S with v1 := w } | ⟨2, _⟩ => { S with v2 := w }
  | ⟨3, _⟩ => { S with v3 := w } | ⟨4, _⟩ => { S with v4 := w } | ⟨5, _⟩ => { S with v5 := w }
  | ⟨6, _⟩ => { S with v6 := w } | ⟨7, _⟩ => { S with v7 := w } | ⟨8, _⟩ => { S with v8 := w }

lemma SimpI.get_set (S : SimpI) (idx r : Fin 9) (w : Vec8I) :
    (S.set idx w).get r = if r = idx then w else S.get r := by
  fin_cases idx <;> fin_cases r <;> rfl

structure Vec9I where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  x6 : Int
  x7 : Int
  x8 : Int

def Vec9I.get (v : Vec9I) : Fin 9 → Int
  | ⟨0, _⟩ => v.x0 | ⟨1, _⟩ => v.x1 | ⟨2, _⟩ => v.x2 | ⟨3, _⟩ => v.x3 | ⟨4, _⟩ => v.x4
  | ⟨5, _⟩ => v.x5 | ⟨6, _⟩ => v.x6 | ⟨7, _⟩ => v.x7 | ⟨8, _⟩ => v.x8

@[inline] def forceI {α : Type} (x : Int) (k : Int → α) : α :=
  match x with
  | Int.ofNat n => if n == 0 then k (Int.ofNat 0) else k (Int.ofNat n)
  | Int.negSucc n => if n == 0 then k (Int.negSucc 0) else k (Int.negSucc n)

lemma forceI_eq {α : Type} (x : Int) (k : Int → α) : forceI x k = k x := by
  cases x with
  | ofNat n =>
    unfold forceI
    by_cases h : n = 0
    · subst h; simp
    · have hf : (n == 0) = false := beq_false_of_ne h
      simp [hf]
  | negSucc n =>
    unfold forceI
    by_cases h : n = 0
    · subst h; simp
    · have hf : (n == 0) = false := beq_false_of_ne h
      simp [hf]

def forceVec9Opt (v : Vec9I) : Option Vec9I :=
  forceI v.x0 fun x0 => forceI v.x1 fun x1 => forceI v.x2 fun x2 =>
  forceI v.x3 fun x3 => forceI v.x4 fun x4 => forceI v.x5 fun x5 =>
  forceI v.x6 fun x6 => forceI v.x7 fun x7 => forceI v.x8 fun x8 =>
  some ⟨x0,x1,x2,x3,x4,x5,x6,x7,x8⟩

lemma forceVec9Opt_eq (v : Vec9I) : forceVec9Opt v = some v := by
  cases v; simp [forceVec9Opt, forceI_eq]

/-- Complete Binary Tree for 64 half-integer roots & O(N log N) Fast Walsh-Hadamard Transform! -/
inductive BTree (α : Type) where
  | leaf (x : α) : BTree α
  | node (l r : BTree α) : BTree α

inductive BTree.IsFull {α : Type} : Nat → BTree α → Prop
  | leaf (x : α) : BTree.IsFull 0 (.leaf x)
  | node {d : Nat} {l r : BTree α} (hl : BTree.IsFull d l) (hr : BTree.IsFull d r) :
      BTree.IsFull (d + 1) (.node l r)

def BTree.get {α : Type} [Inhabited α] : Nat → BTree α → Nat → α
  | 0, .leaf x, _ => x
  | d + 1, .node l r, m =>
    if (m / (2 ^ d)) % 2 == 0 then BTree.get d l m else BTree.get d r m
  | _, _, _ => default

def BTree.get6 (t : BTree Int) (s : Nat) : Int :=
  match t with
  | .node l5 r5 =>
    let t4 := if (s / 32) % 2 == 0 then l5 else r5
    match t4 with
    | .node l4 r4 =>
      let t3 := if (s / 16) % 2 == 0 then l4 else r4
      match t3 with
      | .node l3 r3 =>
        let t2 := if (s / 8) % 2 == 0 then l3 else r3
        match t2 with
        | .node l2 r2 =>
          let t1 := if (s / 4) % 2 == 0 then l2 else r2
          match t1 with
          | .node l1 r1 =>
            let t0 := if (s / 2) % 2 == 0 then l1 else r1
            match t0 with
            | .node (.leaf a) (.leaf b) => if s % 2 == 0 then a else b
            | _ => 0
          | _ => 0
        | _ => 0
      | _ => 0
    | _ => 0
  | _ => 0

lemma BTree.get_node_step (d : Nat) (l r : BTree Int) (s : Nat) :
    (BTree.node l r).get (d + 1) s = (if (s / (2 ^ d)) % 2 == 0 then l else r).get d s := by
  conv_lhs => unfold BTree.get
  split_ifs <;> rfl

lemma BTree.get6_eq {t : BTree Int} (ht : t.IsFull 6) (s : Nat) : t.get6 s = t.get 6 s := by
  cases ht with | @node _ l5 r5 hl5 hr5 =>
  unfold BTree.get6
  rw [BTree.get_node_step 5 l5 r5 s]
  change (match (if (s / 32) % 2 == 0 then l5 else r5) with | _ => _) =
         (if (s / 32) % 2 == 0 then l5 else r5).get 5 s
  generalize hdef4 : (if (s / 32) % 2 == 0 then l5 else r5) = t4
  have ht4 : t4.IsFull 5 := by rw [← hdef4]; split_ifs <;> assumption
  cases ht4 with | @node _ l4 r4 hl4 hr4 =>
  rw [BTree.get_node_step 4 l4 r4 s]
  change (match (if (s / 16) % 2 == 0 then l4 else r4) with | _ => _) =
         (if (s / 16) % 2 == 0 then l4 else r4).get 4 s
  generalize hdef3 : (if (s / 16) % 2 == 0 then l4 else r4) = t3
  have ht3 : t3.IsFull 4 := by rw [← hdef3]; split_ifs <;> assumption
  cases ht3 with | @node _ l3 r3 hl3 hr3 =>
  rw [BTree.get_node_step 3 l3 r3 s]
  change (match (if (s / 8) % 2 == 0 then l3 else r3) with | _ => _) =
         (if (s / 8) % 2 == 0 then l3 else r3).get 3 s
  generalize hdef2 : (if (s / 8) % 2 == 0 then l3 else r3) = t2
  have ht2 : t2.IsFull 3 := by rw [← hdef2]; split_ifs <;> assumption
  cases ht2 with | @node _ l2 r2 hl2 hr2 =>
  rw [BTree.get_node_step 2 l2 r2 s]
  change (match (if (s / 4) % 2 == 0 then l2 else r2) with | _ => _) =
         (if (s / 4) % 2 == 0 then l2 else r2).get 2 s
  generalize hdef1 : (if (s / 4) % 2 == 0 then l2 else r2) = t1
  have ht1 : t1.IsFull 2 := by rw [← hdef1]; split_ifs <;> assumption
  cases ht1 with | @node _ l1 r1 hl1 hr1 =>
  rw [BTree.get_node_step 1 l1 r1 s]
  change (match (if (s / 2) % 2 == 0 then l1 else r1) with | _ => _) =
         (if (s / 2) % 2 == 0 then l1 else r1).get 1 s
  generalize hdef0 : (if (s / 2) % 2 == 0 then l1 else r1) = t0
  have ht0 : t0.IsFull 1 := by rw [← hdef0]; split_ifs <;> assumption
  cases ht0 with | @node _ l0 r0 hl0 hr0 =>
  cases hl0; cases hr0
  simp [BTree.get]

def forceBTree : BTree Int → Option (BTree Int)
  | .leaf x => forceI x fun x' => some (.leaf x')
  | .node l r =>
    match forceBTree l, forceBTree r with
    | some l', some r' => some (.node l' r')
    | _, _ => none

lemma forceBTree_eq (t : BTree Int) : forceBTree t = some t := by
  induction t with
  | leaf x => simp [forceBTree, forceI_eq]
  | node l r ihl ihr => simp [forceBTree, ihl, ihr]

def fwhtAdd : BTree Int → BTree Int → BTree Int
  | .leaf a, .leaf b => .leaf (a + b)
  | .node al ar, .node bl br => .node (fwhtAdd al bl) (fwhtAdd ar br)
  | a, _ => a

def fwhtSub : BTree Int → BTree Int → BTree Int
  | .leaf a, .leaf b => .leaf (a - b)
  | .node al ar, .node bl br => .node (fwhtSub al bl) (fwhtSub ar br)
  | a, _ => a

def fwht : BTree Int → BTree Int
  | .leaf a => .leaf a
  | .node l r =>
    let fl := fwht l
    let fr := fwht r
    .node (fwhtAdd fl fr) (fwhtSub fl fr)

def fwhtStrict : BTree Int → Option (BTree Int)
  | .leaf a => forceI a fun a' => some (.leaf a')
  | .node l r =>
    match fwhtStrict l, fwhtStrict r with
    | some fl, some fr =>
      match forceBTree (fwhtAdd fl fr), forceBTree (fwhtSub fl fr) with
      | some s, some d => some (.node s d)
      | _, _ => none
    | _, _ => none

lemma fwhtStrict_eq (t : BTree Int) : fwhtStrict t = some (fwht t) := by
  induction t with
  | leaf x => simp [fwhtStrict, fwht, forceI_eq]
  | node l r ihl ihr => simp [fwhtStrict, fwht, ihl, ihr, forceBTree_eq]

lemma fwhtAdd_full {d : Nat} {a b : BTree Int} (ha : a.IsFull d) (hb : b.IsFull d) :
    (fwhtAdd a b).IsFull d := by
  induction ha generalizing b with
  | leaf x => cases hb; exact .leaf _
  | node hal har ihl ihr => cases hb with | node hbl hbr => exact .node (ihl hbl) (ihr hbr)

lemma fwhtSub_full {d : Nat} {a b : BTree Int} (ha : a.IsFull d) (hb : b.IsFull d) :
    (fwhtSub a b).IsFull d := by
  induction ha generalizing b with
  | leaf x => cases hb; exact .leaf _
  | node hal har ihl ihr => cases hb with | node hbl hbr => exact .node (ihl hbl) (ihr hbr)

lemma fwht_full {d : Nat} {t : BTree Int} (ht : t.IsFull d) : (fwht t).IsFull d := by
  induction ht with
  | leaf x => exact .leaf _
  | node hl hr ihl ihr => exact .node (fwhtAdd_full ihl ihr) (fwhtSub_full ihl ihr)

lemma fwhtAdd_get {d : Nat} {a b : BTree Int} (ha : a.IsFull d) (hb : b.IsFull d) (s : Nat) :
    (fwhtAdd a b).get d s = a.get d s + b.get d s := by
  induction ha generalizing b with
  | leaf x => cases hb; rfl
  | node hal har ihl ihr =>
    cases hb with | node hbl hbr =>
    unfold fwhtAdd BTree.get
    split_ifs <;> [exact ihl hbl; exact ihr hbr]

lemma fwhtSub_get {d : Nat} {a b : BTree Int} (ha : a.IsFull d) (hb : b.IsFull d) (s : Nat) :
    (fwhtSub a b).get d s = a.get d s - b.get d s := by
  induction ha generalizing b with
  | leaf x => cases hb; rfl
  | node hal har ihl ihr =>
    cases hb with | node hbl hbr =>
    unfold fwhtSub BTree.get
    split_ifs <;> [exact ihl hbl; exact ihr hbr]

def walshSign : Nat → Nat → Nat → Int
  | 0, _, _ => 1
  | d + 1, s, m =>
    let factor : Int := if (s / (2 ^ d)) % 2 == 1 && (m / (2 ^ d)) % 2 == 1 then -1 else 1
    factor * walshSign d s m

lemma btree_get_add_pow2 {α : Type} [Inhabited α] {d : Nat} {t : BTree α} (ht : t.IsFull d) (m : Nat) :
    t.get d (m + 2 ^ d) = t.get d m := by
  induction ht generalizing m with
  | leaf x => rfl
  | node hl hr ihl ihr =>
    rename_i d' _ _
    have hbit : ((m + 2 ^ (d' + 1)) / 2 ^ d') % 2 = (m / 2 ^ d') % 2 := by
      have hpow : 2 ^ (d' + 1) = 2 * 2 ^ d' := by ring
      rw [hpow, Nat.add_mul_div_right _ _ (by positivity : 0 < 2 ^ d')]
      omega
    unfold BTree.get
    rw [hbit]
    have hstep : m + 2 ^ (d' + 1) = (m + 2 ^ d') + 2 ^ d' := by ring
    split_ifs
    · rw [hstep, ihl, ihl]
    · rw [hstep, ihr, ihr]

lemma walshSign_add_pow2 (d s m : Nat) : walshSign d s (m + 2 ^ d) = walshSign d s m := by
  induction d generalizing m with
  | zero => rfl
  | succ d ih =>
    have hbit : ((m + 2 ^ (d + 1)) / 2 ^ d) % 2 = (m / 2 ^ d) % 2 := by
      have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by ring
      rw [hpow, Nat.add_mul_div_right _ _ (by positivity : 0 < 2 ^ d)]
      omega
    unfold walshSign
    rw [hbit]
    have hstep : m + 2 ^ (d + 1) = (m + 2 ^ d) + 2 ^ d := by ring
    rw [hstep, ih, ih]

/-- Master Fast Walsh-Hadamard Transform Exactness Theorem (arbitrary depth `d`). -/
theorem fwht_get_eq {d : Nat} {t : BTree Int} (ht : t.IsFull d) (s : Nat) :
    (fwht t).get d s = ∑ m : Fin (2 ^ d), t.get d m.1 * walshSign d s m.1 := by
  induction ht with
  | leaf x => simp [fwht, BTree.get, walshSign]
  | node hl hr ihl ihr =>
    rename_i d' l r
    have hpow : 2 ^ (d' + 1) = 2 ^ d' + 2 ^ d' := by ring
    have hsplit :
        (∑ m : Fin (2 ^ (d' + 1)), (BTree.node l r).get (d' + 1) m.1 * walshSign (d' + 1) s m.1) =
        (∑ m : Fin (2 ^ d'), l.get d' m.1 * walshSign (d' + 1) s m.1) +
        (∑ m : Fin (2 ^ d'), r.get d' m.1 * walshSign (d' + 1) s (m.1 + 2 ^ d')) := by
      have hcg : (∑ m : Fin (2 ^ (d' + 1)), (BTree.node l r).get (d' + 1) m.1 * walshSign (d' + 1) s m.1) =
          ∑ m : Fin (2 ^ d' + 2 ^ d'), (BTree.node l r).get (d' + 1) m.1 * walshSign (d' + 1) s m.1 :=
        Finset.sum_equiv (finCongr hpow) (fun _ => by simp) (fun _ _ => rfl)
      rw [hcg, Fin.sum_univ_add]
      congr 1
      · refine Finset.sum_congr rfl fun m _ => ?_
        have hlt : m.1 < 2 ^ d' := m.2
        have hdiv : m.1 / 2 ^ d' = 0 := Nat.div_eq_of_lt hlt
        simp only [Fin.val_castAdd]
        conv_lhs => arg 1; unfold BTree.get
        simp only [hdiv, Nat.zero_mod, beq_self_eq_true, ↓reduceIte]
      · refine Finset.sum_congr rfl fun m _ => ?_
        have hlt : m.1 < 2 ^ d' := m.2
        have hdiv : (m.1 + 2 ^ d') / 2 ^ d' = 1 := by
          rw [Nat.add_div_right _ (by positivity : 0 < 2 ^ d'), Nat.div_eq_of_lt hlt]
        have hcomm : 2 ^ d' + m.1 = m.1 + 2 ^ d' := Nat.add_comm _ _
        simp only [Fin.val_natAdd, hcomm]
        conv_lhs => arg 1; unfold BTree.get
        have hne : (1 == 0) = false := rfl
        simp only [hdiv, Nat.one_mod, hne, Bool.false_eq_true, ↓reduceIte, btree_get_add_pow2 hr]
    rw [hsplit]
    dsimp only [fwht]
    conv_lhs => unfold BTree.get
    by_cases hs : (s / 2 ^ d') % 2 = 0
    · have hst : ((s / 2 ^ d') % 2 == 0) = true := beq_iff_eq.mpr hs
      have hsf : ((s / 2 ^ d') % 2 == 1) = false := by simp [hs]
      simp only [hst, ↓reduceIte, fwhtAdd_get (fwht_full hl) (fwht_full hr), ihl, ihr]
      congr 1
      · refine Finset.sum_congr rfl fun m _ => ?_
        simp only [walshSign, hsf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, one_mul]
      · refine Finset.sum_congr rfl fun m _ => ?_
        simp only [walshSign, hsf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, one_mul, walshSign_add_pow2]
    · have hs1 : (s / 2 ^ d') % 2 = 1 := by omega
      have hsf : ((s / 2 ^ d') % 2 == 0) = false := beq_false_of_ne hs
      have hst : ((s / 2 ^ d') % 2 == 1) = true := beq_iff_eq.mpr hs1
      simp only [hsf, Bool.false_eq_true, ↓reduceIte, fwhtSub_get (fwht_full hl) (fwht_full hr), ihl, ihr]
      have hL : (∑ m : Fin (2 ^ d'), l.get d' m.1 * walshSign (d' + 1) s m.1) =
          ∑ m : Fin (2 ^ d'), l.get d' m.1 * walshSign d' s m.1 := by
        refine Finset.sum_congr rfl fun m _ => ?_
        have hdiv : m.1 / 2 ^ d' = 0 := Nat.div_eq_of_lt m.2
        simp only [walshSign, hst, hdiv, Nat.zero_mod, Bool.true_and]
        have hf0 : (0 == 1) = false := rfl
        simp only [hf0, Bool.false_eq_true, ↓reduceIte, one_mul]
      have hR : (∑ m : Fin (2 ^ d'), r.get d' m.1 * walshSign (d' + 1) s (m.1 + 2 ^ d')) =
          -(∑ m : Fin (2 ^ d'), r.get d' m.1 * walshSign d' s m.1) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun m _ => ?_
        have hdiv : (m.1 + 2 ^ d') / 2 ^ d' = 1 := by
          rw [Nat.add_div_right _ (by positivity : 0 < 2 ^ d'), Nat.div_eq_of_lt m.2]
        simp only [walshSign, hst, hdiv, Nat.one_mod, beq_self_eq_true, Bool.and_self, ↓reduceIte, walshSign_add_pow2]
        ring
      rw [hL, hR]; ring

def rootMask (c : Fin 8) : Nat :=
  if c.1 < 6 then 2 ^ c.1 else if c.1 == 6 then 63 else 0

def halfIntMask (a b : Fin 8) : Nat :=
  (rootMask a) ^^^ (rootMask b)

lemma halfInt_prod_eq_walsh :
    ∀ (a b : Fin 8) (m : Fin 64),
      halfIntRoot2 m a * halfIntRoot2 m b = walshSign 6 (halfIntMask a b) m.1 := by
  decide +kernel

theorem fwht_halfInt_eq {t : BTree Int} (ht : t.IsFull 6) (a b : Fin 8) :
    (fwht t).get6 (halfIntMask a b) =
      ∑ m : Fin 64, t.get 6 m.1 * halfIntRoot2 m a * halfIntRoot2 m b := by
  rw [BTree.get6_eq (fwht_full ht), fwht_get_eq ht]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [mul_assoc, halfInt_prod_eq_walsh a b m]

/-! #### 6E. Symmetric Matrix `Sym8`, Upper-Triangular `R36`, & Closed-Form Assembly Soundness -/

structure Sym8 where
  e00 : Int
  e01 : Int
  e02 : Int
  e03 : Int
  e04 : Int
  e05 : Int
  e06 : Int
  e07 : Int
  e11 : Int
  e12 : Int
  e13 : Int
  e14 : Int
  e15 : Int
  e16 : Int
  e17 : Int
  e22 : Int
  e23 : Int
  e24 : Int
  e25 : Int
  e26 : Int
  e27 : Int
  e33 : Int
  e34 : Int
  e35 : Int
  e36 : Int
  e37 : Int
  e44 : Int
  e45 : Int
  e46 : Int
  e47 : Int
  e55 : Int
  e56 : Int
  e57 : Int
  e66 : Int
  e67 : Int
  e77 : Int

def Sym8.get (M : Sym8) (a b : Fin 8) : Int :=
  match a.1, b.1 with
  | 0, 0 => M.e00 | 0, 1 => M.e01 | 0, 2 => M.e02 | 0, 3 => M.e03 | 0, 4 => M.e04 | 0, 5 => M.e05 | 0, 6 => M.e06 | 0, 7 => M.e07
  | 1, 0 => M.e01 | 1, 1 => M.e11 | 1, 2 => M.e12 | 1, 3 => M.e13 | 1, 4 => M.e14 | 1, 5 => M.e15 | 1, 6 => M.e16 | 1, 7 => M.e17
  | 2, 0 => M.e02 | 2, 1 => M.e12 | 2, 2 => M.e22 | 2, 3 => M.e23 | 2, 4 => M.e24 | 2, 5 => M.e25 | 2, 6 => M.e26 | 2, 7 => M.e27
  | 3, 0 => M.e03 | 3, 1 => M.e13 | 3, 2 => M.e23 | 3, 3 => M.e33 | 3, 4 => M.e34 | 3, 5 => M.e35 | 3, 6 => M.e36 | 3, 7 => M.e37
  | 4, 0 => M.e04 | 4, 1 => M.e14 | 4, 2 => M.e24 | 4, 3 => M.e34 | 4, 4 => M.e44 | 4, 5 => M.e45 | 4, 6 => M.e46 | 4, 7 => M.e47
  | 5, 0 => M.e05 | 5, 1 => M.e15 | 5, 2 => M.e25 | 5, 3 => M.e35 | 5, 4 => M.e45 | 5, 5 => M.e55 | 5, 6 => M.e56 | 5, 7 => M.e57
  | 6, 0 => M.e06 | 6, 1 => M.e16 | 6, 2 => M.e26 | 6, 3 => M.e36 | 6, 4 => M.e46 | 6, 5 => M.e56 | 6, 6 => M.e66 | 6, 7 => M.e67
  | 7, 0 => M.e07 | 7, 1 => M.e17 | 7, 2 => M.e27 | 7, 3 => M.e37 | 7, 4 => M.e47 | 7, 5 => M.e57 | 7, 6 => M.e67 | 7, 7 => M.e77
  | _, _ => 0

lemma Sym8.get_symm (M : Sym8) (a b : Fin 8) : M.get a b = M.get b a := by
  fin_cases a <;> fin_cases b <;> rfl

structure R36 where
  r00 : Int
  r01 : Int
  r11 : Int
  r02 : Int
  r12 : Int
  r22 : Int
  r03 : Int
  r13 : Int
  r23 : Int
  r33 : Int
  r04 : Int
  r14 : Int
  r24 : Int
  r34 : Int
  r44 : Int
  r05 : Int
  r15 : Int
  r25 : Int
  r35 : Int
  r45 : Int
  r55 : Int
  r06 : Int
  r16 : Int
  r26 : Int
  r36 : Int
  r46 : Int
  r56 : Int
  r66 : Int
  r07 : Int
  r17 : Int
  r27 : Int
  r37 : Int
  r47 : Int
  r57 : Int
  r67 : Int
  r77 : Int

def R36.get (R : R36) (k i : Fin 8) : Int :=
  match k.1, i.1 with
  | 0, 0 => R.r00 | 0, 1 => R.r01 | 0, 2 => R.r02 | 0, 3 => R.r03 | 0, 4 => R.r04 | 0, 5 => R.r05 | 0, 6 => R.r06 | 0, 7 => R.r07
  | 1, 1 => R.r11 | 1, 2 => R.r12 | 1, 3 => R.r13 | 1, 4 => R.r14 | 1, 5 => R.r15 | 1, 6 => R.r16 | 1, 7 => R.r17
  | 2, 2 => R.r22 | 2, 3 => R.r23 | 2, 4 => R.r24 | 2, 5 => R.r25 | 2, 6 => R.r26 | 2, 7 => R.r27
  | 3, 3 => R.r33 | 3, 4 => R.r34 | 3, 5 => R.r35 | 3, 6 => R.r36 | 3, 7 => R.r37
  | 4, 4 => R.r44 | 4, 5 => R.r45 | 4, 6 => R.r46 | 4, 7 => R.r47
  | 5, 5 => R.r55 | 5, 6 => R.r56 | 5, 7 => R.r57
  | 6, 6 => R.r66 | 6, 7 => R.r67
  | 7, 7 => R.r77
  | _, _ => 0

def R36.gramUpper (R : R36) (i j : Nat) : Int :=
  match i, j with
  | 0, 0 => R.r00*R.r00
  | 0, 1 => R.r00*R.r01
  | 0, 2 => R.r00*R.r02
  | 0, 3 => R.r00*R.r03
  | 0, 4 => R.r00*R.r04
  | 0, 5 => R.r00*R.r05
  | 0, 6 => R.r00*R.r06
  | 0, 7 => R.r00*R.r07
  | 1, 1 => R.r01*R.r01 + R.r11*R.r11
  | 1, 2 => R.r01*R.r02 + R.r11*R.r12
  | 1, 3 => R.r01*R.r03 + R.r11*R.r13
  | 1, 4 => R.r01*R.r04 + R.r11*R.r14
  | 1, 5 => R.r01*R.r05 + R.r11*R.r15
  | 1, 6 => R.r01*R.r06 + R.r11*R.r16
  | 1, 7 => R.r01*R.r07 + R.r11*R.r17
  | 2, 2 => R.r02*R.r02 + R.r12*R.r12 + R.r22*R.r22
  | 2, 3 => R.r02*R.r03 + R.r12*R.r13 + R.r22*R.r23
  | 2, 4 => R.r02*R.r04 + R.r12*R.r14 + R.r22*R.r24
  | 2, 5 => R.r02*R.r05 + R.r12*R.r15 + R.r22*R.r25
  | 2, 6 => R.r02*R.r06 + R.r12*R.r16 + R.r22*R.r26
  | 2, 7 => R.r02*R.r07 + R.r12*R.r17 + R.r22*R.r27
  | 3, 3 => R.r03*R.r03 + R.r13*R.r13 + R.r23*R.r23 + R.r33*R.r33
  | 3, 4 => R.r03*R.r04 + R.r13*R.r14 + R.r23*R.r24 + R.r33*R.r34
  | 3, 5 => R.r03*R.r05 + R.r13*R.r15 + R.r23*R.r25 + R.r33*R.r35
  | 3, 6 => R.r03*R.r06 + R.r13*R.r16 + R.r23*R.r26 + R.r33*R.r36
  | 3, 7 => R.r03*R.r07 + R.r13*R.r17 + R.r23*R.r27 + R.r33*R.r37
  | 4, 4 => R.r04*R.r04 + R.r14*R.r14 + R.r24*R.r24 + R.r34*R.r34 + R.r44*R.r44
  | 4, 5 => R.r04*R.r05 + R.r14*R.r15 + R.r24*R.r25 + R.r34*R.r35 + R.r44*R.r45
  | 4, 6 => R.r04*R.r06 + R.r14*R.r16 + R.r24*R.r26 + R.r34*R.r36 + R.r44*R.r46
  | 4, 7 => R.r04*R.r07 + R.r14*R.r17 + R.r24*R.r27 + R.r34*R.r37 + R.r44*R.r47
  | 5, 5 => R.r05*R.r05 + R.r15*R.r15 + R.r25*R.r25 + R.r35*R.r35 + R.r45*R.r45 + R.r55*R.r55
  | 5, 6 => R.r05*R.r06 + R.r15*R.r16 + R.r25*R.r26 + R.r35*R.r36 + R.r45*R.r46 + R.r55*R.r56
  | 5, 7 => R.r05*R.r07 + R.r15*R.r17 + R.r25*R.r27 + R.r35*R.r37 + R.r45*R.r47 + R.r55*R.r57
  | 6, 6 => R.r06*R.r06 + R.r16*R.r16 + R.r26*R.r26 + R.r36*R.r36 + R.r46*R.r46 + R.r56*R.r56 + R.r66*R.r66
  | 6, 7 => R.r06*R.r07 + R.r16*R.r17 + R.r26*R.r27 + R.r36*R.r37 + R.r46*R.r47 + R.r56*R.r57 + R.r66*R.r67
  | 7, 7 => R.r07*R.r07 + R.r17*R.r17 + R.r27*R.r27 + R.r37*R.r37 + R.r47*R.r47 + R.r57*R.r57 + R.r67*R.r67 + R.r77*R.r77
  | _, _ => 0

def R36.gram (R : R36) (i j : Fin 8) : Int :=
  if i.1 ≤ j.1 then R.gramUpper i.1 j.1 else R.gramUpper j.1 i.1

lemma R36.gram_symm (R : R36) (i j : Fin 8) : R.gram i j = R.gram j i := by
  unfold R36.gram; split_ifs with h1 h2
  · have hij : i.1 = j.1 := by omega
    rw [hij]
  · rfl
  · rfl
  · omega

lemma R36.gram_eq_of_le (R : R36) (i j : Fin 8) (hle : i.1 ≤ j.1) :
    R.gram i j = ∑ k : Fin 8, R.get k i * R.get k j := by
  rcases i with ⟨i, hi⟩; rcases j with ⟨j, hj⟩
  dsimp only at hle
  simp only [R36.gram, hle, ↓reduceIte, Fin.sum_univ_eight]
  interval_cases i <;> interval_cases j <;> simp [R36.gramUpper, R36.get]

lemma R36.gram_eq (R : R36) (i j : Fin 8) :
    R.gram i j = ∑ k : Fin 8, R.get k i * R.get k j := by
  by_cases hle : i.1 ≤ j.1
  · exact R36.gram_eq_of_le R i j hle
  · rw [R36.gram_symm, R36.gram_eq_of_le R j i (by omega)]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _

def checkRowDD (M : Sym8) (R : R36) (i : Fin 8) : Bool :=
  let off (j : Fin 8) : Int := if i == j then 0 else Int.ofNat (Int.natAbs (M.get i j - R.gram i j))
  decide (off 0 + off 1 + off 2 + off 3 + off 4 + off 5 + off 6 + off 7 ≤ M.get i i - R.gram i i)

def checkSym8DD (M : Sym8) (R : R36) : Bool :=
  checkRowDD M R 0 && checkRowDD M R 1 && checkRowDD M R 2 && checkRowDD M R 3 &&
  checkRowDD M R 4 && checkRowDD M R 5 && checkRowDD M R 6 && checkRowDD M R 7

theorem checkSym8DD_sound (M : Sym8) (R : R36) (h : checkSym8DD M R = true) :
    ∀ u : Fin 8 → ℝ, 0 ≤ ∑ a : Fin 8, ∑ b : Fin 8, (M.get a b : ℝ) * u a * u b := by
  unfold checkSym8DD at h; simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
  intro u
  apply cholesky_residual_dd_nonneg M.get R.get M.get_symm
  intro i
  have hrow : checkRowDD M R i = true := by
    fin_cases i
    · exact h0
    · exact h1
    · exact h2
    · exact h3
    · exact h4
    · exact h5
    · exact h6
    · exact h7
  unfold checkRowDD at hrow; rw [decide_eq_true_eq] at hrow
  have hsum_eq :
      (∑ j ∈ Finset.univ.erase i, Int.ofNat (Int.natAbs (M.get i j - ∑ k : Fin 8, R.get k i * R.get k j))) =
      ∑ j : Fin 8, (if i == j then (0 : Int) else Int.ofNat (Int.natAbs (M.get i j - R.gram i j))) := by
    rw [← Finset.sum_erase_add (Finset.univ : Finset (Fin 8)) _ (Finset.mem_univ i)]
    simp only [beq_self_eq_true, ↓reduceIte, add_zero]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hbf : (i == j) = false := beq_false_of_ne (Finset.mem_erase.mp hj).1.symm
    simp only [hbf, Bool.false_eq_true, ↓reduceIte, R36.gram_eq]
  rw [hsum_eq, ← R36.gram_eq]
  have h8 : (∑ j : Fin 8, (if i == j then (0 : Int) else Int.ofNat (Int.natAbs (M.get i j - R.gram i j)))) =
      (if i == 0 then 0 else Int.ofNat (Int.natAbs (M.get i 0 - R.gram i 0))) +
      (if i == 1 then 0 else Int.ofNat (Int.natAbs (M.get i 1 - R.gram i 1))) +
      (if i == 2 then 0 else Int.ofNat (Int.natAbs (M.get i 2 - R.gram i 2))) +
      (if i == 3 then 0 else Int.ofNat (Int.natAbs (M.get i 3 - R.gram i 3))) +
      (if i == 4 then 0 else Int.ofNat (Int.natAbs (M.get i 4 - R.gram i 4))) +
      (if i == 5 then 0 else Int.ofNat (Int.natAbs (M.get i 5 - R.gram i 5))) +
      (if i == 6 then 0 else Int.ofNat (Int.natAbs (M.get i 6 - R.gram i 6))) +
      (if i == 7 then 0 else Int.ofNat (Int.natAbs (M.get i 7 - R.gram i 7))) := by
    simp [Fin.sum_univ_eight]
  rw [h8]; exact hrow

/-- Closed-form D_8 + 64-pt FWHT symmetric 8x8 matrix assembler (zero 120-step loops!). -/
def assembleSym8Fast (mu : Int) (uSum : Int) (cp cm : List Int) (fw : BTree Int) : Option Sym8 :=
  match cp, cm with
  | [p01,p02,p03,p04,p05,p06,p07, p12,p13,p14,p15,p16,p17, p23,p24,p25,p26,p27,
     p34,p35,p36,p37, p45,p46,p47, p56,p57, p67],
    [m01,m02,m03,m04,m05,m06,m07, m12,m13,m14,m15,m16,m17, m23,m24,m25,m26,m27,
     m34,m35,m36,m37, m45,m46,m47, m56,m57, m67] =>
    let dsub := 2248 * uSum + FOUR_SCALE * mu
    let h00 := fw.get6 0 - dsub
    let s01 := p01+m01; let s02 := p02+m02; let s03 := p03+m03; let s04 := p04+m04; let s05 := p05+m05; let s06 := p06+m06; let s07 := p07+m07
    let s12 := p12+m12; let s13 := p13+m13; let s14 := p14+m14; let s15 := p15+m15; let s16 := p16+m16; let s17 := p17+m17
    let s23 := p23+m23; let s24 := p24+m24; let s25 := p25+m25; let s26 := p26+m26; let s27 := p27+m27
    let s34 := p34+m34; let s35 := p35+m35; let s36 := p36+m36; let s37 := p37+m37
    let s45 := p45+m45; let s46 := p46+m46; let s47 := p47+m47
    let s56 := p56+m56; let s57 := p57+m57
    let s67 := p67+m67
    some {
      e00 := h00 + 4*(s01+s02+s03+s04+s05+s06+s07),
      e01 := fw.get6 3  + 4*(p01-m01), e02 := fw.get6 5  + 4*(p02-m02), e03 := fw.get6 9  + 4*(p03-m03),
      e04 := fw.get6 17 + 4*(p04-m04), e05 := fw.get6 33 + 4*(p05-m05), e06 := fw.get6 62 + 4*(p06-m06), e07 := fw.get6 1  + 4*(p07-m07),
      e11 := h00 + 4*(s01+s12+s13+s14+s15+s16+s17),
      e12 := fw.get6 6  + 4*(p12-m12), e13 := fw.get6 10 + 4*(p13-m13), e14 := fw.get6 18 + 4*(p14-m14),
      e15 := fw.get6 34 + 4*(p15-m15), e16 := fw.get6 61 + 4*(p16-m16), e17 := fw.get6 2  + 4*(p17-m17),
      e22 := h00 + 4*(s02+s12+s23+s24+s25+s26+s27),
      e23 := fw.get6 12 + 4*(p23-m23), e24 := fw.get6 20 + 4*(p24-m24), e25 := fw.get6 36 + 4*(p25-m25),
      e26 := fw.get6 59 + 4*(p26-m26), e27 := fw.get6 4  + 4*(p27-m27),
      e33 := h00 + 4*(s03+s13+s23+s34+s35+s36+s37),
      e34 := fw.get6 24 + 4*(p34-m34), e35 := fw.get6 40 + 4*(p35-m35), e36 := fw.get6 55 + 4*(p36-m36), e37 := fw.get6 8  + 4*(p37-m37),
      e44 := h00 + 4*(s04+s14+s24+s34+s45+s46+s47),
      e45 := fw.get6 48 + 4*(p45-m45), e46 := fw.get6 47 + 4*(p46-m46), e47 := fw.get6 16 + 4*(p47-m47),
      e55 := h00 + 4*(s05+s15+s25+s35+s45+s56+s57),
      e56 := fw.get6 31 + 4*(p56-m56), e57 := fw.get6 32 + 4*(p57-m57),
      e66 := h00 + 4*(s06+s16+s26+s36+s46+s56+s67),
      e67 := fw.get6 63 + 4*(p67-m67),
      e77 := h00 + 4*(s07+s17+s27+s37+s47+s57+s67)
    }
  | _, _ => none

lemma d8_pair_rank1_eq (idx : Fin 28) (cp cm : Int) (a b : Fin 8) :
    cp * e8Root2 ⟨idx.1, by omega⟩ a * e8Root2 ⟨idx.1, by omega⟩ b +
    cm * e8Root2 ⟨idx.1 + 28, by omega⟩ a * e8Root2 ⟨idx.1 + 28, by omega⟩ b =
    let (i, j) := d8Pair idx
    if a = b then (if a.1 = i ∨ a.1 = j then 4 * (cp + cm) else 0)
    else if (a.1 = i ∧ b.1 = j) ∨ (a.1 = j ∧ b.1 = i) then 4 * (cp - cm) else 0 := by
  have hb := d8Pair_bounds idx
  rcases hpair : d8Pair idx with ⟨i, j⟩
  rw [hpair] at hb
  have h1 : ∀ c : Fin 8, e8Root2 ⟨idx.1, by omega⟩ c = if c.1 = i then 2 else if c.1 = j then 2 else 0 := by
    intro c
    unfold e8Root2
    have hlt : idx.1 < 28 := idx.2
    simp only [hlt, ↓reduceDIte, hpair, beq_iff_eq]
  have h2 : ∀ c : Fin 8, e8Root2 ⟨idx.1 + 28, by omega⟩ c = if c.1 = i then -2 else if c.1 = j then 2 else 0 := by
    intro c
    unfold e8Root2
    have hge : ¬ (idx.1 + 28 < 28) := by omega
    have hlt : idx.1 + 28 < 56 := by omega
    have hsub : (⟨idx.1 + 28 - 28, by omega⟩ : Fin 28) = idx := by ext; simp
    simp only [hge, ↓reduceDIte, hlt, hsub, hpair, beq_iff_eq]
  have hij : i ≠ j := by omega
  have hji : j ≠ i := by omega
  rw [h1 a, h1 b, h2 a, h2 b]
  dsimp only
  by_cases hab : a = b
  · subst hab
    by_cases hai : a.1 = i
    · simp [hai, hij]; ring
    · by_cases haj : a.1 = j
      · simp [haj, hji]; ring
      · simp [hai, haj]
  · have hne : a.1 ≠ b.1 := fun h => hab (Fin.ext h)
    by_cases hai : a.1 = i
    · have hbi : b.1 ≠ i := by omega
      by_cases hbj : b.1 = j
      · simp [hab, hai, hbj, hij, hji]; ring
      · simp [hab, hai, hbi, hbj, hij]
    · by_cases haj : a.1 = j
      · have hbj : b.1 ≠ j := by omega
        by_cases hbi : b.1 = i
        · simp [hab, haj, hbi, hij, hji]; ring
        · simp [hab, haj, hbi, hbj, hji]
      · simp [hab, hai, haj]

lemma sum_e8Root2_120_split (f : Fin 120 → Int) :
    (∑ v : Fin 120, f v) =
      (∑ idx : Fin 28, (f ⟨idx.1, by omega⟩ + f ⟨idx.1 + 28, by omega⟩)) +
      (∑ m : Fin 64, f ⟨m.1 + 56, by omega⟩) := by
  have h120 : (120 : Nat) = 56 + 64 := rfl
  have h56 : (56 : Nat) = 28 + 28 := rfl
  have hcg1 : (∑ v : Fin 120, f v) = ∑ v : Fin (56 + 64), f ⟨v.1, by omega⟩ :=
    Finset.sum_equiv (finCongr h120) (fun _ => by simp) (fun _ _ => rfl)
  rw [hcg1, Fin.sum_univ_add]
  refine congrArg₂ (· + ·) ?_ ?_
  · have hcg2 : (∑ v : Fin 56, f ⟨(Fin.castAdd 64 v).1, by omega⟩) =
        ∑ v : Fin (28 + 28), f ⟨v.1, by omega⟩ :=
      Finset.sum_equiv (finCongr h56) (fun _ => by simp) (fun _ _ => rfl)
    rw [hcg2, Fin.sum_univ_add, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun idx _ => ?_
    simp only [Fin.val_castAdd, Fin.val_natAdd]
    have h2 : (⟨28 + idx.1, by omega⟩ : Fin 120) = ⟨idx.1 + 28, by omega⟩ := by ext; dsimp; omega
    rw [h2]
  · refine Finset.sum_congr rfl fun m _ => ?_
    simp only [Fin.val_natAdd]
    have h3 : (⟨56 + m.1, by omega⟩ : Fin 120) = ⟨m.1 + 56, by omega⟩ := by ext; dsimp; omega
    rw [h3]

lemma d8_28_closed_form (p01 p02 p03 p04 p05 p06 p07 p12 p13 p14 p15 p16 p17 p23 p24 p25 p26 p27
    p34 p35 p36 p37 p45 p46 p47 p56 p57 p67
    m01 m02 m03 m04 m05 m06 m07 m12 m13 m14 m15 m16 m17 m23 m24 m25 m26 m27
    m34 m35 m36 m37 m45 m46 m47 m56 m57 m67 : Int)
    (a b : Fin 8) (hle : a.1 ≤ b.1) :
    let cp : List Int := [p01,p02,p03,p04,p05,p06,p07, p12,p13,p14,p15,p16,p17, p23,p24,p25,p26,p27, p34,p35,p36,p37, p45,p46,p47, p56,p57, p67]
    let cm : List Int := [m01,m02,m03,m04,m05,m06,m07, m12,m13,m14,m15,m16,m17, m23,m24,m25,m26,m27, m34,m35,m36,m37, m45,m46,m47, m56,m57, m67]
    (∑ idx : Fin 28,
      let (i, j) := d8Pair idx
      if a = b then (if a.1 = i ∨ a.1 = j then 4 * (cp.getD idx.1 0 + cm.getD idx.1 0) else 0)
      else if (a.1 = i ∧ b.1 = j) ∨ (a.1 = j ∧ b.1 = i) then 4 * (cp.getD idx.1 0 - cm.getD idx.1 0) else 0) =
    match a.1, b.1 with
    | 0, 0 => 4*((p01+m01)+(p02+m02)+(p03+m03)+(p04+m04)+(p05+m05)+(p06+m06)+(p07+m07))
    | 0, 1 => 4*(p01-m01) | 0, 2 => 4*(p02-m02) | 0, 3 => 4*(p03-m03) | 0, 4 => 4*(p04-m04) | 0, 5 => 4*(p05-m05) | 0, 6 => 4*(p06-m06) | 0, 7 => 4*(p07-m07)
    | 1, 1 => 4*((p01+m01)+(p12+m12)+(p13+m13)+(p14+m14)+(p15+m15)+(p16+m16)+(p17+m17))
    | 1, 2 => 4*(p12-m12) | 1, 3 => 4*(p13-m13) | 1, 4 => 4*(p14-m14) | 1, 5 => 4*(p15-m15) | 1, 6 => 4*(p16-m16) | 1, 7 => 4*(p17-m17)
    | 2, 2 => 4*((p02+m02)+(p12+m12)+(p23+m23)+(p24+m24)+(p25+m25)+(p26+m26)+(p27+m27))
    | 2, 3 => 4*(p23-m23) | 2, 4 => 4*(p24-m24) | 2, 5 => 4*(p25-m25) | 2, 6 => 4*(p26-m26) | 2, 7 => 4*(p27-m27)
    | 3, 3 => 4*((p03+m03)+(p13+m13)+(p23+m23)+(p34+m34)+(p35+m35)+(p36+m36)+(p37+m37))
    | 3, 4 => 4*(p34-m34) | 3, 5 => 4*(p35-m35) | 3, 6 => 4*(p36-m36) | 3, 7 => 4*(p37-m37)
    | 4, 4 => 4*((p04+m04)+(p14+m14)+(p24+m24)+(p34+m34)+(p45+m45)+(p46+m46)+(p47+m47))
    | 4, 5 => 4*(p45-m45) | 4, 6 => 4*(p46-m46) | 4, 7 => 4*(p47-m47)
    | 5, 5 => 4*((p05+m05)+(p15+m15)+(p25+m25)+(p35+m35)+(p45+m45)+(p56+m56)+(p57+m57))
    | 5, 6 => 4*(p56-m56) | 5, 7 => 4*(p57-m57)
    | 6, 6 => 4*((p06+m06)+(p16+m16)+(p26+m26)+(p36+m36)+(p46+m46)+(p56+m56)+(p67+m67))
    | 6, 7 => 4*(p67-m67)
    | 7, 7 => 4*((p07+m07)+(p17+m17)+(p27+m27)+(p37+m37)+(p47+m47)+(p57+m57)+(p67+m67))
    | _, _ => 0 := by
  by_cases hab : a = b
  · subst hab
    rcases a with ⟨a, ha⟩
    dsimp only
    interval_cases a <;>
      (simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.val_zero, Fin.val_succ,
        d8Pair, d8PairsList, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        ↓reduceIte, Nat.reduceEqDiff, or_self, or_true, true_or, add_zero, zero_add]; ring)
  · rcases a with ⟨a, ha⟩; rcases b with ⟨b, hb⟩
    have hne : a ≠ b := fun h => hab (Fin.ext h)
    dsimp only at hle ⊢
    interval_cases a <;> interval_cases b <;>
      first
      | omega
      | simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.val_zero, Fin.val_succ, Fin.mk.injEq,
          d8Pair, d8PairsList, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
          ↓reduceIte, Nat.reduceEqDiff, or_self, true_or, and_self, and_false, false_and, add_zero, zero_add]

def halfIntMaskTable (x y : Nat) : Nat :=
  match x, y with
  | 0, 0 => 0 | 0, 1 => 3 | 0, 2 => 5 | 0, 3 => 9 | 0, 4 => 17 | 0, 5 => 33 | 0, 6 => 62 | 0, 7 => 1
  | 1, 1 => 0 | 1, 2 => 6 | 1, 3 => 10 | 1, 4 => 18 | 1, 5 => 34 | 1, 6 => 61 | 1, 7 => 2
  | 2, 2 => 0 | 2, 3 => 12 | 2, 4 => 20 | 2, 5 => 36 | 2, 6 => 59 | 2, 7 => 4
  | 3, 3 => 0 | 3, 4 => 24 | 3, 5 => 40 | 3, 6 => 55 | 3, 7 => 8
  | 4, 4 => 0 | 4, 5 => 48 | 4, 6 => 47 | 4, 7 => 16
  | 5, 5 => 0 | 5, 6 => 31 | 5, 7 => 32
  | 6, 6 => 0 | 6, 7 => 63
  | 7, 7 => 0 | _, _ => 0

lemma halfIntMask_eq_table : ∀ x y : Fin 8, x.1 ≤ y.1 → halfIntMask x y = halfIntMaskTable x.1 y.1 := by
  decide +kernel

theorem assembleSym8Fast_get {mu uSum : Int} {cp cm : List Int} {t : BTree Int} (ht : t.IsFull 6)
    {M : Sym8} (hM : assembleSym8Fast mu uSum cp cm (fwht t) = some M) (a b : Fin 8) :
    M.get a b =
      (∑ v : Fin 120,
        (if v.1 < 28 then cp.getD v.1 0
         else if v.1 < 56 then cm.getD (v.1 - 28) 0
         else t.get 6 (v.1 - 56)) * e8Root2 v a * e8Root2 v b) -
      (if a = b then 2248 * uSum + FOUR_SCALE * mu else 0) := by
  -- Use symmetry to assume a.1 ≤ b.1!
  suffices hle_goal : ∀ x y : Fin 8, x.1 ≤ y.1 →
      M.get x y =
        (∑ v : Fin 120,
          (if v.1 < 28 then cp.getD v.1 0
           else if v.1 < 56 then cm.getD (v.1 - 28) 0
           else t.get 6 (v.1 - 56)) * e8Root2 v x * e8Root2 v y) -
        (if x = y then 2248 * uSum + FOUR_SCALE * mu else 0) by
    by_cases hle : a.1 ≤ b.1
    · exact hle_goal a b hle
    · rw [Sym8.get_symm, hle_goal b a (by omega)]
      have hne1 : ¬ (b = a) := fun h => by subst h; omega
      have hne2 : ¬ (a = b) := fun h => by subst h; omega
      simp only [hne1, hne2, ↓reduceIte]
      congr 1
      refine Finset.sum_congr rfl fun v _ => by ring
  intro x y hle
  rw [sum_e8Root2_120_split]
  have hd8_part :
      (∑ idx : Fin 28,
        ((if idx.1 < 28 then cp.getD idx.1 0 else if idx.1 < 56 then cm.getD (idx.1 - 28) 0 else t.get 6 (idx.1 - 56)) *
           e8Root2 ⟨idx.1, by omega⟩ x * e8Root2 ⟨idx.1, by omega⟩ y +
         (if idx.1 + 28 < 28 then cp.getD (idx.1 + 28) 0 else if idx.1 + 28 < 56 then cm.getD (idx.1 + 28 - 28) 0 else t.get 6 (idx.1 + 28 - 56)) *
           e8Root2 ⟨idx.1 + 28, by omega⟩ x * e8Root2 ⟨idx.1 + 28, by omega⟩ y)) =
      ∑ idx : Fin 28,
        let (i, j) := d8Pair idx
        if x = y then (if x.1 = i ∨ x.1 = j then 4 * (cp.getD idx.1 0 + cm.getD idx.1 0) else 0)
        else if (x.1 = i ∧ y.1 = j) ∨ (x.1 = j ∧ y.1 = i) then 4 * (cp.getD idx.1 0 - cm.getD idx.1 0) else 0 := by
    refine Finset.sum_congr rfl fun idx _ => ?_
    have h1 : idx.1 < 28 := idx.2
    have h2 : ¬ (idx.1 + 28 < 28) := by omega
    have h3 : idx.1 + 28 < 56 := by omega
    have h4 : idx.1 + 28 - 28 = idx.1 := by omega
    simp only [h1, h2, h3, h4, ↓reduceIte]
    exact d8_pair_rank1_eq idx (cp.getD idx.1 0) (cm.getD idx.1 0) x y
  have hhi_part :
      (∑ m : Fin 64,
        (if m.1 + 56 < 28 then cp.getD (m.1 + 56) 0
         else if m.1 + 56 < 56 then cm.getD (m.1 + 56 - 28) 0
         else t.get 6 (m.1 + 56 - 56)) * e8Root2 ⟨m.1 + 56, by omega⟩ x * e8Root2 ⟨m.1 + 56, by omega⟩ y) =
      (fwht t).get6 (halfIntMask x y) := by
    rw [fwht_halfInt_eq ht x y]
    refine Finset.sum_congr rfl fun m _ => ?_
    have h1 : ¬ (m.1 + 56 < 28) := by omega
    have h2 : ¬ (m.1 + 56 < 56) := by omega
    have h3 : m.1 + 56 - 56 = m.1 := by omega
    have hroot : ∀ c : Fin 8, e8Root2 ⟨m.1 + 56, by omega⟩ c = halfIntRoot2 m c := by
      intro c; unfold e8Root2
      simp only [h1, h2, ↓reduceDIte]
      have : (⟨m.1 + 56 - 56, by omega⟩ : Fin 64) = m := by ext; dsimp; omega
      rw [this]
    simp only [h1, h2, h3, ↓reduceIte, hroot x, hroot y]
  rw [hd8_part, hhi_part]
  unfold assembleSym8Fast at hM
  split at hM
  · rename_i p01 p02 p03 p04 p05 p06 p07 p12 p13 p14 p15 p16 p17 p23 p24 p25 p26 p27 p34 p35 p36 p37 p45 p46 p47 p56 p57 p67 m01 m02 m03 m04 m05 m06 m07 m12 m13 m14 m15 m16 m17 m23 m24 m25 m26 m27 m34 m35 m36 m37 m45 m46 m47 m56 m57 m67
    simp only [Option.some.injEq] at hM
    subst hM
    rw [d8_28_closed_form p01 p02 p03 p04 p05 p06 p07 p12 p13 p14 p15 p16 p17 p23 p24 p25 p26 p27
        p34 p35 p36 p37 p45 p46 p47 p56 p57 p67
        m01 m02 m03 m04 m05 m06 m07 m12 m13 m14 m15 m16 m17 m23 m24 m25 m26 m27
        m34 m35 m36 m37 m45 m46 m47 m56 m57 m67 x y hle,
        halfIntMask_eq_table x y hle]
    rcases x with ⟨x, hx⟩; rcases y with ⟨y, hy⟩
    dsimp only at hle ⊢
    interval_cases x <;> interval_cases y <;>
      first
      | omega
      | (simp only [Sym8.get, halfIntMaskTable, Fin.mk.injEq, ↓reduceIte, Nat.reduceEqDiff, sub_zero]; ring)
  · simp at hM

/-! #### 6F. Deduplicated `VertexBST` Checker & Soundness -/

structure DotTrig where
  t : Nat
  fLo : Int
  fHi : Int

instance : Inhabited DotTrig := ⟨⟨0, 0, 0⟩⟩

structure VertexVal where
  q : Vec8I
  d8p : List DotTrig
  d8m : List DotTrig
  hi : BTree DotTrig

def checkD8Dots (trig : BST TrigVal) (q : Vec8I) (isPlus : Bool) :
    List (Nat × Nat) → List DotTrig → Bool
  | [], [] => true
  | (i, j) :: ps, dt :: dts =>
    let exp : Int := if isPlus then 4 * (q.getNat i + q.getNat j) else 4 * (q.getNat j - q.getNat i)
    if Int.ofNat dt.t == exp then
      match BST.lookup trig dt.t with
      | some tv => tv.fLo == dt.fLo && tv.fHi == dt.fHi && checkD8Dots trig q isPlus ps dts
      | none => false
    else false
  | _, _ => false

def checkHiDots (trig : BST TrigVal) (q : Vec8I) : Nat → Int → Int → BTree DotTrig → Bool
  | 0, acc, par, .leaf dt =>
    if Int.ofNat dt.t == 2 * (acc + par * q.c6) then
      match BST.lookup trig dt.t with
      | some tv => tv.fLo == dt.fLo && tv.fHi == dt.fHi
      | none => false
    else false
  | d + 1, acc, par, .node l r =>
    checkHiDots trig q d (acc + q.getNat d) par l &&
    checkHiDots trig q d (acc - q.getNat d) (-par) r
  | _, _, _, _ => false

def checkVertexEntry (trig : BST TrigVal) (_vid : Nat) (vv : VertexVal) : Bool :=
  checkD8Dots trig vv.q true d8PairsList vv.d8p &&
  checkD8Dots trig vv.q false d8PairsList vv.d8m &&
  checkHiDots trig vv.q 6 vv.q.c7 1 vv.hi

lemma checkD8Dots_spec {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T)
    {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    (q : Vec8I) (isPlus : Bool) :
    ∀ (ps : List (Nat × Nat)) (dts : List DotTrig),
      checkD8Dots trig q isPlus ps dts = true →
      dts.length = ps.length ∧
      ∀ (k : Nat) (_hk : k < ps.length),
        let (i, j) := ps.getD k (0, 1)
        let dt := dts.getD k default
        dt.t ≤ D_T ∧
        (dt.t : Int) = (if isPlus then 4 * (q.getNat i + q.getNat j) else 4 * (q.getNat j - q.getNat i)) ∧
        InDyadIv (SCALE_N : ℝ) ⟨dt.fLo, dt.fHi⟩ (fCos ((dt.t : ℝ) / (D_T : ℝ))) := by
  intro ps
  induction ps with
  | nil =>
    intro dts h
    cases dts with
    | nil => exact ⟨rfl, fun k hk => by simp at hk⟩
    | cons _ _ => simp [checkD8Dots] at h
  | cons p ps ih =>
    intro dts h
    cases dts with
    | nil => simp [checkD8Dots] at h
    | cons dt dts =>
      rcases p with ⟨i, j⟩
      unfold checkD8Dots at h
      set exp : Int := if isPlus then 4 * (q.getNat i + q.getNat j) else 4 * (q.getNat j - q.getNat i)
      cases hexp : (Int.ofNat dt.t == exp) with
      | false => simp only [hexp, Bool.false_eq_true, ↓reduceIte] at h
      | true =>
        simp only [hexp, ↓reduceIte] at h
        cases hl : BST.lookup trig dt.t with
        | none => simp [hl] at h
        | some tv =>
          simp only [hl, Bool.and_eq_true, beq_iff_eq] at h
          rcases h with ⟨⟨hfLo, hfHi⟩, hrest⟩
          rcases ih dts hrest with ⟨hlen, hspec⟩
          refine ⟨by simp [hlen], fun k hk => ?_⟩
          cases k with
          | zero =>
            rcases checkTrigBST_sound hD4 hDpos htrig hl with ⟨htle, hfc, _⟩
            refine ⟨htle, ?_, ?_⟩
            · have := eq_of_beq hexp; simpa [Int.ofNat_eq_natCast, exp] using this
            · simp only [List.getD_cons_zero]; rw [← hfLo, ← hfHi]; exact hfc
          | succ k' => simpa only [List.getD_cons_succ] using hspec k' (by simpa using hk)

lemma checkHiDots_spec {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T)
    {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    (q : Vec8I) :
    ∀ (d : Nat) (acc par : Int) (t : BTree DotTrig),
      d ≤ 6 →
      checkHiDots trig q d acc par t = true →
      t.IsFull d ∧
      ∀ (m : Nat),
        let dt := t.get d m
        let sRest := ∑ k : Fin d, bitSign m k.1 * q.getNat k.1
        let pRest := ∏ k : Fin d, bitSign m k.1
        dt.t ≤ D_T ∧
        (dt.t : Int) = 2 * ((acc + sRest) + (par * pRest) * q.c6) ∧
        InDyadIv (SCALE_N : ℝ) ⟨dt.fLo, dt.fHi⟩ (fCos ((dt.t : ℝ) / (D_T : ℝ))) := by
  intro d
  induction d with
  | zero =>
    intro acc par t _ h
    cases t with
    | node _ _ => simp [checkHiDots] at h
    | leaf dt =>
      unfold checkHiDots at h
      cases hexp : (Int.ofNat dt.t == 2 * (acc + par * q.c6)) with
      | false => simp only [hexp, Bool.false_eq_true, ↓reduceIte] at h
      | true =>
        simp only [hexp, ↓reduceIte] at h
        cases hl : BST.lookup trig dt.t with
        | none => simp [hl] at h
        | some tv =>
          simp only [hl, Bool.and_eq_true, beq_iff_eq] at h
          rcases checkTrigBST_sound hD4 hDpos htrig hl with ⟨htle, hfc, _⟩
          refine ⟨.leaf dt, fun m => ⟨htle, ?_, ?_⟩⟩
          · simp only [BTree.get, Finset.univ_eq_empty, Finset.sum_empty, Finset.prod_empty, add_zero, mul_one]
            have := eq_of_beq hexp; simpa [Int.ofNat_eq_natCast] using this
          · simp only [BTree.get]; rw [← h.1, ← h.2]; exact hfc
  | succ d ih =>
    intro acc par t hd h
    cases t with
    | leaf _ => simp [checkHiDots] at h
    | node l r =>
      unfold checkHiDots at h
      simp only [Bool.and_eq_true] at h
      rcases ih (acc + q.getNat d) par l (by omega) h.1 with ⟨hlf, hls⟩
      rcases ih (acc - q.getNat d) (-par) r (by omega) h.2 with ⟨hrf, hrs⟩
      refine ⟨.node hlf hrf, fun m => ?_⟩
      dsimp only [BTree.get]
      have hsum_step : (∑ k : Fin (d + 1), bitSign m k.1 * q.getNat k.1) =
          (∑ k : Fin d, bitSign m k.1 * q.getNat k.1) + bitSign m d * q.getNat d := Fin.sum_univ_castSucc _
      have hprod_step : (∏ k : Fin (d + 1), bitSign m k.1) =
          (∏ k : Fin d, bitSign m k.1) * bitSign m d := Fin.prod_univ_castSucc _
      by_cases hb : (m / 2 ^ d) % 2 = 0
      · have hbt : ((m / 2 ^ d) % 2 == 0) = true := beq_iff_eq.mpr hb
        have hbs : bitSign m d = 1 := by unfold bitSign; simp [hbt]
        simp only [hbt, ↓reduceIte]
        rcases hls m with ⟨htle, heq, hfc⟩
        refine ⟨htle, ?_, hfc⟩
        rw [hsum_step, hprod_step, hbs]; linarith
      · have hbf : ((m / 2 ^ d) % 2 == 0) = false := beq_false_of_ne hb
        have hbs : bitSign m d = -1 := by unfold bitSign; simp [hbf]
        simp only [hbf, Bool.false_eq_true, ↓reduceIte]
        rcases hrs m with ⟨htle, heq, hfc⟩
        refine ⟨htle, ?_, hfc⟩
        rw [hsum_step, hprod_step, hbs]; linarith

/-- Complete VertexBST soundness: every entry matches exact E_8 dot products & fCos bounds! -/
theorem checkVertexBST_sound {D_V D_T : Nat} (hDV : 0 < D_V) (hDT : D_T = 4 * D_V)
    {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    {verts : BST VertexVal} (hverts : BST.all (checkVertexEntry trig) verts = true)
    {vid : Nat} {vv : VertexVal} (hlook : BST.lookup verts vid = some vv)
    {pt : Vec8} (hpt : ∀ c : Fin 8, pt.ofLp c = (vv.q.get c : ℝ) / (D_V : ℝ)) :
    vv.d8p.length = 28 ∧ vv.d8m.length = 28 ∧ vv.hi.IsFull 6 ∧
    (∀ (idx : Fin 28),
      let dt := vv.d8p.getD idx.1 default
      dt.t ≤ D_T ∧ inner ℝ pt (E8PhiPos ⟨idx.1, by omega⟩) = (dt.t : ℝ) / (D_T : ℝ) ∧
      InDyadIv (SCALE_N : ℝ) ⟨dt.fLo, dt.fHi⟩ (fCos ((dt.t : ℝ) / (D_T : ℝ)))) ∧
    (∀ (idx : Fin 28),
      let dt := vv.d8m.getD idx.1 default
      dt.t ≤ D_T ∧ inner ℝ pt (E8PhiPos ⟨idx.1 + 28, by omega⟩) = (dt.t : ℝ) / (D_T : ℝ) ∧
      InDyadIv (SCALE_N : ℝ) ⟨dt.fLo, dt.fHi⟩ (fCos ((dt.t : ℝ) / (D_T : ℝ)))) ∧
    (∀ (m : Fin 64),
      let dt := vv.hi.get 6 m.1
      dt.t ≤ D_T ∧ inner ℝ pt (E8PhiPos ⟨m.1 + 56, by omega⟩) = (dt.t : ℝ) / (D_T : ℝ) ∧
      InDyadIv (SCALE_N : ℝ) ⟨dt.fLo, dt.fHi⟩ (fCos ((dt.t : ℝ) / (D_T : ℝ)))) := by
  have hD4 : D_T % 4 = 0 := by omega
  have hDpos : 0 < D_T := by omega
  have hDVR : (0 : ℝ) < (D_V : ℝ) := Nat.cast_pos.mpr hDV
  have hDTR : (D_T : ℝ) = 4 * (D_V : ℝ) := by exact_mod_cast hDT
  have hspec := BST.lookup_spec hverts hlook
  unfold checkVertexEntry at hspec
  simp only [Bool.and_eq_true] at hspec
  rcases hspec with ⟨⟨hdp, hdm⟩, hhi⟩
  rcases checkD8Dots_spec hD4 hDpos htrig vv.q true d8PairsList vv.d8p hdp with ⟨hlp, hsp⟩
  rcases checkD8Dots_spec hD4 hDpos htrig vv.q false d8PairsList vv.d8m hdm with ⟨hlm, hsm⟩
  rcases checkHiDots_spec hD4 hDpos htrig vv.q 6 vv.q.c7 1 vv.hi le_rfl hhi with ⟨hhif, hhis⟩
  have hplen : d8PairsList.length = 28 := rfl
  rw [hplen] at hlp hlm
  have hd8_inner : ∀ (idx : Fin 28) (isPlus : Bool),
      inner ℝ pt (E8PhiPos (if isPlus then ⟨idx.1, by omega⟩ else ⟨idx.1 + 28, by omega⟩)) =
      (((if isPlus then 4 * (vv.q.getNat (d8Pair idx).1 + vv.q.getNat (d8Pair idx).2)
         else 4 * (vv.q.getNat (d8Pair idx).2 - vv.q.getNat (d8Pair idx).1)) : Int) : ℝ) / (D_T : ℝ) := by
    intro idx isPlus
    have hb := d8Pair_bounds idx
    rcases hpair : d8Pair idx with ⟨i, j⟩
    rw [hpair] at hb
    rw [inner_E8PhiPos]
    have hsum : (∑ c : Fin 8, pt.ofLp c * (e8Root2 (if isPlus then ⟨idx.1, by omega⟩ else ⟨idx.1 + 28, by omega⟩) c : ℝ)) =
        ((if isPlus then 2 * (vv.q.getNat i + vv.q.getNat j) else 2 * (vv.q.getNat j - vv.q.getNat i) : Int) : ℝ) / (D_V : ℝ) := by
      have hi8 : i < 8 := by omega
      have hj8 : j < 8 := hb.2
      let fi : Fin 8 := ⟨i, hi8⟩
      let fj : Fin 8 := ⟨j, hj8⟩
      have hne : fi ≠ fj := fun h => by have := congrArg Fin.val h; dsimp [fi, fj] at this; omega
      have hterm : ∀ c : Fin 8,
          pt.ofLp c * (e8Root2 (if isPlus then ⟨idx.1, by omega⟩ else ⟨idx.1 + 28, by omega⟩) c : ℝ) =
          if c = fi then (if isPlus then 2 else -2) * ((vv.q.get fi : ℝ) / (D_V : ℝ))
          else if c = fj then 2 * ((vv.q.get fj : ℝ) / (D_V : ℝ)) else 0 := by
        intro c
        rw [hpt c]
        cases isPlus
        · unfold e8Root2
          have hge : ¬ (idx.1 + 28 < 28) := by omega
          have hlt : idx.1 + 28 < 56 := by omega
          have hsub : (⟨idx.1 + 28 - 28, by omega⟩ : Fin 28) = idx := by ext; simp
          simp only [Bool.false_eq_true, ↓reduceIte, hge, ↓reduceDIte, hlt, hsub, hpair, beq_iff_eq]
          by_cases hci : c = fi
          · subst hci; simp [fi]; ring
          · have hci' : c.1 ≠ i := fun h => hci (Fin.ext h)
            by_cases hcj : c = fj
            · subst hcj; have hji : j ≠ i := by omega
              simp [fi, fj, hne.symm, hji]; ring
            · have hcj' : c.1 ≠ j := fun h => hcj (Fin.ext h)
              simp [hci, hcj, hci', hcj']
        · unfold e8Root2
          have hlt : idx.1 < 28 := idx.2
          simp only [↓reduceIte, hlt, ↓reduceDIte, hpair, beq_iff_eq]
          by_cases hci : c = fi
          · subst hci; simp [fi]; ring
          · have hci' : c.1 ≠ i := fun h => hci (Fin.ext h)
            by_cases hcj : c = fj
            · subst hcj; have hji : j ≠ i := by omega
              simp [fi, fj, hne.symm, hji]; ring
            · have hcj' : c.1 ≠ j := fun h => hcj (Fin.ext h)
              simp [hci, hcj, hci', hcj']
      simp_rw [hterm]
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ fi)]
      rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ fj⟩)]
      have hrest : ∑ x ∈ (Finset.univ.erase fi).erase fj,
          (if x = fi then (if isPlus then (2 : ℝ) else -2) * ((vv.q.get fi : ℝ) / (D_V : ℝ))
           else if x = fj then 2 * ((vv.q.get fj : ℝ) / (D_V : ℝ)) else 0) = 0 := by
        refine Finset.sum_eq_zero fun x hx => ?_
        have h1 : x ≠ fj := (Finset.mem_erase.mp hx).1
        have h2 : x ≠ fi := (Finset.mem_erase.mp (Finset.mem_erase.mp hx).2).1
        simp [h1, h2]
      rw [hrest, add_zero]
      simp only [↓reduceIte, hne.symm, ← Vec8I.getNat_eq vv.q fi, ← Vec8I.getNat_eq vv.q fj]
      cases isPlus <;> simp only [Bool.false_eq_true, ↓reduceIte, Int.cast_mul, Int.cast_add, Int.cast_sub, Int.cast_ofNat] <;> ring
    rw [hsum, hDTR]
    have hne : (D_V : ℝ) ≠ 0 := hDVR.ne'
    cases isPlus <;> simp only [Bool.false_eq_true, ↓reduceIte, Int.cast_mul, Int.cast_add, Int.cast_sub, Int.cast_ofNat] <;>
      field_simp
  refine ⟨hlp, hlm, hhif, ?_, ?_, ?_⟩
  · intro idx
    have hk : idx.1 < d8PairsList.length := by rw [hplen]; exact idx.2
    rcases hsp idx.1 hk with ⟨htle, hteq, hfc⟩
    refine ⟨htle, ?_, hfc⟩
    have hin := hd8_inner idx true
    simp only [↓reduceIte] at hin hteq
    have hteq' : ((vv.d8p.getD idx.1 default).t : Int) =
        4 * (vv.q.getNat (d8Pair idx).1 + vv.q.getNat (d8Pair idx).2) := hteq
    rw [hin, ← hteq', Int.cast_natCast]
  · intro idx
    have hk : idx.1 < d8PairsList.length := by rw [hplen]; exact idx.2
    rcases hsm idx.1 hk with ⟨htle, hteq, hfc⟩
    refine ⟨htle, ?_, hfc⟩
    have hin := hd8_inner idx false
    simp only [Bool.false_eq_true, ↓reduceIte] at hin hteq
    have hteq' : ((vv.d8m.getD idx.1 default).t : Int) =
        4 * (vv.q.getNat (d8Pair idx).2 - vv.q.getNat (d8Pair idx).1) := hteq
    rw [hin, ← hteq', Int.cast_natCast]
  · intro m
    rcases hhis m.1 with ⟨htle, hteq, hfc⟩
    refine ⟨htle, ?_, hfc⟩
    rw [inner_E8PhiPos]
    have hdot_int : (∑ c : Fin 8, (vv.q.get c : ℝ) * (e8Root2 ⟨m.1 + 56, by omega⟩ c : ℝ)) =
        (((vv.q.c7 + ∑ k : Fin 6, bitSign m.1 k.1 * vv.q.getNat k.1) +
          (1 * ∏ k : Fin 6, bitSign m.1 k.1) * vv.q.c6 : Int) : ℝ) := by
      have hroot : ∀ c : Fin 8, e8Root2 ⟨m.1 + 56, by omega⟩ c = halfIntRoot2 m c := by
        intro c; unfold e8Root2
        have h1 : ¬ (m.1 + 56 < 28) := by omega
        have h2 : ¬ (m.1 + 56 < 56) := by omega
        simp only [h1, h2, ↓reduceDIte]
        have : (⟨m.1 + 56 - 56, by omega⟩ : Fin 64) = m := by ext; dsimp; omega
        rw [this]
      simp_rw [← Vec8I.getNat_eq, hroot, Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.prod_univ_succ, Fin.prod_univ_zero]
      simp only [Vec8I.getNat, halfIntRoot2, Fin.val_zero, Fin.val_succ,
        Nat.reduceAdd, beq_iff_eq, Nat.reduceEqDiff,
        one_mul, mul_one, add_zero, Int.cast_add, Int.cast_mul]
      norm_num; ring
    have hsum : (∑ c : Fin 8, pt.ofLp c * (e8Root2 ⟨m.1 + 56, by omega⟩ c : ℝ)) =
        (∑ c : Fin 8, (vv.q.get c : ℝ) * (e8Root2 ⟨m.1 + 56, by omega⟩ c : ℝ)) / (D_V : ℝ) := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun c _ => by rw [hpt c]; ring
    rw [hsum, hdot_int, hDTR]
    have hteqR : ((vv.hi.get 6 m.1).t : ℝ) =
        2 * (((vv.q.c7 + ∑ k : Fin 6, bitSign m.1 k.1 * vv.q.getNat k.1) +
              (1 * ∏ k : Fin 6, bitSign m.1 k.1) * vv.q.c6 : Int) : ℝ) := by
      have h := congrArg (Int.cast (R := ℝ)) hteq
      simpa only [Int.cast_natCast, Int.cast_mul, Int.cast_ofNat] using h
    rw [hteqR]
    have hne : (D_V : ℝ) ≠ 0 := hDVR.ne'
    field_simp; ring

/-! #### 6G. Fast Loewner Leaf Checker (`rootLU`, `rootCU`, `buildD8List`, `buildHi9`, `checkLoewnerLeaf`) & Soundness -/

def rootLU (D_T : Nat) (trig : BST TrigVal) (mix : BST MixVal)
    (d0 d1 d2 d3 d4 d5 d6 d7 d8 : DotTrig) : Option (Vec9I × Vec9I) :=
  let a := min d0.t (min d1.t (min d2.t (min d3.t (min d4.t (min d5.t (min d6.t (min d7.t d8.t)))))))
  let b := max d0.t (max d1.t (max d2.t (max d3.t (max d4.t (max d5.t (max d6.t (max d7.t d8.t)))))))
  let q1 := D_T / 4
  let q3 := 3 * q1
  if a == b then
    some (⟨d0.fLo, d1.fLo, d2.fLo, d3.fLo, d4.fLo, d5.fLo, d6.fLo, d7.fLo, d8.fLo⟩,
          ⟨d0.fHi, d1.fHi, d2.fHi, d3.fHi, d4.fHi, d5.fHi, d6.fHi, d7.fHi, d8.fHi⟩)
  else if b ≤ q1 || q3 ≤ a then
    if (a + b) % 2 != 0 then none
    else
      let m := (a + b) / 2
      match BST.lookup trig m with
      | none => none
      | some mv =>
        let lo (tj : Nat) := evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat tj - Int.ofNat m) D_T
        some (⟨lo d0.t, lo d1.t, lo d2.t, lo d3.t, lo d4.t, lo d5.t, lo d6.t, lo d7.t, lo d8.t⟩,
              ⟨d0.fHi, d1.fHi, d2.fHi, d3.fHi, d4.fHi, d5.fHi, d6.fHi, d7.fHi, d8.fHi⟩)
  else if q1 ≤ a && b ≤ q3 then
    if (a + b) % 2 != 0 then none
    else
      let m := (a + b) / 2
      match BST.lookup trig m with
      | none => none
      | some mv =>
        let hi (tj : Nat) := evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat tj - Int.ofNat m) D_T
        some (⟨d0.fLo, d1.fLo, d2.fLo, d3.fLo, d4.fLo, d5.fLo, d6.fLo, d7.fLo, d8.fLo⟩,
              ⟨hi d0.t, hi d1.t, hi d2.t, hi d3.t, hi d4.t, hi d5.t, hi d6.t, hi d7.t, hi d8.t⟩)
  else
    match BST.lookup mix (a * (D_T + 1) + b) with
    | none => none
    | some mv =>
      let lo (tj : Nat) := evalLinLo mv.p mv.qL tj D_T
      let hi (tj : Nat) := evalLinHi mv.p mv.qU tj D_T
      some (⟨lo d0.t, lo d1.t, lo d2.t, lo d3.t, lo d4.t, lo d5.t, lo d6.t, lo d7.t, lo d8.t⟩,
            ⟨hi d0.t, hi d1.t, hi d2.t, hi d3.t, hi d4.t, hi d5.t, hi d6.t, hi d7.t, hi d8.t⟩)

def rootCU (D_T : Nat) (trig : BST TrigVal) (mix : BST MixVal)
    (d0 d1 d2 d3 d4 d5 d6 d7 d8 : DotTrig) : Option (Vec9I × Vec9I) :=
  match rootLU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 with
  | none => none
  | some (lv, uv) =>
    match forceVec9Opt uv with
    | none => none
    | some uv' =>
      match forceVec9Opt ⟨4536*lv.x0+281*uv'.x0, 4536*lv.x1+281*uv'.x1, 4536*lv.x2+281*uv'.x2,
                          4536*lv.x3+281*uv'.x3, 4536*lv.x4+281*uv'.x4, 4536*lv.x5+281*uv'.x5,
                          4536*lv.x6+281*uv'.x6, 4536*lv.x7+281*uv'.x7, 4536*lv.x8+281*uv'.x8⟩ with
      | none => none
      | some cv' => some (cv', uv')

lemma rootCU_spec {D_T : Nat} {trig : BST TrigVal} {mix : BST MixVal}
    {d0 d1 d2 d3 d4 d5 d6 d7 d8 : DotTrig} {cv uv : Vec9I}
    (h : rootCU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 = some (cv, uv)) :
    ∃ lv : Vec9I, rootLU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 = some (lv, uv) ∧
      ∀ j : Fin 9, cv.get j = 4536 * lv.get j + 281 * uv.get j := by
  unfold rootCU at h
  cases hlu : rootLU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 with
  | none => simp [hlu] at h
  | some p =>
    rcases p with ⟨lv, uv0⟩
    simp only [hlu, forceVec9Opt_eq, Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    refine ⟨lv, rfl, fun j => by fin_cases j <;> rfl⟩

lemma convex_combo_bounds {ts : Fin 9 → ℝ} {a b : ℝ}
    (hlo : ∀ j, a ≤ ts j) (hhi : ∀ j, ts j ≤ b)
    {α : Fin 9 → ℝ} (hα_nn : ∀ j, 0 ≤ α j) (hα_sum : ∑ j, α j = 1) :
    a ≤ (∑ j : Fin 9, α j * ts j) ∧ (∑ j : Fin 9, α j * ts j) ≤ b := by
  constructor
  · calc a = (∑ j : Fin 9, α j) * a := by rw [hα_sum, one_mul]
      _ = ∑ j : Fin 9, α j * a := Finset.sum_mul ..
      _ ≤ ∑ j : Fin 9, α j * ts j := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hlo j) (hα_nn j)
  · calc (∑ j : Fin 9, α j * ts j) ≤ ∑ j : Fin 9, α j * b :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hhi j) (hα_nn j)
      _ = (∑ j : Fin 9, α j) * b := (Finset.sum_mul ..).symm
      _ = b := by rw [hα_sum, one_mul]

lemma rootLU_sound {D_T : Nat} (hD4 : D_T % 4 = 0) (hDpos : 0 < D_T)
    {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    {mix : BST MixVal} (hmix : BST.all (checkMixEntry D_T trig) mix = true)
    {d0 d1 d2 d3 d4 d5 d6 d7 d8 : DotTrig}
    (hd : let dFn : Fin 9 → DotTrig := fun j => match j with
            | ⟨0,_⟩ => d0 | ⟨1,_⟩ => d1 | ⟨2,_⟩ => d2 | ⟨3,_⟩ => d3 | ⟨4,_⟩ => d4
            | ⟨5,_⟩ => d5 | ⟨6,_⟩ => d6 | ⟨7,_⟩ => d7 | ⟨8,_⟩ => d8
          ∀ j : Fin 9, (dFn j).t ≤ D_T ∧
            InDyadIv (SCALE_N : ℝ) ⟨(dFn j).fLo, (dFn j).fHi⟩ (fCos (((dFn j).t : ℝ) / (D_T : ℝ))))
    {Lv Uv : Vec9I}
    (hres : rootLU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 = some (Lv, Uv)) :
    let dFn : Fin 9 → DotTrig := fun j => match j with
      | ⟨0,_⟩ => d0 | ⟨1,_⟩ => d1 | ⟨2,_⟩ => d2 | ⟨3,_⟩ => d3 | ⟨4,_⟩ => d4
      | ⟨5,_⟩ => d5 | ⟨6,_⟩ => d6 | ⟨7,_⟩ => d7 | ⟨8,_⟩ => d8
    ∀ (α : Fin 9 → ℝ), (∀ j, 0 ≤ α j) → (∑ j, α j = 1) →
      (∑ j : Fin 9, α j * ((Lv.get j : ℝ) / (SCALE_N : ℝ))) ≤
        fCos (∑ j : Fin 9, α j * (((dFn j).t : ℝ) / (D_T : ℝ))) ∧
      fCos (∑ j : Fin 9, α j * (((dFn j).t : ℝ) / (D_T : ℝ))) ≤
        ∑ j : Fin 9, α j * ((Uv.get j : ℝ) / (SCALE_N : ℝ)) := by
  intro dFn α hα_nn hα_sum
  unfold rootLU at hres; dsimp only at hres
  set a := min d0.t (min d1.t (min d2.t (min d3.t (min d4.t (min d5.t (min d6.t (min d7.t d8.t)))))))
  set b := max d0.t (max d1.t (max d2.t (max d3.t (max d4.t (max d5.t (max d6.t (max d7.t d8.t)))))))
  set q1 := D_T / 4
  set q3 := 3 * q1
  have hDR : (0 : ℝ) < (D_T : ℝ) := Nat.cast_pos.mpr hDpos
  have hq1R : (q1 : ℝ) / (D_T : ℝ) = 1 / 4 := nat_div_q1_eq hD4 hDpos
  have hq3R : (q3 : ℝ) / (D_T : ℝ) = 3 / 4 := nat_div_q3_eq hD4 hDpos
  have ha_le : ∀ j : Fin 9, a ≤ (dFn j).t := by
    intro j; fin_cases j <;> simp [dFn, a, min_le_iff]
  have hle_b : ∀ j : Fin 9, (dFn j).t ≤ b := by
    intro j; fin_cases j <;> simp [dFn, b, le_max_iff]
  have hb_le_D : b ≤ D_T := by
    simp only [b, max_le_iff]
    exact ⟨(hd 0).1, (hd 1).1, (hd 2).1, (hd 3).1, (hd 4).1, (hd 5).1, (hd 6).1, (hd 7).1, (hd 8).1⟩
  have hts_lo : ∀ j : Fin 9, (a : ℝ) / (D_T : ℝ) ≤ ((dFn j).t : ℝ) / (D_T : ℝ) := fun j =>
    div_le_div_of_nonneg_right (Nat.cast_le.mpr (ha_le j)) hDR.le
  have hts_hi : ∀ j : Fin 9, ((dFn j).t : ℝ) / (D_T : ℝ) ≤ (b : ℝ) / (D_T : ℝ) := fun j =>
    div_le_div_of_nonneg_right (Nat.cast_le.mpr (hle_b j)) hDR.le
  have hcombo := convex_combo_bounds hts_lo hts_hi hα_nn hα_sum
  set tbar : ℝ := ∑ j : Fin 9, α j * (((dFn j).t : ℝ) / (D_T : ℝ))
  have hfLo_le : ∀ j : Fin 9, ((dFn j).fLo : ℝ) / (SCALE_N : ℝ) ≤ fCos (((dFn j).t : ℝ) / (D_T : ℝ)) :=
    fun j => (hd j).2.1
  have hfHi_ge : ∀ j : Fin 9, fCos (((dFn j).t : ℝ) / (D_T : ℝ)) ≤ ((dFn j).fHi : ℝ) / (SCALE_N : ℝ) :=
    fun j => (hd j).2.2
  by_cases hab_eq : a = b
  · have hbeq : (a == b) = true := beq_iff_eq.mpr hab_eq
    simp only [hbeq, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hres
    rcases hres with ⟨rfl, rfl⟩
    have ht_eq : ∀ j : Fin 9, ((dFn j).t : ℝ) / (D_T : ℝ) = tbar := fun j => by
      have h1 : (a : ℝ) / (D_T : ℝ) ≤ ((dFn j).t : ℝ) / (D_T : ℝ) := hts_lo j
      have h2 : ((dFn j).t : ℝ) / (D_T : ℝ) ≤ (a : ℝ) / (D_T : ℝ) := by rw [hab_eq]; exact hts_hi j
      have h3 : (a : ℝ) / (D_T : ℝ) ≤ tbar := hcombo.1
      have h4 : tbar ≤ (a : ℝ) / (D_T : ℝ) := by rw [hab_eq]; exact hcombo.2
      linarith
    have hLv_eq : ∀ j : Fin 9, (Vec9I.mk d0.fLo d1.fLo d2.fLo d3.fLo d4.fLo d5.fLo d6.fLo d7.fLo d8.fLo).get j = (dFn j).fLo := by
      intro j; fin_cases j <;> rfl
    have hUv_eq : ∀ j : Fin 9, (Vec9I.mk d0.fHi d1.fHi d2.fHi d3.fHi d4.fHi d5.fHi d6.fHi d7.fHi d8.fHi).get j = (dFn j).fHi := by
      intro j; fin_cases j <;> rfl
    constructor
    · calc (∑ j : Fin 9, α j * (((Vec9I.mk d0.fLo d1.fLo d2.fLo d3.fLo d4.fLo d5.fLo d6.fLo d7.fLo d8.fLo).get j : ℝ) / (SCALE_N : ℝ)))
          ≤ ∑ j : Fin 9, α j * fCos tbar := Finset.sum_le_sum fun j _ => by
              rw [hLv_eq j, ← ht_eq j]; exact mul_le_mul_of_nonneg_left (hfLo_le j) (hα_nn j)
        _ = (∑ j : Fin 9, α j) * fCos tbar := (Finset.sum_mul ..).symm
        _ = fCos tbar := by rw [hα_sum, one_mul]
    · calc fCos tbar = (∑ j : Fin 9, α j) * fCos tbar := by rw [hα_sum, one_mul]
        _ = ∑ j : Fin 9, α j * fCos tbar := Finset.sum_mul ..
        _ ≤ ∑ j : Fin 9, α j * (((Vec9I.mk d0.fHi d1.fHi d2.fHi d3.fHi d4.fHi d5.fHi d6.fHi d7.fHi d8.fHi).get j : ℝ) / (SCALE_N : ℝ)) :=
            Finset.sum_le_sum fun j _ => by
              rw [hUv_eq j, ← ht_eq j]; exact mul_le_mul_of_nonneg_left (hfHi_ge j) (hα_nn j)
  · have hbeq : (a == b) = false := beq_false_of_ne hab_eq
    have hab_lt : a < b := by have := le_trans (ha_le 0) (hle_b 0); omega
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hres
    by_cases hconv : b ≤ q1 ∨ q3 ≤ a
    · have hconvB : (decide (b ≤ q1) || decide (q3 ≤ a)) = true := by rcases hconv with h | h <;> simp [h]
      simp only [hconvB, ↓reduceIte] at hres
      by_cases hev : (a + b) % 2 = 0
      · have hneB : ((a + b) % 2 != 0) = false := by simp [hev]
        simp only [hneB, Bool.false_eq_true, ↓reduceIte] at hres
        set m := (a + b) / 2
        have hm_bounds : a ≤ m ∧ m ≤ b := by omega
        cases hlm : BST.lookup trig m with
        | none => simp [hlm] at hres
        | some mv =>
          simp only [hlm, Option.some.injEq, Prod.mk.injEq] at hres
          rcases hres with ⟨rfl, rfl⟩
          rcases checkTrigBST_sound hD4 hDpos htrig hlm with ⟨_, hfm, hfpm⟩
          set Lv0 : Vec9I := Vec9I.mk
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d0.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d1.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d2.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d3.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d4.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d5.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d6.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d7.t - Int.ofNat m) D_T)
            (evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat d8.t - Int.ofNat m) D_T)
          set Uv0 : Vec9I := Vec9I.mk d0.fHi d1.fHi d2.fHi d3.fHi d4.fHi d5.fHi d6.fHi d7.fHi d8.fHi
          have hL_j : ∀ j : Fin 9, (Lv0.get j : ℝ) / (SCALE_N : ℝ) ≤
              fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ) - (m : ℝ) / (D_T : ℝ)) := by
            intro j
            have hget : Lv0.get j = evalTanLo mv.fLo mv.fpLo mv.fpHi (Int.ofNat (dFn j).t - Int.ofNat m) D_T := by
              fin_cases j <;> rfl
            rw [hget]; exact evalTanLo_sound hDpos hfm hfpm
          have hU_j : ∀ j : Fin 9, fCos (((dFn j).t : ℝ) / (D_T : ℝ)) ≤ (Uv0.get j : ℝ) / (SCALE_N : ℝ) := by
            intro j
            have hget : Uv0.get j = (dFn j).fHi := by fin_cases j <;> rfl
            rw [hget]; exact hfHi_ge j
          have htan_lin :
              (∑ j : Fin 9, α j * (fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ) - (m : ℝ) / (D_T : ℝ)))) =
              fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (tbar - (m : ℝ) / (D_T : ℝ)) := by
            have hstep : ∀ j : Fin 9,
                α j * (fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ) - (m : ℝ) / (D_T : ℝ))) =
                α j * (fCos ((m : ℝ) / (D_T : ℝ)) - fpCos ((m : ℝ) / (D_T : ℝ)) * ((m : ℝ) / (D_T : ℝ))) +
                fpCos ((m : ℝ) / (D_T : ℝ)) * (α j * (((dFn j).t : ℝ) / (D_T : ℝ))) := fun j => by ring
            simp_rw [hstep, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, hα_sum, one_mul]; ring
          have hL_sum : (∑ j : Fin 9, α j * ((Lv0.get j : ℝ) / (SCALE_N : ℝ))) ≤
              fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (tbar - (m : ℝ) / (D_T : ℝ)) := by
            rw [← htan_lin]
            exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hL_j j) (hα_nn j)
          have hmR : (a : ℝ) / (D_T : ℝ) ≤ (m : ℝ) / (D_T : ℝ) ∧ (m : ℝ) / (D_T : ℝ) ≤ (b : ℝ) / (D_T : ℝ) :=
            ⟨div_le_div_of_nonneg_right (Nat.cast_le.mpr hm_bounds.1) hDR.le,
             div_le_div_of_nonneg_right (Nat.cast_le.mpr hm_bounds.2) hDR.le⟩
          rcases hconv with hbq1 | hq3a
          · have hbR : (b : ℝ) / (D_T : ℝ) ≤ 1 / 4 := by rw [← hq1R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hbq1) hDR.le
            have htan := fCos_tan_le_of_monotoneOn fpCos_monotoneOn_I1
              ⟨by positivity, le_trans hmR.2 hbR⟩ ⟨le_trans (by positivity) hcombo.1, le_trans hcombo.2 hbR⟩
            have hjensen : fCos tbar ≤ ∑ j : Fin 9, α j * fCos (((dFn j).t : ℝ) / (D_T : ℝ)) := by
              simpa [tbar, smul_eq_mul] using
                fCos_convex_I1.map_sum_le (t := Finset.univ) (w := α) (p := fun j => ((dFn j).t : ℝ) / (D_T : ℝ))
                  (fun j _ => hα_nn j) hα_sum (fun j _ => ⟨by positivity, le_trans (hts_hi j) hbR⟩)
            exact ⟨le_trans hL_sum htan, le_trans hjensen (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hU_j j) (hα_nn j))⟩
          · have haR : 3 / 4 ≤ (a : ℝ) / (D_T : ℝ) := by rw [← hq3R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hq3a) hDR.le
            have hbR : (b : ℝ) / (D_T : ℝ) ≤ 1 := by rw [div_le_one hDR]; exact Nat.cast_le.mpr hb_le_D
            have htan := fCos_tan_le_of_monotoneOn fpCos_monotoneOn_I3
              ⟨le_trans haR hmR.1, le_trans hmR.2 hbR⟩ ⟨le_trans haR hcombo.1, le_trans hcombo.2 hbR⟩
            have hjensen : fCos tbar ≤ ∑ j : Fin 9, α j * fCos (((dFn j).t : ℝ) / (D_T : ℝ)) := by
              simpa [tbar, smul_eq_mul] using
                fCos_convex_I3.map_sum_le (t := Finset.univ) (w := α) (p := fun j => ((dFn j).t : ℝ) / (D_T : ℝ))
                  (fun j _ => hα_nn j) hα_sum (fun j _ => ⟨le_trans haR (hts_lo j), le_trans (hts_hi j) hbR⟩)
            exact ⟨le_trans hL_sum htan, le_trans hjensen (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hU_j j) (hα_nn j))⟩
      · have hodd : (a + b) % 2 = 1 := by omega
        have hneB : ((a + b) % 2 != 0) = true := by simp [hodd]
        simp [hneB] at hres
    · push Not at hconv
      have hconvB : (decide (b ≤ q1) || decide (q3 ≤ a)) = false := by
        simp [Nat.not_le.mpr (by omega : q1 < b), Nat.not_le.mpr (by omega : a < q3)]
      simp only [hconvB, Bool.false_eq_true, ↓reduceIte] at hres
      by_cases hconc : q1 ≤ a ∧ b ≤ q3
      · have hconcB : (decide (q1 ≤ a) && decide (b ≤ q3)) = true := by simp [hconc.1, hconc.2]
        simp only [hconcB, ↓reduceIte] at hres
        by_cases hev : (a + b) % 2 = 0
        · have hneB : ((a + b) % 2 != 0) = false := by simp [hev]
          simp only [hneB, Bool.false_eq_true, ↓reduceIte] at hres
          set m := (a + b) / 2
          have hm_bounds : a ≤ m ∧ m ≤ b := by omega
          cases hlm : BST.lookup trig m with
          | none => simp [hlm] at hres
          | some mv =>
            simp only [hlm, Option.some.injEq, Prod.mk.injEq] at hres
            rcases hres with ⟨rfl, rfl⟩
            rcases checkTrigBST_sound hD4 hDpos htrig hlm with ⟨_, hfm, hfpm⟩
            set Lv0 : Vec9I := Vec9I.mk d0.fLo d1.fLo d2.fLo d3.fLo d4.fLo d5.fLo d6.fLo d7.fLo d8.fLo
            set Uv0 : Vec9I := Vec9I.mk
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d0.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d1.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d2.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d3.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d4.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d5.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d6.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d7.t - Int.ofNat m) D_T)
              (evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat d8.t - Int.ofNat m) D_T)
            have hL_j : ∀ j : Fin 9, (Lv0.get j : ℝ) / (SCALE_N : ℝ) ≤ fCos (((dFn j).t : ℝ) / (D_T : ℝ)) := by
              intro j
              have hget : Lv0.get j = (dFn j).fLo := by fin_cases j <;> rfl
              rw [hget]; exact hfLo_le j
            have hU_j : ∀ j : Fin 9,
                fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ) - (m : ℝ) / (D_T : ℝ)) ≤
                (Uv0.get j : ℝ) / (SCALE_N : ℝ) := by
              intro j
              have hget : Uv0.get j = evalTanHi mv.fHi mv.fpLo mv.fpHi (Int.ofNat (dFn j).t - Int.ofNat m) D_T := by
                fin_cases j <;> rfl
              rw [hget]; exact evalTanHi_sound hDpos hfm hfpm
            have htan_lin :
                (∑ j : Fin 9, α j * (fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ) - (m : ℝ) / (D_T : ℝ)))) =
                fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (tbar - (m : ℝ) / (D_T : ℝ)) := by
              have hstep : ∀ j : Fin 9,
                  α j * (fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ) - (m : ℝ) / (D_T : ℝ))) =
                  α j * (fCos ((m : ℝ) / (D_T : ℝ)) - fpCos ((m : ℝ) / (D_T : ℝ)) * ((m : ℝ) / (D_T : ℝ))) +
                  fpCos ((m : ℝ) / (D_T : ℝ)) * (α j * (((dFn j).t : ℝ) / (D_T : ℝ))) := fun j => by ring
              simp_rw [hstep, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, hα_sum, one_mul]; ring
            have haR : 1 / 4 ≤ (a : ℝ) / (D_T : ℝ) := by rw [← hq1R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hconc.1) hDR.le
            have hbR : (b : ℝ) / (D_T : ℝ) ≤ 3 / 4 := by rw [← hq3R]; exact div_le_div_of_nonneg_right (Nat.cast_le.mpr hconc.2) hDR.le
            have hmR : (a : ℝ) / (D_T : ℝ) ≤ (m : ℝ) / (D_T : ℝ) ∧ (m : ℝ) / (D_T : ℝ) ≤ (b : ℝ) / (D_T : ℝ) :=
              ⟨div_le_div_of_nonneg_right (Nat.cast_le.mpr hm_bounds.1) hDR.le,
               div_le_div_of_nonneg_right (Nat.cast_le.mpr hm_bounds.2) hDR.le⟩
            have hjensen : (∑ j : Fin 9, α j * fCos (((dFn j).t : ℝ) / (D_T : ℝ))) ≤ fCos tbar := by
              simpa [tbar, smul_eq_mul] using
                fCos_concave_I2.le_map_sum (t := Finset.univ) (w := α) (p := fun j => ((dFn j).t : ℝ) / (D_T : ℝ))
                  (fun j _ => hα_nn j) hα_sum (fun j _ => ⟨le_trans haR (hts_lo j), le_trans (hts_hi j) hbR⟩)
            have htan := fCos_le_tan_of_antitoneOn fpCos_antitoneOn_I2
              ⟨le_trans haR hmR.1, le_trans hmR.2 hbR⟩ ⟨le_trans haR hcombo.1, le_trans hcombo.2 hbR⟩
            have hU_sum : fCos ((m : ℝ) / (D_T : ℝ)) + fpCos ((m : ℝ) / (D_T : ℝ)) * (tbar - (m : ℝ) / (D_T : ℝ)) ≤
                ∑ j : Fin 9, α j * ((Uv0.get j : ℝ) / (SCALE_N : ℝ)) := by
              rw [← htan_lin]
              exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hU_j j) (hα_nn j)
            exact ⟨le_trans (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hL_j j) (hα_nn j)) hjensen,
                   le_trans htan hU_sum⟩
        · have hodd : (a + b) % 2 = 1 := by omega
          have hneB : ((a + b) % 2 != 0) = true := by simp [hodd]
          simp [hneB] at hres
      · have hconcB : (decide (q1 ≤ a) && decide (b ≤ q3)) = false := by
          simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]; tauto
        simp only [hconcB, Bool.false_eq_true, ↓reduceIte] at hres
        cases hlm : BST.lookup mix (a * (D_T + 1) + b) with
        | none => simp [hlm] at hres
        | some mv =>
          simp only [hlm, Option.some.injEq, Prod.mk.injEq] at hres
          rcases hres with ⟨rfl, rfl⟩
          have hmix_b := checkMixBST_sound hD4 hDpos htrig hmix hab_lt hb_le_D hlm tbar hcombo.1 hcombo.2
          set Lv0 : Vec9I := Vec9I.mk
            (evalLinLo mv.p mv.qL d0.t D_T) (evalLinLo mv.p mv.qL d1.t D_T) (evalLinLo mv.p mv.qL d2.t D_T)
            (evalLinLo mv.p mv.qL d3.t D_T) (evalLinLo mv.p mv.qL d4.t D_T) (evalLinLo mv.p mv.qL d5.t D_T)
            (evalLinLo mv.p mv.qL d6.t D_T) (evalLinLo mv.p mv.qL d7.t D_T) (evalLinLo mv.p mv.qL d8.t D_T)
          set Uv0 : Vec9I := Vec9I.mk
            (evalLinHi mv.p mv.qU d0.t D_T) (evalLinHi mv.p mv.qU d1.t D_T) (evalLinHi mv.p mv.qU d2.t D_T)
            (evalLinHi mv.p mv.qU d3.t D_T) (evalLinHi mv.p mv.qU d4.t D_T) (evalLinHi mv.p mv.qU d5.t D_T)
            (evalLinHi mv.p mv.qU d6.t D_T) (evalLinHi mv.p mv.qU d7.t D_T) (evalLinHi mv.p mv.qU d8.t D_T)
          have hL_j : ∀ j : Fin 9, (Lv0.get j : ℝ) / (SCALE_N : ℝ) ≤
              ((mv.p : ℝ) / (SCALE_N : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ)) + (mv.qL : ℝ) / (SCALE_N : ℝ) := by
            intro j
            have hget : Lv0.get j = evalLinLo mv.p mv.qL (dFn j).t D_T := by fin_cases j <;> rfl
            rw [hget]; exact evalLinLo_sound mv.p mv.qL (dFn j).t D_T hDpos
          have hU_j : ∀ j : Fin 9,
              ((mv.p : ℝ) / (SCALE_N : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ)) + (mv.qU : ℝ) / (SCALE_N : ℝ) ≤
              (Uv0.get j : ℝ) / (SCALE_N : ℝ) := by
            intro j
            have hget : Uv0.get j = evalLinHi mv.p mv.qU (dFn j).t D_T := by fin_cases j <;> rfl
            rw [hget]; exact evalLinHi_sound mv.p mv.qU (dFn j).t D_T hDpos
          have hlin_sum : ∀ (pR qR : ℝ),
              (∑ j : Fin 9, α j * (pR * (((dFn j).t : ℝ) / (D_T : ℝ)) + qR)) = pR * tbar + qR := by
            intro pR qR
            have hstep : ∀ j : Fin 9, α j * (pR * (((dFn j).t : ℝ) / (D_T : ℝ)) + qR) =
                pR * (α j * (((dFn j).t : ℝ) / (D_T : ℝ))) + α j * qR := fun j => by ring
            simp_rw [hstep, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hα_sum, one_mul]; rfl
          constructor
          · calc _ ≤ ∑ j : Fin 9, α j * (((mv.p : ℝ) / (SCALE_N : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ)) + (mv.qL : ℝ) / (SCALE_N : ℝ)) :=
                  Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hL_j j) (hα_nn j)
              _ = ((mv.p : ℝ) / (SCALE_N : ℝ)) * tbar + (mv.qL : ℝ) / (SCALE_N : ℝ) := hlin_sum _ _
              _ ≤ fCos tbar := hmix_b.1
          · calc fCos tbar ≤ ((mv.p : ℝ) / (SCALE_N : ℝ)) * tbar + (mv.qU : ℝ) / (SCALE_N : ℝ) := hmix_b.2
              _ = ∑ j : Fin 9, α j * (((mv.p : ℝ) / (SCALE_N : ℝ)) * (((dFn j).t : ℝ) / (D_T : ℝ)) + (mv.qU : ℝ) / (SCALE_N : ℝ)) := (hlin_sum _ _).symm
              _ ≤ _ := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hU_j j) (hα_nn j)

structure HiRes9 where
  t0 : BTree Int
  t1 : BTree Int
  t2 : BTree Int
  t3 : BTree Int
  t4 : BTree Int
  t5 : BTree Int
  t6 : BTree Int
  t7 : BTree Int
  t8 : BTree Int
  u : Vec9I

def HiRes9.getT (H : HiRes9) : Fin 9 → BTree Int
  | ⟨0, _⟩ => H.t0 | ⟨1, _⟩ => H.t1 | ⟨2, _⟩ => H.t2 | ⟨3, _⟩ => H.t3 | ⟨4, _⟩ => H.t4
  | ⟨5, _⟩ => H.t5 | ⟨6, _⟩ => H.t6 | ⟨7, _⟩ => H.t7 | ⟨8, _⟩ => H.t8

def buildHi9 (D_T : Nat) (trig : BST TrigVal) (mix : BST MixVal)
    (b0 b1 b2 b3 b4 b5 b6 b7 b8 : BTree DotTrig) : Option HiRes9 :=
  match b0 with
  | .leaf d0 =>
    match b1 with
    | .node _ _ => none
    | .leaf d1 =>
    match b2 with
    | .node _ _ => none
    | .leaf d2 =>
    match b3 with
    | .node _ _ => none
    | .leaf d3 =>
    match b4 with
    | .node _ _ => none
    | .leaf d4 =>
    match b5 with
    | .node _ _ => none
    | .leaf d5 =>
    match b6 with
    | .node _ _ => none
    | .leaf d6 =>
    match b7 with
    | .node _ _ => none
    | .leaf d7 =>
    match b8 with
    | .node _ _ => none
    | .leaf d8 =>
    match rootCU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 with
    | none => none
    | some (c, u) => some ⟨.leaf c.x0, .leaf c.x1, .leaf c.x2, .leaf c.x3, .leaf c.x4, .leaf c.x5, .leaf c.x6, .leaf c.x7, .leaf c.x8, u⟩
  | .node l0 r0 =>
    match b1 with
    | .leaf _ => none
    | .node l1 r1 =>
    match b2 with
    | .leaf _ => none
    | .node l2 r2 =>
    match b3 with
    | .leaf _ => none
    | .node l3 r3 =>
    match b4 with
    | .leaf _ => none
    | .node l4 r4 =>
    match b5 with
    | .leaf _ => none
    | .node l5 r5 =>
    match b6 with
    | .leaf _ => none
    | .node l6 r6 =>
    match b7 with
    | .leaf _ => none
    | .node l7 r7 =>
    match b8 with
    | .leaf _ => none
    | .node l8 r8 =>
    match buildHi9 D_T trig mix l0 l1 l2 l3 l4 l5 l6 l7 l8 with
    | none => none
    | some a =>
      match buildHi9 D_T trig mix r0 r1 r2 r3 r4 r5 r6 r7 r8 with
      | none => none
      | some b =>
        match forceVec9Opt ⟨a.u.x0+b.u.x0, a.u.x1+b.u.x1, a.u.x2+b.u.x2, a.u.x3+b.u.x3, a.u.x4+b.u.x4,
                            a.u.x5+b.u.x5, a.u.x6+b.u.x6, a.u.x7+b.u.x7, a.u.x8+b.u.x8⟩ with
        | none => none
        | some uv =>
          some ⟨.node a.t0 b.t0, .node a.t1 b.t1, .node a.t2 b.t2, .node a.t3 b.t3, .node a.t4 b.t4,
                .node a.t5 b.t5, .node a.t6 b.t6, .node a.t7 b.t7, .node a.t8 b.t8, uv⟩

lemma buildHi9_spec (D_T : Nat) (trig : BST TrigVal) (mix : BST MixVal) :
    ∀ (d : Nat) (b0 b1 b2 b3 b4 b5 b6 b7 b8 : BTree DotTrig) (hr : HiRes9),
      b0.IsFull d → b1.IsFull d → b2.IsFull d → b3.IsFull d → b4.IsFull d →
      b5.IsFull d → b6.IsFull d → b7.IsFull d → b8.IsFull d →
      buildHi9 D_T trig mix b0 b1 b2 b3 b4 b5 b6 b7 b8 = some hr →
      (∀ j : Fin 9, (hr.getT j).IsFull d) ∧
      (∀ m : Nat, ∃ lv uv : Vec9I,
        rootLU D_T trig mix (b0.get d m) (b1.get d m) (b2.get d m) (b3.get d m) (b4.get d m)
                            (b5.get d m) (b6.get d m) (b7.get d m) (b8.get d m) = some (lv, uv) ∧
        ∀ j : Fin 9, (hr.getT j).get d m = 4536 * lv.get j + 281 * uv.get j) ∧
      (∀ j : Fin 9, hr.u.get j = ∑ m : Fin (2 ^ d),
        ((rootLU D_T trig mix (b0.get d m.1) (b1.get d m.1) (b2.get d m.1) (b3.get d m.1) (b4.get d m.1)
                              (b5.get d m.1) (b6.get d m.1) (b7.get d m.1) (b8.get d m.1)).getD
          (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j) := by
  intro d
  induction d with
  | zero =>
    intro b0 b1 b2 b3 b4 b5 b6 b7 b8 hr h0 h1 h2 h3 h4 h5 h6 h7 h8 hres
    cases h0 with | leaf d0 =>
    cases h1 with | leaf d1 =>
    cases h2 with | leaf d2 =>
    cases h3 with | leaf d3 =>
    cases h4 with | leaf d4 =>
    cases h5 with | leaf d5 =>
    cases h6 with | leaf d6 =>
    cases h7 with | leaf d7 =>
    cases h8 with | leaf d8 =>
    unfold buildHi9 at hres
    cases hcu : rootCU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 with
    | none => simp [hcu] at hres
    | some p =>
      rcases p with ⟨cv, uv⟩
      simp only [hcu, Option.some.injEq] at hres; subst hres
      rcases rootCU_spec hcu with ⟨lv, hlu, hcv⟩
      refine ⟨fun j => by fin_cases j <;> exact .leaf _, fun m => ⟨lv, uv, hlu, fun j => ?_⟩, fun j => ?_⟩
      · have hT : (HiRes9.mk (.leaf cv.x0) (.leaf cv.x1) (.leaf cv.x2) (.leaf cv.x3) (.leaf cv.x4)
            (.leaf cv.x5) (.leaf cv.x6) (.leaf cv.x7) (.leaf cv.x8) uv).getT j = .leaf (cv.get j) := by
          fin_cases j <;> rfl
        rw [hT]; exact hcv j
      · simp only [Nat.pow_zero, Fin.sum_univ_one, BTree.get, hlu, Option.getD_some]
  | succ d ih =>
    intro b0 b1 b2 b3 b4 b5 b6 b7 b8 hr h0 h1 h2 h3 h4 h5 h6 h7 h8 hres
    cases h0 with | @node _ l0 r0 h0l h0r =>
    cases h1 with | @node _ l1 r1 h1l h1r =>
    cases h2 with | @node _ l2 r2 h2l h2r =>
    cases h3 with | @node _ l3 r3 h3l h3r =>
    cases h4 with | @node _ l4 r4 h4l h4r =>
    cases h5 with | @node _ l5 r5 h5l h5r =>
    cases h6 with | @node _ l6 r6 h6l h6r =>
    cases h7 with | @node _ l7 r7 h7l h7r =>
    cases h8 with | @node _ l8 r8 h8l h8r =>
    unfold buildHi9 at hres
    cases ha : buildHi9 D_T trig mix l0 l1 l2 l3 l4 l5 l6 l7 l8 with
    | none => simp [ha] at hres
    | some a =>
      simp only [ha] at hres
      cases hb : buildHi9 D_T trig mix r0 r1 r2 r3 r4 r5 r6 r7 r8 with
      | none => simp [hb] at hres
      | some b =>
        simp only [hb, forceVec9Opt_eq, Option.some.injEq] at hres
        subst hres
        rcases ih l0 l1 l2 l3 l4 l5 l6 l7 l8 a h0l h1l h2l h3l h4l h5l h6l h7l h8l ha with ⟨haf, halu, hau⟩
        rcases ih r0 r1 r2 r3 r4 r5 r6 r7 r8 b h0r h1r h2r h3r h4r h5r h6r h7r h8r hb with ⟨hbf, hblu, hbu⟩
        set uvSum : Vec9I := ⟨a.u.x0+b.u.x0, a.u.x1+b.u.x1, a.u.x2+b.u.x2, a.u.x3+b.u.x3, a.u.x4+b.u.x4,
                              a.u.x5+b.u.x5, a.u.x6+b.u.x6, a.u.x7+b.u.x7, a.u.x8+b.u.x8⟩
        have hT_all : ∀ j : Fin 9, (HiRes9.mk (.node a.t0 b.t0) (.node a.t1 b.t1) (.node a.t2 b.t2) (.node a.t3 b.t3)
            (.node a.t4 b.t4) (.node a.t5 b.t5) (.node a.t6 b.t6) (.node a.t7 b.t7) (.node a.t8 b.t8) uvSum).getT j =
            .node (a.getT j) (b.getT j) := fun j => by fin_cases j <;> rfl
        refine ⟨fun j => by rw [hT_all j]; exact .node (haf j) (hbf j), fun m => ?_, fun j => ?_⟩
        · by_cases hbit : (m / 2 ^ d) % 2 = 0
          · have hbt : ((m / 2 ^ d) % 2 == 0) = true := beq_iff_eq.mpr hbit
            rcases halu m with ⟨lv, uv, hlu, hcv⟩
            refine ⟨lv, uv, by simpa only [BTree.get, hbt, ↓reduceIte] using hlu, fun j => ?_⟩
            rw [hT_all j]; simp only [BTree.get, hbt, ↓reduceIte]; exact hcv j
          · have hbf' : ((m / 2 ^ d) % 2 == 0) = false := beq_false_of_ne hbit
            rcases hblu m with ⟨lv, uv, hlu, hcv⟩
            refine ⟨lv, uv, by simpa only [BTree.get, hbf', Bool.false_eq_true, ↓reduceIte] using hlu, fun j => ?_⟩
            rw [hT_all j]; simp only [BTree.get, hbf', Bool.false_eq_true, ↓reduceIte]; exact hcv j
        · have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by ring
          have hu_add : uvSum.get j = a.u.get j + b.u.get j := by fin_cases j <;> rfl
          dsimp only; rw [hu_add, hau j, hbu j]
          symm
          have hcg :
              (∑ m : Fin (2 ^ (d + 1)),
                ((rootLU D_T trig mix ((BTree.node l0 r0).get (d + 1) m.1) ((BTree.node l1 r1).get (d + 1) m.1)
                  ((BTree.node l2 r2).get (d + 1) m.1) ((BTree.node l3 r3).get (d + 1) m.1) ((BTree.node l4 r4).get (d + 1) m.1)
                  ((BTree.node l5 r5).get (d + 1) m.1) ((BTree.node l6 r6).get (d + 1) m.1) ((BTree.node l7 r7).get (d + 1) m.1)
                  ((BTree.node l8 r8).get (d + 1) m.1)).getD (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j) =
              ∑ m : Fin (2 ^ d + 2 ^ d),
                ((rootLU D_T trig mix ((BTree.node l0 r0).get (d + 1) m.1) ((BTree.node l1 r1).get (d + 1) m.1)
                  ((BTree.node l2 r2).get (d + 1) m.1) ((BTree.node l3 r3).get (d + 1) m.1) ((BTree.node l4 r4).get (d + 1) m.1)
                  ((BTree.node l5 r5).get (d + 1) m.1) ((BTree.node l6 r6).get (d + 1) m.1) ((BTree.node l7 r7).get (d + 1) m.1)
                  ((BTree.node l8 r8).get (d + 1) m.1)).getD (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j :=
            Finset.sum_equiv (finCongr hpow) (fun _ => by simp) (fun _ _ => rfl)
          rw [hcg, Fin.sum_univ_add]
          congr 1
          · refine Finset.sum_congr rfl fun m _ => ?_
            have hdiv : m.1 / 2 ^ d = 0 := Nat.div_eq_of_lt m.2
            simp only [Fin.val_castAdd]
            have hg : ∀ {l r : BTree DotTrig}, (BTree.node l r).get (d + 1) m.1 = l.get d m.1 := by
              intro l r; conv_lhs => unfold BTree.get
              simp only [hdiv, Nat.zero_mod, beq_self_eq_true, ↓reduceIte]
            simp only [hg]
          · refine Finset.sum_congr rfl fun m _ => ?_
            have hdiv : (m.1 + 2 ^ d) / 2 ^ d = 1 := by
              rw [Nat.add_div_right _ (by positivity : 0 < 2 ^ d), Nat.div_eq_of_lt m.2]
            have hcomm : 2 ^ d + m.1 = m.1 + 2 ^ d := Nat.add_comm _ _
            have hne : (1 == 0) = false := rfl
            simp only [Fin.val_natAdd]
            have hg : ∀ {l r : BTree DotTrig}, r.IsFull d → (BTree.node l r).get (d + 1) (2 ^ d + m.1) = r.get d m.1 := by
              intro l r hr; rw [hcomm]; conv_lhs => unfold BTree.get
              simp only [hdiv, Nat.one_mod, hne, Bool.false_eq_true, ↓reduceIte, btree_get_add_pow2 hr]
            simp only [hg h0r, hg h1r, hg h2r, hg h3r, hg h4r, hg h5r, hg h6r, hg h7r, hg h8r]

def buildD8List (D_T : Nat) (trig : BST TrigVal) (mix : BST MixVal)
    (l0 l1 l2 l3 l4 l5 l6 l7 l8 : List DotTrig) (uAcc : Vec9I) : Option (List Vec9I × Vec9I) :=
  match l0 with
  | [] =>
    match l1 with
    | _::_ => none
    | [] =>
    match l2 with
    | _::_ => none
    | [] =>
    match l3 with
    | _::_ => none
    | [] =>
    match l4 with
    | _::_ => none
    | [] =>
    match l5 with
    | _::_ => none
    | [] =>
    match l6 with
    | _::_ => none
    | [] =>
    match l7 with
    | _::_ => none
    | [] =>
    match l8 with
    | _::_ => none
    | [] => some ([], uAcc)
  | d0::r0 =>
    match l1 with
    | [] => none
    | d1::r1 =>
    match l2 with
    | [] => none
    | d2::r2 =>
    match l3 with
    | [] => none
    | d3::r3 =>
    match l4 with
    | [] => none
    | d4::r4 =>
    match l5 with
    | [] => none
    | d5::r5 =>
    match l6 with
    | [] => none
    | d6::r6 =>
    match l7 with
    | [] => none
    | d7::r7 =>
    match l8 with
    | [] => none
    | d8::r8 =>
    match rootCU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 with
    | none => none
    | some (c, u) =>
      match forceVec9Opt ⟨uAcc.x0+u.x0, uAcc.x1+u.x1, uAcc.x2+u.x2, uAcc.x3+u.x3, uAcc.x4+u.x4,
                          uAcc.x5+u.x5, uAcc.x6+u.x6, uAcc.x7+u.x7, uAcc.x8+u.x8⟩ with
      | none => none
      | some uNext =>
        match buildD8List D_T trig mix r0 r1 r2 r3 r4 r5 r6 r7 r8 uNext with
        | none => none
        | some (cs, uTot) => some (c :: cs, uTot)

lemma buildD8List_spec (D_T : Nat) (trig : BST TrigVal) (mix : BST MixVal) :
    ∀ (l0 l1 l2 l3 l4 l5 l6 l7 l8 : List DotTrig) (uAcc : Vec9I) (cs : List Vec9I) (uTot : Vec9I),
      buildD8List D_T trig mix l0 l1 l2 l3 l4 l5 l6 l7 l8 uAcc = some (cs, uTot) →
      l1.length = l0.length ∧ l2.length = l0.length ∧ l3.length = l0.length ∧ l4.length = l0.length ∧
      l5.length = l0.length ∧ l6.length = l0.length ∧ l7.length = l0.length ∧ l8.length = l0.length ∧
      cs.length = l0.length ∧
      (∀ (k : Nat) (_hk : k < l0.length), ∃ lv uv : Vec9I,
        rootLU D_T trig mix (l0.getD k default) (l1.getD k default) (l2.getD k default)
                            (l3.getD k default) (l4.getD k default) (l5.getD k default)
                            (l6.getD k default) (l7.getD k default) (l8.getD k default) = some (lv, uv) ∧
        ∀ j : Fin 9, (cs.getD k ⟨0,0,0,0,0,0,0,0,0⟩).get j = 4536 * lv.get j + 281 * uv.get j) ∧
      (∀ j : Fin 9, uTot.get j = uAcc.get j + ∑ k : Fin l0.length,
        ((rootLU D_T trig mix (l0.getD k.1 default) (l1.getD k.1 default) (l2.getD k.1 default)
                              (l3.getD k.1 default) (l4.getD k.1 default) (l5.getD k.1 default)
                              (l6.getD k.1 default) (l7.getD k.1 default) (l8.getD k.1 default)).getD
          (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j) := by
  intro l0
  induction l0 with
  | nil =>
    intro l1 l2 l3 l4 l5 l6 l7 l8 uAcc cs uTot h
    cases l1 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l2 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l3 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l4 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l5 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l6 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l7 with | cons _ _ => simp [buildD8List] at h | nil =>
    cases l8 with | cons _ _ => simp [buildD8List] at h | nil =>
    simp only [buildD8List, Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun k hk => by simp at hk, fun j => by simp⟩
  | cons d0 r0 ih =>
    intro l1 l2 l3 l4 l5 l6 l7 l8 uAcc cs uTot h
    cases l1 with | nil => simp [buildD8List] at h | cons d1 r1 =>
    cases l2 with | nil => simp [buildD8List] at h | cons d2 r2 =>
    cases l3 with | nil => simp [buildD8List] at h | cons d3 r3 =>
    cases l4 with | nil => simp [buildD8List] at h | cons d4 r4 =>
    cases l5 with | nil => simp [buildD8List] at h | cons d5 r5 =>
    cases l6 with | nil => simp [buildD8List] at h | cons d6 r6 =>
    cases l7 with | nil => simp [buildD8List] at h | cons d7 r7 =>
    cases l8 with | nil => simp [buildD8List] at h | cons d8 r8 =>
    unfold buildD8List at h
    cases hcu : rootCU D_T trig mix d0 d1 d2 d3 d4 d5 d6 d7 d8 with
    | none => simp [hcu] at h
    | some p =>
      rcases p with ⟨cv, uv⟩
      simp only [hcu, forceVec9Opt_eq] at h
      set uNext : Vec9I := ⟨uAcc.x0+uv.x0, uAcc.x1+uv.x1, uAcc.x2+uv.x2, uAcc.x3+uv.x3, uAcc.x4+uv.x4,
                            uAcc.x5+uv.x5, uAcc.x6+uv.x6, uAcc.x7+uv.x7, uAcc.x8+uv.x8⟩
      cases hrest : buildD8List D_T trig mix r0 r1 r2 r3 r4 r5 r6 r7 r8 uNext with
      | none => simp [hrest] at h
      | some p2 =>
        rcases p2 with ⟨cs', uTot'⟩
        simp only [hrest, Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        rcases rootCU_spec hcu with ⟨lv, hlu, hcv⟩
        rcases ih r1 r2 r3 r4 r5 r6 r7 r8 uNext cs' uTot' hrest with ⟨h1, h2, h3, h4, h5, h6, h7, h8, hcs, hdom, hu⟩
        refine ⟨by simp [h1], by simp [h2], by simp [h3], by simp [h4], by simp [h5], by simp [h6], by simp [h7], by simp [h8], by simp [hcs], ?_, ?_⟩
        · intro k hk
          cases k with
          | zero => exact ⟨lv, uv, hlu, hcv⟩
          | succ k' => exact hdom k' (by simpa using hk)
        · intro j
          rw [hu j]
          have hadd : (Vec9I.mk (uAcc.x0+uv.x0) (uAcc.x1+uv.x1) (uAcc.x2+uv.x2) (uAcc.x3+uv.x3) (uAcc.x4+uv.x4)
              (uAcc.x5+uv.x5) (uAcc.x6+uv.x6) (uAcc.x7+uv.x7) (uAcc.x8+uv.x8)).get j = uAcc.get j + uv.get j := by
            fin_cases j <;> rfl
          rw [hadd]
          simp only [List.length_cons, Fin.sum_univ_succ, Fin.val_zero, Fin.val_succ, List.getD_cons_zero, List.getD_cons_succ, hlu, Option.getD_some]
          ring

structure SimpVid where
  id0 : Nat
  id1 : Nat
  id2 : Nat
  id3 : Nat
  id4 : Nat
  id5 : Nat
  id6 : Nat
  id7 : Nat
  id8 : Nat

structure SimpR where
  r0 : R36
  r1 : R36
  r2 : R36
  r3 : R36
  r4 : R36
  r5 : R36
  r6 : R36
  r7 : R36
  r8 : R36

def SimpR.get (Rs : SimpR) : Fin 9 → R36
  | ⟨0, _⟩ => Rs.r0 | ⟨1, _⟩ => Rs.r1 | ⟨2, _⟩ => Rs.r2 | ⟨3, _⟩ => Rs.r3 | ⟨4, _⟩ => Rs.r4
  | ⟨5, _⟩ => Rs.r5 | ⟨6, _⟩ => Rs.r6 | ⟨7, _⟩ => Rs.r7 | ⟨8, _⟩ => Rs.r8

def checkLoewnerLeaf (D_T : Nat) (mu : Int) (trig : BST TrigVal) (mix : BST MixVal) (verts : BST VertexVal)
    (S : SimpI) (vids : SimpVid) (Rs : SimpR) : Bool :=
  match verts.lookup vids.id0 with
  | none => false
  | some v0 =>
  match verts.lookup vids.id1 with
  | none => false
  | some v1 =>
  match verts.lookup vids.id2 with
  | none => false
  | some v2 =>
  match verts.lookup vids.id3 with
  | none => false
  | some v3 =>
  match verts.lookup vids.id4 with
  | none => false
  | some v4 =>
  match verts.lookup vids.id5 with
  | none => false
  | some v5 =>
  match verts.lookup vids.id6 with
  | none => false
  | some v6 =>
  match verts.lookup vids.id7 with
  | none => false
  | some v7 =>
  match verts.lookup vids.id8 with
  | none => false
  | some v8 =>
    if v0.q.beq S.v0 && v1.q.beq S.v1 && v2.q.beq S.v2 && v3.q.beq S.v3 && v4.q.beq S.v4 &&
       v5.q.beq S.v5 && v6.q.beq S.v6 && v7.q.beq S.v7 && v8.q.beq S.v8 then
      match buildD8List D_T trig mix v0.d8p v1.d8p v2.d8p v3.d8p v4.d8p v5.d8p v6.d8p v7.d8p v8.d8p ⟨0,0,0,0,0,0,0,0,0⟩ with
      | none => false
      | some (cps, u1) =>
        match buildD8List D_T trig mix v0.d8m v1.d8m v2.d8m v3.d8m v4.d8m v5.d8m v6.d8m v7.d8m v8.d8m u1 with
        | none => false
        | some (cms, u2) =>
          match buildHi9 D_T trig mix v0.hi v1.hi v2.hi v3.hi v4.hi v5.hi v6.hi v7.hi v8.hi with
          | none => false
          | some hr =>
            let chkOne (j : Fin 9) (t : BTree Int) (uTot : Int) (R : R36) : Bool :=
              match fwhtStrict t with
              | none => false
              | some fw =>
                match assembleSym8Fast mu uTot (cps.map (·.get j)) (cms.map (·.get j)) fw with
                | none => false
                | some M => checkSym8DD M R
            chkOne 0 hr.t0 (u2.x0 + hr.u.x0) Rs.r0 &&
            chkOne 1 hr.t1 (u2.x1 + hr.u.x1) Rs.r1 &&
            chkOne 2 hr.t2 (u2.x2 + hr.u.x2) Rs.r2 &&
            chkOne 3 hr.t3 (u2.x3 + hr.u.x3) Rs.r3 &&
            chkOne 4 hr.t4 (u2.x4 + hr.u.x4) Rs.r4 &&
            chkOne 5 hr.t5 (u2.x5 + hr.u.x5) Rs.r5 &&
            chkOne 6 hr.t6 (u2.x6 + hr.u.x6) Rs.r6 &&
            chkOne 7 hr.t7 (u2.x7 + hr.u.x7) Rs.r7 &&
            chkOne 8 hr.t8 (u2.x8 + hr.u.x8) Rs.r8
    else false

def checkBallLeaf (D_V : Nat) (S : SimpI) : Bool :=
  let rhs : Int := 121 * Int.ofNat (D_V * D_V)
  decide (400 * S.v0.normSq ≤ rhs) && decide (400 * S.v1.normSq ≤ rhs) &&
  decide (400 * S.v2.normSq ≤ rhs) && decide (400 * S.v3.normSq ≤ rhs) &&
  decide (400 * S.v4.normSq ≤ rhs) && decide (400 * S.v5.normSq ≤ rhs) &&
  decide (400 * S.v6.normSq ≤ rhs) && decide (400 * S.v7.normSq ≤ rhs) &&
  decide (400 * S.v8.normSq ≤ rhs)

/-! #### 6H. Witness Tree, `SimpMatches` Invariant & Master Soundness Theorem -/

inductive WitTree where
  | ball : WitTree
  | loewner (vids : SimpVid) (rs : SimpR) : WitTree
  | split (i j : Fin 9) (hij : i ≠ j) (left right : WitTree) : WitTree

def WitTree.toCertTree : WitTree → CertTree
  | .ball => .ball
  | .loewner _ _ => .loewner
  | .split i j hij l r => .split i j hij l.toCertTree r.toCertTree

def checkWitTree (D_V D_T : Nat) (mu : Int) (trig : BST TrigVal) (mix : BST MixVal) (verts : BST VertexVal) :
    WitTree → SimpI → Bool
  | .ball, S => checkBallLeaf D_V S
  | .loewner vids rs, S => checkLoewnerLeaf D_T mu trig mix verts S vids rs
  | .split i j _ l r, S =>
    match Vec8I.mid? (S.get i) (S.get j) with
    | none => false
    | some mid =>
      checkWitTree D_V D_T mu trig mix verts l (S.set j mid) &&
      checkWitTree D_V D_T mu trig mix verts r (S.set i mid)

def SimpMatches (D_V : Nat) (S_int : SimpI) (S : Simplex8) : Prop :=
  ∀ (r : Fin 9) (c : Fin 8), (S r).ofLp c = ((S_int.get r).get c : ℝ) / (D_V : ℝ)

lemma simpMatches_bisectLeft {D_V : Nat} {S_int : SimpI} {S : Simplex8}
    (hm : SimpMatches D_V S_int S) {i j : Fin 9} {mid : Vec8I}
    (hmid : Vec8I.mid? (S_int.get i) (S_int.get j) = some mid) :
    SimpMatches D_V (S_int.set j mid) (bisectLeft S i j) := by
  intro r c; rw [SimpI.get_set]; unfold bisectLeft
  by_cases hrj : r = j
  · subst hrj; simp only [↓reduceIte, Function.update_self]
    have hcoord : ((((1 : ℝ) / 2) • (S i + S r)).ofLp c) = ((S i).ofLp c + (S r).ofLp c) / 2 := by
      simp [PiLp.smul_apply, PiLp.add_apply]; ring
    rw [hcoord, hm i c, hm r c, Vec8I.mid?_spec hmid c]; ring
  · simp only [hrj, ↓reduceIte, Function.update_of_ne hrj]; exact hm r c

lemma simpMatches_bisectRight {D_V : Nat} {S_int : SimpI} {S : Simplex8}
    (hm : SimpMatches D_V S_int S) {i j : Fin 9} {mid : Vec8I}
    (hmid : Vec8I.mid? (S_int.get i) (S_int.get j) = some mid) :
    SimpMatches D_V (S_int.set i mid) (bisectRight S i j) := by
  intro r c; rw [SimpI.get_set]; unfold bisectRight
  by_cases hri : r = i
  · subst hri; simp only [↓reduceIte, Function.update_self]
    have hcoord : ((((1 : ℝ) / 2) • (S r + S j)).ofLp c) = ((S r).ofLp c + (S j).ofLp c) / 2 := by
      simp [PiLp.smul_apply, PiLp.add_apply]; ring
    rw [hcoord, hm r c, hm j c, Vec8I.mid?_spec hmid c]; ring
  · simp only [hri, ↓reduceIte, Function.update_of_ne hri]; exact hm r c

theorem checkBallLeaf_sound {D_V : Nat} (hDV : 0 < D_V) {mu : ℝ} {S_int : SimpI} {S : Simplex8}
    (hm : SimpMatches D_V S_int S) (hchk : checkBallLeaf D_V S_int = true) :
    CertTreeValid E8PhiPos (11 / 20) 86620 mu CertTree.ball S := by
  unfold checkBallLeaf at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩
  have hDVR : (0 : ℝ) < (D_V : ℝ) := Nat.cast_pos.mpr hDV
  have hv_le : ∀ r : Fin 9, ‖S r‖ ≤ 11 / 20 := by
    intro r
    have hri : 400 * (S_int.get r).normSq ≤ 121 * Int.ofNat (D_V * D_V) := by
      fin_cases r
      · exact h0
      · exact h1
      · exact h2
      · exact h3
      · exact h4
      · exact h5
      · exact h6
      · exact h7
      · exact h8
    have hriR : 400 * ((S_int.get r).normSq : ℝ) ≤ 121 * ((D_V : ℝ) ^ 2) := by
      have hcast : ((400 * (S_int.get r).normSq : Int) : ℝ) ≤ ((121 * Int.ofNat (D_V * D_V) : Int) : ℝ) :=
        Int.cast_le.mpr hri
      simp only [Int.cast_mul, Int.cast_ofNat, Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_mul] at hcast
      linarith [sq (D_V : ℝ)]
    have hnsq : ‖S r‖ ^ 2 = ((S_int.get r).normSq : ℝ) / ((D_V : ℝ) ^ 2) := by
      rw [norm_sq_vec8, Vec8I.normSq_eq, Int.cast_sum]
      simp_rw [hm r, Int.cast_mul]; rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun c _ => by ring
    have hsq_le : ‖S r‖ ^ 2 ≤ (11 / 20 : ℝ) ^ 2 := by rw [hnsq, div_le_iff₀ (sq_pos_of_pos hDVR)]; linarith
    have hnn : 0 ≤ ‖S r‖ := norm_nonneg _
    nlinarith
  refine ⟨hv_le, fun k u hk hkne => ?_⟩
  rcases hk with ⟨α, hα_nn, hα_sum, hα_comb⟩
  have hk_norm : ‖k‖ ≤ 11 / 20 := by
    rw [← hα_comb]
    calc ‖∑ r : Fin 9, α r • S r‖ ≤ ∑ r : Fin 9, ‖α r • S r‖ := norm_sum_le ..
      _ = ∑ r : Fin 9, α r * ‖S r‖ := Finset.sum_congr rfl fun r _ => by rw [norm_smul, Real.norm_of_nonneg (hα_nn r)]
      _ ≤ ∑ r : Fin 9, α r * (11 / 20 : ℝ) := Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (hv_le r) (hα_nn r)
      _ = (∑ r : Fin 9, α r) * (11 / 20 : ℝ) := (Finset.sum_mul ..).symm
      _ = 11 / 20 := by rw [hα_sum, one_mul]
  exact e8_analytic_ball_bound k u hk_norm hkne

theorem checkLoewnerLeaf_sound {D_V D_T : Nat} (hDV : 0 < D_V) (hDT : D_T = 4 * D_V)
    (mu : Int) {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    {mix : BST MixVal} (hmix : BST.all (checkMixEntry D_T trig) mix = true)
    {verts : BST VertexVal} (hverts : BST.all (checkVertexEntry trig) verts = true)
    {S_int : SimpI} {S : Simplex8} (hm : SimpMatches D_V S_int S)
    {vids : SimpVid} {Rs : SimpR} (hchk : checkLoewnerLeaf D_T mu trig mix verts S_int vids Rs = true) :
    CertTreeValid E8PhiPos (11 / 20) 86620 (mu : ℝ) CertTree.loewner S := by
  have hD4 : D_T % 4 = 0 := by omega
  have hDpos : 0 < D_T := by omega
  unfold checkLoewnerLeaf at hchk
  cases hv0 : verts.lookup vids.id0 with | none => simp [hv0] at hchk | some v0 =>
  simp only [hv0] at hchk
  cases hv1 : verts.lookup vids.id1 with | none => simp [hv1] at hchk | some v1 =>
  simp only [hv1] at hchk
  cases hv2 : verts.lookup vids.id2 with | none => simp [hv2] at hchk | some v2 =>
  simp only [hv2] at hchk
  cases hv3 : verts.lookup vids.id3 with | none => simp [hv3] at hchk | some v3 =>
  simp only [hv3] at hchk
  cases hv4 : verts.lookup vids.id4 with | none => simp [hv4] at hchk | some v4 =>
  simp only [hv4] at hchk
  cases hv5 : verts.lookup vids.id5 with | none => simp [hv5] at hchk | some v5 =>
  simp only [hv5] at hchk
  cases hv6 : verts.lookup vids.id6 with | none => simp [hv6] at hchk | some v6 =>
  simp only [hv6] at hchk
  cases hv7 : verts.lookup vids.id7 with | none => simp [hv7] at hchk | some v7 =>
  simp only [hv7] at hchk
  cases hv8 : verts.lookup vids.id8 with | none => simp [hv8] at hchk | some v8 =>
  simp only [hv8] at hchk
  split_ifs at hchk with hqeq
  · simp only [Bool.and_eq_true] at hqeq
    rcases hqeq with ⟨⟨⟨⟨⟨⟨⟨⟨hq0, hq1⟩, hq2⟩, hq3⟩, hq4⟩, hq5⟩, hq6⟩, hq7⟩, hq8⟩
    have hq0 := Vec8I.eq_of_beq hq0; have hq1 := Vec8I.eq_of_beq hq1; have hq2 := Vec8I.eq_of_beq hq2
    have hq3 := Vec8I.eq_of_beq hq3; have hq4 := Vec8I.eq_of_beq hq4; have hq5 := Vec8I.eq_of_beq hq5
    have hq6 := Vec8I.eq_of_beq hq6; have hq7 := Vec8I.eq_of_beq hq7; have hq8 := Vec8I.eq_of_beq hq8
    have hvs0 := checkVertexBST_sound hDV hDT htrig hverts hv0 (fun c => by rw [hq0]; exact hm 0 c)
    have hvs1 := checkVertexBST_sound hDV hDT htrig hverts hv1 (fun c => by rw [hq1]; exact hm 1 c)
    have hvs2 := checkVertexBST_sound hDV hDT htrig hverts hv2 (fun c => by rw [hq2]; exact hm 2 c)
    have hvs3 := checkVertexBST_sound hDV hDT htrig hverts hv3 (fun c => by rw [hq3]; exact hm 3 c)
    have hvs4 := checkVertexBST_sound hDV hDT htrig hverts hv4 (fun c => by rw [hq4]; exact hm 4 c)
    have hvs5 := checkVertexBST_sound hDV hDT htrig hverts hv5 (fun c => by rw [hq5]; exact hm 5 c)
    have hvs6 := checkVertexBST_sound hDV hDT htrig hverts hv6 (fun c => by rw [hq6]; exact hm 6 c)
    have hvs7 := checkVertexBST_sound hDV hDT htrig hverts hv7 (fun c => by rw [hq7]; exact hm 7 c)
    have hvs8 := checkVertexBST_sound hDV hDT htrig hverts hv8 (fun c => by rw [hq8]; exact hm 8 c)
    cases hd8p : buildD8List D_T trig mix v0.d8p v1.d8p v2.d8p v3.d8p v4.d8p v5.d8p v6.d8p v7.d8p v8.d8p ⟨0,0,0,0,0,0,0,0,0⟩ with
    | none => simp [hd8p] at hchk
    | some p1 =>
      rcases p1 with ⟨cps, u1⟩
      simp only [hd8p] at hchk
      cases hd8m : buildD8List D_T trig mix v0.d8m v1.d8m v2.d8m v3.d8m v4.d8m v5.d8m v6.d8m v7.d8m v8.d8m u1 with
      | none => simp [hd8m] at hchk
      | some p2 =>
        rcases p2 with ⟨cms, u2⟩
        simp only [hd8m] at hchk
        cases hhi9 : buildHi9 D_T trig mix v0.hi v1.hi v2.hi v3.hi v4.hi v5.hi v6.hi v7.hi v8.hi with
        | none => simp [hhi9] at hchk
        | some hr =>
          simp only [hhi9, Bool.and_eq_true] at hchk
          rcases hchk with ⟨⟨⟨⟨⟨⟨⟨⟨hc0, hc1⟩, hc2⟩, hc3⟩, hc4⟩, hc5⟩, hc6⟩, hc7⟩, hc8⟩
          rcases buildD8List_spec D_T trig mix v0.d8p v1.d8p v2.d8p v3.d8p v4.d8p v5.d8p v6.d8p v7.d8p v8.d8p _ cps u1 hd8p with
            ⟨_, _, _, _, _, _, _, _, hcp_len, hcp_dom, hu1_eq⟩
          rcases buildD8List_spec D_T trig mix v0.d8m v1.d8m v2.d8m v3.d8m v4.d8m v5.d8m v6.d8m v7.d8m v8.d8m u1 cms u2 hd8m with
            ⟨_, _, _, _, _, _, _, _, hcm_len, hcm_dom, hu2_eq⟩
          rcases buildHi9_spec D_T trig mix 6 v0.hi v1.hi v2.hi v3.hi v4.hi v5.hi v6.hi v7.hi v8.hi hr
            hvs0.2.2.1 hvs1.2.2.1 hvs2.2.2.1 hvs3.2.2.1 hvs4.2.2.1 hvs5.2.2.1 hvs6.2.2.1 hvs7.2.2.1 hvs8.2.2.1 hhi9 with
            ⟨hhr_full, hhr_dom, hhr_u⟩
          -- Define exact DotTrig per (j, v) and exact (L_lo, U_hi) from rootLU!
          let dtOf : Fin 9 → Fin 120 → DotTrig := fun j v =>
            let vv : VertexVal := match j with
              | ⟨0,_⟩ => v0 | ⟨1,_⟩ => v1 | ⟨2,_⟩ => v2 | ⟨3,_⟩ => v3 | ⟨4,_⟩ => v4
              | ⟨5,_⟩ => v5 | ⟨6,_⟩ => v6 | ⟨7,_⟩ => v7 | ⟨8,_⟩ => v8
            if v.1 < 28 then vv.d8p.getD v.1 default
            else if v.1 < 56 then vv.d8m.getD (v.1 - 28) default
            else vv.hi.get 6 (v.1 - 56)
          let luOf : Fin 120 → Vec9I × Vec9I := fun v =>
            (rootLU D_T trig mix (dtOf 0 v) (dtOf 1 v) (dtOf 2 v) (dtOf 3 v) (dtOf 4 v)
                                 (dtOf 5 v) (dtOf 6 v) (dtOf 7 v) (dtOf 8 v)).getD (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)
          let L_lo : Fin 9 → Fin 120 → Int := fun j v => (luOf v).1.get j
          let U_hi : Fin 9 → Fin 120 → Int := fun j v => (luOf v).2.get j
          have hdt_prop : ∀ (j : Fin 9) (v : Fin 120),
              (dtOf j v).t ≤ D_T ∧ inner ℝ (S j) (E8PhiPos v) = ((dtOf j v).t : ℝ) / (D_T : ℝ) ∧
              InDyadIv (SCALE_N : ℝ) ⟨(dtOf j v).fLo, (dtOf j v).fHi⟩ (fCos (((dtOf j v).t : ℝ) / (D_T : ℝ))) := by
            intro j v
            by_cases h1 : v.1 < 28
            · have hv_eq : (⟨v.1, by omega⟩ : Fin 120) = v := by ext; rfl
              fin_cases j <;> simp only [dtOf, h1, ↓reduceIte]
              · simpa [hv_eq] using hvs0.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs1.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs2.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs3.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs4.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs5.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs6.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs7.2.2.2.1 ⟨v.1, h1⟩
              · simpa [hv_eq] using hvs8.2.2.2.1 ⟨v.1, h1⟩
            · by_cases h2 : v.1 < 56
              · have hv_eq : (⟨v.1 - 28 + 28, by omega⟩ : Fin 120) = v := by ext; dsimp; omega
                fin_cases j <;> simp only [dtOf, h1, h2, ↓reduceIte]
                · simpa [hv_eq] using hvs0.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs1.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs2.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs3.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs4.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs5.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs6.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs7.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
                · simpa [hv_eq] using hvs8.2.2.2.2.1 ⟨v.1 - 28, by omega⟩
              · have hv_eq : (⟨v.1 - 56 + 56, by omega⟩ : Fin 120) = v := by ext; dsimp; omega
                fin_cases j <;> simp only [dtOf, h1, h2, ↓reduceIte]
                · simpa [hv_eq] using hvs0.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs1.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs2.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs3.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs4.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs5.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs6.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs7.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
                · simpa [hv_eq] using hvs8.2.2.2.2.2 ⟨v.1 - 56, by omega⟩
          apply bloch_loewner_point_int_sound S mu L_lo U_hi
          · -- hbounds for every root v : Fin 120!
            intro v α hα_nn hα_sum
            have hlu_some : ∃ lv uv, rootLU D_T trig mix (dtOf 0 v) (dtOf 1 v) (dtOf 2 v) (dtOf 3 v) (dtOf 4 v)
                (dtOf 5 v) (dtOf 6 v) (dtOf 7 v) (dtOf 8 v) = some (lv, uv) := by
              by_cases h1 : v.1 < 28
              · rcases hcp_dom v.1 (by rw [hvs0.1]; omega) with ⟨lv, uv, hlu, _⟩
                exact ⟨lv, uv, by simpa [dtOf, h1] using hlu⟩
              · by_cases h2 : v.1 < 56
                · rcases hcm_dom (v.1 - 28) (by rw [hvs0.2.1]; omega) with ⟨lv, uv, hlu, _⟩
                  exact ⟨lv, uv, by simpa [dtOf, h1, h2] using hlu⟩
                · rcases hhr_dom (v.1 - 56) with ⟨lv, uv, hlu, _⟩
                  exact ⟨lv, uv, by simpa [dtOf, h1, h2] using hlu⟩
            rcases hlu_some with ⟨lv, uv, hlu⟩
            have hL_eq : ∀ j : Fin 9, L_lo j v = lv.get j := fun j => by simp only [L_lo, luOf, hlu, Option.getD_some]
            have hU_eq : ∀ j : Fin 9, U_hi j v = uv.get j := fun j => by simp only [U_hi, luOf, hlu, Option.getD_some]
            have hinner_sum : inner ℝ (∑ j : Fin 9, α j • S j) (E8PhiPos v) =
                ∑ j : Fin 9, α j * (((dtOf j v).t : ℝ) / (D_T : ℝ)) := by
              rw [sum_inner]
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [real_inner_smul_left, (hdt_prop j v).2.1]
            have hdt_match : ∀ j : Fin 9, (match j with
                | ⟨0,_⟩ => dtOf 0 v | ⟨1,_⟩ => dtOf 1 v | ⟨2,_⟩ => dtOf 2 v | ⟨3,_⟩ => dtOf 3 v | ⟨4,_⟩ => dtOf 4 v
                | ⟨5,_⟩ => dtOf 5 v | ⟨6,_⟩ => dtOf 6 v | ⟨7,_⟩ => dtOf 7 v | ⟨8,_⟩ => dtOf 8 v) = dtOf j v := by
              intro j; fin_cases j <;> rfl
            have hsound := rootLU_sound hD4 hDpos htrig hmix
              (fun j => by dsimp only; rw [hdt_match j]; exact ⟨(hdt_prop j v).1, (hdt_prop j v).2.2⟩)
              hlu α hα_nn hα_sum
            dsimp only at hsound
            simp_rw [hdt_match] at hsound
            rw [hinner_sum]; simp_rw [hL_eq, hU_eq]; exact hsound
          · -- hmat for each vertex j : Fin 9!
            intro j u
            have hcj :
                (match fwhtStrict (hr.getT j) with
                 | none => false
                 | some fw =>
                   match assembleSym8Fast mu (u2.get j + hr.u.get j) (cps.map (·.get j)) (cms.map (·.get j)) fw with
                   | none => false
                   | some M => checkSym8DD M (Rs.get j)) = true := by
              fin_cases j
              · exact hc0
              · exact hc1
              · exact hc2
              · exact hc3
              · exact hc4
              · exact hc5
              · exact hc6
              · exact hc7
              · exact hc8
            rw [fwhtStrict_eq] at hcj
            cases hM : assembleSym8Fast mu (u2.get j + hr.u.get j) (cps.map (·.get j)) (cms.map (·.get j)) (fwht (hr.getT j)) with
            | none => simp [hM] at hcj
            | some M =>
              simp only [hM] at hcj
              have hpsd := checkSym8DD_sound M (Rs.get j) hcj u
              have huSum_eq : u2.get j + hr.u.get j = ∑ v : Fin 120, U_hi j v := by
                rw [sum_e8Root2_120_split, hu2_eq j, hu1_eq j, hhr_u j]
                have hz : (Vec9I.mk 0 0 0 0 0 0 0 0 0).get j = 0 := by fin_cases j <;> rfl
                rw [hz, zero_add]
                have hs_p : (∑ k : Fin v0.d8p.length, ((rootLU D_T trig mix (v0.d8p.getD k.1 default) (v1.d8p.getD k.1 default)
                    (v2.d8p.getD k.1 default) (v3.d8p.getD k.1 default) (v4.d8p.getD k.1 default) (v5.d8p.getD k.1 default)
                    (v6.d8p.getD k.1 default) (v7.d8p.getD k.1 default) (v8.d8p.getD k.1 default)).getD
                    (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j) =
                    ∑ idx : Fin 28, U_hi j ⟨idx.1, by omega⟩ := by
                  refine Finset.sum_equiv (finCongr hvs0.1) (fun _ => by simp) (fun k _ => ?_)
                  have hlt : k.1 < 28 := by rw [← hvs0.1]; exact k.2
                  simp only [U_hi, luOf, dtOf, finCongr_apply, Fin.val_cast, hlt, ↓reduceIte]
                have hs_m : (∑ k : Fin v0.d8m.length, ((rootLU D_T trig mix (v0.d8m.getD k.1 default) (v1.d8m.getD k.1 default)
                    (v2.d8m.getD k.1 default) (v3.d8m.getD k.1 default) (v4.d8m.getD k.1 default) (v5.d8m.getD k.1 default)
                    (v6.d8m.getD k.1 default) (v7.d8m.getD k.1 default) (v8.d8m.getD k.1 default)).getD
                    (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j) =
                    ∑ idx : Fin 28, U_hi j ⟨idx.1 + 28, by omega⟩ := by
                  refine Finset.sum_equiv (finCongr hvs0.2.1) (fun _ => by simp) (fun k _ => ?_)
                  have hlt : k.1 < 28 := by rw [← hvs0.2.1]; exact k.2
                  have hge : ¬ (k.1 + 28 < 28) := by omega
                  have hlt56 : k.1 + 28 < 56 := by omega
                  have hsub : k.1 + 28 - 28 = k.1 := by omega
                  simp only [U_hi, luOf, dtOf, finCongr_apply, Fin.val_cast, hge, hlt56, hsub, ↓reduceIte]
                have hs_hi : (∑ m : Fin (2 ^ 6), ((rootLU D_T trig mix (v0.hi.get 6 m.1) (v1.hi.get 6 m.1)
                    (v2.hi.get 6 m.1) (v3.hi.get 6 m.1) (v4.hi.get 6 m.1) (v5.hi.get 6 m.1)
                    (v6.hi.get 6 m.1) (v7.hi.get 6 m.1) (v8.hi.get 6 m.1)).getD
                    (⟨0,0,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0,0⟩)).2.get j) =
                    ∑ m : Fin 64, U_hi j ⟨m.1 + 56, by omega⟩ := by
                  refine Finset.sum_congr rfl fun m _ => ?_
                  have h1 : ¬ (m.1 + 56 < 28) := by omega
                  have h2 : ¬ (m.1 + 56 < 56) := by omega
                  have hsub : m.1 + 56 - 56 = m.1 := by omega
                  simp only [U_hi, luOf, dtOf, h1, h2, hsub, ↓reduceIte]
                rw [hs_p, hs_m, hs_hi, Finset.sum_add_distrib]
              have hcoeff_eq : ∀ v : Fin 120,
                  (if v.1 < 28 then (cps.map (·.get j)).getD v.1 0
                   else if v.1 < 56 then (cms.map (·.get j)).getD (v.1 - 28) 0
                   else (hr.getT j).get 6 (v.1 - 56)) = 4536 * L_lo j v + 281 * U_hi j v := by
                intro v
                have map_getD : ∀ (l : List Vec9I) (k : Nat) (hk : k < l.length),
                    (l.map (·.get j)).getD k 0 = (l.getD k ⟨0,0,0,0,0,0,0,0,0⟩).get j := fun l k hk => by
                  have hk' : k < (l.map (·.get j)).length := by simpa using hk
                  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk, List.getElem?_eq_getElem hk',
                    List.getElem_map, Option.getD_some]
                by_cases h1 : v.1 < 28
                · simp only [h1, ↓reduceIte]
                  rw [map_getD cps v.1 (by rw [hcp_len, hvs0.1]; omega)]
                  rcases hcp_dom v.1 (by rw [hvs0.1]; omega) with ⟨lv, uv, hlu, hcv⟩
                  rw [hcv j]
                  simp only [L_lo, U_hi, luOf, dtOf, h1, ↓reduceIte, hlu, Option.getD_some]
                · by_cases h2 : v.1 < 56
                  · simp only [h1, h2, ↓reduceIte]
                    rw [map_getD cms (v.1 - 28) (by rw [hcm_len, hvs0.2.1]; omega)]
                    rcases hcm_dom (v.1 - 28) (by rw [hvs0.2.1]; omega) with ⟨lv, uv, hlu, hcv⟩
                    rw [hcv j]
                    simp only [L_lo, U_hi, luOf, dtOf, h1, h2, ↓reduceIte, hlu, Option.getD_some]
                  · simp only [h1, h2, ↓reduceIte]
                    rcases hhr_dom (v.1 - 56) with ⟨lv, uv, hlu, hcv⟩
                    rw [hcv j]
                    simp only [L_lo, U_hi, luOf, dtOf, h1, h2, ↓reduceIte, hlu, Option.getD_some]
              have hM_eq : ∀ a b : Fin 8, M.get a b =
                  (∑ v : Fin 120, (4536 * L_lo j v + 281 * U_hi j v) * e8Root2 v a * e8Root2 v b) -
                  (if a = b then 2248 * (∑ v : Fin 120, U_hi j v) + FOUR_SCALE * mu else 0) := by
                intro a b
                rw [assembleSym8Fast_get (hhr_full j) hM a b, huSum_eq]
                congr 1
                exact Finset.sum_congr rfl fun v _ => by rw [hcoeff_eq v]
              simpa only [hM_eq] using hpsd

theorem checkWitTree_sound {D_V D_T : Nat} (hDV : 0 < D_V) (hDT : D_T = 4 * D_V)
    (mu : Int) {trig : BST TrigVal} (htrig : BST.all (checkTrigEntry D_T) trig = true)
    {mix : BST MixVal} (hmix : BST.all (checkMixEntry D_T trig) mix = true)
    {verts : BST VertexVal} (hverts : BST.all (checkVertexEntry trig) verts = true)
    (wt : WitTree) :
    ∀ {S_int : SimpI} {S : Simplex8},
      SimpMatches D_V S_int S →
      checkWitTree D_V D_T mu trig mix verts wt S_int = true →
      CertTreeValid E8PhiPos (11 / 20) 86620 (mu : ℝ) wt.toCertTree S := by
  induction wt with
  | ball => intro S_int S hm hchk; exact checkBallLeaf_sound hDV hm hchk
  | loewner vids rs => intro S_int S hm hchk; exact checkLoewnerLeaf_sound hDV hDT mu htrig hmix hverts hm hchk
  | split i j hij l r ihl ihr =>
    intro S_int S hm hchk
    unfold checkWitTree at hchk
    cases hmid : Vec8I.mid? (S_int.get i) (S_int.get j) with
    | none => simp [hmid] at hchk
    | some mid =>
      simp only [hmid, Bool.and_eq_true] at hchk
      exact ⟨ihl (simpMatches_bisectLeft hm hmid) hchk.1, ihr (simpMatches_bisectRight hm hmid) hchk.2⟩

def rootVec8I (scaleFactor : Nat) (r : Fin 9) : Vec8I :=
  let s : Int := Int.ofNat scaleFactor
  ⟨s * e8AlcoveNum r 0, s * e8AlcoveNum r 1, s * e8AlcoveNum r 2, s * e8AlcoveNum r 3,
   s * e8AlcoveNum r 4, s * e8AlcoveNum r 5, s * e8AlcoveNum r 6, s * e8AlcoveNum r 7⟩

def rootSimpI (scaleFactor : Nat) : SimpI :=
  ⟨rootVec8I scaleFactor 0, rootVec8I scaleFactor 1, rootVec8I scaleFactor 2,
   rootVec8I scaleFactor 3, rootVec8I scaleFactor 4, rootVec8I scaleFactor 5,
   rootVec8I scaleFactor 6, rootVec8I scaleFactor 7, rootVec8I scaleFactor 8⟩

lemma rootSimpMatches (scaleFactor : Nat) (hscale : 0 < scaleFactor) :
    SimpMatches (120 * scaleFactor) (rootSimpI scaleFactor) E8Alcove := by
  intro r c
  have hget : ((rootSimpI scaleFactor).get r).get c = Int.ofNat scaleFactor * e8AlcoveNum r c := by
    fin_cases r <;> fin_cases c <;> rfl
  rw [hget]; unfold E8Alcove
  simp only [Int.cast_mul, Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_mul, Nat.cast_ofNat]
  have hsne : (scaleFactor : ℝ) ≠ 0 := (Nat.cast_pos.mpr hscale).ne'
  field_simp

/-- Master Unconditional Certificate Verification Theorem (VertexBST + Closed-Form D_8 + 64-pt FWHT):
    Zero `sorry`, zero `native_decide`! Discharges `CertTreeValid` directly from pure-kernel Bool checks. -/
theorem checkCert_sound
    (scaleFactor : Nat) (hscale : 0 < scaleFactor) (mu : Int)
    (trig : BST TrigVal) (mix : BST MixVal) (verts : BST VertexVal) (wt : WitTree)
    (htrig : BST.all (checkTrigEntry (4 * (120 * scaleFactor))) trig = true)
    (hmix : BST.all (checkMixEntry (4 * (120 * scaleFactor)) trig) mix = true)
    (hverts : BST.all (checkVertexEntry trig) verts = true)
    (htree : checkWitTree (120 * scaleFactor) (4 * (120 * scaleFactor)) mu trig mix verts wt (rootSimpI scaleFactor) = true) :
    CertTreeValid E8PhiPos (11 / 20) 86620 (mu : ℝ) wt.toCertTree E8Alcove :=
  checkWitTree_sound (by omega : 0 < 120 * scaleFactor) rfl mu htrig hmix hverts wt
    (rootSimpMatches scaleFactor hscale) htree

/-! ### Part 7 (mu1000): Concrete Compact Certificate (mu = 1000, 25 leaves: B = 2, L = 23, 25 Loewner vertices) -/

def certTrig_mu1000 : BST TrigVal :=
  (.node 97590 ⟨494272574935,494272574944,1040504657020,1040504657079⟩ (.node 49152 ⟨189935962315,189935962326,1642578103458,1642578103517⟩ (.node 31034 ⟨82076475339,82076475348,1231014899008,1231014899067⟩ (.node 20480 ⟨36826656586,36826656595,863554413063,863554413122⟩ (.node 12288 ⟨13453482355,13453482363,533705978393,533705978451⟩ (.node 8364 ⟨6260654090,6260654099,366511464034,366511464092⟩ (.node 0 ⟨0,0,0,0⟩ .leaf .leaf) (.node 10240 ⟨9366237547,9366237555,447008657147,447008657206⟩ .leaf .leaf)) (.node 15360 ⟨20923834774,20923834782,660935933646,660935933705⟩ (.node 14325 ⟨18229580262,18229580270,618486970637,618486970696⟩ .leaf .leaf) (.node 19576 ⟨33714029726,33714029735,828757811931,828757811990⟩ .leaf .leaf))) (.node 29787 ⟨75929269539,75929269548,1191774730366,1191774730425⟩ (.node 26993 ⟨62899082837,62899082846,1099518685177,1099518685236⟩ (.node 24576 ⟨52497008844,52497008852,1015169097108,1015169097167⟩ .leaf .leaf) (.node 29618 ⟨75111590027,75111590036,1186362597527,1186362597586⟩ .leaf .leaf)) (.node 30720 ⟨80509874941,80509874950,1221250362803,1221250362862⟩ (.node 30026 ⟨77091969501,77091969510,1199390570958,1199390571017⟩ .leaf .leaf) .leaf))) (.node 41090 ⟨138230904216,138230904224,1498581983119,1498581983172⟩ (.node 31695 ⟨85414805226,85414805234,1251310146131,1251310146190⟩ (.node 31428 ⟨84059774389,84059774398,1243154912924,1243154912983⟩ (.node 31226 ⟨83040524706,83040524715,1236946524873,1236946524932⟩ .leaf .leaf) (.node 31553 ⟨84693049020,84693049029,1246980140775,1246980140834⟩ .leaf .leaf)) (.node 40372 ⟨133875990738,133875990747,1482569777098,1482569777157⟩ (.node 37064 ⟨114447927670,114447927678,1402432935815,1402432935874⟩ .leaf .leaf) (.node 40960 ⟨137438953466,137438953476,1495720118554,1495720118607⟩ .leaf .leaf))) (.node 43169 ⟨151095129966,151095129977,1542079647612,1542079647677⟩ (.node 41872 ⟨143026332733,143026332742,1515446804687,1515446804740⟩ (.node 41244 ⟨139171013754,139171013763,1501950769061,1501950769121⟩ .leaf .leaf) (.node 42856 ⟨149135121159,149135121168,1535806576059,1535806576118⟩ .leaf .leaf)) (.node 45905 ⟨168551524045,168551524054,1592667433794,1592667433860⟩ (.node 43827 ⟨155241227887,155241227897,1554944652802,1554944652868⟩ .leaf .leaf) .leaf)))) (.node 82508 ⟨415879823141,415879823150,1482569777098,1482569777157⟩ (.node 79711 ⟨398660683911,398660683922,1542079647612,1542079647677⟩ (.node 73228 ⟨356471168803,356471168814,1649266169014,1649266169073⟩ (.node 61440 ⟨274877906944,274877906944,1727108826178,1727108826180⟩ (.node 49652 ⟨193284645074,193284645085,1649266169014,1649266169073⟩ .leaf .leaf) (.node 71680 ⟨346021544335,346021544343,1668259020001,1668259020054⟩ .leaf .leaf)) (.node 76975 ⟨381204289834,381204289843,1592667433794,1592667433860⟩ (.node 73728 ⟨359819851562,359819851573,1642578103458,1642578103517⟩ .leaf .leaf) (.node 79053 ⟨394514585991,394514586001,1554944652802,1554944652868⟩ .leaf .leaf))) (.node 81636 ⟨410584800125,410584800134,1501950769061,1501950769121⟩ (.node 80024 ⟨400620692720,400620692729,1535806576059,1535806576118⟩ (.node 79984 ⟨400370658494,400370658504,1536613736079,1536613736138⟩ .leaf .leaf) (.node 81008 ⟨406729481146,406729481155,1515446804687,1515446804740⟩ .leaf .leaf)) (.node 81920 ⟨412316860412,412316860422,1495720118554,1495720118607⟩ (.node 81790 ⟨411524909664,411524909672,1498581983119,1498581983172⟩ .leaf .leaf) .leaf))) (.node 91654 ⟨466715289173,466715289182,1236946524873,1236946524932⟩ (.node 86467 ⟨439000435419,439000435428,1385462440199,1385462440258⟩ (.node 85816 ⟨435307886210,435307886218,1402432935815,1402432935874⟩ (.node 85609 ⟨434124396643,434124396653,1407747902812,1407747902871⟩ .leaf .leaf) (.node 86016 ⟨436447086822,436447086831,1397260391488,1397260391541⟩ .leaf .leaf)) (.node 91452 ⟨465696039490,465696039499,1243154912924,1243154912983⟩ (.node 91185 ⟨464341008654,464341008662,1251310146131,1251310146190⟩ .leaf .leaf) .leaf)) (.node 93093 ⟨473826544340,473826544349,1191774730366,1191774730425⟩ (.node 92160 ⟨469245938938,469245938947,1221250362803,1221250362862⟩ (.node 91846 ⟨467679338540,467679338549,1231014899008,1231014899067⟩ .leaf .leaf) (.node 92854 ⟨472663844378,472663844387,1199390570958,1199390571017⟩ .leaf .leaf)) (.node 97280 ⟨492953212585,492953212594,1051397237045,1051397237104⟩ (.node 95887 ⟨486856731042,486856731051,1099518685177,1099518685236⟩ .leaf .leaf) .leaf))))) (.node 135168 ⟨536302331525,536302331533,(-533705978451),(-533705978393)⟩ (.node 114516 ⟨543495159789,543495159798,366511464034,366511464092⟩ (.node 108555 ⟨531526233618,531526233626,618486970637,618486970696⟩ (.node 103263 ⟨515903390496,515903390504,830345700646,830345700704⟩ (.node 102038 ⟨511646980435,511646980443,877360147440,877360147498⟩ (.node 98304 ⟨497258805036,497258805044,1015169097108,1015169097167⟩ .leaf .leaf) (.node 102400 ⟨512929157293,512929157302,863554413063,863554413122⟩ .leaf .leaf)) (.node 104448 ⟨519795915383,519795915391,784090999076,784090999135⟩ (.node 103304 ⟨516041784153,516041784162,828757811931,828757811990⟩ .leaf .leaf) (.node 107520 ⟨528831979106,528831979114,660935933646,660935933705⟩ .leaf .leaf))) (.node 110592 ⟨536302331525,536302331533,533705978393,533705978451⟩ (.node 109568 ⟨533989227011,533989227020,576520772797,576520772856⟩ (.node 108698 ⟨531884395686,531884395694,612587318200,612587318258⟩ .leaf .leaf) (.node 110209 ⟨535458068096,535458068105,549764113398,549764113463⟩ .leaf .leaf)) (.node 112640 ⟨540389576333,540389576341,447008657147,447008657206⟩ (.node 111946 ⟨539085545330,539085545338,476536737210,476536737268⟩ .leaf .leaf) .leaf))) (.node 128000 ⟨547404195285,547404195293,(-225432938664),(-225432938606)⟩ (.node 117760 ⟨547404195285,547404195293,225432938606,225432938664⟩ (.node 115798 ⟨545262443251,545262443259,311006010428,311006010486⟩ (.node 114688 ⟨543749072112,543749072120,359086116244,359086116302⟩ .leaf .leaf) (.node 117527 ⟨547185632885,547185632893,235629176527,235629176585⟩ .leaf .leaf)) (.node 122880 ⟨549755813888,549755813888,0,0⟩ (.node 118784 ⟨548250003950,548250003958,180532031470,180532031528⟩ .leaf .leaf) (.node 126382 ⟨548654808794,548654808802,(-154427317302),(-154427317245)⟩ .leaf .leaf))) (.node 131244 ⟨543495159789,543495159798,(-366511464092),(-366511464034)⟩ (.node 129024 ⟨546371610716,546371610724,(-270179345321),(-270179345263)⟩ (.node 128233 ⟨547185632885,547185632893,(-235629176585),(-235629176527)⟩ .leaf .leaf) (.node 131072 ⟨543749072112,543749072120,(-359086116302),(-359086116244)⟩ .leaf .leaf)) (.node 133814 ⟨539085545330,539085545338,(-476536737268),(-476536737210)⟩ (.node 133120 ⟨540389576333,540389576341,(-447008657206),(-447008657147)⟩ .leaf .leaf) .leaf)))) (.node 149873 ⟨486856731042,486856731051,(-1099518685236),(-1099518685177)⟩ (.node 142814 ⟨514824443331,514824443339,(-842591862540),(-842591862481)⟩ (.node 138240 ⟨528831979106,528831979114,(-660935933705),(-660935933646)⟩ (.node 137205 ⟨531526233618,531526233626,(-618486970696),(-618486970637)⟩ (.node 135551 ⟨535458068096,535458068105,(-549764113463),(-549764113398)⟩ .leaf .leaf) (.node 138148 ⟨529078697068,529078697077,(-657180996696),(-657180996637)⟩ .leaf .leaf)) (.node 140912 ⟨521059276008,521059276016,(-768313008183),(-768313008125)⟩ (.node 139798 ⟨524441634255,524441634263,(-723953010072),(-723953010013)⟩ .leaf .leaf) (.node 141312 ⟨519795915383,519795915391,(-784090999135),(-784090999076)⟩ .leaf .leaf))) (.node 147752 ⟨496029751799,496029751808,(-1025713889049),(-1025713888990)⟩ (.node 144351 ⟨509370940735,509370940744,(-901169142754),(-901169142695)⟩ (.node 143360 ⟨512929157293,512929157302,(-863554413122),(-863554413063)⟩ .leaf .leaf) (.node 147456 ⟨497258805036,497258805044,(-1015169097167),(-1015169097108)⟩ .leaf .leaf)) (.node 149145 ⟨490076865216,490076865225,(-1074539911365),(-1074539911306)⟩ (.node 148480 ⟨492953212585,492953212594,(-1051397237104),(-1051397237045)⟩ .leaf .leaf) .leaf))) (.node 196608 ⟨189935962315,189935962326,(-1642578103517),(-1642578103458)⟩ (.node 159744 ⟨436447086822,436447086831,(-1397260391541),(-1397260391488)⟩ (.node 153600 ⟨469245938938,469245938947,(-1221250362862),(-1221250362803)⟩ (.node 152906 ⟨472663844378,472663844387,(-1199390571017),(-1199390570958)⟩ .leaf .leaf) (.node 154106 ⟨466715289173,466715289182,(-1236946524932),(-1236946524873)⟩ .leaf .leaf)) (.node 184320 ⟨274877906944,274877906944,(-1727108826180),(-1727108826178)⟩ (.node 163840 ⟨412316860412,412316860422,(-1495720118607),(-1495720118554)⟩ .leaf .leaf) .leaf)) (.node 231435 ⟨18229580262,18229580270,(-618486970696),(-618486970637)⟩ (.node 215040 ⟨80509874941,80509874950,(-1221250362862),(-1221250362803)⟩ (.node 204800 ⟨137438953466,137438953476,(-1495720118607),(-1495720118554)⟩ .leaf .leaf) (.node 218767 ⟨62899082837,62899082846,(-1099518685236),(-1099518685177)⟩ .leaf .leaf)) (.node 245760 ⟨0,0,0,0⟩ (.node 237396 ⟨6260654090,6260654099,(-366511464092),(-366511464034)⟩ .leaf .leaf) .leaf))))))

def certMix_mu1000 : BST MixVal :=
  (.node 10066452480 ⟨1649267441664,(-139924347503),(-134953559441),49652,73228,184320⟩ (.node 5033271296 ⟨1498576613382,(-112325019105),(-87207831683),41090,81790,184320⟩ (.node 110592 ⟨1191782958953,(-68520191147),22384525558,29787,93093,184320⟩ (.node 86016 ⟨1246991676648,(-75408973872),5,31553,86016,184320⟩ (.node 73728 ⟨1199399505226,(-69447134524),6,30026,73728,184320⟩ (.node 71680 ⟨1186359580591,(-67864026084),4,29618,71680,184320⟩ .leaf .leaf) (.node 81920 ⟨1236950581248,(-74125578034),6,31226,81920,184320⟩ .leaf .leaf)) (.node 98304 ⟨1243147012600,(-74915944220),3097461770,31428,91452,184320⟩ (.node 92160 ⟨1251322503847,(-75966356639),60918604,31695,91185,184320⟩ .leaf .leaf) (.node 102400 ⟨1231029977512,(-73376986572),7617811704,31034,91846,184320⟩ .leaf .leaf))) (.node 184320 ⟨366503875925,(-6212905016),372718677984,8364,114516,184320⟩ (.node 147456 ⟨828764675067,(-32302346404),167675822759,19576,103304,184320⟩ (.node 122880 ⟨1099511627776,(-57866330048),57866330048,26993,95887,184320⟩ .leaf .leaf) (.node 163840 ⟨618475290624,(-17821143433),258341258688,14325,108555,184320⟩ .leaf .leaf)) (.node 5033267200 ⟨1501960815298,(-112892278727),(-88332315034),41244,81636,184320⟩ (.node 245760 ⟨0,0,549755813888,0,122880,245760⟩ .leaf .leaf) .leaf))) (.node 7549876224 ⟨1515450654889,(-115172825643),(-92796687914),41872,81008,184320⟩ (.node 6039945216 ⟨1243147012600,(-74915154182),3098251808,31428,91452,184320⟩ (.node 6039904256 ⟨1542085078148,(-119780398843),(-101506326343),43169,79711,184320⟩ (.node 5033308160 ⟨1231029977512,(-73376986572),7617811704,31034,91846,184320⟩ .leaf .leaf) (.node 6039908352 ⟨1535800311914,(-118680522873),(-99464132406),42856,80024,184320⟩ .leaf .leaf)) (.node 7549870080 ⟨1554944255988,(-122055920182),(-105660393924),43827,79053,184320⟩ (.node 7549859840 ⟨1592673530258,(-128941042342),(-117639908899),45905,76975,184320⟩ .leaf .leaf) .leaf)) (.node 7549925376 ⟨877366168620,(-29160896137),147371082552,30720,102038,184320⟩ (.node 7549888512 ⟨1402438327948,(-97059663581),(-54403686505),37064,85816,184320⟩ (.node 7549880320 ⟨1482580396632,(-109674462978),(-81859921450),40372,82508,184320⟩ .leaf .leaf) (.node 7549900800 ⟨1251322503847,(-75966356639),60918604,31695,91185,184320⟩ .leaf .leaf)) (.node 7549962240 ⟨310988851198,41636268541,398734484266,30720,115798,184320⟩ (.node 7549941760 ⟨612566742407,3939032140,260954849908,30720,108698,184320⟩ .leaf .leaf) .leaf)))) (.node 15099801600 ⟨(-366503875925),360290970909,739222553909,0,131244,237396⟩ (.node 10066554880 ⟨235609634523,98170681045,434518037501,40960,117527,184320⟩ (.node 10066493440 ⟨1236950581248,(-68719476742),5406101298,40960,91654,184320⟩ (.node 10066472960 ⟨1501960815298,(-112892278727),(-88332315034),41244,81636,184320⟩ (.node 10066468864 ⟨1542085078148,(-119780398843),(-101506326343),43169,79711,184320⟩ .leaf .leaf) (.node 10066481152 ⟨1407753099024,(-97186563038),(-56257315045),40960,85609,184320⟩ .leaf .leaf)) (.node 10066518016 ⟨830353503618,(-953297137),167008259074,40960,103263,184320⟩ (.node 10066505728 ⟨1040513160148,(-35979906559),81091536896,40960,97590,184320⟩ .leaf .leaf) (.node 10066534400 ⟨549755813888,45812984484,288926519529,40960,110209,184320⟩ .leaf .leaf))) (.node 12079808512 ⟨476530495920,94629863131,322022723855,49152,111946,184320⟩ (.node 12079755264 ⟨1385465476834,(-87157133052),(-48454672756),49152,86467,184320⟩ (.node 12079742976 ⟨1536614213599,(-117386880405),(-99729204798),49152,79984,184320⟩ .leaf .leaf) (.node 12079767552 ⟨1199399505226,(-49943938731),19503195799,49152,92854,184320⟩ .leaf .leaf)) (.node 15099760640 ⟨(-235609634523),333780315568,670127672024,0,128233,204800⟩ (.node 15099752448 ⟨(-154439899316),313487881767,628078442980,0,126382,196608⟩ .leaf .leaf) .leaf))) (.node 25166123008 ⟨(-842590943417),864008717048,1004464010962,0,142814,196608⟩ (.node 22649530368 ⟨(-657199944994),715695918310,898511203933,0,138148,196608⟩ (.node 20132945920 ⟨(-549755813888),595568798372,838682333417,0,135551,204800⟩ (.node 20132937728 ⟨(-476530495920),571160359051,798553219775,0,133814,196608⟩ .leaf .leaf) (.node 20132986880 ⟨(-618475290624),600654147191,876816549312,0,137205,231435⟩ .leaf .leaf)) (.node 24159485952 ⟨(-768307106800),804581647755,961586385715,0,140912,196608⟩ (.node 22649538560 ⟨(-723942513754),740724381594,936250779614,0,139798,204800⟩ .leaf .leaf) .leaf)) (.node 30199308288 ⟨(-1199399505226),1149455566495,1218902701025,0,152906,196608⟩ (.node 27682715648 ⟨(-1025717894685),1010510278063,1112696487062,0,147752,196608⟩ (.node 25166131200 ⟨(-901176489179),888419361115,1038692315343,0,144351,204800⟩ .leaf .leaf) (.node 27682723840 ⟨(-1074534994308),1032884782056,1142183396896,0,149145,204800⟩ .leaf .leaf)) (.node 30199357440 ⟨(-1099511627776),1041645297728,1157377957824,0,149873,218767⟩ (.node 30199316480 ⟨(-1236950581248),1168231104506,1242356682546,0,154106,204800⟩ .leaf .leaf) .leaf)))))

private def vData_mu1000_0 : VertexVal := ⟨⟨0,0,0,0,0,0,23040,23040⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩))))) (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))) (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))) (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))))))⟩
private def vData_mu1000_1 : VertexVal := ⟨⟨0,0,0,0,0,0,0,30720⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))))⟩
private def vData_mu1000_2 : VertexVal := ⟨⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,[⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩))))) (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨0,0,0⟩)))))))⟩
private def vData_mu1000_3 : VertexVal := ⟨⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨122880,549755813888,549755813888⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨122880,549755813888,549755813888⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨122880,549755813888,549755813888⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨122880,549755813888,549755813888⟩,⟨30720,80509874941,80509874950⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨92160,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨30720,80509874941,80509874950⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))) (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))))⟩
private def vData_mu1000_4 : VertexVal := ⟨⟨0,0,5120,5120,5120,5120,5120,25600⟩,[⟨0,0,0⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨102400,512929157293,512929157302⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨102400,512929157293,512929157302⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨40960,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨0,0,0⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨102400,512929157293,512929157302⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨102400,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨102400,512929157293,512929157302⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨20480,36826656586,36826656595⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨20480,36826656586,36826656595⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨20480,36826656586,36826656595⟩)))) (.node (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨20480,36826656586,36826656595⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨20480,36826656586,36826656595⟩)))))))⟩
private def vData_mu1000_5 : VertexVal := ⟨⟨0,0,0,6144,6144,6144,6144,24576⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨98304,497258805036,497258805044⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨98304,497258805036,497258805044⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨98304,497258805036,497258805044⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨122880,549755813888,549755813888⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨122880,549755813888,549755813888⟩,⟨49152,189935962315,189935962326⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨98304,497258805036,497258805044⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨98304,497258805036,497258805044⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨98304,497258805036,497258805044⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨73728,359819851562,359819851573⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨73728,359819851562,359819851573⟩,⟨0,0,0⟩,⟨73728,359819851562,359819851573⟩,⟨73728,359819851562,359819851573⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨73728,359819851562,359819851573⟩)) (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨73728,359819851562,359819851573⟩)))) (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨73728,359819851562,359819851573⟩)) (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨73728,359819851562,359819851573⟩))))) (.node (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨73728,359819851562,359819851573⟩)) (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨73728,359819851562,359819851573⟩)))) (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨24576,52497008844,52497008852⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨73728,359819851562,359819851573⟩)) (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨73728,359819851562,359819851573⟩)))) (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨24576,52497008844,52497008852⟩))))) (.node (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨24576,52497008844,52497008852⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨24576,52497008844,52497008852⟩)))))))⟩
private def vData_mu1000_6 : VertexVal := ⟨⟨0,0,0,0,7680,7680,7680,23040⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨92160,469245938938,469245938947⟩))))) (.node (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨30720,80509874941,80509874950⟩))))) (.node (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))))⟩
private def vData_mu1000_7 : VertexVal := ⟨⟨0,0,0,0,0,10240,10240,20480⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩))))) (.node (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))))))⟩
private def vData_mu1000_8 : VertexVal := ⟨⟨0,0,0,0,0,0,30720,30720⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))))))⟩
private def vData_mu1000_9 : VertexVal := ⟨⟨0,0,0,0,0,15360,15360,30720⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨184320,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))))⟩
private def vData_mu1000_10 : VertexVal := ⟨⟨0,0,0,0,0,20480,20480,40960⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩))))) (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))))))⟩
private def vData_mu1000_11 : VertexVal := ⟨⟨0,0,0,0,15360,15360,15360,46080⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩,⟨245760,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨184320,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨184320,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨184320,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨184320,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))))⟩
private def vData_mu1000_12 : VertexVal := ⟨⟨0,0,0,12288,12288,12288,12288,49152⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨196608,189935962315,189935962326⟩,⟨0,0,0⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨196608,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨196608,189935962315,189935962326⟩,⟨98304,497258805036,497258805044⟩,⟨98304,497258805036,497258805044⟩,⟨98304,497258805036,497258805044⟩,⟨245760,0,0⟩,⟨98304,497258805036,497258805044⟩,⟨98304,497258805036,497258805044⟩,⟨245760,0,0⟩,⟨98304,497258805036,497258805044⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨196608,189935962315,189935962326⟩,⟨0,0,0⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨196608,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨196608,189935962315,189935962326⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨147456,497258805036,497258805044⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨147456,497258805036,497258805044⟩,⟨0,0,0⟩,⟨147456,497258805036,497258805044⟩,⟨147456,497258805036,497258805044⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨196608,189935962315,189935962326⟩) (.leaf ⟨147456,497258805036,497258805044⟩)) (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨196608,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨196608,189935962315,189935962326⟩)) (.node (.leaf ⟨196608,189935962315,189935962326⟩) (.leaf ⟨147456,497258805036,497258805044⟩)))) (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨147456,497258805036,497258805044⟩)) (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨147456,497258805036,497258805044⟩))))) (.node (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨147456,497258805036,497258805044⟩)) (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨147456,497258805036,497258805044⟩)))) (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨49152,189935962315,189935962326⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨147456,497258805036,497258805044⟩)) (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨147456,497258805036,497258805044⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨147456,497258805036,497258805044⟩)))) (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨49152,189935962315,189935962326⟩))))) (.node (.node (.node (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨98304,497258805036,497258805044⟩))) (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨98304,497258805036,497258805044⟩)) (.node (.leaf ⟨98304,497258805036,497258805044⟩) (.leaf ⟨49152,189935962315,189935962326⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨49152,189935962315,189935962326⟩)))))))⟩
private def vData_mu1000_13 : VertexVal := ⟨⟨0,0,0,6144,6144,6144,21504,39936⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨86016,436447086822,436447086831⟩,⟨159744,436447086822,436447086831⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨86016,436447086822,436447086831⟩,⟨159744,436447086822,436447086831⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨86016,436447086822,436447086831⟩,⟨159744,436447086822,436447086831⟩,⟨49152,189935962315,189935962326⟩,⟨49152,189935962315,189935962326⟩,⟨110592,536302331525,536302331533⟩,⟨184320,274877906944,274877906944⟩,⟨49152,189935962315,189935962326⟩,⟨110592,536302331525,536302331533⟩,⟨184320,274877906944,274877906944⟩,⟨110592,536302331525,536302331533⟩,⟨184320,274877906944,274877906944⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨86016,436447086822,436447086831⟩,⟨159744,436447086822,436447086831⟩,⟨0,0,0⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨86016,436447086822,436447086831⟩,⟨159744,436447086822,436447086831⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨24576,52497008844,52497008852⟩,⟨86016,436447086822,436447086831⟩,⟨159744,436447086822,436447086831⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨135168,536302331525,536302331533⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨135168,536302331525,536302331533⟩,⟨61440,274877906944,274877906944⟩,⟨135168,536302331525,536302331533⟩,⟨73728,359819851562,359819851573⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨159744,436447086822,436447086831⟩) (.leaf ⟨73728,359819851562,359819851573⟩)) (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨159744,436447086822,436447086831⟩))) (.node (.node (.leaf ⟨73728,359819851562,359819851573⟩) (.leaf ⟨159744,436447086822,436447086831⟩)) (.node (.leaf ⟨159744,436447086822,436447086831⟩) (.leaf ⟨73728,359819851562,359819851573⟩)))) (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨135168,536302331525,536302331533⟩)) (.node (.leaf ⟨135168,536302331525,536302331533⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨135168,536302331525,536302331533⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨135168,536302331525,536302331533⟩))))) (.node (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨135168,536302331525,536302331533⟩)) (.node (.leaf ⟨135168,536302331525,536302331533⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨135168,536302331525,536302331533⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨135168,536302331525,536302331533⟩)))) (.node (.node (.node (.leaf ⟨110592,536302331525,536302331533⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨110592,536302331525,536302331533⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨110592,536302331525,536302331533⟩)) (.node (.leaf ⟨110592,536302331525,536302331533⟩) (.leaf ⟨24576,52497008844,52497008852⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨135168,536302331525,536302331533⟩)) (.node (.leaf ⟨135168,536302331525,536302331533⟩) (.leaf ⟨49152,189935962315,189935962326⟩))) (.node (.node (.leaf ⟨135168,536302331525,536302331533⟩) (.leaf ⟨49152,189935962315,189935962326⟩)) (.node (.leaf ⟨49152,189935962315,189935962326⟩) (.leaf ⟨135168,536302331525,536302331533⟩)))) (.node (.node (.node (.leaf ⟨110592,536302331525,536302331533⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨110592,536302331525,536302331533⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨110592,536302331525,536302331533⟩)) (.node (.leaf ⟨110592,536302331525,536302331533⟩) (.leaf ⟨24576,52497008844,52497008852⟩))))) (.node (.node (.node (.node (.leaf ⟨110592,536302331525,536302331533⟩) (.leaf ⟨24576,52497008844,52497008852⟩)) (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨110592,536302331525,536302331533⟩))) (.node (.node (.leaf ⟨24576,52497008844,52497008852⟩) (.leaf ⟨110592,536302331525,536302331533⟩)) (.node (.leaf ⟨110592,536302331525,536302331533⟩) (.leaf ⟨24576,52497008844,52497008852⟩)))) (.node (.node (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨86016,436447086822,436447086831⟩)) (.node (.leaf ⟨86016,436447086822,436447086831⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨86016,436447086822,436447086831⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨86016,436447086822,436447086831⟩)))))))⟩
private def vData_mu1000_14 : VertexVal := ⟨⟨0,0,10240,10240,10240,10240,10240,51200⟩,[⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨204800,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨204800,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨204800,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨204800,137438953466,137438953476⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨204800,137438953466,137438953476⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨204800,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))))))⟩
private def vData_mu1000_15 : VertexVal := ⟨⟨0,0,5120,5120,5120,5120,20480,40960⟩,[⟨0,0,0⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨20480,36826656586,36826656595⟩,⟨81920,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨81920,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨20480,36826656586,36826656595⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨20480,36826656586,36826656595⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨20480,36826656586,36826656595⟩)))) (.node (.node (.node (.leaf ⟨20480,36826656586,36826656595⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨20480,36826656586,36826656595⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))))))⟩
private def vData_mu1000_16 : VertexVal := ⟨⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨184320,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨245760,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨245760,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨245760,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨245760,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨184320,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨184320,274877906944,274877906944⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨184320,274877906944,274877906944⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))))⟩
private def vData_mu1000_17 : VertexVal := ⟨⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨153600,469245938938,469245938947⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩,⟨245760,0,0⟩],[⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨30720,80509874941,80509874950⟩,⟨92160,469245938938,469245938947⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨153600,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨153600,469245938938,469245938947⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨153600,469245938938,469245938947⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨153600,469245938938,469245938947⟩,⟨61440,274877906944,274877906944⟩,⟨153600,469245938938,469245938947⟩,⟨92160,469245938938,469245938947⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨153600,469245938938,469245938947⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨153600,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨153600,469245938938,469245938947⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨153600,469245938938,469245938947⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨153600,469245938938,469245938947⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨153600,469245938938,469245938947⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))) (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))))))⟩
private def vData_mu1000_18 : VertexVal := ⟨⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,[⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨81920,412316860412,412316860422⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨163840,412316860412,412316860422⟩,⟨163840,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨245760,0,0⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))))) (.node (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨0,0,0⟩)))))))⟩
private def vData_mu1000_19 : VertexVal := ⟨⟨5120,5120,5120,5120,5120,15360,15360,46080⟩,[⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨204800,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨204800,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨204800,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨204800,137438953466,137438953476⟩,⟨81920,412316860412,412316860422⟩,⟨81920,412316860412,412316860422⟩,⟨204800,137438953466,137438953476⟩,⟨122880,549755813888,549755813888⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨163840,412316860412,412316860422⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨163840,412316860412,412316860422⟩,⟨0,0,0⟩,⟨122880,549755813888,549755813888⟩,⟨122880,549755813888,549755813888⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨204800,137438953466,137438953476⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨163840,412316860412,412316860422⟩)) (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨163840,412316860412,412316860422⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))))))⟩
private def vData_mu1000_20 : VertexVal := ⟨⟨5120,5120,5120,5120,5120,5120,20480,40960⟩,[⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨102400,512929157293,512929157302⟩,⟨184320,274877906944,274877906944⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨61440,274877906944,274877906944⟩,⟨143360,512929157293,512929157302⟩,⟨81920,412316860412,412316860422⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨184320,274877906944,274877906944⟩) (.leaf ⟨81920,412316860412,412316860422⟩)) (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨143360,512929157293,512929157302⟩))) (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)))) (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩))))) (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩)))) (.node (.node (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨0,0,0⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨81920,412316860412,412316860422⟩) (.leaf ⟨143360,512929157293,512929157302⟩)) (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩))) (.node (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩)))) (.node (.node (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨0,0,0⟩))))) (.node (.node (.node (.node (.leaf ⟨143360,512929157293,512929157302⟩) (.leaf ⟨40960,137438953466,137438953476⟩)) (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩))) (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨0,0,0⟩)))) (.node (.node (.node (.leaf ⟨40960,137438953466,137438953476⟩) (.leaf ⟨102400,512929157293,512929157302⟩)) (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨0,0,0⟩))) (.node (.node (.leaf ⟨102400,512929157293,512929157302⟩) (.leaf ⟨0,0,0⟩)) (.node (.leaf ⟨0,0,0⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))))⟩
private def vData_mu1000_21 : VertexVal := ⟨⟨0,0,0,0,0,0,0,61440⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨0,0,0⟩,⟨245760,0,0⟩,⟨245760,0,0⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))))))⟩
private def vData_mu1000_22 : VertexVal := ⟨⟨5120,5120,5120,5120,5120,5120,5120,40960⟩,[⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨40960,137438953466,137438953476⟩,⟨184320,274877906944,274877906944⟩,⟨40960,137438953466,137438953476⟩,⟨184320,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨143360,512929157293,512929157302⟩,⟨0,0,0⟩,⟨143360,512929157293,512929157302⟩,⟨143360,512929157293,512929157302⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨153600,469245938938,469245938947⟩) (.leaf ⟨112640,540389576333,540389576341⟩)) (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨112640,540389576333,540389576341⟩))) (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨112640,540389576333,540389576341⟩)) (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)))) (.node (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨112640,540389576333,540389576341⟩)) (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩))) (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩))))) (.node (.node (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨112640,540389576333,540389576341⟩)) (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩))) (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩)))) (.node (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩))) (.node (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨112640,540389576333,540389576341⟩)) (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩))) (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩)))) (.node (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩))) (.node (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨30720,80509874941,80509874950⟩))))) (.node (.node (.node (.node (.leaf ⟨112640,540389576333,540389576341⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩))) (.node (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))) (.node (.node (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨71680,346021544335,346021544343⟩)) (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨71680,346021544335,346021544343⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))))⟩
private def vData_mu1000_23 : VertexVal := ⟨⟨0,0,0,0,0,0,15360,46080⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨245760,0,0⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨61440,274877906944,274877906944⟩,⟨184320,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))))) (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))) (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))))) (.node (.node (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩))) (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)))) (.node (.node (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)) (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩))) (.node (.node (.leaf ⟨122880,549755813888,549755813888⟩) (.leaf ⟨61440,274877906944,274877906944⟩)) (.node (.leaf ⟨61440,274877906944,274877906944⟩) (.leaf ⟨122880,549755813888,549755813888⟩)))))))⟩
private def vData_mu1000_24 : VertexVal := ⟨⟨0,0,0,0,0,0,15360,30720⟩,[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨184320,274877906944,274877906944⟩],[⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨0,0,0⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨61440,274877906944,274877906944⟩,⟨122880,549755813888,549755813888⟩,⟨61440,274877906944,274877906944⟩],(.node (.node (.node (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))) (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩))))) (.node (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))) (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))))) (.node (.node (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))) (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))))) (.node (.node (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩))) (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)))) (.node (.node (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)) (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩))) (.node (.node (.leaf ⟨92160,469245938938,469245938947⟩) (.leaf ⟨30720,80509874941,80509874950⟩)) (.node (.leaf ⟨30720,80509874941,80509874950⟩) (.leaf ⟨92160,469245938938,469245938947⟩)))))))⟩

def certVerts_mu1000 : BST VertexVal :=
  (.node 12 vData_mu1000_12 (.node 6 vData_mu1000_6 (.node 3 vData_mu1000_3 (.node 1 vData_mu1000_1 (.node 0 vData_mu1000_0 .leaf .leaf) (.node 2 vData_mu1000_2 .leaf .leaf)) (.node 5 vData_mu1000_5 (.node 4 vData_mu1000_4 .leaf .leaf) .leaf)) (.node 9 vData_mu1000_9 (.node 8 vData_mu1000_8 (.node 7 vData_mu1000_7 .leaf .leaf) .leaf) (.node 11 vData_mu1000_11 (.node 10 vData_mu1000_10 .leaf .leaf) .leaf))) (.node 19 vData_mu1000_19 (.node 16 vData_mu1000_16 (.node 14 vData_mu1000_14 (.node 13 vData_mu1000_13 .leaf .leaf) (.node 15 vData_mu1000_15 .leaf .leaf)) (.node 18 vData_mu1000_18 (.node 17 vData_mu1000_17 .leaf .leaf) .leaf)) (.node 22 vData_mu1000_22 (.node 21 vData_mu1000_21 (.node 20 vData_mu1000_20 .leaf .leaf) .leaf) (.node 24 vData_mu1000_24 (.node 23 vData_mu1000_23 .leaf .leaf) .leaf))))

private def leafR_mu1000_0 : SimpR :=
  ⟨⟨120447642,(-8963173),121486373,(-8736671),(-11382329),120968552,(-3711853),(-5436424),(-6189803),119063188,(-3851544),(-4239955),(-4875371),(-12338815),115614581,4305948,4449643,4653783,7637846,4521096,105040221,7220513,8105673,9115066,14415808,16642121,32408243,269997988,6559294,7126966,8041318,13805025,15995076,44983907,290273621,107132416⟩,
   ⟨127607597,(-4439718),128824030,(-4340275),(-6406412),128668029,(-2490634),(-3950964),(-4249172),126551121,(-2758118),(-2687795),(-2921371),(-6964991),123814387,2478794,2680149,2716305,2331349,(-1753130),119531168,2554813,3009318,3259450,5326266,6510513,14609689,96851397,3659289,4420096,4741327,6541455,7583077,15302945,23729925,385002510⟩,
   ⟨139662453,13171722,140227492,13192928,10019909,139867051,17056269,14018821,13026895,139672390,16564027,15151691,14081602,9484881,138941474,23359688,21281646,19787181,22409137,21401490,124144541,27291753,25059340,23345734,23618555,22665659,30735136,109216113,133875511,121622666,113224065,99998475,93232057,84778251,63094672,203535091⟩,
   ⟨133176738,(-16956087),138415295,(-16970371),8888793,138127834,(-15272004),11393948,10696631,138112144,(-15528302),12546771,11777640,9735995,136768595,(-16660413),19833361,18610370,19180183,17258434,125229492,(-22359487),22704114,21274226,21252112,20295309,26147247,109066380,(-102665053),92428657,86648660,81175052,75307967,76383230,61194099,281280630⟩,
   ⟨132509570,(-8008833),131569213,(-1027371),(-643181),140084954,753845,810714,17340029,140651073,409182,661138,18424554,15830750,140063288,3140386,3578115,27668261,27032213,24527664,127928996,1619936,2200252,32020724,29605835,26955722,32237142,114256965,2596479,3691465,139604382,123399408,109802828,100639619,78704889,238509472⟩,
   ⟨122781306,(-5300697),123077003,(-5339960),(-7662307),122836557,1231669,1637837,1782847,142229751,897287,1135864,1248472,23260864,142133652,5195974,5609360,6011147,35257428,31008525,131982710,3484314,4091075,4316145,38958179,33514258,36933675,120238410,4866261,5933396,6277435,168214324,141864583,124016773,93859894,203488718⟩,
   ⟨116549287,(-5559667),117832378,(-5575989),(-7918505),117565237,(-3550852),(-5208148),(-5555084),118114024,3144793,3411260,3665391,2492458,153311208,4935718,5267184,5650785,8298463,46130423,146252998,3621120,4179560,4454890,6460351,48374142,42053229,139294412,4908211,5818026,6207615,8089066,201797193,158527768,117293102,166057445⟩,
   ⟨107123183,(-7741047),108384019,(-7713399),(-10607745),107865650,(-2676547),(-4604695),(-5106430),107807097,(-3102889),(-3016342),(-3354133),(-10578375),107081009,6554538,6792668,7464180,14516034,16473342,172960149,5586515,6491228,7186810,11948510,14297787,59266088,170070559,6354732,7423682,8215247,13549703,16158191,243138869,163013606,95577225⟩,
   ⟨146078520,(-3695779),147162896,(-3409128),(-4948008),147086614,(-3566379),(-4618248),(-5053737),145088603,(-3563080),(-3739551),(-4145031),(-6307622),142735655,(-1756445),(-1900857),(-2247051),(-4298704),(-7463108),138874855,1849429,1988942,2337964,2678628,2803856,2868430,315358982,1304227,1207578,1530972,2063600,1979357,1878652,303053004,141442733⟩⟩
private def leafR_mu1000_1 : SimpR :=
  ⟨⟨107580191,(-7708162),108838066,(-7680632),(-10558841),108326632,(-2665177),(-4583871),(-5078975),107305387,(-3089708),(-3001887),(-3335216),(-10624222),105610736,6526694,6760378,7422246,12650794,12631509,181383481,5562783,6460780,7146956,11996909,14501200,56929271,168723259,6327737,7388880,8169708,13604526,16388039,232638491,171187047,103575558⟩,
   ⟨125205313,(-4524902),126441839,(-4423551),(-6533014),126276543,(-2538421),(-4028789),(-4340949),125132385,(-2811037),(-2742185),(-2985879),(-7053889),124064378,2526354,2734016,2776522,4380289,3788550,96249536,2603831,3069490,3330711,5397296,6513509,17641978,100080996,3729498,4508349,4844991,6631107,7589582,19014238,21820357,385975195⟩,
   ⟨140141139,13126731,140708460,13147864,9994081,140351109,16998009,13981791,12998117,139425634,16507449,15110474,14049377,9529555,137955382,30998349,28191089,26229674,26519965,23824485,112149886,27198531,24991105,23292183,23706434,22862168,27915955,111743842,133418227,121292403,112965286,100400059,94073284,65565128,68585548,209924931⟩,
   ⟨132465871,(-17047080),137720235,(-17061441),8911169,137429852,(-15353960),11431217,10726390,137077252,(-15611634),12589519,11812006,9778658,135542458,(-22874072),25043917,23484398,23041079,20438620,110568654,(-22479478),22789073,21343355,21362465,20410215,24921149,110812698,(-103215997),92759107,86915827,81572403,75703326,67690657,62254172,283365578⟩,
   ⟨132523253,(-8008006),131583044,(-1027265),(-643101),140097898,753768,810619,17338425,139927944,409140,661063,18422850,15912985,138595254,3140062,3577699,35386530,32469769,27966638,117365846,1619769,2200001,32017761,29759573,27206816,30769862,115713215,2596211,3691044,139591476,124040327,110822517,91661546,80578299,241367085⟩,
   ⟨122165129,(-5327433),122461154,(-5366893),(-7703178),122216910,1237881,1646613,1793531,140641443,901812,1141969,1255963,23523144,139327814,5222182,5639844,6047717,42761894,35117790,123949827,3501888,4113174,4342329,39396661,34040758,35550987,119921358,4890806,5965365,6315411,170111883,144082961,116343914,95315228,204086835⟩,
   ⟨116932706,(-5541437),118212492,(-5557705),(-7891326),117948038,(-3539209),(-5190307),(-5533563),118105861,3134481,3399322,3650937,2489626,150476305,4919534,5248728,5628470,7515790,51477783,145270971,3609247,4165006,4437374,6457181,49287671,40271357,138819492,4892117,5797806,6183255,8084619,205601961,151271864,119159315,166434994⟩,
   ⟨144118175,(-2377297),145244758,(-2289247),(-3806868),145196275,(-2202148),(-3222749),(-3394383),144106047,(-2438987),(-2098088),(-2239716),(-4251837),143270014,13469,(-101154),(-191244),(-380082),(-1105948),223407321,80779,189579,281960,494260,1222910,50039822,209016269,677659,1038760,1153328,1127492,1684494,215799975,179412431,179250125⟩,
   ⟨141153832,(-3824720),142272340,(-3528069),(-5124381),142187696,(-3690806),(-4783575),(-5245615),141009380,(-3687392),(-3874668),(-4303417),(-6516992),140087464,(-1817726),(-1969438),(-2332290),(-2650552),(-2752473),116361031,1913953,2060722,2426718,2770688,2877759,3283678,315238563,1349730,1251493,1589020,2132787,2031326,2640719,303154223,141163067⟩⟩
private def leafR_mu1000_2 : SimpR :=
  ⟨⟨143627236,(-17003206),143775231,(-16914855),(-21061529),142234755,(-1655650),(-3512098),(-4158380),143547069,(-1281907),(-1717064),(-2078336),(-15778880),142007950,12714099,14739175,16984209,26182759,27567785,210326700,16419829,19104460,22219297,33964180,38835427,(-12160072),195858562,16188197,19095361,22208895,33967538,39038227,175506338,206492044,180687473⟩,
   ⟨114226414,(-8915911),115324860,(-8804819),(-13410912),114551034,(-1951202),(-5467690),(-6253634),113948274,(-1481262),(-3248598),(-3760209),(-8951195),112853986,5066806,7388479,8187696,10633615,9547400,77534761,9726357,12644543,14311648,20724958,23649872,3676283,86232356,9915889,13158207,14888736,21274737,24474294,(-15266050),5792402,379767986⟩,
   ⟨130232972,8972938,131193584,8995680,4405887,131118023,24423371,19214865,18553448,126825447,24338274,20821687,20107217,7138765,125098253,26260778,26395701,25496810,23238203,20223357,101699000,26786901,27128698,26250683,32744612,32043590,10328901,92190698,139525720,131780832,127427004,96863518,91488628,49625390,72135787,191168690⟩,
   ⟨121969295,(-26641797),125878153,(-26657393),5443763,125757081,(-20319579),13655202,13089850,125620863,(-19879471),15748114,15094233,11537350,123675888,(-18313956),26135336,25042009,24269100,20065838,98751097,(-15685318),30341872,29040574,31142076,29336362,2213577,91690749,(-102982006),97332419,93184907,88885838,81269165,34845652,58568992,278844997⟩,
   ⟨122503222,(-19168882),120230639,(-4641373),(-7043856),130036718,1749187,(-4401),23949737,128986470,2093189,640088,25844007,20108786,126749976,5380569,8657030,36003047,31423765,24804482,105324768,8001473,12014542,40535106,38385178,33875814,5039303,95485930,8256379,12805427,154282434,132131790,113314945,62685422,79307053,231532283⟩,
   ⟨114055170,(-13011501),113754471,(-13053767),(-18911964),112166464,2943248,1620100,1960283,133099133,3511789,2088561,2514575,32983552,129643271,9452691,12830397,15221869,42011201,30522874,112897209,14444541,18690955,22069450,48763259,39198558,4854491,101562986,14847177,19578010,23118778,185033209,145101182,91391529,105565914,191172786⟩,
   ⟨103323637,(-14408276),103922175,(-14426687),(-20792936),101818178,(-6849872),(-11515671),(-14087877),103080637,9079533,8436243,10353715,7905200,138506899,11827099,15594016,19121629,22484399,51965740,124393666,15445466,20004664,24487434,32166018,55586516,1682321,115417690,16005434,20984483,25687697,33615954,223274036,126611284,143497360,123997641⟩,
   ⟨137856785,(-5137641),138959494,(-4975026),(-6466320),138814884,(-893721),(-1747791),(-1991474),137984925,(-639323),(-226858),(-398406),1704906,136969065,(-3443555),(-3550166),(-3876698),(-8078247),(-8862595),247443402,3387712,3380250,3698755,7853678,8643216,(-69807256),221955754,2756346,3154959,3463474,7382624,7149164,113922708,179666288,170371734⟩,
   ⟨146851803,(-17146201),146979940,(-16861060),(-20929834),145515435,(-3458692),(-5485263),(-6610409),146591440,(-3473315),(-4625150),(-5617899),(-20532937),144479040,12733174,14730391,16684638,27620013,31776299,88411238,15761033,18329043,21406697,32652862,37488022,(-142957387),271241097,15770199,18112501,21156812,32403994,37397920,(-116406430),254627329,174136554⟩⟩
private def leafR_mu1000_3 : SimpR :=
  ⟨⟨98963493,(-18005631),99001076,(-18024854),(-26147862),95481987,(-10114218),(-16073419),(-21049661),96011100,10684525,10500613,13785305,11311531,133881119,15492108,20426907,26796739,32600409,41692010,115939987,19088518,25365589,33230783,44223628,56041442,(-2440602),99822467,19937925,26369157,34546338,45972777,212562993,139480012,162053835,84347981⟩,
   ⟨104630844,(-10877893),105645293,(-10756613),(-16307380),104391671,(-3274459),(-7444375),(-8814438),105150947,2256820,477967,434191,(-3059812),73844142,6847342,9476195,10940789,13498006,10635078,75176220,11762664,15496610,18211376,25069113,42300960,6529544,72159495,12235455,16013541,18814718,25704409,12969770,(-25166506),12337354,377134493⟩,
   ⟨125491282,9325325,126462418,9348926,4299671,126387559,25359553,19576703,18894135,120766455,34139684,29390495,28378238,9722465,99876346,25382492,25285436,24412036,22395721,13121733,99476219,29210591,29524144,28555206,34477596,37334141,18632161,81113492,142338503,133441279,128977532,96048424,59610480,60169592,76897910,191439278⟩,
   ⟨115971976,(-28977329),117603050,(-28993732),3477435,117547581,(-22328166),12473293,12123246,117326534,(-26597625),23250336,22585960,17125823,96145598,(-16301295),27376673,26593610,25499979,13044470,93253177,(-16695057),34301219,33284152,34958723,34156335,6409368,77978077,(-104735114),100524054,97566867,92912635,57602823,34689890,59667680,276621867⟩,
   ⟨116715533,(-21095832),113988134,(-5847933),(-8989827),123190445,859522,(-1398180),23989404,121375354,3094400,1556017,37172244,27339249,104453914,6876431,10498692,37192583,32072646,16696882,99455337,9374654,14320369,45905396,42586069,36881223,9216041,81738602,9970173,15040350,161578410,137376056,91820744,65347477,77618326,228642884⟩,
   ⟨108738218,(-15355040),108115770,(-15399374),(-22461594),105750333,1379845,(-400848),(-448791),125982435,4700114,3234790,4041779,44000828,113683318,11850953,15762215,19513267,43969737,21697049,105902218,16858152,22268864,27458412,55797379,41046877,5883457,86958344,17588082,23106664,28493209,194739250,127682528,95535923,106398792,185104987⟩,
   ⟨143951057,(-8727228),144835718,(-8639075),(-11139652),144411995,5033362,3770793,3981784,144807220,(-7779509),(-8846467),(-9637944),(-21388513),219120128,6512722,7511085,8020667,19843893,(-32434493),209936988,7516882,8562964,9331901,21166661,(-14048673),(-92444725),182077640,7442932,8485010,9247751,20802634,82784290,43342682,92256550,199241810⟩,
   ⟨136584021,(-10253033),137410746,(-10088902),(-12357607),136866144,(-5969566),(-7431124),(-8288280),137046384,6597746,7271639,7785424,11723491,106076931,1807767,1710488,1705773,(-2684429),(-34948649),247077232,8486797,9176559,10195238,14537944,9287780,(-68688193),224567447,8153482,8820379,9805880,13954958,(-30402638),101204824,173773168,177678554⟩,
   ⟨143024334,(-20988713),142643180,(-20695941),(-25860505),140322897,(-6934913),(-9532569),(-11730916),142941688,1572253,1152160,1081857,(-13273603),121634773,16341068,19444817,23017382,34044436,39369894,84813025,19566476,23146679,28052768,39476067,30397102,(-175670469),250888801,19528372,23102866,28000236,39475165,33908486,(-132613887),240694129,178368514⟩⟩
private def leafR_mu1000_4 : SimpR :=
  ⟨⟨93633063,(-23031522),96259417,(-23671477),(-34623574),89650408,9613510,8077548,12529633,122399432,14675143,15654912,23628159,3320107,116550214,16678279,23030661,33713643,10825855,1548943,109619881,17119586,23636638,34658435,9447060,1827669,(-20152000),106984992,41522820,62756632,91248079,152578885,137558434,115011973,139165277,124174256⟩,
   ⟨82476465,(-20829652),84756046,(-20200933),(-31023036),79037683,2460173,(-358363),(-1200596),106009709,6602000,5638659,7551251,(-5837),95904264,11882511,17446580,25482991,18022749,16101275,91654990,12174583,17641015,25724031,16151892,19506179,(-26046045),87388516,35217840,54180197,79742292,17060979,(-6474902),(-33668617),(-48980213),339074435⟩,
   ⟨112176662,4114426,115679599,4023115,(-1345237),115674989,32788345,27312546,27745697,106615446,31368436,27523665,27958158,(-18113407),101085869,26865068,27555222,27892011,(-4406213),(-5931665),101335656,25411341,26374772,26708574,(-4910117),(-3362050),(-21992609),99692012,135008116,134777553,136368337,54042815,64947212,68072469,86412621,182337478⟩,
   ⟨101150099,(-47896756),93684226,(-48304978),(-2355391),93444715,(-16622886),17384168,18236181,111267593,(-12612303),23255353,24287925,(-4744166),104087911,(-11628325),30040295,30803848,6311925,1779334,100076096,(-10049127),29855868,30660894,4936207,3863198,(-23809495),97226355,(-76832730),113869749,116254307,68398438,59008143,36118652,45346889,266073462⟩,
   ⟨99022593,(-40937848),93806205,(-9301674),(-16723538),110326894,6738086,5963230,33813207,113177438,9695763,12272178,37628056,(-5851410),107007541,9619965,17385761,41964544,3685214,(-1437090),103102441,9908076,18034579,40832441,2525325,43906,(-22770559),100577360,27832753,54107506,173620188,96732998,92750591,75950203,95000760,204580379⟩,
   ⟨158979823,(-11546696),159104081,(-11454885),(-15145656),158388224,(-4960772),(-5983454),(-6671934),200233028,3419143,2400935,2547237,(-34290490),199504900,10714136,12685107,13950747,472886,(-17060021),195068168,10947267,12461629,13701709,(-6361742),(-12726549),(-81549862),177007905,11075831,13288308,14704776,63786595,46380395,18355922,23829785,208596135⟩,
   ⟨148446185,(-17915747),148307744,(-17566432),(-21876038),146727709,13869649,15126432,17158136,143947063,(-528784),(-1416214),(-1994760),(-40006163),224302834,6845748,8352624,9682754,9386827,(-30466047),218119300,7008023,8442324,9764074,6257947,(-29544966),(-105653837),191188337,17640600,21124267,24812628,(-11716304),66263666,43191407,70863886,205083640⟩,
   ⟨129380957,(-20407058),129542566,(-19526310),(-24839380),127277072,385160,571456,(-204819),135530552,12045927,13923038,15909418,(-14326776),119270107,5299049,6251874,7577770,(-18853177),(-50370166),249186089,5429871,6033181,7249263,(-25869154),(-44751860),(-113795237),222320075,21704629,27779379,34440377,(-26597994),(-80515266),79395518,127453499,169707734⟩,
   ⟨144141479,(-23159570),143994350,(-22953298),(-29433367),140987806,784865,(-97309),(-331732),174016839,8960207,9707187,11716720,(-29249793),167674836,14834736,18219842,21736341,10374154,10503869,158680802,16473843,19868810,25070330,(-21850465),(-49851825),(-119054290),241356667,26288261,33934876,41915383,38909155,22135945,(-44321461),143074319,217761132⟩⟩
private def leafR_mu1000_5 : SimpR :=
  ⟨⟨107507374,(-15955948),106898991,(-16000788),(-23705186),104230636,2805808,1617440,2074159,125104215,5560922,3854045,4877878,42375632,113263483,10576469,14015761,17612978,43452793,24369285,105223345,18461324,24658648,30859733,55086052,39622756,5648498,84409286,19199612,25729806,32202243,195417325,127562078,92972681,109033362,182955381⟩,
   ⟨103985449,(-11078036),105030497,(-10956003),(-16900653),103674790,(-2317685),(-6100919),(-7294916),105015659,2731703,666462,658207,(-4373382),72780535,5912743,8153779,9460241,12475573,12825853,74221012,12812768,17012849,20116002,25273656,41244933,5448880,70817574,13288492,17624577,20834891,26457733,11641021,(-25168138),11367618,376790055⟩,
   ⟨124644684,9782140,125625481,9805901,4285592,125550507,25415819,19859006,19164591,120027786,34344497,29055802,28051262,9161941,99193213,25670870,25090660,24220741,21514687,14192687,98644849,29293014,29856678,28873413,35313211,36978431,17316823,79625324,143189300,134070637,129570769,96968229,59350272,58869692,77946754,189393625⟩,
   ⟨115113847,(-29250268),116729580,(-29266794),2894668,116689540,(-21549094),13810461,13485860,116574169,(-26316696),23488656,22926618,15622192,95456062,(-17368335),26175212,25548719,24828422,15308479,92537072,(-15873991),35825416,34930453,34680338,32778858,5590202,76231552,(-104570353),102254957,99722337,92380031,56558584,34060037,59359976,275673909⟩,
   ⟨115732290,(-21360680),113024531,(-5966934),(-9577725),122247792,1694897,1785,25303157,120402105,3584635,1740163,37588788,25746773,103792029,6106779,9206862,36413581,31529092,19037994,98690106,10282372,15887971,47488688,42254093,35489496,8367849,79896047,10882950,16802659,164151006,136810877,91064571,64312184,78013654,227299426⟩,
   ⟨152536282,(-16371858),151950072,(-16212137),(-20246139),150612491,(-3751897),(-4316928),(-5093352),166223862,2738438,2232628,2387913,(-6841311),163746520,13700516,15956181,18066512,26488027,15791258,149964249,15604276,18241964,21001365,12590564,5980214,(-84994838),243942436,15730526,18308251,21077018,67378328,53289271,(-25835756),169950999,227754562⟩,
   ⟨144200512,(-10347866),144890501,(-10259867),(-13211348),144293212,7269352,6454942,6980293,144408856,(-5893611),(-7167503),(-7937771),(-24108858),219170207,4256758,4950389,5333594,21426567,(-30517258),210343091,9748575,11272774,12433559,18795324,(-15892244),(-91124196),182609774,9674753,11020832,12157551,17764268,80869729,43816340,91067780,200048833⟩,
   ⟨136794365,(-11031610),137510310,(-10867732),(-13422783),136866734,(-4744497),(-5987391),(-6760850),137287705,7547117,8170100,8836947,10155882,106022157,589097,247846,108822,(-2382308),(-32874303),247565729,9689638,10688336,11939010,13885054,7091666,(-68492799),224675059,9356835,10231960,11436129,12963419,(-32015355),101332154,172784569,178011534⟩,
   ⟨142603127,(-23143244),141919684,(-22849607),(-28756954),139024241,(-4881298),(-7270866),(-9217149),143126263,3666054,3625958,4142561,(-15163470),120720634,14315236,17380975,21006764,35020992,41908093,83529333,21698369,25990070,32162735,36497905,26397685,(-172879718),252538783,21660152,26012458,32190301,36914179,30058416,(-128972481),241671546,179317878⟩⟩
private def leafR_mu1000_6 : SimpR :=
  ⟨⟨91476037,(-43518286),88577947,(-1741031),(-7176617),114282287,4894474,3265010,27375644,110686023,6648252,8127554,33041903,(-4100830),103421442,13722694,24026594,39996781,4348652,(-182499),95660766,13514918,24139088,40415870,3797107,(-930800),(-28527224),91129599,39558011,79843512,177333315,101235267,98711239,69221816,95609844,188848517⟩,
   ⟨77017526,(-21230761),81045691,(-8226161),(-13712157),85127997,(-32673),(-4013510),(-15858478),100691696,2829629,368498,2825728,(-577163),94817329,16394463,23094897,24874655,20505622,18537804,87144242,16611212,22945700,23913191,21706260,20714145,(-34697344),79723760,48719113,77224241,83565800,28247194,(-265172),(-50415221),(-79000339),324402578⟩,
   ⟨109237633,15065038,113107714,18907502,12199945,116686588,22309863,15290375,15156516,114373547,26982946,20896009,17055502,(-8824689),106716744,33845165,30617077,24426341,(-3344152),(-6628851),98307234,33671172,30808291,24841178,(-3829881),(-7307382),(-31775982),92835586,149427910,137211710,123153716,79330724,78283673,65275922,92565529,165596629⟩,
   ⟨95686484,(-50057963),85545455,(-44174581),12667836,95756972,(-19907781),14256040,7941037,108141031,(-15925755),18150197,18441779,(-3462322),101151327,(-9450384),37612086,28192114,6680737,2935896,93093034,(-7476677),36559343,29212142,7242538,3578636,(-30775080),88158049,(-70959300),140224786,115587100,72913714,63683225,24729962,35388609,256728034⟩,
   ⟨173138709,21150732,171693897,(-15389258),(-14820162),185439554,(-1002926),(-2475624),(-17178527),195735536,4624253,2237139,(-305758),(-31113541),192431152,20016020,19153165,14087825,(-8228821),(-20907132),186373846,20318630,18810731,12642203,(-7301149),(-18326766),(-82062291),167616736,26453622,25503958,78183826,29598475,12013129,(-10322034),(-18997300),189200827⟩,
   ⟨158122784,(-10380858),157981072,4214798,2761829,160526132,(-10983652),(-12263838),(-21204211),203164007,(-2763305),(-4395697),(-1183466),(-36547996),202240563,16945171,19104351,15667794,(-4322542),(-19190028),196604939,17003673,19049641,16446347,(-5157575),(-18422022),(-84479178),177346508,25765447,29666872,9169877,53129741,41274786,18470784,28263810,205023851⟩,
   ⟨144108121,(-16218060),144006385,(-7593020),(-9027066),144304210,9524534,9898688,(-540982),144637313,(-9249562),(-11451140),(-12135204),(-36220513),224503339,13900990,16238352,15047020,603219,(-35266780),216673156,14016829,16135476,14283679,1141584,(-34315198),(-107547319),188246784,27607055,33498587,24041652,(-19514938),62138140,43569002,73799061,196534228⟩,
   ⟨125164375,(-19945915),125644633,(-9119717),(-10563182),126622224,1003026,594052,(-11265904),134150182,12482545,13485055,18425414,(-17607734),118550617,5321977,6501305,3668055,(-26250858),(-54826835),248006133,5740574,6150759,1555133,(-24887157),(-50346048),(-120246223),218034451,32184706,42946714,35832348,(-28839851),(-82027542),74018585,125085432,164980442⟩,
   ⟨149067979,(-13208043),150216852,(-14425330),(-17013077),158069380,(-4196051),(-5768607),(-2307826),171298170,2079861,1220018,14824596,(-26060460),163908588,21792977,23979982,36921402,7281623,3659928,149948690,25392984,28904125,12889322,(-28477583),(-55752683),(-127749722),234133875,35745722,43847713,92811981,19327669,(-3181494),(-70393509),103533808,217550735⟩⟩
private def leafR_mu1000_7 : SimpR :=
  ⟨⟨96623175,(-37781212),95439611,(-4069747),(-8545804),119861737,4248376,1980665,26886709,113396956,6802181,7440695,31356308,145744,107810755,10169624,17320175,38236158,6355915,(-525397),102228221,15617034,25170927,40027743,2369923,982799,(-21636441),96445415,33986829,65763754,179363462,104167940,95028002,75445996,90777420,198842346⟩,
   ⟨81393024,(-15723433),87197943,(-14080287),(-21744657),95956953,(-565714),(-4051847),(-5984244),104986705,3064611,913546,2060165,1352490,95574567,12505182,16649221,20321124,17963491,14539741,92267759,18726186,23738437,25470758,15425939,20282065,(-23996375),84601848,42076177,62671285,90018697,21385979,(-352182),(-33355105),(-60649329),336073448⟩,
   ⟨113841919,14426791,118227465,14226898,6955191,126142547,24907342,17713314,15845056,114841843,25619780,19816781,17405888,(-3290453),110069421,28885615,26710002,23405005,(-2094862),(-5816930),104161410,35302262,32250412,28660398,(-8376079),(-6145178),(-22908828),95615665,143295876,132427689,132876765,76320993,75669446,71620333,84296989,176745680⟩,
   ⟨99263491,(-44715617),95415061,(-43661006),6734026,105553588,(-19769637),13729891,10740951,110680669,(-16147452),18695476,17121335,(-714691),104346762,(-11791285),30393631,26497274,7801018,1629238,99270260,(-4678062),37426267,30712478,4350247,4413678,(-23039739),93195382,(-72730958),125853132,123993106,73016039,61818891,35646258,38992146,262205170⟩,
   ⟨152793072,(-8327878),153569015,(-15609969),(-16695668),158918329,(-4120779),(-5820786),1164595,170621295,2345408,1504050,14826122,(-21442712),165111817,19472006,21146148,36094300,9167449,2011479,151837587,26563562,29021710,16184817,(-31041389),(-51713132),(-122256133),237638234,32484401,38568723,98780751,19675669,(-1293710),(-66133375),106545330,221647825⟩,
   ⟨162228436,(-3735191),162660268,(-1460961),(-4268575),162345517,(-10704379),(-11601474),(-14051643),201945015,(-2640598),(-3958016),(-1805125),(-31292373),202529940,12597081,14000669,16538504,(-1066542),(-22496061),196706462,20492590,21649011,19555054,(-10178861),(-14626260),(-80016193),177999256,20618579,22337025,19959536,59453995,42631586,21207390,28398982,209964266⟩,
   ⟨148538603,(-10964807),149252620,(-10064431),(-12820299),149543967,8195150,8236314,7982697,145677695,(-8009313),(-9470032),(-9525129),(-32031415),225108209,12590376,14031557,16179128,2480998,(-34531266),216809259,14494734,16160530,16169059,(-171952),(-33161243),(-104670971),189871232,25120695,28621383,31942917,(-15702083),64628279,45518533,73899867,201903505⟩,
   ⟨129753828,(-17340258),131018710,(-15103427),(-18968032),132885113,641287,620199,(-1494901),135779725,12007542,13250943,16416894,(-17068498),119177087,890226,898262,3548999,(-17463183),(-51575097),249505328,9781038,10963048,9229586,(-27055559),(-44246965),(-114479745),221605584,26009027,33391710,41886062,(-27310722),(-80501199),79241717,127035655,170348990⟩,
   ⟨145123842,(-15519058),146663405,(-12835498),(-16551777),149001703,(-6153660),(-7952780),(-11214296),174173953,1851196,1115412,4582361,(-23198623),170266498,18977542,21530767,26217430,9914165,3120787,158332330,26324755,29770954,28744604,(-25704033),(-49425376),(-119097705),239192096,36072738,44399753,50976935,37467911,21382913,(-42669578),142802669,217041665⟩⟩
private def leafR_mu1000_8 : SimpR :=
  ⟨⟨116715668,(-17129747),114806321,(-1794738),(-3998382),123813992,(-513606),(-3018750),22395501,122054018,1360210,(-1379370),34380281,27600822,105724306,6713153,9200351,35525229,30338332,17769166,100926090,14317660,20452827,50352817,40561664,32932665,8976771,79819266,14913178,21456837,165873836,136537372,89111919,65972780,80473416,225919421⟩,
   ⟨105296650,(-6524795),106738163,(-6195857),(-10990866),106386183,(-4775791),(-8827868),(-9826116),105867064,210720,(-2387997),(-2715047),(-4045351),74617093,6513491,8153314,8676908,10381811,9695598,76721957,17276934,21348044,23896312,24452568,38477292,7137167,71153042,17746735,21995559,25002436,25647250,9708900,(-23520870),14649971,376642433⟩,
   ⟨126076540,19637509,125928099,19726692,12367453,125471196,19585272,12820315,11601785,124621394,28412547,21312048,19281153,17816697,105708776,26793216,23899174,21521850,19364292,10985306,102090825,38992488,36386505,32994357,30303991,27204492,17704104,79320826,151595250,131694143,119506277,109133350,67061565,62355055,65817441,186808357⟩,
   ⟨116210400,(-24885442),118839456,(-24797681),9234692,118673908,(-23510978),11368907,10659035,117966043,(-28233594),21059803,19612839,16888307,97430144,(-16596872),26823658,24700109,23309255,13637494,94858249,(-11531253),41062423,38018871,33197614,30204255,6257584,76228973,(-99390681),109805022,101923621,91426243,54453468,35479315,61402667,274701870⟩,
   ⟨161218177,(-4360936),160520153,(-11183336),(-11740918),166693267,(-7500790),(-8309904),(-11012011),166919102,(-1840634),(-2861285),2756111,(-678872),161139150,19186324,20478129,21793820,26070409,14711396,146028016,24214195,26077730,12842028,8889130,2502440,(-78176593),247177685,24272456,26004657,56439305,55303845,35697248,(-35711783),154876088,235986111⟩,
   ⟨155972538,(-6783350),156091752,(-6599833),(-8917287),155784675,(-10212992),(-10921417),(-11894674),168465895,(-3865647),(-4950551),(-5577736),(-4195885),166847308,17361120,18679729,19581609,22631370,11341755,153471554,24515628,26564685,28292499,9831679,2293904,(-81870948),245136319,24639097,26580795,28189328,63904445,47911947,(-20793846),174446023,226827420⟩,
   ⟨148397036,(-2785105),149349293,(-2695251),(-4699681),149079521,1305458,(-167243),(-367726),148929873,(-12991199),(-14233917),(-14894684),(-18325194),221501910,10114493,10407729,10659124,14268640,(-33617934),212728856,16747372,18029732,18710089,13615561,(-19409190),(-87749775),186125324,16675638,17686912,17960706,12875934,76336230,47019851,94924777,200984326⟩,
   ⟨137757329,(-7095034),138697544,(-6776888),(-8639602),138352342,(-4616689),(-5863846),(-6458317),138175434,7589002,7819197,8085255,6135400,107483804,(-3455163),(-4153539),(-4732108),(-2759499),(-31322180),248275739,13636780,14674309,15912700,14106462,6579965,(-70023736),224116404,13306303,14175045,15198119,13372763,(-31696081),99471863,174554213,177124436⟩,
   ⟨144937291,(-16114237),145242464,(-15685026),(-19419373),144130182,(-11588817),(-14381031),(-16935016),143863308,(-3179117),(-4162420),(-5285785),(-9988993),123941420,20857033,23777778,26671248,32741232,35632513,86625328,28145521,31839682,36723113,34890194,21671102,(-160397267),260720753,28107920,31912147,37094637,35304674,25250571,(-117615222),248701623,177757264⟩⟩
private def leafR_mu1000_9 : SimpR :=
  ⟨⟨88887053,(-50827509),86689555,(-48113711),11325160,88670386,(-21237322),13865473,13226238,101892674,(-20393715),19433781,17933140,(-5771395),94036940,(-12123536),37197508,30086149,6107455,2758452,85803895,(-11610622),37505645,30332349,5667820,2219937,(-32369397),79375819,(-64294910),145946224,126340867,70598732,67450227,19630482,30137898,249854405⟩,
   ⟨52701764,(-2043109),73419595,507144,(-22733984),70874404,6324373,(-9816060),(-12853118),93107193,(-4323600),4542960,7010557,2105876,91436231,19764344,24853405,32136290,24243784,18676974,79045625,19233581,24140183,31187777,24346549,19035500,(-46192539),64122224,93378588,79665815,103893513,29014735,(-1248267),(-86557831),(-166297353),261210597⟩,
   ⟨93306089,26826071,110153791,28786038,12357698,109690900,30500648,13338249,12048842,108268540,32558903,16465374,14800087,(-11016766),102408540,38466283,27450306,22494056,(-5360799),(-8114441),93821134,39186743,27542547,22563421,(-5588036),(-8398287),(-35948519),86203854,177389190,127869462,111696839,73438230,75980781,64822050,96322925,155492402⟩,
   ⟨191141040,1190194,188030234,3443385,(-35608619),186534220,3551111,(-9581552),(-13282635),190858591,3916520,162490,(-1604761),(-33238478),183532886,24914498,12897781,12735539,(-7181981),(-17330881),179389866,24405965,12996461,12859990,(-7025801),(-17152328),(-80017077),160976410,(-1059100),51337919,56753528,14177171,3220355,(-21913793),(-35567017),178024406⟩,
   ⟨167952542,35185819,166181698,(-16465229),(-12992784),186578330,(-1508217),(-1702422),(-12191090),196022307,(-156270),8093012,481183,(-30747993),190923225,18701251,20316552,13934894,(-7477277),(-19153381),185108424,18328604,20798576,13892610,(-7290129),(-18950380),(-79962414),167216677,41717706,10293882,76675791,26624835,15815004,(-8760900),(-14074960),183959113⟩,
   ⟨149870743,1734267,152648792,4694175,2204063,155208904,(-8445133),(-15006910),(-16911682),204385751,(-6398744),(-940213),(-3315791),(-34345304),201583902,16276687,20101959,15930451,(-3984022),(-17559058),195688985,16009226,20177232,16008515,(-4002764),(-17589056),(-82826333),177488147,40259945,20839978,12777725,49207373,42951752,18540692,29175474,200262960⟩,
   ⟨134088043,(-6570255),138113995,(-3767925),(-13494331),139751829,12209000,7338115,4198110,141913131,(-11796847),(-10142803),(-12712633),(-36785065),224490552,14759806,16462583,14716995,(-276561),(-33770065),217034397,14034897,16558059,14835108,(-43618),(-33645824),(-105895810),189790370,40325068,30344847,25298736,(-21307272),62912503,42121458,71644209,193530266⟩,
   ⟨112579824,(-7797230),119353084,(-4965268),(-16283855),119987290,2228404,(-1930021),(-4804461),130481347,2818362,21242612,21376599,(-18114072),115977734,9373954,3988600,1973235,(-27475119),(-54656182),247502463,7664970,4124017,2166650,(-26866257),(-53938109),(-117852360),218365524,49584725,40864564,38681674,(-30885167),(-77721629),71939159,120693097,164823937⟩,
   ⟨153050340,(-18639170),154261141,(-16095179),(-16694588),155454147,(-11403791),(-823558),(-1829860),166116944,(-10947440),11111498,11287869,(-29934122),156720591,8827520,34100357,35319347,5971009,(-60157),143975220,39611626,16748506,15124112,(-26567873),(-50375925),(-127366843),236010642,6147099,73388320,76961556,4048271,(-16066818),(-83629848),78175332,225979564⟩⟩
private def leafR_mu1000_10 : SimpR :=
  ⟨⟨92924441,(-49709438),94354757,(-45327757),11198183,92623025,(-20339662),12928474,9979621,105614493,(-18228639),17417846,17963598,(-4181321),98329357,(-11560798),35140184,28737767,6440559,1177096,90878451,(-5883215),31910117,32182889,8010764,6606994,(-27633349),86892712,(-71238946),147079857,120027342,72721345,65927704,26314804,30877116,253688283⟩,
   ⟨74150177,(-19203402),91037923,(-8657480),(-12207130),82936017,(-147154),(-3688627),(-13622480),99030796,332776,1676728,3158005,(-291834),92702135,14422156,21717266,25107244,20474854,17238188,85747560,20309334,18532868,23634083,21011014,22941662,(-32110701),77808305,53209329,89420519,86572629,27245643,932361,(-51973199),(-84398428),320810542⟩,
   ⟨107906018,14879052,120941725,19099738,11378456,115637372,22544087,14268770,15080377,113346730,27533382,19248904,17279225,(-8800403),105648019,34480284,28340424,24822552,(-3152370),(-6097115),97405451,34178124,29175454,25412165,(-3503127),(-7177225),(-31615255),91604804,151054473,145744578,123994974,79658334,77920038,63582639,90164434,163670280⟩,
   ⟨154996469,(-18646374),154738344,(-16188162),(-16700870),155089873,(-11373984),(-1045769),(-2964487),166433964,(-9225566),9355771,10920235,(-30077651),157938853,9555881,33584154,35136322,5178704,(-2891622),145178858,41022737,14615705,14130708,(-26296722),(-48003505),(-126347886),237131317,(-3126479),78678301,77135244,4578658,(-16741894),(-83114391),78733576,227577695⟩,
   ⟨172319116,23554769,170301486,(-15421226),(-14677957),184648533,(-966469),(-2445034),(-15095277),195150966,2380014,4877072,(-289322),(-31185010),191641035,17844988,21704005,14154590,(-8387779),(-23169199),185237685,22607093,16059962,12661608,(-7482799),(-16336829),(-80329831),167838865,28845675,22129113,78438957,28836428,14036442,(-7768253),(-19934207),188163411⟩,
   ⟨157288508,(-8384670),157678171,2619703,4253881,159636712,(-9412959),(-13678276),(-19284483),202641287,(-4759108),(-2487564),(-2730598),(-35441601),201712088,15053904,20813679,14195415,(-3282843),(-20469415),195861513,18934800,17125799,18085323,(-6519562),(-17023964),(-83166789),177222918,27883255,28347457,10737456,52035913,42497993,20104536,27064849,204517115⟩,
   ⟨143458050,(-14819308),145078826,(-7685947),(-8954488),143529624,9509175,9674252,913944,143879317,(-10638598),(-10202858),(-12013848),(-36117269),224028382,12616858,17069464,15295648,691563,(-36057392),216024862,15177228,15030694,14171345,845029,(-33740684),(-107133215),188197110,29079277,35045077,24164103,(-20190824),62995882,44604971,73195810,196275870⟩,
   ⟨124146736,(-16476602),129042315,(-9386941),(-10259157),125386955,818779,342751,(-7813671),133229221,9189577,15270085,18926106,(-17718501),117213425,1970314,8655235,4050825,(-26069559),(-58431354),246545012,8707872,3774230,1169730,(-25515353),(-47901883),(-119679584),218335695,35843814,46214473,36265379,(-30248357),(-80952064),74637030,124278304,165916971⟩,
   ⟨147711662,(-8835697),152484920,(-14719550),(-16520141),156628160,(-4396344),(-5730793),1904189,169946974,(-2195036),4740704,15271488,(-26315658),162346014,17699090,26607371,37459811,6735567,(-43375),148434733,29520881,24525861,12549975,(-29351120),(-52822812),(-126235250),234826007,40367940,45102309,93821036,17049892,(-454214),(-68420725),102368829,218664760⟩⟩
private def leafR_mu1000_11 : SimpR :=
  ⟨⟨96813382,(-44458717),103098089,(-44283297),5919711,103035630,(-20473057),12943675,12077896,108312375,(-17982893),18191128,17022809,(-1616128),101807039,(-13476242),29033769,26822655,7130696,(-76130),97067229,(-3413892),33595415,32339077,5288534,7002843,(-20610015),91937766,(-73185053),134088476,126755394,72610867,63078793,36420061,34455954,259899205⟩,
   ⟨78955762,(-14098097),96144799,(-14374726),(-19971219),94300434,(-1283837),(-3524894),(-4112498),103261821,958096,1945683,2630226,1331311,93576901,10849003,15992993,20523534,17685945,13396533,90676176,21473656,20163926,24681076,15288042,22254035,(-22072705),82774868,45417212,75892459,93351134,20886213,417618,(-34946764),(-66119973),333206695⟩,
   ⟨112561208,14295550,125252293,14331456,6644489,125033072,25215529,16713400,15814957,113704291,26101817,18530848,17538754,(-3137728),108885649,29465042,24975637,23563947,(-1895755),(-5459623),103169029,35542396,30682517,29137843,(-8106503),(-5992683),(-22771732),94461012,144675515,141023082,133766888,76249752,75091333,70008619,82241372,175060986⟩,
   ⟨158396100,(-14658184),159673571,(-15651297),(-20966065),157907646,(-12265460),(-174913),718952,166534345,(-8660983),9475443,11781218,(-26570672),159384607,8450886,29790324,34854961,6260537,(-3863868),147401130,41257783,15362705,16533589,(-28139791),(-45223875),(-120933775),240425748,(-6749745),73330684,82848551,5377816,(-15107599),(-78969462),82985061,232466602⟩,
   ⟨151950381,(-4738418),155596885,(-15187492),(-17074473),158052772,(-5067007),(-5249194),4567553,169750342,(-1149498),4277362,15812363,(-22290362),164037177,16002825,23336792,37204419,8121232,(-1165557),150759807,30171097,25233667,15198909,(-31116357),(-49278110),(-120836272),238434689,36241724,39788351,98809597,18338008,802915,(-64374561),105741871,223082807⟩,
   ⟨161926561,(-2360476),162139061,(-2399454),(-3389969),162032941,(-9757444),(-12540786),(-12774766),201762839,(-3934569),(-2720770),(-2741468),(-30592721),202367670,11259404,15237833,15699842,(-381655),(-23338365),196354287,21850921,20287172,20459389,(-11094248),(-13649447),(-78958633),178135356,22018179,20443698,20851143,58569688,43410221,22561112,27600110,209497943⟩,
   ⟨148226937,(-9805193),149906217,(-9952544),(-13022279),149188167,7897529,8217375,9128403,145272774,(-9140251),(-8550634),(-9200779),(-32172649),224865685,11470668,14721596,16593756,2317936,(-35179322),216443982,15598417,15200443,15827500,(-186591),(-32651982),(-104225148),190010200,26319696,29219520,31790251,(-15966209),65248157,46397861,73376933,201847372⟩,
   ⟨128925111,(-14590806),133701815,(-14960978),(-19041814),132014350,(-216659),782621,1266412,134925010,9240145,14629463,17314044,(-17636088),118073887,(-1896045),2700523,4373990,(-17877806),(-54754095),248340973,12498065,8828669,8428244,(-27129301),(-42192574),(-114005049),221788953,28968204,36626126,42096986,(-28018477),(-79843691),79558551,126297917,171582165⟩,
   ⟨143866958,(-12189780),148965137,(-13229215),(-16318801),147704144,(-6437561),(-8042699),(-8032815),173235095,(-1473784),3462162,4876290,(-23116720),169114803,15745074,23242034,26708573,9847367,777742,157147196,29819814,26404641,28616796,(-26681554),(-47423813),(-117866156),239381441,39786150,46865742,51711272,36766889,23681551,(-40783445),141831476,217863904⟩⟩
private def leafR_mu1000_12 : SimpR :=
  ⟨⟨115906447,(-24990579),118695490,(-24874113),9246775,118359301,(-23584036),11385429,10665546,117649816,(-28319036),21081289,19636120,16902041,97030743,(-16600518),26829590,24712027,23314795,13610485,94606258,(-11601369),41098385,38129795,33283508,30277463,6175977,75618496,(-99691201),110148502,102068209,91521901,54367758,35100417,61221153,274465806⟩,
   ⟨105000390,(-6538637),106640290,(-6410073),(-11019390),106077279,(-4986000),(-8853977),(-9687426),105573317,14580,(-2406685),(-2542226),(-3852517),74214514,6527301,7968780,8703708,10406463,9722953,76272341,17330250,21566857,24027961,24557298,38628436,6850824,70499125,17801376,22605200,25179108,25791917,9716003,(-23908192),14519250,376524783⟩,
   ⟨125727809,19668741,125739595,19719633,12405433,125118130,19577821,12859069,11691144,124257374,28429581,21357510,19385578,17895375,105246270,26890769,23851320,21542859,19363790,10934908,101812223,39077405,36479854,33079327,30352507,27208599,17590869,78649639,151992494,132184388,119724218,109224820,66839960,61784277,65700328,186222297⟩,
   ⟨165107378,(-12024062),168039471,(-12071320),(-14079602),167445184,(-8475518),(-9860296),(-10773383),167405602,(-7597306),1884333,2000723,(-1456067),158410001,17204368,21212854,23123275,27414360,16771139,143340448,35819451,15467678,16786684,13010010,7602872,(-76041695),249846704,3822648,44078070,47895288,46094142,26037430,(-46164198),138463825,248028393⟩,
   ⟨161571329,(-4180557),160800638,(-11219697),(-11880505),167022536,(-7545200),(-8459816),(-10953705),167254534,(-1897416),(-3027372),2791078,(-631458),161488382,18973540,20354258,21914314,26191044,14859517,146310889,24332116,26069242,12685823,8726247,2359327,(-78002763),247467616,24390250,25838213,56185860,55018265,35457464,(-35464506),154950660,236271048⟩,
   ⟨156262855,(-6595816),156330046,(-6673013),(-9073721),156063213,(-10279459),(-11070178),(-11815121),168726576,(-3943906),(-5116526),(-5502002),(-4123885),167116210,17153934,18536283,19731481,22760950,11493984,153691836,24645012,26585648,28111723,9670818,2141222,(-81779304),245365026,24768252,26481905,28001831,63651806,47656525,(-20712025),174481497,227067059⟩,
   ⟨148735366,(-2679845),149490476,(-2732305),(-4792434),149412687,1259303,(-267257),(-327748),149267340,(-13004834),(-14309996),(-14833229),(-18250183),221733329,9992561,10345625,10738579,14343291,(-33519779),212962010,16808201,18044970,18586840,13497698,(-19471261),(-87671039),186439710,16736630,17308435,17826271,12758961,76148492,46943644,94815407,201256303⟩,
   ⟨137706116,(-7000582),138559821,(-6954116),(-8749017),138285672,(-4793113),(-5971934),(-6313723),138120420,7417117,7716618,8263908,6317142,107413452,(-3553540),(-4333913),(-4661779),(-2674506),(-31205837),248327705,13738942,14858392,15869559,14037057,6432425,(-70117743),224048861,13408343,14175472,15142190,13294471,(-31852557),99219757,174652610,177127411⟩,
   ⟨144985986,(-15838793),145464401,(-15892609),(-19651791),144124916,(-11797777),(-14629042),(-16818253),143884081,(-3390901),(-4442253),(-5144655),(-9809891),124003274,20579996,23459689,26938331,33034400,35957402,86486638,28406100,31978334,36592332,34699189,21363857,(-160975313),260415397,28368512,32336738,37002922,35147018,24955121,(-118158030),248521909,177757442⟩⟩
private def leafR_mu1000_13 : SimpR :=
  ⟨⟨109239428,30048378,111479592,30532987,16816141,109990402,29623799,17373459,14340680,108106825,28944289,20754060,17253194,(-8974883),105275467,28944289,20754060,17253194,(-8974883),(-17204931),103860071,29662161,20539620,17065473,(-9762173),(-11732903),(-13836411),100221080,175720133,124926177,106423096,72118492,77239167,91086824,103277999,151385440⟩,
   ⟨63384730,(-13749706),73801100,(-13942613),(-24909838),70980569,(-2774771),(-6756277),(-9231067),96820683,5730313,13825315,19414364,10352832,96673888,5730313,13825315,19414364,10352832,(-14821944),95530888,3027683,13984269,19628072,12093252,(-5966547),(-6963665),93067252,119085616,99607408,135953538,30406230,(-42913782),(-50085453),(-50746964),287514043⟩,
   ⟨172530094,(-3477756),177744909,(-1660093),(-9291802),178798450,7121335,4031370,2390784,186218758,12344744,17903607,16849093,(-8778725),180804059,12344744,17903607,16849093,(-8778725),(-33853761),177606392,9573807,18091752,17074075,(-7071668),(-27350948),(-33056777),173662587,69284598,45782558,42902216,(-12409566),(-23394143),(-28274521),(-34961821),150329143⟩,
   ⟨190252385,(-5203463),190581897,(-3212595),(-45066180),186755084,4797890,(-12075263),(-17315896),193266362,12760481,4751609,3831413,(-22125174),190647958,12760481,4751609,3831413,(-22125174),(-47458097),184646616,11860069,4833917,3944868,(-21494583),(-42792013),(-55181285),175587685,(-13141127),46386976,53589916,4957931,(-9382574),(-12099045),(-17519543),188344484⟩,
   ⟨169086508,27933138,167822883,(-20512904),(-18907875),189146843,30655,540222,(-18010649),198445835,7340417,12189206,5214110,(-21268815),196011474,7340417,12189206,5214110,(-21268815),(-46392572),190442189,6024335,14187617,4248416,(-21044611),(-41840379),(-53256462),181909817,30770707,391432,72937110,19402529,2917343,3713336,4242709,191085065⟩,
   ⟨153704830,(-6428839),157642875,(-3710208),1491504,159741567,(-5052902),(-14800702),(-16997954),211394145,2843520,7198817,4372738,(-21185841),211208996,2843520,7198817,4372738,(-21185841),(-45088944),206340077,2126630,7702808,4877602,(-21696297),(-41460215),(-51498321),198680136,32425734,12834074,5366702,41161971,26662262,33117574,42116906,208656238⟩,
   ⟨142088194,(-17950446),147702034,(-15284726),(-20761102),148471110,10373548,10278706,8925392,152699730,(-639716),555939,(-1908834),(-19282565),237871221,(-639716),555939,(-1908834),(-19282565),(-60228972),230119944,(-2046061),522949,(-1921017),(-18433644),(-56527690),(-73226662),217571650,31128197,20032457,15779346,(-36998749),42724729,55346137,75899205,206200323⟩,
   ⟨162148389,4628223,167658562,6562263,899611,168936595,20993607,17311270,14991455,174041717,25635959,36161170,33545227,4284163,160746458,(-1399710),(-3481172),(-5276601),(-33440656),(-47826369),235646630,(-4348059),(-3142842),(-4908878),(-31429779),(-47238931),(-78957747),223132328,77298912,57113273,50956497,(-19247644),(-51886960),34155756,47247254,199402939⟩,
   ⟨151834049,3239039,157389519,4875271,352938,158408066,17120607,12766248,10910549,168215446,21034911,28107098,26078147,(-11679812),160768720,21034911,28107098,26078147,(-11679812),(-28548473),158213672,2334708,(-7080948),(-8612085),(-50186615),(-72285843),(-86496652),251265812,91621798,75561664,70277600,(-15994298),(-45760580),(-54756738),102436903,195950711⟩⟩
private def leafR_mu1000_14 : SimpR :=
  ⟨⟨107911315,21612410,110093809,23307105,16834098,109183705,24748947,17759034,15490044,107450661,27397241,20018112,17378539,(-9461873),101784946,34316233,28748083,22724413,(-5558840),(-7936271),93625541,35278401,28768787,22727163,(-6438182),(-9021219),(-32818135),87149150,184368390,133266697,111835692,70349372,72812283,67122246,98087924,152918207⟩,
   ⟨74608908,(-3318208),70810935,(-1516776),(-20992929),68759410,2411547,(-8224339),(-10330941),91642988,(-4304317),5807392,8579421,2384395,88865440,16089142,23495928,30051655,21940766,16069606,79670103,14582721,24947763,32029534,24221002,17826519,(-40832564),66841128,110853292,83378938,107566232,28031796,(-4935416),(-79474786),(-148613928),269799155⟩,
   ⟨149144582,5824658,156451774,8375157,4491485,158275127,16694737,14168335,11774651,165535617,18113946,28370606,25387413,(-8861065),156429066,13323999,11047724,7849765,(-17493210),(-31928708),226782044,9839665,11186897,8039534,(-15358241),(-28505714),(-107759441),200192753,95182230,68221771,59546919,(-4045978),(-28926637),20340954,33565703,188565855⟩,
   ⟨193174917,193329,188208966,2422797,(-34820144),186875361,2719712,(-8791735),(-12274137),191194344,3392411,625328,(-1043232),(-32630404),183949631,25734277,12359359,12021003,(-8202283),(-18587417),179493183,24632142,12247704,11900894,(-7600095),(-17408924),(-79444727),161255817,3238376,50364206,55268921,12726668,2109580,(-20779680),(-34789541),181361880⟩,
   ⟨168113590,34225340,166953892,(-17341744),(-12172706),186890047,(-2134833),(-916641),(-11620420),196452428,(-626703),8650675,852052,(-30314835),191489413,19906890,18904219,13818477,(-8197062),(-20164780),185543592,18335743,20765753,12536264,(-7960991),(-19032476),(-79271751),167798106,41481721,9639839,75865554,25877330,15166409,(-7503516),(-12712218),184871116⟩,
   ⟨150904047,993920,153040621,3933560,2925567,155596990,(-8867953),(-14542351),(-16382625),204640304,(-6838421),(-498855),(-2872247),(-34083927),201970288,16981759,19314690,15077394,(-4364486),(-18279417),196060453,16242323,19859641,15617116,(-4902583),(-17843987),(-82316773),177760086,41919440,20324353,12178133,48835722,42496961,19340558,29782726,200867563⟩,
   ⟨136760848,(-6842297),138233453,(-4094734),(-13120848),139909274,11838777,7757856,4646189,142096836,(-12132113),(-10051012),(-12578645),(-36526143),224702346,15262987,15972796,14136587,(-1236294),(-34383767),217156884,13865159,16113603,14316363,26723,(-33600308),(-105545900),189890918,44968962,30361514,25157788,(-21727633),62821206,42469865,71370636,194507607⟩,
   ⟨118847632,(-7639158),119109849,(-4956549),(-16050437),119767029,1949591,(-2000249),(-4875846),130365539,2731194,21008946,21073138,(-18637858),116057043,10122967,3587195,1502906,(-28516106),(-56386162),247005200,6314216,3917912,1961440,(-26139923),(-52075631),(-118141470),218214650,60109010,41552173,39192269,(-30811950),(-77723319),71680474,120718648,165760935⟩,
   ⟨148479025,2010318,154848105,4239684,2178418,156435065,11807861,9191106,7741370,167845038,13683650,20150709,18410445,(-21771150),160017538,33697797,41432600,38102029,5306013,(-754991),140460626,14743846,5683804,2878325,(-35908461),(-56541903),(-128408542),233760082,103226518,82722101,76057844,(-818508),(-21250269),(-91546664),72509610,190369728⟩⟩
private def leafR_mu1000_15 : SimpR :=
  ⟨⟨107613585,21788718,109918866,23488103,16353638,109076668,24798531,17436345,15276350,107379150,26993244,20235922,17643615,(-9076808),101687750,34311707,28853763,22916481,(-5509142),(-8463759),93339492,35785197,28543457,22627346,(-6374400),(-8545092),(-32974411),86666787,184933869,133336668,112361995,70853575,72216771,67010811,97173516,152369041⟩,
   ⟨74028057,(-2874579),70455167,(-1059013),(-20927116),68401676,3028210,(-8246874),(-10381254),91327237,(-3965650),6123383,9002550,2579030,88513765,15624330,23987782,30730123,22551805,15965937,78870791,15738438,24535588,31458944,23605160,17390896,(-40817998),66700553,110889565,83342162,107541902,27740725,(-6128848),(-81739913),(-149198997),268710843⟩,
   ⟨148554957,2210199,154802286,4438426,1974395,156389602,11904648,9074970,7638134,167809494,13445596,20360583,18644767,(-21475410),159982284,33725023,41593765,38312370,5410620,(-1072811),140295586,14450205,5477841,2687931,(-35969255),(-56198242),(-128533070),233838919,103097378,82691993,76136806,(-782921),(-21636250),(-91997768),72452898,190146848⟩,
   ⟨193096575,373464,188032849,2603837,(-34801635),186699273,2949974,(-8799653),(-12288763),191016525,3536571,714457,(-940226),(-32615412),183769885,25518124,12531617,12227512,(-7983295),(-18444406),179338411,24682817,12050571,11663339,(-7892244),(-17660571),(-79258053),161236906,2920141,50498354,55432445,12900231,2142259,(-21231169),(-34401530),181106573⟩,
   ⟨167954786,34730191,166651127,(-17426695),(-12128031),186707874,(-2005745),(-1143412),(-11331174),196300970,(-399481),8318801,1067201,(-30280679),191336158,19601541,19418079,13779705,(-8105191),(-19994105),185369971,18600906,20216486,12602608,(-8082509),(-19241294),(-79058822),167742823,41158600,10036742,75855761,25847327,15199932,(-7812536),(-12524982),184748595⟩,
   ⟨150789601,1261053,152853684,4202924,2727273,155411621,(-8981470),(-14368351),(-16232869),204521300,(-6668019),(-592133),(-2968943),(-33913784),201862876,16803554,19572885,15349333,(-4431906),(-18164943),195893862,16299494,19592290,15377620,(-4881301),(-17976411),(-82235245),177733258,41687037,20468510,12337196,48741097,42513980,19132543,29956364,200764200⟩,
   ⟨136685359,(-6718330),138034878,(-3969250),(-12931263),139728362,12042427,7898283,4778240,141868473,(-11810479),(-10038873),(-12560091),(-36641253),224576472,15077928,16099556,14250948,(-1094452),(-34202255),217052192,13803666,15994842,14162883,(-195323),(-33894229),(-105476290),189848935,44668989,30346666,25095390,(-21788850),62867149,42287792,71665142,194351391⟩,
   ⟨118821014,(-7258278),118859281,(-4575068),(-15570593),119572776,2614840,(-1777717),(-4636304),130115160,3533316,21149183,21118687,(-18981820),115663896,9381737,3899522,1851152,(-27992960),(-55926574),247059504,6562790,3538649,1508697,(-26866233),(-53177849),(-117926337),217965089,59130808,41521796,38989614,(-30929283),(-77940171),71446940,120753793,165922670⟩,
   ⟨159246372,(-18546830),154036733,(-16101821),(-15686087),155324871,(-11003897),(-84730),(-1031094),166044386,(-10299281),11622315,11750052,(-29912544),156756740,9790463,33819907,34762089,4717073,(-1727973),144215072,37783201,15282992,13456421,(-27324967),(-50428807),(-125805589),236773276,17735415,74232559,77187082,4066242,(-15644099),(-82834313),77960157,229676451⟩⟩
private def leafR_mu1000_16 : SimpR :=
  ⟨⟨120749013,12038559,120286025,15731585,13716851,114916032,18704375,16645833,17317329,112405353,23555406,21390860,19209546,(-7607559),104889850,31720973,28397703,24622824,(-3686064),(-6829251),97154836,32101780,29006055,24879678,(-4583960),(-7644723),(-28847305),92118850,162678044,147680029,123008165,76318025,73773203,65830162,91279685,162503630⟩,
   ⟨90431597,(-17305056),88947959,(-8120547),(-10113016),80207153,(-1468163),(-2268621),(-12596744),96640431,(-850331),3011337,4361653,420518,89870623,12700917,20423157,23066369,19003081,15694736,84617774,18724066,17265081,22345978,19802487,22138989,(-28238107),78208138,80381950,94087421,89014693,25993840,(-2183292),(-51714432),(-81838185),318083063⟩,
   ⟨158028152,(-3958704),157864899,(-199459),(-586274),158047647,8198323,8215382,8309152,169385667,12256437,20740765,19059666,(-21186520),160854578,32575776,41306505,39196095,5980604,(-1098509),141336696,13346545,6042280,3485350,(-35223573),(-56001285),(-126641998),235372617,92791167,87628313,79727159,1899452,(-20991697),(-92043961),74191808,194381789⟩,
   ⟨161342109,(-19152684),154675689,(-15949885),(-15947379),155486419,(-11196134),(-143187),(-2783136),166725205,(-9258415),10375150,11133795,(-29790933),158200241,9854466,33868576,34257676,4194127,(-3945524),145622166,39740850,12714785,13221099,(-26752730),(-48357027),(-125022235),238075562,9285362,78943723,77449059,4642331,(-17038950),(-82871566),77996442,231913296⟩,
   ⟨172494690,22634808,170965672,(-16176235),(-14115287),185152068,(-1615608),(-1744463),(-14607189),195687299,1687973,5612733,185617,(-30508187),192242171,18250856,21431865,13808423,(-8861279),(-23581243),185704606,23302263,15066502,11937534,(-8106611),(-16964933),(-79800938),168606223,28725274,21310302,77485053,27925644,12978965,(-7135063),(-18288816),189226608⟩,
   ⟨158346076,(-9035653),158018302,1981934,4890116,160070107,(-9730135),(-13266584),(-18876299),203040714,(-5287293),(-1912553),(-2217558),(-35074825),202125790,15283123,20580714,13792820,(-3825153),(-20893202),196203334,19444067,16343807,17447720,(-6930593),(-17533516),(-82750325),177767419,29556053,27788512,10089578,51585065,41795994,20484712,27852526,205323442⟩,
   ⟨145866698,(-15076217),144961727,(-7727548),(-8510735),143610072,9326230,10292311,1192927,143901932,(-10931626),(-9895843),(-11946561),(-35887364),224104269,12723563,16979629,14761705,(-11814),(-36307328),216059083,15205712,14276330,13907021,800183,(-34093391),(-106889665),188261607,33633502,35093821,24127485,(-20672664),62818141,44578249,73232161,197332075⟩,
   ⟨130007935,(-16216306),128763812,(-8625674),(-9710364),125463568,1022216,724927,(-8255248),133179180,8963227,15666408,18377964,(-18254337),117160379,1737821,9188557,3735788,(-26290378),(-58763945),246418847,8276704,2641954,1332711,(-25290991),(-47628397),(-119770683),218183813,45933676,47025486,36930367,(-30132863),(-81802590),74141257,124020860,167603064⟩,
   ⟨153010059,(-9717021),152507974,(-14598206),(-15971399),157009574,(-4496532),(-5001756),1947434,170255631,(-2593072),5684253,15454066,(-25994219),162646640,17613474,26950649,36753822,6010421,(-707992),148919053,28805215,22965122,11807185,(-29671857),(-53134801),(-125079803),235633407,49255529,44703851,93811630,16822050,(-1081105),(-68181973),102269263,220735720⟩⟩
private def leafR_mu1000_17 : SimpR :=
  ⟨⟨124280070,11692972,124582169,11648986,8700629,124282109,21469320,18984306,17752689,112836516,22588501,20492488,19159324,(-1895951),108037084,27536521,24792191,23082179,(-2470629),(-6334069),102699512,33665853,30436845,28435436,(-9105151),(-6449189),(-20416737),94584174,156748240,142419311,132804290,72616222,71050087,72325085,83205941,174045214⟩,
   ⟨93672954,(-13370924),93849599,(-13085393),(-18199370),92109089,(-2400303),(-2074362),(-2806359),100819265,(-259463),3247561,3661022,1932608,90723498,10006842,15061769,18581715,16446704,11927951,88952524,20330745,19433938,23287618,13980613,21576271,(-19182844),82290843,72125369,79716737,97040703,19186401,(-2522767),(-34869895),(-67542354),330094157⟩,
   ⟨160851209,(-2211913),161428819,(-2245899),(-5191192),161344859,9949826,11026428,11422913,167819275,12570449,19153663,19816419,(-15781363),161657620,30118843,36961422,38142334,7074256,(-1450392),143812840,14373956,8048828,8348893,(-38104247),(-52571122),(-119802713),238766034,88432317,83307110,86015572,1282377,(-18283807),(-85820883),79747443,200734197⟩,
   ⟨163852678,(-15329148),159603873,(-15460810),(-20326398),158291440,(-12183939),734355,960897,166804621,(-8700611),10393586,11943466,(-26255018),159644490,8895122,30014621,33988804,5379676,(-4864969),147838199,39995644,13660584,15697574,(-28623120),(-45501148),(-119674113),241247476,4158991,73192098,83064810,5327517,(-15358855),(-78291941),82551645,236673654⟩,
   ⟨156216181,(-5689284),155665540,(-15070499),(-16627462),158446918,(-5258544),(-4457335),4681082,170076391,(-1499766),5135087,15910993,(-21910155),164374610,16164937,23592619,36464565,7481750,(-1822173),151261235,29301072,23810076,14541950,(-31499503),(-49495136),(-119673383),239166590,43672444,39179681,98774142,18004215,252207,(-63765001),105909494,225064869⟩,
   ⟨162031213,(-2977132),162605251,(-2931347),(-2819417),162581638,(-10195264),(-12050610),(-12304095),202239396,(-4406540),(-2207008),(-2289991),(-30188696),202868197,11647116,14915617,15218793,(-862208),(-23777296),196791371,22290260,19564172,19854380,(-11531153),(-14088910),(-78454829),178778774,21770218,19848048,20234626,57939938,42647988,23129775,28600517,209895974⟩,
   ⟨149687752,(-10187489),149978942,(-10008807),(-12602711),149460575,7784371,8828569,9415366,145471438,(-9496961),(-8252430),(-9144507),(-31900974),225062445,11676550,14614382,16062367,1656544,(-35384247),216618615,15539779,14469928,15542705,(-240515),(-32967634),(-103899020),190214209,29004931,28977780,31666004,(-16267517),64965554,46497408,73543568,202671574⟩,
   ⟨133541009,(-14501814),133442832,(-14060305),(-18585226),132189974,(-29592),1204002,938767,134936176,9158144,14984318,16756443,(-18089708),118060647,(-1915958),3179066,4108577,(-17993758),(-55059328),248270024,11665529,7770379,8451515,(-26964668),(-41790254),(-114047243),221657034,37470497,37186221,43087723,(-27900781),(-80436132),79319997,126124449,173238958⟩,
   ⟨148467118,(-12790034),148531480,(-13000431),(-15786354),147671816,(-6425427),(-7326356),(-7949829),173176921,(-1712489),4307552,5002203,(-22922879),169019301,15832329,23528455,25991681,9171711,96454,157154930,28732196,24983213,28051864,(-27102565),(-47796246),(-117130870),239605236,48505445,46936654,52085075,36740886,23258178,(-40798078),141473065,219496047⟩⟩
private def leafR_mu1000_18 : SimpR :=
  ⟨⟨125604888,18277686,125595211,18277686,14097029,124801565,18085531,14506735,12960371,123816991,26945953,23111725,20648101,18811252,104439882,27236559,23189860,20717907,18484640,9944671,101871816,41142796,35243616,31486777,28583481,25251434,19438135,79126654,154631587,132225295,118130569,106702150,63151570,65473235,72108225,184061246⟩,
   ⟨104146864,(-7745278),105442985,(-7745278),(-9942055),104973228,(-6462753),(-7897490),(-8680806),104530559,(-1421191),(-1316755),(-1447358),(-2808309),72694314,6750634,6972160,7663697,9391207,8277763,75205309,19648361,21041464,23128470,23216682,36649477,9141190,69920720,20681985,22138306,24334103,24493409,7105853,(-22562144),20570741,376169751⟩,
   ⟨163577478,(-5749530),164487620,(-5749530),(-7253994),164327589,(-3004752),(-3990249),(-4170278),164240104,8040342,8168806,8537361,5728280,154440531,24717955,25553273,26706169,29211330,15928425,135388735,4812810,4846316,5064969,2285832,(-1382082),(-70686247),248211766,48977146,50310011,52579865,49390986,24469177,(-45074604),147816173,226933701⟩,
   ⟨165381443,(-12765205),168315213,(-12765205),(-13761628),167751687,(-9096774),(-9450673),(-10257713),167760524,(-8220017),2278472,2473042,(-871084),158721788,17631714,21031903,22827922,26912928,16208963,143908702,36324183,14890538,16162115,12356141,6970765,(-74879927),250474181,4256182,43307767,47006034,45055379,24959124,(-44537101),139710837,248409394⟩,
   ⟨161873764,(-4801149),161232371,(-11850215),(-11606335),167430664,(-8102291),(-8097864),(-10469709),167709064,(-2465059),(-2658543),3253673,(-55421),161926910,19361586,20125427,21683602,25765072,14375291,146942902,24749451,25474617,12062303,8091761,1749473,(-76882038),248187800,24518452,25235821,55435900,54111234,34467673,(-34072914),155905970,236639042⟩,
   ⟨156528690,(-7126810),156688341,(-7126810),(-8821253),156439834,(-10823985),(-10749516),(-11372730),169097193,(-4499193),(-4788497),(-5066115),(-3614476),167494408,17455092,18320481,19382630,22452697,11141812,154187240,25060558,26085630,27597971,9045070,1506088,(-80890370),246000749,24951753,25971988,27477740,62892449,46745630,(-19739927),175199216,227287777⟩,
   ⟨149003576,(-3097284),150080364,(-3097284),(-4539246),150011702,974366,67500,69573,149868841,(-13833686),(-14075165),(-14507511),(-17754264),222163513,9941921,10131006,10442200,13913934,(-33393892),213457678,17435015,17614499,18155563,13101179,(-20067002),(-87458700),187010165,16697360,16866913,17385014,12373273,75328912,46780017,95241538,201702958⟩,
   ⟨137627641,(-7024804),138649424,(-7024804),(-8707780),138375711,(-4908388),(-5979854),(-6367985),138204660,7308805,7702338,8202271,6218818,107549482,(-4027852),(-4279331),(-4557088),(-2518975),(-30947630),248407977,14162293,14852557,15816586,13947313,6298888,(-70367699),224013854,13491563,14152788,15071397,13190949,(-31912714),98958036,174938008,176929524⟩,
   ⟨145273404,(-16294396),145500851,(-16294396),(-19538042),144183087,(-12118198),(-14405291),(-16488989),144005814,(-3727955),(-4196593),(-4803622),(-9314830),124155713,21036170,23416070,26803159,32673470,35349751,86962952,28493459,31582875,36151277,34170210,20642867,(-158333234),262305221,28856433,31985930,36612633,34660068,24244651,(-115867135),249787254,177986098⟩⟩
private def leafR_mu1000_19 : SimpR :=
  ⟨⟨90843872,3466140,90777722,6065117,(-7053130),89968089,3292165,(-4172279),(-6039229),87061374,(-692765),(-32289),(-1422309),(-9834743),83834178,(-317033),329370,503221,921913,7492066,64497492,(-317033),329370,503221,921913,7492066,(-18199347),61876572,(-575369),1349768,4380442,17321396,21746194,132273635,176781147,284127952⟩,
   ⟨194998306,2686207,194979803,3486187,(-3529604),194750887,2194352,(-2219849),(-3483189),193375945,15814,(-11091),(-1222855),(-31251692),189528261,13343,(-13528),(-954892),(-30442260),(-34193624),191119221,13343,(-13528),(-954892),(-30442260),(-34193624),(-58266934),182020661,37557,(-43021),(-1125106),(-31032212),(-36847188),(-26527007),(-36344601),194556557⟩,
   ⟨174424478,11178579,178896060,12840816,10344823,178981775,13555639,11250491,9275609,178582762,14512937,13272742,11171119,(-28866070),173571298,16834822,15391505,13496271,(-17466900),(-21483985),163002281,16834822,15391505,13496271,(-17466900),(-21483985),(-52526800),154307093,58016479,53029361,49336240,25680539,29548457,74881597,104591186,253725661⟩,
   ⟨200984025,13860341,200505534,16509187,(-18030283),199861920,6922961,(-7758514),(-11089323),199660946,4809304,(-5493703),(-8584888),(-29073225),192931429,3691768,(-3955779),(-6269457),(-24003183),(-30033876),184276087,3691768,(-3955779),(-6269457),(-24003183),(-30033876),(-61402888),173745106,(-21306425),23170588,24491318,7587583,8091374,34021479,48107036,176681676⟩,
   ⟨192343717,39171561,188312756,(-2002771),1977188,211309820,(-928771),656792,(-5152411),212442674,(-115078),(-343578),(-3323111),(-31733133),207426840,122368,(-150442),(-4710090),(-22028993),(-28827878),196849164,122368,(-150442),(-4710090),(-22028993),(-28827878),(-64098405),186120895,604550,(-258188),24714099,18013593,20706304,54320642,76159312,173139987⟩,
   ⟨187730949,565607,187730097,3600608,(-4048865),188108571,(-1724743),1292555,(-1864945),228515850,(-137927),(-299050),(-3513207),(-36252391),224529183,80769,(-81012),(-2305309),(-21299760),(-28818756),212996859,80769,(-81012),(-2305309),(-21299760),(-28818756),(-69044661),201495649,461001,(-24999),(-1446842),27338637,31818893,71785813,100481474,170105615⟩,
   ⟨170145042,663024,170143750,3791975,(-4208005),170162469,2311440,(-2721690),(-6429635),168779200,(-185319),(-215182),(-3170028),(-17663977),245345980,15292,(-15351),(-2241926),(-10783963),(-47494285),226394473,15292,(-15351),(-2241926),(-10783963),(-47494285),(-91570254),207049139,246486,153776,(-1170171),(-5019043),42389616,83859263,128782413,162603579⟩,
   ⟨141040287,1175034,141035392,4507855,(-4865979),140629102,2721800,(-3064982),(-6257369),138952485,(-587049),271549,(-2717331),(-45328436),122226145,166879,(-168276),(-2408529),(-28881749),(-49134738),256567422,166879,(-168276),(-2408529),(-28881749),(-49134738),(-119919189),226817614,67110,252740,(-856790),(-10681493),(-17240206),87476792,145199663,188480635⟩,
   ⟨163867241,2058338,163854313,3851232,(-4105287),163551116,2313978,(-2548600),(-4348672),161998002,(-278433),76581,(-1624311),(-39496334),153305361,(-70137),282277,12649,(-31643440),(-39278689),139646504,101892,(-314434),(-2287154),(-40869980),(-55864602),(-106740534),249979649,(-41322),247217,(-190442),(-32349685),(-42621644),(-26744260),109928875,245055291⟩⟩
private def leafR_mu1000_20 : SimpR :=
  ⟨⟨96169983,9257484,95723375,8928602,(-9896982),94836265,5917942,(-6581112),(-10986822),91865065,(-220066),179145,(-3479124),(-15690144),88672781,2070535,(-1756972),(-7387132),(-22894464),(-23309813),87712366,(-6602570),8508538,12405175,28811403,41496758,49279345,59683249,16867029,(-19100414),(-21234078),(-26031017),(-27778322),(-12826823),159491328,341648206⟩,
   ⟨166621202,5477747,166531136,5634190,(-5651052),166741571,3896506,(-3855269),(-6990638),166526157,(-23144),195431,(-2804090),(-41835542),157616192,1298938,(-833617),(-4300725),(-43467531),(-56488380),141393030,(-3537796),4159041,3978157,(-25291222),(-34421586),(-75997328),276053364,6034981,(-6745505),(-10066464),(-52440624),(-70280795),(-96034870),75411593,253190512⟩,
   ⟨161459249,20104068,166766724,17539253,6259698,167633998,14436551,4694798,(-908436),171303164,13400160,9057903,3253314,(-42025399),163466779,20843747,11500434,4194968,(-42142664),(-57524043),150230639,8339115,20860002,23401731,7122930,10041062,(-4948622),164443538,75038318,42421256,37169344,(-5141379),(-10004857),(-2416627),70567690,297640315⟩,
   ⟨192728806,16012163,192062499,14321894,(-15597103),192404482,2970278,(-3259727),(-10327081),193248328,(-418405),423224,(-6381890),(-39618418),184281096,(-3075203),3603143,(-3919095),(-37476122),(-50466662),174364112,10245027,(-10518363),(-8770848),(-11770770),(-14875487),(-47013199),177889269,(-26506768),28547689,24035173,(-11606957),(-17563152),(-6668617),26116256,195297592⟩,
   ⟨176018065,43307275,170607266,3072646,(-4334851),197925427,3708520,(-5152303),(-6612237),201868494,2096028,(-3079353),(-2382268),(-38620766),195468986,4554146,(-6473586),2665076,(-34270457),(-47483840),185678126,(-9163551),11696688,(-15363717),(-14965119),(-19142388),(-50663988),185565557,11011631,(-13537105),32890283,1432034,(-1262274),11443807,50593739,207174026⟩,
   ⟨163654855,9795801,163361421,6182301,(-6603908),164572671,4629193,(-5404227),(-15412110),212839009,2722237,(-3379498),(-13362905),(-38717161),208337751,4347362,(-5131274),(-15787084),(-33366312),(-46940811),197936458,(-7710918),8174367,12789240,(-16992083),(-21834948),(-53473981),197269066,10005118,(-10107618),(-20177671),13027695,12753982,27282650,77614026,210949229⟩,
   ⟨148304304,10564390,147927550,7546190,(-8145244),148608608,5593886,(-6048542),(-16647071),147871393,2970866,(-4136420),(-12313225),(-43784808),228312910,4456237,(-5352005),(-14784373),(-46617155),(-79488481),205400055,(-5642175),5954796,10184960,22061067,(-32734231),(-76673141),208157188,8681189,(-8757102),(-18311963),(-48070569),18332871,35247547,103512209,205584029⟩,
   ⟨132946077,8242445,132690321,6677748,(-7568494),132726394,3921319,(-4635529),(-11428716),135004183,(-2901127),2623864,(-3837771),(-49265382),116509450,7630684,(-9168033),(-15358080),(-62828915),(-107076557),225226821,(-4050077),3601389,6504135,(-571412),(-3956239),(-104455839),235425804,9013306,(-8541927),(-16082192),(-55003404),(-89876220),24702320,135019706,194125966⟩,
   ⟨131593833,2770834,131564659,4247008,(-4749393),131145968,2696772,(-3166164),(-4130457),129236199,389535,(-809824),(-1655290),(-40725556),117751166,(-1402621),452252,(-305559),(-38868617),(-51553023),98139682,666823,(-1405459),(-2106790),(-23264054),(-36314819),(-69114798),236254153,7180278,(-6352871),(-6466944),(-25351927),(-34759131),(-62584941),198709066,292157322⟩⟩
private def leafR_mu1000_21 : SimpR :=
  ⟨⟨114858270,5671313,116474963,5624716,(-6692452),115952905,3524572,(-4405501),(-5716516),113729934,433518,(-994368),(-2094386),(-13682240),109171087,415437,(-757306),(-1981245),(-14119638),(-11887738),102791690,(-580518),4276864,5700830,17880080,21508620,18310669,232341234,10264858,(-8507632),(-8910436),1610802,3940925,8061042,263054503,233192389⟩,
   ⟨155219007,6924683,156368627,6107666,(-6244465),156609728,4636366,(-4660725),(-7586529),156290072,1036391,(-924501),(-3725864),(-27695284),151184015,1238246,(-579998),(-3925657),(-27429028),(-31428114),144568468,(-3650057),6885463,7863752,(-6481501),(-7431972),(-17176651),269645089,6227438,(-7031739),(-10135185),(-36967439),(-45616598),(-58645261),152923293,215125700⟩,
   ⟨159381194,18475262,165507497,15643789,4970875,166425004,14116428,3654839,(-870240),169918742,13758523,7154116,2499138,(-23549035),166007532,14181480,7728745,1440523,(-24937100),(-30552236),163607200,7327201,19834553,22903981,22330108,27066986,34757274,148805236,68703335,39250485,35430213,12787074,12786016,17751640,143430296,259936671⟩,
   ⟨185501453,12727681,186158410,10667820,(-11470910),186802146,5230742,(-5632482),(-11692708),186892412,2218450,(-2422103),(-8329470),(-31253251),180243832,2543692,(-2303245),(-9256397),(-31832455),(-40592150),173274107,15996205,(-14243044),(-11942384),(-10470936),(-11162559),(-20399529),183076155,(-21541513),22641828,18225824,(-4507358),(-7573013),(-9996680),47078666,185969646⟩,
   ⟨172813792,40400631,168576016,2516202,(-3658998),196703011,3905319,(-5362055),(-6711873),200564219,3282615,(-4571407),(-3547850),(-31612388),196741957,3151563,(-4462096),(-4510429),(-32214528),(-42090191),187702838,(-7980392),11079112,(-17448414),(-14343408),(-15554191),(-31068914),186007921,9551612,(-11484559),25437935,3328493,1953269,2591777,77911715,188879402⟩,
   ⟨164936931,10528730,165430007,6870472,(-6823329),166635125,3603679,(-4635206),(-12772801),215821134,3354340,(-4229562),(-12358954),(-32941745),213910909,3349576,(-4046362),(-12889374),(-33960007),(-44854770),202916246,(-6922789),8796195,13550377,(-17166831),(-18562724),(-38392036),194554269,8806224,(-9020188),(-17217177),11422366,11354848,14871391,109354292,186157965⟩,
   ⟨151872687,10556171,152839913,7237893,(-7427302),153549867,5734175,(-5769800),(-14452771),152951667,3390889,(-4952634),(-11348095),(-34826895),236531422,3597192,(-4605281),(-12266089),(-35348784),(-74043986),215771575,(-5166833),7613494,12217054,22900735,(-25318945),(-56910953),204835084,7626032,(-7990088),(-15648243),(-36533628),20211975,29223406,143184684,168776959⟩,
   ⟨128514993,9321297,130598839,6689343,(-7351822),130719767,4856473,(-5305366),(-11136554),132880397,(-681932),835387,(-4767632),(-40518144),119820304,6040456,(-8496217),(-13799587),(-50143518),(-79076265),240767043,(-3168169),6716746,10957667,10683086,16014020,(-73121723),230347367,7527892,(-7586949),(-14084957),(-41401706),(-61405844),41946550,186751422,140471197⟩,
   ⟨121303516,2675676,125600899,3796572,(-4169913),125195306,1667846,(-1996339),(-1505418),123183353,(-86751),(-260297),309780,(-19287472),117996100,(-380216),(-346902),1470460,(-17491047),(-15893927),96044010,3948455,3635033,2550942,(-26290463),(-33538836),(-90645111),303240628,4807284,(-3861567),(-4087551),(-23637616),(-26967152),(-38301694),275830266,168350775⟩⟩
private def leafR_mu1000_22 : SimpR :=
  ⟨⟨170246879,3470356,173387073,3874133,(-5516265),173290745,6503598,(-1534199),(-1995727),172605508,6439972,613039,221205,(-7291063),169754733,6132996,603052,211610,(-7521717),(-8015327),158449939,27099160,31931592,33345476,40523100,42884341,46570177,118865219,38139348,31673342,33053137,34651107,36672754,61721055,211635261,170847760⟩,
   ⟨185769487,(-11960590),188303923,(-11890775),(-21394423),187089046,(-6294582),(-14180334),(-15960970),186634251,(-6009408),(-11961502),(-13474103),(-24742711),184082996,(-5651989),(-11373760),(-12815468),(-23748349),(-24591315),187417770,15530324,21898315,24441453,25559956,28782056,36546203,189900732,(-13053842),(-19206839),(-21620502),(-32936806),(-37226002),(-46450904),86131502,164754547⟩,
   ⟨187027102,10813676,189613613,11624510,(-784670),189564007,14469655,3187926,2340081,188815306,13742007,4971403,4134520,(-13091067),184616827,12942464,4546295,3710961,(-13953059),(-18046328),171301522,(-14214413),(-5744530),(-5900596),(-4669374),(-5221358),(-18789682),159466730,16229539,7266965,7037943,1328225,1206457,14008910,102677740,122448744⟩,
   ⟨191811533,(-10826963),195179587,(-9674856),(-20307833),194181059,(-3981219),(-13643976),(-16255477),193732080,(-3705028),(-11505463),(-13883955),(-25026431),189401636,(-2921662),(-11909281),(-14336730),(-25227550),(-30179600),179362045,35816792,(-259338),(-733909),465693,546873,(-7238646),175095322,(-37887388),2972942,3290329,(-3540691),(-4059899),2679701,108916489,136530633⟩,
   ⟨186329458,16187411,183964380,(-8822027),(-14222884),206197081,(-3242652),(-10185640),(-9704212),207010569,(-3240002),(-11035511),(-8007501),(-25895827),203536670,(-3607425),(-11047634),(-8809741),(-26441786),(-32886485),190082503,13110506,19820021,(-8416145),(-6723715),(-7597004),(-20813985),181626355,(-13216430),(-20279022),10853206,5101468,5606794,18162163,127673748,129492129⟩,
   ⟨177634280,(-6894073),178464849,(-5415806),(-16746565),177728591,(-3608851),(-9276367),(-11636331),222894850,(-3381093),(-10853109),(-13370068),(-30295371),220479308,(-3971578),(-11171325),(-13714676),(-30874685),(-39204722),204274204,10983646,18475361,19915622,(-11558033),(-13066691),(-30137482),192359505,(-10856835),(-18529120),(-20547260),11795772,13191696,30099474,149661730,120715463⟩,
   ⟨158457460,(-6459192),161734864,(-5064576),(-15536062),161036854,1496187,(-7288708),(-9408715),160754698,(-6206775),(-12908519),(-15528348),(-28469191),241511442,(-6480911),(-12940721),(-15561423),(-28130084),(-69164987),215612526,9638308,16336886,17618643,22682742,(-19693076),(-45698421),202849893,(-9249499),(-15834448),(-17632300),(-24844563),18950745,44181525,173173775,106038807⟩,
   ⟨120642466,(-5008286),124982569,(-3751282),(-13874879),124254340,659429,(-7425061),(-9524833),123554080,925604,(-3425799),(-5058248),(-31447769),113990920,(-12780336),(-18726924),(-22018998),(-48909559),(-70897955),242077563,7144062,12371751,13461196,14967878,19090614,(-55252222),225037120,(-5414312),(-10488377),(-11958544),(-20234969),(-26949901),50217429,203327848,96882512⟩,
   ⟨123339516,1138810,127681087,1243963,(-2441477),127656761,(-901223),(-2521659),(-2671221),126553653,(-471705),720128,632829,(-4868546),124647433,66628,1548645,1476907,(-3530659),(-318045),89645167,(-3975017),(-5065508),(-5302868),(-15422871),(-15900501),(-63434580),310520717,7705003,8769640,8789896,3937341,3738339,45477150,293866229,111080095⟩⟩

private def subTree_mu1000_rootLLLLLL : WitTree := (.split 0 7 (by decide) (.split 0 8 (by decide) .ball (.split 0 8 (by decide) .ball (.loewner ⟨0,1,2,3,4,5,6,7,8⟩ leafR_mu1000_0))) (.split 0 7 (by decide) (.loewner ⟨7,1,2,3,4,5,6,9,8⟩ leafR_mu1000_1) (.loewner ⟨9,1,2,3,4,5,6,10,8⟩ leafR_mu1000_2)))
private def subTree_mu1000_rootLLLLLR : WitTree := (.loewner ⟨6,1,2,3,4,5,11,10,8⟩ leafR_mu1000_3)
private def subTree_mu1000_rootLLLLL : WitTree := .split 0 6 (by decide) subTree_mu1000_rootLLLLLL subTree_mu1000_rootLLLLLR
private def subTree_mu1000_rootLLLLR : WitTree := (.split 5 8 (by decide) (.loewner ⟨5,1,2,3,4,12,11,10,13⟩ leafR_mu1000_4) (.loewner ⟨5,1,2,3,4,13,11,10,8⟩ leafR_mu1000_5))
private def subTree_mu1000_rootLLLL : WitTree := .split 0 5 (by decide) subTree_mu1000_rootLLLLL subTree_mu1000_rootLLLLR
private def subTree_mu1000_rootLLLR : WitTree := (.split 4 8 (by decide) (.loewner ⟨4,1,2,3,14,12,11,10,15⟩ leafR_mu1000_6) (.split 5 8 (by decide) (.loewner ⟨4,1,2,3,15,12,11,10,13⟩ leafR_mu1000_7) (.loewner ⟨4,1,2,3,15,13,11,10,8⟩ leafR_mu1000_8)))
private def subTree_mu1000_rootLLL : WitTree := .split 0 4 (by decide) subTree_mu1000_rootLLLL subTree_mu1000_rootLLLR
private def subTree_mu1000_rootLLRL : WitTree := (.loewner ⟨3,1,2,16,14,12,11,10,17⟩ leafR_mu1000_9)
private def subTree_mu1000_rootLLRR : WitTree := (.split 4 8 (by decide) (.loewner ⟨3,1,2,17,14,12,11,10,15⟩ leafR_mu1000_10) (.split 5 8 (by decide) (.loewner ⟨3,1,2,17,15,12,11,10,13⟩ leafR_mu1000_11) (.loewner ⟨3,1,2,17,15,13,11,10,8⟩ leafR_mu1000_12)))
private def subTree_mu1000_rootLLR : WitTree := .split 3 8 (by decide) subTree_mu1000_rootLLRL subTree_mu1000_rootLLRR
private def subTree_mu1000_rootLL : WitTree := .split 0 3 (by decide) subTree_mu1000_rootLLL subTree_mu1000_rootLLR
private def subTree_mu1000_rootLRL : WitTree := (.split 2 7 (by decide) (.loewner ⟨2,1,18,16,14,12,11,19,20⟩ leafR_mu1000_13) (.loewner ⟨2,1,19,16,14,12,11,10,20⟩ leafR_mu1000_14))
private def subTree_mu1000_rootLRRL : WitTree := (.loewner ⟨2,1,20,16,14,12,11,10,17⟩ leafR_mu1000_15)
private def subTree_mu1000_rootLRRR : WitTree := (.split 4 8 (by decide) (.loewner ⟨2,1,20,17,14,12,11,10,15⟩ leafR_mu1000_16) (.split 5 8 (by decide) (.loewner ⟨2,1,20,17,15,12,11,10,13⟩ leafR_mu1000_17) (.loewner ⟨2,1,20,17,15,13,11,10,8⟩ leafR_mu1000_18)))
private def subTree_mu1000_rootLRR : WitTree := .split 3 8 (by decide) subTree_mu1000_rootLRRL subTree_mu1000_rootLRRR
private def subTree_mu1000_rootLR : WitTree := .split 2 8 (by decide) subTree_mu1000_rootLRL subTree_mu1000_rootLRR
private def subTree_mu1000_rootL : WitTree := .split 0 2 (by decide) subTree_mu1000_rootLL subTree_mu1000_rootLR
private def subTree_mu1000_rootRL : WitTree := (.split 1 8 (by decide) (.loewner ⟨1,21,22,16,14,12,11,10,23⟩ leafR_mu1000_19) (.split 0 8 (by decide) (.loewner ⟨1,23,22,16,14,12,11,10,24⟩ leafR_mu1000_20) (.loewner ⟨24,23,22,16,14,12,11,10,8⟩ leafR_mu1000_21)))
private def subTree_mu1000_rootRR : WitTree := (.loewner ⟨22,21,18,16,14,12,11,10,8⟩ leafR_mu1000_22)
private def subTree_mu1000_rootR : WitTree := .split 0 2 (by decide) subTree_mu1000_rootRL subTree_mu1000_rootRR
private def subTree_mu1000_root : WitTree := .split 0 1 (by decide) subTree_mu1000_rootL subTree_mu1000_rootR

private def subSimp_mu1000_rootLLLLLL : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,6144,6144,6144,6144,24576⟩,⟨0,0,0,0,7680,7680,7680,23040⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLLLLR : SimpI := ⟨⟨0,0,0,0,7680,7680,7680,23040⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,6144,6144,6144,6144,24576⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLLLL : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,6144,6144,6144,6144,24576⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLLLR : SimpI := ⟨⟨0,0,0,6144,6144,6144,6144,24576⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLLL : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLLR : SimpI := ⟨⟨0,0,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLL : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLRL : SimpI := ⟨⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩⟩
private def subSimp_mu1000_rootLLRR : SimpI := ⟨⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLLR : SimpI := ⟨⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLL : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLRL : SimpI := ⟨⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨5120,5120,5120,5120,5120,5120,20480,40960⟩⟩
private def subSimp_mu1000_rootLRRL : SimpI := ⟨⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,20480,40960⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩⟩
private def subSimp_mu1000_rootLRRR : SimpI := ⟨⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,20480,40960⟩,⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLRR : SimpI := ⟨⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨5120,5120,5120,5120,5120,5120,20480,40960⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootLR : SimpI := ⟨⟨5120,5120,5120,5120,5120,5120,5120,25600⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootL : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,30720⟩,⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootRL : SimpI := ⟨⟨0,0,0,0,0,0,0,30720⟩,⟨0,0,0,0,0,0,0,61440⟩,⟨5120,5120,5120,5120,5120,5120,5120,40960⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootRR : SimpI := ⟨⟨5120,5120,5120,5120,5120,5120,5120,40960⟩,⟨0,0,0,0,0,0,0,61440⟩,⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_rootR : SimpI := ⟨⟨0,0,0,0,0,0,0,30720⟩,⟨0,0,0,0,0,0,0,61440⟩,⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩
private def subSimp_mu1000_root : SimpI := ⟨⟨0,0,0,0,0,0,0,0⟩,⟨0,0,0,0,0,0,0,61440⟩,⟨10240,10240,10240,10240,10240,10240,10240,51200⟩,⟨(-7680),7680,7680,7680,7680,7680,7680,53760⟩,⟨0,0,10240,10240,10240,10240,10240,51200⟩,⟨0,0,0,12288,12288,12288,12288,49152⟩,⟨0,0,0,0,15360,15360,15360,46080⟩,⟨0,0,0,0,0,20480,20480,40960⟩,⟨0,0,0,0,0,0,30720,30720⟩⟩

def certWitTree_mu1000 : WitTree := subTree_mu1000_root
def E8CertTree_mu1000 : CertTree := certWitTree_mu1000.toCertTree

lemma certTrig_mu1000_ok :
    BST.all (checkTrigEntry 245760) certTrig_mu1000 = true := by decide +kernel

lemma certMix_mu1000_ok :
    BST.all (checkMixEntry 245760 certTrig_mu1000) certMix_mu1000 = true := by decide +kernel

lemma certVerts_mu1000_ok :
    BST.all (checkVertexEntry certTrig_mu1000) certVerts_mu1000 = true := by decide +kernel

private lemma chkSub_mu1000_rootLLLLLL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLLLLL subSimp_mu1000_rootLLLLLL = true := by decide +kernel
private lemma chkSub_mu1000_rootLLLLLR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLLLLR subSimp_mu1000_rootLLLLLR = true := by decide +kernel
private lemma chkSub_mu1000_rootLLLLL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLLLL subSimp_mu1000_rootLLLLL = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLLLLL.get 0) (subSimp_mu1000_rootLLLLL.get 6) = some ⟨0,0,0,0,7680,7680,7680,23040⟩ := rfl
  have hL : subSimp_mu1000_rootLLLLL.set 6 ⟨0,0,0,0,7680,7680,7680,23040⟩ = subSimp_mu1000_rootLLLLLL := rfl
  have hR : subSimp_mu1000_rootLLLLL.set 0 ⟨0,0,0,0,7680,7680,7680,23040⟩ = subSimp_mu1000_rootLLLLLR := rfl
  simp only [subTree_mu1000_rootLLLLL, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLLLLLL, chkSub_mu1000_rootLLLLLR, Bool.and_self]
private lemma chkSub_mu1000_rootLLLLR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLLLR subSimp_mu1000_rootLLLLR = true := by decide +kernel
private lemma chkSub_mu1000_rootLLLL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLLL subSimp_mu1000_rootLLLL = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLLLL.get 0) (subSimp_mu1000_rootLLLL.get 5) = some ⟨0,0,0,6144,6144,6144,6144,24576⟩ := rfl
  have hL : subSimp_mu1000_rootLLLL.set 5 ⟨0,0,0,6144,6144,6144,6144,24576⟩ = subSimp_mu1000_rootLLLLL := rfl
  have hR : subSimp_mu1000_rootLLLL.set 0 ⟨0,0,0,6144,6144,6144,6144,24576⟩ = subSimp_mu1000_rootLLLLR := rfl
  simp only [subTree_mu1000_rootLLLL, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLLLLL, chkSub_mu1000_rootLLLLR, Bool.and_self]
private lemma chkSub_mu1000_rootLLLR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLLR subSimp_mu1000_rootLLLR = true := by decide +kernel
private lemma chkSub_mu1000_rootLLL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLL subSimp_mu1000_rootLLL = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLLL.get 0) (subSimp_mu1000_rootLLL.get 4) = some ⟨0,0,5120,5120,5120,5120,5120,25600⟩ := rfl
  have hL : subSimp_mu1000_rootLLL.set 4 ⟨0,0,5120,5120,5120,5120,5120,25600⟩ = subSimp_mu1000_rootLLLL := rfl
  have hR : subSimp_mu1000_rootLLL.set 0 ⟨0,0,5120,5120,5120,5120,5120,25600⟩ = subSimp_mu1000_rootLLLR := rfl
  simp only [subTree_mu1000_rootLLL, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLLLL, chkSub_mu1000_rootLLLR, Bool.and_self]
private lemma chkSub_mu1000_rootLLRL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLRL subSimp_mu1000_rootLLRL = true := by decide +kernel
private lemma chkSub_mu1000_rootLLRR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLRR subSimp_mu1000_rootLLRR = true := by decide +kernel
private lemma chkSub_mu1000_rootLLR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLLR subSimp_mu1000_rootLLR = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLLR.get 3) (subSimp_mu1000_rootLLR.get 8) = some ⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩ := rfl
  have hL : subSimp_mu1000_rootLLR.set 8 ⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩ = subSimp_mu1000_rootLLRL := rfl
  have hR : subSimp_mu1000_rootLLR.set 3 ⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩ = subSimp_mu1000_rootLLRR := rfl
  simp only [subTree_mu1000_rootLLR, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLLRL, chkSub_mu1000_rootLLRR, Bool.and_self]
private lemma chkSub_mu1000_rootLL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLL subSimp_mu1000_rootLL = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLL.get 0) (subSimp_mu1000_rootLL.get 3) = some ⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩ := rfl
  have hL : subSimp_mu1000_rootLL.set 3 ⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩ = subSimp_mu1000_rootLLL := rfl
  have hR : subSimp_mu1000_rootLL.set 0 ⟨(-3840),3840,3840,3840,3840,3840,3840,26880⟩ = subSimp_mu1000_rootLLR := rfl
  simp only [subTree_mu1000_rootLL, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLLL, chkSub_mu1000_rootLLR, Bool.and_self]
private lemma chkSub_mu1000_rootLRL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLRL subSimp_mu1000_rootLRL = true := by decide +kernel
private lemma chkSub_mu1000_rootLRRL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLRRL subSimp_mu1000_rootLRRL = true := by decide +kernel
private lemma chkSub_mu1000_rootLRRR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLRRR subSimp_mu1000_rootLRRR = true := by decide +kernel
private lemma chkSub_mu1000_rootLRR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLRR subSimp_mu1000_rootLRR = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLRR.get 3) (subSimp_mu1000_rootLRR.get 8) = some ⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩ := rfl
  have hL : subSimp_mu1000_rootLRR.set 8 ⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩ = subSimp_mu1000_rootLRRL := rfl
  have hR : subSimp_mu1000_rootLRR.set 3 ⟨(-3840),3840,3840,3840,3840,3840,19200,42240⟩ = subSimp_mu1000_rootLRRR := rfl
  simp only [subTree_mu1000_rootLRR, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLRRL, chkSub_mu1000_rootLRRR, Bool.and_self]
private lemma chkSub_mu1000_rootLR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootLR subSimp_mu1000_rootLR = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootLR.get 2) (subSimp_mu1000_rootLR.get 8) = some ⟨5120,5120,5120,5120,5120,5120,20480,40960⟩ := rfl
  have hL : subSimp_mu1000_rootLR.set 8 ⟨5120,5120,5120,5120,5120,5120,20480,40960⟩ = subSimp_mu1000_rootLRL := rfl
  have hR : subSimp_mu1000_rootLR.set 2 ⟨5120,5120,5120,5120,5120,5120,20480,40960⟩ = subSimp_mu1000_rootLRR := rfl
  simp only [subTree_mu1000_rootLR, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLRL, chkSub_mu1000_rootLRR, Bool.and_self]
private lemma chkSub_mu1000_rootL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootL subSimp_mu1000_rootL = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootL.get 0) (subSimp_mu1000_rootL.get 2) = some ⟨5120,5120,5120,5120,5120,5120,5120,25600⟩ := rfl
  have hL : subSimp_mu1000_rootL.set 2 ⟨5120,5120,5120,5120,5120,5120,5120,25600⟩ = subSimp_mu1000_rootLL := rfl
  have hR : subSimp_mu1000_rootL.set 0 ⟨5120,5120,5120,5120,5120,5120,5120,25600⟩ = subSimp_mu1000_rootLR := rfl
  simp only [subTree_mu1000_rootL, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootLL, chkSub_mu1000_rootLR, Bool.and_self]
private lemma chkSub_mu1000_rootRL :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootRL subSimp_mu1000_rootRL = true := by decide +kernel
private lemma chkSub_mu1000_rootRR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootRR subSimp_mu1000_rootRR = true := by decide +kernel
private lemma chkSub_mu1000_rootR :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_rootR subSimp_mu1000_rootR = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_rootR.get 0) (subSimp_mu1000_rootR.get 2) = some ⟨5120,5120,5120,5120,5120,5120,5120,40960⟩ := rfl
  have hL : subSimp_mu1000_rootR.set 2 ⟨5120,5120,5120,5120,5120,5120,5120,40960⟩ = subSimp_mu1000_rootRL := rfl
  have hR : subSimp_mu1000_rootR.set 0 ⟨5120,5120,5120,5120,5120,5120,5120,40960⟩ = subSimp_mu1000_rootRR := rfl
  simp only [subTree_mu1000_rootR, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootRL, chkSub_mu1000_rootRR, Bool.and_self]
private lemma chkSub_mu1000_root :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 subTree_mu1000_root subSimp_mu1000_root = true := by
  have hmid : Vec8I.mid? (subSimp_mu1000_root.get 0) (subSimp_mu1000_root.get 1) = some ⟨0,0,0,0,0,0,0,30720⟩ := rfl
  have hL : subSimp_mu1000_root.set 1 ⟨0,0,0,0,0,0,0,30720⟩ = subSimp_mu1000_rootL := rfl
  have hR : subSimp_mu1000_root.set 0 ⟨0,0,0,0,0,0,0,30720⟩ = subSimp_mu1000_rootR := rfl
  simp only [subTree_mu1000_root, checkWitTree, hmid, hL, hR, chkSub_mu1000_rootL, chkSub_mu1000_rootR, Bool.and_self]

lemma certTree_mu1000_ok :
    checkWitTree 61440 245760 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 certWitTree_mu1000 (rootSimpI 512) = true := by
  have hroot : rootSimpI 512 = subSimp_mu1000_root := rfl
  rw [hroot]; exact chkSub_mu1000_root

end E8Unconditional

section
open E8Unconditional E8LocalOptimality

/-- UNCONDITIONAL Lean 4 Kernel Discharge of `CertTreeValid` (r0 = 11/20, c_ball = 86620, mu = 1000, 25 leaves, ZERO `native_decide`). -/
theorem E8Unconditional.e8_cert_tree_valid_mu1000 :
    CertTreeValid E8PhiPos (11 / 20) 86620 1000 E8CertTree_mu1000 E8Alcove := by
  simpa [E8CertTree_mu1000] using
    checkCert_sound 512 (by omega) 1000 certTrig_mu1000 certMix_mu1000 certVerts_mu1000 certWitTree_mu1000
      certTrig_mu1000_ok certMix_mu1000_ok certVerts_mu1000_ok certTree_mu1000_ok

/-- UNCONDITIONAL Global Alcove Coercivity on E8Alcove \ {0} (ZERO hypotheses, ZERO `native_decide`). -/
theorem E8Unconditional.e8_alcove_coercivity_unconditional_mu1000 :
    ∀ k u : Vec8, InSimplex E8Alcove k → k ≠ 0 →
      (1000 : ℝ) * ‖k‖ ^ 2 * ‖u‖ ^ 2 ≤ blochForm E8PhiPos k u := by
  intro k u hk hkne
  have h := alcove_coercivity_of_cert_tree E8PhiPos (11 / 20) 86620 1000 (by norm_num)
    E8CertTree_mu1000 E8Alcove E8Unconditional.e8_cert_tree_valid_mu1000 e8Alcove_norm_le_one k u hk hkne
  have hmin : min (86620 : ℝ) 1000 = 1000 := by norm_num
  rwa [hmin] at h

/-- UNCONDITIONAL Strict Positive Definiteness of E_8 Bloch-Wave Hessian on E8Alcove \ {0}. -/
theorem E8Unconditional.e8_alcove_strict_pd_unconditional_mu1000 :
    ∀ k u : Vec8, InSimplex E8Alcove k → k ≠ 0 → u ≠ 0 →
      0 < blochForm E8PhiPos k u := by
  intro k u hk hkne hu
  have h := E8Unconditional.e8_alcove_coercivity_unconditional_mu1000 k u hk hkne
  have hk2 : 0 < ‖k‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hkne)
  have hu2 : 0 < ‖u‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hu)
  have hpos : 0 < (1000 : ℝ) * ‖k‖ ^ 2 * ‖u‖ ^ 2 := by positivity
  linarith

end
