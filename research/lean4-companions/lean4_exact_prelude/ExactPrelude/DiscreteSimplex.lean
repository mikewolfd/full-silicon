import ExactPrelude.FinVec

/-!
# ExactPrelude.DiscreteSimplex
Finite probability distributions on `Fin n`, expectation, indicator event probabilities,
`L₁`/total variation distance, and exact `EAR` overlap in Pure-`Init` `Rat` (zero Mathlib).
-/

namespace ExactPrelude

/-- Predicate certifying `p : Fin n → Rat` is a probability distribution on `Fin n`. -/
structure IsProbDist {n : Nat} (p : Fin n → Rat) : Prop where
  nonneg : ∀ i, 0 ≤ p i
  sum_eq_one : sumFin p = 1

/-- Expectation `E_p[f]` on `Fin n`. -/
def expect {n : Nat} (p f : Fin n → Rat) : Rat :=
  sumFin (fun i => p i * f i)

/-- Indicator probability `P_p(E)` on `Fin n`. -/
def probEvent {n : Nat} (p : Fin n → Rat) (E : Fin n → Bool) : Rat :=
  sumFin (fun i => if E i then p i else 0)

/-- Rational minimum and maximum (`rmax` is exported as a helper for downstream suites). -/
def rmin (a b : Rat) : Rat := if a ≤ b then a else b
def rmax (a b : Rat) : Rat := if a ≤ b then b else a

/-- Exact `L₁` distance `∑ |pᵢ - qᵢ|` on `Fin n`. -/
def l1Dist {n : Nat} (p q : Fin n → Rat) : Rat :=
  sumFin (fun i => rabs (p i - q i))

/-- Total variation distance `½ ∑ |pᵢ - qᵢ|` on `Fin n`. -/
def tvDist {n : Nat} (p q : Fin n → Rat) : Rat :=
  (1 / 2) * l1Dist p q

/-- Exact `EAR` overlap `∑ min(pᵢ, qᵢ)` on `Fin n`. -/
def earOverlap {n : Nat} (p q : Fin n → Rat) : Rat :=
  sumFin (fun i => rmin (p i) (q i))

theorem rmin_eq_half_sub_rabs (a b : Rat) :
    rmin a b = (1 / 2) * (a + b - rabs (a - b)) := by
  unfold rmin rabs; split <;> split <;> grind

/-- Exact coupling identity: `EAR(p, q) = 1 - TV(p, q)` for any two distributions on `Fin n`. -/
theorem ear_eq_one_sub_tv {n : Nat} {p q : Fin n → Rat}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    earOverlap p q = 1 - tvDist p q := by
  unfold earOverlap tvDist l1Dist
  have h1 : sumFin (fun i => rmin (p i) (q i)) =
      sumFin (fun i => (1 / 2) * (p i + q i - rabs (p i - q i))) :=
    sumFin_congr (fun i => rmin_eq_half_sub_rabs (p i) (q i))
  rw [h1, sumFin_mul_left, sumFin_sub, sumFin_add, hp.sum_eq_one, hq.sum_eq_one]
  grind

theorem probEvent_nonneg {n : Nat} {p : Fin n → Rat} (hp : IsProbDist p) (E : Fin n → Bool) :
    0 ≤ probEvent p E := by
  unfold probEvent
  exact sumFin_nonneg (fun i => by cases E i <;> simp [hp.nonneg i])

theorem probEvent_mono {n : Nat} {p : Fin n → Rat} (hp : IsProbDist p)
    {A B : Fin n → Bool} (hAB : ∀ i, A i = true → B i = true) :
    probEvent p A ≤ probEvent p B := by
  unfold probEvent
  apply sumFin_le_sumFin
  intro i
  cases hAi : A i
  · cases B i <;> simp [hp.nonneg i]
  · simp [hAB i hAi]

theorem probEvent_le_one {n : Nat} {p : Fin n → Rat} (hp : IsProbDist p) (E : Fin n → Bool) :
    probEvent p E ≤ 1 := by
  rw [← hp.sum_eq_one]
  unfold probEvent
  exact sumFin_le_sumFin (fun i => by cases E i <;> simp [hp.nonneg i])

/-- Expectation additivity on `Fin n`. -/
theorem expect_add {n : Nat} (p f g : Fin n → Rat) :
    expect p (fun i => f i + g i) = expect p f + expect p g := by
  unfold expect
  rw [sumFin_congr (g := fun i => p i * f i + p i * g i) (fun i => by grind), sumFin_add]

theorem expect_const {n : Nat} {p : Fin n → Rat} (hp : IsProbDist p) (c : Rat) :
    expect p (fun _ => c) = c := by
  unfold expect
  have h : sumFin (fun i => p i * c) = sumFin (fun i => c * p i) :=
    sumFin_congr (fun i => by grind)
  rw [h, sumFin_mul_left, hp.sum_eq_one]
  grind

end ExactPrelude
