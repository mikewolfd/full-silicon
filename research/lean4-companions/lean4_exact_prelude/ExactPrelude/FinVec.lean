import ExactPrelude.RatCore

/-!
# ExactPrelude.FinVec
Canonical Pure-`Init` finite sums, rational vectors `Fin d → Rat`, inner products,
squared norms, and exact rational Cauchy–Schwarz (zero Mathlib).
-/

namespace ExactPrelude

/-- Sum over `Fin n` of a rational-valued function. -/
def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFin (fun i => f i.succ)

theorem sumFin_zero (f : Fin 0 → Rat) : sumFin f = 0 := rfl

theorem sumFin_succ {n : Nat} (f : Fin (n + 1) → Rat) :
    sumFin f = f 0 + sumFin (fun i => f i.succ) := rfl

theorem sumFin_const_zero : {n : Nat} → sumFin (fun (_ : Fin n) => (0 : Rat)) = 0
  | 0 => rfl
  | n + 1 => by simp [sumFin, sumFin_const_zero (n := n)]; grind

theorem sumFin_add : {n : Nat} → (f g : Fin n → Rat) →
    sumFin (fun i => f i + g i) = sumFin f + sumFin g
  | 0, _, _ => by simp [sumFin]; grind
  | n + 1, f, g => by
      simp only [sumFin, sumFin_add (n := n)]
      grind

theorem sumFin_sub : {n : Nat} → (f g : Fin n → Rat) →
    sumFin (fun i => f i - g i) = sumFin f - sumFin g
  | 0, _, _ => by simp [sumFin]; grind
  | n + 1, f, g => by
      simp only [sumFin, sumFin_sub (n := n)]
      grind

theorem sumFin_mul_left : {n : Nat} → (c : Rat) → (f : Fin n → Rat) →
    sumFin (fun i => c * f i) = c * sumFin f
  | 0, _, _ => by simp [sumFin]
  | n + 1, c, f => by
      simp only [sumFin, sumFin_mul_left (n := n)]
      grind

theorem sumFin_nonneg : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, 0 ≤ f i) → 0 ≤ sumFin f
  | 0, _, _ => by simp [sumFin]
  | n + 1, f, hf => by
      simp only [sumFin]
      have h0 := hf 0
      have hr := sumFin_nonneg (n := n) (fun i => hf i.succ)
      grind

theorem sumFin_le_sumFin : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i ≤ g i) → sumFin f ≤ sumFin g
  | 0, _, _, _ => by simp [sumFin]
  | n + 1, f, g, hfg => by
      simp only [sumFin]
      have h0 := hfg 0
      have hr := sumFin_le_sumFin (n := n) (fun i => hfg i.succ)
      grind

theorem sumFin_congr : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i = g i) → sumFin f = sumFin g
  | 0, _, _, _ => rfl
  | n + 1, f, g, hfg => by
      simp only [sumFin, hfg 0, sumFin_congr (n := n) (fun i => hfg i.succ)]

/-- Inner product of two `Fin d → Rat` vectors. -/
def dot {d : Nat} (x y : Fin d → Rat) : Rat :=
  sumFin (fun i => x i * y i)

/-- Squared Euclidean norm `‖x‖₂²`. -/
def normSq {d : Nat} (x : Fin d → Rat) : Rat := dot x x

/-- Squared Euclidean distance `‖x - y‖₂²`. -/
def distSq {d : Nat} (x y : Fin d → Rat) : Rat :=
  normSq (fun i => x i - y i)

/-- `ℓ₁` norm `∑ |xᵢ|`. -/
def l1Norm {d : Nat} (x : Fin d → Rat) : Rat :=
  sumFin (fun i => rabs (x i))

theorem dot_comm {d : Nat} (x y : Fin d → Rat) : dot x y = dot y x :=
  sumFin_congr (fun i => by grind)

theorem normSq_nonneg {d : Nat} (x : Fin d → Rat) : 0 ≤ normSq x :=
  sumFin_nonneg (fun i => sq_nonneg (x i))

theorem normSq_scale {d : Nat} (c : Rat) (x : Fin d → Rat) :
    normSq (fun i => c * x i) = (c * c) * normSq x := by
  unfold normSq dot
  rw [← sumFin_mul_left (c * c)]
  exact sumFin_congr (fun i => by grind)

theorem dot_scale_left {d : Nat} (c : Rat) (x y : Fin d → Rat) :
    dot (fun i => c * x i) y = c * dot x y := by
  unfold dot
  rw [← sumFin_mul_left c]
  exact sumFin_congr (fun i => by grind)

theorem normSq_add {d : Nat} (x y : Fin d → Rat) :
    normSq (fun i => x i + y i) = normSq x + 2 * dot x y + normSq y := by
  unfold normSq dot
  have h1 : sumFin (fun i => (x i + y i) * (x i + y i)) =
      sumFin (fun i => (x i * x i + 2 * (x i * y i)) + y i * y i) :=
    sumFin_congr (fun i => by grind)
  rw [h1, sumFin_add, sumFin_add, sumFin_mul_left]

theorem normSq_sub {d : Nat} (x y : Fin d → Rat) :
    normSq (fun i => x i - y i) = normSq x - 2 * dot x y + normSq y := by
  unfold normSq dot
  have h1 : sumFin (fun i => (x i - y i) * (x i - y i)) =
      sumFin (fun i => (x i * x i - 2 * (x i * y i)) + y i * y i) :=
    sumFin_congr (fun i => by grind)
  rw [h1, sumFin_add, sumFin_sub, sumFin_mul_left]

/-- Exact rational Cauchy–Schwarz: `(dot x y)² ≤ normSq x * normSq y`. -/
theorem cauchy_schwarz {d : Nat} (x y : Fin d → Rat) :
    dot x y * dot x y ≤ normSq x * normSq y := by
  by_cases hx : normSq x = 0
  · -- If `normSq x = 0`, every coordinate `x i = 0`, so `dot x y = 0`.
    have hzero : ∀ i : Fin d, x i = 0 := by
      intro i
      by_cases hxi : x i = 0
      · exact hxi
      · have hpos : 0 < x i * x i := sq_pos_of_ne_zero hxi
        have hge : ∀ {n : Nat} (f : Fin n → Rat) (j : Fin n),
            (∀ k, 0 ≤ f k) → f j ≤ sumFin f := by
          intro n
          induction n with
          | zero => intro _ j; exact Fin.elim0 j
          | succ m ih =>
              intro f j hf
              cases j using Fin.cases with
              | zero =>
                  simp only [sumFin]
                  have hr := sumFin_nonneg (fun k => hf k.succ)
                  grind
              | succ k =>
                  simp only [sumFin]
                  have h0 := hf 0
                  have hr := ih (fun r => f r.succ) k (fun r => hf r.succ)
                  grind
        have hle := hge (fun k => x k * x k) i (fun k => sq_nonneg (x k))
        unfold normSq dot at hx
        grind
    have hd : dot x y = 0 := by
      unfold dot
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by rw [hzero i]; grind), sumFin_const_zero]
    rw [hd, hx]; grind
  · have hpos : 0 < normSq x := by
      have hnn := normSq_nonneg x; grind
    let t : Rat := dot x y / normSq x
    have hnn : 0 ≤ normSq (fun i => t * x i - y i) := normSq_nonneg _
    rw [normSq_sub, normSq_scale, dot_scale_left] at hnn
    have ht1 : t * normSq x = dot x y := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hx
    have hsimp : (t * t) * normSq x - 2 * (t * dot x y) + normSq y =
        normSq y - (dot x y * dot x y) / normSq x := by
      have hsq : (t * t) * normSq x = (dot x y * dot x y) / normSq x := by
        calc (t * t) * normSq x = t * (t * normSq x) := by grind
          _ = t * dot x y := by rw [ht1]
          _ = (dot x y * dot x y) / normSq x := by
              unfold t; rw [Rat.div_def, Rat.div_def, Rat.mul_comm _ (dot x y), ← Rat.mul_assoc, Rat.mul_comm (dot x y)]
      have hlin : t * dot x y = (dot x y * dot x y) / normSq x := by
        unfold t; rw [Rat.div_def, Rat.div_def, Rat.mul_comm _ (dot x y), ← Rat.mul_assoc, Rat.mul_comm (dot x y)]
      rw [hsq, hlin]; grind
    rw [hsimp] at hnn
    have hmul : 0 ≤ (normSq y - (dot x y * dot x y) / normSq x) * normSq x :=
      Rat.mul_nonneg hnn (by grind)
    have hcancel : ((dot x y * dot x y) / normSq x) * normSq x = dot x y * dot x y := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hx
    grind

end ExactPrelude
