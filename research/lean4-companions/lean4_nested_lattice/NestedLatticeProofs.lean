/-
  NestedLatticeProofs.lean
  =============================
  Pure-Kernel Lean 4.36.0 (Zero Mathlib, Zero `native_decide`, Zero `sorry`, Zero custom axioms)
  Formalization of Theorem #3:
    Finite-Dimensional Nested-Lattice Successive Refinability Obstruction
    (`m * Lambda subset Lambda`, rational homotheties `alpha * Lambda`, and ALL rational
    linear `sqrt(2)`-similarities `T(Lambda) subset Lambda` on `D_4` and `E_8`)
    vs. Exact Shifted Rep-Tiling of `2 * Z^d subset Z^d`.

  EXPLICIT FORMALIZATION SCOPE & EXTERNAL INPUTS:
  - Ambient vector space: `Vec d := Fin d → Rat` (`Q^d`), finite tile lists `C : List (Vec d)`.
  - Pure-Lean unconditional results (ZERO external constants):
      * Exact algebraic indices `[D_4 : phi4(D_4)] = 4` and `[E_8 : phi8(E_8)] = 16`.
      * Explicit strict interior Voronoi-spill witness `phi8_E8_strict_spill_witness` (at `s = 0`).
      * Exact shifted Voronoi rep-tiling + pairwise interior disjointness of `2*Z^d subset Z^d`.
      * Exact covering radii `R(D_4)^2 <= 1`, `R(E_8)^2 <= 1` and min norms `lambda_1^2 >= 2`.
      * SHARP discrete variance lower bounds:
          - `d4_4pt_variance_ge_three_fourths`: `Var(C) >= 3/4` for EVERY 4 distinct pts in `D_4` (attained by `d4CosetRep`).
          - `e8_16pt_variance_ge_one`: `Var(C) >= 1` for EVERY 16 distinct pts in `E_8` (attained by `e8CosetRep`).
      * Universal non-rep-tile obstructions on `Q^d`:
          - `D4_any_sqrt2_sim_not_voronoi_reptile` & `E8_any_sqrt2_sim_not_voronoi_reptile`:
            for EVERY invertible rational linear `sqrt(2)`-similarity `T` preserving `D_4` (resp. `E_8`),
            EVERY rational shift `s`, and EVERY nonempty finite `C : List Vec` (NO lattice-alignment precondition!).
          - `D4_scaled_not_voronoi_reptile` & `E8_scaled_not_voronoi_reptile`:
            for EVERY rational `alpha > 1` (including ALL integers `m >= 2`), EVERY rational shift `s`,
            and EVERY nonempty finite lattice-aligned `C` (`r1 - r2 in L`, e.g. `C subset a + L`).
  - External classical constants (NOT Lebesgue-integrated inside pure-`Init` Lean):
      * `sigmaVorSq_D4 := 13 / 30` and `sigmaVorSq_E8 := 929 / 1620` are the classical Conway-Sloane (1982)
        continuous Voronoi second moments (`G(Z^d) = 1/12`).
      * Theorems referencing `sigmaVorSq_D4`/`sigmaVorSq_E8` (`phi4_D4_sharp_excess_mse`,
        `phi8_E8_sharp_excess_mse`, `phi8_E8_excess_mse`) compose our pure-Lean discrete variance bounds
        with exact rational arithmetic under the classical high-rate uniform Fine-First parallel-axis identity.
  - Explicitly outside Lean scope: irrational shifts/scales in `R^d \ Q^d`, non-lattice-aligned tilings of
    `alpha * V(D_4)`/`alpha * V(E_8)`, non-`sqrt(2)` orthogonal similarities, and non-lattice/companded/dithered codecs.
-/

import Init.Data.Rat.Lemmas

namespace NestedLatticeObstruction

-- ============================================================================
-- 0. Core Rational Vector & Lattice Definitions
-- ============================================================================

abbrev Vec (d : Nat) := Fin d → Rat
abbrev Vec4 := Vec 4
abbrev Vec8 := Vec 8

/-- Exact sum over `Fin n` in `Rat`. -/
def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def vadd {d : Nat} (x y : Vec d) : Vec d := fun i => x i + y i
def vsub {d : Nat} (x y : Vec d) : Vec d := fun i => x i - y i
def vsmul {d : Nat} (c : Rat) (x : Vec d) : Vec d := fun i => c * x i
def vzero (d : Nat) : Vec d := fun _ => 0

def dot {d : Nat} (x y : Vec d) : Rat := sumFin (fun i => x i * y i)
def normSq {d : Nat} (x : Vec d) : Rat := dot x x
def distSq {d : Nat} (x y : Vec d) : Rat := normSq (vsub x y)

/-- Mean (centroid) of an `M`-point subset `C : Fin M → Vec d`. -/
def centroid {M d : Nat} (C : Fin M → Vec d) : Vec d :=
  fun j => sumFin (fun i => C i j) / (M : Rat)

/-- Population variance `(1/M) * sum_{i=0}^{M-1} ||C i - centroid C||^2`. -/
def variance {M d : Nat} (C : Fin M → Vec d) : Rat :=
  sumFin (fun i => distSq (C i) (centroid C)) / (M : Rat)

/-- Closed Voronoi cell `V(L)` centered at `0`. -/
def VoronoiCell {d : Nat} (L : Vec d → Prop) (x : Vec d) : Prop :=
  ∀ v : Vec d, L v → normSq x ≤ distSq x v

/-- Open (strict interior) Voronoi cell `int(V(L))` centered at `0`. -/
def StrictVoronoiCell {d : Nat} (L : Vec d → Prop) (x : Vec d) : Prop :=
  ∀ v : Vec d, L v → v ≠ vzero d → normSq x < distSq x v

/-- Integer lattice `Z^d`. -/
def InZ (d : Nat) (x : Vec d) : Prop :=
  ∀ i : Fin d, ∃ z : Int, x i = (z : Rat)

/-- Scaled lattice `alpha * L`. -/
def InScaled {d : Nat} (α : Rat) (L : Vec d → Prop) (y : Vec d) : Prop :=
  ∃ x : Vec d, L x ∧ vsmul α x = y

/-- `D_4 = {z in Z^4 : sum z_i even}`. -/
def InD4 (x : Vec4) : Prop :=
  ∃ z : Fin 4 → Int, (∀ i, x i = (z i : Rat)) ∧
    (z 0 + z 1 + z 2 + z 3) % 2 = 0

/-- `D_8 = {z in Z^8 : sum z_i even}`. -/
def InD8 (x : Vec8) : Prop :=
  ∃ z : Fin 8 → Int, (∀ i, x i = (z i : Rat)) ∧
    (z 0 + z 1 + z 2 + z 3 + z 4 + z 5 + z 6 + z 7) % 2 = 0

/-- Conway-Sloane `E_8 = D_8 U (D_8 + (1/2) * 1)`. -/
def InE8 (x : Vec8) : Prop :=
  InD8 x ∨ InD8 (fun i => x i - (1 : Rat) / 2)

/-- Helper constructors for `Vec4` and `Vec8` (polymorphic so usable for both `Rat` and `Int`). -/
def tuple4 {α : Type} (a0 a1 a2 a3 : α) (i : Fin 4) : α :=
  match i.val with
  | 0 => a0 | 1 => a1 | 2 => a2 | _ => a3

def tuple8 {α : Type} (a0 a1 a2 a3 a4 a5 a6 a7 : α) (i : Fin 8) : α :=
  match i.val with
  | 0 => a0 | 1 => a1 | 2 => a2 | 3 => a3
  | 4 => a4 | 5 => a5 | 6 => a6 | _ => a7

@[simp] theorem tuple4_0 {α} (a0 a1 a2 a3 : α) : tuple4 a0 a1 a2 a3 0 = a0 := rfl
@[simp] theorem tuple4_1 {α} (a0 a1 a2 a3 : α) : tuple4 a0 a1 a2 a3 1 = a1 := rfl
@[simp] theorem tuple4_2 {α} (a0 a1 a2 a3 : α) : tuple4 a0 a1 a2 a3 2 = a2 := rfl
@[simp] theorem tuple4_3 {α} (a0 a1 a2 a3 : α) : tuple4 a0 a1 a2 a3 3 = a3 := rfl

@[simp] theorem tuple8_0 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 0 = a0 := rfl
@[simp] theorem tuple8_1 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 1 = a1 := rfl
@[simp] theorem tuple8_2 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 2 = a2 := rfl
@[simp] theorem tuple8_3 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 3 = a3 := rfl
@[simp] theorem tuple8_4 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 4 = a4 := rfl
@[simp] theorem tuple8_5 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 5 = a5 := rfl
@[simp] theorem tuple8_6 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 6 = a6 := rfl
@[simp] theorem tuple8_7 {α} (a0 a1 a2 a3 a4 a5 a6 a7 : α) : tuple8 a0 a1 a2 a3 a4 a5 a6 a7 7 = a7 := rfl

/-- Block-diagonal `sqrt(2)`-similarity `phi4 = diag([[1,-1],[1,1]], [[1,-1],[1,1]])`. -/
def phi4 (x : Vec4) : Vec4 :=
  tuple4 (x 0 - x 1) (x 0 + x 1) (x 2 - x 3) (x 2 + x 3)

/-- Inverse-scaled transpose `(1/2) * phi4^T`. -/
def phi4Inv (x : Vec4) : Vec4 :=
  tuple4 ((x 0 + x 1) / 2) ((-x 0 + x 1) / 2) ((x 2 + x 3) / 2) ((-x 2 + x 3) / 2)

/-- Block-diagonal `sqrt(2)`-similarity `phi8 = diag(R_2, R_2, R_2, R_2)`. -/
def phi8 (x : Vec8) : Vec8 :=
  tuple8 (x 0 - x 1) (x 0 + x 1) (x 2 - x 3) (x 2 + x 3)
         (x 4 - x 5) (x 4 + x 5) (x 6 - x 7) (x 6 + x 7)

/-- Inverse-scaled transpose `(1/2) * phi8^T`. -/
def phi8Inv (x : Vec8) : Vec8 :=
  tuple8 ((x 0 + x 1) / 2) ((-x 0 + x 1) / 2) ((x 2 + x 3) / 2) ((-x 2 + x 3) / 2)
         ((x 4 + x 5) / 2) ((-x 4 + x 5) / 2) ((x 6 + x 7) / 2) ((-x 6 + x 7) / 2)

def InPhi4D4 (y : Vec4) : Prop := ∃ x : Vec4, InD4 x ∧ phi4 x = y
def InPhi8E8 (y : Vec8) : Prop := ∃ x : Vec8, InE8 x ∧ phi8 x = y

-- Pure-Init `Fin` eliminators & `Rat` arithmetic helpers
private theorem fin4_forall {P : Fin 4 → Prop}
    (h0 : P 0) (h1 : P 1) (h2 : P 2) (h3 : P 3) : ∀ i : Fin 4, P i := by
  intro ⟨k, hk⟩
  match k, hk with
  | 0, _ => exact h0 | 1, _ => exact h1 | 2, _ => exact h2 | 3, _ => exact h3

private theorem fin8_forall {P : Fin 8 → Prop}
    (h0 : P 0) (h1 : P 1) (h2 : P 2) (h3 : P 3)
    (h4 : P 4) (h5 : P 5) (h6 : P 6) (h7 : P 7) : ∀ i : Fin 8, P i := by
  intro ⟨k, hk⟩
  match k, hk with
  | 0, _ => exact h0 | 1, _ => exact h1 | 2, _ => exact h2 | 3, _ => exact h3
  | 4, _ => exact h4 | 5, _ => exact h5 | 6, _ => exact h6 | 7, _ => exact h7

private theorem rat_div_two_eq (a b : Rat) (h : 2 * b = a) : a / 2 = b := by
  have h2 : (2 : Rat) ≠ 0 := by decide
  rw [← h, Rat.mul_comm, Rat.mul_div_cancel (hb := h2)]

private theorem rat_eq_of_div_two (a b : Rat) (h : a / 2 = b) : a = 2 * b := by
  have h2 : (2 : Rat) ≠ 0 := by decide
  rw [← h, Rat.mul_comm, Rat.div_mul_cancel (hb := h2)]

private theorem int_eq_of_rat_div_two (a b : Int) (h : (a : Rat) / 2 = (b : Rat)) : a = 2 * b := by
  have h1 := rat_eq_of_div_two (a : Rat) (b : Rat) h
  have h2 : ((a : Int) : Rat) = ((2 * b : Int) : Rat) := by
    rw [Rat.intCast_mul]; exact h1
  exact Rat.intCast_inj.mp h2

private theorem rat_div_two_of_int_eq (a b : Int) (h : 2 * b = a) : (a : Rat) / 2 = (b : Rat) := by
  apply rat_div_two_eq
  have h1 : ((2 * b : Int) : Rat) = (a : Rat) := congrArg (fun k : Int => (k : Rat)) h
  rw [Rat.intCast_mul] at h1
  exact h1

-- Basic `sumFin` algebraic lemmas
theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => simp [sumFin]; grind
  | succ k ih => simp only [sumFin, ih]; grind

theorem sumFin_sub {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  induction n with
  | zero => simp [sumFin]; grind
  | succ k ih => simp only [sumFin, ih]; grind

theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih => simp only [sumFin, ih]; grind

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih => simp only [sumFin, ih]; grind

theorem sumFin_const {n : Nat} (c : Rat) :
    sumFin (fun _ : Fin n => c) = (n : Rat) * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin, ih]
    have hnat : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by simp [Rat.natCast_add]
    rw [hnat]; grind

theorem sumFin_zero {n : Nat} : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  rw [sumFin_const]; grind

theorem sumFin_nonneg {n : Nat} (f : Fin n → Rat) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    have h1 := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf (Fin.last k)
    grind

theorem sumFin_le_sumFin {n : Nat} (f g : Fin n → Rat) (h : ∀ i, f i ≤ g i) :
    sumFin f ≤ sumFin g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last k)
    grind

theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero => simp only [sumFin]; rw [sumFin_zero]
  | succ k ih => simp only [sumFin, ih, sumFin_add]

theorem sumFin_single {n : Nat} (idx : Fin n) (f : Fin n → Rat)
    (hf : ∀ j : Fin n, j ≠ idx → f j = 0) :
    sumFin f = f idx := by
  induction n with
  | zero => exact Fin.elim0 idx
  | succ k ih =>
    simp only [sumFin]
    by_cases hlast : idx = Fin.last k
    · subst hlast
      have h0 : (fun j : Fin k => f j.castSucc) = (fun _ => 0) := by
        funext j
        apply hf j.castSucc
        intro heq
        have hv := congrArg Fin.val heq
        simp [Fin.castSucc, Fin.last] at hv
        omega
      rw [h0, sumFin_zero]; grind
    · have hi' : idx.val < k := by
        have := idx.isLt
        have hne : idx.val ≠ k := fun heq => hlast (Fin.ext heq)
        omega
      let idx' : Fin k := ⟨idx.val, hi'⟩
      have hic : idx'.castSucc = idx := Fin.ext rfl
      have hlast0 : f (Fin.last k) = 0 := hf (Fin.last k) (fun heq => hlast heq.symm)
      rw [hlast0]
      have hrec := ih idx' (fun j => f j.castSucc) (fun j hj => hf j.castSucc (by
        intro heq; apply hj; apply Fin.ext
        have hv := congrArg Fin.val heq
        simp [Fin.castSucc] at hv
        exact hv))
      rw [hrec, hic]; grind

theorem sumFin4 (f : Fin 4 → Rat) :
    sumFin f = f 0 + f 1 + f 2 + f 3 := by
  simp [sumFin]; grind

theorem sumFin8 (f : Fin 8 → Rat) :
    sumFin f = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 := by
  simp [sumFin]; grind

theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -a := by grind
    have := Rat.mul_nonneg hneg hneg
    grind

theorem normSq_nonneg {d : Nat} (x : Vec d) : 0 ≤ normSq x := by
  unfold normSq dot
  exact sumFin_nonneg _ (fun i => rat_sq_nonneg (x i))

theorem distSq_expand {d : Nat} (x y : Vec d) :
    distSq x y = normSq x - 2 * dot x y + normSq y := by
  unfold distSq normSq dot vsub
  have h : (fun i : Fin d => (x i - y i) * (x i - y i)) =
      (fun i => (x i * x i - 2 * (x i * y i)) + y i * y i) := by
    funext i; grind
  rw [h, sumFin_add, sumFin_sub, sumFin_mul_left]

-- ============================================================================
-- PART 1: Exact sqrt(2)-Similarity Sublattices & Coset Indices (D_4 and E_8)
-- ============================================================================

theorem phi4_left_inv (x : Vec4) : phi4 (phi4Inv x) = x := by
  funext i
  exact fin4_forall (P := fun j => phi4 (phi4Inv x) j = x j)
    (by simp [phi4, phi4Inv]; grind) (by simp [phi4, phi4Inv]; grind)
    (by simp [phi4, phi4Inv]; grind) (by simp [phi4, phi4Inv]; grind) i

theorem phi4_right_inv (x : Vec4) : phi4Inv (phi4 x) = x := by
  funext i
  exact fin4_forall (P := fun j => phi4Inv (phi4 x) j = x j)
    (by simp [phi4, phi4Inv]; grind) (by simp [phi4, phi4Inv]; grind)
    (by simp [phi4, phi4Inv]; grind) (by simp [phi4, phi4Inv]; grind) i

theorem phi4_dot (x y : Vec4) : dot (phi4 x) (phi4 y) = 2 * dot x y := by
  unfold dot
  rw [sumFin4, sumFin4]
  simp [phi4]
  grind

theorem phi4_normSq (x : Vec4) : normSq (phi4 x) = 2 * normSq x :=
  phi4_dot x x

theorem phi4_sub (x y : Vec4) : phi4 (vsub x y) = vsub (phi4 x) (phi4 y) := by
  funext i
  exact fin4_forall (P := fun j => phi4 (vsub x y) j = vsub (phi4 x) (phi4 y) j)
    (by simp [phi4, vsub]; grind) (by simp [phi4, vsub]; grind)
    (by simp [phi4, vsub]; grind) (by simp [phi4, vsub]; grind) i

theorem phi4_preserves_D4 (x : Vec4) (hx : InD4 x) : InD4 (phi4 x) := by
  rcases hx with ⟨z, hz, hpar⟩
  refine ⟨tuple4 (z 0 - z 1) (z 0 + z 1) (z 2 - z 3) (z 2 + z 3), ?_, ?_⟩
  · exact fin4_forall (by simp [phi4, hz]) (by simp [phi4, hz])
                      (by simp [phi4, hz]) (by simp [phi4, hz])
  · simp; omega

theorem two_D4_subset_phi4_D4 (y : Vec4) (hy : InScaled 2 InD4 y) : InPhi4D4 y := by
  rcases hy with ⟨x, ⟨z, hz, hpar⟩, rfl⟩
  refine ⟨tuple4 (x 0 + x 1) (-x 0 + x 1) (x 2 + x 3) (-x 2 + x 3), ?_, ?_⟩
  · refine ⟨tuple4 (z 0 + z 1) (-z 0 + z 1) (z 2 + z 3) (-z 2 + z 3), ?_, ?_⟩
    · exact fin4_forall (by simp [hz]) (by simp [hz]) (by simp [hz]) (by simp [hz])
    · simp; omega
  · funext i
    exact fin4_forall
      (P := fun j => phi4 (tuple4 (x 0 + x 1) (-x 0 + x 1) (x 2 + x 3) (-x 2 + x 3)) j = vsmul 2 x j)
      (by simp [phi4, vsmul]; grind) (by simp [phi4, vsmul]; grind)
      (by simp [phi4, vsmul]; grind) (by simp [phi4, vsmul]; grind) i

theorem inPhi4D4_iff (y : Vec4) : InPhi4D4 y ↔ InD4 (phi4Inv y) := by
  constructor
  · rintro ⟨x, hx, rfl⟩; rwa [phi4_right_inv]
  · intro h; exact ⟨phi4Inv y, h, phi4_left_inv y⟩

private theorem inPhi4D4_of_int_iff (z : Fin 4 → Int) :
    InPhi4D4 (fun i => (z i : Rat)) ↔
      (z 0 % 2 = z 1 % 2 ∧ z 0 % 2 = z 2 % 2 ∧ z 0 % 2 = z 3 % 2) := by
  rw [inPhi4D4_iff]
  constructor
  · rintro ⟨u, hu, hpar⟩
    have e0 : z 0 + z 1 = 2 * u 0 := int_eq_of_rat_div_two _ _ (by have h := hu 0; simp [phi4Inv] at h; rw [Rat.intCast_add]; exact h)
    have e1 : -z 0 + z 1 = 2 * u 1 := int_eq_of_rat_div_two _ _ (by have h := hu 1; simp [phi4Inv] at h; rw [Rat.intCast_add, Rat.intCast_neg]; exact h)
    have e2 : z 2 + z 3 = 2 * u 2 := int_eq_of_rat_div_two _ _ (by have h := hu 2; simp [phi4Inv] at h; rw [Rat.intCast_add]; exact h)
    have e3 : -z 2 + z 3 = 2 * u 3 := int_eq_of_rat_div_two _ _ (by have h := hu 3; simp [phi4Inv] at h; rw [Rat.intCast_add, Rat.intCast_neg]; exact h)
    omega
  · rintro ⟨h01, h02, h03⟩
    refine ⟨tuple4 ((z 0 + z 1) / 2) ((-z 0 + z 1) / 2) ((z 2 + z 3) / 2) ((-z 2 + z 3) / 2), ?_, ?_⟩
    · exact fin4_forall
        (by simp [phi4Inv]; rw [← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
        (by simp [phi4Inv]; rw [← Rat.intCast_neg, ← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
        (by simp [phi4Inv]; rw [← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
        (by simp [phi4Inv]; rw [← Rat.intCast_neg, ← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
    · simp; omega

/-- Exact optimal regular-tetrahedron coset representatives of `D_4 / phi4(D_4)`. -/
def d4CosetRep (k : Fin 4) : Vec4 :=
  match k.val with
  | 0 => tuple4 0 0 0 0
  | 1 => tuple4 1 1 0 0
  | 2 => tuple4 1 0 1 0
  | _ => tuple4 0 1 1 0

private def d4CosetInt (k : Fin 4) : Fin 4 → Int :=
  match k.val with
  | 0 => tuple4 0 0 0 0
  | 1 => tuple4 1 1 0 0
  | 2 => tuple4 1 0 1 0
  | _ => tuple4 0 1 1 0

private theorem d4CosetRep_eq_int : ∀ (k i : Fin 4), d4CosetRep k i = (d4CosetInt k i : Rat) := by
  decide

private theorem d4CosetInt_par : ∀ k : Fin 4,
    (d4CosetInt k 0 + d4CosetInt k 1 + d4CosetInt k 2 + d4CosetInt k 3) % 2 = 0 := by
  decide

private theorem d4CosetInt_distinct : ∀ j k : Fin 4, j ≠ k →
    ¬ ((d4CosetInt j 0 - d4CosetInt k 0) % 2 = (d4CosetInt j 1 - d4CosetInt k 1) % 2 ∧
       (d4CosetInt j 0 - d4CosetInt k 0) % 2 = (d4CosetInt j 2 - d4CosetInt k 2) % 2 ∧
       (d4CosetInt j 0 - d4CosetInt k 0) % 2 = (d4CosetInt j 3 - d4CosetInt k 3) % 2) := by
  decide

/-- Exact index `[D_4 : phi4(D_4)] = 4` (+0.5 bpw): complete, irredundant coset bijection. -/
theorem phi4_D4_coset_index_eq_4 :
    (∀ k : Fin 4, InD4 (d4CosetRep k)) ∧
    (∀ j k : Fin 4, j ≠ k → ¬ InPhi4D4 (vsub (d4CosetRep j) (d4CosetRep k))) ∧
    (∀ x : Vec4, InD4 x → ∃ k : Fin 4, InPhi4D4 (vsub x (d4CosetRep k))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k
    exact ⟨d4CosetInt k, fun i => d4CosetRep_eq_int k i, d4CosetInt_par k⟩
  · intro j k hne hmem
    have hfun : vsub (d4CosetRep j) (d4CosetRep k) =
        fun i => ((d4CosetInt j i - d4CosetInt k i : Int) : Rat) := by
      funext i; simp [vsub, d4CosetRep_eq_int]
    rw [hfun, inPhi4D4_of_int_iff] at hmem
    exact d4CosetInt_distinct j k hne hmem
  · intro x ⟨z, hz, hpar⟩
    by_cases h0 : z 0 % 2 = z 3 % 2
    · by_cases h1 : z 1 % 2 = z 3 % 2
      · refine ⟨0, ?_⟩
        have hfun : vsub x (d4CosetRep 0) = fun i => ((z i - d4CosetInt 0 i : Int) : Rat) := by
          funext i; simp [vsub, hz, d4CosetRep_eq_int]
        rw [hfun, inPhi4D4_of_int_iff]; simp [d4CosetInt]; omega
      · refine ⟨3, ?_⟩
        have hfun : vsub x (d4CosetRep 3) = fun i => ((z i - d4CosetInt 3 i : Int) : Rat) := by
          funext i; simp [vsub, hz, d4CosetRep_eq_int]
        rw [hfun, inPhi4D4_of_int_iff]; simp [d4CosetInt]; omega
    · by_cases h1 : z 1 % 2 = z 3 % 2
      · refine ⟨2, ?_⟩
        have hfun : vsub x (d4CosetRep 2) = fun i => ((z i - d4CosetInt 2 i : Int) : Rat) := by
          funext i; simp [vsub, hz, d4CosetRep_eq_int]
        rw [hfun, inPhi4D4_of_int_iff]; simp [d4CosetInt]; omega
      · refine ⟨1, ?_⟩
        have hfun : vsub x (d4CosetRep 1) = fun i => ((z i - d4CosetInt 1 i : Int) : Rat) := by
          funext i; simp [vsub, hz, d4CosetRep_eq_int]
        rw [hfun, inPhi4D4_of_int_iff]; simp [d4CosetInt]; omega

-- Now E_8: phi8 similarity, preservation, 2-step tower, and index-16 bijection!

theorem phi8_left_inv (x : Vec8) : phi8 (phi8Inv x) = x := by
  funext i
  exact fin8_forall (P := fun j => phi8 (phi8Inv x) j = x j)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind) i

theorem phi8_right_inv (x : Vec8) : phi8Inv (phi8 x) = x := by
  funext i
  exact fin8_forall (P := fun j => phi8Inv (phi8 x) j = x j)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind)
    (by simp [phi8, phi8Inv]; grind) (by simp [phi8, phi8Inv]; grind) i

theorem phi8_dot (x y : Vec8) : dot (phi8 x) (phi8 y) = 2 * dot x y := by
  unfold dot
  rw [sumFin8, sumFin8]
  simp [phi8]
  grind

theorem phi8_normSq (x : Vec8) : normSq (phi8 x) = 2 * normSq x :=
  phi8_dot x x

theorem phi8_sub (x y : Vec8) : phi8 (vsub x y) = vsub (phi8 x) (phi8 y) := by
  funext i
  exact fin8_forall (P := fun j => phi8 (vsub x y) j = vsub (phi8 x) (phi8 y) j)
    (by simp [phi8, vsub]; grind) (by simp [phi8, vsub]; grind)
    (by simp [phi8, vsub]; grind) (by simp [phi8, vsub]; grind)
    (by simp [phi8, vsub]; grind) (by simp [phi8, vsub]; grind)
    (by simp [phi8, vsub]; grind) (by simp [phi8, vsub]; grind) i

theorem phi8_maps_E8_into_D8 (x : Vec8) (hx : InE8 x) : InD8 (phi8 x) := by
  rcases hx with ⟨z, hz, hpar⟩ | ⟨z, hz, hpar⟩
  · refine ⟨tuple8 (z 0 - z 1) (z 0 + z 1) (z 2 - z 3) (z 2 + z 3)
                   (z 4 - z 5) (z 4 + z 5) (z 6 - z 7) (z 6 + z 7), ?_, ?_⟩
    · exact fin8_forall (by simp [phi8, hz]) (by simp [phi8, hz]) (by simp [phi8, hz]) (by simp [phi8, hz])
                        (by simp [phi8, hz]) (by simp [phi8, hz]) (by simp [phi8, hz]) (by simp [phi8, hz])
    · simp; omega
  · have hx' : ∀ i : Fin 8, x i = (z i : Rat) + (1 : Rat) / 2 := by
      intro i; have := hz i; grind
    refine ⟨tuple8 (z 0 - z 1) (z 0 + z 1 + 1) (z 2 - z 3) (z 2 + z 3 + 1)
                   (z 4 - z 5) (z 4 + z 5 + 1) (z 6 - z 7) (z 6 + z 7 + 1), ?_, ?_⟩
    · exact fin8_forall
        (by simp [phi8, hx']; grind) (by simp [phi8, hx']; grind)
        (by simp [phi8, hx']; grind) (by simp [phi8, hx']; grind)
        (by simp [phi8, hx']; grind) (by simp [phi8, hx']; grind)
        (by simp [phi8, hx']; grind) (by simp [phi8, hx']; grind)
    · simp; omega

theorem phi8_preserves_E8 (x : Vec8) (hx : InE8 x) : InE8 (phi8 x) :=
  Or.inl (phi8_maps_E8_into_D8 x hx)

theorem two_E8_subset_phi8_E8 (y : Vec8) (hy : InScaled 2 InE8 y) : InPhi8E8 y := by
  rcases hy with ⟨x, hx, rfl⟩
  refine ⟨tuple8 (x 0 + x 1) (-x 0 + x 1) (x 2 + x 3) (-x 2 + x 3)
                 (x 4 + x 5) (-x 4 + x 5) (x 6 + x 7) (-x 6 + x 7), ?_, ?_⟩
  · rcases hx with ⟨z, hz, hpar⟩ | ⟨z, hz, hpar⟩
    · left
      refine ⟨tuple8 (z 0 + z 1) (-z 0 + z 1) (z 2 + z 3) (-z 2 + z 3)
                     (z 4 + z 5) (-z 4 + z 5) (z 6 + z 7) (-z 6 + z 7), ?_, ?_⟩
      · exact fin8_forall (by simp [hz]) (by simp [hz]) (by simp [hz]) (by simp [hz])
                          (by simp [hz]) (by simp [hz]) (by simp [hz]) (by simp [hz])
      · simp; omega
    · have hx' : ∀ i : Fin 8, x i = (z i : Rat) + (1 : Rat) / 2 := by
        intro i; have := hz i; grind
      left
      refine ⟨tuple8 (z 0 + z 1 + 1) (-z 0 + z 1) (z 2 + z 3 + 1) (-z 2 + z 3)
                     (z 4 + z 5 + 1) (-z 4 + z 5) (z 6 + z 7 + 1) (-z 6 + z 7), ?_, ?_⟩
      · exact fin8_forall
          (by simp [hx']; grind) (by simp [hx']; grind) (by simp [hx']; grind) (by simp [hx']; grind)
          (by simp [hx']; grind) (by simp [hx']; grind) (by simp [hx']; grind) (by simp [hx']; grind)
      · simp; omega
  · funext i
    exact fin8_forall
      (P := fun j => phi8 (tuple8 (x 0 + x 1) (-x 0 + x 1) (x 2 + x 3) (-x 2 + x 3)
                                  (x 4 + x 5) (-x 4 + x 5) (x 6 + x 7) (-x 6 + x 7)) j = vsmul 2 x j)
      (by simp [phi8, vsmul]; grind) (by simp [phi8, vsmul]; grind)
      (by simp [phi8, vsmul]; grind) (by simp [phi8, vsmul]; grind)
      (by simp [phi8, vsmul]; grind) (by simp [phi8, vsmul]; grind)
      (by simp [phi8, vsmul]; grind) (by simp [phi8, vsmul]; grind) i

theorem inPhi8E8_iff (y : Vec8) : InPhi8E8 y ↔ InE8 (phi8Inv y) := by
  constructor
  · rintro ⟨x, hx, rfl⟩; rwa [phi8_right_inv]
  · intro h; exact ⟨phi8Inv y, h, phi8_left_inv y⟩

private theorem inPhi8E8_of_D8_iff (z : Fin 8 → Int)
    (hpar : (z 0 + z 1 + z 2 + z 3 + z 4 + z 5 + z 6 + z 7) % 2 = 0) :
    InPhi8E8 (fun i => (z i : Rat)) ↔
      (z 0 + z 1) % 2 = (z 2 + z 3) % 2 ∧
      (z 0 + z 1) % 2 = (z 4 + z 5) % 2 ∧
      (z 1 + z 3 + z 5 + z 7) % 2 = 0 := by
  rw [inPhi8E8_iff]
  constructor
  · rintro (⟨u, hu, hup⟩ | ⟨u, hu, hup⟩)
    · have e0 : z 0 + z 1 = 2 * u 0 := int_eq_of_rat_div_two _ _ (by have h := hu 0; simp [phi8Inv] at h; rw [Rat.intCast_add]; exact h)
      have e1 : -z 0 + z 1 = 2 * u 1 := int_eq_of_rat_div_two _ _ (by have h := hu 1; simp [phi8Inv] at h; rw [Rat.intCast_add, Rat.intCast_neg]; exact h)
      have e2 : z 2 + z 3 = 2 * u 2 := int_eq_of_rat_div_two _ _ (by have h := hu 2; simp [phi8Inv] at h; rw [Rat.intCast_add]; exact h)
      have e3 : -z 2 + z 3 = 2 * u 3 := int_eq_of_rat_div_two _ _ (by have h := hu 3; simp [phi8Inv] at h; rw [Rat.intCast_add, Rat.intCast_neg]; exact h)
      have e4 : z 4 + z 5 = 2 * u 4 := int_eq_of_rat_div_two _ _ (by have h := hu 4; simp [phi8Inv] at h; rw [Rat.intCast_add]; exact h)
      have e5 : -z 4 + z 5 = 2 * u 5 := int_eq_of_rat_div_two _ _ (by have h := hu 5; simp [phi8Inv] at h; rw [Rat.intCast_add, Rat.intCast_neg]; exact h)
      have e6 : z 6 + z 7 = 2 * u 6 := int_eq_of_rat_div_two _ _ (by have h := hu 6; simp [phi8Inv] at h; rw [Rat.intCast_add]; exact h)
      have e7 : -z 6 + z 7 = 2 * u 7 := int_eq_of_rat_div_two _ _ (by have h := hu 7; simp [phi8Inv] at h; rw [Rat.intCast_add, Rat.intCast_neg]; exact h)
      omega
    · have e0 : z 0 + z 1 - 1 = 2 * u 0 := int_eq_of_rat_div_two _ _ (by have h := hu 0; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add]; grind)
      have e1 : -z 0 + z 1 - 1 = 2 * u 1 := int_eq_of_rat_div_two _ _ (by have h := hu 1; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg]; grind)
      have e2 : z 2 + z 3 - 1 = 2 * u 2 := int_eq_of_rat_div_two _ _ (by have h := hu 2; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add]; grind)
      have e3 : -z 2 + z 3 - 1 = 2 * u 3 := int_eq_of_rat_div_two _ _ (by have h := hu 3; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg]; grind)
      have e4 : z 4 + z 5 - 1 = 2 * u 4 := int_eq_of_rat_div_two _ _ (by have h := hu 4; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add]; grind)
      have e5 : -z 4 + z 5 - 1 = 2 * u 5 := int_eq_of_rat_div_two _ _ (by have h := hu 5; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg]; grind)
      have e6 : z 6 + z 7 - 1 = 2 * u 6 := int_eq_of_rat_div_two _ _ (by have h := hu 6; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add]; grind)
      have e7 : -z 6 + z 7 - 1 = 2 * u 7 := int_eq_of_rat_div_two _ _ (by have h := hu 7; simp [phi8Inv] at h; rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg]; grind)
      omega
  · rintro ⟨h1, h2, h3⟩
    by_cases hp : (z 0 + z 1) % 2 = 0
    · left
      refine ⟨tuple8 ((z 0 + z 1) / 2) ((-z 0 + z 1) / 2) ((z 2 + z 3) / 2) ((-z 2 + z 3) / 2)
                     ((z 4 + z 5) / 2) ((-z 4 + z 5) / 2) ((z 6 + z 7) / 2) ((-z 6 + z 7) / 2), ?_, ?_⟩
      · exact fin8_forall
          (by simp [phi8Inv]; rw [← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_neg, ← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_neg, ← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_neg, ← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
          (by simp [phi8Inv]; rw [← Rat.intCast_neg, ← Rat.intCast_add]; exact rat_div_two_of_int_eq _ _ (by omega))
      · simp only [tuple8_0, tuple8_1, tuple8_2, tuple8_3, tuple8_4, tuple8_5, tuple8_6, tuple8_7]
        have d0 : 2 * ((z 0 + z 1) / 2) = z 0 + z 1 := by omega
        have d1 : 2 * ((-z 0 + z 1) / 2) = -z 0 + z 1 := by omega
        have d2 : 2 * ((z 2 + z 3) / 2) = z 2 + z 3 := by omega
        have d3 : 2 * ((-z 2 + z 3) / 2) = -z 2 + z 3 := by omega
        have d4 : 2 * ((z 4 + z 5) / 2) = z 4 + z 5 := by omega
        have d5 : 2 * ((-z 4 + z 5) / 2) = -z 4 + z 5 := by omega
        have d6 : 2 * ((z 6 + z 7) / 2) = z 6 + z 7 := by omega
        have d7 : 2 * ((-z 6 + z 7) / 2) = -z 6 + z 7 := by omega
        omega
    · right
      refine ⟨tuple8 ((z 0 + z 1 - 1) / 2) ((-z 0 + z 1 - 1) / 2) ((z 2 + z 3 - 1) / 2) ((-z 2 + z 3 - 1) / 2)
                     ((z 4 + z 5 - 1) / 2) ((-z 4 + z 5 - 1) / 2) ((z 6 + z 7 - 1) / 2) ((-z 6 + z 7 - 1) / 2), ?_, ?_⟩
      · exact fin8_forall
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (z 0 + z 1 - 1) ((z 0 + z 1 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (-z 0 + z 1 - 1) ((-z 0 + z 1 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (z 2 + z 3 - 1) ((z 2 + z 3 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (-z 2 + z 3 - 1) ((-z 2 + z 3 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (z 4 + z 5 - 1) ((z 4 + z 5 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (-z 4 + z 5 - 1) ((-z 4 + z 5 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (z 6 + z 7 - 1) ((z 6 + z 7 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add] at h; grind)
          (by simp [phi8Inv]; have h := rat_div_two_of_int_eq (-z 6 + z 7 - 1) ((-z 6 + z 7 - 1) / 2) (by omega); rw [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_neg] at h; grind)
      · simp only [tuple8_0, tuple8_1, tuple8_2, tuple8_3, tuple8_4, tuple8_5, tuple8_6, tuple8_7]
        have d0 : 2 * ((z 0 + z 1 - 1) / 2) = z 0 + z 1 - 1 := by omega
        have d1 : 2 * ((-z 0 + z 1 - 1) / 2) = -z 0 + z 1 - 1 := by omega
        have d2 : 2 * ((z 2 + z 3 - 1) / 2) = z 2 + z 3 - 1 := by omega
        have d3 : 2 * ((-z 2 + z 3 - 1) / 2) = -z 2 + z 3 - 1 := by omega
        have d4 : 2 * ((z 4 + z 5 - 1) / 2) = z 4 + z 5 - 1 := by omega
        have d5 : 2 * ((-z 4 + z 5 - 1) / 2) = -z 4 + z 5 - 1 := by omega
        have d6 : 2 * ((z 6 + z 7 - 1) / 2) = z 6 + z 7 - 1 := by omega
        have d7 : 2 * ((-z 6 + z 7 - 1) / 2) = -z 6 + z 7 - 1 := by omega
        omega

private theorem not_inPhi8E8_of_half (z : Fin 8 → Int) :
    ¬ InPhi8E8 (fun i => (z i : Rat) + (1 : Rat) / 2) := by
  rintro ⟨x, hx, heq⟩
  have hd8 := phi8_maps_E8_into_D8 x hx
  rw [heq] at hd8
  rcases hd8 with ⟨u, hu, _⟩
  have h0 := hu 0
  have h1 : (2 * z 0 + 1 : Int) = 2 * u 0 := by
    have hr : ((2 * z 0 + 1 : Int) : Rat) = ((2 * u 0 : Int) : Rat) := by
      rw [Rat.intCast_add, Rat.intCast_mul, Rat.intCast_mul]; grind
    exact Rat.intCast_inj.mp hr
  omega

private def e8Coset2Int (k : Fin 16) : Fin 8 → Int :=
  match k.val with
  | 0  => tuple8  0  0  0  0  0  0  0  0
  | 1  => tuple8 (-2) (-2) 0 0 0 0 0 0
  | 2  => tuple8 (-2) 0 (-2) 0 0 0 0 0
  | 3  => tuple8 (-2) 0 0 2 0 0 0 0
  | 4  => tuple8 (-2) 0 0 0 2 0 0 0
  | 5  => tuple8 (-2) 0 0 0 0 (-2) 0 0
  | 6  => tuple8 (-2) 0 0 0 0 0 2 0
  | 7  => tuple8 (-2) 0 0 0 0 0 0 (-2)
  | 8  => tuple8 (-1) 1 (-1) 1 1 (-1) 1 (-1)
  | 9  => tuple8 (-3) (-1) (-1) 1 1 (-1) 1 (-1)
  | 10 => tuple8 (-1) (-1) (-1) (-1) 1 (-1) 1 (-1)
  | 11 => tuple8 (-1) (-1) 1 1 1 (-1) 1 (-1)
  | 12 => tuple8 (-1) (-1) (-1) 1 1 1 1 (-1)
  | 13 => tuple8 (-1) (-1) (-1) 1 (-1) (-1) 1 (-1)
  | 14 => tuple8 (-1) (-1) (-1) 1 1 (-1) 1 1
  | _  => tuple8 (-1) (-1) (-1) 1 1 (-1) (-1) (-1)

/-- The 16 optimal deep-hole cross-polytope coset representatives of `E_8 / phi8(E_8)`. -/
def e8CosetRep (k : Fin 16) : Vec8 := fun i => (e8Coset2Int k i : Rat) / 2

private def e8CosetZ (k : Fin 16) (i : Fin 8) : Int :=
  if k.val < 8 then e8Coset2Int k i / 2 else (e8Coset2Int k i - 1) / 2

private theorem e8CosetZ_eq_low :
    ∀ k : Fin 16, k.val < 8 →
      (∀ i : Fin 8, 2 * e8CosetZ k i = e8Coset2Int k i) ∧
      (e8CosetZ k 0 + e8CosetZ k 1 + e8CosetZ k 2 + e8CosetZ k 3 +
       e8CosetZ k 4 + e8CosetZ k 5 + e8CosetZ k 6 + e8CosetZ k 7) % 2 = 0 := by
  decide

private theorem e8CosetZ_eq_hi :
    ∀ k : Fin 16, ¬ (k.val < 8) →
      (∀ i : Fin 8, 2 * e8CosetZ k i + 1 = e8Coset2Int k i) ∧
      (e8CosetZ k 0 + e8CosetZ k 1 + e8CosetZ k 2 + e8CosetZ k 3 +
       e8CosetZ k 4 + e8CosetZ k 5 + e8CosetZ k 6 + e8CosetZ k 7) % 2 = 0 := by
  decide

private theorem e8CosetZ_distinct :
    ∀ j k : Fin 16, j ≠ k → (j.val < 8 ↔ k.val < 8) →
      ¬ (((e8CosetZ j 0 - e8CosetZ k 0) + (e8CosetZ j 1 - e8CosetZ k 1)) % 2 =
         ((e8CosetZ j 2 - e8CosetZ k 2) + (e8CosetZ j 3 - e8CosetZ k 3)) % 2 ∧
         ((e8CosetZ j 0 - e8CosetZ k 0) + (e8CosetZ j 1 - e8CosetZ k 1)) % 2 =
         ((e8CosetZ j 4 - e8CosetZ k 4) + (e8CosetZ j 5 - e8CosetZ k 5)) % 2 ∧
         ((e8CosetZ j 1 - e8CosetZ k 1) + (e8CosetZ j 3 - e8CosetZ k 3) +
          (e8CosetZ j 5 - e8CosetZ k 5) + (e8CosetZ j 7 - e8CosetZ k 7)) % 2 = 0) := by
  decide

private theorem e8CosetRep_eq_low (k : Fin 16) (hk : k.val < 8) (i : Fin 8) :
    e8CosetRep k i = (e8CosetZ k i : Rat) :=
  rat_div_two_of_int_eq _ _ ((e8CosetZ_eq_low k hk).1 i)

private theorem e8CosetRep_eq_hi (k : Fin 16) (hk : ¬ k.val < 8) (i : Fin 8) :
    e8CosetRep k i = (e8CosetZ k i : Rat) + (1 : Rat) / 2 := by
  have hd : 2 * e8CosetZ k i + 1 = e8Coset2Int k i := (e8CosetZ_eq_hi k hk).1 i
  have h1 : ((e8Coset2Int k i : Int) : Rat) = 2 * (e8CosetZ k i : Rat) + 1 := by
    rw [← hd, Rat.intCast_add, Rat.intCast_mul]; rfl
  simp only [e8CosetRep, h1]; grind

private theorem e8CosetZ_covers_low : ∀ b1 b2 b3 : Bool,
    ∃ k : Fin 16, k.val < 8 ∧
      ((e8CosetZ k 0 + e8CosetZ k 1 - (e8CosetZ k 2 + e8CosetZ k 3)) % 2 == 1) = b1 ∧
      ((e8CosetZ k 0 + e8CosetZ k 1 - (e8CosetZ k 4 + e8CosetZ k 5)) % 2 == 1) = b2 ∧
      ((e8CosetZ k 1 + e8CosetZ k 3 + e8CosetZ k 5 + e8CosetZ k 7) % 2 == 1) = b3 := by
  decide

private theorem e8CosetZ_covers_hi : ∀ b1 b2 b3 : Bool,
    ∃ k : Fin 16, ¬ k.val < 8 ∧
      ((e8CosetZ k 0 + e8CosetZ k 1 - (e8CosetZ k 2 + e8CosetZ k 3)) % 2 == 1) = b1 ∧
      ((e8CosetZ k 0 + e8CosetZ k 1 - (e8CosetZ k 4 + e8CosetZ k 5)) % 2 == 1) = b2 ∧
      ((e8CosetZ k 1 + e8CosetZ k 3 + e8CosetZ k 5 + e8CosetZ k 7) % 2 == 1) = b3 := by
  decide

-- Opaque parity helper so `omega` never unfolds `e8CosetZ`
private theorem sub_even_par8 (a b : Fin 8 → Int)
    (ha : (a 0 + a 1 + a 2 + a 3 + a 4 + a 5 + a 6 + a 7) % 2 = 0)
    (hb : (b 0 + b 1 + b 2 + b 3 + b 4 + b 5 + b 6 + b 7) % 2 = 0) :
    ((a 0 - b 0) + (a 1 - b 1) + (a 2 - b 2) + (a 3 - b 3) +
     (a 4 - b 4) + (a 5 - b 5) + (a 6 - b 6) + (a 7 - b 7)) % 2 = 0 := by
  omega

private theorem sub_syndrome_zero (a b : Fin 8 → Int)
    (h1 : ((b 0 + b 1 - (b 2 + b 3)) % 2 == 1) = ((a 0 + a 1 - (a 2 + a 3)) % 2 == 1))
    (h2 : ((b 0 + b 1 - (b 4 + b 5)) % 2 == 1) = ((a 0 + a 1 - (a 4 + a 5)) % 2 == 1))
    (h3 : ((b 1 + b 3 + b 5 + b 7) % 2 == 1) = ((a 1 + a 3 + a 5 + a 7) % 2 == 1)) :
    ((a 0 - b 0) + (a 1 - b 1)) % 2 = ((a 2 - b 2) + (a 3 - b 3)) % 2 ∧
    ((a 0 - b 0) + (a 1 - b 1)) % 2 = ((a 4 - b 4) + (a 5 - b 5)) % 2 ∧
    ((a 1 - b 1) + (a 3 - b 3) + (a 5 - b 5) + (a 7 - b 7)) % 2 = 0 := by
  have e1 : (b 0 + b 1 - (b 2 + b 3)) % 2 = (a 0 + a 1 - (a 2 + a 3)) % 2 := by
    by_cases h : (a 0 + a 1 - (a 2 + a 3)) % 2 = 1
    · rw [h] at h1; simp at h1; omega
    · have h0 : (a 0 + a 1 - (a 2 + a 3)) % 2 = 0 := by omega
      rw [h0] at h1; simp at h1; omega
  have e2 : (b 0 + b 1 - (b 4 + b 5)) % 2 = (a 0 + a 1 - (a 4 + a 5)) % 2 := by
    by_cases h : (a 0 + a 1 - (a 4 + a 5)) % 2 = 1
    · rw [h] at h2; simp at h2; omega
    · have h0 : (a 0 + a 1 - (a 4 + a 5)) % 2 = 0 := by omega
      rw [h0] at h2; simp at h2; omega
  have e3 : (b 1 + b 3 + b 5 + b 7) % 2 = (a 1 + a 3 + a 5 + a 7) % 2 := by
    by_cases h : (a 1 + a 3 + a 5 + a 7) % 2 = 1
    · rw [h] at h3; simp at h3; omega
    · have h0 : (a 1 + a 3 + a 5 + a 7) % 2 = 0 := by omega
      rw [h0] at h3; simp at h3; omega
  omega

/-- Exact index `[E_8 : phi8(E_8)] = 16` (+0.5 bpw): the 16 cross-polytope reps form a complete,
    irredundant set of coset representatives of `E_8 / phi8(E_8)`. -/
theorem phi8_E8_coset_index_eq_16 :
    (∀ k : Fin 16, InE8 (e8CosetRep k)) ∧
    (∀ j k : Fin 16, j ≠ k → ¬ InPhi8E8 (vsub (e8CosetRep j) (e8CosetRep k))) ∧
    (∀ x : Vec8, InE8 x → ∃ k : Fin 16, InPhi8E8 (vsub x (e8CosetRep k))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k
    by_cases hk : k.val < 8
    · exact Or.inl ⟨e8CosetZ k, fun i => e8CosetRep_eq_low k hk i, (e8CosetZ_eq_low k hk).2⟩
    · refine Or.inr ⟨e8CosetZ k, ?_, (e8CosetZ_eq_hi k hk).2⟩
      intro i; dsimp only; rw [e8CosetRep_eq_hi k hk i]; grind
  · intro j k hne hmem
    by_cases hj : j.val < 8 <;> by_cases hk : k.val < 8
    · let d := fun i => e8CosetZ j i - e8CosetZ k i
      have hfun : vsub (e8CosetRep j) (e8CosetRep k) = fun i => (d i : Rat) := by
        funext i; dsimp [vsub, d]; rw [e8CosetRep_eq_low j hj, e8CosetRep_eq_low k hk, Rat.intCast_sub]
      have hpar := sub_even_par8 (e8CosetZ j) (e8CosetZ k) (e8CosetZ_eq_low j hj).2 (e8CosetZ_eq_low k hk).2
      rw [hfun] at hmem
      have hsyn := (inPhi8E8_of_D8_iff d hpar).mp hmem
      exact e8CosetZ_distinct j k hne (by simp [hj, hk]) hsyn
    · have hfun : vsub (e8CosetRep j) (e8CosetRep k) =
          fun i => ((e8CosetZ j i - e8CosetZ k i - 1 : Int) : Rat) + (1 : Rat) / 2 := by
        funext i
        dsimp [vsub]
        rw [e8CosetRep_eq_low j hj, e8CosetRep_eq_hi k hk, Rat.intCast_sub, Rat.intCast_sub]
        have h1 : ((1 : Int) : Rat) = 1 := rfl
        rw [h1]; grind
      rw [hfun] at hmem
      exact not_inPhi8E8_of_half _ hmem
    · have hfun : vsub (e8CosetRep j) (e8CosetRep k) =
          fun i => ((e8CosetZ j i - e8CosetZ k i : Int) : Rat) + (1 : Rat) / 2 := by
        funext i; dsimp [vsub]; rw [e8CosetRep_eq_hi j hj, e8CosetRep_eq_low k hk, Rat.intCast_sub]; grind
      rw [hfun] at hmem
      exact not_inPhi8E8_of_half _ hmem
    · let d := fun i => e8CosetZ j i - e8CosetZ k i
      have hfun : vsub (e8CosetRep j) (e8CosetRep k) = fun i => (d i : Rat) := by
        funext i; dsimp [vsub, d]; rw [e8CosetRep_eq_hi j hj, e8CosetRep_eq_hi k hk, Rat.intCast_sub]; grind
      have hpar := sub_even_par8 (e8CosetZ j) (e8CosetZ k) (e8CosetZ_eq_hi j hj).2 (e8CosetZ_eq_hi k hk).2
      rw [hfun] at hmem
      have hsyn := (inPhi8E8_of_D8_iff d hpar).mp hmem
      exact e8CosetZ_distinct j k hne (by simp [hj, hk]) hsyn
  · rintro x (⟨z, hz, hpar⟩ | ⟨z, hz, hpar⟩)
    · rcases e8CosetZ_covers_low
        ((z 0 + z 1 - (z 2 + z 3)) % 2 == 1)
        ((z 0 + z 1 - (z 4 + z 5)) % 2 == 1)
        ((z 1 + z 3 + z 5 + z 7) % 2 == 1) with ⟨k, hk, hb1, hb2, hb3⟩
      refine ⟨k, ?_⟩
      let d := fun i => z i - e8CosetZ k i
      have hfun : vsub x (e8CosetRep k) = fun i => (d i : Rat) := by
        funext i; dsimp [vsub, d]; rw [hz, e8CosetRep_eq_low k hk, Rat.intCast_sub]
      have hdp := sub_even_par8 z (e8CosetZ k) hpar (e8CosetZ_eq_low k hk).2
      rw [hfun]
      exact (inPhi8E8_of_D8_iff d hdp).mpr (sub_syndrome_zero z (e8CosetZ k) hb1 hb2 hb3)
    · rcases e8CosetZ_covers_hi
        ((z 0 + z 1 - (z 2 + z 3)) % 2 == 1)
        ((z 0 + z 1 - (z 4 + z 5)) % 2 == 1)
        ((z 1 + z 3 + z 5 + z 7) % 2 == 1) with ⟨k, hk, hb1, hb2, hb3⟩
      refine ⟨k, ?_⟩
      let d := fun i => z i - e8CosetZ k i
      have hfun : vsub x (e8CosetRep k) = fun i => (d i : Rat) := by
        funext i; have hzi := hz i; dsimp [vsub, d]; rw [e8CosetRep_eq_hi k hk, Rat.intCast_sub]; grind
      have hdp := sub_even_par8 z (e8CosetZ k) hpar (e8CosetZ_eq_hi k hk).2
      rw [hfun]
      exact (inPhi8E8_of_D8_iff d hdp).mpr (sub_syndrome_zero z (e8CosetZ k) hb1 hb2 hb3)

-- ============================================================================
-- PART 2: Explicit Strict Voronoi-Cell Spill Witness for phi8(E_8) subset E_8
-- ============================================================================

/-- Absolute value on `Rat`. -/
def rabs (a : Rat) : Rat := if 0 ≤ a then a else -a

private theorem rabs_nonneg (a : Rat) : 0 ≤ rabs a := by
  unfold rabs; split <;> grind

private theorem le_rabs (a : Rat) : a ≤ rabs a := by
  unfold rabs; split <;> grind

private theorem neg_le_rabs (a : Rat) : -a ≤ rabs a := by
  unfold rabs; split <;> grind

private theorem rabs_sq (a : Rat) : rabs a * rabs a = a * a := by
  unfold rabs; split <;> grind

private theorem mul_le_rabs_mul (a b : Rat) : a * b ≤ rabs a * rabs b := by
  unfold rabs
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · simp [ha, hb]
  · simp [ha, hb]; have := Rat.mul_nonneg ha (show 0 ≤ -b by grind); grind
  · simp [ha, hb]; have := Rat.mul_nonneg (show 0 ≤ -a by grind) hb; grind
  · simp [ha, hb]; grind

private theorem int_sq_ge_one (z : Int) (hz : z ≠ 0) : (1 : Rat) ≤ (z : Rat) * (z : Rat) := by
  have hi : 1 ≤ z * z := by
    by_cases h : 0 < z
    · have := Int.mul_nonneg (show 0 ≤ z - 1 by omega) (show 0 ≤ z + 1 by omega); grind
    · have := Int.mul_nonneg (show 0 ≤ -z - 1 by omega) (show 0 ≤ -z + 1 by omega); grind
  have hq : ((1 : Int) : Rat) ≤ ((z * z : Int) : Rat) := Rat.intCast_le_intCast.mpr hi
  rw [Rat.intCast_mul] at hq
  exact hq

private theorem int_sq_ge_four (z : Int) (hz : 2 ≤ z ∨ z ≤ -2) : (4 : Rat) ≤ (z : Rat) * (z : Rat) := by
  have hi : 4 ≤ z * z := by
    rcases hz with h | h
    · have := Int.mul_nonneg (show 0 ≤ z - 2 by omega) (show 0 ≤ z + 2 by omega); grind
    · have := Int.mul_nonneg (show 0 ≤ -z - 2 by omega) (show 0 ≤ -z + 2 by omega); grind
  have hq : ((4 : Int) : Rat) ≤ ((z * z : Int) : Rat) := Rat.intCast_le_intCast.mpr hi
  rw [Rat.intCast_mul] at hq
  exact hq

/-- Key 1D integer bound: for `0 <= a <= 1` and `z : Int`:
    `2 * a * |z| <= 2 * a + (z^2 - 1)` whenever `z ≠ 0`, and `<= z^2` if `a <= 1/2` or `|z| >= 2`. -/
private theorem int_coord_bound_nonzero (a : Rat) (_ha0 : 0 ≤ a) (ha1 : a ≤ 1) (z : Int) (hz : z ≠ 0) :
    2 * a * rabs (z : Rat) ≤ 2 * a + ((z : Rat) * (z : Rat) - 1) := by
  have hge1 : (1 : Rat) ≤ rabs (z : Rat) := by
    have h1 : (1 : Int) ≤ z ∨ z ≤ -1 := by omega
    rcases h1 with h | h
    · have hq : (1 : Rat) ≤ (z : Rat) := Rat.intCast_le_intCast.mpr h
      unfold rabs; split <;> grind
    · have hq : (z : Rat) ≤ -1 := Rat.intCast_le_intCast.mpr h
      unfold rabs; split <;> grind
  have hr1 : 0 ≤ rabs (z : Rat) - 1 := by grind
  have h1 : 2 * a * (rabs (z : Rat) - 1) ≤ 2 * (rabs (z : Rat) - 1) := by
    have := Rat.mul_nonneg (show 0 ≤ 2 - 2 * a by grind) hr1; grind
  have h2 : 2 * (rabs (z : Rat) - 1) ≤ (rabs (z : Rat) - 1) * (rabs (z : Rat) + 1) := by
    have := Rat.mul_nonneg hr1 hr1; grind
  have hsq := rabs_sq (z : Rat)
  grind

private theorem int_coord_bound_le_half (a : Rat) (ha0 : 0 ≤ a) (ha1 : a ≤ (1 : Rat) / 2) (z : Int) :
    2 * a * rabs (z : Rat) ≤ (z : Rat) * (z : Rat) := by
  by_cases hz : z = 0
  · subst hz; simp [rabs]
  · have h := int_coord_bound_nonzero a ha0 (by grind) z hz; grind

private theorem int_coord_bound_ge_two (a : Rat) (_ha0 : 0 ≤ a) (ha1 : a < 1) (z : Int) (hz : 2 ≤ z ∨ z ≤ -2) :
    2 * a * rabs (z : Rat) < (z : Rat) * (z : Rat) := by
  have hge2 : (2 : Rat) ≤ rabs (z : Rat) := by
    rcases hz with h | h
    · have hq : (2 : Rat) ≤ (z : Rat) := Rat.intCast_le_intCast.mpr h
      unfold rabs; split <;> grind
    · have hq : (z : Rat) ≤ -2 := Rat.intCast_le_intCast.mpr h
      unfold rabs; split <;> grind
  have h1 : 2 * a * rabs (z : Rat) < 2 * rabs (z : Rat) := by
    have := Rat.mul_pos (show (0 : Rat) < 2 - 2 * a by grind) (show (0 : Rat) < rabs (z : Rat) by grind)
    grind
  have h2 : 2 * rabs (z : Rat) ≤ rabs (z : Rat) * rabs (z : Rat) := by
    have := Rat.mul_nonneg (show 0 ≤ rabs (z : Rat) - 2 by grind) (show 0 ≤ rabs (z : Rat) by grind)
    grind
  have hsq := rabs_sq (z : Rat)
  grind

/-- Key 1D half-integer bound: for `0 <= a <= 1` and `z : Int`,
    `2 * a * |z + 1/2| <= a + ((z + 1/2)^2 - 1/4)`. -/
private theorem half_int_coord_bound (a : Rat) (_ha0 : 0 ≤ a) (ha1 : a ≤ 1) (z : Int) :
    2 * a * rabs ((z : Rat) + (1 : Rat) / 2) ≤
      a + (((z : Rat) + (1 : Rat) / 2) * ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 4) := by
  have hgap : (rabs ((z : Rat) + (1 : Rat) / 2) = (1 : Rat) / 2) ∨
              ((3 : Rat) / 2 ≤ rabs ((z : Rat) + (1 : Rat) / 2)) := by
    by_cases h0 : z = 0
    · left; subst h0; unfold rabs; split <;> grind
    · by_cases hm : z = -1
      · left; subst hm; unfold rabs; split <;> grind
      · right
        have h2 : (1 : Int) ≤ z ∨ z ≤ -2 := by omega
        rcases h2 with h | h
        · have hq : (1 : Rat) ≤ (z : Rat) := Rat.intCast_le_intCast.mpr h
          unfold rabs; split <;> grind
        · have hq : (z : Rat) ≤ -2 := Rat.intCast_le_intCast.mpr h
          unfold rabs; split <;> grind
  have hsq := rabs_sq ((z : Rat) + (1 : Rat) / 2)
  rcases hgap with heq | h32
  · rw [← hsq, heq]; grind
  · have h1 : 2 * a * (rabs ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 2) ≤
              2 * (rabs ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 2) := by
      have := Rat.mul_nonneg (show 0 ≤ 2 - 2 * a by grind) (show 0 ≤ rabs ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 2 by grind)
      grind
    have h2 : 2 * (rabs ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 2) ≤
              (rabs ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 2) * (rabs ((z : Rat) + (1 : Rat) / 2) + (1 : Rat) / 2) := by
      have := Rat.mul_nonneg (show 0 ≤ rabs ((z : Rat) + (1 : Rat) / 2) - (1 : Rat) / 2 by grind)
                             (show 0 ≤ rabs ((z : Rat) + (1 : Rat) / 2) - (3 : Rat) / 2 by grind)
      grind
    grind

/-- Sufficient Voronoi-interior criterion for `D_8`:
    if `|u i| + |u j| < 1` for all `i ≠ j`, then `2 * dot u v < normSq v` for every nonzero `v in D_8`. -/
private theorem d8_strict_voronoi_of_pair_bounds (u : Vec8)
    (hpair : ∀ i j : Fin 8, i ≠ j → rabs (u i) + rabs (u j) < 1) :
    ∀ v : Vec8, InD8 v → v ≠ vzero 8 → normSq u < distSq u v := by
  intro v ⟨z, hz, hpar⟩ hne
  rw [distSq_expand]
  suffices h : 2 * dot u v < normSq v by grind
  -- Case 1: only one coordinate z_k != 0 -> since sum is even, |z_k| >= 2!
  -- Case 2: at least two coordinates z_p != 0, z_q != 0 (p != q)!
  -- First find an index p with z p != 0:
  have hex1 : ∃ p : Fin 8, z p ≠ 0 := by
    refine Classical.byContradiction (fun hall => ?_)
    apply hne
    funext i
    have hzi : z i = 0 := Classical.byContradiction (fun hnz => hall ⟨i, hnz⟩)
    rw [hz i, hzi]; rfl
  rcases hex1 with ⟨p, hp⟩
  -- Check if there is a second index q != p with z q != 0:
  by_cases hex2 : ∃ q : Fin 8, q ≠ p ∧ z q ≠ 0
  · rcases hex2 with ⟨q, hqp, hq⟩
    -- Notice: for EVERY i != p,j != q, wait: pick the two indices with largest |u| among nonzero z,
    -- OR even simpler: at most ONE index m in Fin 8 can have |u m| > 1/2 (because |u i| + |u j| < 1)!
    -- So we simply check whether ANY index i has |u i| > 1/2; call it m (or pick p if none)!
    -- Actually even cleaner: for ANY two distinct p, q with z p ≠ 0, z q ≠ 0:
    --   - If ∃ m : Fin 8 with rabs (u m) > 1/2: every k ≠ m has rabs (u k) ≤ 1/2!
    --     If z m ≠ 0: pick k ≠ m with z k ≠ 0 (exists since p ≠ q, so one of p, q ≠ m!).
    --       Then m gives ≤ 2*|u m| + (z_m^2 - 1), k gives ≤ 2*|u k| + (z_k^2 - 1),
    --       every other j ≠ m gives ≤ z_j^2 (by int_coord_bound_le_half)!
    --       Sum: ≤ 2*(|u m| + |u k| - 1) + normSq v < normSq v!
    --     If z m = 0: EVERY nonzero z_i has i ≠ m hence |u i| < 1/2, wait: |u i| + |u m| < 1 and |u m| > 1/2 => |u i| < 1/2!
    --       So p gives ≤ 2*|u p| + (z_p^2 - 1) < z_p^2, all others ≤ z_j^2 -> strict `<`!
    --   - If ∀ i, rabs (u i) ≤ 1/2:
    --       p gives ≤ 2*|u p| + (z_p^2 - 1), q gives ≤ 2*|u q| + (z_q^2 - 1),
    --       all others ≤ z_j^2, sum ≤ 2*(|u p| + |u q| - 1) + normSq v < normSq v!
    have hlt1 : ∀ i : Fin 8, rabs (u i) < 1 := by
      intro i
      let j : Fin 8 := if i = 0 then 1 else 0
      have hij : i ≠ j := by dsimp [j]; split <;> intro h <;> simp_all
      have := hpair i j hij
      have := rabs_nonneg (u j)
      grind
    by_cases hbig : ∃ m : Fin 8, (1 : Rat) / 2 < rabs (u m)
    · rcases hbig with ⟨m, hm⟩
      have hother_lt : ∀ i : Fin 8, i ≠ m → rabs (u i) < (1 : Rat) / 2 := by
        intro i him; have := hpair i m him; grind
      by_cases hzm : z m = 0
      · -- z m = 0, and z p ≠ 0 so p ≠ m, and EVERY i with z i ≠ 0 has |u i| < 1/2!
        have hpm : p ≠ m := by intro h; subst h; exact hp hzm
        have hterm : ∀ i : Fin 8, 2 * (u i * v i) ≤
            (if i = p then 2 * rabs (u p) + ((z p : Rat) * (z p : Rat) - 1) else (z i : Rat) * (z i : Rat)) := by
          intro i
          rw [hz i]
          have hmul := mul_le_rabs_mul (u i) (z i : Rat)
          by_cases hip : i = p
          · subst hip; simp only [↓reduceIte]
            have h1 := int_coord_bound_nonzero (rabs (u i)) (rabs_nonneg _) (by have := hlt1 i; grind) (z i) hp
            grind
          · simp only [hip, ↓reduceIte]
            by_cases him : i = m
            · subst him; rw [hzm]; simp
            · have h1 := int_coord_bound_le_half (rabs (u i)) (rabs_nonneg _) (by have := hother_lt i him; grind) (z i)
              grind
        have hsum := sumFin_le_sumFin _ _ hterm
        -- Evaluate RHS sum: normSq v + (2 * rabs (u p) - 1) < normSq v!
        have hrhs : sumFin (fun i : Fin 8 =>
            if i = p then 2 * rabs (u p) + ((z p : Rat) * (z p : Rat) - 1) else (z i : Rat) * (z i : Rat)) =
            sumFin (fun i : Fin 8 => (z i : Rat) * (z i : Rat)) + (2 * rabs (u p) - 1) := by
          rw [sumFin8, sumFin8]
          rcases p with ⟨pv, hpv⟩
          match pv, hpv with
          | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => simp; grind
        have hvn : normSq v = sumFin (fun i : Fin 8 => (z i : Rat) * (z i : Rat)) := by
          unfold normSq dot; congr 1; funext i; rw [hz i]
        have hdot : 2 * dot u v = sumFin (fun i : Fin 8 => 2 * (u i * v i)) := by
          unfold dot; rw [sumFin_mul_left]
        have hup := hother_lt p hpm
        rw [hdot, hvn]; rw [hrhs] at hsum; grind
      · -- z m ≠ 0; pick k ≠ m with z k ≠ 0 (from p ≠ q)
        have hexk : ∃ k : Fin 8, k ≠ m ∧ z k ≠ 0 := by
          by_cases hpm : p = m
          · exact ⟨q, by rw [← hpm]; exact hqp, hq⟩
          · exact ⟨p, hpm, hp⟩
        rcases hexk with ⟨k, hkm, hzk⟩
        have hterm : ∀ i : Fin 8, 2 * (u i * v i) ≤
            (if i = m then 2 * rabs (u m) + ((z m : Rat) * (z m : Rat) - 1)
             else if i = k then 2 * rabs (u k) + ((z k : Rat) * (z k : Rat) - 1)
             else (z i : Rat) * (z i : Rat)) := by
          intro i
          rw [hz i]
          have hmul := mul_le_rabs_mul (u i) (z i : Rat)
          by_cases him : i = m
          · subst him; simp only [↓reduceIte]
            have h1 := int_coord_bound_nonzero (rabs (u i)) (rabs_nonneg _) (by have := hlt1 i; grind) (z i) hzm
            grind
          · by_cases hik : i = k
            · subst hik; simp only [him, ↓reduceIte]
              have h1 := int_coord_bound_nonzero (rabs (u i)) (rabs_nonneg _) (by have := hlt1 i; grind) (z i) hzk
              grind
            · simp only [him, hik, ↓reduceIte]
              have h1 := int_coord_bound_le_half (rabs (u i)) (rabs_nonneg _) (by have := hother_lt i him; grind) (z i)
              grind
        have hsum := sumFin_le_sumFin _ _ hterm
        have hrhs : sumFin (fun i : Fin 8 =>
            if i = m then 2 * rabs (u m) + ((z m : Rat) * (z m : Rat) - 1)
            else if i = k then 2 * rabs (u k) + ((z k : Rat) * (z k : Rat) - 1)
            else (z i : Rat) * (z i : Rat)) =
            sumFin (fun i : Fin 8 => (z i : Rat) * (z i : Rat)) + (2 * rabs (u m) + 2 * rabs (u k) - 2) := by
          have hdecomp : (fun i : Fin 8 =>
              if i = m then 2 * rabs (u m) + ((z m : Rat) * (z m : Rat) - 1)
              else if i = k then 2 * rabs (u k) + ((z k : Rat) * (z k : Rat) - 1)
              else (z i : Rat) * (z i : Rat)) =
              (fun i : Fin 8 => (z i : Rat) * (z i : Rat) +
                ((if i = m then 2 * rabs (u m) - 1 else 0) +
                 (if i = k then 2 * rabs (u k) - 1 else 0))) := by
            funext i
            by_cases him : i = m
            · subst him; have hmk : i ≠ k := fun h => hkm h.symm; simp [hmk]; grind
            · by_cases hik : i = k
              · subst hik; simp [him]; grind
              · simp [him, hik]; grind
          rw [hdecomp, sumFin_add, sumFin_add]
          have hsm1 : sumFin (fun i : Fin 8 => if i = m then 2 * rabs (u m) - 1 else 0) = 2 * rabs (u m) - 1 := by
            rw [sumFin_single m _ (fun j hj => by simp [hj])]; simp
          have hsm2 : sumFin (fun i : Fin 8 => if i = k then 2 * rabs (u k) - 1 else 0) = 2 * rabs (u k) - 1 := by
            rw [sumFin_single k _ (fun j hj => by simp [hj])]; simp
          rw [hsm1, hsm2]; grind
        have hvn : normSq v = sumFin (fun i : Fin 8 => (z i : Rat) * (z i : Rat)) := by
          unfold normSq dot; congr 1; funext i; rw [hz i]
        have hdot : 2 * dot u v = sumFin (fun i : Fin 8 => 2 * (u i * v i)) := by
          unfold dot; rw [sumFin_mul_left]
        have hpair_mk := hpair k m hkm
        rw [hdot, hvn]; rw [hrhs] at hsum; grind
    · -- All |u i| <= 1/2!
      have hall_le : ∀ i : Fin 8, rabs (u i) ≤ (1 : Rat) / 2 := by
        intro i; refine Classical.byContradiction (fun hc => hbig ⟨i, by grind⟩)
      have hterm : ∀ i : Fin 8, 2 * (u i * v i) ≤
          (if i = p then 2 * rabs (u p) + ((z p : Rat) * (z p : Rat) - 1)
           else if i = q then 2 * rabs (u q) + ((z q : Rat) * (z q : Rat) - 1)
           else (z i : Rat) * (z i : Rat)) := by
        intro i
        rw [hz i]
        have hmul := mul_le_rabs_mul (u i) (z i : Rat)
        by_cases hip : i = p
        · subst hip; simp only [↓reduceIte]
          have h1 := int_coord_bound_nonzero (rabs (u i)) (rabs_nonneg _) (by have := hlt1 i; grind) (z i) hp
          grind
        · by_cases hiq : i = q
          · subst hiq; simp only [hip, ↓reduceIte]
            have h1 := int_coord_bound_nonzero (rabs (u i)) (rabs_nonneg _) (by have := hlt1 i; grind) (z i) hq
            grind
          · simp only [hip, hiq, ↓reduceIte]
            have h1 := int_coord_bound_le_half (rabs (u i)) (rabs_nonneg _) (hall_le i) (z i)
            grind
      have hsum := sumFin_le_sumFin _ _ hterm
      have hrhs : sumFin (fun i : Fin 8 =>
          if i = p then 2 * rabs (u p) + ((z p : Rat) * (z p : Rat) - 1)
          else if i = q then 2 * rabs (u q) + ((z q : Rat) * (z q : Rat) - 1)
          else (z i : Rat) * (z i : Rat)) =
          sumFin (fun i : Fin 8 => (z i : Rat) * (z i : Rat)) + (2 * rabs (u p) + 2 * rabs (u q) - 2) := by
        have hdecomp : (fun i : Fin 8 =>
            if i = p then 2 * rabs (u p) + ((z p : Rat) * (z p : Rat) - 1)
            else if i = q then 2 * rabs (u q) + ((z q : Rat) * (z q : Rat) - 1)
            else (z i : Rat) * (z i : Rat)) =
            (fun i : Fin 8 => (z i : Rat) * (z i : Rat) +
              ((if i = p then 2 * rabs (u p) - 1 else 0) +
               (if i = q then 2 * rabs (u q) - 1 else 0))) := by
          funext i
          by_cases hip : i = p
          · subst hip; have hpq : i ≠ q := fun h => hqp h.symm; simp [hpq]; grind
          · by_cases hiq : i = q
            · subst hiq; simp [hip]; grind
            · simp [hip, hiq]; grind
        rw [hdecomp, sumFin_add, sumFin_add]
        have hsm1 : sumFin (fun i : Fin 8 => if i = p then 2 * rabs (u p) - 1 else 0) = 2 * rabs (u p) - 1 := by
          rw [sumFin_single p _ (fun j hj => by simp [hj])]; simp
        have hsm2 : sumFin (fun i : Fin 8 => if i = q then 2 * rabs (u q) - 1 else 0) = 2 * rabs (u q) - 1 := by
          rw [sumFin_single q _ (fun j hj => by simp [hj])]; simp
        rw [hsm1, hsm2]; grind
      have hvn : normSq v = sumFin (fun i : Fin 8 => (z i : Rat) * (z i : Rat)) := by
        unfold normSq dot; congr 1; funext i; rw [hz i]
      have hdot : 2 * dot u v = sumFin (fun i : Fin 8 => 2 * (u i * v i)) := by
        unfold dot; rw [sumFin_mul_left]
      have hpair_pq := hpair q p hqp
      rw [hdot, hvn]; rw [hrhs] at hsum; grind
  · -- Only z p != 0; all other z i = 0! Since sum z_i is even, |z p| >= 2!
    have hzero : ∀ i : Fin 8, i ≠ p → z i = 0 := by
      intro i hip
      exact Classical.byContradiction (fun hnz => hex2 ⟨i, hip, hnz⟩)
    have hge2 : 2 ≤ z p ∨ z p ≤ -2 := by
      -- Prove sum of z i equals z p using `sumFin_single` on Rat casts!
      have hsum_rat : sumFin (fun i : Fin 8 => (z i : Rat)) = (z p : Rat) :=
        sumFin_single p (fun i => (z i : Rat)) (fun i hi => by rw [hzero i hi]; rfl)
      rw [sumFin8] at hsum_rat
      have hsum_int : z 0 + z 1 + z 2 + z 3 + z 4 + z 5 + z 6 + z 7 = z p := by
        apply Rat.intCast_inj.mp
        simp only [Rat.intCast_add]
        exact hsum_rat
      omega
    have hlt1 : rabs (u p) < 1 := by
      let j : Fin 8 := if p = 0 then 1 else 0
      have hpj : p ≠ j := by dsimp [j]; split <;> intro h <;> simp_all
      have := hpair p j hpj; have := rabs_nonneg (u j); grind
    have hbd := int_coord_bound_ge_two (rabs (u p)) (rabs_nonneg _) hlt1 (z p) hge2
    have hmul := mul_le_rabs_mul (u p) (z p : Rat)
    have hdot_eq : dot u v = u p * (z p : Rat) := by
      unfold dot
      rw [sumFin_single p _ (fun i hi => by rw [hz i, hzero i hi]; simp)]
      rw [hz p]
    have hnorm_eq : normSq v = (z p : Rat) * (z p : Rat) := by
      unfold normSq dot
      rw [sumFin_single p _ (fun i hi => by rw [hz i, hzero i hi]; simp)]
      rw [hz p]
    rw [hdot_eq, hnorm_eq]; grind

/-- Sufficient Voronoi-interior criterion for `E_8`:
    if `|u i| + |u j| < 1` (all `i ≠ j`) AND `sum_i |u i| < 2`, then `u in StrictVoronoiCell InE8`. -/
theorem e8_strict_voronoi_of_bounds (u : Vec8)
    (hpair : ∀ i j : Fin 8, i ≠ j → rabs (u i) + rabs (u j) < 1)
    (hl1 : sumFin (fun i => rabs (u i)) < 2) :
    StrictVoronoiCell InE8 u := by
  rintro v (hd8 | ⟨z, hz, hpar⟩) hne
  · exact d8_strict_voronoi_of_pair_bounds u hpair v hd8 hne
  · rw [distSq_expand]
    suffices h : 2 * dot u v < normSq v by grind
    have hv : ∀ i : Fin 8, v i = (z i : Rat) + (1 : Rat) / 2 := by
      intro i; have := hz i; grind
    have hlt1 : ∀ i : Fin 8, rabs (u i) ≤ 1 := by
      intro i
      let j : Fin 8 := if i = 0 then 1 else 0
      have hij : i ≠ j := by dsimp [j]; split <;> intro h <;> simp_all
      have := hpair i j hij; have := rabs_nonneg (u j); grind
    have hterm : ∀ i : Fin 8,
        2 * (u i * v i) ≤ rabs (u i) + (v i * v i - (1 : Rat) / 4) := by
      intro i
      rw [hv i]
      have hmul := mul_le_rabs_mul (u i) ((z i : Rat) + (1 : Rat) / 2)
      have hbd := half_int_coord_bound (rabs (u i)) (rabs_nonneg _) (hlt1 i) (z i)
      grind
    have hsum := sumFin_le_sumFin _ _ hterm
    have hrhs : sumFin (fun i : Fin 8 => rabs (u i) + (v i * v i - (1 : Rat) / 4)) =
        sumFin (fun i => rabs (u i)) + (normSq v - 2) := by
      rw [sumFin_add, sumFin_sub, sumFin_const]
      unfold normSq dot
      have h8 : ((8 : Nat) : Rat) * ((1 : Rat) / 4) = 2 := by grind
      rw [h8]
    have hdot : 2 * dot u v = sumFin (fun i : Fin 8 => 2 * (u i * v i)) := by
      unfold dot; rw [sumFin_mul_left]
    rw [hdot]; rw [hrhs] at hsum; grind

/-- `E_8` is closed under subtraction (needed for nearest-point shift `x - qfStar`). -/
theorem inE8_sub (x y : Vec8) (hx : InE8 x) (hy : InE8 y) : InE8 (vsub x y) := by
  rcases hx with ⟨zx, hzx, hpx⟩ | ⟨zx, hzx, hpx⟩ <;>
  rcases hy with ⟨zy, hzy, hpy⟩ | ⟨zy, hzy, hpy⟩
  · left
    refine ⟨fun i => zx i - zy i, fun i => by simp [vsub, hzx, hzy], by dsimp only; omega⟩
  · right
    refine ⟨fun i => zx i - zy i - 1, ?_, by dsimp only; omega⟩
    intro i; have hx' := hzx i; have hy' := hzy i; dsimp [vsub]
    rw [Rat.intCast_sub, Rat.intCast_sub]; have h1 : ((1 : Int) : Rat) = 1 := rfl; rw [h1]; grind
  · right
    refine ⟨fun i => zx i - zy i, ?_, by dsimp only; omega⟩
    intro i; have hx' := hzx i; have hy' := hzy i; dsimp [vsub]; rw [Rat.intCast_sub]; grind
  · left
    refine ⟨fun i => zx i - zy i, ?_, by dsimp only; omega⟩
    intro i; have hx' := hzx i; have hy' := hzy i; dsimp [vsub]; rw [Rat.intCast_sub]; grind

/-- Explicit rational spill witness for `phi8(E_8) subset E_8`:
    `xStar = (-3, -14, -7, 7, -5, -5, 5, 5) / 16`. -/
def xStar : Vec8 :=
  tuple8 (-3 / 16) (-14 / 16) (-7 / 16) (7 / 16) (-5 / 16) (-5 / 16) (5 / 16) (5 / 16)

/-- Unique nearest `E_8` point to `xStar`: `qfStar = (-1/2, -3/2, -1/2, 1/2, -1/2, -1/2, 1/2, 1/2)`. -/
def qfStar : Vec8 :=
  tuple8 (-1 / 2) (-3 / 2) (-1 / 2) (1 / 2) (-1 / 2) (-1 / 2) (1 / 2) (1 / 2)

/-- Coarse `phi8(E_8)` point `cStar = (0, -2, 0, 0, 0, 0, 0, 0)` strictly closer to `qfStar` than `0`. -/
def cStar : Vec8 :=
  tuple8 0 (-2) 0 0 0 0 0 0

private theorem xStar_phi8Inv_pair :
    ∀ i j : Fin 8, i ≠ j → rabs (phi8Inv xStar i) + rabs (phi8Inv xStar j) < 1 := by
  intro i j hij
  have hle : ∀ k : Fin 8, rabs (phi8Inv xStar k) ≤ if k = 0 then (17 : Rat) / 32 else (14 : Rat) / 32 :=
    fin8_forall
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
      (by simp [phi8Inv, xStar, rabs]; grind)
  have hi := hle i; have hj := hle j
  by_cases hi0 : i = 0
  · have hj0 : j ≠ 0 := by intro h; exact hij (by rw [hi0, h])
    simp [hi0] at hi; simp [hj0] at hj; grind
  · simp [hi0] at hi; by_cases hj0 : j = 0 <;> simp [hj0] at hj <;> grind

private theorem xStar_phi8Inv_l1 :
    sumFin (fun i => rabs (phi8Inv xStar i)) < 2 := by
  rw [sumFin8]
  have h0 : rabs (phi8Inv xStar 0) = 17 / 32 := by simp [phi8Inv, xStar, rabs]; grind
  have h1 : rabs (phi8Inv xStar 1) = 11 / 32 := by simp [phi8Inv, xStar, rabs]; grind
  have h2 : rabs (phi8Inv xStar 2) = 0 := by simp [phi8Inv, xStar, rabs]; grind
  have h3 : rabs (phi8Inv xStar 3) = 14 / 32 := by simp [phi8Inv, xStar, rabs]; grind
  have h4 : rabs (phi8Inv xStar 4) = 10 / 32 := by simp [phi8Inv, xStar, rabs]; grind
  have h5 : rabs (phi8Inv xStar 5) = 0 := by simp [phi8Inv, xStar, rabs]; grind
  have h6 : rabs (phi8Inv xStar 6) = 10 / 32 := by simp [phi8Inv, xStar, rabs]; grind
  have h7 : rabs (phi8Inv xStar 7) = 0 := by simp [phi8Inv, xStar, rabs]; grind
  rw [h0, h1, h2, h3, h4, h5, h6, h7]; grind

private theorem xStar_sub_qfStar_pair :
    ∀ i j : Fin 8, i ≠ j → rabs (vsub xStar qfStar i) + rabs (vsub xStar qfStar j) < 1 := by
  intro i j hij
  have hle : ∀ k : Fin 8, rabs (vsub xStar qfStar k) ≤ if k = 1 then (10 : Rat) / 16 else (5 : Rat) / 16 :=
    fin8_forall
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
      (by simp [vsub, xStar, qfStar, rabs]; grind)
  have hi := hle i; have hj := hle j
  by_cases hi1 : i = 1
  · have hj1 : j ≠ 1 := by intro h; exact hij (by rw [hi1, h])
    simp [hi1] at hi; simp [hj1] at hj; grind
  · simp [hi1] at hi; by_cases hj1 : j = 1 <;> simp [hj1] at hj <;> grind

private theorem xStar_sub_qfStar_l1 :
    sumFin (fun i => rabs (vsub xStar qfStar i)) < 2 := by
  rw [sumFin8]
  have h0 : rabs (vsub xStar qfStar 0) = 5 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h1 : rabs (vsub xStar qfStar 1) = 10 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h2 : rabs (vsub xStar qfStar 2) = 1 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h3 : rabs (vsub xStar qfStar 3) = 1 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h4 : rabs (vsub xStar qfStar 4) = 3 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h5 : rabs (vsub xStar qfStar 5) = 3 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h6 : rabs (vsub xStar qfStar 6) = 3 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  have h7 : rabs (vsub xStar qfStar 7) = 3 / 16 := by simp [vsub, xStar, qfStar, rabs]; grind
  rw [h0, h1, h2, h3, h4, h5, h6, h7]; grind

/-- **THEOREM (Explicit Strict Voronoi-Cell Spill Witness for `phi8(E_8) subset E_8`):**
    1. `xStar` lies STRICTLY INSIDE `V(phi8(E_8))` (closer to `0` than every nonzero `c in phi8(E_8)`),
    2. `qfStar in E_8` is the STRICT UNIQUE nearest `E_8`-point to `xStar`,
    3. YET `qfStar` lies STRICTLY OUTSIDE `V(phi8(E_8))` (`distSq qfStar cStar = 2 < 4 = normSq qfStar`). -/
theorem phi8_E8_strict_spill_witness :
    StrictVoronoiCell InPhi8E8 xStar ∧
    (InE8 qfStar ∧ ∀ y : Vec8, InE8 y → y ≠ qfStar → distSq xStar qfStar < distSq xStar y) ∧
    (InPhi8E8 cStar ∧ distSq qfStar cStar < normSq qfStar) := by
  refine ⟨?_, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · -- 1. xStar strictly inside V(phi8(E_8)) via similarity phi8Inv
    rintro c ⟨v, hv, rfl⟩ hne
    have hvne : v ≠ vzero 8 := by
      intro h; apply hne; rw [h]; funext i
      exact fin8_forall (P := fun j => phi8 (vzero 8) j = vzero 8 j)
        (by simp [phi8, vzero]; grind) (by simp [phi8, vzero]; grind) (by simp [phi8, vzero]; grind) (by simp [phi8, vzero]; grind)
        (by simp [phi8, vzero]; grind) (by simp [phi8, vzero]; grind) (by simp [phi8, vzero]; grind) (by simp [phi8, vzero]; grind) i
    have hstrict := e8_strict_voronoi_of_bounds (phi8Inv xStar) xStar_phi8Inv_pair xStar_phi8Inv_l1 v hv hvne
    -- normSq xStar = 2 * normSq (phi8Inv xStar) and distSq xStar (phi8 v) = 2 * distSq (phi8Inv xStar) v!
    have h1 : normSq xStar = 2 * normSq (phi8Inv xStar) := by
      rw [← phi8_normSq, phi8_left_inv]
    have h2 : distSq xStar (phi8 v) = 2 * distSq (phi8Inv xStar) v := by
      unfold distSq
      have : vsub xStar (phi8 v) = phi8 (vsub (phi8Inv xStar) v) := by
        rw [phi8_sub, phi8_left_inv]
      rw [this, phi8_normSq]
    rw [h1, h2]; grind
  · -- 2a. qfStar in E_8
    right
    refine ⟨tuple8 (-1) (-2) (-1) 0 (-1) (-1) 0 0, ?_, by decide⟩
    exact fin8_forall (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind)
                      (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind)
  · -- 2b. qfStar is the strict unique nearest E_8 point to xStar
    intro y hy hne
    have hqf : InE8 qfStar := Or.inr ⟨tuple8 (-1) (-2) (-1) 0 (-1) (-1) 0 0,
      fin8_forall (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind)
                  (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind) (by simp [qfStar]; grind),
      by decide⟩
    have hdiff_e8 : InE8 (vsub y qfStar) := inE8_sub y qfStar hy hqf
    have hdiff_ne : vsub y qfStar ≠ vzero 8 := by
      intro h; apply hne; funext i
      have hi := congrFun h i; simp [vsub, vzero] at hi; grind
    have hstrict := e8_strict_voronoi_of_bounds (vsub xStar qfStar) xStar_sub_qfStar_pair xStar_sub_qfStar_l1
      (vsub y qfStar) hdiff_e8 hdiff_ne
    have hsub_eq : vsub (vsub xStar qfStar) (vsub y qfStar) = vsub xStar y := by
      funext i; simp [vsub]; grind
    unfold distSq at hstrict ⊢
    rwa [hsub_eq] at hstrict
  · -- 3a. cStar = phi8(-1, -1, 0, 0, 0, 0, 0, 0) in phi8(E_8)
    let zc : Fin 8 → Int := tuple8 (-1) (-1) 0 0 0 0 0 0
    refine ⟨fun i => (zc i : Rat), Or.inl ⟨zc, fun _ => rfl, by decide⟩, ?_⟩
    funext i
    exact fin8_forall (P := fun j => phi8 (fun k => (zc k : Rat)) j = cStar j)
      (by simp [phi8, zc, cStar]; grind) (by simp [phi8, zc, cStar]; grind)
      (by simp [phi8, zc, cStar]; grind) (by simp [phi8, zc, cStar]; grind)
      (by simp [phi8, zc, cStar]; grind) (by simp [phi8, zc, cStar]; grind)
      (by simp [phi8, zc, cStar]; grind) (by simp [phi8, zc, cStar]; grind) i
  · -- 3b. distSq qfStar cStar = 2 < 4 = normSq qfStar
    unfold distSq normSq dot vsub
    rw [sumFin8, sumFin8]
    simp [qfStar, cStar]
    grind

-- ============================================================================
-- PART 3: Contrast Theorem — 2*Z^d subset Z^d IS an Exact Shifted Rep-Tile!
-- ============================================================================

/-- Exact coordinatewise characterization of `V(Z^d)`: `x in V(Z^d) <-> ∀ i, -1/2 <= x i <= 1/2`. -/
theorem voronoi_Z_iff {d : Nat} (x : Vec d) :
    VoronoiCell (InZ d) x ↔ ∀ i : Fin d, -(1 : Rat) / 2 ≤ x i ∧ x i ≤ (1 : Rat) / 2 := by
  constructor
  · intro h i
    -- Test v = +e_i and v = -e_i in Z^d
    have hpos : InZ d (fun j => if j = i then 1 else 0) := by
      intro j; by_cases hj : j = i
      · exact ⟨1, by simp [hj]⟩
      · exact ⟨0, by simp [hj]⟩
    have hneg : InZ d (fun j => if j = i then -1 else 0) := by
      intro j; by_cases hj : j = i
      · exact ⟨-1, by simp [hj]⟩
      · exact ⟨0, by simp [hj]⟩
    have hp := h _ hpos
    have hn := h _ hneg
    rw [distSq_expand] at hp hn
    have hdp : dot x (fun j => if j = i then 1 else 0) = x i := by
      unfold dot; rw [sumFin_single i _ (fun j hj => by simp [hj])]; simp
    have hnp : normSq (fun j => if j = i then (1 : Rat) else 0) = 1 := by
      unfold normSq dot; rw [sumFin_single i _ (fun j hj => by simp [hj])]; simp
    have hdn : dot x (fun j => if j = i then -1 else 0) = -x i := by
      unfold dot; rw [sumFin_single i _ (fun j hj => by simp [hj])]; simp; grind
    have hnn : normSq (fun j => if j = i then (-1 : Rat) else 0) = 1 := by
      unfold normSq dot; rw [sumFin_single i _ (fun j hj => by simp [hj])]; simp; grind
    rw [hdp, hnp] at hp; rw [hdn, hnn] at hn
    grind
  · intro h v hv
    unfold normSq distSq dot vsub
    apply sumFin_le_sumFin
    intro i
    rcases hv i with ⟨z, hz⟩
    dsimp only; rw [hz]
    have hi := h i
    -- Need x_i^2 <= (x_i - z)^2 <=> 2*x_i*z <= z^2
    have hbd : 2 * x i * (z : Rat) ≤ (z : Rat) * (z : Rat) := by
      have h1 := int_coord_bound_le_half (rabs (x i)) (rabs_nonneg _) (by unfold rabs; split <;> grind) z
      have h2 := mul_le_rabs_mul (x i) (z : Rat)
      grind
    grind

/-- Exact coordinatewise characterization of `V(2*Z^d)`: `x in V(2*Z^d) <-> ∀ i, -1 <= x i <= 1`. -/
theorem voronoi_twoZ_iff {d : Nat} (x : Vec d) :
    VoronoiCell (InScaled 2 (InZ d)) x ↔ ∀ i : Fin d, (-1 : Rat) ≤ x i ∧ x i ≤ 1 := by
  have hscale : VoronoiCell (InScaled 2 (InZ d)) x ↔ VoronoiCell (InZ d) (vsmul ((1 : Rat) / 2) x) := by
    constructor
    · intro h v hv
      have h2 := h (vsmul 2 v) ⟨v, hv, rfl⟩
      have hn : normSq (vsmul ((1 : Rat) / 2) x) = ((1 : Rat) / 4) * normSq x := by
        unfold normSq dot vsmul
        have : (fun i : Fin d => ((1 : Rat) / 2 * x i) * ((1 : Rat) / 2 * x i)) =
            (fun i => ((1 : Rat) / 4) * (x i * x i)) := by funext i; grind
        rw [this, sumFin_mul_left]
      have hd : distSq (vsmul ((1 : Rat) / 2) x) v = ((1 : Rat) / 4) * distSq x (vsmul 2 v) := by
        unfold distSq normSq dot vsub vsmul
        have : (fun i : Fin d => ((1 : Rat) / 2 * x i - v i) * ((1 : Rat) / 2 * x i - v i)) =
            (fun i => ((1 : Rat) / 4) * ((x i - 2 * v i) * (x i - 2 * v i))) := by funext i; grind
        rw [this, sumFin_mul_left]
      rw [hn, hd]; grind
    · rintro h y ⟨v, hv, rfl⟩
      have h1 := h v hv
      have hn : normSq (vsmul ((1 : Rat) / 2) x) = ((1 : Rat) / 4) * normSq x := by
        unfold normSq dot vsmul
        have : (fun i : Fin d => ((1 : Rat) / 2 * x i) * ((1 : Rat) / 2 * x i)) =
            (fun i => ((1 : Rat) / 4) * (x i * x i)) := by funext i; grind
        rw [this, sumFin_mul_left]
      have hd : distSq (vsmul ((1 : Rat) / 2) x) v = ((1 : Rat) / 4) * distSq x (vsmul 2 v) := by
        unfold distSq normSq dot vsub vsmul
        have : (fun i : Fin d => ((1 : Rat) / 2 * x i - v i) * ((1 : Rat) / 2 * x i - v i)) =
            (fun i => ((1 : Rat) / 4) * ((x i - 2 * v i) * (x i - 2 * v i))) := by funext i; grind
        rw [this, sumFin_mul_left]
      rw [hn, hd] at h1; grind
  rw [hscale, voronoi_Z_iff]
  constructor
  · intro h i; have := h i; simp [vsmul] at this; grind
  · intro h i; have := h i; simp [vsmul]; grind

/-- **CONTRAST THEOREM (`2*Z^d subset Z^d` IS an Exact Shifted Voronoi Rep-Tile on `Q^d`):**
    For EVERY dimension `d`, with shift `s = (1/2) * 1` and coset set `{0, 1}^d`:
    `(1/2)*1 + V(2*Z^d)` equals the exact union `⋃_{r in {0,1}^d} (r + V(Z^d))`
    (zero Voronoi mismatch `delta_rep = 0`, zero granular excess distortion `0.000 dB`)! -/
theorem zd_dyadic_voronoi_reptile (d : Nat) (x : Vec d) :
    VoronoiCell (InScaled 2 (InZ d)) (fun i => x i - (1 : Rat) / 2) ↔
    ∃ r : Fin d → Bool, VoronoiCell (InZ d) (fun i => x i - (if r i then 1 else 0)) := by
  rw [voronoi_twoZ_iff]
  constructor
  · intro h
    refine ⟨fun i => decide ((1 : Rat) / 2 ≤ x i), ?_⟩
    rw [voronoi_Z_iff]
    intro i
    have hi := h i
    by_cases hc : (1 : Rat) / 2 ≤ x i
    · simp [hc]; grind
    · simp [hc]; grind
  · rintro ⟨r, hr⟩
    rw [voronoi_Z_iff] at hr
    intro i
    have hi := hr i
    cases hri : r i <;> simp [hri] at hi <;> grind

/-- Pairwise strict-interior disjointness of the `2^d` unit-cube tiles in `zd_dyadic_voronoi_reptile`:
    no point `x : Vec d` lies in the strict Voronoi interior of two distinct tiles `r1 ≠ r2`. -/
theorem zd_dyadic_voronoi_reptile_disjoint (d : Nat) (x : Vec d) (r1 r2 : Fin d → Bool)
    (h1 : StrictVoronoiCell (InZ d) (fun i => x i - (if r1 i then 1 else 0)))
    (h2 : StrictVoronoiCell (InZ d) (fun i => x i - (if r2 i then 1 else 0))) :
    r1 = r2 := by
  have hstrict : ∀ (y : Vec d), StrictVoronoiCell (InZ d) y →
      ∀ i : Fin d, -((1 : Rat) / 2) < y i ∧ y i < (1 : Rat) / 2 := by
    intro y hy i
    have hstep : ∀ (s : Rat), (s = 1 ∨ s = -1) → 2 * (y i * s) < 1 := by
      intro s hs
      let e : Vec d := fun j => if j = i then s else 0
      have heZ : InZ d e := fun j => by
        dsimp [e]; by_cases hji : j = i
        · rcases hs with rfl | rfl
          · exact ⟨1, by simp [hji]⟩
          · exact ⟨-1, by simp [hji]⟩
        · exact ⟨0, by simp [hji]⟩
      have hene : e ≠ vzero d := fun heq => by
        have hi := congrFun heq i; dsimp [e, vzero] at hi; simp at hi
        rcases hs with rfl | rfl <;> grind
      have hlt := hy e heZ hene
      rw [distSq_expand] at hlt
      have hdot : dot y e = y i * s := by
        unfold dot
        rw [sumFin_single i _ (fun j hj => by dsimp [e]; simp [hj])]
        dsimp [e]; simp
      have hnorm : normSq e = 1 := by
        unfold normSq dot
        rw [sumFin_single i _ (fun j hj => by dsimp [e]; simp [hj])]
        dsimp [e]; simp; rcases hs with rfl | rfl <;> grind
      rw [hdot, hnorm] at hlt; grind
    have hp := hstep 1 (Or.inl rfl)
    have hm := hstep (-1) (Or.inr rfl)
    grind
  have hb1 := hstrict _ h1
  have hb2 := hstrict _ h2
  funext i
  have hi1 := hb1 i; have hi2 := hb2 i
  cases hr1 : r1 i <;> cases hr2 : r2 i <;> simp [hr1, hr2] at hi1 hi2 <;> grind

-- ============================================================================
-- PART 4: Sharp Quantitative Fine-First Excess-MSE Lower Bounds (All Shifts!)
-- ============================================================================

private theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

/-- Helper: for any integer `a`, `a^2 % 2 = a % 2`. -/
private theorem int_sq_mod2 (a : Int) : (a * a) % 2 = a % 2 := by
  have : a % 2 = 0 ∨ a % 2 = 1 := by omega
  rcases this with h | h
  · have : ∃ k, a = 2 * k := ⟨a / 2, by omega⟩
    rcases this with ⟨k, rfl⟩
    have : (2 * k) * (2 * k) = 4 * (k * k) := by grind
    omega
  · have : ∃ k, a = 2 * k + 1 := ⟨a / 2, by omega⟩
    rcases this with ⟨k, rfl⟩
    have : (2 * k + 1) * (2 * k + 1) = 4 * (k * k) + 4 * k + 1 := by grind
    omega

private theorem int_sq_ge_one_int (a : Int) (ha : a ≠ 0) : 1 ≤ a * a := by
  by_cases h : 0 < a
  · have := Int.mul_nonneg (show 0 ≤ a - 1 by omega) (show 0 ≤ a + 1 by omega); grind
  · have := Int.mul_nonneg (show 0 ≤ -a - 1 by omega) (show 0 ≤ -a + 1 by omega); grind

/-- Minimum squared norm of `D_4` is `2`: every nonzero `v in D_4` has `normSq v >= 2`. -/
theorem d4_min_normSq (v : Vec4) (hv : InD4 v) (hne : v ≠ vzero 4) : 2 ≤ normSq v := by
  rcases hv with ⟨z, hz, hpar⟩
  have hex : ∃ p : Fin 4, z p ≠ 0 := by
    refine Classical.byContradiction (fun hall => ?_)
    apply hne; funext i
    have hzi : z i = 0 := Classical.byContradiction (fun h => hall ⟨i, h⟩)
    rw [hz i, hzi]; rfl
  rcases hex with ⟨p, hp⟩
  have hp1 := int_sq_ge_one_int (z p) hp
  have h0 := int_sq_nonneg (z 0); have h1 := int_sq_nonneg (z 1)
  have h2 := int_sq_nonneg (z 2); have h3 := int_sq_nonneg (z 3)
  have hge1 : (1 : Int) ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
    exact fin4_forall (P := fun q => 1 ≤ z q * z q → 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3)
      (fun _ => by omega) (fun _ => by omega) (fun _ => by omega) (fun _ => by omega) p hp1
  have heven : (z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3) % 2 = 0 := by
    have p0 := int_sq_mod2 (z 0); have p1 := int_sq_mod2 (z 1)
    have p2 := int_sq_mod2 (z 2); have p3 := int_sq_mod2 (z 3)
    omega
  have hge2 : (2 : Int) ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by omega
  have hq : ((2 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
    Rat.intCast_le_intCast.mpr hge2
  simp only [Rat.intCast_add, Rat.intCast_mul] at hq
  unfold normSq dot; rw [sumFin4]; simp [hz]; exact hq

/-- Minimum squared norm of `E_8` is `2`: every nonzero `v in E_8` has `normSq v >= 2`. -/
theorem e8_min_normSq (v : Vec8) (hv : InE8 v) (hne : v ≠ vzero 8) : 2 ≤ normSq v := by
  rcases hv with ⟨z, hz, hpar⟩ | ⟨z, hz, hpar⟩
  · have hex : ∃ p : Fin 8, z p ≠ 0 := by
      refine Classical.byContradiction (fun hall => ?_)
      apply hne; funext i
      have hzi : z i = 0 := Classical.byContradiction (fun h => hall ⟨i, h⟩)
      rw [hz i, hzi]; rfl
    rcases hex with ⟨p, hp⟩
    have hp1 := int_sq_ge_one_int (z p) hp
    have h0 := int_sq_nonneg (z 0); have h1 := int_sq_nonneg (z 1)
    have h2 := int_sq_nonneg (z 2); have h3 := int_sq_nonneg (z 3)
    have h4 := int_sq_nonneg (z 4); have h5 := int_sq_nonneg (z 5)
    have h6 := int_sq_nonneg (z 6); have h7 := int_sq_nonneg (z 7)
    have hge1 : (1 : Int) ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                          z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
      exact fin8_forall (P := fun q => 1 ≤ z q * z q →
          1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
              z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7)
        (fun _ => by omega) (fun _ => by omega) (fun _ => by omega) (fun _ => by omega)
        (fun _ => by omega) (fun _ => by omega) (fun _ => by omega) (fun _ => by omega) p hp1
    have heven : (z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                  z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7) % 2 = 0 := by
      have p0 := int_sq_mod2 (z 0); have p1 := int_sq_mod2 (z 1); have p2 := int_sq_mod2 (z 2); have p3 := int_sq_mod2 (z 3)
      have p4 := int_sq_mod2 (z 4); have p5 := int_sq_mod2 (z 5); have p6 := int_sq_mod2 (z 6); have p7 := int_sq_mod2 (z 7)
      omega
    have hge2 : (2 : Int) ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                          z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by omega
    have hq : ((2 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hge2
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    unfold normSq dot; rw [sumFin8]; simp [hz]; exact hq
  · have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := by
      intro i
      have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
      rw [hvi]
      have hzi : (0 : Rat) ≤ (z i : Rat) * ((z i : Rat) + 1) := by
        have hi : (0 : Int) ≤ z i * (z i + 1) := by
          by_cases h : 0 ≤ z i
          · exact Int.mul_nonneg h (by omega)
          · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
        have hq : ((0 : Int) : Rat) ≤ ((z i * (z i + 1) : Int) : Rat) := Rat.intCast_le_intCast.mpr hi
        simp only [Rat.intCast_mul, Rat.intCast_add] at hq; exact hq
      grind
    unfold normSq dot
    have hsum := sumFin_le_sumFin (fun _ : Fin 8 => (1 : Rat) / 4) (fun i => v i * v i) hterm
    rw [sumFin_const] at hsum
    have h8 : ((8 : Nat) : Rat) * ((1 : Rat) / 4) = 2 := by grind
    rw [h8] at hsum; exact hsum

/-- `D_4` is closed under subtraction. -/
theorem inD4_sub (x y : Vec4) (hx : InD4 x) (hy : InD4 y) : InD4 (vsub x y) := by
  rcases hx with ⟨zx, hzx, hpx⟩; rcases hy with ⟨zy, hzy, hpy⟩
  exact ⟨fun i => zx i - zy i, fun i => by simp [vsub, hzx, hzy], by dsimp only; omega⟩

/-- **Exact Variance-Pairwise-Distance Identity:**
    For ANY `M >= 1` points `C : Fin M → Vec d`,
    `2 * M * M * variance C = sum_i sum_j distSq (C i) (C j)`. -/
theorem two_M_sq_variance_eq_pairwise {M d : Nat} (hM : M ≠ 0) (C : Fin M → Vec d) :
    2 * (M : Rat) * (M : Rat) * variance C =
      sumFin (fun i : Fin M => sumFin (fun j : Fin M => distSq (C i) (C j))) := by
  have hMrat : (M : Rat) ≠ 0 := by
    intro h
    have h0 : ((M : Int) : Rat) = ((0 : Int) : Rat) := by simpa using h
    have := Rat.intCast_inj.mp h0
    omega
  -- Prove coordinate-by-coordinate (swap sum over Fin d to the outside!)
  have h1d : ∀ a : Fin M → Rat,
      let μ := sumFin a / (M : Rat)
      2 * (M : Rat) * sumFin (fun i => (a i - μ) * (a i - μ)) =
      sumFin (fun i => sumFin (fun j => (a i - a j) * (a i - a j))) := by
    intro a μ
    have hS : sumFin a = (M : Rat) * μ := by
      dsimp [μ]; rw [Rat.mul_comm, Rat.div_mul_cancel (hb := hMrat)]
    -- LHS: sum_i (a_i - μ)^2 = sum_i a_i^2 - 2 μ sum_i a_i + M μ^2 = sum_i a_i^2 - M μ^2
    have hlhs : sumFin (fun i => (a i - μ) * (a i - μ)) =
        sumFin (fun i => a i * a i) - (M : Rat) * (μ * μ) := by
      have h : (fun i => (a i - μ) * (a i - μ)) = (fun i => (a i * a i - (2 * μ) * a i) + μ * μ) := by
        funext i; grind
      rw [h, sumFin_add, sumFin_sub, sumFin_mul_left, sumFin_const, hS]; grind
    -- RHS: sum_i sum_j (a_i^2 - 2 a_i a_j + a_j^2) = 2 M sum_i a_i^2 - 2 (sum a)^2
    have hrhs : sumFin (fun i => sumFin (fun j => (a i - a j) * (a i - a j))) =
        2 * (M : Rat) * sumFin (fun i => a i * a i) - 2 * (sumFin a * sumFin a) := by
      have hinner : ∀ i : Fin M,
          sumFin (fun j => (a i - a j) * (a i - a j)) =
          (M : Rat) * (a i * a i) - 2 * a i * sumFin a + sumFin (fun j => a j * a j) := by
        intro i
        have h : (fun j => (a i - a j) * (a i - a j)) =
            (fun j => (a i * a i - (2 * a i) * a j) + a j * a j) := by funext j; grind
        rw [h, sumFin_add, sumFin_sub, sumFin_const, sumFin_mul_left]
      have heq : (fun i => sumFin (fun j => (a i - a j) * (a i - a j))) =
          (fun i => ((M : Rat) * (a i * a i) - a i * (2 * sumFin a)) + sumFin (fun j => a j * a j)) := by
        funext i; rw [hinner i]; grind
      rw [heq, sumFin_add, sumFin_sub, sumFin_mul_left, sumFin_mul_right, sumFin_const]; grind
    rw [hlhs, hrhs, hS]; grind
  -- Sum the 1D identity over k : Fin d!
  have hvar : (M : Rat) * variance C = sumFin (fun i => distSq (C i) (centroid C)) := by
    unfold variance; rw [Rat.mul_comm, Rat.div_mul_cancel (hb := hMrat)]
  have hLHS : 2 * (M : Rat) * (M : Rat) * variance C =
      sumFin (fun k : Fin d => 2 * (M : Rat) * sumFin (fun i : Fin M => (C i k - centroid C k) * (C i k - centroid C k))) := by
    have hswap : sumFin (fun i : Fin M => distSq (C i) (centroid C)) =
        sumFin (fun k : Fin d => sumFin (fun i : Fin M => (C i k - centroid C k) * (C i k - centroid C k))) := by
      unfold distSq normSq dot vsub
      exact sumFin_swap _
    rw [show 2 * (M : Rat) * (M : Rat) * variance C = (2 * (M : Rat)) * ((M : Rat) * variance C) by grind]
    rw [hvar, hswap, ← sumFin_mul_left]
  have hRHS : sumFin (fun i : Fin M => sumFin (fun j : Fin M => distSq (C i) (C j))) =
      sumFin (fun k : Fin d => sumFin (fun i : Fin M => sumFin (fun j : Fin M => (C i k - C j k) * (C i k - C j k)))) := by
    unfold distSq normSq dot vsub
    have h1 : (fun i : Fin M => sumFin (fun j : Fin M => sumFin (fun k : Fin d => (C i k - C j k) * (C i k - C j k)))) =
              (fun i : Fin M => sumFin (fun k : Fin d => sumFin (fun j : Fin M => (C i k - C j k) * (C i k - C j k)))) := by
      funext i; exact sumFin_swap _
    rw [h1, sumFin_swap]
  rw [hLHS, hRHS]
  congr 1; funext k
  exact h1d (fun i => C i k)

/-- Helper: double sum of `(if i = j then 0 else c)` over `Fin M × Fin M` equals `M * (M - 1) * c`. -/
private theorem sumFin_offdiag_const (M : Nat) (c : Rat) :
    sumFin (fun i : Fin M => sumFin (fun j : Fin M => if i = j then (0 : Rat) else c)) =
      (M : Rat) * ((M : Rat) - 1) * c := by
  have hrow : ∀ i : Fin M, sumFin (fun j : Fin M => if i = j then (0 : Rat) else c) = ((M : Rat) - 1) * c := by
    intro i
    have hsplit : (fun j : Fin M => if i = j then (0 : Rat) else c) =
                  (fun j : Fin M => c - (if j = i then c else 0)) := by
      funext j; by_cases h : i = j
      · subst h; simp; grind
      · have h' : j ≠ i := fun heq => h heq.symm; simp [h, h']; grind
    rw [hsplit, sumFin_sub, sumFin_const]
    have h1 : sumFin (fun j : Fin M => if j = i then c else 0) = c := by
      rw [sumFin_single i _ (fun j hj => by simp [hj])]; simp
    rw [h1]; grind
  have heq : (fun i : Fin M => sumFin (fun j : Fin M => if i = j then (0 : Rat) else c)) =
             (fun _ : Fin M => ((M : Rat) - 1) * c) := funext hrow
  rw [heq, sumFin_const]; grind

/-- **UNIVERSAL PAIRWISE VARIANCE LOWER BOUND:**
    For ANY `M >= 1` points `C : Fin M → Vec d` with pairwise squared distances `>= lam2`:
    `((M - 1) / (2 * M)) * lam2 <= variance C`. -/
theorem variance_ge_of_min_distSq {M d : Nat} (hM : M ≠ 0) (lam2 : Rat) (C : Fin M → Vec d)
    (hdist : ∀ i j : Fin M, i ≠ j → lam2 ≤ distSq (C i) (C j)) :
    (((M : Rat) - 1) / (2 * (M : Rat))) * lam2 ≤ variance C := by
  have hMpos : (0 : Rat) < (M : Rat) := by
    have : (0 : Int) < (M : Int) := by omega
    exact Rat.intCast_lt_intCast.mpr this
  have hlow : (M : Rat) * ((M : Rat) - 1) * lam2 ≤
      sumFin (fun i : Fin M => sumFin (fun j : Fin M => distSq (C i) (C j))) := by
    rw [← sumFin_offdiag_const M lam2]
    apply sumFin_le_sumFin; intro i
    apply sumFin_le_sumFin; intro j
    by_cases hij : i = j
    · subst hij; simp [distSq, normSq, dot, vsub]; rw [show (fun k : Fin d => (C i k - C i k) * (C i k - C i k)) = (fun _ => 0) by funext k; grind, sumFin_zero]; grind
    · simp [hij]; exact hdist i j hij
  rw [← two_M_sq_variance_eq_pairwise hM C] at hlow
  -- Divide both sides by 2*M*M > 0:
  have hden : (0 : Rat) < 2 * (M : Rat) * (M : Rat) := Rat.mul_pos (Rat.mul_pos (by decide) hMpos) hMpos
  have h2m : (2 * (M : Rat)) ≠ 0 := by grind
  have hmul : (2 * (M : Rat) * (M : Rat)) * ((((M : Rat) - 1) / (2 * (M : Rat))) * lam2) =
      (M : Rat) * ((M : Rat) - 1) * lam2 := by
    have h1 : (2 * (M : Rat)) * (((M : Rat) - 1) / (2 * (M : Rat))) = (M : Rat) - 1 := by
      rw [Rat.mul_comm, Rat.div_mul_cancel (hb := h2m)]
    calc (2 * (M : Rat) * (M : Rat)) * ((((M : Rat) - 1) / (2 * (M : Rat))) * lam2)
        = (M : Rat) * ((2 * (M : Rat)) * (((M : Rat) - 1) / (2 * (M : Rat)))) * lam2 := by grind
      _ = (M : Rat) * ((M : Rat) - 1) * lam2 := by rw [h1]
  rw [← hmul] at hlow
  refine Classical.byContradiction (fun hlt => ?_)
  have hlt' : variance C < (((M : Rat) - 1) / (2 * (M : Rat))) * lam2 := by grind
  have hmul_lt := Rat.mul_lt_mul_of_pos_left hlt' hden
  grind

/-- External classical Conway-Sloane (1982) continuous Voronoi second moment
    `sigma_vor^2(D_4) = E_{V(D_4)}[||u||^2] = 13/30` (hardcoded constant; NOT Lebesgue-integrated in Lean). -/
def sigmaVorSq_D4 : Rat := 13 / 30

/-- External classical Conway-Sloane (1982) continuous Voronoi second moment
    `sigma_vor^2(E_8) = 8 * G(E_8) = 929/1620` (hardcoded constant; NOT Lebesgue-integrated in Lean). -/
def sigmaVorSq_E8 : Rat := 929 / 1620

/-- **PURE-LEAN DISCRETE THEOREM (Sharp 4-Point Variance Floor on `D_4` — ZERO External Constants):**
    Every 4 distinct points `C : Fin 4 → Vec4` in `D_4` satisfy `variance C >= 3/4`
    (SHARP: attained with exact equality by `d4CosetRep` in `phi4_D4_variance_sharp`). -/
theorem d4_4pt_variance_ge_three_fourths (C : Fin 4 → Vec4)
    (hmem : ∀ i : Fin 4, InD4 (C i))
    (hinj : ∀ i j : Fin 4, i ≠ j → C i ≠ C j) :
    (3 : Rat) / 4 ≤ variance C := by
  have hbd := variance_ge_of_min_distSq (by decide) 2 C (fun i j hij => by
    have hsub := inD4_sub (C i) (C j) (hmem i) (hmem j)
    have hne : vsub (C i) (C j) ≠ vzero 4 := by
      intro h; apply hinj i j hij; funext k
      have hk := congrFun h k; simp [vsub, vzero] at hk; grind
    exact d4_min_normSq _ hsub hne)
  have heq : ((((4 : Nat) : Rat) - 1) / (2 * ((4 : Nat) : Rat))) * 2 = (3 : Rat) / 4 := by grind
  rwa [heq] at hbd

/-- **COROLLARY (Sharp Excess-MSE Obstruction for `phi4(D_4) subset D_4`):**
    Combines pure-Lean `d4_4pt_variance_ge_three_fourths` with the external Conway-Sloane constant
    `sigmaVorSq_D4 = 13/30` and the high-rate uniform Fine-First parallel-axis formula:
    1. `Var(C) >= 3/4` (pure Lean, sharp via `d4CosetRep`),
    2. Fine-First coarse NSM excess ratio `>= 71/52` (`+1.3526 dB`),
    3. Strictly worse than `G(Z^4) = 1/12` (`G_FF^2 >= 5041/460800 > 1/144`). -/
theorem phi4_D4_sharp_excess_mse (C : Fin 4 → Vec4)
    (hmem : ∀ i : Fin 4, InD4 (C i))
    (hinj : ∀ i j : Fin 4, i ≠ j → C i ≠ C j) :
    (3 : Rat) / 4 ≤ variance C ∧
    (71 : Rat) / 52 ≤ (variance C + sigmaVorSq_D4) / (2 * sigmaVorSq_D4) ∧
    ((1 : Rat) / 12) * ((1 : Rat) / 12) <
      ((variance C + sigmaVorSq_D4) * (variance C + sigmaVorSq_D4)) / 128 := by
  have hvar : (3 : Rat) / 4 ≤ variance C := d4_4pt_variance_ge_three_fourths C hmem hinj
  refine ⟨hvar, ?_, ?_⟩
  · unfold sigmaVorSq_D4; grind
  · unfold sigmaVorSq_D4
    have hsq : ((3 : Rat) / 4 + 13 / 30) * ((3 : Rat) / 4 + 13 / 30) ≤
               (variance C + 13 / 30) * (variance C + 13 / 30) := by
      have h1 := Rat.mul_nonneg (show 0 ≤ variance C - 3 / 4 by grind)
                                (show 0 ≤ variance C + 3 / 4 + 2 * (13 / 30) by grind)
      grind
    grind

/-- Sharpness witness: `d4CosetRep` achieves EXACT equality `variance d4CosetRep = 3/4`. -/
theorem phi4_D4_variance_sharp : variance d4CosetRep = (3 : Rat) / 4 := by
  have hc : centroid d4CosetRep = tuple4 (1 / 2) (1 / 2) (1 / 2) 0 := by
    funext j
    exact fin4_forall (P := fun k => centroid d4CosetRep k = tuple4 (1 / 2) (1 / 2) (1 / 2) 0 k)
      (by unfold centroid; rw [sumFin4]; simp [d4CosetRep]; grind)
      (by unfold centroid; rw [sumFin4]; simp [d4CosetRep]; grind)
      (by unfold centroid; rw [sumFin4]; simp [d4CosetRep]; grind)
      (by unfold centroid; rw [sumFin4]; simp [d4CosetRep]; grind) j
  unfold variance
  rw [hc, sumFin4]
  have hd : ∀ k : Fin 4, distSq (d4CosetRep k) (tuple4 (1 / 2) (1 / 2) (1 / 2) 0) = 3 / 4 :=
    fin4_forall
      (by unfold distSq normSq dot vsub; rw [sumFin4]; simp [d4CosetRep]; grind)
      (by unfold distSq normSq dot vsub; rw [sumFin4]; simp [d4CosetRep]; grind)
      (by unfold distSq normSq dot vsub; rw [sumFin4]; simp [d4CosetRep]; grind)
      (by unfold distSq normSq dot vsub; rw [sumFin4]; simp [d4CosetRep]; grind)
  rw [hd 0, hd 1, hd 2, hd 3]; grind

/-- **THEOREM (Quantitative Excess-MSE Obstruction for `phi8(E_8) subset E_8`, ALL Shifts & Cosets):**
    For EVERY 16 distinct points `C : Fin 16 → Vec8` in `E_8` (hence EVERY shift `s` and EVERY
    coset selection of `E_8 / phi8(E_8)`):
    1. `Var(C) >= 15/16` (pure-Lean unconditional; tightened to the sharp `Var(C) >= 1` in
       `e8_16pt_variance_ge_one` and `phi8_E8_sharp_excess_mse` below!),
    2. Fine-First coarse NSM excess ratio `>= 9791/7432` (`+1.1972 dB` unconditional under the
       classical Conway-Sloane 1982 external Voronoi second-moment constant
       `sigmaVorSq_E8 := 929/1620`; tightened to the sharp `>= 2549/1858`, `+1.3732 dB`, below),
    3. Strictly WORSE than scalar `Z^8`: `G_FF = (Var(C) + 929/1620) / 16 >= 9791/103680 > 1/12 = G(Z^8)`
       (`+0.543 dB` worse than `Z^8`!). -/
theorem phi8_E8_excess_mse (C : Fin 16 → Vec8)
    (hmem : ∀ i : Fin 16, InE8 (C i))
    (hinj : ∀ i j : Fin 16, i ≠ j → C i ≠ C j) :
    (15 : Rat) / 16 ≤ variance C ∧
    (9791 : Rat) / 7432 ≤ (variance C + sigmaVorSq_E8) / (2 * sigmaVorSq_E8) ∧
    (1 : Rat) / 12 < (variance C + sigmaVorSq_E8) / 16 := by
  have hvar : (15 : Rat) / 16 ≤ variance C := by
    have hbd := variance_ge_of_min_distSq (by decide) 2 C (fun i j hij => by
      have hsub := inE8_sub (C i) (C j) (hmem i) (hmem j)
      have hne : vsub (C i) (C j) ≠ vzero 8 := by
        intro h; apply hinj i j hij; funext k
        have hk := congrFun h k; simp [vsub, vzero] at hk; grind
      exact e8_min_normSq _ hsub hne)
    have heq : ((((16 : Nat) : Rat) - 1) / (2 * ((16 : Nat) : Rat))) * 2 = (15 : Rat) / 16 := by grind
    rwa [heq] at hbd
  refine ⟨hvar, ?_, ?_⟩
  · unfold sigmaVorSq_E8; grind
  · unfold sigmaVorSq_E8; grind

private def sumFinInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFinInt (fun i : Fin n => f i.castSucc) + f (Fin.last n)

private theorem sumFin_intCast {n : Nat} (f : Fin n → Int) :
    sumFin (fun i => (f i : Rat)) = (sumFinInt f : Rat) := by
  induction n with
  | zero => simp [sumFin, sumFinInt]
  | succ k ih => simp only [sumFin, sumFinInt, ih, Rat.intCast_add]

private def rbar4Int : Fin 8 → Int := tuple8 (-3) (-1) (-1) 1 1 (-1) 1 (-1)

private theorem e8Coset_centroid_int :
    ∀ j : Fin 8, sumFinInt (fun k : Fin 16 => e8Coset2Int k j) = 8 * rbar4Int j := by
  decide

private theorem e8Coset_distSq_int :
    ∀ k : Fin 16, sumFinInt (fun j : Fin 8 => (2 * e8Coset2Int k j - rbar4Int j) * (2 * e8Coset2Int k j - rbar4Int j)) = 16 := by
  decide

/-- Optimal deep-hole cross-polytope witness: `e8CosetRep` achieves `variance = 1`
    (exact ratio `2549/1858`, `+1.3732 dB`!). -/
theorem phi8_E8_cross_polytope_variance :
    variance e8CosetRep = 1 ∧
    (variance e8CosetRep + sigmaVorSq_E8) / (2 * sigmaVorSq_E8) = 2549 / 1858 := by
  let rbar : Vec8 := fun j => (rbar4Int j : Rat) / 4
  have hc : centroid e8CosetRep = rbar := by
    funext j
    unfold centroid e8CosetRep
    have hmul : sumFin (fun k : Fin 16 => (e8Coset2Int k j : Rat) / 2) =
                ((1 : Rat) / 2) * sumFin (fun k : Fin 16 => (e8Coset2Int k j : Rat)) := by
      rw [← sumFin_mul_left]; congr 1; funext k; grind
    rw [hmul, sumFin_intCast, e8Coset_centroid_int j, Rat.intCast_mul]
    dsimp [rbar]; grind
  have hd : ∀ k : Fin 16, distSq (e8CosetRep k) rbar = 1 := by
    intro k
    unfold distSq normSq dot vsub e8CosetRep
    have hscaled : (fun j : Fin 8 => ((e8Coset2Int k j : Rat) / 2 - rbar j) * ((e8Coset2Int k j : Rat) / 2 - rbar j)) =
                   (fun j : Fin 8 => ((1 : Rat) / 16) * (((2 * e8Coset2Int k j - rbar4Int j) * (2 * e8Coset2Int k j - rbar4Int j) : Int) : Rat)) := by
      funext j
      simp only [rbar, Rat.intCast_mul, Rat.intCast_sub]
      have h2 : ((2 : Int) : Rat) = 2 := rfl
      rw [h2]; grind
    rw [hscaled, sumFin_mul_left, sumFin_intCast, e8Coset_distSq_int k]
    grind
  have hvar : variance e8CosetRep = 1 := by
    unfold variance
    rw [hc]
    have h1 : (fun k : Fin 16 => distSq (e8CosetRep k) rbar) = (fun _ : Fin 16 => (1 : Rat)) := funext hd
    rw [h1, sumFin_const]
    grind
  refine ⟨hvar, ?_⟩
  rw [hvar]; unfold sigmaVorSq_E8; grind

-- ============================================================================
-- PART 5A: Exact Covering Radius Bounds (R(D_4)^2 <= 1, R(E_8)^2 <= 1) &
--          Universal Rep-Tile Impossibility for phi4(D_4) and phi8(E_8)
-- ============================================================================

/-- Helper: sign `rsgn a in {-1, +1}` satisfying `a * rsgn a = rabs a`. -/
private def rsgn (a : Rat) : Int := if 0 ≤ a then 1 else -1

private theorem mul_rsgn_eq_rabs (a : Rat) : a * (rsgn a : Rat) = rabs a := by
  unfold rsgn rabs; split <;> grind

private theorem rsgn_sq (a : Rat) : (rsgn a : Rat) * (rsgn a : Rat) = 1 := by
  unfold rsgn; split <;> grind

/-- Pure algebraic core for `R(D_4)^2 <= 1` on sorted non-negative 4-tuples. -/
private theorem d4_sorted_normSq_le_one (a0 a1 a2 a3 : Rat)
    (h01 : a1 ≤ a0) (h12 : a2 ≤ a1) (h23 : a3 ≤ a2) (h3 : 0 ≤ a3)
    (hpair : a0 + a1 ≤ 1) (hsum : a0 + a1 + a2 + a3 ≤ 2) :
    a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 ≤ 1 := by
  by_cases hhalf : a0 ≤ (1 : Rat) / 2
  · have t0 : a0 * a0 ≤ (1 : Rat) / 4 := by
      have := Rat.mul_nonneg (show 0 ≤ (1 : Rat) / 2 - a0 by grind) (show 0 ≤ (1 : Rat) / 2 + a0 by grind); grind
    have t1 : a1 * a1 ≤ (1 : Rat) / 4 := by
      have := Rat.mul_nonneg (show 0 ≤ (1 : Rat) / 2 - a1 by grind) (show 0 ≤ (1 : Rat) / 2 + a1 by grind); grind
    have t2 : a2 * a2 ≤ (1 : Rat) / 4 := by
      have := Rat.mul_nonneg (show 0 ≤ (1 : Rat) / 2 - a2 by grind) (show 0 ≤ (1 : Rat) / 2 + a2 by grind); grind
    have t3 : a3 * a3 ≤ (1 : Rat) / 4 := by
      have := Rat.mul_nonneg (show 0 ≤ (1 : Rat) / 2 - a3 by grind) (show 0 ≤ (1 : Rat) / 2 + a3 by grind); grind
    grind
  · have h2 : a2 * a2 ≤ a1 * a2 := by have := Rat.mul_nonneg (show 0 ≤ a1 - a2 by grind) (show 0 ≤ a2 by grind); grind
    have h3' : a3 * a3 ≤ a1 * a3 := by have := Rat.mul_nonneg (show 0 ≤ a1 - a3 by grind) (show 0 ≤ a3 by grind); grind
    have hprod : a1 * (a1 + a2 + a3) ≤ (1 - a0) * (2 - a0) := by
      have p1 : a1 * (a1 + a2 + a3) ≤ (1 - a0) * (a1 + a2 + a3) := by
        have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a1 by grind) (show 0 ≤ a1 + a2 + a3 by grind); grind
      have p2 : (1 - a0) * (a1 + a2 + a3) ≤ (1 - a0) * (2 - a0) := by
        have := Rat.mul_nonneg (show 0 ≤ 1 - a0 by grind) (show 0 ≤ (2 - a0) - (a1 + a2 + a3) by grind); grind
      grind
    have hpoly : a0 * a0 + (1 - a0) * (2 - a0) ≤ 1 := by
      have := Rat.mul_nonneg (show 0 ≤ 1 - a0 by grind) (show 0 ≤ 2 * a0 - 1 by grind); grind
    grind

/-- Unsorted 4-variable version: sort 4 rationals via 5 compare-swaps (sorting network!). -/
private theorem d4_unsorted_normSq_le_one (b0 b1 b2 b3 : Rat)
    (hb0 : 0 ≤ b0) (hb1 : 0 ≤ b1) (hb2 : 0 ≤ b2) (hb3 : 0 ≤ b3)
    (hp01 : b0 + b1 ≤ 1) (hp02 : b0 + b2 ≤ 1) (hp03 : b0 + b3 ≤ 1)
    (hp12 : b1 + b2 ≤ 1) (hp13 : b1 + b3 ≤ 1) (hp23 : b2 + b3 ≤ 1)
    (_hsum : b0 + b1 + b2 + b3 ≤ 2) :
    b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3 ≤ 1 := by
  -- 2-element swap preserves sum, pairwise <= 1, and sum of squares!
  -- Simply branch on max pair (4 choices for max, 3 for 2nd, 2 for 3rd -> 24 tiny branches, or 5 swaps!)
  -- Even cleaner: prove a 2-step swap helper that preserves ALL pairwise inequalities + sum + normSq!
  let c0 := if b1 ≤ b0 then b0 else b1
  let c1 := if b1 ≤ b0 then b1 else b0
  let c2 := if b3 ≤ b2 then b2 else b3
  let c3 := if b3 ≤ b2 then b3 else b2
  -- Now c0 >= c1, c2 >= c3; compare (c0, c2) and (c1, c3), then (mid1, mid2):
  let d0 := if c2 ≤ c0 then c0 else c2
  let d2 := if c2 ≤ c0 then c2 else c0
  let d1 := if c3 ≤ c1 then c1 else c3
  let d3 := if c3 ≤ c1 then c3 else c1
  let a0 := d0
  let a1 := if d2 ≤ d1 then d1 else d2
  let a2 := if d2 ≤ d1 then d2 else d1
  let a3 := d3
  have ha01 : a1 ≤ a0 := by dsimp [a0, a1, d0, d1, d2, d3, c0, c1, c2, c3]; grind
  have ha12 : a2 ≤ a1 := by dsimp [a1, a2, d1, d2, c0, c1, c2, c3]; grind
  have ha23 : a3 ≤ a2 := by dsimp [a2, a3, d1, d2, d3, c0, c1, c2, c3]; grind
  have ha3 : 0 ≤ a3 := by dsimp [a3, d3, c1, c3]; grind
  have hapair : a0 + a1 ≤ 1 := by dsimp [a0, a1, d0, d1, d2, c0, c1, c2, c3]; grind
  have hasum : a0 + a1 + a2 + a3 ≤ 2 := by dsimp [a0, a1, a2, a3, d0, d1, d2, d3, c0, c1, c2, c3]; grind
  have hsq : a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3 := by
    have h1 : c0 * c0 + c1 * c1 = b0 * b0 + b1 * b1 := by dsimp [c0, c1]; split <;> grind
    have h2 : c2 * c2 + c3 * c3 = b2 * b2 + b3 * b3 := by dsimp [c2, c3]; split <;> grind
    have h3 : d0 * d0 + d2 * d2 = c0 * c0 + c2 * c2 := by dsimp [d0, d2]; split <;> grind
    have h4 : d1 * d1 + d3 * d3 = c1 * c1 + c3 * c3 := by dsimp [d1, d3]; split <;> grind
    have h5 : a1 * a1 + a2 * a2 = d1 * d1 + d2 * d2 := by dsimp [a1, a2]; split <;> grind
    dsimp [a0, a3]; grind
  rw [← hsq]
  exact d4_sorted_normSq_le_one a0 a1 a2 a3 ha01 ha12 ha23 ha3 hapair hasum

/-- **THEOREM (Exact Covering Radius of `D_4`):** `R(D_4)^2 <= 1` (`= (1/2) * lambda_1(D_4)^2`). -/
theorem d4_covering_radius_sq (x : Vec4) (hx : VoronoiCell InD4 x) : normSq x ≤ 1 := by
  have hpair : ∀ i j : Fin 4, i ≠ j → rabs (x i) + rabs (x j) ≤ 1 := by
    intro i j hij
    let z : Fin 4 → Int := fun k => if k = i then rsgn (x i) else if k = j then rsgn (x j) else 0
    have hpar : (z 0 + z 1 + z 2 + z 3) % 2 = 0 := by
      have hz_sum : (z 0 + z 1 + z 2 + z 3) = rsgn (x i) + rsgn (x j) := by
        have hrat : sumFin (fun k : Fin 4 => (z k : Rat)) = (rsgn (x i) : Rat) + (rsgn (x j) : Rat) := by
          have hdecomp : (fun k : Fin 4 => (z k : Rat)) =
              (fun k => (if k = i then (rsgn (x i) : Rat) else 0) + (if k = j then (rsgn (x j) : Rat) else 0)) := by
            funext k; dsimp [z]
            by_cases hki : k = i
            · subst hki; simp [hij]; grind
            · by_cases hkj : k = j
              · subst hkj; simp [hki]; grind
              · simp [hki, hkj]; grind
          rw [hdecomp, sumFin_add,
              sumFin_single i _ (fun k hk => by simp [hk]),
              sumFin_single j _ (fun k hk => by simp [hk])]
          simp
        rw [sumFin4] at hrat
        apply Rat.intCast_inj.mp
        simp only [Rat.intCast_add]; exact hrat
      rw [hz_sum]
      unfold rsgn; split <;> split <;> decide
    have hv : InD4 (fun k => (z k : Rat)) := ⟨z, fun _ => rfl, hpar⟩
    have hle := hx _ hv
    rw [distSq_expand] at hle
    have hdot : dot x (fun k => (z k : Rat)) = rabs (x i) + rabs (x j) := by
      unfold dot
      have hdecomp : (fun k : Fin 4 => x k * (z k : Rat)) =
          (fun k => (if k = i then rabs (x i) else 0) + (if k = j then rabs (x j) else 0)) := by
        funext k; dsimp [z]
        by_cases hki : k = i
        · subst hki; simp [hij, mul_rsgn_eq_rabs]; grind
        · by_cases hkj : k = j
          · subst hkj; simp [hki, mul_rsgn_eq_rabs]; grind
          · simp [hki, hkj]; grind
      rw [hdecomp, sumFin_add,
          sumFin_single i _ (fun k hk => by simp [hk]),
          sumFin_single j _ (fun k hk => by simp [hk])]
      simp
    have hnorm : normSq (fun k : Fin 4 => (z k : Rat)) = 2 := by
      unfold normSq dot
      have hdecomp : (fun k : Fin 4 => (z k : Rat) * (z k : Rat)) =
          (fun k => (if k = i then (1 : Rat) else 0) + (if k = j then (1 : Rat) else 0)) := by
        funext k; dsimp [z]
        by_cases hki : k = i
        · subst hki; simp [hij, rsgn_sq]; grind
        · by_cases hkj : k = j
          · subst hkj; simp [hki, rsgn_sq]; grind
          · simp [hki, hkj]; grind
      rw [hdecomp, sumFin_add,
          sumFin_single i _ (fun k hk => by simp [hk]),
          sumFin_single j _ (fun k hk => by simp [hk])]
      simp; grind
    rw [hdot, hnorm] at hle; grind
  have hsum : rabs (x 0) + rabs (x 1) + rabs (x 2) + rabs (x 3) ≤ 2 := by
    let z : Fin 4 → Int := fun k => rsgn (x k)
    have hpar : (z 0 + z 1 + z 2 + z 3) % 2 = 0 := by
      dsimp [z]; unfold rsgn; split <;> split <;> split <;> split <;> decide
    have hv : InD4 (fun k => (z k : Rat)) := ⟨z, fun _ => rfl, hpar⟩
    have hle := hx _ hv
    rw [distSq_expand] at hle
    have hdot : dot x (fun k => (z k : Rat)) = rabs (x 0) + rabs (x 1) + rabs (x 2) + rabs (x 3) := by
      unfold dot; rw [sumFin4]; simp [z, mul_rsgn_eq_rabs]
    have hnorm : normSq (fun k : Fin 4 => (z k : Rat)) = 4 := by
      unfold normSq dot; rw [sumFin4]; simp [z, rsgn_sq]; grind
    rw [hdot, hnorm] at hle; grind
  have hnorm_eq : normSq x = rabs (x 0) * rabs (x 0) + rabs (x 1) * rabs (x 1) +
                             rabs (x 2) * rabs (x 2) + rabs (x 3) * rabs (x 3) := by
    unfold normSq dot; rw [sumFin4]; simp [rabs_sq]
  rw [hnorm_eq]
  exact d4_unsorted_normSq_le_one (rabs (x 0)) (rabs (x 1)) (rabs (x 2)) (rabs (x 3))
    (rabs_nonneg _) (rabs_nonneg _) (rabs_nonneg _) (rabs_nonneg _)
    (hpair 0 1 (by decide)) (hpair 0 2 (by decide)) (hpair 0 3 (by decide))
    (hpair 1 2 (by decide)) (hpair 1 3 (by decide)) (hpair 2 3 (by decide)) hsum

/-- Pure algebraic core for `R(E_8)^2 <= 1` on sorted non-negative 8-tuples
    (our 3-case exact factorization: Case A `a0 - a7 >= 1/2`, B1 `a1 + a7 <= 1/2`, B2 secant chord!). -/
private theorem e8_sorted_normSq_le_one (a0 a1 a2 a3 a4 a5 a6 a7 : Rat)
    (h01 : a1 ≤ a0) (h12 : a2 ≤ a1) (h23 : a3 ≤ a2) (h34 : a4 ≤ a3)
    (h45 : a5 ≤ a4) (h56 : a6 ≤ a5) (h67 : a7 ≤ a6) (h7 : 0 ≤ a7)
    (hpair : a0 + a1 ≤ 1)
    (hsum : a0 + a1 + a2 + a3 + a4 + a5 + a6 - a7 ≤ 2) :
    a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7 ≤ 1 := by
  by_cases hA : (1 : Rat) / 2 ≤ a0 - a7
  · -- Case A: a0 - a7 >= 1/2 => sum_{i=1}^7 a_i^2 <= (1-a0)*(2-a0+2*a7), gap = (1-a0)*(2*a0-1-2*a7) >= 0!
    have b1 : a1 * a1 ≤ (1 - a0) * a1 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a1 by grind) (show 0 ≤ a1 by grind); grind
    have b2 : a2 * a2 ≤ (1 - a0) * a2 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a2 by grind) (show 0 ≤ a2 by grind); grind
    have b3 : a3 * a3 ≤ (1 - a0) * a3 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a3 by grind) (show 0 ≤ a3 by grind); grind
    have b4 : a4 * a4 ≤ (1 - a0) * a4 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a4 by grind) (show 0 ≤ a4 by grind); grind
    have b5 : a5 * a5 ≤ (1 - a0) * a5 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a5 by grind) (show 0 ≤ a5 by grind); grind
    have b6 : a6 * a6 ≤ (1 - a0) * a6 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a6 by grind) (show 0 ≤ a6 by grind); grind
    have b7 : a7 * a7 ≤ (1 - a0) * a7 := by have := Rat.mul_nonneg (show 0 ≤ (1 - a0) - a7 by grind) (show 0 ≤ a7 by grind); grind
    have htail : (1 - a0) * (a1 + a2 + a3 + a4 + a5 + a6 + a7) ≤ (1 - a0) * (2 - a0 + 2 * a7) := by
      have := Rat.mul_nonneg (show 0 ≤ 1 - a0 by grind) (show 0 ≤ (2 - a0 + 2 * a7) - (a1 + a2 + a3 + a4 + a5 + a6 + a7) by grind); grind
    have hgap : 0 ≤ (1 - a0) * (2 * a0 - 1 - 2 * a7) :=
      Rat.mul_nonneg (show 0 ≤ 1 - a0 by grind) (show 0 ≤ 2 * a0 - 1 - 2 * a7 by grind)
    grind
  · -- Case B: a0 - a7 < 1/2 => prove sum a_i^2 <= (1/2) * (a0 + ... + a6 - a7) <= 1!
    suffices hB : a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7 ≤
                  ((1 : Rat) / 2) * (a0 + a1 + a2 + a3 + a4 + a5 + a6 - a7) by grind
    by_cases hB1 : a1 + a7 ≤ (1 : Rat) / 2
    · -- Subcase B1: for each i in {1..6}, a_i*(1/2 - a_i) >= a_7*(1/2 - a_7)!
      have c1 : a7 * ((1 : Rat) / 2 - a7) ≤ a1 * ((1 : Rat) / 2 - a1) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 - a7 by grind) (show 0 ≤ (1 : Rat) / 2 - a1 - a7 by grind); grind
      have c2 : a7 * ((1 : Rat) / 2 - a7) ≤ a2 * ((1 : Rat) / 2 - a2) := by
        have := Rat.mul_nonneg (show 0 ≤ a2 - a7 by grind) (show 0 ≤ (1 : Rat) / 2 - a2 - a7 by grind); grind
      have c3 : a7 * ((1 : Rat) / 2 - a7) ≤ a3 * ((1 : Rat) / 2 - a3) := by
        have := Rat.mul_nonneg (show 0 ≤ a3 - a7 by grind) (show 0 ≤ (1 : Rat) / 2 - a3 - a7 by grind); grind
      have c4 : a7 * ((1 : Rat) / 2 - a7) ≤ a4 * ((1 : Rat) / 2 - a4) := by
        have := Rat.mul_nonneg (show 0 ≤ a4 - a7 by grind) (show 0 ≤ (1 : Rat) / 2 - a4 - a7 by grind); grind
      have c5 : a7 * ((1 : Rat) / 2 - a7) ≤ a5 * ((1 : Rat) / 2 - a5) := by
        have := Rat.mul_nonneg (show 0 ≤ a5 - a7 by grind) (show 0 ≤ (1 : Rat) / 2 - a5 - a7 by grind); grind
      have c6 : a7 * ((1 : Rat) / 2 - a7) ≤ a6 * ((1 : Rat) / 2 - a6) := by
        have := Rat.mul_nonneg (show 0 ≤ a6 - a7 by grind) (show 0 ≤ (1 : Rat) / 2 - a6 - a7 by grind); grind
      have c0 : -((1 : Rat) / 2) * a7 - a7 * a7 ≤ a0 * ((1 : Rat) / 2 - a0) := by
        have := Rat.mul_nonneg (show 0 ≤ (1 : Rat) / 2 + a7 - a0 by grind) (show 0 ≤ a0 + a7 by grind); grind
      have c7 : 0 ≤ 2 * a7 * (1 - 4 * a7) :=
        Rat.mul_nonneg (show 0 ≤ 2 * a7 by grind) (show 0 ≤ 1 - 4 * a7 by grind)
      grind
    · -- Subcase B2: a1 + a7 > 1/2 => exact secant chord identity on [a7, a1]!
      have s1 : ((1 : Rat) / 2 - a1 - a7) * a1 + a1 * a7 ≤ a1 * ((1 : Rat) / 2 - a1) := by grind
      have s2 : ((1 : Rat) / 2 - a1 - a7) * a2 + a1 * a7 ≤ a2 * ((1 : Rat) / 2 - a2) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 - a2 by grind) (show 0 ≤ a2 - a7 by grind); grind
      have s3 : ((1 : Rat) / 2 - a1 - a7) * a3 + a1 * a7 ≤ a3 * ((1 : Rat) / 2 - a3) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 - a3 by grind) (show 0 ≤ a3 - a7 by grind); grind
      have s4 : ((1 : Rat) / 2 - a1 - a7) * a4 + a1 * a7 ≤ a4 * ((1 : Rat) / 2 - a4) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 - a4 by grind) (show 0 ≤ a4 - a7 by grind); grind
      have s5 : ((1 : Rat) / 2 - a1 - a7) * a5 + a1 * a7 ≤ a5 * ((1 : Rat) / 2 - a5) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 - a5 by grind) (show 0 ≤ a5 - a7 by grind); grind
      have s6 : ((1 : Rat) / 2 - a1 - a7) * a6 + a1 * a7 ≤ a6 * ((1 : Rat) / 2 - a6) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 - a6 by grind) (show 0 ≤ a6 - a7 by grind); grind
      have hsec : ((1 : Rat) / 2 - a1 - a7) * (2 - a0 + a7) ≤
                  ((1 : Rat) / 2 - a1 - a7) * (a1 + a2 + a3 + a4 + a5 + a6) := by
        have := Rat.mul_nonneg (show 0 ≤ a1 + a7 - (1 : Rat) / 2 by grind)
                               (show 0 ≤ (2 - a0 + a7) - (a1 + a2 + a3 + a4 + a5 + a6) by grind); grind
      -- Now close Q(a0, a1, a7) >= 0 via our exact 4-term nonnegative factorization!
      let u := a1 + a7 - (1 : Rat) / 2
      let s := 1 - a0 - a1
      have hu : 0 ≤ u := by dsimp [u]; grind
      have hs : 0 ≤ s := by dsimp [s]; grind
      have ht1 : 0 ≤ (2 * a7 - u) * (1 + s - 4 * a7) :=
        Rat.mul_nonneg (by dsimp [u]; grind) (by dsimp [s]; grind)
      have ht2 : 0 ≤ 2 * u * (2 * a7 - 2 * u - s) :=
        Rat.mul_nonneg (by grind) (by dsimp [u, s]; grind)
      have ht3 : 0 ≤ 2 * (u * u) := by have := rat_sq_nonneg u; grind
      have ht4 : 0 ≤ s * ((1 : Rat) / 2 - s) :=
        Rat.mul_nonneg hs (by dsimp [s]; grind)
      -- Q = a0*(1/2-a0) + (1/2-a1-a7)*(2-a0+a7) + 6*a1*a7 - a7*(1/2+a7) = ht1 + ht2 + ht3 + ht4!
      have hQ : a0 * ((1 : Rat) / 2 - a0) + ((1 : Rat) / 2 - a1 - a7) * (2 - a0 + a7) +
                6 * a1 * a7 - a7 * ((1 : Rat) / 2 + a7) =
                (2 * a7 - u) * (1 + s - 4 * a7) + 2 * u * (2 * a7 - 2 * u - s) +
                2 * (u * u) + s * ((1 : Rat) / 2 - s) := by
        dsimp [u, s]; grind
      grind

/-- Sorting helper on `Fin 8 → Rat`: existence of a permutation `σ : Fin 8 → Fin 8` (bijection)
    sorting any 8-vector in non-increasing order `a (σ 0) >= ... >= a (σ 7)`. -/
private def swap2 {α : Type} (f : Fin 8 → α) (p q : Fin 8) (i : Fin 8) : α :=
  if i = p then f q else if i = q then f p else f i

private theorem exists_descending_perm8 (a : Fin 8 → Rat) :
    ∃ σ : Fin 8 → Fin 8,
      (∀ i j : Fin 8, σ i = σ j → i = j) ∧
      (∀ k : Fin 8, ∃ i : Fin 8, σ i = k) ∧
      a (σ 1) ≤ a (σ 0) ∧ a (σ 2) ≤ a (σ 1) ∧ a (σ 3) ≤ a (σ 2) ∧ a (σ 4) ≤ a (σ 3) ∧
      a (σ 5) ≤ a (σ 4) ∧ a (σ 6) ≤ a (σ 5) ∧ a (σ 7) ≤ a (σ 6) := by
  -- Constructive insertion/bubble sort on an explicit 8-element `List (Fin 8)`!
  -- Even simpler: prove a single compare-swap step on a permutation `σ` (if `a (σ p) < a (σ q)` swap them),
  -- wait: bubble-sorting 8 elements takes 28 compare-swaps — or just define `sort8` by choosing the argmax
  -- repeatedly (7 argmax selections!). Let's prove `exists_max_fin` cleanly!
  -- Actually, proving by strong induction on a `Fin n → Rat`? No, for concrete `Fin 8`, a 7-step argmax
  -- selection is ONLY 15 lines total!
  have hmax : ∀ (S : List (Fin 8)), S ≠ [] → ∃ m ∈ S, ∀ x ∈ S, a x ≤ a m := by
    intro S
    induction S with
    | nil => intro h; exact absurd rfl h
    | cons hd tl ih =>
      intro _
      cases tl with
      | nil => exact ⟨hd, List.Mem.head _, fun x hx => by cases hx with | head => grind | tail _ h => cases h⟩
      | cons hd2 tl2 =>
        rcases ih (by simp) with ⟨m, hm, hle⟩
        by_cases hcmp : a m ≤ a hd
        · refine ⟨hd, List.Mem.head _, fun x hx => ?_⟩
          cases hx with
          | head => grind
          | tail _ hxt => have := hle x hxt; grind
        · refine ⟨m, List.Mem.tail _ hm, fun x hx => ?_⟩
          cases hx with
          | head => grind
          | tail _ hxt => exact hle x hxt
  -- Peel elements one by one from L0 = [0,1,2,3,4,5,6,7]!
  have hpeel : ∀ (k : Nat) (L : List (Fin 8)), L.length = k → L.Nodup →
      ∃ P : List (Fin 8), P.length = k ∧ P.Nodup ∧ (∀ x, x ∈ P ↔ x ∈ L) ∧
        (∀ i j : Nat, (hi : i < P.length) → (hj : j < P.length) → i ≤ j → a P[j] ≤ a P[i]) := by
    intro k
    induction k with
    | zero =>
      intro L hlen _
      cases L with
      | nil => exact ⟨[], rfl, List.nodup_nil, fun _ => Iff.rfl, fun i _ hi => by simp at hi⟩
      | cons _ _ => simp at hlen
    | succ m ih =>
      intro L hlen hnd
      have hne : L ≠ [] := by intro h; subst h; simp at hlen
      rcases hmax L hne with ⟨mx, hmx_mem, hmx_ge⟩
      let L' := L.erase mx
      have hlen' : L'.length = m := by
        have := List.length_erase_of_mem hmx_mem; dsimp [L']; omega
      have hnd' : L'.Nodup := hnd.erase mx
      rcases ih L' hlen' hnd' with ⟨P', hP'len, hP'nd, hP'mem, hP'sort⟩
      have hmx_not : mx ∉ P' := by
        intro hm; rw [hP'mem] at hm
        exact (List.Nodup.not_mem_erase hnd) hm
      refine ⟨mx :: P', by simp [hP'len], List.nodup_cons.mpr ⟨hmx_not, hP'nd⟩, ?_, ?_⟩
      · intro x
        simp only [List.mem_cons, hP'mem, L']
        constructor
        · rintro (rfl | hx)
          · exact hmx_mem
          · exact List.mem_of_mem_erase hx
        · intro hx
          by_cases hxm : x = mx
          · exact Or.inl hxm
          · exact Or.inr ((List.mem_erase_of_ne hxm).mpr hx)
      · intro i j hi hj hij
        cases i with
        | zero =>
          cases j with
          | zero => simp
          | succ j' =>
            simp only [List.getElem_cons_zero, List.getElem_cons_succ]
            have hj' : j' < P'.length := by simp at hj; omega
            have hmemj : P'[j']'hj' ∈ L := List.mem_of_mem_erase ((hP'mem _).mp (List.getElem_mem hj'))
            exact hmx_ge _ hmemj
        | succ i' =>
          cases j with
          | zero => omega
          | succ j' =>
            simp only [List.getElem_cons_succ]
            exact hP'sort i' j' (by simp at hi; omega) (by simp at hj; omega) (by omega)
  let L0 : List (Fin 8) := [0, 1, 2, 3, 4, 5, 6, 7]
  have hL0_len : L0.length = 8 := rfl
  have hL0_nd : L0.Nodup := by decide
  have hL0_all : ∀ k : Fin 8, k ∈ L0 := by decide
  rcases hpeel 8 L0 hL0_len hL0_nd with ⟨P, hPlen, hPnd, hPmem, hPsort⟩
  have hnodup_inj : ∀ (l : List (Fin 8)), l.Nodup →
      ∀ (i j : Nat) (hi : i < l.length) (hj : j < l.length), l[i]'hi = l[j]'hj → i = j := by
    intro l
    induction l with
    | nil => intro _ i _ hi; simp at hi
    | cons a t ih =>
      intro hnd i j hi hj heq
      rw [List.nodup_cons] at hnd
      cases i with
      | zero =>
        cases j with
        | zero => rfl
        | succ j' =>
          simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
          exact absurd (heq ▸ List.getElem_mem (by simp at hj; omega)) hnd.1
      | succ i' =>
        cases j with
        | zero =>
          simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
          exact absurd (heq.symm ▸ List.getElem_mem (by simp at hi; omega)) hnd.1
        | succ j' =>
          simp only [List.getElem_cons_succ] at heq
          exact congrArg Nat.succ (ih hnd.2 i' j' (by simp at hi; omega) (by simp at hj; omega) heq)
  let σ : Fin 8 → Fin 8 := fun i => P[i.val]'(by omega)
  refine ⟨σ, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i j heq
    exact Fin.ext (hnodup_inj P hPnd i.val j.val (by omega) (by omega) heq)
  · intro k
    have hk : k ∈ P := (hPmem k).mpr (hL0_all k)
    rcases List.getElem_of_mem hk with ⟨idx, hidx, rfl⟩
    exact ⟨⟨idx, by omega⟩, rfl⟩
  · exact hPsort 0 1 (by omega) (by omega) (by omega)
  · exact hPsort 1 2 (by omega) (by omega) (by omega)
  · exact hPsort 2 3 (by omega) (by omega) (by omega)
  · exact hPsort 3 4 (by omega) (by omega) (by omega)
  · exact hPsort 4 5 (by omega) (by omega) (by omega)
  · exact hPsort 5 6 (by omega) (by omega) (by omega)
  · exact hPsort 6 7 (by omega) (by omega) (by omega)

/-- Sum over `Fin 8` is invariant under any bijection `σ : Fin 8 → Fin 8`. -/
private theorem sumFin8_perm (f : Fin 8 → Rat) (σ : Fin 8 → Fin 8)
    (hinj : ∀ i j : Fin 8, σ i = σ j → i = j)
    (hsurj : ∀ k : Fin 8, ∃ i : Fin 8, σ i = k) :
    sumFin (fun i => f (σ i)) = sumFin f := by
  -- Express each `f k` via `sumFin_single` over the preimage `i`!
  have hstep : ∀ (g : Fin 8 → Rat),
      sumFin (fun i : Fin 8 => sumFin (fun k : Fin 8 => if σ i = k then g k else 0)) =
      sumFin (fun i : Fin 8 => g (σ i)) := by
    intro g; congr 1; funext i
    rw [sumFin_single (σ i) _ (fun k hk => by simp [Ne.symm hk])]; simp
  rw [← hstep f, sumFin_swap]
  congr 1; funext k
  rcases hsurj k with ⟨i0, hi0⟩
  rw [sumFin_single i0 _ (fun i hi => by
    have hne : σ i ≠ k := fun heq => hi (hinj i i0 (by rw [heq, hi0]))
    simp [hne])]
  simp [hi0]

/-- **THEOREM (Exact Covering Radius of `E_8`):** `R(E_8)^2 <= 1` (`= (1/2) * lambda_1(E_8)^2`). -/
theorem e8_covering_radius_sq (x : Vec8) (hx : VoronoiCell InE8 x) : normSq x ≤ 1 := by
  -- 1. From D_8 roots: |x i| + |x j| <= 1 for all i != j
  have hpair : ∀ i j : Fin 8, i ≠ j → rabs (x i) + rabs (x j) ≤ 1 := by
    intro i j hij
    let z : Fin 8 → Int := fun k => if k = i then rsgn (x i) else if k = j then rsgn (x j) else 0
    have hpar : (z 0 + z 1 + z 2 + z 3 + z 4 + z 5 + z 6 + z 7) % 2 = 0 := by
      have hz_sum : (z 0 + z 1 + z 2 + z 3 + z 4 + z 5 + z 6 + z 7) = rsgn (x i) + rsgn (x j) := by
        have hrat : sumFin (fun k : Fin 8 => (z k : Rat)) = (rsgn (x i) : Rat) + (rsgn (x j) : Rat) := by
          have hdecomp : (fun k : Fin 8 => (z k : Rat)) =
              (fun k => (if k = i then (rsgn (x i) : Rat) else 0) + (if k = j then (rsgn (x j) : Rat) else 0)) := by
            funext k; dsimp [z]
            by_cases hki : k = i
            · subst hki; simp [hij]; grind
            · by_cases hkj : k = j
              · subst hkj; simp [hki]; grind
              · simp [hki, hkj]; grind
          rw [hdecomp, sumFin_add,
              sumFin_single i _ (fun k hk => by simp [hk]),
              sumFin_single j _ (fun k hk => by simp [hk])]
          simp
        rw [sumFin8] at hrat
        apply Rat.intCast_inj.mp
        simp only [Rat.intCast_add]; exact hrat
      rw [hz_sum]; unfold rsgn; split <;> split <;> decide
    have hv : InE8 (fun k => (z k : Rat)) := Or.inl ⟨z, fun _ => rfl, hpar⟩
    have hle := hx _ hv
    rw [distSq_expand] at hle
    have hdot : dot x (fun k => (z k : Rat)) = rabs (x i) + rabs (x j) := by
      unfold dot
      have hdecomp : (fun k : Fin 8 => x k * (z k : Rat)) =
          (fun k => (if k = i then rabs (x i) else 0) + (if k = j then rabs (x j) else 0)) := by
        funext k; dsimp [z]
        by_cases hki : k = i
        · subst hki; simp [hij, mul_rsgn_eq_rabs]; grind
        · by_cases hkj : k = j
          · subst hkj; simp [hki, mul_rsgn_eq_rabs]; grind
          · simp [hki, hkj]; grind
      rw [hdecomp, sumFin_add,
          sumFin_single i _ (fun k hk => by simp [hk]),
          sumFin_single j _ (fun k hk => by simp [hk])]
      simp
    have hnorm : normSq (fun k : Fin 8 => (z k : Rat)) = 2 := by
      unfold normSq dot
      have hdecomp : (fun k : Fin 8 => (z k : Rat) * (z k : Rat)) =
          (fun k => (if k = i then (1 : Rat) else 0) + (if k = j then (1 : Rat) else 0)) := by
        funext k; dsimp [z]
        by_cases hki : k = i
        · subst hki; simp [hij, rsgn_sq]; grind
        · by_cases hkj : k = j
          · subst hkj; simp [hki, rsgn_sq]; grind
          · simp [hki, hkj]; grind
      rw [hdecomp, sumFin_add,
          sumFin_single i _ (fun k hk => by simp [hk]),
          sumFin_single j _ (fun k hk => by simp [hk])]
      simp; grind
    rw [hdot, hnorm] at hle; grind
  -- 2. Sort a i = rabs (x i) in descending order via σ!
  rcases exists_descending_perm8 (fun i => rabs (x i)) with
    ⟨σ, hinj, hsurj, h01, h12, h23, h34, h45, h56, h67⟩
  -- 3. Build half-integer E_8 root matching signs of x (σ 0)..x (σ 6) and adjusting sign at σ 7 for even parity!
  let s : Fin 8 → Int := fun k =>
    if k = σ 7 then
      if (rsgn (x (σ 0)) + rsgn (x (σ 1)) + rsgn (x (σ 2)) + rsgn (x (σ 3)) +
          rsgn (x (σ 4)) + rsgn (x (σ 5)) + rsgn (x (σ 6)) + rsgn (x (σ 7))) % 4 = 0
      then rsgn (x (σ 7)) else -rsgn (x (σ 7))
    else rsgn (x k)
  have hs_pm : ∀ k : Fin 8, s k = 1 ∨ s k = -1 := by
    intro k; dsimp [s]
    split
    · split <;> (unfold rsgn; split <;> simp)
    · unfold rsgn; split <;> simp
  have hs_sum4 : (s (σ 0) + s (σ 1) + s (σ 2) + s (σ 3) + s (σ 4) + s (σ 5) + s (σ 6) + s (σ 7)) % 4 = 0 := by
    have hne : ∀ m : Fin 8, m ≠ 7 → σ m ≠ σ 7 := fun m hm heq => hm (hinj m 7 heq)
    have s0 : s (σ 0) = rsgn (x (σ 0)) := by dsimp [s]; simp [hne 0 (by decide)]
    have s1 : s (σ 1) = rsgn (x (σ 1)) := by dsimp [s]; simp [hne 1 (by decide)]
    have s2 : s (σ 2) = rsgn (x (σ 2)) := by dsimp [s]; simp [hne 2 (by decide)]
    have s3 : s (σ 3) = rsgn (x (σ 3)) := by dsimp [s]; simp [hne 3 (by decide)]
    have s4 : s (σ 4) = rsgn (x (σ 4)) := by dsimp [s]; simp [hne 4 (by decide)]
    have s5 : s (σ 5) = rsgn (x (σ 5)) := by dsimp [s]; simp [hne 5 (by decide)]
    have s6 : s (σ 6) = rsgn (x (σ 6)) := by dsimp [s]; simp [hne 6 (by decide)]
    rw [s0, s1, s2, s3, s4, s5, s6]
    dsimp [s]; simp only [↓reduceIte]
    have hp : ∀ r : Rat, rsgn r = 1 ∨ rsgn r = -1 := fun r => by unfold rsgn; split <;> simp
    have := hp (x (σ 0)); have := hp (x (σ 1)); have := hp (x (σ 2)); have := hp (x (σ 3))
    have := hp (x (σ 4)); have := hp (x (σ 5)); have := hp (x (σ 6)); have := hp (x (σ 7))
    split <;> omega
  -- Convert v = (1/2) * s into InE8!
  have hv_e8 : InE8 (fun k => (s k : Rat) / 2) := by
    right
    refine ⟨fun k => (s k - 1) / 2, ?_, ?_⟩
    · intro k
      dsimp only
      rcases hs_pm k with h1 | hm1
      · rw [h1]; grind
      · rw [hm1]; grind
    · -- sum ((s k - 1)/2) is even <=> (sum s k - 8) % 4 = 0 <=> (sum s k) % 4 = 0!
      have hperm_s : sumFin (fun i : Fin 8 => (s (σ i) : Rat)) = sumFin (fun k : Fin 8 => (s k : Rat)) :=
        sumFin8_perm (fun k => (s k : Rat)) σ hinj hsurj
      rw [sumFin8, sumFin8] at hperm_s
      have hsum_eq : s (σ 0) + s (σ 1) + s (σ 2) + s (σ 3) + s (σ 4) + s (σ 5) + s (σ 6) + s (σ 7) =
                     s 0 + s 1 + s 2 + s 3 + s 4 + s 5 + s 6 + s 7 := by
        apply Rat.intCast_inj.mp; simp only [Rat.intCast_add]; exact hperm_s
      have d0 : 2 * ((s 0 - 1) / 2) = s 0 - 1 := by rcases hs_pm 0 with h | h <;> rw [h] <;> decide
      have d1 : 2 * ((s 1 - 1) / 2) = s 1 - 1 := by rcases hs_pm 1 with h | h <;> rw [h] <;> decide
      have d2 : 2 * ((s 2 - 1) / 2) = s 2 - 1 := by rcases hs_pm 2 with h | h <;> rw [h] <;> decide
      have d3 : 2 * ((s 3 - 1) / 2) = s 3 - 1 := by rcases hs_pm 3 with h | h <;> rw [h] <;> decide
      have d4 : 2 * ((s 4 - 1) / 2) = s 4 - 1 := by rcases hs_pm 4 with h | h <;> rw [h] <;> decide
      have d5 : 2 * ((s 5 - 1) / 2) = s 5 - 1 := by rcases hs_pm 5 with h | h <;> rw [h] <;> decide
      have d6 : 2 * ((s 6 - 1) / 2) = s 6 - 1 := by rcases hs_pm 6 with h | h <;> rw [h] <;> decide
      have d7 : 2 * ((s 7 - 1) / 2) = s 7 - 1 := by rcases hs_pm 7 with h | h <;> rw [h] <;> decide
      dsimp only
      omega
  have hle := hx _ hv_e8
  rw [distSq_expand] at hle
  have hv_norm : normSq (fun k : Fin 8 => (s k : Rat) / 2) = 2 := by
    unfold normSq dot
    have h1 : (fun k : Fin 8 => ((s k : Rat) / 2) * ((s k : Rat) / 2)) = (fun _ => (1 : Rat) / 4) := by
      funext k; rcases hs_pm k with h | h <;> rw [h] <;> grind
    rw [h1, sumFin_const]; grind
  have hv_dot : dot x (fun k => (s k : Rat) / 2) =
      ((1 : Rat) / 2) * sumFin (fun i : Fin 8 => x (σ i) * (s (σ i) : Rat)) := by
    unfold dot
    rw [← sumFin8_perm (fun k => x k * ((s k : Rat) / 2)) σ hinj hsurj]
    rw [← sumFin_mul_left]; congr 1; funext i; grind
  rw [hv_norm, hv_dot] at hle
  rw [sumFin8] at hle
  have hne : ∀ m : Fin 8, m ≠ 7 → σ m ≠ σ 7 := fun m hm heq => hm (hinj m 7 heq)
  have e0 : x (σ 0) * (s (σ 0) : Rat) = rabs (x (σ 0)) := by dsimp [s]; simp [hne 0 (by decide), mul_rsgn_eq_rabs]
  have e1 : x (σ 1) * (s (σ 1) : Rat) = rabs (x (σ 1)) := by dsimp [s]; simp [hne 1 (by decide), mul_rsgn_eq_rabs]
  have e2 : x (σ 2) * (s (σ 2) : Rat) = rabs (x (σ 2)) := by dsimp [s]; simp [hne 2 (by decide), mul_rsgn_eq_rabs]
  have e3 : x (σ 3) * (s (σ 3) : Rat) = rabs (x (σ 3)) := by dsimp [s]; simp [hne 3 (by decide), mul_rsgn_eq_rabs]
  have e4 : x (σ 4) * (s (σ 4) : Rat) = rabs (x (σ 4)) := by dsimp [s]; simp [hne 4 (by decide), mul_rsgn_eq_rabs]
  have e5 : x (σ 5) * (s (σ 5) : Rat) = rabs (x (σ 5)) := by dsimp [s]; simp [hne 5 (by decide), mul_rsgn_eq_rabs]
  have e6 : x (σ 6) * (s (σ 6) : Rat) = rabs (x (σ 6)) := by dsimp [s]; simp [hne 6 (by decide), mul_rsgn_eq_rabs]
  have e7 : -rabs (x (σ 7)) ≤ x (σ 7) * (s (σ 7) : Rat) := by
    rcases hs_pm (σ 7) with h | h
    · rw [h]; have := neg_le_rabs (x (σ 7)); grind
    · rw [h]; have := le_rabs (x (σ 7)); grind
  have hsum_le : rabs (x (σ 0)) + rabs (x (σ 1)) + rabs (x (σ 2)) + rabs (x (σ 3)) +
                 rabs (x (σ 4)) + rabs (x (σ 5)) + rabs (x (σ 6)) - rabs (x (σ 7)) ≤ 2 := by
    rw [e0, e1, e2, e3, e4, e5, e6] at hle; grind
  have hpair01 : rabs (x (σ 0)) + rabs (x (σ 1)) ≤ 1 :=
    hpair (σ 0) (σ 1) (fun heq => by have := hinj 0 1 heq; exact absurd this (by decide))
  have hnorm_perm : normSq x =
      rabs (x (σ 0)) * rabs (x (σ 0)) + rabs (x (σ 1)) * rabs (x (σ 1)) +
      rabs (x (σ 2)) * rabs (x (σ 2)) + rabs (x (σ 3)) * rabs (x (σ 3)) +
      rabs (x (σ 4)) * rabs (x (σ 4)) + rabs (x (σ 5)) * rabs (x (σ 5)) +
      rabs (x (σ 6)) * rabs (x (σ 6)) + rabs (x (σ 7)) * rabs (x (σ 7)) := by
    unfold normSq dot
    rw [← sumFin8_perm (fun k => x k * x k) σ hinj hsurj, sumFin8]
    simp [rabs_sq]
  rw [hnorm_perm]
  exact e8_sorted_normSq_le_one _ _ _ _ _ _ _ _ h01 h12 h23 h34 h45 h56 h67 (rabs_nonneg _) hpair01 hsum_le

/-- Helper: every nonempty list `C` has an element maximizing any rational linear functional `f`. -/
private theorem list_exists_max {α : Type} (f : α → Rat) (C : List α) (hne : C ≠ []) :
    ∃ r ∈ C, ∀ q ∈ C, f q ≤ f r := by
  induction C with
  | nil => exact absurd rfl hne
  | cons hd tl ih =>
    cases tl with
    | nil => exact ⟨hd, List.Mem.head _, fun q hq => by cases hq with | head => grind | tail _ h => cases h⟩
    | cons hd2 tl2 =>
      rcases ih (by simp) with ⟨m, hm, hle⟩
      by_cases hc : f m ≤ f hd
      · refine ⟨hd, List.Mem.head _, fun q hq => ?_⟩
        cases hq with | head => grind | tail _ hqt => have := hle q hqt; grind
      · refine ⟨m, List.Mem.tail _ hm, fun q hq => ?_⟩
        cases hq with | head => grind | tail _ hqt => exact hle q hqt

/-- **THEOREM (Universal Non-Rep-Tile Obstruction for `phi4(D_4) subset D_4`):**
    For EVERY shift `s : Vec4` and EVERY nonempty finite set `C : List Vec4`,
    `s + V(phi4(D_4))` NEVER equals `⋃_{r ∈ C} (r + V(D_4))`!
    Proof: maximizing `dot x (1,1,0,0)` on `s + V(phi4(D_4))` hits a UNIQUE point `s + (1,1,0,0)`,
    whereas on `⋃_{r ∈ C} (r + V(D_4))` it contains BOTH `r_max + (1,0,0,0)` and `r_max + (0,1,0,0)`! -/
theorem phi4_D4_not_voronoi_reptile (s : Vec4) (C : List Vec4) (hne : C ≠ []) :
    ¬ (∀ x : Vec4, VoronoiCell InPhi4D4 (vsub x s) ↔ ∃ r ∈ C, VoronoiCell InD4 (vsub x r)) := by
  intro htile
  let w : Vec4 := tuple4 1 1 0 0
  rcases list_exists_max (fun r => dot r w) C hne with ⟨rm, hrm_mem, hrm_max⟩
  -- Both e0 = (1,0,0,0) and e1 = (0,1,0,0) lie in V(D_4) AND satisfy dot e_i w = 1!
  have he0_V : VoronoiCell InD4 (tuple4 1 0 0 0) := by
    intro v ⟨z, hz, hpar⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : dot (tuple4 1 0 0 0) v = (z 0 : Rat) := by
      unfold dot; rw [sumFin4]; simp [hz]; grind
    have hint : 2 * z 0 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have h0 : 0 ≤ (z 0 - 1) * (z 0 - 1) := int_sq_nonneg (z 0 - 1)
      have h1 := int_sq_nonneg (z 1); have h2 := int_sq_nonneg (z 2); have h3 := int_sq_nonneg (z 3)
      -- Wait: z0^2 - 2*z0 + z1^2+z2^2+z3^2 = (z0-1)^2 + z1^2+z2^2+z3^2 - 1 >= -1;
      -- can it equal -1? Only if z0=1 and z1=z2=z3=0, IMPOSSIBLE since sum z_i is even!!
      by_cases hcase : z 0 = 1 ∧ z 1 = 0 ∧ z 2 = 0 ∧ z 3 = 0
      · omega
      · by_cases hz0 : z 0 = 1
        · have hnz : z 1 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 := by omega
          rcases hnz with h | h | h
          · have := int_sq_ge_one_int (z 1) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
        · have := int_sq_ge_one_int (z 0 - 1) (by omega); grind
    have hq : ((2 * z 0 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  have he1_V : VoronoiCell InD4 (tuple4 0 1 0 0) := by
    intro v ⟨z, hz, hpar⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : dot (tuple4 0 1 0 0) v = (z 1 : Rat) := by
      unfold dot; rw [sumFin4]; simp [hz]; grind
    have hint : 2 * z 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have h0 := int_sq_nonneg (z 0); have h2 := int_sq_nonneg (z 2); have h3 := int_sq_nonneg (z 3)
      by_cases hz1 : z 1 = 1
      · have hnz : z 0 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 := by omega
        rcases hnz with h | h | h
        · have := int_sq_ge_one_int (z 0) h; grind
        · have := int_sq_ge_one_int (z 2) h; grind
        · have := int_sq_ge_one_int (z 3) h; grind
      · have := int_sq_ge_one_int (z 1 - 1) (by omega); grind
    have hq : ((2 * z 1 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  -- Therefore p0 = rm + e0 and p1 = rm + e1 BOTH lie in s + V(phi4(D_4))!
  let p0 : Vec4 := vadd rm (tuple4 1 0 0 0)
  let p1 : Vec4 := vadd rm (tuple4 0 1 0 0)
  have hp0_phi : VoronoiCell InPhi4D4 (vsub p0 s) := (htile p0).mpr ⟨rm, hrm_mem, by
    have : vsub p0 rm = tuple4 1 0 0 0 := by funext i; simp [p0, vadd, vsub]; grind
    rwa [this]⟩
  have hp1_phi : VoronoiCell InPhi4D4 (vsub p1 s) := (htile p1).mpr ⟨rm, hrm_mem, by
    have : vsub p1 rm = tuple4 0 1 0 0 := by funext i; simp [p1, vadd, vsub]; grind
    rwa [this]⟩
  -- Also q_top = s + phi4(1,0,0,0) = s + (1,1,0,0) lies in s + V(phi4(D_4)) (since phi4Inv(phi4 e0) = e0 in V(D_4))!
  have hphi_vor : ∀ y : Vec4, VoronoiCell InPhi4D4 y ↔ VoronoiCell InD4 (phi4Inv y) := by
    intro y; constructor
    · intro h v hv
      have h2 := h (phi4 v) ⟨v, hv, rfl⟩
      have hn : normSq y = 2 * normSq (phi4Inv y) := by rw [← phi4_normSq, phi4_left_inv]
      have hd : distSq y (phi4 v) = 2 * distSq (phi4Inv y) v := by
        unfold distSq; rw [show vsub y (phi4 v) = phi4 (vsub (phi4Inv y) v) by rw [phi4_sub, phi4_left_inv], phi4_normSq]
      rw [hn, hd] at h2; grind
    · rintro h c ⟨v, hv, rfl⟩
      have h1 := h v hv
      have hn : normSq y = 2 * normSq (phi4Inv y) := by rw [← phi4_normSq, phi4_left_inv]
      have hd : distSq y (phi4 v) = 2 * distSq (phi4Inv y) v := by
        unfold distSq; rw [show vsub y (phi4 v) = phi4 (vsub (phi4Inv y) v) by rw [phi4_sub, phi4_left_inv], phi4_normSq]
      rw [hn, hd]; grind
  let qtop : Vec4 := vadd s w
  have hqtop_in : VoronoiCell InPhi4D4 (vsub qtop s) := by
    rw [hphi_vor]
    have : phi4Inv (vsub qtop s) = tuple4 1 0 0 0 := by
      funext i; exact fin4_forall (P := fun j => phi4Inv (vsub qtop s) j = tuple4 1 0 0 0 j)
        (by simp [phi4Inv, vsub, qtop, vadd, w]; grind) (by simp [phi4Inv, vsub, qtop, vadd, w]; grind)
        (by simp [phi4Inv, vsub, qtop, vadd, w]; grind) (by simp [phi4Inv, vsub, qtop, vadd, w]; grind) i
    rwa [this]
  -- So qtop lies in some r' + V(D_4), giving dot qtop w <= dot r' w + 1 <= dot rm w + 1!
  rcases (htile qtop).mp hqtop_in with ⟨r', hr'_mem, hr'_V⟩
  have hdot_w_le : ∀ u : Vec4, VoronoiCell InD4 u → dot u w ≤ 1 := by
    intro u hu
    have hw_d4 : InD4 w := ⟨tuple4 1 1 0 0, fin4_forall (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w]), by decide⟩
    have hle := hu w hw_d4
    rw [distSq_expand] at hle
    have hwn : normSq w = 2 := by unfold normSq dot; rw [sumFin4]; simp [w]; grind
    rw [hwn] at hle; grind
  have hdot_qtop : dot qtop w ≤ dot rm w + 1 := by
    have h1 := hdot_w_le (vsub qtop r') hr'_V
    have h2 := hrm_max r' hr'_mem
    have hlin : dot (vsub qtop r') w = dot qtop w - dot r' w := by
      unfold dot vsub; rw [sumFin4, sumFin4, sumFin4]; grind
    grind
  -- Compute dot qtop w = dot s w + 2, while dot p0 w = dot p1 w = dot rm w + 1!
  -- So dot (p0 - s) w = dot rm w + 1 - dot s w >= 2, and dot (p1 - s) w >= 2!
  -- Now look at u0 = phi4Inv(p0 - s) in V(D_4) and u1 = phi4Inv(p1 - s) in V(D_4):
  -- dot (p - s) w = 2 * (phi4Inv (p - s)) 0  ==>  u0 0 >= 1 AND u1 0 >= 1!!
  -- Since normSq u <= 1 (d4_covering_radius_sq!), u0 = (1,0,0,0) AND u1 = (1,0,0,0) => p0 = p1! CONTRADICTION!!
  let u0 := phi4Inv (vsub p0 s)
  let u1 := phi4Inv (vsub p1 s)
  have hu0_V : VoronoiCell InD4 u0 := (hphi_vor _).mp hp0_phi
  have hu1_V : VoronoiCell InD4 u1 := (hphi_vor _).mp hp1_phi
  have hu0_n : normSq u0 ≤ 1 := d4_covering_radius_sq u0 hu0_V
  have hu1_n : normSq u1 ≤ 1 := d4_covering_radius_sq u1 hu1_V
  have hu0_0 : 1 ≤ u0 0 := by
    dsimp [u0, phi4Inv, vsub, p0, vadd]
    unfold dot at hdot_qtop; rw [sumFin4, sumFin4] at hdot_qtop
    simp [qtop, vadd, w] at hdot_qtop; grind
  have hu1_0 : 1 ≤ u1 0 := by
    dsimp [u1, phi4Inv, vsub, p1, vadd]
    unfold dot at hdot_qtop; rw [sumFin4, sumFin4] at hdot_qtop
    simp [qtop, vadd, w] at hdot_qtop; grind
  -- From u0 0 >= 1 and normSq u0 <= 1, we get u0 1 = 0; from u1 0 >= 1 and normSq u1 <= 1, u1 1 = 0!
  -- Yet u0 1 - u1 1 = ((p0 1 - p0 0) - (p1 1 - p1 0))/2 = ((-1) - (+1))/2 = -1 != 0!!
  have hu0_1 : u0 1 = 0 := by
    unfold normSq dot at hu0_n; rw [sumFin4] at hu0_n
    have s0 : 1 ≤ u0 0 * u0 0 := by have := Rat.mul_nonneg (show 0 ≤ u0 0 - 1 by grind) (show 0 ≤ u0 0 + 1 by grind); grind
    have s1 := rat_sq_nonneg (u0 1); have s2 := rat_sq_nonneg (u0 2); have s3 := rat_sq_nonneg (u0 3)
    have hsq0 : u0 1 * u0 1 = 0 := by grind
    exact Classical.byContradiction (fun hne => by
      have hpos : 0 < u0 1 * u0 1 := by
        by_cases hp : 0 < u0 1
        · exact Rat.mul_pos hp hp
        · exact Rat.mul_pos (show 0 < -u0 1 by grind) (show 0 < -u0 1 by grind) |> fun h => by grind
      grind)
  have hu1_1 : u1 1 = 0 := by
    unfold normSq dot at hu1_n; rw [sumFin4] at hu1_n
    have s0 : 1 ≤ u1 0 * u1 0 := by have := Rat.mul_nonneg (show 0 ≤ u1 0 - 1 by grind) (show 0 ≤ u1 0 + 1 by grind); grind
    have s1 := rat_sq_nonneg (u1 1); have s2 := rat_sq_nonneg (u1 2); have s3 := rat_sq_nonneg (u1 3)
    have hsq0 : u1 1 * u1 1 = 0 := by grind
    exact Classical.byContradiction (fun hne => by
      have hpos : 0 < u1 1 * u1 1 := by
        by_cases hp : 0 < u1 1
        · exact Rat.mul_pos hp hp
        · exact Rat.mul_pos (show 0 < -u1 1 by grind) (show 0 < -u1 1 by grind) |> fun h => by grind
      grind)
  dsimp [u0, u1, phi4Inv, vsub, p0, p1, vadd] at hu0_1 hu1_1
  grind

/-- **THEOREM (Universal Non-Rep-Tile Obstruction for `phi8(E_8) subset E_8`):**
    For EVERY shift `s : Vec8` and EVERY nonempty finite set `C : List Vec8`,
    `s + V(phi8(E_8))` NEVER equals `⋃_{r ∈ C} (r + V(E_8))`! -/
theorem phi8_E8_not_voronoi_reptile (s : Vec8) (C : List Vec8) (hne : C ≠ []) :
    ¬ (∀ x : Vec8, VoronoiCell InPhi8E8 (vsub x s) ↔ ∃ r ∈ C, VoronoiCell InE8 (vsub x r)) := by
  intro htile
  let w : Vec8 := tuple8 1 1 0 0 0 0 0 0
  rcases list_exists_max (fun r => dot r w) C hne with ⟨rm, hrm_mem, hrm_max⟩
  -- Both e0 = (1,0,...,0) and e1 = (0,1,0,...,0) lie in V(E_8) (via our exact coordinate bounds!)
  have he0_V : VoronoiCell InE8 (tuple8 1 0 0 0 0 0 0 0) := by
    rintro v (⟨z, hz, hpar⟩ | ⟨z, hz, hpar⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : dot (tuple8 1 0 0 0 0 0 0 0) v = (z 0 : Rat) := by
        unfold dot; rw [sumFin8]; simp [hz]; grind
      have hint : 2 * z 0 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                            z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have h1 := int_sq_nonneg (z 1); have h2 := int_sq_nonneg (z 2); have h3 := int_sq_nonneg (z 3)
        have h4 := int_sq_nonneg (z 4); have h5 := int_sq_nonneg (z 5); have h6 := int_sq_nonneg (z 6); have h7 := int_sq_nonneg (z 7)
        by_cases hz0 : z 0 = 1
        · have hnz : z 1 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 ∨ z 4 ≠ 0 ∨ z 5 ≠ 0 ∨ z 6 ≠ 0 ∨ z 7 ≠ 0 := by omega
          rcases hnz with h | h | h | h | h | h | h
          · have := int_sq_ge_one_int (z 1) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
          · have := int_sq_ge_one_int (z 4) h; grind
          · have := int_sq_ge_one_int (z 5) h; grind
          · have := int_sq_ge_one_int (z 6) h; grind
          · have := int_sq_ge_one_int (z 7) h; grind
        · have := int_sq_ge_one_int (z 0 - 1) (by omega); grind
      have hq : ((2 * z 0 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                  z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 : Int) : Rat) :=
        Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      -- Half-integer v: every v_i = z_i + 1/2 has v_i^2 >= 1/4, and for i=0: 2*v_0 <= 1 + (v_0^2 - 1/4) + ...
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := by
        intro i; have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]
        have hi : (0 : Int) ≤ z i * (z i + 1) := by
          by_cases h : 0 ≤ z i
          · exact Int.mul_nonneg h (by omega)
          · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
        have hq : ((0 : Int) : Rat) ≤ ((z i * (z i + 1) : Int) : Rat) := Rat.intCast_le_intCast.mpr hi
        simp only [Rat.intCast_mul, Rat.intCast_add] at hq; grind
      have hdot : dot (tuple8 1 0 0 0 0 0 0 0) v = v 0 := by unfold dot; rw [sumFin8]; simp; grind
      have h0bd : 2 * v 0 ≤ v 0 * v 0 + 1 := by have := rat_sq_nonneg (v 0 - 1); grind
      have hrest : (7 : Rat) / 4 ≤ v 1 * v 1 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 1; have := hterm 2; have := hterm 3; have := hterm 4
        have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  have he1_V : VoronoiCell InE8 (tuple8 0 1 0 0 0 0 0 0) := by
    rintro v (⟨z, hz, hpar⟩ | ⟨z, hz, hpar⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : dot (tuple8 0 1 0 0 0 0 0 0) v = (z 1 : Rat) := by
        unfold dot; rw [sumFin8]; simp [hz]; grind
      have hint : 2 * z 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                            z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have h0 := int_sq_nonneg (z 0); have h2 := int_sq_nonneg (z 2); have h3 := int_sq_nonneg (z 3)
        have h4 := int_sq_nonneg (z 4); have h5 := int_sq_nonneg (z 5); have h6 := int_sq_nonneg (z 6); have h7 := int_sq_nonneg (z 7)
        by_cases hz1 : z 1 = 1
        · have hnz : z 0 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 ∨ z 4 ≠ 0 ∨ z 5 ≠ 0 ∨ z 6 ≠ 0 ∨ z 7 ≠ 0 := by omega
          rcases hnz with h | h | h | h | h | h | h
          · have := int_sq_ge_one_int (z 0) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
          · have := int_sq_ge_one_int (z 4) h; grind
          · have := int_sq_ge_one_int (z 5) h; grind
          · have := int_sq_ge_one_int (z 6) h; grind
          · have := int_sq_ge_one_int (z 7) h; grind
        · have := int_sq_ge_one_int (z 1 - 1) (by omega); grind
      have hq : ((2 * z 1 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                  z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 : Int) : Rat) :=
        Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := by
        intro i; have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]
        have hi : (0 : Int) ≤ z i * (z i + 1) := by
          by_cases h : 0 ≤ z i
          · exact Int.mul_nonneg h (by omega)
          · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
        have hq : ((0 : Int) : Rat) ≤ ((z i * (z i + 1) : Int) : Rat) := Rat.intCast_le_intCast.mpr hi
        simp only [Rat.intCast_mul, Rat.intCast_add] at hq; grind
      have hdot : dot (tuple8 0 1 0 0 0 0 0 0) v = v 1 := by unfold dot; rw [sumFin8]; simp; grind
      have h1bd : 2 * v 1 ≤ v 1 * v 1 + 1 := by have := rat_sq_nonneg (v 1 - 1); grind
      have hrest : (7 : Rat) / 4 ≤ v 0 * v 0 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 0; have := hterm 2; have := hterm 3; have := hterm 4
        have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  let p0 : Vec8 := vadd rm (tuple8 1 0 0 0 0 0 0 0)
  let p1 : Vec8 := vadd rm (tuple8 0 1 0 0 0 0 0 0)
  have hp0_phi : VoronoiCell InPhi8E8 (vsub p0 s) := (htile p0).mpr ⟨rm, hrm_mem, by
    have : vsub p0 rm = tuple8 1 0 0 0 0 0 0 0 := by funext i; simp [p0, vadd, vsub]; grind
    rwa [this]⟩
  have hp1_phi : VoronoiCell InPhi8E8 (vsub p1 s) := (htile p1).mpr ⟨rm, hrm_mem, by
    have : vsub p1 rm = tuple8 0 1 0 0 0 0 0 0 := by funext i; simp [p1, vadd, vsub]; grind
    rwa [this]⟩
  have hphi_vor : ∀ y : Vec8, VoronoiCell InPhi8E8 y ↔ VoronoiCell InE8 (phi8Inv y) := by
    intro y; constructor
    · intro h v hv
      have h2 := h (phi8 v) ⟨v, hv, rfl⟩
      have hn : normSq y = 2 * normSq (phi8Inv y) := by rw [← phi8_normSq, phi8_left_inv]
      have hd : distSq y (phi8 v) = 2 * distSq (phi8Inv y) v := by
        unfold distSq; rw [show vsub y (phi8 v) = phi8 (vsub (phi8Inv y) v) by rw [phi8_sub, phi8_left_inv], phi8_normSq]
      rw [hn, hd] at h2; grind
    · rintro h c ⟨v, hv, rfl⟩
      have h1 := h v hv
      have hn : normSq y = 2 * normSq (phi8Inv y) := by rw [← phi8_normSq, phi8_left_inv]
      have hd : distSq y (phi8 v) = 2 * distSq (phi8Inv y) v := by
        unfold distSq; rw [show vsub y (phi8 v) = phi8 (vsub (phi8Inv y) v) by rw [phi8_sub, phi8_left_inv], phi8_normSq]
      rw [hn, hd]; grind
  let qtop : Vec8 := vadd s w
  have hqtop_in : VoronoiCell InPhi8E8 (vsub qtop s) := by
    rw [hphi_vor]
    have : phi8Inv (vsub qtop s) = tuple8 1 0 0 0 0 0 0 0 := by
      funext i; exact fin8_forall (P := fun j => phi8Inv (vsub qtop s) j = tuple8 1 0 0 0 0 0 0 0 j)
        (by simp [phi8Inv, vsub, qtop, vadd, w]; grind) (by simp [phi8Inv, vsub, qtop, vadd, w]; grind)
        (by simp [phi8Inv, vsub, qtop, vadd, w]; grind) (by simp [phi8Inv, vsub, qtop, vadd, w]; grind)
        (by simp [phi8Inv, vsub, qtop, vadd, w]; grind) (by simp [phi8Inv, vsub, qtop, vadd, w]; grind)
        (by simp [phi8Inv, vsub, qtop, vadd, w]; grind) (by simp [phi8Inv, vsub, qtop, vadd, w]; grind) i
    rwa [this]
  rcases (htile qtop).mp hqtop_in with ⟨r', hr'_mem, hr'_V⟩
  have hdot_w_le : ∀ u : Vec8, VoronoiCell InE8 u → dot u w ≤ 1 := by
    intro u hu
    have hw_e8 : InE8 w := Or.inl ⟨tuple8 1 1 0 0 0 0 0 0,
      fin8_forall (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w])
                  (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w]), by decide⟩
    have hle := hu w hw_e8
    rw [distSq_expand] at hle
    have hwn : normSq w = 2 := by unfold normSq dot; rw [sumFin8]; simp [w]; grind
    rw [hwn] at hle; grind
  have hdot_qtop : dot qtop w ≤ dot rm w + 1 := by
    have h1 := hdot_w_le (vsub qtop r') hr'_V
    have h2 := hrm_max r' hr'_mem
    have hlin : dot (vsub qtop r') w = dot qtop w - dot r' w := by
      unfold dot vsub; rw [sumFin8, sumFin8, sumFin8]; grind
    grind
  let u0 := phi8Inv (vsub p0 s)
  let u1 := phi8Inv (vsub p1 s)
  have hu0_n : normSq u0 ≤ 1 := e8_covering_radius_sq u0 ((hphi_vor _).mp hp0_phi)
  have hu1_n : normSq u1 ≤ 1 := e8_covering_radius_sq u1 ((hphi_vor _).mp hp1_phi)
  have hu0_0 : 1 ≤ u0 0 := by
    dsimp [u0, phi8Inv, vsub, p0, vadd]
    unfold dot at hdot_qtop; rw [sumFin8, sumFin8] at hdot_qtop
    simp [qtop, vadd, w] at hdot_qtop; grind
  have hu1_0 : 1 ≤ u1 0 := by
    dsimp [u1, phi8Inv, vsub, p1, vadd]
    unfold dot at hdot_qtop; rw [sumFin8, sumFin8] at hdot_qtop
    simp [qtop, vadd, w] at hdot_qtop; grind
  have hu0_1 : u0 1 = 0 := by
    unfold normSq dot at hu0_n; rw [sumFin8] at hu0_n
    have s0 : 1 ≤ u0 0 * u0 0 := by have := Rat.mul_nonneg (show 0 ≤ u0 0 - 1 by grind) (show 0 ≤ u0 0 + 1 by grind); grind
    have := rat_sq_nonneg (u0 1); have := rat_sq_nonneg (u0 2); have := rat_sq_nonneg (u0 3)
    have := rat_sq_nonneg (u0 4); have := rat_sq_nonneg (u0 5); have := rat_sq_nonneg (u0 6); have := rat_sq_nonneg (u0 7)
    have hsq0 : u0 1 * u0 1 = 0 := by grind
    exact Classical.byContradiction (fun hne => by
      have hpos : 0 < u0 1 * u0 1 := by
        by_cases hp : 0 < u0 1
        · exact Rat.mul_pos hp hp
        · exact Rat.mul_pos (show 0 < -u0 1 by grind) (show 0 < -u0 1 by grind) |> fun h => by grind
      grind)
  have hu1_1 : u1 1 = 0 := by
    unfold normSq dot at hu1_n; rw [sumFin8] at hu1_n
    have s0 : 1 ≤ u1 0 * u1 0 := by have := Rat.mul_nonneg (show 0 ≤ u1 0 - 1 by grind) (show 0 ≤ u1 0 + 1 by grind); grind
    have := rat_sq_nonneg (u1 1); have := rat_sq_nonneg (u1 2); have := rat_sq_nonneg (u1 3)
    have := rat_sq_nonneg (u1 4); have := rat_sq_nonneg (u1 5); have := rat_sq_nonneg (u1 6); have := rat_sq_nonneg (u1 7)
    have hsq0 : u1 1 * u1 1 = 0 := by grind
    exact Classical.byContradiction (fun hne => by
      have hpos : 0 < u1 1 * u1 1 := by
        by_cases hp : 0 < u1 1
        · exact Rat.mul_pos hp hp
        · exact Rat.mul_pos (show 0 < -u1 1 by grind) (show 0 < -u1 1 by grind) |> fun h => by grind
      grind)
  dsimp [u0, u1, phi8Inv, vsub, p0, p1, vadd] at hu0_1 hu1_1
  grind

-- ============================================================================
-- PART 5B: Universal All-Scale Non-Rep-Tile Impossibility (ALL alpha > 1,
--          including ALL integer nestings m*D_4 subset D_4, m*E_8 subset E_8)
-- ============================================================================

private theorem eq_zero_of_sumFin_nonneg_le_zero {n : Nat} (f : Fin n → Rat)
    (hf : ∀ i, 0 ≤ f i) (hsum : sumFin f ≤ 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ k ih =>
    simp only [sumFin] at hsum
    have h1 := sumFin_nonneg (fun i : Fin k => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf (Fin.last k)
    have h1z : sumFin (fun i : Fin k => f i.castSucc) ≤ 0 := by grind
    have h2z : f (Fin.last k) = 0 := by grind
    intro i
    by_cases hlast : i = Fin.last k
    · subst hlast; exact h2z
    · have hi' : i.val < k := by
        have := i.isLt; have hne : i.val ≠ k := fun h => hlast (Fin.ext h); omega
      let i' : Fin k := ⟨i.val, hi'⟩
      have hic : i'.castSucc = i := Fin.ext rfl
      rw [← hic]
      exact ih (fun j => f j.castSucc) (fun j => hf j.castSucc) h1z i'

private theorem rat_eq_zero_of_sq_eq_zero (a : Rat) (h : a * a = 0) : a = 0 :=
  Classical.byContradiction (fun hne => by
    have hpos : 0 < a * a := by
      by_cases hp : 0 < a
      · exact Rat.mul_pos hp hp
      · have := Rat.mul_pos (show 0 < -a by grind) (show 0 < -a by grind); grind
    grind)

private theorem vec_eq_zero_of_normSq_le_zero {d : Nat} (v : Vec d) (h : normSq v ≤ 0) :
    ∀ i : Fin d, v i = 0 := by
  have hsq := eq_zero_of_sumFin_nonneg_le_zero (fun i => v i * v i)
    (fun i => rat_sq_nonneg (v i)) h
  intro i
  exact rat_eq_zero_of_sq_eq_zero (v i) (hsq i)

private theorem parallelogram_law {d : Nat} (a b : Vec d) :
    normSq (vadd a b) + normSq (vsub a b) = 2 * normSq a + 2 * normSq b := by
  unfold normSq dot vadd vsub
  rw [← sumFin_add, ← sumFin_mul_left, ← sumFin_mul_left, ← sumFin_add]
  congr 1; funext i; grind

private theorem dot_vadd_left {d : Nat} (a b c : Vec d) :
    dot (vadd a b) c = dot a c + dot b c := by
  unfold dot vadd; rw [← sumFin_add]; congr 1; funext i; grind

private theorem dot_vsub_left {d : Nat} (a b c : Vec d) :
    dot (vsub a b) c = dot a c - dot b c := by
  unfold dot vsub; rw [← sumFin_sub]; congr 1; funext i; grind

private theorem dot_vsmul_left {d : Nat} (k : Rat) (a b : Vec d) :
    dot (vsmul k a) b = k * dot a b := by
  unfold dot vsmul; rw [← sumFin_mul_left]; congr 1; funext i; grind

private theorem normSq_vsmul {d : Nat} (k : Rat) (a : Vec d) :
    normSq (vsmul k a) = (k * k) * normSq a := by
  unfold normSq dot vsmul; rw [← sumFin_mul_left]; congr 1; funext i; grind

private theorem distSq_symm {d : Nat} (x y : Vec d) : distSq x y = distSq y x := by
  unfold distSq normSq dot vsub; congr 1; funext i; grind

private def minAbove (lo hi : Rat) : List Rat → Rat
  | [] => hi
  | x :: xs => minAbove lo (if lo < x ∧ x < hi then x else hi) xs

private theorem minAbove_spec (lo hi : Rat) (S : List Rat) (h : lo < hi) :
    lo < minAbove lo hi S ∧ minAbove lo hi S ≤ hi ∧
      ∀ x ∈ S, ¬ (lo < x ∧ x < minAbove lo hi S) := by
  induction S generalizing hi with
  | nil => exact ⟨h, by dsimp [minAbove]; grind, fun _ hx => nomatch hx⟩
  | cons a xs ih =>
    dsimp [minAbove]
    by_cases hcond : lo < a ∧ a < hi
    · simp only [hcond]
      rcases ih a hcond.1 with ⟨h1, h2, h3⟩
      refine ⟨h1, by grind, ?_⟩
      intro x hx
      cases hx with
      | head => grind
      | tail _ hxt => exact h3 x hxt
    · simp only [hcond, ↓reduceIte]
      rcases ih hi h with ⟨h1, h2, h3⟩
      refine ⟨h1, h2, ?_⟩
      intro x hx
      cases hx with
      | head => grind
      | tail _ hxt => exact h3 x hxt

private theorem exists_rat_avoiding (lo hi : Rat) (h : lo < hi) (S : List Rat) :
    ∃ y : Rat, lo < y ∧ y < hi ∧ y ∉ S := by
  rcases minAbove_spec lo hi S h with ⟨h1, h2, h3⟩
  let y := (lo + minAbove lo hi S) / 2
  refine ⟨y, by dsimp [y]; grind, by dsimp [y]; grind, fun hy => ?_⟩
  exact h3 y hy ⟨by dsimp [y]; grind, by dsimp [y]; grind⟩

private theorem exists_remove_mem {α : Type} (a : α) (L : List α) (ha : a ∈ L) :
    ∃ L' : List α, L'.length < L.length ∧ ∀ x, x ∈ L' ↔ x ∈ L ∧ x ≠ a := by
  induction L with
  | nil => cases ha
  | cons hd tl ih =>
    by_cases hda : hd = a
    · subst hda
      by_cases hat : hd ∈ tl
      · rcases ih hat with ⟨L', hlen, hmem⟩
        refine ⟨L', by simp; omega, fun x => ?_⟩
        rw [hmem]; simp only [List.mem_cons]
        constructor
        · rintro ⟨hx, hne⟩; exact ⟨Or.inr hx, hne⟩
        · rintro ⟨rfl | hx, hne⟩
          · exact absurd rfl hne
          · exact ⟨hx, hne⟩
      · refine ⟨tl, by simp, fun x => ?_⟩
        simp only [List.mem_cons]
        constructor
        · intro hx; exact ⟨Or.inr hx, fun h => hat (h ▸ hx)⟩
        · rintro ⟨rfl | hx, hne⟩
          · exact absurd rfl hne
          · exact hx
    · have hat : a ∈ tl := by cases ha with | head => exact absurd rfl hda | tail _ h => exact h
      rcases ih hat with ⟨L', hlen, hmem⟩
      refine ⟨hd :: L', by simp; omega, fun x => ?_⟩
      simp only [List.mem_cons, hmem]
      constructor
      · rintro (rfl | ⟨hx, hne⟩)
        · exact ⟨Or.inl rfl, hda⟩
        · exact ⟨Or.inr hx, hne⟩
      · rintro ⟨rfl | hx, hne⟩
        · exact Or.inl rfl
        · exact Or.inr ⟨hx, hne⟩

/-- Convexity of any Voronoi cell (3-point convex combination). -/
private theorem voronoi_convex3 {d : Nat} {L : Vec d → Prop}
    {u1 u2 u3 : Vec d} (h1 : VoronoiCell L u1) (h2 : VoronoiCell L u2) (h3 : VoronoiCell L u3)
    {p q r : Rat} (hp : 0 ≤ p) (hq : 0 ≤ q) (hr : 0 ≤ r) (hsum : p + q + r = 1) :
    VoronoiCell L (vadd (vadd (vsmul p u1) (vsmul q u2)) (vsmul r u3)) := by
  intro v hv
  rw [distSq_expand]
  have d1 := h1 v hv; rw [distSq_expand] at d1
  have d2 := h2 v hv; rw [distSq_expand] at d2
  have d3 := h3 v hv; rw [distSq_expand] at d3
  have hd : dot (vadd (vadd (vsmul p u1) (vsmul q u2)) (vsmul r u3)) v =
      p * dot u1 v + q * dot u2 v + r * dot u3 v := by
    rw [dot_vadd_left, dot_vadd_left, dot_vsmul_left, dot_vsmul_left, dot_vsmul_left]
  rw [hd]
  have mp := Rat.mul_nonneg hp (show 0 ≤ normSq v - 2 * dot u1 v by grind)
  have mq := Rat.mul_nonneg hq (show 0 ≤ normSq v - 2 * dot u2 v by grind)
  have mr := Rat.mul_nonneg hr (show 0 ≤ normSq v - 2 * dot u3 v by grind)
  have hcomb : p * (normSq v - 2 * dot u1 v) + q * (normSq v - 2 * dot u2 v) +
               r * (normSq v - 2 * dot u3 v) =
               (p + q + r) * normSq v - 2 * (p * dot u1 v + q * dot u2 v + r * dot u3 v) := by grind
  rw [hsum] at hcomb
  grind

/-- Scaled Voronoi equivalence `V(alpha * L) = alpha * V(L)` for `alpha > 0`. -/
private theorem voronoi_scaled_iff {d : Nat} (α : Rat) (hα : 0 < α) (L : Vec d → Prop) (y : Vec d) :
    VoronoiCell (InScaled α L) y ↔ VoronoiCell L (vsmul (1 / α) y) := by
  have hα_ne : α ≠ 0 := by grind
  have hα2 : 0 < α * α := Rat.mul_pos hα hα
  have hinv : α * (1 / α) = 1 := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (hb := hα_ne)
  have hy_eq : vsmul α (vsmul (1 / α) y) = y := by
    funext i; unfold vsmul; rw [← Rat.mul_assoc, hinv]; grind
  have hn : normSq y = (α * α) * normSq (vsmul (1 / α) y) := by
    rw [← normSq_vsmul, hy_eq]
  have hd : ∀ v : Vec d, distSq y (vsmul α v) = (α * α) * distSq (vsmul (1 / α) y) v := by
    intro v; unfold distSq
    have : vsub y (vsmul α v) = vsmul α (vsub (vsmul (1 / α) y) v) := by
      funext i; unfold vsub vsmul
      have : α * ((1 / α) * y i) = y i := by rw [← Rat.mul_assoc, hinv]; grind
      grind
    rw [this, normSq_vsmul]
  constructor
  · intro h v hv
    have hle := h (vsmul α v) ⟨v, hv, rfl⟩
    rw [hn, hd v] at hle
    exact Classical.byContradiction (fun hlt => by
      have := Rat.mul_pos hα2 (show 0 < normSq (vsmul (1 / α) y) - distSq (vsmul (1 / α) y) v by grind)
      grind)
  · rintro h c ⟨v, hv, rfl⟩
    have hle := h v hv
    rw [hn, hd v]
    have := Rat.mul_nonneg (show 0 ≤ α * α by grind)
      (show 0 ≤ distSq (vsmul (1 / α) y) v - normSq (vsmul (1 / α) y) by grind)
    grind

/-- Two-line Voronoi tie transfer: if `L` is closed under addition, `r2 - r1 ∈ L`,
    `x ∈ r1 + V(L)`, and `||x - r2||^2 <= ||x - r1||^2`, then `x ∈ r2 + V(L)`. -/
private theorem voronoi_transfer {d : Nat} {L : Vec d → Prop}
    (hadd : ∀ a b, L a → L b → L (vadd a b))
    {x r1 r2 : Vec d}
    (hx1 : VoronoiCell L (vsub x r1))
    (hdiff : L (vsub r2 r1))
    (hle : normSq (vsub x r2) ≤ normSq (vsub x r1)) :
    VoronoiCell L (vsub x r2) := by
  intro v hv
  have h1 := hx1 (vadd (vsub r2 r1) v) (hadd _ _ hdiff hv)
  have heq : vsub (vsub x r2) v = vsub (vsub x r1) (vadd (vsub r2 r1) v) := by
    funext i; unfold vsub vadd; grind
  unfold distSq at h1 ⊢
  rw [heq]; grind

/-- **Exact Rational Connectedness Lemma (Zero Real Analysis / Zero Topology):**
    A finite family of pairwise-disjoint Voronoi tiles `r + V(L)` (whose pairwise differences
    lie in the additive subgroup `L`) CANNOT cover a rational line segment `[tL, tR]`
    unless a SINGLE tile covers both endpoints `tL` and `tR`! -/
private theorem voronoi_cover_single_of_disjoint {d : Nat} {L : Vec d → Prop}
    (hadd : ∀ a b, L a → L b → L (vadd a b))
    (p0 dir : Vec d) (n : Nat) :
    ∀ (C : List (Vec d)), C.length ≤ n →
    (∀ r1 ∈ C, ∀ r2 ∈ C, L (vsub r1 r2)) →
    ∀ (tL tR : Rat), tL < tR →
    (∀ t : Rat, tL ≤ t → t ≤ tR →
      ∀ r1 ∈ C, ∀ r2 ∈ C,
        VoronoiCell L (vsub (vadd p0 (vsmul t dir)) r1) →
        VoronoiCell L (vsub (vadd p0 (vsmul t dir)) r2) → r1 = r2) →
    (∀ t : Rat, tL ≤ t → t ≤ tR →
      ∃ r ∈ C, VoronoiCell L (vsub (vadd p0 (vsmul t dir)) r)) →
    ∃ r ∈ C,
      VoronoiCell L (vsub (vadd p0 (vsmul tL dir)) r) ∧
      VoronoiCell L (vsub (vadd p0 (vsmul tR dir)) r) := by
  induction n with
  | zero =>
    intro C hlen _ tL tR htLR _ hcov
    rcases hcov tL (by grind) (by grind) with ⟨r, hr, _⟩
    cases C with
    | nil => cases hr
    | cons _ _ => simp at hlen
  | succ k ih =>
    intro C hlen hdiff tL tR htLR hdisj hcov
    rcases hcov tL (by grind) (by grind) with ⟨rL, hrL_mem, hrL_cov⟩
    rcases hcov tR (by grind) (by grind) with ⟨rR, hrR_mem, hrR_cov⟩
    by_cases hsame : rL = rR
    · subst hsame; exact ⟨rL, hrL_mem, hrL_cov, hrR_cov⟩
    · exfalso
      let γ : Rat → Vec d := fun t => vadd p0 (vsmul t dir)
      let A : Rat := 2 * dot dir (vsub rR rL)
      let B : Rat := 2 * dot p0 (vsub rR rL) + normSq rL - normSq rR
      have hg : ∀ t : Rat, normSq (vsub (γ t) rL) - normSq (vsub (γ t) rR) = A * t + B := by
        intro t
        have h1 : normSq (vsub (γ t) rL) = normSq (γ t) - 2 * dot (γ t) rL + normSq rL :=
          distSq_expand (γ t) rL
        have h2 : normSq (vsub (γ t) rR) = normSq (γ t) - 2 * dot (γ t) rR + normSq rR :=
          distSq_expand (γ t) rR
        have hdsub : dot (γ t) rR - dot (γ t) rL = dot (γ t) (vsub rR rL) := by
          unfold dot vsub; rw [← sumFin_sub]; congr 1; funext i; grind
        have hdlin : dot (γ t) (vsub rR rL) = dot p0 (vsub rR rL) + t * dot dir (vsub rR rL) := by
          dsimp [γ]; rw [dot_vadd_left, dot_vsmul_left]
        dsimp [A, B]; grind
      have hgL_le : A * tL + B ≤ 0 := by
        have hstep := hrL_cov (vsub rR rL) (hdiff rR hrR_mem rL hrL_mem)
        have heq : vsub (vsub (γ tL) rL) (vsub rR rL) = vsub (γ tL) rR := by
          funext i; unfold vsub; grind
        unfold distSq at hstep; rw [heq] at hstep
        have := hg tL; grind
      have hgL_lt : A * tL + B < 0 := by
        exact Classical.byContradiction (fun hge => by
          have hle : normSq (vsub (γ tL) rR) ≤ normSq (vsub (γ tL) rL) := by have := hg tL; grind
          have htr := voronoi_transfer hadd hrL_cov (hdiff rR hrR_mem rL hrL_mem) hle
          exact hsame (hdisj tL (by grind) (by grind) rL hrL_mem rR hrR_mem hrL_cov htr))
      have hgR_ge : 0 ≤ A * tR + B := by
        have hstep := hrR_cov (vsub rL rR) (hdiff rL hrL_mem rR hrR_mem)
        have heq : vsub (vsub (γ tR) rR) (vsub rL rR) = vsub (γ tR) rL := by
          funext i; unfold vsub; grind
        unfold distSq at hstep; rw [heq] at hstep
        have := hg tR; grind
      have hgR_gt : 0 < A * tR + B := by
        exact Classical.byContradiction (fun hle0 => by
          have hle : normSq (vsub (γ tR) rL) ≤ normSq (vsub (γ tR) rR) := by have := hg tR; grind
          have htr := voronoi_transfer hadd hrR_cov (hdiff rL hrL_mem rR hrR_mem) hle
          exact hsame (hdisj tR (by grind) (by grind) rL hrL_mem rR hrR_mem htr hrR_cov))
      have hA_pos : 0 < A := by
        exact Classical.byContradiction (fun hle0 => by
          have := Rat.mul_nonneg (show 0 ≤ -A by grind) (show 0 ≤ tR - tL by grind)
          grind)
      have hA_ne : A ≠ 0 := by grind
      let tStar : Rat := (-B) / A
      have hgStar : A * tStar + B = 0 := by
        dsimp [tStar]; rw [Rat.mul_comm, Rat.div_mul_cancel (hb := hA_ne)]; grind
      have htL_lt : tL < tStar := by
        exact Classical.byContradiction (fun hge => by
          have := Rat.mul_nonneg (show 0 ≤ A by grind) (show 0 ≤ tL - tStar by grind)
          grind)
      have htR_gt : tStar < tR := by
        exact Classical.byContradiction (fun hle => by
          have := Rat.mul_nonneg (show 0 ≤ A by grind) (show 0 ≤ tStar - tR by grind)
          grind)
      -- Exclude rR from C; on [tL, tStar], g(t) <= 0 so rR can never cover any t in [tL, tStar]!
      rcases exists_remove_mem rR C hrR_mem with ⟨C', hC'len, hC'mem⟩
      have hC'cov : ∀ t : Rat, tL ≤ t → t ≤ tStar → ∃ r ∈ C', VoronoiCell L (vsub (γ t) r) := by
        intro t ht1 ht2
        rcases hcov t ht1 (by grind) with ⟨r, hr_mem, hr_cov⟩
        have hneR : r ≠ rR := by
          intro heq
          rw [heq] at hr_cov
          have hgt : A * t + B ≤ 0 := by
            have := Rat.mul_nonneg (show 0 ≤ A by grind) (show 0 ≤ tStar - t by grind)
            grind
          have hle : normSq (vsub (γ t) rL) ≤ normSq (vsub (γ t) rR) := by have := hg t; grind
          have htr := voronoi_transfer hadd hr_cov (hdiff rL hrL_mem rR hrR_mem) hle
          exact hsame (hdisj t ht1 (by grind) rL hrL_mem rR hrR_mem htr hr_cov)
        exact ⟨r, (hC'mem r).mpr ⟨hr_mem, hneR⟩, hr_cov⟩
      have hsingle := ih C' (by omega)
        (fun r1 hr1 r2 hr2 => hdiff r1 ((hC'mem r1).mp hr1).1 r2 ((hC'mem r2).mp hr2).1)
        tL tStar htL_lt
        (fun t ht1 ht2 r1 hr1 r2 hr2 h1 h2 =>
          hdisj t ht1 (by grind) r1 ((hC'mem r1).mp hr1).1 r2 ((hC'mem r2).mp hr2).1 h1 h2)
        hC'cov
      rcases hsingle with ⟨r0, hr0_mem, hr0_L, hr0_Star⟩
      have hr0_C : r0 ∈ C := ((hC'mem r0).mp hr0_mem).1
      have hr0_eq_L : r0 = rL := hdisj tL (by grind) (by grind) r0 hr0_C rL hrL_mem hr0_L hrL_cov
      rw [hr0_eq_L] at hr0_Star
      -- Now rL covers tStar where g(tStar) = 0, so rR ALSO covers tStar -> contradiction!
      have hleStar : normSq (vsub (γ tStar) rR) ≤ normSq (vsub (γ tStar) rL) := by
        have := hg tStar; grind
      have htrStar := voronoi_transfer hadd hr0_Star (hdiff rR hrR_mem rL hrL_mem) hleStar
      exact hsame (hdisj tStar (by grind) (by grind) rL hrL_mem rR hrR_mem hr0_Star htrStar)

/-- **Covering-to-Packing Facet Intersection Rigidity:**
    Whenever `R(L)^2 <= 1` and `||w||^2 = 2`, any two centers with `||r1 - r2||^2 >= 2`
    can meet on the supporting facet `dot (x - r_k) w = 1` at MOST AT ONE SINGLE POINT
    `x = (r1 + r2 + w) / 2`! -/
private theorem facet_inter_unique {d : Nat} {L : Vec d → Prop}
    (hcov : ∀ u : Vec d, VoronoiCell L u → normSq u ≤ 1)
    {w r1 r2 x : Vec d}
    (hwn : normSq w = 2)
    (hsep : 2 ≤ distSq r1 r2)
    (hx1 : VoronoiCell L (vsub x r1)) (hx2 : VoronoiCell L (vsub x r2))
    (hd1 : dot (vsub x r1) w = 1) (hd2 : dot (vsub x r2) w = 1) :
    ∀ i : Fin d, 2 * x i = r1 i + r2 i + w i := by
  let a : Vec d := vsub (vsub x r1) (vsmul ((1 : Rat) / 2) w)
  let b : Vec d := vsub (vsub x r2) (vsmul ((1 : Rat) / 2) w)
  have ha : normSq a ≤ (1 : Rat) / 2 := by
    have h1 : normSq a = distSq (vsub x r1) (vsmul ((1 : Rat) / 2) w) := rfl
    rw [h1, distSq_expand, normSq_vsmul]
    have hda : dot (vsub x r1) (vsmul ((1 : Rat) / 2) w) = ((1 : Rat) / 2) * dot (vsub x r1) w := by
      unfold dot vsmul; rw [← sumFin_mul_left]; congr 1; funext i; grind
    rw [hda, hd1, hwn]
    have := hcov _ hx1; grind
  have hb : normSq b ≤ (1 : Rat) / 2 := by
    have h1 : normSq b = distSq (vsub x r2) (vsmul ((1 : Rat) / 2) w) := rfl
    rw [h1, distSq_expand, normSq_vsmul]
    have hdb : dot (vsub x r2) (vsmul ((1 : Rat) / 2) w) = ((1 : Rat) / 2) * dot (vsub x r2) w := by
      unfold dot vsmul; rw [← sumFin_mul_left]; congr 1; funext i; grind
    rw [hdb, hd2, hwn]
    have := hcov _ hx2; grind
  have hab_sub : normSq (vsub a b) = distSq r1 r2 := by
    rw [distSq_symm]; unfold distSq
    have : vsub a b = vsub r2 r1 := by funext i; dsimp [a, b]; unfold vsub vsmul; grind
    rw [this]
  have hpar := parallelogram_law a b
  have hab_add_le : normSq (vadd a b) ≤ 0 := by rw [hab_sub] at hpar; grind
  have hzero := vec_eq_zero_of_normSq_le_zero (vadd a b) hab_add_le
  intro i
  have hi := hzero i
  dsimp [a, b] at hi; unfold vadd vsub vsmul at hi; grind

/-- **Single-Tile Facet Diameter Bound:**
    Whenever `R(L)^2 <= 1` and `||w||^2 = 2`, any two points `x1, x2` inside the SAME
    tile's supporting facet `dot (x_k - r) w = 1` satisfy `distSq x1 x2 <= 2`! -/
private theorem facet_single_tile_diam_le_two {d : Nat} {L : Vec d → Prop}
    (hcov : ∀ u : Vec d, VoronoiCell L u → normSq u ≤ 1)
    {w r x1 x2 : Vec d}
    (hwn : normSq w = 2)
    (hx1 : VoronoiCell L (vsub x1 r)) (hx2 : VoronoiCell L (vsub x2 r))
    (hd1 : dot (vsub x1 r) w = 1) (hd2 : dot (vsub x2 r) w = 1) :
    distSq x1 x2 ≤ 2 := by
  let a1 : Vec d := vsub (vsub x1 r) (vsmul ((1 : Rat) / 2) w)
  let a2 : Vec d := vsub (vsub x2 r) (vsmul ((1 : Rat) / 2) w)
  have ha1 : normSq a1 ≤ (1 : Rat) / 2 := by
    have h1 : normSq a1 = distSq (vsub x1 r) (vsmul ((1 : Rat) / 2) w) := rfl
    rw [h1, distSq_expand, normSq_vsmul]
    have hda : dot (vsub x1 r) (vsmul ((1 : Rat) / 2) w) = ((1 : Rat) / 2) * dot (vsub x1 r) w := by
      unfold dot vsmul; rw [← sumFin_mul_left]; congr 1; funext i; grind
    rw [hda, hd1, hwn]
    have := hcov _ hx1; grind
  have ha2 : normSq a2 ≤ (1 : Rat) / 2 := by
    have h1 : normSq a2 = distSq (vsub x2 r) (vsmul ((1 : Rat) / 2) w) := rfl
    rw [h1, distSq_expand, normSq_vsmul]
    have hda : dot (vsub x2 r) (vsmul ((1 : Rat) / 2) w) = ((1 : Rat) / 2) * dot (vsub x2 r) w := by
      unfold dot vsmul; rw [← sumFin_mul_left]; congr 1; funext i; grind
    rw [hda, hd2, hwn]
    have := hcov _ hx2; grind
  have hsub : vsub a1 a2 = vsub x1 x2 := by funext i; dsimp [a1, a2]; unfold vsub vsmul; grind
  have hpar := parallelogram_law a1 a2
  have hnn := normSq_nonneg (vadd a1 a2)
  unfold distSq; rw [← hsub]; grind

/-- **MASTER GENERIC OBSTRUCTION THEOREM:**
    Any additive lattice `L` in `Q^d` with `lambda_1(L)^2 >= 2`, `R(L)^2 <= 1`, a root `w`
    of norm^2 = 2, and a 2D face triangle `conv(v1, v2, v3) subset F_w` of width `distSq v1 v2 = 2`
    CANNOT be Voronoi-rep-tiled by `s + alpha * V(L)` for ANY rational `alpha > 1`, ANY shift `s`,
    and ANY nonempty finite center set `C` with pairwise differences in `L`! -/
private theorem scaled_not_voronoi_reptile_generic {d : Nat} {L : Vec d → Prop}
    (hadd : ∀ a b, L a → L b → L (vadd a b))
    (hmin : ∀ v : Vec d, L v → v ≠ vzero d → 2 ≤ normSq v)
    (hcov_rad : ∀ u : Vec d, VoronoiCell L u → normSq u ≤ 1)
    (w v1 v2 v3 : Vec d) (idx2 : Fin d)
    (hw_L : L w) (hw_norm : normSq w = 2)
    (hv1_V : VoronoiCell L v1) (hv2_V : VoronoiCell L v2) (hv3_V : VoronoiCell L v3)
    (hv1_dot : dot v1 w = 1) (hv2_dot : dot v2 w = 1) (hv3_dot : dot v3 w = 1)
    (hdist12 : distSq v1 v2 = 2)
    (hw_idx2 : w idx2 = 0) (hv1_idx2 : v1 idx2 = 0) (hv2_idx2 : v2 idx2 = 0)
    (hv3_idx2 : v3 idx2 = (1 : Rat) / 2)
    (α : Rat) (hα : 1 < α)
    (s : Vec d) (C : List (Vec d)) (hne : C ≠ [])
    (hdiff : ∀ r1 ∈ C, ∀ r2 ∈ C, L (vsub r1 r2)) :
    ¬ (∀ x : Vec d, VoronoiCell (InScaled α L) (vsub x s) ↔
                    ∃ r ∈ C, VoronoiCell L (vsub x r)) := by
  intro htile
  have hα_pos : 0 < α := by grind
  have hα_ne : α ≠ 0 := by grind
  have hinv : α * (1 / α) = 1 := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (hb := hα_ne)
  have hdot_le : ∀ u : Vec d, VoronoiCell L u → dot u w ≤ 1 := by
    intro u hu
    have hle := hu w hw_L
    rw [distSq_expand, hw_norm] at hle; grind
  -- Step 1: Match the supporting hyperplane dot x w = dot s w + alpha = M_C + 1
  rcases list_exists_max (fun r => dot r w) C hne with ⟨rm, hrm_mem, hrm_max⟩
  let qtop : Vec d := vadd s (vsmul α v1)
  have hqtop_in : VoronoiCell (InScaled α L) (vsub qtop s) := by
    rw [voronoi_scaled_iff α hα_pos]
    have : vsmul (1 / α) (vsub qtop s) = v1 := by
      funext i; dsimp [qtop]; unfold vsmul vsub vadd
      have h1 : (1 / α) * (s i + α * v1 i - s i) = ((1 / α) * α) * v1 i := by grind
      rw [h1, Rat.mul_comm (1 / α) α, hinv]; grind
    rwa [this]
  rcases (htile qtop).mp hqtop_in with ⟨r', hr'_mem, hr'_V⟩
  have hsup1 : dot s w + α ≤ dot rm w + 1 := by
    have h1 := hdot_le (vsub qtop r') hr'_V
    have h2 := hrm_max r' hr'_mem
    have h3 : dot qtop w = dot s w + α := by
      dsimp [qtop]; rw [dot_vadd_left, dot_vsmul_left, hv1_dot]; grind
    rw [dot_vsub_left] at h1; grind
  let ptop : Vec d := vadd rm v1
  have hptop_in : VoronoiCell (InScaled α L) (vsub ptop s) :=
    (htile ptop).mpr ⟨rm, hrm_mem, by
      have : vsub ptop rm = v1 := by funext i; dsimp [ptop]; unfold vsub vadd; grind
      rwa [this]⟩
  have hsup2 : dot rm w + 1 ≤ dot s w + α := by
    have h1 := hdot_le _ ((voronoi_scaled_iff α hα_pos L _).mp hptop_in)
    rw [dot_vsmul_left, dot_vsub_left] at h1
    have h2 : dot ptop w = dot rm w + 1 := by
      dsimp [ptop]; rw [dot_vadd_left, hv1_dot]
    rw [h2] at h1
    have := Rat.mul_nonneg (show 0 ≤ α by grind)
      (show 0 ≤ 1 - (1 / α) * (dot rm w + 1 - dot s w) by grind)
    have hmul : α * ((1 / α) * (dot rm w + 1 - dot s w)) = dot rm w + 1 - dot s w := by
      rw [← Rat.mul_assoc, hinv]; grind
    grind
  have hM_eq : dot s w + α = dot rm w + 1 := by grind
  -- Step 2: Choose slice height y* in (s idx2, s idx2 + (alpha - 1)/2) avoiding all (r1 idx2 + r2 idx2)/2
  let badY : List Rat := C.flatMap (fun r1 => C.map (fun r2 => (r1 idx2 + r2 idx2) / 2))
  rcases exists_rat_avoiding (s idx2) (s idx2 + (α - 1) / 2) (by grind) badY with
    ⟨yStar, hyLo, hyHi, hyAvoid⟩
  let bStar : Rat := (yStar - s idx2) / α
  have hαb : α * bStar = yStar - s idx2 := by
    dsimp [bStar]; rw [Rat.mul_comm, Rat.div_mul_cancel (hb := hα_ne)]
  have hb_pos : 0 < bStar := by
    exact Classical.byContradiction (fun hle => by
      have := Rat.mul_nonneg (show 0 ≤ α by grind) (show 0 ≤ -bStar by grind); grind)
  have hb_lt : 2 * α * bStar < α - 1 := by grind
  have hb_half : bStar < (1 : Rat) / 2 := by
    exact Classical.byContradiction (fun hge => by
      have := Rat.mul_nonneg (show 0 ≤ 2 * α by grind) (show 0 ≤ bStar - (1 : Rat) / 2 by grind); grind)
  let T : Rat := (1 : Rat) / 2 - bStar
  have hT_pos : 0 < T := by dsimp [T]; grind
  -- Step 3: Define the 1D rational segment gamma(t) = p0 + t * dir for t in [-T, T]
  let p0 : Vec d := vadd s (vsmul α (vadd (vadd (vsmul T v1) (vsmul T v2)) (vsmul (2 * bStar) v3)))
  let dir : Vec d := vsmul α (vsub v1 v2)
  let γ : Rat → Vec d := fun t => vadd p0 (vsmul t dir)
  have hγ_u : ∀ t : Rat,
      vsmul (1 / α) (vsub (γ t) s) =
      vadd (vadd (vsmul (T + t) v1) (vsmul (T - t) v2)) (vsmul (2 * bStar) v3) := by
    intro t; funext i; dsimp [γ, p0, dir]; unfold vadd vsub vsmul
    have hlin : (1 / α) * (s i + α * (T * v1 i + T * v2 i + 2 * bStar * v3 i) +
                  t * (α * (v1 i - v2 i)) - s i) =
                ((1 / α) * α) * ((T + t) * v1 i + (T - t) * v2 i + 2 * bStar * v3 i) := by grind
    rw [hlin, Rat.mul_comm (1 / α) α, hinv]; grind
  have hγ_cov : ∀ t : Rat, -T ≤ t → t ≤ T → ∃ r ∈ C, VoronoiCell L (vsub (γ t) r) := by
    intro t ht1 ht2
    apply (htile (γ t)).mp
    rw [voronoi_scaled_iff α hα_pos, hγ_u t]
    exact voronoi_convex3 hv1_V hv2_V hv3_V (by grind) (by grind) (by grind) (by dsimp [T]; grind)
  have hγ_dot : ∀ t : Rat, dot (γ t) w = dot s w + α := by
    intro t
    have h1 : γ t = vadd s (vsmul α (vsmul (1 / α) (vsub (γ t) s))) := by
      funext i; unfold vadd vsub vsmul
      have : α * ((1 / α) * (γ t i - s i)) = γ t i - s i := by rw [← Rat.mul_assoc, hinv]; grind
      grind
    rw [h1, dot_vadd_left, dot_vsmul_left, hγ_u t,
        dot_vadd_left, dot_vadd_left, dot_vsmul_left, dot_vsmul_left, dot_vsmul_left,
        hv1_dot, hv2_dot, hv3_dot]
    dsimp [T]; grind
  have hγ_idx2 : ∀ t : Rat, γ t idx2 = yStar := by
    intro t; dsimp [γ, p0, dir]; unfold vadd vsub vsmul; dsimp only
    rw [hv1_idx2, hv2_idx2, hv3_idx2]; grind
  -- Step 4: Every tile covering gamma(t) hits the supporting facet dot (gamma(t) - r) w = 1,
  --         and NO two distinct tiles can both cover gamma(t)!
  have hγ_facet : ∀ t : Rat, ∀ r ∈ C, VoronoiCell L (vsub (γ t) r) → dot (vsub (γ t) r) w = 1 := by
    intro t r hr_mem hr_cov
    have hle := hdot_le (vsub (γ t) r) hr_cov
    have hrm := hrm_max r hr_mem
    rw [dot_vsub_left, hγ_dot t] at hle ⊢; grind
  have hγ_disj : ∀ t : Rat, -T ≤ t → t ≤ T →
      ∀ r1 ∈ C, ∀ r2 ∈ C,
        VoronoiCell L (vsub (γ t) r1) → VoronoiCell L (vsub (γ t) r2) → r1 = r2 := by
    intro t _ _ r1 hr1 r2 hr2 h1 h2
    exact Classical.byContradiction (fun hne12 => by
      have hsub_ne : vsub r1 r2 ≠ vzero d := by
        intro heq; apply hne12; funext i
        have := congrFun heq i; unfold vsub vzero at this; grind
      have hsep : 2 ≤ distSq r1 r2 := hmin (vsub r1 r2) (hdiff r1 hr1 r2 hr2) hsub_ne
      have heq := facet_inter_unique hcov_rad hw_norm hsep h1 h2
        (hγ_facet t r1 hr1 h1) (hγ_facet t r2 hr2 h2) idx2
      rw [hγ_idx2 t, hw_idx2] at heq
      have hy_eq : yStar = (r1 idx2 + r2 idx2) / 2 := by grind
      have hy_in : yStar ∈ badY := by
        rw [hy_eq]; dsimp [badY]
        exact List.mem_flatMap.mpr ⟨r1, hr1, List.mem_map.mpr ⟨r2, hr2, rfl⟩⟩
      exact hyAvoid hy_in)
  -- Step 5: Connectedness forces ONE tile r to cover BOTH gamma(-T) and gamma(+T),
  --         yet distSq (gamma(T)) (gamma(-T)) = 2 * (alpha * (1 - 2*bStar))^2 > 2!
  rcases voronoi_cover_single_of_disjoint hadd p0 dir C.length C (Nat.le_refl _)
      hdiff (-T) T (by grind) hγ_disj hγ_cov with ⟨r0, hr0_mem, hr0_L, hr0_R⟩
  have hdiam_le : distSq (γ T) (γ (-T)) ≤ 2 :=
    facet_single_tile_diam_le_two hcov_rad hw_norm hr0_R hr0_L
      (hγ_facet T r0 hr0_mem hr0_R) (hγ_facet (-T) r0 hr0_mem hr0_L)
  have hdiam_eq : distSq (γ T) (γ (-T)) = 2 * ((α * (2 * T)) * (α * (2 * T))) := by
    have hdiff_vec : vsub (γ T) (γ (-T)) = vsmul (α * (2 * T)) (vsub v1 v2) := by
      funext i; dsimp [γ, p0, dir]; unfold vadd vsub vsmul; grind
    unfold distSq at hdist12 ⊢
    rw [hdiff_vec, normSq_vsmul, hdist12]; grind
  have hgt1 : 1 < α * (2 * T) := by dsimp [T]; grind
  have hsq_gt : 1 < (α * (2 * T)) * (α * (2 * T)) := by
    have := Rat.mul_pos (show 0 < α * (2 * T) - 1 by grind) (show 0 < α * (2 * T) + 1 by grind)
    grind
  rw [hdiam_eq] at hdiam_le; grind

private theorem inD4_add (a b : Vec4) (ha : InD4 a) (hb : InD4 b) : InD4 (vadd a b) := by
  rcases ha with ⟨za, hza, hpa⟩
  rcases hb with ⟨zb, hzb, hpb⟩
  refine ⟨fun i => za i + zb i, fun i => ?_, by dsimp only; omega⟩
  unfold vadd; rw [hza i, hzb i]; simp [Rat.intCast_add]

private theorem inE8_add (a b : Vec8) (ha : InE8 a) (hb : InE8 b) : InE8 (vadd a b) := by
  rcases ha with ⟨za, hza, hpa⟩ | ⟨za, hza, hpa⟩
  · rcases hb with ⟨zb, hzb, hpb⟩ | ⟨zb, hzb, hpb⟩
    · left; refine ⟨fun i => za i + zb i, fun i => ?_, by dsimp only; omega⟩
      unfold vadd; rw [hza i, hzb i]; simp [Rat.intCast_add]
    · right; refine ⟨fun i => za i + zb i, fun i => ?_, by dsimp only; omega⟩
      have hbi := hzb i; dsimp at hbi ⊢; unfold vadd; rw [hza i]
      simp only [Rat.intCast_add]; grind
  · rcases hb with ⟨zb, hzb, hpb⟩ | ⟨zb, hzb, hpb⟩
    · right; refine ⟨fun i => za i + zb i, fun i => ?_, by dsimp only; omega⟩
      have hai := hza i; dsimp at hai ⊢; unfold vadd; rw [hzb i]
      simp only [Rat.intCast_add]; grind
    · left; refine ⟨fun i => za i + zb i + 1, fun i => ?_, by dsimp only; omega⟩
      have hai := hza i; have hbi := hzb i; dsimp at hai hbi ⊢; unfold vadd
      simp only [Rat.intCast_add]; grind

/-- **THEOREM (Universal All-Scale Non-Rep-Tile Obstruction for `D_4`):**
    For EVERY rational scaling factor `alpha > 1` (covering ALL integer nestings
    `2*D_4, 3*D_4, m*D_4 subset D_4`), EVERY shift `s : Vec4`, and EVERY nonempty finite
    tile set `C` whose pairwise differences lie in `D_4` (including ALL `C subset a + D_4`),
    `s + alpha * V(D_4)` NEVER equals `⋃_{r ∈ C} (r + V(D_4))`! -/
theorem D4_scaled_not_voronoi_reptile (α : Rat) (hα : 1 < α)
    (s : Vec4) (C : List Vec4) (hne : C ≠ [])
    (hdiff : ∀ r1 ∈ C, ∀ r2 ∈ C, InD4 (vsub r1 r2)) :
    ¬ (∀ x : Vec4, VoronoiCell (InScaled α InD4) (vsub x s) ↔
                   ∃ r ∈ C, VoronoiCell InD4 (vsub x r)) := by
  let w : Vec4 := tuple4 1 1 0 0
  let v1 : Vec4 := tuple4 1 0 0 0
  let v2 : Vec4 := tuple4 0 1 0 0
  let v3 : Vec4 := tuple4 ((1 : Rat) / 2) ((1 : Rat) / 2) ((1 : Rat) / 2) 0
  have hv1_V : VoronoiCell InD4 v1 := by
    intro v ⟨z, hz, hpar⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : dot v1 v = (z 0 : Rat) := by unfold dot; rw [sumFin4]; simp [v1, hz]; grind
    have hint : 2 * z 0 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have := int_sq_nonneg (z 1); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
      by_cases hz0 : z 0 = 1
      · have hnz : z 1 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 := by omega
        rcases hnz with h | h | h
        · have := int_sq_ge_one_int (z 1) h; grind
        · have := int_sq_ge_one_int (z 2) h; grind
        · have := int_sq_ge_one_int (z 3) h; grind
      · have := int_sq_ge_one_int (z 0 - 1) (by omega); grind
    have hq : ((2 * z 0 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  have hv2_V : VoronoiCell InD4 v2 := by
    intro v ⟨z, hz, hpar⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : dot v2 v = (z 1 : Rat) := by unfold dot; rw [sumFin4]; simp [v2, hz]; grind
    have hint : 2 * z 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have := int_sq_nonneg (z 0); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
      by_cases hz1 : z 1 = 1
      · have hnz : z 0 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 := by omega
        rcases hnz with h | h | h
        · have := int_sq_ge_one_int (z 0) h; grind
        · have := int_sq_ge_one_int (z 2) h; grind
        · have := int_sq_ge_one_int (z 3) h; grind
      · have := int_sq_ge_one_int (z 1 - 1) (by omega); grind
    have hq : ((2 * z 1 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  have hv3_V : VoronoiCell InD4 v3 := by
    intro v ⟨z, hz, _⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : 2 * dot v3 v = (z 0 : Rat) + (z 1 : Rat) + (z 2 : Rat) := by
      unfold dot; rw [sumFin4]; simp [v3, hz]; grind
    have hle_sq : ∀ k : Int, k ≤ k * k := fun k => by
      by_cases hk : k = 0
      · subst hk; decide
      · by_cases hp : 0 < k
        · have := Int.mul_nonneg (show 0 ≤ k by omega) (show 0 ≤ k - 1 by omega); grind
        · have := int_sq_nonneg k; omega
    have hint : z 0 + z 1 + z 2 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have := hle_sq (z 0); have := hle_sq (z 1); have := hle_sq (z 2); have := int_sq_nonneg (z 3); omega
    have hq : ((z 0 + z 1 + z 2 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  exact scaled_not_voronoi_reptile_generic inD4_add d4_min_normSq d4_covering_radius_sq
    w v1 v2 v3 2
    ⟨tuple4 1 1 0 0, fin4_forall (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w]), by decide⟩
    (by unfold normSq dot; rw [sumFin4]; simp [w]; grind)
    hv1_V hv2_V hv3_V
    (by unfold dot; rw [sumFin4]; simp [v1, w]; grind)
    (by unfold dot; rw [sumFin4]; simp [v2, w]; grind)
    (by unfold dot; rw [sumFin4]; simp [v3, w]; grind)
    (by unfold distSq normSq dot vsub; rw [sumFin4]; simp [v1, v2]; grind)
    (by simp [w]) (by simp [v1]) (by simp [v2]) (by simp [v3])
    α hα s C hne hdiff

/-- **THEOREM (Universal All-Scale Non-Rep-Tile Obstruction for `E_8`):**
    For EVERY rational scaling factor `alpha > 1` (covering ALL integer nestings
    `2*E_8, 3*E_8, m*E_8 subset E_8`), EVERY shift `s : Vec8`, and EVERY nonempty finite
    tile set `C` whose pairwise differences lie in `E_8` (including ALL `C subset a + E_8`),
    `s + alpha * V(E_8)` NEVER equals `⋃_{r ∈ C} (r + V(E_8))`! -/
theorem E8_scaled_not_voronoi_reptile (α : Rat) (hα : 1 < α)
    (s : Vec8) (C : List Vec8) (hne : C ≠ [])
    (hdiff : ∀ r1 ∈ C, ∀ r2 ∈ C, InE8 (vsub r1 r2)) :
    ¬ (∀ x : Vec8, VoronoiCell (InScaled α InE8) (vsub x s) ↔
                   ∃ r ∈ C, VoronoiCell InE8 (vsub x r)) := by
  let w : Vec8 := tuple8 1 1 0 0 0 0 0 0
  let v1 : Vec8 := tuple8 1 0 0 0 0 0 0 0
  let v2 : Vec8 := tuple8 0 1 0 0 0 0 0 0
  let v3 : Vec8 := tuple8 ((1 : Rat) / 2) ((1 : Rat) / 2) ((1 : Rat) / 2) 0 0 0 0 0
  have hhalf_sq : ∀ (z : Int), (1 : Rat) / 4 ≤ ((z : Rat) + (1 : Rat) / 2) * ((z : Rat) + (1 : Rat) / 2) := by
    intro z
    have hi : (0 : Int) ≤ z * (z + 1) := by
      by_cases h : 0 ≤ z
      · exact Int.mul_nonneg h (by omega)
      · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
    have hq : ((0 : Int) : Rat) ≤ ((z * (z + 1) : Int) : Rat) := Rat.intCast_le_intCast.mpr hi
    simp only [Rat.intCast_mul, Rat.intCast_add] at hq; grind
  have hv1_V : VoronoiCell InE8 v1 := by
    rintro v (⟨z, hz, hpar⟩ | ⟨z, hz, _⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : dot v1 v = (z 0 : Rat) := by unfold dot; rw [sumFin8]; simp [v1, hz]; grind
      have hint : 2 * z 0 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                            z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have := int_sq_nonneg (z 1); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
        have := int_sq_nonneg (z 4); have := int_sq_nonneg (z 5); have := int_sq_nonneg (z 6); have := int_sq_nonneg (z 7)
        by_cases hz0 : z 0 = 1
        · have hnz : z 1 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 ∨ z 4 ≠ 0 ∨ z 5 ≠ 0 ∨ z 6 ≠ 0 ∨ z 7 ≠ 0 := by omega
          rcases hnz with h | h | h | h | h | h | h
          · have := int_sq_ge_one_int (z 1) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
          · have := int_sq_ge_one_int (z 4) h; grind
          · have := int_sq_ge_one_int (z 5) h; grind
          · have := int_sq_ge_one_int (z 6) h; grind
          · have := int_sq_ge_one_int (z 7) h; grind
        · have := int_sq_ge_one_int (z 0 - 1) (by omega); grind
      have hq : ((2 * z 0 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                  z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 : Int) : Rat) :=
        Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := fun i => by
        have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]; exact hhalf_sq (z i)
      have hdot : dot v1 v = v 0 := by unfold dot; rw [sumFin8]; simp [v1]; grind
      have h0bd : 2 * v 0 ≤ v 0 * v 0 + 1 := by have := rat_sq_nonneg (v 0 - 1); grind
      have hrest : (7 : Rat) / 4 ≤ v 1 * v 1 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 1; have := hterm 2; have := hterm 3; have := hterm 4
        have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  have hv2_V : VoronoiCell InE8 v2 := by
    rintro v (⟨z, hz, hpar⟩ | ⟨z, hz, _⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : dot v2 v = (z 1 : Rat) := by unfold dot; rw [sumFin8]; simp [v2, hz]; grind
      have hint : 2 * z 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                            z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have := int_sq_nonneg (z 0); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
        have := int_sq_nonneg (z 4); have := int_sq_nonneg (z 5); have := int_sq_nonneg (z 6); have := int_sq_nonneg (z 7)
        by_cases hz1 : z 1 = 1
        · have hnz : z 0 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 ∨ z 4 ≠ 0 ∨ z 5 ≠ 0 ∨ z 6 ≠ 0 ∨ z 7 ≠ 0 := by omega
          rcases hnz with h | h | h | h | h | h | h
          · have := int_sq_ge_one_int (z 0) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
          · have := int_sq_ge_one_int (z 4) h; grind
          · have := int_sq_ge_one_int (z 5) h; grind
          · have := int_sq_ge_one_int (z 6) h; grind
          · have := int_sq_ge_one_int (z 7) h; grind
        · have := int_sq_ge_one_int (z 1 - 1) (by omega); grind
      have hq : ((2 * z 1 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                  z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 : Int) : Rat) :=
        Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := fun i => by
        have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]; exact hhalf_sq (z i)
      have hdot : dot v2 v = v 1 := by unfold dot; rw [sumFin8]; simp [v2]; grind
      have h1bd : 2 * v 1 ≤ v 1 * v 1 + 1 := by have := rat_sq_nonneg (v 1 - 1); grind
      have hrest : (7 : Rat) / 4 ≤ v 0 * v 0 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 0; have := hterm 2; have := hterm 3; have := hterm 4
        have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  have hv3_V : VoronoiCell InE8 v3 := by
    rintro v (⟨z, hz, _⟩ | ⟨z, hz, _⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : 2 * dot v3 v = (z 0 : Rat) + (z 1 : Rat) + (z 2 : Rat) := by
        unfold dot; rw [sumFin8]; simp [v3, hz]; grind
      have hle_sq : ∀ k : Int, k ≤ k * k := fun k => by
        by_cases hk : k = 0
        · subst hk; decide
        · by_cases hp : 0 < k
          · have := Int.mul_nonneg (show 0 ≤ k by omega) (show 0 ≤ k - 1 by omega); grind
          · have := int_sq_nonneg k; omega
      have hint : z 0 + z 1 + z 2 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                                    z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have := hle_sq (z 0); have := hle_sq (z 1); have := hle_sq (z 2)
        have := int_sq_nonneg (z 3); have := int_sq_nonneg (z 4); have := int_sq_nonneg (z 5)
        have := int_sq_nonneg (z 6); have := int_sq_nonneg (z 7); omega
      have hq : ((z 0 + z 1 + z 2 : Int) : Rat) ≤ ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                  z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 : Int) : Rat) :=
        Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := fun i => by
        have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]; exact hhalf_sq (z i)
      have hdot : 2 * dot v3 v = v 0 + v 1 + v 2 := by
        unfold dot; rw [sumFin8]; simp [v3]; grind
      have hb0 : v 0 ≤ v 0 * v 0 + (1 : Rat) / 4 := by have := rat_sq_nonneg (v 0 - (1 : Rat) / 2); grind
      have hb1 : v 1 ≤ v 1 * v 1 + (1 : Rat) / 4 := by have := rat_sq_nonneg (v 1 - (1 : Rat) / 2); grind
      have hb2 : v 2 ≤ v 2 * v 2 + (1 : Rat) / 4 := by have := rat_sq_nonneg (v 2 - (1 : Rat) / 2); grind
      have hrest : (5 : Rat) / 4 ≤ v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 3; have := hterm 4; have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  exact scaled_not_voronoi_reptile_generic inE8_add e8_min_normSq e8_covering_radius_sq
    w v1 v2 v3 2
    (Or.inl ⟨tuple8 1 1 0 0 0 0 0 0,
      fin8_forall (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w])
                  (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w]), by decide⟩)
    (by unfold normSq dot; rw [sumFin8]; simp [w]; grind)
    hv1_V hv2_V hv3_V
    (by unfold dot; rw [sumFin8]; simp [v1, w]; grind)
    (by unfold dot; rw [sumFin8]; simp [v2, w]; grind)
    (by unfold dot; rw [sumFin8]; simp [v3, w]; grind)
    (by unfold distSq normSq dot vsub; rw [sumFin8]; simp [v1, v2]; grind)
    (by simp [w]) (by simp [v1]) (by simp [v2]) (by simp [v3])
    α hα s C hne hdiff

/-- Corollary for all integer nested sublattices `m * D_4 subset D_4` (`m >= 2`, `C subset D_4`). -/
theorem D4_int_nested_not_voronoi_reptile (m : Int) (hm : 2 ≤ m)
    (s : Vec4) (C : List Vec4) (hne : C ≠ []) (hC : ∀ r ∈ C, InD4 r) :
    ¬ (∀ x : Vec4, VoronoiCell (InScaled (m : Rat) InD4) (vsub x s) ↔
                   ∃ r ∈ C, VoronoiCell InD4 (vsub x r)) :=
  D4_scaled_not_voronoi_reptile (m : Rat)
    (by have : ((1 : Int) : Rat) < (m : Rat) := Rat.intCast_lt_intCast.mpr (by omega); grind)
    s C hne (fun r1 hr1 r2 hr2 => inD4_sub r1 r2 (hC r1 hr1) (hC r2 hr2))

/-- Corollary for all integer nested sublattices `m * E_8 subset E_8` (`m >= 2`, `C subset E_8`). -/
theorem E8_int_nested_not_voronoi_reptile (m : Int) (hm : 2 ≤ m)
    (s : Vec8) (C : List Vec8) (hne : C ≠ []) (hC : ∀ r ∈ C, InE8 r) :
    ¬ (∀ x : Vec8, VoronoiCell (InScaled (m : Rat) InE8) (vsub x s) ↔
                   ∃ r ∈ C, VoronoiCell InE8 (vsub x r)) :=
  E8_scaled_not_voronoi_reptile (m : Rat)
    (by have : ((1 : Int) : Rat) < (m : Rat) := Rat.intCast_lt_intCast.mpr (by omega); grind)
    s C hne (fun r1 hr1 r2 hr2 => inE8_sub r1 r2 (hC r1 hr1) (hC r2 hr2))

-- ============================================================================
-- PART 6A: Universal ALL-sqrt(2)-Similarity Non-Rep-Tile Obstruction (D_4 & E_8)
--          (ANY invertible rational linear T with T^T T = 2 I and T(L) subset L,
--           ANY shift s, ANY nonempty finite C — ZERO lattice-alignment needed!)
-- ============================================================================

/-- Elementary Cauchy-Schwarz in `Q^d`: `(dot x y)^2 <= normSq x * normSq y`. -/
private theorem cauchy_schwarz_sq {d : Nat} (x y : Vec d) :
    dot x y * dot x y ≤ normSq x * normSq y := by
  by_cases hy : normSq y = 0
  · have hy0 := vec_eq_zero_of_normSq_le_zero y (by grind)
    have hd0 : dot x y = 0 := by
      unfold dot
      have : (fun i : Fin d => x i * y i) = (fun _ => 0) := by funext i; rw [hy0 i]; grind
      rw [this, sumFin_zero]
    rw [hd0, hy]; grind
  · have hy_pos : 0 < normSq y := by have := normSq_nonneg y; grind
    -- Expand normSq (normSq y * x - dot x y * y) >= 0!
    let a := normSq y
    let b := dot x y
    have hnn := normSq_nonneg (vsub (vsmul a x) (vsmul b y))
    have hexp : normSq (vsub (vsmul a x) (vsmul b y)) =
        a * (a * normSq x - b * b) := by
      unfold normSq dot vsub vsmul
      have h1 : (fun i : Fin d => (a * x i - b * y i) * (a * x i - b * y i)) =
          (fun i => (a * a) * (x i * x i) - (2 * a * b) * (x i * y i) + (b * b) * (y i * y i)) := by
        funext i; grind
      rw [h1, sumFin_add, sumFin_sub, sumFin_mul_left, sumFin_mul_left, sumFin_mul_left]
      dsimp [a, b]; unfold normSq dot; grind
    rw [hexp] at hnn
    exact Classical.byContradiction (fun hlt => by
      have := Rat.mul_pos hy_pos (show 0 < b * b - a * normSq x by dsimp [a, b]; grind)
      grind)

/-- Generic all-`sqrt(2)`-similarity obstruction:
    If `L` is an even-norm lattice with `R(L)^2 <= 1`, root `w ∈ L` (`normSq w = 2`),
    integral `dot w u ∈ Z` for all `u ∈ L`, and two distinct facet points `v1 ≠ v2 ∈ V(L)`
    with `dot v1 w = dot v2 w = 1`, then NO invertible linear `sqrt(2)`-similarity `T`
    preserving `L` can Voronoi-rep-tile `s + V(T(L))` by ANY nonempty finite `C`! -/
private theorem any_sqrt2_sim_not_voronoi_reptile_generic {d : Nat} {L : Vec d → Prop}
    (hcov : ∀ u : Vec d, VoronoiCell L u → normSq u ≤ 1)
    (heven : ∀ u : Vec d, L u → ∃ m : Int, normSq u = (2 * m : Rat))
    (w v1 v2 : Vec d) (hw_L : L w) (hw_norm : normSq w = 2)
    (hw_dot_int : ∀ u : Vec d, L u → ∃ k : Int, dot w u = (k : Rat))
    (hv1_V : VoronoiCell L v1) (hv2_V : VoronoiCell L v2)
    (hv1_dot : dot v1 w = 1) (hv2_dot : dot v2 w = 1) (hv_ne : v1 ≠ v2)
    (T Tinv : Vec d → Vec d)
    (hT_sub : ∀ x y, T (vsub x y) = vsub (T x) (T y))
    (hT_dot : ∀ x y, dot (T x) (T y) = 2 * dot x y)
    (hT_linv : ∀ x, T (Tinv x) = x)
    (hT_pres : ∀ x, L x → L (T x))
    (s : Vec d) (C : List (Vec d)) (hne : C ≠ []) :
    ¬ (∀ x : Vec d, VoronoiCell (fun y => ∃ u, L u ∧ T u = y) (vsub x s) ↔
                    ∃ r ∈ C, VoronoiCell L (vsub x r)) := by
  intro htile
  have hT_norm : ∀ x : Vec d, normSq (T x) = 2 * normSq x := fun x => hT_dot x x
  have hT_vor : ∀ y : Vec d, VoronoiCell (fun z => ∃ u, L u ∧ T u = z) y ↔ VoronoiCell L (Tinv y) := by
    intro y; constructor
    · intro h u hu
      have h2 := h (T u) ⟨u, hu, rfl⟩
      have hn : normSq y = 2 * normSq (Tinv y) := by rw [← hT_norm, hT_linv]
      have hd : distSq y (T u) = 2 * distSq (Tinv y) u := by
        unfold distSq; rw [show vsub y (T u) = T (vsub (Tinv y) u) by rw [hT_sub, hT_linv], hT_norm]
      rw [hn, hd] at h2; grind
    · rintro h z ⟨u, hu, rfl⟩
      have h1 := h u hu
      have hn : normSq y = 2 * normSq (Tinv y) := by rw [← hT_norm, hT_linv]
      have hd : distSq y (T u) = 2 * distSq (Tinv y) u := by
        unfold distSq; rw [show vsub y (T u) = T (vsub (Tinv y) u) by rw [hT_sub, hT_linv], hT_norm]
      rw [hn, hd]; grind
  -- Step 1: Prove v0 := Tinv w lies in V(L) AUTOMATICALLY for EVERY sqrt(2)-similarity T preserving L!
  let v0 : Vec d := Tinv w
  have hv0_norm : normSq v0 = 1 := by
    have := hT_norm v0; rw [show T v0 = w from hT_linv w, hw_norm] at this; grind
  have hv0_V : VoronoiCell L v0 := by
    intro u hu
    rw [distSq_expand]
    have h2dot : 2 * dot v0 u = dot w (T u) := by
      rw [← hT_dot v0 u, show T v0 = w from hT_linv w]
    rcases hw_dot_int (T u) (hT_pres u hu) with ⟨k, hk⟩
    rcases heven u hu with ⟨m, hm⟩
    have hcs := cauchy_schwarz_sq w (T u)
    rw [hk, hw_norm, hT_norm, hm] at hcs
    have hmnn : 0 ≤ m := by
      have := normSq_nonneg u; rw [hm] at this
      have hlt : ¬ ((m : Rat) < 0) := by grind
      exact Classical.byContradiction (fun hneg => hlt (Rat.intCast_lt_intCast.mpr (by omega)))
    have hint_cs : k * k ≤ 8 * m := by
      have hq : ((k * k : Int) : Rat) ≤ ((8 * m : Int) : Rat) := by
        simp only [Rat.intCast_mul]; grind
      exact Rat.intCast_le_intCast.mp hq
    have hk_le : k ≤ 2 * m := by
      by_cases hm0 : m = 0
      · subst hm0; have := int_sq_nonneg k; by_cases hk0 : k = 0
        · omega
        · have := int_sq_ge_one_int k hk0; omega
      · by_cases hm1 : m = 1
        · subst hm1
          exact Classical.byContradiction (fun hgt => by
            have := Int.mul_le_mul_of_nonneg_left (show (3 : Int) ≤ k by omega) (show (0 : Int) ≤ 3 by decide)
            have := Int.mul_le_mul_of_nonneg_right (show (3 : Int) ≤ k by omega) (show (0 : Int) ≤ k by omega)
            omega)
        · -- m >= 2 => (2*m)^2 = 4*m^2 >= 8*m >= k^2 => k <= 2*m!
          have h8m : 8 * m ≤ (2 * m) * (2 * m) := by
            have := Int.mul_nonneg (show 0 ≤ m by omega) (show 0 ≤ m - 2 by omega); grind
          exact Classical.byContradiction (fun hgt => by
            have h1 := Int.mul_lt_mul_of_pos_left (show 2 * m < k by omega) (show 0 < k by omega)
            have h2 := Int.mul_lt_mul_of_pos_right (show 2 * m < k by omega) (show 0 < 2 * m by omega)
            omega)
    have hq_le : (k : Rat) ≤ (2 * m : Rat) := by
      have := Rat.intCast_le_intCast.mpr hk_le
      simp only [Rat.intCast_mul] at this; exact this
    rw [h2dot, hk, hm]; grind
  -- Step 2: Maximize dot r w over C and force BOTH p1 = rm + v1 and p2 = rm + v2 to map to v0!
  rcases list_exists_max (fun r => dot r w) C hne with ⟨rm, hrm_mem, hrm_max⟩
  let qtop : Vec d := vadd s w
  have hqtop_in : VoronoiCell (fun z => ∃ u, L u ∧ T u = z) (vsub qtop s) := by
    rw [hT_vor]
    have : vsub qtop s = w := by funext i; dsimp [qtop]; unfold vsub vadd; grind
    rw [this]; exact hv0_V
  rcases (htile qtop).mp hqtop_in with ⟨r', hr'_mem, hr'_V⟩
  have hdot_le : ∀ u : Vec d, VoronoiCell L u → dot u w ≤ 1 := by
    intro u hu; have hle := hu w hw_L; rw [distSq_expand, hw_norm] at hle; grind
  have hsup : dot s w + 2 ≤ dot rm w + 1 := by
    have h1 := hdot_le (vsub qtop r') hr'_V
    have h2 := hrm_max r' hr'_mem
    have h3 : dot qtop w = dot s w + 2 := by
      dsimp [qtop]; rw [dot_vadd_left]; unfold normSq at hw_norm; rw [hw_norm]
    rw [dot_vsub_left] at h1; grind
  let p1 : Vec d := vadd rm v1
  let p2 : Vec d := vadd rm v2
  let u1 : Vec d := Tinv (vsub p1 s)
  let u2 : Vec d := Tinv (vsub p2 s)
  have hu1_V : VoronoiCell L u1 := (hT_vor _).mp ((htile p1).mpr ⟨rm, hrm_mem, by
    have : vsub p1 rm = v1 := by funext i; dsimp [p1]; unfold vsub vadd; grind
    rwa [this]⟩)
  have hu2_V : VoronoiCell L u2 := (hT_vor _).mp ((htile p2).mpr ⟨rm, hrm_mem, by
    have : vsub p2 rm = v2 := by funext i; dsimp [p2]; unfold vsub vadd; grind
    rwa [this]⟩)
  have hu1_eq : u1 = v0 := by
    have hdot1 : 1 ≤ dot u1 v0 := by
      have h2 := hT_dot u1 v0
      rw [show T u1 = vsub p1 s from hT_linv _, show T v0 = w from hT_linv _,
          dot_vsub_left, show dot p1 w = dot rm w + 1 by dsimp [p1]; rw [dot_vadd_left, hv1_dot]] at h2
      grind
    have hdist0 : distSq u1 v0 ≤ 0 := by
      rw [distSq_expand, hv0_norm]; have := hcov u1 hu1_V; grind
    funext i; have := vec_eq_zero_of_normSq_le_zero (vsub u1 v0) hdist0 i; unfold vsub at this; grind
  have hu2_eq : u2 = v0 := by
    have hdot2 : 1 ≤ dot u2 v0 := by
      have h2 := hT_dot u2 v0
      rw [show T u2 = vsub p2 s from hT_linv _, show T v0 = w from hT_linv _,
          dot_vsub_left, show dot p2 w = dot rm w + 1 by dsimp [p2]; rw [dot_vadd_left, hv2_dot]] at h2
      grind
    have hdist0 : distSq u2 v0 ≤ 0 := by
      rw [distSq_expand, hv0_norm]; have := hcov u2 hu2_V; grind
    funext i; have := vec_eq_zero_of_normSq_le_zero (vsub u2 v0) hdist0 i; unfold vsub at this; grind
  -- Therefore vsub p1 s = T u1 = T v0 = T u2 = vsub p2 s => p1 = p2 => v1 = v2! Contradiction!
  have hp_eq : vsub p1 s = vsub p2 s := by
    calc vsub p1 s = T u1 := (hT_linv _).symm
      _ = T v0 := congrArg T hu1_eq
      _ = T u2 := congrArg T hu2_eq.symm
      _ = vsub p2 s := hT_linv _
  apply hv_ne; funext i
  have hi := congrFun hp_eq i; dsimp [p1, p2] at hi; unfold vsub vadd at hi; grind

private theorem d4_normSq_even_int (u : Vec4) (hu : InD4 u) : ∃ m : Int, normSq u = (2 * m : Rat) := by
  rcases hu with ⟨z, hz, hpar⟩
  have hmod : (z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3) % 2 = 0 := by
    have m0 := int_sq_mod2 (z 0); have m1 := int_sq_mod2 (z 1)
    have m2 := int_sq_mod2 (z 2); have m3 := int_sq_mod2 (z 3); omega
  refine ⟨(z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3) / 2, ?_⟩
  unfold normSq dot; rw [sumFin4]; simp only [hz]
  have heq : 2 * ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3) / 2) =
             z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by omega
  have hq : ((2 * ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3) / 2) : Int) : Rat) =
            ((z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 : Int) : Rat) :=
    congrArg (fun k : Int => (k : Rat)) heq
  simp only [Rat.intCast_add, Rat.intCast_mul] at hq
  have h2 : ((2 : Int) : Rat) = 2 := rfl
  rw [← hq, h2]

private theorem e8_normSq_even_int (u : Vec8) (hu : InE8 u) : ∃ m : Int, normSq u = (2 * m : Rat) := by
  rcases hu with ⟨z, hz, hpar⟩ | ⟨z, hz, _⟩
  · have hmod : (z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                 z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7) % 2 = 0 := by
      have := int_sq_mod2 (z 0); have := int_sq_mod2 (z 1); have := int_sq_mod2 (z 2); have := int_sq_mod2 (z 3)
      have := int_sq_mod2 (z 4); have := int_sq_mod2 (z 5); have := int_sq_mod2 (z 6); have := int_sq_mod2 (z 7)
      omega
    let S := z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
             z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7
    refine ⟨S / 2, ?_⟩
    unfold normSq dot; rw [sumFin8]; simp only [hz]
    have heq : 2 * (S / 2) = S := by dsimp [S]; omega
    have hq : ((2 * (S / 2) : Int) : Rat) = (S : Rat) := congrArg (fun k : Int => (k : Rat)) heq
    dsimp [S] at hq; simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    have h2 : ((2 : Int) : Rat) = 2 := rfl
    rw [← hq, h2]
  · -- Half-integer u_i = z_i + 1/2 => sum u_i^2 = sum (z_i^2 + z_i) + 2, and every z_i^2 + z_i is even!
    have hev : ∀ k : Int, (k * k + k) % 2 = 0 := fun k => by have := int_sq_mod2 k; omega
    let S := (z 0 * z 0 + z 0) + (z 1 * z 1 + z 1) + (z 2 * z 2 + z 2) + (z 3 * z 3 + z 3) +
             (z 4 * z 4 + z 4) + (z 5 * z 5 + z 5) + (z 6 * z 6 + z 6) + (z 7 * z 7 + z 7) + 2
    have hmod : S % 2 = 0 := by
      have := hev (z 0); have := hev (z 1); have := hev (z 2); have := hev (z 3)
      have := hev (z 4); have := hev (z 5); have := hev (z 6); have := hev (z 7)
      dsimp [S]; omega
    refine ⟨S / 2, ?_⟩
    have hu_eq : ∀ i : Fin 8, u i = (z i : Rat) + (1 : Rat) / 2 := fun i => by have := hz i; dsimp at this; grind
    unfold normSq dot; rw [sumFin8]
    rw [hu_eq 0, hu_eq 1, hu_eq 2, hu_eq 3, hu_eq 4, hu_eq 5, hu_eq 6, hu_eq 7]
    have heq : 2 * (S / 2) = S := by omega
    have hq : ((2 * (S / 2) : Int) : Rat) = (S : Rat) := congrArg (fun k : Int => (k : Rat)) heq
    dsimp [S] at hq; simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    have h2 : ((2 : Int) : Rat) = 2 := rfl
    rw [← h2]; grind

/-- **THEOREM (Universal All-`sqrt(2)`-Similarity Non-Rep-Tile Obstruction for `D_4`):**
    For EVERY invertible rational linear `sqrt(2)`-similarity `T : Vec4 → Vec4` preserving `D_4`
    (`dot (T x) (T y) = 2 * dot x y`, `T(D_4) subset D_4`), EVERY rational shift `s : Vec4`,
    and EVERY nonempty finite `C : List Vec4` (with NO lattice-alignment assumption on `C`),
    `s + V(T(D_4))` NEVER equals `⋃_{r ∈ C} (r + V(D_4))`! -/
theorem D4_any_sqrt2_sim_not_voronoi_reptile
    (T Tinv : Vec4 → Vec4)
    (hT_sub : ∀ x y, T (vsub x y) = vsub (T x) (T y))
    (hT_dot : ∀ x y, dot (T x) (T y) = 2 * dot x y)
    (hT_linv : ∀ x, T (Tinv x) = x)
    (hT_pres : ∀ x, InD4 x → InD4 (T x))
    (s : Vec4) (C : List Vec4) (hne : C ≠ []) :
    ¬ (∀ x : Vec4, VoronoiCell (fun y => ∃ u, InD4 u ∧ T u = y) (vsub x s) ↔
                   ∃ r ∈ C, VoronoiCell InD4 (vsub x r)) := by
  let w : Vec4 := tuple4 1 1 0 0
  let v1 : Vec4 := tuple4 1 0 0 0
  let v2 : Vec4 := tuple4 0 1 0 0
  have hv1_V : VoronoiCell InD4 v1 := by
    intro v ⟨z, hz, hpar⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : dot v1 v = (z 0 : Rat) := by unfold dot; rw [sumFin4]; simp [v1, hz]; grind
    have hint : 2 * z 0 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have := int_sq_nonneg (z 1); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
      by_cases hz0 : z 0 = 1
      · have hnz : z 1 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 := by omega
        rcases hnz with h | h | h
        · have := int_sq_ge_one_int (z 1) h; grind
        · have := int_sq_ge_one_int (z 2) h; grind
        · have := int_sq_ge_one_int (z 3) h; grind
      · have := int_sq_ge_one_int (z 0 - 1) (by omega); grind
    have hq := Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  have hv2_V : VoronoiCell InD4 v2 := by
    intro v ⟨z, hz, hpar⟩
    rw [distSq_expand]
    have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                            (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) := by
      unfold normSq dot; rw [sumFin4]; simp [hz]
    have hdot : dot v2 v = (z 1 : Rat) := by unfold dot; rw [sumFin4]; simp [v2, hz]; grind
    have hint : 2 * z 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 := by
      have := int_sq_nonneg (z 0); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
      by_cases hz1 : z 1 = 1
      · have hnz : z 0 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 := by omega
        rcases hnz with h | h | h
        · have := int_sq_ge_one_int (z 0) h; grind
        · have := int_sq_ge_one_int (z 2) h; grind
        · have := int_sq_ge_one_int (z 3) h; grind
      · have := int_sq_ge_one_int (z 1 - 1) (by omega); grind
    have hq := Rat.intCast_le_intCast.mpr hint
    simp only [Rat.intCast_add, Rat.intCast_mul] at hq
    rw [hnorm, hdot]; grind
  exact any_sqrt2_sim_not_voronoi_reptile_generic d4_covering_radius_sq d4_normSq_even_int
    w v1 v2
    ⟨tuple4 1 1 0 0, fin4_forall (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w]), by decide⟩
    (by unfold normSq dot; rw [sumFin4]; simp [w]; grind)
    (fun u ⟨z, hz, _⟩ => ⟨z 0 + z 1, by unfold dot; rw [sumFin4]; simp [w, hz, Rat.intCast_add]; grind⟩)
    hv1_V hv2_V
    (by unfold dot; rw [sumFin4]; simp [v1, w]; grind)
    (by unfold dot; rw [sumFin4]; simp [v2, w]; grind)
    (fun heq => by have := congrFun heq 0; simp [v1, v2] at this)
    T Tinv hT_sub hT_dot hT_linv hT_pres s C hne

/-- **THEOREM (Universal All-`sqrt(2)`-Similarity Non-Rep-Tile Obstruction for `E_8`):**
    For EVERY invertible rational linear `sqrt(2)`-similarity `T : Vec8 → Vec8` preserving `E_8`
    (`dot (T x) (T y) = 2 * dot x y`, `T(E_8) subset E_8`), EVERY rational shift `s : Vec8`,
    and EVERY nonempty finite `C : List Vec8` (with NO lattice-alignment assumption on `C`),
    `s + V(T(E_8))` NEVER equals `⋃_{r ∈ C} (r + V(E_8))`! -/
theorem E8_any_sqrt2_sim_not_voronoi_reptile
    (T Tinv : Vec8 → Vec8)
    (hT_sub : ∀ x y, T (vsub x y) = vsub (T x) (T y))
    (hT_dot : ∀ x y, dot (T x) (T y) = 2 * dot x y)
    (hT_linv : ∀ x, T (Tinv x) = x)
    (hT_pres : ∀ x, InE8 x → InE8 (T x))
    (s : Vec8) (C : List Vec8) (hne : C ≠ []) :
    ¬ (∀ x : Vec8, VoronoiCell (fun y => ∃ u, InE8 u ∧ T u = y) (vsub x s) ↔
                   ∃ r ∈ C, VoronoiCell InE8 (vsub x r)) := by
  let w : Vec8 := tuple8 1 1 0 0 0 0 0 0
  let v1 : Vec8 := tuple8 1 0 0 0 0 0 0 0
  let v2 : Vec8 := tuple8 0 1 0 0 0 0 0 0
  have hhalf_sq : ∀ (z : Int), (1 : Rat) / 4 ≤ ((z : Rat) + (1 : Rat) / 2) * ((z : Rat) + (1 : Rat) / 2) := by
    intro z
    have hi : (0 : Int) ≤ z * (z + 1) := by
      by_cases h : 0 ≤ z
      · exact Int.mul_nonneg h (by omega)
      · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
    have hq := Rat.intCast_le_intCast.mpr hi
    simp only [Rat.intCast_mul, Rat.intCast_add] at hq; grind
  have hv1_V : VoronoiCell InE8 v1 := by
    rintro v (⟨z, hz, hpar⟩ | ⟨z, hz, _⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : dot v1 v = (z 0 : Rat) := by unfold dot; rw [sumFin8]; simp [v1, hz]; grind
      have hint : 2 * z 0 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                            z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have := int_sq_nonneg (z 1); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
        have := int_sq_nonneg (z 4); have := int_sq_nonneg (z 5); have := int_sq_nonneg (z 6); have := int_sq_nonneg (z 7)
        by_cases hz0 : z 0 = 1
        · have hnz : z 1 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 ∨ z 4 ≠ 0 ∨ z 5 ≠ 0 ∨ z 6 ≠ 0 ∨ z 7 ≠ 0 := by omega
          rcases hnz with h | h | h | h | h | h | h
          · have := int_sq_ge_one_int (z 1) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
          · have := int_sq_ge_one_int (z 4) h; grind
          · have := int_sq_ge_one_int (z 5) h; grind
          · have := int_sq_ge_one_int (z 6) h; grind
          · have := int_sq_ge_one_int (z 7) h; grind
        · have := int_sq_ge_one_int (z 0 - 1) (by omega); grind
      have hq := Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := fun i => by
        have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]; exact hhalf_sq (z i)
      have hdot : dot v1 v = v 0 := by unfold dot; rw [sumFin8]; simp [v1]; grind
      have h0bd : 2 * v 0 ≤ v 0 * v 0 + 1 := by have := rat_sq_nonneg (v 0 - 1); grind
      have hrest : (7 : Rat) / 4 ≤ v 1 * v 1 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 1; have := hterm 2; have := hterm 3; have := hterm 4
        have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  have hv2_V : VoronoiCell InE8 v2 := by
    rintro v (⟨z, hz, hpar⟩ | ⟨z, hz, _⟩)
    · rw [distSq_expand]
      have hnorm : normSq v = (z 0 : Rat) * (z 0 : Rat) + (z 1 : Rat) * (z 1 : Rat) +
                              (z 2 : Rat) * (z 2 : Rat) + (z 3 : Rat) * (z 3 : Rat) +
                              (z 4 : Rat) * (z 4 : Rat) + (z 5 : Rat) * (z 5 : Rat) +
                              (z 6 : Rat) * (z 6 : Rat) + (z 7 : Rat) * (z 7 : Rat) := by
        unfold normSq dot; rw [sumFin8]; simp [hz]
      have hdot : dot v2 v = (z 1 : Rat) := by unfold dot; rw [sumFin8]; simp [v2, hz]; grind
      have hint : 2 * z 1 ≤ z 0 * z 0 + z 1 * z 1 + z 2 * z 2 + z 3 * z 3 +
                            z 4 * z 4 + z 5 * z 5 + z 6 * z 6 + z 7 * z 7 := by
        have := int_sq_nonneg (z 0); have := int_sq_nonneg (z 2); have := int_sq_nonneg (z 3)
        have := int_sq_nonneg (z 4); have := int_sq_nonneg (z 5); have := int_sq_nonneg (z 6); have := int_sq_nonneg (z 7)
        by_cases hz1 : z 1 = 1
        · have hnz : z 0 ≠ 0 ∨ z 2 ≠ 0 ∨ z 3 ≠ 0 ∨ z 4 ≠ 0 ∨ z 5 ≠ 0 ∨ z 6 ≠ 0 ∨ z 7 ≠ 0 := by omega
          rcases hnz with h | h | h | h | h | h | h
          · have := int_sq_ge_one_int (z 0) h; grind
          · have := int_sq_ge_one_int (z 2) h; grind
          · have := int_sq_ge_one_int (z 3) h; grind
          · have := int_sq_ge_one_int (z 4) h; grind
          · have := int_sq_ge_one_int (z 5) h; grind
          · have := int_sq_ge_one_int (z 6) h; grind
          · have := int_sq_ge_one_int (z 7) h; grind
        · have := int_sq_ge_one_int (z 1 - 1) (by omega); grind
      have hq := Rat.intCast_le_intCast.mpr hint
      simp only [Rat.intCast_add, Rat.intCast_mul] at hq
      rw [hnorm, hdot]; grind
    · rw [distSq_expand]
      have hterm : ∀ i : Fin 8, (1 : Rat) / 4 ≤ v i * v i := fun i => by
        have hvi : v i = (z i : Rat) + (1 : Rat) / 2 := by have := hz i; grind
        rw [hvi]; exact hhalf_sq (z i)
      have hdot : dot v2 v = v 1 := by unfold dot; rw [sumFin8]; simp [v2]; grind
      have h1bd : 2 * v 1 ≤ v 1 * v 1 + 1 := by have := rat_sq_nonneg (v 1 - 1); grind
      have hrest : (7 : Rat) / 4 ≤ v 0 * v 0 + v 2 * v 2 + v 3 * v 3 + v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        have := hterm 0; have := hterm 2; have := hterm 3; have := hterm 4
        have := hterm 5; have := hterm 6; have := hterm 7; grind
      have hnorm : normSq v = v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 +
                              v 4 * v 4 + v 5 * v 5 + v 6 * v 6 + v 7 * v 7 := by
        unfold normSq dot; rw [sumFin8]
      rw [hnorm, hdot]; grind
  exact any_sqrt2_sim_not_voronoi_reptile_generic e8_covering_radius_sq e8_normSq_even_int
    w v1 v2
    (Or.inl ⟨tuple8 1 1 0 0 0 0 0 0,
      fin8_forall (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w])
                  (by simp [w]) (by simp [w]) (by simp [w]) (by simp [w]), by decide⟩)
    (by unfold normSq dot; rw [sumFin8]; simp [w]; grind)
    (fun u hu => by
      rcases hu with ⟨z, hz, _⟩ | ⟨z, hz, _⟩
      · exact ⟨z 0 + z 1, by unfold dot; rw [sumFin8]; simp [w, hz, Rat.intCast_add]; grind⟩
      · refine ⟨z 0 + z 1 + 1, ?_⟩
        have h0 : u 0 = (z 0 : Rat) + (1 : Rat) / 2 := by have := hz 0; dsimp at this; grind
        have h1 : u 1 = (z 1 : Rat) + (1 : Rat) / 2 := by have := hz 1; dsimp at this; grind
        unfold dot; rw [sumFin8]; simp [w, h0, h1, Rat.intCast_add]; grind)
    hv1_V hv2_V
    (by unfold dot; rw [sumFin8]; simp [v1, w]; grind)
    (by unfold dot; rw [sumFin8]; simp [v2, w]; grind)
    (fun heq => by have := congrFun heq 0; simp [v1, v2] at this)
    T Tinv hT_sub hT_dot hT_linv hT_pres s C hne

-- ============================================================================
-- PART 6B: Pure-Lean SHARP 16-Point Variance Floor on E_8 (`Var(C) >= 1`)
--          via Linear Dependence in Q^8 + Turan / 7 K_2 + 2 K_1 Obstruction!
-- ============================================================================

private def skipIdx {n : Nat} (p : Fin (n + 1)) (k : Fin n) : Fin (n + 1) :=
  if h : k.val < p.val then ⟨k.val, by omega⟩ else ⟨k.val + 1, by omega⟩

private theorem skipIdx_ne {n : Nat} (p : Fin (n + 1)) (k : Fin n) : skipIdx p k ≠ p := by
  intro heq; unfold skipIdx at heq
  by_cases h : k.val < p.val
  · simp [h] at heq; have := congrArg Fin.val heq; dsimp at this; omega
  · simp [h] at heq; have := congrArg Fin.val heq; dsimp at this; omega

private theorem sumFin_skip {n : Nat} (p : Fin (n + 1)) (f : Fin (n + 1) → Rat) :
    sumFin f = f p + sumFin (fun k : Fin n => f (skipIdx p k)) := by
  induction n with
  | zero =>
    have hp : p = 0 := Fin.ext (by omega)
    subst hp; simp [sumFin]; grind
  | succ m ih =>
    by_cases hlast : p = Fin.last (m + 1)
    · subst hlast
      have hsk : (fun k : Fin (m + 1) => f (skipIdx (Fin.last (m + 1)) k)) =
                 (fun k : Fin (m + 1) => f k.castSucc) := by
        funext k; unfold skipIdx
        have hk : k.val < (Fin.last (m + 1)).val := k.isLt
        simp only [hk, ↓reduceDIte]; rfl
      calc sumFin f
          = sumFin (fun k : Fin (m + 1) => f k.castSucc) + f (Fin.last (m + 1)) := rfl
        _ = f (Fin.last (m + 1)) + sumFin (fun k : Fin (m + 1) => f (skipIdx (Fin.last (m + 1)) k)) := by
            rw [hsk]; grind
    · have hp_lt : p.val < m + 1 := by
        have := p.isLt; have hne : p.val ≠ m + 1 := fun h => hlast (Fin.ext h); omega
      let p' : Fin (m + 1) := ⟨p.val, hp_lt⟩
      have hp_eq : p'.castSucc = p := Fin.ext rfl
      have hrec := ih p' (fun i : Fin (m + 1) => f i.castSucc)
      have hsk_last : skipIdx p (Fin.last m) = Fin.last (m + 1) := by
        unfold skipIdx
        have hnot : ¬ (Fin.last m).val < p.val := by simp [Fin.last]; omega
        simp only [hnot, ↓reduceDIte]; exact Fin.ext (by simp [Fin.last])
      have hsk_cast : ∀ k : Fin m, skipIdx p k.castSucc = (skipIdx p' k).castSucc := by
        intro k; unfold skipIdx
        by_cases h : k.val < p.val
        · simp [p', h]
        · simp [p', h]
      calc sumFin f
          = sumFin (fun i : Fin (m + 1) => f i.castSucc) + f (Fin.last (m + 1)) := rfl
        _ = (f p'.castSucc + sumFin (fun k : Fin m => f (skipIdx p' k).castSucc)) + f (Fin.last (m + 1)) := by
            rw [hrec]
        _ = f p + (sumFin (fun k : Fin m => f (skipIdx p k.castSucc)) + f (skipIdx p (Fin.last m))) := by
            rw [hp_eq, hsk_last]
            have : (fun k : Fin m => f (skipIdx p' k).castSucc) =
                   (fun k : Fin m => f (skipIdx p k.castSucc)) := by funext k; rw [hsk_cast k]
            rw [this]; grind
        _ = f p + sumFin (fun k : Fin (m + 1) => f (skipIdx p k)) := rfl

/-- Elementary linear dependence in `Q^d`: ANY `d + 1` vectors in `Vec d` admit a nonzero
    rational linear combination equal to `0` (pure Gaussian elimination on `d`, zero Mathlib). -/
private theorem vec_lin_dep_succ : ∀ (d : Nat) (v : Fin (d + 1) → Vec d),
    ∃ c : Fin (d + 1) → Rat, (∃ k : Fin (d + 1), c k ≠ 0) ∧
      ∀ j : Fin d, sumFin (fun k : Fin (d + 1) => c k * v k j) = 0 := by
  intro d
  induction d with
  | zero =>
    intro v
    exact ⟨fun _ => 1, ⟨0, by decide⟩, fun j => Fin.elim0 j⟩
  | succ m ih =>
    intro v
    by_cases hall : ∀ k : Fin (m + 2), v k (Fin.last m) = 0
    · rcases ih (fun k j => v k.castSucc j.castSucc) with ⟨c', ⟨k0, hk0⟩, hzero⟩
      let c : Fin (m + 2) → Rat := fun i =>
        if h : i.val < m + 1 then c' ⟨i.val, h⟩ else 0
      refine ⟨c, ⟨k0.castSucc, by dsimp [c]; simp [k0.isLt, hk0]⟩, ?_⟩
      intro j
      by_cases hj : j = Fin.last m
      · subst hj
        have : (fun k : Fin (m + 2) => c k * v k (Fin.last m)) = (fun _ => 0) := by
          funext k; rw [hall k]; grind
        rw [this, sumFin_zero]
      · have hj' : j.val < m := by
          have := j.isLt; have hne : j.val ≠ m := fun h => hj (Fin.ext h); omega
        let j' : Fin m := ⟨j.val, hj'⟩
        have hjeq : j'.castSucc = j := Fin.ext rfl
        rw [← hjeq]
        change sumFin (fun k : Fin (m + 1) => c k.castSucc * v k.castSucc j'.castSucc) +
               c (Fin.last (m + 1)) * v (Fin.last (m + 1)) j'.castSucc = 0
        have hlast0 : c (Fin.last (m + 1)) = 0 := by dsimp [c]; simp
        have hcast : (fun k : Fin (m + 1) => c k.castSucc * v k.castSucc j'.castSucc) =
                     (fun k : Fin (m + 1) => c' k * v k.castSucc j'.castSucc) := by
          funext k; dsimp [c]; simp [k.isLt]
        rw [hlast0, hcast, hzero j']; grind
    · have hex : ∃ p : Fin (m + 2), v p (Fin.last m) ≠ 0 :=
        Classical.byContradiction (fun hno => hall (fun k =>
          Classical.byContradiction (fun hne => hno ⟨k, hne⟩)))
      rcases hex with ⟨p, hp⟩
      let α : Rat := v p (Fin.last m)
      have hα_ne : α ≠ 0 := hp
      let w : Fin (m + 1) → Vec m := fun k j =>
        v (skipIdx p k) j.castSucc - (v (skipIdx p k) (Fin.last m) / α) * v p j.castSucc
      rcases ih w with ⟨c', ⟨k0, hk0⟩, hzero⟩
      let cp : Rat := - sumFin (fun k : Fin (m + 1) => c' k * (v (skipIdx p k) (Fin.last m) / α))
      let c : Fin (m + 2) → Rat := fun i =>
        if hi : i = p then cp
        else if hlt : i.val < p.val then c' ⟨i.val, by omega⟩
        else c' ⟨i.val - 1, by
          have := i.isLt
          have hne : i.val ≠ p.val := fun h => hi (Fin.ext h)
          omega⟩
      have hc_p : c p = cp := by dsimp [c]; simp
      have hc_skip : ∀ k : Fin (m + 1), c (skipIdx p k) = c' k := by
        intro k
        have hne := skipIdx_ne p k
        dsimp [c]; simp only [hne, ↓reduceDIte]
        unfold skipIdx
        by_cases h : k.val < p.val
        · simp [h]
        · have hnot : ¬ (k.val + 1 < p.val) := by omega
          simp [h, hnot]
      refine ⟨c, ⟨skipIdx p k0, by rw [hc_skip k0]; exact hk0⟩, ?_⟩
      intro j
      rw [sumFin_skip p]
      rw [hc_p]
      have hrew : (fun k : Fin (m + 1) => c (skipIdx p k) * v (skipIdx p k) j) =
                  (fun k : Fin (m + 1) => c' k * v (skipIdx p k) j) := by
        funext k; rw [hc_skip k]
      rw [hrew]
      by_cases hj : j = Fin.last m
      · subst hj
        dsimp [cp]
        have hmul_sum : sumFin (fun k : Fin (m + 1) => c' k * (v (skipIdx p k) (Fin.last m) / α)) * α =
                        sumFin (fun k : Fin (m + 1) => c' k * v (skipIdx p k) (Fin.last m)) := by
          rw [← sumFin_mul_right]; congr 1; funext k
          have hcancel : (v (skipIdx p k) (Fin.last m) / α) * α = v (skipIdx p k) (Fin.last m) :=
            Rat.div_mul_cancel (hb := hα_ne)
          calc c' k * (v (skipIdx p k) (Fin.last m) / α) * α
              = c' k * ((v (skipIdx p k) (Fin.last m) / α) * α) := by grind
            _ = c' k * v (skipIdx p k) (Fin.last m) := by rw [hcancel]
        change (-sumFin (fun k : Fin (m + 1) => c' k * (v (skipIdx p k) (Fin.last m) / α))) * α +
               sumFin (fun k : Fin (m + 1) => c' k * v (skipIdx p k) (Fin.last m)) = 0
        have : (-sumFin (fun k : Fin (m + 1) => c' k * (v (skipIdx p k) (Fin.last m) / α))) * α =
               -(sumFin (fun k : Fin (m + 1) => c' k * (v (skipIdx p k) (Fin.last m) / α)) * α) := by grind
        rw [this, hmul_sum]; grind
      · have hj' : j.val < m := by
          have := j.isLt; have hne : j.val ≠ m := fun h => hj (Fin.ext h); omega
        let j' : Fin m := ⟨j.val, hj'⟩
        have hjeq : j'.castSucc = j := Fin.ext rfl
        rw [← hjeq]
        have hw0 := hzero j'
        dsimp [w] at hw0
        have hexp : sumFin (fun k : Fin (m + 1) =>
                      c' k * (v (skipIdx p k) j'.castSucc - (v (skipIdx p k) (Fin.last m) / α) * v p j'.castSucc)) =
                    sumFin (fun k : Fin (m + 1) => c' k * v (skipIdx p k) j'.castSucc) -
                    sumFin (fun k : Fin (m + 1) => c' k * (v (skipIdx p k) (Fin.last m) / α)) * v p j'.castSucc := by
          rw [← sumFin_mul_right, ← sumFin_sub]; congr 1; funext k; grind
        rw [hexp] at hw0
        dsimp [cp]; grind

/-- Gram quadratic form vanishes on any linear dependence `sum_k c_k v_k = 0`. -/
private theorem gram_zero_of_lin_dep {d m : Nat} (v : Fin m → Vec d) (c : Fin m → Rat)
    (hdep : ∀ j : Fin d, sumFin (fun k : Fin m => c k * v k j) = 0) :
    sumFin (fun k1 : Fin m => sumFin (fun k2 : Fin m => c k1 * c k2 * dot (v k1) (v k2))) = 0 := by
  have hu : sumFin (fun j : Fin d =>
      (sumFin (fun k : Fin m => c k * v k j)) * (sumFin (fun k : Fin m => c k * v k j))) = 0 := by
    have : (fun j : Fin d => (sumFin (fun k : Fin m => c k * v k j)) * (sumFin (fun k : Fin m => c k * v k j))) =
           (fun _ => 0) := by funext j; rw [hdep j]; grind
    rw [this, sumFin_zero]
  have hrew : sumFin (fun j : Fin d =>
      (sumFin (fun k : Fin m => c k * v k j)) * (sumFin (fun k : Fin m => c k * v k j))) =
      sumFin (fun k1 : Fin m => sumFin (fun k2 : Fin m => c k1 * c k2 * dot (v k1) (v k2))) := by
    calc sumFin (fun j : Fin d => (sumFin (fun k1 : Fin m => c k1 * v k1 j)) * (sumFin (fun k2 : Fin m => c k2 * v k2 j)))
        = sumFin (fun j : Fin d => sumFin (fun k1 : Fin m => (c k1 * v k1 j) * sumFin (fun k2 : Fin m => c k2 * v k2 j))) := by
          congr 1; funext j; rw [← sumFin_mul_right]
      _ = sumFin (fun k1 : Fin m => sumFin (fun j : Fin d => (c k1 * v k1 j) * sumFin (fun k2 : Fin m => c k2 * v k2 j))) := by
          rw [sumFin_swap]
      _ = sumFin (fun k1 : Fin m => sumFin (fun j : Fin d => sumFin (fun k2 : Fin m => c k1 * c k2 * (v k1 j * v k2 j)))) := by
          congr 1; funext k1; congr 1; funext j
          rw [← sumFin_mul_left]; congr 1; funext k2; grind
      _ = sumFin (fun k1 : Fin m => sumFin (fun k2 : Fin m => sumFin (fun j : Fin d => c k1 * c k2 * (v k1 j * v k2 j)))) := by
          congr 1; funext k1; rw [sumFin_swap]
      _ = sumFin (fun k1 : Fin m => sumFin (fun k2 : Fin m => c k1 * c k2 * dot (v k1) (v k2))) := by
          congr 1; funext k1; congr 1; funext k2; unfold dot; rw [sumFin_mul_left]
  rw [← hrew, hu]

private theorem sumFin_pos_of_nonneg_exists_pos {n : Nat} (f : Fin n → Rat)
    (hnn : ∀ i, 0 ≤ f i) (hpos : ∃ k, 0 < f k) : 0 < sumFin f := by
  rcases hpos with ⟨k, hk⟩
  exact Classical.byContradiction (fun hle => by
    have hz := eq_zero_of_sumFin_nonneg_le_zero f hnn (by grind) k
    grind)

private theorem no_nine_simplex_Q8 (v : Fin 9 → Vec8)
    (hdiag : ∀ k : Fin 9, dot (v k) (v k) = 2)
    (hoff : ∀ k1 k2 : Fin 9, k1 ≠ k2 → dot (v k1) (v k2) = 1) : False := by
  rcases vec_lin_dep_succ 8 v with ⟨c, ⟨k0, hk0⟩, hdep⟩
  have hgram := gram_zero_of_lin_dep v c hdep
  have heq : sumFin (fun k1 : Fin 9 => sumFin (fun k2 : Fin 9 => c k1 * c k2 * dot (v k1) (v k2))) =
             sumFin (fun k : Fin 9 => c k * c k) + (sumFin c) * (sumFin c) := by
    have h1 : ∀ k1 : Fin 9,
        sumFin (fun k2 : Fin 9 => c k1 * c k2 * dot (v k1) (v k2)) =
        c k1 * c k1 + c k1 * sumFin c := by
      intro k1
      have hsplit : (fun k2 : Fin 9 => c k1 * c k2 * dot (v k1) (v k2)) =
                    (fun k2 => (if k2 = k1 then c k1 * c k1 else 0) + c k1 * c k2) := by
        funext k2; by_cases h : k2 = k1
        · subst h; simp [hdiag k2]; grind
        · simp [h, hoff k1 k2 (Ne.symm h)]; grind
      rw [hsplit, sumFin_add, sumFin_single k1 _ (fun j hj => by simp [hj]), sumFin_mul_left]; simp
    have h2 : (fun k1 : Fin 9 => sumFin (fun k2 : Fin 9 => c k1 * c k2 * dot (v k1) (v k2))) =
              (fun k1 => c k1 * c k1 + c k1 * sumFin c) := funext h1
    rw [h2, sumFin_add, sumFin_mul_right]
  rw [heq] at hgram
  have hpos : 0 < sumFin (fun k : Fin 9 => c k * c k) :=
    sumFin_pos_of_nonneg_exists_pos _ (fun k => rat_sq_nonneg (c k)) ⟨k0, by
      by_cases hp : 0 < c k0
      · exact Rat.mul_pos hp hp
      · have := Rat.mul_pos (show 0 < -c k0 by grind) (show 0 < -c k0 by grind); grind⟩
  have hsq := rat_sq_nonneg (sumFin c)
  grind

private theorem no_nine_orthogonal_Q8 (v : Fin 9 → Vec8)
    (hpos : ∀ k : Fin 9, 0 < dot (v k) (v k))
    (horth : ∀ k1 k2 : Fin 9, k1 ≠ k2 → dot (v k1) (v k2) = 0) : False := by
  rcases vec_lin_dep_succ 8 v with ⟨c, ⟨k0, hk0⟩, hdep⟩
  have hgram := gram_zero_of_lin_dep v c hdep
  have heq : sumFin (fun k1 : Fin 9 => sumFin (fun k2 : Fin 9 => c k1 * c k2 * dot (v k1) (v k2))) =
             sumFin (fun k : Fin 9 => c k * c k * dot (v k) (v k)) := by
    congr 1; funext k1
    rw [sumFin_single k1 _ (fun k2 hk2 => by rw [horth k1 k2 (Ne.symm hk2)]; grind)]
  rw [heq] at hgram
  have hgt : 0 < sumFin (fun k : Fin 9 => c k * c k * dot (v k) (v k)) :=
    sumFin_pos_of_nonneg_exists_pos _
      (fun k => Rat.mul_nonneg (rat_sq_nonneg (c k)) (by have := hpos k; grind))
      ⟨k0, Rat.mul_pos (by
        by_cases hp : 0 < c k0
        · exact Rat.mul_pos hp hp
        · have := Rat.mul_pos (show 0 < -c k0 by grind) (show 0 < -c k0 by grind); grind) (hpos k0)⟩
  grind

/-- Helper: list-complement cardinality on `Fin 16`: excluding a list `S` of length `<= k` leaves
    a `Nodup` list of length `>= 16 - k`. -/
private theorem fin16_filter_not_mem_len (S : List (Fin 16)) :
    16 ≤ S.length + ((List.finRange 16).filter (fun x => decide (x ∉ S))).length := by
  have hsub : ∀ (A B : List (Fin 16)), A.Nodup →
      A.length ≤ B.length + (A.filter (fun x => decide (x ∉ B))).length := by
    intro A
    induction A with
    | nil => intro _ _; simp
    | cons a t ih =>
      intro B hnd
      rw [List.nodup_cons] at hnd
      simp only [List.length_cons, List.filter_cons]
      by_cases ha : a ∈ B
      · have hdec : decide (a ∉ B) = false := decide_eq_false (fun h => h ha)
        simp only [hdec, Bool.false_eq_true, ↓reduceIte]
        rcases exists_remove_mem a B ha with ⟨B', hB'len, hB'mem⟩
        have hrec := ih B' hnd.2
        have hfilt_eq : t.filter (fun x => decide (x ∉ B)) = t.filter (fun x => decide (x ∉ B')) := by
          have hstep : ∀ l : List (Fin 16), a ∉ l →
              l.filter (fun x => decide (x ∉ B)) = l.filter (fun x => decide (x ∉ B')) := by
            intro l
            induction l with
            | nil => intro _; rfl
            | cons x xs ihl =>
              intro hnot
              have hxa : x ≠ a := fun h => hnot (h ▸ List.Mem.head _)
              have hnot' : a ∉ xs := fun h => hnot (List.Mem.tail _ h)
              simp only [List.filter_cons, ihl hnot']
              by_cases hxb : x ∈ B
              · have hxb' : x ∈ B' := (hB'mem x).mpr ⟨hxb, hxa⟩
                simp [hxb, hxb']
              · have hxb' : x ∉ B' := fun h => hxb ((hB'mem x).mp h).1
                simp [hxb, hxb']
          exact hstep t hnd.1
        rw [hfilt_eq]; omega
      · have hdec : decide (a ∉ B) = true := decide_eq_true ha
        simp only [hdec, ↓reduceIte, List.length_cons]
        have hrec := ih B hnd.2; omega
  have hall_len : (List.finRange 16).length = 16 := by decide
  have hall_nd : (List.finRange 16).Nodup := by decide
  have := hsub (List.finRange 16) S hall_nd
  omega

/-- Helper: abstract `7 K_2 + 2 K_1` Gram obstruction in `Q^8` (avoids `let`-unfolding in `v9`). -/
private theorem no_7k2_2k1_Q8 (xa xb : Fin 7 → Vec8) (xw : Vec8)
    (hxa2 : ∀ r : Fin 7, dot (xa r) (xa r) = 2)
    (hxb2 : ∀ r : Fin 7, dot (xb r) (xb r) = 2)
    (hxw2 : dot xw xw = 2)
    (hdot_ab : ∀ r : Fin 7, dot (xa r) (xb r) = 0)
    (hdot_aw : ∀ r : Fin 7, dot (xa r) xw = 1)
    (hdot_bw : ∀ r : Fin 7, dot (xb r) xw = 1)
    (hdot_cross : ∀ r1 r2 : Fin 7, r1 ≠ r2 →
      dot (xa r1) (xa r2) = 1 ∧ dot (xa r1) (xb r2) = 1 ∧
      dot (xb r1) (xa r2) = 1 ∧ dot (xb r1) (xb r2) = 1) : False := by
  have dot_symm : ∀ x y : Vec8, dot x y = dot y x := fun x y => by unfold dot; congr 1; funext i; grind
  have dot_vadd_right : ∀ x y z : Vec8, dot x (vadd y z) = dot x y + dot x z := fun x y z => by
    rw [dot_symm, dot_vadd_left, dot_symm y x, dot_symm z x]
  have dot_vsub_right : ∀ x y z : Vec8, dot x (vsub y z) = dot x y - dot x z := fun x y z => by
    rw [dot_symm, dot_vsub_left, dot_symm y x, dot_symm z x]
  let z : Vec8 := vsub (vadd (xa 0) (xb 0)) xw
  let dvec : Fin 7 → Vec8 := fun r => vsub (xa r) (xb r)
  let v9 : Fin 9 → Vec8 := fun k =>
    if hk : k.val < 7 then dvec ⟨k.val, hk⟩
    else if k.val = 7 then xw
    else z
  have hz_pos : 0 < dot z z := by
    dsimp [z]
    rw [dot_vsub_left, dot_vadd_left, dot_vsub_right, dot_vsub_right, dot_vsub_right,
        dot_vadd_right, dot_vadd_right, dot_vadd_right]
    have := hxa2 0; have := hxb2 0; have := hdot_ab 0; have := dot_symm (xb 0) (xa 0)
    have := hdot_aw 0; have := dot_symm xw (xa 0); have := hdot_bw 0; have := dot_symm xw (xb 0)
    grind
  have hd_pos : ∀ r : Fin 7, 0 < dot (dvec r) (dvec r) := fun r => by
    dsimp [dvec]; rw [dot_vsub_left, dot_vsub_right, dot_vsub_right]
    have := hxa2 r; have := hxb2 r; have := hdot_ab r; have := dot_symm (xb r) (xa r); grind
  have hd_xw : ∀ r : Fin 7, dot (dvec r) xw = 0 := fun r => by
    dsimp [dvec]; rw [dot_vsub_left, hdot_aw r, hdot_bw r]; grind
  have hd_z : ∀ r : Fin 7, dot (dvec r) z = 0 := fun r => by
    dsimp [dvec, z]
    rw [dot_vsub_right, dot_vadd_right, dot_vsub_left, dot_vsub_left, dot_vsub_left,
        hdot_aw r, hdot_bw r]
    by_cases hr0 : r = 0
    · subst hr0
      have := hxa2 0; have := hxb2 0; have := hdot_ab 0; have := dot_symm (xb 0) (xa 0); grind
    · rcases hdot_cross r 0 hr0 with ⟨c1, c2, c3, c4⟩; grind
  have hxw_z : dot xw z = 0 := by
    dsimp [z]; rw [dot_vsub_right, dot_vadd_right, dot_symm xw (xa 0), dot_symm xw (xb 0),
        hdot_aw 0, hdot_bw 0, hxw2]; grind
  have hd_d : ∀ r1 r2 : Fin 7, r1 ≠ r2 → dot (dvec r1) (dvec r2) = 0 := fun r1 r2 hrne => by
    dsimp [dvec]; rw [dot_vsub_left, dot_vsub_right, dot_vsub_right]
    rcases hdot_cross r1 r2 hrne with ⟨c1, c2, c3, c4⟩; grind
  have hv9_pos : ∀ k : Fin 9, 0 < dot (v9 k) (v9 k) := fun k => by
    dsimp only [v9]
    by_cases hk : k.val < 7
    · simp only [hk, ↓reduceDIte]; exact hd_pos ⟨k.val, hk⟩
    · simp only [hk, ↓reduceDIte]
      by_cases h7 : k.val = 7
      · simp only [h7, ↓reduceIte, hxw2]; decide
      · simp only [h7, ↓reduceIte]; exact hz_pos
  have hv9_orth : ∀ k1 k2 : Fin 9, k1 ≠ k2 → dot (v9 k1) (v9 k2) = 0 := fun k1 k2 hne => by
    dsimp only [v9]
    by_cases h1 : k1.val < 7
    · simp only [h1, ↓reduceDIte]
      by_cases h2 : k2.val < 7
      · simp only [h2, ↓reduceDIte]
        exact hd_d ⟨k1.val, h1⟩ ⟨k2.val, h2⟩ (fun h => hne (Fin.ext (congrArg (fun x : Fin 7 => x.val) h)))
      · simp only [h2, ↓reduceDIte]
        by_cases h27 : k2.val = 7
        · simp only [h27, ↓reduceIte]; exact hd_xw ⟨k1.val, h1⟩
        · simp only [h27, ↓reduceIte]; exact hd_z ⟨k1.val, h1⟩
    · simp only [h1, ↓reduceDIte]
      by_cases h17 : k1.val = 7
      · simp only [h17, ↓reduceIte]
        by_cases h2 : k2.val < 7
        · simp only [h2, ↓reduceDIte]; rw [dot_symm]; exact hd_xw ⟨k2.val, h2⟩
        · simp only [h2, ↓reduceDIte]
          have h27 : k2.val ≠ 7 := fun h => hne (Fin.ext (by omega))
          simp only [h27, ↓reduceIte]; exact hxw_z
      · simp only [h17, ↓reduceIte]
        by_cases h2 : k2.val < 7
        · simp only [h2, ↓reduceDIte]; rw [dot_symm]; exact hd_z ⟨k2.val, h2⟩
        · simp only [h2, ↓reduceDIte]
          have h27 : k2.val = 7 := by omega
          simp only [h27, ↓reduceIte]; rw [dot_symm]; exact hxw_z
  exact no_nine_orthogonal_Q8 v9 hv9_pos hv9_orth

/-- **PURE-LEAN SHARP THEOREM (Global Optimality of `Var(C) >= 1` for EVERY 16-Point Subset of `E_8`):**
    ZERO external constants! For EVERY 16 distinct points `C : Fin 16 → Vec8` in `E_8`,
    `variance C >= 1` (SHARP: attained with exact equality by the deep-hole cross-polytope `e8CosetRep`). -/
theorem e8_16pt_variance_ge_one (C : Fin 16 → Vec8)
    (hmem : ∀ i : Fin 16, InE8 (C i))
    (hinj : ∀ i j : Fin 16, i ≠ j → C i ≠ C j) :
    1 ≤ variance C := by
  -- Step 1: Every pairwise squared distance for i != j is an even integer >= 2!
  have hpair_even : ∀ i j : Fin 16, i ≠ j →
      distSq (C i) (C j) = 2 ∨ distSq (C i) (C j) = 4 ∨ 6 ≤ distSq (C i) (C j) := by
    intro i j hij
    have hsub := inE8_sub (C i) (C j) (hmem i) (hmem j)
    have hne : vsub (C i) (C j) ≠ vzero 8 := fun h => hinj i j hij (by
      funext k; have hk := congrFun h k; unfold vsub vzero at hk; grind)
    have hge2 : 2 ≤ distSq (C i) (C j) := e8_min_normSq _ hsub hne
    rcases e8_normSq_even_int _ hsub with ⟨m, hm⟩
    unfold distSq at hge2 ⊢
    have hm1 : 1 ≤ m := by
      have hq : ((1 : Int) : Rat) ≤ (m : Rat) := by grind
      exact Rat.intCast_le_intCast.mp hq
    by_cases h1 : m = 1
    · left; subst h1; grind
    · by_cases h2 : m = 2
      · right; left; subst h2; grind
      · right; right
        have hm3 : ((3 : Int) : Rat) ≤ (m : Rat) := Rat.intCast_le_intCast.mpr (by omega)
        grind
  -- Step 2: Express 512 * variance C = 480 + sum_{i,j} extra(i,j), where extra(i,j) = distSq - 2 (0 on diag).
  let extra : Fin 16 → Fin 16 → Rat := fun i j => if i = j then 0 else distSq (C i) (C j) - 2
  have hextra_nn : ∀ i j : Fin 16, 0 ≤ extra i j := by
    intro i j; dsimp [extra]; split
    · grind
    · rename_i hne; rcases hpair_even i j hne with h | h | h <;> grind
  have hvar_eq : 512 * variance C = 480 + sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => extra i j)) := by
    have hpw := two_M_sq_variance_eq_pairwise (by decide) C
    have hbase : sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => distSq (C i) (C j))) =
                 480 + sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => extra i j)) := by
      have hstep : ∀ i : Fin 16,
          sumFin (fun j : Fin 16 => distSq (C i) (C j)) =
          30 + sumFin (fun j : Fin 16 => extra i j) := by
        intro i
        have hd : (fun j : Fin 16 => distSq (C i) (C j)) =
                  (fun j => (if j = i then (0 : Rat) else 2) + extra i j) := by
          funext j; dsimp [extra]
          by_cases h : j = i
          · subst h
            have h0 : distSq (C j) (C j) = 0 := by
              unfold distSq normSq dot vsub
              have : (fun k : Fin 8 => (C j k - C j k) * (C j k - C j k)) = (fun _ => 0) := by funext k; grind
              rw [this, sumFin_zero]
            simp [h0]; grind
          · simp [h, Ne.symm h]; grind
        rw [hd, sumFin_add]
        have h30 : sumFin (fun j : Fin 16 => if j = i then (0 : Rat) else 2) = 30 := by
          have hs : (fun j : Fin 16 => if j = i then (0 : Rat) else 2) =
                    (fun j => (2 : Rat) - (if j = i then 2 else 0)) := by
            funext j; split <;> grind
          rw [hs, sumFin_sub, sumFin_const, sumFin_single i _ (fun j hj => by simp [hj])]; simp; grind
        rw [h30]
      have hall : (fun i : Fin 16 => sumFin (fun j : Fin 16 => distSq (C i) (C j))) =
                  (fun i => 30 + sumFin (fun j : Fin 16 => extra i j)) := funext hstep
      rw [hall, sumFin_add, sumFin_const]; grind
    have h512 : 2 * ((16 : Nat) : Rat) * ((16 : Nat) : Rat) = 512 := by grind
    rw [h512] at hpw; rw [hpw, hbase]
  -- Step 3: Suppose variance C < 1, i.e., sum_{i,j} extra(i,j) < 32!
  refine Classical.byContradiction (fun hlt => ?_)
  have hsum_lt : sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => extra i j)) < 32 := by grind
  -- Build exact unordered heavy-edge list `edges` = {(i, j) : i.val < j.val ∧ 4 ≤ distSq (C i) (C j)}
  let allPairs : List (Fin 16 × Fin 16) :=
    (List.finRange 16).flatMap (fun i =>
      ((List.finRange 16).filter (fun j => decide (i.val < j.val))).map (fun j => (i, j)))
  let edges : List (Fin 16 × Fin 16) :=
    allPairs.filter (fun e => decide (4 ≤ distSq (C e.1) (C e.2)))
  have hallPairs_nd : allPairs.Nodup := by decide
  have hedges_nd : edges.Nodup := hallPairs_nd.filter _
  have hedges_mem : ∀ i j : Fin 16, (i, j) ∈ edges ↔ i.val < j.val ∧ 4 ≤ distSq (C i) (C j) := by
    intro i j
    have hall_iff : (i, j) ∈ allPairs ↔ i.val < j.val := by
      dsimp [allPairs]
      rw [List.mem_flatMap]
      constructor
      · rintro ⟨a, _, hm⟩
        rw [List.mem_map] at hm
        rcases hm with ⟨b, hb, heq⟩
        have ha : a = i := congrArg Prod.fst heq
        have hb' : b = j := congrArg Prod.snd heq
        subst ha; subst hb'
        rw [List.mem_filter] at hb
        exact of_decide_eq_true hb.2
      · intro hlt_ij
        refine ⟨i, List.mem_finRange i, List.mem_map.mpr ⟨j, ?_, rfl⟩⟩
        rw [List.mem_filter]
        exact ⟨List.mem_finRange j, decide_eq_true hlt_ij⟩
    dsimp [edges]; rw [List.mem_filter, hall_iff]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨h1, of_decide_eq_true h2⟩
    · rintro ⟨h1, h2⟩; exact ⟨h1, decide_eq_true h2⟩
  -- Lower bound sum_{i,j} extra(i,j) >= sum_{e in edges} 2 * (distSq (C e.1) (C e.2) - 2)!
  -- Prove via flat 256-sum or row-by-row over Fin 16:
  have hsum_edges_le :
      edges.foldr (fun e acc => 2 * (distSq (C e.1) (C e.2) - 2) + acc) 0 ≤
      sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => extra i j)) := by
    -- Split sum_{i,j} extra(i,j) = sum_{i < j} extra(i,j) + sum_{i > j} extra(i,j) = 2 * sum_{i < j} extra(i,j)!
    have hsym : ∀ i j : Fin 16, extra i j = extra j i := by
      intro i j; dsimp [extra]
      by_cases h : i = j
      · subst h; simp
      · simp [h, Ne.symm h, distSq_symm]
    have hupper : sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => extra i j)) =
        2 * sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => if i.val < j.val then extra i j else 0)) := by
      have hsplit : ∀ i j : Fin 16,
          extra i j = (if i.val < j.val then extra i j else 0) + (if j.val < i.val then extra j i else 0) := by
        intro i j
        by_cases h1 : i.val < j.val
        · have h2 : ¬ j.val < i.val := by omega
          simp [h1, h2]; grind
        · by_cases h2 : j.val < i.val
          · simp [h1, h2, hsym i j]; grind
          · have heq : i = j := Fin.ext (by omega)
            subst heq; simp [extra]; grind
      calc sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => extra i j))
          = sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 =>
              (if i.val < j.val then extra i j else 0) + (if j.val < i.val then extra j i else 0))) := by
            congr 1; funext i; congr 1; funext j; exact hsplit i j
        _ = sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => if i.val < j.val then extra i j else 0)) +
            sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => if j.val < i.val then extra j i else 0)) := by
            have : ∀ i : Fin 16,
                sumFin (fun j : Fin 16 => (if i.val < j.val then extra i j else 0) + (if j.val < i.val then extra j i else 0)) =
                sumFin (fun j : Fin 16 => if i.val < j.val then extra i j else 0) +
                sumFin (fun j : Fin 16 => if j.val < i.val then extra j i else 0) := fun i => sumFin_add _ _
            simp only [this, sumFin_add]
        _ = 2 * sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => if i.val < j.val then extra i j else 0)) := by
            rw [sumFin_swap (fun i j : Fin 16 => if j.val < i.val then extra j i else 0)]; grind
    rw [hupper]
    -- Show foldr over edges <= 2 * sumFin_{i,j} (if i < j then extra i j else 0)!
    have hfold_half :
        edges.foldr (fun e acc => (distSq (C e.1) (C e.2) - 2) + acc) 0 ≤
        sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => if i.val < j.val then extra i j else 0)) := by
      let ind2 : List (Fin 16 × Fin 16) → Fin 16 → Fin 16 → Rat :=
        fun l i j => if (i, j) ∈ l then distSq (C i) (C j) - 2 else 0
      have hind_eq : ∀ l : List (Fin 16 × Fin 16), l.Nodup →
          l.foldr (fun e acc => (distSq (C e.1) (C e.2) - 2) + acc) 0 =
          sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => ind2 l i j)) := by
        intro l
        induction l with
        | nil =>
          intro _; simp [ind2]
          have : (fun _ : Fin 16 => sumFin (fun _ : Fin 16 => (0 : Rat))) = (fun _ => 0) := by
            funext _; exact sumFin_zero
          rw [this, sumFin_zero]
        | cons e t ih =>
          intro hnd
          rw [List.nodup_cons] at hnd
          simp only [List.foldr_cons, ih hnd.2]
          have hdec : ∀ i j : Fin 16,
              ind2 (e :: t) i j = (if i = e.1 ∧ j = e.2 then distSq (C e.1) (C e.2) - 2 else 0) + ind2 t i j := by
            intro i j; dsimp [ind2]
            by_cases hij : (i, j) = e
            · have hi : i = e.1 := congrArg Prod.fst hij
              have hj : j = e.2 := congrArg Prod.snd hij
              subst hi; subst hj
              have hnot : (e.1, e.2) ∉ t := hnd.1
              simp [hnot]; grind
            · have hnot : ¬ (i = e.1 ∧ j = e.2) := fun ⟨h1, h2⟩ => hij (Prod.ext h1 h2)
              simp [hij, hnot]; grind
          have hstep : sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => ind2 (e :: t) i j)) =
              sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => if i = e.1 ∧ j = e.2 then distSq (C e.1) (C e.2) - 2 else 0)) +
              sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 => ind2 t i j)) := by
            have h1 : ∀ i : Fin 16, sumFin (fun j : Fin 16 => ind2 (e :: t) i j) =
                sumFin (fun j : Fin 16 => if i = e.1 ∧ j = e.2 then distSq (C e.1) (C e.2) - 2 else 0) +
                sumFin (fun j : Fin 16 => ind2 t i j) := by
              intro i; rw [← sumFin_add]; congr 1; funext j; exact hdec i j
            simp only [h1, sumFin_add]
          rw [hstep]
          have hsing : sumFin (fun i : Fin 16 => sumFin (fun j : Fin 16 =>
              if i = e.1 ∧ j = e.2 then distSq (C e.1) (C e.2) - 2 else 0)) = distSq (C e.1) (C e.2) - 2 := by
            rw [sumFin_single e.1 _ (fun i hi => by
              have : (fun j : Fin 16 => if i = e.1 ∧ j = e.2 then distSq (C e.1) (C e.2) - 2 else 0) = (fun _ => 0) := by
                funext j; simp [hi]
              rw [this, sumFin_zero])]
            rw [sumFin_single e.2 _ (fun j hj => by simp [hj])]; simp
          rw [hsing]
      rw [hind_eq edges hedges_nd]
      exact sumFin_le_sumFin _ _ (fun i => sumFin_le_sumFin _ _ (fun j => by
        dsimp [ind2]
        by_cases hm : (i, j) ∈ edges
        · rcases (hedges_mem i j).mp hm with ⟨hlt_ij, _⟩
          have hne : i ≠ j := fun h => by subst h; omega
          simp [hm, hlt_ij, extra, hne]
        · simp [hm]; split
          · exact hextra_nn i j
          · grind))
    have hfold2 : edges.foldr (fun e acc => 2 * (distSq (C e.1) (C e.2) - 2) + acc) 0 =
        2 * edges.foldr (fun e acc => (distSq (C e.1) (C e.2) - 2) + acc) 0 := by
      have : ∀ l : List (Fin 16 × Fin 16),
          l.foldr (fun e acc => 2 * (distSq (C e.1) (C e.2) - 2) + acc) 0 =
          2 * l.foldr (fun e acc => (distSq (C e.1) (C e.2) - 2) + acc) 0 := by
        intro l; induction l with
        | nil => simp
        | cons a t ih => simp [ih]; grind
      exact this edges
    rw [hfold2]; grind
  -- Deduce: edges.length <= 7, AND if edges.length = 7 then every e in edges has distSq = 4!
  have hfold_ge4 : ∀ l : List (Fin 16 × Fin 16),
      (∀ e ∈ l, 4 ≤ distSq (C e.1) (C e.2)) →
      4 * (l.length : Rat) ≤ l.foldr (fun e acc => 2 * (distSq (C e.1) (C e.2) - 2) + acc) 0 := by
    intro l
    induction l with
    | nil => intro _; simp
    | cons a t ih =>
      intro hall
      simp only [List.foldr_cons, List.length_cons, Rat.natCast_add]
      have ha := hall a (List.Mem.head _)
      have ht := ih (fun e he => hall e (List.Mem.tail _ he))
      grind
  have hedges_ge4 : ∀ e ∈ edges, 4 ≤ distSq (C e.1) (C e.2) :=
    fun e he => ((hedges_mem e.1 e.2).mp he).2
  have hlen_le7 : edges.length ≤ 7 := by
    have h4 := hfold_ge4 edges hedges_ge4
    have hlt8 : (edges.length : Rat) < 8 := by grind
    have hlt8_nat : edges.length < 8 := by
      exact Classical.byContradiction (fun hge => by
        have hq : ((8 : Nat) : Rat) ≤ (edges.length : Rat) := Rat.natCast_le_natCast.mpr (by omega)
        grind)
    omega
  -- Helper: if ANY vertex cover S of edges has S.length <= 6, we get a 10-clique => contradiction!
  have hno_vc6 : ∀ S : List (Fin 16), S.length ≤ 6 →
      (∀ e ∈ edges, e.1 ∈ S ∨ e.2 ∈ S) → False := by
    intro S hSlen hScov
    let V : List (Fin 16) := (List.finRange 16).filter (fun x => decide (x ∉ S))
    have hVlen : 10 ≤ V.length := by have := fin16_filter_not_mem_len S; dsimp [V]; omega
    have hVnd : V.Nodup := (by decide : (List.finRange 16).Nodup).filter _
    have hnodup_inj : ∀ (l : List (Fin 16)), l.Nodup →
        ∀ (i j : Nat) (hi : i < l.length) (hj : j < l.length), l[i]'hi = l[j]'hj → i = j := by
      intro l; induction l with
      | nil => intro _ i _ hi; simp at hi
      | cons a t ih =>
        intro hnd i j hi hj heq; rw [List.nodup_cons] at hnd
        cases i with
        | zero =>
          cases j with
          | zero => rfl
          | succ j' =>
            simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
            exact absurd (heq ▸ List.getElem_mem (by simp at hj; omega)) hnd.1
        | succ i' =>
          cases j with
          | zero =>
            simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
            exact absurd (heq.symm ▸ List.getElem_mem (by simp at hi; omega)) hnd.1
          | succ j' =>
            simp only [List.getElem_cons_succ] at heq
            exact congrArg Nat.succ (ih hnd.2 i' j' (by simp at hi; omega) (by simp at hj; omega) heq)
    let p : Fin 10 → Fin 16 := fun k => V[k.val]'(by omega)
    have hp_inj : ∀ k1 k2 : Fin 10, p k1 = p k2 → k1 = k2 := fun k1 k2 heq =>
      Fin.ext (hnodup_inj V hVnd k1.val k2.val (by omega) (by omega) heq)
    have hp_notS : ∀ k : Fin 10, p k ∉ S := fun k => by
      have hmem : p k ∈ V := List.getElem_mem (by omega)
      dsimp [V] at hmem; rw [List.mem_filter] at hmem; exact of_decide_eq_true hmem.2
    have hp_d2 : ∀ k1 k2 : Fin 10, k1 ≠ k2 → distSq (C (p k1)) (C (p k2)) = 2 := by
      intro k1 k2 hne
      have hpne : p k1 ≠ p k2 := fun h => hne (hp_inj k1 k2 h)
      rcases hpair_even (p k1) (p k2) hpne with h2 | h4 | h6
      · exact h2
      · exfalso
        by_cases hlt_p : (p k1).val < (p k2).val
        · have he : (p k1, p k2) ∈ edges := (hedges_mem _ _).mpr ⟨hlt_p, by grind⟩
          rcases hScov _ he with h | h <;> exact hp_notS _ h
        · have hlt2 : (p k2).val < (p k1).val := by
            have : (p k1).val ≠ (p k2).val := fun h => hpne (Fin.ext h); omega
          have he : (p k2, p k1) ∈ edges := (hedges_mem _ _).mpr ⟨hlt2, by rw [distSq_symm]; grind⟩
          rcases hScov _ he with h | h <;> exact hp_notS _ h
      · exfalso
        by_cases hlt_p : (p k1).val < (p k2).val
        · have he : (p k1, p k2) ∈ edges := (hedges_mem _ _).mpr ⟨hlt_p, by grind⟩
          rcases hScov _ he with h | h <;> exact hp_notS _ h
        · have hlt2 : (p k2).val < (p k1).val := by
            have : (p k1).val ≠ (p k2).val := fun h => hpne (Fin.ext h); omega
          have he : (p k2, p k1) ∈ edges := (hedges_mem _ _).mpr ⟨hlt2, by rw [distSq_symm]; grind⟩
          rcases hScov _ he with h | h <;> exact hp_notS _ h
    -- Translate by C (p 0): v k = C (p (k+1)) - C (p 0) satisfies dot = 2 on diag, 1 off diag!
    let v : Fin 9 → Vec8 := fun k => vsub (C (p ⟨k.val + 1, by omega⟩)) (C (p 0))
    have hv_diag : ∀ k : Fin 9, dot (v k) (v k) = 2 := fun k =>
      hp_d2 ⟨k.val + 1, by omega⟩ 0 (fun h => by have := congrArg Fin.val h; dsimp at this; omega)
    have hv_off : ∀ k1 k2 : Fin 9, k1 ≠ k2 → dot (v k1) (v k2) = 1 := by
      intro k1 k2 hne
      have hd12 : distSq (v k1) (v k2) = 2 := by
        have hsub : vsub (v k1) (v k2) = vsub (C (p ⟨k1.val + 1, by omega⟩)) (C (p ⟨k2.val + 1, by omega⟩)) := by
          funext j; dsimp [v]; unfold vsub; grind
        unfold distSq; rw [hsub]
        exact hp_d2 ⟨k1.val + 1, by omega⟩ ⟨k2.val + 1, by omega⟩
          (fun h => hne (Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega)))
      rw [distSq_expand] at hd12
      have d1 := hv_diag k1; have d2 := hv_diag k2
      unfold normSq at hd12; grind
    exact no_nine_simplex_Q8 v hv_diag hv_off
  -- Case A: edges.length <= 6 => S = edges.map Prod.fst has length <= 6 => contradiction!
  by_cases hle6 : edges.length ≤ 6
  · exact hno_vc6 (edges.map Prod.fst) (by simp; omega)
      (fun e he => Or.inl (List.mem_map.mpr ⟨e, he, rfl⟩))
  -- Now edges.length = 7!
  have hlen7 : edges.length = 7 := by omega
  -- Case B: if ANY edge in edges has distSq >= 6, sum >= 4*7 + 4 = 32, contradiction!
  have hall_eq4 : ∀ e ∈ edges, distSq (C e.1) (C e.2) = 4 := by
    intro e he
    have hne : e.1 ≠ e.2 := by have := ((hedges_mem e.1 e.2).mp he).1; intro h; rw [h] at this; omega
    rcases hpair_even e.1 e.2 hne with h2 | h4 | h6
    · have := hedges_ge4 e he; grind
    · exact h4
    · exfalso
      -- Peel e out of edges to get fold >= 4 * 7 + 4 = 32!
      have hge_plus : ∀ l : List (Fin 16 × Fin 16),
          (∀ x ∈ l, 4 ≤ distSq (C x.1) (C x.2)) →
          e ∈ l →
          4 * (l.length : Rat) + 4 ≤ l.foldr (fun x acc => 2 * (distSq (C x.1) (C x.2) - 2) + acc) 0 := by
        intro l
        induction l with
        | nil => intro _ h; cases h
        | cons a t ih =>
          intro hall hmem
          simp only [List.foldr_cons, List.length_cons, Rat.natCast_add]
          cases hmem with
          | head =>
            have ht := hfold_ge4 t (fun x hx => hall x (List.Mem.tail _ hx))
            grind
          | tail _ hmt =>
            have ha := hall a (List.Mem.head _)
            have ht := ih (fun x hx => hall x (List.Mem.tail _ hx)) hmt
            grind
      have h32 := hge_plus edges hedges_ge4 he
      rw [hlen7] at h32; grind
  -- Case C: if ANY two distinct edges share a vertex v, pick S = v :: (remaining edges).map Prod.fst (len <= 6)!
  by_cases hshare : ∃ v : Fin 16, 2 ≤ (edges.filter (fun e => decide (e.1 = v ∨ e.2 = v))).length
  · rcases hshare with ⟨v, hv2⟩
    let rem := edges.filter (fun e => decide (¬ (e.1 = v ∨ e.2 = v)))
    have hsplit_len : ∀ l : List (Fin 16 × Fin 16),
        (l.filter (fun e => decide (e.1 = v ∨ e.2 = v))).length +
        (l.filter (fun e => decide (¬ (e.1 = v ∨ e.2 = v)))).length = l.length := by
      intro l; induction l with
      | nil => simp
      | cons a t ih =>
        simp only [List.filter_cons, List.length_cons]
        by_cases hc : a.1 = v ∨ a.2 = v
        · have hd1 : decide (a.1 = v ∨ a.2 = v) = true := decide_eq_true hc
          have hd2 : decide (¬ (a.1 = v ∨ a.2 = v)) = false := decide_eq_false (fun h => h hc)
          simp only [hd1, hd2, Bool.false_eq_true, ↓reduceIte, List.length_cons]; omega
        · have hd1 : decide (a.1 = v ∨ a.2 = v) = false := decide_eq_false hc
          have hd2 : decide (¬ (a.1 = v ∨ a.2 = v)) = true := decide_eq_true hc
          simp only [hd1, hd2, Bool.false_eq_true, ↓reduceIte, List.length_cons]; omega
    have hrem_le5 : rem.length ≤ 5 := by have := hsplit_len edges; dsimp [rem]; omega
    refine hno_vc6 (v :: rem.map Prod.fst) (by simp; omega) (fun e he => ?_)
    by_cases hv_e : e.1 = v ∨ e.2 = v
    · rcases hv_e with h1 | h2
      · exact Or.inl (h1 ▸ List.Mem.head _)
      · exact Or.inr (h2 ▸ List.Mem.head _)
    · exact Or.inl (List.Mem.tail _ (List.mem_map.mpr ⟨e, List.mem_filter.mpr ⟨he, decide_eq_true hv_e⟩, rfl⟩))
  -- Case D (Unique Turan graph 7 K_2 + 2 K_1!):
  -- Every vertex appears in <= 1 edge, so the 7 edges are pairwise vertex-disjoint (14 endpoints),
  -- leaving >= 2 isolated vertices u, v with ZERO incident heavy edges!
  have hdeg1 : ∀ v : Fin 16, (edges.filter (fun e => decide (e.1 = v ∨ e.2 = v))).length ≤ 1 := fun v =>
    Classical.byContradiction (fun hge => hshare ⟨v, by omega⟩)
  let S14 : List (Fin 16) := edges.flatMap (fun e => [e.1, e.2])
  have hS14_len : S14.length = 14 := by
    have hflat : ∀ l : List (Fin 16 × Fin 16), (l.flatMap (fun e => [e.1, e.2])).length = 2 * l.length := by
      intro l; induction l with | nil => simp | cons a t ih => simp [ih]; omega
    dsimp [S14]; rw [hflat, hlen7]
  let iso : List (Fin 16) := (List.finRange 16).filter (fun x => decide (x ∉ S14))
  have hiso_len : 2 ≤ iso.length := by have := fin16_filter_not_mem_len S14; dsimp [iso]; omega
  have hiso_nd : iso.Nodup := (by decide : (List.finRange 16).Nodup).filter _
  let u : Fin 16 := iso[0]'(by omega)
  let wv : Fin 16 := iso[1]'(by omega)
  have hu_ne_wv : u ≠ wv := by
    intro heq
    cases hiso_eq : iso with
    | nil => simp [hiso_eq] at hiso_len
    | cons a t =>
      cases t with
      | nil => simp [hiso_eq] at hiso_len
      | cons b t' =>
        rw [hiso_eq] at hiso_nd; rw [List.nodup_cons] at hiso_nd
        have ha : u = a := by dsimp [u]; simp [hiso_eq]
        have hb : wv = b := by dsimp [wv]; simp [hiso_eq]
        rw [ha, hb] at heq; subst heq
        exact hiso_nd.1 (List.Mem.head _)
  have hiso_notS14 : ∀ x : Fin 16, x ∈ iso → x ∉ S14 := fun x hx => by
    dsimp [iso] at hx; rw [List.mem_filter] at hx; exact of_decide_eq_true hx.2
  have hu_not : u ∉ S14 := hiso_notS14 u (List.getElem_mem (by omega))
  have hwv_not : wv ∉ S14 := hiso_notS14 wv (List.getElem_mem (by omega))
  -- Helper: any pair (x, y) not equal to any edge (or its reversal) has distSq = 2!
  have hnot_edge_d2 : ∀ x y : Fin 16, x ≠ y → (x, y) ∉ edges → (y, x) ∉ edges →
      distSq (C x) (C y) = 2 := by
    intro x y hne h1 h2
    rcases hpair_even x y hne with hd2 | hd4 | hd6
    · exact hd2
    · exfalso; by_cases hlt_xy : x.val < y.val
      · exact h1 ((hedges_mem x y).mpr ⟨hlt_xy, by grind⟩)
      · have hlt2 : y.val < x.val := by have : x.val ≠ y.val := fun h => hne (Fin.ext h); omega
        exact h2 ((hedges_mem y x).mpr ⟨hlt2, by rw [distSq_symm]; grind⟩)
    · exfalso; by_cases hlt_xy : x.val < y.val
      · exact h1 ((hedges_mem x y).mpr ⟨hlt_xy, by grind⟩)
      · have hlt2 : y.val < x.val := by have : x.val ≠ y.val := fun h => hne (Fin.ext h); omega
        exact h2 ((hedges_mem y x).mpr ⟨hlt2, by rw [distSq_symm]; grind⟩)
  have hnotS14_no_edge : ∀ z y : Fin 16, z ∉ S14 → (z, y) ∉ edges ∧ (y, z) ∉ edges := by
    intro z y hz; constructor
    · intro hm; exact hz (List.mem_flatMap.mpr ⟨(z, y), hm, List.Mem.head _⟩)
    · intro hm; exact hz (List.mem_flatMap.mpr ⟨(y, z), hm, List.Mem.tail _ (List.Mem.head _)⟩)
  -- Extract the 7 pairwise-disjoint edges e_r = (a r, b r) for r : Fin 7!
  let a : Fin 7 → Fin 16 := fun r => (edges[r.val]'(by omega)).1
  let b : Fin 7 → Fin 16 := fun r => (edges[r.val]'(by omega)).2
  have he_mem : ∀ r : Fin 7, (a r, b r) ∈ edges := fun r => List.getElem_mem (by omega)
  have hab_d4 : ∀ r : Fin 7, distSq (C (a r)) (C (b r)) = 4 := fun r => hall_eq4 _ (he_mem r)
  have hab_ne : ∀ r : Fin 7, a r ≠ b r := fun r => by
    have := ((hedges_mem (a r) (b r)).mp (he_mem r)).1; intro h; rw [h] at this; omega
  have hab_disj : ∀ r1 r2 : Fin 7, r1 ≠ r2 →
      a r1 ≠ a r2 ∧ a r1 ≠ b r2 ∧ b r1 ≠ a r2 ∧ b r1 ≠ b r2 := by
    intro r1 r2 hne
    -- Two distinct indices in Nodup `edges` give two distinct edges!
    have hed_ne : edges[r1.val]'(by omega) ≠ edges[r2.val]'(by omega) := by
      have hnd_inj : ∀ (l : List (Fin 16 × Fin 16)), l.Nodup →
          ∀ (i j : Nat) (hi : i < l.length) (hj : j < l.length), l[i]'hi = l[j]'hj → i = j := by
        intro l; induction l with
        | nil => intro _ i _ hi; simp at hi
        | cons x t ih =>
          intro hnd i j hi hj heq; rw [List.nodup_cons] at hnd
          cases i with
          | zero => cases j with
            | zero => rfl
            | succ j' =>
              simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
              exact absurd (heq ▸ List.getElem_mem (by simp at hj; omega)) hnd.1
          | succ i' => cases j with
            | zero =>
              simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
              exact absurd (heq.symm ▸ List.getElem_mem (by simp at hi; omega)) hnd.1
            | succ j' =>
              simp only [List.getElem_cons_succ] at heq
              exact congrArg Nat.succ (ih hnd.2 i' j' (by simp at hi; omega) (by simp at hj; omega) heq)
      intro heq; exact hne (Fin.ext (hnd_inj edges hedges_nd r1.val r2.val (by omega) (by omega) heq))
    have hno_share : ∀ x : Fin 16,
        (a r1 = x ∨ b r1 = x) → (a r2 = x ∨ b r2 = x) → False := by
      intro x h1 h2
      have hf1 : (a r1, b r1) ∈ edges.filter (fun e => decide (e.1 = x ∨ e.2 = x)) :=
        List.mem_filter.mpr ⟨he_mem r1, decide_eq_true h1⟩
      have hf2 : (a r2, b r2) ∈ edges.filter (fun e => decide (e.1 = x ∨ e.2 = x)) :=
        List.mem_filter.mpr ⟨he_mem r2, decide_eq_true h2⟩
      have hlen1 := hdeg1 x
      -- A list of length <= 1 cannot contain two distinct elements!
      cases hfl : edges.filter (fun e => decide (e.1 = x ∨ e.2 = x)) with
      | nil => rw [hfl] at hf1; cases hf1
      | cons z tl =>
        cases tl with
        | cons _ _ => rw [hfl] at hlen1; simp at hlen1
        | nil =>
          rw [hfl] at hf1 hf2
          have e1 : (a r1, b r1) = z := by cases hf1 with | head => rfl | tail _ h => cases h
          have e2 : (a r2, b r2) = z := by cases hf2 with | head => rfl | tail _ h => cases h
          exact hed_ne (e1.trans e2.symm)
    exact ⟨fun h => hno_share (a r1) (Or.inl rfl) (Or.inl h.symm),
           fun h => hno_share (a r1) (Or.inl rfl) (Or.inr h.symm),
           fun h => hno_share (b r1) (Or.inr rfl) (Or.inl h.symm),
           fun h => hno_share (b r1) (Or.inr rfl) (Or.inr h.symm)⟩
  -- For any r1 != r2, all 4 cross-pairs between {a r1, b r1} and {a r2, b r2} have distSq = 2!
  have hcross_d2 : ∀ r1 r2 : Fin 7, r1 ≠ r2 →
      distSq (C (a r1)) (C (a r2)) = 2 ∧ distSq (C (a r1)) (C (b r2)) = 2 ∧
      distSq (C (b r1)) (C (a r2)) = 2 ∧ distSq (C (b r1)) (C (b r2)) = 2 := by
    intro r1 r2 hne
    rcases hab_disj r1 r2 hne with ⟨haa, hab, hba, hbb⟩
    have hnot_in : ∀ x y : Fin 16, (x = a r1 ∨ x = b r1) → (y = a r2 ∨ y = b r2) →
        (x, y) ∉ edges ∧ (y, x) ∉ edges := by
      intro x y hx hy
      -- If (x, y) ∈ edges, then x appears in BOTH (a r1, b r1) AND (x, y); since deg <= 1, (x, y) = (a r1, b r1),
      -- forcing y ∈ {a r1, b r1}, contradicting hab_disj!
      have huniq : ∀ e ∈ edges, (e.1 = x ∨ e.2 = x) → e = (a r1, b r1) := by
        intro e he hex
        have hf1 : (a r1, b r1) ∈ edges.filter (fun p => decide (p.1 = x ∨ p.2 = x)) :=
          List.mem_filter.mpr ⟨he_mem r1, decide_eq_true (by
            rcases hx with rfl | rfl
            · exact Or.inl rfl
            · exact Or.inr rfl)⟩
        have hf2 : e ∈ edges.filter (fun p => decide (p.1 = x ∨ p.2 = x)) :=
          List.mem_filter.mpr ⟨he, decide_eq_true hex⟩
        have hlen1 := hdeg1 x
        cases hfl : edges.filter (fun p => decide (p.1 = x ∨ p.2 = x)) with
        | nil => rw [hfl] at hf1; cases hf1
        | cons z tl =>
          cases tl with
          | cons _ _ => rw [hfl] at hlen1; simp at hlen1
          | nil =>
            rw [hfl] at hf1 hf2
            have e1 : (a r1, b r1) = z := by cases hf1 with | head => rfl | tail _ h => cases h
            have e2 : e = z := by cases hf2 with | head => rfl | tail _ h => cases h
            exact e2.trans e1.symm
      constructor
      · intro hxy; have heq := huniq (x, y) hxy (Or.inl rfl)
        have : y = b r1 := congrArg Prod.snd heq
        rcases hy with rfl | rfl
        · exact hba this.symm
        · exact hbb this.symm
      · intro hyx; have heq := huniq (y, x) hyx (Or.inr rfl)
        have : y = a r1 := congrArg Prod.fst heq
        rcases hy with rfl | rfl
        · exact haa this.symm
        · exact hab this.symm
    exact ⟨hnot_edge_d2 _ _ haa (hnot_in _ _ (Or.inl rfl) (Or.inl rfl)).1 (hnot_in _ _ (Or.inl rfl) (Or.inl rfl)).2,
           hnot_edge_d2 _ _ hab (hnot_in _ _ (Or.inl rfl) (Or.inr rfl)).1 (hnot_in _ _ (Or.inl rfl) (Or.inr rfl)).2,
           hnot_edge_d2 _ _ hba (hnot_in _ _ (Or.inr rfl) (Or.inl rfl)).1 (hnot_in _ _ (Or.inr rfl) (Or.inl rfl)).2,
           hnot_edge_d2 _ _ hbb (hnot_in _ _ (Or.inr rfl) (Or.inr rfl)).1 (hnot_in _ _ (Or.inr rfl) (Or.inr rfl)).2⟩
  -- Distances from isolated vertices u and wv to all endpoints and to each other are ALL = 2!
  have hu_d2 : ∀ r : Fin 7, distSq (C (a r)) (C u) = 2 ∧ distSq (C (b r)) (C u) = 2 := by
    intro r
    have hau : a r ≠ u := fun h => hu_not (h ▸ List.mem_flatMap.mpr ⟨(a r, b r), he_mem r, List.Mem.head _⟩)
    have hbu : b r ≠ u := fun h => hu_not (h ▸ List.mem_flatMap.mpr ⟨(a r, b r), he_mem r, List.Mem.tail _ (List.Mem.head _)⟩)
    exact ⟨hnot_edge_d2 _ _ hau (hnotS14_no_edge u (a r) hu_not).2 (hnotS14_no_edge u (a r) hu_not).1,
           hnot_edge_d2 _ _ hbu (hnotS14_no_edge u (b r) hu_not).2 (hnotS14_no_edge u (b r) hu_not).1⟩
  have hwv_d2 : ∀ r : Fin 7, distSq (C (a r)) (C wv) = 2 ∧ distSq (C (b r)) (C wv) = 2 := by
    intro r
    have haw : a r ≠ wv := fun h => hwv_not (h ▸ List.mem_flatMap.mpr ⟨(a r, b r), he_mem r, List.Mem.head _⟩)
    have hbw : b r ≠ wv := fun h => hwv_not (h ▸ List.mem_flatMap.mpr ⟨(a r, b r), he_mem r, List.Mem.tail _ (List.Mem.head _)⟩)
    exact ⟨hnot_edge_d2 _ _ haw (hnotS14_no_edge wv (a r) hwv_not).2 (hnotS14_no_edge wv (a r) hwv_not).1,
           hnot_edge_d2 _ _ hbw (hnotS14_no_edge wv (b r) hwv_not).2 (hnotS14_no_edge wv (b r) hwv_not).1⟩
  have huw_d2 : distSq (C wv) (C u) = 2 :=
    hnot_edge_d2 wv u hu_ne_wv.symm (hnotS14_no_edge u wv hu_not).2 (hnotS14_no_edge u wv hu_not).1
  -- Polarization helper: 2 * dot (x - u) (y - u) = distSq x u + distSq y u - distSq x y!
  have hpol : ∀ x y : Vec8, 2 * dot (vsub x (C u)) (vsub y (C u)) =
      distSq x (C u) + distSq y (C u) - distSq x y := by
    intro x y
    have h1 := distSq_expand (vsub x (C u)) (vsub y (C u))
    have h2 : vsub (vsub x (C u)) (vsub y (C u)) = vsub x y := by funext i; unfold vsub; grind
    unfold distSq at h1 ⊢; rw [h2] at h1; grind
  let xa : Fin 7 → Vec8 := fun r => vsub (C (a r)) (C u)
  let xb : Fin 7 → Vec8 := fun r => vsub (C (b r)) (C u)
  let xw : Vec8 := vsub (C wv) (C u)
  have hdot_ab : ∀ r : Fin 7, dot (xa r) (xb r) = 0 := fun r => by
    have := hpol (C (a r)) (C (b r)); rw [(hu_d2 r).1, (hu_d2 r).2, hab_d4 r] at this; dsimp [xa, xb]; grind
  have hdot_aw : ∀ r : Fin 7, dot (xa r) xw = 1 := fun r => by
    have := hpol (C (a r)) (C wv); rw [(hu_d2 r).1, huw_d2, (hwv_d2 r).1] at this; dsimp [xa, xw]; grind
  have hdot_bw : ∀ r : Fin 7, dot (xb r) xw = 1 := fun r => by
    have := hpol (C (b r)) (C wv); rw [(hu_d2 r).2, huw_d2, (hwv_d2 r).2] at this; dsimp [xb, xw]; grind
  have hdot_cross : ∀ r1 r2 : Fin 7, r1 ≠ r2 →
      dot (xa r1) (xa r2) = 1 ∧ dot (xa r1) (xb r2) = 1 ∧
      dot (xb r1) (xa r2) = 1 ∧ dot (xb r1) (xb r2) = 1 := by
    intro r1 r2 hne
    rcases hcross_d2 r1 r2 hne with ⟨c1, c2, c3, c4⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · have := hpol (C (a r1)) (C (a r2)); rw [(hu_d2 r1).1, (hu_d2 r2).1, c1] at this; dsimp [xa]; grind
    · have := hpol (C (a r1)) (C (b r2)); rw [(hu_d2 r1).1, (hu_d2 r2).2, c2] at this; dsimp [xa, xb]; grind
    · have := hpol (C (b r1)) (C (a r2)); rw [(hu_d2 r1).2, (hu_d2 r2).1, c3] at this; dsimp [xa, xb]; grind
    · have := hpol (C (b r1)) (C (b r2)); rw [(hu_d2 r1).2, (hu_d2 r2).2, c4] at this; dsimp [xb]; grind
  exact no_7k2_2k1_Q8 xa xb xw
    (fun r => (hu_d2 r).1) (fun r => (hu_d2 r).2) huw_d2
    hdot_ab hdot_aw hdot_bw hdot_cross

/-- **SHARP COROLLARY (Exact Sharp Excess-MSE Obstruction for `phi8(E_8) subset E_8`):**
    Combines pure-Lean `e8_16pt_variance_ge_one` (`Var(C) >= 1`, SHARP via `e8CosetRep`!) with the
    external Conway-Sloane constant `sigmaVorSq_E8 = 929/1620` and high-rate uniform parallel-axis bridge:
    1. `Var(C) >= 1` (pure Lean, SHARP: attained by `e8CosetRep` in `phi8_E8_cross_polytope_variance`),
    2. Fine-First coarse NSM excess ratio `>= 2549/1858` (`+1.3732 dB` exact, SHARP!),
    3. Strictly worse than `G(Z^8) = 1/12` (`G_FF >= 2549/25920 > 1/12`, `+0.719 dB` worse than `Z^8`!). -/
theorem phi8_E8_sharp_excess_mse (C : Fin 16 → Vec8)
    (hmem : ∀ i : Fin 16, InE8 (C i))
    (hinj : ∀ i j : Fin 16, i ≠ j → C i ≠ C j) :
    1 ≤ variance C ∧
    (2549 : Rat) / 1858 ≤ (variance C + sigmaVorSq_E8) / (2 * sigmaVorSq_E8) ∧
    (1 : Rat) / 12 < (variance C + sigmaVorSq_E8) / 16 := by
  have hvar : 1 ≤ variance C := e8_16pt_variance_ge_one C hmem hinj
  refine ⟨hvar, ?_, ?_⟩
  · unfold sigmaVorSq_E8; grind
  · unfold sigmaVorSq_E8; grind

end NestedLatticeObstruction

