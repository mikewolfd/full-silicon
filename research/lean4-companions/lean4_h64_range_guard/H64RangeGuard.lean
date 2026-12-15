import H64RangeNorm

-- none means a nonfinite value. A row includes every H64 output, including any tail.
abbrev Rows (n : Nat) := Fin n → Fin 2560 → Option Nat

def InRange {n : Nat} (y : Rows n) : Prop :=
  ∀ i j, ∃ v, y i j = some v ∧ v ≤ 65504*U

def Covered {n : Nat} (y : Rows n) : Prop :=
  ∀ i j, ∃ mean d r z v, EpsAdd mean d ∧ Reciprocal d r ∧
    Block r 64 z ∧ Scale8 z v ∧ y i j = some v

def checked (m5 weights live : Bool) : Bool := m5 && weights && live

def proposed (m5 weights known live : Bool) : Bool :=
  if known then m5 && weights else checked m5 weights live

theorem same_decision {n : Nat} (y : Rows n) (m5 weights known live : Bool)
    (readback : live = true ↔ InRange y)
    (certificate : known = true → Covered y) :
    proposed m5 weights known live = checked m5 weights live := by
  cases known with
  | false => rfl
  | true =>
    have yes : live = true := by
      apply readback.mpr
      intro i j
      obtain ⟨_, _, _, _, v, eps, inv, block, scale, value⟩ := certificate rfl i j
      exact ⟨v, value, Nat.le_of_lt (normalized_entry eps inv block scale).2.2.2⟩
    rw [yes]
    exact (Bool.and_true _).symm

theorem covered_witness : Covered (n := 33) (fun _ _ => some (8*U)) := by
  intro _ _
  obtain ⟨eps, inv, block, scale⟩ := normalized_witness
  exact ⟨_, _, _, _, _, eps, inv, block, scale, rfl⟩

theorem tail_reject (y : Rows 33) (last : y 32 2559 = none) : ¬ InRange y := by
  intro h
  obtain ⟨v, valid, _⟩ := h 32 2559
  rw [last] at valid
  contradiction

#print axioms same_decision
#print axioms covered_witness
#print axioms tail_reject
