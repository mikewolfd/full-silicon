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
