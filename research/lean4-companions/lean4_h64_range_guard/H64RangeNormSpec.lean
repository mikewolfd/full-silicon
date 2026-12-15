import H64RangeEntry

-- FP32 epsilon 1e-6 and the quotient after reduction are in units of 2^-149.
def EpsAdd (mean d : Nat) : Prop :=
  ∀ m : Nat, m ≤ 16777215 →
    m*2^106 ≤ mean+8796093*2^106 → m*2^106 ≤ d

-- A correctly rounded inverse square root preserves representable integer ceilings.
def Reciprocal (d r : Nat) : Prop :=
  ∀ k : Nat, 0 < k → k ≤ 16777216 → U ≤ d*k*k → r ≤ k*U

inductive Block (r : Nat) : Nat → Nat → Prop where
  | leaf (x g t z : Nat) (hx : 1024*x ≤ 197*U) (hg : 32*g ≤ 85*U)
    (normalize : Product x r t) (weight : Product t g z) : Block r 1 z
  | join {i j a b z : Nat} (left : Block r i a) (right : Block r j b)
    (op : Pair a b z) : Block r (i+j) z

theorem normalized_entry {mean d r z out : Nat} (add : EpsAdd mean d)
    (inv : Reciprocal d r) (block : Block r 64 z) (scale : Scale8 z out) :
    0 < d ∧ r ≤ 1024*U ∧ out ≤ 4192*U ∧ out < 65504*U := by
