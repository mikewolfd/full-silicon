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

theorem tree_of_block {n r z : Nat} (block : Block r n z) (hr : r ≤ 1024*U) :
    Tree n z := by
  induction block with
  | leaf x g t v hx hg ht hw => exact Tree.leaf x r g t v hx hr hg ht hw
  | join _ _ op l r => exact Tree.join l r op

theorem normalized_entry {mean d r z out : Nat} (add : EpsAdd mean d)
    (inv : Reciprocal d r) (block : Block r 64 z) (scale : Scale8 z out) :
    0 < d ∧ r ≤ 1024*U ∧ out ≤ 4192*U ∧ out < 65504*U := by
  have hd := add 8388608 (by decide) (by omega)
  have hr := inv 1024 (by decide) (by decide)
    (Nat.le_trans (by decide : U ≤ (8388608*2^106)*1024*1024)
      (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hd)))
  exact ⟨by omega, hr, entry_range (tree_of_block block hr) scale⟩

theorem normalized_witness :
    EpsAdd (137430157379*2^106) (2^143) ∧ Reciprocal (2^143) (8*U) ∧
    Block (8*U) 64 (64*U) ∧ Scale8 (64*U) (8*U) := by
  constructor
  · intro m hm h
    exact Nat.le_trans h (by decide)
  constructor
  · intro k hk _ h
    apply Nat.mul_le_mul_right
    by_cases h1 : k ≤ 7
    · have small := Nat.mul_le_mul (Nat.mul_le_mul_left (2^143) h1) h1
      exact False.elim ((by decide : ¬ U ≤ 2^143*7*7) (Nat.le_trans h small))
    · omega
  constructor
  · have norm : Product (2^146) (8*U) U := by
      intro m s hm hs h
      exact Nat.le_of_mul_le_mul_right h (show 0 < U by decide)
    have gain : Product U U U := by
      intro m s hm hs h
      exact Nat.le_of_mul_le_mul_right h (show 0 < U by decide)
    have one : Block (8*U) 1 U :=
      Block.leaf _ _ _ _ (by decide) (by decide) norm gain
    have twice {n z : Nat} (h : Block (8*U) n z) : Block (8*U) (n+n) (z+z) :=
      Block.join h h (fun _ _ le => le)
    exact twice (twice (twice (twice (twice (twice one)))))
  · exact witness.2

#print axioms normalized_entry
#print axioms normalized_witness
