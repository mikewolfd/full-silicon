import Std

-- Unsigned magnitudes of finite binary32 and BF16 values in units U⁻¹.
def U : Nat := 2^149

-- Enclose a product rounded in binary32, then stored as BF16, or a BF16 product.
-- Every threshold m·2^s below is representable in both formats.
def Product (x y z : Nat) : Prop :=
  ∀ m s : Nat, m ≤ 255 → s ≤ 16 →
    x*y ≤ (m*2^s*U)*U → z ≤ m*2^s*U

-- Triangle bound for a rounded FP32 signed addition or subtraction.
def Pair (x y z : Nat) : Prop :=
  ∀ k : Nat, k ≤ 16777216 → x+y ≤ k*U → z ≤ k*U

inductive Tree : Nat → Nat → Prop where
  | leaf (x r g t z : Nat)
    (hx : 1024*x ≤ 197*U) (hr : r ≤ 1024*U) (hg : 32*g ≤ 85*U)
    (normalize : Product x r t) (weight : Product t g z) : Tree 1 z
  | join {i j a b z : Nat} (left : Tree i a) (right : Tree j b)
    (op : Pair a b z) : Tree (i+j) z

def Scale8 (z out : Nat) : Prop :=
  ∀ k : Nat, k ≤ 16777216 → z ≤ 8*k*U → out ≤ k*U

theorem tree_cap {n z : Nat} (h : Tree n z) (hn : n ≤ 64) : z ≤ 524*n*U := by
  induction h with
  | leaf x r g t z hx hr hg normalize weight =>
    have hx' : x ≤ 197*2^139 := by unfold U at hx; omega
    have hg' : g ≤ 85*2^144 := by unfold U at hg; omega
    have ht := normalize 197 0 (by decide) (by decide)
      (Nat.le_trans (Nat.mul_le_mul hx' hr) (by decide))
    rw [show 524*1 = 131*2^2 by decide]
    exact weight 131 2 (by decide) (by decide)
      (Nat.le_trans (Nat.mul_le_mul ht hg') (by decide))
  | @join i j a b z left right op ihl ihr =>
    apply op (524*(i+j)) (by omega)
    rw [Nat.mul_add, Nat.add_mul]
    exact Nat.add_le_add (ihl (by omega)) (ihr (by omega))

theorem entry_range {z out : Nat} (tree : Tree 64 z) (scale : Scale8 z out) :
    out ≤ 4192*U ∧ out < 65504*U := by
  have subtotal := tree_cap tree (by decide)
  rw [show 524*64 = 8*4192 by decide] at subtotal
  have bound := scale 4192 (by decide) subtotal
  exact ⟨bound, Nat.lt_of_le_of_lt bound (by decide)⟩

theorem witness : Tree 64 (64*U) ∧ Scale8 (64*U) (8*U) := by
  have norm : Product (2^146) (8*U) U := by
    intro m s hm hs h
    apply Nat.le_of_mul_le_mul_right _ (show 0 < U by decide)
    exact h
  have gain : Product U U U := by
    intro m s hm hs h
    exact Nat.le_of_mul_le_mul_right h (show 0 < U by decide)
  have one : Tree 1 U :=
    Tree.leaf _ _ _ _ _ (by decide) (by decide) (by decide) norm gain
  have twice {n z : Nat} (h : Tree n z) : Tree (n+n) (z+z) :=
    Tree.join h h (fun _ _ le => le)
  constructor
  · exact twice (twice (twice (twice (twice (twice one)))))
  · intro k hk h
    rw [Nat.mul_assoc] at h
    apply Nat.le_of_mul_le_mul_left _ (show 0 < 8 by decide)
    rw [← Nat.mul_assoc, show 8*8 = 64 by decide]
    exact h

#print axioms tree_cap
#print axioms entry_range
#print axioms witness
