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

theorem entry_range {z out : Nat} (tree : Tree 64 z) (scale : Scale8 z out) :
    out ≤ 4192*U ∧ out < 65504*U := by
