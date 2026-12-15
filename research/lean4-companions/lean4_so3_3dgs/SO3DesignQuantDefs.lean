/-
  SO3DesignQuantDefs.lean
  =======================
  Shared Pure-`Init` Lean 4.36 definitions imported by both the frozen specification
  (`SO3DesignQuantSpec.lean`) and the full proof module (`SO3DesignQuantProofs.lean`).

  Keeping all specification definitions in a single compiled module guarantees at the
  Lean kernel level that `SO3DesignQuantSpec` and `SO3DesignQuantProofs` refer to the
  exact same predicates, lattice automorphisms, spherical-harmonic polynomials, and
  moment forms (`fs-alr2`).

  ZERO external dependencies (pure Lean 4.36 `Init` + built-in `Lean.Grind`),
  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
-/

open Lean.Grind

namespace SO3DesignQuant

/-! ### Part 1: Finite Sums and Polynomial Norms -/

/-- Exact finite sum `∑_{i : Fin d} f i` in any additive monoid (pure `Init`). -/
def finSum {α : Type} [Add α] [OfNat α 0] : {d : Nat} → (Fin d → α) → α
  | 0, _ => 0
  | d + 1, f => finSum (fun i : Fin d => f i.castSucc) + f ⟨d, Nat.lt_succ_self d⟩

section FieldDefs
variable {K : Type} [Field K]

/-- Natural-number cast into any `Lean.Grind.Field K`. -/
def natK {K : Type} [Field K] (n : Nat) : K :=
  @NatCast.natCast K Semiring.natCast n

/-- Norm-squared, 4th-power sum, and 6th-power sum of a vector `u : Fin d → K`. -/
def normSq {d : Nat} (u : Fin d → K) : K := finSum (fun i => (u i) ^ 2)
def sumPow4 {d : Nat} (u : Fin d → K) : K := finSum (fun i => (u i) ^ 4)
def sumPow6 {d : Nat} (u : Fin d → K) : K := finSum (fun i => (u i) ^ 6)

/-! ### Part 2: Symmetric Moment Tensor Forms & Group-Invariance Predicates -/

/-- Directional 2nd, 4th, and 6th moment forms associated to symmetric tensors `T2`, `T4`, `T6`. -/
def moment2 {d : Nat} (T : Fin d → Fin d → K) (u : Fin d → K) : K :=
  finSum (fun i => finSum (fun j => T i j * u i * u j))

def moment4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) : K :=
  finSum (fun i => finSum (fun j => finSum (fun k => finSum (fun l =>
    T i j k l * u i * u j * u k * u l))))

def moment6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) : K :=
  finSum (fun i1 => finSum (fun i2 => finSum (fun i3 =>
    finSum (fun i4 => finSum (fun i5 => finSum (fun i6 =>
      T i1 i2 i3 i4 i5 i6 * u i1 * u i2 * u i3 * u i4 * u i5 * u i6))))))

/-- Total symmetry predicates for 2-, 4-, and 6-tensors. -/
def Sym2 {d : Nat} (T : Fin d → Fin d → K) : Prop :=
  ∀ i j, T i j = T j i

def Sym4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ i j k l, T i j k l = T j i k l) ∧
  (∀ i j k l, T i j k l = T i k j l) ∧
  (∀ i j k l, T i j k l = T i j l k)

def Sym6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ a b c e f g, T a b c e f g = T b a c e f g) ∧
  (∀ a b c e f g, T a b c e f g = T a c b e f g) ∧
  (∀ a b c e f g, T a b c e f g = T a b e c f g) ∧
  (∀ a b c e f g, T a b c e f g = T a b c f e g) ∧
  (∀ a b c e f g, T a b c e f g = T a b c e g f)

/-- Even-multiplicity support conditions. -/
def EvenMult2 {d : Nat} (T : Fin d → Fin d → K) : Prop :=
  ∀ i j, i ≠ j → T i j = 0

def EvenMult4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  ∀ i j k l,
    (¬ ((i = j ∧ k = l) ∨ (i = k ∧ j = l) ∨ (i = l ∧ j = k))) → T i j k l = 0

def hasOddMult6 {d : Nat} (i1 i2 i3 i4 i5 i6 : Fin d) : Prop :=
  ∃ a : Fin d,
    ((if i1 = a then 1 else 0) + (if i2 = a then 1 else 0) + (if i3 = a then 1 else 0) +
     (if i4 = a then 1 else 0) + (if i5 = a then 1 else 0) + (if i6 = a then 1 else 0)) % 2 = 1

def EvenMult6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  ∀ i1 i2 i3 i4 i5 i6, hasOddMult6 i1 i2 i3 i4 i5 i6 → T i1 i2 i3 i4 i5 i6 = 0

/-- 1-, 2-, and 3-transitive coordinate invariance on even-multiplicity index patterns. -/
def Trans1On2 {d : Nat} (T : Fin d → Fin d → K) : Prop :=
  ∀ i j, T i i = T j j

def Trans2On4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ i j, T i i i i = T j j j j) ∧
  (∀ i j i' j', i ≠ j → i' ≠ j' → T i i j j = T i' i' j' j')

def Trans3On6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ i j, T i i i i i i = T j j j j j j) ∧
  (∀ i j i' j', i ≠ j → i' ≠ j' → T i i i i j j = T i' i' i' i' j' j') ∧
  (∀ i j k i' j' k', i ≠ j → i ≠ k → j ≠ k → i' ≠ j' → i' ≠ k' → j' ≠ k' →
    T i i j j k k = T i' i' j' j' k' k')

def signVal (b : Bool) : K := if b then (-1 : K) else 1

/-! ### Part 3: Concrete Lattice Membership Predicates & Automorphisms (`D_4`, `E_8`, `BW_16`) -/

/-- Explicit Hadamard automorphism `H_4 / 2 ∈ Aut(D_4) = W(F_4)`. -/
def H4 (u : Fin 4 → K) : Fin 4 → K
  | ⟨0, _⟩ => (u 0 + u 1 + u 2 + u 3) / 2
  | ⟨1, _⟩ => (u 0 - u 1 + u 2 - u 3) / 2
  | ⟨2, _⟩ => (u 0 + u 1 - u 2 - u 3) / 2
  | ⟨3, _⟩ => (u 0 - u 1 - u 2 + u 3) / 2

/-- Exact integer membership predicate for `2*D_4`: all coordinates even and sum ≡ 0 (mod 4). -/
def In2D4 (w : Fin 4 → Int) : Prop :=
  (∀ i : Fin 4, w i % 2 = 0) ∧ (w 0 + w 1 + w 2 + w 3) % 4 = 0

/-- Exact integer action of `H_4 / 2` on `2*D_4`. -/
def H4Int (w : Fin 4 → Int) : Fin 4 → Int
  | ⟨0, _⟩ => (w 0 + w 1 + w 2 + w 3) / 2
  | ⟨1, _⟩ => (w 0 - w 1 + w 2 - w 3) / 2
  | ⟨2, _⟩ => (w 0 + w 1 - w 2 - w 3) / 2
  | ⟨3, _⟩ => (w 0 - w 1 - w 2 + w 3) / 2

/-- `W(F_4)`-invariant degree-6 non-isotropic polynomial `I6_F4` on `R^4`. -/
def I6_F4 (u : Fin 4 → K) : K := 4 * sumPow6 u - 5 * normSq u * sumPow4 u

/-- Explicit block-Hadamard automorphism `Q_{E8} = diag(H_4/2, H_4/2) ∈ W(E_8)`. -/
def QE8 (u : Fin 8 → K) : Fin 8 → K
  | ⟨0, _⟩ => (u 0 + u 1 + u 2 + u 3) / 2
  | ⟨1, _⟩ => (u 0 - u 1 + u 2 - u 3) / 2
  | ⟨2, _⟩ => (u 0 + u 1 - u 2 - u 3) / 2
  | ⟨3, _⟩ => (u 0 - u 1 - u 2 + u 3) / 2
  | ⟨4, _⟩ => (u 4 + u 5 + u 6 + u 7) / 2
  | ⟨5, _⟩ => (u 4 - u 5 + u 6 - u 7) / 2
  | ⟨6, _⟩ => (u 4 + u 5 - u 6 - u 7) / 2
  | ⟨7, _⟩ => (u 4 - u 5 - u 6 + u 7) / 2

/-- Exact membership predicate for `2*E_8`: all coords share parity mod 2 and sum ≡ 0 (mod 4). -/
def In2E8 (w : Fin 8 → Int) : Prop :=
  (∀ i : Fin 8, w i % 2 = w 0 % 2) ∧
  (w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7) % 4 = 0

/-- Exact integer action of `Q_{E8}` on `2*E_8`. -/
def QE8Int (w : Fin 8 → Int) : Fin 8 → Int
  | ⟨0, _⟩ => (w 0 + w 1 + w 2 + w 3) / 2
  | ⟨1, _⟩ => (w 0 - w 1 + w 2 - w 3) / 2
  | ⟨2, _⟩ => (w 0 + w 1 - w 2 - w 3) / 2
  | ⟨3, _⟩ => (w 0 - w 1 - w 2 + w 3) / 2
  | ⟨4, _⟩ => (w 4 + w 5 + w 6 + w 7) / 2
  | ⟨5, _⟩ => (w 4 - w 5 + w 6 - w 7) / 2
  | ⟨6, _⟩ => (w 4 + w 5 - w 6 - w 7) / 2
  | ⟨7, _⟩ => (w 4 - w 5 - w 6 + w 7) / 2

/-- Bitwise 4-bit popcount parity used by the Walsh-Hadamard matrix `H_{16} / 4`. -/
def popParity4 (x : Nat) : Bool :=
  xor (xor ((x &&& 1) == 1) (((x >>> 1) &&& 1) == 1))
      (xor (((x >>> 2) &&& 1) == 1) (((x >>> 3) &&& 1) == 1))

/-- Explicit Walsh-Hadamard automorphism `H_{16} / 4 ∈ Aut(BW_{16})`. -/
def H16 (u : Fin 16 → K) (i : Fin 16) : K :=
  (finSum (fun j : Fin 16 => (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) * u j)) / 4

/-- Exact Reed-Muller `RM(1, 4)` codeword evaluator (`32` affine linear Boolean functions on `F_2^4`). -/
def rm1Eval (b0 a0 a1 a2 a3 : Bool) (i : Fin 16) : Int :=
  if xor b0 (xor (a0 && ((i.val &&& 1) == 1))
      (xor (a1 && (((i.val >>> 1) &&& 1) == 1))
        (xor (a2 && (((i.val >>> 2) &&& 1) == 1))
             (a3 && (((i.val >>> 3) &&& 1) == 1))))) then 1 else 0

/-- Exact membership predicate for `sqrt(2) * BW_16 ⊂ Z^16`:
    `w mod 2 ∈ RM(1, 4)` and `∑_i w_i ≡ 0 (mod 4)`. -/
def InSqrt2BW16 (w : Fin 16 → Int) : Prop :=
  (∃ b0 a0 a1 a2 a3 : Bool, ∀ i : Fin 16, w i % 2 = rm1Eval b0 a0 a1 a2 a3 i) ∧
  (finSum w) % 4 = 0

/-- Sign entry `(-1)^{popcount(i & j)}` of the Walsh-Hadamard matrix `H_{16}`. -/
def h16SignInt (i j : Fin 16) : Int :=
  if popParity4 (i.val &&& j.val) then -1 else 1

/-- Exact integer action of `H_{16} / 4` on `sqrt(2) * BW_16`. -/
def H16Int (w : Fin 16 → Int) (i : Fin 16) : Int :=
  (finSum (fun j : Fin 16 => h16SignInt i j * w j)) / 4

/-- Dual Reed-Muller code `RM(2, 4) = RM(1, 4)⊥`: sign masks orthogonal mod 2 to all 32 `RM(1,4)` words. -/
def InRM2 (s : Fin 16 → Bool) : Prop :=
  ∀ b0 a0 a1 a2 a3 : Bool,
    (finSum (fun i : Fin 16 => (if s i then (1 : Int) else 0) * rm1Eval b0 a0 a1 a2 a3 i)) % 2 = 0

/-- Explicit weight-4 affine 2-flat in `F_2^4`: `{a, a⊕u, a⊕v, a⊕u⊕v}` (`u ≠ 0, v ≠ 0, u ≠ v`). -/
def twoFlatRM2 (a u v : Fin 16) (i : Fin 16) : Bool :=
  (i.val == a.val) || (i.val == (a.val ^^^ u.val)) ||
  (i.val == (a.val ^^^ v.val)) || (i.val == (a.val ^^^ u.val ^^^ v.val))

/-- Pairwise sign-flip mask `{a, b}` in `Fin d`. -/
def flipPair {d : Nat} (a b : Fin d) : Fin d → Bool :=
  fun i => decide (i = a ∨ i = b)

theorem nat_xor_lt16 {x y : Nat} (hx : x < 16) (hy : y < 16) : (x ^^^ y) < 16 := by
  have h : ∀ p q : Fin 16, (p.val ^^^ q.val) < 16 := by decide
  exact h ⟨x, hx⟩ ⟨y, hy⟩

/-- Elementary generators of `GA(4, 2)` on `F_2^4 ≅ Fin 16`: translations `x ↦ x ⊕ t` and bit-shears. -/
def gaTrans (t x : Fin 16) : Fin 16 := ⟨x.val ^^^ t.val, nat_xor_lt16 x.isLt t.isLt⟩

private theorem gaShear_lt16 (p q : Fin 4) (x : Fin 16) :
    (x.val ^^^ (if ((x.val >>> q.val) &&& 1) == 1 then (1 <<< p.val) else 0)) < 16 := by
  revert p q x; decide

def gaShear (p q : Fin 4) (x : Fin 16) : Fin 16 :=
  ⟨x.val ^^^ (if ((x.val >>> q.val) &&& 1) == 1 then (1 <<< p.val) else 0), gaShear_lt16 p q x⟩

inductive GA42Gen where
  | trans (t : Fin 16)
  | shear (p q : Fin 4) (hpq : p ≠ q)
  deriving DecidableEq

def ga42GenApply : GA42Gen → Fin 16 → Fin 16
  | .trans t, x => gaTrans t x
  | .shear p q _, x => gaShear p q x

def ga42Apply : List GA42Gen → Fin 16 → Fin 16
  | [], x => x
  | g :: gs, x => ga42Apply gs (ga42GenApply g x)

/-! ### Part 4: Exact `USQ` (`Z^d`) Moment Polynomials -/

/-- Exact closed-form directional L^2, L^4, L^6 moments of `Unif([-1/2, 1/2]^d)` (`USQ` / `Z^d`). -/
def usqM2 {d : Nat} (u : Fin d → K) : K := normSq u / 12
def usqM4 {d : Nat} (u : Fin d → K) : K := (normSq u) ^ 2 / 48 - sumPow4 u / 120
def usqM6 {d : Nat} (u : Fin d → K) : K :=
  5 * (normSq u) ^ 3 / 576 - normSq u * sumPow4 u / 96 + sumPow6 u / 252

/-! ### Part 5: Real Spherical Harmonics (`l = 0..3`) & 3DGS Block Moments -/

/-- Squared real orthonormal spherical harmonics `4*pi * Y_{l,m}(x, y, z)^2` for `l = 0..3`. -/
def shSq16 (x y z : K) (i : Fin 16) : K :=
  match i.val with
  | 0  => 1
  | 1  => 3 * y ^ 2
  | 2  => 3 * z ^ 2
  | 3  => 3 * x ^ 2
  | 4  => 15 * x ^ 2 * y ^ 2
  | 5  => 15 * y ^ 2 * z ^ 2
  | 6  => 5 * (3 * z ^ 2 - 1) ^ 2 / 4
  | 7  => 15 * x ^ 2 * z ^ 2
  | 8  => 15 * (x ^ 2 - y ^ 2) ^ 2 / 4
  | 9  => 35 * y ^ 2 * (3 * x ^ 2 - y ^ 2) ^ 2 / 8
  | 10 => 105 * x ^ 2 * y ^ 2 * z ^ 2
  | 11 => 21 * y ^ 2 * (5 * z ^ 2 - 1) ^ 2 / 8
  | 12 => 7 * z ^ 2 * (5 * z ^ 2 - 3) ^ 2 / 4
  | 13 => 21 * x ^ 2 * (5 * z ^ 2 - 1) ^ 2 / 8
  | 14 => 105 * z ^ 2 * (x ^ 2 - y ^ 2) ^ 2 / 4
  | _  => 35 * x ^ 2 * (x ^ 2 - 3 * y ^ 2) ^ 2 / 8

def shBandNormSq0 (x y z : K) : K := shSq16 x y z 0
def shBandNormSq1 (x y z : K) : K := shSq16 x y z 1 + shSq16 x y z 2 + shSq16 x y z 3
def shBandNormSq2 (x y z : K) : K :=
  shSq16 x y z 4 + shSq16 x y z 5 + shSq16 x y z 6 + shSq16 x y z 7 + shSq16 x y z 8
def shBandNormSq3 (x y z : K) : K :=
  shSq16 x y z 9 + shSq16 x y z 10 + shSq16 x y z 11 + shSq16 x y z 12 +
  shSq16 x y z 13 + shSq16 x y z 14 + shSq16 x y z 15

def weightedNormSq16 (s0 s1 s2 s3 x y z : K) : K :=
  s0 ^ 2 * shBandNormSq0 x y z + s1 ^ 2 * shBandNormSq1 x y z +
  s2 ^ 2 * shBandNormSq2 x y z + s3 ^ 2 * shBandNormSq3 x y z

def alignedE8NormSqA (s0 s3 x y z : K) : K :=
  s0 ^ 2 * shBandNormSq0 x y z + s3 ^ 2 * shBandNormSq3 x y z

def alignedE8NormSqB (s1 s2 x y z : K) : K :=
  s1 ^ 2 * shBandNormSq1 x y z + s2 ^ 2 * shBandNormSq2 x y z

def naiveE8NormSqLo (s0 s1 s2 x y z : K) : K :=
  s0 ^ 2 * shBandNormSq0 x y z + s1 ^ 2 * shBandNormSq1 x y z +
  s2 ^ 2 * (shSq16 x y z 4 + shSq16 x y z 5 + shSq16 x y z 6 + shSq16 x y z 7)

def naiveE8NormSqHi (s2 s3 x y z : K) : K :=
  s2 ^ 2 * shSq16 x y z 8 + s3 ^ 2 * shBandNormSq3 x y z

def twoBlockM2 (m2 rA rB : K) : K := m2 * (rA + rB)
def twoBlockM4 (m2 m4 rA rB : K) : K := m4 * (rA ^ 2 + rB ^ 2) + 6 * m2 ^ 2 * rA * rB
def twoBlockM6 (m2 m4 m6 rA rB : K) : K :=
  m6 * (rA ^ 3 + rB ^ 3) + 15 * m4 * m2 * (rA ^ 2 * rB + rA * rB ^ 2)

def shSumPow4_16 (x y z : K) : K :=
  finSum (fun i : Fin 16 => (shSq16 x y z i) ^ 2)

/-! ### Part 6: `O(3)_color × SO(3)_view` Matrix Operators & `E_8` 240-Root Shell -/

/-- Matrix multiplication of a `3 × 3` color transform `U` on the left of a `3 × d` SH block `C`. -/
def matColorMul {d : Nat} (U : Fin 3 → Fin 3 → K) (C : Fin 3 → Fin d → K) : Fin 3 → Fin d → K :=
  fun c k => finSum (fun c' : Fin 3 => U c c' * C c' k)

/-- Right action of an orthogonal view-rotation matrix `D` (`C ↦ C D^T`) on a `3 × d` SH block `C`. -/
def matViewMulT {d : Nat} (C : Fin 3 → Fin d → K) (D : Fin d → Fin d → K) : Fin 3 → Fin d → K :=
  fun c j => finSum (fun k : Fin d => C c k * D j k)

/-- `3 × 3` channel covariance matrix `C C^T` of a `3 × d` SH AC block. -/
def colorCov3 {d : Nat} (C : Fin 3 → Fin d → K) : Fin 3 → Fin 3 → K :=
  fun c1 c2 => finSum (fun k : Fin d => C c1 k * C c2 k)

/-- Frobenius norm squared `‖C‖_F^2 = ∑_{c,k} C_{c,k}^2`. -/
def frobNormSq3 {d : Nat} (C : Fin 3 → Fin d → K) : K :=
  finSum (fun c : Fin 3 => finSum (fun k : Fin d => (C c k) ^ 2))

/-- Orthogonality predicate `M^T M = I` (`∑_r M_{r,i} M_{r,j} = δ_{ij}`). -/
def IsOrthMat {n : Nat} (M : Fin n → Fin n → K) : Prop :=
  ∀ i j : Fin n, finSum (fun r : Fin n => M r i * M r j) = if i = j then 1 else 0

/-- Standard `YCoCg` matrix (`[[1/4, 1/2, 1/4], [1/2, 0, -1/2], [-1/4, 1/2, -1/4]]`). -/
def matYCoCg : Fin 3 → Fin 3 → K
  | ⟨0, _⟩, ⟨0, _⟩ => 1 / 4 | ⟨0, _⟩, ⟨1, _⟩ => 1 / 2 | ⟨0, _⟩, ⟨2, _⟩ => 1 / 4
  | ⟨1, _⟩, ⟨0, _⟩ => 1 / 2 | ⟨1, _⟩, ⟨1, _⟩ => 0     | ⟨1, _⟩, ⟨2, _⟩ => -(1 / 2)
  | ⟨2, _⟩, ⟨0, _⟩ => -(1 / 4) | ⟨2, _⟩, ⟨1, _⟩ => 1 / 2 | ⟨2, _⟩, ⟨2, _⟩ => -(1 / 4)

/-- Family-A (112 roots `(±1, ±1, 0^6)`) exact `p`-th directional moment sum. -/
def e8ShellASum (p : Nat) (u : Fin 8 → K) : K :=
  finSum (fun i : Fin 8 => finSum (fun j : Fin 8 =>
    if i.val < j.val then
      (u i + u j) ^ p + (u i - u j) ^ p + (-u i + u j) ^ p + (-u i - u j) ^ p
    else 0))

/-- Recursive sum over the full `2^d` sign hypercube `s ∈ {±1}^d`. -/
def hypercubeSum : (d : Nat) → ((Fin d → Bool) → K) → K
  | 0, f => f (fun i => Fin.elim0 i)
  | d + 1, f =>
    hypercubeSum d (fun s => f (fun i => if h : i.val < d then s ⟨i.val, h⟩ else false)) +
    hypercubeSum d (fun s => f (fun i => if h : i.val < d then s ⟨i.val, h⟩ else true))

/-- Signed inner product `∑_{i : Fin d} signVal(s i) * u i`. -/
def signedDot {d : Nat} (s : Fin d → Bool) (u : Fin d → K) : K :=
  finSum (fun i : Fin d => signVal (s i) * u i)

/-- Parity sign `∏_{i : Fin d} signVal(s i) ∈ {+1, -1}`. -/
def signProd : {d : Nat} → (Fin d → Bool) → K
  | 0, _ => 1
  | d + 1, s => signProd (fun i : Fin d => s i.castSucc) * signVal (s ⟨d, Nat.lt_succ_self d⟩)

/-- Family-B (128 roots `(±1/2)^8` with even number of minuses) exact `p`-th directional moment sum. -/
def e8ShellBSum (p : Nat) (u : Fin 8 → K) : K :=
  hypercubeSum 7 (fun s =>
    ((signedDot s (fun i : Fin 7 => u i.castSucc) + signProd s * u ⟨7, by omega⟩) / 2) ^ p)

/-- Total 240-root `E_8` first-shell `p`-th directional moment sum (`112` Family A + `128` Family B). -/
def e8Shell240Sum (p : Nat) (u : Fin 8 → K) : K :=
  e8ShellASum p u + e8ShellBSum p u

end FieldDefs

end SO3DesignQuant
