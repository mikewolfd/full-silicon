import ExactPrelude

/-!
# QuantGeometryCoreDefs
Pure-`Init` definitions (ZERO Mathlib) for Quantization Geometry (`quant_geometry`; `U1.2(1,2)` backs Paper #10 Thm. 2):
  - `U1.2(1,2)`: Finite-box `BW16 = RM(1,4) + 2 D_16`, `GF(32)` dual `eBCH[32,21,6]^⊥`
    MacWilliams weight enumerator & `L_5` mod-8 parity / corrected `R2` `norm^2=32` shell
    (`2,432,448`), and corrected `R3` 5-bit quotient `16Z^8 / 16φ_8(D_8) ≅ Z^8 / φ_8(D_8)`
    single-flip Voronoi decoder.
  - `U2.1`: Distribution-free `(α, ν²)` 3-scale trichotomy, `RMSNorm` selective-exemption
    gain iff, guarded `R4` 2-layer optimal scale & `2×2` anisotropic counterexample.
  - `U2.3(2,3)`: Softmax gauge-quotient `W^⊥`, Frobenius-proportional distortion (`R6`) +
    fixed-grid counterexample, and recovered `L1` Router-Alignment Inversion threshold.
  - `U3.1`: Anisotropic `Σ_⊥` `δ_rad` cancellation, SOAR spilling, RaBitQ `s_unb`
    crossover, and recovered `L6` distribution-free Jensen-ReLU bound.
  - `U6.2`: Full-vocab `EAR` 1-Lipschitzness, 3-way `EAR@K` truncation taxonomy,
    explicit renormalized violation witness (`> 0.40`), and conjunctive boilerplate
    sequence-pass inversion family.
-/

open ExactPrelude

/-! ### Group 1 (`U1.2` Parts 1 & 2): `BW16`, `L_5` Mod-8 / MacWilliams & `16Z^8/16φ_8(D_8)` -/

/-- Exact natural-number sum over `Fin n`. -/
def sumFinNat : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFinNat (fun i => f i.succ)

/-- `j`-th binary coordinate bit (`0 ≤ j < 4`) of an index `i : Fin 16`. -/
def bit4 (i : Fin 16) (j : Fin 4) : Bool :=
  (i.val / (2 ^ j.val)) % 2 == 1

/-- Bitwise XOR addition on `F_2^4 ≅ Fin 16`. -/
def xor4 (a b : Fin 16) : Fin 16 :=
  ⟨(a.val ^^^ b.val) % 16, Nat.mod_lt _ (by decide)⟩

/-- `F_2`-linear map `i ↦ M · i` on `F_2^4 ≅ Fin 16`, where `M : Fin 4 → Fin 16` gives the 4 columns. -/
def matVecF2 (M : Fin 4 → Fin 16) (i : Fin 16) : Fin 16 :=
  let v0 := if bit4 i 0 then (M 0).val else 0
  let v1 := if bit4 i 1 then (M 1).val else 0
  let v2 := if bit4 i 2 then (M 2).val else 0
  let v3 := if bit4 i 3 then (M 3).val else 0
  ⟨(v0 ^^^ v1 ^^^ v2 ^^^ v3) % 16, Nat.mod_lt _ (by decide)⟩

/-- Membership in 1D `F_2`-span `{0, m0}` inside `F_2^4`. -/
def inSpan1 (m0 x : Fin 16) : Bool :=
  x == ⟨0, by decide⟩ || x == m0

/-- Membership in 2D `F_2`-span `span(m0, m1)` inside `F_2^4`. -/
def inSpan2 (m0 m1 x : Fin 16) : Bool :=
  inSpan1 m0 x || inSpan1 m0 (xor4 x m1)

/-- Membership in 3D `F_2`-span `span(m0, m1, m2)` inside `F_2^4`. -/
def inSpan3 (m0 m1 m2 x : Fin 16) : Bool :=
  inSpan2 m0 m1 x || inSpan2 m0 m1 (xor4 x m2)

/-- Boolean linear-independence test for 4 columns `(m0, m1, m2, m3)` in `F_2^4` (`GL(4, 2)`). -/
def isGL42B (m0 m1 m2 m3 : Fin 16) : Bool :=
  !(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1) && !(inSpan2 m0 m1 m2) && !(inSpan3 m0 m1 m2 m3)

/-- `M ∈ GL(4, 2)`: its 4 columns are `F_2`-linearly independent in `F_2^4`. -/
def isGL42 (M : Fin 4 → Fin 16) : Prop :=
  isGL42B (M 0) (M 1) (M 2) (M 3) = true

/-- Exact cardinality of `GL(4, 2)` defined as the indicator sum over all `(m0, m1, m2, m3) ∈ (F_2^4)^4`. -/
def gl42Count : Nat :=
  sumFinNat (fun m0 : Fin 16 =>
    sumFinNat (fun m1 : Fin 16 =>
      sumFinNat (fun m2 : Fin 16 =>
        sumFinNat (fun m3 : Fin 16 => if isGL42B m0 m1 m2 m3 then 1 else 0))))

/-- Exact cardinality of `AGL(4, 2) = GL(4, 2) ⋉ F_2^4` (linear `[0..7]^16`-preserving symmetries). -/
def agl42Count : Nat :=
  sumFinNat (fun _t : Fin 16 => gl42Count)

/-- Exact cardinality of affine `[0..7]^16`-preserving subgroup `AGL(4, 2) ⋉ RM(1, 4)`. -/
def affineBW16BoxCount : Nat :=
  sumFinNat (fun _a : Fin 32 => agl42Count)

/-- Affine coordinate map `π_{M,t}(i) = M · i ⊕ t` on `F_2^4 ≅ Fin 16` (`AGL(4, 2)` when `isGL42 M`). -/
def aglPerm (M : Fin 4 → Fin 16) (t i : Fin 16) : Fin 16 :=
  xor4 (matVecF2 M i) t

/-- Affine `[0..7]^16` box reflection `x_i ↦ 7 - x_i` on support of `c : Fin 16 → Bool`. -/
def bw16BoxReflect (c : Fin 16 → Bool) (x : Fin 16 → Nat) (i : Fin 16) : Nat :=
  if c i then 7 - x i else x i

/-- Full affine `[0..7]^16` symmetry action `T_{M,t,c}(x)_i = bw16BoxReflect c (x ∘ π_{M,t}) i`. -/
def bw16BoxAffineAct (M : Fin 4 → Fin 16) (t : Fin 16) (c : Fin 16 → Bool)
    (x : Fin 16 → Nat) (i : Fin 16) : Nat :=
  bw16BoxReflect c (fun j => x (aglPerm M t j)) i

/-- Explicit affine Boolean function codeword in first-order Reed–Muller `RM(1, 4)`. -/
def rm14Codeword (a : Fin 5 → Bool) (i : Fin 16) : Bool :=
  xor (a 0)
    (xor (a 1 && bit4 i 0)
      (xor (a 2 && bit4 i 1)
        (xor (a 3 && bit4 i 2) (a 4 && bit4 i 3))))

/-- Membership predicate `c ∈ RM(1, 4)`. -/
def inRM14 (c : Fin 16 → Bool) : Prop :=
  ∃ a : Fin 5 → Bool, ∀ i : Fin 16, c i = rm14Codeword a i

/-- Boolean Hamming weight on `Fin n`. -/
def boolWt : {n : Nat} → (Fin n → Bool) → Nat
  | 0, _ => 0
  | _ + 1, f => (if f 0 then 1 else 0) + boolWt (fun i => f i.succ)

/-- Binary even-weight code `D_16 mod 2`. -/
def inD16Bin (b : Fin 16 → Bool) : Prop :=
  boolWt b % 2 = 0

/-- Explicit bijection encoder `(Fin 15 → Bool) → {b : Fin 16 → Bool // inD16Bin b}`. -/
def d16Encode (u : Fin 15 → Bool) (i : Fin 16) : Bool :=
  if h : i.val < 15 then u ⟨i.val, h⟩ else (boolWt u % 2 == 1)

/-- Inverse decoder `{b : Fin 16 → Bool // inD16Bin b} → (Fin 15 → Bool)`. -/
def d16Decode (b : Fin 16 → Bool) (i : Fin 15) : Bool :=
  b ⟨i.val, by omega⟩

/-- Bit-to-`Nat` conversion (`false ↦ 0, true ↦ 1`). -/
def b2n (b : Bool) : Nat := if b then 1 else 0

/-- 4-bit unsigned word `x_i = c0_i + 2 b1_i + 4 b2_i + 8 b3_i ∈ [0..15]`. -/
def r4Word (c0 b1 b2 b3 : Fin 16 → Bool) (i : Fin 16) : Nat :=
  b2n (c0 i) + 2 * b2n (b1 i) + 4 * b2n (b2 i) + 8 * b2n (b3 i)

/-- Membership of a 16D nonnegative integer vector in `BW16 = RM(1,4) + 2 D_16`. -/
def inBW16Nat (x : Fin 16 → Nat) : Prop :=
  inRM14 (fun i => x i % 2 == 1) ∧ inD16Bin (fun i => (x i / 2) % 2 == 1)

/-- Multiplication in `GF(32) = F_2[t] / (t^5 + t^2 + 1)` represented on `Fin 32`. -/
def gf32MulNat (a b : Nat) : Nat :=
  let raw :=
    (if (b / 1) % 2 = 1 then a else 0) ^^^
    (if (b / 2) % 2 = 1 then a * 2 else 0) ^^^
    (if (b / 4) % 2 = 1 then a * 4 else 0) ^^^
    (if (b / 8) % 2 = 1 then a * 8 else 0) ^^^
    (if (b / 16) % 2 = 1 then a * 16 else 0)
  let r8 := if (raw / 256) % 2 = 1 then raw ^^^ (37 * 8) else raw
  let r7 := if (r8 / 128) % 2 = 1 then r8 ^^^ (37 * 4) else r8
  let r6 := if (r7 / 64) % 2 = 1 then r7 ^^^ (37 * 2) else r7
  let r5 := if (r6 / 32) % 2 = 1 then r6 ^^^ 37 else r6
  r5

/-- Addition (XOR) in `GF(32)` represented on `Fin 32`. -/
def gf32Xor (a b : Fin 32) : Fin 32 :=
  ⟨(a.val ^^^ b.val) % 32, Nat.mod_lt _ (by decide)⟩

def gf32Mul (a b : Fin 32) : Fin 32 :=
  ⟨gf32MulNat a.val b.val % 32, Nat.mod_lt _ (by decide)⟩

def gf32Pow (a : Fin 32) : Nat → Fin 32
  | 0 => ⟨1, by decide⟩
  | n + 1 => gf32Mul a (gf32Pow a n)

/-- Absolute trace `Tr_{GF(32)/F_2}(a) = a + a^2 + a^4 + a^8 + a^16`. -/
def gf32Trace (a : Fin 32) : Bool :=
  let a2 := gf32Mul a a
  let a4 := gf32Mul a2 a2
  let a8 := gf32Mul a4 a4
  let a16 := gf32Mul a8 a8
  ((a.val ^^^ a2.val ^^^ a4.val ^^^ a8.val ^^^ a16.val) % 2) == 1

/-- Codeword of the `[32, 11, 12]` Gold-`x^3` dual code `eBCH[32,21,6]^⊥` indexed by `(β, γ, c)`. -/
def dualEBCHCodeword (β γ : Fin 32) (c : Bool) (x : Fin 32) : Bool :=
  xor (gf32Trace ⟨((gf32Mul β (gf32Pow x 3)).val ^^^ (gf32Mul γ x).val) % 32,
    Nat.mod_lt _ (by decide)⟩) c

/-- Hamming weight of the dual codeword `(β, γ, c)`. -/
def dualEBCHWt (β γ : Fin 32) (c : Bool) : Nat :=
  boolWt (dualEBCHCodeword β γ c)

/-- Count of `γ : Fin 32` (with fixed `β, c`) whose dual codeword has weight `w`. -/
def countDualWtForBetaC (β : Fin 32) (c : Bool) (w : Nat) : Nat :=
  let rec go : Nat → Nat
    | 0 => 0
    | k + 1 =>
      (if h : k < 32 then (if dualEBCHWt β ⟨k, h⟩ c = w then 1 else 0) else 0) + go k
  go 32

/-- Exact binomial coefficient `Nat.choose` helper (self-contained Pure-`Init`). -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

/-- Exact signed Krawtchouk polynomial `K_k(j; n) = ∑_{r=0}^k (-1)^r C(j, r) C(n - j, k - r)`. -/
def krawtchouk (k j n : Nat) : Int :=
  let rec go : Nat → Int
    | 0 => (binom (n - j) k : Int)
    | r + 1 =>
      let sign : Int := if (r + 1) % 2 = 0 then 1 else -1
      let term : Int := sign * (binom j (r + 1) : Int) * (binom (n - j) (k - (r + 1)) : Int)
      term + go r
  go k

/-- MacWilliams weight-`k` numerator for `eBCH[32,21,6]` from its `[32,11,12]` dual spectrum
    `(B_0, B_12, B_16, B_20, B_32) = (1, 496, 1054, 496, 1)`. -/
def macWilliamsEBCHNum (k : Nat) : Int :=
  1 * krawtchouk k 0 32 +
  496 * krawtchouk k 12 32 +
  1054 * krawtchouk k 16 32 +
  496 * krawtchouk k 20 32 +
  1 * krawtchouk k 32 32

/-- Prepend a Boolean head bit `b0` onto `g : Fin n → Bool`. -/
def boolCons {n : Nat} (b0 : Bool) (g : Fin n → Bool) : Fin (n + 1) → Bool
  | ⟨0, _⟩ => b0
  | ⟨m + 1, h⟩ => g ⟨m, Nat.lt_of_succ_lt_succ h⟩

/-- Binary character `χ(u, v) = (-1)^{⟨u, v⟩}` on `Fin n → Bool`. -/
def boolChar {n : Nat} (u v : Fin n → Bool) : Int :=
  if boolWt (fun i => u i && v i) % 2 = 0 then 1 else -1

/-- Exact integer sum of `f` over all binary vectors `b : Fin n → Bool` of Hamming weight `k`. -/
def sumOverWeight : (n : Nat) → (k : Nat) → ((Fin n → Bool) → Int) → Int
  | 0, 0, f => f (fun i => Fin.elim0 i)
  | 0, _ + 1, _ => 0
  | n + 1, k, f =>
    sumOverWeight n k (fun g => f (boolCons false g)) +
    match k with
    | 0 => 0
    | k' + 1 => sumOverWeight n k' (fun g => f (boolCons true g))

/-- `b : Fin 32 → Bool` belongs to `eBCH[32,21,6]` iff orthogonal to all dual codewords. -/
def inEBCH (b : Fin 32 → Bool) : Prop :=
  ∀ (β γ : Fin 32) (c : Bool),
    boolWt (fun x => b x && dualEBCHCodeword β γ c x) % 2 = 0

/-- Exact indicator count `A_k` of weight-`k` codewords in `eBCH[32,21,6]`. -/
noncomputable def ebchWeightCount (k : Nat) : Int :=
  sumOverWeight 32 k (fun b => @ite Int (inEBCH b) (Classical.propDecidable _) 1 0)

/-- Integer sum over `Fin n`. -/
def sumInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 + sumInt (fun i => f i.succ)

/-- Exact total codeword count `∑_{k=0}^{32} A_k` of `eBCH[32,21,6]`. -/
noncomputable def ebchTotalCount : Int :=
  sumInt (fun k : Fin 33 => ebchWeightCount k.val)

/-- Exact weight-`0 mod 4` codeword count `∑_{4 ∣ k} A_k` of `eBCH[32,21,6]`. -/
noncomputable def ebchMod4Count : Int :=
  sumInt (fun k : Fin 33 => if k.val % 4 = 0 then ebchWeightCount k.val else 0)

/-- Exact count of sign vectors `s : Fin k → Bool` with parity `boolWt s % 2 == target`. -/
def paritySignCount : Nat → Bool → Nat
  | 0, false => 1
  | 0, true => 0
  | k + 1, target => paritySignCount k target + paritySignCount k (!target)

/-- 11 basis generators `(β, γ, c)` of the dual code `eBCH[32,21,6]^⊥`. -/
def ebchDualBasisGen : Fin 11 → Fin 32 × Fin 32 × Bool
  | ⟨0, _⟩  => (⟨1, by decide⟩,  ⟨0, by decide⟩, false)
  | ⟨1, _⟩  => (⟨2, by decide⟩,  ⟨0, by decide⟩, false)
  | ⟨2, _⟩  => (⟨4, by decide⟩,  ⟨0, by decide⟩, false)
  | ⟨3, _⟩  => (⟨8, by decide⟩,  ⟨0, by decide⟩, false)
  | ⟨4, _⟩  => (⟨16, by decide⟩, ⟨0, by decide⟩, false)
  | ⟨5, _⟩  => (⟨0, by decide⟩,  ⟨1, by decide⟩, false)
  | ⟨6, _⟩  => (⟨0, by decide⟩,  ⟨2, by decide⟩, false)
  | ⟨7, _⟩  => (⟨0, by decide⟩,  ⟨4, by decide⟩, false)
  | ⟨8, _⟩  => (⟨0, by decide⟩,  ⟨8, by decide⟩, false)
  | ⟨9, _⟩  => (⟨0, by decide⟩,  ⟨16, by decide⟩, false)
  | ⟨10, _⟩ => (⟨0, by decide⟩,  ⟨0, by decide⟩, true)

/-- 11-bit parity-check syndrome `H b ∈ F_2^{11}` for `eBCH[32,21,6]`. -/
def ebchSyndrome (b : Fin 32 → Bool) (r : Fin 11) : Bool :=
  let g := ebchDualBasisGen r
  boolWt (fun x => b x && dualEBCHCodeword g.1 g.2.1 g.2.2 x) % 2 == 1

/-- Explicit 32-bit masks for the 11 right-inverse basis vectors of `ebchSyndrome`. -/
def ebchSyndromeBasisMask : Fin 11 → Nat
  | ⟨0, _⟩  => 854
  | ⟨1, _⟩  => 4369
  | ⟨2, _⟩  => 4654
  | ⟨3, _⟩  => 816
  | ⟨4, _⟩  => 4397
  | ⟨5, _⟩  => 69940
  | ⟨6, _⟩  => 65878
  | ⟨7, _⟩  => 4880
  | ⟨8, _⟩  => 69969
  | ⟨9, _⟩  => 349
  | ⟨10, _⟩ => 1

/-- `k`-th right-inverse basis codeword of `ebchSyndrome`. -/
def ebchSyndromeBasis (k : Fin 11) (x : Fin 32) : Bool :=
  (ebchSyndromeBasisMask k / (2 ^ x.val)) % 2 == 1

/-- Explicit linear right-inverse `F_2^{11} → F_2^{32}` of `ebchSyndrome`. -/
def ebchSyndromeLift (s : Fin 11 → Bool) (x : Fin 32) : Bool :=
  let rec go : Nat → Bool
    | 0 => false
    | k + 1 =>
      if h : k < 11 then xor (s ⟨k, h⟩ && ebchSyndromeBasis ⟨k, h⟩ x) (go k) else go k
  go 11

/-- Squared Euclidean norm of an integer vector `Fin n → Int`. -/
def normSqInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 * f 0 + normSqInt (fun i => f i.succ)

/-- Explicit coordinate map `x_i = h + 2 b_i + 4 z_i` for the 32D lattice `L_5 ⊆ Z^32`. -/
def l5Vec (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int) (i : Fin 32) : Int :=
  (if h then 1 else 0) + 2 * (if b i then 1 else 0) + 4 * z i

/-- Mod-8 parity characterization of 32D lattice `L_5 ⊆ Z^32`:
    `x = h · 1_32 + 2 b + 4 z ∈ L_5 ↔ b ∈ eBCH[32,21,6] ∧ ∑ z_i ≡ wt(b)/2 (mod 2)`. -/
def inL5 (x : Fin 32 → Int) : Prop :=
  ∃ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
    (∀ i : Fin 32, x i = l5Vec h b z i) ∧
    inEBCH b ∧
    sumInt z % 2 = ((boolWt b / 2 : Nat) : Int) % 2

/-- Stage-1 sublattice `L_1 = {h·1_{32} + 2 y}` (`[Z^{32} : L_1] = 2^{31}`). -/
def inL5Stage1 (x : Fin 32 → Int) : Prop :=
  ∀ i : Fin 31, (x i.succ - x 0) % 2 = 0

/-- Stage-1 additive coset map `Z^{32} → F_2^{31}` with kernel `inL5Stage1`. -/
def l5Stage1Bits (x : Fin 32 → Int) (i : Fin 31) : Bool :=
  (x i.succ - x 0) % 2 != 0

/-- Canonical bit vector `b(x)` extracted from `x ∈ L_1` (`x_i = h + 2 b_i + 4 z_i`). -/
def l5ExtractB (x : Fin 32 → Int) (i : Fin 32) : Bool :=
  ((x i - (x 0 % 2)) / 2) % 2 != 0

/-- Canonical `z(x)` extracted from `x ∈ L_1` (`x_i = h + 2 b_i + 4 z_i`). -/
def l5ExtractZ (x : Fin 32 → Int) (i : Fin 32) : Int :=
  (x i - (x 0 % 2) - 2 * (if l5ExtractB x i then 1 else 0)) / 4

/-- Stage-2 sublattice `L_2 = {h·1_{32} + 2 b + 4 z : b ∈ eBCH}` (`[L_1 : L_2] = 2^{11}`). -/
def inL5Stage2 (x : Fin 32 → Int) : Prop :=
  ∃ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
    (∀ i : Fin 32, x i = l5Vec h b z i) ∧ inEBCH b

/-- Stage-3 parity homomorphism `L_2 → F_2` with kernel `inL5`. -/
def l5Stage3Bit (x : Fin 32 → Int) : Bool :=
  (sumInt (l5ExtractZ x) - ((boolWt (l5ExtractB x) / 2 : Nat) : Int)) % 2 != 0

/-- 2D `√2`-similarity `φ_2(a, b) = (a - b, a + b)`. -/
def phi2 (a b : Int) : Int × Int := (a - b, a + b)

/-- Transpose `φ_2ᵀ(x, y) = (x + y, y - x)`, satisfying `φ_2ᵀ(φ_2(a, b)) = (2a, 2b)`. -/
def phi2T (x y : Int) : Int × Int := (x + y, y - x)

/-- 8D block `√2`-similarity `φ_8 = I_4 ⊗ φ_2` on `Fin 8 → Int`. -/
def phi8 (q : Fin 8 → Int) (r : Fin 8) : Int :=
  let j := r.val / 2
  have h0 : 2 * j < 8 := by omega
  have h1 : 2 * j + 1 < 8 := by omega
  let p := phi2 (q ⟨2 * j, h0⟩) (q ⟨2 * j + 1, h1⟩)
  if r.val % 2 = 0 then p.1 else p.2

/-- 8D transpose `φ_8ᵀ = I_4 ⊗ φ_2ᵀ` on `Fin 8 → Int`. -/
def phi8T (v : Fin 8 → Int) (r : Fin 8) : Int :=
  let j := r.val / 2
  have h0 : 2 * j < 8 := by omega
  have h1 : 2 * j + 1 < 8 := by omega
  let p := phi2T (v ⟨2 * j, h0⟩) (v ⟨2 * j + 1, h1⟩)
  if r.val % 2 = 0 then p.1 else p.2

/-- `D_8` even-sum lattice membership predicate. -/
def inD8 (q : Fin 8 → Int) : Prop :=
  sumInt q % 2 = 0

/-- Extract 8D block `blk ∈ Fin 4` of a 32D integer vector `x : Fin 32 → Int`. -/
def block8Of32 (x : Fin 32 → Int) (blk : Fin 4) (r : Fin 8) : Int :=
  x ⟨8 * blk.val + r.val, by omega⟩

/-- Membership in `16 Z^{32}`. -/
def in16Z32 (x : Fin 32 → Int) : Prop :=
  ∀ i : Fin 32, x i % 16 = 0

/-- Membership in `16 D_8^4 ⊆ Z^{32}`. -/
def in16D8_4 (x : Fin 32 → Int) : Prop :=
  ∃ q : Fin 32 → Int, (∀ blk : Fin 4, inD8 (block8Of32 q blk)) ∧ ∀ i : Fin 32, x i = 16 * q i

/-- Membership in `16 φ_{32}(D_8^4) ⊆ Z^{32}`. -/
def in16Phi32D8_4 (x : Fin 32 → Int) : Prop :=
  ∃ q : Fin 32 → Int, (∀ blk : Fin 4, inD8 (block8Of32 q blk)) ∧
    ∀ (blk : Fin 4) (r : Fin 8), x ⟨8 * blk.val + r.val, by omega⟩ = 16 * phi8 (block8Of32 q blk) r

/-- Membership in `φ_8(D_8)`. -/
def inPhi8D8 (v : Fin 8 → Int) : Prop :=
  ∃ q : Fin 8 → Int, inD8 q ∧ ∀ r : Fin 8, v r = phi8 q r

/-- Membership in `16 φ_8(D_8)`. -/
def in16Phi8D8 (v : Fin 8 → Int) : Prop :=
  ∃ q : Fin 8 → Int, inD8 q ∧ ∀ r : Fin 8, v r = 16 * phi8 q r

/-- Explicit 5-bit coset homomorphism `Z^8 → F_2^4 × F_2` (`32` cosets) with kernel `φ_8(D_8)`:
    4 pair-parity bits `(v_{2j} + v_{2j+1}) mod 2` and 1 global odd-index parity bit `(v_1 + v_3 + v_5 + v_7) mod 2`. -/
def phi8D8CosetBits (v : Fin 8 → Int) : (Fin 4 → Bool) × Bool :=
  let pp : Fin 4 → Bool := fun j =>
    have h0 : 2 * j.val < 8 := by omega
    have h1 : 2 * j.val + 1 < 8 := by omega
    (v ⟨2 * j.val, h0⟩ + v ⟨2 * j.val + 1, h1⟩) % 2 != 0
  let p : Bool :=
    ((v ⟨1, by decide⟩ + v ⟨3, by decide⟩ + v ⟨5, by decide⟩ + v ⟨7, by decide⟩) % 2) != 0
  (pp, p)

/-- Pair-centered 2D shift `(s0_even, s0_odd)` for `b0, b1 ∈ [0, 15]` and pair-parity `pp`. -/
def pairInitShifts2 (b0 b1 : Int) (pp : Bool) : Int × Int :=
  if pp = false then
    if 16 ≤ b0 + b1 then (-1, -1) else (0, 0)
  else
    if b0 ≤ b1 then (0, -1) else (-1, 0)

/-- Pair-centered 2D initial coset representative `v0 = (b0 + 16 s0_e, b1 + 16 s0_o)`. -/
def pairInit2 (b0 b1 : Int) (pp : Bool) : Int × Int :=
  let s := pairInitShifts2 b0 b1 pp
  (b0 + 16 * s.1, b1 + 16 * s.2)

/-- Single-coordinate Voronoi parity flip `q*` at index `rStar` for rotated vector `w`. -/
def singleFlipQ (w : Fin 8 → Int) (rStar : Fin 8) (r : Fin 8) : Int :=
  if r = rStar then (if 0 ≤ w rStar then 1 else -1) else 0


/-! ### Group 2 (`U2.1`): Distribution-Free `(α, ν²)` 3-Scale, `RMSNorm` Iff & Guarded `R4` 2-Layer -/

/-- Relative weight MSE `‖w - γ w_hat‖₂² / ‖w‖₂²` for orthogonal decomposition `w_hat = α w + η_⊥`. -/
def relMSE (α ν2 γ : Rat) : Rat :=
  (γ * α - 1) * (γ * α - 1) + (γ * γ) * ν2

/-- Distribution-free squared `RMSNorm` bulk signal gain under sink exemption (`α_S ∈ (0,1)`). -/
def rmsBulkGainExSq (α ν2 αS : Rat) : Rat :=
  (α * α) / (αS + (1 - αS) * (α * α + ν2))

/-- Distribution-free squared `RMSNorm` bulk signal gain under uniform quantization. -/
def rmsBulkGainUnifSq (α ν2 : Rat) : Rat :=
  (α * α) / (α * α + ν2)

/-- Sink-rescaled `RMSNorm` bulk gain (`c2 = α² + ν²` restores exact invariance). -/
def rmsBulkGainSinkScaledSq (α ν2 αS c2 : Rat) : Rat :=
  (α * α) / (αS * c2 + (1 - αS) * (α * α + ν2))

/-- `2×2` matrix multiplication on `Fin 2 → Fin 2 → Rat` (Pure-`Init`). -/
def matMul2 (A B : Fin 2 → Fin 2 → Rat) (i j : Fin 2) : Rat :=
  A i 0 * B 0 j + A i 1 * B 1 j

/-- Frobenius inner product of `Fin m → Fin n → Rat` matrices. -/
def matFrobInner {m n : Nat} (A B : Fin m → Fin n → Rat) : Rat :=
  sumFin (fun i => dot (A i) (B i))

/-- Squared Frobenius norm `‖A‖_F²` of `Fin m → Fin n → Rat`. -/
def matFrobSq {m n : Nat} (A : Fin m → Fin n → Rat) : Rat :=
  matFrobInner A A

/-- Squared Frobenius distance `‖A - B‖_F²`. -/
def matDistSq {m n : Nat} (A B : Fin m → Fin n → Rat) : Rat :=
  matFrobSq (fun i j => A i j - B i j)

/-- Explicit `R4` anisotropic `2×2` counterexample matrices:
    `W2 = diag(1, 10), W1 = diag(1, 0), E1 = diag(0, 1/4), ε = 1/5`. -/
def W2_r4 : Fin 2 → Fin 2 → Rat := fun i j =>
  if i = j then (if i = 0 then 1 else 10) else 0

def W1_r4 : Fin 2 → Fin 2 → Rat := fun i j =>
  if i = 0 ∧ j = 0 then 1 else 0

def E1_r4 : Fin 2 → Fin 2 → Rat := fun i j =>
  if i = 1 ∧ j = 1 then (1 / 4 : Rat) else 0

def W1hat_r4 : Fin 2 → Fin 2 → Rat := fun i j =>
  (4 / 5 : Rat) * W1_r4 i j + E1_r4 i j


/-! ### Group 3 (`U2.3(2),(3)`): Softmax Gauge-Quotient `W^⊥` & Router-Alignment Inversion -/

/-- Column mean vector `w̄_j = (1/E) ∑_e W_{e,j}` of an `E × D` router matrix. -/
def colMean {E D : Nat} (W : Fin E → Fin D → Rat) (j : Fin D) : Rat :=
  (1 / (E : Rat)) * sumFin (fun e => W e j)

/-- Row-centered gauge-quotient matrix `W^⊥_{e,j} = W_{e,j} - w̄_j`. -/
def rowCenter {E D : Nat} (W : Fin E → Fin D → Rat) (e : Fin E) (j : Fin D) : Rat :=
  W e j - colMean W j

/-- Matrix-vector product `(W x)_e = ⟨W_e, x⟩`. -/
def matVec {E D : Nat} (W : Fin E → Fin D → Rat) (x : Fin D → Rat) (e : Fin E) : Rat :=
  dot (W e) x

/-- Explicit `R6` fixed-grid `3×2` counterexample matrix `W = [[1,0],[1,0],[0,0]]`. -/
def W_r6 : Fin 3 → Fin 2 → Rat := fun e j =>
  if j = 0 ∧ e.val < 2 then 1 else 0

/-- Nearest-integer rounding of `W^⊥_r6 = [[1/3, 0], [1/3, 0], [-2/3, 0]]`, namely `[[0,0],[0,0],[-1,0]]`. -/
def WperpRound_r6 : Fin 3 → Fin 2 → Rat := fun e j =>
  if j = 0 ∧ e.val = 2 then -1 else 0

/-- Uncorrelated MoE output MSE model for Router-Alignment Inversion (`U2.3(3)`). -/
def moeOutputMSE (K σ_exp_sq z_exp P_flip η_tie_sq : Rat) : Rat :=
  K * σ_exp_sq * z_exp + P_flip * η_tie_sq


/-! ### Group 4 (`U3.1`): Anisotropic `Σ_⊥` `δ_rad`, SOAR, RaBitQ `s_unb`, & Jensen-ReLU -/

/-- Normalized inner-product MSE of scaled RaBitQ estimator `s = γ ‖d_c‖` at angle `(cos φ, cos² θ_q)`
    with tangential noise compression factor `κ_⊥` (`D - 1` in the isotropic case). -/
def rabitqIPMSE (cphi cth2 κ_perp γ : Rat) : Rat :=
  cth2 * (γ * cphi - 1) * (γ * cphi - 1) +
  (1 - cth2) * (γ * γ) * (1 - cphi * cphi) / κ_perp


/-! ### Group 5 (`U6.2`): 3-Way `EAR@K` Truncation Taxonomy & Conjunctive Boilerplate Inversion -/

/-- Tail mass `τ_S(P) = 1 - P(S)` outside mask `S`. -/
def tailMass {V : Nat} (P : Fin V → Rat) (S : Fin V → Bool) : Rat :=
  1 - probEvent P S

/-- Unnormalized top-`K` min-sum `EAR@K_unnorm(P, Q; S) = ∑_{v ∈ S} min(P_v, Q_v)`. -/
def earUnnorm {V : Nat} (P Q : Fin V → Rat) (S : Fin V → Bool) : Rat :=
  sumFin (fun v => if S v then rmin (P v) (Q v) else 0)

/-- Truncated-`L₁` top-`K` `EAR@K_L1(P, Q; S) = 1 - ½ ∑_{v ∈ S} |P_v - Q_v|`. -/
def earL1 {V : Nat} (P Q : Fin V → Rat) (S : Fin V → Bool) : Rat :=
  1 - (1 / 2 : Rat) * sumFin (fun v => if S v then rabs (P v - Q v) else 0)

/-- Renormalized top-`K` `EAR@K_renorm(P, Q; S) = ∑_{v ∈ S} min(P_v / P(S), Q_v / Q(S))`. -/
def earRenorm {V : Nat} (P Q : Fin V → Rat) (S : Fin V → Bool) : Rat :=
  let pS := probEvent P S
  let qS := probEvent Q S
  sumFin (fun v => if S v then rmin (P v / pS) (Q v / qS) else 0)

/-- Explicit `Fin 3` witness pair `(P_renorm_ce, Q_renorm_ce)` with top-2 mask `S_renorm_ce = {0, 1}`. -/
def P_renorm_ce : Fin 3 → Rat
  | ⟨0, _⟩ => 2 / 5
  | ⟨1, _⟩ => 2 / 5
  | ⟨2, _⟩ => 1 / 5

def Q_renorm_ce : Fin 3 → Rat
  | ⟨0, _⟩ => 1 / 20
  | ⟨1, _⟩ => 1 / 20
  | ⟨2, _⟩ => 9 / 10

def S_renorm_ce : Fin 3 → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨2, _⟩ => false
