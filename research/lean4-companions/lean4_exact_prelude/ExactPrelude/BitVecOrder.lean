import ExactPrelude.RatCore

/-!
# ExactPrelude.BitVecOrder
Exact ties-to-even integer rounding on `Rat` (`qRoundEven`) and the Herf (2001) `BitVec 32`
sign-magnitude bit-flip bijection (`float32ToOrderedUInt` / `orderedUIntToFloat32`; bijectivity
only here — IEEE-754 ordering, monotonicity, and `-0`/NaN semantics live downstream; Pure-`Init`).
-/

namespace ExactPrelude

/-- Exact ties-to-even rounding on `Rat` (rational model of round-to-nearest-even), returning `Int`. -/
def qRoundEven (x : Rat) : Int :=
  let k : Int := x.floor
  let frac : Rat := x - (k : Rat)
  if frac < (1 : Rat) / 2 then k
  else if (1 : Rat) / 2 < frac then k + 1
  else if k % 2 = 0 then k else k + 1

theorem int_eq_of_rat_abs_lt_one {a b : Int}
    (h1 : (-1 : Rat) < (a : Rat) - (b : Rat))
    (h2 : (a : Rat) - (b : Rat) < (1 : Rat)) : a = b := by
  have h1' : ((b - 1 : Int) : Rat) < (a : Rat) := by grind
  have h2' : (a : Rat) < ((b + 1 : Int) : Rat) := by grind
  have ha : b - 1 < a := Rat.intCast_lt_intCast.mp h1'
  have hb : a < b + 1 := Rat.intCast_lt_intCast.mp h2'
  omega

theorem rat_floor_eq_of_bounds {x : Rat} {k : Int}
    (hlo : (k : Rat) ≤ x) (hhi : x < (k : Rat) + 1) : x.floor = k := by
  have h1 : (x.floor : Rat) ≤ x := Rat.floor_le x
  have h2 : x < (((x.floor + 1 : Int) : Rat)) := Rat.lt_floor_add_one x
  have h2' : x < (x.floor : Rat) + 1 := by grind
  exact int_eq_of_rat_abs_lt_one (by grind) (by grind)

theorem qRoundEven_err_le_half (x : Rat) :
    rabs (x - (qRoundEven x : Rat)) ≤ (1 : Rat) / 2 := by
  have h1 : (x.floor : Rat) ≤ x := Rat.floor_le x
  have h2 : x < (((x.floor + 1 : Int) : Rat)) := Rat.lt_floor_add_one x
  have h2' : x < (x.floor : Rat) + 1 := by grind
  unfold qRoundEven rabs
  dsimp only
  split <;> try (split <;> grind)
  split <;> split <;> grind

theorem qRoundEven_int_add_half (k : Int) :
    qRoundEven ((k : Rat) + (1 : Rat) / 2) = if k % 2 = 0 then k else k + 1 := by
  unfold qRoundEven
  dsimp only
  rw [rat_floor_eq_of_bounds (k := k) (by grind) (by grind)]
  have h1 : ¬ ((k : Rat) + (1 : Rat) / 2 - (k : Rat) < (1 : Rat) / 2) := by grind
  have h2 : ¬ ((1 : Rat) / 2 < (k : Rat) + (1 : Rat) / 2 - (k : Rat)) := by grind
  simp only [h1, h2, ↓reduceIte]

/-- Any rational with `|x| ≤ 1/2` rounds identically to `0` under ties-to-even! -/
theorem qRoundEven_eq_zero_of_rabs_le_half {x : Rat} (hx : rabs x ≤ (1 : Rat) / 2) :
    qRoundEven x = 0 := by
  have hlo : -((1 : Rat) / 2) ≤ x := by unfold rabs at hx; split at hx <;> grind
  have hhi : x ≤ (1 : Rat) / 2 := by unfold rabs at hx; split at hx <;> grind
  by_cases hneg : x = -((1 : Rat) / 2)
  · rw [hneg]
    have h := qRoundEven_int_add_half (-1)
    have heq : ((-1 : Int) : Rat) + (1 : Rat) / 2 = -((1 : Rat) / 2) := by grind
    rw [heq] at h
    rw [h]
    decide
  · by_cases hpos : x = (1 : Rat) / 2
    · rw [hpos]
      have h := qRoundEven_int_add_half 0
      have heq : ((0 : Int) : Rat) + (1 : Rat) / 2 = (1 : Rat) / 2 := by grind
      rw [heq] at h
      rw [h]
      decide
    · have herr := qRoundEven_err_le_half x
      have h1 : (-1 : Rat) < (qRoundEven x : Rat) - (0 : Rat) := by
        unfold rabs at herr; split at herr <;> grind
      have h2 : (qRoundEven x : Rat) - (0 : Rat) < (1 : Rat) := by
        unfold rabs at herr; split at herr <;> grind
      exact int_eq_of_rat_abs_lt_one h1 h2

theorem qRoundEven_zero : qRoundEven 0 = 0 :=
  qRoundEven_eq_zero_of_rabs_le_half (by unfold rabs; grind)

theorem qRoundEven_half : qRoundEven ((1 : Rat) / 2) = 0 :=
  qRoundEven_eq_zero_of_rabs_le_half (by unfold rabs; grind)

theorem qRoundEven_neg_half : qRoundEven (-((1 : Rat) / 2)) = 0 :=
  qRoundEven_eq_zero_of_rabs_le_half (by unfold rabs; grind)

/-- Herf (2001) `BitVec 32` sign-magnitude bit-flip encoding (`Hist11Exact`); this prelude proves
    only the two-sided bijection (IEEE-754 ordering, monotonicity, and `-0`/NaN semantics live downstream). -/
def float32ToOrderedUInt (b : BitVec 32) : BitVec 32 :=
  if b.msb then ~~~b else b ^^^ (0x80000000#32)

/-- Exact two-sided inverse of `float32ToOrderedUInt` on `BitVec 32`. -/
def orderedUIntToFloat32 (u : BitVec 32) : BitVec 32 :=
  if u.msb then u ^^^ (0x80000000#32) else ~~~u

theorem float32ToOrderedUInt_inv (b : BitVec 32) :
    orderedUIntToFloat32 (float32ToOrderedUInt b) = b := by
  unfold float32ToOrderedUInt orderedUIntToFloat32
  by_cases h : b.msb
  · have hmsb : (~~~b).msb = false := by simp [BitVec.msb_not, h]
    simp [h, hmsb, BitVec.not_not]
  · have hmsb : (b ^^^ 0x80000000#32).msb = true := by
      have h8 : (0x80000000#32).msb = true := by decide
      simp [BitVec.msb_xor, h, h8]
    simp [h, hmsb, BitVec.xor_assoc]

theorem orderedUIntToFloat32_inv (u : BitVec 32) :
    float32ToOrderedUInt (orderedUIntToFloat32 u) = u := by
  unfold float32ToOrderedUInt orderedUIntToFloat32
  by_cases h : u.msb
  · have hmsb : (u ^^^ 0x80000000#32).msb = false := by
      have h8 : (0x80000000#32).msb = true := by decide
      simp [BitVec.msb_xor, h, h8]
    simp [h, hmsb, BitVec.xor_assoc]
  · have hmsb : (~~~u).msb = true := by simp [BitVec.msb_not, h]
    simp [h, hmsb, BitVec.not_not]

end ExactPrelude
