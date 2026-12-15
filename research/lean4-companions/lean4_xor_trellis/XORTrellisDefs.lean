import Init.Data.Rat

/-!
# XORTrellisDefs
Shared Pure-`Init` definitions for the Flagship `XOR-Trellis` Lean 4.36.0 formalization
(`fs-nf8i`):
  1. Finite-block causal & cyclic rate-1/1 linear convolutional filters over `F_2^N`
     (modeling decoupled MSB plane `b2` in `xort3_g128` `ub2_L12`).
  2. Live production `xort3_g128` `ub2_L12` (`L_c01 = 12`) coset (`xort3CosetIdx16`) and
     `PAL32_SP` palette (`xort3PalIdx32`) maps plus transition occupancy counters.
  3. Exact rational lane-cycle roofline definitions (`dramReqWeightRate`, `aluWeightRate`,
     `ellMax`, `aluBandwidth`, `effBandwidth`, `pipeBandwidth`).
  4. Two-level scale overhead formulas (`scaleOverhead1`, `scaleOverhead2`) and the
     single-binade `ufp8Grid` (`1 + m/16`) abstraction.

100% Pure-`Init` (`Init.Data.Rat` only — ZERO Mathlib, ZERO `sorry`, ZERO `partial def`).
-/

namespace XORTrellis

/-! ## Section 1: Pure `Bool` XOR Folding & Rational Absolute Value -/

/-- Exact rational absolute value. -/
def rabs (x : Rat) : Rat := if 0 ≤ x then x else -x

/-- Fold `xor` over `0, 1, ..., k - 1`. -/
def xorRange (f : Nat → Bool) : Nat → Bool
  | 0 => false
  | k + 1 => xorRange f k ^^ f k

/-- Fold `xor` over `Fin n`. -/
def xorFin {n : Nat} (f : Fin n → Bool) : Bool :=
  xorRange (fun i => if h : i < n then f ⟨i, h⟩ else false) n

/-! ## Section 2: Finite-Block Causal & Cyclic Rate-1/1 Filters over `F_2^N` -/

/-- Past-tap XOR contribution at step `t` for a memory-`m` causal FIR filter with
    tap polynomial `taps` and fixed initial boundary state `init : Fin m → Bool`. -/
def causalPastXor {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (x : Fin N → Bool) (t : Nat) : Bool :=
  xorRange
    (fun k =>
      let d := k + 1
      if taps d then
        if d ≤ t then
          if hlt : t - d < N then x ⟨t - d, hlt⟩ else false
        else
          if hm : d - 1 - t < m then init ⟨d - 1 - t, hm⟩ else false
      else false)
    m

/-- Finite-block causal rate-1/1 linear convolutional filter over `F_2^N` with memory `m`
    and fixed boundary state `init : Fin m → Bool`. -/
def causalFilter {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (x : Fin N → Bool) (t : Fin N) : Bool :=
  (if taps 0 then x t else false) ^^ causalPastXor taps init x t.val

/-- Recursive causal past-tap XOR evaluated directly on recovered values `rec : ∀ j < t, Bool`. -/
def causalInvPast {m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (t : Nat) (rec : ∀ j, j < t → Bool) : Bool :=
  xorRange
    (fun k =>
      let d := k + 1
      if taps d then
        if hdt : d ≤ t then
          rec (t - d) (by omega)
        else
          if hm : d - 1 - t < m then init ⟨d - 1 - t, hm⟩ else false
      else false)
    m

/-- Strong-recursive causal inverse at index `t < N` (valid whenever `taps 0 = true`). -/
def causalInvAux {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (y : Fin N → Bool) : (t : Nat) → t < N → Bool
  | t, ht =>
      y ⟨t, ht⟩ ^^
        causalInvPast taps init t (fun j hj => causalInvAux taps init y j (Nat.lt_trans hj ht))
termination_by t => t

/-- Finite-block causal rate-1/1 inverse filter on `Fin N → Bool`. -/
def causalInv {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (y : Fin N → Bool) (t : Fin N) : Bool :=
  causalInvAux taps init y t.val t.isLt

/-- Cyclic index shift `(t - d) mod N` on `Fin N` (`N > 0`), expressed without underflow. -/
def cycSub {N : Nat} (hN : 0 < N) (t : Fin N) (d : Nat) : Fin N :=
  ⟨(t.val + (N - d % N)) % N, Nat.mod_lt _ hN⟩

/-- General cyclic (tail-biting) FIR rate-1/1 filter over `F_2^N` with tap length `L`. -/
def cyclicFilter {N L : Nat} (hN : 0 < N) (taps : Fin L → Bool)
    (x : Fin N → Bool) (t : Fin N) : Bool :=
  xorFin (fun d : Fin L => if taps d then x (cycSub hN t d.val) else false)

/-- Concrete 3-tap cyclic rate-1/1 filter `p(X) = 1 + X + X^2` over `F_2[X] / (X^N + 1)`. -/
def cyclicFilter1XX2 {N : Nat} (hN : 0 < N) (x : Fin N → Bool) (t : Fin N) : Bool :=
  x t ^^ x (cycSub hN t 1) ^^ x (cycSub hN t 2)

/-- Stride-3 cyclic partial XOR `B(y)[t] = ⨁_{j=0..q} y[(t - 3j) mod N]` for `N = 3q + 2`. -/
def cyclicStride3Sum (q : Nat) (y : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)) : Bool :=
  xorRange (fun j => y (cycSub (by omega) t (3 * j))) (q + 1)

/-- Closed-form cyclic inverse of `p(X) = 1 + X + X^2` on `F_2[X] / (X^(3q+2) + 1)`:
    `g(X) = (∑_{k=0}^{N-1} X^k) ⊕ (∑_{j=0}^{q} X^{3j}) = ∑_{d ≢ 0 (mod 3)} X^d`. -/
def cyclicInv3q2 (q : Nat) (y : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)) : Bool :=
  xorFin y ^^ cyclicStride3Sum q y t

/-! ## Section 3: Live `xort3_g128` `ub2_L12` Coset & Palette Occupancy Definitions -/

/-- Live `xort3_g128` `ub2_L12` (`L_c01 = 12`, `4,096` transitions) 4-bit coset index `(P << 2) | Bp01`
    matching `packages/fast-shared/src/fast_shared/xort3_metal.py:125-136`. -/
def xort3CosetIdx16 (t : Nat) : Nat :=
  let pk := ((t >>> 2) ^^^ (t >>> 7) ^^^ (t >>> 10)) &&& 3
  let bk := (t ^^^ (t >>> 4) ^^^ (t >>> 9)) &&& 3
  (pk <<< 2) ||| bk

/-- Live `xort3_g128` `ub2_L12` 5-bit `PAL32_SP` index `(P << 3) | (b2 << 2) | Bp01`
    matching `xort3_metal.py:129`. -/
def xort3PalIdx32 (t : Nat) (b2 : Bool) : Nat :=
  let pk := ((t >>> 2) ^^^ (t >>> 7) ^^^ (t >>> 10)) &&& 3
  let bk := (t ^^^ (t >>> 4) ^^^ (t >>> 9)) &&& 3
  let b2n := if b2 then 1 else 0
  (pk <<< 3) ||| (b2n <<< 2) ||| bk

/-- Count transitions `t ∈ [0, n)` mapping to coset `c`. -/
def countCoset (c : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => countCoset c n + if xort3CosetIdx16 n = c then 1 else 0

/-- Count `(t, b2)` pairs (`t ∈ [0, n)`, `b2 ∈ {false, true}`) mapping to palette index `idx`. -/
def countPal (idx : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 =>
      countPal idx n +
        (if xort3PalIdx32 n false = idx then 1 else 0) +
        (if xort3PalIdx32 n true = idx then 1 else 0)

/-! ## Section 4: Apple Silicon `M = 1` Exact Rational Lane-Cycle Roofline -/

/-- Required weight throughput (Gw/s) to saturate `B_dram` (GB/s) at bitrate `bpw` (bits/weight). -/
def dramReqWeightRate (B_dram bpw : Rat) : Rat :=
  8 * B_dram / bpw

/-- ALU-sustainable weight throughput (Gw/s) given `lanes`, clock `freq` (GHz), and `ell` lc/w. -/
def aluWeightRate (lanes freq ell : Rat) : Rat :=
  lanes * freq / ell

/-- DRAM-hidden lane-cycle ceiling `ℓ_max = (lanes * freq * bpw) / (8 * B_dram)`. -/
def ellMax (lanes freq B_dram bpw : Rat) : Rat :=
  lanes * freq * bpw / (8 * B_dram)

/-- ALU-implied bandwidth (GB/s) at `bpw` and lane-cycle cost `ell`. -/
def aluBandwidth (lanes freq bpw ell : Rat) : Rat :=
  bpw * aluWeightRate lanes freq ell / 8

/-- Effective bandwidth (GB/s) = `min(B_dram, aluBandwidth)`. -/
def effBandwidth (lanes freq B_dram bpw ell : Rat) : Rat :=
  let abw := aluBandwidth lanes freq bpw ell
  if B_dram ≤ abw then B_dram else abw

/-- Bandwidth (GB/s) implied by a hard pipe throughput cap `W_pipe` (Gw/s) at `bpw`. -/
def pipeBandwidth (W_pipe bpw : Rat) : Rat :=
  bpw * W_pipe / 8

/-! ## Section 5: Two-Level `FP16 + UFP8_E4M4` Scale Overhead & Precision -/

/-- Single-level block-scale overhead (bpw): `b_blk / g`. -/
def scaleOverhead1 (b_blk g : Rat) : Rat :=
  b_blk / g

/-- Two-level row-super-scale + block-scale overhead (bpw): `b_sup / K + b_sub / g`. -/
def scaleOverhead2 (b_sup b_sub g K : Rat) : Rat :=
  b_sup / K + b_sub / g

/-- Uniform 1/16-step `UFP8_E4M4` normal-binade grid value `1 + m/16` (`m ∈ 0..16` spans `[1, 2]`). -/
def ufp8Grid (m : Nat) : Rat :=
  ((16 + m : Nat) : Rat) / 16

end XORTrellis
