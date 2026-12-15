/-
  AppleHijackExtDefs.lean
  =======================
  Self-contained mathematical definitions extending `AppleHijackDefs.lean`
  with Groups E, F, G, H (11 additional theorems, 25 theorems total):
    - Group E (`fs-rmzy`): Hardware RT inflated-AABB diagonal-straddle `0 FN / 0 FP`
      soundness under slab perturbation (+ un-inflated mixed-corner failure witness
      and `OutsideHalo` raw-FP necessity witness), Allen interval-overlap AABB
      equivalence, and Paraboloid-Dual weighted Voronoi / concave lower-envelope
      (convex hypograph) vertical-ray equivalence.
    - Group F (`fs-z8il`): Exact bit-packed NEON `despeckle_8nbr` and `CC4_bool_xor`
      equivalence for all `W ≥ 1, H ≥ 1` under repaired `vec_end` (+ exact Stage-1-
      reachable `W = 125` unrepaired `d_left` shift-spill counterexample `bugW125Img`).
    - Group G (`fs-ig7q`): Full W8 + binary16 normal-product + FP16-FTZ + accumulator
      ANE dot-product error bound, end-to-end composition into
      `thm_D2_topk_shortlist_containment` (`100%` Recall@`k`), and exact `D = 512`
      unit-vector FTZ counterexample refuting naive `√D · 2⁻¹⁰`.
    - Group H (`fs-rmzy`): High-`D` (`D ≥ 4`) linear `ℝ^D → ℝ^3` projection / 3D shadow
      kernel blind-spot obstruction and injectivity-derived multi-3D BVH memory bloat
      lower bound.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import AppleHijackDefs
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Dimension.RankNullity
import Mathlib.LinearAlgebra.FiniteDimensional.Basic

open scoped BigOperators

namespace AppleHijack

/-! ### Group E: Hardware RT Inflated-AABB Straddle, Allen Intervals, & Paraboloid-Dual VQ (`fs-rmzy`) -/

/-- Exact 3D axis-aligned bounding-box membership `p ∈ [lo, hi]`. -/
def inBox3 (p lo hi : Fin 3 → ℝ) : Prop :=
  ∀ i : Fin 3, lo i ≤ p i ∧ p i ≤ hi i

/-- Unit diagonal ray direction `d = (1/√3, 1/√3, 1/√3)` (all components strictly positive,
    preventing IEEE-754 `0 * ∞ = NaN` axis-aligned slab degeneracies). -/
noncomputable def diagDir : Fin 3 → ℝ :=
  fun _ => 1 / Real.sqrt 3

/-- Parametric point along the diagonal straddle ray starting at `p - ε_r · d`. -/
noncomputable def diagRayPoint (p : Fin 3 → ℝ) (ε_r t : ℝ) : Fin 3 → ℝ :=
  fun i => (p i - ε_r * diagDir i) + t * diagDir i

/-- Exact per-axis Kay–Kajiya slab entry parameter `t_lo(i)` for box `[lo - ε_b, hi + ε_b]`. -/
noncomputable def slabTLo (p lo : Fin 3 → ℝ) (ε_r ε_b : ℝ) (i : Fin 3) : ℝ :=
  ((lo i - ε_b) - (p i - ε_r * diagDir i)) / diagDir i

/-- Exact per-axis Kay–Kajiya slab exit parameter `t_hi(i)` for box `[lo - ε_b, hi + ε_b]`. -/
noncomputable def slabTHi (p hi : Fin 3 → ℝ) (ε_r ε_b : ℝ) (i : Fin 3) : ℝ :=
  ((hi i + ε_b) - (p i - ε_r * diagDir i)) / diagDir i

/-- 3-axis maximum slab entry parameter `t_enter = max(t_lo 0, t_lo 1, t_lo 2)`. -/
def max3 (f : Fin 3 → ℝ) : ℝ :=
  max (max (f 0) (f 1)) (f 2)

/-- 3-axis minimum slab exit parameter `t_exit = min(t_hi 0, t_hi 1, t_hi 2)`. -/
def min3 (f : Fin 3 → ℝ) : ℝ :=
  min (min (f 0) (f 1)) (f 2)

/-- Hardware ray-segment slab hit predicate on `[0, 2 ε_r]` for arbitrary slab bounds `tLo, tHi`. -/
def slabHit (tLo tHi : Fin 3 → ℝ) (ε_r : ℝ) : Prop :=
  max 0 (max3 tLo) ≤ min (2 * ε_r) (min3 tHi)

/-- Strict interior hardware ray-segment slab hit predicate `max 0 t_enter < min (2 ε_r) t_exit`. -/
def slabStrictHit (tLo tHi : Fin 3 → ℝ) (ε_r : ℝ) : Prop :=
  max 0 (max3 tLo) < min (2 * ε_r) (min3 tHi)

/-- Weighted rate-distortion squared distance `‖x - c‖₂² + pen`. -/
noncomputable def rdDist {D : ℕ} (x c : Fin D → ℝ) (pen : ℝ) : ℝ :=
  l2NormSq (fun d => x d - c d) + pen

/-- Affine paraboloid-dual tangent plane height `z(x) = ‖c‖₂² + pen - 2 ⟨c, x⟩`. -/
noncomputable def dualPlane {D : ℕ} (x c : Fin D → ℝ) (pen : ℝ) : ℝ :=
  l2NormSq c + pen - 2 * innerProd c x

/-! ### Group F: Exact Bit-Packed NEON `despeckle_8nbr` & `CC4_bool_xor` (`fs-z8il`) -/

/-- Bounds-checked pixel lookup returning `false` outside `[0, H) × [0, W)`. -/
def imgAt (img : ℕ → ℕ → Bool) (H W : ℕ) (y x : ℕ) : Bool :=
  if y < H ∧ x < W then img y x else false

/-- Bounds-checked signed-offset neighbor lookup around `(y, x)` (avoids saturating `Nat.sub`). -/
def imgNbr (img : ℕ → ℕ → Bool) (H W : ℕ) (y x : ℕ) (dy dx : Int) : Bool :=
  let yi : Int := (y : Int) + dy
  let xi : Int := (x : Int) + dx
  if 0 ≤ yi ∧ yi < (H : Int) ∧ 0 ≤ xi ∧ xi < (W : Int) then
    img yi.toNat xi.toNat
  else
    false

/-- Exact 2D scalar 8-neighbor despeckle oracle: keep ink pixel `(y, x)` iff it is ink AND
    at least one of its 8 in-bounds neighbors is ink. -/
def despeckleScalar (img : ℕ → ℕ → Bool) (H W y x : ℕ) : Bool :=
  imgAt img H W y x &&
    (imgNbr img H W y x (-1) (-1) || imgNbr img H W y x (-1) 0 || imgNbr img H W y x (-1) 1 ||
     imgNbr img H W y x 0 (-1)                                 || imgNbr img H W y x 0 1 ||
     imgNbr img H W y x 1 (-1)    || imgNbr img H W y x 1 0    || imgNbr img H W y x 1 1)

/-- Number of packed bytes per row `rb = (W + 7) / 8`. -/
def rowBytes (W : ℕ) : ℕ :=
  (W + 7) / 8

/-- Tail-bit validity mask for `last_byte = (W - 1) / 8`: bits `< W % 8` set when `W % 8 ≠ 0`,
    else all 8 bits (`0xFF`). -/
def tailMask (W : ℕ) : BitVec 8 :=
  if W % 8 = 0 then BitVec.ofNat 8 0xFF
  else BitVec.ofNat 8 ((1 <<< (W % 8)) - 1)

/-- Bitmask selecting strictly the final pixel bit `(W - 1) % 8` inside `last_byte`. -/
def lastBitMask (W : ℕ) : BitVec 8 :=
  BitVec.ofNat 8 (1 <<< ((W - 1) % 8))

/-- Construct a `BitVec 8` from its 8 LSB-first bit predicates `f : Fin 8 → Bool`. -/
def bv8OfFn (f : Fin 8 → Bool) : BitVec 8 :=
  BitVec.ofNat 8
    ((f 0).toNat + 2 * ((f 1).toNat + 2 * ((f 2).toNat + 2 * ((f 3).toNat +
      2 * ((f 4).toNat + 2 * ((f 5).toNat + 2 * ((f 6).toNat + 2 * (f 7).toNat)))))))

/-- Pack 8 consecutive pixels `(8 * bx + b)` at row `y` into a `BitVec 8`
    (with zero padding at `y ≥ H` or `bx ≥ rb` or out-of-bounds tail bits).
    Uses `Int`-indexed byte position `bx` so `bx = -1` models the left zero-pad sentinel cleanly. -/
def packByte (img : ℕ → ℕ → Bool) (H W : ℕ) (yi bi : Int) : BitVec 8 :=
  bv8OfFn fun b : Fin 8 =>
    if 0 ≤ yi ∧ yi < (H : Int) ∧ 0 ≤ bi then
      imgAt img H W yi.toNat (bi.toNat * 8 + b.1)
    else
      false

/-- Exact byte-level NEON 8-neighbor despeckle step matching `cc4_despeckle_neon_exact`:
    operates simultaneously on 8 pixels inside byte `bx` using 1-bit shifts across `bx - 1`
    and `bx + 1`, plus `tailMask W` on `bx = rb - 1`. -/
def despecklePackedByte (img : ℕ → ℕ → Bool) (H W y bx : ℕ) : BitVec 8 :=
  let yi : Int := (y : Int)
  let bi : Int := (bx : Int)
  let u  := packByte img H W (yi - 1) bi
  let c  := packByte img H W yi       bi
  let d  := packByte img H W (yi + 1) bi
  let ul := packByte img H W (yi - 1) (bi - 1)
  let cl := packByte img H W yi       (bi - 1)
  let dl := packByte img H W (yi + 1) (bi - 1)
  let ur := packByte img H W (yi - 1) (bi + 1)
  let cr := packByte img H W yi       (bi + 1)
  let dr := packByte img H W (yi + 1) (bi + 1)
  let ud     := u ||| d
  let all3   := ud ||| c
  let all3_l := (ul ||| dl) ||| cl
  let all3_r := (ur ||| dr) ||| cr
  let sh_from_left  := (all3 <<< 1) ||| (all3_l >>> 7)
  let sh_from_right := (all3 >>> 1) ||| (all3_r <<< 7)
  let nbr := ud ||| (sh_from_left ||| sh_from_right)
  let raw := c &&& nbr
  if bx + 1 = rowBytes W then raw &&& tailMask W else raw

/-- Popcount of a `BitVec 8` (number of set bits in `0..7`). -/
def popcnt8 (v : BitVec 8) : ℕ :=
  ∑ b : Fin 8, (v.getLsbD b.1).toNat

/-- Exact 2D scalar `CC4_bool_xor` ink count on an already-cleaned image `cln`. -/
def scalarInk (cln : ℕ → ℕ → Bool) (H W : ℕ) : ℕ :=
  ∑ y ∈ Finset.range H, ∑ x ∈ Finset.range W, (cln y x).toNat

/-- Exact 2D scalar horizontal-transition count `∑_{y < H} ∑_{x < W-1} (cln y x ≠ cln y (x+1))`. -/
def scalarH (cln : ℕ → ℕ → Bool) (H W : ℕ) : ℕ :=
  ∑ y ∈ Finset.range H, ∑ x ∈ Finset.range (W - 1), (cln y x != cln y (x + 1)).toNat

/-- Exact 2D scalar vertical-transition count `∑_{y < H-1} ∑_{x < W} (cln y x ≠ cln (y+1) x)`. -/
def scalarV (cln : ℕ → ℕ → Bool) (H W : ℕ) : ℕ :=
  ∑ y ∈ Finset.range (H - 1), ∑ x ∈ Finset.range W, (cln y x != cln (y + 1) x).toNat

/-- Exact 2D scalar down-right diagonal count `∑_{y < H-1} ∑_{x < W-1} (cln y x ≠ cln (y+1) (x+1))`. -/
def scalarD1 (cln : ℕ → ℕ → Bool) (H W : ℕ) : ℕ :=
  ∑ y ∈ Finset.range (H - 1), ∑ x ∈ Finset.range (W - 1), (cln y x != cln (y + 1) (x + 1)).toNat

/-- Exact 2D scalar down-left diagonal count `∑_{y < H-1} ∑_{x ∈ [1, W)} (cln y x ≠ cln (y+1) (x-1))`. -/
def scalarD2 (cln : ℕ → ℕ → Bool) (H W : ℕ) : ℕ :=
  ∑ y ∈ Finset.range (H - 1), ∑ x ∈ Finset.range (W - 1), (cln y (x + 1) != cln (y + 1) x).toNat

/-- Repaired NEON vector-loop end byte index: routes every partial `last_byte` (`W % 8 ≠ 0`)
    into the masked scalar tail so `d_left` never shifts bit `(W-1)%8` into out-of-bounds padding. -/
def neonVecEnd (W : ℕ) : ℕ :=
  let rb := rowBytes W
  let eff := if W % 8 = 0 then rb else rb - 1
  (eff / 16) * 16

/-- Legacy buggy NEON vector-loop end byte index `rb & ~15` (before Round-1 Blocker #1 fix). -/
def buggyVecEnd (W : ℕ) : ℕ :=
  (rowBytes W / 16) * 16

/-- Stage-1-despeckle-reachable 2-pixel right-border witness image at `H = 2, W = 125`:
    pixels `(1, 123)` and `(1, 124)` are mutual horizontal neighbors so they survive
    `despeckle_8nbr` unchanged while triggering the legacy `buggyVecEnd 125 = 16` `+1`
    `d_left` shift-spill overcount on `dg`. -/
def bugW125Img : ℕ → ℕ → Bool :=
  fun y x => decide (y = 1 ∧ (x = 123 ∨ x = 124))

/-- Row-wise byte-packed `CC4` accumulator parametrized by `vecEnd` (standalone formal model of
    the `fs-z8il` `cc4_despeckle_neon_exact` algorithm; not yet promoted into `packages/fast-ocr/`). Returns `(ink, hv, dg)`. -/
def packedCC4WithVecEnd (cln : ℕ → ℕ → Bool) (H W vecEnd : ℕ) : ℕ × ℕ × ℕ :=
  let rb := rowBytes W
  let lastByte := (W - 1) / 8
  let tMask := tailMask W
  let lbMask := lastBitMask W
  let rowContrib (y : ℕ) : ℕ × ℕ × ℕ :=
    let rc (bi : Int) := packByte cln H W (y : Int) bi
    let rd (bi : Int) := packByte cln H W ((y : Int) + 1) bi
    -- Unmasked NEON loop bytes `[0, vecEnd)`
    let vecBytes := Finset.range vecEnd
    let vInk := ∑ x ∈ vecBytes, popcnt8 (rc x)
    let vH   := ∑ x ∈ vecBytes,
      let c := rc x
      let cR := (c >>> 1) ||| (rc ((x : Int) + 1) <<< 7)
      popcnt8 (c ^^^ cR)
    let vV   := if y + 1 < H then ∑ x ∈ vecBytes, popcnt8 (rc x ^^^ rd x) else 0
    let vD1  := if y + 1 < H then ∑ x ∈ vecBytes,
      let d := rd x
      let dR := (d >>> 1) ||| (rd ((x : Int) + 1) <<< 7)
      popcnt8 (rc x ^^^ dR)
    else 0
    let vD2  := if y + 1 < H then ∑ x ∈ vecBytes,
      let d := rd x
      let dL := (d <<< 1) ||| (rd ((x : Int) - 1) >>> 7)
      popcnt8 (rc x ^^^ dL)
    else 0
    -- Masked scalar tail bytes `[vecEnd, rb)`
    let tailBytes := Finset.Ico vecEnd rb
    let tInk := ∑ x ∈ tailBytes, popcnt8 (rc x)
    let tH   := ∑ x ∈ tailBytes,
      let c := rc x
      let cR := (c >>> 1) ||| (rc ((x : Int) + 1) <<< 7)
      let hMask := if x = lastByte then tMask &&& (~~~lbMask) else BitVec.ofNat 8 0xFF
      popcnt8 ((c ^^^ cR) &&& hMask)
    let tV   := if y + 1 < H then ∑ x ∈ tailBytes, popcnt8 (rc x ^^^ rd x) else 0
    let tD1  := if y + 1 < H then ∑ x ∈ tailBytes,
      let d := rd x
      let dR := (d >>> 1) ||| (rd ((x : Int) + 1) <<< 7)
      let hMask := if x = lastByte then tMask &&& (~~~lbMask) else BitVec.ofNat 8 0xFF
      popcnt8 ((rc x ^^^ dR) &&& hMask)
    else 0
    let tD2  := if y + 1 < H then ∑ x ∈ tailBytes,
      let d := rd x
      let dL := (d <<< 1) ||| (rd ((x : Int) - 1) >>> 7)
      let d2m0 := if x = lastByte then tMask else BitVec.ofNat 8 0xFF
      let d2m  := if x = 0 then d2m0 &&& BitVec.ofNat 8 0xFE else d2m0
      popcnt8 ((rc x ^^^ dL) &&& d2m)
    else 0
    -- Boundary fixups for bytes handled in `[0, vecEnd)`
    let subH  := if lastByte < vecEnd ∧ (rc lastByte &&& lbMask) ≠ 0#8 then 1 else 0
    let subD1 := if lastByte < vecEnd ∧ y + 1 < H ∧ (rc lastByte &&& lbMask) ≠ 0#8 then 1 else 0
    let subD2 := if 0 < vecEnd ∧ y + 1 < H ∧ (rc 0 &&& 1#8) ≠ 0#8 then 1 else 0
    (vInk + tInk, (vH + tH) - subH + (vV + tV), (vD1 + tD1) - subD1 + ((vD2 + tD2) - subD2))
  ( ∑ y ∈ Finset.range H, (rowContrib y).1,
    ∑ y ∈ Finset.range H, (rowContrib y).2.1,
    ∑ y ∈ Finset.range H, (rowContrib y).2.2 )

/-! ### Group G: Sound W8 + FP16-FTZ ANE Dot-Product Error Model (`fs-ig7q`) -/

/-- Exact FP16 binary16 minimum normal (FTZ flush threshold) `2⁻¹⁴ = 1 / 16384`. -/
noncomputable def fp16MinNormal : ℝ := (1 : ℝ) / 16384

/-- FTZ-flushed per-term product model: flushes any term strictly below `fp16MinNormal` to `0`,
    leaving normal terms exact. -/
noncomputable def ftzFlushProd {D : ℕ} (q c : Fin D → ℝ) (i : Fin D) : ℝ :=
  if |q i * c i| < fp16MinNormal then 0 else q i * c i

end AppleHijack
