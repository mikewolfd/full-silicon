import Init.Data.Rat

/-!
# Wave3GapsPureDefs

Standalone Pure-`Init` definitions (zero Mathlib, zero external dependencies) for all 10 theorem
groups of `fs-7pa9` (Parts A & B) plus the 3 Wave-3 `/steal` theorem-boundary lemmas (`L1`–`L3`):

- Group 1 (`W3-2A + W3-2B`): Bit-Weaving `PrefixCode b_hi*` wall, Gray-code prefix invariance,
  finite rational AM-GM, and adaptive column-ranked Q4 Bulk-LB impossibility (`fs-l7rs`).
- Group 2 (`W3-11B + P9A-2`): 2D M-RoPE vertical sign-inversion `alpha_crit = 2.60`, repaired
  `VarB1` horizontal column shear, geometric frequency-clamping curvature catch-22, and
  Hard-Nyquist step-utility obstruction vs smooth inverse-height KKT (`fs-b8d6`).
- Group 3 (`W3-5A`): Top-`K` Superlevel Closure Trie theorem, distinct-sibling guard, and
  undiscounted Dinkelbach stopping numerator guard (`fs-g2w7`).
- Group 4 (`W3-9A`): `LogScaleIsometry`, base-2 `+m` renormalization invariance, reset hard-flush
  necessity, and direct `log2_g` bypass cancellation wall (`fs-rmfk`).
- Group 5 (`W3-1B`): `Roofline_C_bw` uniform scalar `bw_scale` self-cancellation, dense `hypot`
  knee, non-degenerate `(s_bw, s_comp)` separation, and 2-point identifiability (`fs-d1e7`).
- Group 6 (`W3-12B + W3-6A`): 16D `D16CW`/`RM(2,4)` LUT-size refutation, Free True `E8` coset
  parity doubling `d_min^2: 4 → 8`, and 600-cell `H4` `Z[φ]` norm + 3-shell accounting (`fs-8au6`).
- Group 7 (`P4A-1b`): `GDN-Fovea` `g_h = 0` fast-head floor (`256×` 4b vs 8b), Forget-Faster
  `κ > 1` horizon-`T` retention collapse, and GDN-vs-KV memory crossover `L ≤ m*` (`fs-i88d`/`fs-8dlb`).
- Group 8 (`P5B-1`): Constructive order-statistic localized-burst blindness of global quantiles vs
  sliding `min_window_margin` separation (`fs-li78`).
- Group 9 (`P5B-3`): `PoTAS` exceedance-quantile interpolation, positive-head protection, exact
  WLS affine equivariance independent of `N_A ≠ N_B`, and raw rank-matching failure (`fs-0hyg`).
- Group 10 (`P6B`): Hyperbolic-aging `BoPF` starvation-freedom vs clamped linear aging collapse,
  and heterogeneous comparative-advantage fractional prefix/suffix makespan + discrete counterexample
  (`fast-worker` / `LayaHetero`).
- Group 11 (`Notes L1–L3`): Exact rational `int8_ef4` piecewise cell-integral moments (`393/392`
  vs `224/225`, `1/2700 < 29/68992 < 1/2352`), `llguidance` sticky-error monad reversibility,
  and 2-way `min(J_fwd, J_bwd)` zero-regret Block-LDLQ dominance.
-/

namespace Wave3GapsPure

/-! ## Shared Pure-`Init` Rational & Finite-Vector Primitives -/

/-- Exact rational absolute value. -/
def rabs (x : Rat) : Rat := if 0 ≤ x then x else -x

/-- Exact rational minimum and maximum. -/
def rmin (a b : Rat) : Rat := if a ≤ b then a else b
def rmax (a b : Rat) : Rat := if a ≤ b then b else a

/-- Clamp a rational `x` into `[lo, hi]`. -/
def rclamp (x lo hi : Rat) : Rat := rmax lo (rmin hi x)

/-- Exact rational natural-number power `x^n`. -/
def rpow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * rpow x n

/-- Exact rational power of two `2^n`. -/
def pow2Rat (n : Nat) : Rat := rpow 2 n

/-- Exact rational integer power of two `2^m` for `m : Int`. -/
def pow2Int (m : Int) : Rat :=
  if 0 ≤ m then pow2Rat m.toNat else (1 : Rat) / pow2Rat (-m).toNat

/-- Sum over `Fin n` of a rational-valued function. -/
def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFin (fun i => f i.succ)

/-- Product over `Fin n` of a rational-valued function. -/
def prodFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 1
  | _ + 1, f => f 0 * prodFin (fun i => f i.succ)

/-- Sum over `Fin n` of a `Nat`-valued function. -/
def sumNatFin : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumNatFin (fun i => f i.succ)

/-- Sum over `Fin n` of a `Nat`-valued function restricted to mask `S`. -/
def sumNatFinMask {n : Nat} (S : Fin n → Bool) (f : Fin n → Nat) : Nat :=
  sumNatFin (fun i => if S i then f i else 0)

/-- Sum over `Fin n` of an `Int`-valued function. -/
def sumIntFin : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 + sumIntFin (fun i => f i.succ)

/-- Count of `true` entries in a Boolean predicate on `Fin n`. -/
def countTrue {n : Nat} (p : Fin n → Bool) : Nat :=
  sumNatFin (fun i => if p i then 1 else 0)

/-- Minimum over nonempty `Fin (n + 1) → Rat`. -/
def minFinRat : {n : Nat} → (Fin (n + 1) → Rat) → Rat
  | 0, f => f 0
  | _ + 1, f => rmin (f 0) (minFinRat (fun i => f i.succ))

/-- Inner product of two `Fin d → Rat` vectors. -/
def dot {d : Nat} (x y : Fin d → Rat) : Rat :=
  sumFin (fun i => x i * y i)

/-- Squared Euclidean norm `‖x‖₂²`. -/
def normSq {d : Nat} (x : Fin d → Rat) : Rat := dot x x

/-- Squared Euclidean distance on `Fin d → Int`. -/
def distSqInt {d : Nat} (x y : Fin d → Int) : Int :=
  sumIntFin (fun i => (x i - y i) * (x i - y i))

/-- Exact ties-to-even integer rounding on `Rat`. -/
def qRoundEven (x : Rat) : Int :=
  let k : Int := x.floor
  let frac : Rat := x - (k : Rat)
  if frac < (1 : Rat) / 2 then k
  else if (1 : Rat) / 2 < frac then k + 1
  else if k % 2 = 0 then k else k + 1

/-- Uniform grid quantization `u * qRoundEven (x / u)` onto multiples of `u`. -/
def quantGrid (u x : Rat) : Rat := (qRoundEven (x / u) : Rat) * u

/-! ## Group 1 (`W3-2A + W3-2B`): Bit-Weaving `PrefixCode`, Gray Code & Adaptive Q4 Wall -/

/-- Binary-reflected Gray code `g(k) = k XOR (k >>> 1)`. -/
def grayEncode (k : Nat) : Nat := k ^^^ (k >>> 1)

/-- Full adaptive column-ranked residual energy `∑_j v_j / 4^{b_j}`. -/
def adaptiveResidualEnergy {D : Nat} (v : Fin D → Rat) (b : Fin D → Nat) : Rat :=
  sumFin (fun j => v j / rpow 4 (b j))

/-! ## Group 2 (`W3-11B + P9A-2`): 2D M-RoPE Sign-Inversion, `VarB1` Shear, Clamping & Hard-Nyquist -/

/-- `VarB1` multi-`<vision>` horizontal column shear between consecutive bands `(g_h1, g_w1)`
    and `(g_h2, g_w2)` separated by `sep` tokens at normalized page column fraction `u ∈ [0, 1]`. -/
def varB1Shear (g_h1 g_w1 g_w2 sep u : Rat) : Rat :=
  rmax g_h1 g_w1 + sep + u * (g_w2 - g_w1)

/-- Finite geometric series `∑_{k=0}^{n-1} q^k`. -/
def geomSum (q : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => 1 + q * geomSum q n

/-- Remaining vertical M-RoPE curvature fraction after clamping the `m` highest frequencies
    out of `M` geometric channels with squared-frequency decay ratio `q ∈ (0, 1)`. -/
def clampedCurvatureFrac (q : Rat) (M m : Nat) : Rat :=
  (rpow q m * geomSum q (M - m)) / geomSum q M

/-- Hard-Nyquist step utility for a band with value `v`, line height `h`, threshold `h_nyq`,
    and render scale `s`: `v` if `s * h ≥ h_nyq`, else `0`. -/
def hardNyquistUtil (v h h_nyq s : Rat) : Rat :=
  if h_nyq ≤ s * h then v else 0

/-- Total Hard-Nyquist step utility across `K` bands. -/
def totalHardNyquistUtil {K : Nat} (v h : Fin K → Rat) (h_nyq : Rat) (s : Fin K → Rat) : Rat :=
  sumFin (fun k => hardNyquistUtil (v k) (h k) h_nyq (s k))

/-- Total pixel budget `∑_k A_k * s_k^2` across `K` bands. -/
def totalPixelCost {K : Nat} (A s : Fin K → Rat) : Rat :=
  sumFin (fun k => A k * (s k * s k))

/-- Binary-snapped Hard-Nyquist scale for a single band (`s_min` below threshold, `h_nyq / h` at/above). -/
def snapNyquistScale (h h_nyq s_min s : Rat) : Rat :=
  if h_nyq ≤ s * h then h_nyq / h else s_min

/-! ## Group 3 (`W3-5A`): Top-`K` Superlevel Closure Trie & Distinct-Sibling Guard -/

/-- A subset `S : Fin N → Bool` of tree nodes is prefix-closed under `parent`. -/
def IsPrefixClosed {N : Nat} (parent : Fin N → Option (Fin N)) (S : Fin N → Bool) : Prop :=
  ∀ u p : Fin N, S u = true → parent u = some p → S p = true

/-- Superlevel subset `{u : τ ≤ q u}`. -/
def superlevelGe {N : Nat} (q : Fin N → Rat) (τ : Rat) : Fin N → Bool :=
  fun u => decide (τ ≤ q u)

/-- Strict superlevel subset `{u : τ < q u}`. -/
def superlevelGt {N : Nat} (q : Fin N → Rat) (τ : Rat) : Fin N → Bool :=
  fun u => decide (τ < q u)

/-- Top-`K` prefix mask induced by an ordering `ord : Fin N → Fin N` with inverse `rank : Fin N → Fin N`. -/
def topKMask {N : Nat} (rank : Fin N → Fin N) (K : Nat) : Fin N → Bool :=
  fun u => decide ((rank u).val < K)

/-- Weighted subset reward `∑_{u ∈ S} q u`. -/
def subsetReward {N : Nat} (q : Fin N → Rat) (S : Fin N → Bool) : Rat :=
  sumFin (fun u => if S u then q u else 0)

/-- Depth-discounted tree reward `∑_{u ∈ S} γ^(depth u) * q u`. -/
def discountedSubsetReward {N : Nat} (q : Fin N → Rat) (depth : Fin N → Nat)
    (γ : Rat) (S : Fin N → Bool) : Rat :=
  sumFin (fun u => if S u then rpow γ (depth u) * q u else 0)

/-- Indicator that a target sequence `ω` matches a node's token path `path u`. -/
def pathMatches (ω p : List Nat) : Bool :=
  decide (ω.take p.length = p)

/-! ## Group 4 (`W3-9A`): `LogScaleIsometry` & Direct `log2_g` Bypass Half -/

/-- Direct rank-1 Gated DeltaNet matrix state step
    `S_{t+1} = g * S_t * (I - β k k^T) + β v k^T`. -/
def gdnDirectStep {d : Nat} (g β : Rat) (k v : Fin d → Rat)
    (S : Fin d → Fin d → Rat) : Fin d → Fin d → Rat :=
  fun i j =>
    let rowDot : Rat := dot (S i) k
    g * (S i j - β * rowDot * k j) + β * v i * k j

/-- Absorbed-decay scaled state step `(G, S_tilde) ↦ (g * G, S_tilde (I - β k k^T) + β (v / (g * G)) k^T)`. -/
def gdnAbsorbedStep {d : Nat} (g β : Rat) (k v : Fin d → Rat)
    (G : Rat) (St : Fin d → Fin d → Rat) : Rat × (Fin d → Fin d → Rat) :=
  let G' : Rat := g * G
  let St' : Fin d → Fin d → Rat := fun i j =>
    let rowDot : Rat := dot (St i) k
    (St i j - β * rowDot * k j) + β * (v i / G') * k j
  (G', St')

/-- Hard-flushed reset step when `g = 0`: resets scale `G' = 1` and stores fresh `β v k^T`. -/
def gdnResetFlushStep {d : Nat} (β : Rat) (k v : Fin d → Rat) : Rat × (Fin d → Fin d → Rat) :=
  (1, fun i j => β * v i * k j)

/-- Scale a `d × d` matrix by scalar `G`. -/
def scaleMat {d : Nat} (G : Rat) (S : Fin d → Fin d → Rat) : Fin d → Fin d → Rat :=
  fun i j => G * S i j

/-- Single GDN input step record for inductive trajectories. -/
structure GdnInput (d : Nat) where
  g : Rat
  β : Rat
  k : Fin d → Rat
  v : Fin d → Rat

/-- Run direct GDN recurrence over a finite input list. -/
def runGdnDirect {d : Nat} (S0 : Fin d → Fin d → Rat) : List (GdnInput d) → Fin d → Fin d → Rat
  | [] => S0
  | inp :: rest => runGdnDirect (gdnDirectStep inp.g inp.β inp.k inp.v S0) rest

/-- Run absorbed-decay GDN recurrence over a finite input list. -/
def runGdnAbsorbed {d : Nat} (G0 : Rat) (St0 : Fin d → Fin d → Rat) :
    List (GdnInput d) → Rat × (Fin d → Fin d → Rat)
  | [] => (G0, St0)
  | inp :: rest =>
      let (G1, St1) := gdnAbsorbedStep inp.g inp.β inp.k inp.v G0 St0
      runGdnAbsorbed G1 St1 rest

/-! ## Group 5 (`W3-1B`): `Roofline_C_bw` Scalar Self-Cancellation & `s_bw` Separation -/

/-- Generalized Kleinrock power objective `B / T^p`. -/
def kleinrockPow (B T : Rat) (p : Nat) : Rat := B / rpow T p

/-- Squared-`hypot` `Roofline_C_bw` Kleinrock power `B / ((s_bw * t_bw)^2 + (s_comp * t_comp)^2)`. -/
def rooflineCBwPower (B s_bw s_comp t_bw t_comp : Rat) : Rat :=
  B / ((s_bw * t_bw) * (s_bw * t_bw) + (s_comp * t_comp) * (s_comp * t_comp))

/-- Dense roofline squared-`hypot` power with `t_bw(B) = a` and `t_comp(B) = b * B`. -/
def denseRooflinePower (B s_bw s_comp a b : Rat) : Rat :=
  rooflineCBwPower B s_bw s_comp a (b * B)

/-! ## Group 6 (`W3-12B + W3-6A`): `D16CW`/`RM(2,4)` LUT, Free True `E8` Parity & `H4` 600-Cell -/

/-- Flat mask LUT byte size `(D / 8) * 2^(B_tot - k_sign)`. -/
def flatMaskLutBytes (D B_tot k_sign : Nat) : Nat :=
  (D / 8) * (2 ^ (B_tot - k_sign))

/-- Parity (XOR reduction) of a Boolean vector on `Fin n`. -/
def xorFin : {n : Nat} → (Fin n → Bool) → Bool
  | 0, _ => false
  | _ + 1, f => xor (f 0) (xorFin (fun i => f i.succ))

/-- Single `E8CW` coordinate value `(±1) * (1 or 3)` from sign bit `s` and peak mask bit `m`. -/
def e8cwCoord (s m : Bool) : Int :=
  (if s then (-1 : Int) else 1) * (if m then 3 else 1)

/-- 8D `E8CW` codeword vector in `{±1, ±3}^8`. -/
def e8cwVec (s m : Fin 8 → Bool) : Fin 8 → Int :=
  fun i => e8cwCoord (s i) (m i)

/-- Exact golden integer ring `ℤ[φ]` represented as `(a, b) ↦ a + b·φ` with `φ² = φ + 1`. -/
structure GoldenInt where
  a : Int
  b : Int
  deriving DecidableEq, Repr

/-- Addition in `ℤ[φ]`. -/
def GoldenInt.add (x y : GoldenInt) : GoldenInt := ⟨x.a + y.a, x.b + y.b⟩

/-- Negation in `ℤ[φ]`. -/
def GoldenInt.neg (x : GoldenInt) : GoldenInt := ⟨-x.a, -x.b⟩

/-- Multiplication in `ℤ[φ]` using `φ² = φ + 1`. -/
def GoldenInt.mul (x y : GoldenInt) : GoldenInt :=
  ⟨x.a * y.a + x.b * y.b, x.a * y.b + x.b * y.a + x.b * y.b⟩

/-- Squared Euclidean norm of a 4D vector over `ℤ[φ]`. -/
def goldenNormSq4 (v0 v1 v2 v3 : GoldenInt) : GoldenInt :=
  GoldenInt.add
    (GoldenInt.add (GoldenInt.mul v0 v0) (GoldenInt.mul v1 v1))
    (GoldenInt.add (GoldenInt.mul v2 v2) (GoldenInt.mul v3 v3))

/-- Golden ratio `φ = (0, 1)` and inverse `φ⁻¹ = φ - 1 = (-1, 1)` in `ℤ[φ]`. -/
def gZero : GoldenInt := ⟨0, 0⟩
def gOne : GoldenInt := ⟨1, 0⟩
def gTwo : GoldenInt := ⟨2, 0⟩
def gPhi : GoldenInt := ⟨0, 1⟩
def gPhiInv : GoldenInt := ⟨-1, 1⟩

/-- Apply a Boolean sign flip in `ℤ[φ]`. -/
def gSign (neg : Bool) (x : GoldenInt) : GoldenInt := if neg then GoldenInt.neg x else x

/-- Apply one of the 12 even permutations (`A_4`) to a 4-tuple over `ℤ[φ]`. -/
def a4Perm (p : Fin 12) (a b c d : GoldenInt) :
    GoldenInt × GoldenInt × GoldenInt × GoldenInt :=
  match p.val with
  | 0  => (a, b, c, d)
  | 1  => (a, c, d, b)
  | 2  => (a, d, b, c)
  | 3  => (b, a, d, c)
  | 4  => (b, c, a, d)
  | 5  => (b, d, c, a)
  | 6  => (c, a, b, d)
  | 7  => (c, b, d, a)
  | 8  => (c, d, a, b)
  | 9  => (d, a, c, b)
  | 10 => (d, b, a, c)
  | _  => (d, c, b, a)

/-- Explicit 120-vertex enumeration of the regular 600-cell (`H_4`) scaled by `2` in `ℤ[φ]^4`:
    `8` axis vertices `(±2, 0, 0, 0)`, `16` hypercube vertices `(±1, ±1, ±1, ±1)`, and `96`
    even-permutation (`A_4`) golden vertices `(±φ, ±1, ±φ⁻¹, 0)`. -/
def h4Vertices600 : List (GoldenInt × GoldenInt × GoldenInt × GoldenInt) :=
  let axis : List (GoldenInt × GoldenInt × GoldenInt × GoldenInt) :=
    [false, true].flatMap fun s =>
      let v := gSign s gTwo
      [(v, gZero, gZero, gZero), (gZero, v, gZero, gZero),
       (gZero, gZero, v, gZero), (gZero, gZero, gZero, v)]
  let cube : List (GoldenInt × GoldenInt × GoldenInt × GoldenInt) :=
    [false, true].flatMap fun s0 =>
      [false, true].flatMap fun s1 =>
        [false, true].flatMap fun s2 =>
          [false, true].map fun s3 =>
            (gSign s0 gOne, gSign s1 gOne, gSign s2 gOne, gSign s3 gOne)
  let a4List : List (Fin 12) :=
    [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩,
     ⟨4, by decide⟩, ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩,
     ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩]
  let golden : List (GoldenInt × GoldenInt × GoldenInt × GoldenInt) :=
    a4List.flatMap fun p =>
      [false, true].flatMap fun s0 =>
        [false, true].flatMap fun s1 =>
          [false, true].map fun s2 =>
            a4Perm p (gSign s0 gPhi) (gSign s1 gOne) (gSign s2 gPhiInv) gZero
  axis ++ cube ++ golden

/-! ## Group 7 (`P4A-1b`): `GDN-Fovea` Floor, Forget-Faster `κ > 1` & Memory Crossover -/

/-- Steady-state geometric quantization error variance `c * 4^(-b) / (1 - g^2)`. -/
def gdnSteadyVar (c g : Rat) (b : Nat) : Rat :=
  (c / rpow 4 b) / (1 - g * g)

/-- Total per-slot dynamic RAM `B_gdn + L * b_kv`. -/
def hybridSlotRam (B_gdn b_kv L : Rat) : Rat := B_gdn + L * b_kv

/-! ## Group 8 (`P5B-1`): Global Quantile Localized-Burst Blindness vs Sliding `min_window_margin` -/

/-- Convert `Fin n → Rat` into a `List Rat`. -/
def finToList : {n : Nat} → (Fin n → Rat) → List Rat
  | 0, _ => []
  | _ + 1, f => f 0 :: finToList (fun i => f i.succ)

/-- Insert a rational into an ascending sorted list. -/
def insertRat (x : Rat) : List Rat → List Rat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertRat x ys

/-- Constructive insertion sort on `List Rat`. -/
def sortRat : List Rat → List Rat
  | [] => []
  | x :: xs => insertRat x (sortRat xs)

/-- Constructive `(k + 1)`-th smallest order statistic `x_(k)` of `m : Fin L → Rat`. -/
def orderStat {L : Nat} (m : Fin L → Rat) (k : Nat) : Rat :=
  (sortRat (finToList m)).getD k 0

/-- Count of entries strictly below `θ` in `m : Fin L → Rat`. -/
def countLt {L : Nat} (m : Fin L → Rat) (θ : Rat) : Nat :=
  countTrue (fun i => decide (m i < θ))

/-- Sliding window mean of width `w` starting at index `t` (`t + w ≤ L`). -/
def windowMean {L : Nat} (m : Fin L → Rat) (w t : Nat) (ht : t + w ≤ L) : Rat :=
  sumFin (fun j : Fin w => m ⟨t + j.val, by omega⟩) / (w : Rat)

/-- Minimum sliding window mean (`min_window_margin`) over all `L - w + 1` contiguous windows. -/
def minWindowMargin {L : Nat} (m : Fin L → Rat) (w : Nat) (hwL : w ≤ L) : Rat :=
  minFinRat (n := L - w) (fun t : Fin (L - w + 1) =>
    windowMean m w t.val (by omega))

/-! ## Group 9 (`P5B-3`): `PoTAS` Exceedance-Quantile Affine Equivariance -/

/-- Exact `PoTAS` linear interpolation of upper-tail quantile `Q(1 - u)` from descending top-`M+1`
    scores `S : Fin (M + 1) → Rat` on a shard of total size `N`. -/
def interpTailQuantile {M : Nat} (S : Fin (M + 1) → Rat) (N u : Rat) : Rat :=
  let pos : Rat := rclamp (u * N - (1 : Rat) / 2) 0 (M : Rat)
  let loNat : Nat := Nat.min pos.floor.toNat M
  let hiNat : Nat := Nat.min (loNat + 1) M
  let frac : Rat := pos - (loNat : Rat)
  (1 - frac) * S ⟨loNat, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩ +
    frac * S ⟨hiNat, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩

/-- Positive-head protection lower exceedance cutoff `p_lo = (skip + 1/2) / min(N_A, N_B)`. -/
def potasPLo (skip : Nat) (N_A N_B : Rat) : Rat :=
  ((skip : Rat) + (1 : Rat) / 2) / rmin N_A N_B

/-- Weighted mean `∑ w_i x_i / ∑ w_i`. -/
def wlsMean {G : Nat} (w x : Fin G → Rat) : Rat :=
  sumFin (fun i => w i * x i) / sumFin w

/-- Weighted centered variance `∑ w_i (x_i - μ_x)^2`. -/
def wlsVar {G : Nat} (w x : Fin G → Rat) : Rat :=
  let mx := wlsMean w x
  sumFin (fun i => w i * (x i - mx) * (x i - mx))

/-- Weighted centered covariance `∑ w_i (x_i - μ_x) (y_i - μ_y)`. -/
def wlsCov {G : Nat} (w x y : Fin G → Rat) : Rat :=
  let mx := wlsMean w x
  let my := wlsMean w y
  sumFin (fun i => w i * (x i - mx) * (y i - my))

/-- Weighted OLS slope `Cov_w(x, y) / Var_w(x)`. -/
def wlsSlope {G : Nat} (w x y : Fin G → Rat) : Rat :=
  wlsCov w x y / wlsVar w x

/-- Weighted OLS intercept `μ_y - slope * μ_x`. -/
def wlsIntercept {G : Nat} (w x y : Fin G → Rat) : Rat :=
  wlsMean w y - wlsSlope w x y * wlsMean w x

/-! ## Group 10 (`P6B`): Hyperbolic-Aging `BoPF` & Heterogeneous Comparative-Advantage Makespan -/

/-- Clamped linear aging `max(e_min, e - α * w)`. -/
def linAge (e e_min α w : Rat) : Rat := rmax e_min (e - α * w)

/-- Non-clamping hyperbolic aging `e / (1 + w / T)` (`fast-worker`). -/
def hypAge (e T w : Rat) : Rat := e / (1 + w / T)

/-- `BoPF` promotion band (`0` if `jumps ≥ max_jumps` or `w ≥ max_wait`, else `1`). -/
def bopfBand (jumps max_jumps : Nat) (w max_wait : Rat) : Nat :=
  if (0 < max_jumps ∧ max_jumps ≤ jumps) ∨ (0 < max_wait ∧ max_wait ≤ w) then 0 else 1

/-- Processor `A` load under fractional assignment `x : Fin N → Rat`. -/
def loadA {N : Nat} (cA x : Fin N → Rat) : Rat := sumFin (fun i => x i * cA i)

/-- Processor `G` load under fractional assignment `x : Fin N → Rat`. -/
def loadG {N : Nat} (cG x : Fin N → Rat) : Rat := sumFin (fun i => (1 - x i) * cG i)

/-- 2-processor makespan `max(loadA, loadG)`. -/
def heteroMakespan {N : Nat} (cA cG x : Fin N → Rat) : Rat :=
  rmax (loadA cA x) (loadG cG x)

/-- Valid fractional assignment `∀ i, 0 ≤ x i ≤ 1`. -/
def IsValidFrac {N : Nat} (x : Fin N → Rat) : Prop :=
  ∀ i : Fin N, 0 ≤ x i ∧ x i ≤ 1

/-- Discrete 0-1 prefix assignment `{0 .. k-1} → A`, `{k .. N-1} → G`. -/
def prefixAssign (N k : Nat) : Fin N → Rat :=
  fun i => if i.val < k then 1 else 0

/-- Discrete Boolean schedule converted to `0`/`1` assignment. -/
def boolToAssign {N : Nat} (s : Fin N → Bool) : Fin N → Rat :=
  fun i => if s i then 1 else 0

/-! ## Group 11 (`Notes L1–L3`): `int8_ef4` Moments, Sticky-Error Monad & 2-Way Block-LDLQ -/

/-- Exact rational piecewise cell endpoints `(a_k, b_k)` on `[-1/2, +1/2]` for `int8_ef4`
    level `k ∈ {-7, ..., +7}` with denominator `d`. -/
def ef4CellLo (d : Nat) (k : Int) : Rat :=
  if k = -7 then -((1 : Rat) / 2)
  else rmax (-((1 : Rat) / 2)) ((2 * k - 1 : Rat) / (2 * (d : Rat)))

def ef4CellHi (d : Nat) (k : Int) : Rat :=
  if k = 7 then (1 : Rat) / 2
  else rmin ((1 : Rat) / 2) ((2 * k + 1 : Rat) / (2 * (d : Rat)))

/-- Exact rational `int8_ef4` cross-moment `E[r · r_hat] = ∑_{k=-7}^{7} ∫_{a_k}^{b_k} r · r_hat_k dr`. -/
def ef4CrossMoment (γ : Rat) (d : Nat) : Rat :=
  sumFin (n := 15) (fun idx : Fin 15 =>
    let k : Int := (idx.val : Int) - 7
    let a := ef4CellLo d k
    let b := ef4CellHi d k
    let rhat := γ * ((k : Rat) / (d : Rat))
    if a < b then rhat * ((b * b - a * a) / 2) else 0)

/-- Exact rational `int8_ef4` effective restoration slope `α_ef = E[r · r_hat] / (1/12)`. -/
def ef4CellAlpha (γ : Rat) (d : Nat) : Rat :=
  12 * ef4CrossMoment γ d

/-- Exact rational `int8_ef4` 1-step MSE `E[(r - r_hat)^2] = ∑_{k=-7}^{7} ∫_{a_k}^{b_k} (r - r_hat_k)^2 dr`. -/
def ef4CellMSE (γ : Rat) (d : Nat) : Rat :=
  sumFin (n := 15) (fun idx : Fin 15 =>
    let k : Int := (idx.val : Int) - 7
    let a := ef4CellLo d k
    let b := ef4CellHi d k
    let rhat := γ * ((k : Rat) / (d : Rat))
    let da := a - rhat
    let db := b - rhat
    if a < b then (db * db * db - da * da * da) / 3 else 0)

/-- Grammar matcher with explicit absorbing `poisoned` sticky-error state (`llguidance` `BUG-GRAM-2`). -/
inductive StickyState (Q : Type) where
  | ok (cur : Q) (undo : List Q)
  | poisoned
  deriving DecidableEq, Repr

/-- Deterministic grammar automaton with validity predicate `accept`. -/
structure GrammarAutomaton (Q Tok : Type) where
  accept : Q → Tok → Bool
  step : Q → Tok → Q

/-- Unguarded `consume_token`: poisons the matcher irreversibly on any invalid token. -/
def unsafeConsume {Q Tok : Type} (G : GrammarAutomaton Q Tok)
    (st : StickyState Q) (t : Tok) : StickyState Q :=
  match st with
  | .poisoned => .poisoned
  | .ok q undo =>
      if G.accept q t then .ok (G.step q t) (q :: undo) else .poisoned

/-- Guarded `try_consume_tokens([t])`: returns `(accepted, st')`, leaving `st` unpoisoned on reject. -/
def safeTryConsume {Q Tok : Type} (G : GrammarAutomaton Q Tok)
    (st : StickyState Q) (t : Tok) : Bool × StickyState Q :=
  match st with
  | .poisoned => (false, .poisoned)
  | .ok q undo =>
      if G.accept q t then (true, .ok (G.step q t) (q :: undo)) else (false, .ok q undo)

/-- Single-step rollback: pops the undo stack on `.ok`, but `.poisoned` is absorbing! -/
def stickyRollback {Q : Type} : StickyState Q → StickyState Q
  | .poisoned => .poisoned
  | .ok q [] => .ok q []
  | .ok _ (prev :: rest) => .ok prev rest

/-- Multi-step rollback (`k` pops). -/
def stickyRollbackN {Q : Type} : Nat → StickyState Q → StickyState Q
  | 0, st => st
  | k + 1, st => stickyRollbackN k (stickyRollback st)

/-- Apply a token list via `safeTryConsume`, returning `(acceptedCount, finalState)`. -/
def runSafeTryList {Q Tok : Type} (G : GrammarAutomaton Q Tok) :
    StickyState Q → List Tok → Nat × StickyState Q
  | st, [] => (0, st)
  | st, t :: ts =>
      let (ok, st1) := safeTryConsume G st t
      let (cnt, st2) := runSafeTryList G st1 ts
      ((if ok then 1 else 0) + cnt, st2)

/-- 2-block SPD Block-LDLQ forward Schur-trace cost (`block 0` compensated by `block 1`). -/
def blockLdlqJFwd (h0 h1 c v0 v1 : Rat) : Rat :=
  v0 * (h0 - (c * c) / h1) + v1 * h1

/-- 2-block SPD Block-LDLQ backward Schur-trace cost (`block 1` compensated by `block 0`). -/
def blockLdlqJBwd (h0 h1 c v0 v1 : Rat) : Rat :=
  v0 * h0 + v1 * (h1 - (c * c) / h0)

/-- 0-byte 2-way per-projection selector `min(J_fwd, J_bwd)`. -/
def blockLdlqJTwoWay (h0 h1 c v0 v1 : Rat) : Rat :=
  rmin (blockLdlqJFwd h0 h1 c v0 v1) (blockLdlqJBwd h0 h1 c v0 v1)

end Wave3GapsPure
