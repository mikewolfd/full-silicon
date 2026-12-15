import Init.Data.Rat

/-!
# StealPivotsDefs
Shared Pure-`Init` definitions (`Init.Data.Rat` only — ZERO Mathlib, ZERO `sorry`,
ZERO `partial def`) for the 6 post-audit `/steal` pivot theorem families (`fs-eb77`):
  1. TurboQuant (`Q3_LM + 1b QJL`) distractor-variance inflation vs 0-bit optimal
     shrinkage `gamma_K* = 1 / (1 - D_LM)` (`fs-59y2`).
  2. Positive `SplitZip-Top15-Sentinel` bit-exact BF16 round-trip, zero-immunity,
     and storage crossovers vs `LoomKV v1` and `SplitZip Top-16` (`fs-8mfo` / `fs-ppfk`).
  3. Zero-LUT progressive `OSQ-(4+4+2)` 2-term split-query `SDOT` exactness,
     `254×` error separation vs 1-term `q_i8`, and uniform-grid rep-tile refinement (`fs-sh6e`).
  4. BM25 per-block `min(EF128, OptPFD128)` crossover and 1-bit selector dominance (`fs-u9va`).
  5. `CELT` unit-norm clamping closed-form excess `(1 - s)^2`, Layer-1 isotropic PLE
     variance-amplification negative control, and FP32 `8 -> 4b` exponent-only cap (`fs-8mfo` / `fs-5s1e`).
  6. 1-pass zero-pad odd-`r` orthogonal rotations `R_{r,l} = (Q_r ⊗ I_{2^l})(I_r ⊗ H_{2^l}) S`:
     exact Paley `H_12`, first-principles `2^m`-sign Rademacher 4th-moment identity,
     `k`-sparse kurtosis & `l_inf` flattening bounds vs Haar `O(d)` and unmixed FWHT (`fs-tae7` / `fs-8ah3` / `fs-e3gd`).
-/

namespace StealPivots

/-! ## Section 0: Core Pure-`Init` Rational & Vector Primitives -/

/-- Exact rational absolute value. -/
def rabs (x : Rat) : Rat :=
  if 0 ≤ x then x else -x

/-- Exact rational maximum of two values. -/
def rmax (a b : Rat) : Rat :=
  if a ≤ b then b else a

/-- Exact rational maximum of four values. -/
def rmax4 (a b c d : Rat) : Rat :=
  rmax (rmax a b) (rmax c d)

/-- Exact finite-dimensional inner product over `List Rat`. -/
def vdot : List Rat → List Rat → Rat
  | x :: xs, y :: ys => x * y + vdot xs ys
  | _, _ => 0

/-- Exact squared Euclidean norm `‖x‖²` over `List Rat`. -/
def vnorm2 (x : List Rat) : Rat :=
  vdot x x

/-- Exact `ℓ_1` norm `∑ |x_i|` over `List Rat`. -/
def vnorm1 : List Rat → Rat
  | [] => 0
  | x :: xs => rabs x + vnorm1 xs

/-- Exact coordinate sum `∑ x_i` over `List Rat`. -/
def vsum : List Rat → Rat
  | [] => 0
  | x :: xs => x + vsum xs

/-- Exact fourth-moment sum `∑ x_i^4` over `List Rat`. -/
def vsum4 : List Rat → Rat
  | [] => 0
  | x :: xs => x * x * x * x + vsum4 xs

/-- Componentwise vector addition over `List Rat`. -/
def vadd : List Rat → List Rat → List Rat
  | x :: xs, y :: ys => (x + y) :: vadd xs ys
  | _, _ => []

/-- Componentwise vector subtraction over `List Rat`. -/
def vsub : List Rat → List Rat → List Rat
  | x :: xs, y :: ys => (x - y) :: vsub xs ys
  | _, _ => []

/-- Scalar-vector multiplication over `List Rat`. -/
def vscale (c : Rat) : List Rat → List Rat
  | [] => []
  | x :: xs => (c * x) :: vscale c xs

/-- Exact integer inner product (`int8 × int8 -> int32` `SDOT` model). -/
def vdotInt : List Int → List Int → Int
  | x :: xs, y :: ys => x * y + vdotInt xs ys
  | _, _ => 0

/-- Lift an integer vector into `List Rat`. -/
def vratOfInt : List Int → List Rat
  | [] => []
  | x :: xs => (x : Rat) :: vratOfInt xs

/-- Count of nonzero coordinates (`ℓ_0` support cardinality) of a `List Rat`. -/
def vsuppCount : List Rat → Nat
  | [] => 0
  | x :: xs => (if x = 0 then 0 else 1) + vsuppCount xs

/-- Sum of `f 0 + f 1 + ... + f (n - 1)` over `Rat`. -/
def sumRange (f : Nat → Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => sumRange f n + f n

/-- Sum over `Fin n` in `Rat`. -/
def sumFin {n : Nat} (f : Fin n → Rat) : Rat :=
  sumRange (fun i => if h : i < n then f ⟨i, h⟩ else 0) n

/-- Sum of `f 0 + f 1 + ... + f (n - 1)` over `Int`. -/
def sumRangeInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumRangeInt f n + f n

/-- Sum over `Fin n` in `Int`. -/
def sumFinInt {n : Nat} (f : Fin n → Int) : Int :=
  sumRangeInt (fun i => if h : i < n then f ⟨i, h⟩ else 0) n

/-- Flatten `(i : Nat) → i < n → α` into a `List α` of length `k ≤ n`. -/
def listOfFinAux {α : Type} {n : Nat} (f : Fin n → α) : (k : Nat) → k ≤ n → List α
  | 0, _ => []
  | k + 1, hk => listOfFinAux f k (Nat.le_of_succ_le hk) ++ [f ⟨k, hk⟩]

/-- Ordered list `[f 0, f 1, ..., f (n - 1)]` for `f : Fin n → α`. -/
def listOfFin {α : Type} {n : Nat} (f : Fin n → α) : List α :=
  listOfFinAux f n (Nat.le_refl n)

/-! ## Section 1: Family 1 — TurboQuant (`Q3_LM + 1b QJL`) vs 0-Bit `gamma_K*` (`fs-59y2`) -/

/-- Exact 0-bit unbiased rescaling factor `gamma_K* = 1 / (1 - D_LM)` for an MMSE-optimal
    Lloyd-Max quantizer with relative MSE distortion `D_LM ∈ (0, 1)`. -/
def gammaKStar (D : Rat) : Rat :=
  1 / (1 - D)

/-- Orthogonal-distractor (`s = ⟨q, k⟩ = 0`) inner-product variance of bare `Q_b` on `S^{d-1}`
    with Lloyd-Max distortion `D` and finite-`d` radial fluctuation variance `sig2 = Var(⟨k, k_hat⟩)`. -/
def varBare0 (d : Nat) (D sig2 : Rat) : Rat :=
  (D * (1 - D) - sig2) / ((d : Rat) - 1)

/-- Orthogonal-distractor (`s = 0`) inner-product variance of 0-bit debiased `gamma_K* * Q_b`. -/
def varGammaStar0 (d : Nat) (D sig2 : Rat) : Rat :=
  (D * (1 - D) - sig2) / (((1 - D) * (1 - D)) * ((d : Rat) - 1))

/-- Orthogonal-distractor (`s = 0`) inner-product variance of TurboQuant (`Q_b + 1-bit QJL`),
    parameterized by the QJL variance constant `c_qjl` (`= π/2`, with Archimedes bracket `223/142 ≤ c_qjl ≤ 11/7`). -/
def varTQ0 (d : Nat) (D sig2 c_qjl : Rat) : Rat :=
  (c_qjl * D - varBare0 d D sig2) / (d : Rat)

/-- Exact inner-product MSE of bare `Q_b` at squared query-key alignment `s2 = ⟨q, k⟩² ∈ [0, 1]`. -/
def mseBare (d : Nat) (D sig2 s2 : Rat) : Rat :=
  s2 * (D * D + sig2) + (1 - s2) * varBare0 d D sig2

/-- Exact inner-product MSE of 0-bit debiased `gamma_K* * Q_b` at squared alignment `s2 = ⟨q, k⟩²`. -/
def mseGammaStar (d : Nat) (D sig2 s2 : Rat) : Rat :=
  s2 * (sig2 / ((1 - D) * (1 - D))) + (1 - s2) * varGammaStar0 d D sig2

/-- Exact inner-product MSE (= variance, since unbiased) of TurboQuant (`Q_b + 1-bit QJL`)
    at squared alignment `s2 = ⟨q, k⟩²` using exact Law of Total Variance `E[⟨q, r⟩²] = mseBare`. -/
def mseTQ (d : Nat) (D sig2 s2 c_qjl : Rat) : Rat :=
  (c_qjl * D - mseBare d D sig2 s2) / (d : Rat)

/-! ## Section 2: Family 2 — Positive `SplitZip-Top15-Sentinel` (`fs-8mfo` / `fs-ppfk`) -/

/-- BF16 sign bit (`bit 15`, masked to `{0, 1}`). -/
def bf16Sign (w : Nat) : Nat := (w / 32768) % 2

/-- BF16 8-bit exponent (`bits 14..7`). -/
def bf16Exp (w : Nat) : Nat := (w / 128) % 256

/-- BF16 7-bit mantissa (`bits 6..0`). -/
def bf16Mant (w : Nat) : Nat := w % 128

/-- Contiguous 8-bit `(sign << 7) | mantissa` byte stored verbatim in SplitZip. -/
def bf16SignMant (w : Nat) : Nat := bf16Sign w * 128 + bf16Mant w

/-- Reassemble a 16-bit BF16 word from an 8-bit exponent and an 8-bit sign+mantissa byte. -/
def bf16FromParts (exp sm : Nat) : Nat :=
  (sm / 128) * 32768 + exp * 128 + (sm % 128)

/-- Linear lookup of exponent `e` in the first `k` slots of a 15-entry dictionary. -/
def dictLookup15Aux (dict : Fin 15 → Nat) (e : Nat) : (k : Nat) → k ≤ 15 → Option (Fin 15)
  | 0, _ => none
  | k + 1, hk =>
      match dictLookup15Aux dict e k (Nat.le_of_succ_le hk) with
      | some idx => some idx
      | none =>
          if dict ⟨k, hk⟩ = e then some ⟨k, hk⟩ else none

/-- Register-pinned `Top-15` exponent lookup (`some idx` for `idx : Fin 15`, `none` for sentinel `15`). -/
def dictLookup15 (dict : Fin 15 → Nat) (e : Nat) : Option (Fin 15) :=
  dictLookup15Aux dict e 15 (Nat.le_refl 15)

/-- Encoded per-element `SplitZip-Top15-Sentinel` record:
    4-bit nibble (`0..14` = dict hit, `15` = sentinel), verbatim 8-bit sign+mantissa,
    and optional raw 8-bit escape exponent when `nib = 15`. -/
structure SZ15Code where
  nib : Nat
  sm : Nat
  esc : Option Nat
  deriving DecidableEq

/-- Encode a 16-bit BF16 word with `SplitZip-Top15-Sentinel`. -/
def sz15EncodeWord (dict : Fin 15 → Nat) (w : Nat) : SZ15Code :=
  let e := bf16Exp w
  let sm := bf16SignMant w
  match dictLookup15 dict e with
  | some idx => { nib := idx.val, sm := sm, esc := none }
  | none => { nib := 15, sm := sm, esc := some e }

/-- Decode a `SplitZip-Top15-Sentinel` record back to a 16-bit BF16 word. -/
def sz15DecodeWord (dict : Fin 15 → Nat) (c : SZ15Code) : Nat :=
  let e :=
    if h : c.nib < 15 then dict ⟨c.nib, h⟩
    else match c.esc with
      | some raw => raw
      | none => 0
  bf16FromParts e c.sm

/-- Exact bit cost of one encoded `SplitZip-Top15-Sentinel` element with per-escape overhead `c_esc`. -/
def sz15WordBits (c_esc : Nat) (c : SZ15Code) : Nat :=
  12 + if c.nib = 15 then c_esc else 0

/-- Count of escaping elements in a sequence of 8-bit BF16 exponents under `dict`. -/
def sz15EscapeCount (dict : Fin 15 → Nat) : List Nat → Nat
  | [] => 0
  | e :: es => (match dictLookup15 dict e with | some _ => 0 | none => 1) + sz15EscapeCount dict es

/-- Replace selected positions (where `mask` is `true`) with exact zero exponent `0x00`. -/
def injectZeros : List Bool → List Nat → List Nat
  | true :: ms, _ :: es => 0 :: injectZeros ms es
  | false :: ms, e :: es => e :: injectZeros ms es
  | [], es => es
  | _, [] => []

/-- Asymptotic per-element bit-rate of `SplitZip-Top15-Sentinel` with escape cost `c_esc` bits/escape. -/
def sz15Bits (c_esc eps15 : Rat) : Rat :=
  12 + c_esc * eps15

/-- Asymptotic per-element bit-rate of `LoomKV v1` (`11 + 8 * e7` bits/elem = `1.375 + e7` B/elem). -/
def loomV1Bits (e7 : Rat) : Rat :=
  11 + 8 * e7

/-- Asymptotic per-element bit-rate of `SplitZip Top-16` (`12 + 24 * e16` bits/elem = `1.5 + 3 * e16` B/elem). -/
def sz16Bits (e16 : Rat) : Rat :=
  12 + 24 * e16

/-! ## Section 3: Family 3 — Zero-LUT Progressive `OSQ-(4+4+2)` 2-Term `SDOT` (`fs-sh6e`) -/

/-- Cell width `2R / 2^b` of a uniform `b`-bit mid-riser quantizer on `[-R, R]`. -/
def osqWidth (R : Rat) (b : Nat) : Rat :=
  (2 * R) / ((2 ^ b : Nat) : Rat)

/-- Lower endpoint `-R + u * Δ_b` of cell `u` in a `b`-bit uniform mid-riser grid. -/
def osqCellLo (R : Rat) (b u : Nat) : Rat :=
  -R + (u : Rat) * osqWidth R b

/-- Upper endpoint `-R + (u + 1) * Δ_b` of cell `u` in a `b`-bit uniform mid-riser grid. -/
def osqCellHi (R : Rat) (b u : Nat) : Rat :=
  -R + ((u + 1 : Nat) : Rat) * osqWidth R b

/-- Midpoint `-R + (u + 1/2) * Δ_b` of cell `u` in a `b`-bit uniform mid-riser grid. -/
def osqCellMid (R : Rat) (b u : Nat) : Rat :=
  -R + ((2 * u + 1 : Nat) : Rat) * (osqWidth R b / 2)

/-- Exact uniform-cell MSE `Δ_b² / 12` of a `b`-bit uniform mid-riser quantizer on `[-R, R]`. -/
def osqUniformCellMSE (R : Rat) (b : Nat) : Rat :=
  osqWidth R b * osqWidth R b / 12

/-- Tier-2 (`4 + 4 = 8`-bit) unsigned code from coarse `c0 ∈ [0, 15]` and fine `c1 ∈ [0, 15]`. -/
def osqCode8 (c0 c1 : Nat) : Nat :=
  16 * c0 + c1

/-- Tier-3 (`4 + 4 + 2 = 10`-bit) unsigned code from `(c0, c1, c2)`. -/
def osqCode10 (c0 c1 c2 : Nat) : Nat :=
  4 * osqCode8 c0 c1 + c2

/-- Signed `int8` byte `b_hi = u8 - 128 ∈ [-128, 127]` used directly in `vdotq_s32` (`SDOT`). -/
def osqByteHi (c0 c1 : Nat) : Int :=
  (osqCode8 c0 c1 : Int) - 128

/-- Progressive vector reconstruction at 8-bit (`4 + 4`) from `(c0, c1)` planes. -/
def osqVec8 (R : Rat) : List (Nat × Nat × Nat) → List Rat
  | [] => []
  | (c0, c1, _) :: rest => osqCellMid R 8 (osqCode8 c0 c1) :: osqVec8 R rest

/-- Progressive vector reconstruction at 10-bit (`4 + 4 + 2`) from `(c0, c1, c2)` planes. -/
def osqVec10 (R : Rat) : List (Nat × Nat × Nat) → List Rat
  | [] => []
  | (c0, c1, c2) :: rest => osqCellMid R 10 (osqCode10 c0 c1 c2) :: osqVec10 R rest

/-- Extract signed `int8` `b_hi` list from progressive `(c0, c1, c2)` planes. -/
def osqPlaneHi : List (Nat × Nat × Nat) → List Int
  | [] => []
  | (c0, c1, _) :: rest => osqByteHi c0 c1 :: osqPlaneHi rest

/-- Extract 2-bit fine plane `c2` as `List Int` from progressive `(c0, c1, c2)` planes. -/
def osqPlaneC2 : List (Nat × Nat × Nat) → List Int
  | [] => []
  | (_, _, c2) :: rest => (c2 : Int) :: osqPlaneC2 rest

/-- 2-term split-query reconstruction `q = s_hi * q_hi + s_lo * q_lo`. -/
def splitQueryVec (s_hi s_lo : Rat) (q_hi q_lo : List Int) : List Rat :=
  vadd (vscale s_hi (vratOfInt q_hi)) (vscale s_lo (vratOfInt q_lo))

/-! ## Section 4: Family 4 — BM25 Per-Block `min(EF128, OptPFD128)` (`fs-u9va`) -/

/-- Exact `Elias-Fano(128)` block bit cost:
    `h_ef`-bit header + `128 * l` lower bits + `128` unary stop bits + `q = ⌊U / 2^l⌋` unary zeros. -/
def ef128Bits (h_ef l q : Nat) : Nat :=
  h_ef + 128 * (l + 1) + q

/-- Exact `OptPFD128` block bit cost (matching `BM25DominanceSpec`):
    `16`-bit packed header + `128 * b` base payload + `e` exceptions at `(8 + b_exc)` bits each. -/
def optpfd128Bits (b b_exc e : Nat) : Nat :=
  16 + 128 * b + e * (8 + b_exc)

/-- Per-block 1-bit selector `min(EF128, OptPFD128)` bit cost. -/
def sel128Bits (h_ef l q b b_exc e : Nat) : Nat :=
  1 + min (ef128Bits h_ef l q) (optpfd128Bits b b_exc e)

/-- Total corpus bits under monolithic `EF128` across a list of `(ef_i, pfd_i)` block costs. -/
def corpusEFBits : List (Nat × Nat) → Nat
  | [] => 0
  | (ef, _) :: rest => ef + corpusEFBits rest

/-- Total corpus bits under monolithic `OptPFD128` across a list of `(ef_i, pfd_i)` block costs. -/
def corpusPFDBits : List (Nat × Nat) → Nat
  | [] => 0
  | (_, pfd) :: rest => pfd + corpusPFDBits rest

/-- Total corpus bits under the 1-bit per-block selector `1 + min(ef_i, pfd_i)`. -/
def corpusSelBits : List (Nat × Nat) → Nat
  | [] => 0
  | (ef, pfd) :: rest => (1 + min ef pfd) + corpusSelBits rest

/-- Total raw bits saved by `EF128` over `OptPFD128` on blocks where `ef_i < pfd_i`. -/
def corpusEFWinSavings : List (Nat × Nat) → Nat
  | [] => 0
  | (ef, pfd) :: rest => (if ef < pfd then pfd - ef else 0) + corpusEFWinSavings rest

/-- Total raw bits saved by `OptPFD128` over `EF128` on blocks where `pfd_i < ef_i`. -/
def corpusPFDWinSavings : List (Nat × Nat) → Nat
  | [] => 0
  | (ef, pfd) :: rest => (if pfd < ef then ef - pfd else 0) + corpusPFDWinSavings rest

/-! ## Section 5: Family 5 — `CELT` Closed-Form Excess & FP32 Exponent Ceiling (`fs-8mfo` / `fs-5s1e`) -/

/-- Relative MSE of rescaling an MMSE-optimal quantizer (`α = 1 - ε`, `ν² = ε(1 - ε)`) by `γ`. -/
def relMseLM (eps γ : Rat) : Rat :=
  (1 - γ * (1 - eps)) * (1 - γ * (1 - eps)) + γ * γ * eps * (1 - eps)

/-- IEEE-754 binary32 (`FP32`: 1 sign + 8 exp + 23 mantissa = 32b) lossless exponent-only bit-rate. -/
def fp32ExpOnlyBits (b_exp c_esc eps : Rat) : Rat :=
  24 + b_exp + c_esc * eps

/-- IEEE-754 `BF16` (1 sign + 8 exp + 7 mantissa = 16b) lossless exponent-only bit-rate. -/
def bf16ExpOnlyBits (b_exp c_esc eps : Rat) : Rat :=
  8 + b_exp + c_esc * eps

/-! ## Section 6: Family 6 — 1-Pass Odd-`r` Orthogonal Rotations & Paley `H_12` (`fs-tae7` / `fs-8ah3` / `fs-e3gd`) -/

/-- Canonical flat Householder `Q_3 = I_3 - (2/3) 1 1^T`. -/
def q3Mat (i j : Fin 3) : Rat :=
  if i = j then (1 : Rat) / 3 else -(2 : Rat) / 3

/-- Exact rational `O(5)` circulant `Q5_circ = circ(-6, 3, 2, 6, 6) / 11`. -/
def q5CircMat (i j : Fin 5) : Rat :=
  match (j.val + 5 - i.val) % 5 with
  | 0 => -(6 : Rat) / 11
  | 1 => (3 : Rat) / 11
  | 2 => (2 : Rat) / 11
  | 3 => (6 : Rat) / 11
  | _ => (6 : Rat) / 11

/-- Householder `Q5_hh = I_5 - (2/5) 1 1^T`. -/
def q5HHMat (i j : Fin 5) : Rat :=
  if i = j then (3 : Rat) / 5 else -(2 : Rat) / 5

/-- Identity matrix `I_r` (unmixed block FWHT baseline). -/
def idMat {r : Nat} (i j : Fin r) : Rat :=
  if i = j then 1 else 0

/-- Quadratic residues modulo 11: `{1, 3, 4, 5, 9}`. -/
def isQR11 (k : Nat) : Bool :=
  k == 1 || k == 3 || k == 4 || k == 5 || k == 9

/-- Exact integer Paley Hadamard matrix `H_12 ∈ {±1}^{12 × 12}` constructed from `QR_11`. -/
def paleyH12Int (i j : Fin 12) : Int :=
  if i.val = 0 ∨ j.val = 0 then 1
  else
    let diff := (j.val + 11 - i.val) % 11
    if diff = 0 then -1
    else if isQR11 diff then 1
    else -1

/-- Exact rational squared-entry matrix of normalized Paley `H_12 / √12` (`(H_12)_{ij}² = 1/12`). -/
def paleyH12Sq (_ _ : Fin 12) : Rat :=
  (1 : Rat) / 12

/-- Entrywise squared matrix of a rational matrix `Q`. -/
def matSq {r : Nat} (Q : Fin r → Fin r → Rat) (i j : Fin r) : Rat :=
  Q i j * Q i j

/-- Column 4th-moment `ρ_4(Q, b) = ∑_a Q_{a b}^4` expressed from `Qsq a b = Q_{a b}^2`. -/
def matCol4Norm {r : Nat} (Qsq : Fin r → Fin r → Rat) (b : Fin r) : Rat :=
  sumFin (fun a => Qsq a b * Qsq a b)

/-- Exact `2^m`-sign hypercube average `E_{S ∈ {±1}^m}[(acc + ∑_i S_i c_i)^4]` defined
    directly by branching over every sign `+1` and `-1` with weight `1/2` (no probability axioms). -/
def rademacherMean4Aux (acc : Rat) : List Rat → Rat
  | [] => acc * acc * acc * acc
  | c :: cs => (rademacherMean4Aux (acc + c) cs + rademacherMean4Aux (acc - c) cs) / 2

/-- Exact uniform Rademacher 4th moment `E_{S ∈ {±1}^m}[(∑_i S_i c_i)^4]`. -/
def rademacherMean4 (cs : List Rat) : Rat :=
  rademacherMean4Aux 0 cs

/-- Flattened row `(a, u)` coefficients `Q_num(a, b) * H_int(u, v) * x(b, v)` of the
    factorized unnormalized operator `(Q_num ⊗ H_int)` acting on `x : Fin r → Fin n → Rat`. -/
def factorizedRowCoeffs {r n : Nat}
    (Q_num : Fin r → Fin r → Rat)
    (H_int : Fin n → Fin n → Int)
    (x : Fin r → Fin n → Rat)
    (a : Fin r) (u : Fin n) : List Rat :=
  (listOfFin (fun b : Fin r =>
    listOfFin (fun v : Fin n => Q_num a b * (H_int u v : Rat) * x b v))).flatten

/-- Exact normalized kurtosis `d · E_S[‖R S x‖_4^4]` of the factorized rotation
    `R = (Q ⊗ I_n)(I_r ⊗ H_n) S` with squared entries `Qsq a b` and block energies/4th-moments `(E, F)`. -/
def factorizedKurtosis {r : Nat} (Qsq : Fin r → Fin r → Rat) (E F : Fin r → Rat) : Rat :=
  3 * (r : Rat) * sumFin (fun a =>
    let p := sumFin (fun b => Qsq a b * E b)
    p * p) -
  2 * (r : Rat) * sumFin (fun b => matCol4Norm Qsq b * F b)

/-- Ideal Haar `O(d)` spherical 4-design kurtosis `E_{U ~ Haar}[d ‖U x‖_4^4] = 3d / (d + 2)`. -/
def haarKurtosis (d : Nat) : Rat :=
  (3 * (d : Rat)) / ((d : Rat) + 2)

/-- Unnormalized signed action `((Q_num ⊗ H_int) (S ⊙ x))_{(a, u)}`. -/
def factorizedUnnormApply {r n : Nat}
    (Q_num : Fin r → Fin r → Rat)
    (H_int : Fin n → Fin n → Int)
    (S : Fin r → Fin n → Int)
    (x : Fin r → Fin n → Rat)
    (a : Fin r) (u : Fin n) : Rat :=
  sumFin (fun b => sumFin (fun v => Q_num a b * (H_int u v : Rat) * (S b v : Rat) * x b v))

end StealPivots
