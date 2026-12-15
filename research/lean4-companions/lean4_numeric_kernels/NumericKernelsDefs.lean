import ExactPrelude

/-!
# NumericKernelsDefs
Pure-`Init` (ZERO Mathlib) mathematical definitions for Wave-3 Core-1 (`W3-Core-1`):
- `U8.1`: Exact upward-rounding grid (`ceilGrid`) vs. ties-to-even (`rtnGrid`),
  Perturbed Top-$K$ boundary-band polishing, Stage-2 rerank recall ceiling,
  and squared-rational $\ell_2$-vs-$\ell_1$ crest bounds.
- `U8.2`: Symbolic precision-$p$ IEEE-754 binade freeze/escape, `BitVec 32` IEEE-754
  total order (`Hist11Exact`), `BitVec 16` IEEE-754 decoder + exact $2^{-k}$ exponent shift
  + `MaxAbsRMSNorm`, SWAR packed-lane arithmetic `(2a)/(2b)`, and 3-op vs. 2-op unsigned
  `FP4 E2M1` finite ISA.
- Promoted `S0` `BitVec`/MSL Safety Contracts: ANE `FP16` $2^{-14}$ FTZ floor, `MXFP4`
  `UE8M0` overflow (`e ≥ 143` / `e ≥ 241`), Magic Bit-OR Q4 unpack (`0x6400 | n - 1032`),
  and IEEE-754 `ExtFloat` `Inf * 0 → NaN` vs. `if (gv)` guard + `maxNum` NaN-swallowing.
- `U8.3`: Concrete bounded undo-stack DFA (`ZeroCloneGaaD` with Axiom A3 `k ≤ h_buf`) +
  3-state mutating-peek counterexample, greedy rank-ordered BPE (`CanonBPE` + `ρ(T) = ∞`),
  structural `EarlyExit14`/`YOCO` causal DAG + recurrent negative control, 2-hop XOR `1+1`
  Bayes risk, and Promoted `S0` SWA modulo-scatter slot map (`fs-dmu3`).
- `U4.1(3)`: Division-free branching `Tree-WY` DAG recurrence on topologically ordered
  rooted trees/forests and `ReplaySSM` rollback-RAM compression.
-/

namespace NumericKernels

open ExactPrelude

/-! ### Common Pure-`Init` Counting & Sum Helpers -/

/-- Exact natural-number count of indices `i : Fin n` satisfying a boolean predicate `p`. -/
def countTrue : {n : Nat} → (Fin n → Bool) → Nat
  | 0, _ => 0
  | _ + 1, p => (if p 0 then 1 else 0) + countTrue (fun i => p i.succ)

/-- Exact natural-number sum over `Fin n`. -/
def sumFinNat : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFinNat (fun i => f i.succ)

/-- Exact rational product over `Fin n`. -/
def prodFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 1
  | _ + 1, f => f 0 * prodFin (fun i => f i.succ)

/-! ### Group 1: `U8.1` — `ceilGrid`, `rtnGrid`, Perturbed Top-$K$, Rerank Ceiling & $\ell_2/\ell_1$ -/

/-- Exact upward integer ceiling `⌈q⌉` on `Rat`, defined via `-⌊-q⌋`. -/
def qCeil (q : Rat) : Int := -((-q).floor)

/-- Upward-rounded grid value `⌈x / Δ⌉ * Δ` (models `ceil_f16` on any dyadic binade step `Δ > 0`). -/
def ceilGrid (Δ x : Rat) : Rat := (qCeil (x / Δ) : Rat) * Δ

/-- Round-to-nearest-even grid value `qRoundEven(x / Δ) * Δ` (models RTN `fp16` on step `Δ > 0`). -/
def rtnGrid (Δ x : Rat) : Rat := (qRoundEven (x / Δ) : Rat) * Δ

/-- Strict rank count: number of items `r : Fin N` with `s i < s r`.
    An item `i` is Top-`K` eligible iff `strictAboveCount s i < K`. -/
def strictAboveCount {N : Nat} (s : Fin N → Rat) (i : Fin N) : Nat :=
  countTrue (fun r => decide (s i < s r))

/-- Boundary-band polished score: re-score items with `s_hat i + ε i ≥ τ_K` to exact `s i`,
    leaving pruned items at their sound upper bound `s_hat i + ε i`. -/
def boundaryPolish {N : Nat} (s s_hat ε : Fin N → Rat) (τ_K : Rat) (i : Fin N) : Rat :=
  if τ_K ≤ s_hat i + ε i then s i else s_hat i + ε i

/-! ### Group 2: `U8.2` & Promoted `S0` (S1–S4) — Binade Freeze/Escape, `BitVec`, SWAR, `FP4 E2M1`, MSL -/

/-- Natural power of 2 cast to `Rat`. -/
def pow2Rat (n : Nat) : Rat := ((2 ^ n : Nat) : Rat)

/-- IEEE-754 binary32 sign bit (`true` = negative). -/
def f32Sign (b : BitVec 32) : Bool := b.msb

/-- IEEE-754 binary32 8-bit biased exponent field `[0..255]`. -/
def f32Exp (b : BitVec 32) : Nat := (b.toNat / 2 ^ 23) % 256

/-- IEEE-754 binary32 23-bit significand field `[0..2^23 - 1]`. -/
def f32Mant (b : BitVec 32) : Nat := b.toNat % 2 ^ 23

/-- IEEE-754 binary32 31-bit `(exp, mant)` magnitude payload. -/
def f32Mag (b : BitVec 32) : Nat := b.toNat % 2 ^ 31

/-- IEEE-754 binary32 NaN predicate (`exp = 255` and `mant ≠ 0`). -/
def f32IsNaN (b : BitVec 32) : Prop := f32Exp b = 255 ∧ f32Mant b ≠ 0

/-- IEEE-754 `totalOrder` strict less-than on non-NaN binary32 bit patterns
    (`-Inf < ... < -0.0 < +0.0 < ... < +Inf`). -/
def f32TotalLt (a b : BitVec 32) : Prop :=
  (a.msb = true ∧ b.msb = false) ∨
  (a.msb = true ∧ b.msb = true ∧ f32Mag b < f32Mag a) ∨
  (a.msb = false ∧ b.msb = false ∧ f32Mag a < f32Mag b)

/-- Top 11-bit radix histogram bucket of the ordered uint32 mapping (`Hist11Exact`). -/
def hist11Bucket (b : BitVec 32) : Nat :=
  (float32ToOrderedUInt b).toNat / 2 ^ 21

/-- IEEE-754 binary16 sign bit (`true` = negative). -/
def f16Sign (b : BitVec 16) : Bool := b.msb

/-- IEEE-754 binary16 5-bit biased exponent field `[0..31]`. -/
def f16Exp (b : BitVec 16) : Nat := (b.toNat / 2 ^ 10) % 32

/-- IEEE-754 binary16 10-bit significand field `[0..1023]`. -/
def f16Mant (b : BitVec 16) : Nat := b.toNat % 2 ^ 10

/-- Unsigned magnitude of a finite IEEE-754 binary16 pattern (`exp < 31`) as an exact `Rat`.
    - Subnormal (`exp = 0`): `mant * 2^(-24)`
    - Normal (`1 ≤ exp ≤ 30`): `(1024 + mant) * 2^(exp - 25)` -/
def f16AbsVal (b : BitVec 16) : Rat :=
  let e := f16Exp b
  let m := f16Mant b
  if e = 0 then
    (m : Rat) / pow2Rat 24
  else if e ≤ 25 then
    ((1024 + m : Nat) : Rat) / pow2Rat (25 - e)
  else
    ((1024 + m : Nat) : Rat) * pow2Rat (e - 25)

/-- Signed exact rational value of a finite IEEE-754 binary16 bit pattern (`exp < 31`). -/
def f16Val (b : BitVec 16) : Rat :=
  if f16Sign b then -(f16AbsVal b) else f16AbsVal b

/-- ANE FP16 Flush-To-Zero (FTZ) semantics: all subnormals (`exp = 0`) flush to exact `0`. -/
def f16ValFTZ (b : BitVec 16) : Rat :=
  if f16Exp b = 0 then 0 else f16Val b

/-- Construct a `BitVec 16` from `(sign, exp, mant)` bitfields. -/
def mkF16 (sign : Bool) (exp mant : Nat) : BitVec 16 :=
  BitVec.ofNat 16 ((if sign then 2 ^ 15 else 0) + (exp % 32) * 2 ^ 10 + (mant % 2 ^ 10))

/-- Exact `2^(-k)` scaling of a normal IEEE-754 binary16 float by decrementing its exponent field
    (preserving sign and all 10 mantissa bits identically with zero rounding when `k < f16Exp b`). -/
def f16ShiftPow2Neg (b : BitVec 16) (k : Nat) : BitVec 16 :=
  mkF16 (f16Sign b) (f16Exp b - k) (f16Mant b)

/-- Exact OCP MXFP4 `UE8M0` scale factor `2^(e - 127)` for non-NaN `e : BitVec 8` (`e.toNat < 255`). -/
def e8m0Val (e : BitVec 8) : Rat :=
  if 127 ≤ e.toNat then pow2Rat (e.toNat - 127) else (1 : Rat) / pow2Rat (127 - e.toNat)

/-- IEEE-754 binary32 bit pattern produced by shifting `(e + 14)` into the 8-bit exponent field
    (`(e + 14) << 23`) during MXFP4 `UE8M0` scale-to-float32 conversion (`e = 241 ↦ +Inf`,
    `242 ≤ e < 255` overflows into the sign bit, yielding negative float32!). -/
def e8m0Shift14F32 (e : BitVec 8) : BitVec 32 :=
  BitVec.ofNat 32 ((e.toNat + 14) * 2 ^ 23)

/-- Abstract IEEE-754 extended float value modeling finite rationals, `±Inf`, and `NaN`
    for MSL safety contracts (`fs-xh68` `Inf * 0 → NaN` and `maxNum` NaN-swallowing). -/
inductive ExtFloat : Type where
  | val (x : Rat)
  | posInf
  | negInf
  | nan
  deriving DecidableEq, Repr

/-- Exact IEEE-754 multiplication on `ExtFloat` (`±Inf * 0 = NaN`, `NaN * _ = NaN`). -/
def efMul : ExtFloat → ExtFloat → ExtFloat
  | .nan, _ => .nan
  | _, .nan => .nan
  | .val x, .val y => .val (x * y)
  | .posInf, .val y => if y = 0 then .nan else if 0 < y then .posInf else .negInf
  | .negInf, .val y => if y = 0 then .nan else if 0 < y then .negInf else .posInf
  | .val x, .posInf => if x = 0 then .nan else if 0 < x then .posInf else .negInf
  | .val x, .negInf => if x = 0 then .nan else if 0 < x then .negInf else .posInf
  | .posInf, .posInf => .posInf
  | .negInf, .negInf => .posInf
  | .posInf, .negInf => .negInf
  | .negInf, .posInf => .negInf

/-- MSL branch-guarded masking `if (gv) v else 0.0f` (`fs-xh68` safe alternative to `v * g_mask`). -/
def efGuardedMul (gv : Bool) (v : ExtFloat) : ExtFloat :=
  if gv then v else .val 0

/-- IEEE-754 `maxNum` (`metal::max`): returns the non-NaN operand when one operand is `NaN`. -/
def efMaxNum : ExtFloat → ExtFloat → ExtFloat
  | .nan, y => y
  | x, .nan => x
  | .posInf, _ => .posInf
  | _, .posInf => .posInf
  | .negInf, y => y
  | x, .negInf => x
  | .val x, .val y => .val (if x ≤ y then y else x)

/-- NaN-propagating maximum (`(isnan(a) || isnan(b)) ? NaN : max(a, b)`). -/
def efMaxProp : ExtFloat → ExtFloat → ExtFloat
  | .nan, _ => .nan
  | _, .nan => .nan
  | .posInf, _ => .posInf
  | _, .posInf => .posInf
  | .negInf, y => y
  | x, .negInf => x
  | .val x, .val y => .val (if x ≤ y then y else x)

/-- Non-empty multi-lane `maxNum` reduction (`metal::max` folded over `x :: xs`). -/
def efReduceMaxNum (x : ExtFloat) (xs : List ExtFloat) : ExtFloat :=
  xs.foldl efMaxNum x

/-- Non-empty multi-lane NaN-propagating maximum reduction folded over `x :: xs`. -/
def efReduceMaxProp (x : ExtFloat) (xs : List ExtFloat) : ExtFloat :=
  xs.foldl efMaxProp x

/-- Pack `P` unsigned `w`-bit lanes into a single `Nat` (`∑ i, f i * 2^(w * i)`). -/
def packLanes (w : Nat) : {P : Nat} → (Fin P → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f 0 + 2 ^ w * packLanes w (fun i => f i.succ)

/-- SWAR word evaluated by applying nonnegative lane map `F` to each lane `d i` and summing at lane strides. -/
def swarWord (w : Nat) (F : Nat → Nat) {P : Nat} (d : Fin P → Nat) : Nat :=
  packLanes w (fun i => F (d i))

/-- Extract the `i`-th `w`-bit lane from a packed `Nat` word. -/
def extractLane (w i x : Nat) : Nat :=
  (x / 2 ^ (w * i)) % 2 ^ w

/-- Exact `2×` integer-scaled `FP4 E2M1` magnitudes `{0, 1, 2, 3, 4, 6, 8, 12}` for `m : Fin 8`. -/
def fp4E2M1Twice (m : Fin 8) : Nat :=
  match m.val with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

/-- Standard 7-operation unsigned 32-bit ALU/bitwise ISA (`add, sub, shl, shr, and, or, xor`). -/
inductive IsaOp : Type where
  | add | sub | shl | shr | band | bor | bxor
  deriving DecidableEq, Repr

/-- Exact unsigned 32-bit evaluation of `IsaOp` (shift counts masked mod 32). -/
def evalIsaOp (op : IsaOp) (a b : Nat) : Nat :=
  let M : Nat := 4294967296
  match op with
  | .add  => (a + b) % M
  | .sub  => (a % M + M - b % M) % M
  | .shl  => ((a % M) <<< (b % 32)) % M
  | .shr  => (a % M) >>> (b % 32)
  | .band => (a % M) &&& (b % M)
  | .bor  => (a % M) ||| (b % M)
  | .bxor => (a % M) ^^^ (b % M)

/-- First-instruction operand for the 4-bit-immediate (`Fin 16`) 7-op unsigned 32-bit ISA:
    either input `m` or a 4-bit unsigned constant `c : Fin 16`. -/
inductive Operand1Imm4 : Type where
  | inp
  | imm (c : Fin 16)
  deriving DecidableEq, Repr

/-- Second-instruction operand for the 4-bit-immediate (`Fin 16`) 7-op unsigned 32-bit ISA:
    input `m`, first result `r1`, or a 4-bit unsigned constant `c : Fin 16`. -/
inductive Operand2Imm4 : Type where
  | inp
  | reg1
  | imm (c : Fin 16)
  deriving DecidableEq, Repr

/-- Concrete 2-operation straight-line unsigned 32-bit circuit over the 7-op `IsaOp` ALU
    restricted to 4-bit unsigned immediates `0..15` (`Fin 16`). -/
structure Circuit2OpImm4 : Type where
  op1 : IsaOp
  a1  : Operand1Imm4
  b1  : Operand1Imm4
  op2 : IsaOp
  a2  : Operand2Imm4
  b2  : Operand2Imm4
  deriving DecidableEq, Repr

def evalOperand1Imm4 (m : Nat) : Operand1Imm4 → Nat
  | .inp => m
  | .imm c => c.val

def evalOperand2Imm4 (m r1 : Nat) : Operand2Imm4 → Nat
  | .inp => m
  | .reg1 => r1
  | .imm c => c.val

def evalCircuit2OpImm4 (c : Circuit2OpImm4) (m : Fin 8) : Nat :=
  let r1 := evalIsaOp c.op1 (evalOperand1Imm4 m.val c.a1) (evalOperand1Imm4 m.val c.b1)
  evalIsaOp c.op2 (evalOperand2Imm4 m.val r1 c.a2) (evalOperand2Imm4 m.val r1 c.b2)

/-! ### Group 3: `U8.3` & Promoted `S0` (S5) — `ZeroCloneGaaD`, `CanonBPE`, `EarlyExit14`, XOR `1+1`, SWA -/

/-- Concrete deterministic grammar automaton (DFA) with pure observer `peek`. -/
structure PureDFA (Q Tok Obs : Type) where
  step : Q → Tok → Q
  peek : Q → Obs

/-- Concrete bounded undo-stack matcher state with history capacity `h_buf` (Axiom A3). -/
structure BoundedUndoState (Q : Type) where
  cur  : Q
  hist : List Q
  deriving DecidableEq, Repr

/-- Advance a `BoundedUndoState` by one token, retaining at most `h_buf` prior states on the undo stack. -/
def undoPush {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (h_buf : Nat)
    (st : BoundedUndoState Q) (t : Tok) : BoundedUndoState Q :=
  ⟨D.step st.cur t, (st.cur :: st.hist).take h_buf⟩

/-- Roll back one step on a `BoundedUndoState`; returns `none` if undo history is exhausted. -/
def undoPop {Q : Type} (st : BoundedUndoState Q) : Option (BoundedUndoState Q) :=
  match st.hist with
  | [] => none
  | prev :: rest => some ⟨prev, rest⟩

/-- Push a sequence of tokens onto `BoundedUndoState`. -/
def undoPushList {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (h_buf : Nat)
    (st : BoundedUndoState Q) : List Tok → BoundedUndoState Q
  | [] => st
  | t :: ts => undoPushList D h_buf (undoPush D h_buf st t) ts

/-- Roll back `k` steps on a `BoundedUndoState`. -/
def undoRollback {Q : Type} (st : BoundedUndoState Q) : Nat → Option (BoundedUndoState Q)
  | 0 => some st
  | k + 1 =>
      match undoPop st with
      | none => none
      | some st' => undoRollback st' k

/-- Fresh-clone (`deep_copy`) reference execution of a DFA on a token sequence. -/
def dfaRun {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (q : Q) : List Tok → Q
  | [] => q
  | t :: ts => dfaRun D (D.step q t) ts

/-- Concrete 3-state mutating-peek matcher modeling the historical `SyncMatcher.compute_ff_tokens`
    mutating-peek bug (`self._synced = False`; now fixed in `fast_shared/grammar.py`).
    - State `0`: synced initial state (valid observation = `true`)
    - State `1`: stepped state after push (observation = `true`)
    - State `2`: desynced poisoned state after mutating `peek` (observation = `false`) -/
structure MutatingPeekMatcher where
  state : Fin 3
  undo  : List (Fin 3)
  deriving DecidableEq, Repr

/-- Mutating peek: sets state `0 ↦ 2` (`self._synced = False`!), violating Axiom A2! -/
def mpPeek (m : MutatingPeekMatcher) : Bool × MutatingPeekMatcher :=
  match m.state.val with
  | 0 => (true, ⟨⟨2, by decide⟩, m.undo⟩)
  | 1 => (true, m)
  | _ => (false, m)

def mpPush (m : MutatingPeekMatcher) : MutatingPeekMatcher :=
  ⟨⟨1, by decide⟩, m.state :: m.undo⟩

def mpRollback1 (m : MutatingPeekMatcher) : MutatingPeekMatcher :=
  match m.undo with
  | [] => m
  | prev :: rest => ⟨prev, rest⟩

/-- Single BPE merge rule `(left, right, merged)`. -/
structure BPERule where
  lhs : Nat
  rhs : Nat
  out : Nat
  deriving DecidableEq, Repr

/-- Does adjacent pair `(a, b)` occur anywhere in `w`? -/
def hasAdjacentPair (a b : Nat) : List Nat → Bool
  | [] => false
  | [_] => false
  | x :: y :: rest => (x == a && y == b) || hasAdjacentPair a b (y :: rest)

/-- Apply one left-to-right greedy pass of rule `(a, b → c)` to `w`. -/
def applyRuleGreedy (r : BPERule) : List Nat → List Nat
  | [] => []
  | [x] => [x]
  | x :: y :: rest =>
      if x == r.lhs && y == r.rhs then
        r.out :: applyRuleGreedy r rest
      else
        x :: applyRuleGreedy r (y :: rest)

/-- Find the highest-priority (earliest in `rules`) rule applicable to `w`. -/
def firstApplicableRule : List BPERule → List Nat → Option BPERule
  | [], _ => none
  | r :: rs, w => if hasAdjacentPair r.lhs r.rhs w then some r else firstApplicableRule rs w

/-- Fuel-bounded greedy rank-ordered BPE encoder (with fuel `w.length`, strictly terminating). -/
def bpeEncodeAux (rules : List BPERule) : Nat → List Nat → List Nat
  | 0, w => w
  | fuel + 1, w =>
      match firstApplicableRule rules w with
      | none => w
      | some r => bpeEncodeAux rules fuel (applyRuleGreedy r w)

/-- Total greedy rank-ordered BPE encoder (since each applicable pass strictly shrinks length,
    `w.length` steps always suffice to reach normal form). -/
def bpeEncode (rules : List BPERule) (w : List Nat) : List Nat :=
  bpeEncodeAux rules w.length w

/-- Predicate: no BPE merge rule in `rules` is applicable anywhere in `w`. -/
def NoApplicableMerge (rules : List BPERule) (w : List Nat) : Prop :=
  firstApplicableRule rules w = none

/-- Predicate: some rule in `rules` matches the exact seam `(u.getLast?, v.head?)`. -/
def SeamMergeable (rules : List BPERule) (u v : List Nat) : Prop :=
  match u.getLast?, v.head? with
  | some a, some b => ∃ r ∈ rules, r.lhs = a ∧ r.rhs = b
  | _, _ => False

/-- Boolean check whether `(u.getLast?, v.head?) = (some a, some b)`. -/
def seamMatch (a b : Nat) (u v : List Nat) : Bool :=
  match u.getLast?, v.head? with
  | some x, some y => x == a && y == b
  | _, _ => false

/-- Total additive byte-length of a token list under positive token-length map `tokLen`. -/
def sumTokLen (tokLen : Nat → Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => tokLen x + sumTokLen tokLen xs

/-- Token sequence `w` preserves a clean token boundary at byte offset `L`. -/
def HasCutAt (tokLen : Nat → Nat) (w : List Nat) (L : Nat) : Prop :=
  ∃ p s : List Nat, w = p ++ s ∧ sumTokLen tokLen p = L

/-- Does a greedy left-to-right pass of rule `r` leave the last token of `u` unconsumed AND equal
    to `r.lhs` (so it will merge across the seam whenever `v.head? = some r.rhs`)? -/
def endsUnconsumed (r : BPERule) : List Nat → Bool
  | [] => false
  | [x] => x == r.lhs
  | x :: y :: rest =>
      if x == r.lhs && y == r.rhs then
        endsUnconsumed r rest
      else
        endsUnconsumed r (y :: rest)

/-- Single synchronous rank-priority step classifier for BPE on split inputs `(u, v)`. -/
inductive BPETraceStep : Type where
  | done
  | crossSeam
  | internal (r : BPERule)
  deriving DecidableEq, Repr

/-- Scan `rules` in strict priority order on current states `(u, v)`:
    - If a rule applies internally to `u` or `v`, verify it does not ALSO merge across the seam
      (`!(endsUnconsumed r u && v.head? == some r.rhs)`).
    - If a strictly higher-priority (or terminal) rule matches the seam `(u.getLast?, v.head?)`,
      report `.crossSeam` immediately.
    - If no rule applies anywhere in `u`, `v`, or across the seam, report `.done`. -/
def nextSyncStep : List BPERule → List Nat → List Nat → BPETraceStep
  | [], _, _ => .done
  | r :: rs, u, v =>
      if hasAdjacentPair r.lhs r.rhs u || hasAdjacentPair r.lhs r.rhs v then
        if endsUnconsumed r u && (v.head? == some r.rhs) then
          .crossSeam
        else
          .internal r
      else if seamMatch r.lhs r.rhs u v then
        .crossSeam
      else
        nextSyncStep rs u v

/-- Fuel-bounded synchronous rank-ordered internal trace verifier (checks absence of cross-seam
    preemption, active-rule seam consumption, and terminal seam mergeability at every step). -/
def noCrossSeamAlongTraceAux (rules : List BPERule) : Nat → List Nat → List Nat → Bool
  | 0, _, _ => false
  | fuel + 1, u, v =>
      match nextSyncStep rules u v with
      | .done => true
      | .crossSeam => false
      | .internal r => noCrossSeamAlongTraceAux rules fuel (applyRuleGreedy r u) (applyRuleGreedy r v)

/-- Non-circular rank-priority trace predicate characterizing exact raw-string BPE canonicality
    `bpeEncode rules (raw_u ++ raw_v) = bpeEncode rules raw_u ++ bpeEncode rules raw_v`. -/
def NoCrossSeamAlongTrace (rules : List BPERule) (raw_u raw_v : List Nat) : Bool :=
  noCrossSeamAlongTraceAux rules (raw_u.length + raw_v.length + 1) raw_u raw_v

/-- Layered causal `EarlyExit14` / `YOCO` network (`0` = embedding, `ℓ + 1` = output of layer `ℓ`):
    - Lower layers `ℓ < L_s` update causally from activation states `0..ℓ` at prefix positions `τ ≤ t`.
    - Upper layers `ℓ ≥ L_s` depend ONLY on lower-layer activation/KV states `0..L_s` (`Fin (L_s + 1)`)
      at causal positions `τ ≤ t` and pointwise previous activation state `(ℓ, t)` at the SAME position `t`! -/
structure EarlyExitNet (Val : Type) where
  L_s       : Nat
  embed     : Nat → Val
  /-- Lower-layer causal update at layer `ℓ < L_s`, time `t`, reading strictly lower layers `0..ℓ` at causal `τ ≤ t`. -/
  lowerStep : (ℓ : Nat) → (t : Nat) → (Fin (ℓ + 1) → Fin (t + 1) → Val) → Val
  /-- Upper-layer update at `ℓ ≥ L_s`, time `t`: strictly restricts cross-position KV access
      to lower layers `0..L_s` at `τ ≤ t`, plus pointwise hidden state `hPrev : Val` at `(ℓ, t)`! -/
  upperStep : (ℓ : Nat) → (t : Nat) → (lowerKV : Fin (L_s + 1) → Fin (t + 1) → Val) → (hPrev : Val) → Val

/-- Full evaluation of `EarlyExitNet` at layer `ℓ` (`0` = embedding, `ℓ+1` = after layer `ℓ`) and time `t`. -/
def evalEarlyExitFull {Val : Type} (net : EarlyExitNet Val) : Nat → Nat → Val
  | 0, t => net.embed t
  | ℓ + 1, t =>
      if _ : ℓ < net.L_s then
        net.lowerStep ℓ t (fun ℓ' τ => evalEarlyExitFull net ℓ'.val τ.val)
      else
        net.upperStep ℓ t
          (fun ℓ' τ => evalEarlyExitFull net ℓ'.val τ.val)
          (evalEarlyExitFull net ℓ t)
termination_by ℓ _ => ℓ
decreasing_by
  all_goals omega

/-- Prefix-skipping evaluation: for upper layers `ℓ ≥ L_s` at strict prefix positions `t < P - 1`,
    writes arbitrary `dummy` values instead of executing the layer! -/
def evalEarlyExitSkip {Val : Type} (net : EarlyExitNet Val) (P : Nat) (dummy : Nat → Nat → Val) :
    Nat → Nat → Val
  | 0, t => net.embed t
  | ℓ + 1, t =>
      if _ : ℓ < net.L_s then
        net.lowerStep ℓ t (fun ℓ' τ => evalEarlyExitSkip net P dummy ℓ'.val τ.val)
      else if t + 1 < P then
        dummy (ℓ + 1) t
      else
        net.upperStep ℓ t
          (fun ℓ' τ => evalEarlyExitSkip net P dummy ℓ'.val τ.val)
          (evalEarlyExitSkip net P dummy ℓ t)
termination_by ℓ _ => ℓ
decreasing_by
  all_goals omega

/-- Negative control: upper-layer recurrent state `h_rec(t) = x(t) + h_rec(t - 1)` reading `t - 1`. -/
def evalRecFull (x : Nat → Nat) : Nat → Nat
  | 0 => x 0
  | t + 1 => x (t + 1) + evalRecFull x t

/-- Prefix-skipping on the recurrent negative control replaces prefix `t < P - 1` with `0`. -/
def evalRecSkip (x : Nat → Nat) (P : Nat) : Nat → Nat
  | 0 => if 1 < P then 0 else x 0
  | t + 1 => if t + 2 < P then 0 else x (t + 1) + evalRecSkip x P t

/-- 2-hop XOR sample space `Fin 4 ≅ Fin 2 × Fin 2` projections and uniform distribution. -/
def xorX1 (ω : Fin 4) : Fin 2 := ⟨ω.val / 2, by omega⟩
def xorX2 (ω : Fin 4) : Fin 2 := ⟨ω.val % 2, by omega⟩
def xorTarget (ω : Fin 4) : Bool := (xorX1 ω).val != (xorX2 ω).val
def xorUniformDist : Fin 4 → Rat := fun _ => (1 : Rat) / 4

/-- Expected Bayes risk of any randomized single-passage verifier `q : Fin 2 → Rat` observing ONLY `X₁`. -/
def xorRisk1 (q : Fin 2 → Rat) : Rat :=
  expect xorUniformDist (fun ω => if xorTarget ω then 1 - q (xorX1 ω) else q (xorX1 ω))

/-- Expected Bayes risk of any randomized single-passage verifier `q : Fin 2 → Rat` observing ONLY `X₂`. -/
def xorRisk2 (q : Fin 2 → Rat) : Rat :=
  expect xorUniformDist (fun ω => if xorTarget ω then 1 - q (xorX2 ω) else q (xorX2 ω))

/-- SWA ring-buffer modulo-scatter slot map `i ↦ (pos + i) % swa_cap` (`fs-dmu3`). -/
def scatterSlot (pos swa_cap : Nat) (hcap : 0 < swa_cap) {l_q : Nat} (i : Fin l_q) : Fin swa_cap :=
  ⟨(pos + i.val) % swa_cap, Nat.mod_lt _ hcap⟩

/-! ### Group 4: `U4.1(3)` — Division-Free Branching `Tree-WY` DAG & `ReplaySSM` Compression -/

/-- Well-founded topological parent map on `Fin N`: every parent index is strictly smaller than its child. -/
def IsTopoTree {N : Nat} (par : Fin N → Option (Fin N)) : Prop :=
  ∀ u p : Fin N, par u = some p → p.val < u.val

/-- Cumulative tree decay product `Γ_T(u, a)` from strict ancestor `a` down to `u`
    (100% division-free; defined by well-founded recursion on `u.val`). -/
def treeGamma {N : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g : Fin N → Rat) (u a : Fin N) : Rat :=
  match hpar : par u with
  | none => 0
  | some p =>
      have _ : p.val < u.val := htopo u p hpar
      if a = p then g u else g u * treeGamma par htopo g p a
termination_by u.val

/-- Sequential rank-1 GDN state recurrence on a topologically ordered tree (`S_init = 0` at roots):
    `S_u = g_u * S_{par(u)} * (I - β_u k_u k_uᵀ) + β_u v_u k_uᵀ`. -/
def seqGDNState {N d_k d_v : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat)
    (u : Fin N) : Fin d_v → Fin d_k → Rat :=
  match hpar : par u with
  | none => fun i j => β u * v u i * k u j
  | some p =>
      have _ : p.val < u.val := htopo u p hpar
      let Sp := seqGDNState par htopo g β k v p
      fun i j =>
        let q_i := dot (Sp i) (k u)
        g u * Sp i j + β u * (v u i - g u * q_i) * k u j
termination_by u.val

/-- Unit-lower-triangular Tree-WY system matrix `M_{u,a}` (100% division-free):
    `1` on the diagonal `a = u`, `β_u * Γ_T(u, a) * ⟨k_a, k_u⟩` for strict ancestors `a ≺ u`, `0` else. -/
def treeWYM {N d_k : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (u a : Fin N) : Rat :=
  if a = u then 1 else β u * treeGamma par htopo g u a * dot (k a) (k u)

/-- Diagonal product `∏_u M_{u,u}` of `treeWYM` (= determinant of a lower-triangular matrix). -/
def treeWYDiagProd {N d_k : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) : Rat :=
  prodFin (fun u => treeWYM par htopo g β k u u)

/-- Division-free forward substitution solving `M * T = diag(β)` row-by-row in topological order. -/
def treeWYT {N d_k : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (u c : Fin N) : Rat :=
  (if c = u then β u else 0) -
    sumFin (fun a : Fin N =>
      if _h : a.val < u.val then
        treeWYM par htopo g β k u a * treeWYT par htopo g β k a c
      else 0)
termination_by u.val

/-- Effective Tree-WY value rows `W_u = (T * V)_u`. -/
def treeWYW {N d_k d_v : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat)
    (u : Fin N) (i : Fin d_v) : Rat :=
  sumFin (fun c : Fin N => treeWYT par htopo g β k u c * v c i)

/-- Reconstructed Tree-WY state `S_u^{WY} = W_u k_uᵀ + ∑_{a} Γ_T(u, a) W_a k_aᵀ`. -/
def treeWYState {N d_k d_v : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat)
    (u : Fin N) (i : Fin d_v) (j : Fin d_k) : Rat :=
  treeWYW par htopo g β k v u i * k u j +
    sumFin (fun a : Fin N =>
      treeGamma par htopo g u a * treeWYW par htopo g β k v a i * k a j)

end NumericKernels
