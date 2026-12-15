import ExactPrelude

/-!
# ServingControlCoreDefs — Pure-`Init` Definitions for Wave-3 Core-3
(Statistical Control, Speculative Renewal, Concave Inverted-U Retries,
`Int`-Safe Two-Cap 5-Bucket UMA Admission, and Cyclic Sub-`kL` LRU)

Zero Mathlib imports (`~350–500 MiB` RSS). All byte budgets and watermarks use
exact signed `Int` with mathematical floor `Int.ediv` (zero `Nat.sub` underflow).
-/

namespace ServingControl

open ExactPrelude

/-! ### 1. `U5.1` — Discrete Finite-Horizon Filtrations, Supermartingales & Betting -/

/-- A finite filtration on `Fin n` represented by refining atom IDs `obs t : Fin n → Fin n`. -/
def IsRefining {n : Nat} (obs : Nat → Fin n → Fin n) (T : Nat) : Prop :=
  ∀ t < T, ∀ ω₁ ω₂ : Fin n, obs (t + 1) ω₁ = obs (t + 1) ω₂ → obs t ω₁ = obs t ω₂

/-- A discrete-time process `E` is adapted to `obs` up to horizon `T`. -/
def IsAdapted {n : Nat} (obs : Nat → Fin n → Fin n) (E : Nat → Fin n → Rat) (T : Nat) : Prop :=
  ∀ t ≤ T, ∀ ω₁ ω₂ : Fin n, obs t ω₁ = obs t ω₂ → E t ω₁ = E t ω₂

/-- Sum of `f` restricted to the `obs_t`-atom `a`. -/
def atomSum {n : Nat} (obs_t : Fin n → Fin n) (a : Fin n) (f : Fin n → Rat) : Rat :=
  sumFin (fun ω => if obs_t ω = a then f ω else 0)

/-- Finite-horizon nonnegative supermartingale on `(Fin n, p)` adapted to `obs`. -/
structure IsSupermartingale {n : Nat} (obs : Nat → Fin n → Fin n) (p : Fin n → Rat)
    (E : Nat → Fin n → Rat) (T : Nat) : Prop where
  nonneg : ∀ t ≤ T, ∀ ω : Fin n, 0 ≤ E t ω
  adapted : IsAdapted obs E T
  drift_le : ∀ t < T, ∀ a : Fin n,
    atomSum (obs t) a (fun ω => p ω * E (t + 1) ω) ≤
      atomSum (obs t) a (fun ω => p ω * E t ω)

/-- Boolean indicator that `E` has reached or exceeded threshold `c` by time `t`. -/
def hitsBy {n : Nat} (E : Nat → Fin n → Rat) (c : Rat) : Nat → Fin n → Bool
  | 0, ω => decide (c ≤ E 0 ω)
  | t + 1, ω => hitsBy E c t ω || decide (c ≤ E (t + 1) ω)

/-- Process `E` stopped at the first hitting time of `[c, ∞)`. -/
def stoppedAt {n : Nat} (E : Nat → Fin n → Rat) (c : Rat) : Nat → Fin n → Rat
  | 0, ω => E 0 ω
  | t + 1, ω => if hitsBy E c t ω then stoppedAt E c t ω else E (t + 1) ω

/-- Convex e-merge `∑ᵢ wᵢ Eᵢ(t, ω)` (Vovk–Wang 2021). -/
def convexMerge {m n : Nat} (w : Fin m → Rat) (E : Fin m → Nat → Fin n → Rat)
    (t : Nat) (ω : Fin n) : Rat :=
  sumFin (fun i => w i * E i t ω)

/-- One-step conditional expectation of nominal i.i.d. e-factor `1 + λ Xₜ` given `Xₜ₋₁ = +1`
under a symmetric 2-state Markov chain with stay probability `ρ`. -/
def markovOneStepCondExp (ρ lam : Rat) : Rat :=
  ρ * (1 + lam) + (1 - ρ) * (1 - lam)

/-- Product of `k` betting factors `∏_{s < k} e(s)`. -/
def eProd (e : Nat → Rat) : Nat → Rat
  | 0 => 1
  | k + 1 => eProd e k * e k

/-- Maximum value `2^k / (k + 1)` of a uniform `Beta(1, 1)`-mixture e-value on `k` binary draws. -/
def betaMixMax (k : Nat) : Rat :=
  rpow 2 k / ((k : Rat) + 1)

/-! ### 2. `U5.2(1)` — `Pareto-LTT-FST`, Berger IUT & Unadjusted FWER -/

/-- Computable universal quantifier over `Fin M`. -/
def allFin : {M : Nat} → (Fin M → Bool) → Bool
  | 0, _ => true
  | _ + 1, P => P 0 && allFin (fun i => P i.succ)

/-- Computable existential quantifier over `Fin M`. -/
def anyFin : {M : Nat} → (Fin M → Bool) → Bool
  | 0, _ => false
  | _ + 1, P => P 0 || anyFin (fun i => P i.succ)

/-- Maximum of a non-empty finite tuple of rationals (for Berger Intersection–Union Test). -/
def maxFinRat : {J : Nat} → (Fin (J + 1) → Rat) → Rat
  | 0, f => f 0
  | _ + 1, f => rmax (f 0) (maxFinRat (fun i => f i.succ))

/-- Fixed-Sequence Testing (Maurer–Hothorn–Lehmacher 1995): hypothesis `j` is rejected iff
every hypothesis `i ≤ j` along the pre-ordered frontier satisfies `pval i ω ≤ α`. -/
def fstRej {M n : Nat} (pval : Fin M → Fin n → Rat) (α : Rat) (j : Fin M) (ω : Fin n) : Bool :=
  allFin (fun i : Fin M => if i.val ≤ j.val then decide (pval i ω ≤ α) else true)

/-- Family-wise error event under FST: some true null `j` is rejected. -/
def fstFwerEvent {M n : Nat} (isNull : Fin M → Bool) (pval : Fin M → Fin n → Rat)
    (α : Rat) (ω : Fin n) : Bool :=
  anyFin (fun j : Fin M => isNull j && fstRej pval α j ω)

/-- Null-selection event for any post-selection rule choosing `sel ω : Option (Fin M)`. -/
def selectorNullEvent {M n : Nat} (isNull : Fin M → Bool) (sel : Fin n → Option (Fin M))
    (ω : Fin n) : Bool :=
  match sel ω with
  | none => false
  | some j => isNull j

/-- Exact FWER under `K` independent exact-uniform level-`α` tests without multiplicity adjustment. -/
def unadjFwer (α : Rat) (K : Nat) : Rat :=
  1 - rpow (1 - α) K

/-! ### 3. `U7.1(1),(2)` — Dinkelbach Renewal, Unimodality, Zipf Fan-Out & Speculative Speedup -/

/-- Discrete concavity (`Δ² f ≤ 0`). -/
def IsConcaveSeq {W : Nat} (f : Fin W → Rat) : Prop :=
  ∀ (i : Nat) (h : i + 2 < W),
    f ⟨i + 2, h⟩ - f ⟨i + 1, by omega⟩ ≤ f ⟨i + 1, by omega⟩ - f ⟨i, by omega⟩

/-- Discrete strict concavity (`Δ² f < 0`). -/
def IsStrictConcaveSeq {W : Nat} (f : Fin W → Rat) : Prop :=
  ∀ (i : Nat) (h : i + 2 < W),
    f ⟨i + 2, h⟩ - f ⟨i + 1, by omega⟩ < f ⟨i + 1, by omega⟩ - f ⟨i, by omega⟩

/-- Discrete convexity (`Δ² f ≥ 0`). -/
def IsConvexSeq {W : Nat} (f : Fin W → Rat) : Prop :=
  ∀ (i : Nat) (h : i + 2 < W),
    f ⟨i + 1, by omega⟩ - f ⟨i, by omega⟩ ≤ f ⟨i + 2, h⟩ - f ⟨i + 1, by omega⟩

/-- Discrete non-decreasing sequence (`Δ f ≥ 0`). -/
def IsNonDecSeq {W : Nat} (f : Fin W → Rat) : Prop :=
  ∀ (i : Nat) (h : i + 1 < W), f ⟨i, by omega⟩ ≤ f ⟨i + 1, h⟩

/-- Discrete strictly increasing sequence (`Δ f > 0`). -/
def IsStrictIncSeq {W : Nat} (f : Fin W → Rat) : Prop :=
  ∀ (i : Nat) (h : i + 1 < W), f ⟨i, by omega⟩ < f ⟨i + 1, h⟩

/-- Fractional renewal throughput `Θ(w) = R(w) / C(w)`. -/
def throughput {W : Nat} (R C : Fin W → Rat) (w : Fin W) : Rat :=
  R w / C w

/-- Expected distinct active MoE experts touched when verifying `T` tokens under routing `p`. -/
def activeExperts {E : Nat} (p : Fin E → Rat) (T : Nat) : Rat :=
  sumFin (fun e => 1 - rpow (1 - p e) T)

/-- Geometric self-speculation speedup `S(α, K, r) = (1 - α^(K+1)) / ((1 - α)(K r + 1))`. -/
def specSpeedup (α : Rat) (K : Nat) (r : Rat) : Rat :=
  (1 - rpow α (K + 1)) / ((1 - α) * ((K : Rat) * r + 1))

/-! ### 4. `U7.2(3b),(4)` — Concave Inverted-U Retries & `Int`-Safe Two-Cap 5-Bucket UMA -/

/-- Discrete marginal success gain `Δ(p, k) = p (1 - p)^k` of adding the `(k+1)`-th retry. -/
def retryGain (p : Rat) (k : Nat) : Rat :=
  p * rpow (1 - p) k

/-- Binary GiB to exact integer bytes (`1 GiB = 2^30 = 1,073,741,824 B`). -/
def gibBytes (ram_gib : Int) : Int :=
  ram_gib * 1073741824

/-- Policy wired-memory cap in exact integer bytes (`fs-b3hb` / `runtime_lessons.py`):
`72%` at `≤ 24 GiB`, linear interpolation (`(552 + ram_gib) / 800`, e.g., `73.5%` at `36 GiB`)
on `(24, 48)`, and `75%` at `≥ 48 GiB`. -/
def wiredPolicyBytes (ram_gib : Int) : Int :=
  if ram_gib ≤ 24 then Int.ediv (gibBytes ram_gib * 72) 100
  else if 48 ≤ ram_gib then Int.ediv (gibBytes ram_gib * 75) 100
  else Int.ediv (gibBytes ram_gib * (552 + ram_gib)) 800

/-- Recommended safe Metal wired-memory ceiling clamped by `rec_max_bytes` when positive. -/
def safeWiredLimitBytes (ram_gib rec_max : Int) : Int :=
  if rec_max ≤ 0 then wiredPolicyBytes ram_gib
  else min rec_max (wiredPolicyBytes ram_gib)

/-- Five canonical Apple Silicon decimal memory buckets (`profiling.md`). -/
inductive MemoryBucket where
  | gb8 | gb16 | gb24 | gb36 | gb48
  deriving DecidableEq, Repr

/-- Decimal GB value of a canonical memory bucket. -/
def bucketGB : MemoryBucket → Int
  | .gb8  => 8
  | .gb16 => 16
  | .gb24 => 24
  | .gb36 => 36
  | .gb48 => 48

/-- Canonical whole-job utilization policy percentage (`78%` conservative, `80%` standard). -/
inductive PolicyPct where
  | pct78 | pct80
  deriving DecidableEq, Repr

/-- Integer percentage value of a policy cap. -/
def pctVal : PolicyPct → Int
  | .pct78 => 78
  | .pct80 => 80

/-- Exact integer-byte cap for the combined 5-bucket decimal policy:
`bucket_GB * 1_000_000_000 * pct / 100`. -/
def decimalBucketCapBytes (b : MemoryBucket) (pct : PolicyPct) : Int :=
  Int.ediv (bucketGB b * 1000000000 * pctVal pct) 100

/-- Combined whole-job peak byte footprint across all co-resident UMA consumers. -/
def combinedPeakBytes (weights kvPerSlot gdnPerSlot scratch ioAccel aneHeap B : Int) : Int :=
  weights + B * (kvPerSlot + gdnPerSlot) + scratch + ioAccel + aneHeap

/-- Static configuration for the `Int`-safe Two-Cap UMA serving controller.
Keeps Binary GiB Wired Cap (`wiredCap`), Decimal 5-Bucket Cap (`bucketCap`), and
Live Dynamic Headroom (`hDyn`) explicitly distinct. -/
structure UmaConfig where
  ramGib : Int
  recMaxBytes : Int
  bucket : MemoryBucket
  pct : PolicyPct
  hDyn : Int
  weights : Int
  ioAccel : Int
  aneHeap : Int
  mPf : Int
  chunkTok : Int
  bMax : Int
  bKv : Int
  sFixInit : Int
  scratchMax : Int
  nonWiredBytes : Int

/-- Binary GiB wired cap derived from `cfg`. -/
def UmaConfig.wiredCap (cfg : UmaConfig) : Int :=
  safeWiredLimitBytes cfg.ramGib cfg.recMaxBytes

/-- Decimal 5-bucket combined cap derived from `cfg`. -/
def UmaConfig.bucketCap (cfg : UmaConfig) : Int :=
  decimalBucketCapBytes cfg.bucket cfg.pct

/-- Fixed non-KV base footprint `weights + bMax * sFixInit + scratchMax + ioAccel + aneHeap`. -/
def UmaConfig.baseFootprint (cfg : UmaConfig) : Int :=
  cfg.weights + cfg.bMax * cfg.sFixInit + cfg.scratchMax + cfg.ioAccel + cfg.aneHeap

/-- Exact floored KV-token high watermark `W_hi = ⌊(H_eff - base - M_pf - (C + B_max)*b_KV) / b_KV⌋`,
where `H_eff = min (min wiredCap bucketCap) hDyn` enforces all three caps simultaneously. -/
def UmaConfig.effectiveCeiling (cfg : UmaConfig) : Int :=
  min (min cfg.wiredCap cfg.bucketCap) cfg.hDyn

/-- Exact integer floor of KV high watermark `W_hi` (zero `Nat.sub` underflow). -/
def UmaConfig.wHiFloor (cfg : UmaConfig) : Int :=
  Int.ediv (cfg.effectiveCeiling - cfg.baseFootprint - cfg.mPf -
    (cfg.chunkTok + cfg.bMax) * cfg.bKv) cfg.bKv

/-- Ceiling division `⌈a / b⌉` for `b > 0` (used strictly in the `ceil(W_hi)` negative control). -/
def ceilDivInt (a b : Int) : Int :=
  Int.ediv (a + b - 1) b

/-- Ceiling-rounded KV high watermark `⌈W_hi⌉` (used strictly in the `ceil(W_hi)` negative control). -/
def UmaConfig.wHiCeil (cfg : UmaConfig) : Int :=
  ceilDivInt (cfg.effectiveCeiling - cfg.baseFootprint - cfg.mPf -
    (cfg.chunkTok + cfg.bMax) * cfg.bKv) cfg.bKv

/-- Well-formedness preconditions for `UmaConfig`. -/
structure UmaConfig.Valid (cfg : UmaConfig) : Prop where
  bMax_nonneg : 0 ≤ cfg.bMax
  bKv_pos : 0 < cfg.bKv
  chunk_nonneg : 0 ≤ cfg.chunkTok
  mPf_nonneg : 0 ≤ cfg.mPf
  sFix_nonneg : 0 ≤ cfg.sFixInit
  scratch_nonneg : 0 ≤ cfg.scratchMax
  nonWired_nonneg : 0 ≤ cfg.nonWiredBytes
  wHi_nonneg : 0 ≤ cfg.wHiFloor

/-- Runtime state of the Two-Cap UMA serving controller (`Int`-safe). -/
structure UmaState where
  activeB : Int
  kvTok : Int
  sFix : Int
  uRecl : Int
  wiredPeak : Int
  combinedPeak : Int
  uPeak : Int
  deriving DecidableEq

/-- Non-reclaimable Band-2 memory `U_non_recl = U_total - U_recl`. -/
def UmaState.uNonRecl (cfg : UmaConfig) (st : UmaState) : Int :=
  cfg.weights + st.activeB * st.sFix + st.kvTok * cfg.bKv +
    cfg.scratchMax + cfg.ioAccel + cfg.aneHeap

/-- Total host memory footprint `U_total = U_non_recl + U_recl` (including reclaimable cache). -/
def UmaState.uTotal (cfg : UmaConfig) (st : UmaState) : Int :=
  st.uNonRecl cfg + st.uRecl

/-- Discrete serving actions on `UmaState` (un-clamped KV growth with explicit KV release
and rolling-batch mixed prefill+decode exercising the joint `(chunkTok + bMax) * bKv + mPf` reserve). -/
inductive UmaAction where
  | admitSlot
  | prefillChunk (tok : Int)
  | decodeStep
  | prefillAndDecode (tok : Int)
  | completeSlot (newSFix freedKv : Int)
  | releaseKv (tok : Int)
  | reclaimCache (bytes : Int)

/-- Parameterized guarded transition function using KV high watermark `wHi`, sticky `sFix`
(`newSFix ≤ sFix`), explicit un-clamped KV growth/release, and Band-2 accounting via
`UmaState.uNonRecl` (independent of reclaimable `uRecl`). -/
def umaStepWith (cfg : UmaConfig) (wHi : Int) (st : UmaState) : UmaAction → UmaState
  | .admitSlot =>
      if st.activeB + 1 ≤ cfg.bMax ∧ st.kvTok ≤ wHi then
        let st' := { st with activeB := st.activeB + 1 }
        let comb := st'.uNonRecl cfg
        let wired := comb - cfg.nonWiredBytes
        { st' with
          wiredPeak := max st.wiredPeak wired
          combinedPeak := max st.combinedPeak comb
          uPeak := max st.uPeak comb }
      else st
  | .prefillChunk tok =>
      if 0 ≤ tok ∧ tok ≤ cfg.chunkTok ∧ st.kvTok ≤ wHi then
        let st' := { st with kvTok := st.kvTok + tok }
        let peakComb := st'.uNonRecl cfg + cfg.mPf
        let peakWired := peakComb - cfg.nonWiredBytes
        { st' with
          wiredPeak := max st.wiredPeak peakWired
          combinedPeak := max st.combinedPeak peakComb
          uPeak := max st.uPeak peakComb }
      else st
  | .decodeStep =>
      if st.kvTok ≤ wHi then
        let st' := { st with kvTok := st.kvTok + st.activeB }
        let peakComb := st'.uNonRecl cfg
        let peakWired := peakComb - cfg.nonWiredBytes
        { st' with
          wiredPeak := max st.wiredPeak peakWired
          combinedPeak := max st.combinedPeak peakComb
          uPeak := max st.uPeak peakComb }
      else st
  | .prefillAndDecode tok =>
      if 0 ≤ tok ∧ tok ≤ cfg.chunkTok ∧ st.kvTok ≤ wHi then
        let st' := { st with kvTok := st.kvTok + tok + st.activeB }
        let peakComb := st'.uNonRecl cfg + cfg.mPf
        let peakWired := peakComb - cfg.nonWiredBytes
        { st' with
          wiredPeak := max st.wiredPeak peakWired
          combinedPeak := max st.combinedPeak peakComb
          uPeak := max st.uPeak peakComb }
      else st
  | .completeSlot newSFix freedKv =>
      if 1 ≤ st.activeB ∧ 0 ≤ newSFix ∧ newSFix ≤ st.sFix ∧
          0 ≤ freedKv ∧ freedKv ≤ st.kvTok then
        let st' := { st with
          activeB := st.activeB - 1
          sFix := newSFix
          kvTok := st.kvTok - freedKv }
        let comb := st'.uNonRecl cfg
        let wired := comb - cfg.nonWiredBytes
        { st' with
          wiredPeak := max st.wiredPeak wired
          combinedPeak := max st.combinedPeak comb
          uPeak := max st.uPeak comb }
      else st
  | .releaseKv tok =>
      if 0 ≤ tok ∧ tok ≤ st.kvTok then
        let st' := { st with kvTok := st.kvTok - tok }
        let comb := st'.uNonRecl cfg
        let wired := comb - cfg.nonWiredBytes
        { st' with
          wiredPeak := max st.wiredPeak wired
          combinedPeak := max st.combinedPeak comb
          uPeak := max st.uPeak comb }
      else st
  | .reclaimCache bytes =>
      if 0 ≤ bytes ∧ bytes ≤ st.uRecl then
        { st with uRecl := st.uRecl - bytes }
      else st

/-- Safe production transition function using exact floored watermark `cfg.wHiFloor`. -/
def umaStep (cfg : UmaConfig) (st : UmaState) (a : UmaAction) : UmaState :=
  umaStepWith cfg cfg.wHiFloor st a

/-- Joint inductive safety invariant covering BOTH static caps (`wiredCap`, `bucketCap`)
AND live headroom (`hDyn`), un-clamped KV excursion bound `kvTok ≤ wHiFloor + chunkTok + bMax`,
sticky `sFix`, and Band-2 non-reclaimable ceiling `uNonRecl ≤ effectiveCeiling`. -/
structure UmaSafeInv (cfg : UmaConfig) (st : UmaState) : Prop where
  activeB_nonneg : 0 ≤ st.activeB
  activeB_le : st.activeB ≤ cfg.bMax
  kvTok_nonneg : 0 ≤ st.kvTok
  kvTok_le : st.kvTok ≤ cfg.wHiFloor + cfg.chunkTok + cfg.bMax
  sFix_nonneg : 0 ≤ st.sFix
  sFix_sticky : st.sFix ≤ cfg.sFixInit
  uRecl_nonneg : 0 ≤ st.uRecl
  uNonRecl_safe : st.uNonRecl cfg ≤ cfg.effectiveCeiling
  wired_safe : st.wiredPeak ≤ cfg.wiredCap
  bucket_safe : st.combinedPeak ≤ cfg.bucketCap
  hdyn_safe : st.uPeak ≤ cfg.hDyn

/-! ### 5. Rescued `H7.2(1)` — Hardware-Independent Cyclic Sub-`kL` LRU State Machine -/

/-- Exact list-recency LRU cache step of capacity `S` (head = MRU, tail = LRU). -/
def lruStep {α : Type} [DecidableEq α] (S : Nat) (cache : List α) (x : α) : Bool × List α :=
  (cache.contains x, (x :: cache.erase x).take S)

/-- LRU cache state immediately before access `t` (after processing `0, ..., t - 1`). -/
def lruStateAt {α : Type} [DecidableEq α] (S : Nat) (c₀ : List α) (trace : Nat → α) :
    Nat → List α
  | 0 => c₀
  | t + 1 => (lruStep S (lruStateAt S c₀ trace t) (trace t)).2

/-- Whether access `t` is a cache hit (`true`) or miss (`false`). -/
def lruHitAt {α : Type} [DecidableEq α] (S : Nat) (c₀ : List α) (trace : Nat → α) (t : Nat) :
    Bool :=
  (lruStep S (lruStateAt S c₀ trace t) (trace t)).1

/-- Cumulative cache hits over the window `[start, start + horizon)`. -/
def lruHitCount {α : Type} [DecidableEq α] (S : Nat) (c₀ : List α) (trace : Nat → α)
    (start : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => lruHitCount S c₀ trace start n + if lruHitAt S c₀ trace (start + n) then 1 else 0

/-- Reverse window `[trace (t₀ + m - 1), ..., trace t₀]` of `m` consecutive accesses. -/
def revWindow {α : Type} (trace : Nat → α) (t₀ : Nat) : Nat → List α
  | 0 => []
  | m + 1 => trace (t₀ + m) :: revWindow trace t₀ m

/-- Layer-ordered cyclic MoE `(layer, expert)` access stream for `L` layers, top-`k` experts. -/
def moeCyclicTrace (L k : Nat) (expertAt : Nat → Nat → Nat) (t : Nat) : Nat × Nat :=
  ((t / k) % L, expertAt ((t / k) % L) (t % k))

end ServingControl
