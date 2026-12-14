import ExactPrelude

/-!
# RuntimeGuardrailsDefs
Shared Pure-`Init` definitions for all 6 restored `/frontier-ml-architect` Wave-3
guardrail theorems (`U1.1`, `U2.4`, `U3.3`, `U4.3` + rescued `U4.2(2)` + `I1`,
`U5.4`, `U6.1`) and their explicit negative controls.

100% Pure-`Init` (`ExactPrelude` only — ZERO Mathlib, ZERO `sorry`, ZERO `partial def`).
-/

open ExactPrelude

/-! ## Section 1: `U1.1` — Trellis Distortion Decomposition -/

/-- Total distortion when `R_u = 1` uncoded bit is allocated to MSB/sign partitioning,
    contracting inter-coset error by `η` while leaving intra-coset error unchanged. -/
def distMSB (η D_inter D_intra : Rat) : Rat :=
  η * D_inter + D_intra

/-- Total distortion when `R_u = 1` uncoded bit is allocated to LSB refinement,
    cutting intra-coset error by `1/4` while leaving inter-coset error unchanged. -/
def distLSB (D_inter D_intra : Rat) : Rat :=
  D_inter + ((1 : Rat) / 4) * D_intra

/-! ## Section 2: `U2.4` — Integer Sylvester Matrices, `Tucker-2` & Affine Metadata Shares -/

/-- Exact integer sum over `Fin n`. -/
def sumFinInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFinInt (fun i => f i.succ)

/-- Integer `n × n` identity matrix. -/
def idMatInt (n : Nat) (i j : Fin n) : Int :=
  if i = j then 1 else 0

/-- Scalar multiple of an integer matrix. -/
def scaleMatInt {m n : Nat} (c : Int) (A : Fin m → Fin n → Int)
    (i : Fin m) (j : Fin n) : Int :=
  c * A i j

/-- Exact integer matrix multiplication. -/
def matMulInt {m r n : Nat} (A : Fin m → Fin r → Int) (B : Fin r → Fin n → Int)
    (i : Fin m) (j : Fin n) : Int :=
  sumFinInt (fun t => A i t * B t j)

/-- Exact integer Kronecker product indexed on `Fin m1 × Fin m2`. -/
def kronInt {m1 n1 m2 n2 : Nat}
    (A : Fin m1 → Fin n1 → Int) (B : Fin m2 → Fin n2 → Int)
    (p : Fin m1 × Fin m2) (q : Fin n1 × Fin n2) : Int :=
  A p.1 q.1 * B p.2 q.2

/-- Exact integer matrix multiplication on Kronecker-indexed matrices. -/
def kronMulInt {m1 r1 n1 m2 r2 n2 : Nat}
    (A : (Fin m1 × Fin m2) → (Fin r1 × Fin r2) → Int)
    (B : (Fin r1 × Fin r2) → (Fin n1 × Fin n2) → Int)
    (p : Fin m1 × Fin m2) (q : Fin n1 × Fin n2) : Int :=
  sumFinInt (fun t1 => sumFinInt (fun t2 => A p (t1, t2) * B (t1, t2) q))

/-- Concrete `2 × 2` unnormalized Hadamard matrix `[[1, 1], [1, -1]]`. -/
def H2Int (i j : Fin 2) : Int :=
  if i.val = 1 ∧ j.val = 1 then -1 else 1

/-- Single-expert asymmetric `Tucker-2` forward map `B_sh (C a)` with shared residual basis
    `B_sh : Fin d_model → Fin r → Rat` and private expert core `C : Fin r → Fin d_ff → Rat`. -/
def tucker2Expert {d_model r d_ff : Nat}
    (B_sh : Fin d_model → Fin r → Rat)
    (C : Fin r → Fin d_ff → Rat)
    (a : Fin d_ff → Rat)
    (i : Fin d_model) : Rat :=
  sumFin (fun k => B_sh i k * sumFin (fun j => C k j * a j))

/-- Full affine `(scale + w_min)` per-element metadata MSE share at range `C`,
    floating-point relative ULP `u`, and bit-width `b` (`L = 2^b - 1`).
    Hardware hazard note: although `FP16` scales sharply cut metadata MSE at `Q6`/`Q8`,
    passing `FP16` scales into `BF16` linear `gather_qmm` triggers silent `FP32` upcast /
    mixed-dtype promotion hazards on Apple Silicon and is explicitly forbidden unless
    activations/compute also match `FP16` (or `BF16` scales are retained at `Q4`). -/
def affineElemMetaShare (C u : Rat) (b : Nat) : Rat :=
  let L : Rat := ((2 ^ b - 1 : Nat) : Rat)
  let metaTerm : Rat := (1 + 2 * C * C) * (u * u)
  let gridTerm : Rat := (4 * C * C) / (L * L)
  metaTerm / (metaTerm + gridTerm)

/-- Scale-only per-element metadata MSE share (ignoring `w_min` rounding error). -/
def scaleOnlyElemMetaShare (C u : Rat) (b : Nat) : Rat :=
  let L : Rat := ((2 ^ b - 1 : Nat) : Rat)
  let metaTerm : Rat := (1 + C * C) * (u * u)
  let gridTerm : Rat := (4 * C * C) / (L * L)
  metaTerm / (metaTerm + gridTerm)

/-- Full affine `(scale + w_min)` group-mean (`rowMeanSq`) metadata MSE share
    for group size `g`, relative ULP `u`, and bit-width `b`. -/
def affineMeanMetaShare (u : Rat) (g b : Nat) : Rat :=
  let L : Rat := ((2 ^ b - 1 : Nat) : Rat)
  let metaTerm : Rat := 2 * (g : Rat) * (u * u)
  let gridTerm : Rat := 4 / (L * L)
  metaTerm / (metaTerm + gridTerm)

/-- Scale-only group-mean metadata MSE share (ignoring `w_min` rounding error). -/
def scaleOnlyMeanMetaShare (u : Rat) (g b : Nat) : Rat :=
  let L : Rat := ((2 ^ b - 1 : Nat) : Rat)
  let metaTerm : Rat := (g : Rat) * (u * u)
  let gridTerm : Rat := 4 / (L * L)
  metaTerm / (metaTerm + gridTerm)

/-! ## Section 3: `U3.3` — Boltzmann-Weight Attention Sinks (ZERO `Real.exp`) -/

/-- Single-sink needle-to-sink odds `W_N^s / W_S^s` at integer inverse-temperature `s`. -/
def singleSinkOdds (W_N W_S : Rat) (s : Nat) : Rat :=
  rpow W_N s / rpow W_S s

/-- Multi-sink partition sum `∑_{i ∈ S} W_i^s` at integer inverse-temperature `s`. -/
def sinkPartition {k : Nat} (W_S : Fin k → Rat) (s : Nat) : Rat :=
  sumFin (fun i => rpow (W_S i) s)

/-- Multi-sink needle-to-sink odds `W_N^s / ∑_{i ∈ S} W_i^s`. -/
def multiSinkOdds {k : Nat} (W_N : Rat) (W_S : Fin k → Rat) (s : Nat) : Rat :=
  rpow W_N s / sinkPartition W_S s

/-- Normalized Boltzmann attention distribution `p_j(s) = W_j^s / ∑_r W_r^s`. -/
def boltzmannProb {n : Nat} (W : Fin n → Rat) (s : Nat) (j : Fin n) : Rat :=
  rpow (W j) s / sumFin (fun r => rpow (W r) s)

/-! ## Section 4: `U4.3` — Steering, Shared-Weight Recurrences, Matrix Scaling & `int8_ef4` Pole-Zero -/

/-- Symmetric linear ablation `h ↦ h - α (uᵀ h) u`. -/
def symAblate {d : Nat} (u : Fin d → Rat) (α : Rat) (h : Fin d → Rat) (i : Fin d) : Rat :=
  h i - α * dot u h * u i

/-- One-sided ReLU anti-loop steering `h ↦ h - α max(0, uᵀ h) u` (`W5a`). -/
def reluSteer {d : Nat} (u : Fin d → Rat) (α : Rat) (h : Fin d → Rat) (i : Fin d) : Rat :=
  h i - α * rmax 0 (dot u h) * u i

/-- Rational matrix-vector product `(W h)_i = ∑_j W_{i,j} h_j`. -/
def matVec {d : Nat} (W : Fin d → Fin d → Rat) (h : Fin d → Rat) (i : Fin d) : Rat :=
  dot (W i) h

/-- Additive coherent looped recurrence `h^{(r+1)} = h^{(r)} + W h^{(r)} + δ`. -/
def cohLoopStep {d : Nat} (W : Fin d → Fin d → Rat) (δ h0 : Fin d → Rat) : Nat → Fin d → Rat
  | 0 => h0
  | r + 1 => fun i =>
      let prev := cohLoopStep W δ h0 r
      prev i + matVec W prev i + δ i

/-- Multiplicative shared-weight looped recurrence `h^{(r+1)} = h^{(r)} + (W + ΔW) h^{(r)}`. -/
def multLoopStep {d : Nat} (W dW : Fin d → Fin d → Rat) (h0 : Fin d → Rat) : Nat → Fin d → Rat
  | 0 => h0
  | r + 1 => fun i =>
      let prev := multLoopStep W dW h0 r
      prev i + matVec W prev i + matVec dW prev i

/-- Concrete `2 × 2` zero matrix, `-2 I₂`, and `(1, 0)` for `R10-bis` oscillation CE. -/
def zeroMat2 (_ _ : Fin 2) : Rat := 0
def negTwoId2 (i j : Fin 2) : Rat := if i = j then -2 else 0
def e0Vec2 (i : Fin 2) : Rat := if i.val = 0 then 1 else 0

/-- Squared Frobenius norm `‖M‖_F² = ∑_i ‖M_i‖₂²` of a `d × d` rational matrix. -/
def frobNormSq {d : Nat} (M : Fin d → Fin d → Rat) : Rat :=
  sumFin (fun i => normSq (M i))

/-- Model-II (post-transition ΣΔ) steady-state noise gain `(1 - 2 g γ + γ²) / (1 - g²)`. -/
def efModelIIVarGain (g γ : Rat) : Rat :=
  (1 - 2 * g * γ + γ * γ) / (1 - g * g)

/-- Model-I (pre-transition `gdn_kernels.py` `int8_ef4`) steady-state noise gain
    `(1 - 2 g² γ + g² γ²) / (1 - g²)`. -/
def efModelIVarGain (g γ : Rat) : Rat :=
  (1 - 2 * g * g * γ + g * g * γ * γ) / (1 - g * g)

/-! ## Section 5: `U5.4` — Formal Binned `ECE`, `CALM`, Finite Variance/Covariance & `PPI++` -/

/-- Exact division-free binned Expected Calibration Error:
    `ECE = ∑_{b : Fin B} |∑_{i : bin i = b} p_i * (1_{correct i} - conf i)|`. -/
def binnedECE {m B : Nat} (p : Fin m → Rat) (correct : Fin m → Bool)
    (conf : Fin m → Rat) (bin : Fin m → Fin B) : Rat :=
  sumFin (fun b =>
    rabs (sumFin (fun i =>
      if bin i = b then p i * ((if correct i then (1 : Rat) else 0) - conf i) else 0)))

/-- CALM canonical repeat-consistency rate `CR = P(pred_can1 = pred_can2)` across
    two unperturbed canonical runs (non-tautological; `CR = 1` holds specifically when
    the canonical judge is deterministic `pred_can1 = pred_can2`). -/
def calmCR {m : Nat} (p : Fin m → Rat) (pred_can1 pred_can2 : Fin m → Bool) : Rat :=
  probEvent p (fun i => decide (pred_can1 i = pred_can2 i))

/-- CALM perturbation robustness / retention rate `RR = P(pred_pert = pred_can)`. -/
def calmRR {m : Nat} (p : Fin m → Rat) (pred_can pred_pert : Fin m → Bool) : Rat :=
  probEvent p (fun i => decide (pred_pert i = pred_can i))

/-- CALM Bias Excess `E = CR - RR` comparing two canonical runs against a bias-perturbed run. -/
def calmExcess {m : Nat} (p : Fin m → Rat) (pred_can1 pred_can2 pred_pert : Fin m → Bool) : Rat :=
  calmCR p pred_can1 pred_can2 - calmRR p pred_can1 pred_pert

/-- Joint corruption rate `P(pred_can = Y ∧ pred_pert ≠ Y)` under bias perturbation. -/
def calmCorruptionRate {m : Nat} (p : Fin m → Rat) (Y pred_can pred_pert : Fin m → Bool) : Rat :=
  probEvent p (fun i => decide (pred_can i = Y i ∧ pred_pert i ≠ Y i))

/-- Joint recovery rate `P(pred_can ≠ Y ∧ pred_pert = Y)` under bias perturbation. -/
def calmRecoveryRate {m : Nat} (p : Fin m → Rat) (Y pred_can pred_pert : Fin m → Bool) : Rat :=
  probEvent p (fun i => decide (pred_can i ≠ Y i ∧ pred_pert i = Y i))

/-- Explicit `q`-state (`q ≥ 2`) witness family achieving `ECE = 0` and `CALM_Excess = 1 - 1/q`. -/
def calmWitnessProb (q : Nat) (_ : Fin q) : Rat := (1 : Rat) / (q : Rat)
def calmWitnessY (q : Nat) (i : Fin q) : Bool := decide (i.val ≠ 0)
def calmWitnessCan (q : Nat) (_ : Fin q) : Bool := true
def calmWitnessPert (q : Nat) (i : Fin q) : Bool := decide (i.val = 0)
def calmWitnessConf (q : Nat) (_ : Fin q) : Rat := ((q - 1 : Nat) : Rat) / (q : Rat)
def calmWitnessBin (q : Nat) (_ : Fin q) : Fin 1 := ⟨0, Nat.zero_lt_one⟩

/-- Finite-space covariance `Cov_p(X, Y) = E_p[(X - E_p[X])(Y - E_p[Y])]`. -/
def covFin {m : Nat} (p X Y : Fin m → Rat) : Rat :=
  let μX := expect p X
  let μY := expect p Y
  expect p (fun i => (X i - μX) * (Y i - μY))

/-- Finite-space variance `Var_p(X) = Cov_p(X, X)`. -/
def varFin {m : Nat} (p X : Fin m → Rat) : Rat :=
  covFin p X X

/-- Exact variance of the deterministic-`λ` `PPI++` estimator `Ȳ + λ (f̃̄ - f̄)`
    over `n` paired labeled anchors and `N` independent unlabeled draws. -/
def ppiVar {m : Nat} (p Y f : Fin m → Rat) (n N lam : Rat) : Rat :=
  varFin p (fun i => Y i - lam * f i) / n + (lam * lam * varFin p f) / N

/-- Optimal power-tuning weight `λ* = Cov(Y, f) / (Var(f) * (1 + n / N))`. -/
def ppiLambdaStar {m : Nat} (p Y f : Fin m → Rat) (n N : Rat) : Rat :=
  covFin p Y f / (varFin p f * (1 + n / N))

/-! ## Section 6: `U6.1` — Pre-Log `REOPOLD` Ratios & Pessimistic-Min Multi-Judge Space -/

/-- Symmetric skew-mixture likelihood ratio `((1 - lam) p_T + lam p_S) / (lam p_T + (1 - lam) p_S)`. -/
def reopoldSymRatio (lam p_T p_S : Rat) : Rat :=
  ((1 - lam) * p_T + lam * p_S) / (lam * p_T + (1 - lam) * p_S)

/-- One-sided floored likelihood ratio `max(p_T / p_S, lam / (1 - lam))` (`fs-47zn`). -/
def reopoldClipRatio (lam p_T p_S : Rat) : Rat :=
  rmax (p_T / p_S) (lam / (1 - lam))

/-- Exact minimum over a nonempty finite family `Fin (m + 1) → Rat`. -/
def minFin : {m : Nat} → (Fin (m + 1) → Rat) → Rat
  | 0, f => f 0
  | _ + 1, f => rmin (f 0) (minFin (fun i => f i.succ))

/-- Exact product over `Fin m → Rat`. -/
def prodFin : {m : Nat} → (Fin m → Rat) → Rat
  | 0, _ => 1
  | _ + 1, q => q 0 * prodFin (fun i => q i.succ)

/-- Exact sum over all `2^m` binary outcome tuples `Fin m → Bool`. -/
def sumBoolVec : {m : Nat} → ((Fin m → Bool) → Rat) → Rat
  | 0, f => f (fun i => Fin.elim0 i)
  | _ + 1, f =>
      sumBoolVec (fun tail => f (Fin.cases false tail)) +
      sumBoolVec (fun tail => f (Fin.cases true tail))

/-- Independent Bernoulli product probability of outcome tuple `b : Fin m → Bool`. -/
def indepWeight : {m : Nat} → (Fin m → Rat) → (Fin m → Bool) → Rat
  | 0, _, _ => 1
  | _ + 1, q, b =>
      (if b 0 then q 0 else 1 - q 0) *
      indepWeight (fun i => q i.succ) (fun i => b i.succ)

/-- Unanimous-acceptance indicator `∀ j, b j = true`. -/
def allTrue : {m : Nat} → (Fin m → Bool) → Bool
  | 0, _ => true
  | _ + 1, b => b 0 && allTrue (fun i => b i.succ)
