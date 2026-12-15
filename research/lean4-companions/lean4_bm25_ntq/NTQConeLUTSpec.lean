import Init.Data.Rat

/-!
# Frozen Specification: Package 6 (`fs-sh6e`)
# Deterministic Centered-Cone `alpha*(q)` Vector Algebra, Zero-Norm Sentinel,
# `256 B`/`1 KiB` FP16 LUT Footprints, & Sign-XOR Error Preservation

Pure-kernel Lean 4.36 frozen specification (`Init.Data.Rat` only, zero Mathlib).
Deterministic rational algebra only (Gaussian SQNR & LUT-vs-Horner live in `verify_ntq_exact_q.py`).
All target theorems MUST be proved without signature drift in `NTQConeLUTProofs.lean`.
-/

/-- Exact rational absolute value. -/
def rabs (x : Rat) : Rat := if 0 ≤ x then x else -x

/-- Exact finite-dimensional inner product over `List Rat`. -/
def vdot : List Rat → List Rat → Rat
  | x :: xs, y :: ys => x * y + vdot xs ys
  | _, _ => 0

/-- Exact squared Euclidean norm `‖x‖² = ⟨x, x⟩` over `List Rat`. -/
def vnorm2 (x : List Rat) : Rat := vdot x x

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

/-- Zero vector of length `n`. -/
def vzero (n : Nat) : List Rat := List.replicate n 0

/-- Optimal query-projection scalar `alpha*(q) = ⟨q, μ⟩ / ‖μ‖²`. -/
def alphaStar (q mu : List Rat) : Rat := vdot q mu / vnorm2 mu

/-- Unmasked centered-cone score `q_const + alpha * bias_d + scale_d * dot_qc`. -/
def rawCenteredScore (q_const alpha bias_d scale_d dot_qc : Rat) : Rat :=
  q_const + alpha * bias_d + scale_d * dot_qc

/-- Zero-mask-gated centered-cone score preserving exact `0` for zero-norm documents. -/
def maskedCenteredScore (is_zero : Bool) (q_const alpha bias_d scale_d dot_qc : Rat) : Rat :=
  if is_zero then 0 else rawCenteredScore q_const alpha bias_d scale_d dot_qc

/-- Positive-half 2 B FP16 LUT footprint (`8 * 2^k_fine * 2` B; 4 B FP32 LUT is `2×` larger). -/
def ntqPosTableBytes (k_fine : Nat) : Nat := 8 * (2 ^ k_fine) * 2

/-- Apple Silicon M4/M5 P-core L1D (`128 KiB = 131072` B; excludes `64 KiB` E-core L1D). -/
def appleL1DBytes : Nat := 131072

/-- Branchless sign-XOR reconstruction from a positive-magnitude LUT entry. -/
def ntqReconstruct (neg : Bool) (c : Rat) : Rat := if neg then -c else c

/-- Exact symmetric codebook target `(-1)^neg * posTable[idx]`. -/
def exactCodebookVal (posTable : Nat → Rat) (neg : Bool) (idx : Nat) : Rat :=
  (if neg then (-1 : Rat) else (1 : Rat)) * posTable idx

/-- Exact per-vector byte footprints for dimension `D` (multiple of 16). -/
def osq4bBytes (D : Nat) : Nat := D / 2 + 4
def grouped9Bytes (D : Nat) : Nat := D + D / 8 + 2 * (D / 16)
def pq4dBytes (D : Nat) : Nat := D / 8 + 8
def ntq44Bytes (D : Nat) : Nat := D / 2 + D / 2 + 8
def ntq46Bytes (D : Nat) : Nat := D / 2 + 3 * (D / 4) + 8
def osqFp16Bytes (D : Nat) : Nat := osq4bBytes D + 2 * D
def osqG9Bytes (D : Nat) : Nat := osq4bBytes D + grouped9Bytes D
def pq4dG9Bytes (D : Nat) : Nat := pq4dBytes D + grouped9Bytes D

/-! ## Frozen Target Theorems -/

/-- Theorem 6.1: Deterministic rational unit-sphere centered-cone inner-product identity over
    `List Rat` (specializing to `alpha = 1` and `alpha ≠ 0`) with `q = (q - alpha μ) + alpha μ`.
    Formalizes exact vector algebra only (no 4-bit quantizer, expectation, or SQNR in Lean). -/
theorem centered_cone_alpha_identity (q d mu : List Rat) (alpha : Rat)
    (hqm : q.length = mu.length) (hdm : d.length = mu.length)
    (hq : vnorm2 q = 1) (hd : vnorm2 d = 1) :
    vadd (vsub q (vscale alpha mu)) (vscale alpha mu) = q ∧
    vdot q d =
      (vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
      alpha * (-(1 / 2) * vnorm2 (vsub d mu)) +
      vdot (vsub q (vscale alpha mu)) (vsub d mu) ∧
    (alpha = 1 →
      vdot q d =
        (1 - (1 / 2) * vnorm2 (vsub q mu)) +
        (-(1 / 2) * vnorm2 (vsub d mu)) +
        vdot (vsub q mu) (vsub d mu)) ∧
    (alpha ≠ 0 →
      vdot q d =
        (vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
        alpha * (vdot (vsub (vscale (1 / alpha) q) mu) (vsub d mu) -
          (1 / 2) * vnorm2 (vsub d mu))) := by
  sorry

/-- Theorem 6.2a: Exact orthogonal projection identity proving `alpha*(q)` globally
    minimizes residual query energy `‖q - alpha μ‖²`, beating standard `alpha = 1` centering. -/
theorem alpha_star_minimizes_query_energy (q mu : List Rat) (alpha : Rat)
    (hqm : q.length = mu.length) (hmu : 0 < vnorm2 mu) :
    vnorm2 (vsub q (vscale alpha mu)) =
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) +
      (alpha - alphaStar q mu) * (alpha - alphaStar q mu) * vnorm2 mu ∧
    vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 (vsub q (vscale alpha mu)) ∧
    vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 (vsub q mu) := by
  sorry

/-- Theorem 6.2b: Optimal centered `alpha*(q)` strictly beats uncentered queries whenever
    `⟨q, μ⟩ ≠ 0`, cutting residual query energy to `≤ 36/61` (`> 40.9%` drop) at FiQA
    `bge`/`eg2` median alignment (`⟨q, μ⟩ ≥ 0.5, ‖μ‖² ≤ 0.61`) and to `≤ 11/60` (`> 81.6%` drop)
    in the sharp high-alignment regime (`⟨q, μ⟩ ≥ 0.7, ‖μ‖² ≤ 0.6`). -/
theorem centered_beats_uncentered_on_narrow_cone (q mu : List Rat)
    (hqm : q.length = mu.length) (hmu : 0 < vnorm2 mu) :
    vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 q ∧
    (vdot q mu ≠ 0 → vnorm2 (vsub q (vscale (alphaStar q mu) mu)) < vnorm2 q) ∧
    (vnorm2 q = 1 → (1 / 2 : Rat) ≤ vdot q mu → vnorm2 mu ≤ (61 / 100 : Rat) →
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ (36 / 61 : Rat)) ∧
    (vnorm2 q = 1 → (7 / 10 : Rat) ≤ vdot q mu → vnorm2 mu ≤ (6 / 10 : Rat) →
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ (11 / 60 : Rat)) := by
  sorry

/-- Theorem 6.3a: Interface check (`vdot q (vzero n) = 0` & `maskedCenteredScore true = 0`); substantive leakage proof is 6.3b. -/
theorem zero_mask_preserves_exact_zero (q : List Rat) (n : Nat)
    (q_const alpha bias_d scale_d dot_qc : Rat) :
    vdot q (vzero n) = 0 ∧
    maskedCenteredScore true q_const alpha bias_d scale_d dot_qc = vdot q (vzero n) := by
  sorry

/-- Theorem 6.3b: Unmasked zero-norm interior documents leak exact `⟨q, μ⟩` (zero-encoded path)
    or exact `alpha / 2` (unit-norm centered identity applied to `d = 0`). -/
theorem unmasked_interior_zero_leaks_q_const (q mu : List Rat) (alpha dot_qc : Rat)
    (hqm : q.length = mu.length) :
    rawCenteredScore (vdot q mu) alpha 0 0 dot_qc = vdot q mu ∧
    (vdot q mu ≠ 0 →
      rawCenteredScore (vdot q mu) alpha 0 0 dot_qc ≠ vdot q (vzero q.length)) ∧
    ((vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
      alpha * (-(1 / 2) * vnorm2 (vsub (vzero mu.length) mu)) +
      vdot (vsub q (vscale alpha mu)) (vsub (vzero mu.length) mu) = alpha / 2) := by
  sorry

/-- Theorem 6.4a: Exact positive-half 2 B FP16 LUT sizes (`256 B`, `1024 B`; 4 B FP32 LUT is `512 B`, `2048 B`). -/
theorem ntq_lut_exact_bytes :
    ntqPosTableBytes 4 = 256 ∧ ntqPosTableBytes 6 = 1024 := by
  sorry

/-- Theorem 6.4b: FP16 LUTs occupy `< 1%` of `128 KiB` P-core L1D (not `64 KiB` E-core or `2048 B` FP32 `k_fine=6`: `1.5625%`). -/
theorem ntq_lut_under_1pct_l1d :
    ((ntqPosTableBytes 4 : Rat) / (appleL1DBytes : Rat)) < (2 / 1000 : Rat) ∧
    ((ntqPosTableBytes 6 : Rat) / (appleL1DBytes : Rat)) < (8 / 1000 : Rat) ∧
    ((ntqPosTableBytes 6 : Rat) / (appleL1DBytes : Rat)) < (1 / 100 : Rat) := by
  sorry

/-- Theorem 6.4c: Sign-invariance of rational absolute error (`|±a - ±b| = |a - b|`) for arbitrary
    uninterpreted functions `exactTable, storedTable, poly : Nat → Rat`:
    - Sign-XOR reconstruction preserves any pointwise bound `|storedTable idx - exactTable idx| ≤ eps_lut`;
    - Pointwise equality `storedTable idx = exactTable idx` gives `0` reconstructed error;
    - Reconstructed error comparison reduces iff to unsigned error `|storedTable idx - exactTable idx| < |poly idx - exactTable idx|`.
    Scope: Lean formalizes no Horner polynomial or IEEE-754 rounding; concrete FP16 (`≤ 1/512`, worse than Horner)
    and FP32 (`> 200×` better than Horner) LUT-vs-Horner checks live in `verify_ntq_exact_q.py` + `receipt_fs_sh6e.json`. -/
theorem ntq_lut_zero_poly_error (exactTable storedTable poly : Nat → Rat)
    (eps_lut : Rat) (neg : Bool) (idx : Nat)
    (hstore : rabs (storedTable idx - exactTable idx) ≤ eps_lut) :
    rabs (ntqReconstruct neg (storedTable idx) - exactCodebookVal exactTable neg idx) ≤ eps_lut ∧
    (storedTable idx = exactTable idx →
      ntqReconstruct neg (storedTable idx) - exactCodebookVal exactTable neg idx = 0) ∧
    (rabs (ntqReconstruct neg (storedTable idx) - exactCodebookVal exactTable neg idx) <
       rabs (ntqReconstruct neg (poly idx) - exactCodebookVal exactTable neg idx) ↔
     rabs (storedTable idx - exactTable idx) < rabs (poly idx - exactTable idx)) := by
  sorry

/-- Theorem 6.5: Exact single-code storage dominance of `NTQ-(4+4)` and `NTQ-(4+6)`
    over `pq4d+g9`, `osq+g9`, and `osq+FP16` at `D = 1024` and for all `D = 16m` (`m ≥ 1`). -/
theorem ntq_bytes_beat_osq_fp16_and_g9 (m : Nat) (hm : 1 ≤ m) :
    ntq44Bytes 1024 = 1032 ∧
    ntq46Bytes 1024 = 1288 ∧
    pq4dG9Bytes 1024 = 1416 ∧
    osqG9Bytes 1024 = 1796 ∧
    osqFp16Bytes 1024 = 2564 ∧
    ((42 : Rat) / 100) < (((osqG9Bytes 1024 - ntq44Bytes 1024 : Nat) : Rat) / (osqG9Bytes 1024 : Rat)) ∧
    ((27 : Rat) / 100) < (((pq4dG9Bytes 1024 - ntq44Bytes 1024 : Nat) : Rat) / (pq4dG9Bytes 1024 : Rat)) ∧
    ((28 : Rat) / 100) < (((osqG9Bytes 1024 - ntq46Bytes 1024 : Nat) : Rat) / (osqG9Bytes 1024 : Rat)) ∧
    ((9 : Rat) / 100) < (((pq4dG9Bytes 1024 - ntq46Bytes 1024 : Nat) : Rat) / (pq4dG9Bytes 1024 : Rat)) ∧
    ((199 : Rat) / 100) ≤ ((osqFp16Bytes 1024 : Rat) / (ntq46Bytes 1024 : Rat)) ∧
    ntq44Bytes (16 * m) < ntq46Bytes (16 * m) ∧
    ntq46Bytes (16 * m) < pq4dG9Bytes (16 * m) ∧
    pq4dG9Bytes (16 * m) < osqG9Bytes (16 * m) ∧
    osqG9Bytes (16 * m) < osqFp16Bytes (16 * m) := by
  sorry
