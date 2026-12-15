import RuntimeGuardrailsDefs

/-!
# RuntimeGuardrailsSpec
Frozen challenge theorem signatures for Wave-3 **`W3-Guardrails`** (100% Pure-`Init`,
ZERO Mathlib): all 6 restored `/frontier-ml-architect` guardrail laws (`U1.1`, `U2.4`,
`U3.3`, `U4.3` + rescued `U4.2(2)` + `I1`, `U5.4`, `U6.1`) plus every required negative
control (`R1`, `w = 1_g`, `G = 4` boundary, `R9`, `R10-bis`, `R10-ter`, `I1` inversion).

Matches `RuntimeGuardrailsProofs.lean` declaration-for-declaration up to `:=`.
-/

open ExactPrelude

/-! ## Group 1: `U1.1` — Ungerboeck Rate-1/1 + Separated-Sign MSB-vs-LSB Dichotomy -/

/-- `U1.1(1)`: Any rate-1/1 bijection `(φ, ψ)` on the uncoded bitplane leaves product-codebook
    distortion attainability set-identical, while consuming `s_u > 0` state bits strictly
    shrinks coded states `s_c < S` (or multiplies total Viterbi states `2^(s_c + s_u)` by `≥ 2`). -/
theorem thm_u1_1_rate11_bijection_zero_gain_and_state_shrink
    {α β : Type} (φ : α → α) (ψ : α → α)
    (h_left : ∀ u, ψ (φ u) = u) (h_right : ∀ u, φ (ψ u) = u)
    (d : α × β → Rat) (S s_u s_c : Nat)
    (h_budget : s_c + s_u = S) (h_su : 0 < s_u) :
    (∀ r : Rat, (∃ u c, d (φ u, c) = r) ↔ (∃ u c, d (u, c) = r)) ∧
    (∀ r : Rat, (∃ u c, d (φ u, c) ≤ r) ↔ (∃ u c, d (u, c) ≤ r)) ∧
    s_c < S ∧
    2 * 2 ^ s_c ≤ 2 ^ (s_c + s_u) := by sorry

/-- `U1.1(2)`: Offset-binary coset shift achieves exact `4^{R_c} ≥ 4×` parallel squared-distance
    scaling (`R_c ≥ 1`), and origin-gapped signed antipodal constellations (`a, b ≥ r0 ≥ Δ`)
    achieve `(a + b)² ≥ 4 Δ²` (with exact threshold iff `r0 ≥ Δ` at `a = b = r0`). -/
theorem thm_u1_1_parallel_distance_offset_binary_and_origin_gapped
    (R_c : Nat) (hRc : 1 ≤ R_c)
    (Δ r0 a b : Rat) (hΔ : 0 < Δ)
    (hr0 : Δ ≤ r0) (ha : r0 ≤ a) (hb : r0 ≤ b) :
    (((2 ^ R_c : Nat) : Rat) * Δ) * (((2 ^ R_c : Nat) : Rat) * Δ) =
      rpow 4 R_c * (Δ * Δ) ∧
    4 * (Δ * Δ) ≤ rpow 4 R_c * (Δ * Δ) ∧
    4 * (Δ * Δ) ≤ (a + b) * (a + b) ∧
    (∀ r : Rat, 0 ≤ r → (4 * (Δ * Δ) ≤ (r + r) * (r + r) ↔ Δ ≤ r)) := by sorry

/-- `U1.1(2)` Negative Control (`R1`): Standard 4-PAM `{-3, -1, +1, +3}` partitioned into
    positive coset `pos = (1, 3)` and negative coset `neg = (-3, -1)` has intra-coset spacing
    `Δ = 2` (`d_intra² = 4`), origin clearance `r0 = 1 < 2 = Δ`, and minimum opposite-sign
    squared distance `d_inter² = (1 - (-1))² = 4`, giving exact ratio `4 / 4 = 1 < 4`. -/
theorem thm_u1_1_negctrl_4pam_no_4x_gain :
    let pos : Fin 2 → Rat := fun i => if i.val = 0 then 1 else 3
    let neg : Fin 2 → Rat := fun i => if i.val = 0 then -3 else -1
    let d_intra_sq : Rat := (pos 1 - pos 0) * (pos 1 - pos 0)
    let d_inter_sq : Rat := (pos 0 - neg 1) * (pos 0 - neg 1)
    d_intra_sq = 4 ∧
    (neg 1 - neg 0) * (neg 1 - neg 0) = d_intra_sq ∧
    pos 0 < pos 1 - pos 0 ∧
    (∀ i j : Fin 2, d_inter_sq ≤ (pos i - neg j) * (pos i - neg j)) ∧
    d_inter_sq = 4 ∧
    d_inter_sq / d_intra_sq = 1 ∧
    d_inter_sq / d_intra_sq < 4 := by sorry

/-- `U1.1(3)`: Exact MSB-vs-LSB bit-plane allocation crossover `(1 - η) D_inter < (3/4) D_intra`
    (specializing at `η = 0` and `η = 1/4`) plus LSB distortion floor `D_LSB ≥ D_inter` and
    corresponding SNR ceiling. -/
theorem thm_u1_1_msb_vs_lsb_crossover_and_floor
    (η D_inter D_intra σ2 : Rat)
    (h_intra : 0 ≤ D_intra) (h_inter : 0 < D_inter) (h_sig : 0 < σ2) :
    (distLSB D_inter D_intra < distMSB η D_inter D_intra ↔
      (1 - η) * D_inter < ((3 : Rat) / 4) * D_intra) ∧
    (distLSB D_inter D_intra < distMSB 0 D_inter D_intra ↔
      D_inter < ((3 : Rat) / 4) * D_intra) ∧
    (distLSB D_inter D_intra < distMSB ((1 : Rat) / 4) D_inter D_intra ↔
      D_inter < D_intra) ∧
    D_inter ≤ distLSB D_inter D_intra ∧
    σ2 / distLSB D_inter D_intra ≤ σ2 / D_inter := by sorry

/-! ## Group 2: `U2.4` — Sylvester Cancel, Hadamard Spike Dispersion, `Tucker-2` & Affine Metadata -/

/-- `U2.4(1a)`: Exact integer Sylvester involution `(Hm ⊗ Hk)(I_m ⊗ Hk) = k (Hm ⊗ I_k)`
    whenever `Hk² = k I_k`. -/
theorem thm_u2_4_sylvester_kronecker_cancellation
    {m k : Nat} (Hm : Fin m → Fin m → Int) (Hk : Fin k → Fin k → Int)
    (hHk : ∀ i j : Fin k, matMulInt Hk Hk i j = scaleMatInt (k : Int) (idMatInt k) i j) :
    ∀ p q : Fin m × Fin k,
      kronMulInt (kronInt Hm Hk) (kronInt (idMatInt m) Hk) p q =
        (k : Int) * kronInt Hm (idMatInt k) p q := by sorry

/-- `U2.4(1a)` Non-Vacuity Witness: Concrete `2 × 2` Hadamard `H2Int` satisfies `H2Int² = 2 I₂`. -/
theorem thm_u2_4_sylvester_H2_witness :
    ∀ i j : Fin 2, matMulInt H2Int H2Int i j = scaleMatInt 2 (idMatInt 2) i j := by sorry

/-- `U2.4(1b)` Unnormalized Spike Bound: Rational squared Hadamard spike bound
    `(dot u w)² ≤ (M + a)²` for `u_i² = 1`, `|w 0| ≤ M`, and `n · S_tail ≤ a²` (`a ≥ 0`).
    Normalized peak contraction `(dot u w)² / g ≤ M²` (strict for `g ≥ 5` or strict tail)
    and the `g = 4, w = (3, 1, 1, 1)` equality witness are proved immediately below in
    `thm_u2_4_hadamard_spike_contraction_sharp` and `thm_u2_4_hadamard_g4_boundary_witness`. -/
theorem thm_u2_4_hadamard_spike_bound_and_contraction
    {n : Nat} (u w : Fin (n + 1) → Rat) (M a : Rat)
    (hu : ∀ i, u i * u i = 1)
    (hM : 0 ≤ M) (hw0 : rabs (w 0) ≤ M)
    (ha : 0 ≤ a)
    (h_tail : (n : Rat) * normSq (fun j : Fin n => w j.succ) ≤ a * a) :
    dot u w * dot u w ≤ (M + a) * (M + a) := by sorry

/-- `U2.4(1b)` Peak Contraction (`g = n+1 ≥ 4`, weak `≤ M²`, strict `< M²` if `g ≥ 5` or strict tail). -/
theorem thm_u2_4_hadamard_spike_contraction_sharp
    {n : Nat} (u w : Fin (n + 1) → Rat) (M : Rat)
    (hn : 3 ≤ n) (hu : ∀ i, u i * u i = 1)
    (hM : 0 < M) (hw0 : rabs (w 0) ≤ M)
    (hdom : (n : Rat) * normSq (fun j : Fin n => w j.succ) ≤
      (((n + 1 : Nat) : Rat) / 4) * (M * M)) :
    (dot u w * dot u w) / ((n + 1 : Nat) : Rat) ≤ M * M ∧
    ((n : Rat) * normSq (fun j : Fin n => w j.succ) <
      (((n + 1 : Nat) : Rat) / 4) * (M * M) →
      (dot u w * dot u w) / ((n + 1 : Nat) : Rat) < M * M) ∧
    (4 ≤ n → (dot u w * dot u w) / ((n + 1 : Nat) : Rat) < M * M) := by sorry

/-- `U2.4(1b)` Exact `g = 4` Equality Witness (`w = (3, 1, 1, 1)`, `u = 1₄`):
    attains `(g - 1) S_tail = (g / 4) M²` and `(dot u w)² / g = M² = 9`. -/
theorem thm_u2_4_hadamard_g4_boundary_witness :
    let u : Fin 4 → Rat := fun _ => 1
    let w : Fin 4 → Rat := fun i => if i.val = 0 then 3 else 1
    (∀ i, u i * u i = 1) ∧
    (3 : Rat) * normSq (fun j : Fin 3 => w j.succ) = ((4 : Rat) / 4) * (3 * 3) ∧
    (dot u w * dot u w) / 4 = 3 * 3 := by sorry

/-- `U2.4(1c)` Negative Control (`w = 1_g`): For coherent all-ones vector `w = 1_g` and `u = 1_g`,
    Hadamard dispersion suffers exact `g×` peak squared blowup `(dot 1_g 1_g)² / g = g`
    (`64×`, i.e., `-18 dB` SQNR degradation at `g = 64`). -/
theorem thm_u2_4_negctrl_hadamard_ones_blowup
    (g : Nat) (hg : 0 < g) :
    let ones : Fin g → Rat := fun _ => 1
    (dot ones ones * dot ones ones) / (g : Rat) = (g : Rat) := by sorry

/-- `U2.4(2)`: Asymmetric `Tucker-2` with shared residual basis `B_sh` is strictly invariant
    to arbitrary independent private-mode permutations `(π, π_inv)` on `Fin d_ff`, and `B_sh`
    factors identically outside the weighted active-expert sum. -/
theorem thm_u2_4_tucker2_private_perm_invariance_and_factoring
    {d_model r d_ff A : Nat}
    (B_sh : Fin d_model → Fin r → Rat)
    (C : Fin A → Fin r → Fin d_ff → Rat)
    (a : Fin A → Fin d_ff → Rat)
    (w : Fin A → Rat)
    (π π_inv : Fin A → Fin d_ff → Fin d_ff)
    (h_left : ∀ e j, π_inv e (π e j) = j)
    (h_right : ∀ e j, π e (π_inv e j) = j) :
    (∀ e i, tucker2Expert B_sh (fun k j => C e k (π e j)) (fun j => a e (π e j)) i =
      tucker2Expert B_sh (C e) (a e) i) ∧
    (∀ i, sumFin (fun e => w e * tucker2Expert B_sh (C e) (a e) i) =
      sumFin (fun k => B_sh i k * sumFin (fun e => w e * sumFin (fun j => C e k j * a e j)))) := by sorry

/-- `U2.4(3)`: Full affine `(scale + w_min)` metadata MSE share is strictly increasing in
    bit-width `b` and group size `g`, strictly exceeds the scale-only share, and obeys the
    exact `Q4 / Q6 / Q8` crossover bounds at `C = 11/5, g = 32, u = 1/128`
    (`Q4 < 1%`, `Q6 > 10%`, `Q8 > 65%` elem; `Q4 ∈ (18%, 19%)`, `Q6 > 75%`, `Q8 > 98%` mean).
    Hardware hazard note: `FP16` scales in `BF16` linear `gather_qmm` trigger silent `FP32`
    upcast / mixed-dtype hazards on Apple Silicon and are explicitly forbidden unless linear
    activations match `FP16`. -/
theorem thm_u2_4_full_affine_metadata_crossover
    (C u : Rat) (hC : 0 < C) (hu : 0 < u)
    (b1 b2 g1 g2 : Nat) (hb1 : 1 ≤ b1) (hb12 : b1 < b2)
    (hg1 : 1 ≤ g1) (hg12 : g1 < g2) :
    affineElemMetaShare C u b1 < affineElemMetaShare C u b2 ∧
    affineMeanMetaShare u g1 b1 < affineMeanMetaShare u g1 b2 ∧
    affineMeanMetaShare u g1 b1 < affineMeanMetaShare u g2 b1 ∧
    scaleOnlyElemMetaShare C u b1 < affineElemMetaShare C u b1 ∧
    scaleOnlyMeanMetaShare u g1 b1 < affineMeanMetaShare u g1 b1 ∧
    affineElemMetaShare ((11 : Rat) / 5) ((1 : Rat) / 128) 4 < (1 : Rat) / 100 ∧
    (10 : Rat) / 100 < affineElemMetaShare ((11 : Rat) / 5) ((1 : Rat) / 128) 6 ∧
    (65 : Rat) / 100 < affineElemMetaShare ((11 : Rat) / 5) ((1 : Rat) / 128) 8 ∧
    (18 : Rat) / 100 < affineMeanMetaShare ((1 : Rat) / 128) 32 4 ∧
    affineMeanMetaShare ((1 : Rat) / 128) 32 4 < (19 : Rat) / 100 ∧
    (75 : Rat) / 100 < affineMeanMetaShare ((1 : Rat) / 128) 32 6 ∧
    (98 : Rat) / 100 < affineMeanMetaShare ((1 : Rat) / 128) 32 8 := by sorry

/-! ## Group 3: `U3.3` — Boltzmann-Weight Multi-Sink Trichotomy & Dual-Gate Feasibility -/

/-- `U3.3(1a)`: Single-sink (`|S| = 1`) exact monotonicity trichotomy of `(W_N / W_S)^s`. -/
theorem thm_u3_3_single_sink_boltzmann_trichotomy
    (W_N W_S : Rat) (hN : 0 < W_N) (hS : 0 < W_S) (s : Nat) :
    singleSinkOdds W_N W_S s = rpow (W_N / W_S) s ∧
    (W_N < W_S ↔ singleSinkOdds W_N W_S (s + 1) < singleSinkOdds W_N W_S s) ∧
    (W_N = W_S ↔ singleSinkOdds W_N W_S (s + 1) = singleSinkOdds W_N W_S s) ∧
    (W_S < W_N ↔ singleSinkOdds W_N W_S s < singleSinkOdds W_N W_S (s + 1)) := by sorry

/-- `U3.3(1b)`: Multi-sink monotone decrease whenever `∀ i ∈ S, W_N < W_i`, true asymptotic
    limit decay (`∃ T, ∀ t ≥ T, odds(t) < ε`) whenever `∃ i0 ∈ S, W_N < W_{i0}`, and exact
    discrete finite-difference iff `p_N(s + 1) < p_N(s) ↔ W_N < E_{p(s)}[W]`. -/
theorem thm_u3_3_multi_sink_monotone_and_finite_diff
    {k n : Nat} (W_N : Rat) (W_S : Fin (k + 1) → Rat) (W : Fin (n + 1) → Rat)
    (i_N : Fin (n + 1)) (s : Nat)
    (hN : 0 < W_N) (hWS : ∀ i, 0 < W_S i) (hW : ∀ j, 0 < W j) :
    ((∀ i, W_N < W_S i) → multiSinkOdds W_N W_S (s + 1) < multiSinkOdds W_N W_S s) ∧
    ((∃ i0, W_N < W_S i0) → ∀ ε : Rat, 0 < ε →
      ∃ T : Nat, ∀ t : Nat, T ≤ t → multiSinkOdds W_N W_S t < ε) ∧
    IsProbDist (boltzmannProb W s) ∧
    (boltzmannProb W (s + 1) i_N < boltzmannProb W s i_N ↔
      W i_N < expect (boltzmannProb W s) W) := by sorry

/-- `U3.3(1c)` Negative Control (`R9`): Multi-token sink `|S| = 2` with `W_S = [1, 1]` and
    `W_N = 3/2 < 2 = Z_S(1)` strictly grows needle-to-sink odds `3/4 → 9/8`. -/
theorem thm_u3_3_negctrl_r9_multi_sink_odds_growth :
    let W_S : Fin 2 → Rat := fun _ => 1
    let W_N : Rat := (3 : Rat) / 2
    W_N < sinkPartition W_S 1 ∧
    multiSinkOdds W_N W_S 1 = (3 : Rat) / 4 ∧
    multiSinkOdds W_N W_S 2 = (9 : Rat) / 8 ∧
    multiSinkOdds W_N W_S 1 < multiSinkOdds W_N W_S 2 := by sorry

/-- `U3.3(2)`: Exact sink-exempt affine-gauge dual-gate feasibility iff
    `W_N^(s-1) * W_S * (1 - p_0) > p_0 * L * W_D^s`, plus `B = 1` (`b = 0`) failure at `W_N ≤ 1`. -/
theorem thm_u3_3_dual_gate_feasibility_iff
    (W_N W_S W_D p_0 : Rat) (L s : Nat)
    (hN : 0 < W_N) (hS : 0 < W_S) (hD : 0 < W_D)
    (hL : 1 ≤ L) (hp0 : 0 < p_0) (hp1 : p_0 < 1) (hs : 2 ≤ s) :
    ((∃ B : Rat, 0 < B ∧
        W_N / W_S < rpow W_N s / (B * W_S) ∧
        p_0 ≤ (B * W_S) / (B * W_S + (L : Rat) * rpow W_D s)) ↔
      p_0 * (L : Rat) * rpow W_D s < rpow W_N (s - 1) * W_S * (1 - p_0)) ∧
    (W_N ≤ 1 → ¬ (W_N / W_S < rpow W_N s / (1 * W_S))) := by sorry

/-! ## Group 4: `U4.3` (+ Rescued `U4.2(2)` & `int8_ef4` Matched-Pole Discovery `I1`) -/

/-- `U4.3(1)`: State-blind half-bit (`k = 2 B`, `4^{-B} = 2^{-k}`) mixed-rate contamination via
    strict convexity of `2^{-k}` (`a < m < b`) times scalar stationary AR(1) gain `c / (1 - g²)`. -/
theorem thm_u4_3_state_blind_mixed_rate_contamination
    (a m b : Nat) (ham : a < m) (hmb : m < b)
    (c g : Rat) (hc : 0 < c) (hg : rabs g < 1) :
    let α : Rat := ((m - a : Nat) : Rat) / ((b - a : Nat) : Rat)
    0 < α ∧ α < 1 ∧
    (1 - α) * (a : Rat) + α * (b : Rat) = (m : Rat) ∧
    rpow ((1 : Rat) / 2) m <
      (1 - α) * rpow ((1 : Rat) / 2) a + α * rpow ((1 : Rat) / 2) b ∧
    (c * rpow ((1 : Rat) / 2) m) / (1 - g * g) <
      ((1 - α) * (c * rpow ((1 : Rat) / 2) a) + α * (c * rpow ((1 : Rat) / 2) b)) /
        (1 - g * g) := by sorry

/-- `U4.3(2)`: Signed-state symmetric linear ablation ratio `(-μ_fin) / μ_loop > 1` vs.
    one-sided ReLU steering (`W5a`) exact half-space invariance (`dot u h ≤ 0 → f_relu h = h`)
    and preserved positive-half-space rescue. -/
theorem thm_u4_3_signed_ablation_vs_relu_halfspace_invariance
    {d : Nat} (u : Fin d → Rat) (α μ_fin μ_loop : Rat)
    (hu : normSq u = 1) (hα : 0 < α)
    (hfin : μ_fin < 0) (hloop : 0 < μ_loop) (hasym : μ_loop < -μ_fin) :
    (∀ h : Fin d → Rat, dot u (symAblate u α h) = (1 - α) * dot u h) ∧
    rabs (-α * μ_fin) / rabs (-α * μ_loop) = (-μ_fin) / μ_loop ∧
    1 < (-μ_fin) / μ_loop ∧
    (∀ h : Fin d → Rat, dot u h ≤ 0 →
      (∀ i, reluSteer u α h i = h i) ∧ distSq (reluSteer u α h) h = 0) ∧
    (∀ h : Fin d → Rat, 0 ≤ dot u h →
      (∀ i, reluSteer u α h i = symAblate u α h i) ∧
      dot u (reluSteer u α h) = (1 - α) * dot u h) := by sorry

/-- `U4.3(3a)` (Repaired `R10` / `R10-bis`): Additive coherent tangent drift (`W h0 = 0, W δ = 0`)
    and nilpotent multiplicative tangent drift (`ΔW h0 = δ, ΔW δ = 0`) amplify squared drift
    quadratically as `R² ‖δ‖²`, vs. exact linear `R ‖δ‖²` for `R` mutually orthogonal equal-energy
    layer perturbations. -/
theorem thm_u4_3_coherent_tangent_drift_vs_orthogonal
    {d R : Nat} (W dW : Fin d → Fin d → Rat) (h0 δ : Fin d → Rat)
    (δs : Fin R → Fin d → Rat)
    (hWh0 : ∀ i, matVec W h0 i = 0)
    (hWδ : ∀ i, matVec W δ i = 0)
    (hdWh0 : ∀ i, matVec dW h0 i = δ i)
    (hdWδ : ∀ i, matVec dW δ i = 0)
    (h_eq_norm : ∀ j : Fin R, normSq (δs j) = normSq δ)
    (h_orth : ∀ j k : Fin R, j ≠ k → dot (δs j) (δs k) = 0) :
    (∀ r : Nat, normSq (fun i => cohLoopStep W δ h0 r i - h0 i) =
      (r : Rat) * (r : Rat) * normSq δ) ∧
    (∀ r : Nat, normSq (fun i => multLoopStep W dW h0 r i - h0 i) =
      (r : Rat) * (r : Rat) * normSq δ) ∧
    normSq (fun i => sumFin (fun j => δs j i)) = (R : Rat) * normSq δ ∧
    (2 ≤ R → 0 < normSq δ →
      normSq (fun i => sumFin (fun j => δs j i)) <
        (R : Rat) * (R : Rat) * normSq δ) := by sorry

/-- `U4.3(3a)` Negative Control (`R10-bis`): `W = 0, ΔW = -2 I₂, h0 = (1, 0)` satisfies
    `ΔW (ker W) ⊆ ker W` trivially yet oscillates with `‖h^r - h^0‖² ∈ {0, 4}` (`O(1)`, NOT `O(R²)`). -/
theorem thm_u4_3_negctrl_r10bis_oscillation_bounded :
    ∀ r : Nat,
      distSq (multLoopStep zeroMat2 negTwoId2 e0Vec2 r) e0Vec2 =
        (if r % 2 = 0 then 0 else 4) ∧
      distSq (multLoopStep zeroMat2 negTwoId2 e0Vec2 r) e0Vec2 ≤ 4 := by sorry

/-- `U4.3(3b)` (Repaired `R10-ter` + Fixed-Vector Negative Control):
    (a) For ANY `d × d` matrix `W_hat` (`d ≥ 1`) with nonzero rows and any `d`-sample
        row-isotropic residual ensemble `E : Fin d → Fin d → Fin d → Rat` (`∑_k E_{k,i,j} E_{k,i,l} = R_i δ_{j,l}`),
        per-row diagonal scaling removes at most (and at optimum exactly) fraction `1 / d` of total
        residual Frobenius energy, leaving `≥ (1 - 1 / d) ∑_k ‖E_k‖_F²`.
    (b) Explicit `R10-ter` fixed-vector negative control: on any fixed vector `y, y_hat` with
        nonzero entries, diagonal scaling `s_i = y_i / y_hat_i` achieves exact `0` error. -/
theorem thm_u4_3_matrix_diag_scaling_ceiling_and_r10ter_negctrl
    {d : Nat} (hd : 1 ≤ d)
    (W_hat : Fin d → Fin d → Rat)
    (E : Fin d → Fin d → Fin d → Rat)
    (R : Fin d → Rat)
    (hW : ∀ i, 0 < normSq (W_hat i))
    (hiso : ∀ i j l : Fin d,
      sumFin (fun k => E k i j * E k i l) = if j = l then R i else 0) :
    (∀ s : Fin d → Fin d → Rat,
      (((d - 1 : Nat) : Rat) / (d : Rat)) * sumFin (fun k => frobNormSq (E k)) ≤
        sumFin (fun k => frobNormSq (fun i j => (W_hat i j + E k i j) - s k i * W_hat i j))) ∧
    (sumFin (fun k => frobNormSq (fun i j =>
        (W_hat i j + E k i j) -
          (1 + dot (E k i) (W_hat i) / normSq (W_hat i)) * W_hat i j)) =
      (((d - 1 : Nat) : Rat) / (d : Rat)) * sumFin (fun k => frobNormSq (E k))) ∧
    (∀ y y_hat : Fin d → Rat, (∀ i, y_hat i ≠ 0) →
      distSq (fun i => (y i / y_hat i) * y_hat i) y = 0) := by sorry

/-- Rescued `U4.2(2)`: Single-step IEEE-754 ties-to-even needle erasure under crest factor
    `CF = |x2| / |x1| ≥ 2 q_max` (via `ExactPrelude.qRoundEven_eq_zero_of_rabs_le_half`),
    plus concrete sharpness boundary at `q_max = 7` (`CF = 14` erases vs. `CF = 13` survives). -/
theorem thm_u4_2p2_cf_needle_erasure_single_step
    (x1 x2 q_max : Rat) (hx1 : x1 ≠ 0) (hx2 : x2 ≠ 0) (hq : 0 < q_max)
    (hcf : 2 * q_max ≤ rabs x2 / rabs x1) :
    qRoundEven (x1 / (rabs x2 / q_max)) = 0 ∧
    qRoundEven ((1 : Rat) / ((14 : Rat) / 7)) = 0 ∧
    qRoundEven ((1 : Rat) / ((13 : Rat) / 7)) = 1 := by sorry

/-- New `I1` / `W11` `int8_ef4` Pole-Zero Identities (Model-II post-transition & Model-I
    pre-transition): exact algebraic completion of squares, global lower bound `≥ 1`, unique
    minimizers (`γ = g` for Model-II; `g = 0 ∨ γ = 1` for Model-I), and explicit `I1` sign
    inversion at `γ = 19/20` (`V_II(0, 19/20) = 761/400 > 1 = V_II(19/20, 19/20)`). -/
theorem thm_u4_3_int8_ef4_matched_pole_identities
    (g γ : Rat) (hg : rabs g < 1) :
    efModelIIVarGain g γ = 1 + ((g - γ) * (g - γ)) / (1 - g * g) ∧
    1 ≤ efModelIIVarGain g γ ∧
    (efModelIIVarGain g γ = 1 ↔ γ = g) ∧
    efModelIVarGain g γ = 1 + (g * g * (1 - γ) * (1 - γ)) / (1 - g * g) ∧
    1 ≤ efModelIVarGain g γ ∧
    (efModelIVarGain g γ = 1 ↔ (g = 0 ∨ γ = 1)) ∧
    efModelIIVarGain 0 ((19 : Rat) / 20) = (761 : Rat) / 400 ∧
    efModelIIVarGain ((19 : Rat) / 20) ((19 : Rat) / 20) = 1 ∧
    efModelIIVarGain ((19 : Rat) / 20) ((19 : Rat) / 20) <
      efModelIIVarGain 0 ((19 : Rat) / 20) := by sorry

/-! ## Group 5: `U5.4` — Weak-Judge FPR/AND-Voting, Formal `ECE=0` vs. `CALM=1-1/q`, Shared-Bias & `PPI++` -/

/-- `U5.4(1)`: Weak-judge joint/conditional FPR floor `≥ e_W - e_S` plus guarded AND-voting
    precision drop iff (`P(S=W) > 0, 0 < P(S=Y) < 1`). -/
theorem thm_u5_4_weak_judge_fpr_and_voting_iff
    {m : Nat} (p : Fin m → Rat) (hp : IsProbDist p)
    (Y S W : Fin m → Nat) :
    let e_S := probEvent p (fun i => decide (S i ≠ Y i))
    let e_W := probEvent p (fun i => decide (W i ≠ Y i))
    let jointFPR := probEvent p (fun i => decide (S i ≠ W i ∧ S i = Y i))
    let pAcc := probEvent p (fun i => decide (S i = Y i))
    let pAgr := probEvent p (fun i => decide (S i = W i))
    let pBoth := probEvent p (fun i => decide (S i = Y i ∧ S i = W i))
    let pWrongAgr := probEvent p (fun i => decide (S i ≠ Y i ∧ S i = W i))
    e_W - e_S ≤ jointFPR ∧
    (e_S < 1 → (e_W - e_S) / (1 - e_S) ≤ jointFPR / (1 - e_S)) ∧
    (0 < pAgr → 0 < pAcc → pAcc < 1 →
      (pBoth / pAgr < pAcc ↔ pBoth / pAcc < pWrongAgr / (1 - pAcc))) := by sorry

/-- `U5.4(2a)`: Explicit `q`-state (`q ≥ 2`) rational family proving exact zero binned `ECE = 0`
    (with strictly interior calibrated confidence `conf ∈ (0, 1)`) simultaneously with
    `CALM_Excess = CR - RR = 1 - 1/q` (instantiating the two-run `calmCR` on the deterministic
    canonical judge, plus `Corruption - Recovery = 1 - 1/q`), and explicitly yielding a witness
    with `ECE = 0` and `CALM_Excess > 1 - ε` for every `ε > 0`. -/
theorem thm_u5_4_ece_zero_vs_calm_excess_q_family
    (q : Nat) (hq : 2 ≤ q) :
    IsProbDist (calmWitnessProb q) ∧
    (∀ i : Fin q, 0 < calmWitnessConf q i ∧ calmWitnessConf q i < 1) ∧
    binnedECE (calmWitnessProb q)
      (fun i => decide (calmWitnessCan q i = calmWitnessY q i))
      (calmWitnessConf q) (calmWitnessBin q) = 0 ∧
    calmExcess (calmWitnessProb q) (calmWitnessCan q) (calmWitnessCan q) (calmWitnessPert q) =
      1 - (1 : Rat) / (q : Rat) ∧
    calmCorruptionRate (calmWitnessProb q) (calmWitnessY q) (calmWitnessCan q) (calmWitnessPert q) -
      calmRecoveryRate (calmWitnessProb q) (calmWitnessY q) (calmWitnessCan q) (calmWitnessPert q) =
      1 - (1 : Rat) / (q : Rat) ∧
    (∀ ε : Rat, 0 < ε → ∃ q' : Nat, 2 ≤ q' ∧
      binnedECE (calmWitnessProb q')
        (fun i => decide (calmWitnessCan q' i = calmWitnessY q' i))
        (calmWitnessConf q') (calmWitnessBin q') = 0 ∧
      1 - ε < calmExcess (calmWitnessProb q')
        (calmWitnessCan q') (calmWitnessCan q') (calmWitnessPert q')) := by sorry

/-- `U5.4(2b)`: Any additive shared bias `b` across two judges cancels identically in pointwise,
    expected, and squared-L2 inter-judge disagreement. -/
theorem thm_u5_4_shared_bias_cancellation
    {m : Nat} (p sA0 sB0 b : Fin m → Rat) :
    (∀ i, (sA0 i + b i) - (sB0 i + b i) = sA0 i - sB0 i) ∧
    expect p (fun i => (sA0 i + b i) - (sB0 i + b i)) = expect p (fun i => sA0 i - sB0 i) ∧
    distSq (fun i => sA0 i + b i) (fun i => sB0 i + b i) = distSq sA0 sB0 := by sorry

/-- `U5.4(3)`: Deterministic-`λ` `PPI++` exact unbiasedness (`E[f̃] = E[f]`, arbitrary systematic
    judge bias `E[f - Y]`), exact quadratic variance expansion, unique global minimum at `λ*`,
    and exact variance contraction `≤ Var(Y) / n` (strict `<` iff `Cov(Y, f) ≠ 0`). -/
theorem thm_u5_4_ppi_unbiased_and_variance_contraction
    {m m_u : Nat} (p : Fin m → Rat) (hp : IsProbDist p)
    (p_u : Fin m_u → Rat) (Y f : Fin m → Rat) (f_tilde : Fin m_u → Rat)
    (h_unlabeled_mean : expect p_u f_tilde = expect p f)
    (n N : Rat) (hn : 0 < n) (hN : 0 < N) (hvf : 0 < varFin p f) :
    (∀ lam : Rat, expect p Y + lam * (expect p_u f_tilde - expect p f) = expect p Y) ∧
    (∀ lam : Rat,
      ppiVar p Y f n N lam =
        ((1 + n / N) * varFin p f / n) * (lam * lam) -
          2 * (covFin p Y f / n) * lam + varFin p Y / n) ∧
    (∀ lam : Rat, ppiVar p Y f n N (ppiLambdaStar p Y f n N) ≤ ppiVar p Y f n N lam) ∧
    (∀ lam : Rat,
      ppiVar p Y f n N lam = ppiVar p Y f n N (ppiLambdaStar p Y f n N) ↔
        lam = ppiLambdaStar p Y f n N) ∧
    ppiVar p Y f n N (ppiLambdaStar p Y f n N) =
      varFin p Y / n - (covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) ∧
    ppiVar p Y f n N (ppiLambdaStar p Y f n N) ≤ varFin p Y / n ∧
    (ppiVar p Y f n N (ppiLambdaStar p Y f n N) < varFin p Y / n ↔ covFin p Y f ≠ 0) ∧
    0 ≤ ppiVar p Y f n N (ppiLambdaStar p Y f n N) ∧
    (covFin p Y f = 0 → ppiLambdaStar p Y f n N = 0) := by sorry

/-! ## Group 6: `U6.1` — Pre-Log `REOPOLD` Skew-Mixture, `Dr. GRPO` & Pessimistic-Min FPR + TPR Dual -/

/-- `U6.1(1)`: Pre-log `REOPOLD` skew-mixture positivity, exact two-sided envelope
    `λ/(1-λ) ≤ r_sym ≤ (1-λ)/λ`, exact attainment at both poles (`p_T = 0`, `p_S = 0`),
    exact sign equivalence `r_sym > 1 ↔ p_T > p_S`, and one-sided floor (`fs-47zn`). -/
theorem thm_u6_1_reopold_skew_mixture_envelope
    (lam p_T p_S : Rat)
    (hlam0 : 0 < lam) (hlam_half : lam < (1 : Rat) / 2)
    (hpT : 0 ≤ p_T) (hpS : 0 ≤ p_S) (hpos : 0 < p_T + p_S) :
    0 < lam * p_T + (1 - lam) * p_S ∧
    0 < (1 - lam) * p_T + lam * p_S ∧
    lam / (1 - lam) ≤ reopoldSymRatio lam p_T p_S ∧
    reopoldSymRatio lam p_T p_S ≤ (1 - lam) / lam ∧
    (p_T = 0 → reopoldSymRatio lam p_T p_S = lam / (1 - lam)) ∧
    (p_S = 0 → reopoldSymRatio lam p_T p_S = (1 - lam) / lam) ∧
    (1 < reopoldSymRatio lam p_T p_S ↔ p_S < p_T) ∧
    (reopoldSymRatio lam p_T p_S = 1 ↔ p_T = p_S) ∧
    (0 < p_S →
      lam / (1 - lam) ≤ reopoldClipRatio lam p_T p_S ∧
      (p_S ≤ p_T → reopoldClipRatio lam p_T p_S = p_T / p_S)) := by sorry

/-- `U6.1(2)`: `Dr. GRPO` length-bias inequality: for negative advantage `A < 0` and
    `0 < L1 < L2`, per-sequence `1/L` normalization strictly weakens per-token penalty on
    longer wrong rollouts `(-A)/L2 < (-A)/L1` (equivalently `A/L1 < A/L2`). -/
theorem thm_u6_1_dr_grpo_length_bias
    (A L1 L2 : Rat) (hA : A < 0) (hL1 : 0 < L1) (hL12 : L1 < L2) :
    (-A) / L2 < (-A) / L1 ∧ A / L1 < A / L2 := by sorry

/-- `U6.1(3a)`: Distribution-free pessimistic-min multi-judge FPR contraction (`≤ min_j FPR_j`)
    **AND** companion TPR contraction dual (`≤ min_j TPR_j`) across arbitrary correlated verifiers. -/
theorem thm_u6_1_pessimistic_min_fpr_and_tpr_dual
    {m n : Nat} (R : Fin (m + 1) → Fin n → Rat) (τ : Rat)
    (p_inv p_val : Fin n → Rat)
    (h_inv : IsProbDist p_inv) (h_val : IsProbDist p_val) :
    (∀ i, τ ≤ minFin (fun j => R j i) ↔ ∀ j, τ ≤ R j i) ∧
    probEvent p_inv (fun i => decide (τ ≤ minFin (fun j => R j i))) ≤
      minFin (fun j => probEvent p_inv (fun i => decide (τ ≤ R j i))) ∧
    probEvent p_val (fun i => decide (τ ≤ minFin (fun j => R j i))) ≤
      minFin (fun j => probEvent p_val (fun i => decide (τ ≤ R j i))) := by sorry

/-- `U6.1(3b)`: Independent binary verifiers over `{0, 1}^m`: `0 ≤ indepWeight q b`,
    `sumBoolVec (indepWeight q) = 1`, and unanimous acceptance probability `= prodFin q`
    (strict contraction `prodFin q < minFin q` for `m ≥ 2` is proved immediately below). -/
theorem thm_u6_1_pessimistic_min_independent_product
    {m : Nat} (q : Fin m → Rat)
    (hq0 : ∀ j, 0 ≤ q j) (hq1 : ∀ j, q j ≤ 1) :
    (∀ b : Fin m → Bool, 0 ≤ indepWeight q b) ∧
    sumBoolVec (indepWeight q) = 1 ∧
    sumBoolVec (fun b => if allTrue b then indepWeight q b else 0) = prodFin q := by sorry

/-- `U6.1(3b)` Strict Independence Contraction (`m = k + 2 ≥ 2`, `0 < q_j < 1`):
    `prodFin q < minFin q`. -/
theorem thm_u6_1_pessimistic_min_independent_strict_contraction
    {k : Nat} (q : Fin (k + 2) → Rat)
    (hq0 : ∀ j, 0 < q j) (hq1 : ∀ j, q j < 1) :
    prodFin q < minFin q := by sorry
