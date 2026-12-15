import StealPivotsDefs

/-!
# StealPivotsSpec
Frozen Pure-`Init` challenge specifications (`Init.Data.Rat` only — ZERO Mathlib) for the
6 post-audit `/steal` pivot theorem families (`fs-eb77`).

Matches `StealPivotsProofs.lean` declaration-for-declaration up to `:=`.
`sorry` appears ONLY in this frozen specification file.
-/

namespace StealPivots

/-! ## Family 1: TurboQuant (`Q3_LM + 1b QJL`) vs 0-Bit `gamma_K*` (`fs-59y2`) -/

/-- **Theorem 1a (Lloyd-Max Orthogonality & 0-Bit `gamma_K*` Unbiasedness):**
    For any unit vector `k` (`‖k‖² = 1`) and Lloyd-Max reconstruction `k_hat` satisfying
    centroid orthogonality `⟨k_hat, k - k_hat⟩ = 0` with distortion `D = ‖k - k_hat‖² ∈ (0, 1)`:
    (1) exact norm shrinkage `‖k_hat‖² = 1 - D` and radial projection `⟨k, k_hat⟩ = 1 - D`;
    (2) exact perpendicular residual `e_perp = k_hat - (1 - D) k` satisfies `⟨k, e_perp⟩ = 0`
        and `‖e_perp‖² = D(1 - D)`;
    (3) 0-bit rescaling `gammaKStar D = 1 / (1 - D)` restores exact unit radial projection
        `⟨k, gamma_K* k_hat⟩ = 1` with total squared error `D / (1 - D)`. -/
theorem thm1a_lloyd_max_orth_decomposition_and_unbiased_gamma
    (k k_hat : List Rat) (D : Rat)
    (hlen : k.length = k_hat.length)
    (hk : vnorm2 k = 1)
    (horth : vdot k_hat (vsub k k_hat) = 0)
    (hD : vnorm2 (vsub k k_hat) = D)
    (hD1 : D < 1) :
    let e_perp := vsub k_hat (vscale (1 - D) k)
    let k_deb := vscale (gammaKStar D) k_hat
    vnorm2 k_hat = 1 - D ∧
    vdot k k_hat = 1 - D ∧
    vdot k e_perp = 0 ∧
    vnorm2 e_perp = D * (1 - D) ∧
    vdot k k_deb = 1 ∧
    vnorm2 (vsub k_deb k) = D / (1 - D) := by sorry

/-- **Theorem 1b (Exact `QJL` vs 0-Bit `gamma_K*` Distractor-Variance Crossover & `sig2` Monotonicity):**
    On `S^{d-1}` (`d ≥ 2`) with distortion `D ∈ (0, 1)`, radial variance `0 ≤ sig2 ≤ D(1 - D)`,
    and QJL variance constant `c_qjl > 0`:
    (1) exact `iff` crossover: `varGammaStar0 < varTQ0` iff the closed-form rational inequality holds;
    (2) finite-`d` radial fluctuation `sig2 > 0` strictly lowers `varGammaStar0` while strictly
        raising `varTQ0`, widening 0-bit `gamma_K*`'s advantage over 1-bit QJL;
    (3) under Archimedes' lower bound `223 / 142 ≤ c_qjl` (`< π/2`), for ALL `d ≥ 64` and ALL
        `0 < D ≤ 3/10` (covering 2-bit, 3-bit, and 4-bit Lloyd-Max), 0-bit `gamma_K*` has
        strictly smaller orthogonal distractor variance than 1-bit QJL. -/
theorem thm1b_qjl_vs_gammaK_distractor_variance_crossover
    (d : Nat) (D sig2 c_qjl : Rat)
    (hd : 2 ≤ d) (hD0 : 0 < D) (hD1 : D < 1)
    (hsig0 : 0 ≤ sig2) (hsig1 : sig2 ≤ D * (1 - D)) :
    0 ≤ varGammaStar0 d D sig2 ∧
    (varGammaStar0 d D sig2 < varTQ0 d D sig2 c_qjl ↔
      ((d : Rat) + ((1 - D) * (1 - D))) * (D * (1 - D) - sig2) <
        ((1 - D) * (1 - D)) * (((d : Rat) - 1) * (c_qjl * D))) ∧
    (0 < sig2 →
      varGammaStar0 d D sig2 < varGammaStar0 d D 0 ∧
      varTQ0 d D 0 c_qjl < varTQ0 d D sig2 c_qjl) ∧
    (64 ≤ d → D ≤ (3 : Rat) / 10 → (223 : Rat) / 142 ≤ c_qjl →
      varGammaStar0 d D sig2 < varTQ0 d D sig2 c_qjl) := by sorry

/-- **Theorem 1c (`Q3_LM + 1b QJL` Kill Certificate, `Q4_LM` Iso-Bit Dominance, & Needle Crossover):**
    At `d = 128`, Gaussian Lloyd-Max `D3 = 34542 / 1000000`, `D4 = 9497 / 1000000`, `c_qjl ≥ 223/142`:
    (1) `TurboQuant (Q3_LM + 1b QJL)` inflates orthogonal distractor variance by `> 1.49×` over
        `Q3_LM + 0b gamma_K*` and `> 1.60×` over bare `Q3_LM` (for all valid `sig2`);
    (2) at iso-bit budget (`Q4_LM + 0b gamma_K*` at `4.25 bpw` vs `Q3_LM + 1b QJL + b_rnorm` for
        any `b_rnorm > 0`), `Q4_LM + 0b gamma_K*` uses strictly fewer bits AND cuts orthogonal
        distractor variance by `> 5.58×` vs `TurboQuant (Q3_LM + 1b QJL)`;
    (3) exact needle-vs-distractor MSE separation between `gamma_K*` and bare `Q_b`:
        at `s2 = 1` (needle), `mseGammaStar < mseBare` iff `sig2 * (2 - D) < D * (1 - D)^2`,
        whereas at `s2 = 0` (distractor), `mseBare < mseGammaStar` whenever `sig2 < D * (1 - D)`. -/
theorem thm1c_q3_turboquant_kill_and_q4_isobit_dominance
    (sig2_3 sig2_4 c_qjl b_rnorm D sig2 : Rat)
    (hs3_0 : 0 ≤ sig2_3) (hs3_1 : sig2_3 ≤ (34542 : Rat) / 1000000 * (1 - (34542 : Rat) / 1000000))
    (hs4_0 : 0 ≤ sig2_4) (hs4_1 : sig2_4 ≤ (9497 : Rat) / 1000000 * (1 - (9497 : Rat) / 1000000))
    (hc : (223 : Rat) / 142 ≤ c_qjl) (hbr : 0 < b_rnorm)
    (hD0 : 0 < D) (hD1 : D < 1) (hs0 : 0 ≤ sig2) (hs1 : sig2 ≤ D * (1 - D)) :
    let D3 : Rat := (34542 : Rat) / 1000000
    let D4 : Rat := (9497 : Rat) / 1000000
    0 ≤ varGammaStar0 128 D3 sig2_3 ∧
    0 ≤ varGammaStar0 128 D4 sig2_4 ∧
    0 ≤ varGammaStar0 128 D sig2 ∧
    0 ≤ mseGammaStar 128 D sig2 1 ∧
    mseTQ 128 D3 sig2_3 0 c_qjl = varTQ0 128 D3 sig2_3 c_qjl ∧
    0 < mseTQ 128 D3 sig2_3 1 c_qjl ∧
    ((149 : Rat) / 100) * varGammaStar0 128 D3 sig2_3 < varTQ0 128 D3 sig2_3 c_qjl ∧
    ((160 : Rat) / 100) * varBare0 128 D3 sig2_3 < varTQ0 128 D3 sig2_3 c_qjl ∧
    ((17 : Rat) / 4 < (13 : Rat) / 4 + 1 + b_rnorm) ∧
    ((558 : Rat) / 100) * varGammaStar0 128 D4 sig2_4 < varTQ0 128 D3 sig2_3 c_qjl ∧
    (mseGammaStar 128 D4 sig2_4 1 < mseTQ 128 D3 sig2_3 1 c_qjl ↔
      128 * sig2_4 < ((1 - D4) * (1 - D4)) * (c_qjl * D3 - (D3 * D3 + sig2_3))) ∧
    (sig2_3 ≤ (1 : Rat) / 1000 → sig2_4 ≤ (18 : Rat) / 100000 →
      ((216 : Rat) / 100) * mseGammaStar 128 D4 sig2_4 1 < mseTQ 128 D3 sig2_3 1 c_qjl) ∧
    (mseGammaStar 128 D sig2 1 < mseBare 128 D sig2 1 ↔
      sig2 * (2 - D) < D * ((1 - D) * (1 - D))) ∧
    (sig2 < D * (1 - D) → mseBare 128 D sig2 0 < mseGammaStar 128 D sig2 0) := by sorry

/-- **Theorem 1d (Negative Control — High-Distortion Sub-1-Bit Regime Where 1-Bit QJL Wins):**
    When distortion `D = 2/5` exceeds `1 - 2/π ≈ 0.3634` (at `d = 128`, `sig2 = 0`, `c_qjl ≤ 11/7`),
    1-bit QJL beats 0-bit `gamma_K*` on orthogonal distractors, proving the distortion threshold
    `D < 1 - 2/π` in Theorem 1b is sharp and necessary. -/
theorem thm1d_turboquant_high_distortion_negctrl
    (c_qjl : Rat) (hc0 : (223 : Rat) / 142 ≤ c_qjl) (hc1 : c_qjl ≤ (11 : Rat) / 7) :
    0 < varTQ0 128 ((2 : Rat) / 5) 0 c_qjl ∧
    varTQ0 128 ((2 : Rat) / 5) 0 c_qjl < varGammaStar0 128 ((2 : Rat) / 5) 0 := by sorry

/-! ## Family 2: Positive `SplitZip-Top15-Sentinel` Zero-Immunity & Crossover (`fs-8mfo` / `fs-ppfk`) -/

/-- **Theorem 2a (Exact `0.0 ULP` Lossless Round-Trip Bijection & Zero-Hit Guarantee):**
    For every 16-bit BF16 word `w < 65536` (normal, subnormal, `±0.0`, `Inf`, `NaN`) and every
    15-entry exponent dictionary `dict`:
    (1) `sz15DecodeWord dict (sz15EncodeWord dict w) = w` identically;
    (2) if `0` is present in `dict` (`∃ i : Fin 15, dict i = 0`), then `+0.0` (`w = 0`),
        `-0.0` (`w = 32768`), and EVERY subnormal (`bf16Exp w = 0`) encode with zero escape bits
        (`sz15WordBits c_esc (sz15EncodeWord dict w) = 12`). -/
theorem thm2a_splitzip15_lossless_roundtrip_exact
    (dict : Fin 15 → Nat) (w c_esc : Nat) (hw : w < 65536) :
    sz15DecodeWord dict (sz15EncodeWord dict w) = w ∧
    ((sz15EncodeWord dict w).nib ≤ 15 ∧
      (sz15EncodeWord dict w).sm < 256 ∧
      (∀ raw, (sz15EncodeWord dict w).esc = some raw → raw < 256)) ∧
    ((∃ i : Fin 15, dict i = 0) → bf16Exp w = 0 →
      (sz15EncodeWord dict w).nib < 15 ∧
      sz15WordBits c_esc (sz15EncodeWord dict w) = 12) ∧
    ((∃ i : Fin 15, dict i = 0) →
      sz15WordBits c_esc (sz15EncodeWord dict 0) = 12 ∧
      sz15WordBits c_esc (sz15EncodeWord dict 32768) = 12) := by sorry

/-- **Theorem 2b (Zero-Immunity Across Arbitrary Zero Fraction `p_0 ∈ [0, 1]` & `1.30×` Preservation):**
    (1) Finite-sequence immunity: when `0` is in `dict`, replacing any mask of positions in any
        exponent stream `exps` with `0` never increases `sz15EscapeCount`;
    (2) Exact mixture bit-rate `sz15Bits c_esc ((1 - p0) * eps_nz)` is monotonically non-increasing
        in `p0 ∈ [0, 1]` (and strictly flat `= 12` bits/elem = `4/3` ratio whenever `eps_nz = 0`);
    (3) Exact `1.30×` criterion: `16 / sz15Bits c_esc eps15 ≥ 13/10 ↔ c_esc * eps15 ≤ 4/13`;
    (4) At the `fs-8mfo` Part B operating gate (`c_esc = 16` per-64-tok-page escapes,
        `top15_cov ≥ 98.5%`, i.e., `eps_nz ≤ 3/200`), compression strictly exceeds `1.30×` for
        EVERY zero fraction `p0 ∈ [0, 1]`. -/
theorem thm2b_splitzip15_zero_immunity_and_1p30_preservation
    (dict : Fin 15 → Nat) (mask : List Bool) (exps : List Nat)
    (c_esc eps_nz p0 p1 eps15 : Rat)
    (hc : 0 ≤ c_esc) (henz0 : 0 ≤ eps_nz) (he15 : 0 ≤ eps15)
    (hp0 : 0 ≤ p0) (hp01 : p0 ≤ p1) (hp1 : p1 ≤ 1) :
    ((∃ i : Fin 15, dict i = 0) →
      sz15EscapeCount dict (injectZeros mask exps) ≤ sz15EscapeCount dict exps) ∧
    sz15Bits c_esc ((1 - p1) * eps_nz) ≤ sz15Bits c_esc ((1 - p0) * eps_nz) ∧
    (eps_nz = 0 → sz15Bits c_esc ((1 - p0) * eps_nz) = 12 ∧
      (16 : Rat) / sz15Bits c_esc ((1 - p0) * eps_nz) = (4 : Rat) / 3) ∧
    ((13 : Rat) / 10 ≤ (16 : Rat) / sz15Bits c_esc eps15 ↔ c_esc * eps15 ≤ (4 : Rat) / 13) ∧
    (eps_nz ≤ (3 : Rat) / 200 →
      (13 : Rat) / 10 < (16 : Rat) / sz15Bits 16 ((1 - p0) * eps_nz)) := by sorry

/-- **Theorem 2c (Exact Storage Crossovers vs `LoomKV v1` and `SplitZip Top-16`):**
    Exact `iff` bit-rate dominance conditions comparing `SplitZip-Top15-Sentinel` against
    `LoomKV v1` (`11 + 8 * e7`) and `SplitZip Top-16` (`12 + 24 * e16`), plus the matched-escape
    (`c_esc = 24`) exact penalty `24 * (e15 - e16)`. -/
theorem thm2c_splitzip15_storage_crossovers (c_esc e7 e15 e16 : Rat) :
    (sz15Bits c_esc e15 < loomV1Bits e7 ↔ c_esc * e15 + 1 < 8 * e7) ∧
    (sz15Bits 16 e15 < loomV1Bits e7 ↔ (1 : Rat) / 8 < e7 - 2 * e15) ∧
    (sz15Bits c_esc e15 < sz16Bits e16 ↔ c_esc * e15 < 24 * e16) ∧
    (sz15Bits 16 e15 < sz16Bits e16 ↔ 2 * e15 < 3 * e16) ∧
    (sz15Bits 24 e15 - sz16Bits e16 = 24 * (e15 - e16)) := by sorry

/-- **Theorem 2d (Negative Control — Omitting `0x00` Auto-Promotion Breaks `1.30×` at `p_0 = 10%`):**
    If `0x00` is excluded from `dict[0..14]`, zero elements escape (`eps_eff = p0 + (1 - p0) * eps_nz`),
    and at `c_esc = 16`, `p0 = 1/10`, even with `eps_nz = 0`, ratio collapses to `20/17 < 13/10`. -/
theorem thm2d_splitzip15_missing_zero_promotion_negctrl
    (dict : Fin 15 → Nat) (hno0 : ∀ i : Fin 15, dict i ≠ 0) :
    (sz15EncodeWord dict 0).nib = 15 ∧
    sz15WordBits 16 (sz15EncodeWord dict 0) = 28 ∧
    (16 : Rat) / sz15Bits 16 ((1 : Rat) / 10) = (20 : Rat) / 17 ∧
    (16 : Rat) / sz15Bits 16 ((1 : Rat) / 10) < (13 : Rat) / 10 := by sorry

/-! ## Family 3: Zero-LUT Progressive `OSQ-(4+4+2)` 2-Term `SDOT` & Rep-Tile Refinement (`fs-sh6e`) -/

/-- **Theorem 3a (Exact Zero-LUT Progressive `OSQ-(4+4+2)` Bit-Plane & 2-Term `SDOT` Identity):**
    (1) Pointwise integer bit-plane identity: for all `c0 < 16, c1 < 16, c2 < 4`,
        `b_hi = 16*c0 + c1 - 128` lies in signed `int8` (`[-128, 127]`) and
        `2 * (64*c0 + 4*c1 + c2) - 1023 = 8 * b_hi + 2 * c2 + 1`;
    (2) Exact bilinear 2-term split-query `SDOT` inner-product identities for BOTH Tier-2
        `OSQ-(4+4)` and Tier-3 `OSQ-(4+4+2)` over arbitrary dimension `D` with zero LUT lookups. -/
theorem thm3a_osq442_bitplane_sdot_exact_identity
    (c0 c1 c2 : Nat) (hc0 : c0 < 16) (hc1 : c1 < 16) (hc2 : c2 < 4)
    (R s_hi s_lo : Rat)
    (q_hi q_lo : List Int) (planes : List (Nat × Nat × Nat))
    (hl1 : q_hi.length = planes.length) (hl2 : q_lo.length = planes.length) :
    let q := splitQueryVec s_hi s_lo q_hi q_lo
    let bhi := osqPlaneHi planes
    let pc2 := osqPlaneC2 planes
    (-128 : Int) ≤ osqByteHi c0 c1 ∧ osqByteHi c0 c1 ≤ 127 ∧
    osqCode10 c0 c1 c2 < 1024 ∧
    2 * (osqCode10 c0 c1 c2 : Int) - 1023 = 8 * osqByteHi c0 c1 + 2 * (c2 : Int) + 1 ∧
    vdot q (osqVec8 R planes) =
      (R / 256) * (2 * (s_hi * (vdotInt q_hi bhi : Rat) + s_lo * (vdotInt q_lo bhi : Rat)) + vsum q) ∧
    vdot q (osqVec10 R planes) =
      (R / 1024) *
        (8 * (s_hi * (vdotInt q_hi bhi : Rat) + s_lo * (vdotInt q_lo bhi : Rat)) +
         2 * (s_hi * (vdotInt q_hi pc2 : Rat) + s_lo * (vdotInt q_lo pc2 : Rat)) + vsum q) := by sorry

/-- **Theorem 3b (Worst-Case `int8 × int8` 2-Term vs 1-Term `q_i8` Error Separation & Scale Ordering):**
    For query amplitude bound `M > 0`, `s_hi = M / 127`, `s_lo = s_hi / 254`:
    (1) Any 1-term `q_i8` residual `e1` with `|e1_j| ≤ s_hi / 2` satisfies
        `|⟨e1, d⟩| ≤ (M / 254) * ‖d‖_1`, and this bound is attained identically;
    (2) Any 2-term split-query residual `e2` with `|e2_j| ≤ s_lo / 2` satisfies
        `|⟨e2, d⟩| ≤ (M / 64516) * ‖d‖_1` (an exact `254×` worst-case tightening);
    (3) Against 10-bit `OSQ-(4+4+2)`'s half-step `1 / 1024`, 1-term `q_i8` is strictly `> 4×`
        coarser (`4 / 1024 < 1 / 254`) while 2-term split-query is strictly `> 63×` finer
        (`63 / 64516 < 1 / 1024`). -/
theorem thm3b_split_query_2term_vs_1term_error_separation
    (M : Rat) (hM : 0 < M) (e1 e2 d : List Rat)
    (hl1 : e1.length = d.length) (hl2 : e2.length = d.length)
    (he1 : ∀ x ∈ e1, rabs x ≤ (M / 127) / 2)
    (he2 : ∀ x ∈ e2, rabs x ≤ ((M / 127) / 254) / 2) :
    rabs (vdot e1 d) ≤ (M / 254) * vnorm1 d ∧
    rabs (vdot e2 d) ≤ (M / 64516) * vnorm1 d ∧
    254 * (M / 64516) = M / 254 ∧
    (∃ (ew dw : List Rat), ew.length = 1 ∧ dw.length = 1 ∧
      (∀ x ∈ ew, rabs x ≤ (M / 127) / 2) ∧
      vnorm1 dw = 1 ∧ rabs (vdot ew dw) = (M / 254) * vnorm1 dw) ∧
    (63 : Rat) * ((1 : Rat) / 64516) < (1 : Rat) / 1024 ∧
    (4 : Rat) * ((1 : Rat) / 1024) < (1 : Rat) / 254 := by sorry

/-- **Theorem 3c (Exact Uniform-Grid Nested Rep-Tile Refinement `4 -> 4+4 -> 4+4+2`):**
    For any `R > 0`, any bit-depths `b1, b2 : Nat`, coarse index `u`, and fine suffix `v < 2^b2`:
    (1) Exact prefix decoding: `(2^b2 * u + v) / 2^b2 = u` and `(2^b2 * u + v) % 2^b2 = v`;
    (2) Exact zero-straddling rep-tile inclusion: fine cell `2^b2 * u + v` lies strictly inside
        coarse cell `u`, with exact sub-cell measure conservation;
    (3) Exact centroid conservation: the average of all `2^b2` fine midpoints inside coarse cell
        `u` equals `osqCellMid R b1 u` identically (zero-bias single-file truncation);
    (4) Exact worst-case half-width and uniform-cell MSE contractions across `4 -> 8 -> 10` bits
        (`R/16 -> R/256 -> R/1024`; MSE drops by `1/256`, `1/16`, `1/4096`). -/
theorem thm3c_osq_uniform_reptile_nested_refinement
    (R : Rat) (hR : 0 < R) (b1 b2 u v : Nat) (hv : v < 2 ^ b2) :
    (2 ^ b2 * u + v) / 2 ^ b2 = u ∧
    (2 ^ b2 * u + v) % 2 ^ b2 = v ∧
    osqCellLo R b1 u ≤ osqCellLo R (b1 + b2) (2 ^ b2 * u + v) ∧
    osqCellHi R (b1 + b2) (2 ^ b2 * u + v) ≤ osqCellHi R b1 u ∧
    sumRange (fun _ => osqWidth R (b1 + b2)) (2 ^ b2) = osqWidth R b1 ∧
    sumRange (fun k => osqCellMid R (b1 + b2) (2 ^ b2 * u + k)) (2 ^ b2) / ((2 ^ b2 : Nat) : Rat) =
      osqCellMid R b1 u ∧
    osqUniformCellMSE R (b1 + b2) = osqUniformCellMSE R b1 / ((4 ^ b2 : Nat) : Rat) ∧
    (osqWidth R 4 / 2 = R / 16 ∧ osqWidth R 8 / 2 = R / 256 ∧ osqWidth R 10 / 2 = R / 1024 ∧
      osqUniformCellMSE R 8 = osqUniformCellMSE R 4 / 256 ∧
      osqUniformCellMSE R 10 = osqUniformCellMSE R 8 / 16 ∧
      osqUniformCellMSE R 10 = osqUniformCellMSE R 4 / 4096) := by sorry

/-- **Theorem 3d (Negative Control — Pointwise Error Is NOT Monotone at Coarse Midpoints):**
    At any 4-bit cell midpoint `x = osqCellMid R 4 u` (`R > 0`), the 4-bit error is `0` while
    every 8-bit sub-cell midpoint is at distance `≥ R / 256 > 0`, showing rep-tile monotonicity
    holds for cell worst-case error and uniform-cell MSE, not pointwise at coarse midpoints. -/
theorem thm3d_osq_pointwise_midpoint_negctrl (R : Rat) (hR : 0 < R) (u : Nat) :
    let x := osqCellMid R 4 u
    rabs (x - osqCellMid R 4 u) = 0 ∧
    rabs (x - osqCellMid R 8 (16 * u + 7)) = R / 256 ∧
    rabs (x - osqCellMid R 8 (16 * u + 8)) = R / 256 ∧
    (∀ k : Nat, R / 256 ≤ rabs (x - osqCellMid R 8 k) ∧
      rabs (x - osqCellMid R 4 u) < rabs (x - osqCellMid R 8 k)) := by sorry

/-! ## Family 4: BM25 Per-Block `min(EF128, OptPFD128)` Crossover (`fs-u9va`) -/

/-- **Theorem 4a (Exact `EF128` Span Sandwich & `OptPFD128` Per-Block Crossover):**
    (1) Whenever a 128-posting block span `U` satisfies `128 * 2^l ≤ U < 256 * 2^l`,
        `q = U / 2^l ∈ [128, 255]` and `h_ef + 128*(l+2) ≤ ef128Bits h_ef l q ≤ h_ef + 128*(l+3) - 1`;
    (2) Exact `iff` crossover: `ef128Bits h_ef l q < optpfd128Bits b b_exc e ↔
        h_ef + 128*(l + 1) + q < 16 + 128*b + e*(8 + b_exc)`. -/
theorem thm4a_ef128_exact_bits_and_optpfd128_crossover
    (h_ef l U q b b_exc e : Nat)
    (hU_lo : 128 * 2 ^ l ≤ U) (hU_hi : U < 256 * 2 ^ l) :
    (128 ≤ U / 2 ^ l ∧ U / 2 ^ l ≤ 255 ∧
      h_ef + 128 * (l + 2) ≤ ef128Bits h_ef l (U / 2 ^ l) ∧
      ef128Bits h_ef l (U / 2 ^ l) ≤ h_ef + 128 * (l + 3) - 1) ∧
    (ef128Bits h_ef l q < optpfd128Bits b b_exc e ↔
      ((h_ef : Int) + (q : Int) - 16) + 128 * ((l : Int) + 1 - (b : Int)) <
        ((e * (8 + b_exc) : Nat) : Int)) := by sorry

/-- **Theorem 4b (Regime Separation — `EF128` Wins Spread Blocks; `OptPFD128` Wins Cluster Jumps):**
    (1) Spread regime (`h_ef ≤ 16`, `q ≤ 255`):
        - if `l + 3 ≤ b`, `EF128` strictly beats `OptPFD128` for ALL `(b_exc, e)`;
        - if `b = l + 1`, `8 ≤ b_exc`, and `16 ≤ e` (moderate upper-tail spread), `EF128` strictly
          beats `OptPFD128`;
    (2) Cluster-jump regime (`e = 1`, `b_exc ≤ 32`, single jump forcing `q ≥ 128` and `b ≤ l`):
        `OptPFD128` strictly beats `EF128` by at least `128 * (l - b) + 200` bits (`≥ 328` when `b + 1 ≤ l`). -/
theorem thm4b_ef128_wins_spread_and_optpfd128_wins_jumps
    (h_ef l q b b_exc e : Nat) :
    (h_ef ≤ 16 → q ≤ 255 → l + 3 ≤ b →
      ef128Bits h_ef l q < optpfd128Bits b b_exc e) ∧
    (h_ef ≤ 16 → q ≤ 255 → b = l + 1 → 8 ≤ b_exc → 16 ≤ e →
      ef128Bits h_ef l q < optpfd128Bits b b_exc e) ∧
    (128 ≤ q → b ≤ l → b_exc ≤ 32 →
      optpfd128Bits b b_exc 1 + (128 * (l - b) + 200) ≤ ef128Bits h_ef l q ∧
      (b + 1 ≤ l → optpfd128Bits b b_exc 1 + 328 ≤ ef128Bits h_ef l q)) := by sorry

/-- **Theorem 4c (1-Bit Per-Block Selector Dominance Over Both Monolithic Codecs):**
    (1) Per-block upper bound: `sel128Bits ≤ 1 + ef128Bits` and `sel128Bits ≤ 1 + optpfd128Bits`,
        strictly beating the losing codec whenever the block gap is `≥ 2` bits;
    (2) Exact finite-corpus conservation over any list `blocks : List (Nat × Nat)` of `(ef_i, pfd_i)`
        block bit costs: `corpusSelBits blocks + corpusEFWinSavings blocks = corpusPFDBits blocks + blocks.length`
        and symmetrically for `EF`, yielding exact `iff` dominance conditions both in total bits
        and in mean savings per block (`> 1` bit/block);
    (3) Illustrative 1-byte (`8`-bit) break-even check at FiQA's empirical RGP block-win fractions
        (`865/1000` EF128, `130/1000` OptPFD128). -/
theorem thm4c_one_bit_selector_dominates_both_monolithic_codecs
    (h_ef l q b b_exc e : Nat)
    (blocks : List (Nat × Nat)) :
    (sel128Bits h_ef l q b b_exc e ≤ 1 + ef128Bits h_ef l q ∧
      sel128Bits h_ef l q b b_exc e ≤ 1 + optpfd128Bits b b_exc e) ∧
    (ef128Bits h_ef l q + 2 ≤ optpfd128Bits b b_exc e →
      sel128Bits h_ef l q b b_exc e < optpfd128Bits b b_exc e) ∧
    (optpfd128Bits b b_exc e + 2 ≤ ef128Bits h_ef l q →
      sel128Bits h_ef l q b b_exc e < ef128Bits h_ef l q) ∧
    (corpusSelBits blocks + corpusEFWinSavings blocks = corpusPFDBits blocks + blocks.length ∧
      corpusSelBits blocks + corpusPFDWinSavings blocks = corpusEFBits blocks + blocks.length) ∧
    ((corpusSelBits blocks < corpusPFDBits blocks ↔ blocks.length < corpusEFWinSavings blocks) ∧
      (corpusSelBits blocks < corpusEFBits blocks ↔ blocks.length < corpusPFDWinSavings blocks)) ∧
    (0 < blocks.length →
      (corpusSelBits blocks < corpusPFDBits blocks ↔
        (1 : Rat) < (corpusEFWinSavings blocks : Rat) / (blocks.length : Rat)) ∧
      (corpusSelBits blocks < corpusEFBits blocks ↔
        (1 : Rat) < (corpusPFDWinSavings blocks : Rat) / (blocks.length : Rat))) ∧
    (1 < ((865 : Rat) / 1000) * 8 ∧ 1 < ((130 : Rat) / 1000) * 8) := by sorry

/-- **Theorem 4d (Negative Control — `OptPFD128` Beats `EF128` on Zero-Variance Constant Blocks):**
    On a tight constant-gap block (`g_i = 15`, `b = 4`, `e = 0`, `U = 1920`, `l = 3`, `q = 240`),
    even with `h_ef = 0`, `OptPFD128` (`528` bits) strictly beats `EF128` (`752` bits) by `224` bits. -/
theorem thm4d_ef128_tight_constant_gap_negctrl :
    128 * 2 ^ 3 ≤ 1920 ∧ 1920 < 256 * 2 ^ 3 ∧ 1920 / 2 ^ 3 = 240 ∧
    optpfd128Bits 4 0 0 = 528 ∧
    ef128Bits 0 3 240 = 752 ∧
    optpfd128Bits 4 0 0 + 224 = ef128Bits 0 3 240 := by sorry

/-! ## Family 5: `CELT` Closed-Form Excess `(1 - s)^2`, Layer-1 PLE Neg-Ctrl, & FP32 Ceiling (`fs-8mfo` / `fs-5s1e`) -/

/-- **Theorem 5a (`CELT` Exact Closed-Form Excess `(1 - s)^2`, Quadratic Bracket, & Cosine Invariance):**
    Strictly DRY vs `QuantGeometryCoreSpec.thm_u2_1_three_scale_trichotomy`.
    For any `s ∈ (0, 1)` with `eps = 1 - s²` (so `s = √(1 - eps)`):
    (1) exact CELT relative MSE: `relMseLM eps (1 / s) = 2 * (1 - s)`;
    (2) exact rational excess over MMSE `eps`: `relMseLM eps (1 / s) - eps = (1 - s)^2`;
    (3) sharp quadratic sandwich: `(1/4) * eps² < (1 - s)² < eps²`, hence `eps + (1/4) eps² < 2(1 - s)`;
    (4) exact inflation ratio: `2(1 - s) / eps = 2 / (1 + s) ∈ (1, 2)`;
    (5) cosine-similarity invariance: for any `γ > 0`, squared cosine between `w` and `γ w_hat`
        equals `s² = 1 - eps` identically (zero angular gain from norm clamping). -/
theorem thm5a_celt_closed_form_excess_one_minus_s_sq
    (s γ : Rat) (hs0 : 0 < s) (hs1 : s < 1) (hγ : 0 < γ)
    (w η : List Rat) (hlen : w.length = η.length)
    (hw : 0 < vnorm2 w) (horth : vdot w η = 0)
    (hη : vnorm2 η = (1 - s * s) * (s * s) * vnorm2 w) :
    let eps : Rat := 1 - s * s
    let w_hat : List Rat := vadd (vscale (1 - eps) w) η
    let w_scaled : List Rat := vscale γ w_hat
    relMseLM eps (1 / s) = 2 * (1 - s) ∧
    relMseLM eps (1 / s) - eps = (1 - s) * (1 - s) ∧
    (1 : Rat) / 4 * (eps * eps) < (1 - s) * (1 - s) ∧
    (1 - s) * (1 - s) < eps * eps ∧
    eps + (1 : Rat) / 4 * (eps * eps) < 2 * (1 - s) ∧
    (2 * (1 - s)) / eps = 2 / (1 + s) ∧
    1 < 2 / (1 + s) ∧ 2 / (1 + s) < 2 ∧
    (vdot w w_scaled * vdot w w_scaled) / (vnorm2 w * vnorm2 w_scaled) = s * s := by sorry

/-- **Theorem 5b (Layer-1 Isotropic Gaussian PLE Variance-Amplification Negative Control, `fs-5s1e`):**
    (1) On an isotropic PLE row `e` (`‖e‖² > 0`, `e_hat = (1 - eps) e + η`), CELT norm clamping
        `γ_norm = 1 / s` strictly inflates additive single-layer squared error by `(1 - s)² ‖e‖² > 0`
        AND strictly amplifies perpendicular noise energy by `1 / (1 - eps) > 1`;
    (2) Row-wide `g128` vs 4× `g32` sub-block peak amplification: for ANY 4 non-negative sub-block
        peaks `m0, m1, m2, m3 ≥ 0` with `M = rmax4 m0 m1 m2 m3`, `m0² + m1² + m2² + m3² ≤ 4 M²`,
        with strict inequality whenever any sub-block peak is strictly below `M` (and concrete `2:1`
        sub-block witness `(2, 1, 1, 1)` giving `16 / 7 > 2.28×` step-variance inflation). -/
theorem thm5b_layer1_ple_variance_amplification_negctrl
    (s : Rat) (hs0 : 0 < s) (hs1 : s < 1)
    (e η : List Rat) (hlen : e.length = η.length)
    (he : 0 < vnorm2 e) (horth : vdot e η = 0)
    (hη : vnorm2 η = (1 - s * s) * (s * s) * vnorm2 e)
    (m0 m1 m2 m3 : Rat) (hm0 : 0 ≤ m0) (hm1 : 0 ≤ m1) (hm2 : 0 ≤ m2) (hm3 : 0 ≤ m3) :
    let eps : Rat := 1 - s * s
    let e_hat : List Rat := vadd (vscale (1 - eps) e) η
    let M : Rat := rmax4 m0 m1 m2 m3
    vnorm2 (vsub (vscale (1 / s) e_hat) e) - vnorm2 (vsub e_hat e) = (1 - s) * (1 - s) * vnorm2 e ∧
    vnorm2 (vsub e_hat e) < vnorm2 (vsub (vscale (1 / s) e_hat) e) ∧
    vnorm2 (vscale (1 / s) η) / vnorm2 η = 1 / (1 - eps) ∧
    1 < 1 / (1 - eps) ∧
    m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 ≤ 4 * (M * M) ∧
    ((m0 < M ∨ m1 < M ∨ m2 < M ∨ m3 < M) →
      m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 < 4 * (M * M)) ∧
    ((4 * (2 * 2) : Rat) / (2 * 2 + 1 * 1 + 1 * 1 + 1 * 1 : Rat) = (16 : Rat) / 7 ∧
      (228 : Rat) / 100 < (16 : Rat) / 7) := by sorry

/-- **Theorem 5c (Exact IEEE-754 `FP32` `8 -> 4b` Exponent-Only Compression Cap `32/28 = 8/7`):**
    Because `FP32` retains `24` verbatim sign+mantissa bits (`1 + 23`):
    (1) `8 -> 4b` exponent coding is hard-capped at `32/28 = 8/7 < 1.143 < 1.20×` (`12.5%` shrink);
    (2) even 3-bit exponents cap at `32/27 < 1.20×` and 0-bit exponents cap at `4/3`;
    (3) clearing `1.20×` on `FP32` requires `b_exp + c_esc * eps ≤ 8/3` (impossible for 3b or 4b);
    (4) contrast: `BF16` 4b exponent coding reaches `16/12 = 4/3 > 1.30×`, and `fs-u342`
        `rht128_vint8_g32_fp16` (`8.5 b/elem`) reaches `64/17 > 3.76× > 3.29 * (8/7)`. -/
theorem thm5c_fp32_exponent_only_compression_cap
    (b_exp c_esc eps : Rat) (hb : 0 ≤ b_exp) (hc : 0 ≤ c_esc) (heps : 0 ≤ eps) :
    (32 : Rat) / fp32ExpOnlyBits 4 c_esc eps ≤ (8 : Rat) / 7 ∧
    (32 : Rat) / fp32ExpOnlyBits 4 0 0 = (8 : Rat) / 7 ∧
    (8 : Rat) / 7 < (1143 : Rat) / 1000 ∧
    (32 : Rat) / fp32ExpOnlyBits 3 c_esc eps ≤ (32 : Rat) / 27 ∧
    (32 : Rat) / 27 < (6 : Rat) / 5 ∧
    (32 : Rat) / fp32ExpOnlyBits 0 c_esc eps ≤ (4 : Rat) / 3 ∧
    ((6 : Rat) / 5 ≤ (32 : Rat) / fp32ExpOnlyBits b_exp c_esc eps ↔
      b_exp + c_esc * eps ≤ (8 : Rat) / 3) ∧
    (16 : Rat) / bf16ExpOnlyBits 4 0 0 = (4 : Rat) / 3 ∧
    (32 : Rat) / ((17 : Rat) / 2) = (64 : Rat) / 17 ∧
    ((329 : Rat) / 100) * ((8 : Rat) / 7) < (64 : Rat) / 17 := by sorry

/-! ## Family 6: 1-Pass Zero-Pad Odd-`r` Rotations `R_{r,l}` Kurtosis & `l_inf` Flattening (`fs-tae7` / `fs-8ah3` / `fs-e3gd`) -/

/-- **Theorem 6a (Exact Paley `H_12` Integer Orthogonality, `±1` Flatness, & Minimum 1-Sparse Kurtosis):**
    Constructed from quadratic residues mod 11 (`{1, 3, 4, 5, 9}`):
    (1) every entry of `paleyH12Int` is `±1`;
    (2) exact row and column orthogonality `H_12 H_12^T = 12 I_12` and `H_12^T H_12 = 12 I_12`;
    (3) every column of normalized `H_12 / √12` has exact 4th-moment `1/12` and exact 1-sparse
        kurtosis `12 * (1/12) = 1` (global minimum). -/
theorem thm6a_paley_h12_exact_orthogonality_and_flatness :
    (∀ i j : Fin 12, paleyH12Int i j * paleyH12Int i j = 1) ∧
    (∀ i j : Fin 12,
      sumFinInt (fun k => paleyH12Int i k * paleyH12Int j k) = if i = j then 12 else 0) ∧
    (∀ i j : Fin 12,
      sumFinInt (fun k => paleyH12Int k i * paleyH12Int k j) = if i = j then 12 else 0) ∧
    (∀ b : Fin 12, matCol4Norm paleyH12Sq b = (1 : Rat) / 12 ∧
      (12 : Rat) * matCol4Norm paleyH12Sq b = 1) := by sorry

/-- **Theorem 6b (First-Principles `2^m`-Sign Rademacher 4th-Moment Identity & Factorized Kronecker Law):**
    (1) Proved directly by induction over the `2^m`-element sign hypercube `{±1}^m` (zero probability
        axioms): for ANY list `cs : List Rat`,
        `rademacherMean4 cs = 3 * (vnorm2 cs)^2 - 2 * vsum4 cs`;
    (2) Factorized Kronecker law: for any `r, n > 0`, any unnormalized `Q_num : Fin r → Fin r → Rat`
        with squared normalization `sqQ`, any flat `H_int : Fin n → Fin n → Int` (`H_int u v ^ 2 = 1`),
        and any `x : Fin r → Fin n → Rat`, setting `Qsq a b = sqQ * Q_num a b ^ 2`,
        `E b = ∑_v x b v ^ 2`, and `F b = ∑_v x b v ^ 4`, the normalized Rademacher-averaged
        4th moment `d * E_S[‖R S x‖_4^4]` equals `factorizedKurtosis Qsq E F` identically! -/
theorem thm6b_exact_rademacher_4th_moment_master_identity
    (cs : List Rat)
    {r n : Nat} (hn : 0 < n)
    (Q_num : Fin r → Fin r → Rat) (sqQ : Rat)
    (H_int : Fin n → Fin n → Int)
    (hH : ∀ u v : Fin n, H_int u v * H_int u v = 1)
    (x : Fin r → Fin n → Rat) :
    let Qsq : Fin r → Fin r → Rat := fun a b => sqQ * (Q_num a b * Q_num a b)
    let E : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v)
    let F : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v * x b v * x b v)
    rademacherMean4 cs = 3 * (vnorm2 cs * vnorm2 cs) - 2 * vsum4 cs ∧
    ((r * n : Nat) : Rat) *
      sumFin (fun a => sumFin (fun u =>
        (sqQ / (n : Rat)) * (sqQ / (n : Rat)) *
          rademacherMean4 (factorizedRowCoeffs Q_num H_int x a u))) =
      factorizedKurtosis Qsq E F ∧
    (∀ (S : Fin r → Fin n → Int), (∀ b v, S b v * S b v = 1) →
      (∀ b1 b2 : Fin r, sqQ * sumFin (fun a => Q_num a b1 * Q_num a b2) = if b1 = b2 then 1 else 0) →
      (∀ v1 v2 : Fin n, sumFin (fun u => (H_int u v1 : Rat) * (H_int u v2 : Rat)) =
        if v1 = v2 then (n : Rat) else 0) →
      sumFin (fun a => sumFin (fun u =>
        (sqQ / (n : Rat)) *
          (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u))) =
        sumFin (fun b => sumFin (fun v => x b v * x b v))) := by sorry

/-- **Theorem 6c (Exact `k`-Sparse Kurtosis Excess Bounds for `Q_3`, `Q5_circ`, `Q5_hh`, & Paley `H_12` vs Haar & Unmixed FWHT):**
    (0) First-principles `k`-sparse Cauchy-Schwarz floor: for any list `xs : List Rat` with
        `vsuppCount xs ≤ k` (`1 ≤ k`) and `vnorm2 xs = 1`, `1 / k ≤ vsum4 xs`;
    (1) Universal column-uniform bound: for any `r > 0`, `Qsq` with uniform column 4th-moment `ρ4`,
        unit block energy `∑ E_b = 1` (`E_b ≥ 0`), and `1 / k ≤ ∑ F_b` (`k ≥ 1`),
        `factorizedKurtosis Qsq E F ≤ r * ρ4 * (3 - 2 / k)`;
    (2) Exact column 4th-moments & strict 1-sparse kurtosis ordering:
        `1 (Paley H_12) < 29/25 (Q5_hh) < 11/9 (Q_3) < 19925/14641 (Q5_circ) < 3 (unmixed I_3) < 5 (unmixed I_5)`;
    (3) Concrete `k`-sparse guarantees:
        - Paley `H_12`: exact `factorizedKurtosis paleyH12Sq E F = 3 - 2 * ∑ F_b ≤ 3 - 2/k < 3`
          for EVERY unit input `E`, beating Haar `O(d)` (`3d/(d+2)`) for all `3 * k ≤ d + 2`;
        - `Q_3`: `≤ (11/9) * (3 - 2/k) < 11/3` (excess `≤ 2/3`, a `9×` cut vs unmixed `I_3`'s `+6`),
          and strictly below Haar `O(d)` for all `1 ≤ k ≤ 3` and `d ≥ 39`;
        - `Q5_circ`: `≤ (19925/14641) * (3 - 2/k) < 59775/14641` (excess `< 15852/14641`, `> 11×`
          cut vs unmixed `I_5`'s `+12`), while `Q5_hh` (`29/25 < 19925/14641`) inverts the `l_inf` order! -/
theorem thm6c_ksparse_kurtosis_bounds_q3_q5_paley_vs_haar_and_unmixed
    {r n : Nat} (hr : 0 < r) (Qsq : Fin r → Fin r → Rat) (ρ4 : Rat)
    (x : Fin r → Fin n → Rat) (k d : Nat) (hk : 1 ≤ k)
    (hx_supp : vsuppCount (listOfFin (fun b => listOfFin (fun v => x b v))).flatten ≤ k)
    (hx_norm : sumFin (fun b => sumFin (fun v => x b v * x b v)) = 1)
    (hQcol : ∀ b : Fin r, matCol4Norm Qsq b = ρ4)
    (E3 F3 : Fin 3 → Rat) (hE3nn : ∀ b, 0 ≤ E3 b) (hE3sum : sumFin E3 = 1)
    (hF3cs : (1 : Rat) / (k : Rat) ≤ sumFin F3)
    (E5 F5 : Fin 5 → Rat) (hE5nn : ∀ b, 0 ≤ E5 b) (hE5sum : sumFin E5 = 1)
    (hF5cs : (1 : Rat) / (k : Rat) ≤ sumFin F5)
    (E12 F12 : Fin 12 → Rat) (hE12sum : sumFin E12 = 1)
    (hF12cs : (1 : Rat) / (k : Rat) ≤ sumFin F12) :
    let Ex : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v)
    let Fx : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v * x b v * x b v)
    ((∀ b : Fin r, 0 ≤ Ex b) ∧ sumFin Ex = 1 ∧ (1 : Rat) / (k : Rat) ≤ sumFin Fx) ∧
    factorizedKurtosis Qsq Ex Fx ≤ (r : Rat) * ρ4 * (3 - 2 / (k : Rat)) ∧
    (∀ i j : Fin 5, sumFin (fun m => q5HHMat i m * q5HHMat j m) = if i = j then 1 else 0) ∧
    ((∀ b : Fin 3, matCol4Norm (matSq q3Mat) b = (11 : Rat) / 27) ∧
      (∀ b : Fin 5, matCol4Norm (matSq q5CircMat) b = (3985 : Rat) / 14641) ∧
      (∀ b : Fin 5, matCol4Norm (matSq q5HHMat) b = (29 : Rat) / 125) ∧
      (∀ b : Fin 3, matCol4Norm (matSq (@idMat 3)) b = 1) ∧
      (∀ b : Fin 5, matCol4Norm (matSq (@idMat 5)) b = 1)) ∧
    ((1 : Rat) < (29 : Rat) / 25 ∧ (29 : Rat) / 25 < (11 : Rat) / 9 ∧
      (11 : Rat) / 9 < (19925 : Rat) / 14641 ∧ (19925 : Rat) / 14641 < 3 ∧ (3 : Rat) < 5) ∧
    (factorizedKurtosis (matSq (@idMat 3)) (fun b => if b.val = 0 then 1 else 0)
        (fun b => if b.val = 0 then 1 else 0) = 3 ∧
      factorizedKurtosis (matSq (@idMat 5)) (fun b => if b.val = 0 then 1 else 0)
        (fun b => if b.val = 0 then 1 else 0) = 5) ∧
    (factorizedKurtosis paleyH12Sq E12 F12 = 3 - 2 * sumFin F12 ∧
      factorizedKurtosis paleyH12Sq E12 F12 ≤ 3 - 2 / (k : Rat) ∧
      (3 * k ≤ d + 2 → factorizedKurtosis paleyH12Sq E12 F12 ≤ haarKurtosis d)) ∧
    (factorizedKurtosis (matSq q3Mat) E3 F3 ≤ ((11 : Rat) / 9) * (3 - 2 / (k : Rat)) ∧
      (k ≤ 3 → 39 ≤ d → factorizedKurtosis (matSq q3Mat) E3 F3 < haarKurtosis d)) ∧
    (factorizedKurtosis (matSq q5CircMat) E5 F5 ≤ ((19925 : Rat) / 14641) * (3 - 2 / (k : Rat)) ∧
      factorizedKurtosis (matSq q5HHMat) E5 F5 ≤ ((29 : Rat) / 25) * (3 - 2 / (k : Rat))) := by sorry

/-- **Theorem 6d (Unified `k`-Sparse `l_inf` Peak-Flattening Bounds for `Q5_circ` & Paley `H_12` vs Unmixed):**
    Extending `FlatOrthO3Spec` (which covered `Q_3` only) to arbitrary `r`, `Q5_circ`, `Q5_hh`,
    and Paley `H_12`:
    (1) General Cauchy-Schwarz bound: for any `r, n > 0`, `Q_num` with `sqQ * Q_num a b ^ 2 ≤ M_sq`,
        flat `H_int` (`H_int u v ^ 2 = 1`), `S ∈ {±1}`, and `k`-sparse unit vector `x`:
        `(sqQ / n) * ((Q_num ⊗ H_int)(S ⊙ x)_{(a, u)})² ≤ (r * M_sq) * (k / (r * n))`;
    (2) Exact peak-energy inflation factors `r * M_sq`:
        - Paley `H_12`: `1` (globally flat optimum `k / d`, beating `Q_3` `4/3` and unmixed `I_3` `3`);
        - `Q5_circ`: `180 / 121 < 9 / 5` (`Q5_hh`) `< 5` (unmixed `I_5`, `121/36 > 3.36×` cut),
          WITH an exact 1-sparse sharpness witness attaining `(180/121) / (5 * n)`. -/
theorem thm6d_unified_ksparse_linf_flattening_q5_paley_vs_unmixed
    {r n : Nat} (hr : 0 < r) (hn : 0 < n)
    (Q_num : Fin r → Fin r → Rat) (sqQ M_sq : Rat)
    (hsqQ : 0 ≤ sqQ)
    (hM : ∀ a b : Fin r, sqQ * (Q_num a b * Q_num a b) ≤ M_sq)
    (H_int : Fin n → Fin n → Int) (hH : ∀ u v : Fin n, H_int u v * H_int u v = 1)
    (S : Fin r → Fin n → Int) (hS : ∀ b v, S b v * S b v = 1)
    (x : Fin r → Fin n → Rat) (k : Nat)
    (hsupp : vsuppCount (listOfFin (fun b => listOfFin (fun v => x b v))).flatten ≤ k)
    (hnorm : sumFin (fun b => sumFin (fun v => x b v * x b v)) = 1)
    (a : Fin r) (u : Fin n) :
    (sqQ / (n : Rat)) *
        (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u) ≤
      ((r : Rat) * M_sq) * ((k : Rat) / ((r * n : Nat) : Rat)) ∧
    (∀ i j : Fin 12, ((1 : Rat) / 12) * ((paleyH12Int i j : Rat) * (paleyH12Int i j : Rat)) ≤ (1 : Rat) / 12) ∧
    (∀ i j : Fin 5, q5CircMat i j * q5CircMat i j ≤ (36 : Rat) / 121) ∧
    (∀ i j : Fin 5, q5HHMat i j * q5HHMat i j ≤ (9 : Rat) / 25) ∧
    ((12 : Rat) * ((1 : Rat) / 12) = 1 ∧
      (5 : Rat) * ((36 : Rat) / 121) = (180 : Rat) / 121 ∧
      (180 : Rat) / 121 < (9 : Rat) / 5 ∧
      (9 : Rat) / 5 < 5 ∧
      ((5 : Rat) / ((180 : Rat) / 121) = (121 : Rat) / 36 ∧ (336 : Rat) / 100 < (121 : Rat) / 36)) ∧
    (∃ (x1 : Fin 5 → Fin n → Rat),
      vsuppCount (listOfFin (fun b => listOfFin (fun v => x1 b v))).flatten = 1 ∧
      sumFin (fun b => sumFin (fun v => x1 b v * x1 b v)) = 1 ∧
      ((1 : Rat) / (n : Rat)) *
        (factorizedUnnormApply q5CircMat H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩ *
         factorizedUnnormApply q5CircMat H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩) =
        ((180 : Rat) / 121) * ((1 : Rat) / ((5 * n : Nat) : Rat)) ∧
      ((1 : Rat) / (n : Rat)) *
        (factorizedUnnormApply (@idMat 5) H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩ *
         factorizedUnnormApply (@idMat 5) H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩) =
        (5 : Rat) * ((1 : Rat) / ((5 * n : Nat) : Rat))) := by sorry

/-- **Theorem 6e (Negative Control — SGHAQuant Unsigned `S ≡ +1` DC-Spike Collapse vs Signed Recovery):**
    When diagonal signs `S` are omitted (`S ≡ +1`) and row `0` of `H_int` is all-ones (`H_int 0 v = 1`),
    feeding the constant DC vector `x ≡ 1` (`‖x‖² = r * n`):
    (1) Under `Q_3`, every block DC slot collapses to `-n`, giving normalized peak `1/3 = n / d`
        (kurtosis `= n`, blowing up linearly with `n`);
    (2) Under Paley `H_12`, slot `(0, 0)` absorbs `100%` of the energy (`(12 * n)² / (12 * n) = 12 * n = ‖x‖²`,
        normalized peak `= 1`, kurtosis `= 12 * n = d`);
    (3) By contrast, with Rademacher signs `S`, the exact same constant vector has uniform block energy
        `E_b = 1/r` and achieves sub-Gaussian kurtosis `3 - 2/(12*n) < 3` (Paley `H_12`) and
        `3 - 22/(27*n) < 3` (`Q_3`). -/
theorem thm6e_unsigned_dc_spike_collapse_negctrl
    {n : Nat} (hn : 0 < n)
    (H_int : Fin n → Fin n → Int)
    (hH0 : ∀ v : Fin n, H_int ⟨0, hn⟩ v = 1) :
    let u0 : Fin n := ⟨0, hn⟩
    let S1_3 : Fin 3 → Fin n → Int := fun _ _ => 1
    let x1_3 : Fin 3 → Fin n → Rat := fun _ _ => 1
    let S1_12 : Fin 12 → Fin n → Int := fun _ _ => 1
    let x1_12 : Fin 12 → Fin n → Rat := fun _ _ => 1
    (∀ a : Fin 3,
      factorizedUnnormApply q3Mat H_int S1_3 x1_3 a u0 = -(n : Rat) ∧
      (((1 : Rat) / (n : Rat)) *
        (factorizedUnnormApply q3Mat H_int S1_3 x1_3 a u0 *
         factorizedUnnormApply q3Mat H_int S1_3 x1_3 a u0)) / ((3 * n : Nat) : Rat) = (1 : Rat) / 3) ∧
    (factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int S1_12 x1_12 ⟨0, by decide⟩ u0 =
        (12 * (n : Rat)) ∧
      ((((1 : Rat) / 12) / (n : Rat)) *
        (factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int S1_12 x1_12 ⟨0, by decide⟩ u0 *
         factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int S1_12 x1_12 ⟨0, by decide⟩ u0)) /
        ((12 * n : Nat) : Rat) = 1) ∧
    (factorizedKurtosis paleyH12Sq (fun _ => (1 : Rat) / 12) (fun _ => (1 : Rat) / ((144 * n : Nat) : Rat)) =
        3 - (2 : Rat) / ((12 * n : Nat) : Rat) ∧
      factorizedKurtosis (matSq q3Mat) (fun _ => (1 : Rat) / 3) (fun _ => (1 : Rat) / ((9 * n : Nat) : Rat)) =
        3 - (22 : Rat) / ((27 * n : Nat) : Rat)) := by sorry

end StealPivots
