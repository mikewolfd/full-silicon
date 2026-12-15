import ServingControlCoreDefs

/-!
# ServingControlCoreSpec — Frozen Pure-`Init` Specifications for Wave-3 Core-3

Covers all Pure-`Init` theorems in `W3-Core-3`:
1. `U5.1`: Finite-horizon discrete supermartingale expectation induction, Ville's anytime-valid
   bound, convex e-merge (Vovk–Wang 2021), non-vacuity witness, repaired `R11` one-step Markov
   breakdown (with negative-control counterexample to unconditional exponential growth),
   bounded-betting & uniform `Beta(1,1)`-mixture `2^k/(k+1)` threshold (`k ≤ 7` vs `k ≥ 8`),
   and unbeatable-majority stopping.
2. `U5.2(1)` (Pure-`Init` core): Berger IUT zero-Bonferroni super-uniformity, `Pareto-LTT-FST`
   zero-Bonferroni exact finite-sample FWER + zero post-selection leakage (Maurer–Hothorn–
   Lehmacher 1995), and exact unadjusted FWER inflation `1 - (1 - α)^K` (`> 0.459` at `K=12, α=0.05`).
3. `U7.1(1),(2)`: Dinkelbach fractional equivalence (Dinkelbach 1967), repaired `ΔC > 0`
   convex-cost unimodality & global optimality of marginal-ratio stopping, Red A's `(10,5,5,10)`
   non-monotone negative control, 4-point concave-MoE strict interior non-unimodality witness,
   Jensen uniform-maximum active-expert fan-out (extreme-point corollary of Schur-concavity;
   referencing `SparsityBPESpec.thm_5c` for uniform monotonicity/convexity), and exact universal
   speculative bound `S < (K+1)/(Kr+1)` with fixed quantifier iff
   `(∀ α ∈ (0,1), ∀ K ≥ 1, S(α,K,r) < 1/r) ↔ r ≤ 1`.
4. `U7.2(3b),(4)`: Rescued `L2` Pure-`Init` concave inverted-U retry optimality (`p* = 1/(k+1)`),
   tightened `Int`-safe TWO-CAP 5-Bucket UMA ceilings & strict cap-independence witnesses,
   inductive budget-ceiling safety on the abstract static-`hDyn` `Int` transition model via
   `ExactPrelude.invariant_induction`, and explicit negative controls
   (`ceil(W_hi)` breach + downward `ef4 -> FP32` `B: 8 -> 7` `+170 MB` `S_fix` spike).
5. Rescued `H7.2(1)`: Hardware-independent list-recency LRU distinct-window characterization
   and cyclic sub-`kL` MoE exact `0%` hit-rate theorem.
-/

open ExactPrelude ServingControl

/-! ### Group 1: `U5.1` — Discrete Ville, Convex E-Merge, Repaired `R11` Markov Breakdown & Small-`k` Floor -/

/-- `U5.1(1a)`: Finite-horizon discrete supermartingale expectation monotonicity:
`E[E_t] ≤ E[E_0]` for every `t ≤ T`. -/
theorem u5_1_supermartingale_expect_le {n : Nat} {obs : Nat → Fin n → Fin n}
    {p : Fin n → Rat} {E : Nat → Fin n → Rat} {T : Nat}
    (hsm : IsSupermartingale obs p E T) :
    ∀ t ≤ T, expect p (E t) ≤ expect p (E 0) := by sorry

/-- `U5.1(1b)`: Finite-horizon discrete Ville's anytime-valid inequality on `ExactPrelude.DiscreteSimplex`:
for any nonnegative supermartingale adapted to a refining filtration with `E[E_0] ≤ 1` and `0 < α`,
`P(∃ t ≤ T, E_t ≥ 1 / α) ≤ α`. -/
theorem u5_1_ville_anytime_valid {n : Nat} {obs : Nat → Fin n → Fin n}
    {p : Fin n → Rat} {E : Nat → Fin n → Rat} {T : Nat} {α : Rat}
    (hp : IsProbDist p) (href : IsRefining obs T)
    (hsm : IsSupermartingale obs p E T)
    (hE0 : expect p (E 0) ≤ 1) (hα : 0 < α) :
    probEvent p (hitsBy E (1 / α) T) ≤ α := by sorry

/-- `U5.1(1c)`: Convex e-merge preserves the nonnegative supermartingale property and Ville's
anytime-valid bound (Vovk–Wang 2021). -/
theorem u5_1_convex_e_merge_ville {m n : Nat} {obs : Nat → Fin n → Fin n}
    {p : Fin n → Rat} {w : Fin m → Rat} {E : Fin m → Nat → Fin n → Rat} {T : Nat} {α : Rat}
    (hp : IsProbDist p) (hw : IsProbDist w) (href : IsRefining obs T)
    (hsm : ∀ i : Fin m, IsSupermartingale obs p (E i) T)
    (hE0 : ∀ i : Fin m, expect p (E i 0) ≤ 1) (hα : 0 < α) :
    IsSupermartingale obs p (convexMerge w E) T ∧
    expect p (convexMerge w E 0) ≤ 1 ∧
    probEvent p (hitsBy (convexMerge w E) (1 / α) T) ≤ α := by sorry

/-- Non-vacuity witness for `U5.1`: concrete 2-step fair-coin filtration on `Fin 4`
inhabiting `IsProbDist`, `IsRefining`, and `IsSupermartingale` with `expect p (E 0) = 1`. -/
theorem u5_1_supermartingale_nonvacuous_witness :
    ∃ (obs : Nat → Fin 4 → Fin 4) (p : Fin 4 → Rat) (E : Nat → Fin 4 → Rat),
      IsProbDist p ∧ IsRefining obs 2 ∧ IsSupermartingale obs p E 2 ∧
      expect p (E 0) = 1 := by sorry

/-- `U5.1(2)` (Repaired `R11`): Closed-form scalar one-step Markov expectation breakdown
`markovOneStepCondExp ρ lam = 1 + lam * (2ρ - 1) > 1` under stay probability `ρ > 1/2` and
betting fraction `λ ∈ (0, 1)`, paired with neutrality at `ρ = 1/2` and concrete rational
trajectory-product witnesses at `(ρ = 3/5, λ = 1/2)` (`27/32 < 1`) vs. `λ* = 1/5` (`3456/3125 > 1`).
(Operates on the closed-form scalar expressions rather than constructing a Markov chain on `Fin n`.) -/
theorem u5_1_r11_markov_onestep_breakdown :
    (∀ ρ lam : Rat, (1 / 2 : Rat) < ρ → ρ ≤ 1 → 0 < lam → lam < 1 →
      markovOneStepCondExp ρ lam = 1 + lam * (2 * ρ - 1) ∧
      1 < markovOneStepCondExp ρ lam) ∧
    (∀ lam : Rat, markovOneStepCondExp (1 / 2) lam = 1) ∧
    (markovOneStepCondExp (3 / 5) (1 / 2) = 11 / 10 ∧
      rpow (1 + (1 / 2 : Rat)) 3 * rpow (1 - (1 / 2 : Rat)) 2 = 27 / 32 ∧
      (27 / 32 : Rat) < 1) ∧
    (rpow (1 + (1 / 5 : Rat)) 3 * rpow (1 - (1 / 5 : Rat)) 2 = 3456 / 3125 ∧
      (1 : Rat) < 3456 / 3125) := by sorry

/-- `U5.1(3a)`: Deterministic bounded-betting ceiling (`E_k ≤ M^k`, in particular `E_k ≤ 2^k`)
and exact small-`k` threshold on the closed-form uniform `Beta(1,1)`-mixture formula
`betaMixMax k := 2^k/(k+1)`: `< 20` for all `k ≤ 7`, and `≥ 20` for all `k ≥ 8`
(with `betaMixMax 8 = 256 / 9 > 20`; the `Beta(1,1)` integral derivation lies outside pure `Init`). -/
theorem u5_1_bounded_betting_and_beta_mixture_floor :
    (∀ (e : Nat → Rat) (M : Rat) (k : Nat), 0 ≤ M →
      (∀ s < k, 0 ≤ e s ∧ e s ≤ M) → eProd e k ≤ rpow M k) ∧
    (∀ (e : Nat → Rat) (k : Nat),
      (∀ s < k, 0 ≤ e s ∧ e s ≤ 2) → eProd e k ≤ rpow 2 k) ∧
    (∀ k : Nat, k ≤ 7 → betaMixMax k < 20) ∧
    (betaMixMax 8 = 256 / 9 ∧ (20 : Rat) < betaMixMax 8) ∧
    (∀ k : Nat, 8 ≤ k → (20 : Rat) ≤ betaMixMax k) := by sorry

/-- `U5.1(3b)`: Unbeatable-majority stopping achieves exact zero premature disagreement
whenever `a > k / 2` (equivalently `2 * a > k`), including `t = 5` at `k = 8`. -/
theorem u5_1_unbeatable_majority_stopping :
    (∀ a k : Nat, (k : Rat) / 2 < (a : Rat) → (k : Rat) - (a : Rat) < (a : Rat)) ∧
    (∀ a a_final b_final k : Nat,
      2 * a > k → a ≤ a_final → a_final + b_final ≤ k → b_final < a_final) ∧
    (2 * 5 > 8 ∧ ∀ a_final b_final : Nat,
      5 ≤ a_final → a_final + b_final ≤ 8 → b_final < a_final) := by sorry

/-! ### Group 2: `U5.2(1)` Pure-`Init` Core — `Pareto-LTT-FST`, Berger IUT & Unadjusted FWER -/

/-- `U5.2(1a)`: Berger Intersection–Union Test (`max` over `J + 1` risk `p`-values) preserves
super-uniformity on any null violating at least one risk constraint with zero Bonferroni penalty. -/
theorem u5_2_berger_iut_superuniform {J n : Nat} {p : Fin n → Rat}
    {pvals : Fin (J + 1) → Fin n → Rat} {α : Rat}
    (hp : IsProbDist p)
    (hnull : ∃ j : Fin (J + 1), probEvent p (fun ω => decide (pvals j ω ≤ α)) ≤ α) :
    probEvent p (fun ω => decide (maxFinRat (fun j => pvals j ω) ≤ α)) ≤ α := by sorry

/-- `U5.2(1b)`: `Pareto-LTT-FST` (Maurer–Hothorn–Lehmacher 1995): sequentially testing a
pre-ordered frontier `Fin M` at full level `α` under super-uniform null `p`-values guarantees
exact finite-sample `FWER ≤ α` with zero `1/M` multiplicity penalty, and zero post-selection
leakage for ANY selector choosing within the FST-certified set. -/
theorem u5_2_pareto_ltt_fst_exact_fwer {M n : Nat} {p : Fin n → Rat}
    {isNull : Fin M → Bool} {pval : Fin M → Fin n → Rat} {α : Rat}
    (hp : IsProbDist p) (hα : 0 ≤ α)
    (hsuper : ∀ j : Fin M, isNull j = true →
      probEvent p (fun ω => decide (pval j ω ≤ α)) ≤ α) :
    probEvent p (fstFwerEvent isNull pval α) ≤ α ∧
    (∀ sel : Fin n → Option (Fin M),
      (∀ ω j, sel ω = some j → fstRej pval α j ω = true) →
      probEvent p (selectorNullEvent isNull sel) ≤ α) := by sorry

/-- `U5.2(1c)`: Closed-form unadjusted independent `K`-stage FWER formula `1 - (1 - α)^K`
strictly inflates above `α` for all `K ≥ 2` and `α ∈ (0, 1)`, reaching
`0.45964... ∈ (459/1000, 460/1000)` at `K = 12, α = 1/20` (correcting prose `0.4545 → 0.45964`;
operates directly on the closed-form formula rather than a `K`-fold product space). -/
theorem u5_2_unadjusted_fwer_inflation :
    (∀ α : Rat, unadjFwer α 1 = α) ∧
    (∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, unadjFwer α K < unadjFwer α (K + 1)) ∧
    (∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, 2 ≤ K → α < unadjFwer α K) ∧
    ((459 / 1000 : Rat) < unadjFwer (1 / 20) 12 ∧ unadjFwer (1 / 20) 12 < (460 / 1000 : Rat)) := by sorry

/-! ### Group 3: `U7.1(1),(2)` — Dinkelbach Renewal, `ΔC > 0` Unimodality, Concave-MoE Witness, Zipf Fan-Out & `S < 1/r ↔ r ≤ 1` -/

/-- `U7.1(1)`: Dinkelbach fractional renewal equivalence (Dinkelbach 1967):
`max_w R(w)/C(w) ≥ θ ↔ max_w (R(w) - θ C(w)) ≥ 0` (plus strict form & global argmax iff). -/
theorem u7_1_dinkelbach_equivalence {W : Nat} {R C : Fin W → Rat}
    (hC : ∀ w : Fin W, 0 < C w) :
    (∀ θ : Rat, (∃ w : Fin W, θ ≤ throughput R C w) ↔ (∃ w : Fin W, 0 ≤ R w - θ * C w)) ∧
    (∀ θ : Rat, (∃ w : Fin W, θ < throughput R C w) ↔ (∃ w : Fin W, 0 < R w - θ * C w)) ∧
    (∀ wStar : Fin W,
      (∀ w : Fin W, throughput R C w ≤ throughput R C wStar) ↔
      (∀ w : Fin W, R w - throughput R C wStar * C w ≤ 0)) := by sorry

/-- `U7.1(2a)` (Repaired `ΔC > 0`): When `R` is nonnegative & concave and `C` is strictly positive,
convex, AND strictly increasing (`ΔC > 0`), `Θ(w) = R(w)/C(w)` is quasi-concave (unimodal)
and the first marginal-ratio crossing `ΔR(w*)/ΔC(w*) ≤ Θ(w*)` finds the exact global maximum. -/
theorem u7_1_convex_cost_marginal_stopping_global_opt {W : Nat} {R C : Fin W → Rat}
    (hR_nn : ∀ w : Fin W, 0 ≤ R w) (hR_conc : IsConcaveSeq R)
    (hC_pos : ∀ w : Fin W, 0 < C w) (hC_inc : IsStrictIncSeq C) (hC_conv : IsConvexSeq C) :
    (∀ w₁ w₂ w₃ : Fin W, w₁.val ≤ w₂.val → w₂.val ≤ w₃.val →
      rmin (throughput R C w₁) (throughput R C w₃) ≤ throughput R C w₂) ∧
    (∀ wStar : Fin W,
      (∀ (j : Nat) (hj : j + 1 < W), j < wStar.val →
        throughput R C ⟨j, by omega⟩ <
          (R ⟨j + 1, hj⟩ - R ⟨j, by omega⟩) / (C ⟨j + 1, hj⟩ - C ⟨j, by omega⟩)) →
      (∀ (hnext : wStar.val + 1 < W),
        (R ⟨wStar.val + 1, hnext⟩ - R wStar) / (C ⟨wStar.val + 1, hnext⟩ - C wStar) ≤
          throughput R C wStar) →
      ∀ w : Fin W, throughput R C w ≤ throughput R C wStar) := by sorry

/-- `U7.1(2a-NC)` (Red A Negative Control): Dropping `ΔC > 0` breaks marginal-ratio stopping even
for constant nonnegative concave `R = (1, 1, 1, 1)` and positive convex `C = (10, 5, 5, 10)`:
marginal ratio at `w = 0` triggers an immediate stop (`0 < 1/10`), missing `Θ(1) = 1/5 > 1/10`. -/
theorem u7_1_nonmonotone_cost_counterexample :
    ∃ R C : Fin 4 → Rat,
      (∀ w, 0 ≤ R w) ∧ IsConcaveSeq R ∧ (∀ w, 0 < C w) ∧ IsConvexSeq C ∧
      (R ⟨1, by decide⟩ - R ⟨0, by decide⟩) / (C ⟨1, by decide⟩ - C ⟨0, by decide⟩) <
        throughput R C ⟨0, by decide⟩ ∧
      throughput R C ⟨0, by decide⟩ < throughput R C ⟨1, by decide⟩ := by sorry

/-- `U7.1(2b)` (Concave-MoE Non-Unimodality Witness): Explicit 4-point rational witness
with concave non-decreasing `R` and strictly positive, strictly increasing, strictly concave `C_moe`
where `Θ(w) = R(w)/C_moe(w)` has a strictly suboptimal interior local peak at `w = 1`
(`Θ(0) < Θ(1)` and `Θ(2) < Θ(1)`) strictly beaten by `w = 3` (`Θ(1) < Θ(3)`). -/
theorem u7_1_concave_moe_nonunimodality_witness :
    ∃ R C_moe : Fin 4 → Rat,
      (∀ w, 0 < R w) ∧ IsNonDecSeq R ∧ IsConcaveSeq R ∧
      (∀ w, 0 < C_moe w) ∧ IsStrictIncSeq C_moe ∧ IsStrictConcaveSeq C_moe ∧
      throughput R C_moe ⟨0, by decide⟩ < throughput R C_moe ⟨1, by decide⟩ ∧
      throughput R C_moe ⟨2, by decide⟩ < throughput R C_moe ⟨1, by decide⟩ ∧
      throughput R C_moe ⟨1, by decide⟩ < throughput R C_moe ⟨3, by decide⟩ := by sorry

/-- `U7.1(2c)` (Jensen Uniform-Maximum Fan-Out — Extreme-Point Corollary of Schur-Concavity):
For any `E ≥ 1` experts with routing probabilities `p ∈ (0, 1)^E`, mean active experts
`k = ∑ p_e`, and verify length `T ≥ 2`: `k < ∑ (1 - (1 - p_e)^T) ≤ E (1 - (1 - k / E)^T)`,
with strict inequality on the right whenever `p` is non-uniform (proves the uniform-ceiling
Jensen bound rather than general Hardy–Littlewood–Pólya majorization `p ≺ q`; uniform-routing
monotonicity/convexity of `fUnion` is DRY-reused from
`SparsityBPESpec.thm_5c_batch_union_monotonicity_and_bounds` and NOT re-proved here). -/
theorem u7_1_schur_concave_zipf_fanout {E : Nat} (hE : 0 < E)
    (p : Fin E → Rat) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1)
    (T : Nat) (hT : 2 ≤ T) :
    sumFin p < activeExperts p T ∧
    activeExperts p T ≤ (E : Rat) * (1 - rpow (1 - sumFin p / (E : Rat)) T) ∧
    ((∃ e₁ e₂ : Fin E, p e₁ ≠ p e₂) →
      activeExperts p T < (E : Rat) * (1 - rpow (1 - sumFin p / (E : Rat)) T)) := by sorry

/-- `U7.1(2d)` (Fixed `S < 1/r` Quantifier): Universal geometric speculation bound
`S(α, K, r) < (K + 1) / (K r + 1)`, exact quantifier iff
`(∀ α ∈ (0, 1), ∀ K ≥ 1, S(α, K, r) < 1 / r) ↔ r ≤ 1`, and `r ≥ 1 → S(α, K, r) < 1`. -/
theorem u7_1_spec_speedup_universal_bound_and_iff :
    (∀ α r : Rat, 0 < α → α < 1 → 0 < r → ∀ K : Nat, 1 ≤ K →
      specSpeedup α K r < ((K : Rat) + 1) / ((K : Rat) * r + 1)) ∧
    (∀ r : Rat, 0 < r →
      ((∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, 1 ≤ K → specSpeedup α K r < 1 / r) ↔
        r ≤ 1)) ∧
    (∀ α r : Rat, 0 < α → α < 1 → 1 ≤ r → ∀ K : Nat, 1 ≤ K →
      specSpeedup α K r < 1) := by sorry

/-! ### Group 4: `U7.2(3b),(4)` — Concave Inverted-U Retries & `Int`-Safe Two-Cap 5-Bucket UMA -/

/-- `U7.2(3b)` (Rescued `L2` / `H8.1(3)`): Pure-`Init` algebraic proof that for every `k ≥ 1`,
discrete retry marginal gain `Δ(p, k) = p (1 - p)^k` on `p ∈ [0, 1]` equals
`(1 - (1 - p)^(k+1)) - (1 - (1 - p)^k)`, is strictly increasing on `[0, 1/(k+1)]`,
strictly decreasing on `[1/(k+1), 1]`, and attains its unique global maximum at `p* = 1/(k+1)`
(strictly refuting monotonic "hardest gets most retries" as `p → 0`). -/
theorem u7_2_retry_inverted_u_optimality (k : Nat) (hk : 1 ≤ k) :
    (∀ p : Rat, (1 - rpow (1 - p) (k + 1)) - (1 - rpow (1 - p) k) = retryGain p k) ∧
    (∀ p₁ p₂ : Rat, 0 ≤ p₁ → p₁ < p₂ → p₂ ≤ 1 / ((k : Rat) + 1) →
      retryGain p₁ k < retryGain p₂ k) ∧
    (∀ p₁ p₂ : Rat, 1 / ((k : Rat) + 1) ≤ p₁ → p₁ < p₂ → p₂ ≤ 1 →
      retryGain p₂ k < retryGain p₁ k) ∧
    (∀ p : Rat, 0 ≤ p → p ≤ 1 → p ≠ 1 / ((k : Rat) + 1) →
      retryGain p k < retryGain (1 / ((k : Rat) + 1)) k) := by sorry

/-- `U7.2(4a)` (TWO-CAP 5-Bucket UMA Ceilings & Cap Independence):
Exact integer-byte budgets across all 5 decimal buckets (`8/16/24/36/48 GB` × `78%/80%`),
exact binary GiB wired caps (`72%` at `≤ 24 GiB`, `73.5%` at `36 GiB`, `75%` at `≥ 48 GiB`),
upward bucket monotonicity, AND explicit separation witnesses proving Wired Cap, Decimal 5-Bucket
Cap, and Live Headroom `H_dyn` are pairwise non-redundant. -/
theorem u7_2_two_cap_uma_ceilings_and_separation :
    (decimalBucketCapBytes .gb8 .pct78 = 6240000000 ∧
     decimalBucketCapBytes .gb8 .pct80 = 6400000000 ∧
     decimalBucketCapBytes .gb16 .pct78 = 12480000000 ∧
     decimalBucketCapBytes .gb16 .pct80 = 12800000000 ∧
     decimalBucketCapBytes .gb24 .pct78 = 18720000000 ∧
     decimalBucketCapBytes .gb24 .pct80 = 19200000000 ∧
     decimalBucketCapBytes .gb36 .pct78 = 28080000000 ∧
     decimalBucketCapBytes .gb36 .pct80 = 28800000000 ∧
     decimalBucketCapBytes .gb48 .pct78 = 37440000000 ∧
     decimalBucketCapBytes .gb48 .pct80 = 38400000000) ∧
    (wiredPolicyBytes 24 = 18554258718 ∧
     wiredPolicyBytes 36 = 28411208663 ∧
     wiredPolicyBytes 48 = 38654705664) ∧
    (∀ b₁ b₂ : MemoryBucket, ∀ pct : PolicyPct, ∀ peak : Int,
      bucketGB b₁ ≤ bucketGB b₂ →
      peak ≤ decimalBucketCapBytes b₁ pct → peak ≤ decimalBucketCapBytes b₂ pct) ∧
    -- 24 GiB separation: fits 80% decimal (19.20 GB), breaches 72% binary wired (18.554 GB)
    (∃ peak : Int, peak ≤ decimalBucketCapBytes .gb24 .pct80 ∧ wiredPolicyBytes 24 < peak) ∧
    -- 48 GiB separation: fits 75% binary wired (38.655 GB), breaches 80% decimal (38.40 GB)
    (∃ peak : Int, peak ≤ wiredPolicyBytes 48 ∧ decimalBucketCapBytes .gb48 .pct80 < peak) ∧
    -- Live headroom separation: fits BOTH static caps yet breaches live `H_dyn`
    (∃ peak hDyn : Int,
      peak ≤ wiredPolicyBytes 24 ∧ peak ≤ decimalBucketCapBytes .gb24 .pct78 ∧ hDyn < peak) := by sorry

/-- `U7.2(4b)` (TWO-CAP Inductive Budget Safety on the Abstract `Int` Transition Model):
Under floored `W_hi`, un-clamped KV growth/release, sticky non-increasing `S_fix`, static `hDyn`,
constant `nonWiredBytes`, and Band-2 non-reclaimable accounting (`uNonRecl`; `uPeak` excludes
`uRecl`), every finite trace `tr : List UmaAction` inductively preserves BOTH independent static
ceilings (`wiredPeak ≤ wiredCap` AND `combinedPeak ≤ bucketCap`), live headroom (`uPeak ≤ hDyn`),
`uNonRecl ≤ effectiveCeiling`, and `kvTok ≤ wHiFloor + chunkTok + bMax`, with zero `Nat.sub`
underflow. (Mid-trace external `hDyn` drops and OS-level swap telemetry lie outside the model.) -/
theorem u7_2_two_cap_uma_inductive_safety (cfg : UmaConfig) (hvalid : cfg.Valid)
    (st₀ : UmaState) (h0 : UmaSafeInv cfg st₀) (tr : List UmaAction) :
    UmaSafeInv cfg (tr.foldl (umaStep cfg) st₀) := by sorry

/-- `U7.2(4b-Band2 & Reachability)`:
1. Band-2 accounting laws:
   (i) `st.uNonRecl cfg = st.uTotal cfg - st.uRecl`;
   (ii) `.reclaimCache` preserves `uNonRecl` identically while reducing `uTotal`;
   (iii) Band-2 admission gated on `wHiFloor` still admits slots even when `uTotal > hDyn`
         due to reclaimable `uRecl`.
2. Non-trivial 7-action reachability witness on a concrete realistic `24 GiB` host exercising
   EVERY `UmaAction` constructor non-trivially (strictly mutating `activeB`, `kvTok`, `sFix`,
   `uRecl`, `wiredPeak`, `combinedPeak`, `uPeak`), PLUS watermark-excursion gating showing
   `.prefillAndDecode` at `kvTok = wHiFloor` un-clamped exceeds `wHiFloor`, gates off
   subsequent `.decodeStep`, and resumes after `.releaseKv`, all while preserving `UmaSafeInv`. -/
theorem u7_2_two_cap_uma_band2_and_reachability :
    (∀ (cfg : UmaConfig) (st : UmaState), st.uNonRecl cfg = st.uTotal cfg - st.uRecl) ∧
    (∀ (cfg : UmaConfig) (st : UmaState) (bytes : Int), 0 ≤ bytes → bytes ≤ st.uRecl →
      let st' := umaStep cfg st (.reclaimCache bytes)
      st'.uNonRecl cfg = st.uNonRecl cfg ∧ st'.uTotal cfg = st.uTotal cfg - bytes) ∧
    (∀ (cfg : UmaConfig) (st : UmaState), st.activeB + 1 ≤ cfg.bMax → st.kvTok ≤ cfg.wHiFloor →
      cfg.hDyn < st.uTotal cfg →
      (umaStep cfg st .admitSlot).activeB = st.activeB + 1) ∧
    (∃ (cfg : UmaConfig) (st₀ : UmaState),
      cfg.ramGib = 24 ∧ cfg.bucket = .gb24 ∧ cfg.Valid ∧ UmaSafeInv cfg st₀ ∧
      cfg.hDyn < st₀.uTotal cfg ∧
      let st₁ := umaStep cfg st₀ .admitSlot
      let st₂ := umaStep cfg st₁ (.reclaimCache 3500000000)
      let st₃ := umaStep cfg st₂ (.prefillChunk 256)
      let st₄ := umaStep cfg st₃ .decodeStep
      let st₅ := umaStep cfg st₄ (.prefillAndDecode 256)
      let st₆ := umaStep cfg st₅ (.releaseKv 14)
      let st₇ := umaStep cfg st₆ (.completeSlot 30000000 500)
      st₁.activeB = 1 ∧
      st₂.uRecl = 500000000 ∧ st₂.uNonRecl cfg = st₁.uNonRecl cfg ∧ st₂.uTotal cfg < st₁.uTotal cfg ∧
      st₃.kvTok = 256 ∧ st₁.uPeak < st₃.uPeak ∧
      st₄.kvTok = 257 ∧
      st₅.kvTok = 514 ∧ st₃.wiredPeak < st₅.wiredPeak ∧ st₃.combinedPeak < st₅.combinedPeak ∧
      st₃.uPeak < st₅.uPeak ∧
      st₆.kvTok = 500 ∧
      st₇.activeB = 0 ∧ st₇.sFix = 30000000 ∧ st₇.kvTok = 0 ∧
      UmaSafeInv cfg st₇ ∧
      -- Watermark excursion + gating + recovery via un-clamped `.prefillAndDecode` -> `.decodeStep` -> `.releaseKv`
      ∃ stHi : UmaState,
        UmaSafeInv cfg stHi ∧ stHi.activeB = cfg.bMax ∧ stHi.kvTok = cfg.wHiFloor ∧
        let stAfter := umaStep cfg stHi (.prefillAndDecode cfg.chunkTok)
        let stGated := umaStep cfg stAfter .decodeStep
        let stRecov := umaStep cfg stGated (.releaseKv (cfg.chunkTok + cfg.bMax))
        cfg.wHiFloor < stAfter.kvTok ∧
        stGated = stAfter ∧
        stRecov.kvTok = cfg.wHiFloor ∧
        UmaSafeInv cfg stAfter ∧ UmaSafeInv cfg stRecov) := by sorry

/-- `U7.2(4c)` (Explicit Negative Controls — `ceil(W_hi)` Swap Breach via `umaStepWith` & Downward `ef4 -> FP32` Spike):
1. On a concrete valid `24 GiB` `UmaConfig` with nonzero remainder mod `bKv`, `wHiCeil = wHiFloor + 1`:
   running `.prefillAndDecode cfg.chunkTok` from `kvTok = wHiFloor` under `umaStep` stays strictly
   within `hDyn`, whereas running the exact same `.prefillAndDecode cfg.chunkTok` from
   `kvTok = wHiCeil` under `umaStepWith cfg cfg.wHiCeil` breaches `hDyn` strictly!
2. Allowing downward batch drop `B: 8 -> 7` to re-upgrade `sFix` from `40 MB` (`ef4`) to `70 MB`
   (`FP32`) on nonnegative byte terms increases recurrent state from `320 MB` to `490 MB`
   (`+170 MB`), breaching `hDyn` strictly even though active batch `B` decreased. -/
theorem u7_2_uma_negative_controls :
    (∃ (cfg : UmaConfig) (stFloor stCeil : UmaState),
      cfg.Valid ∧ cfg.effectiveCeiling = cfg.hDyn ∧
      cfg.wHiCeil = cfg.wHiFloor + 1 ∧
      UmaSafeInv cfg stFloor ∧
      stFloor.activeB = cfg.bMax ∧ stFloor.sFix = cfg.sFixInit ∧ stFloor.kvTok = cfg.wHiFloor ∧
      stCeil = { stFloor with kvTok := cfg.wHiCeil } ∧
      (umaStep cfg stFloor (.prefillAndDecode cfg.chunkTok)).uPeak ≤ cfg.hDyn ∧
      cfg.hDyn < (umaStepWith cfg cfg.wHiCeil stCeil (.prefillAndDecode cfg.chunkTok)).uPeak) ∧
    (∃ (weights kvBytes scratch ioAccel aneHeap hDyn : Int),
      0 ≤ weights ∧ 0 ≤ kvBytes ∧ 0 ≤ scratch ∧ 0 ≤ ioAccel ∧ 0 ≤ aneHeap ∧ 0 ≤ hDyn ∧
      let peakAt8 := combinedPeakBytes weights kvBytes 40000000 scratch ioAccel aneHeap 8
      let peakAt7 := combinedPeakBytes weights kvBytes 70000000 scratch ioAccel aneHeap 7
      peakAt8 ≤ hDyn ∧
      hDyn < peakAt7 ∧
      7 * (70000000 : Int) - 8 * (40000000 : Int) = 170000000) := by sorry

/-! ### Group 5: Rescued `H7.2(1)` — Hardware-Independent Cyclic Sub-`kL` LRU Exact `0%` Hit Rate -/

/-- `H7.2(1a)`: Exact LRU distinct-window characterization: if `S` consecutive accesses
`trace t₀, ..., trace (t₀ + S - 1)` are pairwise distinct, then from any capacity-valid
initial cache `c₀` (`c₀.length ≤ S`), after those `S` accesses the list-recency LRU cache
equals `revWindow trace t₀ S = [trace (t₀ + S - 1), ..., trace t₀]` identically,
independent of `c₀`. -/
theorem h7_2_lru_distinct_window_state {α : Type} [DecidableEq α]
    (S : Nat) (c₀ : List α) (hc₀ : c₀.length ≤ S) (trace : Nat → α) (t₀ : Nat)
    (hdist : ∀ i j : Nat, i < S → j < S → i ≠ j → trace (t₀ + i) ≠ trace (t₀ + j)) :
    lruStateAt S c₀ trace (t₀ + S) = revWindow trace t₀ S := by sorry

/-- `H7.2(1b)`: Hardware-independent cyclic sub-`kL` LRU exact `0%` hit-rate theorem:
1. For ANY cyclic stream of period `P > S` whose elements within any cycle of length `P`
   are pairwise distinct, starting from ANY capacity-valid warm-up cache `c₀` (`c₀.length ≤ S`),
   every access at `t ≥ S` is a cache miss (`lruHitAt = false`), so
   `lruHitCount S c₀ trace S N = 0` for all `N` (`0%`).
2. Starting from empty cache `[]`, EVERY access `t : Nat` is a miss (`lruHitCount S [] trace 0 N = 0`).
3. Concrete instantiation on the `L`-layer top-`k` MoE cyclic `(layer, expert)` schedule
   `moeCyclicTrace L k expertAt` with distinct active experts per layer and `S < k * L`. -/
theorem h7_2_cyclic_sub_kL_lru_zero_hit_rate :
    (∀ {α : Type} [DecidableEq α] (S P : Nat) (c₀ : List α) (trace : Nat → α),
      c₀.length ≤ S → S < P →
      (∀ t : Nat, trace (t + P) = trace t) →
      (∀ i j : Nat, i < P → j < P → i ≠ j → trace i ≠ trace j) →
      (∀ t : Nat, S ≤ t → lruHitAt S c₀ trace t = false) ∧
      (∀ N : Nat, lruHitCount S c₀ trace S N = 0) ∧
      (∀ t : Nat, lruHitAt S [] trace t = false) ∧
      (∀ N : Nat, lruHitCount S [] trace 0 N = 0)) ∧
    (∀ (L k S : Nat) (expertAt : Nat → Nat → Nat) (c₀ : List (Nat × Nat)),
      c₀.length ≤ S → 0 < L → 0 < k → S < k * L →
      (∀ l < L, ∀ i j : Nat, i < k → j < k → i ≠ j → expertAt l i ≠ expertAt l j) →
      (∀ t : Nat, S ≤ t → lruHitAt S c₀ (moeCyclicTrace L k expertAt) t = false) ∧
      (∀ N : Nat, lruHitCount S c₀ (moeCyclicTrace L k expertAt) S N = 0) ∧
      (∀ N : Nat, lruHitCount S [] (moeCyclicTrace L k expertAt) 0 N = 0)) := by sorry
