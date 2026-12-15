/-
  NumericKernelsSpec.lean
  ================
  Frozen Pure-`Init` (ZERO Mathlib) challenge specifications for Wave-3 Core-1 (`W3-Core-1`):
    - Group 1 (`U8.1`, 4 theorems): `ceil_f16` upward-rounding soundness & RTN counterexample,
      exact Perturbed Top-$K$ boundary-band recovery, Stage-2 shortlist-invariant Recall@$k$
      ceiling (`H2.2(2)`), and exact squared-rational $\ell_2$-vs-$\ell_1$ crest iff (`H3.1(2)`).
    - Group 2 (`U8.2` + 4 Promoted `S0` Contracts, 9 theorems): symbolic precision-$p$ binade
      freeze/escape (`R13` repaired: $e > e_{\min}$, min-normal witness, subnormal freeze) +
      BF16/FP16 instantiations, `Hist11Exact` `BitVec 32` order isomorphism, `MaxAbsRMSNorm` +
      exact $2^{-k}$ zero-rounding shift (`P7B(2)`) + FP16 `2048` freeze, SWAR `(2a)/(2b)` split
      + sharp 3-op vs. 2-op `FP4 E2M1` (`Circuit2OpImm4`: 7-op ALU, `Fin 16` imm), ANE `FP16` $2^{-14}$ FTZ floor, `MXFP4` `UE8M0` overflow
      (`e ≥ 143` / `e ≥ 241`), Magic Bit-OR Q4 unpack (`0x6400 | n - 1032`), and MSL `Inf * 0`
      vs. `if (gv)` guard + `maxNum` NaN-swallowing law.
    - Group 3 (`U8.3` + Promoted `S0` SWA, 5 theorems): Concrete bounded undo-stack DFA
      `ZeroCloneGaaD` bisimulation (Axiom A3 `k ≤ h_buf`) + 3-state mutating-peek counterexample,
      repaired `CanonBPE` non-mergeability iff + `R14(a)` counterexample + finite-vocab
      `ρ(T) = ∞` left-ripple witness, `EarlyExit14`/`YOCO` structural DAG invariance + recurrent
      negative control, multi-hop 2-bit XOR `1+1` obstruction (`U8.3(3b)`), and SWA modulo-scatter
      collision iff (`l_q > swa_cap`, `fs-dmu3`).
    - Group 4 (`U4.1(3)`, 2 theorems): Division-free branching `Tree-WY` DAG equivalence to
      sequential GDN (unconditionally unit-lower-triangular even at singular `g_u = 0, β_u = 1`)
      and `ReplaySSM` rollback-RAM compression iff.

  Matches `NumericKernelsProofs.lean` declaration-for-declaration up to `:=`.
-/

import NumericKernelsDefs

open ExactPrelude NumericKernels

/-! ### Group 1: `U8.1` — `ceil_f16`, Perturbed Top-$K$, Rerank Ceiling & $\ell_2/\ell_1$ Crest Iff -/

theorem thm_u8_1_ceil_f16_soundness_and_rtn_counterexample :
    (∀ Δ x : Rat, 0 < Δ → x ≤ ceilGrid Δ x ∧ ceilGrid Δ x < x + Δ) ∧
    (∀ Δ s_true s_hat r τ : Rat, 0 < Δ → s_true ≤ s_hat + r →
      s_hat + ceilGrid Δ r < τ → s_true < τ) ∧
    (∀ Δ : Rat, 0 < Δ → ∀ k : Int, ∀ x : Rat,
      (k : Rat) * Δ < x → x < ((k : Rat) + (1 : Rat) / 2) * Δ → rtnGrid Δ x < x) ∧
    (∃ x s_hat τ : Rat,
      let Δ : Rat := (1 : Rat) / 1024
      rtnGrid Δ x < x ∧ s_hat + rtnGrid Δ x < τ ∧ τ ≤ s_hat + x) := by sorry

theorem thm_u8_1_perturbed_topk_boundary_band {N K : Nat}
    (hK1 : 1 ≤ K) (hKN : K ≤ N)
    (s s_hat ε : Fin N → Rat)
    (herr : ∀ i : Fin N, rabs (s_hat i - s i) ≤ ε i) :
    (∀ (S_lo : Fin N → Bool) (τ_K : Rat),
      K ≤ countTrue S_lo →
      (∀ i : Fin N, S_lo i = true → τ_K ≤ s_hat i - ε i) →
      (∀ j : Fin N, s_hat j + ε j < τ_K → K ≤ strictAboveCount s j) ∧
      (∀ i : Fin N, strictAboveCount s i < K →
        τ_K ≤ s_hat i + ε i ∧ boundaryPolish s s_hat ε τ_K i = s i) ∧
      (∀ i : Fin N,
        strictAboveCount (boundaryPolish s s_hat ε τ_K) i < K ↔ strictAboveCount s i < K)) ∧
    (∀ (S_hat : Fin N → Bool) (τ_K_hat ε_max : Rat),
      K ≤ countTrue S_hat →
      (∀ i : Fin N, S_hat i = true → τ_K_hat ≤ s_hat i) →
      (∀ i : Fin N, ε i ≤ ε_max) →
      ∀ i : Fin N,
        strictAboveCount (boundaryPolish s s_hat ε (τ_K_hat - ε_max)) i < K ↔
          strictAboveCount s i < K) := by sorry

theorem thm_u8_1_stage2_rerank_recall_ceiling (k m R : Nat)
    (hk : 1 ≤ k) (hR : k + m < R)
    (ε_q δ : Rat) (hε : 0 < ε_q) (hδ0 : 0 < δ) (hδ : δ < 2 * ε_q) :
    ∃ s s_hat : Fin R → Rat,
      (∀ i j : Fin R, i.val < k → k ≤ j.val → s j < s i) ∧
      (∀ i : Fin R, i.val < k → s i = δ) ∧
      (∀ j : Fin R, k ≤ j.val → j.val < k + m → s j = 0) ∧
      (∀ i : Fin R, rabs (s_hat i - s i) ≤ ε_q) ∧
      countTrue (fun i : Fin R => decide (strictAboveCount s_hat i < k)) = k ∧
      ((countTrue (fun i : Fin R =>
          decide (i.val < k ∧ strictAboveCount s_hat i < k)) : Rat) / (k : Rat)) =
        1 - ((Nat.min k m : Nat) : Rat) / (k : Rat) := by sorry

theorem thm_u8_1_l2_vs_l1_crest_iff {d : Nat} (h e : Fin d → Rat) (e_inf : Rat) :
    (dot h e * dot h e ≤ normSq h * normSq e) ∧
    ((∀ i : Fin d, rabs (e i) ≤ e_inf) → rabs (dot h e) ≤ l1Norm h * e_inf) ∧
    (0 < normSq h → 0 < normSq e → 0 < e_inf →
      (normSq h * normSq e < (l1Norm h * l1Norm h) * (e_inf * e_inf) ↔
        normSq e / (e_inf * e_inf) < (l1Norm h * l1Norm h) / normSq h)) ∧
    (∀ c : Rat, 0 < c → (∀ i : Fin d, rabs (e i) = c) →
      normSq e = (d : Rat) * (c * c) ∧
      (l1Norm h * l1Norm h) * (c * c) ≤ normSq h * normSq e) ∧
    (∃ h_w e_w : Fin 4 → Rat,
      (∀ i : Fin 4, rabs (e_w i) ≤ 1) ∧
      normSq h_w * normSq e_w < (l1Norm h_w * l1Norm h_w) * (1 * 1)) := by sorry

/-! ### Group 2: `U8.2` Pure-`Init` Core & 4 Promoted `S0` `BitVec`/MSL Contracts -/

theorem thm_u8_2_symbolic_binade_freeze_escape (p : Nat) (hp : 2 ≤ p)
    (η : Rat) (hη0 : 0 ≤ η) (hη1 : η < 1) :
    (qRoundEven ((1 - η) * pow2Rat p) = ((2 ^ p : Nat) : Int) ↔
      η ≤ (1 : Rat) / pow2Rat (p + 1)) ∧
    ((qRoundEven ((1 - η) * pow2Rat p) < ((2 ^ p : Nat) : Int) ∧
      ∀ m : Nat, 2 ^ (p - 1) < m → m ≤ 2 ^ p - 1 →
        qRoundEven ((1 - η) * (m : Rat)) < (m : Int)) ↔
      (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) ≤ η) ∧
    (qRoundEven ((1 - η) * ((2 ^ p - 1 : Nat) : Rat)) = ((2 ^ p - 1 : Nat) : Int) ↔
      η < (1 : Rat) / ((2 ^ (p + 1) - 2 : Nat) : Rat)) ∧
    (qRoundEven ((1 - η) * pow2Rat (p - 1)) = ((2 ^ (p - 1) : Nat) : Int) ↔
      η ≤ (1 : Rat) / pow2Rat p) ∧
    qRoundEven ((1 - (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat)) * pow2Rat (p - 1)) =
      ((2 ^ (p - 1) : Nat) : Int) ∧
    (η < (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat) →
      ∀ m : Nat, 1 ≤ m → m ≤ 2 ^ (p - 1) - 1 →
        qRoundEven ((1 - η) * (m : Rat)) = (m : Int)) ∧
    (qRoundEven ((1 - η) * ((2 ^ (p - 1) - 1 : Nat) : Rat)) = ((2 ^ (p - 1) - 1 : Nat) : Int) ↔
      η < (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat)) := by sorry

theorem thm_u8_2_binade_bf16_fp16_instantiations :
    (1 : Rat) / ((2 ^ 8 + 2 : Nat) : Rat) = (1 : Rat) / 258 ∧
    (1 : Rat) / ((2 ^ 11 + 2 : Nat) : Rat) = (1 : Rat) / 2050 ∧
    qRoundEven ((1 - (1 : Rat) / 258) * pow2Rat 7) = 128 ∧
    qRoundEven ((1 - (1 : Rat) / 2050) * pow2Rat 10) = 1024 := by sorry

theorem thm_u8_2_hist11_bitvec32_order_iso :
    (∀ b : BitVec 32, orderedUIntToFloat32 (float32ToOrderedUInt b) = b) ∧
    (∀ u : BitVec 32, float32ToOrderedUInt (orderedUIntToFloat32 u) = u) ∧
    (∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      (f32TotalLt a b ↔ (float32ToOrderedUInt a).toNat < (float32ToOrderedUInt b).toNat)) ∧
    (¬ f32IsNaN 0x80000000#32 ∧ ¬ f32IsNaN 0x00000000#32 ∧
      float32ToOrderedUInt 0x80000000#32 = 0x7FFFFFFF#32 ∧
      float32ToOrderedUInt 0x00000000#32 = 0x80000000#32 ∧
      (0x7FFFFFFF#32).toNat < (0x80000000#32).toNat ∧
      f32TotalLt 0x80000000#32 0x00000000#32) ∧
    (∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      f32TotalLt a b → hist11Bucket a ≤ hist11Bucket b) ∧
    (∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      hist11Bucket a < hist11Bucket b → f32TotalLt a b) := by sorry

theorem thm_u8_2_maxabs_rmsnorm_pow2_shift_and_fp16_2048 :
    (∀ {D : Nat} (x : Fin D → Rat) (M : Rat),
      0 < M → (∀ i : Fin D, rabs (x i) ≤ M) → (∃ j : Fin D, rabs (x j) = M) →
      let u : Fin D → Rat := fun i => x i / M
      (∀ i : Fin D, rabs (u i) ≤ 1) ∧ 1 ≤ normSq u ∧ normSq u ≤ (D : Rat)) ∧
    (∀ (b : BitVec 16) (k : Nat),
      1 ≤ f16Exp b → f16Exp b ≤ 30 → k < f16Exp b →
      f16Sign (f16ShiftPow2Neg b k) = f16Sign b ∧
      f16Mant (f16ShiftPow2Neg b k) = f16Mant b ∧
      f16Exp (f16ShiftPow2Neg b k) = f16Exp b - k ∧
      f16Val (f16ShiftPow2Neg b k) = f16Val b / pow2Rat k) ∧
    (∀ δ : Rat, 0 ≤ δ → δ ≤ 1 → rtnGrid 2 (2048 + δ) = 2048) := by sorry

theorem thm_u8_2_swar_carry_split_and_fp4_e2m1 :
    (∀ {P : Nat} (w : Nat) (A B : Nat → Nat) (d : Fin P → Nat),
      (∀ i : Fin P, B (d i) ≤ A (d i)) →
      swarWord w B d ≤ swarWord w A d ∧
      swarWord w A d - swarWord w B d = packLanes w (fun i => A (d i) - B (d i)) ∧
      ((∀ i : Fin P, A (d i) - B (d i) < 2 ^ w) ↔
        (∀ i : Fin P, extractLane w i.val (swarWord w A d - swarWord w B d) = A (d i) - B (d i))) ∧
      ((∀ i : Fin P, A (d i) - B (d i) < 2 ^ w) →
        (swarWord w A d % 2 ^ (P * w) + 2 ^ (P * w) - swarWord w B d % 2 ^ (P * w)) % 2 ^ (P * w) =
          packLanes w (fun i => A (d i) - B (d i)) ∧
        ∀ i : Fin P,
          extractLane w i.val
            ((swarWord w A d % 2 ^ (P * w) + 2 ^ (P * w) - swarWord w B d % 2 ^ (P * w)) % 2 ^ (P * w)) =
            A (d i) - B (d i))) ∧
    (∀ {P : Nat} (w : Nat) (A : Nat → Nat) (d : Fin P → Nat),
      (∀ i : Fin P, A (d i) < 2 ^ w) ↔
        (∀ i : Fin P, extractLane w i.val (swarWord w A d) = A (d i))) ∧
    (let A : Nat → Nat := fun x => 6 * x
     let B : Nat → Nat := fun x => 2 * x + (x >>> 1)
     let d : Fin 2 → Nat := fun _ => 3
     16 ≤ A 3 ∧
     extractLane 4 0 (swarWord 4 A d) ≠ A 3 ∧
     swarWord 4 A d - swarWord 4 B d = packLanes 4 (fun i => A (d i) - B (d i)) ∧
     (swarWord 4 A d % 256 + 256 - swarWord 4 B d % 256) % 256 =
       packLanes 4 (fun i => A (d i) - B (d i))) ∧
    (∀ m : Fin 8,
      ((5 : Nat) >>> (7 - m.val)) + m.val = fp4E2M1Twice m ∧
      ((5 : Nat) >>> (7 ^^^ m.val)) + m.val = fp4E2M1Twice m) ∧
    (∀ c : Circuit2OpImm4, ∃ m : Fin 8, evalCircuit2OpImm4 c m ≠ fp4E2M1Twice m) := by sorry

theorem thm_s0_ane_fp16_ftz_floor :
    (∀ b : BitVec 16, f16Exp b < 31 →
      (f16Exp b = 0 ↔ rabs (f16Val b) < (1 : Rat) / 16384)) ∧
    ((61 : Rat) / 1000000 < (1 : Rat) / 16384) ∧
    (∀ b : BitVec 16, f16Exp b < 31 → rabs (f16Val b) ≤ (61 : Rat) / 1000000 →
      f16Exp b = 0 ∧ f16ValFTZ b = 0) := by sorry

theorem thm_s0_mxfp4_e8m0_overflow :
    (∀ e : BitVec 8, e.toNat < 255 → (65504 < e8m0Val e ↔ 143 ≤ e.toNat)) ∧
    (∀ e : BitVec 8, e.toNat < 255 → (255 ≤ e.toNat + 14 ↔ 241 ≤ e.toNat)) ∧
    countTrue (fun e : Fin 255 => decide (255 ≤ e.val + 14)) = 14 ∧
    (∀ e : BitVec 8, e.toNat = 241 →
      f32Sign (e8m0Shift14F32 e) = false ∧
      f32Exp (e8m0Shift14F32 e) = 255 ∧
      f32Mant (e8m0Shift14F32 e) = 0 ∧
      ¬ f32IsNaN (e8m0Shift14F32 e)) ∧
    (∀ e : BitVec 8, 242 ≤ e.toNat → e.toNat < 255 →
      f32Sign (e8m0Shift14F32 e) = true) := by sorry

theorem thm_s0_magic_bitor_q4_unpack :
    ∀ n : Fin 16,
      let bits : BitVec 16 := (0x6400#16) ||| (BitVec.ofNat 16 n.val)
      f16Exp bits = 25 ∧
      f16Val bits = (1024 : Rat) + (n.val : Rat) ∧
      f16Val bits - 1032 = ((n.val : Int) - 8 : Rat) := by sorry

theorem thm_s0_msl_inf_zero_guard_and_maxnum_nan :
    (∀ x : Rat,
      efGuardedMul false (.val x) = efMul (.val x) (.val 0) ∧
      efGuardedMul true (.val x) = efMul (.val x) (.val 1)) ∧
    (efGuardedMul false .posInf = .val 0 ∧
      efMul .posInf (.val 0) = .nan ∧
      efGuardedMul false .posInf ≠ efMul .posInf (.val 0)) ∧
    (efGuardedMul false .negInf = .val 0 ∧
      efMul .negInf (.val 0) = .nan ∧
      efGuardedMul false .negInf ≠ efMul .negInf (.val 0)) ∧
    (∀ (x : ExtFloat) (xs : List ExtFloat),
      .nan ∈ x :: xs → efReduceMaxProp x xs = .nan) ∧
    (∀ (x : ExtFloat) (xs : List ExtFloat),
      (∃ y ∈ x :: xs, y ≠ .nan) → efReduceMaxNum x xs ≠ .nan) ∧
    (efReduceMaxNum .nan [.val 0] = .val 0 ∧
      efReduceMaxProp .nan [.val 0] = .nan ∧
      efReduceMaxNum .nan [.val 0] ≠ efReduceMaxProp .nan [.val 0]) := by sorry

/-! ### Group 3: `U8.3` — `ZeroCloneGaaD`, `CanonBPE`, `EarlyExit14`, XOR `1+1`, SWA Scatter -/

theorem thm_u8_3_zeroclone_gaad_bisim_and_mutating_peek_ce :
    (∀ {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (h_buf : Nat)
      (st : BoundedUndoState Q) (spec_ts commit_ts : List Tok),
      spec_ts.length ≤ h_buf →
      ∃ st' : BoundedUndoState Q,
        undoRollback (undoPushList D h_buf st spec_ts) spec_ts.length = some st' ∧
        st'.cur = st.cur ∧
        D.peek (undoPushList D h_buf st' commit_ts).cur = D.peek (dfaRun D st.cur commit_ts)) ∧
    (let D : PureDFA Nat Nat Nat := ⟨fun q t => q + t, fun q => q⟩
     undoRollback (undoPushList D 1 ⟨0, []⟩ [1, 2]) 2 = none) ∧
    (let m0 : MutatingPeekMatcher := ⟨⟨0, by decide⟩, []⟩
     let m_after_spec : MutatingPeekMatcher := mpRollback1 (mpPush (mpPeek m0).2)
     (mpPeek m_after_spec).1 = false ∧ (mpPeek m0).1 = true) := by sorry

theorem thm_u8_3_canon_bpe_iff_r14a_ce_and_infinite_ripple :
    (∀ (rules : List BPERule) (tokLen : Nat → Nat),
      (∀ x : Nat, 0 < tokLen x) →
      (∀ r ∈ rules, tokLen r.out = tokLen r.lhs + tokLen r.rhs) →
      ∀ (raw_u raw_v : List Nat),
        bpeEncode rules (raw_u ++ raw_v) = bpeEncode rules raw_u ++ bpeEncode rules raw_v ↔
          NoCrossSeamAlongTrace rules raw_u raw_v = true) ∧
    (∀ (rules : List BPERule) (u v : List Nat),
      NoApplicableMerge rules u → NoApplicableMerge rules v →
      (bpeEncode rules (u ++ v) = u ++ v ↔ ¬ SeamMergeable rules u v)) ∧
    (let rulesR14 : List BPERule := [⟨0, 1, 4⟩, ⟨2, 3, 5⟩, ⟨4, 5, 6⟩]
     bpeEncode rulesR14 [0, 1] = [4] ∧
     bpeEncode rulesR14 [2, 3] = [5] ∧
     ¬ SeamMergeable rulesR14 [0, 1] [2, 3] ∧
     bpeEncode rulesR14 ([0, 1] ++ [2, 3]) = [6] ∧
     bpeEncode rulesR14 ([0, 1] ++ [2, 3]) ≠ bpeEncode rulesR14 [0, 1] ++ bpeEncode rulesR14 [2, 3] ∧
     NoCrossSeamAlongTrace rulesR14 [0, 1] [2, 3] = false) ∧
    (let rulesPreempt : List BPERule := [⟨1, 2, 4⟩, ⟨0, 1, 3⟩, ⟨2, 5, 6⟩]
     bpeEncode rulesPreempt [0, 1] = [3] ∧
     bpeEncode rulesPreempt [2, 5] = [6] ∧
     ¬ SeamMergeable rulesPreempt [3] [6] ∧
     bpeEncode rulesPreempt ([0, 1] ++ [2, 5]) = [0, 4, 5] ∧
     bpeEncode rulesPreempt ([0, 1] ++ [2, 5]) ≠ bpeEncode rulesPreempt [0, 1] ++ bpeEncode rulesPreempt [2, 5] ∧
     NoCrossSeamAlongTrace rulesPreempt [0, 1] [2, 5] = false) ∧
    (let ruleAA : List BPERule := [⟨0, 0, 1⟩]
     (∀ k : Nat,
       bpeEncode ruleAA (List.replicate (2 * k) 0) = List.replicate k 1 ∧
       bpeEncode ruleAA (0 :: List.replicate (2 * k) 0) = List.replicate k 1 ++ [0]) ∧
     (∀ k : Nat, 1 ≤ k →
       bpeEncode ruleAA (0 :: List.replicate (2 * k) 0) ≠
         0 :: bpeEncode ruleAA (List.replicate (2 * k) 0))) := by sorry

theorem thm_u8_3_early_exit_dag_invariance_and_neg_control :
    (∀ {Val : Type} (net : EarlyExitNet Val) (P : Nat) (dummy : Nat → Nat → Val),
      (∀ ℓ t : Nat, ℓ ≤ net.L_s →
        evalEarlyExitSkip net P dummy ℓ t = evalEarlyExitFull net ℓ t) ∧
      (∀ ℓ t : Nat, P ≤ t + 1 →
        evalEarlyExitSkip net P dummy ℓ t = evalEarlyExitFull net ℓ t)) ∧
    (let x : Nat → Nat := fun t => if t = 0 then 1 else 0
     evalRecFull x 1 = 1 ∧ evalRecSkip x 2 1 = 0 ∧ evalRecSkip x 2 1 ≠ evalRecFull x 1) := by sorry

theorem thm_u8_3_multihop_xor_1plus1_obstruction :
    IsProbDist xorUniformDist ∧
    (∀ q : Fin 2 → Rat, xorRisk1 q = (1 : Rat) / 2 ∧ xorRisk2 q = (1 : Rat) / 2) ∧
    (∀ f : Fin 2 → Bool,
      probEvent xorUniformDist (fun ω => f (xorX1 ω) != xorTarget ω) = (1 : Rat) / 2 ∧
      probEvent xorUniformDist (fun ω => f (xorX2 ω) != xorTarget ω) = (1 : Rat) / 2) ∧
    probEvent xorUniformDist (fun ω =>
      ((xorX1 ω).val != (xorX2 ω).val) != xorTarget ω) = 0 := by sorry

theorem thm_s0_swa_modulo_scatter_collision (pos l_q swa_cap : Nat) (hcap : 0 < swa_cap) :
    ((∃ i j : Fin l_q, i ≠ j ∧
        scatterSlot pos swa_cap hcap i = scatterSlot pos swa_cap hcap j) ↔
      swa_cap < l_q) ∧
    (∀ i j : Fin (Nat.min l_q swa_cap),
      scatterSlot pos swa_cap hcap i = scatterSlot pos swa_cap hcap j → i = j) := by sorry

/-! ### Group 4: `U4.1(3)` — Division-Free Branching `Tree-WY` DAG & `ReplaySSM` Compression -/

theorem thm_u4_1_tree_wy_division_free_equivalence {N d_k d_v : Nat}
    (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat) :
    (∀ u : Fin N, treeWYM par htopo g β k u u = 1) ∧
    (∀ u a : Fin N, u.val < a.val → treeWYM par htopo g β k u a = 0) ∧
    treeWYDiagProd par htopo g β k = 1 ∧
    (∀ u c : Fin N,
      sumFin (fun a : Fin N => treeWYM par htopo g β k u a * treeWYT par htopo g β k a c) =
        if u = c then β u else 0) ∧
    (∀ (u : Fin N) (i : Fin d_v) (j : Fin d_k),
      treeWYState par htopo g β k v u i j = seqGDNState par htopo g β k v u i j) ∧
    (∀ (u : Fin N), g u = 0 → ∀ (i : Fin d_v) (j : Fin d_k),
      treeWYState par htopo g β k v u i j = β u * v u i * k u j) ∧
    (∀ (u : Fin N), β u = 1 → normSq (k u) = 1 → ∀ (j : Fin d_k),
      k u j - β u * dot (k u) (k u) * k u j = 0) := by sorry

theorem thm_u4_1_replay_ssm_compression_iff (d_k d_v W : Nat)
    (hd : d_k + d_v + 2 < d_k * d_v) (hW : 1 ≤ W) :
    ((d_k * d_v + W * (d_k + d_v + 2) : Nat) : Rat) < ((W * (d_k * d_v) : Nat) : Rat) ↔
      1 + ((d_k + d_v + 2 : Nat) : Rat) / ((d_k * d_v - (d_k + d_v + 2) : Nat) : Rat) <
        (W : Rat) := by sorry
