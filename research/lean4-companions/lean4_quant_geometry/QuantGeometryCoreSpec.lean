import QuantGeometryCoreDefs

/-!
# QuantGeometryCoreSpec
Frozen Pure-`Init` challenge specifications (ZERO Mathlib) for Quantization Geometry (`quant_geometry`; `U1.2(1,2)` backs Paper #10 Thm. 2):
  1. `U1.2(1,2)`: `thm_u1_2_bw16_finite_box_and_truncation`,
     `thm_u1_2_l5_mod8_and_shell_count`, `thm_u1_2_phi_d8_quotient_single_flip`
  2. `U2.1`: `thm_u2_1_three_scale_trichotomy`,
     `thm_u2_1_rmsnorm_selective_exemption_iff`,
     `thm_u2_1_two_layer_guarded_and_r4_counterexample`
  3. `U2.3(2,3)`: `thm_u2_3_wperp_contraction_and_r6_counterexample`,
     `thm_u2_3_router_alignment_inversion`
  4. `U3.1`: `thm_u3_1_delta_rad_and_anisotropic_compression`,
     `thm_u3_1_soar_spilling_monotonicity`,
     `thm_u3_1_rabitq_crossover`,
     `thm_u3_1_jensen_relu_distribution_free`
  5. `U6.2`: `thm_u6_2_ear_lipschitz_and_three_way_taxonomy`,
     `thm_u6_2_renorm_violation_and_boilerplate_inversion`

Matches `QuantGeometryCoreProofs.lean` declaration-for-declaration up to `:=`.
-/

open ExactPrelude

/-! ### Group 1 (`U1.2` Parts 1 & 2): Finite-Box `BW16`, `L_5` Mod-8 & `16Z^8 / 16φ_8(D_8)` -/

theorem thm_u1_2_bw16_finite_box_and_truncation :
    gl42Count = 20160 ∧
    agl42Count = 322560 ∧
    affineBW16BoxCount = 10321920 ∧
    (∀ M : Fin 4 → Fin 16,
      isGL42 M ↔
        (∀ x y : Fin 16, matVecF2 M x = matVecF2 M y → x = y) ∧
        (∀ y : Fin 16, ∃ x : Fin 16, matVecF2 M x = y)) ∧
    (∀ (M : Fin 4 → Fin 16) (t : Fin 16), isGL42 M →
      (∀ x y : Fin 16, aglPerm M t x = aglPerm M t y → x = y) ∧
      (∀ y : Fin 16, ∃ x : Fin 16, aglPerm M t x = y) ∧
      (∀ c : Fin 16 → Bool, inRM14 c → inRM14 (fun i => c (aglPerm M t i))) ∧
      (∀ b : Fin 16 → Bool, inD16Bin b → inD16Bin (fun i => b (aglPerm M t i))) ∧
      (∀ x : Fin 16 → Nat, inBW16Nat x → inBW16Nat (fun i => x (aglPerm M t i))) ∧
      (∀ x : Fin 16 → Nat, (∀ i, x i ≤ 7) → ∀ i, x (aglPerm M t i) ≤ 7) ∧
      (∀ i : Fin 16, (fun _ : Fin 16 => (0 : Nat)) (aglPerm M t i) = 0)) ∧
    (∀ M1 t1 M2 t2, (∀ i : Fin 16, aglPerm M1 t1 i = aglPerm M2 t2 i) → M1 = M2 ∧ t1 = t2) ∧
    (∀ c : Fin 16 → Bool, inRM14 c →
      (∀ x : Fin 16 → Nat, (∀ i, x i ≤ 7) →
        (∀ i, bw16BoxReflect c x i ≤ 7) ∧
        (inBW16Nat x → inBW16Nat (bw16BoxReflect c x)) ∧
        (∀ i, bw16BoxReflect c (bw16BoxReflect c x) i = x i)) ∧
      ((∃ i : Fin 16, c i = true) → ∃ i : Fin 16, bw16BoxReflect c (fun _ => 0) i ≠ 0) ∧
      (∀ (M : Fin 4 → Fin 16) (t : Fin 16) (x : Fin 16 → Nat) (i : Fin 16),
        bw16BoxReflect c x (aglPerm M t i) =
          bw16BoxReflect (fun j => c (aglPerm M t j)) (fun j => x (aglPerm M t j)) i)) ∧
    (∀ M1 t1 a1 M2 t2 a2, isGL42 M1 → isGL42 M2 →
      (∀ x : Fin 16 → Nat, (∀ i, x i ≤ 7) →
        ∀ i, bw16BoxAffineAct M1 t1 (rm14Codeword a1) x i =
             bw16BoxAffineAct M2 t2 (rm14Codeword a2) x i) →
      M1 = M2 ∧ t1 = t2 ∧ a1 = a2) ∧
    (∀ a : Fin 5 → Bool, inD16Bin (rm14Codeword a)) ∧
    (∀ a b : Fin 5 → Bool, (∀ i : Fin 16, rm14Codeword a i = rm14Codeword b i) → a = b) ∧
    (∀ a : Fin 5 → Bool, inRM14 (fun i => !(rm14Codeword a i))) ∧
    ((∀ u : Fin 15 → Bool, inD16Bin (d16Encode u) ∧ ∀ i : Fin 15, d16Decode (d16Encode u) i = u i) ∧
      (∀ b : Fin 16 → Bool, inD16Bin b → ∀ i : Fin 16, d16Encode (d16Decode b) i = b i)) ∧
    (∀ c0 b1 b2 b3 : Fin 16 → Bool, inRM14 c0 → inD16Bin b1 →
      (inBW16Nat (r4Word c0 b1 b2 b3) ∧
        (inBW16Nat (fun i => r4Word c0 b1 b2 b3 i / 2) ↔ (inRM14 b1 ∧ inD16Bin b2)))) ∧
    ((((2 ^ 5 : Nat) : Rat) / ((2 ^ 15 : Nat) : Rat) *
        (((2 ^ 15 : Nat) : Rat) / ((2 ^ 16 : Nat) : Rat)) = (1 : Rat) / (2048 : Rat)) ∧
      (1 : Rat) / (2048 : Rat) = rpow (1 / 2) 11) := by sorry

theorem thm_u1_2_l5_mod8_and_shell_count :
    (∀ β1 β2 γ1 γ2 x : Fin 32, ∀ c1 c2 : Bool,
      dualEBCHCodeword (gf32Xor β1 β2) (gf32Xor γ1 γ2) (xor c1 c2) x =
        xor (dualEBCHCodeword β1 γ1 c1 x) (dualEBCHCodeword β2 γ2 c2 x)) ∧
    (∀ β1 β2 γ1 γ2 : Fin 32, ∀ c1 c2 : Bool,
      (∀ x : Fin 32, dualEBCHCodeword β1 γ1 c1 x = dualEBCHCodeword β2 γ2 c2 x) →
        β1 = β2 ∧ γ1 = γ2 ∧ c1 = c2) ∧
    (∀ β γ : Fin 32, ∀ c : Bool, dualEBCHWt β γ c % 4 = 0) ∧
    (∀ β : Fin 32, β.val ≠ 0 →
      countDualWtForBetaC β false 12 + countDualWtForBetaC β true 12 = 16 ∧
      countDualWtForBetaC β false 16 + countDualWtForBetaC β true 16 = 32 ∧
      countDualWtForBetaC β false 20 + countDualWtForBetaC β true 20 = 16) ∧
    (countDualWtForBetaC ⟨0, by decide⟩ false 0 + countDualWtForBetaC ⟨0, by decide⟩ true 0 = 1 ∧
      countDualWtForBetaC ⟨0, by decide⟩ false 16 + countDualWtForBetaC ⟨0, by decide⟩ true 16 = 62 ∧
      countDualWtForBetaC ⟨0, by decide⟩ false 32 + countDualWtForBetaC ⟨0, by decide⟩ true 32 = 1) ∧
    (∀ (n k : Nat) (v : Fin n → Bool),
      sumOverWeight n k (fun b => boolChar b v) = krawtchouk k (boolWt v) n) ∧
    (∀ k : Nat, 2048 * ebchWeightCount k = macWilliamsEBCHNum k) ∧
    (ebchWeightCount 0 = 1 ∧ ebchWeightCount 2 = 0 ∧ ebchWeightCount 4 = 0 ∧
      ebchWeightCount 6 = 992 ∧ ebchWeightCount 8 = 10540) ∧
    (∀ b : Fin 32 → Bool, inEBCH b → boolWt b % 2 = 0 ∧ boolWt b ≠ 2 ∧ boolWt b ≠ 4) ∧
    (ebchTotalCount = (2 ^ 21 : Int) ∧ ebchMod4Count = ((2 ^ 21 + 2 ^ 16) / 2 : Int) ∧
      ebchMod4Count = 1081344) ∧
    (∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      inL5 (l5Vec h b z) ↔ (inEBCH b ∧ sumInt z % 2 = ((boolWt b / 2 : Nat) : Int) % 2)) ∧
    (∀ k : Nat, 1 ≤ k → ∀ target : Bool, paritySignCount k target = 2 ^ (k - 1)) ∧
    (∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      (inL5 (l5Vec h b z) ∧ normSqInt (l5Vec h b z) = 24) ↔
        (h = false ∧ inEBCH b ∧ boolWt b = 6 ∧
          (∀ i : Fin 32, (b i = true → (z i = 0 ∨ z i = -1)) ∧ (b i = false → z i = 0)) ∧
          sumInt z % 2 = 1)) ∧
    (∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      (inL5 (l5Vec h b z) ∧ normSqInt (l5Vec h b z) = 32) ↔
        ((h = true ∧ inEBCH b ∧ boolWt b % 4 = 0 ∧ ∀ i : Fin 32, z i = if b i then -1 else 0) ∨
         (h = false ∧ (∀ i : Fin 32, b i = false) ∧
           ∃ i j : Fin 32, i.val < j.val ∧ (z i = 1 ∨ z i = -1) ∧ (z j = 1 ∨ z j = -1) ∧
             ∀ r : Fin 32, r ≠ i → r ≠ j → z r = 0) ∨
         (h = false ∧ inEBCH b ∧ boolWt b = 8 ∧
           (∀ i : Fin 32, (b i = true → (z i = 0 ∨ z i = -1)) ∧ (b i = false → z i = 0)) ∧
           sumInt z % 2 = 0))) ∧
    (∀ x : Fin 32 → Int, inL5 x → normSqInt x < 32 → normSqInt x = 0 ∨ normSqInt x = 24) ∧
    (ebchWeightCount 6 * (paritySignCount 6 true : Int) = 31744 ∧
      (binom 32 2 * 4 : Int) = 1984 ∧
      ebchWeightCount 8 * (paritySignCount 8 false : Int) = 1349120 ∧
      ebchMod4Count + (binom 32 2 * 4 : Int) + ebchWeightCount 8 * (paritySignCount 8 false : Int) = 2432448 ∧
      2432448 + ebchWeightCount 6 * (paritySignCount 6 true : Int) = 2464192 ∧
      (1984 : Rat) / (2432448 : Rat) = (31 : Rat) / (38007 : Rat) ∧
      (31 : Rat) / (38007 : Rat) < (1 : Rat) / (1000 : Rat)) ∧
    ((∀ x : Fin 32 → Int, in16D8_4 x → inL5 x) ∧
      (∀ x : Fin 32 → Int, in16Phi32D8_4 x → inL5 x) ∧
      (∀ x : Fin 32 → Int, inL5Stage1 x ↔ l5Stage1Bits x = fun _ => false) ∧
      (∀ u v : Fin 32 → Int, ∀ i : Fin 31,
        l5Stage1Bits (fun k => u k - v k) i = xor (l5Stage1Bits u i) (l5Stage1Bits v i)) ∧
      (∀ s : Fin 31 → Bool, ∃ x : Fin 32 → Int, l5Stage1Bits x = s) ∧
      (∀ b : Fin 32 → Bool, inEBCH b ↔ ebchSyndrome b = fun _ => false) ∧
      (∀ s : Fin 11 → Bool, ebchSyndrome (ebchSyndromeLift s) = s) ∧
      (∀ x : Fin 32 → Int, inL5Stage1 x →
        (inL5Stage2 x ↔ ebchSyndrome (l5ExtractB x) = fun _ => false)) ∧
      (∀ u v : Fin 32 → Int, inL5Stage1 u → inL5Stage1 v → ∀ r : Fin 11,
        ebchSyndrome (l5ExtractB (fun k => u k + v k)) r =
          xor (ebchSyndrome (l5ExtractB u) r) (ebchSyndrome (l5ExtractB v) r)) ∧
      (∀ s : Fin 11 → Bool, ∃ x : Fin 32 → Int, inL5Stage1 x ∧ ebchSyndrome (l5ExtractB x) = s) ∧
      (∀ x : Fin 32 → Int, inL5Stage2 x → (inL5 x ↔ l5Stage3Bit x = false)) ∧
      (∀ u v : Fin 32 → Int, inL5Stage2 u → inL5Stage2 v →
        l5Stage3Bit (fun k => u k + v k) = xor (l5Stage3Bit u) (l5Stage3Bit v)) ∧
      (∀ p : Bool, ∃ x : Fin 32 → Int, inL5Stage2 x ∧ l5Stage3Bit x = p) ∧
      (∀ r : Fin 32 → Fin 16, ∃ x : Fin 32 → Int, ∀ i : Fin 32, x i % 16 = (r i).val) ∧
      (∀ x : Fin 32 → Int, in16Z32 x →
        (in16D8_4 x ↔ ∀ blk : Fin 4, sumInt (block8Of32 (fun i => x i / 16) blk) % 2 = 0)) ∧
      (∀ s : Fin 4 → Bool, ∃ x : Fin 32 → Int, in16Z32 x ∧
        ∀ blk : Fin 4, (sumInt (block8Of32 (fun i => x i / 16) blk) % 2 != 0) = s blk) ∧
      (∀ x : Fin 32 → Int, in16Z32 x →
        (in16Phi32D8_4 x ↔
          ∀ blk : Fin 4, phi8D8CosetBits (block8Of32 (fun i => x i / 16) blk) = (fun _ => false, false))) ∧
      (∀ s : Fin 4 → (Fin 4 → Bool) × Bool, ∃ x : Fin 32 → Int, in16Z32 x ∧
        ∀ blk : Fin 4, phi8D8CosetBits (block8Of32 (fun i => x i / 16) blk) = s blk) ∧
      (2 ^ 31 * 2 ^ 11 * 2 ^ 1 = 2 ^ 43 ∧
        16 ^ 32 * 2 ^ 4 = 2 ^ 132 ∧
        16 ^ 32 * 32 ^ 4 = 2 ^ 148 ∧
        2 ^ 132 = 2 ^ 43 * 2 ^ 89 ∧
        2 ^ 148 = 2 ^ 43 * 2 ^ 105)) := by sorry

theorem thm_u1_2_phi_d8_quotient_single_flip :
    (∀ q : Fin 8 → Int, ∀ r : Fin 8, phi8T (phi8 q) r = 2 * q r) ∧
    (∀ v : Fin 8 → Int, normSqInt (phi8T v) = 2 * normSqInt v) ∧
    (∀ v : Fin 8 → Int, in16Phi8D8 (fun r => 16 * v r) ↔ inPhi8D8 v) ∧
    (∀ v : Fin 8 → Int, inPhi8D8 v ↔ phi8D8CosetBits v = (fun _ => false, false)) ∧
    (∀ u v : Fin 8 → Int,
      phi8D8CosetBits (fun r => u r - v r) =
        (fun j => xor ((phi8D8CosetBits u).1 j) ((phi8D8CosetBits v).1 j),
         xor (phi8D8CosetBits u).2 (phi8D8CosetBits v).2)) ∧
    (∀ u v : Fin 8 → Int, inPhi8D8 (fun r => u r - v r) ↔ phi8D8CosetBits u = phi8D8CosetBits v) ∧
    (∀ q : Fin 8 → Int, phi8D8CosetBits (phi8 q) = (fun _ => false, sumInt q % 2 != 0)) ∧
    (∀ (pp : Fin 4 → Bool) (p : Bool), ∃ v : Fin 8 → Int, phi8D8CosetBits v = (pp, p)) ∧
    (∀ (b0 b1 : Int) (pp : Bool), 0 ≤ b0 → b0 ≤ 15 → 0 ≤ b1 → b1 ≤ 15 →
      let v := pairInit2 b0 b1 pp
      let w := phi2T v.1 v.2
      (v.1 - b0) % 16 = 0 ∧ (v.2 - b1) % 16 = 0 ∧
      (((v.1 - b0) / 16 + (v.2 - b1) / 16) % 2 != 0) = pp ∧
      -16 ≤ w.1 ∧ w.1 ≤ 15 ∧ -16 ≤ w.2 ∧ w.2 ≤ 15) ∧
    (∀ (v : Fin 8 → Int), (∀ r : Fin 8, -16 ≤ phi8T v r ∧ phi8T v r ≤ 15) →
      (∀ q : Fin 8 → Int, normSqInt v ≤ normSqInt (fun r => v r - 16 * phi8 q r)) ∧
      (∀ rStar : Fin 8, (∀ r : Fin 8, Int.natAbs (phi8T v r) ≤ Int.natAbs (phi8T v rStar)) →
        ¬ inD8 (singleFlipQ (phi8T v) rStar) ∧
        ∀ q : Fin 8 → Int, ¬ inD8 q →
          normSqInt (fun r => v r - 16 * phi8 (singleFlipQ (phi8T v) rStar) r) ≤
            normSqInt (fun r => v r - 16 * phi8 q r))) ∧
    (∀ pInit : Bool,
      ((if xor false pInit = false then (1 : Rat) else 0) +
       (if xor true pInit = false then (1 : Rat) else 0)) / 2 = (1 / 2 : Rat)) := by sorry


/-! ### Group 2 (`U2.1`): Distribution-Free `(α, ν²)` 3-Scale, `RMSNorm` Iff & Guarded `R4` 2-Layer -/

theorem thm_u2_1_three_scale_trichotomy {d : Nat}
    (w η : Fin d → Rat) (α : Rat)
    (hα : 0 < α) (hw : 0 < normSq w) (hη : 0 < normSq η) (horth : dot w η = 0) :
    let w_hat : Fin d → Rat := fun i => α * w i + η i
    let ν2 : Rat := normSq η / normSq w
    let γ_mmse : Rat := α / (α * α + ν2)
    let γ_unb : Rat := 1 / α
    (∀ γ : Rat, distSq w (fun i => γ * w_hat i) / normSq w = relMSE α ν2 γ) ∧
    (∀ γ : Rat, relMSE α ν2 γ_mmse ≤ relMSE α ν2 γ) ∧
    relMSE α ν2 γ_mmse = ν2 / (α * α + ν2) ∧
    relMSE α ν2 γ_unb = ν2 / (α * α) ∧
    (γ_mmse * γ_mmse < 1 / (α * α + ν2) ∧ 1 / (α * α + ν2) < γ_unb * γ_unb) ∧
    (∀ γ_norm : Rat, 0 < γ_norm → γ_norm * γ_norm = 1 / (α * α + ν2) →
      γ_mmse < γ_norm ∧ γ_norm < γ_unb ∧
      relMSE α ν2 γ_mmse < relMSE α ν2 γ_norm ∧
      relMSE α ν2 γ_norm < relMSE α ν2 γ_unb) ∧
    (∀ ε : Rat, 0 < ε → ε < 1 →
      (1 - ε) / ((1 - ε) * (1 - ε) + ε * (1 - ε)) = 1 ∧
      relMSE (1 - ε) (ε * (1 - ε)) 1 = ε ∧
      relMSE (1 - ε) (ε * (1 - ε)) (1 / (1 - ε)) = ε / (1 - ε)) := by sorry

theorem thm_u2_1_rmsnorm_selective_exemption_iff
    (α ν2 αS : Rat) (hα : 0 < α) (hν : 0 < ν2) (hαS0 : 0 < αS) (hαS1 : αS < 1) :
    (rmsBulkGainExSq α ν2 αS < rmsBulkGainUnifSq α ν2 ↔ α * α + ν2 < 1) ∧
    (rmsBulkGainUnifSq α ν2 < rmsBulkGainExSq α ν2 αS ↔ 1 < α * α + ν2) ∧
    (α * α + ν2 < 1 → ∀ αS2 : Rat, αS < αS2 → αS2 < 1 →
      rmsBulkGainExSq α ν2 αS2 < rmsBulkGainExSq α ν2 αS) ∧
    rmsBulkGainSinkScaledSq α ν2 αS (α * α + ν2) = rmsBulkGainUnifSq α ν2 := by sorry

theorem thm_u2_1_two_layer_guarded_and_r4_counterexample {d : Nat}
    (y_sig y_noise : Fin d → Rat) (ε σ1_sq s2_mse : Rat)
    (hy : 0 < normSq y_sig) (horth : dot y_sig y_noise = 0)
    (hratio : normSq y_noise / normSq y_sig = σ1_sq)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hσ : 0 < σ1_sq) (hs2 : 0 < s2_mse) :
    let s_star : Rat := ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * s2_mse
    let obj : Rat → Rat := fun s =>
      distSq (fun i => s2_mse * y_sig i) (fun i => s * ((1 - ε) * y_sig i + y_noise i))
    (∀ s : Rat, obj s_star ≤ obj s) ∧
    (s2_mse < s_star ↔ σ1_sq < ε * (1 - ε)) ∧
    (let Y := matMul2 W2_r4 W1_r4
     let Z := matMul2 W2_r4 W1hat_r4
     let s_true := matFrobInner Y Z / matFrobSq Z
     let sig1_raw := matFrobSq E1_r4 / matFrobSq W1_r4
     let s_form := (4 / 5 : Rat) / ((4 / 5 : Rat) * (4 / 5 : Rat) + sig1_raw)
     sig1_raw = 1 / 16 ∧
     s_true = 80 / 689 ∧
     s_form = 320 / 281 ∧
     s_true < 1 ∧ 1 < s_form ∧
     (∀ s : Rat, matDistSq Y (fun i j => s_true * Z i j) ≤ matDistSq Y (fun i j => s * Z i j))) := by sorry


/-! ### Group 3 (`U2.3(2),(3)`): Softmax Gauge-Quotient `W^⊥` & Router-Alignment Inversion -/

theorem thm_u2_3_wperp_contraction_and_r6_counterexample {E D : Nat}
    (hE : 0 < E) (W : Fin E → Fin D → Rat) (hW : 0 < matFrobSq W) :
    let wbar := colMean W
    let Wp := rowCenter W
    let η_cm := ((E : Rat) * normSq wbar) / matFrobSq W
    (∀ (x : Fin D → Rat) (e : Fin E), matVec W x e = matVec Wp x e + dot wbar x) ∧
    matFrobSq W = matFrobSq Wp + (E : Rat) * normSq wbar ∧
    (0 ≤ η_cm ∧ η_cm ≤ 1) ∧
    matFrobSq Wp = (1 - η_cm) * matFrobSq W ∧
    (∀ c : Rat, 0 < c → (c * matFrobSq Wp < c * matFrobSq W ↔ 0 < η_cm)) ∧
    (matDistSq W_r6 W_r6 = 0 ∧
      matDistSq (rowCenter W_r6) WperpRound_r6 = 1 / 3 ∧
      matDistSq (rowCenter W_r6) WperpRound_r6 / 6 = 1 / 18 ∧
      (∀ Z : Fin 3 → Fin 2 → Int,
        (1 / 3 : Rat) ≤ matDistSq (rowCenter W_r6) (fun e j => (Z e j : Rat)))) ∧
    (∀ (x : Fin D → Rat) (e : Fin E), dot wbar x ≠ 0 → matVec Wp x e ≠ matVec W x e) := by sorry

theorem thm_u2_3_router_alignment_inversion
    (K σ_exp_sq η_tie_sq P_flip ΔP_flip z_exp z_delta : Rat)
    (hK : 0 < K) (hσ : 0 < σ_exp_sq) (hze : 0 < z_exp) :
    (moeOutputMSE K σ_exp_sq (z_exp * z_delta) (P_flip - ΔP_flip) η_tie_sq >
        moeOutputMSE K σ_exp_sq z_exp P_flip η_tie_sq ↔
      z_exp * (z_delta - 1) > (ΔP_flip * η_tie_sq) / (K * σ_exp_sq)) ∧
    (moeOutputMSE K σ_exp_sq (z_exp * z_delta) (P_flip - ΔP_flip) η_tie_sq >
        moeOutputMSE K σ_exp_sq z_exp P_flip η_tie_sq ↔
      z_delta - 1 > (ΔP_flip * η_tie_sq) / (K * σ_exp_sq * z_exp)) := by sorry


/-! ### Group 4 (`U3.1`): Anisotropic `Σ_⊥` `δ_rad`, SOAR, RaBitQ `s_unb`, & Jensen-ReLU -/

theorem thm_u3_1_delta_rad_and_anisotropic_compression {D m : Nat}
    (c_hat q r r_hat : Fin D → Rat) (hc : normSq c_hat = 1)
    (p : Fin m → Rat) (hp : IsProbDist p)
    (δ_rad_s : Fin m → Rat) (e_perp_s : Fin m → Fin D → Rat)
    (hcross : expect p (fun i => δ_rad_s i * dot (fun j => q j - dot q c_hat * c_hat j) (e_perp_s i)) = 0)
    (trSigma lamMax : Rat) (htr : 0 < trSigma) (hlamMax : 0 < lamMax) :
    let e : Fin D → Rat := fun j => r j - r_hat j
    let δ_rad : Rat := dot c_hat e
    let e_perp : Fin D → Rat := fun j => e j - δ_rad * c_hat j
    let c_q : Rat := dot q c_hat
    let q_perp : Fin D → Rat := fun j => q j - c_q * c_hat j
    let σ_rad_sq : Rat := expect p (fun i => δ_rad_s i * δ_rad_s i)
    let v_perp : Rat := expect p (fun i => dot q_perp (e_perp_s i) * dot q_perp (e_perp_s i))
    let mse_raw : Rat := expect p (fun i =>
      (c_q * δ_rad_s i + dot q_perp (e_perp_s i)) * (c_q * δ_rad_s i + dot q_perp (e_perp_s i)))
    let mse_comp : Rat := v_perp
    dot c_hat e_perp = 0 ∧
    dot c_hat q_perp = 0 ∧
    dot q r - (dot q r_hat + c_q * δ_rad) = dot q_perp e_perp ∧
    mse_raw = c_q * c_q * σ_rad_sq + v_perp ∧
    (0 < normSq q_perp → 0 < v_perp → v_perp ≤ lamMax * normSq q_perp →
      let κ_perp := trSigma * normSq q_perp / v_perp
      let r_eff := trSigma / lamMax
      r_eff ≤ κ_perp ∧
      mse_comp / mse_raw =
        1 / (1 + κ_perp * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma)) ∧
      (c_q * c_q + normSq q_perp = 1 → κ_perp * (σ_rad_sq / trSigma) = 1 →
        mse_comp / mse_raw = 1 - c_q * c_q)) := by sorry

theorem thm_u3_1_soar_spilling_monotonicity
    (a0 aLam b0 bLam lam : Rat)
    (hlam : 0 < lam) (ha0 : 0 < a0) (haLam : 0 < aLam)
    (hmin0 : a0 ≤ aLam) (hminLam : aLam + lam * bLam ≤ a0 + lam * b0) (hb0 : 0 ≤ b0) :
    bLam ≤ b0 ∧
    bLam / aLam ≤ b0 / a0 ∧
    (a0 < aLam → bLam < b0) := by sorry

theorem thm_u3_1_rabitq_crossover {D : Nat}
    (d_c d_hat : Fin D → Rat)
    (hdhat : normSq d_hat = 1) (hdc : 0 < normSq d_c) (hdot : 0 < dot d_c d_hat)
    (cphi cth2 κ_perp : Rat)
    (hcphi0 : 0 < cphi) (hcphi1 : cphi < 1)
    (hcth0 : 0 < cth2) (hcth1 : cth2 < 1) (hκ : 0 < κ_perp) :
    let s_unb := normSq d_c / dot d_c d_hat
    let cphi2 := (dot d_c d_hat * dot d_c d_hat) / normSq d_c
    let cot2 := cth2 / (1 - cth2)
    dot d_c (fun j => s_unb * d_hat j - d_c j) = 0 ∧
    distSq (fun j => s_unb * d_hat j) d_c = normSq d_c * (1 - cphi2) / cphi2 ∧
    (cphi2 < 1 →
      normSq d_c * (1 - cphi2) < distSq (fun j => s_unb * d_hat j) d_c) ∧
    (rabitqIPMSE cphi cth2 κ_perp (1 / cphi) < rabitqIPMSE cphi cth2 κ_perp 1 ↔
      ((1 + cphi) / cphi) * ((1 + cphi) / cphi) < κ_perp * cot2) ∧
    (rabitqIPMSE cphi cth2 κ_perp (1 / cphi) < rabitqIPMSE cphi cth2 κ_perp cphi ↔
      (1 + cphi * cphi) / (cphi * cphi) < κ_perp * cot2) := by sorry

theorem thm_u3_1_jensen_relu_distribution_free {n : Nat}
    (p η : Fin n → Rat) (hp : IsProbDist p) (hmean : expect p η = 0) (s : Rat) :
    let gap := expect p (fun i => rmax (s + η i) 0) - rmax s 0
    0 ≤ gap ∧
    gap = (1 / 2 : Rat) * (expect p (fun i => rabs (s + η i)) - rabs s) ∧
    gap ≤ (1 / 2 : Rat) * expect p (fun i => rabs (η i)) ∧
    expect p (fun i => rmax (0 + η i) 0) - rmax 0 0 = (1 / 2 : Rat) * expect p (fun i => rabs (η i)) ∧
    gap * gap ≤ (1 / 4 : Rat) * expect p (fun i => η i * η i) := by sorry


/-! ### Group 5 (`U6.2`): 3-Way `EAR@K` Truncation Taxonomy & Conjunctive Boilerplate Inversion -/

theorem thm_u6_2_ear_lipschitz_and_three_way_taxonomy {V : Nat}
    (P Q Q1 Q2 : Fin V → Rat) (S : Fin V → Bool)
    (hP : IsProbDist P) (hQ : IsProbDist Q) (hQ1 : IsProbDist Q1) (hQ2 : IsProbDist Q2) :
    rabs (earOverlap P Q1 - earOverlap P Q2) ≤ tvDist Q1 Q2 ∧
    tvDist Q1 Q2 ≤ 1 ∧
    0 ≤ earOverlap P Q - earUnnorm P Q S ∧
    earOverlap P Q - earUnnorm P Q S ≤ rmin (tailMass P S) (tailMass Q S) ∧
    rmin (tailMass P S) (tailMass Q S) ≤ tailMass P S ∧
    0 ≤ earL1 P Q S - earOverlap P Q ∧
    earL1 P Q S - earOverlap P Q ≤ (1 / 2 : Rat) * (tailMass P S + tailMass Q S) := by sorry

theorem thm_u6_2_renorm_violation_and_boilerplate_inversion :
    IsProbDist P_renorm_ce ∧
    IsProbDist Q_renorm_ce ∧
    0 < probEvent P_renorm_ce S_renorm_ce ∧
    0 < probEvent Q_renorm_ce S_renorm_ce ∧
    earOverlap P_renorm_ce Q_renorm_ce = 3 / 10 ∧
    earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce = 1 ∧
    rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce - earOverlap P_renorm_ce Q_renorm_ce) = 7 / 10 ∧
    (1 / 2 : Rat) * (tailMass P_renorm_ce S_renorm_ce + tailMass Q_renorm_ce S_renorm_ce) = 11 / 20 ∧
    (2 / 5 : Rat) < rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce - earOverlap P_renorm_ce Q_renorm_ce) ∧
    (1 / 2 : Rat) * (tailMass P_renorm_ce S_renorm_ce + tailMass Q_renorm_ce S_renorm_ce) <
      rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce - earOverlap P_renorm_ce Q_renorm_ce) ∧
    (∀ (m b : Nat), 0 < m → m < b →
      let L : Rat := (b + m : Nat)
      let meanEAR_A : Rat := ((b : Rat) * 1 + (m : Rat) * (1 / 2 : Rat)) / L
      let meanEAR_B : Rat := ((b : Rat) * (1 / 2 : Rat) + (m : Rat) * 1) / L
      let pass_A : Rat := rpow (1 / 2 : Rat) m
      let pass_B : Rat := rpow 1 m
      meanEAR_B < meanEAR_A ∧
      pass_A / pass_B = rpow (1 / 2 : Rat) m ∧
      pass_A / pass_B < 1) := by sorry
