import SO3DesignQuantDefs

/-!
# SO3DesignQuantSpec
Frozen, compiling specification signatures for all 53 headline theorems in
`SO3DesignQuantProofs.lean` (`fs-alr2`).

Imports shared definitions from `SO3DesignQuantDefs.lean` and locks the
`SO3DesignQuant` namespace plus all explicit `{K : Type} [Field K] [IsCharP K 0]
[OrderedRing K]` binders directly in each theorem signature.
-/

open Lean.Grind

namespace SO3DesignQuant

theorem moment2_of_even_trans {K : Type} [Field K] {d : Nat} (hd : 0 < d) (T : Fin d → Fin d → K)
    (he : EvenMult2 T) (ht : Trans1On2 T) (u : Fin d → K) :
    moment2 T u = T ⟨0, hd⟩ ⟨0, hd⟩ * normSq u := by sorry

theorem moment4_of_even_trans {K : Type} [Field K] {d : Nat} (hd : 1 < d)
    (T : Fin d → Fin d → Fin d → Fin d → K)
    (hs : Sym4 T) (he : EvenMult4 T) (ht : Trans2On4 T) (u : Fin d → K) :
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, hd⟩
    let A : K := T i0 i0 i0 i0
    let B : K := T i0 i0 i1 i1
    moment4 T u = 3 * B * (normSq u) ^ 2 + (A - 3 * B) * sumPow4 u := by sorry

theorem moment6_of_even_trans {K : Type} [Field K] {d : Nat} (hd : 2 < d)
    (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K)
    (hs : Sym6 T) (he : EvenMult6 T) (ht : Trans3On6 T) (u : Fin d → K) :
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, by omega⟩
    let i2 : Fin d := ⟨2, hd⟩
    let A : K := T i0 i0 i0 i0 i0 i0
    let B : K := T i0 i0 i0 i0 i1 i1
    let C : K := T i0 i0 i1 i1 i2 i2
    moment6 T u =
      15 * C * (normSq u) ^ 3 +
      (15 * B - 45 * C) * (normSq u) * (sumPow4 u) +
      (A - 15 * B + 30 * C) * (sumPow6 u) := by sorry

theorem H4_orth {K : Type} [Field K] [IsCharP K 0] (u : Fin 4 → K) :
    normSq (H4 u) = normSq u := by sorry

theorem H4Int_preserves_D4 (w : Fin 4 → Int) (hw : In2D4 w) : In2D4 (H4Int w) := by sorry

theorem H4Int_involutive (w : Fin 4 → Int) (hw : In2D4 w) : ∀ i : Fin 4, H4Int (H4Int w) i = w i := by sorry

theorem signFlip_preserves_D4 (s : Fin 4 → Bool) (w : Fin 4 → Int) (hw : In2D4 w) :
    In2D4 (fun i => if s i then -w i else w i) := by sorry

theorem swap_preserves_D4 (a b : Fin 4) (w : Fin 4 → Int) (hw : In2D4 w) :
    In2D4 (fun i => w (if i = a then b else if i = b then a else i)) := by sorry

theorem d4_spherical_5_design_isotropy {K : Type} [Field K] [IsCharP K 0]
    (T4 : Fin 4 → Fin 4 → Fin 4 → Fin 4 → K)
    (hs : Sym4 T4) (he : EvenMult4 T4) (ht : Trans2On4 T4)
    (hH4 : ∀ u : Fin 4 → K, moment4 T4 (H4 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 4 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by sorry

theorem d4_deg6_invariant_H4 {K : Type} [Field K] [IsCharP K 0] (u : Fin 4 → K) :
    I6_F4 (H4 u) = I6_F4 u := by sorry

theorem d4_deg6_anisotropy_witness {K : Type} [Field K] [IsCharP K 0] :
    let e0 : Fin 4 → K := fun i => if i = 0 then 1 else 0
    let rt : Fin 4 → K := fun i => if i = 0 ∨ i = 1 then 1 else 0
    I6_F4 e0 / (normSq e0) ^ 3 = -1 ∧
    I6_F4 rt / (normSq rt) ^ 3 = -(3 : K) / 2 ∧
    I6_F4 e0 / (normSq e0) ^ 3 ≠ I6_F4 rt / (normSq rt) ^ 3 := by sorry

theorem QE8_orth {K : Type} [Field K] [IsCharP K 0] (u : Fin 8 → K) :
    normSq (QE8 u) = normSq u := by sorry

theorem QE8Int_preserves_E8 (w : Fin 8 → Int) (hw : In2E8 w) : In2E8 (QE8Int w) := by sorry

theorem QE8Int_involutive (w : Fin 8 → Int) (hw : In2E8 w) :
    ∀ i : Fin 8, QE8Int (QE8Int w) i = w i := by sorry

theorem flipPairInt_preserves_E8 (a b : Fin 8) (hab : a ≠ b) (w : Fin 8 → Int) (hw : In2E8 w) :
    In2E8 (fun i => if i = a ∨ i = b then -w i else w i) := by sorry

theorem swapInt_preserves_E8 (a b : Fin 8) (w : Fin 8 → Int) (hw : In2E8 w) :
    In2E8 (fun i => w (if i = a then b else if i = b then a else i)) := by sorry

theorem e8_spherical_7_design_isotropy_deg4 {K : Type} [Field K] [IsCharP K 0]
    (T4 : Fin 8 → Fin 8 → Fin 8 → Fin 8 → K)
    (hs : Sym4 T4) (he : EvenMult4 T4) (ht : Trans2On4 T4)
    (hQ : ∀ u : Fin 8 → K, moment4 T4 (QE8 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 8 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by sorry

theorem e8_spherical_7_design_isotropy_deg6 {K : Type} [Field K] [IsCharP K 0]
    (T6 : Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → K)
    (hs : Sym6 T6)
    (hsign : ∀ a b : Fin 8, a ≠ b →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (flipPair a b i1) * signVal (flipPair a b i2) *
        signVal (flipPair a b i3) * signVal (flipPair a b i4) *
        signVal (flipPair a b i5) * signVal (flipPair a b i6) *
        T6 i1 i2 i3 i4 i5 i6 = T6 i1 i2 i3 i4 i5 i6)
    (ht : Trans3On6 T6)
    (hQ : ∀ u : Fin 8 → K, moment6 T6 (QE8 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 8 → K, moment6 T6 u = c6 * (normSq u) ^ 3 := by sorry

theorem H16_orth {K : Type} [Field K] [IsCharP K 0] (u : Fin 16 → K) :
    normSq (H16 u) = normSq u := by sorry

theorem H16Int_preserves_BW16 (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (H16Int w) := by sorry

theorem H16Int_involutive (w : Fin 16 → Int) (hw : InSqrt2BW16 w) (k : Fin 16) :
    H16Int (H16Int w) k = w k := by sorry

theorem rm2_sign_flips_preserve_BW16 (s : Fin 16 → Bool) (hs : InRM2 s)
    (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => if s i then -w i else w i) := by sorry

theorem twoFlatRM2_in_RM2 (a u v : Fin 16) (hu : u ≠ 0) (hv : v ≠ 0) (huv : u ≠ v) :
    InRM2 (twoFlatRM2 a u v) := by sorry

theorem exists_disjoint_2flat_fin16 (a j1 j2 j3 j4 j5 : Fin 16)
    (h1 : j1 ≠ a) (h2 : j2 ≠ a) (h3 : j3 ≠ a) (h4 : j4 ≠ a) (h5 : j5 ≠ a) :
    ∃ u v : Fin 16, u ≠ 0 ∧ v ≠ 0 ∧ u ≠ v ∧
      twoFlatRM2 a u v a = true ∧
      twoFlatRM2 a u v j1 = false ∧ twoFlatRM2 a u v j2 = false ∧
      twoFlatRM2 a u v j3 = false ∧ twoFlatRM2 a u v j4 = false ∧
      twoFlatRM2 a u v j5 = false := by sorry

theorem rm2_sign_flips_kill_odd_mult6_bw16 {K : Type} [Field K] [IsCharP K 0]
    (T : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) *
        signVal (s i4) * signVal (s i5) * signVal (s i6) *
        T i1 i2 i3 i4 i5 i6 = T i1 i2 i3 i4 i5 i6) :
    EvenMult6 T := by sorry

theorem bw16_spherical_7_design_isotropy_deg4 {K : Type} [Field K] [IsCharP K 0]
    (T4 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym4 T4) (he : EvenMult4 T4) (ht : Trans2On4 T4)
    (hH : ∀ u : Fin 16 → K, moment4 T4 (H16 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 16 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by sorry

theorem bw16_spherical_7_design_isotropy_deg6 {K : Type} [Field K] [IsCharP K 0]
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym6 T6) (he : EvenMult6 T6) (ht : Trans3On6 T6)
    (hH : ∀ u : Fin 16 → K, moment6 T6 (H16 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 16 → K, moment6 T6 u = c6 * (normSq u) ^ 3 := by sorry

theorem bw16_spherical_7_design_isotropy_deg6_from_rm2 {K : Type} [Field K] [IsCharP K 0]
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym6 T6)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) *
        signVal (s i4) * signVal (s i5) * signVal (s i6) *
        T6 i1 i2 i3 i4 i5 i6 = T6 i1 i2 i3 i4 i5 i6)
    (ht : Trans3On6 T6)
    (hH : ∀ u : Fin 16 → K, moment6 T6 (H16 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 16 → K, moment6 T6 u = c6 * (normSq u) ^ 3 := by sorry

theorem rm2_sign_flips_kill_odd_mult4_bw16 {K : Type} [Field K] [IsCharP K 0]
    (T : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) * signVal (s i4) *
        T i1 i2 i3 i4 = T i1 i2 i3 i4) :
    EvenMult4 T := by sorry

theorem gaTrans_preserves_BW16 (t : Fin 16) (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => w (gaTrans t i)) := by sorry

theorem gaShear_preserves_BW16 (p q : Fin 4) (hpq : p ≠ q) (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => w (gaShear p q i)) := by sorry

theorem ga42_preserves_BW16 (ws : List GA42Gen) (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => w (ga42Apply ws i)) := by sorry

theorem ga42_is_3_transitive (i j k : Fin 16) (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    ∃ ws : List GA42Gen, ga42Apply ws 0 = i ∧ ga42Apply ws 1 = j ∧ ga42Apply ws 2 = k := by sorry

theorem ga42_inv_implies_trans2_bw16 {K : Type}
    (T4 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 : Fin 16,
      T4 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3) (ga42Apply ws i4) = T4 i1 i2 i3 i4) :
    Trans2On4 T4 := by sorry

theorem ga42_inv_implies_trans3_bw16 {K : Type}
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 i5 i6 : Fin 16,
      T6 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3)
         (ga42Apply ws i4) (ga42Apply ws i5) (ga42Apply ws i6) = T6 i1 i2 i3 i4 i5 i6) :
    Trans3On6 T6 := by sorry

theorem bw16_spherical_7_design_isotropy_deg4_from_aut {K : Type} [Field K] [IsCharP K 0]
    (T4 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym4 T4)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) * signVal (s i4) *
        T4 i1 i2 i3 i4 = T4 i1 i2 i3 i4)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 : Fin 16,
      T4 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3) (ga42Apply ws i4) = T4 i1 i2 i3 i4)
    (hH : ∀ u : Fin 16 → K, moment4 T4 (H16 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 16 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by sorry

theorem bw16_spherical_7_design_isotropy_deg6_from_aut {K : Type} [Field K] [IsCharP K 0]
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym6 T6)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) *
        signVal (s i4) * signVal (s i5) * signVal (s i6) *
        T6 i1 i2 i3 i4 i5 i6 = T6 i1 i2 i3 i4 i5 i6)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 i5 i6 : Fin 16,
      T6 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3)
         (ga42Apply ws i4) (ga42Apply ws i5) (ga42Apply ws i6) = T6 i1 i2 i3 i4 i5 i6)
    (hH : ∀ u : Fin 16 → K, moment6 T6 (H16 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 16 → K, moment6 T6 u = c6 * (normSq u) ^ 3 := by sorry

theorem usq_m2_isotropic_trap {K : Type} [Field K] {d : Nat} (u v : Fin d → K)
    (hu : normSq u = 1) (hv : normSq v = 1) :
    usqM2 u = usqM2 v ∧ usqM2 u = 1 / 12 := by sorry

theorem usq_m4_exact_bounds {K : Type} [Field K] [LE K] [LT K]
    [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
    {d : Nat} (hd : 0 < d) (u : Fin d → K) (hu : normSq u = 1) :
    (1 : K) / 80 ≤ usqM4 u ∧ usqM4 u ≤ (5 * natK d - 2) / (240 * natK d) := by sorry

theorem usq_m6_exact_bounds {K : Type} [Field K] [LE K] [LT K]
    [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
    {d : Nat} (hd : 0 < d) (u : Fin d → K) (hu : normSq u = 1) :
    (1 : K) / 448 ≤ usqM6 u ∧
    usqM6 u ≤ (5 : K) / 576 - 1 / (96 * natK d) + 1 / (252 * (natK d) ^ 2) := by sorry

theorem e8_vs_usq_exact_moment_certificates {K : Type} [Field K] [LE K] [LT K]
    [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] :
    let m2_e8 : K := 929 / 12960
    let m4_e8 : K := 110567 / 8553600
    let m6_e8 : K := 15018865 / 4483454976
    let m2_z8 : K := 1 / 12
    let m4_z8_min : K := 1 / 80
    let m4_z8_max : K := 19 / 960
    let m6_z8_min : K := 1 / 448
    let m6_z8_max : K := 10 / 1344
    m2_e8 < m2_z8 ∧
    m4_z8_min < m4_e8 ∧ m4_e8 < m4_z8_max ∧
    m4_z8_max / m4_z8_min = 19 / 12 ∧
    m6_z8_min < m6_e8 ∧ m6_e8 < m6_z8_max ∧
    m6_z8_max / m6_z8_min = 10 / 3 ∧
    m4_e8 / (m2_e8 ^ 2) - 3 = -(4597881 : K) / 9493451 ∧
    ((251 : K) / 26880) / ((173 : K) / 20160) = 753 / 692 ∧
    ((5 : K) / 576 - 1 / (96 * 3) + 1 / (252 * 9)) / (1 / 448) = 205 / 81 ∧
    ((5 : K) / 576 - 1 / (96 * 16) + 1 / (252 * 256)) / (1 / 448) = 173 / 48 ∧
    ((5 : K) / 576 - 1 / (96 * 24) + 1 / (252 * 576)) / (1 / 448) = 599 / 162 := by sorry

theorem sh_addition_theorem_l0_to_3 {K : Type} [Field K] [IsCharP K 0]
    (x y z : K) (h : x ^ 2 + y ^ 2 + z ^ 2 = 1) :
    shBandNormSq0 x y z = 1 ∧
    shBandNormSq1 x y z = 3 ∧
    shBandNormSq2 x y z = 5 ∧
    shBandNormSq3 x y z = 7 := by sorry

theorem so3_view_angle_isotropy_bw16_and_aligned_e8 {K : Type} [Field K] [IsCharP K 0]
    (m2 m4 m6 s0 s1 s2 s3 x1 y1 z1 x2 y2 z2 : K)
    (h1 : x1 ^ 2 + y1 ^ 2 + z1 ^ 2 = 1) (h2 : x2 ^ 2 + y2 ^ 2 + z2 ^ 2 = 1) :
    let r16_1 := weightedNormSq16 s0 s1 s2 s3 x1 y1 z1
    let r16_2 := weightedNormSq16 s0 s1 s2 s3 x2 y2 z2
    let rA1 := alignedE8NormSqA s0 s3 x1 y1 z1
    let rB1 := alignedE8NormSqB s1 s2 x1 y1 z1
    let rA2 := alignedE8NormSqA s0 s3 x2 y2 z2
    let rB2 := alignedE8NormSqB s1 s2 x2 y2 z2
    (m2 * r16_1 = m2 * r16_2 ∧ m4 * r16_1 ^ 2 = m4 * r16_2 ^ 2 ∧ m6 * r16_1 ^ 3 = m6 * r16_2 ^ 3) ∧
    (twoBlockM2 m2 rA1 rB1 = twoBlockM2 m2 rA2 rB2 ∧
     twoBlockM4 m2 m4 rA1 rB1 = twoBlockM4 m2 m4 rA2 rB2 ∧
     twoBlockM6 m2 m4 m6 rA1 rB1 = twoBlockM6 m2 m4 m6 rA2 rB2) := by sorry

theorem usq_breaks_so3_sh_l4_isotropy {K : Type} [Field K] [IsCharP K 0]
    [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] :
    let w1_r2 : K := shBandNormSq0 0 0 1 + shBandNormSq1 0 0 1 + shBandNormSq2 0 0 1 + shBandNormSq3 0 0 1
    let w2_r2 : K := shBandNormSq0 (3/5) (4/5) 0 + shBandNormSq1 (3/5) (4/5) 0 +
                     shBandNormSq2 (3/5) (4/5) 0 + shBandNormSq3 (3/5) (4/5) 0
    let m4_pole : K := w1_r2 ^ 2 / 48 - shSumPow4_16 0 0 1 / 120
    let m4_obliq : K := w2_r2 ^ 2 / 48 - shSumPow4_16 (3/5) (4/5) 0 / 120
    w1_r2 = w2_r2 ∧ m4_pole < m4_obliq := by sorry

theorem naive_e8_blocking_breaks_so3_l4_isotropy {K : Type} [Field K] [IsCharP K 0]
    (m2 m4 s0 s1 s2 s3 : K)
    (hs2 : s2 ≠ 0) (hkurt : m4 - 3 * m2 ^ 2 ≠ 0)
    (hswap : (s0 ^ 2 + 3 * s1 ^ 2 + 5 * s2 ^ 2) - (7 * s3 ^ 2) ≠ (15 : K) * s2 ^ 2 / 4) :
    let rLo1 := naiveE8NormSqLo s0 s1 s2 0 0 1
    let rHi1 := naiveE8NormSqHi s2 s3 0 0 1
    let rLo2 := naiveE8NormSqLo s0 s1 s2 1 0 0
    let rHi2 := naiveE8NormSqHi s2 s3 1 0 0
    twoBlockM2 m2 rLo1 rHi1 = twoBlockM2 m2 rLo2 rHi2 ∧
    twoBlockM4 m2 m4 rLo1 rHi1 ≠ twoBlockM4 m2 m4 rLo2 rHi2 := by sorry

theorem naive_e8_blocking_breaks_so3_l4_isotropy_unconditional {K : Type} [Field K] [IsCharP K 0]
    (m2 m4 s0 s1 s2 s3 : K) (hs2 : s2 ≠ 0) (hkurt : m4 - 3 * m2 ^ 2 ≠ 0) :
    ∃ x1 y1 z1 x2 y2 z2 : K,
      x1 ^ 2 + y1 ^ 2 + z1 ^ 2 = 1 ∧ x2 ^ 2 + y2 ^ 2 + z2 ^ 2 = 1 ∧
      twoBlockM2 m2 (naiveE8NormSqLo s0 s1 s2 x1 y1 z1) (naiveE8NormSqHi s2 s3 x1 y1 z1) =
      twoBlockM2 m2 (naiveE8NormSqLo s0 s1 s2 x2 y2 z2) (naiveE8NormSqHi s2 s3 x2 y2 z2) ∧
      twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 x1 y1 z1) (naiveE8NormSqHi s2 s3 x1 y1 z1) ≠
      twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 x2 y2 z2) (naiveE8NormSqHi s2 s3 x2 y2 z2) := by sorry

theorem o3_color_so3_view_commutativity_and_cov_invariance {K : Type} [Field K] {d : Nat}
    (U : Fin 3 → Fin 3 → K) (D : Fin d → Fin d → K) (C : Fin 3 → Fin d → K)
    (hD : IsOrthMat D) (hU : IsOrthMat U) :
    (∀ c j, matColorMul U (matViewMulT C D) c j = matViewMulT (matColorMul U C) D c j) ∧
    (∀ c1 c2, colorCov3 (matViewMulT C D) c1 c2 = colorCov3 C c1 c2) ∧
    frobNormSq3 (matColorMul U C) = frobNormSq3 C := by sorry

theorem ycocg_not_orthogonal {K : Type} [Field K] [IsCharP K 0] :
    ¬ IsOrthMat (matYCoCg (K := K)) := by sorry

theorem e8_first_shell_240_spherical_7_design {K : Type} [Field K] [IsCharP K 0] (u : Fin 8 → K) :
    e8Shell240Sum 2 u = 60 * normSq u ∧
    e8Shell240Sum 4 u = 36 * (normSq u) ^ 2 ∧
    e8Shell240Sum 6 u = 30 * (normSq u) ^ 3 := by sorry

theorem involution_fixed_point_parity {m : Nat} (σ : Fin m → Fin m) (hinvol : ∀ i, σ (σ i) = i) :
    (finSum (fun i : Fin m => if σ i = i then (1 : Int) else 0)) % 2 = (m : Int) % 2 := by sorry

theorem even_pow_is_even (k d : Nat) (hd : 1 ≤ d) : ∃ n : Nat, (2 * k) ^ d = 2 * n := by sorry

theorem even_cardinality_centrally_symmetric_with_zero_impossible {n d : Nat} :
    ¬ (∃ f : Fin (2 * n) → (Fin d → Int),
      (∀ i j, f i = f j → i = j) ∧
      (∃ i0, ∀ c, f i0 c = 0) ∧
      (∀ i, ∃ j, ∀ c, f j c = -(f i c))) := by sorry

theorem rat_nonvacuity_witness :
    let m2_e8 : Rat := 929 / 12960
    let m4_e8 : Rat := 110567 / 8553600
    (1 : Rat) / 80 < m4_e8 ∧ m4_e8 < 19 / 960 ∧
    twoBlockM4 m2_e8 m4_e8 (naiveE8NormSqLo 1 1 1 0 0 1) (naiveE8NormSqHi 1 1 0 0 1) ≠
    twoBlockM4 m2_e8 m4_e8 (naiveE8NormSqLo 1 1 1 1 0 0) (naiveE8NormSqHi 1 1 1 0 0) := by sorry

end SO3DesignQuant
