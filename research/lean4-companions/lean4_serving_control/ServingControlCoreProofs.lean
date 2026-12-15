import ServingControlCoreDefs

/-!
# ServingControlCoreProofs — Complete Pure-`Init` Machine-Checked Proofs for Wave-3 Core-3

Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms, ZERO Mathlib imports.
Every public theorem signature matches `ServingControlCoreSpec.lean` verbatim.
-/

open ExactPrelude ServingControl

/-! ### Shared Pure-`Init` Algebraic & Finite-Sum Helpers -/

private theorem rat_natCast_pos {k : Nat} (hk : 0 < k) : (0 : Rat) < (k : Rat) := by
  simpa using (Rat.natCast_lt_natCast (a := 0) (b := k)).mpr hk

private theorem rat_div_mul_div {a b c d : Rat} (hb : b ≠ 0) (hd : d ≠ 0) :
    (a / b) * (c / d) = (a * c) / (b * d) := by
  have hbd : b * d ≠ 0 := by
    intro h0
    have h1 : (b * d) * d⁻¹ = 0 := by rw [h0]; grind
    rw [Rat.mul_assoc, Rat.mul_inv_cancel d hd, Rat.mul_one] at h1
    exact hb h1
  have hmul : ((a / b) * (c / d)) * (b * d) = a * c := by
    calc ((a / b) * (c / d)) * (b * d)
        = (b * (a / b)) * (d * (c / d)) := by grind
      _ = a * c := by rw [rat_mul_div_cancel hb, rat_mul_div_cancel hd]
  calc (a / b) * (c / d)
      = (((a / b) * (c / d)) * (b * d)) / (b * d) := by
          symm
          rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel (b * d) hbd, Rat.mul_one]
    _ = (a * c) / (b * d) := by rw [hmul]

private theorem rpow_one : ∀ n : Nat, rpow 1 n = 1
  | 0 => rfl
  | n + 1 => by simp [rpow, rpow_one n]

private theorem rat_inv_pos {c : Rat} (hc : 0 < c) : 0 < c⁻¹ := by
  have hne : c ≠ 0 := by grind
  by_cases h : 0 < c⁻¹
  · exact h
  · have hmul : 0 ≤ c * (-c⁻¹) := Rat.mul_nonneg (by grind) (by grind)
    have hc1 : c * c⁻¹ = 1 := Rat.mul_inv_cancel c hne
    grind

private theorem rat_div_le_iff {a b c : Rat} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (b - a / c) * c := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (a / c) * c = a := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hne
    grind
  · intro h
    have hinv : 0 < c⁻¹ := rat_inv_pos hc
    have hmul : 0 ≤ (b * c - a) * c⁻¹ := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (b * c) * c⁻¹ = b := by rw [Rat.mul_assoc, Rat.mul_inv_cancel c hne, Rat.mul_one]
    rw [Rat.div_def]
    grind

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (b / c - a) * c := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (b / c) * c = b := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hne
    grind
  · intro h
    have hinv : 0 < c⁻¹ := rat_inv_pos hc
    have hmul : 0 ≤ (b - a * c) * c⁻¹ := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (a * c) * c⁻¹ = a := by rw [Rat.mul_assoc, Rat.mul_inv_cancel c hne, Rat.mul_one]
    rw [Rat.div_def]
    grind

private theorem rat_div_lt_iff {a b c : Rat} (hc : 0 < c) : a / c < b ↔ a < b * c := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 < (b - a / c) * c := Rat.mul_pos (by grind) hc
    have hcan : (a / c) * c = a := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hne
    grind
  · intro h
    have hinv : 0 < c⁻¹ := rat_inv_pos hc
    have hmul : 0 < (b * c - a) * c⁻¹ := Rat.mul_pos (by grind) hinv
    have hcan : (b * c) * c⁻¹ = b := by rw [Rat.mul_assoc, Rat.mul_inv_cancel c hne, Rat.mul_one]
    rw [Rat.div_def]
    grind

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 < (b / c - a) * c := Rat.mul_pos (by grind) hc
    have hcan : (b / c) * c = b := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hne
    grind
  · intro h
    have hinv : 0 < c⁻¹ := rat_inv_pos hc
    have hmul : 0 < (b - a * c) * c⁻¹ := Rat.mul_pos (by grind) hinv
    have hcan : (a * c) * c⁻¹ = a := by rw [Rat.mul_assoc, Rat.mul_inv_cancel c hne, Rat.mul_one]
    rw [Rat.div_def]
    grind

private theorem sumFin_swap : {m n : Nat} → (f : Fin m → Fin n → Rat) →
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j))
  | 0, _, _ => by
      simp only [sumFin]
      symm
      exact sumFin_const_zero
  | m + 1, n, f => by
      simp only [sumFin]
      rw [sumFin_swap (m := m) (n := n) (fun i j => f i.succ j)]
      rw [← sumFin_add]

private theorem sumFin_ite_eq : {n : Nat} → (k : Fin n) → (v : Rat) →
    sumFin (fun a : Fin n => if k = a then v else 0) = v
  | 0, k, _ => Fin.elim0 k
  | n + 1, k, v => by
      cases k using Fin.cases with
      | zero =>
          simp only [sumFin, ite_true]
          have hrest : sumFin (fun i : Fin n => if (0 : Fin (n + 1)) = i.succ then v else 0) = 0 := by
            rw [sumFin_congr (g := fun _ => (0 : Rat))]
            · exact sumFin_const_zero
            · intro i
              have hne : (0 : Fin (n + 1)) ≠ i.succ := Fin.succ_ne_zero i |>.symm
              simp [hne]
          rw [hrest]; grind
      | succ k' =>
          simp only [sumFin]
          have hne0 : k'.succ ≠ (0 : Fin (n + 1)) := Fin.succ_ne_zero k'
          simp only [hne0, ite_false]
          have hcongr : sumFin (fun i : Fin n => if k'.succ = i.succ then v else 0) =
              sumFin (fun i : Fin n => if k' = i then v else 0) :=
            sumFin_congr (fun i => by
              by_cases h : k' = i
              · subst h; simp
              · have h' : k'.succ ≠ i.succ := fun heq => h (Fin.succ_inj.mp heq)
                simp [h, h'])
          rw [hcongr, sumFin_ite_eq k' v]
          grind

private theorem sumFin_eq_sum_atomSum {n : Nat} (obs_t : Fin n → Fin n) (f : Fin n → Rat) :
    sumFin f = sumFin (fun a : Fin n => atomSum obs_t a f) := by
  unfold atomSum
  rw [sumFin_swap]
  exact sumFin_congr (fun ω => (sumFin_ite_eq (obs_t ω) (f ω)).symm)

private theorem sumFin_const_rat : {n : Nat} → (c : Rat) →
    sumFin (fun (_ : Fin n) => c) = (n : Rat) * c
  | 0, _ => by simp [sumFin]
  | n + 1, c => by
      simp only [sumFin, sumFin_const_rat (n := n) c]
      have hcast : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
        simp [Rat.natCast_add]
      rw [hcast]; grind

private theorem sumFin_lt_sumFin : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i ≤ g i) → (∃ i₀ : Fin n, f i₀ < g i₀) → sumFin f < sumFin g
  | 0, _, _, _, ⟨i₀, _⟩ => Fin.elim0 i₀
  | n + 1, f, g, hle, ⟨i₀, hlt⟩ => by
      cases i₀ using Fin.cases with
      | zero =>
          simp only [sumFin]
          have hrest := sumFin_le_sumFin (fun i => hle i.succ)
          grind
      | succ j =>
          simp only [sumFin]
          have h0 := hle 0
          have hrest := sumFin_lt_sumFin (fun i => hle i.succ) ⟨j, hlt⟩
          grind

private theorem allFin_iff : {M : Nat} → (P : Fin M → Bool) →
    (allFin P = true ↔ ∀ i : Fin M, P i = true)
  | 0, _ => by simp [allFin]
  | M + 1, P => by
      simp only [allFin, Bool.and_eq_true, allFin_iff (M := M)]
      constructor
      · intro ⟨h0, hr⟩ i
        cases i using Fin.cases with
        | zero => exact h0
        | succ j => exact hr j
      · intro h
        exact ⟨h 0, fun j => h j.succ⟩

private theorem anyFin_iff : {M : Nat} → (P : Fin M → Bool) →
    (anyFin P = true ↔ ∃ i : Fin M, P i = true)
  | 0, _ => by simp [anyFin]
  | M + 1, P => by
      simp only [anyFin, Bool.or_eq_true, anyFin_iff (M := M)]
      constructor
      · intro h
        rcases h with h0 | ⟨j, hj⟩
        · exact ⟨0, h0⟩
        · exact ⟨j.succ, hj⟩
      · intro ⟨i, hi⟩
        cases i using Fin.cases with
        | zero => exact Or.inl hi
        | succ j => exact Or.inr ⟨j, hi⟩

private theorem le_maxFinRat : {J : Nat} → (f : Fin (J + 1) → Rat) →
    ∀ j : Fin (J + 1), f j ≤ maxFinRat f
  | 0, f, j => by
      have hj : j = 0 := Fin.ext (by omega)
      subst hj; simp [maxFinRat]
  | J + 1, f, j => by
      simp only [maxFinRat]
      cases j using Fin.cases with
      | zero =>
          unfold rmax; split <;> grind
      | succ j' =>
          have ih := le_maxFinRat (J := J) (fun i => f i.succ) j'
          unfold rmax; split <;> grind

/-! ### Group 1: `U5.1` Proofs -/

private theorem atomSum_measurable_le {n : Nat} {obs_t : Fin n → Fin n}
    {f g : Fin n → Rat} {B : Fin n → Bool}
    (hB : ∀ ω₁ ω₂ : Fin n, obs_t ω₁ = obs_t ω₂ → B ω₁ = B ω₂)
    (hle : ∀ a : Fin n, atomSum obs_t a f ≤ atomSum obs_t a g) :
    sumFin (fun ω => if B ω then f ω else 0) ≤ sumFin (fun ω => if B ω then g ω else 0) := by
  rw [sumFin_eq_sum_atomSum obs_t (fun ω => if B ω then f ω else 0),
      sumFin_eq_sum_atomSum obs_t (fun ω => if B ω then g ω else 0)]
  apply sumFin_le_sumFin
  intro a
  by_cases hex : anyFin (fun ω : Fin n => decide (obs_t ω = a)) = true
  · obtain ⟨ω₀, hω₀⟩ := (anyFin_iff _).mp hex
    have hobs0 : obs_t ω₀ = a := of_decide_eq_true hω₀
    cases hB0 : B ω₀
    · have hl : atomSum obs_t a (fun ω => if B ω then f ω else 0) = 0 := by
        unfold atomSum
        rw [sumFin_congr (g := fun _ => (0 : Rat))]
        · exact sumFin_const_zero
        · intro ω
          by_cases h : obs_t ω = a
          · have hbw : B ω = false := by rw [hB ω ω₀ (h.trans hobs0.symm), hB0]
            simp [h, hbw]
          · simp [h]
      have hr : atomSum obs_t a (fun ω => if B ω then g ω else 0) = 0 := by
        unfold atomSum
        rw [sumFin_congr (g := fun _ => (0 : Rat))]
        · exact sumFin_const_zero
        · intro ω
          by_cases h : obs_t ω = a
          · have hbw : B ω = false := by rw [hB ω ω₀ (h.trans hobs0.symm), hB0]
            simp [h, hbw]
          · simp [h]
      rw [hl, hr]; grind
    · have hl : atomSum obs_t a (fun ω => if B ω then f ω else 0) = atomSum obs_t a f := by
        unfold atomSum
        apply sumFin_congr; intro ω
        by_cases h : obs_t ω = a
        · have hbw : B ω = true := by rw [hB ω ω₀ (h.trans hobs0.symm), hB0]
          simp [h, hbw]
        · simp [h]
      have hr : atomSum obs_t a (fun ω => if B ω then g ω else 0) = atomSum obs_t a g := by
        unfold atomSum
        apply sumFin_congr; intro ω
        by_cases h : obs_t ω = a
        · have hbw : B ω = true := by rw [hB ω ω₀ (h.trans hobs0.symm), hB0]
          simp [h, hbw]
        · simp [h]
      rw [hl, hr]
      exact hle a
  · have hnone : ∀ ω : Fin n, obs_t ω ≠ a := by
      intro ω h
      apply hex
      exact (anyFin_iff _).mpr ⟨ω, decide_eq_true h⟩
    have hl : atomSum obs_t a (fun ω => if B ω then f ω else 0) = 0 := by
      unfold atomSum
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun ω => by simp [hnone ω])]
      exact sumFin_const_zero
    have hr : atomSum obs_t a (fun ω => if B ω then g ω else 0) = 0 := by
      unfold atomSum
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun ω => by simp [hnone ω])]
      exact sumFin_const_zero
    rw [hl, hr]; grind

theorem u5_1_supermartingale_expect_le {n : Nat} {obs : Nat → Fin n → Fin n}
    {p : Fin n → Rat} {E : Nat → Fin n → Rat} {T : Nat}
    (hsm : IsSupermartingale obs p E T) :
    ∀ t ≤ T, expect p (E t) ≤ expect p (E 0) := by
  intro t ht
  induction t with
  | zero => grind
  | succ t ih =>
      have hstep : expect p (E (t + 1)) ≤ expect p (E t) := by
        unfold expect
        rw [sumFin_eq_sum_atomSum (obs t) (fun ω => p ω * E (t + 1) ω),
            sumFin_eq_sum_atomSum (obs t) (fun ω => p ω * E t ω)]
        exact sumFin_le_sumFin (fun a => hsm.drift_le t (by omega) a)
      have hprev := ih (by omega)
      grind

private theorem refining_le {n : Nat} {obs : Nat → Fin n → Fin n} {T : Nat}
    (href : IsRefining obs T) :
    ∀ {s t : Nat}, s ≤ t → t ≤ T → ∀ ω₁ ω₂ : Fin n, obs t ω₁ = obs t ω₂ → obs s ω₁ = obs s ω₂ := by
  intro s t hst ht
  induction t with
  | zero =>
      have hs : s = 0 := by omega
      subst hs; intro _ _ h; exact h
  | succ t ih =>
      intro ω₁ ω₂ h
      by_cases hseq : s = t + 1
      · subst hseq; exact h
      · have hprev : obs t ω₁ = obs t ω₂ := href t (by omega) ω₁ ω₂ h
        exact ih (by omega) (by omega) ω₁ ω₂ hprev

private theorem hitsBy_measurable {n : Nat} {obs : Nat → Fin n → Fin n}
    {E : Nat → Fin n → Rat} {T : Nat} (c : Rat)
    (href : IsRefining obs T) (had : IsAdapted obs E T) :
    ∀ t ≤ T, ∀ ω₁ ω₂ : Fin n, obs t ω₁ = obs t ω₂ → hitsBy E c t ω₁ = hitsBy E c t ω₂ := by
  intro t ht
  induction t with
  | zero =>
      intro ω₁ ω₂ h
      simp only [hitsBy, had 0 (by omega) ω₁ ω₂ h]
  | succ t ih =>
      intro ω₁ ω₂ h
      have hprev : obs t ω₁ = obs t ω₂ := href t (by omega) ω₁ ω₂ h
      simp only [hitsBy, ih (by omega) ω₁ ω₂ hprev, had (t + 1) ht ω₁ ω₂ h]

private theorem stoppedAt_eq_of_not_hit {n : Nat} (E : Nat → Fin n → Rat) (c : Rat) :
    ∀ t ω, hitsBy E c t ω = false → stoppedAt E c t ω = E t ω
  | 0, _, _ => rfl
  | t + 1, ω, h => by
      simp only [hitsBy, Bool.or_eq_false_iff] at h
      simp only [stoppedAt, h.1, Bool.false_eq_true, ↓reduceIte]

private theorem stoppedAt_ge_of_hit {n : Nat} (E : Nat → Fin n → Rat) (c : Rat) :
    ∀ t ω, hitsBy E c t ω = true → c ≤ stoppedAt E c t ω
  | 0, ω, h => by
      simp only [hitsBy] at h
      exact of_decide_eq_true h
  | t + 1, ω, h => by
      simp only [hitsBy, Bool.or_eq_true] at h
      simp only [stoppedAt]
      cases hprev : hitsBy E c t ω
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rcases h with h1 | h2
        · rw [hprev] at h1; contradiction
        · exact of_decide_eq_true h2
      · simp only [↓reduceIte]
        exact stoppedAt_ge_of_hit E c t ω hprev

private theorem stoppedAt_nonneg {n : Nat} {E : Nat → Fin n → Rat} {T : Nat} (c : Rat)
    (hnn : ∀ t ≤ T, ∀ ω : Fin n, 0 ≤ E t ω) :
    ∀ t ≤ T, ∀ ω : Fin n, 0 ≤ stoppedAt E c t ω
  | 0, ht, ω => hnn 0 ht ω
  | t + 1, ht, ω => by
      simp only [stoppedAt]
      split
      · exact stoppedAt_nonneg c hnn t (by omega) ω
      · exact hnn (t + 1) ht ω

theorem u5_1_ville_anytime_valid {n : Nat} {obs : Nat → Fin n → Fin n}
    {p : Fin n → Rat} {E : Nat → Fin n → Rat} {T : Nat} {α : Rat}
    (hp : IsProbDist p) (href : IsRefining obs T)
    (hsm : IsSupermartingale obs p E T)
    (hE0 : expect p (E 0) ≤ 1) (hα : 0 < α) :
    probEvent p (hitsBy E (1 / α) T) ≤ α := by
  let c : Rat := 1 / α
  have hc : 0 < c := by
    have h1 : (0 : Rat) < 1 := by decide
    exact (rat_lt_div_iff hα).mpr (by grind)
  -- Step 1: Stopped process expectation is non-increasing up to T
  have hstop_le : ∀ t ≤ T, expect p (stoppedAt E c t) ≤ expect p (E 0) := by
    intro t ht
    induction t with
    | zero => exact Rat.le_refl
    | succ t ih =>
        have hstep : expect p (stoppedAt E c (t + 1)) ≤ expect p (stoppedAt E c t) := by
          -- Split each ω into {hitsBy t = true} (zero increment) vs {hitsBy t = false} (E(t+1) - E(t))
          have hmeas : ∀ ω₁ ω₂ : Fin n, obs t ω₁ = obs t ω₂ →
              (!hitsBy E c t ω₁) = (!hitsBy E c t ω₂) := by
            intro ω₁ ω₂ h
            rw [hitsBy_measurable c href hsm.adapted t (by omega) ω₁ ω₂ h]
          have hcont : sumFin (fun ω => if (!hitsBy E c t ω) then p ω * E (t + 1) ω else 0) ≤
              sumFin (fun ω => if (!hitsBy E c t ω) then p ω * E t ω else 0) :=
            atomSum_measurable_le hmeas (fun a => hsm.drift_le t (by omega) a)
          have hdiff : expect p (stoppedAt E c (t + 1)) - expect p (stoppedAt E c t) =
              sumFin (fun ω => if (!hitsBy E c t ω) then p ω * E (t + 1) ω else 0) -
              sumFin (fun ω => if (!hitsBy E c t ω) then p ω * E t ω else 0) := by
            unfold expect
            rw [← sumFin_sub, ← sumFin_sub]
            apply sumFin_congr; intro ω
            cases hh : hitsBy E c t ω
            · have hst := stoppedAt_eq_of_not_hit E c t ω hh
              simp only [stoppedAt, hh, Bool.false_eq_true, ↓reduceIte, Bool.not_false, hst]
            · simp only [stoppedAt, hh, ↓reduceIte, Bool.not_true, Bool.false_eq_true]
              grind
          grind
        have hprev := ih (by omega)
        grind
  -- Step 2: Markov bound on stoppedAt E c T
  have hmarkov : c * probEvent p (hitsBy E c T) ≤ expect p (stoppedAt E c T) := by
    unfold probEvent expect
    rw [← sumFin_mul_left]
    apply sumFin_le_sumFin; intro ω
    cases hh : hitsBy E c T ω
    · simp only [Bool.false_eq_true, ↓reduceIte, Rat.mul_zero]
      exact Rat.mul_nonneg (hp.nonneg ω) (stoppedAt_nonneg c hsm.nonneg T (Nat.le_refl T) ω)
    · simp only [↓reduceIte]
      have hge := stoppedAt_ge_of_hit E c T ω hh
      have hmul : 0 ≤ p ω * (stoppedAt E c T ω - c) := Rat.mul_nonneg (hp.nonneg ω) (by grind)
      grind
  have hle1 : c * probEvent p (hitsBy E c T) ≤ 1 := by
    have hT := hstop_le T (Nat.le_refl T)
    grind
  have hαne : α ≠ 0 := by grind
  have hmulα : (c * probEvent p (hitsBy E c T)) * α ≤ 1 * α := by
    have hdiff : 0 ≤ (1 - c * probEvent p (hitsBy E c T)) * α :=
      Rat.mul_nonneg (by grind) (by grind)
    grind
  have hcα : c * α = 1 := by
    show (1 / α) * α = 1
    rw [Rat.mul_comm]; exact rat_mul_div_cancel hαne
  have hlhs : (c * probEvent p (hitsBy E c T)) * α = probEvent p (hitsBy E c T) := by
    calc (c * probEvent p (hitsBy E c T)) * α
        = (c * α) * probEvent p (hitsBy E c T) := by grind
      _ = 1 * probEvent p (hitsBy E c T) := by rw [hcα]
      _ = probEvent p (hitsBy E c T) := by grind
  grind

theorem u5_1_convex_e_merge_ville {m n : Nat} {obs : Nat → Fin n → Fin n}
    {p : Fin n → Rat} {w : Fin m → Rat} {E : Fin m → Nat → Fin n → Rat} {T : Nat} {α : Rat}
    (hp : IsProbDist p) (hw : IsProbDist w) (href : IsRefining obs T)
    (hsm : ∀ i : Fin m, IsSupermartingale obs p (E i) T)
    (hE0 : ∀ i : Fin m, expect p (E i 0) ≤ 1) (hα : 0 < α) :
    IsSupermartingale obs p (convexMerge w E) T ∧
    expect p (convexMerge w E 0) ≤ 1 ∧
    probEvent p (hitsBy (convexMerge w E) (1 / α) T) ≤ α := by
  have hmerge_sm : IsSupermartingale obs p (convexMerge w E) T :=
    { nonneg := fun t ht ω =>
        sumFin_nonneg (fun i => Rat.mul_nonneg (hw.nonneg i) ((hsm i).nonneg t ht ω))
      adapted := fun t ht ω₁ ω₂ h =>
        sumFin_congr (fun i => by rw [(hsm i).adapted t ht ω₁ ω₂ h])
      drift_le := fun t ht a => by
        unfold atomSum convexMerge
        have hl : sumFin (fun ω => if obs t ω = a then p ω * sumFin (fun i => w i * E i (t + 1) ω) else 0) =
            sumFin (fun i => w i * atomSum (obs t) a (fun ω => p ω * E i (t + 1) ω)) := by
          have h1 : sumFin (fun ω => if obs t ω = a then p ω * sumFin (fun i => w i * E i (t + 1) ω) else 0) =
              sumFin (fun ω => sumFin (fun i => w i * (if obs t ω = a then p ω * E i (t + 1) ω else 0))) := by
            apply sumFin_congr; intro ω
            by_cases h : obs t ω = a
            · simp only [h, ↓reduceIte]
              rw [← sumFin_mul_left (p ω)]
              exact sumFin_congr (fun i => by grind)
            · simp only [h, ↓reduceIte]
              symm
              rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by grind)]
              exact sumFin_const_zero
          rw [h1, sumFin_swap]
          exact sumFin_congr (fun i => by unfold atomSum; rw [sumFin_mul_left])
        have hr : sumFin (fun ω => if obs t ω = a then p ω * sumFin (fun i => w i * E i t ω) else 0) =
            sumFin (fun i => w i * atomSum (obs t) a (fun ω => p ω * E i t ω)) := by
          have h1 : sumFin (fun ω => if obs t ω = a then p ω * sumFin (fun i => w i * E i t ω) else 0) =
              sumFin (fun ω => sumFin (fun i => w i * (if obs t ω = a then p ω * E i t ω else 0))) := by
            apply sumFin_congr; intro ω
            by_cases h : obs t ω = a
            · simp only [h, ↓reduceIte]
              rw [← sumFin_mul_left (p ω)]
              exact sumFin_congr (fun i => by grind)
            · simp only [h, ↓reduceIte]
              symm
              rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by grind)]
              exact sumFin_const_zero
          rw [h1, sumFin_swap]
          exact sumFin_congr (fun i => by unfold atomSum; rw [sumFin_mul_left])
        rw [hl, hr]
        apply sumFin_le_sumFin; intro i
        have hd := (hsm i).drift_le t ht a
        have hmul : 0 ≤ w i * (atomSum (obs t) a (fun ω => p ω * E i t ω) -
            atomSum (obs t) a (fun ω => p ω * E i (t + 1) ω)) :=
          Rat.mul_nonneg (hw.nonneg i) (by grind)
        grind }
  have hmerge_E0 : expect p (convexMerge w E 0) ≤ 1 := by
    unfold expect convexMerge
    have h1 : sumFin (fun ω => p ω * sumFin (fun i => w i * E i 0 ω)) =
        sumFin (fun i => w i * expect p (E i 0)) := by
      have h2 : sumFin (fun ω => p ω * sumFin (fun i => w i * E i 0 ω)) =
          sumFin (fun ω => sumFin (fun i => w i * (p ω * E i 0 ω))) := by
        apply sumFin_congr; intro ω
        rw [← sumFin_mul_left (p ω)]
        exact sumFin_congr (fun i => by grind)
      rw [h2, sumFin_swap]
      exact sumFin_congr (fun i => by unfold expect; rw [sumFin_mul_left])
    rw [h1, ← hw.sum_eq_one]
    apply sumFin_le_sumFin; intro i
    have hmul : 0 ≤ w i * (1 - expect p (E i 0)) := Rat.mul_nonneg (hw.nonneg i) (by grind)
    grind
  exact ⟨hmerge_sm, hmerge_E0, u5_1_ville_anytime_valid hp href hmerge_sm hmerge_E0 hα⟩

theorem u5_1_supermartingale_nonvacuous_witness :
    ∃ (obs : Nat → Fin 4 → Fin 4) (p : Fin 4 → Rat) (E : Nat → Fin 4 → Rat),
      IsProbDist p ∧ IsRefining obs 2 ∧ IsSupermartingale obs p E 2 ∧
      expect p (E 0) = 1 := by
  let obs : Nat → Fin 4 → Fin 4
    | 0, _ => 0
    | 1, ω => match ω.val with | 0 | 1 => 0 | _ => 2
    | _, ω => ω
  let p : Fin 4 → Rat := fun _ => 1 / 4
  let E : Nat → Fin 4 → Rat
    | 0, _ => 1
    | 1, ω => match ω.val with | 0 | 1 => 3 / 2 | _ => 1 / 2
    | _, ω => match ω.val with
        | 0 => 9 / 4
        | 1 => 3 / 4
        | 2 => 3 / 4
        | _ => 1 / 4
  refine ⟨obs, p, E, ?_, ?_, ?_, ?_⟩
  · exact ⟨fun _ => by grind, by change (1 / 4 : Rat) + (1 / 4 + (1 / 4 + (1 / 4 + 0))) = 1; grind⟩
  · intro t ht ω₁ ω₂ h
    match t, ht with
    | 0, _ => rfl
    | 1, _ =>
        change ω₁ = ω₂ at h
        subst h; rfl
  · refine ⟨?_, ?_, ?_⟩
    · intro t ht ω
      match t, ht with
      | 0, _ => change (0 : Rat) ≤ 1; grind
      | 1, _ =>
          match ω with
          | ⟨0, _⟩ | ⟨1, _⟩ => change (0 : Rat) ≤ 3 / 2; grind
          | ⟨2, _⟩ | ⟨3, _⟩ => change (0 : Rat) ≤ 1 / 2; grind
      | 2, _ =>
          match ω with
          | ⟨0, _⟩ => change (0 : Rat) ≤ 9 / 4; grind
          | ⟨1, _⟩ | ⟨2, _⟩ => change (0 : Rat) ≤ 3 / 4; grind
          | ⟨3, _⟩ => change (0 : Rat) ≤ 1 / 4; grind
    · intro t ht ω₁ ω₂ h
      match t, ht with
      | 0, _ => rfl
      | 1, _ =>
          match ω₁, ω₂ with
          | ⟨0, _⟩, ⟨0, _⟩ | ⟨0, _⟩, ⟨1, _⟩ | ⟨1, _⟩, ⟨0, _⟩ | ⟨1, _⟩, ⟨1, _⟩ => rfl
          | ⟨2, _⟩, ⟨2, _⟩ | ⟨2, _⟩, ⟨3, _⟩ | ⟨3, _⟩, ⟨2, _⟩ | ⟨3, _⟩, ⟨3, _⟩ => rfl
          | ⟨0, _⟩, ⟨2, _⟩ | ⟨0, _⟩, ⟨3, _⟩ | ⟨1, _⟩, ⟨2, _⟩ | ⟨1, _⟩, ⟨3, _⟩ =>
              change (0 : Fin 4) = 2 at h
              exact absurd (congrArg Fin.val h) (by decide)
          | ⟨2, _⟩, ⟨0, _⟩ | ⟨2, _⟩, ⟨1, _⟩ | ⟨3, _⟩, ⟨0, _⟩ | ⟨3, _⟩, ⟨1, _⟩ =>
              change (2 : Fin 4) = 0 at h
              exact absurd (congrArg Fin.val h) (by decide)
      | 2, _ =>
          change ω₁ = ω₂ at h
          subst h; rfl
    · intro t ht a
      match t, ht with
      | 0, _ =>
          match a with
          | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
              simp only [atomSum, sumFin, obs, p, E, Fin.ext_iff, Fin.val_zero, Fin.val_succ]
              grind
      | 1, _ =>
          match a with
          | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
              simp only [atomSum, sumFin, obs, p, E, Fin.ext_iff, Fin.val_zero, Fin.val_succ]
              grind
  · simp only [expect, sumFin, p, E]; grind

theorem u5_1_r11_markov_onestep_breakdown :
    (∀ ρ lam : Rat, (1 / 2 : Rat) < ρ → ρ ≤ 1 → 0 < lam → lam < 1 →
      markovOneStepCondExp ρ lam = 1 + lam * (2 * ρ - 1) ∧
      1 < markovOneStepCondExp ρ lam) ∧
    (∀ lam : Rat, markovOneStepCondExp (1 / 2) lam = 1) ∧
    (markovOneStepCondExp (3 / 5) (1 / 2) = 11 / 10 ∧
      rpow (1 + (1 / 2 : Rat)) 3 * rpow (1 - (1 / 2 : Rat)) 2 = 27 / 32 ∧
      (27 / 32 : Rat) < 1) ∧
    (rpow (1 + (1 / 5 : Rat)) 3 * rpow (1 - (1 / 5 : Rat)) 2 = 3456 / 3125 ∧
      (1 : Rat) < 3456 / 3125) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro ρ lam hρ _ hlam _
    have heq : markovOneStepCondExp ρ lam = 1 + lam * (2 * ρ - 1) := by
      unfold markovOneStepCondExp; grind
    have hpos : 0 < lam * (2 * ρ - 1) := Rat.mul_pos hlam (by grind)
    exact ⟨heq, by grind⟩
  · intro lam; unfold markovOneStepCondExp; grind
  · exact ⟨by unfold markovOneStepCondExp; grind, by simp [rpow]; grind, by grind⟩
  · exact ⟨by simp [rpow]; grind, by grind⟩

theorem u5_1_bounded_betting_and_beta_mixture_floor :
    (∀ (e : Nat → Rat) (M : Rat) (k : Nat), 0 ≤ M →
      (∀ s < k, 0 ≤ e s ∧ e s ≤ M) → eProd e k ≤ rpow M k) ∧
    (∀ (e : Nat → Rat) (k : Nat),
      (∀ s < k, 0 ≤ e s ∧ e s ≤ 2) → eProd e k ≤ rpow 2 k) ∧
    (∀ k : Nat, k ≤ 7 → betaMixMax k < 20) ∧
    (betaMixMax 8 = 256 / 9 ∧ (20 : Rat) < betaMixMax 8) ∧
    (∀ k : Nat, 8 ≤ k → (20 : Rat) ≤ betaMixMax k) := by
  have hprod : ∀ (e : Nat → Rat) (M : Rat) (k : Nat), 0 ≤ M →
      (∀ s < k, 0 ≤ e s ∧ e s ≤ M) → eProd e k ≤ rpow M k := by
    intro e M k hM he
    induction k with
    | zero => simp [eProd, rpow]
    | succ k ih =>
        have hprev := ih (fun s hs => he s (by omega))
        have hprev_nn : 0 ≤ eProd e k := by
          clear ih hprev
          induction k with
          | zero => simp [eProd]; decide
          | succ j ihj =>
              exact Rat.mul_nonneg (ihj (fun s hs => he s (by omega))) (he j (by omega)).1
        have hk := he k (by omega)
        have hMk : 0 ≤ rpow M k := rpow_nonneg hM k
        simp only [eProd, rpow]
        have h1 : eProd e k * e k ≤ eProd e k * M := by
          have hd : 0 ≤ eProd e k * (M - e k) := Rat.mul_nonneg hprev_nn (by grind)
          grind
        have h2 : eProd e k * M ≤ rpow M k * M := by
          have hd : 0 ≤ (rpow M k - eProd e k) * M := Rat.mul_nonneg (by grind) hM
          grind
        grind
  have hbeta_mono' : ∀ k : Nat, 1 ≤ k → betaMixMax k ≤ betaMixMax (k + 1) := by
    intro k hk
    unfold betaMixMax
    have hd1 : (0 : Rat) < (k : Rat) + 1 := by
      have : (0 : Rat) ≤ (k : Rat) := Rat.natCast_nonneg; grind
    have hd2 : (0 : Rat) < ((k + 1 : Nat) : Rat) + 1 := by
      have : (0 : Rat) ≤ ((k + 1 : Nat) : Rat) := Rat.natCast_nonneg; grind
    rw [rat_div_le_iff hd1]
    have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by simp [Rat.natCast_add]
    have hk_ge1 : (1 : Rat) ≤ (k : Rat) := Rat.natCast_le_natCast.mpr hk
    have hpow_nn : (0 : Rat) ≤ rpow 2 k := rpow_nonneg (by grind) k
    have hcross : rpow 2 k * (((k + 1 : Nat) : Rat) + 1) ≤
        (2 * rpow 2 k) * ((k : Rat) + 1) := by
      rw [hcast]
      have hd : 0 ≤ rpow 2 k * ((k : Rat) - 1) := Rat.mul_nonneg hpow_nn (by grind)
      grind
    have hgoal : rpow 2 k ≤ (2 * rpow 2 k / (((k + 1 : Nat) : Rat) + 1)) * ((k : Rat) + 1) := by
      have h2 := (rat_le_div_iff hd2).mpr hcross
      have hmul_div : (2 * rpow 2 k * ((k : Rat) + 1)) / (((k + 1 : Nat) : Rat) + 1) =
          (2 * rpow 2 k / (((k + 1 : Nat) : Rat) + 1)) * ((k : Rat) + 1) := by
        rw [Rat.div_def, Rat.div_def]; grind
      rw [← hmul_div]
      exact h2
    simpa [rpow] using hgoal
  refine ⟨hprod, fun e k he => hprod e 2 k (by grind) he, ?_,
    ⟨by unfold betaMixMax; simp [rpow]; grind, by unfold betaMixMax; simp [rpow]; grind⟩, ?_⟩
  · intro k hk
    match k with
    | 0 => unfold betaMixMax; simp [rpow]; grind
    | 1 => unfold betaMixMax; simp [rpow]; grind
    | 2 => unfold betaMixMax; simp [rpow]; grind
    | 3 => unfold betaMixMax; simp [rpow]; grind
    | 4 => unfold betaMixMax; simp [rpow]; grind
    | 5 => unfold betaMixMax; simp [rpow]; grind
    | 6 => unfold betaMixMax; simp [rpow]; grind
    | 7 => unfold betaMixMax; simp [rpow]; grind
    | k + 8 => omega
  · intro k hk
    obtain ⟨d, rfl⟩ : ∃ d, k = 8 + d := ⟨k - 8, by omega⟩
    induction d with
    | zero => unfold betaMixMax; simp [rpow]; grind
    | succ d ih =>
        have hstep := hbeta_mono' (8 + d) (by omega)
        have heq : 8 + (d + 1) = (8 + d) + 1 := by omega
        rw [heq]; grind

theorem u5_1_unbeatable_majority_stopping :
    (∀ a k : Nat, (k : Rat) / 2 < (a : Rat) → (k : Rat) - (a : Rat) < (a : Rat)) ∧
    (∀ a a_final b_final k : Nat,
      2 * a > k → a ≤ a_final → a_final + b_final ≤ k → b_final < a_final) ∧
    (2 * 5 > 8 ∧ ∀ a_final b_final : Nat,
      5 ≤ a_final → a_final + b_final ≤ 8 → b_final < a_final) := by
  refine ⟨?_, ?_, ?_⟩
  · intro a k h
    have h2 : (0 : Rat) < 2 := by decide
    have hmul := (rat_div_lt_iff h2).mp h
    grind
  · intro a a_final b_final k h1 h2 h3; omega
  · exact ⟨by decide, fun _ _ h1 h2 => by omega⟩

/-! ### Group 2: `U5.2(1)` Pure-`Init` Proofs -/

theorem u5_2_berger_iut_superuniform {J n : Nat} {p : Fin n → Rat}
    {pvals : Fin (J + 1) → Fin n → Rat} {α : Rat}
    (hp : IsProbDist p)
    (hnull : ∃ j : Fin (J + 1), probEvent p (fun ω => decide (pvals j ω ≤ α)) ≤ α) :
    probEvent p (fun ω => decide (maxFinRat (fun j => pvals j ω) ≤ α)) ≤ α := by
  obtain ⟨j₀, hj₀⟩ := hnull
  have hmono : probEvent p (fun ω => decide (maxFinRat (fun j => pvals j ω) ≤ α)) ≤
      probEvent p (fun ω => decide (pvals j₀ ω ≤ α)) := by
    apply probEvent_mono hp
    intro ω hmax
    have h1 : maxFinRat (fun j => pvals j ω) ≤ α := of_decide_eq_true hmax
    have h2 : pvals j₀ ω ≤ maxFinRat (fun j => pvals j ω) := le_maxFinRat (fun j => pvals j ω) j₀
    exact decide_eq_true (by grind)
  grind

private theorem exists_min_fin_true : {M : Nat} → (P : Fin M → Bool) →
    (∃ j : Fin M, P j = true) →
    ∃ jStar : Fin M, P jStar = true ∧ ∀ j : Fin M, P j = true → jStar.val ≤ j.val
  | 0, _, ⟨j, _⟩ => Fin.elim0 j
  | M + 1, P, hex => by
      cases h0 : P 0
      · have hex' : ∃ j : Fin M, P j.succ = true := by
          obtain ⟨j, hj⟩ := hex
          cases j using Fin.cases with
          | zero => rw [h0] at hj; contradiction
          | succ j' => exact ⟨j', hj⟩
        obtain ⟨jStar, hjS, hmin⟩ := exists_min_fin_true (M := M) (fun i => P i.succ) hex'
        refine ⟨jStar.succ, hjS, ?_⟩
        intro j hj
        cases j using Fin.cases with
        | zero => rw [h0] at hj; contradiction
        | succ j' =>
            have := hmin j' hj
            simp only [Fin.val_succ]; omega
      · refine ⟨0, h0, fun j _ => Nat.zero_le _⟩

theorem u5_2_pareto_ltt_fst_exact_fwer {M n : Nat} {p : Fin n → Rat}
    {isNull : Fin M → Bool} {pval : Fin M → Fin n → Rat} {α : Rat}
    (hp : IsProbDist p) (hα : 0 ≤ α)
    (hsuper : ∀ j : Fin M, isNull j = true →
      probEvent p (fun ω => decide (pval j ω ≤ α)) ≤ α) :
    probEvent p (fstFwerEvent isNull pval α) ≤ α ∧
    (∀ sel : Fin n → Option (Fin M),
      (∀ ω j, sel ω = some j → fstRej pval α j ω = true) →
      probEvent p (selectorNullEvent isNull sel) ≤ α) := by
  have hfwer : probEvent p (fstFwerEvent isNull pval α) ≤ α := by
    by_cases hex : anyFin isNull = true
    · obtain ⟨jStar, hjNull, hjMin⟩ := exists_min_fin_true isNull ((anyFin_iff isNull).mp hex)
      have hsub : ∀ ω : Fin n, fstFwerEvent isNull pval α ω = true →
          decide (pval jStar ω ≤ α) = true := by
        intro ω hf
        obtain ⟨j, hj⟩ := (anyFin_iff _).mp hf
        simp only [Bool.and_eq_true] at hj
        have hle : jStar.val ≤ j.val := hjMin j hj.1
        have hall := (allFin_iff _).mp hj.2 jStar
        simp only [hle, ↓reduceIte] at hall
        exact hall
      have hmono := probEvent_mono hp hsub
      have hsup := hsuper jStar hjNull
      grind
    · have hzero : probEvent p (fstFwerEvent isNull pval α) = 0 := by
        unfold probEvent
        rw [sumFin_congr (g := fun _ => (0 : Rat))]
        · exact sumFin_const_zero
        · intro ω
          have hf : fstFwerEvent isNull pval α ω = false := by
            cases h' : fstFwerEvent isNull pval α ω
            · rfl
            · obtain ⟨j, hj⟩ := (anyFin_iff _).mp h'
              simp only [Bool.and_eq_true] at hj
              exact absurd ((anyFin_iff isNull).mpr ⟨j, hj.1⟩) hex
          simp [hf]
      rw [hzero]; exact hα
  refine ⟨hfwer, ?_⟩
  intro sel hsel
  have hsub : ∀ ω : Fin n, selectorNullEvent isNull sel ω = true →
      fstFwerEvent isNull pval α ω = true := by
    intro ω hs
    unfold selectorNullEvent at hs
    cases hω : sel ω with
    | none => rw [hω] at hs; contradiction
    | some j =>
        rw [hω] at hs
        have hrej := hsel ω j hω
        exact (anyFin_iff _).mpr ⟨j, by simp [hs, hrej]⟩
  have hmono := probEvent_mono hp hsub
  grind

theorem u5_2_unadjusted_fwer_inflation :
    (∀ α : Rat, unadjFwer α 1 = α) ∧
    (∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, unadjFwer α K < unadjFwer α (K + 1)) ∧
    (∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, 2 ≤ K → α < unadjFwer α K) ∧
    ((459 / 1000 : Rat) < unadjFwer (1 / 20) 12 ∧ unadjFwer (1 / 20) 12 < (460 / 1000 : Rat)) := by
  have h1 : ∀ α : Rat, unadjFwer α 1 = α := by
    intro α; unfold unadjFwer; simp [rpow]; grind
  have hstep : ∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, unadjFwer α K < unadjFwer α (K + 1) := by
    intro α h0 h1' K
    unfold unadjFwer
    have hpos : 0 < rpow (1 - α) K := rpow_pos (by grind) K
    have hdiff : 0 < α * rpow (1 - α) K := Rat.mul_pos h0 hpos
    simp only [rpow]; grind
  refine ⟨h1, hstep, ?_,
    ⟨by unfold unadjFwer; simp [rpow]; grind, by unfold unadjFwer; simp [rpow]; grind⟩⟩
  intro α h0 h1' K hK
  obtain ⟨d, rfl⟩ : ∃ d, K = 2 + d := ⟨K - 2, by omega⟩
  induction d with
  | zero =>
      have := hstep α h0 h1' 1
      rw [h1] at this
      exact this
  | succ d ih =>
      have := hstep α h0 h1' (2 + d)
      have heq : 2 + (d + 1) = (2 + d) + 1 := by omega
      rw [heq]; grind

/-! ### Group 3: `U7.1(1),(2)` Proofs -/

theorem u7_1_dinkelbach_equivalence {W : Nat} {R C : Fin W → Rat}
    (hC : ∀ w : Fin W, 0 < C w) :
    (∀ θ : Rat, (∃ w : Fin W, θ ≤ throughput R C w) ↔ (∃ w : Fin W, 0 ≤ R w - θ * C w)) ∧
    (∀ θ : Rat, (∃ w : Fin W, θ < throughput R C w) ↔ (∃ w : Fin W, 0 < R w - θ * C w)) ∧
    (∀ wStar : Fin W,
      (∀ w : Fin W, throughput R C w ≤ throughput R C wStar) ↔
      (∀ w : Fin W, R w - throughput R C wStar * C w ≤ 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro θ
    constructor
    · intro ⟨w, hw⟩; refine ⟨w, ?_⟩
      have := (rat_le_div_iff (hC w)).mp hw; grind
    · intro ⟨w, hw⟩; refine ⟨w, ?_⟩
      exact (rat_le_div_iff (hC w)).mpr (by grind)
  · intro θ
    constructor
    · intro ⟨w, hw⟩; refine ⟨w, ?_⟩
      have := (rat_lt_div_iff (hC w)).mp hw; grind
    · intro ⟨w, hw⟩; refine ⟨w, ?_⟩
      exact (rat_lt_div_iff (hC w)).mpr (by grind)
  · intro wStar
    constructor
    · intro h w
      have := (rat_div_le_iff (hC w)).mp (h w); grind
    · intro h w
      exact (rat_div_le_iff (hC w)).mpr (by have := h w; grind)

private theorem concave_diff_antitone {W : Nat} {g : Fin W → Rat} (hg : IsConcaveSeq g) :
    ∀ (i j : Nat) (hi : i + 1 < W) (hj : j + 1 < W), i ≤ j →
      g ⟨j + 1, hj⟩ - g ⟨j, by omega⟩ ≤ g ⟨i + 1, hi⟩ - g ⟨i, by omega⟩ := by
  intro i j hi hj hij
  obtain ⟨d, rfl⟩ : ∃ d, j = i + d := ⟨j - i, by omega⟩
  induction d with
  | zero => simp
  | succ d ih =>
      have hprev := ih (by omega) (by omega)
      have hstep := hg (i + d) (by omega)
      have h1 : i + (d + 1) + 1 = i + d + 2 := by omega
      have h2 : i + (d + 1) = i + d + 1 := by omega
      have heq1 : (⟨i + (d + 1) + 1, hj⟩ : Fin W) = ⟨i + d + 2, by omega⟩ := Fin.ext h1
      have heq2 : (⟨i + (d + 1), by omega⟩ : Fin W) = ⟨i + d + 1, by omega⟩ := Fin.ext h2
      rw [heq1, heq2]; grind

private theorem concave_noninc_from_step {W : Nat} {g : Fin W → Rat} (hg : IsConcaveSeq g)
    (k : Nat) (hk : k + 1 < W) (hstep : g ⟨k + 1, hk⟩ ≤ g ⟨k, by omega⟩) :
    ∀ (m : Nat) (hm : m < W), k ≤ m → g ⟨m, hm⟩ ≤ g ⟨k, by omega⟩ := by
  intro m hm hkm
  obtain ⟨d, rfl⟩ : ∃ d, m = k + d := ⟨m - k, by omega⟩
  induction d with
  | zero => simp
  | succ d ih =>
      have hprev := ih (by omega) (by omega)
      have hdiff := concave_diff_antitone hg k (k + d) hk (by omega) (by omega)
      have heq : (⟨k + (d + 1), hm⟩ : Fin W) = ⟨k + d + 1, by omega⟩ := Fin.ext (by simp; omega)
      rw [heq]; grind

private theorem concave_nondec_to_step {W : Nat} {g : Fin W → Rat} (hg : IsConcaveSeq g)
    (k : Nat) (hk : k + 1 < W) (hstep : g ⟨k, by omega⟩ ≤ g ⟨k + 1, hk⟩) :
    ∀ (m : Nat) (hm : m < W), m ≤ k → g ⟨m, hm⟩ ≤ g ⟨k, by omega⟩ := by
  intro m hm hmk
  obtain ⟨d, hd⟩ : ∃ d, k = m + d := ⟨k - m, by omega⟩
  induction d generalizing m with
  | zero =>
      have heq : (⟨m, hm⟩ : Fin W) = ⟨k, by omega⟩ := Fin.ext (by simp; omega)
      rw [heq]; grind
  | succ d ih =>
      have hnext := ih (m + 1) (by omega) (by omega) (by omega)
      have hdiff := concave_diff_antitone hg m k (by omega) hk (by omega)
      grind

private theorem concave_quasiconcave {W : Nat} {g : Fin W → Rat} (hg : IsConcaveSeq g)
    (w₁ w₂ w₃ : Fin W) (h12 : w₁.val ≤ w₂.val) (h23 : w₂.val ≤ w₃.val)
    (h1 : 0 ≤ g w₁) (h3 : 0 ≤ g w₃) : 0 ≤ g w₂ := by
  by_cases hlt : w₂.val + 1 < W
  · by_cases hstep : g ⟨w₂.val + 1, hlt⟩ ≤ g w₂
    · have := concave_noninc_from_step hg w₂.val hlt hstep w₃.val w₃.isLt h23
      have heq : (⟨w₃.val, w₃.isLt⟩ : Fin W) = w₃ := Fin.ext rfl
      have heq2 : (⟨w₂.val, by omega⟩ : Fin W) = w₂ := Fin.ext rfl
      rw [heq, heq2] at this; grind
    · have hstep' : g ⟨w₂.val, by omega⟩ ≤ g ⟨w₂.val + 1, hlt⟩ := by
        have heq2 : (⟨w₂.val, by omega⟩ : Fin W) = w₂ := Fin.ext rfl
        rw [heq2]; grind
      have := concave_nondec_to_step hg w₂.val hlt hstep' w₁.val w₁.isLt h12
      have heq : (⟨w₁.val, w₁.isLt⟩ : Fin W) = w₁ := Fin.ext rfl
      have heq2 : (⟨w₂.val, by omega⟩ : Fin W) = w₂ := Fin.ext rfl
      rw [heq, heq2] at this; grind
  · have heq : w₂ = w₃ := Fin.ext (by omega)
    rw [heq]; exact h3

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
      ∀ w : Fin W, throughput R C w ≤ throughput R C wStar) := by
  have hg_conc : ∀ θ : Rat, 0 ≤ θ → IsConcaveSeq (fun w => R w - θ * C w) := by
    intro θ hθ i hi
    have hR := hR_conc i hi
    have hC := hC_conv i hi
    have hmul : 0 ≤ θ * ((C ⟨i + 2, hi⟩ - C ⟨i + 1, by omega⟩) -
        (C ⟨i + 1, by omega⟩ - C ⟨i, by omega⟩)) := Rat.mul_nonneg hθ (by grind)
    grind
  have hθ_nn : ∀ w : Fin W, 0 ≤ throughput R C w := by
    intro w
    exact (rat_le_div_iff (hC_pos w)).mpr (by have := hR_nn w; grind)
  refine ⟨?_, ?_⟩
  · intro w₁ w₂ w₃ h12 h23
    let θ := rmin (throughput R C w₁) (throughput R C w₃)
    have hθ0 : 0 ≤ θ := by
      unfold θ rmin; split
      · exact hθ_nn w₁
      · exact hθ_nn w₃
    have h1 : 0 ≤ R w₁ - θ * C w₁ := by
      have hle : θ ≤ throughput R C w₁ := by unfold θ rmin; split <;> grind
      have := (rat_le_div_iff (hC_pos w₁)).mp hle; grind
    have h3 : 0 ≤ R w₃ - θ * C w₃ := by
      have hle : θ ≤ throughput R C w₃ := by unfold θ rmin; split <;> grind
      have := (rat_le_div_iff (hC_pos w₃)).mp hle; grind
    have h2 := concave_quasiconcave (hg_conc θ hθ0) w₁ w₂ w₃ h12 h23 h1 h3
    exact (rat_le_div_iff (hC_pos w₂)).mpr (by grind)
  · intro wStar hleft hright w
    by_cases hle : w.val ≤ wStar.val
    · -- Up to `wStar`, `throughput` is strictly increasing at each step using `ΔC > 0`
      obtain ⟨d, hd⟩ : ∃ d, wStar.val = w.val + d := ⟨wStar.val - w.val, by omega⟩
      have hinc : ∀ (j : Nat) (hj : j + 1 < W), j < wStar.val →
          throughput R C ⟨j, by omega⟩ < throughput R C ⟨j + 1, hj⟩ := by
        intro j hj hjl
        have hm := hleft j hj hjl
        have hdC : 0 < C ⟨j + 1, hj⟩ - C ⟨j, by omega⟩ := by
          have := hC_inc j hj; grind
        have hCj : 0 < C ⟨j, by omega⟩ := hC_pos ⟨j, by omega⟩
        have hCj1 : 0 < C ⟨j + 1, hj⟩ := hC_pos ⟨j + 1, hj⟩
        have h1 := (rat_lt_div_iff hdC).mp hm
        -- `Θ(j) * (C(j+1) - C(j)) < R(j+1) - R(j)` and `Θ(j) * C(j) = R(j)`
        have hcan : throughput R C ⟨j, by omega⟩ * C ⟨j, by omega⟩ = R ⟨j, by omega⟩ := by
          unfold throughput; rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
        have h2 : throughput R C ⟨j, by omega⟩ * C ⟨j + 1, hj⟩ < R ⟨j + 1, hj⟩ := by grind
        exact (rat_lt_div_iff hCj1).mpr h2
      have hwalk : ∀ (k : Nat) (hk : k < W), k ≤ wStar.val →
          throughput R C ⟨k, hk⟩ ≤ throughput R C wStar := by
        intro k hk hkw
        obtain ⟨d', hd'⟩ : ∃ d', wStar.val = k + d' := ⟨wStar.val - k, by omega⟩
        induction d' generalizing k with
        | zero =>
            have heq : (⟨k, hk⟩ : Fin W) = wStar := Fin.ext (by simp; omega)
            rw [heq]; grind
        | succ d' ih =>
            have h1 := hinc k (by omega) (by omega)
            have h2 := ih (k + 1) (by omega) (by omega) (by omega)
            grind
      have heq : (⟨w.val, w.isLt⟩ : Fin W) = w := Fin.ext rfl
      rw [← heq]
      exact hwalk w.val w.isLt hle
    · -- Past `wStar`, `g_{Θ(wStar)}` is concave with `g(wStar+1) ≤ g(wStar) = 0`
      have hnext : wStar.val + 1 < W := by omega
      let θ := throughput R C wStar
      have hθ0 : 0 ≤ θ := hθ_nn wStar
      let g : Fin W → Rat := fun u => R u - θ * C u
      have hg0 : g wStar = 0 := by
        show R wStar - throughput R C wStar * C wStar = 0
        unfold throughput
        have hcan : R wStar / C wStar * C wStar = R wStar := by
          rw [Rat.mul_comm]; exact rat_mul_div_cancel (by have := hC_pos wStar; grind)
        grind
      have hdC : 0 < C ⟨wStar.val + 1, hnext⟩ - C wStar := by
        have := hC_inc wStar.val hnext
        have heq : (⟨wStar.val, by omega⟩ : Fin W) = wStar := Fin.ext rfl
        rw [heq] at this; grind
      have hstep_le : g ⟨wStar.val + 1, hnext⟩ ≤ g ⟨wStar.val, by omega⟩ := by
        have hm := (rat_div_le_iff hdC).mp (hright hnext)
        have heq : (⟨wStar.val, by omega⟩ : Fin W) = wStar := Fin.ext rfl
        rw [heq]
        show R ⟨wStar.val + 1, hnext⟩ - θ * C ⟨wStar.val + 1, hnext⟩ ≤ R wStar - θ * C wStar
        grind
      have hgw := concave_noninc_from_step (hg_conc θ hθ0) wStar.val hnext hstep_le w.val w.isLt (by omega)
      have heq1 : (⟨w.val, w.isLt⟩ : Fin W) = w := Fin.ext rfl
      have heq2 : (⟨wStar.val, by omega⟩ : Fin W) = wStar := Fin.ext rfl
      rw [heq1, heq2] at hgw
      change g w ≤ g wStar at hgw
      rw [hg0] at hgw
      exact (rat_div_le_iff (hC_pos w)).mpr (by unfold g at hgw; grind)

theorem u7_1_nonmonotone_cost_counterexample :
    ∃ R C : Fin 4 → Rat,
      (∀ w, 0 ≤ R w) ∧ IsConcaveSeq R ∧ (∀ w, 0 < C w) ∧ IsConvexSeq C ∧
      (R ⟨1, by decide⟩ - R ⟨0, by decide⟩) / (C ⟨1, by decide⟩ - C ⟨0, by decide⟩) <
        throughput R C ⟨0, by decide⟩ ∧
      throughput R C ⟨0, by decide⟩ < throughput R C ⟨1, by decide⟩ := by
  let R : Fin 4 → Rat := fun _ => 1
  let C : Fin 4 → Rat := fun w =>
    match w.val with
    | 0 => 10
    | 1 => 5
    | 2 => 5
    | _ => 10
  refine ⟨R, C, ?_, ?_, ?_, ?_,
    by unfold throughput; simp [R, C]; grind, by unfold throughput; simp [R, C]; grind⟩
  · intro w; simp [R]; grind
  · intro i hi
    match i, hi with
    | 0, _ => simp [R]
    | 1, _ => simp [R]
  · intro w; match w with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => simp [C]; grind
  · intro i hi
    match i, hi with
    | 0, _ => simp [C]; grind
    | 1, _ => simp [C]; grind

theorem u7_1_concave_moe_nonunimodality_witness :
    ∃ R C_moe : Fin 4 → Rat,
      (∀ w, 0 < R w) ∧ IsNonDecSeq R ∧ IsConcaveSeq R ∧
      (∀ w, 0 < C_moe w) ∧ IsStrictIncSeq C_moe ∧ IsStrictConcaveSeq C_moe ∧
      throughput R C_moe ⟨0, by decide⟩ < throughput R C_moe ⟨1, by decide⟩ ∧
      throughput R C_moe ⟨2, by decide⟩ < throughput R C_moe ⟨1, by decide⟩ ∧
      throughput R C_moe ⟨1, by decide⟩ < throughput R C_moe ⟨3, by decide⟩ := by
  let R : Fin 4 → Rat := fun w =>
    match w.val with
    | 0 => 1
    | 1 => 19 / 10
    | 2 => 2
    | _ => 21 / 10
  let C_moe : Fin 4 → Rat := fun w =>
    match w.val with
    | 0 => 4 / 5
    | 1 => 1
    | 2 => 11 / 10
    | _ => 551 / 500
  refine ⟨R, C_moe, ?_, ?_, ?_, ?_, ?_, ?_,
    by unfold throughput; simp [R, C_moe]; grind,
    by unfold throughput; simp [R, C_moe]; grind,
    by unfold throughput; simp [R, C_moe]; grind⟩
  · intro w; match w with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => simp [R]; grind
  · intro i hi
    match i, hi with
    | 0, _ => simp [R]; grind
    | 1, _ => simp [R]; grind
    | 2, _ => simp [R]; grind
  · intro i hi
    match i, hi with
    | 0, _ => simp [R]; grind
    | 1, _ => simp [R]; grind
  · intro w; match w with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => simp [C_moe]; grind
  · intro i hi
    match i, hi with
    | 0, _ => simp [C_moe]; grind
    | 1, _ => simp [C_moe]; grind
    | 2, _ => simp [C_moe]; grind
  · intro i hi
    match i, hi with
    | 0, _ => simp [C_moe]; grind
    | 1, _ => simp [C_moe]; grind

private theorem rpow_tangent_nonneg (u μ : Rat) (hu : 0 ≤ u) (hμ : 0 ≤ μ) :
    ∀ m : Nat, 0 ≤ rpow u (m + 1) - rpow μ (m + 1) - ((m + 1 : Nat) : Rat) * rpow μ m * (u - μ)
  | 0 => by simp [rpow]; grind
  | m + 1 => by
      have ih := rpow_tangent_nonneg u μ hu hμ m
      have hcast : ((m + 2 : Nat) : Rat) = ((m + 1 : Nat) : Rat) + 1 := by simp [Rat.natCast_add]; grind
      have hμm : 0 ≤ rpow μ m := rpow_nonneg hμ m
      have hm1 : (0 : Rat) ≤ ((m + 1 : Nat) : Rat) := Rat.natCast_nonneg
      have hterm1 : 0 ≤ u * (rpow u (m + 1) - rpow μ (m + 1) -
          ((m + 1 : Nat) : Rat) * rpow μ m * (u - μ)) := Rat.mul_nonneg hu ih
      have hterm2 : 0 ≤ ((m + 1 : Nat) : Rat) * rpow μ m * ((u - μ) * (u - μ)) :=
        Rat.mul_nonneg (Rat.mul_nonneg hm1 hμm) (sq_nonneg (u - μ))
      have hid : rpow u (m + 2) - rpow μ (m + 2) - ((m + 2 : Nat) : Rat) * rpow μ (m + 1) * (u - μ) =
          u * (rpow u (m + 1) - rpow μ (m + 1) - ((m + 1 : Nat) : Rat) * rpow μ m * (u - μ)) +
          ((m + 1 : Nat) : Rat) * rpow μ m * ((u - μ) * (u - μ)) := by
        simp only [rpow, hcast]; grind
      rw [hid]; grind

private theorem rpow_tangent_pos (u μ : Rat) (hu : 0 ≤ u) (hμ : 0 < μ) (hne : u ≠ μ) :
    ∀ m : Nat, 1 ≤ m →
      0 < rpow u (m + 1) - rpow μ (m + 1) - ((m + 1 : Nat) : Rat) * rpow μ m * (u - μ) := by
  intro m hm
  obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
  have ih := rpow_tangent_nonneg u μ hu (by grind) k
  have hcast : ((k + 2 : Nat) : Rat) = ((k + 1 : Nat) : Rat) + 1 := by simp [Rat.natCast_add]; grind
  have hμk : 0 < rpow μ k := rpow_pos hμ k
  have hk1 : (0 : Rat) < ((k + 1 : Nat) : Rat) := by
    have : (0 : Nat) < k + 1 := Nat.succ_pos k
    exact Rat.natCast_lt_natCast.mpr this
  have hterm1 : 0 ≤ u * (rpow u (k + 1) - rpow μ (k + 1) -
      ((k + 1 : Nat) : Rat) * rpow μ k * (u - μ)) := Rat.mul_nonneg hu ih
  have hterm2 : 0 < ((k + 1 : Nat) : Rat) * rpow μ k * ((u - μ) * (u - μ)) :=
    Rat.mul_pos (Rat.mul_pos hk1 hμk) (sq_pos_of_ne_zero (by grind))
  have hid : rpow u (k + 2) - rpow μ (k + 2) - ((k + 2 : Nat) : Rat) * rpow μ (k + 1) * (u - μ) =
      u * (rpow u (k + 1) - rpow μ (k + 1) - ((k + 1 : Nat) : Rat) * rpow μ k * (u - μ)) +
      ((k + 1 : Nat) : Rat) * rpow μ k * ((u - μ) * (u - μ)) := by
    simp only [rpow, hcast]; grind
  rw [hid]; grind

theorem u7_1_schur_concave_zipf_fanout {E : Nat} (hE : 0 < E)
    (p : Fin E → Rat) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1)
    (T : Nat) (hT : 2 ≤ T) :
    sumFin p < activeExperts p T ∧
    activeExperts p T ≤ (E : Rat) * (1 - rpow (1 - sumFin p / (E : Rat)) T) ∧
    ((∃ e₁ e₂ : Fin E, p e₁ ≠ p e₂) →
      activeExperts p T < (E : Rat) * (1 - rpow (1 - sumFin p / (E : Rat)) T)) := by
  have hE_pos : (0 : Rat) < (E : Rat) := Rat.natCast_lt_natCast.mpr hE
  obtain ⟨m, rfl⟩ : ∃ m, T = m + 1 := ⟨T - 1, by omega⟩
  have hm1 : 1 ≤ m := by omega
  -- 1. Strict lower bound: k < ∑ (1 - (1 - p_e)^(m+1))
  have hlower : sumFin p < activeExperts p (m + 1) := by
    unfold activeExperts
    have hpt : ∀ e : Fin E, p e < 1 - rpow (1 - p e) (m + 1) := by
      intro e
      have hq0 : 0 < 1 - p e := by have := hp1 e; grind
      have hq1 : 1 - p e < 1 := by have := hp0 e; grind
      have hpow_lt : rpow (1 - p e) m < 1 := by
        have := rpow_strict_mono_base (by grind) hq1 (by omega : 0 < m)
        rw [rpow_one m] at this; exact this
      have hmul : 0 < (1 - p e) * (1 - rpow (1 - p e) m) := Rat.mul_pos hq0 (by grind)
      simp only [rpow]; grind
    have he0 : Fin E := ⟨0, hE⟩
    exact sumFin_lt_sumFin (fun e => by have := hpt e; grind) ⟨he0, hpt he0⟩
  -- 2. Mean μ = 1 - (∑ p) / E ∈ (0, 1)
  let μ : Rat := 1 - sumFin p / (E : Rat)
  have hsum_pos : 0 < sumFin p := by
    have he0 : Fin E := ⟨0, hE⟩
    rw [← sumFin_const_zero (n := E)]
    exact sumFin_lt_sumFin (fun e => by have := hp0 e; grind) ⟨he0, hp0 he0⟩
  have hsum_lt_E : sumFin p < (E : Rat) := by
    have h1 : sumFin (fun (_ : Fin E) => (1 : Rat)) = (E : Rat) := by
      rw [sumFin_const_rat]; grind
    rw [← h1]
    have he0 : Fin E := ⟨0, hE⟩
    exact sumFin_lt_sumFin (fun e => by have := hp1 e; grind) ⟨he0, hp1 he0⟩
  have hμ0 : 0 < μ := by
    show 0 < 1 - sumFin p / (E : Rat)
    have : sumFin p / (E : Rat) < 1 := (rat_div_lt_iff hE_pos).mpr (by grind)
    grind
  -- Sum of deviations ∑ ((1 - p e) - μ) = 0
  have hdev_zero : sumFin (fun e : Fin E => (1 - p e) - μ) = 0 := by
    have h1 : sumFin (fun e : Fin E => (1 - p e) - μ) =
        sumFin (fun (_ : Fin E) => 1 - μ) - sumFin p := by
      rw [← sumFin_sub]
      exact sumFin_congr (fun e => by grind)
    rw [h1, sumFin_const_rat]
    have hcan : (E : Rat) * (sumFin p / (E : Rat)) = sumFin p := rat_mul_div_cancel (by grind)
    unfold μ; grind
  -- Rewrite upper bound gap as sum of tangent gaps!
  have hgap_eq : (E : Rat) * (1 - rpow μ (m + 1)) - activeExperts p (m + 1) =
      sumFin (fun e : Fin E =>
        rpow (1 - p e) (m + 1) - rpow μ (m + 1) -
          ((m + 1 : Nat) : Rat) * rpow μ m * ((1 - p e) - μ)) := by
    unfold activeExperts
    have hconst1 : sumFin (fun (_ : Fin E) => (1 : Rat)) = (E : Rat) := by
      rw [sumFin_const_rat]; grind
    have hconstμ : sumFin (fun (_ : Fin E) => rpow μ (m + 1)) = (E : Rat) * rpow μ (m + 1) :=
      sumFin_const_rat _
    have hrhs : sumFin (fun e : Fin E =>
        rpow (1 - p e) (m + 1) - rpow μ (m + 1) -
          ((m + 1 : Nat) : Rat) * rpow μ m * ((1 - p e) - μ)) =
        sumFin (fun e : Fin E => rpow (1 - p e) (m + 1)) - (E : Rat) * rpow μ (m + 1) := by
      rw [sumFin_sub, sumFin_sub, sumFin_mul_left, hdev_zero, hconstμ]; grind
    have hact : sumFin (fun e : Fin E => 1 - rpow (1 - p e) (m + 1)) =
        (E : Rat) - sumFin (fun e : Fin E => rpow (1 - p e) (m + 1)) := by
      rw [sumFin_sub, hconst1]
    rw [hrhs, hact]; grind
  have hupper : activeExperts p (m + 1) ≤ (E : Rat) * (1 - rpow μ (m + 1)) := by
    have hnn : 0 ≤ sumFin (fun e : Fin E =>
        rpow (1 - p e) (m + 1) - rpow μ (m + 1) -
          ((m + 1 : Nat) : Rat) * rpow μ m * ((1 - p e) - μ)) :=
      sumFin_nonneg (fun e => rpow_tangent_nonneg (1 - p e) μ (by have := hp1 e; grind) (by grind) m)
    grind
  refine ⟨hlower, hupper, ?_⟩
  intro ⟨e₁, e₂, hne⟩
  have hex : ∃ e₀ : Fin E, 1 - p e₀ ≠ μ := by
    by_cases h1 : 1 - p e₁ = μ
    · refine ⟨e₂, ?_⟩
      intro h2; apply hne; grind
    · exact ⟨e₁, h1⟩
  obtain ⟨e₀, he₀⟩ := hex
  have hpos : 0 < sumFin (fun e : Fin E =>
      rpow (1 - p e) (m + 1) - rpow μ (m + 1) -
        ((m + 1 : Nat) : Rat) * rpow μ m * ((1 - p e) - μ)) := by
    rw [← sumFin_const_zero (n := E)]
    exact sumFin_lt_sumFin
      (fun e => rpow_tangent_nonneg (1 - p e) μ (by have := hp1 e; grind) (by grind) m)
      ⟨e₀, rpow_tangent_pos (1 - p e₀) μ (by have := hp1 e₀; grind) hμ0 he₀ m hm1⟩
  grind

private theorem one_sub_rpow_lt_mul (α : Rat) (h0 : 0 < α) (h1 : α < 1) :
    ∀ K : Nat, 1 ≤ K → 1 - rpow α (K + 1) < ((K : Rat) + 1) * (1 - α) := by
  intro K hK
  obtain ⟨m, rfl⟩ : ∃ m, K = m + 1 := ⟨K - 1, by omega⟩
  induction m with
  | zero =>
      simp only [rpow, Rat.natCast_add]
      have hsq : 0 < (1 - α) * (1 - α) := Rat.mul_pos (by grind) (by grind)
      grind
  | succ m ih =>
      have hstep : 1 - rpow α (m + 1 + 1 + 1) = (1 - α) + α * (1 - rpow α (m + 1 + 1)) := by
        simp only [rpow]; grind
      have hmul : α * (1 - rpow α (m + 1 + 1)) < 1 * (((m + 1 : Nat) : Rat) + 1) * (1 - α) := by
        have hpos : 0 < 1 - rpow α (m + 1 + 1) := by
          have := rpow_strict_mono_base (by grind) h1 (Nat.succ_pos (m + 1))
          have hr1 : rpow 1 (m + 1 + 1) = 1 := by
            clear this ih; induction (m + 1 + 1) with
            | zero => rfl
            | succ j ihj => simp [rpow, ihj]
          rw [hr1] at this; grind
        have hlt1 : α * (1 - rpow α (m + 1 + 1)) < 1 * (1 - rpow α (m + 1 + 1)) := by
          have hd : 0 < (1 - α) * (1 - rpow α (m + 1 + 1)) := Rat.mul_pos (by grind) hpos
          grind
        grind
      have hcast : ((m + 1 + 1 : Nat) : Rat) = ((m + 1 : Nat) : Rat) + 1 := by
        simp [Rat.natCast_add]
      rw [hstep, hcast]; grind

theorem u7_1_spec_speedup_universal_bound_and_iff :
    (∀ α r : Rat, 0 < α → α < 1 → 0 < r → ∀ K : Nat, 1 ≤ K →
      specSpeedup α K r < ((K : Rat) + 1) / ((K : Rat) * r + 1)) ∧
    (∀ r : Rat, 0 < r →
      ((∀ α : Rat, 0 < α → α < 1 → ∀ K : Nat, 1 ≤ K → specSpeedup α K r < 1 / r) ↔
        r ≤ 1)) ∧
    (∀ α r : Rat, 0 < α → α < 1 → 1 ≤ r → ∀ K : Nat, 1 ≤ K →
      specSpeedup α K r < 1) := by
  have huniv : ∀ α r : Rat, 0 < α → α < 1 → 0 < r → ∀ K : Nat, 1 ≤ K →
      specSpeedup α K r < ((K : Rat) + 1) / ((K : Rat) * r + 1) := by
    intro α r hα0 hα1 hr K hK
    unfold specSpeedup
    have hK_pos : (0 : Rat) < (K : Rat) := rat_natCast_pos (by omega)
    have hKr1 : 0 < (K : Rat) * r + 1 := by
      have := Rat.mul_pos hK_pos hr; grind
    have h1a : 0 < 1 - α := by grind
    have hden : 0 < (1 - α) * ((K : Rat) * r + 1) := Rat.mul_pos h1a hKr1
    rw [rat_div_lt_iff hden]
    have hnum := one_sub_rpow_lt_mul α hα0 hα1 K hK
    have hcan : (((K : Rat) + 1) / ((K : Rat) * r + 1)) * ((1 - α) * ((K : Rat) * r + 1)) =
        ((K : Rat) + 1) * (1 - α) := by
      have hne : (K : Rat) * r + 1 ≠ 0 := by grind
      calc (((K : Rat) + 1) / ((K : Rat) * r + 1)) * ((1 - α) * ((K : Rat) * r + 1))
          = ((((K : Rat) + 1) / ((K : Rat) * r + 1)) * ((K : Rat) * r + 1)) * (1 - α) := by grind
        _ = ((K : Rat) + 1) * (1 - α) := by
            rw [Rat.mul_comm _ ((K : Rat) * r + 1), rat_mul_div_cancel hne]
    rw [hcan]; exact hnum
  refine ⟨huniv, ?_, ?_⟩
  · intro r hr
    constructor
    · intro hall
      by_cases hgt : r ≤ 1
      · exact hgt
      · have hr1 : 1 < r := by grind
        have hα0 : 0 < 1 / r := (rat_lt_div_iff hr).mpr (by grind)
        have hα1 : 1 / r < 1 := (rat_div_lt_iff hr).mpr (by grind)
        have hlt := hall (1 / r) hα0 hα1 1 (Nat.le_refl 1)
        have heq : specSpeedup (1 / r) 1 r = 1 / r := by
          unfold specSpeedup
          simp only [rpow]
          have hrne : r ≠ 0 := by grind
          have h1rne : 1 - 1 / r ≠ 0 := by grind
          have hr1ne : r + 1 ≠ 0 := by grind
          have hnum : 1 - 1 / r * (1 / r * 1) = (1 - 1 / r) * (1 + 1 / r) := by grind
          have h1pr : 1 + 1 / r = (r + 1) / r := by
            have : (r + 1) / r = 1 + 1 / r := by
              rw [Rat.div_def, Rat.add_mul, Rat.mul_inv_cancel r hrne, Rat.one_mul, Rat.div_def, Rat.one_mul]
            exact this.symm
          rw [hnum, h1pr]
          have hcast1 : ((1 : Nat) : Rat) = 1 := rfl
          rw [hcast1, Rat.one_mul]
          -- Simplify `((1 - 1/r) * ((r+1)/r)) / ((1 - 1/r) * (r + 1)) = 1/r`
          have hden_ne : (1 - 1 / r) * (r + 1) ≠ 0 := by
            intro h0
            have : 0 < (1 - 1 / r) * (r + 1) := Rat.mul_pos (by grind) (by grind)
            grind
          rw [Rat.div_def]
          have hmul : (1 - 1 / r) * ((r + 1) / r) = (1 / r) * ((1 - 1 / r) * (r + 1)) := by
            rw [Rat.div_def, Rat.div_def]; grind
          rw [hmul, Rat.mul_assoc, Rat.mul_inv_cancel _ hden_ne, Rat.mul_one]
        rw [heq] at hlt; grind
    · intro hr1 α hα0 hα1 K hK
      have hu := huniv α r hα0 hα1 hr K hK
      have hK_pos : (0 : Rat) < (K : Rat) := rat_natCast_pos (by omega)
      have hKr1 : 0 < (K : Rat) * r + 1 := by
        have := Rat.mul_pos hK_pos hr; grind
      have hle : ((K : Rat) + 1) / ((K : Rat) * r + 1) ≤ 1 / r := by
        rw [rat_div_le_iff hKr1]
        have hcan : (1 / r) * ((K : Rat) * r + 1) = (K : Rat) + 1 / r := by
          rw [Rat.mul_add, Rat.mul_one]
          have : (1 / r) * ((K : Rat) * r) = (K : Rat) := by
            rw [Rat.mul_comm (K : Rat) r, ← Rat.mul_assoc, Rat.mul_comm (1 / r) r,
                rat_mul_div_cancel (by grind), Rat.one_mul]
          rw [this]
        have h1r : 1 ≤ 1 / r := (rat_le_div_iff hr).mpr (by grind)
        rw [hcan]; grind
      grind
  · intro α r hα0 hα1 hr1 K hK
    have hu := huniv α r hα0 hα1 (by grind) K hK
    have hK_pos : (0 : Rat) < (K : Rat) := rat_natCast_pos (by omega)
    have hKr1 : 0 < (K : Rat) * r + 1 := by
      have := Rat.mul_pos hK_pos (by grind : 0 < r); grind
    have hle : ((K : Rat) + 1) / ((K : Rat) * r + 1) ≤ 1 := by
      rw [rat_div_le_iff hKr1]
      have hmul : 0 ≤ (K : Rat) * (r - 1) := Rat.mul_nonneg (by grind) (by grind)
      grind
    grind

/-! ### Group 4: `U7.2(3b),(4)` Proofs -/

private theorem bernoulli_weighted_lt_one (k : Nat) (hk : 1 ≤ k) (δ : Rat)
    (h1 : 0 ≤ 1 + δ) (h2 : 0 ≤ 1 - (k : Rat) * δ) (hne : δ ≠ 0) :
    (1 - (k : Rat) * δ) * rpow (1 + δ) k < 1 := by
  obtain ⟨m, rfl⟩ : ∃ m, k = m + 1 := ⟨k - 1, by omega⟩
  induction m with
  | zero =>
      simp only [rpow]
      have hcast : ((1 : Nat) : Rat) = 1 := rfl
      rw [hcast]
      have hsq := sq_pos_of_ne_zero hne
      grind
  | succ m ih =>
      have hcast : ((m + 1 + 1 : Nat) : Rat) = ((m + 1 : Nat) : Rat) + 1 := by
        simp [Rat.natCast_add]
      by_cases hzero : 1 + δ = 0
      · simp only [rpow, hzero]; grind
      · have hpos1 : 0 < 1 + δ := by grind
        have hprev2 : 0 ≤ 1 - ((m + 1 : Nat) : Rat) * δ := by
          rw [hcast] at h2
          by_cases hδ : 0 ≤ δ
          · grind
          · have hm_nn : (0 : Rat) ≤ ((m + 1 : Nat) : Rat) := Rat.natCast_nonneg
            have : 0 ≤ ((m + 1 : Nat) : Rat) * (-δ) := Rat.mul_nonneg hm_nn (by grind)
            grind
        have hih := ih (by omega) hprev2
        have hpow_pos : 0 < rpow (1 + δ) (m + 1) := rpow_pos hpos1 (m + 1)
        have hsq : 0 < ((m + 1 + 1 : Nat) : Rat) * (δ * δ) := by
          have hm : (0 : Rat) < ((m + 1 + 1 : Nat) : Rat) :=
            Rat.natCast_lt_natCast.mpr (Nat.succ_pos (m + 1))
          exact Rat.mul_pos hm (sq_pos_of_ne_zero hne)
        have hfac : (1 - ((m + 1 + 1 : Nat) : Rat) * δ) * (1 + δ) =
            (1 - ((m + 1 : Nat) : Rat) * δ) - ((m + 1 + 1 : Nat) : Rat) * (δ * δ) := by
          rw [hcast]; grind
        have hlt : (1 - ((m + 1 + 1 : Nat) : Rat) * δ) * rpow (1 + δ) (m + 1 + 1) <
            (1 - ((m + 1 : Nat) : Rat) * δ) * rpow (1 + δ) (m + 1) := by
          have hlhs : (1 - ((m + 1 + 1 : Nat) : Rat) * δ) * rpow (1 + δ) (m + 1 + 1) =
              ((1 - ((m + 1 + 1 : Nat) : Rat) * δ) * (1 + δ)) * rpow (1 + δ) (m + 1) := by
            simp only [rpow]; grind
          rw [hlhs, hfac]
          have hd : 0 < (((m + 1 + 1 : Nat) : Rat) * (δ * δ)) * rpow (1 + δ) (m + 1) :=
            Rat.mul_pos hsq hpow_pos
          grind
        grind

theorem u7_2_retry_inverted_u_optimality (k : Nat) (hk : 1 ≤ k) :
    (∀ p : Rat, (1 - rpow (1 - p) (k + 1)) - (1 - rpow (1 - p) k) = retryGain p k) ∧
    (∀ p₁ p₂ : Rat, 0 ≤ p₁ → p₁ < p₂ → p₂ ≤ 1 / ((k : Rat) + 1) →
      retryGain p₁ k < retryGain p₂ k) ∧
    (∀ p₁ p₂ : Rat, 1 / ((k : Rat) + 1) ≤ p₁ → p₁ < p₂ → p₂ ≤ 1 →
      retryGain p₂ k < retryGain p₁ k) ∧
    (∀ p : Rat, 0 ≤ p → p ≤ 1 → p ≠ 1 / ((k : Rat) + 1) →
      retryGain p k < retryGain (1 / ((k : Rat) + 1)) k) := by
  have hk_pos : (0 : Rat) < (k : Rat) := rat_natCast_pos (by omega)
  have hk1_pos : (0 : Rat) < (k : Rat) + 1 := by grind
  have hinc : ∀ p₁ p₂ : Rat, 0 ≤ p₁ → p₁ < p₂ → p₂ ≤ 1 / ((k : Rat) + 1) →
      retryGain p₁ k < retryGain p₂ k := by
    intro p₁ p₂ hp1 h12 hp2
    unfold retryGain
    have h1p2_pos : 0 < 1 - p₂ := by
      have : 1 / ((k : Rat) + 1) < 1 := (rat_div_lt_iff hk1_pos).mpr (by grind)
      grind
    have h1p1_pos : 0 < 1 - p₁ := by grind
    have hpow2_pos : 0 < rpow (1 - p₂) k := rpow_pos h1p2_pos k
    have hp2_pos : 0 < p₂ := by grind
    by_cases hp1_zero : p₁ = 0
    · rw [hp1_zero, Rat.zero_mul]
      exact Rat.mul_pos hp2_pos hpow2_pos
    · have hp1_pos : 0 < p₁ := by grind
      -- Set x = 1 - p₁, y = 1 - p₂, δ = (x - y) / y = (p₂ - p₁) / (1 - p₂) > 0
      -- Then 1 + δ = (1 - p₁) / (1 - p₂) > 1, and p₁ / p₂ = 1 - (p₂ - p₁)/p₂ = 1 - δ * (1 - p₂)/p₂ ≤ 1 - k * δ!
      let δ : Rat := (p₂ - p₁) / (1 - p₂)
      have hδ_pos : 0 < δ := (rat_lt_div_iff h1p2_pos).mpr (by grind)
      have h1d : 1 + δ = (1 - p₁) / (1 - p₂) := by
        show 1 + (p₂ - p₁) / (1 - p₂) = (1 - p₁) / (1 - p₂)
        have hcan : (1 - p₂) * (1 + (p₂ - p₁) / (1 - p₂)) = 1 - p₁ := by
          rw [Rat.mul_add, Rat.mul_one, rat_mul_div_cancel (by grind)]; grind
        have := congrArg (fun z => z / (1 - p₂)) hcan
        rw [Rat.div_def, Rat.mul_comm (1 - p₂), Rat.mul_assoc,
            Rat.mul_inv_cancel (1 - p₂) (by grind), Rat.mul_one] at this
        exact this
      -- Bound `(k : Rat) * δ ≤ (p₂ - p₁) / p₂` since `p₂ ≤ 1 / (k + 1) ↔ k * p₂ ≤ 1 - p₂`
      have hkp2 : (k : Rat) * p₂ ≤ 1 - p₂ := by
        have := (rat_le_div_iff hk1_pos).mp hp2; grind
      have hratio_le : p₁ / p₂ ≤ 1 - (k : Rat) * δ := by
        have h1 : (k : Rat) * δ * p₂ ≤ p₂ - p₁ := by
          have hδ_mul : δ * (1 - p₂) = p₂ - p₁ := by
            rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
          have hstep1 : ((k : Rat) * p₂) * δ ≤ (1 - p₂) * δ := by
            have hd : 0 ≤ ((1 - p₂) - (k : Rat) * p₂) * δ := Rat.mul_nonneg (by grind) (by grind)
            grind
          grind
        exact (rat_div_le_iff hp2_pos).mpr (by grind)
      have h2_nn : 0 ≤ 1 - (k : Rat) * δ := by
        have : 0 ≤ p₁ / p₂ := (rat_le_div_iff hp2_pos).mpr (by grind)
        grind
      have hbern := bernoulli_weighted_lt_one k hk δ (by grind) h2_nn (by grind)
      have hpow_ratio : rpow (1 + δ) k = rpow (1 - p₁) k / rpow (1 - p₂) k := by
        rw [h1d]
        have hmul : rpow ((1 - p₁) / (1 - p₂)) k * rpow (1 - p₂) k = rpow (1 - p₁) k := by
          rw [← rpow_mul_distrib, Rat.mul_comm ((1 - p₁) / (1 - p₂)),
              rat_mul_div_cancel (by grind)]
        have hne : rpow (1 - p₂) k ≠ 0 := by grind
        have h1 : (rpow ((1 - p₁) / (1 - p₂)) k * rpow (1 - p₂) k) / rpow (1 - p₂) k =
            rpow ((1 - p₁) / (1 - p₂)) k := by
          rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hne, Rat.mul_one]
        rw [← hmul, h1]
      have hprod_lt : (p₁ / p₂) * rpow (1 + δ) k < 1 := by
        have hle : (p₁ / p₂) * rpow (1 + δ) k ≤ (1 - (k : Rat) * δ) * rpow (1 + δ) k := by
          have hpow_nn : 0 ≤ rpow (1 + δ) k := rpow_nonneg (by grind) k
          have hd : 0 ≤ ((1 - (k : Rat) * δ) - p₁ / p₂) * rpow (1 + δ) k :=
            Rat.mul_nonneg (by grind) hpow_nn
          grind
        grind
      rw [hpow_ratio] at hprod_lt
      have hden_pos : 0 < p₂ * rpow (1 - p₂) k := Rat.mul_pos hp2_pos hpow2_pos
      have hlhs_eq : (p₁ / p₂) * (rpow (1 - p₁) k / rpow (1 - p₂) k) =
          (p₁ * rpow (1 - p₁) k) / (p₂ * rpow (1 - p₂) k) :=
        rat_div_mul_div (by grind) (by grind)
      rw [hlhs_eq] at hprod_lt
      have := (rat_div_lt_iff hden_pos).mp hprod_lt
      grind
  have hdec : ∀ p₁ p₂ : Rat, 1 / ((k : Rat) + 1) ≤ p₁ → p₁ < p₂ → p₂ ≤ 1 →
      retryGain p₂ k < retryGain p₁ k := by
    intro p₁ p₂ hp1 h12 hp2
    unfold retryGain
    have hp1_pos : 0 < p₁ := by
      have : 0 < 1 / ((k : Rat) + 1) := (rat_lt_div_iff hk1_pos).mpr (by grind)
      grind
    have h1p1_pos : 0 < 1 - p₁ := by grind
    have hpow1_pos : 0 < rpow (1 - p₁) k := rpow_pos h1p1_pos k
    by_cases hp2_one : p₂ = 1
    · rw [hp2_one]
      have h0 : rpow (1 - (1 : Rat)) k = 0 := by
        obtain ⟨m, rfl⟩ : ∃ m, k = m + 1 := ⟨k - 1, by omega⟩
        simp [rpow]; grind
      rw [h0, Rat.mul_zero]
      exact Rat.mul_pos hp1_pos hpow1_pos
    · have h1p2_pos : 0 < 1 - p₂ := by grind
      -- Set δ = (p₁ - p₂) / (1 - p₁) ∈ (-1, 0), so 1 + δ = (1 - p₂)/(1 - p₁) > 0
      -- and p₂ / p₁ = 1 + (p₂ - p₁)/p₁ = 1 - δ * (1 - p₁)/p₁ ≤ 1 - k * δ!
      let δ : Rat := (p₁ - p₂) / (1 - p₁)
      have hδ_neg : δ < 0 := (rat_div_lt_iff h1p1_pos).mpr (by grind)
      have h1d : 1 + δ = (1 - p₂) / (1 - p₁) := by
        show 1 + (p₁ - p₂) / (1 - p₁) = (1 - p₂) / (1 - p₁)
        have hcan : (1 - p₁) * (1 + (p₁ - p₂) / (1 - p₁)) = 1 - p₂ := by
          rw [Rat.mul_add, Rat.mul_one, rat_mul_div_cancel (by grind)]; grind
        have := congrArg (fun z => z / (1 - p₁)) hcan
        rw [Rat.div_def, Rat.mul_comm (1 - p₁), Rat.mul_assoc,
            Rat.mul_inv_cancel (1 - p₁) (by grind), Rat.mul_one] at this
        exact this
      have h1d_pos : 0 < 1 + δ := by
        rw [h1d]; exact (rat_lt_div_iff h1p1_pos).mpr (by grind)
      have hkp1 : 1 - p₁ ≤ (k : Rat) * p₁ := by
        have := (rat_div_le_iff hk1_pos).mp hp1; grind
      have hratio_le : p₂ / p₁ ≤ 1 - (k : Rat) * δ := by
        have hδ_mul : (-δ) * (1 - p₁) = p₂ - p₁ := by
          have : δ * (1 - p₁) = p₁ - p₂ := by
            rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
          grind
        have hstep1 : p₂ - p₁ ≤ (k : Rat) * (-δ) * p₁ := by
          have hd : 0 ≤ ((k : Rat) * p₁ - (1 - p₁)) * (-δ) :=
            Rat.mul_nonneg (by grind) (by grind)
          grind
        exact (rat_div_le_iff hp1_pos).mpr (by grind)
      have h2_nn : 0 ≤ 1 - (k : Rat) * δ := by
        have : 0 ≤ (k : Rat) * (-δ) := Rat.mul_nonneg (by grind) (by grind)
        grind
      have hbern := bernoulli_weighted_lt_one k hk δ (by grind) h2_nn (by grind)
      have hpow_ratio : rpow (1 + δ) k = rpow (1 - p₂) k / rpow (1 - p₁) k := by
        rw [h1d]
        have hmul : rpow ((1 - p₂) / (1 - p₁)) k * rpow (1 - p₁) k = rpow (1 - p₂) k := by
          rw [← rpow_mul_distrib, Rat.mul_comm ((1 - p₂) / (1 - p₁)),
              rat_mul_div_cancel (by grind)]
        have hne : rpow (1 - p₁) k ≠ 0 := by grind
        have h1 : (rpow ((1 - p₂) / (1 - p₁)) k * rpow (1 - p₁) k) / rpow (1 - p₁) k =
            rpow ((1 - p₂) / (1 - p₁)) k := by
          rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hne, Rat.mul_one]
        rw [← hmul, h1]
      have hprod_lt : (p₂ / p₁) * rpow (1 + δ) k < 1 := by
        have hpow_nn : 0 ≤ rpow (1 + δ) k := rpow_nonneg (by grind) k
        have hle : (p₂ / p₁) * rpow (1 + δ) k ≤ (1 - (k : Rat) * δ) * rpow (1 + δ) k := by
          have hd : 0 ≤ ((1 - (k : Rat) * δ) - p₂ / p₁) * rpow (1 + δ) k :=
            Rat.mul_nonneg (by grind) hpow_nn
          grind
        grind
      rw [hpow_ratio] at hprod_lt
      have hden_pos : 0 < p₁ * rpow (1 - p₁) k := Rat.mul_pos hp1_pos hpow1_pos
      have hlhs_eq : (p₂ / p₁) * (rpow (1 - p₂) k / rpow (1 - p₁) k) =
          (p₂ * rpow (1 - p₂) k) / (p₁ * rpow (1 - p₁) k) :=
        rat_div_mul_div (by grind) (by grind)
      rw [hlhs_eq] at hprod_lt
      have := (rat_div_lt_iff hden_pos).mp hprod_lt
      grind
  refine ⟨?_, hinc, hdec, ?_⟩
  · intro p; unfold retryGain; simp only [rpow]; grind
  · intro p hp0 hp1 hne
    by_cases hlt : p < 1 / ((k : Rat) + 1)
    · exact hinc p (1 / ((k : Rat) + 1)) hp0 hlt (by grind)
    · exact hdec (1 / ((k : Rat) + 1)) p (by grind) (by grind) hp1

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
    (∃ peak : Int, peak ≤ decimalBucketCapBytes .gb24 .pct80 ∧ wiredPolicyBytes 24 < peak) ∧
    (∃ peak : Int, peak ≤ wiredPolicyBytes 48 ∧ decimalBucketCapBytes .gb48 .pct80 < peak) ∧
    (∃ peak hDyn : Int,
      peak ≤ wiredPolicyBytes 24 ∧ peak ≤ decimalBucketCapBytes .gb24 .pct78 ∧ hDyn < peak) := by
  refine ⟨⟨by decide, by decide, by decide, by decide, by decide,
           by decide, by decide, by decide, by decide, by decide⟩,
          ⟨by decide, by decide, by decide⟩, ?_, ?_, ?_, ?_⟩
  · intro b₁ b₂ pct peak hle hfit
    have hcap_le : decimalBucketCapBytes b₁ pct ≤ decimalBucketCapBytes b₂ pct := by
      cases b₁ <;> cases b₂ <;> cases pct <;> first | decide | (simp [bucketGB] at hle)
    omega
  · exact ⟨19000000000, by decide, by decide⟩
  · exact ⟨38500000000, by decide, by decide⟩
  · exact ⟨16000000000, 14000000000, by decide, by decide, by decide⟩

private theorem int_mul_le_mul_nonneg {a b c d : Int}
    (ha : 0 ≤ a) (hab : a ≤ b) (hc : 0 ≤ c) (hcd : c ≤ d) : a * c ≤ b * d := by
  have h1 : 0 ≤ (b - a) * c := Int.mul_nonneg (by omega) hc
  have h2 : 0 ≤ b * (d - c) := Int.mul_nonneg (by omega) (by omega)
  have heq : b * d - a * c = (b - a) * c + b * (d - c) := by grind
  omega

private theorem wHiFloor_mul_le (cfg : UmaConfig) (hvalid : cfg.Valid) :
    cfg.wHiFloor * cfg.bKv ≤
      cfg.effectiveCeiling - cfg.baseFootprint - cfg.mPf -
        (cfg.chunkTok + cfg.bMax) * cfg.bKv := by
  unfold UmaConfig.wHiFloor
  exact Int.ediv_mul_le _ (by have := hvalid.bKv_pos; omega)

private theorem umaStep_preserves (cfg : UmaConfig) (hvalid : cfg.Valid)
    (st : UmaState) (a : UmaAction) (hinv : UmaSafeInv cfg st) :
    UmaSafeInv cfg (umaStep cfg st a) := by
  have hwHi := wHiFloor_mul_le cfg hvalid
  have hceil_w : cfg.effectiveCeiling ≤ cfg.wiredCap := by
    unfold UmaConfig.effectiveCeiling; omega
  have hceil_b : cfg.effectiveCeiling ≤ cfg.bucketCap := by
    unfold UmaConfig.effectiveCeiling; omega
  have hceil_h : cfg.effectiveCeiling ≤ cfg.hDyn := by
    unfold UmaConfig.effectiveCeiling; omega
  have hbase_def : cfg.baseFootprint =
      cfg.weights + cfg.bMax * cfg.sFixInit + cfg.scratchMax + cfg.ioAccel + cfg.aneHeap := rfl
  have hnonW := hvalid.nonWired_nonneg
  have hmPf := hvalid.mPf_nonneg
  have hch_nn := hvalid.chunk_nonneg
  have hbMax_nn := hvalid.bMax_nonneg
  have hbKv_pos := hvalid.bKv_pos
  have hch_kv : 0 ≤ (cfg.chunkTok + cfg.bMax) * cfg.bKv :=
    Int.mul_nonneg (by omega) (by omega)
  have hdist : (cfg.wHiFloor + cfg.chunkTok + cfg.bMax) * cfg.bKv =
      cfg.wHiFloor * cfg.bKv + (cfg.chunkTok + cfg.bMax) * cfg.bKv := by grind
  unfold umaStep
  cases a with
  | admitSlot =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        have hb' : 0 ≤ st.activeB + 1 := by have := hinv.activeB_nonneg; omega
        have hslot : (st.activeB + 1) * st.sFix ≤ cfg.bMax * cfg.sFixInit :=
          int_mul_le_mul_nonneg hb' hcond.1 hinv.sFix_nonneg hinv.sFix_sticky
        have hkv : st.kvTok * cfg.bKv ≤ cfg.wHiFloor * cfg.bKv :=
          int_mul_le_mul_nonneg hinv.kvTok_nonneg hcond.2 (by omega) (Int.le_refl _)
        have hcomb : ({ st with activeB := st.activeB + 1 }).uNonRecl cfg ≤ cfg.effectiveCeiling := by
          unfold UmaState.uNonRecl; dsimp only; omega
        exact {
          activeB_nonneg := hb'
          activeB_le := hcond.1
          kvTok_nonneg := hinv.kvTok_nonneg
          kvTok_le := hinv.kvTok_le
          sFix_nonneg := hinv.sFix_nonneg
          sFix_sticky := hinv.sFix_sticky
          uRecl_nonneg := hinv.uRecl_nonneg
          uNonRecl_safe := by
            show ({ st with activeB := st.activeB + 1 }).uNonRecl cfg ≤ cfg.effectiveCeiling
            exact hcomb
          wired_safe := by dsimp only; have := hinv.wired_safe; omega
          bucket_safe := by dsimp only; have := hinv.bucket_safe; omega
          hdyn_safe := by dsimp only; have := hinv.hdyn_safe; omega }
      · exact hinv
  | prefillChunk tok =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        have hslot : st.activeB * st.sFix ≤ cfg.bMax * cfg.sFixInit :=
          int_mul_le_mul_nonneg hinv.activeB_nonneg hinv.activeB_le hinv.sFix_nonneg hinv.sFix_sticky
        have hkv_add : (st.kvTok + tok) * cfg.bKv ≤ (cfg.wHiFloor + cfg.chunkTok + cfg.bMax) * cfg.bKv :=
          int_mul_le_mul_nonneg (by have := hinv.kvTok_nonneg; omega)
            (by omega) (by omega) (Int.le_refl _)
        have hpeak : ({ st with kvTok := st.kvTok + tok }).uNonRecl cfg + cfg.mPf ≤
            cfg.effectiveCeiling := by
          unfold UmaState.uNonRecl; dsimp only; omega
        exact {
          activeB_nonneg := hinv.activeB_nonneg
          activeB_le := hinv.activeB_le
          kvTok_nonneg := by dsimp only; have := hinv.kvTok_nonneg; omega
          kvTok_le := by dsimp only; omega
          sFix_nonneg := hinv.sFix_nonneg
          sFix_sticky := hinv.sFix_sticky
          uRecl_nonneg := hinv.uRecl_nonneg
          uNonRecl_safe := by
            show ({ st with kvTok := st.kvTok + tok }).uNonRecl cfg ≤ cfg.effectiveCeiling
            omega
          wired_safe := by dsimp only; have := hinv.wired_safe; omega
          bucket_safe := by dsimp only; have := hinv.bucket_safe; omega
          hdyn_safe := by dsimp only; have := hinv.hdyn_safe; omega }
      · exact hinv
  | decodeStep =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        have hslot : st.activeB * st.sFix ≤ cfg.bMax * cfg.sFixInit :=
          int_mul_le_mul_nonneg hinv.activeB_nonneg hinv.activeB_le hinv.sFix_nonneg hinv.sFix_sticky
        have hkv_add : (st.kvTok + st.activeB) * cfg.bKv ≤
            (cfg.wHiFloor + cfg.chunkTok + cfg.bMax) * cfg.bKv :=
          int_mul_le_mul_nonneg (by have := hinv.kvTok_nonneg; have := hinv.activeB_nonneg; omega)
            (by have := hinv.activeB_le; omega) (by omega) (Int.le_refl _)
        have hpeak : ({ st with kvTok := st.kvTok + st.activeB }).uNonRecl cfg ≤
            cfg.effectiveCeiling := by
          unfold UmaState.uNonRecl; dsimp only; omega
        exact {
          activeB_nonneg := hinv.activeB_nonneg
          activeB_le := hinv.activeB_le
          kvTok_nonneg := by dsimp only; have := hinv.kvTok_nonneg; have := hinv.activeB_nonneg; omega
          kvTok_le := by dsimp only; have := hinv.activeB_le; omega
          sFix_nonneg := hinv.sFix_nonneg
          sFix_sticky := hinv.sFix_sticky
          uRecl_nonneg := hinv.uRecl_nonneg
          uNonRecl_safe := by
            show ({ st with kvTok := st.kvTok + st.activeB }).uNonRecl cfg ≤ cfg.effectiveCeiling
            exact hpeak
          wired_safe := by dsimp only; have := hinv.wired_safe; omega
          bucket_safe := by dsimp only; have := hinv.bucket_safe; omega
          hdyn_safe := by dsimp only; have := hinv.hdyn_safe; omega }
      · exact hinv
  | prefillAndDecode tok =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        have hslot : st.activeB * st.sFix ≤ cfg.bMax * cfg.sFixInit :=
          int_mul_le_mul_nonneg hinv.activeB_nonneg hinv.activeB_le hinv.sFix_nonneg hinv.sFix_sticky
        have hkv_add : (st.kvTok + tok + st.activeB) * cfg.bKv ≤
            (cfg.wHiFloor + cfg.chunkTok + cfg.bMax) * cfg.bKv :=
          int_mul_le_mul_nonneg
            (by have := hinv.kvTok_nonneg; have := hinv.activeB_nonneg; omega)
            (by have := hinv.activeB_le; omega) (by omega) (Int.le_refl _)
        have hpeak : ({ st with kvTok := st.kvTok + tok + st.activeB }).uNonRecl cfg + cfg.mPf ≤
            cfg.effectiveCeiling := by
          unfold UmaState.uNonRecl; dsimp only; omega
        exact {
          activeB_nonneg := hinv.activeB_nonneg
          activeB_le := hinv.activeB_le
          kvTok_nonneg := by dsimp only; have := hinv.kvTok_nonneg; have := hinv.activeB_nonneg; omega
          kvTok_le := by dsimp only; have := hinv.activeB_le; omega
          sFix_nonneg := hinv.sFix_nonneg
          sFix_sticky := hinv.sFix_sticky
          uRecl_nonneg := hinv.uRecl_nonneg
          uNonRecl_safe := by
            show ({ st with kvTok := st.kvTok + tok + st.activeB }).uNonRecl cfg ≤ cfg.effectiveCeiling
            omega
          wired_safe := by dsimp only; have := hinv.wired_safe; omega
          bucket_safe := by dsimp only; have := hinv.bucket_safe; omega
          hdyn_safe := by dsimp only; have := hinv.hdyn_safe; omega }
      · exact hinv
  | completeSlot newSFix freedKv =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        have hb' : 0 ≤ st.activeB - 1 := by omega
        have hb'_le : st.activeB - 1 ≤ cfg.bMax := by have := hinv.activeB_le; omega
        have hs'_le : newSFix ≤ cfg.sFixInit := by have := hinv.sFix_sticky; omega
        have hslot : (st.activeB - 1) * newSFix ≤ cfg.bMax * cfg.sFixInit :=
          int_mul_le_mul_nonneg hb' hb'_le hcond.2.1 hs'_le
        have hkv' : (st.kvTok - freedKv) * cfg.bKv ≤
            (cfg.wHiFloor + cfg.chunkTok + cfg.bMax) * cfg.bKv :=
          int_mul_le_mul_nonneg (by omega) (by have := hinv.kvTok_le; omega)
            (by omega) (Int.le_refl _)
        have hcomb : ({ st with
            activeB := st.activeB - 1
            sFix := newSFix
            kvTok := st.kvTok - freedKv }).uNonRecl cfg ≤ cfg.effectiveCeiling := by
          unfold UmaState.uNonRecl; dsimp only; omega
        exact {
          activeB_nonneg := hb'
          activeB_le := hb'_le
          kvTok_nonneg := by dsimp only; omega
          kvTok_le := by dsimp only; have := hinv.kvTok_le; omega
          sFix_nonneg := hcond.2.1
          sFix_sticky := hs'_le
          uRecl_nonneg := hinv.uRecl_nonneg
          uNonRecl_safe := by
            show ({ st with
              activeB := st.activeB - 1
              sFix := newSFix
              kvTok := st.kvTok - freedKv }).uNonRecl cfg ≤ cfg.effectiveCeiling
            exact hcomb
          wired_safe := by dsimp only; have := hinv.wired_safe; omega
          bucket_safe := by dsimp only; have := hinv.bucket_safe; omega
          hdyn_safe := by dsimp only; have := hinv.hdyn_safe; omega }
      · exact hinv
  | releaseKv tok =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        have hslot : st.activeB * st.sFix ≤ cfg.bMax * cfg.sFixInit :=
          int_mul_le_mul_nonneg hinv.activeB_nonneg hinv.activeB_le hinv.sFix_nonneg hinv.sFix_sticky
        have hkv' : (st.kvTok - tok) * cfg.bKv ≤
            (cfg.wHiFloor + cfg.chunkTok + cfg.bMax) * cfg.bKv :=
          int_mul_le_mul_nonneg (by omega) (by have := hinv.kvTok_le; omega)
            (by omega) (Int.le_refl _)
        have hcomb : ({ st with kvTok := st.kvTok - tok }).uNonRecl cfg ≤ cfg.effectiveCeiling := by
          unfold UmaState.uNonRecl; dsimp only; omega
        exact {
          activeB_nonneg := hinv.activeB_nonneg
          activeB_le := hinv.activeB_le
          kvTok_nonneg := by dsimp only; omega
          kvTok_le := by dsimp only; have := hinv.kvTok_le; omega
          sFix_nonneg := hinv.sFix_nonneg
          sFix_sticky := hinv.sFix_sticky
          uRecl_nonneg := hinv.uRecl_nonneg
          uNonRecl_safe := by
            show ({ st with kvTok := st.kvTok - tok }).uNonRecl cfg ≤ cfg.effectiveCeiling
            exact hcomb
          wired_safe := by dsimp only; have := hinv.wired_safe; omega
          bucket_safe := by dsimp only; have := hinv.bucket_safe; omega
          hdyn_safe := by dsimp only; have := hinv.hdyn_safe; omega }
      · exact hinv
  | reclaimCache bytes =>
      simp only [umaStepWith]
      split
      · rename_i hcond
        exact { hinv with
          uRecl_nonneg := by dsimp only; omega
          uNonRecl_safe := hinv.uNonRecl_safe }
      · exact hinv

theorem u7_2_two_cap_uma_inductive_safety (cfg : UmaConfig) (hvalid : cfg.Valid)
    (st₀ : UmaState) (h0 : UmaSafeInv cfg st₀) (tr : List UmaAction) :
    UmaSafeInv cfg (tr.foldl (umaStep cfg) st₀) :=
  invariant_induction (UmaSafeInv cfg) (umaStep cfg) (umaStep_preserves cfg hvalid) tr st₀ h0

/-- Realistic `24 GiB` host configuration reused across reachability and `ceil(W_hi)` witnesses:
`wiredCap = 18_554_258_718`, `bucketCap = 18_720_000_000`, `hDyn = 18_500_000_001` (`effectiveCeiling`),
`baseFootprint = 14_920_000_000`, `rem = 3_353_600_001`, `wHiFloor = 33_536`, `wHiCeil = 33_537`. -/
private def cfg24Witness : UmaConfig := {
  ramGib := 24
  recMaxBytes := 0
  bucket := .gb24
  pct := .pct78
  hDyn := 18500000001
  weights := 14000000000
  ioAccel := 200000000
  aneHeap := 100000000
  mPf := 200000000
  chunkTok := 256
  bMax := 8
  bKv := 100000
  sFixInit := 40000000
  scratchMax := 300000000
  nonWiredBytes := 100000000
}

private theorem cfg24_wiredCap : cfg24Witness.wiredCap = 18554258718 := by decide
private theorem cfg24_bucketCap : cfg24Witness.bucketCap = 18720000000 := by decide
private theorem cfg24_eff : cfg24Witness.effectiveCeiling = 18500000001 := by
  unfold UmaConfig.effectiveCeiling; rw [cfg24_wiredCap, cfg24_bucketCap]; decide
private theorem cfg24_base : cfg24Witness.baseFootprint = 14920000000 := by decide
private theorem cfg24_wHiFloor : cfg24Witness.wHiFloor = 33536 := by
  unfold UmaConfig.wHiFloor; rw [cfg24_eff, cfg24_base]; decide
private theorem cfg24_wHiCeil : cfg24Witness.wHiCeil = 33537 := by
  unfold UmaConfig.wHiCeil; rw [cfg24_eff, cfg24_base]; decide

private theorem cfg24Witness_valid : cfg24Witness.Valid :=
  ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide,
   by rw [cfg24_wHiFloor]; decide⟩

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
      ∃ stHi : UmaState,
        UmaSafeInv cfg stHi ∧ stHi.activeB = cfg.bMax ∧ stHi.kvTok = cfg.wHiFloor ∧
        let stAfter := umaStep cfg stHi (.prefillAndDecode cfg.chunkTok)
        let stGated := umaStep cfg stAfter .decodeStep
        let stRecov := umaStep cfg stGated (.releaseKv (cfg.chunkTok + cfg.bMax))
        cfg.wHiFloor < stAfter.kvTok ∧
        stGated = stAfter ∧
        stRecov.kvTok = cfg.wHiFloor ∧
        UmaSafeInv cfg stAfter ∧ UmaSafeInv cfg stRecov) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro cfg st; unfold UmaState.uTotal; omega
  · intro cfg st bytes h0 hle
    simp only [umaStep, umaStepWith, h0, hle, and_self, ↓reduceIte]
    unfold UmaState.uTotal UmaState.uNonRecl
    dsimp only
    constructor <;> omega
  · intro cfg st hb hkv _
    simp only [umaStep, umaStepWith, hb, hkv, and_self, ↓reduceIte]
  · let st₀ : UmaState := {
      activeB := 0
      kvTok := 0
      sFix := 40000000
      uRecl := 4000000000
      wiredPeak := 14500000000
      combinedPeak := 14600000000
      uPeak := 14600000000
    }
    have h0 : UmaSafeInv cfg24Witness st₀ :=
      ⟨by decide, by decide, by decide, by rw [cfg24_wHiFloor]; decide, by decide, by decide,
       by decide, by rw [cfg24_eff]; decide, by rw [cfg24_wiredCap]; decide,
       by rw [cfg24_bucketCap]; decide, by decide⟩
    have h1 := umaStep_preserves cfg24Witness cfg24Witness_valid st₀ .admitSlot h0
    have h2 := umaStep_preserves cfg24Witness cfg24Witness_valid _ (.reclaimCache 3500000000) h1
    have h3 := umaStep_preserves cfg24Witness cfg24Witness_valid _ (.prefillChunk 256) h2
    have h4 := umaStep_preserves cfg24Witness cfg24Witness_valid _ .decodeStep h3
    have h5 := umaStep_preserves cfg24Witness cfg24Witness_valid _ (.prefillAndDecode 256) h4
    have h6 := umaStep_preserves cfg24Witness cfg24Witness_valid _ (.releaseKv 14) h5
    have h7 := umaStep_preserves cfg24Witness cfg24Witness_valid _ (.completeSlot 30000000 500) h6
    let s1 : UmaState := {
      activeB := 1, kvTok := 0, sFix := 40000000, uRecl := 4000000000,
      wiredPeak := 14540000000, combinedPeak := 14640000000, uPeak := 14640000000
    }
    let s2 : UmaState := { s1 with uRecl := 500000000 }
    let s3 : UmaState := {
      activeB := 1, kvTok := 256, sFix := 40000000, uRecl := 500000000,
      wiredPeak := 14765600000, combinedPeak := 14865600000, uPeak := 14865600000
    }
    let s4 : UmaState := { s3 with kvTok := 257 }
    let s5 : UmaState := {
      activeB := 1, kvTok := 514, sFix := 40000000, uRecl := 500000000,
      wiredPeak := 14791400000, combinedPeak := 14891400000, uPeak := 14891400000
    }
    let s6 : UmaState := { s5 with kvTok := 500 }
    let s7 : UmaState := {
      activeB := 0, kvTok := 0, sFix := 30000000, uRecl := 500000000,
      wiredPeak := 14791400000, combinedPeak := 14891400000, uPeak := 14891400000
    }
    have hs1 : umaStep cfg24Witness st₀ .admitSlot = s1 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hs2 : umaStep cfg24Witness s1 (.reclaimCache 3500000000) = s2 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hs3 : umaStep cfg24Witness s2 (.prefillChunk 256) = s3 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hs4 : umaStep cfg24Witness s3 .decodeStep = s4 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hs5 : umaStep cfg24Witness s4 (.prefillAndDecode 256) = s5 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hs6 : umaStep cfg24Witness s5 (.releaseKv 14) = s6 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hs7 : umaStep cfg24Witness s6 (.completeSlot 30000000 500) = s7 := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    let stHi : UmaState := {
      activeB := 8
      kvTok := 33536
      sFix := 40000000
      uRecl := 0
      wiredPeak := 18173600000
      combinedPeak := 18273600000
      uPeak := 18273600000
    }
    have hHi : UmaSafeInv cfg24Witness stHi :=
      ⟨by decide, by decide, by decide, by rw [cfg24_wHiFloor]; decide, by decide, by decide,
       by decide, by rw [cfg24_eff]; decide, by rw [cfg24_wiredCap]; decide,
       by rw [cfg24_bucketCap]; decide, by decide⟩
    have hAfter : UmaSafeInv cfg24Witness
        (umaStep cfg24Witness stHi (.prefillAndDecode cfg24Witness.chunkTok)) :=
      umaStep_preserves cfg24Witness cfg24Witness_valid stHi (.prefillAndDecode cfg24Witness.chunkTok) hHi
    have hGated : UmaSafeInv cfg24Witness
        (umaStep cfg24Witness (umaStep cfg24Witness stHi (.prefillAndDecode cfg24Witness.chunkTok)) .decodeStep) :=
      umaStep_preserves cfg24Witness cfg24Witness_valid _ .decodeStep hAfter
    have hRecov : UmaSafeInv cfg24Witness
        (umaStep cfg24Witness
          (umaStep cfg24Witness (umaStep cfg24Witness stHi (.prefillAndDecode cfg24Witness.chunkTok)) .decodeStep)
          (.releaseKv (cfg24Witness.chunkTok + cfg24Witness.bMax))) :=
      umaStep_preserves cfg24Witness cfg24Witness_valid _ (.releaseKv (cfg24Witness.chunkTok + cfg24Witness.bMax)) hGated
    let sAfter : UmaState := {
      activeB := 8, kvTok := 33800, sFix := 40000000, uRecl := 0,
      wiredPeak := 18400000000, combinedPeak := 18500000000, uPeak := 18500000000
    }
    let sRecov : UmaState := { sAfter with kvTok := 33536 }
    have hsAfter : umaStep cfg24Witness stHi (.prefillAndDecode cfg24Witness.chunkTok) = sAfter := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hsGated : umaStep cfg24Witness sAfter .decodeStep = sAfter := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    have hsRecov : umaStep cfg24Witness sAfter (.releaseKv (cfg24Witness.chunkTok + cfg24Witness.bMax)) = sRecov := by
      unfold umaStep; rw [cfg24_wHiFloor]; decide
    refine ⟨cfg24Witness, st₀, rfl, rfl, cfg24Witness_valid, h0, by decide,
      by rw [hs1],
      by rw [hs1, hs2],
      by rw [hs1, hs2]; decide,
      by rw [hs1, hs2]; decide,
      by rw [hs1, hs2, hs3],
      by rw [hs1, hs2, hs3]; decide,
      by rw [hs1, hs2, hs3, hs4],
      by rw [hs1, hs2, hs3, hs4, hs5],
      by rw [hs1, hs2, hs3, hs4, hs5]; decide,
      by rw [hs1, hs2, hs3, hs4, hs5]; decide,
      by rw [hs1, hs2, hs3, hs4, hs5]; decide,
      by rw [hs1, hs2, hs3, hs4, hs5, hs6],
      by rw [hs1, hs2, hs3, hs4, hs5, hs6, hs7],
      by rw [hs1, hs2, hs3, hs4, hs5, hs6, hs7],
      by rw [hs1, hs2, hs3, hs4, hs5, hs6, hs7],
      h7,
      ⟨stHi, hHi, rfl, by rw [cfg24_wHiFloor],
        by rw [cfg24_wHiFloor, hsAfter]; decide,
        by rw [hsAfter, hsGated],
        by rw [cfg24_wHiFloor, hsAfter, hsGated, hsRecov],
        hAfter, hRecov⟩⟩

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
      7 * (70000000 : Int) - 8 * (40000000 : Int) = 170000000) := by
  refine ⟨?_, ?_⟩
  · -- Concrete `24 GiB` `ceil(W_hi)` swap breach executed via `umaStepWith ... (.prefillAndDecode 256)`:
    -- `hDyn = 18_500_000_001`, `baseFootprint = 14_920_000_000`, `mPf = 200_000_000`,
    -- `(chunkTok + bMax) * bKv = 264 * 100_000 = 26_400_000`, `rem = 3_353_600_001`,
    -- `wHiFloor = 33_536`, `wHiCeil = 33_537`.
    -- Floored step peak = `18_500_000_000 ≤ 18_500_000_001`;
    -- Ceiled step peak  = `18_500_100_000 > 18_500_000_001`!
    let stFloor : UmaState := {
      activeB := 8
      kvTok := 33536
      sFix := 40000000
      uRecl := 0
      wiredPeak := 18173600000
      combinedPeak := 18273600000
      uPeak := 18273600000
    }
    let stCeil : UmaState := { stFloor with kvTok := 33537 }
    have hFloor : UmaSafeInv cfg24Witness stFloor :=
      ⟨by decide, by decide, by decide, by rw [cfg24_wHiFloor]; decide, by decide, by decide,
       by decide, by rw [cfg24_eff]; decide, by rw [cfg24_wiredCap]; decide,
       by rw [cfg24_bucketCap]; decide, by decide⟩
    refine ⟨cfg24Witness, stFloor, stCeil, cfg24Witness_valid,
      by rw [cfg24_eff]; rfl,
      by rw [cfg24_wHiCeil, cfg24_wHiFloor]; decide,
      hFloor, rfl, rfl, by rw [cfg24_wHiFloor], by rw [cfg24_wHiCeil],
      by simp only [umaStep, cfg24_wHiFloor]; decide,
      by simp only [cfg24_wHiCeil]; decide⟩
  · -- Concrete downward `ef4 -> FP32` spike (`B: 8 -> 7`, `+170 MB`), all byte terms nonnegative:
    -- `weights = 17_000_000_000`, `kvBytes = 10_000_000`, `scratch = 100_000_000`,
    -- `ioAccel = 0`, `aneHeap = 0`, `hDyn = 17_550_000_000`
    -- `peakAt8 = 17_000M + 8*(10M+40M) + 100M = 17_500M ≤ 17_550M`
    -- `peakAt7 = 17_000M + 7*(10M+70M) + 100M = 17_660M > 17_550M`!
    refine ⟨17000000000, 10000000, 100000000, 0, 0, 17550000000,
      by decide, by decide, by decide, by decide, by decide, by decide,
      by decide, by decide, by decide⟩

/-! ### Group 5: Rescued `H7.2(1)` Proofs — Cyclic Sub-`kL` LRU Exact `0%` Hit Rate -/

private theorem mem_revWindow_iff {α : Type} (trace : Nat → α) (t₀ : Nat) :
    ∀ (m : Nat) (x : α), x ∈ revWindow trace t₀ m ↔ ∃ i < m, trace (t₀ + i) = x
  | 0, x => by simp [revWindow]
  | m + 1, x => by
      simp only [revWindow, List.mem_cons, mem_revWindow_iff trace t₀ m]
      constructor
      · intro h
        rcases h with rfl | ⟨i, hi, hix⟩
        · exact ⟨m, by omega, rfl⟩
        · exact ⟨i, by omega, hix⟩
      · intro ⟨i, hi, hix⟩
        by_cases hEq : i = m
        · subst hEq; exact Or.inl hix.symm
        · exact Or.inr ⟨i, by omega, hix⟩

private theorem revWindow_length {α : Type} (trace : Nat → α) (t₀ : Nat) :
    ∀ m : Nat, (revWindow trace t₀ m).length = m
  | 0 => rfl
  | m + 1 => by simp [revWindow, revWindow_length trace t₀ m]

private theorem list_erase_append_of_not_mem {α : Type} [DecidableEq α] :
    ∀ (l₁ l₂ : List α) (x : α), x ∉ l₁ → (l₁ ++ l₂).erase x = l₁ ++ l₂.erase x
  | [], _, _, _ => rfl
  | a :: l₁, l₂, x, hnot => by
      have hne : a ≠ x := fun h => hnot (by simp [h])
      have hnot' : x ∉ l₁ := fun h => hnot (by simp [h])
      have hbeq : (a == x) = false := beq_false_of_ne hne
      simp only [List.cons_append, List.erase_cons, hbeq, Bool.false_eq_true, ↓reduceIte]
      rw [list_erase_append_of_not_mem l₁ l₂ x hnot']

private theorem lruStateAt_prefix_revWindow {α : Type} [DecidableEq α]
    (S : Nat) (c₀ : List α) (trace : Nat → α) (t₀ : Nat) :
    ∀ m ≤ S,
      (∀ i j : Nat, i < m → j < m → i ≠ j → trace (t₀ + i) ≠ trace (t₀ + j)) →
      ∃ rest : List α, lruStateAt S c₀ trace (t₀ + m) = revWindow trace t₀ m ++ rest := by
  intro m hm hdist
  induction m with
  | zero =>
      exact ⟨lruStateAt S c₀ trace t₀, by simp [revWindow]⟩
  | succ m ih =>
      obtain ⟨rest, hrest⟩ := ih (by omega) (fun i j hi hj hne => hdist i j (by omega) (by omega) hne)
      have hnot : trace (t₀ + m) ∉ revWindow trace t₀ m := by
        intro hmem
        obtain ⟨i, hi, hieq⟩ := (mem_revWindow_iff trace t₀ m _).mp hmem
        exact hdist i m (by omega) (by omega) (by omega) hieq
      have hstep : lruStateAt S c₀ trace (t₀ + (m + 1)) =
          (trace (t₀ + m) :: (revWindow trace t₀ m ++ rest).erase (trace (t₀ + m))).take S := by
        have heq : t₀ + (m + 1) = (t₀ + m) + 1 := by omega
        rw [heq]
        simp only [lruStateAt, lruStep, hrest]
      rw [list_erase_append_of_not_mem _ _ _ hnot] at hstep
      have hcons : trace (t₀ + m) :: (revWindow trace t₀ m ++ rest.erase (trace (t₀ + m))) =
          revWindow trace t₀ (m + 1) ++ rest.erase (trace (t₀ + m)) := rfl
      rw [hcons, List.take_append] at hstep
      have hlen : (revWindow trace t₀ (m + 1)).length = m + 1 := revWindow_length trace t₀ (m + 1)
      have htake_eq : (revWindow trace t₀ (m + 1)).take S = revWindow trace t₀ (m + 1) :=
        List.take_of_length_le (by omega)
      rw [htake_eq] at hstep
      exact ⟨(rest.erase (trace (t₀ + m))).take (S - (revWindow trace t₀ (m + 1)).length), hstep⟩

private theorem lruStateAt_length_le {α : Type} [DecidableEq α]
    (S : Nat) (c₀ : List α) (hc₀ : c₀.length ≤ S) (trace : Nat → α) :
    ∀ t : Nat, (lruStateAt S c₀ trace t).length ≤ S
  | 0 => hc₀
  | t + 1 => by
      simp only [lruStateAt, lruStep]
      exact List.length_take_le _ _

theorem h7_2_lru_distinct_window_state {α : Type} [DecidableEq α]
    (S : Nat) (c₀ : List α) (hc₀ : c₀.length ≤ S) (trace : Nat → α) (t₀ : Nat)
    (hdist : ∀ i j : Nat, i < S → j < S → i ≠ j → trace (t₀ + i) ≠ trace (t₀ + j)) :
    lruStateAt S c₀ trace (t₀ + S) = revWindow trace t₀ S := by
  obtain ⟨rest, hrest⟩ := lruStateAt_prefix_revWindow S c₀ trace t₀ S (Nat.le_refl S) hdist
  have hlen_le := lruStateAt_length_le S c₀ hc₀ trace (t₀ + S)
  rw [hrest, List.length_append, revWindow_length] at hlen_le
  have hrest_nil : rest = [] := List.eq_nil_of_length_eq_zero (by omega)
  rw [hrest, hrest_nil, List.append_nil]

private theorem periodic_mod {α : Type} (P : Nat) (_hP : 0 < P) (trace : Nat → α)
    (hper : ∀ t : Nat, trace (t + P) = trace t) :
    ∀ t : Nat, trace t = trace (t % P) := by
  intro t
  have hdiv : t = t % P + P * (t / P) := by
    have := Nat.div_add_mod t P; omega
  have hmul : ∀ q : Nat, trace (t % P + P * q) = trace (t % P) := by
    intro q
    induction q with
    | zero => simp
    | succ q ih =>
        have heq : t % P + P * (q + 1) = (t % P + P * q) + P := by
          rw [Nat.mul_succ]; omega
        rw [heq, hper, ih]
  have hres := hmul (t / P)
  rw [← hdiv] at hres
  exact hres

private theorem periodic_distinct_window {α : Type} (P : Nat) (hP : 0 < P) (trace : Nat → α)
    (hper : ∀ t : Nat, trace (t + P) = trace t)
    (hdist : ∀ i j : Nat, i < P → j < P → i ≠ j → trace i ≠ trace j)
    (t₀ i j : Nat) (hi : i < P) (hj : j < P) (hne : i ≠ j) :
    trace (t₀ + i) ≠ trace (t₀ + j) := by
  rw [periodic_mod P hP trace hper (t₀ + i), periodic_mod P hP trace hper (t₀ + j)]
  apply hdist _ _ (Nat.mod_lt _ hP) (Nat.mod_lt _ hP)
  intro hmod
  -- If (t₀ + i) % P = (t₀ + j) % P with i, j < P, then i = j!
  have hqi := Nat.div_add_mod (t₀ + i) P
  have hqj := Nat.div_add_mod (t₀ + j) P
  -- Suppose without loss of generality i < j; then 0 < j - i < P and P ∣ (j - i), contradiction!
  have hdiff_ne : i < j ∨ j < i := Nat.lt_or_gt_of_ne hne
  rcases hdiff_ne with hij | hji
  · have hmul : P * ((t₀ + j) / P - (t₀ + i) / P) = j - i := by
      have : P * ((t₀ + j) / P) - P * ((t₀ + i) / P) = j - i := by omega
      rw [← Nat.mul_sub] at this; exact this
    have hq_pos : 1 ≤ (t₀ + j) / P - (t₀ + i) / P := by
      by_cases h0 : 1 ≤ (t₀ + j) / P - (t₀ + i) / P
      · exact h0
      · have h0' : (t₀ + j) / P - (t₀ + i) / P = 0 := by omega
        rw [h0', Nat.mul_zero] at hmul; omega
    have hge : P ≤ P * ((t₀ + j) / P - (t₀ + i) / P) := Nat.le_mul_of_pos_right P (by omega)
    omega
  · have hmul : P * ((t₀ + i) / P - (t₀ + j) / P) = i - j := by
      have : P * ((t₀ + i) / P) - P * ((t₀ + j) / P) = i - j := by omega
      rw [← Nat.mul_sub] at this; exact this
    have hq_pos : 1 ≤ (t₀ + i) / P - (t₀ + j) / P := by
      by_cases h0 : 1 ≤ (t₀ + i) / P - (t₀ + j) / P
      · exact h0
      · have h0' : (t₀ + i) / P - (t₀ + j) / P = 0 := by omega
        rw [h0', Nat.mul_zero] at hmul; omega
    have hge : P ≤ P * ((t₀ + i) / P - (t₀ + j) / P) := Nat.le_mul_of_pos_right P (by omega)
    omega

private theorem lruStateAt_empty_eq_revWindow {α : Type} [DecidableEq α]
    (S : Nat) (trace : Nat → α) :
    ∀ t ≤ S,
      (∀ i j : Nat, i < t → j < t → i ≠ j → trace i ≠ trace j) →
      lruStateAt S [] trace t = revWindow trace 0 t := by
  intro t ht hdist
  obtain ⟨rest, hrest⟩ := lruStateAt_prefix_revWindow S [] trace 0 t ht
    (fun i j hi hj hne => by simpa using hdist i j hi hj hne)
  have hlen_le : ∀ m : Nat, (lruStateAt S [] trace m).length ≤ m := by
    intro m
    induction m with
    | zero => simp [lruStateAt]
    | succ m ihm =>
        simp only [lruStateAt, lruStep]
        have h1 : ((trace m :: (lruStateAt S [] trace m).erase (trace m)).take S).length ≤
            (trace m :: (lruStateAt S [] trace m).erase (trace m)).length := by
          rw [List.length_take]; exact Nat.min_le_right _ _
        have h2 : ((lruStateAt S [] trace m).erase (trace m)).length ≤ (lruStateAt S [] trace m).length :=
          List.length_erase_le
        simp only [List.length_cons] at h1
        omega
  have hlen := hlen_le t
  simp only [Nat.zero_add] at hrest
  rw [hrest, List.length_append, revWindow_length] at hlen
  have hrest_nil : rest = [] := List.eq_nil_of_length_eq_zero (by omega)
  rw [hrest, hrest_nil, List.append_nil]

private theorem lruHitCount_zero_of_all_miss {α : Type} [DecidableEq α]
    (S : Nat) (c₀ : List α) (trace : Nat → α) (start : Nat)
    (hmiss : ∀ n : Nat, lruHitAt S c₀ trace (start + n) = false) :
    ∀ N : Nat, lruHitCount S c₀ trace start N = 0
  | 0 => rfl
  | N + 1 => by
      simp only [lruHitCount, lruHitCount_zero_of_all_miss S c₀ trace start hmiss N, hmiss N]
      rfl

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
      (∀ N : Nat, lruHitCount S [] (moeCyclicTrace L k expertAt) 0 N = 0)) := by
  have hgen : ∀ {α : Type} [DecidableEq α] (S P : Nat) (c₀ : List α) (trace : Nat → α),
      c₀.length ≤ S → S < P →
      (∀ t : Nat, trace (t + P) = trace t) →
      (∀ i j : Nat, i < P → j < P → i ≠ j → trace i ≠ trace j) →
      (∀ t : Nat, S ≤ t → lruHitAt S c₀ trace t = false) ∧
      (∀ N : Nat, lruHitCount S c₀ trace S N = 0) ∧
      (∀ t : Nat, lruHitAt S [] trace t = false) ∧
      (∀ N : Nat, lruHitCount S [] trace 0 N = 0) := by
    intro α _ S P c₀ trace hc₀ hSP hper hdist
    have hP : 0 < P := by omega
    have hpost : ∀ (c : List α), c.length ≤ S → ∀ t : Nat, S ≤ t → lruHitAt S c trace t = false := by
      intro c hc t ht
      let t₀ := t - S
      have ht_eq : t = t₀ + S := by omega
      have hstate : lruStateAt S c trace t = revWindow trace t₀ S := by
        rw [ht_eq]
        exact h7_2_lru_distinct_window_state S c hc trace t₀
          (fun i j hi hj hne => periodic_distinct_window P hP trace hper hdist t₀ i j (by omega) (by omega) hne)
      unfold lruHitAt lruStep
      rw [hstate]
      have hnot : trace t ∉ revWindow trace t₀ S := by
        intro hmem
        obtain ⟨i, hi, hieq⟩ := (mem_revWindow_iff trace t₀ S _).mp hmem
        rw [ht_eq] at hieq
        exact periodic_distinct_window P hP trace hper hdist t₀ i S (by omega) hSP (by omega) hieq
      cases hc_eq : (revWindow trace t₀ S).contains (trace t)
      · rfl
      · exact absurd (List.contains_iff_mem.mp hc_eq) hnot
    have hmiss_post := hpost c₀ hc₀
    have hmiss_all_empty : ∀ t : Nat, lruHitAt S [] trace t = false := by
      intro t
      by_cases ht : S ≤ t
      · exact hpost [] (Nat.zero_le S) t ht
      · have hstate := lruStateAt_empty_eq_revWindow S trace t (by omega)
          (fun i j hi hj hne => hdist i j (by omega) (by omega) hne)
        unfold lruHitAt lruStep
        rw [hstate]
        have hnot : trace t ∉ revWindow trace 0 t := by
          intro hmem
          obtain ⟨i, hi, hieq⟩ := (mem_revWindow_iff trace 0 t _).mp hmem
          simp only [Nat.zero_add] at hieq
          exact hdist i t (by omega) (by omega) (by omega) hieq
        cases hc_eq : (revWindow trace 0 t).contains (trace t)
        · rfl
        · exact absurd (List.contains_iff_mem.mp hc_eq) hnot
    refine ⟨hmiss_post,
      lruHitCount_zero_of_all_miss S c₀ trace S (fun n => hmiss_post (S + n) (by omega)),
      hmiss_all_empty,
      lruHitCount_zero_of_all_miss S [] trace 0 (fun n => hmiss_all_empty (0 + n))⟩
  refine ⟨hgen, ?_⟩
  intro L k S expertAt c₀ hc₀ hL hk hSkL hexp
  have hper : ∀ t : Nat, moeCyclicTrace L k expertAt (t + k * L) = moeCyclicTrace L k expertAt t := by
    intro t
    unfold moeCyclicTrace
    have hdiv : (t + k * L) / k = t / k + L := by
      rw [Nat.add_mul_div_left t L hk]
    have hmod_k : (t + k * L) % k = t % k := by
      rw [Nat.add_mul_mod_self_left]
    have hmod_L : (t / k + L) % L = t / k % L := by
      rw [Nat.add_mod_right]
    rw [hdiv, hmod_L, hmod_k]
  have hdist : ∀ i j : Nat, i < k * L → j < k * L → i ≠ j →
      moeCyclicTrace L k expertAt i ≠ moeCyclicTrace L k expertAt j := by
    intro i j hi hj hne heq
    unfold moeCyclicTrace at heq
    have hdiv_i : i / k < L := (Nat.div_lt_iff_lt_mul hk).mpr (by rw [Nat.mul_comm]; exact hi)
    have hdiv_j : j / k < L := (Nat.div_lt_iff_lt_mul hk).mpr (by rw [Nat.mul_comm]; exact hj)
    have hlayer_eq : (i / k) % L = (j / k) % L := congrArg Prod.fst heq
    rw [Nat.mod_eq_of_lt hdiv_i, Nat.mod_eq_of_lt hdiv_j] at hlayer_eq
    have hexp_eq : expertAt ((i / k) % L) (i % k) = expertAt ((j / k) % L) (j % k) :=
      congrArg Prod.snd heq
    rw [Nat.mod_eq_of_lt hdiv_i, Nat.mod_eq_of_lt hdiv_j, hlayer_eq] at hexp_eq
    have hmod_ne : i % k ≠ j % k := by
      intro hmod_eq
      have h1 := Nat.div_add_mod i k
      have h2 := Nat.div_add_mod j k
      exact hne (by rw [← h1, ← h2, hlayer_eq, hmod_eq])
    exact hexp (j / k) hdiv_j (i % k) (j % k) (Nat.mod_lt i hk) (Nat.mod_lt j hk) hmod_ne hexp_eq
  obtain ⟨h1, h2, _, h4⟩ := hgen S (k * L) c₀ (moeCyclicTrace L k expertAt) hc₀ hSkL hper hdist
  exact ⟨h1, h2, h4⟩
