import BW16InteriorMomentDefs

namespace BW16Half2

private noncomputable def shift (k u : Fin 16 → ℝ) (a : ℝ) : Fin 16 → ℝ := fun i => k i + a*u i

private theorem dot_shift (v : Vec16I) (k u : Fin 16 → ℝ) (a : ℝ) :
    dot16R v (shift k u a) = dot16R v k + a*dot16R v u := by
  dsimp [dot16R, shift]
  ring

private theorem norm_shift (k u : Fin 16 → ℝ) (a : ℝ) :
    normSqR (shift k u a) = normSqR k + 2*a*inner16R k u + a^2*normSqR u := by
  dsimp [normSqR, inner16R, shift]
  ring

private noncomputable def moment (s : List Vec16I) (k : Fin 16 → ℝ) (e : Nat) :=
  (s.map (fun v => (dot16R v k)^e)).sum

private theorem pol4 (s : List Vec16I) (k u : Fin 16 → ℝ) :
    12 * (s.map (fun v => (dot16R v k)^2*(dot16R v u)^2)).sum =
      moment s (shift k u 1) 4 + moment s (shift k u (-1)) 4 - 2*moment s k 4 - 2*moment s u 4 := by
  induction s with
  | nil => simp [moment]
  | cons v vs ih =>
    simp only [moment, List.map_cons, List.sum_cons, dot_shift] at *
    linarith only [ih]

private theorem pol6 (s : List Vec16I) (k u : Fin 16 → ℝ) :
    360 * (s.map (fun v => (dot16R v k)^4*(dot16R v u)^2)).sum =
      16*(moment s (shift k u 1) 6 + moment s (shift k u (-1)) 6)
      - (moment s (shift k u 2) 6 + moment s (shift k u (-2)) 6)
      - 30*moment s k 6 + 96*moment s u 6 := by
  induction s with
  | nil => simp [moment]
  | cons v vs ih =>
    simp only [moment, List.map_cons, List.sum_cons, dot_shift] at *
    linarith only [ih]

theorem interiorMoments_of_powers (s : List Vec16I) (n l : ℝ)
    (m2 : ∀ k, (s.map (fun v => (dot16R v k)^2)).sum = n*l/16*normSqR k)
    (m4 : ∀ k, (s.map (fun v => (dot16R v k)^4)).sum = 3*n*l^2/(16*18)*(normSqR k)^2)
    (m6 : ∀ k, (s.map (fun v => (dot16R v k)^6)).sum = 15*n*l^3/(16*18*20)*(normSqR k)^3) :
    InteriorShellMoments s n l := by
  refine ⟨m2,m4,m6,?_,?_⟩
  · intro k u
    have h := pol4 s k u
    simp only [moment, m4, norm_shift] at h
    linarith only [h]
  · intro k u
    have h := pol6 s k u
    simp only [moment, m6, norm_shift] at h
    linarith only [h]

end BW16Half2
