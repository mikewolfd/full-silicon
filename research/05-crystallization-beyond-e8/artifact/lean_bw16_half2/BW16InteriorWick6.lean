import BW16InteriorWickBase
import BW16InteriorTensorDefs

noncomputable section

namespace BW16Half2
open WickPairing

private abbrev Labels := Fin 16 × Fin 16 × Fin 16
private abbrev TensorIndex := Fin 6 → Fin 16

private def pair012345 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.1, a.2.1, a.2.1, a.2.2, a.2.2], fun i => (i 0, i 2, i 4), fun _ => rfl⟩

private def pair012435 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.1, a.2.1, a.2.2, a.2.1, a.2.2], fun i => (i 0, i 2, i 3), fun _ => rfl⟩

private def pair012534 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.1, a.2.1, a.2.2, a.2.2, a.2.1], fun i => (i 0, i 2, i 3), fun _ => rfl⟩

private def pair021345 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.1, a.2.1, a.2.2, a.2.2], fun i => (i 0, i 1, i 4), fun _ => rfl⟩

private def pair021435 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.1, a.2.2, a.2.1, a.2.2], fun i => (i 0, i 1, i 3), fun _ => rfl⟩

private def pair021534 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.1, a.2.2, a.2.2, a.2.1], fun i => (i 0, i 1, i 3), fun _ => rfl⟩

private def pair031245 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.1, a.1, a.2.2, a.2.2], fun i => (i 0, i 1, i 4), fun _ => rfl⟩

private def pair031425 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.2, a.1, a.2.1, a.2.2], fun i => (i 0, i 1, i 2), fun _ => rfl⟩

private def pair031524 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.2, a.1, a.2.2, a.2.1], fun i => (i 0, i 1, i 2), fun _ => rfl⟩

private def pair041235 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.1, a.2.2, a.1, a.2.2], fun i => (i 0, i 1, i 3), fun _ => rfl⟩

private def pair041325 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.2, a.2.1, a.1, a.2.2], fun i => (i 0, i 1, i 2), fun _ => rfl⟩

private def pair041523 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.2, a.2.2, a.1, a.2.1], fun i => (i 0, i 1, i 2), fun _ => rfl⟩

private def pair051234 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.1, a.2.2, a.2.2, a.1], fun i => (i 0, i 1, i 3), fun _ => rfl⟩

private def pair051324 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.2, a.2.1, a.2.2, a.1], fun i => (i 0, i 1, i 2), fun _ => rfl⟩

private def pair051423 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2.1, a.2.2, a.2.2, a.2.1, a.1], fun i => (i 0, i 1, i 2), fun _ => rfl⟩

private def diagrams : List (Map Labels TensorIndex) := [pair012345, pair012435, pair012534, pair021345, pair021435, pair021534, pair031245, pair031425, pair031524, pair041235, pair041325, pair041523, pair051234, pair051324, pair051423]

noncomputable def wick6 (i : Fin 6 → Fin 16) : ℝ := tensor diagrams i

private def multiplicity (a : Labels) : ℝ := 1 + (if a.1 = a.2.1 then 2 else 0) + (if a.1 = a.2.2 then 2 else 0) +
    (if a.2.1 = a.2.2 then 2 else 0) + (if a.1 = a.2.1 then if a.2.1 = a.2.2 then 8 else 0 else 0)

private theorem multiplicity_total : (∑ a : Labels, multiplicity a) = 5760 := by
  classical
  simp only [multiplicity, Labels, Fintype.sum_prod_type, Finset.sum_add_distrib]
  norm_num [Finset.sum_ite_irrel, Finset.sum_const]
  have h (x y : Fin 16) : (∑ _z : Fin 16, if x = y then (2:ℝ) else 0) =
      (if x = y then 32 else 0) := by split_ifs <;> norm_num
  simp_rw [h]
  norm_num

private def productSquares (k : Fin 16 → ℝ) (a : Labels) : ℝ := (k a.1)^2 * ((k a.2.1)^2 * (k a.2.2)^2)

private theorem productSquares_total (k : Fin 16 → ℝ) : (∑ a : Labels, productSquares k a) = (normSqR k)^3 := by
  simp only [productSquares, Labels, Fintype.sum_prod_type, ← Finset.mul_sum, ← Finset.sum_mul, square_sum]
  <;> ring

private theorem moment_at (m : Map Labels TensorIndex) (hm : m ∈ diagrams) (k : Fin 16 → ℝ) (a : Labels) :
    interiorTensorPower 3 k (m.embed a) = productSquares k a := by
  rcases a with ⟨x, y, z⟩
  simp only [diagrams, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp [interiorTensorPower, Fin.prod_univ_six, productSquares, pair012345, pair012435, pair012534, pair021345, pair021435, pair021534, pair031245, pair031425, pair031524, pair041235, pair041325, pair041523, pair051234, pair051324, pair051423] <;> ring

theorem wick6_eval (k : Fin 16 → ℝ) :
    ∑ i, wick6 i * interiorTensorPower 3 k i = 15 * (normSqR k)^3 := by
  unfold wick6
  rw [contract diagrams _ ((normSqR k)^3) (fun m hm => by
    simp_rw [moment_at m hm k]
    exact productSquares_total k)]
  norm_num [diagrams]

set_option maxHeartbeats 12000000 in
private theorem repeated_at (m : Map Labels TensorIndex) (hm : m ∈ diagrams) (a : Labels) :
    wick6 (m.embed a) = multiplicity a := by
  rcases a with ⟨x, y, z⟩
  simp only [diagrams, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals by_cases hxy : x = y <;> by_cases hxz : x = z <;> by_cases hyz : y = z
  all_goals simp_all [wick6, diagrams, tensor, Map.weight, multiplicity,
    pair012345, pair012435, pair012534, pair021345, pair021435, pair021534, pair031245, pair031425, pair031524, pair041235, pair041325, pair041523, pair051234, pair051324, pair051423, Matrix.vecCons_inj, eq_comm] <;> norm_num

theorem wick6_norm : (∑ i, (wick6 i)^2) = (15 : ℝ)*5760 := by
  simp_rw [pow_two]
  change ∑ i, tensor diagrams i * _ = _
  rw [contract diagrams (wick6) 5760 (fun m hm => by
    simp_rw [repeated_at m hm]
    exact multiplicity_total)]
  norm_num [diagrams]

end BW16Half2
