import BW16InteriorWickBase
import BW16InteriorTensorDefs

noncomputable section

namespace BW16Half2
open WickPairing

private abbrev Labels := Fin 16 × Fin 16
private abbrev TensorIndex := Fin 4 → Fin 16

private def pair0123 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.1, a.2, a.2], fun i => (i 0, i 2), fun _ => rfl⟩

private def pair0213 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2, a.1, a.2], fun i => (i 0, i 1), fun _ => rfl⟩

private def pair0312 : Map Labels TensorIndex :=
  ⟨fun a => ![a.1, a.2, a.2, a.1], fun i => (i 0, i 1), fun _ => rfl⟩

private def diagrams : List (Map Labels TensorIndex) := [pair0123, pair0213, pair0312]

noncomputable def wick4 (i : Fin 4 → Fin 16) : ℝ := tensor diagrams i

private def multiplicity (a : Labels) : ℝ := 1 + (if a.1 = a.2 then 2 else 0)

private theorem multiplicity_total : (∑ a : Labels, multiplicity a) = 288 := by
  classical
  simp only [multiplicity, Labels, Fintype.sum_prod_type, Finset.sum_add_distrib]
  norm_num [Finset.sum_ite_irrel, Finset.sum_const]

private def productSquares (k : Fin 16 → ℝ) (a : Labels) : ℝ := (k a.1)^2 * (k a.2)^2

private theorem productSquares_total (k : Fin 16 → ℝ) : (∑ a : Labels, productSquares k a) = (normSqR k)^2 := by
  simp only [productSquares, Labels, Fintype.sum_prod_type, ← Finset.mul_sum, ← Finset.sum_mul, square_sum]
  <;> ring

private theorem moment_at (m : Map Labels TensorIndex) (hm : m ∈ diagrams) (k : Fin 16 → ℝ) (a : Labels) :
    interiorTensorPower 2 k (m.embed a) = productSquares k a := by
  rcases a with ⟨x, y⟩
  simp only [diagrams, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl
  all_goals simp [interiorTensorPower, Fin.prod_univ_four, productSquares, pair0123, pair0213, pair0312] <;> ring

theorem wick4_eval (k : Fin 16 → ℝ) :
    ∑ i, wick4 i * interiorTensorPower 2 k i = 3 * (normSqR k)^2 := by
  unfold wick4
  rw [contract diagrams _ ((normSqR k)^2) (fun m hm => by
    simp_rw [moment_at m hm k]
    exact productSquares_total k)]
  norm_num [diagrams]

set_option maxHeartbeats 12000000 in
private theorem repeated_at (m : Map Labels TensorIndex) (hm : m ∈ diagrams) (a : Labels) :
    wick4 (m.embed a) = multiplicity a := by
  rcases a with ⟨x, y⟩
  simp only [diagrams, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl
  all_goals by_cases hxy : x = y
  all_goals simp_all [wick4, diagrams, tensor, Map.weight, multiplicity,
    pair0123, pair0213, pair0312, Matrix.vecCons_inj, eq_comm] <;> norm_num

theorem wick4_norm : (∑ i, (wick4 i)^2) = (3 : ℝ)*288 := by
  simp_rw [pow_two]
  change ∑ i, tensor diagrams i * _ = _
  rw [contract diagrams (wick4) 288 (fun m hm => by
    simp_rw [repeated_at m hm]
    exact multiplicity_total)]
  norm_num [diagrams]

end BW16Half2
