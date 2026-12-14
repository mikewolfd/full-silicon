import BW16InteriorWickBase
import BW16InteriorTensorDefs

noncomputable section

namespace BW16Half2
open WickPairing

private abbrev Labels := Fin 16
private abbrev TensorIndex := Fin 2 → Fin 16

private def pair01 : Map Labels TensorIndex :=
  ⟨fun a => ![a, a], fun i => i 0, fun _ => rfl⟩

private def diagrams : List (Map Labels TensorIndex) := [pair01]

noncomputable def wick2 (i : Fin 2 → Fin 16) : ℝ := tensor diagrams i

private def multiplicity (a : Labels) : ℝ := 1

private theorem multiplicity_total : (∑ a : Labels, multiplicity a) = 16 := by
  classical
  simp only [multiplicity, Labels, Fintype.sum_prod_type, Finset.sum_add_distrib]
  norm_num [Finset.sum_ite_irrel, Finset.sum_const]

private def productSquares (k : Fin 16 → ℝ) (a : Labels) : ℝ := (k a)^2

private theorem productSquares_total (k : Fin 16 → ℝ) : (∑ a : Labels, productSquares k a) = (normSqR k)^1 := by
  simp only [productSquares, Labels, Fintype.sum_prod_type, ← Finset.mul_sum, ← Finset.sum_mul, square_sum]
  <;> ring

private theorem moment_at (m : Map Labels TensorIndex) (hm : m ∈ diagrams) (k : Fin 16 → ℝ) (a : Labels) :
    interiorTensorPower 1 k (m.embed a) = productSquares k a := by
  simp only [diagrams, List.mem_singleton] at hm
  subst m
  all_goals simp [interiorTensorPower, Fin.prod_univ_two, productSquares, pair01] <;> ring

theorem wick2_eval (k : Fin 16 → ℝ) :
    ∑ i, wick2 i * interiorTensorPower 1 k i = 1 * (normSqR k)^1 := by
  unfold wick2
  rw [contract diagrams _ ((normSqR k)^1) (fun m hm => by
    simp_rw [moment_at m hm k]
    exact productSquares_total k)]
  norm_num [diagrams]

set_option maxHeartbeats 12000000 in
private theorem repeated_at (m : Map Labels TensorIndex) (hm : m ∈ diagrams) (a : Labels) :
    wick2 (m.embed a) = multiplicity a := by
  simp only [diagrams, List.mem_singleton] at hm
  subst m
  all_goals simp_all [wick2, diagrams, tensor, Map.weight, multiplicity,
    pair01, Matrix.vecCons_inj, eq_comm] <;> norm_num

theorem wick2_norm : (∑ i, (wick2 i)^2) = (1 : ℝ)*16 := by
  simp_rw [pow_two]
  change ∑ i, tensor diagrams i * _ = _
  rw [contract diagrams (wick2) 16 (fun m hm => by
    simp_rw [repeated_at m hm]
    exact multiplicity_total)]
  norm_num [diagrams]

end BW16Half2
