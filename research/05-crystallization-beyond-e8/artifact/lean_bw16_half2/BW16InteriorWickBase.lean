import BW16Half2Defs
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fin.VecNotation

noncomputable section

namespace BW16Half2
namespace WickPairing

/-- An embedding duplicating the independent labels of a fixed pairing. -/
structure Map (α β : Type) where
  embed : α → β
  read : β → α
  recover : Function.LeftInverse read embed

/-- Coefficient 1 on the tuples constant on each of this map's pairs. -/
def Map.weight {α β : Type} [DecidableEq β] (m : Map α β) (i : β) : ℝ :=
  if m.embed (m.read i) = i then 1 else 0

theorem sum_weight {α β : Type} [Fintype α] [Fintype β] [DecidableEq β]
    (m : Map α β) (f : β → ℝ) : ∑ i, m.weight i * f i = ∑ a, f (m.embed a) := by
  classical
  have h (i : β) : m.weight i * f i = ∑ a, if m.embed a = i then f (m.embed a) else 0 := by
    by_cases hi : m.embed (m.read i) = i
    · have hiff (a : α) : m.embed a = i ↔ a = m.read i :=
        ⟨fun ha => by rw [← ha, m.recover], fun ha => ha ▸ hi⟩
      simp [Map.weight, hi, hiff]
    · have hne (a : α) : m.embed a ≠ i := fun ha => hi (by rw [← ha, m.recover])
      simp [Map.weight, hi, hne]
  simp_rw [h]
  rw [Finset.sum_comm]
  simp

def tensor {α β : Type} [DecidableEq β] : List (Map α β) → β → ℝ
  | [], _ => 0
  | m :: ms, i => m.weight i + tensor ms i

theorem contract {α β : Type} [Fintype α] [Fintype β] [DecidableEq β]
    (ms : List (Map α β)) (f : β → ℝ) (c : ℝ)
    (h : ∀ m ∈ ms, ∑ a, f (m.embed a) = c) :
    ∑ i, tensor ms i * f i = (ms.length : ℝ) * c := by
  induction ms with
  | nil => simp [tensor]
  | cons m ms ih =>
    simp only [tensor, add_mul, Finset.sum_add_distrib, sum_weight,
      h m List.mem_cons_self, ih (fun w hw => h w (List.mem_cons_of_mem _ hw)),
      List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    ring

theorem square_sum (k : Fin 16 → ℝ) : ∑ j, (k j)^2 = normSqR k := by
  simp [Fin.sum_univ_succ, normSqR, inner16R, Fin.succ]
  <;> ring

end WickPairing
end BW16Half2
