import BW16Half2Defs
import Mathlib.Algebra.BigOperators.Ring.Finset

namespace BW16Half2

noncomputable def interiorTensorPower (d : ℕ) (k : Fin 16 → ℝ)
    (i : Fin (2*d) → Fin 16) : ℝ := ∏ j, k (i j)

end BW16Half2
