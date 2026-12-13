import BW16InteriorOrbits

namespace BW16Half2

def Hall {α : Type} (xs : List α) (p : α → Prop) := ∀ x ∈ xs, p x
theorem consH {α : Type} {x : α} {xs : List α} {p : α → Prop}
    (hx : p x) (hs : Hall xs p) : Hall (x :: xs) p := by
  intro y h
  rcases List.mem_cons.mp h with rfl | h
  · exact hx
  · exact hs y h
theorem nilH {α : Type} {p : α → Prop} : Hall [] p := by simp [Hall]

end BW16Half2
