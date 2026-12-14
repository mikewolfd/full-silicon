import BW16InteriorEnergyDefs
import BW16Half2Defs

namespace BW16Half2

def shellFrameI (s : List Vec16I) (d : Nat) : Int := (s.map (anchorMoment s d)).sum

private theorem castMapSum {α : Type} (s : List α) (f : α → Int) :
    ((s.map f).sum : ℝ) = (s.map fun v => (f v : ℝ)).sum := by
  induction s with
  | nil => simp
  | cons v s ih => simp only [List.map_cons, List.sum_cons, Int.cast_add, ih]

theorem castShellFrameI (s : List Vec16I) (d : Nat) :
    (shellFrameI s d : ℝ) =
    (s.map fun v => (s.map fun w => (dot16 v w : ℝ)^(2*d)).sum).sum := by
  rw [shellFrameI, castMapSum]
  apply congrArg List.sum
  apply List.map_congr_left
  intro v _
  simp only [anchorMoment, castMapSum, Int.cast_pow]

private theorem sumConstI {α} (s : List α) (f : α → Int) (c : Int)
    (h : ∀ v ∈ s, f v = c) : (s.map f).sum = s.length * c := by
  induction s with
  | nil => simp
  | cons v s ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    rw [h _ (by simp), ih (fun w hw => h w (List.mem_cons_of_mem _ hw))]
    ring

theorem frame_from_anchor {s : List Vec16I} {a b c : Int}
    (h : ∀ v ∈ s, shellEnergy s v = (a,b,c)) :
    (shellFrameI s 1, shellFrameI s 2, shellFrameI s 3) =
    (s.length * a, s.length * b, s.length * c) := by
  have hs (v) (hv : v ∈ s) := (energyComponents s v).symm.trans (h v hv)
  have ha := sumConstI s (anchorMoment s 1) a (fun v hv => congrArg Prod.fst (hs v hv))
  have hb := sumConstI s (anchorMoment s 2) b (fun v hv => congrArg (fun x => x.2.1) (hs v hv))
  have hc := sumConstI s (anchorMoment s 3) c (fun v hv => congrArg (fun x => x.2.2) (hs v hv))
  exact congrArg₂ Prod.mk ha (congrArg₂ Prod.mk hb hc)

end BW16Half2
