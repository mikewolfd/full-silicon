import BW16InteriorShellRows
import BW16Half2Defs
import Mathlib.Algebra.Group.Prod
import Mathlib.Algebra.BigOperators.Group.List.Basic

namespace BW16Half2

def shellEnergy (s : List Vec16I) (v : Vec16I) : Int × Int × Int :=
  (s.map fun w => let t := dot16 v w; let t2 := t*t; (t2, t2*t2, t2*t2*t2)).sum

theorem shellEnergy_append (a b : List Vec16I) (v : Vec16I) :
    shellEnergy (a ++ b) v = shellEnergy a v + shellEnergy b v := by simp [shellEnergy]

theorem shellEnergy_flat {α : Type} (xs : List α) (f : α → List Vec16I) (v : Vec16I) :
    shellEnergy (xs.flatMap f) v = (xs.map (fun x => shellEnergy (f x) v)).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatMap_cons, shellEnergy_append, List.map_cons, List.sum_cons, ih]

theorem energyComponents (s : List Vec16I) (v : Vec16I) :
    shellEnergy s v = (anchorMoment s 1 v, anchorMoment s 2 v, anchorMoment s 3 v) := by
  induction s with
  | nil => rfl
  | cons w s ih =>
    simp only [shellEnergy, anchorMoment, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    ext <;> dsimp <;> ring

def shell8Block (sup : List Nat) := (List.range 64).map (shell8Row sup)
def shell12Block (sup : List Nat) := (outerCoords sup).flatMap fun p =>
  (List.range 128).map (shell12Row sup p)
def shellPairs := (List.range 16).flatMap fun i =>
  (List.range 16).flatMap fun j => if i < j then [shellPair i j 2, shellPair i j (-2)] else []

theorem shell8Blocks : bw16R8Half = shellPairs ++ rm14Weight8Supports.flatMap shell8Block := rfl
theorem shell12Blocks : bw16R12Half = rm14Weight8Supports.flatMap shell12Block := rfl


end BW16Half2
