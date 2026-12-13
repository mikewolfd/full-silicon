import BW16Half2Shells
import Mathlib.Data.List.Nodup

namespace BW16Half2

set_option maxHeartbeats 6000000
set_option maxRecDepth 4096

inductive InteriorMove where
  | tr0
  | tr1
  | tr2
  | tr3
  | cx01
  | cx02
  | cx03
  | cx10
  | cx12
  | cx13
  | cx20
  | cx21
  | cx23
  | cx30
  | cx31
  | cx32
  | sg
  | sg0
  | sg1
  | sg2
  | sg3
  | sg01
  | sg02
  | sg03
  | sg12
  | sg13
  | sg23
  deriving DecidableEq

def InteriorMove.act (m : InteriorMove) (v : Vec16I) : Vec16I :=
  match m with
  | .tr0 => ⟨v.c1, v.c0, v.c3, v.c2, v.c5, v.c4, v.c7, v.c6, v.c9, v.c8, v.c11, v.c10, v.c13, v.c12, v.c15, v.c14⟩
  | .tr1 => ⟨v.c2, v.c3, v.c0, v.c1, v.c6, v.c7, v.c4, v.c5, v.c10, v.c11, v.c8, v.c9, v.c14, v.c15, v.c12, v.c13⟩
  | .tr2 => ⟨v.c4, v.c5, v.c6, v.c7, v.c0, v.c1, v.c2, v.c3, v.c12, v.c13, v.c14, v.c15, v.c8, v.c9, v.c10, v.c11⟩
  | .tr3 => ⟨v.c8, v.c9, v.c10, v.c11, v.c12, v.c13, v.c14, v.c15, v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7⟩
  | .cx01 => ⟨v.c0, v.c1, v.c3, v.c2, v.c4, v.c5, v.c7, v.c6, v.c8, v.c9, v.c11, v.c10, v.c12, v.c13, v.c15, v.c14⟩
  | .cx02 => ⟨v.c0, v.c1, v.c2, v.c3, v.c5, v.c4, v.c7, v.c6, v.c8, v.c9, v.c10, v.c11, v.c13, v.c12, v.c15, v.c14⟩
  | .cx03 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, v.c9, v.c8, v.c11, v.c10, v.c13, v.c12, v.c15, v.c14⟩
  | .cx10 => ⟨v.c0, v.c3, v.c2, v.c1, v.c4, v.c7, v.c6, v.c5, v.c8, v.c11, v.c10, v.c9, v.c12, v.c15, v.c14, v.c13⟩
  | .cx12 => ⟨v.c0, v.c1, v.c2, v.c3, v.c6, v.c7, v.c4, v.c5, v.c8, v.c9, v.c10, v.c11, v.c14, v.c15, v.c12, v.c13⟩
  | .cx13 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, v.c10, v.c11, v.c8, v.c9, v.c14, v.c15, v.c12, v.c13⟩
  | .cx20 => ⟨v.c0, v.c5, v.c2, v.c7, v.c4, v.c1, v.c6, v.c3, v.c8, v.c13, v.c10, v.c15, v.c12, v.c9, v.c14, v.c11⟩
  | .cx21 => ⟨v.c0, v.c1, v.c6, v.c7, v.c4, v.c5, v.c2, v.c3, v.c8, v.c9, v.c14, v.c15, v.c12, v.c13, v.c10, v.c11⟩
  | .cx23 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, v.c12, v.c13, v.c14, v.c15, v.c8, v.c9, v.c10, v.c11⟩
  | .cx30 => ⟨v.c0, v.c9, v.c2, v.c11, v.c4, v.c13, v.c6, v.c15, v.c8, v.c1, v.c10, v.c3, v.c12, v.c5, v.c14, v.c7⟩
  | .cx31 => ⟨v.c0, v.c1, v.c10, v.c11, v.c4, v.c5, v.c14, v.c15, v.c8, v.c9, v.c2, v.c3, v.c12, v.c13, v.c6, v.c7⟩
  | .cx32 => ⟨v.c0, v.c1, v.c2, v.c3, v.c12, v.c13, v.c14, v.c15, v.c8, v.c9, v.c10, v.c11, v.c4, v.c5, v.c6, v.c7⟩
  | .sg => ⟨-v.c0, -v.c1, -v.c2, -v.c3, -v.c4, -v.c5, -v.c6, -v.c7, -v.c8, -v.c9, -v.c10, -v.c11, -v.c12, -v.c13, -v.c14, -v.c15⟩
  | .sg0 => ⟨v.c0, -v.c1, v.c2, -v.c3, v.c4, -v.c5, v.c6, -v.c7, v.c8, -v.c9, v.c10, -v.c11, v.c12, -v.c13, v.c14, -v.c15⟩
  | .sg1 => ⟨v.c0, v.c1, -v.c2, -v.c3, v.c4, v.c5, -v.c6, -v.c7, v.c8, v.c9, -v.c10, -v.c11, v.c12, v.c13, -v.c14, -v.c15⟩
  | .sg2 => ⟨v.c0, v.c1, v.c2, v.c3, -v.c4, -v.c5, -v.c6, -v.c7, v.c8, v.c9, v.c10, v.c11, -v.c12, -v.c13, -v.c14, -v.c15⟩
  | .sg3 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, -v.c8, -v.c9, -v.c10, -v.c11, -v.c12, -v.c13, -v.c14, -v.c15⟩
  | .sg01 => ⟨v.c0, v.c1, v.c2, -v.c3, v.c4, v.c5, v.c6, -v.c7, v.c8, v.c9, v.c10, -v.c11, v.c12, v.c13, v.c14, -v.c15⟩
  | .sg02 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, -v.c5, v.c6, -v.c7, v.c8, v.c9, v.c10, v.c11, v.c12, -v.c13, v.c14, -v.c15⟩
  | .sg03 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, v.c8, -v.c9, v.c10, -v.c11, v.c12, -v.c13, v.c14, -v.c15⟩
  | .sg12 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, -v.c6, -v.c7, v.c8, v.c9, v.c10, v.c11, v.c12, v.c13, -v.c14, -v.c15⟩
  | .sg13 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, v.c8, v.c9, -v.c10, -v.c11, v.c12, v.c13, -v.c14, -v.c15⟩
  | .sg23 => ⟨v.c0, v.c1, v.c2, v.c3, v.c4, v.c5, v.c6, v.c7, v.c8, v.c9, v.c10, v.c11, -v.c12, -v.c13, -v.c14, -v.c15⟩

theorem InteriorMove.inv (m : InteriorMove) (v : Vec16I) : m.act (m.act v) = v := by
  cases m <;> simp [InteriorMove.act]

theorem InteriorMove.dot (m : InteriorMove) (v w : Vec16I) :
    dot16 (m.act v) (m.act w) = dot16 v w := by
  cases m <;> simp [InteriorMove.act, dot16, add_comm, add_left_comm, add_assoc]

private theorem InteriorMove.linear (m : InteriorMove) (v w : Vec16I) :
    m.act (v.add (w.smul 2)) = (m.act v).add ((m.act w).smul 2) := by
  cases m <;> simp [InteriorMove.act, Vec16I.add, Vec16I.smul, add_comm]

private theorem InteriorMove.d16 (m : InteriorMove) (q : Vec16I) (hq : InD16 q) :
    InD16 (m.act q) := by
  obtain ⟨k,hk⟩ := hq
  unfold InD16
  cases m
  case tr0 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case tr1 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case tr2 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case tr3 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx01 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx02 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx03 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx10 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx12 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx13 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx20 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx21 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx23 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx30 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx31 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case cx32 => exact ⟨k - (0), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg => exact ⟨k - (q.c0 + q.c1 + q.c2 + q.c3 + q.c4 + q.c5 + q.c6 + q.c7 + q.c8 + q.c9 + q.c10 + q.c11 + q.c12 + q.c13 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg0 => exact ⟨k - (q.c1 + q.c3 + q.c5 + q.c7 + q.c9 + q.c11 + q.c13 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg1 => exact ⟨k - (q.c2 + q.c3 + q.c6 + q.c7 + q.c10 + q.c11 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg2 => exact ⟨k - (q.c4 + q.c5 + q.c6 + q.c7 + q.c12 + q.c13 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg3 => exact ⟨k - (q.c8 + q.c9 + q.c10 + q.c11 + q.c12 + q.c13 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg01 => exact ⟨k - (q.c3 + q.c7 + q.c11 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg02 => exact ⟨k - (q.c5 + q.c7 + q.c13 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg03 => exact ⟨k - (q.c9 + q.c11 + q.c13 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg12 => exact ⟨k - (q.c6 + q.c7 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg13 => exact ⟨k - (q.c10 + q.c11 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩
  case sg23 => exact ⟨k - (q.c12 + q.c13 + q.c14 + q.c15), by simp only [InteriorMove.act, Vec16I.coordSum] at hk ⊢; omega⟩

private theorem InteriorMove.mapsCodeword (m : InteriorMove) (a b c d e : Bool) :
    isInBW16 (m.act (rm14Codeword a b c d e)) = true := by
  cases m <;> revert a b c d e <;> decide +kernel

private theorem extendByEvenD {v : Vec16I} (hv : InBW16 v) {q : Vec16I} (hq : InD16 q) :
    InBW16 (v.add (q.smul 2)) := by
  obtain ⟨a,b,c,d,e,w,⟨kw,hw⟩,rfl⟩ := hv
  obtain ⟨kq,hq⟩ := hq
  refine ⟨a,b,c,d,e,w.add q,⟨kw+kq, ?_⟩, ?_⟩
  · simp only [Vec16I.add, Vec16I.coordSum] at hw hq ⊢
    omega
  · generalize rm14Codeword a b c d e = z
    unfold Vec16I.add Vec16I.smul
    dsimp
    congr 1 <;> ring

theorem InteriorMove.lattice (m : InteriorMove) {v : Vec16I} (hv : InBW16 v) :
    InBW16 (m.act v) := by
  obtain ⟨a,b,c,d,e,q,hq,rfl⟩ := hv
  rw [m.linear]
  exact extendByEvenD (isInBW16_sound _ (m.mapsCodeword a b c d e)) (m.d16 q hq)

end BW16Half2
