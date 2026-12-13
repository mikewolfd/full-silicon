import BW16InteriorMoves
import BW16InteriorShellRows

namespace BW16Half2

def movedAnchor : List InteriorMove → Vec16I → Vec16I
  | [], v => v
  | m :: ms, v => m.act (movedAnchor ms v)

private theorem dot_neg_right_int (u v : Vec16I) :
    dot16 u v.neg = -(dot16 u v) := by
  simp [dot16, Vec16I.neg, Vec16I.smul]
  ring

private theorem dot_neg_both_int (v : Vec16I) : dot16 v.neg v.neg = dot16 v v := by
  simp [dot16, Vec16I.neg, Vec16I.smul]

private theorem negAnchorInjective : Function.Injective Vec16I.neg := by
  intro u v h
  simpa only [Vec16I.neg_neg] using congrArg Vec16I.neg h

structure InteriorCompleteShell (s : List Vec16I) (l : Int) (n : Nat) : Prop where
  exactShell : IsExactHalfShell s l n
  covers (v : Vec16I) : InBW16 v → dot16 v v = l → v ∈ s ∨ v.neg ∈ s

theorem completeInterior8 : InteriorCompleteShell bw16R8Half 8 2160 :=
  ⟨bw16_half2_canonical_shells_exact.1, bw16R8Half_exhaustive⟩

theorem completeInterior12 : InteriorCompleteShell bw16R12Half 12 30720 :=
  ⟨bw16_half2_canonical_shells_exact.2, bw16R12Half_exhaustive⟩

private def fullList (s : List Vec16I) := s ++ s.map Vec16I.neg

private theorem memFull {s l n} (hs : InteriorCompleteShell s l n) (v : Vec16I) :
    v ∈ fullList s ↔ InBW16 v ∧ dot16 v v = l := by
  constructor
  · simp only [fullList, List.mem_append, List.mem_map]
    rintro (hv | ⟨w,hw,rfl⟩)
    · exact hs.exactShell.2.2.1 v hv
    · obtain ⟨hm,hn⟩ := hs.exactShell.2.2.1 w hw
      exact ⟨hm.neg, (dot_neg_both_int w).trans hn⟩
  · rintro ⟨hv,hn⟩
    rcases hs.covers v hv hn with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_map.mpr ⟨_,h, Vec16I.neg_neg _⟩)

private theorem fullNodup {s l n} (hs : InteriorCompleteShell s l n) : (fullList s).Nodup := by
  refine List.nodup_append.mpr ⟨hs.exactShell.2.1, List.Nodup.map negAnchorInjective hs.exactShell.2.1, ?_⟩
  intro u hu v hv h
  obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hv
  exact hs.exactShell.2.2.2 w hw (h ▸ hu)

private theorem fullPerm {s l n} (hs : InteriorCompleteShell s l n) (m : InteriorMove) :
    ((fullList s).map m.act).Perm (fullList s) := by
  have hinj : Function.Injective m.act := fun u v h => by
    simpa only [m.inv] using congrArg m.act h
  apply (List.perm_ext_iff_of_nodup (List.Nodup.map hinj (fullNodup hs)) (fullNodup hs)).mpr
  intro v
  constructor
  · intro hv
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hv
    obtain ⟨hm,hn⟩ := (memFull hs w).mp hw
    exact (memFull hs _).mpr ⟨m.lattice hm, (m.dot w w).trans hn⟩
  · intro hv
    obtain ⟨hm,hn⟩ := (memFull hs v).mp hv
    exact List.mem_map.mpr ⟨_,(memFull hs _).mpr ⟨m.lattice hm,(m.dot v v).trans hn⟩,m.inv v⟩

private theorem fullMoment (s : List Vec16I) (d : Nat) (v : Vec16I) :
    anchorMoment (fullList s) d v = anchorMoment s d v + anchorMoment s d v := by
  simp [anchorMoment, fullList, List.map_map, Function.comp_def, dot_neg_right_int, pow_mul]

theorem InteriorMove.anchor_invariant {s l n} (hs : InteriorCompleteShell s l n) (m : InteriorMove)
    (d : Nat) (v : Vec16I) : anchorMoment s d (m.act v) = anchorMoment s d v := by
  have h := ((fullPerm hs m).map (fun w => (dot16 (m.act v) w)^(2*d))).sum_eq
  simp only [List.map_map, Function.comp_def, m.dot] at h
  change anchorMoment (fullList s) d v = anchorMoment (fullList s) d (m.act v) at h
  rw [fullMoment, fullMoment] at h
  omega

theorem movedAnchor_invariant {s l n} (hs : InteriorCompleteShell s l n)
    (ms : List InteriorMove) (d : Nat) (v : Vec16I) :
    anchorMoment s d (movedAnchor ms v) = anchorMoment s d v := by
  induction ms with
  | nil => rfl
  | cons m ms ih => exact (m.anchor_invariant hs d _).trans ih

end BW16Half2
