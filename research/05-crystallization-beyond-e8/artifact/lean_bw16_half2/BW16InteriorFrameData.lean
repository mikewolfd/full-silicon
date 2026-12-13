import BW16InteriorFrameDefs
import BW16InteriorCover8
import BW16InteriorCover12
import BW16InteriorEnergyEight
import BW16InteriorEnergyPairPos
import BW16InteriorEnergyPairNeg
import BW16InteriorEnergyTwelve

namespace BW16Half2

private theorem movedEnergy {s l n} (hs : InteriorCompleteShell s l n)
    (ms : List InteriorMove) (v : Vec16I) :
    shellEnergy s (movedAnchor ms v) = shellEnergy s v := by
  rw [energyComponents, energyComponents]
  simp only [movedAnchor_invariant hs]

theorem shell8AnchorEnergy {v : Vec16I} (hv : v ∈ bw16R8Half) :
    shellEnergy bw16R8Half v = (8640,92160,1474560) := by
  rw [shell8Blocks] at hv
  rcases List.mem_append.mp hv with h | h
  · obtain ⟨i,hi,hr⟩ := List.mem_flatMap.mp h
    obtain ⟨j,hj,hr⟩ := List.mem_flatMap.mp hr
    split at hr
    next hij =>
      obtain ⟨ms,hm⟩ := pairCover i hi j (List.mem_filter.mpr ⟨hj,by simpa using hij⟩)
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl
      · rw [hm, movedEnergy completeInterior8, energyPairPos]
      · rw [hm, movedEnergy completeInterior8, energyPairNeg]
    next => simp at hr
  · obtain ⟨s,hs,hblock⟩ := List.mem_flatMap.mp h
    change v ∈ (List.range 64).map (shell8Row s) at hblock
    obtain ⟨b,hidx,rfl⟩ := List.mem_map.mp hblock
    obtain ⟨ps,hp⟩ := supportCover8 s hs
    obtain ⟨ss,hb'⟩ := signsCover8 b hidx
    rw [hp b,movedEnergy completeInterior8,hb',movedEnergy completeInterior8,energyEight]

theorem shell12AnchorEnergy {v : Vec16I} (hv : v ∈ bw16R12Half) :
    shellEnergy bw16R12Half v = (276480,6635520,238878720) := by
  rw [shell12Blocks] at hv
  obtain ⟨s,hs,hblock⟩ := List.mem_flatMap.mp hv
  obtain ⟨p,hp,hrow⟩ := List.mem_flatMap.mp hblock
  change v ∈ (List.range 128).map (shell12Row s p) at hrow
  obtain ⟨b,hidx,rfl⟩ := List.mem_map.mp hrow
  obtain ⟨ps,hs'⟩ := supportCover12 s hs p hp
  obtain ⟨ss,hb'⟩ := signsCover12 b hidx
  rw [hs' b,movedEnergy completeInterior12,hb',movedEnergy completeInterior12,energyTwelve]

theorem shell8Frames :
    (shellFrameI bw16R8Half 1, shellFrameI bw16R8Half 2, shellFrameI bw16R8Half 3) =
    (2160 * 8640, 2160 * 92160, 2160 * 1474560) := by
  rw [frame_from_anchor (fun v h => shell8AnchorEnergy h), completeInterior8.exactShell.1]
  rfl

theorem shell12Frames :
    (shellFrameI bw16R12Half 1, shellFrameI bw16R12Half 2, shellFrameI bw16R12Half 3) =
    (30720 * 276480, 30720 * 6635520, 30720 * 238878720) := by
  rw [frame_from_anchor (fun v h => shell12AnchorEnergy h), completeInterior12.exactShell.1]
  rfl

end BW16Half2
