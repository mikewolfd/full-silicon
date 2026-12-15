import BW16InteriorDesignBridge
import BW16InteriorFrameData

namespace BW16Half2

theorem interiorMoments8 : InteriorShellMoments bw16R8Half 2160 8 := by
  apply interior_moments_from_energy
  · exact_mod_cast completeInterior8.exactShell.1
  · intro v hv
    exact_mod_cast (completeInterior8.exactShell.2.2.1 v hv).2
  · have h := congrArg Prod.fst shell8Frames
    change shellFrameI bw16R8Half 1 = _ at h
    rw [h]
    norm_num
  · have h := congrArg (fun x => x.2.1) shell8Frames
    change shellFrameI bw16R8Half 2 = _ at h
    rw [h]
    norm_num
  · have h := congrArg (fun x => x.2.2) shell8Frames
    change shellFrameI bw16R8Half 3 = _ at h
    rw [h]
    norm_num

theorem interiorMoments12 : InteriorShellMoments bw16R12Half 30720 12 := by
  apply interior_moments_from_energy
  · exact_mod_cast completeInterior12.exactShell.1
  · intro v hv
    exact_mod_cast (completeInterior12.exactShell.2.2.1 v hv).2
  · have h := congrArg Prod.fst shell12Frames
    change shellFrameI bw16R12Half 1 = _ at h
    rw [h]
    norm_num
  · have h := congrArg (fun x => x.2.1) shell12Frames
    change shellFrameI bw16R12Half 2 = _ at h
    rw [h]
    norm_num
  · have h := congrArg (fun x => x.2.2) shell12Frames
    change shellFrameI bw16R12Half 3 = _ at h
    rw [h]
    norm_num

end BW16Half2
