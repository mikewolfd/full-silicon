import BW16InteriorFrame
import BW16InteriorFrameDefs
import BW16InteriorWick
import BW16InteriorPolar

namespace BW16Half2

theorem interior_moments_from_energy (s : List Vec16I) (n l : ℝ)
    (hn : (s.length : ℝ) = n)
    (hr : ∀ v ∈ s, (dot16 v v : ℝ) = l)
    (e₁ : (shellFrameI s 1 : ℝ) = n^2*l^2/16)
    (e₂ : (shellFrameI s 2 : ℝ) = n^2*l^4*3/288)
    (e₃ : (shellFrameI s 3 : ℝ) = n^2*l^6*15/5760) :
    InteriorShellMoments s n l := by
  apply interiorMoments_of_powers
  · intro k
    have h := interior_frame_moment s 1 l 1 16 (by norm_num) wick2
      wick2_eval wick2_norm hr (by
        change (shellFrameI s 1 : ℝ) = _
        rw [hn,e₁]
        ring) k
    rw [hn] at h
    apply h.trans
    ring
  · intro k
    have h := interior_frame_moment s 2 l 3 288 (by norm_num) wick4
      wick4_eval wick4_norm hr (by
        change (shellFrameI s 2 : ℝ) = _
        rw [hn, e₂]) k
    rw [hn] at h
    apply h.trans
    ring
  · intro k
    have h := interior_frame_moment s 3 l 15 5760 (by norm_num) wick6
      wick6_eval wick6_norm hr (by
        change (shellFrameI s 3 : ℝ) = _
        rw [hn, e₃]) k
    rw [hn] at h
    apply h.trans
    ring

end BW16Half2
