import BW16InteriorBound
import BW16InteriorGeometry
import BW16InteriorCos
import BW16InteriorPoly

namespace BW16Half2

theorem interior_coercive_of_moments
    (m8 : InteriorShellMoments bw16R8Half 2160 8)
    (m12 : InteriorShellMoments bw16R12Half 30720 12)
    (k u : Fin 16 → ℝ) (hk : 0 < normSqR k) (hr : normSqR k ≤ ((47 : ℝ)/100)^2)
    (hu : 0 < normSqR u) :
    61.689747281677 * (normSqR k * normSqR u) ≤ blochHessianQuad bw16R8Half bw16R12Half k u := by
  have cv8 : 0 ≤ cvv8Exact := by norm_num [cvv8Exact]
  have ci8 : 0 ≤ cI8Exact := by norm_num [cI8Exact]
  have cv12 : 0 ≤ cvv12Exact := by norm_num [cvv12Exact]
  have ci12 : 0 ≤ cI12Exact := by norm_num [cI12Exact]
  have hz := sq_nonneg (inner16R k u)
  have hcs := interiorCS k u
  by_cases hi : normSqR k ≤ ((3 : ℝ)/10)^2
  · apply (interiorTaylor_published_bound _ _ _ hk hu hz hcs hi).trans
    exact add_le_add
      (interior_shell_bound m8 _ _ _ _ _ _ _ k u cv8 ci8
        (fun v _ => interior_taylor_lower _) (fun v _ => interior_taylor_upper _))
      (interior_shell_bound m12 _ _ _ _ _ _ _ k u cv12 ci12
        (fun v _ => interior_taylor_lower _) (fun v _ => interior_taylor_upper _))
  · apply (interiorAnnulus_published_bound _ _ _ hk hu hz hcs (le_of_not_ge hi) hr).trans
    exact add_le_add
      (interior_shell_bound m8 _ _ _ _ _ _ _ k u cv8 ci8
        (fun v _ => interior_ann8_lower _) (fun v _ => interior_ann8_upper _))
      (interior_shell_bound m12 _ _ _ _ _ _ _ k u cv12 ci12
        (fun v _ => interior_ann12_lower _) (fun v _ => interior_ann12_upper _))

end BW16Half2
