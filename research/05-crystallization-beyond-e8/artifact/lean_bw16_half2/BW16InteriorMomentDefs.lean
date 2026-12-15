import BW16Half2CertKernel
import BW16Half2Defs

namespace BW16Half2

structure InteriorShellMoments (s : List Vec16I) (n l : ℝ) : Prop where
  m2 (k : Fin 16 → ℝ) :
    (s.map (fun v => (dot16R v k)^2)).sum = n*l/16 * normSqR k
  m4 (k : Fin 16 → ℝ) :
    (s.map (fun v => (dot16R v k)^4)).sum = 3*n*l^2/(16*18) * (normSqR k)^2
  m6 (k : Fin 16 → ℝ) :
    (s.map (fun v => (dot16R v k)^6)).sum =
      15*n*l^3/(16*18*20) * (normSqR k)^3
  m22 (k u : Fin 16 → ℝ) :
    (s.map (fun v => (dot16R v k)^2 * (dot16R v u)^2)).sum =
      n*l^2/(16*18) * (normSqR k * normSqR u + 2*(inner16R k u)^2)
  m42 (k u : Fin 16 → ℝ) :
    (s.map (fun v => (dot16R v k)^4 * (dot16R v u)^2)).sum =
      3*n*l^3/(16*18*20) * ((normSqR k)^2 * normSqR u + 4*normSqR k*(inner16R k u)^2)

end BW16Half2
