import BW16Half2Master
import BW16InteriorBall
import BW16InteriorGlue

namespace BW16Half2

attribute [local irreducible] blochHessianQuad bw16R8Half bw16R12Half
set_option maxRecDepth 8192

theorem bw16_nondual_pos (k u : Fin 16 → ℝ)
    (hk : ¬ InBW16Dual k) (hu : 0 < normSqR u) :
    0 < blochHessianQuad bw16R8Half bw16R12Half k u :=
  interior_exterior_join (blochHessianQuad bw16R8Half bw16R12Half)
    blochHessianQuad_add_dual bw16_half2_master_exterior_psd bw16_interior_pos k u hk hu

end BW16Half2
