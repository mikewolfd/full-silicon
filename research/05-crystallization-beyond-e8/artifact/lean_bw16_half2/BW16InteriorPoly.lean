import BW16InteriorPolyDefs
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Tactic.Positivity

namespace BW16Half2

private structure Quad where
  a : ℝ
  b : ℝ
  c : ℝ

private noncomputable def Quad.eval (p : Quad) (w : ℝ) := p.a + p.b*w + p.c*w^2

private noncomputable def Quad.add (p r : Quad) : Quad :=
  ⟨p.a+r.a, p.b+r.b, p.c+r.c⟩

private theorem Quad.eval_add (p r : Quad) (w : ℝ) :
    (p.add r).eval w = p.eval w + r.eval w := by
  unfold Quad.eval Quad.add
  dsimp only
  ring

/-- A concave quadratic is bounded below by the lesser endpoint value. -/
private theorem Quad.floor (p : Quad) {lo hi x m : ℝ} (hw : lo < hi)
    (hl : lo ≤ x) (hh : x ≤ hi) (hc : p.c ≤ 0)
    (hL : m ≤ p.eval lo) (hH : m ≤ p.eval hi) : m ≤ p.eval x := by
  have rem := mul_nonneg (mul_nonneg (mul_nonneg (neg_nonneg.mpr hc) (sub_nonneg.mpr hw.le))
    (sub_nonneg.mpr hl)) (sub_nonneg.mpr hh)
  have eL := mul_nonneg (sub_nonneg.mpr hh) (sub_nonneg.mpr hL)
  have eH := mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr hH)
  apply le_of_not_gt
  intro bad
  have bad' := mul_neg_of_pos_of_neg (sub_pos.mpr hw) (sub_neg.mpr bad)
  unfold Quad.eval at eL eH bad'
  linarith only [rem, eL, eH, bad']

private noncomputable def shape (n l cv ci a2 a4 b2 b4 b6 dir : ℝ) : Quad :=
  ⟨cv*a2*(n*l^2/288)*(1+2*dir) - ci*b2*(n*l/16),
   -cv*a4*(3*n*l^3/5760)*(1+4*dir) + ci*b4*(3*n*l^2/288),
   -ci*b6*(15*n*l^3/5760)⟩

/-- The normalized polynomial is affine between the perpendicular and parallel
directional endpoints, with nonnegative weights `t*q-z` and `z`. -/
private theorem decompose (n l cv ci a2 a4 b2 b4 b6 t q z : ℝ) :
    interiorShellPoly n l cv ci a2 a4 b2 b4 b6 t q z =
      (2*Real.pi)^2 *
      ((t*q-z)*(shape n l cv ci a2 a4 b2 b4 b6 0).eval ((2*Real.pi)^2*t) +
       z*(shape n l cv ci a2 a4 b2 b4 b6 1).eval ((2*Real.pi)^2*t)) := by
  unfold interiorShellPoly shape Quad.eval
  dsimp only
  ring

private theorem scale_bounds : (39.478417604357434474 : ℝ) ≤ (2*Real.pi)^2 ∧
    (2*Real.pi)^2 ≤ 39.478417604357434476 := by
  have hl : (3.14159265358979323846 : ℝ) ≤ Real.pi := by linarith [Real.pi_gt_d20]
  have hh : Real.pi ≤ (3.14159265358979323847 : ℝ) := by linarith [Real.pi_lt_d20]
  have l := mul_self_le_mul_self (by norm_num : (0:ℝ) ≤ 3.14159265358979323846) hl
  have h := mul_self_le_mul_self Real.pi_pos.le hh
  constructor <;> nlinarith only [l,h]

private theorem combine (A B C D : Quad) {t q z floor minCoeff : ℝ}
    (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z) (hz' : z ≤ t*q)
    (hscale : floor ≤ (2*Real.pi)^2 * minCoeff)
    (h0 : minCoeff ≤ (A.add C).eval ((2*Real.pi)^2*t))
    (h1 : minCoeff ≤ (B.add D).eval ((2*Real.pi)^2*t)) :
    floor * (t*q) ≤ (2*Real.pi)^2 *
      ((t*q-z)*A.eval ((2*Real.pi)^2*t) + z*B.eval ((2*Real.pi)^2*t)) +
      (2*Real.pi)^2 *
      ((t*q-z)*C.eval ((2*Real.pi)^2*t) + z*D.eval ((2*Real.pi)^2*t)) := by
  rw [Quad.eval_add] at h0 h1
  have w0 := mul_le_mul_of_nonneg_left h0 (sub_nonneg.mpr hz')
  have w1 := mul_le_mul_of_nonneg_left h1 hz
  have h := mul_le_mul_of_nonneg_left (add_le_add w0 w1) (sq_nonneg (2*Real.pi))
  have hsum := mul_le_mul_of_nonneg_right hscale (mul_pos ht hq).le
  linarith only [h, hsum]

theorem interiorTaylor_inner_bound (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_hi : t ≤ (3/10:ℝ)^2) :
    657.797776812 * (t*q) ≤ interiorShellPoly 2160 8 cvv8Exact cI8Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z := by
  have h_lo : 0 ≤ (2*Real.pi)^2*t := by
    exact mul_nonneg (sq_nonneg _) ht.le
  have h_hi : (2*Real.pi)^2*t ≤ 3.553057584392169103 := by
    have h := mul_le_mul scale_bounds.2 ht_hi ht.le (by norm_num)
    linarith only [h]
  rw [decompose, decompose]
  apply combine _ _ _ _ (minCoeff := 16.662212335975) ht hq hz hz' (by linarith only [scale_bounds.1])
  all_goals
    apply Quad.floor _ (by norm_num : (0:ℝ) < 3.553057584392169103) h_lo h_hi
    all_goals norm_num [shape, Quad.add, Quad.eval, cvv8Exact, cvv12Exact, cI8Exact, cI12Exact]

theorem interiorTaylor_published_bound (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_hi : t ≤ (3/10:ℝ)^2) :
    61.689747281677 * (t*q) ≤ interiorShellPoly 2160 8 cvv8Exact cI8Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z :=
  le_trans (mul_le_mul_of_nonneg_right (by norm_num) (mul_pos ht hq).le)
    (interiorTaylor_inner_bound t q z ht hq hz hz' ht_hi)

theorem interiorTaylor_coercive (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_hi : t ≤ (3/10:ℝ)^2) :
    61.6897 * (t*q) ≤ interiorShellPoly 2160 8 cvv8Exact cI8Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z :=
  le_trans (mul_le_mul_of_nonneg_right (by norm_num) (mul_pos ht hq).le)
    (interiorTaylor_published_bound t q z ht hq hz hz' ht_hi)

theorem interiorTaylor_pos (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_hi : t ≤ (3/10:ℝ)^2) :
    0 < interiorShellPoly 2160 8 cvv8Exact cI8Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (1/2) (1/24) (1/2) (1/24) (1/720) t q z :=
  lt_of_lt_of_le (mul_pos (by norm_num) (mul_pos ht hq))
    (interiorTaylor_coercive t q z ht hq hz hz' ht_hi)

theorem interiorAnnulus_published_bound (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_lo : (3/10:ℝ)^2 ≤ t) (ht_hi : t ≤ (47/100:ℝ)^2) :
    61.689747281677 * (t*q) ≤ interiorShellPoly 2160 8 cvv8Exact cI8Exact (470147/1250000) (178201/10000000) (50101/100000) (366581/10000000) (3699/5000000) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (2742201/10000000) (53787/5000000) (50101/100000) (5033/156250) (2667/5000000) t q z := by
  have h_lo : 3.553057584392169102 ≤ (2*Real.pi)^2*t := by
    have h := mul_le_mul scale_bounds.1 ht_lo (by norm_num) (sq_nonneg _)
    linarith only [h]
  have h_hi : (2*Real.pi)^2*t ≤ 8.720782448802557277 := by
    have h := mul_le_mul scale_bounds.2 ht_hi ht.le (by norm_num)
    linarith only [h]
  rw [decompose, decompose]
  apply combine _ _ _ _ (minCoeff := 1.562619553294053) ht hq hz hz' (by linarith only [scale_bounds.1])
  all_goals
    apply Quad.floor _ (by norm_num : (3.553057584392169102:ℝ) < 8.720782448802557277) h_lo h_hi
    all_goals norm_num [shape, Quad.add, Quad.eval, cvv8Exact, cvv12Exact, cI8Exact, cI12Exact]

theorem interiorAnnulus_coercive (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_lo : (3/10:ℝ)^2 ≤ t) (ht_hi : t ≤ (47/100:ℝ)^2) :
    61.6897 * (t*q) ≤ interiorShellPoly 2160 8 cvv8Exact cI8Exact (470147/1250000) (178201/10000000) (50101/100000) (366581/10000000) (3699/5000000) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (2742201/10000000) (53787/5000000) (50101/100000) (5033/156250) (2667/5000000) t q z :=
  le_trans (mul_le_mul_of_nonneg_right (by norm_num) (mul_pos ht hq).le)
    (interiorAnnulus_published_bound t q z ht hq hz hz' ht_lo ht_hi)

theorem interiorAnnulus_pos (t q z : ℝ) (ht : 0 < t) (hq : 0 < q) (hz : 0 ≤ z)
    (hz' : z ≤ t*q) (ht_lo : (3/10:ℝ)^2 ≤ t) (ht_hi : t ≤ (47/100:ℝ)^2) :
    0 < interiorShellPoly 2160 8 cvv8Exact cI8Exact (470147/1250000) (178201/10000000) (50101/100000) (366581/10000000) (3699/5000000) t q z +
      interiorShellPoly 30720 12 cvv12Exact cI12Exact (2742201/10000000) (53787/5000000) (50101/100000) (5033/156250) (2667/5000000) t q z :=
  lt_of_lt_of_le (mul_pos (by norm_num) (mul_pos ht hq))
    (interiorAnnulus_coercive t q z ht hq hz hz' ht_lo ht_hi)

end BW16Half2
