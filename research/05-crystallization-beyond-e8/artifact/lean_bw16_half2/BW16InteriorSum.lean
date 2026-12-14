import BW16Half2Defs

namespace BW16Half2

private theorem accumulate_terms (s : List Vec16I)
    (f f₁ f₂ f₃ f₄ f₅ : Vec16I → ℝ) (a b c d e : ℝ) (acc : ℝ)
    (h : ∀ v ∈ s, a*f₁ v + b*f₂ v + c*f₃ v + d*f₄ v + e*f₅ v ≤ f v) :
    acc + a*(s.map f₁).sum + b*(s.map f₂).sum + c*(s.map f₃).sum +
        d*(s.map f₄).sum + e*(s.map f₅).sum ≤
    s.foldl (fun z v => z + f v) acc := by
  induction s generalizing acc with
  | nil => simp
  | cons v vs ih =>
    have h₁ := h v (by simp)
    have h₂ := ih (acc + f v) (fun w hw => h w (List.mem_cons_of_mem _ hw))
    simp only [List.map_cons, List.sum_cons, List.foldl_cons]
    linarith only [h₁, h₂]

theorem interior_weighted_shell (s : List Vec16I) (cv ci a₂ a₄ b₂ b₄ b₆ : ℝ)
    (k u : Fin 16 → ℝ) (hc : 0 ≤ cv) (hi : 0 ≤ ci)
    (hlo : ∀ v ∈ s, let x := 2*Real.pi*dot16R v k;
                     a₂*x^2 - a₄*x^4 ≤ 1-Real.cos x)
    (hhi : ∀ v ∈ s, let x := 2*Real.pi*dot16R v k;
                     1-Real.cos x ≤ b₂*x^2 - b₄*x^4 + b₆*x^6) :
    cv*(a₂*(2*Real.pi)^2*(s.map (fun v => (dot16R v k)^2*(dot16R v u)^2)).sum -
        a₄*(2*Real.pi)^4*(s.map (fun v => (dot16R v k)^4*(dot16R v u)^2)).sum) -
    ci*normSqR u*(b₂*(2*Real.pi)^2*(s.map (fun v => (dot16R v k)^2)).sum -
        b₄*(2*Real.pi)^4*(s.map (fun v => (dot16R v k)^4)).sum +
        b₆*(2*Real.pi)^6*(s.map (fun v => (dot16R v k)^6)).sum) ≤
      shellBlochQuad s cv ci k u := by
  let p := 2*Real.pi
  have h := accumulate_terms s
    (fun v => (1-Real.cos (p*dot16R v k))*(cv*(dot16R v u)^2-ci*normSqR u))
    (fun v => (dot16R v k)^2*(dot16R v u)^2)
    (fun v => (dot16R v k)^4*(dot16R v u)^2)
    (fun v => (dot16R v k)^2) (fun v => (dot16R v k)^4) (fun v => (dot16R v k)^6)
    (cv*a₂*p^2) (-cv*a₄*p^4) (-ci*normSqR u*b₂*p^2)
    (ci*normSqR u*b₄*p^4) (-ci*normSqR u*b₆*p^6) 0 (by
      intro v hv
      have l := mul_le_mul_of_nonneg_right (hlo v hv) (mul_nonneg hc (sq_nonneg (dot16R v u)))
      have r := mul_le_mul_of_nonneg_right (hhi v hv) (mul_nonneg hi (normSqR_nonneg u))
      dsimp only [p] at *
      linarith only [l,r])
  dsimp only [p] at h
  unfold shellBlochQuad
  linarith only [h]

end BW16Half2
