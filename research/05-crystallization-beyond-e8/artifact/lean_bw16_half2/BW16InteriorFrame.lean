import BW16InteriorTensorDefs

namespace BW16Half2

private abbrev Index (d : ℕ) := Fin (2*d) → Fin 16

private noncomputable def pairing {d : ℕ} (f g : Index d → ℝ) := ∑ i, f i * g i

private noncomputable def tensorSum (s : List Vec16I) (d : ℕ) (i : Index d) : ℝ :=
  (s.map (fun v => interiorTensorPower d (fun j => (v.get j : ℝ)) i)).sum

private theorem inner_as_sum (x y : Fin 16 → ℝ) :
    inner16R x y = ∑ i, x i*y i := by
  simp [inner16R, Fin.sum_univ_succ]
  ring

private theorem kernel_pair (d : ℕ) (x y : Fin 16 → ℝ) :
    pairing (interiorTensorPower d x) (interiorTensorPower d y) = (inner16R x y)^(2*d) := by
  classical
  unfold pairing interiorTensorPower
  simp_rw [← Finset.prod_mul_distrib]
  rw [inner_as_sum, Fintype.sum_pow]

private theorem pair_comm {d : ℕ} (f g : Index d → ℝ) :
    pairing f g = pairing g f := by simp only [pairing, mul_comm]

private theorem pair_tensor (s : List Vec16I) (d : ℕ) (f : Index d → ℝ) :
    pairing (tensorSum s d) f =
      (s.map (fun v => pairing (interiorTensorPower d (fun j => (v.get j : ℝ))) f)).sum := by
  induction s with
  | nil => simp [pairing,tensorSum]
  | cons v vs ih =>
    simp only [List.map_cons,List.sum_cons]
    rw [← ih]
    simp only [pairing,tensorSum,List.map_cons,List.sum_cons,add_mul,Finset.sum_add_distrib]

private theorem pair_eval (s : List Vec16I) (d : ℕ) (k : Fin 16 → ℝ) :
    pairing (tensorSum s d) (interiorTensorPower d k) =
      (s.map (fun v => (dot16R v k)^(2*d))).sum := by
  rw [pair_tensor]
  simp_rw [kernel_pair]
  rfl

private theorem int_dot_real (v w : Vec16I) :
    dot16R w (fun j => (v.get j : ℝ)) = (dot16 v w : ℝ) := by
  simp [dot16R, dot16, Vec16I.get, mul_comm]

private theorem sum_energy (s : List Vec16I) (d : ℕ) :
    pairing (tensorSum s d) (tensorSum s d) =
      ((s.map (fun v => (s.map (fun w => (dot16 v w)^(2*d))).sum)).sum : ℤ) := by
  rw [pair_tensor]
  simp only [Int.cast_list_sum, List.map_map]
  congr 1
  apply List.map_congr_left
  intro v hv
  rw [pair_comm, pair_eval]
  simp [int_dot_real, Function.comp_def]

/-- Vanishing squared tensor residual turns an integer frame-potential identity
into an identity for every real wavevector. The comparison tensor is supplied
with its contraction against a power and its squared norm. -/
theorem interior_frame_moment (s : List Vec16I) (d : ℕ) (l p denom : ℝ)
    (hden : denom ≠ 0) (W : (Fin (2*d) → Fin 16) → ℝ)
    (heval : ∀ k, (∑ i, W i * interiorTensorPower d k i) = p*(normSqR k)^d)
    (hw : (∑ i, W i ^ 2) = p*denom)
    (hn : ∀ v ∈ s, (dot16 v v : ℝ) = l)
    (he : ((s.map (fun v => (s.map (fun w => (dot16 v w)^(2*d))).sum)).sum : ℤ) =
      (s.length : ℝ)^2 * l^(2*d) * p / denom)
    (k : Fin 16 → ℝ) :
    (s.map (fun v => (dot16R v k)^(2*d))).sum =
      ((s.length : ℝ)*l^d*p/denom)*(normSqR k)^d := by
  classical
  let T := tensorSum s d
  let c := (s.length : ℝ)*l^d/denom
  have hcross : pairing T W = (s.length : ℝ)*(p*l^d) := by
    rw [show T = tensorSum s d from rfl, pair_tensor]
    have hf : ∀ v ∈ s, pairing (interiorTensorPower d (fun j => (v.get j : ℝ))) W = p*l^d := by
      intro v hv
      rw [pair_comm, pairing, heval]
      have hn' : normSqR (fun j => (v.get j : ℝ)) = (dot16 v v : ℝ) := by
        change dot16R v (fun j => (v.get j : ℝ)) = _
        exact int_dot_real v v
      rw [hn', hn v hv]
    rw [List.map_congr_left hf]
    simp
  have ht : pairing T T = (s.length : ℝ)^2 * l^(2*d) * p / denom :=
    (sum_energy s d).trans he
  have hzero : (∑ i, (T i-c*W i)^2) = 0 := by
    calc
      _ = pairing T T - 2*c*pairing T W + c^2*(∑ i, W i^2) := by
        unfold pairing
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro i hi
        ring
      _ = 0 := by
        rw [ht,hcross,hw, show 2*d=d+d by omega,pow_add]
        dsimp only [c]
        field_simp
        ring
  have hpoint (i : Index d) : T i = c*W i := by
    have hle := Finset.single_le_sum (f := fun j => (T j-c*W j)^2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)
    nlinarith only [hle,hzero,sq_nonneg (T i-c*W i)]
  rw [← pair_eval]
  change (∑ i, T i * interiorTensorPower d k i) = _
  simp_rw [hpoint, mul_assoc]
  rw [← Finset.mul_sum, heval]
  dsimp only [c]
  ring

end BW16Half2
