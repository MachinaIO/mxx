import LHStepInput
import ExponentGadget

/-! Initial row encodings with their actual uniform-bit errors. -/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- A scalar sampled within `[-1, 1]` has a bounded integer representative. -/
theorem initial_scalar_mask {q n : Nat} {s : ExactMatrix q n 1 1} {lo hi : Int}
    (hlo : -1 ≤ lo) (hhi : hi ≤ 1) (h : uniformIntervalSample lo hi s) :
    ∃ sm : ErrorPoly n, polyNorm sm ≤ 1 ∧ s 0 0 = reducePoly q n sm := by
  obtain ⟨_, w, rfl, hw⟩ := h
  refine ⟨w 0 0, polyNorm_le_of_coeff (fun i ↦ ?_), rfl⟩
  have hc := hw 0 0 i
  omega

/-- The difference of two sampled binary matrices has coefficient bound one. -/
theorem initial_noise_sub {q n m : Nat} {u v : ExactMatrix q n 1 m}
    (hu : uniformIntervalSample 0 1 u) (hv : uniformIntervalSample 0 1 v) :
    ∃ e : ErrorMatrix n 1 m, CoeffBound e 1 ∧ u - v = reduceMatrix q n 1 m e := by
  obtain ⟨_, w, rfl, hw⟩ := hu
  obtain ⟨_, w', rfl, hw'⟩ := hv
  refine ⟨w - w', fun row column coefficient ↦ ?_, (reduceMatrix_sub w w').symm⟩
  have h1 := hw row column coefficient
  have h2 := hw' row column coefficient
  simp only [Matrix.sub_apply, Negacyclic.coeff_sub]
  omega

/-- Encoding a pair with independently sampled binary differences gives error bound one. -/
theorem initial_pair_rel {q n m : Nat} {s : ExactMatrix q n 1 1} {sm : ErrorPoly n}
    (hs : s 0 0 = reducePoly q n sm) {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {T : Fin 2 → ExactMatrix q n 1 1} {G : ExactMatrix q n 1 m}
    {u v c : Fin 2 → ExactMatrix q n 1 m}
    (hu : ∀ j, uniformIntervalSample 0 1 (u j))
    (hv : ∀ j, uniformIntervalSample 0 1 (v j))
    (hc : ∀ j, c j = matrixAdd (matrixSub
      (matrixAdd (matrixMulScalarLeft s (K 0 j)) (K 1 j))
      (matrixMulScalarLeft (T j) G)) (matrixSub (u j) (v j))) :
    Rel sm K (fun j ↦ (T j 0 0) • G) c 1 := by
  choose e he hue using fun j ↦ initial_noise_sub (hu j) (hv j)
  refine ⟨e, he, fun j ↦ ?_⟩
  rw [hc j]
  change _ + (u j - v j) = _
  rw [hue j]
  funext row column
  have hr : row = 0 := Subsingleton.elim _ _
  subst row
  simp [matrixAdd, matrixSub, matrixMulScalarLeft, matrixMul, Matrix.mul_apply, hs]

end LHProof
