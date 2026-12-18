import LHInitialEncoding
import LHAgreeLastRun

/-! The actual initial hint ciphertext and its bounded binary-difference error. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh

/-- The initial hint output satisfies the step input's anchor relation at bound one. -/
theorem initial_hint {backend : BackendContext} {model : HashModel} {params : Params} {i : Nat}
    {s : ExactMatrix modulus_0 8 1 1} {sm : ErrorPoly 8}
    {anchors : Fin 1 → ExactMatrix modulus_0 8 2 54} {b : ExactMatrix modulus_0 8 1 54}
    (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (h : parallel_generatedRoot_43 backend model params i (s, 1, anchors, ()) b) :
    ∃ e : ErrorMatrix 8 1 54, CoeffBound e 1 ∧
      b = maskPart (reducePoly modulus_0 8 sm) (anchorRow (anchors 0)) +
        reduceMatrix modulus_0 8 1 54 e := by
  obtain ⟨cat, A, u, v, hcat, hA, hu, hv, hout⟩ := h
  obtain ⟨e, he, hue⟩ := initial_noise_sub hu hv
  refine ⟨e, he, ?_⟩
  rw [familyGetStatic_eq (k := 0) (by norm_num) hA] at hout
  rw [hout]
  change cat * anchors 0 + (u - v) = _
  rw [hue]
  congr 1
  funext row column
  have hr : row = 0 := Subsingleton.elim _ _
  subst row
  rw [Matrix.mul_apply, Fin.sum_univ_two, hcat 0 0, hcat 0 1]
  simp [maskPart, anchorRow, hs]
  norm_num [Matrix.one_apply, Fin.ext_iff]

end Stage_obfuscate
