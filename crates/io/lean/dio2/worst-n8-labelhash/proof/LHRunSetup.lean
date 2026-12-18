import LHLastRun2

/-! Canonical gadget and integer lift of the obfuscation's scalar payload mask. -/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The gadget fixed by the toy backend layout. -/
noncomputable def runGadget : ExactMatrix Stage_evaluate.modulus_0 8 1 25 :=
  castMatrixColumns layout0_digits (regularGadgetMatrix Backend.layout0)

/-- The canonical gadget satisfies the actual runtime contract. -/
theorem runGadget_runs : gadgetMatrixRuns Backend.backend 4096 25 runGadget := by
  refine ⟨Backend.layout0, backend_layout, ?_, ?_, layout0_digits.symm, rfl⟩
  · rfl
  · exact_mod_cast (show 25 = Backend.layout0.digitCount by simpa using layout0_digits.symm)

/-- An integer representative of the actual scalar payload mask. -/
noncomputable def runPayloadMask {model : HashModel}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params) :
    ErrorPoly 8 :=
  centeredIntLift (Stage_obfuscate.generatedRoot.w_38_0 octx 0 0)

/-- Reducing the integer representative recovers every entry of the scalar matrix. -/
theorem runPayloadMask_eq {model : HashModel}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params) :
    Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 (runPayloadMask octx) := by
  funext i j
  have hi : i = 0 := Subsingleton.elim _ _
  have hj : j = 0 := Subsingleton.elim _ _
  subst i
  subst j
  exact (reducePoly_centeredIntLift (by norm_num [Stage_obfuscate.modulus_0])
    (by norm_num) _).symm

end LHProof
