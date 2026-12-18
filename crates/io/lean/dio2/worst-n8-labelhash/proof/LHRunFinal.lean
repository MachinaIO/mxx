import LHLastRun2
import LHRequirementAll
import LHRefreshOutput

/-!
# Final assembly at refreshed error bound one

The actual refreshed step invariant suffices for the final evaluator obligation.
The run supplies the selector requirement, validity bounds, and ideal indices;
the concrete toy parameters supply the final noise margin. Construction of the
refreshed invariant and its published payload remains a separate obligation.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The final decoder's complete noise envelope at refreshed coefficient bound one. -/
theorem last_noise_margin :
    2 * (54 * 8 * 1 * 22011706 + 25 * 8 *
      (4 * ((25 + 25) * 8 * 1 * (4096 / 2) + (25 + 25) * 8 *
        ((25 + 25) * 8 * ((25 + 25) * 8 * 1 * (4096 / 2) + 1 * 1) *
          (4096 / 2) + 8 * 1 * 0) * (4096 / 2)) + 4 * (8 * 1 * 0)) *
      (4096 / 2) + smudgeBound 1 + 4) < Stage_evaluate.decodeQuotient := by
  norm_num [smudgeBound, Stage_evaluate.decodeQuotient]

/-- The last input and its clear payload imply the exact final obligation of `CorrectInputs`. -/
theorem final_of_lastInput {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hrun : GeneratedClaim.Runs model external execution)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (index0 index1 : Fin 4)
    (hindex1 : (index1.val : Int) = idealEntry external.input_5 0 index0 +
      external.input_22 1 + external.input_23 1)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25}
    (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {sm : ErrorPoly 8} {payload : Fin 1 → ErrorPoly 8}
    (S : Stage_evaluate.lastInput (evalCtx (model := model) external execution witness) G sm tp
      (idealEntry external.input_5 0 index0).toNat 1 payload
      (anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0)))
    (hp : ∀ r, Stage_evaluate.generatedRoot.w_79_13
      (evalCtx (model := model) external execution witness) r =
        fun _ _ ↦ reducePoly Stage_evaluate.modulus_0 8 (payload r)) :
    FinalMonomial (Stage_evaluate.generatedRoot.w_462_0
      (evalCtx (model := model) external execution witness))
      (idealEntry external.input_5 1 index1).toNat := by
  have hvalid := hrun.1
  have htable := hvalid.2.2.2.2.2.1
  have hfirst := htable ⟨index0.val, by omega⟩
  have hx := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 1
  have hy := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 1
  have hfirst' : 0 ≤ idealEntry external.input_5 0 index0 ∧
      idealEntry external.input_5 0 index0 ≤ 1 := by
    simpa [idealEntry] using hfirst
  have he : (external.input_22 1).toNat +
      (idealEntry external.input_5 0 index0).toNat + (external.input_23 1).toNat < 4 := by
    omega
  have hidx : (external.input_22 1).toNat +
      (idealEntry external.input_5 0 index0).toNat + (external.input_23 1).toNat = index1.val := by
    omega
  have hreq := hrun.2.2.2.1
  rw [hrun.2.2.2.2.2] at hreq
  obtain ⟨_, _, _, _, _, _, h10, h11⟩ := req_all hreq
  obtain ⟨e, _, hle⟩ := S.labelMonomial 0
  have hlp := hp 0
  rw [hle] at hlp
  have h := last_run2 hvalid octx hin hob witness hbody htp hG S he hle hlp
    (fun i hi ↦ ⟨h10 i hi, h11 i hi⟩) last_noise_margin
  have heq : idealEntry external.input_5 1 index1 =
      external.input_5 ⟨4 + ((external.input_22 1).toNat +
        (idealEntry external.input_5 0 index0).toNat + (external.input_23 1).toNat),
        by omega⟩ := by
    apply congrArg external.input_5
    apply Fin.ext
    change 4 * 1 + index1.val = 4 + ((external.input_22 1).toNat +
      (idealEntry external.input_5 0 index0).toNat + (external.input_23 1).toNat)
    omega
  rw [heq]
  exact h

end LHProof
