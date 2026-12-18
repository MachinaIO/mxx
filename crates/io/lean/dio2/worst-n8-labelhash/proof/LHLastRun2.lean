import LHSmudgeTotal
import LHLastRun

/-!
# The last step of a run with its decoder smudge

`last_run` with the decoder smudge discharged (`smudge_run`, `Stage_evaluate.smudge_out`): the
last step decodes the transition's output from the step input, the published label payload, the
selector requirement and the noise budget.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

theorem layout0_base : Backend.layout0.base = 4096 := by
  decide +kernel

/-- The decoder smudge's bound in a run (`smudge_run`'s, through `smudge_out`). -/
abbrev smudgeBound (B : Nat) : Nat :=
  25 * 8 * ((7 + 1) * (8 * ((25 + 25) * 8 * B * (4096 / 2) + (25 + 25) * 8 *
        (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (4096 / 2) + 1 *
          (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (4096 / 2) + 1 * B)) *
            (4096 / 2) + 8 * 1 * 0)))) * (4096 / 2) + 8 * 1 * 0)) *
        (4096 / 2)) + 8 * (8 * 1 * 0))) * (4096 / 2)

/-- **The last step of a run** with the decoder smudge discharged. -/
theorem last_run2 {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {sm : ErrorPoly 8} {z B : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    (S : Stage_evaluate.lastInput (evalCtx (model := model) external execution witness) G sm tp z B
      labelPayload (anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0)))
    (he : (external.input_22 1).toNat + z + (external.input_23 1).toNat < 4)
    -- The label payload is published, and the PRF selectors are one-hot.
    {e : Nat} (hle : labelPayload 0 = Xe e)
    (hlp : Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness) 0 =
      fun _ _ ↦ reducePoly Stage_evaluate.modulus_0 8 (Xe e))
    (hreq : ∀ i : Nat, i < 16 →
      familyAtInt external.input_10 (2 * (i : Int)) + familyAtInt external.input_10 (2 * (i : Int) + 1) = 1 ∧
        familyAtInt external.input_11 (2 * (i : Int)) + familyAtInt external.input_11 (2 * (i : Int) + 1) = 1)
    -- The noise budget.
    (hnoise : 2 * (54 * 8 * B * 22011706 + 25 * 8 *
        (4 * ((25 + 25) * 8 * B * (4096 / 2) + (25 + 25) * 8 *
          ((25 + 25) * 8 * ((25 + 25) * 8 * B * (4096 / 2) + 1 * B) * (4096 / 2) + 8 * 1 * 0) *
            (4096 / 2)) + 4 * (8 * 1 * 0)) * (4096 / 2) + smudgeBound B + 4) < Stage_evaluate.decodeQuotient) :
    FinalMonomial (Stage_evaluate.generatedRoot.w_462_0
        (evalCtx (model := model) external execution witness))
      (external.input_5 ⟨4 + ((external.input_22 1).toNat + z + (external.input_23 1).toNat),
        by omega⟩).toNat := by
  have EF0 := (Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness)
    hbody).c0
  have hx0 := EF0.h82_0_1
  have hx1 := EF0.h82_0_2
  set x : Fin 2 := ⟨(Stage_evaluate.generatedRoot.w_82_0
    (evalCtx (model := model) external execution witness)).toNat, by omega⟩ with hxdef
  have hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)
      = ((x.val : Nat) : Int) := by
    simp only [hxdef]
    omega
  obtain ⟨c, hc, hcin⟩ := Stage_obfuscate.chunk_ctx octx hob x
  obtain ⟨δ, hodd, hδ, hrel⟩ := smudge_run hvalid octx hin hob witness hbody x hx c hc hcin htp hG S hle hlp hreq
  obtain ⟨T, es, M, hs, hes, hTH, hM⟩ := Stage_evaluate.smudge_out (evalCtx (model := model) external execution witness) hbody backend_layout rfl layout0_digits hG
    δ hodd hδ hrel
  rw [layout0_base] at hes
  exact last_run hvalid octx hin hob witness hbody htp hG S he hs hes hTH hM hnoise

end LHProof
