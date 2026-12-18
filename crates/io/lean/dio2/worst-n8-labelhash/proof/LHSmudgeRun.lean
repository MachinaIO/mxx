import LHPrfRun
import LHSmudgeLast

/-!
# The decoder smudge of the last step in a run

Member `0`: the PRF (`prf_member0_run`) encodes `X^z (t̄, 1) G`, the readout LUT with the
obfuscation's switching ciphertexts (`lut1_hswitch`) and the step input's helpers turns it into
the odd digit `readoutDigit z` at `X^0` (`member0_run`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The helper hypotheses of the readout LUT (`luttotal_generatedRoot_442`) from the step input. -/
theorem lut1_hhelp {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Stage_evaluate.Params} (ctx : Stage_evaluate.generatedRoot.Ctx backend hashModel params)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 54}
    (S : Stage_evaluate.lastInput ctx G sm tp z B labelPayload anchor) :
    ∀ i : Nat, (hi : i < 8) → ∀ pos : Fin 8,
      ((pos : Nat) : Int) = Stage_evaluate.luttotal_generatedRoot_442.sel ctx i →
      Rel sm (Stage_evaluate.luttotal_generatedRoot_442.P ctx i)
        (fun j ↦ reducePoly Stage_evaluate.modulus_0 8
          (unitPair (substT (Stage_evaluate.luttotal_generatedRoot_442.index ctx i).toNat sm) j) • G)
        ![Stage_evaluate.luttotal_generatedRoot_442.fam0 ctx pos,
          Stage_evaluate.luttotal_generatedRoot_442.fam1 ctx pos] B := by
  have hidx : ∀ i, i < 8 → Stage_evaluate.luttotal_generatedRoot_442.index ctx i =
      2 * Stage_evaluate.luttotal_generatedRoot_442.sel ctx i + 1 := by
    intro i hi
    interval_cases i <;> rfl
  have hodd : ∀ i, i < 8 → Odd (Stage_evaluate.luttotal_generatedRoot_442.index ctx i).toNat := by
    intro i hi
    simp only [Stage_evaluate.luttotal_generatedRoot_442.index]
    interval_cases i <;> decide
  intro i hi pos hpos
  have h := S.helper_at (Stage_evaluate.luttotal_generatedRoot_442.index ctx)
    (Stage_evaluate.luttotal_generatedRoot_442.sel ctx) hidx hodd i hi pos hpos
  rw [substT_eq (hodd i hi)]
  exact h

/-- **Member `0` of the decoder smudge in a run**: the readout LUT of the PRF value encodes an
odd digit `readoutDigit zp` at `X^0` under `(t̄, 1)`. -/
theorem member0_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int))
    (c : Stage_obfuscate.parallel_generatedRoot_58.Ctx Backend.backend model
      GeneratedClaim.stage_0_params x)
    (hc : Stage_obfuscate.parallel_generatedRoot_58.body Backend.backend model
      GeneratedClaim.stage_0_params x c.inputs
        (Stage_obfuscate.generatedRoot.w_58_0 octx x, Stage_obfuscate.generatedRoot.w_58_1 octx x,
          Stage_obfuscate.generatedRoot.w_58_2 octx x, Stage_obfuscate.generatedRoot.w_58_3 octx x,
          Stage_obfuscate.generatedRoot.w_58_4 octx x, Stage_obfuscate.generatedRoot.w_58_5 octx x,
          Stage_obfuscate.generatedRoot.w_58_6 octx x, Stage_obfuscate.generatedRoot.w_58_7 octx x,
          Stage_obfuscate.generatedRoot.w_58_8 octx x, Stage_obfuscate.generatedRoot.w_58_9 octx x,
          Stage_obfuscate.generatedRoot.w_58_10 octx x, Stage_obfuscate.generatedRoot.w_58_11 octx x,
          Stage_obfuscate.generatedRoot.w_58_12 octx x, Stage_obfuscate.generatedRoot.w_58_13 octx x,
          Stage_obfuscate.generatedRoot.w_58_14 octx x, ())
        c.witness)
    (hcin : c.inputs = (Stage_obfuscate.generatedRoot.w_51_0 octx, Stage_obfuscate.generatedRoot.w_38_0 octx,
        Stage_obfuscate.generatedRoot.w_52_0 octx, Stage_obfuscate.generatedRoot.w_53_0 octx,
        Stage_obfuscate.generatedRoot.w_54_0 octx, Stage_obfuscate.generatedRoot.w_55_0 octx,
        Stage_obfuscate.generatedRoot.w_0_0 octx, Stage_obfuscate.generatedRoot.w_0_1 octx,
        Stage_obfuscate.generatedRoot.w_1_0 octx, Stage_obfuscate.generatedRoot.w_56_0 octx,
        Stage_obfuscate.generatedRoot.w_57_0 octx, ()))
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {sm : ErrorPoly 8} {z B e : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 54}
    (S : Stage_evaluate.lastInput (evalCtx (model := model) external execution witness) G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness) 0 =
      fun _ _ ↦ reducePoly Stage_evaluate.modulus_0 8 (Xe e))
    (hreq : ∀ i : Nat, i < 16 →
      familyAtInt external.input_10 (2 * (i : Int)) + familyAtInt external.input_10 (2 * (i : Int) + 1) = 1 ∧
        familyAtInt external.input_11 (2 * (i : Int)) + familyAtInt external.input_11 (2 * (i : Int) + 1) = 1) :
    ∃ zp : Nat, Rel sm ![![Stage_evaluate.generatedRoot.w_426_0 (evalCtx (model := model) external execution witness), Stage_evaluate.generatedRoot.w_430_0 (evalCtx (model := model) external execution witness)],
        ![Stage_evaluate.generatedRoot.w_434_0 (evalCtx (model := model) external execution witness), Stage_evaluate.generatedRoot.w_438_0 (evalCtx (model := model) external execution witness)]]
      (fun j ↦ reducePoly Stage_evaluate.modulus_0 8 (((Stage_evaluate.readoutDigit zp : Int) : ErrorPoly 8) * Xe 0 * unitPair tp j) • G)
      ![Stage_evaluate.generatedRoot.w_444_0 (evalCtx (model := model) external execution witness), Stage_evaluate.generatedRoot.w_450_0 (evalCtx (model := model) external execution witness)]
      (8 * ((25 + 25) * 8 * B * (Backend.layout0.base / 2) + (25 + 25) * 8 *
        (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (Backend.layout0.base / 2) + 1 *
          (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (Backend.layout0.base / 2) + 1 * B)) *
            (Backend.layout0.base / 2) + 8 * 1 * 0)))) * (Backend.layout0.base / 2) + 8 * 1 * 0)) *
        (Backend.layout0.base / 2)) + 8 * (8 * 1 * 0)) := by
  obtain ⟨zp, henc⟩ := prf_member0_run hvalid octx hin hob witness hbody x hx c hc hcin htp hG S hle hlp hreq
  have hc1 : c.inputs.2.1 = Stage_obfuscate.generatedRoot.w_38_0 octx := by rw [hcin]
  exact ⟨zp, Stage_evaluate.lut1_member0 (evalCtx (model := model) external execution witness) hbody backend_layout rfl layout0_digits hG henc
    (lut1_hhelp (evalCtx (model := model) external execution witness) S) (fun i j ↦ lut1_hswitch octx hob witness x hx c hc hc1 htp hG i j)⟩

end LHProof
