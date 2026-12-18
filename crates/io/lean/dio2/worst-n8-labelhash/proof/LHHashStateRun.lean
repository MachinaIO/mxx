import LHHashStateFamily
import LHInitialChainRun
import LHHashClearRun
import LHRefInput

/-! Generated actual encrypted hash-state run proof. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual initial execution supplies every first-layer encrypted hash-state operand. -/
theorem hash_state_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (hbroot : generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {out : sequential_generatedRoot_79.OutputType}
    (hbS : sequential_generatedRoot_79.body Backend.backend model GeneratedClaim.stage_1_params
      0 cS.inputs out cS.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8}
    (hs : Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 = reducePoly modulus_0 8 sm)
    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {z : Nat} {payload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput cS G sm tp z 1 payload anchor) (i : Fin 1600) :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm ![![sequential_generatedRoot_79.w_526_0 cS i, sequential_generatedRoot_79.w_526_1 cS i], ![sequential_generatedRoot_79.w_526_2 cS i, sequential_generatedRoot_79.w_526_3 cS i]]
        (fun j ↦ reducePoly modulus_0 8 ((2 * α) * unitPair sm j) • G)
        ![sequential_generatedRoot_79.w_526_4 cS i, sequential_generatedRoot_79.w_526_5 cS i] (4 * ((25 + 25) * 8 * (L.base / 2)) + 4) ∧
      sequential_generatedRoot_79.w_526_6 cS i = fun _ _ ↦ reducePoly modulus_0 8 (2 * α) := by
  let μ : Fin 8 → ErrorPoly 8 := fun r ↦ Xe ((8 * external.input_1 r) % 16).toNat
  have hseed : sequential_generatedRoot_79.w_520_0 cS = sequential_generatedRoot_79.w_345_0 cS := by
    simp only [sequential_generatedRoot_79.w_520_0, sequential_generatedRoot_79.w_345_0, hctx, refreshStepInputs]
  apply hash_state_family cS hbS μ hL hexact hm hG
  · intro r
    exact hash_error_sign_monomial (external.input_1 r)
  · intro r
    have hc := (generatedRoot.facts (evalCtx (model := model) external execution witness)
      hbroot).c0.h19_0 r
    change generatedRoot.w_19_0 (evalCtx (model := model) external execution witness) r =
      multiplyMonomial 1 (generatedRoot.w_18_0
        (evalCtx (model := model) external execution witness) r * 8) at hc
    simp only [sequential_generatedRoot_79.w_525_0, hctx, refreshStepInputs]
    rw [hc]
    funext a b
    fin_cases a; fin_cases b
    simp [μ, multiplyMonomial, reducePoly_Xe, generatedRoot.w_18_0,
      evalCtx, evalInputs, mul_comm]
  · intro r
    rw [hseed]
    exact initial_chain_input_run octx hin hob witness cS hctx hs hG r
  · have h0 := (sequential_generatedRoot_79.facts cS hbS).c25.h522_0
    have h1 := (sequential_generatedRoot_79.facts cS hbS).c25.h524_0
    have h0 := hash_family_at h0 0 rfl
    have h1 := hash_family_at h1 0 rfl
    rw [hseed, h0, h1]
    exact S.pub
end Stage_evaluate
