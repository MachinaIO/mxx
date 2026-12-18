import LHInitialChain
import LHInitialRun

/-!
# Transport initial chain-bit encodings into the actual refreshing step

Keep the supplied initial mask, its wire identity and one obfuscation witness.
These are the chain-bit sources of the first clear/ciphertext hash-state family.
-/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut Stage_evaluate

/-- The actual chain input families encode the same signed bits as the clear root family. -/
theorem initial_chain_input_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    (hs : Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 = reducePoly modulus_0 8 sm)
    (hG : gadgetMatrixRuns Backend.backend 4096 25 G) (i : Fin 8) :
    Rel sm (rootKey model (sequential_generatedRoot_79.w_345_0 cS) tagChain
      [.bytes wMember, .integer (Int.ofNat i)] 0)
      (fun j ↦ reducePoly modulus_0 8
        (Xe ((8 * external.input_1 i) % 16).toNat * unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_521_0 cS i,
        sequential_generatedRoot_79.w_523_0 cS i] 1 := by
  have h := Stage_obfuscate.initial_chain_rows octx hob hs hG i
  have hseed : sequential_generatedRoot_79.w_345_0 cS =
      Stage_obfuscate.generatedRoot.w_1_0 octx := by
    simp only [sequential_generatedRoot_79.w_345_0, hctx, refreshStepInputs,
      generatedRoot.w_26_0, evalCtx, evalInputs, Stage_obfuscate.generatedRoot.w_1_0, hin,
      obfInputs]
  have hx : Stage_obfuscate.generatedRoot.w_48_0 octx = external.input_1 := by
    simp only [Stage_obfuscate.generatedRoot.w_48_0, hin, obfInputs]
  rw [hseed]
  simp only [sequential_generatedRoot_79.w_521_0, sequential_generatedRoot_79.w_523_0,
    hctx, refreshStepInputs]
  rw [art_9 octx hob witness, art_10 octx hob witness]
  simpa only [hx] using h

end LHProof
