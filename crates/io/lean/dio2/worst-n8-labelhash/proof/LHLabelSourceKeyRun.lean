import LHHashLabelKeyRun
import LHHashPublishedRaw
import LHLabelSourceModel
import LHCombPubKeys

/-! Generated actual normalized label-source key correspondence. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Every actual normalized label key is the corresponding shared source column. -/
theorem label_source_keys_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hrun : GeneratedClaim.Runs model external execution)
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
    (x : Fin 2) (hxbit : familyAtInt external.input_22 0 = Int.ofNat x)
    (cL : Stage_obfuscate.parallel_generatedRoot_100.Ctx Backend.backend model GeneratedClaim.stage_0_params x)
    (hlctx : cL.inputs = Stage_obfuscate.refreshLaneInputs octx)
    (hbL : Stage_obfuscate.parallel_generatedRoot_100.body Backend.backend model GeneratedClaim.stage_0_params
      x cL.inputs (Stage_obfuscate.refreshLaneOutputs octx x) cL.witness)

    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (jk jcol jp : Nat) (hjk : jk < 2) (hc : jcol < 25) (hp : jp < 5)
    (wo : Stage_obfuscate.parallel_parallel_generatedRoot_100_187.Witness) {outO : _}
    (hb : Stage_obfuscate.parallel_parallel_generatedRoot_100_187.body Backend.backend model GeneratedClaim.stage_0_params x (jk*125+jcol*5+jp)
      (octx_187 (i := jk*125+jcol*5+jp) cL wo).inputs outO wo) :
    ![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_63_0 (octx_187 (i := jk*125+jcol*5+jp) cL wo),
      Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_280_0 (octx_187 (i := jk*125+jcol*5+jp) cL wo)] =
      fun k ↦ labelSourceKey cS L hm k ⟨jk, hjk⟩ := by
  let co := octx_187 (i := jk*125+jcol*5+jp) cL wo
  have hr := Stage_obfuscate.hash_raw_source187 octx hob x cL hlctx jk jcol jp hjk hc hp wo hb
  have he := hash_label_keys_run octx hin hob witness cS hctx hbS x hxbit hL hm
  have hraw : Stage_obfuscate.hashSourceRaw187 co = labelSourceRaw cS := hr.trans he.symm
  have hs := (refresh_keys_run octx hin hob witness x hxbit cS hctx hbS cL hlctx hbL).2
  have hseed : Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_5_0 co = sequential_generatedRoot_79.w_345_0 cS := by
    simp only [co, octx_187_w_5_0, Stage_obfuscate.parallel_generatedRoot_100.w_48_0, hlctx,
      Stage_obfuscate.refreshLaneInputs, Stage_obfuscate.generatedRoot.w_1_0, hin, obfInputs,
      sequential_generatedRoot_79.w_345_0, hctx, refreshStepInputs, generatedRoot.w_26_0, evalCtx, evalInputs]
  have hpkey := Stage_obfuscate.comb_pub_key_187 co hb hseed
  have hright : Stage_obfuscate.hashSourceRight187 co = labelSourceRight cS := by
    funext k j
    fin_cases k <;> fin_cases j
    · simpa only [Stage_obfuscate.hashSourceRight187, labelSourceRight, Matrix.cons_val_zero,
        Matrix.cons_val_one, co, octx_187_w_4_0] using
        (congrFun (congrFun hs 0) 1).symm
    · simpa only [Stage_obfuscate.hashSourceRight187, labelSourceRight, Matrix.cons_val_zero,
        Matrix.cons_val_one] using congrFun hpkey 0
    · simpa only [Stage_obfuscate.hashSourceRight187, labelSourceRight, Matrix.cons_val_zero,
        Matrix.cons_val_one, co, octx_187_w_50_0] using
        (congrFun (congrFun hs 1) 1).symm
    · simpa only [Stage_obfuscate.hashSourceRight187, labelSourceRight, Matrix.cons_val_zero,
        Matrix.cons_val_one] using congrFun hpkey 1
  have hi := Stage_obfuscate.hash_selector187 hjk hc hp co
  have H := Stage_obfuscate.hash_source_key187 co hb hL hexact hm ⟨jk, hjk⟩ hi
  simpa only [hraw, hright, labelSourceKey] using H
end Stage_evaluate
