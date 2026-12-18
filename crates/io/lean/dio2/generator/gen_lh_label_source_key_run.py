#!/usr/bin/env python3
"""Identify actual normalized label decoder keys with the shared parent source.

Combine actual label-hash key agreement, sampler key agreement and public key
Facts. The same canonical source is used for every bounded component lane.
Usage: gen_lh_label_source_key_run.py
"""
from lh_nest import P
params=(P/'proof/LHPubRefreshRun.lean').read_text().split('theorem pub_refresh_run',1)[1].split('    {G :',1)[0]
E='sequential_generatedRoot_79';O='Stage_obfuscate.parallel_generatedRoot_100';C='Stage_obfuscate.parallel_parallel_generatedRoot_100_187'
text=f'''import LHHashLabelKeyRun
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
theorem label_source_keys_run{params}
    {{L : RegularLayout modulus_0}} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (jk jcol jp : Nat) (hjk : jk < 2) (hc : jcol < 25) (hp : jp < 5)
    (wo : {C}.Witness) {{outO : _}}
    (hb : {C}.body Backend.backend model GeneratedClaim.stage_0_params x (jk*125+jcol*5+jp)
      (octx_187 (i := jk*125+jcol*5+jp) cL wo).inputs outO wo) :
    ![{C}.w_63_0 (octx_187 (i := jk*125+jcol*5+jp) cL wo),
      {C}.w_280_0 (octx_187 (i := jk*125+jcol*5+jp) cL wo)] =
      fun k ↦ labelSourceKey cS L hm k ⟨jk, hjk⟩ := by
  let co := octx_187 (i := jk*125+jcol*5+jp) cL wo
  have hr := Stage_obfuscate.hash_raw_source187 octx hob x cL hlctx jk jcol jp hjk hc hp wo hb
  have he := hash_label_keys_run octx hin hob witness cS hctx hbS x hxbit hL hm
  have hraw : Stage_obfuscate.hashSourceRaw187 co = labelSourceRaw cS := hr.trans he.symm
  have hs := (refresh_keys_run octx hin hob witness x hxbit cS hctx hbS cL hlctx hbL).2
  have hseed : {C}.w_5_0 co = {E}.w_345_0 cS := by
    simp only [co, octx_187_w_5_0, {O}.w_48_0, hlctx,
      Stage_obfuscate.refreshLaneInputs, Stage_obfuscate.generatedRoot.w_1_0, hin, obfInputs,
      {E}.w_345_0, hctx, refreshStepInputs, generatedRoot.w_26_0, evalCtx, evalInputs]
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
'''
(P/'proof/LHLabelSourceKeyRun.lean').write_text(text)
print('Generated actual normalized source key correspondence')
