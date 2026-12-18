import Stage_evaluate_Facts
import LHLanes_Stage_evaluate
import LHSite

/-! Prototype: the last step's first public multiplication from the exported facts. -/

set_option maxHeartbeats 4000000
set_option linter.unusedVariables false

namespace Stage_evaluate

local notation "mxxNat0" => 1809251394327365744250316798798350396453362684746139641520435240552807944993
local notation "mxxNat1" => 113107624228963781594181033493101362863303517002274961336238933002853352749086
local notation "mxxNat2" => 863935873156883483801380117968366215126379110035682292552423746066406578471
local notation "mxxNat3" => 1224430409422355437355602951403039070751149016291967033667224370016023747552
local notation "mxxNat4" => 1577331461107503857687361648278377550964861539914994428956938744873164216254
local notation "mxxNat5" => 231620637999516441280060882203998849893024391639068770271694775176939662912
local notation "mxxNat6" => 286408645742909803465705372805876867840931182364166978575391001671831167302
local notation "mxxNat7" => 298711634382445948711902742905408453456759239282082071569621589367657095967
local notation "mxxNat8" => 904625697163682872125158399399175198226681342373069820760217620276403972497
local notation "mxxNat9" => 219089036031829445592811799854487743320524387605977847215365204910691587089
local notation "mxxNat10" => 1356938545745524308187737599098762797340022013559604731140326430414605958745
local notation "mxxNat11" => 69651077346313943864396058020757492305254423511695592355057284522313460167605
local notation "mxxMat0" => Mxx.Primitives.ExactMatrix modulus_0 8 1 1
local notation "mxxMat1" => Mxx.Primitives.ExactMatrix modulus_0 8 1 50
local notation "mxxMat2" => Mxx.Primitives.ExactMatrix modulus_0 8 1 25
local notation "mxxMat3" => Mxx.Primitives.ExactMatrix modulus_0 8 25 1
local notation "mxxMat4" => Mxx.Primitives.ExactMatrix modulus_0 8 1 54
local notation "mxxMat5" => Mxx.Primitives.ExactMatrix modulus_0 8 54 1
local notation "mxxMat6" => Mxx.Primitives.ExactMatrix modulus_0 8 2 1
local notation "mxxMat7" => Mxx.Primitives.ExactMatrix modulus_0 8 50 1
local notation "mxxMat8" => Mxx.Primitives.ExactMatrix modulus_0 8 25 25
local notation "mxxMat9" => Mxx.Primitives.ExactMatrix modulus_0 8 2 25
local notation "mxxMat10" => Mxx.Primitives.ExactMatrix modulus_0 8 2 54
local notation "mxxMat11" => Mxx.Primitives.ExactMatrix modulus_1 8 1 1


open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

theorem last_mul_public_2 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : mxxMat2} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm α : ErrorPoly 8} {K : Nat} (hα : SmulGain α K) {Ba : Nat}
    (ha : Rel sm ![![(generatedRoot.w_109_0 ctx), (generatedRoot.w_111_0 ctx)], ![(generatedRoot.w_113_0 ctx), (generatedRoot.w_115_0 ctx)]]
      (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G) ![(generatedRoot.w_125_0 ctx), (generatedRoot.w_127_0 ctx)] Ba)
    {ts : Fin 2 → mxxMat2} {Bs : Nat}
    (hs : Rel sm ![![(hashModel.sample modulus_0 8 1 25 (generatedRoot.w_26_0 ctx) (MxxRuntime.completeHashTag ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 115, 116, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le (1), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]))), (hashModel.sample modulus_0 8 1 25 (generatedRoot.w_26_0 ctx) (MxxRuntime.completeHashTag ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 115, 116, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le (1), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)])))], ![(hashModel.sample modulus_0 8 1 25 (generatedRoot.w_26_0 ctx) (MxxRuntime.completeHashTag ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 115, 116, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le (1), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]))), (hashModel.sample modulus_0 8 1 25 (generatedRoot.w_26_0 ctx) (MxxRuntime.completeHashTag ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 115, 116, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le (1), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)])))]] ts ![(generatedRoot.w_153_0 ctx), (generatedRoot.w_167_0 ctx)] Bs)
    (hpayload : (generatedRoot.w_163_0 ctx) = fun _ _ ↦ reducePoly modulus_0 8 α) :
    Rel sm ![![(generatedRoot.w_139_0 ctx), (generatedRoot.w_141_0 ctx)], ![(generatedRoot.w_150_0 ctx), (generatedRoot.w_151_0 ctx)]]
      (fun j ↦ reducePoly modulus_0 8 α • ts j) ![(generatedRoot.w_165_0 ctx), (generatedRoot.w_169_0 ctx)]
      ((25 + 25) * 8 * Ba * (L.base / 2) + K * Bs) := by
  have F := generatedRoot.facts ctx hbody
  have F1 := F.c1
  have F2 := F.c2
  have F3 := F.c3
  refine mul_public_facts (Y := ![(generatedRoot.w_152_0 ctx), (generatedRoot.w_166_0 ctx)]) (by norm_num) (by norm_num [modulus_0]) (by norm_num) L hL hexact hm hG hα ha hs
    hpayload (fun i t ↦ parallel_generatedRoot_128.lane hL hm (F1.h128_2 i) t)
    F1.h129_0 F1.h130_0 F1.h132_0 F1.h133_0 F1.h135_0 F1.h136_0
    (fun i current next hi h ↦ sequential_generatedRoot_138.step hi h) F1.h138_2
    (fun k b ↦ ?_) (fun b ↦ ?_) (fun b ↦ ?_)
  · fin_cases k <;> fin_cases b
    · exact F1.h139_0
    · exact F1.h141_0
    · exact F2.h150_0
    · exact F2.h151_0
  · fin_cases b
    · exact F2.h152_0
    · exact F3.h166_0
  · fin_cases b <;> rfl

end Stage_evaluate
