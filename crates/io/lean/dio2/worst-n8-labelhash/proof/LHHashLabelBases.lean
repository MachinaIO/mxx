import LHHashLabelOperands
import LHLastInput

/-! Generated actual public bases for the label parity products. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- The actual parity base 0 is the shared public-one encoding. -/
theorem hash_label_base_0 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    (hpub : Rel sm (rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4933_0 c, parallel_sequential_generatedRoot_79_706.w_5919_0 c] 1) :
    Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_4995.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_4995.cs c) 1 ∧
      parallel_sequential_generatedRoot_79_706.w_6580_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs0 := hash_select_at F.c1.h88_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_69_0, parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_71_0, parallel_sequential_generatedRoot_79_706.w_72_0, parallel_sequential_generatedRoot_79_706.w_73_0, parallel_sequential_generatedRoot_79_706.w_74_0, parallel_sequential_generatedRoot_79_706.w_75_0, parallel_sequential_generatedRoot_79_706.w_76_0, parallel_sequential_generatedRoot_79_706.w_77_0, parallel_sequential_generatedRoot_79_706.w_78_0, parallel_sequential_generatedRoot_79_706.w_79_0, parallel_sequential_generatedRoot_79_706.w_80_0])
  change parallel_sequential_generatedRoot_79_706.w_88_0 c = parallel_sequential_generatedRoot_79_706.w_82_0 c at hs0
  have hs1 := hash_select_at F.c2.h93_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_69_0, parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_71_0, parallel_sequential_generatedRoot_79_706.w_72_0, parallel_sequential_generatedRoot_79_706.w_73_0, parallel_sequential_generatedRoot_79_706.w_74_0, parallel_sequential_generatedRoot_79_706.w_75_0, parallel_sequential_generatedRoot_79_706.w_76_0, parallel_sequential_generatedRoot_79_706.w_77_0, parallel_sequential_generatedRoot_79_706.w_78_0, parallel_sequential_generatedRoot_79_706.w_79_0, parallel_sequential_generatedRoot_79_706.w_80_0])
  change parallel_sequential_generatedRoot_79_706.w_93_0 c = parallel_sequential_generatedRoot_79_706.w_91_0 c at hs1
  have hs2 := hash_select_at F.c2.h100_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_69_0, parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_71_0, parallel_sequential_generatedRoot_79_706.w_72_0, parallel_sequential_generatedRoot_79_706.w_73_0, parallel_sequential_generatedRoot_79_706.w_74_0, parallel_sequential_generatedRoot_79_706.w_75_0, parallel_sequential_generatedRoot_79_706.w_76_0, parallel_sequential_generatedRoot_79_706.w_77_0, parallel_sequential_generatedRoot_79_706.w_78_0, parallel_sequential_generatedRoot_79_706.w_79_0, parallel_sequential_generatedRoot_79_706.w_80_0])
  change parallel_sequential_generatedRoot_79_706.w_100_0 c = parallel_sequential_generatedRoot_79_706.w_98_0 c at hs2
  have hs3 := hash_select_at F.c2.h105_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_69_0, parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_71_0, parallel_sequential_generatedRoot_79_706.w_72_0, parallel_sequential_generatedRoot_79_706.w_73_0, parallel_sequential_generatedRoot_79_706.w_74_0, parallel_sequential_generatedRoot_79_706.w_75_0, parallel_sequential_generatedRoot_79_706.w_76_0, parallel_sequential_generatedRoot_79_706.w_77_0, parallel_sequential_generatedRoot_79_706.w_78_0, parallel_sequential_generatedRoot_79_706.w_79_0, parallel_sequential_generatedRoot_79_706.w_80_0])
  change parallel_sequential_generatedRoot_79_706.w_105_0 c = parallel_sequential_generatedRoot_79_706.w_103_0 c at hs3
  have hs4 := hash_select_at F.c318.h4990_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_4973_0, parallel_sequential_generatedRoot_79_706.w_4974_0, parallel_sequential_generatedRoot_79_706.w_4975_0, parallel_sequential_generatedRoot_79_706.w_4976_0, parallel_sequential_generatedRoot_79_706.w_4977_0, parallel_sequential_generatedRoot_79_706.w_4978_0, parallel_sequential_generatedRoot_79_706.w_4979_0, parallel_sequential_generatedRoot_79_706.w_4980_0, parallel_sequential_generatedRoot_79_706.w_4981_0, parallel_sequential_generatedRoot_79_706.w_4982_0, parallel_sequential_generatedRoot_79_706.w_4983_0])
  change parallel_sequential_generatedRoot_79_706.w_4990_0 c = parallel_sequential_generatedRoot_79_706.w_4933_0 c at hs4
  have hs5 := hash_select_at F.c375.h5942_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_4973_0, parallel_sequential_generatedRoot_79_706.w_4974_0, parallel_sequential_generatedRoot_79_706.w_4975_0, parallel_sequential_generatedRoot_79_706.w_4976_0, parallel_sequential_generatedRoot_79_706.w_4977_0, parallel_sequential_generatedRoot_79_706.w_4978_0, parallel_sequential_generatedRoot_79_706.w_4979_0, parallel_sequential_generatedRoot_79_706.w_4980_0, parallel_sequential_generatedRoot_79_706.w_4981_0, parallel_sequential_generatedRoot_79_706.w_4982_0, parallel_sequential_generatedRoot_79_706.w_4983_0])
  change parallel_sequential_generatedRoot_79_706.w_5942_0 c = parallel_sequential_generatedRoot_79_706.w_5919_0 c at hs5
  have hs6 := hash_select_at F.c413.h6580_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_70_0, parallel_sequential_generatedRoot_79_706.w_6561_0, parallel_sequential_generatedRoot_79_706.w_6562_0, parallel_sequential_generatedRoot_79_706.w_6563_0, parallel_sequential_generatedRoot_79_706.w_6564_0, parallel_sequential_generatedRoot_79_706.w_6565_0, parallel_sequential_generatedRoot_79_706.w_6566_0, parallel_sequential_generatedRoot_79_706.w_6567_0, parallel_sequential_generatedRoot_79_706.w_6568_0, parallel_sequential_generatedRoot_79_706.w_6569_0, parallel_sequential_generatedRoot_79_706.w_6570_0, parallel_sequential_generatedRoot_79_706.w_6571_0])
  change parallel_sequential_generatedRoot_79_706.w_6580_0 c = parallel_sequential_generatedRoot_79_706.w_6579_0 c at hs6
  have hk : ![![parallel_sequential_generatedRoot_79_706.w_82_0 c, parallel_sequential_generatedRoot_79_706.w_91_0 c], ![parallel_sequential_generatedRoot_79_706.w_98_0 c, parallel_sequential_generatedRoot_79_706.w_103_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c1.h82_0, LHProof.hashSample_eq F.c1.h91_0, LHProof.hashSample_eq F.c2.h98_0, LHProof.hashSample_eq F.c2.h103_0]
    rfl
  constructor
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_88_0 c, parallel_sequential_generatedRoot_79_706.w_93_0 c], ![parallel_sequential_generatedRoot_79_706.w_100_0 c, parallel_sequential_generatedRoot_79_706.w_105_0 c]] _ ![parallel_sequential_generatedRoot_79_706.w_4990_0 c, parallel_sequential_generatedRoot_79_706.w_5942_0 c] 1
    rw [hs0, hs1, hs2, hs3, hs4, hs5, hk]
    simpa only [one_mul] using hpub
  · rw [hs6]
    funext r column
    fin_cases r; fin_cases column
    simp only [map_one]
    rfl
/-- The actual parity base 1 is the shared public-one encoding. -/
theorem hash_label_base_1 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    (hpub : Rel sm (rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4933_0 c, parallel_sequential_generatedRoot_79_706.w_5919_0 c] 1) :
    Rel sm ![![parallel_sequential_generatedRoot_79_706.w_41_0 c, parallel_sequential_generatedRoot_79_706.w_1267_0 c], ![parallel_sequential_generatedRoot_79_706.w_1294_0 c, parallel_sequential_generatedRoot_79_706.w_1320_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4957_0 c, parallel_sequential_generatedRoot_79_706.w_5924_0 c] 1 ∧
      parallel_sequential_generatedRoot_79_706.w_6556_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs0 := hash_select_at F.c0.h41_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_22_0, parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_24_0, parallel_sequential_generatedRoot_79_706.w_25_0, parallel_sequential_generatedRoot_79_706.w_26_0, parallel_sequential_generatedRoot_79_706.w_27_0, parallel_sequential_generatedRoot_79_706.w_28_0, parallel_sequential_generatedRoot_79_706.w_29_0, parallel_sequential_generatedRoot_79_706.w_30_0, parallel_sequential_generatedRoot_79_706.w_31_0, parallel_sequential_generatedRoot_79_706.w_32_0, parallel_sequential_generatedRoot_79_706.w_33_0])
  change parallel_sequential_generatedRoot_79_706.w_41_0 c = parallel_sequential_generatedRoot_79_706.w_35_0 c at hs0
  have hs1 := hash_select_at F.c78.h1267_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_22_0, parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_24_0, parallel_sequential_generatedRoot_79_706.w_25_0, parallel_sequential_generatedRoot_79_706.w_26_0, parallel_sequential_generatedRoot_79_706.w_27_0, parallel_sequential_generatedRoot_79_706.w_28_0, parallel_sequential_generatedRoot_79_706.w_29_0, parallel_sequential_generatedRoot_79_706.w_30_0, parallel_sequential_generatedRoot_79_706.w_31_0, parallel_sequential_generatedRoot_79_706.w_32_0, parallel_sequential_generatedRoot_79_706.w_33_0])
  change parallel_sequential_generatedRoot_79_706.w_1267_0 c = parallel_sequential_generatedRoot_79_706.w_1265_0 c at hs1
  have hs2 := hash_select_at F.c80.h1294_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_22_0, parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_24_0, parallel_sequential_generatedRoot_79_706.w_25_0, parallel_sequential_generatedRoot_79_706.w_26_0, parallel_sequential_generatedRoot_79_706.w_27_0, parallel_sequential_generatedRoot_79_706.w_28_0, parallel_sequential_generatedRoot_79_706.w_29_0, parallel_sequential_generatedRoot_79_706.w_30_0, parallel_sequential_generatedRoot_79_706.w_31_0, parallel_sequential_generatedRoot_79_706.w_32_0, parallel_sequential_generatedRoot_79_706.w_33_0])
  change parallel_sequential_generatedRoot_79_706.w_1294_0 c = parallel_sequential_generatedRoot_79_706.w_1292_0 c at hs2
  have hs3 := hash_select_at F.c81.h1320_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_22_0, parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_24_0, parallel_sequential_generatedRoot_79_706.w_25_0, parallel_sequential_generatedRoot_79_706.w_26_0, parallel_sequential_generatedRoot_79_706.w_27_0, parallel_sequential_generatedRoot_79_706.w_28_0, parallel_sequential_generatedRoot_79_706.w_29_0, parallel_sequential_generatedRoot_79_706.w_30_0, parallel_sequential_generatedRoot_79_706.w_31_0, parallel_sequential_generatedRoot_79_706.w_32_0, parallel_sequential_generatedRoot_79_706.w_33_0])
  change parallel_sequential_generatedRoot_79_706.w_1320_0 c = parallel_sequential_generatedRoot_79_706.w_1318_0 c at hs3
  have hs4 := hash_select_at F.c315.h4957_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_4940_0, parallel_sequential_generatedRoot_79_706.w_4941_0, parallel_sequential_generatedRoot_79_706.w_4942_0, parallel_sequential_generatedRoot_79_706.w_4943_0, parallel_sequential_generatedRoot_79_706.w_4944_0, parallel_sequential_generatedRoot_79_706.w_4945_0, parallel_sequential_generatedRoot_79_706.w_4946_0, parallel_sequential_generatedRoot_79_706.w_4947_0, parallel_sequential_generatedRoot_79_706.w_4948_0, parallel_sequential_generatedRoot_79_706.w_4949_0, parallel_sequential_generatedRoot_79_706.w_4950_0])
  change parallel_sequential_generatedRoot_79_706.w_4957_0 c = parallel_sequential_generatedRoot_79_706.w_4933_0 c at hs4
  have hs5 := hash_select_at F.c372.h5924_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_4940_0, parallel_sequential_generatedRoot_79_706.w_4941_0, parallel_sequential_generatedRoot_79_706.w_4942_0, parallel_sequential_generatedRoot_79_706.w_4943_0, parallel_sequential_generatedRoot_79_706.w_4944_0, parallel_sequential_generatedRoot_79_706.w_4945_0, parallel_sequential_generatedRoot_79_706.w_4946_0, parallel_sequential_generatedRoot_79_706.w_4947_0, parallel_sequential_generatedRoot_79_706.w_4948_0, parallel_sequential_generatedRoot_79_706.w_4949_0, parallel_sequential_generatedRoot_79_706.w_4950_0])
  change parallel_sequential_generatedRoot_79_706.w_5924_0 c = parallel_sequential_generatedRoot_79_706.w_5919_0 c at hs5
  have hs6 := hash_select_at F.c412.h6556_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_23_0, parallel_sequential_generatedRoot_79_706.w_6537_0, parallel_sequential_generatedRoot_79_706.w_6538_0, parallel_sequential_generatedRoot_79_706.w_6539_0, parallel_sequential_generatedRoot_79_706.w_6540_0, parallel_sequential_generatedRoot_79_706.w_6541_0, parallel_sequential_generatedRoot_79_706.w_6542_0, parallel_sequential_generatedRoot_79_706.w_6543_0, parallel_sequential_generatedRoot_79_706.w_6544_0, parallel_sequential_generatedRoot_79_706.w_6545_0, parallel_sequential_generatedRoot_79_706.w_6546_0, parallel_sequential_generatedRoot_79_706.w_6547_0])
  change parallel_sequential_generatedRoot_79_706.w_6556_0 c = parallel_sequential_generatedRoot_79_706.w_6555_0 c at hs6
  have hk : ![![parallel_sequential_generatedRoot_79_706.w_35_0 c, parallel_sequential_generatedRoot_79_706.w_1265_0 c], ![parallel_sequential_generatedRoot_79_706.w_1292_0 c, parallel_sequential_generatedRoot_79_706.w_1318_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c0.h35_0, LHProof.hashSample_eq F.c78.h1265_0, LHProof.hashSample_eq F.c80.h1292_0, LHProof.hashSample_eq F.c81.h1318_0]
    rfl
  constructor
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_41_0 c, parallel_sequential_generatedRoot_79_706.w_1267_0 c], ![parallel_sequential_generatedRoot_79_706.w_1294_0 c, parallel_sequential_generatedRoot_79_706.w_1320_0 c]] _ ![parallel_sequential_generatedRoot_79_706.w_4957_0 c, parallel_sequential_generatedRoot_79_706.w_5924_0 c] 1
    rw [hs0, hs1, hs2, hs3, hs4, hs5, hk]
    simpa only [one_mul] using hpub
  · rw [hs6]
    funext r column
    fin_cases r; fin_cases column
    simp only [map_one]
    rfl
/-- The actual parity base 2 is the shared public-one encoding. -/
theorem hash_label_base_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    (hpub : Rel sm (rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4933_0 c, parallel_sequential_generatedRoot_79_706.w_5919_0 c] 1) :
    Rel sm ![![parallel_sequential_generatedRoot_79_706.w_21_0 c, parallel_sequential_generatedRoot_79_706.w_1263_0 c], ![parallel_sequential_generatedRoot_79_706.w_1290_0 c, parallel_sequential_generatedRoot_79_706.w_1316_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4939_0 c, parallel_sequential_generatedRoot_79_706.w_5921_0 c] 1 ∧
      parallel_sequential_generatedRoot_79_706.w_6536_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs0 := hash_select_at F.c0.h21_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_0_0, parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_2_0, parallel_sequential_generatedRoot_79_706.w_3_0, parallel_sequential_generatedRoot_79_706.w_4_0, parallel_sequential_generatedRoot_79_706.w_5_0, parallel_sequential_generatedRoot_79_706.w_6_0, parallel_sequential_generatedRoot_79_706.w_7_0, parallel_sequential_generatedRoot_79_706.w_8_0, parallel_sequential_generatedRoot_79_706.w_9_0, parallel_sequential_generatedRoot_79_706.w_10_0, parallel_sequential_generatedRoot_79_706.w_11_0])
  change parallel_sequential_generatedRoot_79_706.w_21_0 c = parallel_sequential_generatedRoot_79_706.w_14_0 c at hs0
  have hs1 := hash_select_at F.c78.h1263_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_0_0, parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_2_0, parallel_sequential_generatedRoot_79_706.w_3_0, parallel_sequential_generatedRoot_79_706.w_4_0, parallel_sequential_generatedRoot_79_706.w_5_0, parallel_sequential_generatedRoot_79_706.w_6_0, parallel_sequential_generatedRoot_79_706.w_7_0, parallel_sequential_generatedRoot_79_706.w_8_0, parallel_sequential_generatedRoot_79_706.w_9_0, parallel_sequential_generatedRoot_79_706.w_10_0, parallel_sequential_generatedRoot_79_706.w_11_0])
  change parallel_sequential_generatedRoot_79_706.w_1263_0 c = parallel_sequential_generatedRoot_79_706.w_1261_0 c at hs1
  have hs2 := hash_select_at F.c79.h1290_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_0_0, parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_2_0, parallel_sequential_generatedRoot_79_706.w_3_0, parallel_sequential_generatedRoot_79_706.w_4_0, parallel_sequential_generatedRoot_79_706.w_5_0, parallel_sequential_generatedRoot_79_706.w_6_0, parallel_sequential_generatedRoot_79_706.w_7_0, parallel_sequential_generatedRoot_79_706.w_8_0, parallel_sequential_generatedRoot_79_706.w_9_0, parallel_sequential_generatedRoot_79_706.w_10_0, parallel_sequential_generatedRoot_79_706.w_11_0])
  change parallel_sequential_generatedRoot_79_706.w_1290_0 c = parallel_sequential_generatedRoot_79_706.w_1288_0 c at hs2
  have hs3 := hash_select_at F.c81.h1316_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_0_0, parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_2_0, parallel_sequential_generatedRoot_79_706.w_3_0, parallel_sequential_generatedRoot_79_706.w_4_0, parallel_sequential_generatedRoot_79_706.w_5_0, parallel_sequential_generatedRoot_79_706.w_6_0, parallel_sequential_generatedRoot_79_706.w_7_0, parallel_sequential_generatedRoot_79_706.w_8_0, parallel_sequential_generatedRoot_79_706.w_9_0, parallel_sequential_generatedRoot_79_706.w_10_0, parallel_sequential_generatedRoot_79_706.w_11_0])
  change parallel_sequential_generatedRoot_79_706.w_1316_0 c = parallel_sequential_generatedRoot_79_706.w_1314_0 c at hs3
  have hs4 := hash_select_at F.c315.h4939_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_4920_0, parallel_sequential_generatedRoot_79_706.w_4921_0, parallel_sequential_generatedRoot_79_706.w_4922_0, parallel_sequential_generatedRoot_79_706.w_4923_0, parallel_sequential_generatedRoot_79_706.w_4924_0, parallel_sequential_generatedRoot_79_706.w_4925_0, parallel_sequential_generatedRoot_79_706.w_4926_0, parallel_sequential_generatedRoot_79_706.w_4927_0, parallel_sequential_generatedRoot_79_706.w_4928_0, parallel_sequential_generatedRoot_79_706.w_4929_0, parallel_sequential_generatedRoot_79_706.w_4930_0])
  change parallel_sequential_generatedRoot_79_706.w_4939_0 c = parallel_sequential_generatedRoot_79_706.w_4933_0 c at hs4
  have hs5 := hash_select_at F.c372.h5921_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_4920_0, parallel_sequential_generatedRoot_79_706.w_4921_0, parallel_sequential_generatedRoot_79_706.w_4922_0, parallel_sequential_generatedRoot_79_706.w_4923_0, parallel_sequential_generatedRoot_79_706.w_4924_0, parallel_sequential_generatedRoot_79_706.w_4925_0, parallel_sequential_generatedRoot_79_706.w_4926_0, parallel_sequential_generatedRoot_79_706.w_4927_0, parallel_sequential_generatedRoot_79_706.w_4928_0, parallel_sequential_generatedRoot_79_706.w_4929_0, parallel_sequential_generatedRoot_79_706.w_4930_0])
  change parallel_sequential_generatedRoot_79_706.w_5921_0 c = parallel_sequential_generatedRoot_79_706.w_5919_0 c at hs5
  have hs6 := hash_select_at F.c412.h6536_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [parallel_sequential_generatedRoot_79_706.w_1_0, parallel_sequential_generatedRoot_79_706.w_6516_0, parallel_sequential_generatedRoot_79_706.w_6517_0, parallel_sequential_generatedRoot_79_706.w_6518_0, parallel_sequential_generatedRoot_79_706.w_6519_0, parallel_sequential_generatedRoot_79_706.w_6520_0, parallel_sequential_generatedRoot_79_706.w_6521_0, parallel_sequential_generatedRoot_79_706.w_6522_0, parallel_sequential_generatedRoot_79_706.w_6523_0, parallel_sequential_generatedRoot_79_706.w_6524_0, parallel_sequential_generatedRoot_79_706.w_6525_0, parallel_sequential_generatedRoot_79_706.w_6526_0])
  change parallel_sequential_generatedRoot_79_706.w_6536_0 c = parallel_sequential_generatedRoot_79_706.w_6535_0 c at hs6
  have hk : ![![parallel_sequential_generatedRoot_79_706.w_14_0 c, parallel_sequential_generatedRoot_79_706.w_1261_0 c], ![parallel_sequential_generatedRoot_79_706.w_1288_0 c, parallel_sequential_generatedRoot_79_706.w_1314_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c0.h14_0, LHProof.hashSample_eq F.c78.h1261_0, LHProof.hashSample_eq F.c79.h1288_0, LHProof.hashSample_eq F.c80.h1314_0]
    rfl
  constructor
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_21_0 c, parallel_sequential_generatedRoot_79_706.w_1263_0 c], ![parallel_sequential_generatedRoot_79_706.w_1290_0 c, parallel_sequential_generatedRoot_79_706.w_1316_0 c]] _ ![parallel_sequential_generatedRoot_79_706.w_4939_0 c, parallel_sequential_generatedRoot_79_706.w_5921_0 c] 1
    rw [hs0, hs1, hs2, hs3, hs4, hs5, hk]
    simpa only [one_mul] using hpub
  · rw [hs6]
    funext r column
    fin_cases r; fin_cases column
    simp only [map_one]
    rfl

end Stage_evaluate
