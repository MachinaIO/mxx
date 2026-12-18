import LHHashRelAlgebra
import Stage_evaluate_Facts

/-! Generated actual label chi and packing linear operations. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual linear label trace node 47. -/
theorem hash_label_linear_47 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_652_0 c, parallel_sequential_generatedRoot_79_706.w_962_0 c], ![parallel_sequential_generatedRoot_79_706.w_965_0 c, parallel_sequential_generatedRoot_79_706.w_967_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5090_0 c, parallel_sequential_generatedRoot_79_706.w_5997_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6602_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_653_0 c, parallel_sequential_generatedRoot_79_706.w_1272_0 c], ![parallel_sequential_generatedRoot_79_706.w_1299_0 c, parallel_sequential_generatedRoot_79_706.w_1325_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5091_0 c, parallel_sequential_generatedRoot_79_706.w_5998_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6603_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-ν) := by
  constructor
  · convert hash_rel_neg_message HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_653_0, parallel_sequential_generatedRoot_79_706.w_1272_0, parallel_sequential_generatedRoot_79_706.w_1299_0, parallel_sequential_generatedRoot_79_706.w_1325_0, parallel_sequential_generatedRoot_79_706.w_5091_0, parallel_sequential_generatedRoot_79_706.w_5998_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_653_0, parallel_sequential_generatedRoot_79_706.w_1272_0, parallel_sequential_generatedRoot_79_706.w_1299_0, parallel_sequential_generatedRoot_79_706.w_1325_0, parallel_sequential_generatedRoot_79_706.w_5091_0, parallel_sequential_generatedRoot_79_706.w_5998_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6603_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 48. -/
theorem hash_label_linear_48 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_366_0 c, parallel_sequential_generatedRoot_79_706.w_390_0 c], ![parallel_sequential_generatedRoot_79_706.w_393_0 c, parallel_sequential_generatedRoot_79_706.w_395_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5035_0 c, parallel_sequential_generatedRoot_79_706.w_5964_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6591_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_653_0 c, parallel_sequential_generatedRoot_79_706.w_1272_0 c], ![parallel_sequential_generatedRoot_79_706.w_1299_0 c, parallel_sequential_generatedRoot_79_706.w_1325_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5091_0 c, parallel_sequential_generatedRoot_79_706.w_5998_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6603_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_654_0 c, parallel_sequential_generatedRoot_79_706.w_1273_0 c], ![parallel_sequential_generatedRoot_79_706.w_1300_0 c, parallel_sequential_generatedRoot_79_706.w_1326_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5092_0 c, parallel_sequential_generatedRoot_79_706.w_5999_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6604_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_654_0, parallel_sequential_generatedRoot_79_706.w_1273_0, parallel_sequential_generatedRoot_79_706.w_1300_0, parallel_sequential_generatedRoot_79_706.w_1326_0, parallel_sequential_generatedRoot_79_706.w_5092_0, parallel_sequential_generatedRoot_79_706.w_5999_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_654_0, parallel_sequential_generatedRoot_79_706.w_1273_0, parallel_sequential_generatedRoot_79_706.w_1300_0, parallel_sequential_generatedRoot_79_706.w_1326_0, parallel_sequential_generatedRoot_79_706.w_5092_0, parallel_sequential_generatedRoot_79_706.w_5999_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6604_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 49. -/
theorem hash_label_linear_49 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_654_0 c, parallel_sequential_generatedRoot_79_706.w_1273_0 c], ![parallel_sequential_generatedRoot_79_706.w_1300_0 c, parallel_sequential_generatedRoot_79_706.w_1326_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5092_0 c, parallel_sequential_generatedRoot_79_706.w_5999_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6604_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_937_0 c, parallel_sequential_generatedRoot_79_706.w_1274_0 c], ![parallel_sequential_generatedRoot_79_706.w_1301_0 c, parallel_sequential_generatedRoot_79_706.w_1327_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5147_0 c, parallel_sequential_generatedRoot_79_706.w_6032_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6615_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_938_0 c, parallel_sequential_generatedRoot_79_706.w_1275_0 c], ![parallel_sequential_generatedRoot_79_706.w_1302_0 c, parallel_sequential_generatedRoot_79_706.w_1328_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5148_0 c, parallel_sequential_generatedRoot_79_706.w_6033_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6616_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_938_0, parallel_sequential_generatedRoot_79_706.w_1275_0, parallel_sequential_generatedRoot_79_706.w_1302_0, parallel_sequential_generatedRoot_79_706.w_1328_0, parallel_sequential_generatedRoot_79_706.w_5148_0, parallel_sequential_generatedRoot_79_706.w_6033_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_938_0, parallel_sequential_generatedRoot_79_706.w_1275_0, parallel_sequential_generatedRoot_79_706.w_1302_0, parallel_sequential_generatedRoot_79_706.w_1328_0, parallel_sequential_generatedRoot_79_706.w_5148_0, parallel_sequential_generatedRoot_79_706.w_6033_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6616_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 50. -/
theorem hash_label_linear_50 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_938_0 c, parallel_sequential_generatedRoot_79_706.w_1275_0 c], ![parallel_sequential_generatedRoot_79_706.w_1302_0 c, parallel_sequential_generatedRoot_79_706.w_1328_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5148_0 c, parallel_sequential_generatedRoot_79_706.w_6033_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6616_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1224_0 c, parallel_sequential_generatedRoot_79_706.w_1276_0 c], ![parallel_sequential_generatedRoot_79_706.w_1303_0 c, parallel_sequential_generatedRoot_79_706.w_1329_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5203_0 c, parallel_sequential_generatedRoot_79_706.w_6066_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6627_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1225_0 c, parallel_sequential_generatedRoot_79_706.w_1277_0 c], ![parallel_sequential_generatedRoot_79_706.w_1304_0 c, parallel_sequential_generatedRoot_79_706.w_1330_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5204_0 c, parallel_sequential_generatedRoot_79_706.w_6067_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6628_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1225_0, parallel_sequential_generatedRoot_79_706.w_1277_0, parallel_sequential_generatedRoot_79_706.w_1304_0, parallel_sequential_generatedRoot_79_706.w_1330_0, parallel_sequential_generatedRoot_79_706.w_5204_0, parallel_sequential_generatedRoot_79_706.w_6067_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1225_0, parallel_sequential_generatedRoot_79_706.w_1277_0, parallel_sequential_generatedRoot_79_706.w_1304_0, parallel_sequential_generatedRoot_79_706.w_1330_0, parallel_sequential_generatedRoot_79_706.w_5204_0, parallel_sequential_generatedRoot_79_706.w_6067_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6628_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 51. -/
theorem hash_label_linear_51 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1225_0 c, parallel_sequential_generatedRoot_79_706.w_1277_0 c], ![parallel_sequential_generatedRoot_79_706.w_1304_0 c, parallel_sequential_generatedRoot_79_706.w_1330_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5204_0 c, parallel_sequential_generatedRoot_79_706.w_6067_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6628_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1227_0 c, parallel_sequential_generatedRoot_79_706.w_1279_0 c], ![parallel_sequential_generatedRoot_79_706.w_1306_0 c, parallel_sequential_generatedRoot_79_706.w_1332_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_1226_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5206_0 c, parallel_sequential_generatedRoot_79_706.w_6069_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6630_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_1226_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_1226_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1227_0, parallel_sequential_generatedRoot_79_706.w_1279_0, parallel_sequential_generatedRoot_79_706.w_1306_0, parallel_sequential_generatedRoot_79_706.w_1332_0, parallel_sequential_generatedRoot_79_706.w_5206_0, parallel_sequential_generatedRoot_79_706.w_6069_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1227_0, parallel_sequential_generatedRoot_79_706.w_1279_0, parallel_sequential_generatedRoot_79_706.w_1306_0, parallel_sequential_generatedRoot_79_706.w_1332_0, parallel_sequential_generatedRoot_79_706.w_5206_0, parallel_sequential_generatedRoot_79_706.w_6069_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6630_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 52. -/
theorem hash_label_linear_52 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_41_0 c, parallel_sequential_generatedRoot_79_706.w_1267_0 c], ![parallel_sequential_generatedRoot_79_706.w_1294_0 c, parallel_sequential_generatedRoot_79_706.w_1320_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4957_0 c, parallel_sequential_generatedRoot_79_706.w_5924_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6556_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_43_0 c, parallel_sequential_generatedRoot_79_706.w_1269_0 c], ![parallel_sequential_generatedRoot_79_706.w_1296_0 c, parallel_sequential_generatedRoot_79_706.w_1322_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_42_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4959_0 c, parallel_sequential_generatedRoot_79_706.w_5926_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6558_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_42_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_42_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_43_0, parallel_sequential_generatedRoot_79_706.w_1269_0, parallel_sequential_generatedRoot_79_706.w_1296_0, parallel_sequential_generatedRoot_79_706.w_1322_0, parallel_sequential_generatedRoot_79_706.w_4959_0, parallel_sequential_generatedRoot_79_706.w_5926_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_43_0, parallel_sequential_generatedRoot_79_706.w_1269_0, parallel_sequential_generatedRoot_79_706.w_1296_0, parallel_sequential_generatedRoot_79_706.w_1322_0, parallel_sequential_generatedRoot_79_706.w_4959_0, parallel_sequential_generatedRoot_79_706.w_5926_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6558_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 53. -/
theorem hash_label_linear_53 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_21_0 c, parallel_sequential_generatedRoot_79_706.w_1263_0 c], ![parallel_sequential_generatedRoot_79_706.w_1290_0 c, parallel_sequential_generatedRoot_79_706.w_1316_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4939_0 c, parallel_sequential_generatedRoot_79_706.w_5921_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6536_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_43_0 c, parallel_sequential_generatedRoot_79_706.w_1269_0 c], ![parallel_sequential_generatedRoot_79_706.w_1296_0 c, parallel_sequential_generatedRoot_79_706.w_1322_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4959_0 c, parallel_sequential_generatedRoot_79_706.w_5926_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6558_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_44_0 c, parallel_sequential_generatedRoot_79_706.w_1270_0 c], ![parallel_sequential_generatedRoot_79_706.w_1297_0 c, parallel_sequential_generatedRoot_79_706.w_1323_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4960_0 c, parallel_sequential_generatedRoot_79_706.w_5927_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6559_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_44_0, parallel_sequential_generatedRoot_79_706.w_1270_0, parallel_sequential_generatedRoot_79_706.w_1297_0, parallel_sequential_generatedRoot_79_706.w_1323_0, parallel_sequential_generatedRoot_79_706.w_4960_0, parallel_sequential_generatedRoot_79_706.w_5927_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_44_0, parallel_sequential_generatedRoot_79_706.w_1270_0, parallel_sequential_generatedRoot_79_706.w_1297_0, parallel_sequential_generatedRoot_79_706.w_1323_0, parallel_sequential_generatedRoot_79_706.w_4960_0, parallel_sequential_generatedRoot_79_706.w_5927_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6559_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 54. -/
theorem hash_label_linear_54 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_44_0 c, parallel_sequential_generatedRoot_79_706.w_1270_0 c], ![parallel_sequential_generatedRoot_79_706.w_1297_0 c, parallel_sequential_generatedRoot_79_706.w_1323_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4960_0 c, parallel_sequential_generatedRoot_79_706.w_5927_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6559_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_45_0 c, parallel_sequential_generatedRoot_79_706.w_1271_0 c], ![parallel_sequential_generatedRoot_79_706.w_1298_0 c, parallel_sequential_generatedRoot_79_706.w_1324_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4961_0 c, parallel_sequential_generatedRoot_79_706.w_5928_0 c] (B + B) ∧
      parallel_sequential_generatedRoot_79_706.w_6560_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ν) := by
  constructor
  · convert hash_rel_add_message HA HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_45_0, parallel_sequential_generatedRoot_79_706.w_1271_0, parallel_sequential_generatedRoot_79_706.w_1298_0, parallel_sequential_generatedRoot_79_706.w_1324_0, parallel_sequential_generatedRoot_79_706.w_4961_0, parallel_sequential_generatedRoot_79_706.w_5928_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_45_0, parallel_sequential_generatedRoot_79_706.w_1271_0, parallel_sequential_generatedRoot_79_706.w_1298_0, parallel_sequential_generatedRoot_79_706.w_1324_0, parallel_sequential_generatedRoot_79_706.w_4961_0, parallel_sequential_generatedRoot_79_706.w_5928_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6560_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 55. -/
theorem hash_label_linear_55 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1227_0 c, parallel_sequential_generatedRoot_79_706.w_1279_0 c], ![parallel_sequential_generatedRoot_79_706.w_1306_0 c, parallel_sequential_generatedRoot_79_706.w_1332_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5206_0 c, parallel_sequential_generatedRoot_79_706.w_6069_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6630_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1230_0 c, parallel_sequential_generatedRoot_79_706.w_1282_0 c], ![parallel_sequential_generatedRoot_79_706.w_1309_0 c, parallel_sequential_generatedRoot_79_706.w_1335_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-(Xe ((parallel_sequential_generatedRoot_79_706.w_1229_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5209_0 c, parallel_sequential_generatedRoot_79_706.w_6072_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6633_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-(Xe ((parallel_sequential_generatedRoot_79_706.w_1229_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_neg_message (hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_1229_0 c) HA) using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1228_0, parallel_sequential_generatedRoot_79_706.w_1230_0, parallel_sequential_generatedRoot_79_706.w_1280_0, parallel_sequential_generatedRoot_79_706.w_1282_0, parallel_sequential_generatedRoot_79_706.w_1307_0, parallel_sequential_generatedRoot_79_706.w_1309_0, parallel_sequential_generatedRoot_79_706.w_1333_0, parallel_sequential_generatedRoot_79_706.w_1335_0, parallel_sequential_generatedRoot_79_706.w_5207_0, parallel_sequential_generatedRoot_79_706.w_5209_0, parallel_sequential_generatedRoot_79_706.w_6070_0, parallel_sequential_generatedRoot_79_706.w_6072_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1228_0, parallel_sequential_generatedRoot_79_706.w_1230_0, parallel_sequential_generatedRoot_79_706.w_1280_0, parallel_sequential_generatedRoot_79_706.w_1282_0, parallel_sequential_generatedRoot_79_706.w_1307_0, parallel_sequential_generatedRoot_79_706.w_1309_0, parallel_sequential_generatedRoot_79_706.w_1333_0, parallel_sequential_generatedRoot_79_706.w_1335_0, parallel_sequential_generatedRoot_79_706.w_5207_0, parallel_sequential_generatedRoot_79_706.w_5209_0, parallel_sequential_generatedRoot_79_706.w_6070_0, parallel_sequential_generatedRoot_79_706.w_6072_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6631_0, parallel_sequential_generatedRoot_79_706.w_6633_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 56. -/
theorem hash_label_linear_56 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1227_0 c, parallel_sequential_generatedRoot_79_706.w_1279_0 c], ![parallel_sequential_generatedRoot_79_706.w_1306_0 c, parallel_sequential_generatedRoot_79_706.w_1332_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5206_0 c, parallel_sequential_generatedRoot_79_706.w_6069_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6630_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1230_0 c, parallel_sequential_generatedRoot_79_706.w_1282_0 c], ![parallel_sequential_generatedRoot_79_706.w_1309_0 c, parallel_sequential_generatedRoot_79_706.w_1335_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5209_0 c, parallel_sequential_generatedRoot_79_706.w_6072_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6633_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1231_0 c, parallel_sequential_generatedRoot_79_706.w_1283_0 c], ![parallel_sequential_generatedRoot_79_706.w_1310_0 c, parallel_sequential_generatedRoot_79_706.w_1336_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5210_0 c, parallel_sequential_generatedRoot_79_706.w_6073_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6634_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1231_0, parallel_sequential_generatedRoot_79_706.w_1283_0, parallel_sequential_generatedRoot_79_706.w_1310_0, parallel_sequential_generatedRoot_79_706.w_1336_0, parallel_sequential_generatedRoot_79_706.w_5210_0, parallel_sequential_generatedRoot_79_706.w_6073_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1231_0, parallel_sequential_generatedRoot_79_706.w_1283_0, parallel_sequential_generatedRoot_79_706.w_1310_0, parallel_sequential_generatedRoot_79_706.w_1336_0, parallel_sequential_generatedRoot_79_706.w_5210_0, parallel_sequential_generatedRoot_79_706.w_6073_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6634_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 57. -/
theorem hash_label_linear_57 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_45_0 c, parallel_sequential_generatedRoot_79_706.w_1271_0 c], ![parallel_sequential_generatedRoot_79_706.w_1298_0 c, parallel_sequential_generatedRoot_79_706.w_1324_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4961_0 c, parallel_sequential_generatedRoot_79_706.w_5928_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6560_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1231_0 c, parallel_sequential_generatedRoot_79_706.w_1283_0 c], ![parallel_sequential_generatedRoot_79_706.w_1310_0 c, parallel_sequential_generatedRoot_79_706.w_1336_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5210_0 c, parallel_sequential_generatedRoot_79_706.w_6073_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6634_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1232_0 c, parallel_sequential_generatedRoot_79_706.w_1284_0 c], ![parallel_sequential_generatedRoot_79_706.w_1311_0 c, parallel_sequential_generatedRoot_79_706.w_1337_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5211_0 c, parallel_sequential_generatedRoot_79_706.w_6074_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6635_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1232_0, parallel_sequential_generatedRoot_79_706.w_1284_0, parallel_sequential_generatedRoot_79_706.w_1311_0, parallel_sequential_generatedRoot_79_706.w_1337_0, parallel_sequential_generatedRoot_79_706.w_5211_0, parallel_sequential_generatedRoot_79_706.w_6074_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1232_0, parallel_sequential_generatedRoot_79_706.w_1284_0, parallel_sequential_generatedRoot_79_706.w_1311_0, parallel_sequential_generatedRoot_79_706.w_1337_0, parallel_sequential_generatedRoot_79_706.w_5211_0, parallel_sequential_generatedRoot_79_706.w_6074_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6635_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl

end Stage_evaluate
