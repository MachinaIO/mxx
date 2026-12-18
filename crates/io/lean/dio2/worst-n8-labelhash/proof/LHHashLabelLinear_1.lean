import LHHashRelAlgebra
import Stage_evaluate_Facts

/-! Generated actual label chi and packing linear operations. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual linear label trace node 102. -/
theorem hash_label_linear_102 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1880_0 c, parallel_sequential_generatedRoot_79_706.w_2190_0 c], ![parallel_sequential_generatedRoot_79_706.w_2193_0 c, parallel_sequential_generatedRoot_79_706.w_2195_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5325_0 c, parallel_sequential_generatedRoot_79_706.w_6144_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6661_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1881_0 c, parallel_sequential_generatedRoot_79_706.w_2492_0 c], ![parallel_sequential_generatedRoot_79_706.w_2511_0 c, parallel_sequential_generatedRoot_79_706.w_2529_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5326_0 c, parallel_sequential_generatedRoot_79_706.w_6145_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6662_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-ν) := by
  constructor
  · convert hash_rel_neg_message HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1881_0, parallel_sequential_generatedRoot_79_706.w_2492_0, parallel_sequential_generatedRoot_79_706.w_2511_0, parallel_sequential_generatedRoot_79_706.w_2529_0, parallel_sequential_generatedRoot_79_706.w_5326_0, parallel_sequential_generatedRoot_79_706.w_6145_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1881_0, parallel_sequential_generatedRoot_79_706.w_2492_0, parallel_sequential_generatedRoot_79_706.w_2511_0, parallel_sequential_generatedRoot_79_706.w_2529_0, parallel_sequential_generatedRoot_79_706.w_5326_0, parallel_sequential_generatedRoot_79_706.w_6145_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6662_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 103. -/
theorem hash_label_linear_103 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1594_0 c, parallel_sequential_generatedRoot_79_706.w_1618_0 c], ![parallel_sequential_generatedRoot_79_706.w_1621_0 c, parallel_sequential_generatedRoot_79_706.w_1623_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5270_0 c, parallel_sequential_generatedRoot_79_706.w_6111_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6650_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1881_0 c, parallel_sequential_generatedRoot_79_706.w_2492_0 c], ![parallel_sequential_generatedRoot_79_706.w_2511_0 c, parallel_sequential_generatedRoot_79_706.w_2529_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5326_0 c, parallel_sequential_generatedRoot_79_706.w_6145_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6662_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1882_0 c, parallel_sequential_generatedRoot_79_706.w_2493_0 c], ![parallel_sequential_generatedRoot_79_706.w_2512_0 c, parallel_sequential_generatedRoot_79_706.w_2530_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5327_0 c, parallel_sequential_generatedRoot_79_706.w_6146_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6663_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1882_0, parallel_sequential_generatedRoot_79_706.w_2493_0, parallel_sequential_generatedRoot_79_706.w_2512_0, parallel_sequential_generatedRoot_79_706.w_2530_0, parallel_sequential_generatedRoot_79_706.w_5327_0, parallel_sequential_generatedRoot_79_706.w_6146_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1882_0, parallel_sequential_generatedRoot_79_706.w_2493_0, parallel_sequential_generatedRoot_79_706.w_2512_0, parallel_sequential_generatedRoot_79_706.w_2530_0, parallel_sequential_generatedRoot_79_706.w_5327_0, parallel_sequential_generatedRoot_79_706.w_6146_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6663_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 104. -/
theorem hash_label_linear_104 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1882_0 c, parallel_sequential_generatedRoot_79_706.w_2493_0 c], ![parallel_sequential_generatedRoot_79_706.w_2512_0 c, parallel_sequential_generatedRoot_79_706.w_2530_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5327_0 c, parallel_sequential_generatedRoot_79_706.w_6146_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6663_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2165_0 c, parallel_sequential_generatedRoot_79_706.w_2494_0 c], ![parallel_sequential_generatedRoot_79_706.w_2513_0 c, parallel_sequential_generatedRoot_79_706.w_2531_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5382_0 c, parallel_sequential_generatedRoot_79_706.w_6179_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6674_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2166_0 c, parallel_sequential_generatedRoot_79_706.w_2495_0 c], ![parallel_sequential_generatedRoot_79_706.w_2514_0 c, parallel_sequential_generatedRoot_79_706.w_2532_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5383_0 c, parallel_sequential_generatedRoot_79_706.w_6180_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6675_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2166_0, parallel_sequential_generatedRoot_79_706.w_2495_0, parallel_sequential_generatedRoot_79_706.w_2514_0, parallel_sequential_generatedRoot_79_706.w_2532_0, parallel_sequential_generatedRoot_79_706.w_5383_0, parallel_sequential_generatedRoot_79_706.w_6180_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2166_0, parallel_sequential_generatedRoot_79_706.w_2495_0, parallel_sequential_generatedRoot_79_706.w_2514_0, parallel_sequential_generatedRoot_79_706.w_2532_0, parallel_sequential_generatedRoot_79_706.w_5383_0, parallel_sequential_generatedRoot_79_706.w_6180_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6675_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 105. -/
theorem hash_label_linear_105 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2166_0 c, parallel_sequential_generatedRoot_79_706.w_2495_0 c], ![parallel_sequential_generatedRoot_79_706.w_2514_0 c, parallel_sequential_generatedRoot_79_706.w_2532_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5383_0 c, parallel_sequential_generatedRoot_79_706.w_6180_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6675_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2452_0 c, parallel_sequential_generatedRoot_79_706.w_2496_0 c], ![parallel_sequential_generatedRoot_79_706.w_2515_0 c, parallel_sequential_generatedRoot_79_706.w_2533_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5438_0 c, parallel_sequential_generatedRoot_79_706.w_6213_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6686_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2453_0 c, parallel_sequential_generatedRoot_79_706.w_2497_0 c], ![parallel_sequential_generatedRoot_79_706.w_2516_0 c, parallel_sequential_generatedRoot_79_706.w_2534_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5439_0 c, parallel_sequential_generatedRoot_79_706.w_6214_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6687_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2453_0, parallel_sequential_generatedRoot_79_706.w_2497_0, parallel_sequential_generatedRoot_79_706.w_2516_0, parallel_sequential_generatedRoot_79_706.w_2534_0, parallel_sequential_generatedRoot_79_706.w_5439_0, parallel_sequential_generatedRoot_79_706.w_6214_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2453_0, parallel_sequential_generatedRoot_79_706.w_2497_0, parallel_sequential_generatedRoot_79_706.w_2516_0, parallel_sequential_generatedRoot_79_706.w_2534_0, parallel_sequential_generatedRoot_79_706.w_5439_0, parallel_sequential_generatedRoot_79_706.w_6214_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6687_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 106. -/
theorem hash_label_linear_106 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2453_0 c, parallel_sequential_generatedRoot_79_706.w_2497_0 c], ![parallel_sequential_generatedRoot_79_706.w_2516_0 c, parallel_sequential_generatedRoot_79_706.w_2534_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5439_0 c, parallel_sequential_generatedRoot_79_706.w_6214_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6687_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2455_0 c, parallel_sequential_generatedRoot_79_706.w_2499_0 c], ![parallel_sequential_generatedRoot_79_706.w_2518_0 c, parallel_sequential_generatedRoot_79_706.w_2536_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_2454_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5441_0 c, parallel_sequential_generatedRoot_79_706.w_6216_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6689_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_2454_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_2454_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2455_0, parallel_sequential_generatedRoot_79_706.w_2499_0, parallel_sequential_generatedRoot_79_706.w_2518_0, parallel_sequential_generatedRoot_79_706.w_2536_0, parallel_sequential_generatedRoot_79_706.w_5441_0, parallel_sequential_generatedRoot_79_706.w_6216_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2455_0, parallel_sequential_generatedRoot_79_706.w_2499_0, parallel_sequential_generatedRoot_79_706.w_2518_0, parallel_sequential_generatedRoot_79_706.w_2536_0, parallel_sequential_generatedRoot_79_706.w_5441_0, parallel_sequential_generatedRoot_79_706.w_6216_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6689_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 107. -/
theorem hash_label_linear_107 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1232_0 c, parallel_sequential_generatedRoot_79_706.w_1284_0 c], ![parallel_sequential_generatedRoot_79_706.w_1311_0 c, parallel_sequential_generatedRoot_79_706.w_1337_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5211_0 c, parallel_sequential_generatedRoot_79_706.w_6074_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6635_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1234_0 c, parallel_sequential_generatedRoot_79_706.w_2489_0 c], ![parallel_sequential_generatedRoot_79_706.w_2508_0 c, parallel_sequential_generatedRoot_79_706.w_2526_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_1233_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5213_0 c, parallel_sequential_generatedRoot_79_706.w_6076_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6637_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_1233_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_1233_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1234_0, parallel_sequential_generatedRoot_79_706.w_2489_0, parallel_sequential_generatedRoot_79_706.w_2508_0, parallel_sequential_generatedRoot_79_706.w_2526_0, parallel_sequential_generatedRoot_79_706.w_5213_0, parallel_sequential_generatedRoot_79_706.w_6076_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1234_0, parallel_sequential_generatedRoot_79_706.w_2489_0, parallel_sequential_generatedRoot_79_706.w_2508_0, parallel_sequential_generatedRoot_79_706.w_2526_0, parallel_sequential_generatedRoot_79_706.w_5213_0, parallel_sequential_generatedRoot_79_706.w_6076_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6637_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 108. -/
theorem hash_label_linear_108 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1232_0 c, parallel_sequential_generatedRoot_79_706.w_1284_0 c], ![parallel_sequential_generatedRoot_79_706.w_1311_0 c, parallel_sequential_generatedRoot_79_706.w_1337_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5211_0 c, parallel_sequential_generatedRoot_79_706.w_6074_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6635_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1234_0 c, parallel_sequential_generatedRoot_79_706.w_2489_0 c], ![parallel_sequential_generatedRoot_79_706.w_2508_0 c, parallel_sequential_generatedRoot_79_706.w_2526_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5213_0 c, parallel_sequential_generatedRoot_79_706.w_6076_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6637_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1235_0 c, parallel_sequential_generatedRoot_79_706.w_2490_0 c], ![parallel_sequential_generatedRoot_79_706.w_2509_0 c, parallel_sequential_generatedRoot_79_706.w_2527_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5214_0 c, parallel_sequential_generatedRoot_79_706.w_6077_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6638_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1235_0, parallel_sequential_generatedRoot_79_706.w_2490_0, parallel_sequential_generatedRoot_79_706.w_2509_0, parallel_sequential_generatedRoot_79_706.w_2527_0, parallel_sequential_generatedRoot_79_706.w_5214_0, parallel_sequential_generatedRoot_79_706.w_6077_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1235_0, parallel_sequential_generatedRoot_79_706.w_2490_0, parallel_sequential_generatedRoot_79_706.w_2509_0, parallel_sequential_generatedRoot_79_706.w_2527_0, parallel_sequential_generatedRoot_79_706.w_5214_0, parallel_sequential_generatedRoot_79_706.w_6077_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6638_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 109. -/
theorem hash_label_linear_109 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1235_0 c, parallel_sequential_generatedRoot_79_706.w_2490_0 c], ![parallel_sequential_generatedRoot_79_706.w_2509_0 c, parallel_sequential_generatedRoot_79_706.w_2527_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5214_0 c, parallel_sequential_generatedRoot_79_706.w_6077_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6638_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1236_0 c, parallel_sequential_generatedRoot_79_706.w_2491_0 c], ![parallel_sequential_generatedRoot_79_706.w_2510_0 c, parallel_sequential_generatedRoot_79_706.w_2528_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5215_0 c, parallel_sequential_generatedRoot_79_706.w_6078_0 c] (B + B) ∧
      parallel_sequential_generatedRoot_79_706.w_6639_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ν) := by
  constructor
  · convert hash_rel_add_message HA HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1236_0, parallel_sequential_generatedRoot_79_706.w_2491_0, parallel_sequential_generatedRoot_79_706.w_2510_0, parallel_sequential_generatedRoot_79_706.w_2528_0, parallel_sequential_generatedRoot_79_706.w_5215_0, parallel_sequential_generatedRoot_79_706.w_6078_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_1236_0, parallel_sequential_generatedRoot_79_706.w_2491_0, parallel_sequential_generatedRoot_79_706.w_2510_0, parallel_sequential_generatedRoot_79_706.w_2528_0, parallel_sequential_generatedRoot_79_706.w_5215_0, parallel_sequential_generatedRoot_79_706.w_6078_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6639_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 110. -/
theorem hash_label_linear_110 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2455_0 c, parallel_sequential_generatedRoot_79_706.w_2499_0 c], ![parallel_sequential_generatedRoot_79_706.w_2518_0 c, parallel_sequential_generatedRoot_79_706.w_2536_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5441_0 c, parallel_sequential_generatedRoot_79_706.w_6216_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6689_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2458_0 c, parallel_sequential_generatedRoot_79_706.w_2502_0 c], ![parallel_sequential_generatedRoot_79_706.w_2521_0 c, parallel_sequential_generatedRoot_79_706.w_2539_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-(Xe ((parallel_sequential_generatedRoot_79_706.w_2457_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5444_0 c, parallel_sequential_generatedRoot_79_706.w_6219_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6692_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-(Xe ((parallel_sequential_generatedRoot_79_706.w_2457_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_neg_message (hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_2457_0 c) HA) using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2456_0, parallel_sequential_generatedRoot_79_706.w_2458_0, parallel_sequential_generatedRoot_79_706.w_2500_0, parallel_sequential_generatedRoot_79_706.w_2502_0, parallel_sequential_generatedRoot_79_706.w_2519_0, parallel_sequential_generatedRoot_79_706.w_2521_0, parallel_sequential_generatedRoot_79_706.w_2537_0, parallel_sequential_generatedRoot_79_706.w_2539_0, parallel_sequential_generatedRoot_79_706.w_5442_0, parallel_sequential_generatedRoot_79_706.w_5444_0, parallel_sequential_generatedRoot_79_706.w_6217_0, parallel_sequential_generatedRoot_79_706.w_6219_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2456_0, parallel_sequential_generatedRoot_79_706.w_2458_0, parallel_sequential_generatedRoot_79_706.w_2500_0, parallel_sequential_generatedRoot_79_706.w_2502_0, parallel_sequential_generatedRoot_79_706.w_2519_0, parallel_sequential_generatedRoot_79_706.w_2521_0, parallel_sequential_generatedRoot_79_706.w_2537_0, parallel_sequential_generatedRoot_79_706.w_2539_0, parallel_sequential_generatedRoot_79_706.w_5442_0, parallel_sequential_generatedRoot_79_706.w_5444_0, parallel_sequential_generatedRoot_79_706.w_6217_0, parallel_sequential_generatedRoot_79_706.w_6219_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6690_0, parallel_sequential_generatedRoot_79_706.w_6692_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 111. -/
theorem hash_label_linear_111 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2455_0 c, parallel_sequential_generatedRoot_79_706.w_2499_0 c], ![parallel_sequential_generatedRoot_79_706.w_2518_0 c, parallel_sequential_generatedRoot_79_706.w_2536_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5441_0 c, parallel_sequential_generatedRoot_79_706.w_6216_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6689_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2458_0 c, parallel_sequential_generatedRoot_79_706.w_2502_0 c], ![parallel_sequential_generatedRoot_79_706.w_2521_0 c, parallel_sequential_generatedRoot_79_706.w_2539_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5444_0 c, parallel_sequential_generatedRoot_79_706.w_6219_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6692_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2459_0 c, parallel_sequential_generatedRoot_79_706.w_2503_0 c], ![parallel_sequential_generatedRoot_79_706.w_2522_0 c, parallel_sequential_generatedRoot_79_706.w_2540_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5445_0 c, parallel_sequential_generatedRoot_79_706.w_6220_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6693_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2459_0, parallel_sequential_generatedRoot_79_706.w_2503_0, parallel_sequential_generatedRoot_79_706.w_2522_0, parallel_sequential_generatedRoot_79_706.w_2540_0, parallel_sequential_generatedRoot_79_706.w_5445_0, parallel_sequential_generatedRoot_79_706.w_6220_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2459_0, parallel_sequential_generatedRoot_79_706.w_2503_0, parallel_sequential_generatedRoot_79_706.w_2522_0, parallel_sequential_generatedRoot_79_706.w_2540_0, parallel_sequential_generatedRoot_79_706.w_5445_0, parallel_sequential_generatedRoot_79_706.w_6220_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6693_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 112. -/
theorem hash_label_linear_112 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1236_0 c, parallel_sequential_generatedRoot_79_706.w_2491_0 c], ![parallel_sequential_generatedRoot_79_706.w_2510_0 c, parallel_sequential_generatedRoot_79_706.w_2528_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5215_0 c, parallel_sequential_generatedRoot_79_706.w_6078_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6639_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2459_0 c, parallel_sequential_generatedRoot_79_706.w_2503_0 c], ![parallel_sequential_generatedRoot_79_706.w_2522_0 c, parallel_sequential_generatedRoot_79_706.w_2540_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5445_0 c, parallel_sequential_generatedRoot_79_706.w_6220_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6693_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2460_0 c, parallel_sequential_generatedRoot_79_706.w_2504_0 c], ![parallel_sequential_generatedRoot_79_706.w_2523_0 c, parallel_sequential_generatedRoot_79_706.w_2541_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5446_0 c, parallel_sequential_generatedRoot_79_706.w_6221_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6694_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2460_0, parallel_sequential_generatedRoot_79_706.w_2504_0, parallel_sequential_generatedRoot_79_706.w_2523_0, parallel_sequential_generatedRoot_79_706.w_2541_0, parallel_sequential_generatedRoot_79_706.w_5446_0, parallel_sequential_generatedRoot_79_706.w_6221_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2460_0, parallel_sequential_generatedRoot_79_706.w_2504_0, parallel_sequential_generatedRoot_79_706.w_2523_0, parallel_sequential_generatedRoot_79_706.w_2541_0, parallel_sequential_generatedRoot_79_706.w_5446_0, parallel_sequential_generatedRoot_79_706.w_6221_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6694_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl

end Stage_evaluate
