import LHHashRelAlgebra
import Stage_evaluate_Facts

/-! Generated actual label chi and packing linear operations. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual linear label trace node 212. -/
theorem hash_label_linear_212 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4288_0 c, parallel_sequential_generatedRoot_79_706.w_4598_0 c], ![parallel_sequential_generatedRoot_79_706.w_4601_0 c, parallel_sequential_generatedRoot_79_706.w_4603_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5795_0 c, parallel_sequential_generatedRoot_79_706.w_6438_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6779_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4289_0 c, parallel_sequential_generatedRoot_79_706.w_4873_0 c], ![parallel_sequential_generatedRoot_79_706.w_4890_0 c, parallel_sequential_generatedRoot_79_706.w_4907_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5796_0 c, parallel_sequential_generatedRoot_79_706.w_6439_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6780_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-ν) := by
  constructor
  · convert hash_rel_neg_message HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4289_0, parallel_sequential_generatedRoot_79_706.w_4873_0, parallel_sequential_generatedRoot_79_706.w_4890_0, parallel_sequential_generatedRoot_79_706.w_4907_0, parallel_sequential_generatedRoot_79_706.w_5796_0, parallel_sequential_generatedRoot_79_706.w_6439_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4289_0, parallel_sequential_generatedRoot_79_706.w_4873_0, parallel_sequential_generatedRoot_79_706.w_4890_0, parallel_sequential_generatedRoot_79_706.w_4907_0, parallel_sequential_generatedRoot_79_706.w_5796_0, parallel_sequential_generatedRoot_79_706.w_6439_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6780_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 213. -/
theorem hash_label_linear_213 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4002_0 c, parallel_sequential_generatedRoot_79_706.w_4026_0 c], ![parallel_sequential_generatedRoot_79_706.w_4029_0 c, parallel_sequential_generatedRoot_79_706.w_4031_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5740_0 c, parallel_sequential_generatedRoot_79_706.w_6405_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6768_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4289_0 c, parallel_sequential_generatedRoot_79_706.w_4873_0 c], ![parallel_sequential_generatedRoot_79_706.w_4890_0 c, parallel_sequential_generatedRoot_79_706.w_4907_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5796_0 c, parallel_sequential_generatedRoot_79_706.w_6439_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6780_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4290_0 c, parallel_sequential_generatedRoot_79_706.w_4874_0 c], ![parallel_sequential_generatedRoot_79_706.w_4891_0 c, parallel_sequential_generatedRoot_79_706.w_4908_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5797_0 c, parallel_sequential_generatedRoot_79_706.w_6440_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6781_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4290_0, parallel_sequential_generatedRoot_79_706.w_4874_0, parallel_sequential_generatedRoot_79_706.w_4891_0, parallel_sequential_generatedRoot_79_706.w_4908_0, parallel_sequential_generatedRoot_79_706.w_5797_0, parallel_sequential_generatedRoot_79_706.w_6440_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4290_0, parallel_sequential_generatedRoot_79_706.w_4874_0, parallel_sequential_generatedRoot_79_706.w_4891_0, parallel_sequential_generatedRoot_79_706.w_4908_0, parallel_sequential_generatedRoot_79_706.w_5797_0, parallel_sequential_generatedRoot_79_706.w_6440_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6781_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 214. -/
theorem hash_label_linear_214 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4290_0 c, parallel_sequential_generatedRoot_79_706.w_4874_0 c], ![parallel_sequential_generatedRoot_79_706.w_4891_0 c, parallel_sequential_generatedRoot_79_706.w_4908_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5797_0 c, parallel_sequential_generatedRoot_79_706.w_6440_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6781_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4573_0 c, parallel_sequential_generatedRoot_79_706.w_4875_0 c], ![parallel_sequential_generatedRoot_79_706.w_4892_0 c, parallel_sequential_generatedRoot_79_706.w_4909_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5852_0 c, parallel_sequential_generatedRoot_79_706.w_6473_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6792_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4574_0 c, parallel_sequential_generatedRoot_79_706.w_4876_0 c], ![parallel_sequential_generatedRoot_79_706.w_4893_0 c, parallel_sequential_generatedRoot_79_706.w_4910_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5853_0 c, parallel_sequential_generatedRoot_79_706.w_6474_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6793_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4574_0, parallel_sequential_generatedRoot_79_706.w_4876_0, parallel_sequential_generatedRoot_79_706.w_4893_0, parallel_sequential_generatedRoot_79_706.w_4910_0, parallel_sequential_generatedRoot_79_706.w_5853_0, parallel_sequential_generatedRoot_79_706.w_6474_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4574_0, parallel_sequential_generatedRoot_79_706.w_4876_0, parallel_sequential_generatedRoot_79_706.w_4893_0, parallel_sequential_generatedRoot_79_706.w_4910_0, parallel_sequential_generatedRoot_79_706.w_5853_0, parallel_sequential_generatedRoot_79_706.w_6474_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6793_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 215. -/
theorem hash_label_linear_215 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4574_0 c, parallel_sequential_generatedRoot_79_706.w_4876_0 c], ![parallel_sequential_generatedRoot_79_706.w_4893_0 c, parallel_sequential_generatedRoot_79_706.w_4910_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5853_0 c, parallel_sequential_generatedRoot_79_706.w_6474_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6793_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4860_0 c, parallel_sequential_generatedRoot_79_706.w_4877_0 c], ![parallel_sequential_generatedRoot_79_706.w_4894_0 c, parallel_sequential_generatedRoot_79_706.w_4911_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5908_0 c, parallel_sequential_generatedRoot_79_706.w_6507_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6804_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4861_0 c, parallel_sequential_generatedRoot_79_706.w_4878_0 c], ![parallel_sequential_generatedRoot_79_706.w_4895_0 c, parallel_sequential_generatedRoot_79_706.w_4912_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5909_0 c, parallel_sequential_generatedRoot_79_706.w_6508_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6805_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4861_0, parallel_sequential_generatedRoot_79_706.w_4878_0, parallel_sequential_generatedRoot_79_706.w_4895_0, parallel_sequential_generatedRoot_79_706.w_4912_0, parallel_sequential_generatedRoot_79_706.w_5909_0, parallel_sequential_generatedRoot_79_706.w_6508_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4861_0, parallel_sequential_generatedRoot_79_706.w_4878_0, parallel_sequential_generatedRoot_79_706.w_4895_0, parallel_sequential_generatedRoot_79_706.w_4912_0, parallel_sequential_generatedRoot_79_706.w_5909_0, parallel_sequential_generatedRoot_79_706.w_6508_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6805_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 216. -/
theorem hash_label_linear_216 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4861_0 c, parallel_sequential_generatedRoot_79_706.w_4878_0 c], ![parallel_sequential_generatedRoot_79_706.w_4895_0 c, parallel_sequential_generatedRoot_79_706.w_4912_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5909_0 c, parallel_sequential_generatedRoot_79_706.w_6508_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6805_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4863_0 c, parallel_sequential_generatedRoot_79_706.w_4880_0 c], ![parallel_sequential_generatedRoot_79_706.w_4897_0 c, parallel_sequential_generatedRoot_79_706.w_4914_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_4862_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5911_0 c, parallel_sequential_generatedRoot_79_706.w_6510_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6807_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_4862_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_4862_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4863_0, parallel_sequential_generatedRoot_79_706.w_4880_0, parallel_sequential_generatedRoot_79_706.w_4897_0, parallel_sequential_generatedRoot_79_706.w_4914_0, parallel_sequential_generatedRoot_79_706.w_5911_0, parallel_sequential_generatedRoot_79_706.w_6510_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4863_0, parallel_sequential_generatedRoot_79_706.w_4880_0, parallel_sequential_generatedRoot_79_706.w_4897_0, parallel_sequential_generatedRoot_79_706.w_4914_0, parallel_sequential_generatedRoot_79_706.w_5911_0, parallel_sequential_generatedRoot_79_706.w_6510_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6807_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 217. -/
theorem hash_label_linear_217 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3664_0 c, parallel_sequential_generatedRoot_79_706.w_3708_0 c], ![parallel_sequential_generatedRoot_79_706.w_3727_0 c, parallel_sequential_generatedRoot_79_706.w_3745_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5681_0 c, parallel_sequential_generatedRoot_79_706.w_6368_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6753_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3666_0 c, parallel_sequential_generatedRoot_79_706.w_4870_0 c], ![parallel_sequential_generatedRoot_79_706.w_4887_0 c, parallel_sequential_generatedRoot_79_706.w_4904_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_3665_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5683_0 c, parallel_sequential_generatedRoot_79_706.w_6370_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6755_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_3665_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_3665_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3666_0, parallel_sequential_generatedRoot_79_706.w_4870_0, parallel_sequential_generatedRoot_79_706.w_4887_0, parallel_sequential_generatedRoot_79_706.w_4904_0, parallel_sequential_generatedRoot_79_706.w_5683_0, parallel_sequential_generatedRoot_79_706.w_6370_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3666_0, parallel_sequential_generatedRoot_79_706.w_4870_0, parallel_sequential_generatedRoot_79_706.w_4887_0, parallel_sequential_generatedRoot_79_706.w_4904_0, parallel_sequential_generatedRoot_79_706.w_5683_0, parallel_sequential_generatedRoot_79_706.w_6370_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6755_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 218. -/
theorem hash_label_linear_218 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3664_0 c, parallel_sequential_generatedRoot_79_706.w_3708_0 c], ![parallel_sequential_generatedRoot_79_706.w_3727_0 c, parallel_sequential_generatedRoot_79_706.w_3745_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5681_0 c, parallel_sequential_generatedRoot_79_706.w_6368_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6753_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3666_0 c, parallel_sequential_generatedRoot_79_706.w_4870_0 c], ![parallel_sequential_generatedRoot_79_706.w_4887_0 c, parallel_sequential_generatedRoot_79_706.w_4904_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5683_0 c, parallel_sequential_generatedRoot_79_706.w_6370_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6755_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3667_0 c, parallel_sequential_generatedRoot_79_706.w_4871_0 c], ![parallel_sequential_generatedRoot_79_706.w_4888_0 c, parallel_sequential_generatedRoot_79_706.w_4905_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5684_0 c, parallel_sequential_generatedRoot_79_706.w_6371_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6756_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3667_0, parallel_sequential_generatedRoot_79_706.w_4871_0, parallel_sequential_generatedRoot_79_706.w_4888_0, parallel_sequential_generatedRoot_79_706.w_4905_0, parallel_sequential_generatedRoot_79_706.w_5684_0, parallel_sequential_generatedRoot_79_706.w_6371_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3667_0, parallel_sequential_generatedRoot_79_706.w_4871_0, parallel_sequential_generatedRoot_79_706.w_4888_0, parallel_sequential_generatedRoot_79_706.w_4905_0, parallel_sequential_generatedRoot_79_706.w_5684_0, parallel_sequential_generatedRoot_79_706.w_6371_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6756_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 219. -/
theorem hash_label_linear_219 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3667_0 c, parallel_sequential_generatedRoot_79_706.w_4871_0 c], ![parallel_sequential_generatedRoot_79_706.w_4888_0 c, parallel_sequential_generatedRoot_79_706.w_4905_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5684_0 c, parallel_sequential_generatedRoot_79_706.w_6371_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6756_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3668_0 c, parallel_sequential_generatedRoot_79_706.w_4872_0 c], ![parallel_sequential_generatedRoot_79_706.w_4889_0 c, parallel_sequential_generatedRoot_79_706.w_4906_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5685_0 c, parallel_sequential_generatedRoot_79_706.w_6372_0 c] (B + B) ∧
      parallel_sequential_generatedRoot_79_706.w_6757_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ν) := by
  constructor
  · convert hash_rel_add_message HA HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3668_0, parallel_sequential_generatedRoot_79_706.w_4872_0, parallel_sequential_generatedRoot_79_706.w_4889_0, parallel_sequential_generatedRoot_79_706.w_4906_0, parallel_sequential_generatedRoot_79_706.w_5685_0, parallel_sequential_generatedRoot_79_706.w_6372_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3668_0, parallel_sequential_generatedRoot_79_706.w_4872_0, parallel_sequential_generatedRoot_79_706.w_4889_0, parallel_sequential_generatedRoot_79_706.w_4906_0, parallel_sequential_generatedRoot_79_706.w_5685_0, parallel_sequential_generatedRoot_79_706.w_6372_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6757_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 220. -/
theorem hash_label_linear_220 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4863_0 c, parallel_sequential_generatedRoot_79_706.w_4880_0 c], ![parallel_sequential_generatedRoot_79_706.w_4897_0 c, parallel_sequential_generatedRoot_79_706.w_4914_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5911_0 c, parallel_sequential_generatedRoot_79_706.w_6510_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6807_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4866_0 c, parallel_sequential_generatedRoot_79_706.w_4883_0 c], ![parallel_sequential_generatedRoot_79_706.w_4900_0 c, parallel_sequential_generatedRoot_79_706.w_4917_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-(Xe ((parallel_sequential_generatedRoot_79_706.w_4865_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5914_0 c, parallel_sequential_generatedRoot_79_706.w_6513_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6810_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-(Xe ((parallel_sequential_generatedRoot_79_706.w_4865_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_neg_message (hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_4865_0 c) HA) using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4864_0, parallel_sequential_generatedRoot_79_706.w_4866_0, parallel_sequential_generatedRoot_79_706.w_4881_0, parallel_sequential_generatedRoot_79_706.w_4883_0, parallel_sequential_generatedRoot_79_706.w_4898_0, parallel_sequential_generatedRoot_79_706.w_4900_0, parallel_sequential_generatedRoot_79_706.w_4915_0, parallel_sequential_generatedRoot_79_706.w_4917_0, parallel_sequential_generatedRoot_79_706.w_5912_0, parallel_sequential_generatedRoot_79_706.w_5914_0, parallel_sequential_generatedRoot_79_706.w_6511_0, parallel_sequential_generatedRoot_79_706.w_6513_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4864_0, parallel_sequential_generatedRoot_79_706.w_4866_0, parallel_sequential_generatedRoot_79_706.w_4881_0, parallel_sequential_generatedRoot_79_706.w_4883_0, parallel_sequential_generatedRoot_79_706.w_4898_0, parallel_sequential_generatedRoot_79_706.w_4900_0, parallel_sequential_generatedRoot_79_706.w_4915_0, parallel_sequential_generatedRoot_79_706.w_4917_0, parallel_sequential_generatedRoot_79_706.w_5912_0, parallel_sequential_generatedRoot_79_706.w_5914_0, parallel_sequential_generatedRoot_79_706.w_6511_0, parallel_sequential_generatedRoot_79_706.w_6513_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6808_0, parallel_sequential_generatedRoot_79_706.w_6810_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 221. -/
theorem hash_label_linear_221 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4863_0 c, parallel_sequential_generatedRoot_79_706.w_4880_0 c], ![parallel_sequential_generatedRoot_79_706.w_4897_0 c, parallel_sequential_generatedRoot_79_706.w_4914_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5911_0 c, parallel_sequential_generatedRoot_79_706.w_6510_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6807_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4866_0 c, parallel_sequential_generatedRoot_79_706.w_4883_0 c], ![parallel_sequential_generatedRoot_79_706.w_4900_0 c, parallel_sequential_generatedRoot_79_706.w_4917_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5914_0 c, parallel_sequential_generatedRoot_79_706.w_6513_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6810_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4867_0 c, parallel_sequential_generatedRoot_79_706.w_4884_0 c], ![parallel_sequential_generatedRoot_79_706.w_4901_0 c, parallel_sequential_generatedRoot_79_706.w_4918_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5915_0 c, parallel_sequential_generatedRoot_79_706.w_6514_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6811_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4867_0, parallel_sequential_generatedRoot_79_706.w_4884_0, parallel_sequential_generatedRoot_79_706.w_4901_0, parallel_sequential_generatedRoot_79_706.w_4918_0, parallel_sequential_generatedRoot_79_706.w_5915_0, parallel_sequential_generatedRoot_79_706.w_6514_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4867_0, parallel_sequential_generatedRoot_79_706.w_4884_0, parallel_sequential_generatedRoot_79_706.w_4901_0, parallel_sequential_generatedRoot_79_706.w_4918_0, parallel_sequential_generatedRoot_79_706.w_5915_0, parallel_sequential_generatedRoot_79_706.w_6514_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6811_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 222. -/
theorem hash_label_linear_222 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3668_0 c, parallel_sequential_generatedRoot_79_706.w_4872_0 c], ![parallel_sequential_generatedRoot_79_706.w_4889_0 c, parallel_sequential_generatedRoot_79_706.w_4906_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5685_0 c, parallel_sequential_generatedRoot_79_706.w_6372_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6757_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4867_0 c, parallel_sequential_generatedRoot_79_706.w_4884_0 c], ![parallel_sequential_generatedRoot_79_706.w_4901_0 c, parallel_sequential_generatedRoot_79_706.w_4918_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5915_0 c, parallel_sequential_generatedRoot_79_706.w_6514_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6811_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4868_0 c, parallel_sequential_generatedRoot_79_706.w_4885_0 c], ![parallel_sequential_generatedRoot_79_706.w_4902_0 c, parallel_sequential_generatedRoot_79_706.w_4919_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5916_0 c, parallel_sequential_generatedRoot_79_706.w_6515_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6812_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4868_0, parallel_sequential_generatedRoot_79_706.w_4885_0, parallel_sequential_generatedRoot_79_706.w_4902_0, parallel_sequential_generatedRoot_79_706.w_4919_0, parallel_sequential_generatedRoot_79_706.w_5916_0, parallel_sequential_generatedRoot_79_706.w_6515_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_4868_0, parallel_sequential_generatedRoot_79_706.w_4885_0, parallel_sequential_generatedRoot_79_706.w_4902_0, parallel_sequential_generatedRoot_79_706.w_4919_0, parallel_sequential_generatedRoot_79_706.w_5916_0, parallel_sequential_generatedRoot_79_706.w_6515_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6812_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl

end Stage_evaluate
