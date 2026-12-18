import LHHashRelAlgebra
import Stage_evaluate_Facts

/-! Generated actual label chi and packing linear operations. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual linear label trace node 157. -/
theorem hash_label_linear_157 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3084_0 c, parallel_sequential_generatedRoot_79_706.w_3394_0 c], ![parallel_sequential_generatedRoot_79_706.w_3397_0 c, parallel_sequential_generatedRoot_79_706.w_3399_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5560_0 c, parallel_sequential_generatedRoot_79_706.w_6291_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6720_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3085_0 c, parallel_sequential_generatedRoot_79_706.w_3696_0 c], ![parallel_sequential_generatedRoot_79_706.w_3715_0 c, parallel_sequential_generatedRoot_79_706.w_3733_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5561_0 c, parallel_sequential_generatedRoot_79_706.w_6292_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6721_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-ν) := by
  constructor
  · convert hash_rel_neg_message HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3085_0, parallel_sequential_generatedRoot_79_706.w_3696_0, parallel_sequential_generatedRoot_79_706.w_3715_0, parallel_sequential_generatedRoot_79_706.w_3733_0, parallel_sequential_generatedRoot_79_706.w_5561_0, parallel_sequential_generatedRoot_79_706.w_6292_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3085_0, parallel_sequential_generatedRoot_79_706.w_3696_0, parallel_sequential_generatedRoot_79_706.w_3715_0, parallel_sequential_generatedRoot_79_706.w_3733_0, parallel_sequential_generatedRoot_79_706.w_5561_0, parallel_sequential_generatedRoot_79_706.w_6292_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6721_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 158. -/
theorem hash_label_linear_158 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2798_0 c, parallel_sequential_generatedRoot_79_706.w_2822_0 c], ![parallel_sequential_generatedRoot_79_706.w_2825_0 c, parallel_sequential_generatedRoot_79_706.w_2827_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5505_0 c, parallel_sequential_generatedRoot_79_706.w_6258_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6709_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3085_0 c, parallel_sequential_generatedRoot_79_706.w_3696_0 c], ![parallel_sequential_generatedRoot_79_706.w_3715_0 c, parallel_sequential_generatedRoot_79_706.w_3733_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5561_0 c, parallel_sequential_generatedRoot_79_706.w_6292_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6721_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3086_0 c, parallel_sequential_generatedRoot_79_706.w_3697_0 c], ![parallel_sequential_generatedRoot_79_706.w_3716_0 c, parallel_sequential_generatedRoot_79_706.w_3734_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5562_0 c, parallel_sequential_generatedRoot_79_706.w_6293_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6722_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3086_0, parallel_sequential_generatedRoot_79_706.w_3697_0, parallel_sequential_generatedRoot_79_706.w_3716_0, parallel_sequential_generatedRoot_79_706.w_3734_0, parallel_sequential_generatedRoot_79_706.w_5562_0, parallel_sequential_generatedRoot_79_706.w_6293_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3086_0, parallel_sequential_generatedRoot_79_706.w_3697_0, parallel_sequential_generatedRoot_79_706.w_3716_0, parallel_sequential_generatedRoot_79_706.w_3734_0, parallel_sequential_generatedRoot_79_706.w_5562_0, parallel_sequential_generatedRoot_79_706.w_6293_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6722_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 159. -/
theorem hash_label_linear_159 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3086_0 c, parallel_sequential_generatedRoot_79_706.w_3697_0 c], ![parallel_sequential_generatedRoot_79_706.w_3716_0 c, parallel_sequential_generatedRoot_79_706.w_3734_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5562_0 c, parallel_sequential_generatedRoot_79_706.w_6293_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6722_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3369_0 c, parallel_sequential_generatedRoot_79_706.w_3698_0 c], ![parallel_sequential_generatedRoot_79_706.w_3717_0 c, parallel_sequential_generatedRoot_79_706.w_3735_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5617_0 c, parallel_sequential_generatedRoot_79_706.w_6326_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6733_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3370_0 c, parallel_sequential_generatedRoot_79_706.w_3699_0 c], ![parallel_sequential_generatedRoot_79_706.w_3718_0 c, parallel_sequential_generatedRoot_79_706.w_3736_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5618_0 c, parallel_sequential_generatedRoot_79_706.w_6327_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6734_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3370_0, parallel_sequential_generatedRoot_79_706.w_3699_0, parallel_sequential_generatedRoot_79_706.w_3718_0, parallel_sequential_generatedRoot_79_706.w_3736_0, parallel_sequential_generatedRoot_79_706.w_5618_0, parallel_sequential_generatedRoot_79_706.w_6327_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3370_0, parallel_sequential_generatedRoot_79_706.w_3699_0, parallel_sequential_generatedRoot_79_706.w_3718_0, parallel_sequential_generatedRoot_79_706.w_3736_0, parallel_sequential_generatedRoot_79_706.w_5618_0, parallel_sequential_generatedRoot_79_706.w_6327_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6734_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 160. -/
theorem hash_label_linear_160 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3370_0 c, parallel_sequential_generatedRoot_79_706.w_3699_0 c], ![parallel_sequential_generatedRoot_79_706.w_3718_0 c, parallel_sequential_generatedRoot_79_706.w_3736_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5618_0 c, parallel_sequential_generatedRoot_79_706.w_6327_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6734_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3656_0 c, parallel_sequential_generatedRoot_79_706.w_3700_0 c], ![parallel_sequential_generatedRoot_79_706.w_3719_0 c, parallel_sequential_generatedRoot_79_706.w_3737_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5673_0 c, parallel_sequential_generatedRoot_79_706.w_6360_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6745_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3657_0 c, parallel_sequential_generatedRoot_79_706.w_3701_0 c], ![parallel_sequential_generatedRoot_79_706.w_3720_0 c, parallel_sequential_generatedRoot_79_706.w_3738_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5674_0 c, parallel_sequential_generatedRoot_79_706.w_6361_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6746_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3657_0, parallel_sequential_generatedRoot_79_706.w_3701_0, parallel_sequential_generatedRoot_79_706.w_3720_0, parallel_sequential_generatedRoot_79_706.w_3738_0, parallel_sequential_generatedRoot_79_706.w_5674_0, parallel_sequential_generatedRoot_79_706.w_6361_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3657_0, parallel_sequential_generatedRoot_79_706.w_3701_0, parallel_sequential_generatedRoot_79_706.w_3720_0, parallel_sequential_generatedRoot_79_706.w_3738_0, parallel_sequential_generatedRoot_79_706.w_5674_0, parallel_sequential_generatedRoot_79_706.w_6361_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6746_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 161. -/
theorem hash_label_linear_161 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3657_0 c, parallel_sequential_generatedRoot_79_706.w_3701_0 c], ![parallel_sequential_generatedRoot_79_706.w_3720_0 c, parallel_sequential_generatedRoot_79_706.w_3738_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5674_0 c, parallel_sequential_generatedRoot_79_706.w_6361_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6746_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3659_0 c, parallel_sequential_generatedRoot_79_706.w_3703_0 c], ![parallel_sequential_generatedRoot_79_706.w_3722_0 c, parallel_sequential_generatedRoot_79_706.w_3740_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_3658_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5676_0 c, parallel_sequential_generatedRoot_79_706.w_6363_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6748_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_3658_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_3658_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3659_0, parallel_sequential_generatedRoot_79_706.w_3703_0, parallel_sequential_generatedRoot_79_706.w_3722_0, parallel_sequential_generatedRoot_79_706.w_3740_0, parallel_sequential_generatedRoot_79_706.w_5676_0, parallel_sequential_generatedRoot_79_706.w_6363_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3659_0, parallel_sequential_generatedRoot_79_706.w_3703_0, parallel_sequential_generatedRoot_79_706.w_3722_0, parallel_sequential_generatedRoot_79_706.w_3740_0, parallel_sequential_generatedRoot_79_706.w_5676_0, parallel_sequential_generatedRoot_79_706.w_6363_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6748_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 162. -/
theorem hash_label_linear_162 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2460_0 c, parallel_sequential_generatedRoot_79_706.w_2504_0 c], ![parallel_sequential_generatedRoot_79_706.w_2523_0 c, parallel_sequential_generatedRoot_79_706.w_2541_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5446_0 c, parallel_sequential_generatedRoot_79_706.w_6221_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6694_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2462_0 c, parallel_sequential_generatedRoot_79_706.w_3693_0 c], ![parallel_sequential_generatedRoot_79_706.w_3712_0 c, parallel_sequential_generatedRoot_79_706.w_3730_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (((Xe ((parallel_sequential_generatedRoot_79_706.w_2461_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5448_0 c, parallel_sequential_generatedRoot_79_706.w_6223_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6696_0 c = fun _ _ ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_706.w_2461_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_2461_0 c) HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2462_0, parallel_sequential_generatedRoot_79_706.w_3693_0, parallel_sequential_generatedRoot_79_706.w_3712_0, parallel_sequential_generatedRoot_79_706.w_3730_0, parallel_sequential_generatedRoot_79_706.w_5448_0, parallel_sequential_generatedRoot_79_706.w_6223_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2462_0, parallel_sequential_generatedRoot_79_706.w_3693_0, parallel_sequential_generatedRoot_79_706.w_3712_0, parallel_sequential_generatedRoot_79_706.w_3730_0, parallel_sequential_generatedRoot_79_706.w_5448_0, parallel_sequential_generatedRoot_79_706.w_6223_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6696_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 163. -/
theorem hash_label_linear_163 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2460_0 c, parallel_sequential_generatedRoot_79_706.w_2504_0 c], ![parallel_sequential_generatedRoot_79_706.w_2523_0 c, parallel_sequential_generatedRoot_79_706.w_2541_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5446_0 c, parallel_sequential_generatedRoot_79_706.w_6221_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6694_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2462_0 c, parallel_sequential_generatedRoot_79_706.w_3693_0 c], ![parallel_sequential_generatedRoot_79_706.w_3712_0 c, parallel_sequential_generatedRoot_79_706.w_3730_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5448_0 c, parallel_sequential_generatedRoot_79_706.w_6223_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6696_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2463_0 c, parallel_sequential_generatedRoot_79_706.w_3694_0 c], ![parallel_sequential_generatedRoot_79_706.w_3713_0 c, parallel_sequential_generatedRoot_79_706.w_3731_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5449_0 c, parallel_sequential_generatedRoot_79_706.w_6224_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6697_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2463_0, parallel_sequential_generatedRoot_79_706.w_3694_0, parallel_sequential_generatedRoot_79_706.w_3713_0, parallel_sequential_generatedRoot_79_706.w_3731_0, parallel_sequential_generatedRoot_79_706.w_5449_0, parallel_sequential_generatedRoot_79_706.w_6224_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2463_0, parallel_sequential_generatedRoot_79_706.w_3694_0, parallel_sequential_generatedRoot_79_706.w_3713_0, parallel_sequential_generatedRoot_79_706.w_3731_0, parallel_sequential_generatedRoot_79_706.w_5449_0, parallel_sequential_generatedRoot_79_706.w_6224_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6697_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 164. -/
theorem hash_label_linear_164 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2463_0 c, parallel_sequential_generatedRoot_79_706.w_3694_0 c], ![parallel_sequential_generatedRoot_79_706.w_3713_0 c, parallel_sequential_generatedRoot_79_706.w_3731_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5449_0 c, parallel_sequential_generatedRoot_79_706.w_6224_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6697_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2464_0 c, parallel_sequential_generatedRoot_79_706.w_3695_0 c], ![parallel_sequential_generatedRoot_79_706.w_3714_0 c, parallel_sequential_generatedRoot_79_706.w_3732_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ν) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5450_0 c, parallel_sequential_generatedRoot_79_706.w_6225_0 c] (B + B) ∧
      parallel_sequential_generatedRoot_79_706.w_6698_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ν) := by
  constructor
  · convert hash_rel_add_message HA HA using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2464_0, parallel_sequential_generatedRoot_79_706.w_3695_0, parallel_sequential_generatedRoot_79_706.w_3714_0, parallel_sequential_generatedRoot_79_706.w_3732_0, parallel_sequential_generatedRoot_79_706.w_5450_0, parallel_sequential_generatedRoot_79_706.w_6225_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_2464_0, parallel_sequential_generatedRoot_79_706.w_3695_0, parallel_sequential_generatedRoot_79_706.w_3714_0, parallel_sequential_generatedRoot_79_706.w_3732_0, parallel_sequential_generatedRoot_79_706.w_5450_0, parallel_sequential_generatedRoot_79_706.w_6225_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6698_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 165. -/
theorem hash_label_linear_165 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3659_0 c, parallel_sequential_generatedRoot_79_706.w_3703_0 c], ![parallel_sequential_generatedRoot_79_706.w_3722_0 c, parallel_sequential_generatedRoot_79_706.w_3740_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5676_0 c, parallel_sequential_generatedRoot_79_706.w_6363_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6748_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3662_0 c, parallel_sequential_generatedRoot_79_706.w_3706_0 c], ![parallel_sequential_generatedRoot_79_706.w_3725_0 c, parallel_sequential_generatedRoot_79_706.w_3743_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((-(Xe ((parallel_sequential_generatedRoot_79_706.w_3661_0 c) % 16).toNat * ν)) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5679_0 c, parallel_sequential_generatedRoot_79_706.w_6366_0 c] (B) ∧
      parallel_sequential_generatedRoot_79_706.w_6751_0 c = fun _ _ ↦ reducePoly modulus_0 8 (-(Xe ((parallel_sequential_generatedRoot_79_706.w_3661_0 c) % 16).toNat * ν)) := by
  constructor
  · convert hash_rel_neg_message (hash_rel_shift_message (parallel_sequential_generatedRoot_79_706.w_3661_0 c) HA) using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3660_0, parallel_sequential_generatedRoot_79_706.w_3662_0, parallel_sequential_generatedRoot_79_706.w_3704_0, parallel_sequential_generatedRoot_79_706.w_3706_0, parallel_sequential_generatedRoot_79_706.w_3723_0, parallel_sequential_generatedRoot_79_706.w_3725_0, parallel_sequential_generatedRoot_79_706.w_3741_0, parallel_sequential_generatedRoot_79_706.w_3743_0, parallel_sequential_generatedRoot_79_706.w_5677_0, parallel_sequential_generatedRoot_79_706.w_5679_0, parallel_sequential_generatedRoot_79_706.w_6364_0, parallel_sequential_generatedRoot_79_706.w_6366_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3660_0, parallel_sequential_generatedRoot_79_706.w_3662_0, parallel_sequential_generatedRoot_79_706.w_3704_0, parallel_sequential_generatedRoot_79_706.w_3706_0, parallel_sequential_generatedRoot_79_706.w_3723_0, parallel_sequential_generatedRoot_79_706.w_3725_0, parallel_sequential_generatedRoot_79_706.w_3741_0, parallel_sequential_generatedRoot_79_706.w_3743_0, parallel_sequential_generatedRoot_79_706.w_5677_0, parallel_sequential_generatedRoot_79_706.w_5679_0, parallel_sequential_generatedRoot_79_706.w_6364_0, parallel_sequential_generatedRoot_79_706.w_6366_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6749_0, parallel_sequential_generatedRoot_79_706.w_6751_0, PA]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 166. -/
theorem hash_label_linear_166 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3659_0 c, parallel_sequential_generatedRoot_79_706.w_3703_0 c], ![parallel_sequential_generatedRoot_79_706.w_3722_0 c, parallel_sequential_generatedRoot_79_706.w_3740_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5676_0 c, parallel_sequential_generatedRoot_79_706.w_6363_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6748_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3662_0 c, parallel_sequential_generatedRoot_79_706.w_3706_0 c], ![parallel_sequential_generatedRoot_79_706.w_3725_0 c, parallel_sequential_generatedRoot_79_706.w_3743_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5679_0 c, parallel_sequential_generatedRoot_79_706.w_6366_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6751_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3663_0 c, parallel_sequential_generatedRoot_79_706.w_3707_0 c], ![parallel_sequential_generatedRoot_79_706.w_3726_0 c, parallel_sequential_generatedRoot_79_706.w_3744_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5680_0 c, parallel_sequential_generatedRoot_79_706.w_6367_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6752_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3663_0, parallel_sequential_generatedRoot_79_706.w_3707_0, parallel_sequential_generatedRoot_79_706.w_3726_0, parallel_sequential_generatedRoot_79_706.w_3744_0, parallel_sequential_generatedRoot_79_706.w_5680_0, parallel_sequential_generatedRoot_79_706.w_6367_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3663_0, parallel_sequential_generatedRoot_79_706.w_3707_0, parallel_sequential_generatedRoot_79_706.w_3726_0, parallel_sequential_generatedRoot_79_706.w_3744_0, parallel_sequential_generatedRoot_79_706.w_5680_0, parallel_sequential_generatedRoot_79_706.w_6367_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6752_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
/-- Actual linear label trace node 167. -/
theorem hash_label_linear_167 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member)
    {sm ν : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (HA : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2464_0 c, parallel_sequential_generatedRoot_79_706.w_3695_0 c], ![parallel_sequential_generatedRoot_79_706.w_3714_0 c, parallel_sequential_generatedRoot_79_706.w_3732_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5450_0 c, parallel_sequential_generatedRoot_79_706.w_6225_0 c] B)
    (PA : parallel_sequential_generatedRoot_79_706.w_6698_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    {ρ : ErrorPoly 8} {C : Nat}
    (HB : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3663_0 c, parallel_sequential_generatedRoot_79_706.w_3707_0 c], ![parallel_sequential_generatedRoot_79_706.w_3726_0 c, parallel_sequential_generatedRoot_79_706.w_3744_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5680_0 c, parallel_sequential_generatedRoot_79_706.w_6367_0 c] C)
    (PB : parallel_sequential_generatedRoot_79_706.w_6752_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ)
    : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3664_0 c, parallel_sequential_generatedRoot_79_706.w_3708_0 c], ![parallel_sequential_generatedRoot_79_706.w_3727_0 c, parallel_sequential_generatedRoot_79_706.w_3745_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((ν + ρ) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5681_0 c, parallel_sequential_generatedRoot_79_706.w_6368_0 c] (B + C) ∧
      parallel_sequential_generatedRoot_79_706.w_6753_0 c = fun _ _ ↦ reducePoly modulus_0 8 (ν + ρ) := by
  constructor
  · convert hash_rel_add_message HA HB using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3664_0, parallel_sequential_generatedRoot_79_706.w_3708_0, parallel_sequential_generatedRoot_79_706.w_3727_0, parallel_sequential_generatedRoot_79_706.w_3745_0, parallel_sequential_generatedRoot_79_706.w_5681_0, parallel_sequential_generatedRoot_79_706.w_6368_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_706.w_3664_0, parallel_sequential_generatedRoot_79_706.w_3708_0, parallel_sequential_generatedRoot_79_706.w_3727_0, parallel_sequential_generatedRoot_79_706.w_3745_0, parallel_sequential_generatedRoot_79_706.w_5681_0, parallel_sequential_generatedRoot_79_706.w_6368_0, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [parallel_sequential_generatedRoot_79_706.w_6753_0, PA, PB]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl

end Stage_evaluate
