import LHHashChiBase

/-! Generated actual signed chi block. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
local notation "mxxNat8" => 904625697163682872125158399399175198226681342373069820760217620276403972497
/-- Actual chi block 0, conditional only on signs of its input hash state. -/
theorem hash_chi_0  {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness)
    (hs : ∀ i : Fin 1600,
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = -1) :
    ∃ bit : Bool, parallel_sequential_generatedRoot_79_706.w_6630_0 c 0 0 = (if bit then -2 else 2) * (parallel_sequential_generatedRoot_79_706.w_6580_0 c 0 0) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs4993 : parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c318.h4992_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_4993_0, ho] using hs i
  have hs4997 : parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c318.h4996_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_4997_0, ho] using hs i
  have hs5001 : parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c318.h5000_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5001_0, ho] using hs i
  have hs5005 : parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c318.h5004_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5005_0, ho] using hs i
  have hs5009 : parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c318.h5008_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5009_0, ho] using hs i
  have hs5013 : parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c319.h5012_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5013_0, ho] using hs i
  have hs5017 : parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c319.h5016_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5017_0, ho] using hs i
  have hs5021 : parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c319.h5020_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5021_0, ho] using hs i
  have hs5025 : parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c319.h5024_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5025_0, ho] using hs i
  have hs5029 : parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c319.h5028_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5029_0, ho] using hs i
  have hs5033 : parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c319.h5032_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5033_0, ho] using hs i
  have hs5048 : parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c321.h5047_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5048_0, ho] using hs i
  have hs5052 : parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5051_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5052_0, ho] using hs i
  have hs5056 : parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5055_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5056_0, ho] using hs i
  have hs5060 : parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5059_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5060_0, ho] using hs i
  have hs5064 : parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5063_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5064_0, ho] using hs i
  have hs5068 : parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5067_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5068_0, ho] using hs i
  have hs5072 : parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5071_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5072_0, ho] using hs i
  have hs5076 : parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5075_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5076_0, ho] using hs i
  have hs5080 : parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5079_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5080_0, ho] using hs i
  have hs5084 : parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5083_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5084_0, ho] using hs i
  have hs5088 : parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c322.h5087_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5088_0, ho] using hs i
  have hs5105 : parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5104_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5105_0, ho] using hs i
  have hs5109 : parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5108_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5109_0, ho] using hs i
  have hs5113 : parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5112_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5113_0, ho] using hs i
  have hs5117 : parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5116_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5117_0, ho] using hs i
  have hs5121 : parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5120_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5121_0, ho] using hs i
  have hs5125 : parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5124_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5125_0, ho] using hs i
  have hs5129 : parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c325.h5128_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5129_0, ho] using hs i
  have hs5133 : parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c326.h5132_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5133_0, ho] using hs i
  have hs5137 : parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c326.h5136_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5137_0, ho] using hs i
  have hs5141 : parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c326.h5140_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5141_0, ho] using hs i
  have hs5145 : parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c326.h5144_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5145_0, ho] using hs i
  have hA : ([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs4993
    apply hash_sign_mul hs4997
    apply hash_sign_mul hs5001
    apply hash_sign_mul hs5005
    apply hash_sign_mul hs5009
    apply hash_sign_mul hs5013
    apply hash_sign_mul hs5017
    apply hash_sign_mul hs5021
    apply hash_sign_mul hs5025
    apply hash_sign_mul hs5029
    exact hs5033
  have hB : ([parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5048
    apply hash_sign_mul hs5052
    apply hash_sign_mul hs5056
    apply hash_sign_mul hs5060
    apply hash_sign_mul hs5064
    apply hash_sign_mul hs5068
    apply hash_sign_mul hs5072
    apply hash_sign_mul hs5076
    apply hash_sign_mul hs5080
    apply hash_sign_mul hs5084
    exact hs5088
  have hC : ([parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5105
    apply hash_sign_mul hs5109
    apply hash_sign_mul hs5113
    apply hash_sign_mul hs5117
    apply hash_sign_mul hs5121
    apply hash_sign_mul hs5125
    apply hash_sign_mul hs5129
    apply hash_sign_mul hs5133
    apply hash_sign_mul hs5137
    apply hash_sign_mul hs5141
    exact hs5145
  have he : parallel_sequential_generatedRoot_79_706.w_6628_0 c 0 0 =
      (([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod - ([parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) * (parallel_sequential_generatedRoot_79_706.w_6580_0 c 0 0) := by
    simp only [parallel_sequential_generatedRoot_79_706.w_6581_0, parallel_sequential_generatedRoot_79_706.w_6582_0, parallel_sequential_generatedRoot_79_706.w_6583_0, parallel_sequential_generatedRoot_79_706.w_6584_0, parallel_sequential_generatedRoot_79_706.w_6585_0, parallel_sequential_generatedRoot_79_706.w_6586_0, parallel_sequential_generatedRoot_79_706.w_6587_0, parallel_sequential_generatedRoot_79_706.w_6588_0, parallel_sequential_generatedRoot_79_706.w_6589_0, parallel_sequential_generatedRoot_79_706.w_6590_0, parallel_sequential_generatedRoot_79_706.w_6591_0, parallel_sequential_generatedRoot_79_706.w_6592_0, parallel_sequential_generatedRoot_79_706.w_6593_0, parallel_sequential_generatedRoot_79_706.w_6594_0, parallel_sequential_generatedRoot_79_706.w_6595_0, parallel_sequential_generatedRoot_79_706.w_6596_0, parallel_sequential_generatedRoot_79_706.w_6597_0, parallel_sequential_generatedRoot_79_706.w_6598_0, parallel_sequential_generatedRoot_79_706.w_6599_0, parallel_sequential_generatedRoot_79_706.w_6600_0, parallel_sequential_generatedRoot_79_706.w_6601_0, parallel_sequential_generatedRoot_79_706.w_6602_0, parallel_sequential_generatedRoot_79_706.w_6603_0, parallel_sequential_generatedRoot_79_706.w_6604_0, parallel_sequential_generatedRoot_79_706.w_6605_0, parallel_sequential_generatedRoot_79_706.w_6606_0, parallel_sequential_generatedRoot_79_706.w_6607_0, parallel_sequential_generatedRoot_79_706.w_6608_0, parallel_sequential_generatedRoot_79_706.w_6609_0, parallel_sequential_generatedRoot_79_706.w_6610_0, parallel_sequential_generatedRoot_79_706.w_6611_0, parallel_sequential_generatedRoot_79_706.w_6612_0, parallel_sequential_generatedRoot_79_706.w_6613_0, parallel_sequential_generatedRoot_79_706.w_6614_0, parallel_sequential_generatedRoot_79_706.w_6615_0, parallel_sequential_generatedRoot_79_706.w_6616_0, parallel_sequential_generatedRoot_79_706.w_6617_0, parallel_sequential_generatedRoot_79_706.w_6618_0, parallel_sequential_generatedRoot_79_706.w_6619_0, parallel_sequential_generatedRoot_79_706.w_6620_0, parallel_sequential_generatedRoot_79_706.w_6621_0, parallel_sequential_generatedRoot_79_706.w_6622_0, parallel_sequential_generatedRoot_79_706.w_6623_0, parallel_sequential_generatedRoot_79_706.w_6624_0, parallel_sequential_generatedRoot_79_706.w_6625_0, parallel_sequential_generatedRoot_79_706.w_6626_0, parallel_sequential_generatedRoot_79_706.w_6627_0, parallel_sequential_generatedRoot_79_706.w_6628_0, matrixMulScalarLeft, matrixAdd, matrixScale]
    simp only [parallel_sequential_generatedRoot_79_706.w_4993_0, parallel_sequential_generatedRoot_79_706.w_4997_0, parallel_sequential_generatedRoot_79_706.w_5001_0, parallel_sequential_generatedRoot_79_706.w_5005_0, parallel_sequential_generatedRoot_79_706.w_5009_0, parallel_sequential_generatedRoot_79_706.w_5013_0, parallel_sequential_generatedRoot_79_706.w_5017_0, parallel_sequential_generatedRoot_79_706.w_5021_0, parallel_sequential_generatedRoot_79_706.w_5025_0, parallel_sequential_generatedRoot_79_706.w_5029_0, parallel_sequential_generatedRoot_79_706.w_5033_0, parallel_sequential_generatedRoot_79_706.w_5048_0, parallel_sequential_generatedRoot_79_706.w_5052_0, parallel_sequential_generatedRoot_79_706.w_5056_0, parallel_sequential_generatedRoot_79_706.w_5060_0, parallel_sequential_generatedRoot_79_706.w_5064_0, parallel_sequential_generatedRoot_79_706.w_5068_0, parallel_sequential_generatedRoot_79_706.w_5072_0, parallel_sequential_generatedRoot_79_706.w_5076_0, parallel_sequential_generatedRoot_79_706.w_5080_0, parallel_sequential_generatedRoot_79_706.w_5084_0, parallel_sequential_generatedRoot_79_706.w_5088_0, parallel_sequential_generatedRoot_79_706.w_5105_0, parallel_sequential_generatedRoot_79_706.w_5109_0, parallel_sequential_generatedRoot_79_706.w_5113_0, parallel_sequential_generatedRoot_79_706.w_5117_0, parallel_sequential_generatedRoot_79_706.w_5121_0, parallel_sequential_generatedRoot_79_706.w_5125_0, parallel_sequential_generatedRoot_79_706.w_5129_0, parallel_sequential_generatedRoot_79_706.w_5133_0, parallel_sequential_generatedRoot_79_706.w_5137_0, parallel_sequential_generatedRoot_79_706.w_5141_0, parallel_sequential_generatedRoot_79_706.w_5145_0, parallel_sequential_generatedRoot_79_706.w_5161_0, parallel_sequential_generatedRoot_79_706.w_5165_0, parallel_sequential_generatedRoot_79_706.w_5169_0, parallel_sequential_generatedRoot_79_706.w_5173_0, parallel_sequential_generatedRoot_79_706.w_5177_0, parallel_sequential_generatedRoot_79_706.w_5181_0, parallel_sequential_generatedRoot_79_706.w_5185_0, parallel_sequential_generatedRoot_79_706.w_5189_0, parallel_sequential_generatedRoot_79_706.w_5193_0, parallel_sequential_generatedRoot_79_706.w_5197_0, parallel_sequential_generatedRoot_79_706.w_5201_0]
    rw [← hash_pair_0_0 cS hbS c hin hb, ← hash_pair_0_1 cS hbS c hin hb, ← hash_pair_0_2 cS hbS c hin hb, ← hash_pair_0_3 cS hbS c hin hb, ← hash_pair_0_4 cS hbS c hin hb, ← hash_pair_0_5 cS hbS c hin hb, ← hash_pair_0_6 cS hbS c hin hb, ← hash_pair_0_7 cS hbS c hin hb, ← hash_pair_0_8 cS hbS c hin hb, ← hash_pair_0_9 cS hbS c hin hb, ← hash_pair_0_10 cS hbS c hin hb]
    norm_num only [List.prod_cons, List.prod_nil, mul_one, matrixScale, matrixMulScalarLeft, matrixAdd, Matrix.add_apply, Pi.add_apply]
    ring
  obtain ⟨bit, hbit⟩ := hash_chi_shared (([parallel_sequential_generatedRoot_79_706.w_4993_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_4997_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5001_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5005_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5009_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5013_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5017_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5021_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5025_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5029_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5033_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5048_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5052_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5056_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5060_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5064_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5068_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5072_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5076_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5080_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5084_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5088_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5105_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5109_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5113_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5117_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5121_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5125_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5129_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5133_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5137_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5141_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5145_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (parallel_sequential_generatedRoot_79_706.w_6580_0 c 0 0) hA hB hC
  have hraw := he.trans hbit
  obtain ⟨result, hr⟩ := hash_round_constant (parallel_sequential_generatedRoot_79_706.w_6580_0 c 0 0) bit
    ((parallel_sequential_generatedRoot_79_706.w_6629_0 c).fdiv 8)
  refine ⟨result, ?_⟩
  simp only [parallel_sequential_generatedRoot_79_706.w_6630_0, multiplyMonomial]
  rw [hraw]
  convert hr using 1 <;>
    norm_num [parallel_sequential_generatedRoot_79_706.w_6629_0, MxxIR.selectInt, Int.fmod, Int.fdiv, Int.toNat]

end Stage_evaluate
