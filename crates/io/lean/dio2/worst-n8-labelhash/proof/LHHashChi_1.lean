import LHHashChiBase

/-! Generated actual signed chi block. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
local notation "mxxNat8" => 904625697163682872125158399399175198226681342373069820760217620276403972497
/-- Actual chi block 1, conditional only on signs of its input hash state. -/
theorem hash_chi_1  {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness)
    (hs : ∀ i : Fin 1600,
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = -1) :
    ∃ bit : Bool, parallel_sequential_generatedRoot_79_706.w_6689_0 c 0 0 = (if bit then -2 else 2) * (parallel_sequential_generatedRoot_79_706.w_6635_0 c 0 0) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs5228 : parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c332.h5227_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5228_0, ho] using hs i
  have hs5232 : parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c332.h5231_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5232_0, ho] using hs i
  have hs5236 : parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c332.h5235_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5236_0, ho] using hs i
  have hs5240 : parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c332.h5239_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5240_0, ho] using hs i
  have hs5244 : parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c332.h5243_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5244_0, ho] using hs i
  have hs5248 : parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c333.h5247_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5248_0, ho] using hs i
  have hs5252 : parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c333.h5251_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5252_0, ho] using hs i
  have hs5256 : parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c333.h5255_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5256_0, ho] using hs i
  have hs5260 : parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c333.h5259_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5260_0, ho] using hs i
  have hs5264 : parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c333.h5263_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5264_0, ho] using hs i
  have hs5268 : parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c333.h5267_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5268_0, ho] using hs i
  have hs5283 : parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5282_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5283_0, ho] using hs i
  have hs5287 : parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5286_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5287_0, ho] using hs i
  have hs5291 : parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5290_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5291_0, ho] using hs i
  have hs5295 : parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5294_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5295_0, ho] using hs i
  have hs5299 : parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5298_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5299_0, ho] using hs i
  have hs5303 : parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5302_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5303_0, ho] using hs i
  have hs5307 : parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5306_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5307_0, ho] using hs i
  have hs5311 : parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5310_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5311_0, ho] using hs i
  have hs5315 : parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5314_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5315_0, ho] using hs i
  have hs5319 : parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5318_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5319_0, ho] using hs i
  have hs5323 : parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c336.h5322_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5323_0, ho] using hs i
  have hs5340 : parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c339.h5339_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5340_0, ho] using hs i
  have hs5344 : parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c339.h5343_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5344_0, ho] using hs i
  have hs5348 : parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c339.h5347_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5348_0, ho] using hs i
  have hs5352 : parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c339.h5351_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5352_0, ho] using hs i
  have hs5356 : parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c339.h5355_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5356_0, ho] using hs i
  have hs5360 : parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c339.h5359_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5360_0, ho] using hs i
  have hs5364 : parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c340.h5363_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5364_0, ho] using hs i
  have hs5368 : parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c340.h5367_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5368_0, ho] using hs i
  have hs5372 : parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c340.h5371_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5372_0, ho] using hs i
  have hs5376 : parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c340.h5375_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5376_0, ho] using hs i
  have hs5380 : parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c340.h5379_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5380_0, ho] using hs i
  have hA : ([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5228
    apply hash_sign_mul hs5232
    apply hash_sign_mul hs5236
    apply hash_sign_mul hs5240
    apply hash_sign_mul hs5244
    apply hash_sign_mul hs5248
    apply hash_sign_mul hs5252
    apply hash_sign_mul hs5256
    apply hash_sign_mul hs5260
    apply hash_sign_mul hs5264
    exact hs5268
  have hB : ([parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5283
    apply hash_sign_mul hs5287
    apply hash_sign_mul hs5291
    apply hash_sign_mul hs5295
    apply hash_sign_mul hs5299
    apply hash_sign_mul hs5303
    apply hash_sign_mul hs5307
    apply hash_sign_mul hs5311
    apply hash_sign_mul hs5315
    apply hash_sign_mul hs5319
    exact hs5323
  have hC : ([parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5340
    apply hash_sign_mul hs5344
    apply hash_sign_mul hs5348
    apply hash_sign_mul hs5352
    apply hash_sign_mul hs5356
    apply hash_sign_mul hs5360
    apply hash_sign_mul hs5364
    apply hash_sign_mul hs5368
    apply hash_sign_mul hs5372
    apply hash_sign_mul hs5376
    exact hs5380
  have he : parallel_sequential_generatedRoot_79_706.w_6687_0 c 0 0 =
      (([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod - ([parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) * (parallel_sequential_generatedRoot_79_706.w_6635_0 c 0 0) := by
    simp only [parallel_sequential_generatedRoot_79_706.w_6640_0, parallel_sequential_generatedRoot_79_706.w_6641_0, parallel_sequential_generatedRoot_79_706.w_6642_0, parallel_sequential_generatedRoot_79_706.w_6643_0, parallel_sequential_generatedRoot_79_706.w_6644_0, parallel_sequential_generatedRoot_79_706.w_6645_0, parallel_sequential_generatedRoot_79_706.w_6646_0, parallel_sequential_generatedRoot_79_706.w_6647_0, parallel_sequential_generatedRoot_79_706.w_6648_0, parallel_sequential_generatedRoot_79_706.w_6649_0, parallel_sequential_generatedRoot_79_706.w_6650_0, parallel_sequential_generatedRoot_79_706.w_6651_0, parallel_sequential_generatedRoot_79_706.w_6652_0, parallel_sequential_generatedRoot_79_706.w_6653_0, parallel_sequential_generatedRoot_79_706.w_6654_0, parallel_sequential_generatedRoot_79_706.w_6655_0, parallel_sequential_generatedRoot_79_706.w_6656_0, parallel_sequential_generatedRoot_79_706.w_6657_0, parallel_sequential_generatedRoot_79_706.w_6658_0, parallel_sequential_generatedRoot_79_706.w_6659_0, parallel_sequential_generatedRoot_79_706.w_6660_0, parallel_sequential_generatedRoot_79_706.w_6661_0, parallel_sequential_generatedRoot_79_706.w_6662_0, parallel_sequential_generatedRoot_79_706.w_6663_0, parallel_sequential_generatedRoot_79_706.w_6664_0, parallel_sequential_generatedRoot_79_706.w_6665_0, parallel_sequential_generatedRoot_79_706.w_6666_0, parallel_sequential_generatedRoot_79_706.w_6667_0, parallel_sequential_generatedRoot_79_706.w_6668_0, parallel_sequential_generatedRoot_79_706.w_6669_0, parallel_sequential_generatedRoot_79_706.w_6670_0, parallel_sequential_generatedRoot_79_706.w_6671_0, parallel_sequential_generatedRoot_79_706.w_6672_0, parallel_sequential_generatedRoot_79_706.w_6673_0, parallel_sequential_generatedRoot_79_706.w_6674_0, parallel_sequential_generatedRoot_79_706.w_6675_0, parallel_sequential_generatedRoot_79_706.w_6676_0, parallel_sequential_generatedRoot_79_706.w_6677_0, parallel_sequential_generatedRoot_79_706.w_6678_0, parallel_sequential_generatedRoot_79_706.w_6679_0, parallel_sequential_generatedRoot_79_706.w_6680_0, parallel_sequential_generatedRoot_79_706.w_6681_0, parallel_sequential_generatedRoot_79_706.w_6682_0, parallel_sequential_generatedRoot_79_706.w_6683_0, parallel_sequential_generatedRoot_79_706.w_6684_0, parallel_sequential_generatedRoot_79_706.w_6685_0, parallel_sequential_generatedRoot_79_706.w_6686_0, parallel_sequential_generatedRoot_79_706.w_6687_0, matrixMulScalarLeft, matrixAdd, matrixScale]
    simp only [parallel_sequential_generatedRoot_79_706.w_5228_0, parallel_sequential_generatedRoot_79_706.w_5232_0, parallel_sequential_generatedRoot_79_706.w_5236_0, parallel_sequential_generatedRoot_79_706.w_5240_0, parallel_sequential_generatedRoot_79_706.w_5244_0, parallel_sequential_generatedRoot_79_706.w_5248_0, parallel_sequential_generatedRoot_79_706.w_5252_0, parallel_sequential_generatedRoot_79_706.w_5256_0, parallel_sequential_generatedRoot_79_706.w_5260_0, parallel_sequential_generatedRoot_79_706.w_5264_0, parallel_sequential_generatedRoot_79_706.w_5268_0, parallel_sequential_generatedRoot_79_706.w_5283_0, parallel_sequential_generatedRoot_79_706.w_5287_0, parallel_sequential_generatedRoot_79_706.w_5291_0, parallel_sequential_generatedRoot_79_706.w_5295_0, parallel_sequential_generatedRoot_79_706.w_5299_0, parallel_sequential_generatedRoot_79_706.w_5303_0, parallel_sequential_generatedRoot_79_706.w_5307_0, parallel_sequential_generatedRoot_79_706.w_5311_0, parallel_sequential_generatedRoot_79_706.w_5315_0, parallel_sequential_generatedRoot_79_706.w_5319_0, parallel_sequential_generatedRoot_79_706.w_5323_0, parallel_sequential_generatedRoot_79_706.w_5340_0, parallel_sequential_generatedRoot_79_706.w_5344_0, parallel_sequential_generatedRoot_79_706.w_5348_0, parallel_sequential_generatedRoot_79_706.w_5352_0, parallel_sequential_generatedRoot_79_706.w_5356_0, parallel_sequential_generatedRoot_79_706.w_5360_0, parallel_sequential_generatedRoot_79_706.w_5364_0, parallel_sequential_generatedRoot_79_706.w_5368_0, parallel_sequential_generatedRoot_79_706.w_5372_0, parallel_sequential_generatedRoot_79_706.w_5376_0, parallel_sequential_generatedRoot_79_706.w_5380_0, parallel_sequential_generatedRoot_79_706.w_5396_0, parallel_sequential_generatedRoot_79_706.w_5400_0, parallel_sequential_generatedRoot_79_706.w_5404_0, parallel_sequential_generatedRoot_79_706.w_5408_0, parallel_sequential_generatedRoot_79_706.w_5412_0, parallel_sequential_generatedRoot_79_706.w_5416_0, parallel_sequential_generatedRoot_79_706.w_5420_0, parallel_sequential_generatedRoot_79_706.w_5424_0, parallel_sequential_generatedRoot_79_706.w_5428_0, parallel_sequential_generatedRoot_79_706.w_5432_0, parallel_sequential_generatedRoot_79_706.w_5436_0]
    rw [← hash_pair_1_0 cS hbS c hin hb, ← hash_pair_1_1 cS hbS c hin hb, ← hash_pair_1_2 cS hbS c hin hb, ← hash_pair_1_3 cS hbS c hin hb, ← hash_pair_1_4 cS hbS c hin hb, ← hash_pair_1_5 cS hbS c hin hb, ← hash_pair_1_6 cS hbS c hin hb, ← hash_pair_1_7 cS hbS c hin hb, ← hash_pair_1_8 cS hbS c hin hb, ← hash_pair_1_9 cS hbS c hin hb, ← hash_pair_1_10 cS hbS c hin hb]
    norm_num only [List.prod_cons, List.prod_nil, mul_one, matrixScale, matrixMulScalarLeft, matrixAdd, Matrix.add_apply, Pi.add_apply]
    ring
  obtain ⟨bit, hbit⟩ := hash_chi_shared (([parallel_sequential_generatedRoot_79_706.w_5228_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5232_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5236_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5240_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5244_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5248_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5252_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5256_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5260_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5264_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5268_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5283_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5287_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5291_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5295_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5299_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5303_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5307_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5311_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5315_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5319_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5323_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5340_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5344_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5348_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5352_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5356_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5360_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5364_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5368_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5372_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5376_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5380_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (parallel_sequential_generatedRoot_79_706.w_6635_0 c 0 0) hA hB hC
  have hraw := he.trans hbit
  obtain ⟨result, hr⟩ := hash_round_constant (parallel_sequential_generatedRoot_79_706.w_6635_0 c 0 0) bit
    ((parallel_sequential_generatedRoot_79_706.w_6688_0 c).fdiv 8)
  refine ⟨result, ?_⟩
  simp only [parallel_sequential_generatedRoot_79_706.w_6689_0, multiplyMonomial]
  rw [hraw]
  convert hr using 1 <;>
    norm_num [parallel_sequential_generatedRoot_79_706.w_6688_0, MxxIR.selectInt, Int.fmod, Int.fdiv, Int.toNat]

end Stage_evaluate
