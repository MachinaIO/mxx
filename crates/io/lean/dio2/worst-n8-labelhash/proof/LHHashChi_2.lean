import LHHashChiBase

/-! Generated actual signed chi block. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
local notation "mxxNat8" => 904625697163682872125158399399175198226681342373069820760217620276403972497
/-- Actual chi block 2, conditional only on signs of its input hash state. -/
theorem hash_chi_2  {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness)
    (hs : ∀ i : Fin 1600,
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = -1) :
    ∃ bit : Bool, parallel_sequential_generatedRoot_79_706.w_6748_0 c 0 0 = (if bit then -2 else 2) * (parallel_sequential_generatedRoot_79_706.w_6694_0 c 0 0) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs5463 : parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c346.h5462_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5463_0, ho] using hs i
  have hs5467 : parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c346.h5466_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5467_0, ho] using hs i
  have hs5471 : parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c346.h5470_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5471_0, ho] using hs i
  have hs5475 : parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c346.h5474_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5475_0, ho] using hs i
  have hs5479 : parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c346.h5478_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5479_0, ho] using hs i
  have hs5483 : parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c347.h5482_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5483_0, ho] using hs i
  have hs5487 : parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c347.h5486_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5487_0, ho] using hs i
  have hs5491 : parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c347.h5490_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5491_0, ho] using hs i
  have hs5495 : parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c347.h5494_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5495_0, ho] using hs i
  have hs5499 : parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c347.h5498_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5499_0, ho] using hs i
  have hs5503 : parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c347.h5502_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5503_0, ho] using hs i
  have hs5518 : parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5517_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5518_0, ho] using hs i
  have hs5522 : parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5521_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5522_0, ho] using hs i
  have hs5526 : parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5525_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5526_0, ho] using hs i
  have hs5530 : parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5529_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5530_0, ho] using hs i
  have hs5534 : parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5533_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5534_0, ho] using hs i
  have hs5538 : parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5537_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5538_0, ho] using hs i
  have hs5542 : parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5541_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5542_0, ho] using hs i
  have hs5546 : parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5545_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5546_0, ho] using hs i
  have hs5550 : parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5549_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5550_0, ho] using hs i
  have hs5554 : parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5553_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5554_0, ho] using hs i
  have hs5558 : parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c350.h5557_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5558_0, ho] using hs i
  have hs5575 : parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c353.h5574_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5575_0, ho] using hs i
  have hs5579 : parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c353.h5578_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5579_0, ho] using hs i
  have hs5583 : parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c353.h5582_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5583_0, ho] using hs i
  have hs5587 : parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c353.h5586_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5587_0, ho] using hs i
  have hs5591 : parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c353.h5590_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5591_0, ho] using hs i
  have hs5595 : parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c353.h5594_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5595_0, ho] using hs i
  have hs5599 : parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c354.h5598_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5599_0, ho] using hs i
  have hs5603 : parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c354.h5602_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5603_0, ho] using hs i
  have hs5607 : parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c354.h5606_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5607_0, ho] using hs i
  have hs5611 : parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c354.h5610_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5611_0, ho] using hs i
  have hs5615 : parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c354.h5614_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5615_0, ho] using hs i
  have hA : ([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5463
    apply hash_sign_mul hs5467
    apply hash_sign_mul hs5471
    apply hash_sign_mul hs5475
    apply hash_sign_mul hs5479
    apply hash_sign_mul hs5483
    apply hash_sign_mul hs5487
    apply hash_sign_mul hs5491
    apply hash_sign_mul hs5495
    apply hash_sign_mul hs5499
    exact hs5503
  have hB : ([parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5518
    apply hash_sign_mul hs5522
    apply hash_sign_mul hs5526
    apply hash_sign_mul hs5530
    apply hash_sign_mul hs5534
    apply hash_sign_mul hs5538
    apply hash_sign_mul hs5542
    apply hash_sign_mul hs5546
    apply hash_sign_mul hs5550
    apply hash_sign_mul hs5554
    exact hs5558
  have hC : ([parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5575
    apply hash_sign_mul hs5579
    apply hash_sign_mul hs5583
    apply hash_sign_mul hs5587
    apply hash_sign_mul hs5591
    apply hash_sign_mul hs5595
    apply hash_sign_mul hs5599
    apply hash_sign_mul hs5603
    apply hash_sign_mul hs5607
    apply hash_sign_mul hs5611
    exact hs5615
  have he : parallel_sequential_generatedRoot_79_706.w_6746_0 c 0 0 =
      (([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod - ([parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) * (parallel_sequential_generatedRoot_79_706.w_6694_0 c 0 0) := by
    simp only [parallel_sequential_generatedRoot_79_706.w_6699_0, parallel_sequential_generatedRoot_79_706.w_6700_0, parallel_sequential_generatedRoot_79_706.w_6701_0, parallel_sequential_generatedRoot_79_706.w_6702_0, parallel_sequential_generatedRoot_79_706.w_6703_0, parallel_sequential_generatedRoot_79_706.w_6704_0, parallel_sequential_generatedRoot_79_706.w_6705_0, parallel_sequential_generatedRoot_79_706.w_6706_0, parallel_sequential_generatedRoot_79_706.w_6707_0, parallel_sequential_generatedRoot_79_706.w_6708_0, parallel_sequential_generatedRoot_79_706.w_6709_0, parallel_sequential_generatedRoot_79_706.w_6710_0, parallel_sequential_generatedRoot_79_706.w_6711_0, parallel_sequential_generatedRoot_79_706.w_6712_0, parallel_sequential_generatedRoot_79_706.w_6713_0, parallel_sequential_generatedRoot_79_706.w_6714_0, parallel_sequential_generatedRoot_79_706.w_6715_0, parallel_sequential_generatedRoot_79_706.w_6716_0, parallel_sequential_generatedRoot_79_706.w_6717_0, parallel_sequential_generatedRoot_79_706.w_6718_0, parallel_sequential_generatedRoot_79_706.w_6719_0, parallel_sequential_generatedRoot_79_706.w_6720_0, parallel_sequential_generatedRoot_79_706.w_6721_0, parallel_sequential_generatedRoot_79_706.w_6722_0, parallel_sequential_generatedRoot_79_706.w_6723_0, parallel_sequential_generatedRoot_79_706.w_6724_0, parallel_sequential_generatedRoot_79_706.w_6725_0, parallel_sequential_generatedRoot_79_706.w_6726_0, parallel_sequential_generatedRoot_79_706.w_6727_0, parallel_sequential_generatedRoot_79_706.w_6728_0, parallel_sequential_generatedRoot_79_706.w_6729_0, parallel_sequential_generatedRoot_79_706.w_6730_0, parallel_sequential_generatedRoot_79_706.w_6731_0, parallel_sequential_generatedRoot_79_706.w_6732_0, parallel_sequential_generatedRoot_79_706.w_6733_0, parallel_sequential_generatedRoot_79_706.w_6734_0, parallel_sequential_generatedRoot_79_706.w_6735_0, parallel_sequential_generatedRoot_79_706.w_6736_0, parallel_sequential_generatedRoot_79_706.w_6737_0, parallel_sequential_generatedRoot_79_706.w_6738_0, parallel_sequential_generatedRoot_79_706.w_6739_0, parallel_sequential_generatedRoot_79_706.w_6740_0, parallel_sequential_generatedRoot_79_706.w_6741_0, parallel_sequential_generatedRoot_79_706.w_6742_0, parallel_sequential_generatedRoot_79_706.w_6743_0, parallel_sequential_generatedRoot_79_706.w_6744_0, parallel_sequential_generatedRoot_79_706.w_6745_0, parallel_sequential_generatedRoot_79_706.w_6746_0, matrixMulScalarLeft, matrixAdd, matrixScale]
    simp only [parallel_sequential_generatedRoot_79_706.w_5463_0, parallel_sequential_generatedRoot_79_706.w_5467_0, parallel_sequential_generatedRoot_79_706.w_5471_0, parallel_sequential_generatedRoot_79_706.w_5475_0, parallel_sequential_generatedRoot_79_706.w_5479_0, parallel_sequential_generatedRoot_79_706.w_5483_0, parallel_sequential_generatedRoot_79_706.w_5487_0, parallel_sequential_generatedRoot_79_706.w_5491_0, parallel_sequential_generatedRoot_79_706.w_5495_0, parallel_sequential_generatedRoot_79_706.w_5499_0, parallel_sequential_generatedRoot_79_706.w_5503_0, parallel_sequential_generatedRoot_79_706.w_5518_0, parallel_sequential_generatedRoot_79_706.w_5522_0, parallel_sequential_generatedRoot_79_706.w_5526_0, parallel_sequential_generatedRoot_79_706.w_5530_0, parallel_sequential_generatedRoot_79_706.w_5534_0, parallel_sequential_generatedRoot_79_706.w_5538_0, parallel_sequential_generatedRoot_79_706.w_5542_0, parallel_sequential_generatedRoot_79_706.w_5546_0, parallel_sequential_generatedRoot_79_706.w_5550_0, parallel_sequential_generatedRoot_79_706.w_5554_0, parallel_sequential_generatedRoot_79_706.w_5558_0, parallel_sequential_generatedRoot_79_706.w_5575_0, parallel_sequential_generatedRoot_79_706.w_5579_0, parallel_sequential_generatedRoot_79_706.w_5583_0, parallel_sequential_generatedRoot_79_706.w_5587_0, parallel_sequential_generatedRoot_79_706.w_5591_0, parallel_sequential_generatedRoot_79_706.w_5595_0, parallel_sequential_generatedRoot_79_706.w_5599_0, parallel_sequential_generatedRoot_79_706.w_5603_0, parallel_sequential_generatedRoot_79_706.w_5607_0, parallel_sequential_generatedRoot_79_706.w_5611_0, parallel_sequential_generatedRoot_79_706.w_5615_0, parallel_sequential_generatedRoot_79_706.w_5631_0, parallel_sequential_generatedRoot_79_706.w_5635_0, parallel_sequential_generatedRoot_79_706.w_5639_0, parallel_sequential_generatedRoot_79_706.w_5643_0, parallel_sequential_generatedRoot_79_706.w_5647_0, parallel_sequential_generatedRoot_79_706.w_5651_0, parallel_sequential_generatedRoot_79_706.w_5655_0, parallel_sequential_generatedRoot_79_706.w_5659_0, parallel_sequential_generatedRoot_79_706.w_5663_0, parallel_sequential_generatedRoot_79_706.w_5667_0, parallel_sequential_generatedRoot_79_706.w_5671_0]
    rw [← hash_pair_2_0 cS hbS c hin hb, ← hash_pair_2_1 cS hbS c hin hb, ← hash_pair_2_2 cS hbS c hin hb, ← hash_pair_2_3 cS hbS c hin hb, ← hash_pair_2_4 cS hbS c hin hb, ← hash_pair_2_5 cS hbS c hin hb, ← hash_pair_2_6 cS hbS c hin hb, ← hash_pair_2_7 cS hbS c hin hb, ← hash_pair_2_8 cS hbS c hin hb, ← hash_pair_2_9 cS hbS c hin hb, ← hash_pair_2_10 cS hbS c hin hb]
    norm_num only [List.prod_cons, List.prod_nil, mul_one, matrixScale, matrixMulScalarLeft, matrixAdd, Matrix.add_apply, Pi.add_apply]
    ring
  obtain ⟨bit, hbit⟩ := hash_chi_shared (([parallel_sequential_generatedRoot_79_706.w_5463_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5467_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5471_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5475_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5479_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5483_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5487_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5491_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5495_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5499_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5503_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5518_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5522_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5526_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5530_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5534_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5538_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5542_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5546_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5550_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5554_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5558_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5575_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5579_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5583_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5587_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5591_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5595_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5599_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5603_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5607_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5611_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5615_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (parallel_sequential_generatedRoot_79_706.w_6694_0 c 0 0) hA hB hC
  have hraw := he.trans hbit
  obtain ⟨result, hr⟩ := hash_round_constant (parallel_sequential_generatedRoot_79_706.w_6694_0 c 0 0) bit
    ((parallel_sequential_generatedRoot_79_706.w_6747_0 c).fdiv 8)
  refine ⟨result, ?_⟩
  simp only [parallel_sequential_generatedRoot_79_706.w_6748_0, multiplyMonomial]
  rw [hraw]
  convert hr using 1 <;>
    norm_num [parallel_sequential_generatedRoot_79_706.w_6747_0, MxxIR.selectInt, Int.fmod, Int.fdiv, Int.toNat]

end Stage_evaluate
