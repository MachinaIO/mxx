import LHHashChiBase

/-! Generated actual signed chi block. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
local notation "mxxNat8" => 904625697163682872125158399399175198226681342373069820760217620276403972497
/-- Actual chi block 3, conditional only on signs of its input hash state. -/
theorem hash_chi_3  {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness)
    (hs : ∀ i : Fin 1600,
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale mxxNat8 (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = -1) :
    ∃ bit : Bool, parallel_sequential_generatedRoot_79_706.w_6807_0 c 0 0 = (if bit then -2 else 2) * (parallel_sequential_generatedRoot_79_706.w_6753_0 c 0 0) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  have hs5698 : parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c360.h5697_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5698_0, ho] using hs i
  have hs5702 : parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c360.h5701_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5702_0, ho] using hs i
  have hs5706 : parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c360.h5705_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5706_0, ho] using hs i
  have hs5710 : parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c360.h5709_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5710_0, ho] using hs i
  have hs5714 : parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5713_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5714_0, ho] using hs i
  have hs5718 : parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5717_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5718_0, ho] using hs i
  have hs5722 : parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5721_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5722_0, ho] using hs i
  have hs5726 : parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5725_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5726_0, ho] using hs i
  have hs5730 : parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5729_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5730_0, ho] using hs i
  have hs5734 : parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5733_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5734_0, ho] using hs i
  have hs5738 : parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c361.h5737_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5738_0, ho] using hs i
  have hs5753 : parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5752_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5753_0, ho] using hs i
  have hs5757 : parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5756_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5757_0, ho] using hs i
  have hs5761 : parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5760_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5761_0, ho] using hs i
  have hs5765 : parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5764_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5765_0, ho] using hs i
  have hs5769 : parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5768_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5769_0, ho] using hs i
  have hs5773 : parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5772_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5773_0, ho] using hs i
  have hs5777 : parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5776_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5777_0, ho] using hs i
  have hs5781 : parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5780_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5781_0, ho] using hs i
  have hs5785 : parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5784_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5785_0, ho] using hs i
  have hs5789 : parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c364.h5788_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5789_0, ho] using hs i
  have hs5793 : parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c365.h5792_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5793_0, ho] using hs i
  have hs5810 : parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c367.h5809_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5810_0, ho] using hs i
  have hs5814 : parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c367.h5813_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5814_0, ho] using hs i
  have hs5818 : parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c367.h5817_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5818_0, ho] using hs i
  have hs5822 : parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c367.h5821_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5822_0, ho] using hs i
  have hs5826 : parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c367.h5825_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5826_0, ho] using hs i
  have hs5830 : parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c367.h5829_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5830_0, ho] using hs i
  have hs5834 : parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c368.h5833_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5834_0, ho] using hs i
  have hs5838 : parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c368.h5837_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5838_0, ho] using hs i
  have hs5842 : parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c368.h5841_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5842_0, ho] using hs i
  have hs5846 : parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c368.h5845_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5846_0, ho] using hs i
  have hs5850 : parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c368.h5849_0
    simpa only [parallel_sequential_generatedRoot_79_706.w_5850_0, ho] using hs i
  have hA : ([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5698
    apply hash_sign_mul hs5702
    apply hash_sign_mul hs5706
    apply hash_sign_mul hs5710
    apply hash_sign_mul hs5714
    apply hash_sign_mul hs5718
    apply hash_sign_mul hs5722
    apply hash_sign_mul hs5726
    apply hash_sign_mul hs5730
    apply hash_sign_mul hs5734
    exact hs5738
  have hB : ([parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5753
    apply hash_sign_mul hs5757
    apply hash_sign_mul hs5761
    apply hash_sign_mul hs5765
    apply hash_sign_mul hs5769
    apply hash_sign_mul hs5773
    apply hash_sign_mul hs5777
    apply hash_sign_mul hs5781
    apply hash_sign_mul hs5785
    apply hash_sign_mul hs5789
    exact hs5793
  have hC : ([parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = 1 ∨ ([parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0] : List (ExactPoly modulus_0 8)).prod = -1 := by
    simp only [List.prod_cons, List.prod_nil, mul_one]
    apply hash_sign_mul hs5810
    apply hash_sign_mul hs5814
    apply hash_sign_mul hs5818
    apply hash_sign_mul hs5822
    apply hash_sign_mul hs5826
    apply hash_sign_mul hs5830
    apply hash_sign_mul hs5834
    apply hash_sign_mul hs5838
    apply hash_sign_mul hs5842
    apply hash_sign_mul hs5846
    exact hs5850
  have he : parallel_sequential_generatedRoot_79_706.w_6805_0 c 0 0 =
      (([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod - ([parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod + ([parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0] : List (ExactPoly modulus_0 8)).prod * ([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) * (parallel_sequential_generatedRoot_79_706.w_6753_0 c 0 0) := by
    simp only [parallel_sequential_generatedRoot_79_706.w_6758_0, parallel_sequential_generatedRoot_79_706.w_6759_0, parallel_sequential_generatedRoot_79_706.w_6760_0, parallel_sequential_generatedRoot_79_706.w_6761_0, parallel_sequential_generatedRoot_79_706.w_6762_0, parallel_sequential_generatedRoot_79_706.w_6763_0, parallel_sequential_generatedRoot_79_706.w_6764_0, parallel_sequential_generatedRoot_79_706.w_6765_0, parallel_sequential_generatedRoot_79_706.w_6766_0, parallel_sequential_generatedRoot_79_706.w_6767_0, parallel_sequential_generatedRoot_79_706.w_6768_0, parallel_sequential_generatedRoot_79_706.w_6769_0, parallel_sequential_generatedRoot_79_706.w_6770_0, parallel_sequential_generatedRoot_79_706.w_6771_0, parallel_sequential_generatedRoot_79_706.w_6772_0, parallel_sequential_generatedRoot_79_706.w_6773_0, parallel_sequential_generatedRoot_79_706.w_6774_0, parallel_sequential_generatedRoot_79_706.w_6775_0, parallel_sequential_generatedRoot_79_706.w_6776_0, parallel_sequential_generatedRoot_79_706.w_6777_0, parallel_sequential_generatedRoot_79_706.w_6778_0, parallel_sequential_generatedRoot_79_706.w_6779_0, parallel_sequential_generatedRoot_79_706.w_6780_0, parallel_sequential_generatedRoot_79_706.w_6781_0, parallel_sequential_generatedRoot_79_706.w_6782_0, parallel_sequential_generatedRoot_79_706.w_6783_0, parallel_sequential_generatedRoot_79_706.w_6784_0, parallel_sequential_generatedRoot_79_706.w_6785_0, parallel_sequential_generatedRoot_79_706.w_6786_0, parallel_sequential_generatedRoot_79_706.w_6787_0, parallel_sequential_generatedRoot_79_706.w_6788_0, parallel_sequential_generatedRoot_79_706.w_6789_0, parallel_sequential_generatedRoot_79_706.w_6790_0, parallel_sequential_generatedRoot_79_706.w_6791_0, parallel_sequential_generatedRoot_79_706.w_6792_0, parallel_sequential_generatedRoot_79_706.w_6793_0, parallel_sequential_generatedRoot_79_706.w_6794_0, parallel_sequential_generatedRoot_79_706.w_6795_0, parallel_sequential_generatedRoot_79_706.w_6796_0, parallel_sequential_generatedRoot_79_706.w_6797_0, parallel_sequential_generatedRoot_79_706.w_6798_0, parallel_sequential_generatedRoot_79_706.w_6799_0, parallel_sequential_generatedRoot_79_706.w_6800_0, parallel_sequential_generatedRoot_79_706.w_6801_0, parallel_sequential_generatedRoot_79_706.w_6802_0, parallel_sequential_generatedRoot_79_706.w_6803_0, parallel_sequential_generatedRoot_79_706.w_6804_0, parallel_sequential_generatedRoot_79_706.w_6805_0, matrixMulScalarLeft, matrixAdd, matrixScale]
    simp only [parallel_sequential_generatedRoot_79_706.w_5698_0, parallel_sequential_generatedRoot_79_706.w_5702_0, parallel_sequential_generatedRoot_79_706.w_5706_0, parallel_sequential_generatedRoot_79_706.w_5710_0, parallel_sequential_generatedRoot_79_706.w_5714_0, parallel_sequential_generatedRoot_79_706.w_5718_0, parallel_sequential_generatedRoot_79_706.w_5722_0, parallel_sequential_generatedRoot_79_706.w_5726_0, parallel_sequential_generatedRoot_79_706.w_5730_0, parallel_sequential_generatedRoot_79_706.w_5734_0, parallel_sequential_generatedRoot_79_706.w_5738_0, parallel_sequential_generatedRoot_79_706.w_5753_0, parallel_sequential_generatedRoot_79_706.w_5757_0, parallel_sequential_generatedRoot_79_706.w_5761_0, parallel_sequential_generatedRoot_79_706.w_5765_0, parallel_sequential_generatedRoot_79_706.w_5769_0, parallel_sequential_generatedRoot_79_706.w_5773_0, parallel_sequential_generatedRoot_79_706.w_5777_0, parallel_sequential_generatedRoot_79_706.w_5781_0, parallel_sequential_generatedRoot_79_706.w_5785_0, parallel_sequential_generatedRoot_79_706.w_5789_0, parallel_sequential_generatedRoot_79_706.w_5793_0, parallel_sequential_generatedRoot_79_706.w_5810_0, parallel_sequential_generatedRoot_79_706.w_5814_0, parallel_sequential_generatedRoot_79_706.w_5818_0, parallel_sequential_generatedRoot_79_706.w_5822_0, parallel_sequential_generatedRoot_79_706.w_5826_0, parallel_sequential_generatedRoot_79_706.w_5830_0, parallel_sequential_generatedRoot_79_706.w_5834_0, parallel_sequential_generatedRoot_79_706.w_5838_0, parallel_sequential_generatedRoot_79_706.w_5842_0, parallel_sequential_generatedRoot_79_706.w_5846_0, parallel_sequential_generatedRoot_79_706.w_5850_0, parallel_sequential_generatedRoot_79_706.w_5866_0, parallel_sequential_generatedRoot_79_706.w_5870_0, parallel_sequential_generatedRoot_79_706.w_5874_0, parallel_sequential_generatedRoot_79_706.w_5878_0, parallel_sequential_generatedRoot_79_706.w_5882_0, parallel_sequential_generatedRoot_79_706.w_5886_0, parallel_sequential_generatedRoot_79_706.w_5890_0, parallel_sequential_generatedRoot_79_706.w_5894_0, parallel_sequential_generatedRoot_79_706.w_5898_0, parallel_sequential_generatedRoot_79_706.w_5902_0, parallel_sequential_generatedRoot_79_706.w_5906_0]
    rw [← hash_pair_3_0 cS hbS c hin hb, ← hash_pair_3_1 cS hbS c hin hb, ← hash_pair_3_2 cS hbS c hin hb, ← hash_pair_3_3 cS hbS c hin hb, ← hash_pair_3_4 cS hbS c hin hb, ← hash_pair_3_5 cS hbS c hin hb, ← hash_pair_3_6 cS hbS c hin hb, ← hash_pair_3_7 cS hbS c hin hb, ← hash_pair_3_8 cS hbS c hin hb, ← hash_pair_3_9 cS hbS c hin hb, ← hash_pair_3_10 cS hbS c hin hb]
    norm_num only [List.prod_cons, List.prod_nil, mul_one, matrixScale, matrixMulScalarLeft, matrixAdd, Matrix.add_apply, Pi.add_apply]
    ring
  obtain ⟨bit, hbit⟩ := hash_chi_shared (([parallel_sequential_generatedRoot_79_706.w_5698_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5702_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5706_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5710_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5714_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5718_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5722_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5726_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5730_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5734_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5738_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5753_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5757_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5761_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5765_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5769_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5773_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5777_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5781_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5785_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5789_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5793_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (([parallel_sequential_generatedRoot_79_706.w_5810_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5814_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5818_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5822_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5826_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5830_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5834_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5838_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5842_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5846_0 c 0 0, parallel_sequential_generatedRoot_79_706.w_5850_0 c 0 0] : List (ExactPoly modulus_0 8)).prod) (parallel_sequential_generatedRoot_79_706.w_6753_0 c 0 0) hA hB hC
  have hraw := he.trans hbit
  obtain ⟨result, hr⟩ := hash_round_constant (parallel_sequential_generatedRoot_79_706.w_6753_0 c 0 0) bit
    ((parallel_sequential_generatedRoot_79_706.w_6806_0 c).fdiv 8)
  refine ⟨result, ?_⟩
  simp only [parallel_sequential_generatedRoot_79_706.w_6807_0, multiplyMonomial]
  rw [hraw]
  convert hr using 1 <;>
    norm_num [parallel_sequential_generatedRoot_79_706.w_6806_0, MxxIR.selectInt, Int.fmod, Int.fdiv, Int.toNat]

end Stage_evaluate
