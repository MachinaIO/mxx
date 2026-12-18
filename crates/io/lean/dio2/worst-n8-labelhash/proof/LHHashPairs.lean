import LHHashIndices

/-! Generated actual duplicated parity reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- The two actual chi parity paths share read 0 in block 0. -/
theorem hash_pair_0_0 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5104_0 c = parallel_sequential_generatedRoot_79_706.w_5160_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_675_0 c = parallel_sequential_generatedRoot_79_706.w_959_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_675_0, parallel_sequential_generatedRoot_79_706.w_959_0, hin, hashInputs706]
    rw [hash_index_560 cS hbS, hash_index_571 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5104_0).trans
    (hi ▸ (familyGetDynamic_at F.c328.h5160_0).symm)

/-- The two actual chi parity paths share read 1 in block 0. -/
theorem hash_pair_0_1 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5108_0 c = parallel_sequential_generatedRoot_79_706.w_5164_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_673_0 c = parallel_sequential_generatedRoot_79_706.w_957_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_673_0, parallel_sequential_generatedRoot_79_706.w_957_0, hin, hashInputs706]
    rw [hash_index_559 cS hbS, hash_index_570 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5108_0).trans
    (hi ▸ (familyGetDynamic_at F.c328.h5164_0).symm)

/-- The two actual chi parity paths share read 2 in block 0. -/
theorem hash_pair_0_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5112_0 c = parallel_sequential_generatedRoot_79_706.w_5168_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_671_0 c = parallel_sequential_generatedRoot_79_706.w_955_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_671_0, parallel_sequential_generatedRoot_79_706.w_955_0, hin, hashInputs706]
    rw [hash_index_558 cS hbS, hash_index_569 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5112_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5168_0).symm)

/-- The two actual chi parity paths share read 3 in block 0. -/
theorem hash_pair_0_3 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5116_0 c = parallel_sequential_generatedRoot_79_706.w_5172_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_669_0 c = parallel_sequential_generatedRoot_79_706.w_953_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_669_0, parallel_sequential_generatedRoot_79_706.w_953_0, hin, hashInputs706]
    rw [hash_index_557 cS hbS, hash_index_568 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5116_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5172_0).symm)

/-- The two actual chi parity paths share read 4 in block 0. -/
theorem hash_pair_0_4 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5120_0 c = parallel_sequential_generatedRoot_79_706.w_5176_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_667_0 c = parallel_sequential_generatedRoot_79_706.w_951_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_667_0, parallel_sequential_generatedRoot_79_706.w_951_0, hin, hashInputs706]
    rw [hash_index_556 cS hbS, hash_index_567 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5120_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5176_0).symm)

/-- The two actual chi parity paths share read 5 in block 0. -/
theorem hash_pair_0_5 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5124_0 c = parallel_sequential_generatedRoot_79_706.w_5180_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_665_0 c = parallel_sequential_generatedRoot_79_706.w_949_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_665_0, parallel_sequential_generatedRoot_79_706.w_949_0, hin, hashInputs706]
    rw [hash_index_555 cS hbS, hash_index_566 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5124_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5180_0).symm)

/-- The two actual chi parity paths share read 6 in block 0. -/
theorem hash_pair_0_6 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5128_0 c = parallel_sequential_generatedRoot_79_706.w_5184_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_663_0 c = parallel_sequential_generatedRoot_79_706.w_947_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_663_0, parallel_sequential_generatedRoot_79_706.w_947_0, hin, hashInputs706]
    rw [hash_index_554 cS hbS, hash_index_565 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c325.h5128_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5184_0).symm)

/-- The two actual chi parity paths share read 7 in block 0. -/
theorem hash_pair_0_7 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5132_0 c = parallel_sequential_generatedRoot_79_706.w_5188_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_661_0 c = parallel_sequential_generatedRoot_79_706.w_945_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_661_0, parallel_sequential_generatedRoot_79_706.w_945_0, hin, hashInputs706]
    rw [hash_index_553 cS hbS, hash_index_564 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c326.h5132_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5188_0).symm)

/-- The two actual chi parity paths share read 8 in block 0. -/
theorem hash_pair_0_8 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5136_0 c = parallel_sequential_generatedRoot_79_706.w_5192_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_659_0 c = parallel_sequential_generatedRoot_79_706.w_943_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_659_0, parallel_sequential_generatedRoot_79_706.w_943_0, hin, hashInputs706]
    rw [hash_index_552 cS hbS, hash_index_563 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c326.h5136_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5192_0).symm)

/-- The two actual chi parity paths share read 9 in block 0. -/
theorem hash_pair_0_9 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5140_0 c = parallel_sequential_generatedRoot_79_706.w_5196_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_657_0 c = parallel_sequential_generatedRoot_79_706.w_941_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_657_0, parallel_sequential_generatedRoot_79_706.w_941_0, hin, hashInputs706]
    rw [hash_index_551 cS hbS, hash_index_562 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c326.h5140_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5196_0).symm)

/-- The two actual chi parity paths share read 10 in block 0. -/
theorem hash_pair_0_10 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5144_0 c = parallel_sequential_generatedRoot_79_706.w_5200_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_655_0 c = parallel_sequential_generatedRoot_79_706.w_939_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_655_0, parallel_sequential_generatedRoot_79_706.w_939_0, hin, hashInputs706]
    rw [hash_index_550 cS hbS, hash_index_561 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c326.h5144_0).trans
    (hi ▸ (familyGetDynamic_at F.c329.h5200_0).symm)

/-- The two actual chi parity paths share read 0 in block 1. -/
theorem hash_pair_1_0 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5339_0 c = parallel_sequential_generatedRoot_79_706.w_5395_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1903_0 c = parallel_sequential_generatedRoot_79_706.w_2187_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1903_0, parallel_sequential_generatedRoot_79_706.w_2187_0, hin, hashInputs706]
    rw [hash_index_604 cS hbS, hash_index_615 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c339.h5339_0).trans
    (hi ▸ (familyGetDynamic_at F.c342.h5395_0).symm)

/-- The two actual chi parity paths share read 1 in block 1. -/
theorem hash_pair_1_1 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5343_0 c = parallel_sequential_generatedRoot_79_706.w_5399_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1901_0 c = parallel_sequential_generatedRoot_79_706.w_2185_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1901_0, parallel_sequential_generatedRoot_79_706.w_2185_0, hin, hashInputs706]
    rw [hash_index_603 cS hbS, hash_index_614 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c339.h5343_0).trans
    (hi ▸ (familyGetDynamic_at F.c342.h5399_0).symm)

/-- The two actual chi parity paths share read 2 in block 1. -/
theorem hash_pair_1_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5347_0 c = parallel_sequential_generatedRoot_79_706.w_5403_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1899_0 c = parallel_sequential_generatedRoot_79_706.w_2183_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1899_0, parallel_sequential_generatedRoot_79_706.w_2183_0, hin, hashInputs706]
    rw [hash_index_602 cS hbS, hash_index_613 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c339.h5347_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5403_0).symm)

/-- The two actual chi parity paths share read 3 in block 1. -/
theorem hash_pair_1_3 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5351_0 c = parallel_sequential_generatedRoot_79_706.w_5407_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1897_0 c = parallel_sequential_generatedRoot_79_706.w_2181_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1897_0, parallel_sequential_generatedRoot_79_706.w_2181_0, hin, hashInputs706]
    rw [hash_index_601 cS hbS, hash_index_612 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c339.h5351_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5407_0).symm)

/-- The two actual chi parity paths share read 4 in block 1. -/
theorem hash_pair_1_4 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5355_0 c = parallel_sequential_generatedRoot_79_706.w_5411_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1895_0 c = parallel_sequential_generatedRoot_79_706.w_2179_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1895_0, parallel_sequential_generatedRoot_79_706.w_2179_0, hin, hashInputs706]
    rw [hash_index_600 cS hbS, hash_index_611 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c339.h5355_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5411_0).symm)

/-- The two actual chi parity paths share read 5 in block 1. -/
theorem hash_pair_1_5 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5359_0 c = parallel_sequential_generatedRoot_79_706.w_5415_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1893_0 c = parallel_sequential_generatedRoot_79_706.w_2177_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1893_0, parallel_sequential_generatedRoot_79_706.w_2177_0, hin, hashInputs706]
    rw [hash_index_599 cS hbS, hash_index_610 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c339.h5359_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5415_0).symm)

/-- The two actual chi parity paths share read 6 in block 1. -/
theorem hash_pair_1_6 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5363_0 c = parallel_sequential_generatedRoot_79_706.w_5419_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1891_0 c = parallel_sequential_generatedRoot_79_706.w_2175_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1891_0, parallel_sequential_generatedRoot_79_706.w_2175_0, hin, hashInputs706]
    rw [hash_index_598 cS hbS, hash_index_609 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c340.h5363_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5419_0).symm)

/-- The two actual chi parity paths share read 7 in block 1. -/
theorem hash_pair_1_7 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5367_0 c = parallel_sequential_generatedRoot_79_706.w_5423_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1889_0 c = parallel_sequential_generatedRoot_79_706.w_2173_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1889_0, parallel_sequential_generatedRoot_79_706.w_2173_0, hin, hashInputs706]
    rw [hash_index_597 cS hbS, hash_index_608 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c340.h5367_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5423_0).symm)

/-- The two actual chi parity paths share read 8 in block 1. -/
theorem hash_pair_1_8 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5371_0 c = parallel_sequential_generatedRoot_79_706.w_5427_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1887_0 c = parallel_sequential_generatedRoot_79_706.w_2171_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1887_0, parallel_sequential_generatedRoot_79_706.w_2171_0, hin, hashInputs706]
    rw [hash_index_596 cS hbS, hash_index_607 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c340.h5371_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5427_0).symm)

/-- The two actual chi parity paths share read 9 in block 1. -/
theorem hash_pair_1_9 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5375_0 c = parallel_sequential_generatedRoot_79_706.w_5431_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1885_0 c = parallel_sequential_generatedRoot_79_706.w_2169_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1885_0, parallel_sequential_generatedRoot_79_706.w_2169_0, hin, hashInputs706]
    rw [hash_index_595 cS hbS, hash_index_606 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c340.h5375_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5431_0).symm)

/-- The two actual chi parity paths share read 10 in block 1. -/
theorem hash_pair_1_10 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5379_0 c = parallel_sequential_generatedRoot_79_706.w_5435_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_1883_0 c = parallel_sequential_generatedRoot_79_706.w_2167_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_1883_0, parallel_sequential_generatedRoot_79_706.w_2167_0, hin, hashInputs706]
    rw [hash_index_594 cS hbS, hash_index_605 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c340.h5379_0).trans
    (hi ▸ (familyGetDynamic_at F.c343.h5435_0).symm)

/-- The two actual chi parity paths share read 0 in block 2. -/
theorem hash_pair_2_0 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5574_0 c = parallel_sequential_generatedRoot_79_706.w_5630_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3107_0 c = parallel_sequential_generatedRoot_79_706.w_3391_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3107_0, parallel_sequential_generatedRoot_79_706.w_3391_0, hin, hashInputs706]
    rw [hash_index_648 cS hbS, hash_index_659 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c353.h5574_0).trans
    (hi ▸ (familyGetDynamic_at F.c356.h5630_0).symm)

/-- The two actual chi parity paths share read 1 in block 2. -/
theorem hash_pair_2_1 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5578_0 c = parallel_sequential_generatedRoot_79_706.w_5634_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3105_0 c = parallel_sequential_generatedRoot_79_706.w_3389_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3105_0, parallel_sequential_generatedRoot_79_706.w_3389_0, hin, hashInputs706]
    rw [hash_index_647 cS hbS, hash_index_658 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c353.h5578_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5634_0).symm)

/-- The two actual chi parity paths share read 2 in block 2. -/
theorem hash_pair_2_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5582_0 c = parallel_sequential_generatedRoot_79_706.w_5638_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3103_0 c = parallel_sequential_generatedRoot_79_706.w_3387_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3103_0, parallel_sequential_generatedRoot_79_706.w_3387_0, hin, hashInputs706]
    rw [hash_index_646 cS hbS, hash_index_657 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c353.h5582_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5638_0).symm)

/-- The two actual chi parity paths share read 3 in block 2. -/
theorem hash_pair_2_3 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5586_0 c = parallel_sequential_generatedRoot_79_706.w_5642_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3101_0 c = parallel_sequential_generatedRoot_79_706.w_3385_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3101_0, parallel_sequential_generatedRoot_79_706.w_3385_0, hin, hashInputs706]
    rw [hash_index_645 cS hbS, hash_index_656 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c353.h5586_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5642_0).symm)

/-- The two actual chi parity paths share read 4 in block 2. -/
theorem hash_pair_2_4 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5590_0 c = parallel_sequential_generatedRoot_79_706.w_5646_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3099_0 c = parallel_sequential_generatedRoot_79_706.w_3383_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3099_0, parallel_sequential_generatedRoot_79_706.w_3383_0, hin, hashInputs706]
    rw [hash_index_644 cS hbS, hash_index_655 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c353.h5590_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5646_0).symm)

/-- The two actual chi parity paths share read 5 in block 2. -/
theorem hash_pair_2_5 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5594_0 c = parallel_sequential_generatedRoot_79_706.w_5650_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3097_0 c = parallel_sequential_generatedRoot_79_706.w_3381_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3097_0, parallel_sequential_generatedRoot_79_706.w_3381_0, hin, hashInputs706]
    rw [hash_index_643 cS hbS, hash_index_654 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c353.h5594_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5650_0).symm)

/-- The two actual chi parity paths share read 6 in block 2. -/
theorem hash_pair_2_6 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5598_0 c = parallel_sequential_generatedRoot_79_706.w_5654_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3095_0 c = parallel_sequential_generatedRoot_79_706.w_3379_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3095_0, parallel_sequential_generatedRoot_79_706.w_3379_0, hin, hashInputs706]
    rw [hash_index_642 cS hbS, hash_index_653 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c354.h5598_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5654_0).symm)

/-- The two actual chi parity paths share read 7 in block 2. -/
theorem hash_pair_2_7 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5602_0 c = parallel_sequential_generatedRoot_79_706.w_5658_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3093_0 c = parallel_sequential_generatedRoot_79_706.w_3377_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3093_0, parallel_sequential_generatedRoot_79_706.w_3377_0, hin, hashInputs706]
    rw [hash_index_641 cS hbS, hash_index_652 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c354.h5602_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5658_0).symm)

/-- The two actual chi parity paths share read 8 in block 2. -/
theorem hash_pair_2_8 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5606_0 c = parallel_sequential_generatedRoot_79_706.w_5662_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3091_0 c = parallel_sequential_generatedRoot_79_706.w_3375_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3091_0, parallel_sequential_generatedRoot_79_706.w_3375_0, hin, hashInputs706]
    rw [hash_index_640 cS hbS, hash_index_651 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c354.h5606_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5662_0).symm)

/-- The two actual chi parity paths share read 9 in block 2. -/
theorem hash_pair_2_9 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5610_0 c = parallel_sequential_generatedRoot_79_706.w_5666_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3089_0 c = parallel_sequential_generatedRoot_79_706.w_3373_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3089_0, parallel_sequential_generatedRoot_79_706.w_3373_0, hin, hashInputs706]
    rw [hash_index_639 cS hbS, hash_index_650 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c354.h5610_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5666_0).symm)

/-- The two actual chi parity paths share read 10 in block 2. -/
theorem hash_pair_2_10 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5614_0 c = parallel_sequential_generatedRoot_79_706.w_5670_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_3087_0 c = parallel_sequential_generatedRoot_79_706.w_3371_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_3087_0, parallel_sequential_generatedRoot_79_706.w_3371_0, hin, hashInputs706]
    rw [hash_index_638 cS hbS, hash_index_649 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c354.h5614_0).trans
    (hi ▸ (familyGetDynamic_at F.c357.h5670_0).symm)

/-- The two actual chi parity paths share read 0 in block 3. -/
theorem hash_pair_3_0 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5809_0 c = parallel_sequential_generatedRoot_79_706.w_5865_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4311_0 c = parallel_sequential_generatedRoot_79_706.w_4595_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4311_0, parallel_sequential_generatedRoot_79_706.w_4595_0, hin, hashInputs706]
    rw [hash_index_692 cS hbS, hash_index_703 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c367.h5809_0).trans
    (hi ▸ (familyGetDynamic_at F.c370.h5865_0).symm)

/-- The two actual chi parity paths share read 1 in block 3. -/
theorem hash_pair_3_1 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5813_0 c = parallel_sequential_generatedRoot_79_706.w_5869_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4309_0 c = parallel_sequential_generatedRoot_79_706.w_4593_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4309_0, parallel_sequential_generatedRoot_79_706.w_4593_0, hin, hashInputs706]
    rw [hash_index_691 cS hbS, hash_index_702 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c367.h5813_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5869_0).symm)

/-- The two actual chi parity paths share read 2 in block 3. -/
theorem hash_pair_3_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5817_0 c = parallel_sequential_generatedRoot_79_706.w_5873_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4307_0 c = parallel_sequential_generatedRoot_79_706.w_4591_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4307_0, parallel_sequential_generatedRoot_79_706.w_4591_0, hin, hashInputs706]
    rw [hash_index_690 cS hbS, hash_index_701 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c367.h5817_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5873_0).symm)

/-- The two actual chi parity paths share read 3 in block 3. -/
theorem hash_pair_3_3 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5821_0 c = parallel_sequential_generatedRoot_79_706.w_5877_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4305_0 c = parallel_sequential_generatedRoot_79_706.w_4589_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4305_0, parallel_sequential_generatedRoot_79_706.w_4589_0, hin, hashInputs706]
    rw [hash_index_689 cS hbS, hash_index_700 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c367.h5821_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5877_0).symm)

/-- The two actual chi parity paths share read 4 in block 3. -/
theorem hash_pair_3_4 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5825_0 c = parallel_sequential_generatedRoot_79_706.w_5881_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4303_0 c = parallel_sequential_generatedRoot_79_706.w_4587_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4303_0, parallel_sequential_generatedRoot_79_706.w_4587_0, hin, hashInputs706]
    rw [hash_index_688 cS hbS, hash_index_699 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c367.h5825_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5881_0).symm)

/-- The two actual chi parity paths share read 5 in block 3. -/
theorem hash_pair_3_5 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5829_0 c = parallel_sequential_generatedRoot_79_706.w_5885_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4301_0 c = parallel_sequential_generatedRoot_79_706.w_4585_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4301_0, parallel_sequential_generatedRoot_79_706.w_4585_0, hin, hashInputs706]
    rw [hash_index_687 cS hbS, hash_index_698 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c367.h5829_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5885_0).symm)

/-- The two actual chi parity paths share read 6 in block 3. -/
theorem hash_pair_3_6 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5833_0 c = parallel_sequential_generatedRoot_79_706.w_5889_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4299_0 c = parallel_sequential_generatedRoot_79_706.w_4583_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4299_0, parallel_sequential_generatedRoot_79_706.w_4583_0, hin, hashInputs706]
    rw [hash_index_686 cS hbS, hash_index_697 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c368.h5833_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5889_0).symm)

/-- The two actual chi parity paths share read 7 in block 3. -/
theorem hash_pair_3_7 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5837_0 c = parallel_sequential_generatedRoot_79_706.w_5893_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4297_0 c = parallel_sequential_generatedRoot_79_706.w_4581_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4297_0, parallel_sequential_generatedRoot_79_706.w_4581_0, hin, hashInputs706]
    rw [hash_index_685 cS hbS, hash_index_696 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c368.h5837_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5893_0).symm)

/-- The two actual chi parity paths share read 8 in block 3. -/
theorem hash_pair_3_8 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5841_0 c = parallel_sequential_generatedRoot_79_706.w_5897_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4295_0 c = parallel_sequential_generatedRoot_79_706.w_4579_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4295_0, parallel_sequential_generatedRoot_79_706.w_4579_0, hin, hashInputs706]
    rw [hash_index_684 cS hbS, hash_index_695 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c368.h5841_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5897_0).symm)

/-- The two actual chi parity paths share read 9 in block 3. -/
theorem hash_pair_3_9 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5845_0 c = parallel_sequential_generatedRoot_79_706.w_5901_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4293_0 c = parallel_sequential_generatedRoot_79_706.w_4577_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4293_0, parallel_sequential_generatedRoot_79_706.w_4577_0, hin, hashInputs706]
    rw [hash_index_683 cS hbS, hash_index_694 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c368.h5845_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5901_0).symm)

/-- The two actual chi parity paths share read 10 in block 3. -/
theorem hash_pair_3_10 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_706.w_5849_0 c = parallel_sequential_generatedRoot_79_706.w_5905_0 c := by
  have hi : parallel_sequential_generatedRoot_79_706.w_4291_0 c = parallel_sequential_generatedRoot_79_706.w_4575_0 c := by
    simp only [parallel_sequential_generatedRoot_79_706.w_4291_0, parallel_sequential_generatedRoot_79_706.w_4575_0, hin, hashInputs706]
    rw [hash_index_682 cS hbS, hash_index_693 cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  exact (familyGetDynamic_at F.c368.h5849_0).trans
    (hi ▸ (familyGetDynamic_at F.c371.h5905_0).symm)

end Stage_evaluate
