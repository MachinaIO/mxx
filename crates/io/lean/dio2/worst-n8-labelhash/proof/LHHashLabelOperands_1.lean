import LHScaledHashSites
import LHHashRelAlgebra

/-! Generated actual normalized label hash operand reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual normalized operand read at label multiplication 24. -/
theorem hash_label_operand_24 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5111.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5111.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5111.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c40.h674_0
  have hr0 := hash_family_at F.c40.h674_0 i hi
  have hr1 := hash_family_at F.c41.h701_0 i hi
  have hr2 := hash_family_at F.c42.h706_0 i hi
  have hr3 := hash_family_at F.c42.h707_0 i hi
  have hr4 := hash_family_at F.c42.h708_0 i hi
  have hr5 := hash_family_at F.c42.h709_0 i hi
  have hr6 := hash_family_at F.c325.h5108_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_674_0 c, parallel_sequential_generatedRoot_79_706.w_701_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_706_0 c, parallel_sequential_generatedRoot_79_706.w_707_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_708_0 c, parallel_sequential_generatedRoot_79_706.w_709_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5108_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 25. -/
theorem hash_label_operand_25 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5167.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5167.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5167.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h958_0
  have hr0 := hash_family_at F.c58.h958_0 i hi
  have hr1 := hash_family_at F.c60.h988_0 i hi
  have hr2 := hash_family_at F.c61.h993_0 i hi
  have hr3 := hash_family_at F.c61.h994_0 i hi
  have hr4 := hash_family_at F.c61.h995_0 i hi
  have hr5 := hash_family_at F.c61.h996_0 i hi
  have hr6 := hash_family_at F.c328.h5164_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_958_0 c, parallel_sequential_generatedRoot_79_706.w_988_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_993_0 c, parallel_sequential_generatedRoot_79_706.w_994_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_995_0 c, parallel_sequential_generatedRoot_79_706.w_996_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5164_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 26. -/
theorem hash_label_operand_26 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5115.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5115.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5115.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c40.h672_0
  have hr0 := hash_family_at F.c40.h672_0 i hi
  have hr1 := hash_family_at F.c43.h725_0 i hi
  have hr2 := hash_family_at F.c43.h730_0 i hi
  have hr3 := hash_family_at F.c43.h731_0 i hi
  have hr4 := hash_family_at F.c44.h732_0 i hi
  have hr5 := hash_family_at F.c44.h733_0 i hi
  have hr6 := hash_family_at F.c325.h5112_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_672_0 c, parallel_sequential_generatedRoot_79_706.w_725_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_730_0 c, parallel_sequential_generatedRoot_79_706.w_731_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_732_0 c, parallel_sequential_generatedRoot_79_706.w_733_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5112_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 27. -/
theorem hash_label_operand_27 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5171.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5171.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5171.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h956_0
  have hr0 := hash_family_at F.c58.h956_0 i hi
  have hr1 := hash_family_at F.c62.h1012_0 i hi
  have hr2 := hash_family_at F.c63.h1017_0 i hi
  have hr3 := hash_family_at F.c63.h1018_0 i hi
  have hr4 := hash_family_at F.c63.h1019_0 i hi
  have hr5 := hash_family_at F.c63.h1020_0 i hi
  have hr6 := hash_family_at F.c329.h5168_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_956_0 c, parallel_sequential_generatedRoot_79_706.w_1012_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1017_0 c, parallel_sequential_generatedRoot_79_706.w_1018_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1019_0 c, parallel_sequential_generatedRoot_79_706.w_1020_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5168_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 28. -/
theorem hash_label_operand_28 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5119.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5119.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5119.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c40.h670_0
  have hr0 := hash_family_at F.c40.h670_0 i hi
  have hr1 := hash_family_at F.c44.h749_0 i hi
  have hr2 := hash_family_at F.c45.h754_0 i hi
  have hr3 := hash_family_at F.c45.h755_0 i hi
  have hr4 := hash_family_at F.c45.h756_0 i hi
  have hr5 := hash_family_at F.c45.h757_0 i hi
  have hr6 := hash_family_at F.c325.h5116_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_670_0 c, parallel_sequential_generatedRoot_79_706.w_749_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_754_0 c, parallel_sequential_generatedRoot_79_706.w_755_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_756_0 c, parallel_sequential_generatedRoot_79_706.w_757_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5116_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 29. -/
theorem hash_label_operand_29 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5175.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5175.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5175.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h954_0
  have hr0 := hash_family_at F.c58.h954_0 i hi
  have hr1 := hash_family_at F.c64.h1036_0 i hi
  have hr2 := hash_family_at F.c64.h1041_0 i hi
  have hr3 := hash_family_at F.c64.h1042_0 i hi
  have hr4 := hash_family_at F.c64.h1043_0 i hi
  have hr5 := hash_family_at F.c65.h1044_0 i hi
  have hr6 := hash_family_at F.c329.h5172_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_954_0 c, parallel_sequential_generatedRoot_79_706.w_1036_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1041_0 c, parallel_sequential_generatedRoot_79_706.w_1042_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1043_0 c, parallel_sequential_generatedRoot_79_706.w_1044_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5172_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 30. -/
theorem hash_label_operand_30 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5123.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5123.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5123.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h668_0
  have hr0 := hash_family_at F.c39.h668_0 i hi
  have hr1 := hash_family_at F.c46.h773_0 i hi
  have hr2 := hash_family_at F.c47.h778_0 i hi
  have hr3 := hash_family_at F.c47.h779_0 i hi
  have hr4 := hash_family_at F.c47.h780_0 i hi
  have hr5 := hash_family_at F.c47.h781_0 i hi
  have hr6 := hash_family_at F.c325.h5120_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_668_0 c, parallel_sequential_generatedRoot_79_706.w_773_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_778_0 c, parallel_sequential_generatedRoot_79_706.w_779_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_780_0 c, parallel_sequential_generatedRoot_79_706.w_781_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5120_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 31. -/
theorem hash_label_operand_31 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5179.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5179.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5179.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h952_0
  have hr0 := hash_family_at F.c58.h952_0 i hi
  have hr1 := hash_family_at F.c65.h1060_0 i hi
  have hr2 := hash_family_at F.c66.h1065_0 i hi
  have hr3 := hash_family_at F.c66.h1066_0 i hi
  have hr4 := hash_family_at F.c66.h1067_0 i hi
  have hr5 := hash_family_at F.c66.h1068_0 i hi
  have hr6 := hash_family_at F.c329.h5176_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_952_0 c, parallel_sequential_generatedRoot_79_706.w_1060_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1065_0 c, parallel_sequential_generatedRoot_79_706.w_1066_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1067_0 c, parallel_sequential_generatedRoot_79_706.w_1068_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5176_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 32. -/
theorem hash_label_operand_32 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5127.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5127.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5127.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h666_0
  have hr0 := hash_family_at F.c39.h666_0 i hi
  have hr1 := hash_family_at F.c48.h797_0 i hi
  have hr2 := hash_family_at F.c48.h802_0 i hi
  have hr3 := hash_family_at F.c48.h803_0 i hi
  have hr4 := hash_family_at F.c49.h804_0 i hi
  have hr5 := hash_family_at F.c49.h805_0 i hi
  have hr6 := hash_family_at F.c325.h5124_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_666_0 c, parallel_sequential_generatedRoot_79_706.w_797_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_802_0 c, parallel_sequential_generatedRoot_79_706.w_803_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_804_0 c, parallel_sequential_generatedRoot_79_706.w_805_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5124_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 33. -/
theorem hash_label_operand_33 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5183.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5183.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5183.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h950_0
  have hr0 := hash_family_at F.c58.h950_0 i hi
  have hr1 := hash_family_at F.c67.h1084_0 i hi
  have hr2 := hash_family_at F.c68.h1089_0 i hi
  have hr3 := hash_family_at F.c68.h1090_0 i hi
  have hr4 := hash_family_at F.c68.h1091_0 i hi
  have hr5 := hash_family_at F.c68.h1092_0 i hi
  have hr6 := hash_family_at F.c329.h5180_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_950_0 c, parallel_sequential_generatedRoot_79_706.w_1084_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1089_0 c, parallel_sequential_generatedRoot_79_706.w_1090_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1091_0 c, parallel_sequential_generatedRoot_79_706.w_1092_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5180_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 34. -/
theorem hash_label_operand_34 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5131.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5131.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5131.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h664_0
  have hr0 := hash_family_at F.c39.h664_0 i hi
  have hr1 := hash_family_at F.c49.h821_0 i hi
  have hr2 := hash_family_at F.c50.h826_0 i hi
  have hr3 := hash_family_at F.c50.h827_0 i hi
  have hr4 := hash_family_at F.c50.h828_0 i hi
  have hr5 := hash_family_at F.c50.h829_0 i hi
  have hr6 := hash_family_at F.c325.h5128_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_664_0 c, parallel_sequential_generatedRoot_79_706.w_821_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_826_0 c, parallel_sequential_generatedRoot_79_706.w_827_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_828_0 c, parallel_sequential_generatedRoot_79_706.w_829_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5128_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 35. -/
theorem hash_label_operand_35 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5187.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5187.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5187.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h948_0
  have hr0 := hash_family_at F.c58.h948_0 i hi
  have hr1 := hash_family_at F.c69.h1108_0 i hi
  have hr2 := hash_family_at F.c69.h1113_0 i hi
  have hr3 := hash_family_at F.c69.h1114_0 i hi
  have hr4 := hash_family_at F.c69.h1115_0 i hi
  have hr5 := hash_family_at F.c70.h1116_0 i hi
  have hr6 := hash_family_at F.c329.h5184_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_948_0 c, parallel_sequential_generatedRoot_79_706.w_1108_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1113_0 c, parallel_sequential_generatedRoot_79_706.w_1114_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1115_0 c, parallel_sequential_generatedRoot_79_706.w_1116_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5184_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 36. -/
theorem hash_label_operand_36 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5135.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5135.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5135.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h662_0
  have hr0 := hash_family_at F.c39.h662_0 i hi
  have hr1 := hash_family_at F.c51.h845_0 i hi
  have hr2 := hash_family_at F.c52.h850_0 i hi
  have hr3 := hash_family_at F.c52.h851_0 i hi
  have hr4 := hash_family_at F.c52.h852_0 i hi
  have hr5 := hash_family_at F.c52.h853_0 i hi
  have hr6 := hash_family_at F.c326.h5132_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_662_0 c, parallel_sequential_generatedRoot_79_706.w_845_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_850_0 c, parallel_sequential_generatedRoot_79_706.w_851_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_852_0 c, parallel_sequential_generatedRoot_79_706.w_853_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5132_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 37. -/
theorem hash_label_operand_37 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5191.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5191.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5191.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h946_0
  have hr0 := hash_family_at F.c58.h946_0 i hi
  have hr1 := hash_family_at F.c70.h1132_0 i hi
  have hr2 := hash_family_at F.c71.h1137_0 i hi
  have hr3 := hash_family_at F.c71.h1138_0 i hi
  have hr4 := hash_family_at F.c71.h1139_0 i hi
  have hr5 := hash_family_at F.c71.h1140_0 i hi
  have hr6 := hash_family_at F.c329.h5188_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_946_0 c, parallel_sequential_generatedRoot_79_706.w_1132_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1137_0 c, parallel_sequential_generatedRoot_79_706.w_1138_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1139_0 c, parallel_sequential_generatedRoot_79_706.w_1140_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5188_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 38. -/
theorem hash_label_operand_38 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5139.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5139.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5139.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h660_0
  have hr0 := hash_family_at F.c39.h660_0 i hi
  have hr1 := hash_family_at F.c53.h869_0 i hi
  have hr2 := hash_family_at F.c53.h874_0 i hi
  have hr3 := hash_family_at F.c53.h875_0 i hi
  have hr4 := hash_family_at F.c53.h876_0 i hi
  have hr5 := hash_family_at F.c54.h877_0 i hi
  have hr6 := hash_family_at F.c326.h5136_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_660_0 c, parallel_sequential_generatedRoot_79_706.w_869_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_874_0 c, parallel_sequential_generatedRoot_79_706.w_875_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_876_0 c, parallel_sequential_generatedRoot_79_706.w_877_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5136_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 39. -/
theorem hash_label_operand_39 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5195.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5195.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5195.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h944_0
  have hr0 := hash_family_at F.c58.h944_0 i hi
  have hr1 := hash_family_at F.c72.h1156_0 i hi
  have hr2 := hash_family_at F.c73.h1161_0 i hi
  have hr3 := hash_family_at F.c73.h1162_0 i hi
  have hr4 := hash_family_at F.c73.h1163_0 i hi
  have hr5 := hash_family_at F.c73.h1164_0 i hi
  have hr6 := hash_family_at F.c329.h5192_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_944_0 c, parallel_sequential_generatedRoot_79_706.w_1156_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1161_0 c, parallel_sequential_generatedRoot_79_706.w_1162_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1163_0 c, parallel_sequential_generatedRoot_79_706.w_1164_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5192_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 40. -/
theorem hash_label_operand_40 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5143.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5143.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5143.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h658_0
  have hr0 := hash_family_at F.c39.h658_0 i hi
  have hr1 := hash_family_at F.c54.h893_0 i hi
  have hr2 := hash_family_at F.c55.h898_0 i hi
  have hr3 := hash_family_at F.c55.h899_0 i hi
  have hr4 := hash_family_at F.c55.h900_0 i hi
  have hr5 := hash_family_at F.c55.h901_0 i hi
  have hr6 := hash_family_at F.c326.h5140_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_658_0 c, parallel_sequential_generatedRoot_79_706.w_893_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_898_0 c, parallel_sequential_generatedRoot_79_706.w_899_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_900_0 c, parallel_sequential_generatedRoot_79_706.w_901_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5140_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 41. -/
theorem hash_label_operand_41 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5199.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5199.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5199.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h942_0
  have hr0 := hash_family_at F.c58.h942_0 i hi
  have hr1 := hash_family_at F.c74.h1180_0 i hi
  have hr2 := hash_family_at F.c74.h1185_0 i hi
  have hr3 := hash_family_at F.c74.h1186_0 i hi
  have hr4 := hash_family_at F.c74.h1187_0 i hi
  have hr5 := hash_family_at F.c74.h1188_0 i hi
  have hr6 := hash_family_at F.c329.h5196_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_942_0 c, parallel_sequential_generatedRoot_79_706.w_1180_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1185_0 c, parallel_sequential_generatedRoot_79_706.w_1186_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1187_0 c, parallel_sequential_generatedRoot_79_706.w_1188_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5196_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 42. -/
theorem hash_label_operand_42 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5147.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5147.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5147.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c39.h656_0
  have hr0 := hash_family_at F.c39.h656_0 i hi
  have hr1 := hash_family_at F.c56.h917_0 i hi
  have hr2 := hash_family_at F.c57.h922_0 i hi
  have hr3 := hash_family_at F.c57.h923_0 i hi
  have hr4 := hash_family_at F.c57.h924_0 i hi
  have hr5 := hash_family_at F.c57.h925_0 i hi
  have hr6 := hash_family_at F.c326.h5144_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_656_0 c, parallel_sequential_generatedRoot_79_706.w_917_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_922_0 c, parallel_sequential_generatedRoot_79_706.w_923_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_924_0 c, parallel_sequential_generatedRoot_79_706.w_925_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5144_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 43. -/
theorem hash_label_operand_43 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5203.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5203.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5203.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h940_0
  have hr0 := hash_family_at F.c58.h940_0 i hi
  have hr1 := hash_family_at F.c75.h1204_0 i hi
  have hr2 := hash_family_at F.c76.h1209_0 i hi
  have hr3 := hash_family_at F.c76.h1210_0 i hi
  have hr4 := hash_family_at F.c76.h1211_0 i hi
  have hr5 := hash_family_at F.c76.h1212_0 i hi
  have hr6 := hash_family_at F.c329.h5200_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_940_0 c, parallel_sequential_generatedRoot_79_706.w_1204_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1209_0 c, parallel_sequential_generatedRoot_79_706.w_1210_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1211_0 c, parallel_sequential_generatedRoot_79_706.w_1212_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5200_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 44. -/
theorem hash_label_operand_44 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5230.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5230.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5230.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c78.h1258_0
  have hr0 := hash_family_at F.c78.h1258_0 i hi
  have hr1 := hash_family_at F.c79.h1286_0 i hi
  have hr2 := hash_family_at F.c82.h1339_0 i hi
  have hr3 := hash_family_at F.c82.h1340_0 i hi
  have hr4 := hash_family_at F.c82.h1341_0 i hi
  have hr5 := hash_family_at F.c82.h1342_0 i hi
  have hr6 := hash_family_at F.c332.h5227_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1258_0 c, parallel_sequential_generatedRoot_79_706.w_1286_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1339_0 c, parallel_sequential_generatedRoot_79_706.w_1340_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1341_0 c, parallel_sequential_generatedRoot_79_706.w_1342_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5227_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 45. -/
theorem hash_label_operand_45 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5234.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5234.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5234.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c78.h1256_0
  have hr0 := hash_family_at F.c78.h1256_0 i hi
  have hr1 := hash_family_at F.c83.h1358_0 i hi
  have hr2 := hash_family_at F.c83.h1363_0 i hi
  have hr3 := hash_family_at F.c83.h1364_0 i hi
  have hr4 := hash_family_at F.c83.h1365_0 i hi
  have hr5 := hash_family_at F.c84.h1366_0 i hi
  have hr6 := hash_family_at F.c332.h5231_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1256_0 c, parallel_sequential_generatedRoot_79_706.w_1358_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1363_0 c, parallel_sequential_generatedRoot_79_706.w_1364_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1365_0 c, parallel_sequential_generatedRoot_79_706.w_1366_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5231_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 46. -/
theorem hash_label_operand_46 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5238.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5238.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5238.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c78.h1254_0
  have hr0 := hash_family_at F.c78.h1254_0 i hi
  have hr1 := hash_family_at F.c84.h1382_0 i hi
  have hr2 := hash_family_at F.c85.h1387_0 i hi
  have hr3 := hash_family_at F.c85.h1388_0 i hi
  have hr4 := hash_family_at F.c85.h1389_0 i hi
  have hr5 := hash_family_at F.c85.h1390_0 i hi
  have hr6 := hash_family_at F.c332.h5235_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1254_0 c, parallel_sequential_generatedRoot_79_706.w_1382_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1387_0 c, parallel_sequential_generatedRoot_79_706.w_1388_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1389_0 c, parallel_sequential_generatedRoot_79_706.w_1390_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5235_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 47. -/
theorem hash_label_operand_47 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i)) :
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5242.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5242.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5242.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c78.h1252_0
  have hr0 := hash_family_at F.c78.h1252_0 i hi
  have hr1 := hash_family_at F.c86.h1406_0 i hi
  have hr2 := hash_family_at F.c87.h1411_0 i hi
  have hr3 := hash_family_at F.c87.h1412_0 i hi
  have hr4 := hash_family_at F.c87.h1413_0 i hi
  have hr5 := hash_family_at F.c87.h1414_0 i hi
  have hr6 := hash_family_at F.c332.h5239_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1252_0 c, parallel_sequential_generatedRoot_79_706.w_1406_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1411_0 c, parallel_sequential_generatedRoot_79_706.w_1412_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1413_0 c, parallel_sequential_generatedRoot_79_706.w_1414_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5239_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)

end Stage_evaluate
