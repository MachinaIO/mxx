import LHScaledHashSites
import LHHashRelAlgebra

/-! Generated actual normalized label hash operand reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual normalized operand read at label multiplication 96. -/
theorem hash_label_operand_96 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5497.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5497.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5497.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2470_0
  have hr0 := hash_family_at F.c157.h2470_0 i hi
  have hr1 := hash_family_at F.c172.h2730_0 i hi
  have hr2 := hash_family_at F.c173.h2735_0 i hi
  have hr3 := hash_family_at F.c173.h2736_0 i hi
  have hr4 := hash_family_at F.c173.h2737_0 i hi
  have hr5 := hash_family_at F.c173.h2738_0 i hi
  have hr6 := hash_family_at F.c347.h5494_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2470_0 c, parallel_sequential_generatedRoot_79_706.w_2730_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2735_0 c, parallel_sequential_generatedRoot_79_706.w_2736_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2737_0 c, parallel_sequential_generatedRoot_79_706.w_2738_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5494_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 97. -/
theorem hash_label_operand_97 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5501.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5501.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5501.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2468_0
  have hr0 := hash_family_at F.c157.h2468_0 i hi
  have hr1 := hash_family_at F.c174.h2754_0 i hi
  have hr2 := hash_family_at F.c175.h2759_0 i hi
  have hr3 := hash_family_at F.c175.h2760_0 i hi
  have hr4 := hash_family_at F.c175.h2761_0 i hi
  have hr5 := hash_family_at F.c175.h2762_0 i hi
  have hr6 := hash_family_at F.c347.h5498_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2468_0 c, parallel_sequential_generatedRoot_79_706.w_2754_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2759_0 c, parallel_sequential_generatedRoot_79_706.w_2760_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2761_0 c, parallel_sequential_generatedRoot_79_706.w_2762_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5498_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 98. -/
theorem hash_label_operand_98 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5505.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5505.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5505.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c156.h2466_0
  have hr0 := hash_family_at F.c156.h2466_0 i hi
  have hr1 := hash_family_at F.c176.h2778_0 i hi
  have hr2 := hash_family_at F.c176.h2783_0 i hi
  have hr3 := hash_family_at F.c176.h2784_0 i hi
  have hr4 := hash_family_at F.c177.h2785_0 i hi
  have hr5 := hash_family_at F.c177.h2786_0 i hi
  have hr6 := hash_family_at F.c347.h5502_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2466_0 c, parallel_sequential_generatedRoot_79_706.w_2778_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2783_0 c, parallel_sequential_generatedRoot_79_706.w_2784_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2785_0 c, parallel_sequential_generatedRoot_79_706.w_2786_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5502_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 99. -/
theorem hash_label_operand_99 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5520.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5520.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5520.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2820_0
  have hr0 := hash_family_at F.c178.h2820_0 i hi
  have hr1 := hash_family_at F.c178.h2824_0 i hi
  have hr2 := hash_family_at F.c179.h2829_0 i hi
  have hr3 := hash_family_at F.c179.h2830_0 i hi
  have hr4 := hash_family_at F.c179.h2831_0 i hi
  have hr5 := hash_family_at F.c179.h2832_0 i hi
  have hr6 := hash_family_at F.c350.h5517_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2820_0 c, parallel_sequential_generatedRoot_79_706.w_2824_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2829_0 c, parallel_sequential_generatedRoot_79_706.w_2830_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2831_0 c, parallel_sequential_generatedRoot_79_706.w_2832_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5517_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 100. -/
theorem hash_label_operand_100 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5524.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5524.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5524.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2818_0
  have hr0 := hash_family_at F.c178.h2818_0 i hi
  have hr1 := hash_family_at F.c180.h2848_0 i hi
  have hr2 := hash_family_at F.c181.h2853_0 i hi
  have hr3 := hash_family_at F.c181.h2854_0 i hi
  have hr4 := hash_family_at F.c181.h2855_0 i hi
  have hr5 := hash_family_at F.c181.h2856_0 i hi
  have hr6 := hash_family_at F.c350.h5521_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2818_0 c, parallel_sequential_generatedRoot_79_706.w_2848_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2853_0 c, parallel_sequential_generatedRoot_79_706.w_2854_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2855_0 c, parallel_sequential_generatedRoot_79_706.w_2856_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5521_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 101. -/
theorem hash_label_operand_101 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5528.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5528.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5528.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2816_0
  have hr0 := hash_family_at F.c178.h2816_0 i hi
  have hr1 := hash_family_at F.c182.h2872_0 i hi
  have hr2 := hash_family_at F.c182.h2877_0 i hi
  have hr3 := hash_family_at F.c182.h2878_0 i hi
  have hr4 := hash_family_at F.c183.h2879_0 i hi
  have hr5 := hash_family_at F.c183.h2880_0 i hi
  have hr6 := hash_family_at F.c350.h5525_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2816_0 c, parallel_sequential_generatedRoot_79_706.w_2872_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2877_0 c, parallel_sequential_generatedRoot_79_706.w_2878_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2879_0 c, parallel_sequential_generatedRoot_79_706.w_2880_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5525_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 102. -/
theorem hash_label_operand_102 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5532.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5532.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5532.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2814_0
  have hr0 := hash_family_at F.c178.h2814_0 i hi
  have hr1 := hash_family_at F.c183.h2896_0 i hi
  have hr2 := hash_family_at F.c184.h2901_0 i hi
  have hr3 := hash_family_at F.c184.h2902_0 i hi
  have hr4 := hash_family_at F.c184.h2903_0 i hi
  have hr5 := hash_family_at F.c184.h2904_0 i hi
  have hr6 := hash_family_at F.c350.h5529_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2814_0 c, parallel_sequential_generatedRoot_79_706.w_2896_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2901_0 c, parallel_sequential_generatedRoot_79_706.w_2902_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2903_0 c, parallel_sequential_generatedRoot_79_706.w_2904_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5529_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 103. -/
theorem hash_label_operand_103 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5536.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5536.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5536.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2812_0
  have hr0 := hash_family_at F.c178.h2812_0 i hi
  have hr1 := hash_family_at F.c185.h2920_0 i hi
  have hr2 := hash_family_at F.c186.h2925_0 i hi
  have hr3 := hash_family_at F.c186.h2926_0 i hi
  have hr4 := hash_family_at F.c186.h2927_0 i hi
  have hr5 := hash_family_at F.c186.h2928_0 i hi
  have hr6 := hash_family_at F.c350.h5533_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2812_0 c, parallel_sequential_generatedRoot_79_706.w_2920_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2925_0 c, parallel_sequential_generatedRoot_79_706.w_2926_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2927_0 c, parallel_sequential_generatedRoot_79_706.w_2928_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5533_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 104. -/
theorem hash_label_operand_104 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5540.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5540.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5540.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2810_0
  have hr0 := hash_family_at F.c178.h2810_0 i hi
  have hr1 := hash_family_at F.c187.h2944_0 i hi
  have hr2 := hash_family_at F.c187.h2949_0 i hi
  have hr3 := hash_family_at F.c187.h2950_0 i hi
  have hr4 := hash_family_at F.c187.h2951_0 i hi
  have hr5 := hash_family_at F.c188.h2952_0 i hi
  have hr6 := hash_family_at F.c350.h5537_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2810_0 c, parallel_sequential_generatedRoot_79_706.w_2944_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2949_0 c, parallel_sequential_generatedRoot_79_706.w_2950_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2951_0 c, parallel_sequential_generatedRoot_79_706.w_2952_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5537_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 105. -/
theorem hash_label_operand_105 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5544.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5544.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5544.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2808_0
  have hr0 := hash_family_at F.c178.h2808_0 i hi
  have hr1 := hash_family_at F.c188.h2968_0 i hi
  have hr2 := hash_family_at F.c189.h2973_0 i hi
  have hr3 := hash_family_at F.c189.h2974_0 i hi
  have hr4 := hash_family_at F.c189.h2975_0 i hi
  have hr5 := hash_family_at F.c189.h2976_0 i hi
  have hr6 := hash_family_at F.c350.h5541_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2808_0 c, parallel_sequential_generatedRoot_79_706.w_2968_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2973_0 c, parallel_sequential_generatedRoot_79_706.w_2974_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2975_0 c, parallel_sequential_generatedRoot_79_706.w_2976_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5541_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 106. -/
theorem hash_label_operand_106 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5548.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5548.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5548.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c178.h2806_0
  have hr0 := hash_family_at F.c178.h2806_0 i hi
  have hr1 := hash_family_at F.c190.h2992_0 i hi
  have hr2 := hash_family_at F.c191.h2997_0 i hi
  have hr3 := hash_family_at F.c191.h2998_0 i hi
  have hr4 := hash_family_at F.c191.h2999_0 i hi
  have hr5 := hash_family_at F.c191.h3000_0 i hi
  have hr6 := hash_family_at F.c350.h5545_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2806_0 c, parallel_sequential_generatedRoot_79_706.w_2992_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2997_0 c, parallel_sequential_generatedRoot_79_706.w_2998_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2999_0 c, parallel_sequential_generatedRoot_79_706.w_3000_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5545_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 107. -/
theorem hash_label_operand_107 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5552.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5552.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5552.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c177.h2804_0
  have hr0 := hash_family_at F.c177.h2804_0 i hi
  have hr1 := hash_family_at F.c192.h3016_0 i hi
  have hr2 := hash_family_at F.c192.h3021_0 i hi
  have hr3 := hash_family_at F.c192.h3022_0 i hi
  have hr4 := hash_family_at F.c192.h3023_0 i hi
  have hr5 := hash_family_at F.c193.h3024_0 i hi
  have hr6 := hash_family_at F.c350.h5549_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2804_0 c, parallel_sequential_generatedRoot_79_706.w_3016_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3021_0 c, parallel_sequential_generatedRoot_79_706.w_3022_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3023_0 c, parallel_sequential_generatedRoot_79_706.w_3024_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5549_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 108. -/
theorem hash_label_operand_108 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5556.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5556.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5556.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c177.h2802_0
  have hr0 := hash_family_at F.c177.h2802_0 i hi
  have hr1 := hash_family_at F.c193.h3040_0 i hi
  have hr2 := hash_family_at F.c194.h3045_0 i hi
  have hr3 := hash_family_at F.c194.h3046_0 i hi
  have hr4 := hash_family_at F.c194.h3047_0 i hi
  have hr5 := hash_family_at F.c194.h3048_0 i hi
  have hr6 := hash_family_at F.c350.h5553_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2802_0 c, parallel_sequential_generatedRoot_79_706.w_3040_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3045_0 c, parallel_sequential_generatedRoot_79_706.w_3046_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3047_0 c, parallel_sequential_generatedRoot_79_706.w_3048_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5553_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 109. -/
theorem hash_label_operand_109 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5560.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5560.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5560.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c177.h2800_0
  have hr0 := hash_family_at F.c177.h2800_0 i hi
  have hr1 := hash_family_at F.c195.h3064_0 i hi
  have hr2 := hash_family_at F.c196.h3069_0 i hi
  have hr3 := hash_family_at F.c196.h3070_0 i hi
  have hr4 := hash_family_at F.c196.h3071_0 i hi
  have hr5 := hash_family_at F.c196.h3072_0 i hi
  have hr6 := hash_family_at F.c350.h5557_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2800_0 c, parallel_sequential_generatedRoot_79_706.w_3064_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3069_0 c, parallel_sequential_generatedRoot_79_706.w_3070_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3071_0 c, parallel_sequential_generatedRoot_79_706.w_3072_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5557_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 110. -/
theorem hash_label_operand_110 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5577.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5577.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5577.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c197.h3108_0
  have hr0 := hash_family_at F.c197.h3108_0 i hi
  have hr1 := hash_family_at F.c198.h3111_0 i hi
  have hr2 := hash_family_at F.c198.h3114_0 i hi
  have hr3 := hash_family_at F.c198.h3115_0 i hi
  have hr4 := hash_family_at F.c198.h3116_0 i hi
  have hr5 := hash_family_at F.c198.h3117_0 i hi
  have hr6 := hash_family_at F.c353.h5574_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3108_0 c, parallel_sequential_generatedRoot_79_706.w_3111_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3114_0 c, parallel_sequential_generatedRoot_79_706.w_3115_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3116_0 c, parallel_sequential_generatedRoot_79_706.w_3117_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5574_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 111. -/
theorem hash_label_operand_111 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5633.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5633.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5633.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c216.h3392_0
  have hr0 := hash_family_at F.c216.h3392_0 i hi
  have hr1 := hash_family_at F.c216.h3396_0 i hi
  have hr2 := hash_family_at F.c217.h3401_0 i hi
  have hr3 := hash_family_at F.c217.h3402_0 i hi
  have hr4 := hash_family_at F.c217.h3403_0 i hi
  have hr5 := hash_family_at F.c217.h3404_0 i hi
  have hr6 := hash_family_at F.c356.h5630_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3392_0 c, parallel_sequential_generatedRoot_79_706.w_3396_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3401_0 c, parallel_sequential_generatedRoot_79_706.w_3402_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3403_0 c, parallel_sequential_generatedRoot_79_706.w_3404_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5630_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 112. -/
theorem hash_label_operand_112 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5581.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5581.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5581.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c197.h3106_0
  have hr0 := hash_family_at F.c197.h3106_0 i hi
  have hr1 := hash_family_at F.c199.h3133_0 i hi
  have hr2 := hash_family_at F.c199.h3138_0 i hi
  have hr3 := hash_family_at F.c199.h3139_0 i hi
  have hr4 := hash_family_at F.c199.h3140_0 i hi
  have hr5 := hash_family_at F.c200.h3141_0 i hi
  have hr6 := hash_family_at F.c353.h5578_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3106_0 c, parallel_sequential_generatedRoot_79_706.w_3133_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3138_0 c, parallel_sequential_generatedRoot_79_706.w_3139_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3140_0 c, parallel_sequential_generatedRoot_79_706.w_3141_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5578_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 113. -/
theorem hash_label_operand_113 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5637.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5637.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5637.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c216.h3390_0
  have hr0 := hash_family_at F.c216.h3390_0 i hi
  have hr1 := hash_family_at F.c218.h3420_0 i hi
  have hr2 := hash_family_at F.c219.h3425_0 i hi
  have hr3 := hash_family_at F.c219.h3426_0 i hi
  have hr4 := hash_family_at F.c219.h3427_0 i hi
  have hr5 := hash_family_at F.c219.h3428_0 i hi
  have hr6 := hash_family_at F.c357.h5634_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3390_0 c, parallel_sequential_generatedRoot_79_706.w_3420_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3425_0 c, parallel_sequential_generatedRoot_79_706.w_3426_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3427_0 c, parallel_sequential_generatedRoot_79_706.w_3428_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5634_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 114. -/
theorem hash_label_operand_114 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5585.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5585.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5585.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c197.h3104_0
  have hr0 := hash_family_at F.c197.h3104_0 i hi
  have hr1 := hash_family_at F.c200.h3157_0 i hi
  have hr2 := hash_family_at F.c201.h3162_0 i hi
  have hr3 := hash_family_at F.c201.h3163_0 i hi
  have hr4 := hash_family_at F.c201.h3164_0 i hi
  have hr5 := hash_family_at F.c201.h3165_0 i hi
  have hr6 := hash_family_at F.c353.h5582_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3104_0 c, parallel_sequential_generatedRoot_79_706.w_3157_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3162_0 c, parallel_sequential_generatedRoot_79_706.w_3163_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3164_0 c, parallel_sequential_generatedRoot_79_706.w_3165_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5582_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 115. -/
theorem hash_label_operand_115 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5641.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5641.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5641.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c216.h3388_0
  have hr0 := hash_family_at F.c216.h3388_0 i hi
  have hr1 := hash_family_at F.c220.h3444_0 i hi
  have hr2 := hash_family_at F.c220.h3449_0 i hi
  have hr3 := hash_family_at F.c220.h3450_0 i hi
  have hr4 := hash_family_at F.c220.h3451_0 i hi
  have hr5 := hash_family_at F.c220.h3452_0 i hi
  have hr6 := hash_family_at F.c357.h5638_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3388_0 c, parallel_sequential_generatedRoot_79_706.w_3444_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3449_0 c, parallel_sequential_generatedRoot_79_706.w_3450_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3451_0 c, parallel_sequential_generatedRoot_79_706.w_3452_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5638_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 116. -/
theorem hash_label_operand_116 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5589.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5589.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5589.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c197.h3102_0
  have hr0 := hash_family_at F.c197.h3102_0 i hi
  have hr1 := hash_family_at F.c202.h3181_0 i hi
  have hr2 := hash_family_at F.c203.h3186_0 i hi
  have hr3 := hash_family_at F.c203.h3187_0 i hi
  have hr4 := hash_family_at F.c203.h3188_0 i hi
  have hr5 := hash_family_at F.c203.h3189_0 i hi
  have hr6 := hash_family_at F.c353.h5586_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3102_0 c, parallel_sequential_generatedRoot_79_706.w_3181_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3186_0 c, parallel_sequential_generatedRoot_79_706.w_3187_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3188_0 c, parallel_sequential_generatedRoot_79_706.w_3189_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5586_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 117. -/
theorem hash_label_operand_117 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5645.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5645.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5645.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c216.h3386_0
  have hr0 := hash_family_at F.c216.h3386_0 i hi
  have hr1 := hash_family_at F.c221.h3468_0 i hi
  have hr2 := hash_family_at F.c222.h3473_0 i hi
  have hr3 := hash_family_at F.c222.h3474_0 i hi
  have hr4 := hash_family_at F.c222.h3475_0 i hi
  have hr5 := hash_family_at F.c222.h3476_0 i hi
  have hr6 := hash_family_at F.c357.h5642_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3386_0 c, parallel_sequential_generatedRoot_79_706.w_3468_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3473_0 c, parallel_sequential_generatedRoot_79_706.w_3474_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3475_0 c, parallel_sequential_generatedRoot_79_706.w_3476_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5642_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 118. -/
theorem hash_label_operand_118 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5593.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5593.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5593.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c197.h3100_0
  have hr0 := hash_family_at F.c197.h3100_0 i hi
  have hr1 := hash_family_at F.c204.h3205_0 i hi
  have hr2 := hash_family_at F.c204.h3210_0 i hi
  have hr3 := hash_family_at F.c204.h3211_0 i hi
  have hr4 := hash_family_at F.c204.h3212_0 i hi
  have hr5 := hash_family_at F.c205.h3213_0 i hi
  have hr6 := hash_family_at F.c353.h5590_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3100_0 c, parallel_sequential_generatedRoot_79_706.w_3205_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3210_0 c, parallel_sequential_generatedRoot_79_706.w_3211_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3212_0 c, parallel_sequential_generatedRoot_79_706.w_3213_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5590_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 119. -/
theorem hash_label_operand_119 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5649.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5649.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5649.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c216.h3384_0
  have hr0 := hash_family_at F.c216.h3384_0 i hi
  have hr1 := hash_family_at F.c223.h3492_0 i hi
  have hr2 := hash_family_at F.c223.h3497_0 i hi
  have hr3 := hash_family_at F.c224.h3498_0 i hi
  have hr4 := hash_family_at F.c224.h3499_0 i hi
  have hr5 := hash_family_at F.c224.h3500_0 i hi
  have hr6 := hash_family_at F.c357.h5646_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3384_0 c, parallel_sequential_generatedRoot_79_706.w_3492_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_3497_0 c, parallel_sequential_generatedRoot_79_706.w_3498_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_3499_0 c, parallel_sequential_generatedRoot_79_706.w_3500_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5646_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)

end Stage_evaluate
