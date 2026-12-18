import LHScaledHashSites
import LHHashRelAlgebra

/-! Generated actual normalized label hash operand reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual normalized operand read at label multiplication 168. -/
theorem hash_label_operand_168 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5840.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5840.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5840.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c275.h4298_0
  have hr0 := hash_family_at F.c275.h4298_0 i hi
  have hr1 := hash_family_at F.c287.h4481_0 i hi
  have hr2 := hash_family_at F.c287.h4486_0 i hi
  have hr3 := hash_family_at F.c287.h4487_0 i hi
  have hr4 := hash_family_at F.c288.h4488_0 i hi
  have hr5 := hash_family_at F.c288.h4489_0 i hi
  have hr6 := hash_family_at F.c368.h5837_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4298_0 c, parallel_sequential_generatedRoot_79_706.w_4481_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4486_0 c, parallel_sequential_generatedRoot_79_706.w_4487_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4488_0 c, parallel_sequential_generatedRoot_79_706.w_4489_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5837_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 169. -/
theorem hash_label_operand_169 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5896.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5896.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5896.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c293.h4582_0
  have hr0 := hash_family_at F.c293.h4582_0 i hi
  have hr1 := hash_family_at F.c306.h4768_0 i hi
  have hr2 := hash_family_at F.c307.h4773_0 i hi
  have hr3 := hash_family_at F.c307.h4774_0 i hi
  have hr4 := hash_family_at F.c307.h4775_0 i hi
  have hr5 := hash_family_at F.c307.h4776_0 i hi
  have hr6 := hash_family_at F.c371.h5893_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4582_0 c, parallel_sequential_generatedRoot_79_706.w_4768_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4773_0 c, parallel_sequential_generatedRoot_79_706.w_4774_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4775_0 c, parallel_sequential_generatedRoot_79_706.w_4776_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5893_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 170. -/
theorem hash_label_operand_170 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5844.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5844.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5844.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c275.h4296_0
  have hr0 := hash_family_at F.c275.h4296_0 i hi
  have hr1 := hash_family_at F.c288.h4505_0 i hi
  have hr2 := hash_family_at F.c289.h4510_0 i hi
  have hr3 := hash_family_at F.c289.h4511_0 i hi
  have hr4 := hash_family_at F.c289.h4512_0 i hi
  have hr5 := hash_family_at F.c289.h4513_0 i hi
  have hr6 := hash_family_at F.c368.h5841_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4296_0 c, parallel_sequential_generatedRoot_79_706.w_4505_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4510_0 c, parallel_sequential_generatedRoot_79_706.w_4511_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4512_0 c, parallel_sequential_generatedRoot_79_706.w_4513_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5841_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 171. -/
theorem hash_label_operand_171 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5900.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5900.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5900.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c293.h4580_0
  have hr0 := hash_family_at F.c293.h4580_0 i hi
  have hr1 := hash_family_at F.c308.h4792_0 i hi
  have hr2 := hash_family_at F.c308.h4797_0 i hi
  have hr3 := hash_family_at F.c308.h4798_0 i hi
  have hr4 := hash_family_at F.c308.h4799_0 i hi
  have hr5 := hash_family_at F.c309.h4800_0 i hi
  have hr6 := hash_family_at F.c371.h5897_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4580_0 c, parallel_sequential_generatedRoot_79_706.w_4792_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4797_0 c, parallel_sequential_generatedRoot_79_706.w_4798_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4799_0 c, parallel_sequential_generatedRoot_79_706.w_4800_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5897_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 172. -/
theorem hash_label_operand_172 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5848.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5848.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5848.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c275.h4294_0
  have hr0 := hash_family_at F.c275.h4294_0 i hi
  have hr1 := hash_family_at F.c290.h4529_0 i hi
  have hr2 := hash_family_at F.c291.h4534_0 i hi
  have hr3 := hash_family_at F.c291.h4535_0 i hi
  have hr4 := hash_family_at F.c291.h4536_0 i hi
  have hr5 := hash_family_at F.c291.h4537_0 i hi
  have hr6 := hash_family_at F.c368.h5845_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4294_0 c, parallel_sequential_generatedRoot_79_706.w_4529_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4534_0 c, parallel_sequential_generatedRoot_79_706.w_4535_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4536_0 c, parallel_sequential_generatedRoot_79_706.w_4537_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5845_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 173. -/
theorem hash_label_operand_173 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5904.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5904.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5904.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c293.h4578_0
  have hr0 := hash_family_at F.c293.h4578_0 i hi
  have hr1 := hash_family_at F.c309.h4816_0 i hi
  have hr2 := hash_family_at F.c310.h4821_0 i hi
  have hr3 := hash_family_at F.c310.h4822_0 i hi
  have hr4 := hash_family_at F.c310.h4823_0 i hi
  have hr5 := hash_family_at F.c310.h4824_0 i hi
  have hr6 := hash_family_at F.c371.h5901_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4578_0 c, parallel_sequential_generatedRoot_79_706.w_4816_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4821_0 c, parallel_sequential_generatedRoot_79_706.w_4822_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4823_0 c, parallel_sequential_generatedRoot_79_706.w_4824_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5901_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 174. -/
theorem hash_label_operand_174 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5852.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5852.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5852.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c275.h4292_0
  have hr0 := hash_family_at F.c275.h4292_0 i hi
  have hr1 := hash_family_at F.c292.h4553_0 i hi
  have hr2 := hash_family_at F.c292.h4558_0 i hi
  have hr3 := hash_family_at F.c292.h4559_0 i hi
  have hr4 := hash_family_at F.c292.h4560_0 i hi
  have hr5 := hash_family_at F.c293.h4561_0 i hi
  have hr6 := hash_family_at F.c368.h5849_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4292_0 c, parallel_sequential_generatedRoot_79_706.w_4553_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4558_0 c, parallel_sequential_generatedRoot_79_706.w_4559_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4560_0 c, parallel_sequential_generatedRoot_79_706.w_4561_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5849_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 175. -/
theorem hash_label_operand_175 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5908.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5908.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5908.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c293.h4576_0
  have hr0 := hash_family_at F.c293.h4576_0 i hi
  have hr1 := hash_family_at F.c311.h4840_0 i hi
  have hr2 := hash_family_at F.c312.h4845_0 i hi
  have hr3 := hash_family_at F.c312.h4846_0 i hi
  have hr4 := hash_family_at F.c312.h4847_0 i hi
  have hr5 := hash_family_at F.c312.h4848_0 i hi
  have hr6 := hash_family_at F.c371.h5905_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4576_0 c, parallel_sequential_generatedRoot_79_706.w_4840_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_4845_0 c, parallel_sequential_generatedRoot_79_706.w_4846_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_4847_0 c, parallel_sequential_generatedRoot_79_706.w_4848_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5905_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)

end Stage_evaluate
