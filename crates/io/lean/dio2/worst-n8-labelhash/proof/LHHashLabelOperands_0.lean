import LHScaledHashSites
import LHHashRelAlgebra

/-! Generated actual normalized label hash operand reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual normalized operand read at label multiplication 0. -/
theorem hash_label_operand_0 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_4995.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_4995.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_4995.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h68_0
  have hr0 := hash_family_at F.c1.h68_0 i hi
  have hr1 := hash_family_at F.c2.h96_0 i hi
  have hr2 := hash_family_at F.c2.h108_0 i hi
  have hr3 := hash_family_at F.c2.h110_0 i hi
  have hr4 := hash_family_at F.c2.h112_0 i hi
  have hr5 := hash_family_at F.c2.h114_0 i hi
  have hr6 := hash_family_at F.c318.h4992_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_68_0 c, parallel_sequential_generatedRoot_79_706.w_96_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_108_0 c, parallel_sequential_generatedRoot_79_706.w_110_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_112_0 c, parallel_sequential_generatedRoot_79_706.w_114_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_4992_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 1. -/
theorem hash_label_operand_1 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_4999.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_4999.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_4999.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h66_0
  have hr0 := hash_family_at F.c1.h66_0 i hi
  have hr1 := hash_family_at F.c3.h130_0 i hi
  have hr2 := hash_family_at F.c4.h135_0 i hi
  have hr3 := hash_family_at F.c4.h136_0 i hi
  have hr4 := hash_family_at F.c4.h137_0 i hi
  have hr5 := hash_family_at F.c4.h138_0 i hi
  have hr6 := hash_family_at F.c318.h4996_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_66_0 c, parallel_sequential_generatedRoot_79_706.w_130_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_135_0 c, parallel_sequential_generatedRoot_79_706.w_136_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_137_0 c, parallel_sequential_generatedRoot_79_706.w_138_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_4996_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 2. -/
theorem hash_label_operand_2 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5003.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5003.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5003.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h64_0
  have hr0 := hash_family_at F.c1.h64_0 i hi
  have hr1 := hash_family_at F.c5.h154_0 i hi
  have hr2 := hash_family_at F.c6.h159_0 i hi
  have hr3 := hash_family_at F.c6.h160_0 i hi
  have hr4 := hash_family_at F.c6.h161_0 i hi
  have hr5 := hash_family_at F.c6.h162_0 i hi
  have hr6 := hash_family_at F.c318.h5000_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_64_0 c, parallel_sequential_generatedRoot_79_706.w_154_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_159_0 c, parallel_sequential_generatedRoot_79_706.w_160_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_161_0 c, parallel_sequential_generatedRoot_79_706.w_162_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5000_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 3. -/
theorem hash_label_operand_3 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5007.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5007.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5007.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h62_0
  have hr0 := hash_family_at F.c1.h62_0 i hi
  have hr1 := hash_family_at F.c7.h178_0 i hi
  have hr2 := hash_family_at F.c7.h183_0 i hi
  have hr3 := hash_family_at F.c7.h184_0 i hi
  have hr4 := hash_family_at F.c7.h185_0 i hi
  have hr5 := hash_family_at F.c7.h186_0 i hi
  have hr6 := hash_family_at F.c318.h5004_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_62_0 c, parallel_sequential_generatedRoot_79_706.w_178_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_183_0 c, parallel_sequential_generatedRoot_79_706.w_184_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_185_0 c, parallel_sequential_generatedRoot_79_706.w_186_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5004_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 4. -/
theorem hash_label_operand_4 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5011.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5011.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5011.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h60_0
  have hr0 := hash_family_at F.c1.h60_0 i hi
  have hr1 := hash_family_at F.c8.h202_0 i hi
  have hr2 := hash_family_at F.c9.h207_0 i hi
  have hr3 := hash_family_at F.c9.h208_0 i hi
  have hr4 := hash_family_at F.c9.h209_0 i hi
  have hr5 := hash_family_at F.c9.h210_0 i hi
  have hr6 := hash_family_at F.c318.h5008_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_60_0 c, parallel_sequential_generatedRoot_79_706.w_202_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_207_0 c, parallel_sequential_generatedRoot_79_706.w_208_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_209_0 c, parallel_sequential_generatedRoot_79_706.w_210_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5008_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 5. -/
theorem hash_label_operand_5 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5015.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5015.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5015.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h58_0
  have hr0 := hash_family_at F.c1.h58_0 i hi
  have hr1 := hash_family_at F.c10.h226_0 i hi
  have hr2 := hash_family_at F.c10.h231_0 i hi
  have hr3 := hash_family_at F.c11.h232_0 i hi
  have hr4 := hash_family_at F.c11.h233_0 i hi
  have hr5 := hash_family_at F.c11.h234_0 i hi
  have hr6 := hash_family_at F.c319.h5012_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_58_0 c, parallel_sequential_generatedRoot_79_706.w_226_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_231_0 c, parallel_sequential_generatedRoot_79_706.w_232_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_233_0 c, parallel_sequential_generatedRoot_79_706.w_234_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5012_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 6. -/
theorem hash_label_operand_6 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5019.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5019.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5019.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c1.h56_0
  have hr0 := hash_family_at F.c1.h56_0 i hi
  have hr1 := hash_family_at F.c12.h250_0 i hi
  have hr2 := hash_family_at F.c12.h255_0 i hi
  have hr3 := hash_family_at F.c12.h256_0 i hi
  have hr4 := hash_family_at F.c12.h257_0 i hi
  have hr5 := hash_family_at F.c12.h258_0 i hi
  have hr6 := hash_family_at F.c319.h5016_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_56_0 c, parallel_sequential_generatedRoot_79_706.w_250_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_255_0 c, parallel_sequential_generatedRoot_79_706.w_256_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_257_0 c, parallel_sequential_generatedRoot_79_706.w_258_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5016_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 7. -/
theorem hash_label_operand_7 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5023.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5023.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5023.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c0.h54_0
  have hr0 := hash_family_at F.c0.h54_0 i hi
  have hr1 := hash_family_at F.c13.h274_0 i hi
  have hr2 := hash_family_at F.c14.h279_0 i hi
  have hr3 := hash_family_at F.c14.h280_0 i hi
  have hr4 := hash_family_at F.c14.h281_0 i hi
  have hr5 := hash_family_at F.c14.h282_0 i hi
  have hr6 := hash_family_at F.c319.h5020_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_54_0 c, parallel_sequential_generatedRoot_79_706.w_274_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_279_0 c, parallel_sequential_generatedRoot_79_706.w_280_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_281_0 c, parallel_sequential_generatedRoot_79_706.w_282_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5020_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 8. -/
theorem hash_label_operand_8 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5027.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5027.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5027.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c0.h52_0
  have hr0 := hash_family_at F.c0.h52_0 i hi
  have hr1 := hash_family_at F.c15.h298_0 i hi
  have hr2 := hash_family_at F.c15.h303_0 i hi
  have hr3 := hash_family_at F.c16.h304_0 i hi
  have hr4 := hash_family_at F.c16.h305_0 i hi
  have hr5 := hash_family_at F.c16.h306_0 i hi
  have hr6 := hash_family_at F.c319.h5024_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_52_0 c, parallel_sequential_generatedRoot_79_706.w_298_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_303_0 c, parallel_sequential_generatedRoot_79_706.w_304_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_305_0 c, parallel_sequential_generatedRoot_79_706.w_306_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5024_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 9. -/
theorem hash_label_operand_9 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5031.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5031.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5031.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c0.h50_0
  have hr0 := hash_family_at F.c0.h50_0 i hi
  have hr1 := hash_family_at F.c17.h322_0 i hi
  have hr2 := hash_family_at F.c17.h327_0 i hi
  have hr3 := hash_family_at F.c17.h328_0 i hi
  have hr4 := hash_family_at F.c17.h329_0 i hi
  have hr5 := hash_family_at F.c17.h330_0 i hi
  have hr6 := hash_family_at F.c319.h5028_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_50_0 c, parallel_sequential_generatedRoot_79_706.w_322_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_327_0 c, parallel_sequential_generatedRoot_79_706.w_328_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_329_0 c, parallel_sequential_generatedRoot_79_706.w_330_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5028_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 10. -/
theorem hash_label_operand_10 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5035.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5035.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5035.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c0.h48_0
  have hr0 := hash_family_at F.c0.h48_0 i hi
  have hr1 := hash_family_at F.c18.h346_0 i hi
  have hr2 := hash_family_at F.c19.h351_0 i hi
  have hr3 := hash_family_at F.c19.h352_0 i hi
  have hr4 := hash_family_at F.c19.h353_0 i hi
  have hr5 := hash_family_at F.c19.h354_0 i hi
  have hr6 := hash_family_at F.c319.h5032_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_48_0 c, parallel_sequential_generatedRoot_79_706.w_346_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_351_0 c, parallel_sequential_generatedRoot_79_706.w_352_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_353_0 c, parallel_sequential_generatedRoot_79_706.w_354_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5032_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 11. -/
theorem hash_label_operand_11 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5050.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5050.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5050.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c21.h388_0
  have hr0 := hash_family_at F.c21.h388_0 i hi
  have hr1 := hash_family_at F.c21.h392_0 i hi
  have hr2 := hash_family_at F.c21.h397_0 i hi
  have hr3 := hash_family_at F.c22.h398_0 i hi
  have hr4 := hash_family_at F.c22.h399_0 i hi
  have hr5 := hash_family_at F.c22.h400_0 i hi
  have hr6 := hash_family_at F.c321.h5047_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_388_0 c, parallel_sequential_generatedRoot_79_706.w_392_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_397_0 c, parallel_sequential_generatedRoot_79_706.w_398_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_399_0 c, parallel_sequential_generatedRoot_79_706.w_400_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5047_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 12. -/
theorem hash_label_operand_12 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5054.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5054.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5054.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c21.h386_0
  have hr0 := hash_family_at F.c21.h386_0 i hi
  have hr1 := hash_family_at F.c23.h416_0 i hi
  have hr2 := hash_family_at F.c23.h421_0 i hi
  have hr3 := hash_family_at F.c23.h422_0 i hi
  have hr4 := hash_family_at F.c23.h423_0 i hi
  have hr5 := hash_family_at F.c23.h424_0 i hi
  have hr6 := hash_family_at F.c322.h5051_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_386_0 c, parallel_sequential_generatedRoot_79_706.w_416_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_421_0 c, parallel_sequential_generatedRoot_79_706.w_422_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_423_0 c, parallel_sequential_generatedRoot_79_706.w_424_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5051_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 13. -/
theorem hash_label_operand_13 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5058.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5058.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5058.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h384_0
  have hr0 := hash_family_at F.c20.h384_0 i hi
  have hr1 := hash_family_at F.c24.h440_0 i hi
  have hr2 := hash_family_at F.c25.h445_0 i hi
  have hr3 := hash_family_at F.c25.h446_0 i hi
  have hr4 := hash_family_at F.c25.h447_0 i hi
  have hr5 := hash_family_at F.c25.h448_0 i hi
  have hr6 := hash_family_at F.c322.h5055_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_384_0 c, parallel_sequential_generatedRoot_79_706.w_440_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_445_0 c, parallel_sequential_generatedRoot_79_706.w_446_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_447_0 c, parallel_sequential_generatedRoot_79_706.w_448_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5055_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 14. -/
theorem hash_label_operand_14 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5062.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5062.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5062.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h382_0
  have hr0 := hash_family_at F.c20.h382_0 i hi
  have hr1 := hash_family_at F.c26.h464_0 i hi
  have hr2 := hash_family_at F.c26.h469_0 i hi
  have hr3 := hash_family_at F.c27.h470_0 i hi
  have hr4 := hash_family_at F.c27.h471_0 i hi
  have hr5 := hash_family_at F.c27.h472_0 i hi
  have hr6 := hash_family_at F.c322.h5059_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_382_0 c, parallel_sequential_generatedRoot_79_706.w_464_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_469_0 c, parallel_sequential_generatedRoot_79_706.w_470_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_471_0 c, parallel_sequential_generatedRoot_79_706.w_472_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5059_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 15. -/
theorem hash_label_operand_15 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5066.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5066.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5066.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h380_0
  have hr0 := hash_family_at F.c20.h380_0 i hi
  have hr1 := hash_family_at F.c28.h488_0 i hi
  have hr2 := hash_family_at F.c28.h493_0 i hi
  have hr3 := hash_family_at F.c28.h494_0 i hi
  have hr4 := hash_family_at F.c28.h495_0 i hi
  have hr5 := hash_family_at F.c28.h496_0 i hi
  have hr6 := hash_family_at F.c322.h5063_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_380_0 c, parallel_sequential_generatedRoot_79_706.w_488_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_493_0 c, parallel_sequential_generatedRoot_79_706.w_494_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_495_0 c, parallel_sequential_generatedRoot_79_706.w_496_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5063_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 16. -/
theorem hash_label_operand_16 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5070.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5070.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5070.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h378_0
  have hr0 := hash_family_at F.c20.h378_0 i hi
  have hr1 := hash_family_at F.c29.h512_0 i hi
  have hr2 := hash_family_at F.c30.h517_0 i hi
  have hr3 := hash_family_at F.c30.h518_0 i hi
  have hr4 := hash_family_at F.c30.h519_0 i hi
  have hr5 := hash_family_at F.c30.h520_0 i hi
  have hr6 := hash_family_at F.c322.h5067_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_378_0 c, parallel_sequential_generatedRoot_79_706.w_512_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_517_0 c, parallel_sequential_generatedRoot_79_706.w_518_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_519_0 c, parallel_sequential_generatedRoot_79_706.w_520_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5067_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 17. -/
theorem hash_label_operand_17 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5074.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5074.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5074.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h376_0
  have hr0 := hash_family_at F.c20.h376_0 i hi
  have hr1 := hash_family_at F.c31.h536_0 i hi
  have hr2 := hash_family_at F.c31.h541_0 i hi
  have hr3 := hash_family_at F.c31.h542_0 i hi
  have hr4 := hash_family_at F.c32.h543_0 i hi
  have hr5 := hash_family_at F.c32.h544_0 i hi
  have hr6 := hash_family_at F.c322.h5071_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_376_0 c, parallel_sequential_generatedRoot_79_706.w_536_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_541_0 c, parallel_sequential_generatedRoot_79_706.w_542_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_543_0 c, parallel_sequential_generatedRoot_79_706.w_544_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5071_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 18. -/
theorem hash_label_operand_18 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5078.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5078.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5078.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h374_0
  have hr0 := hash_family_at F.c20.h374_0 i hi
  have hr1 := hash_family_at F.c33.h560_0 i hi
  have hr2 := hash_family_at F.c33.h565_0 i hi
  have hr3 := hash_family_at F.c33.h566_0 i hi
  have hr4 := hash_family_at F.c33.h567_0 i hi
  have hr5 := hash_family_at F.c33.h568_0 i hi
  have hr6 := hash_family_at F.c322.h5075_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_374_0 c, parallel_sequential_generatedRoot_79_706.w_560_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_565_0 c, parallel_sequential_generatedRoot_79_706.w_566_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_567_0 c, parallel_sequential_generatedRoot_79_706.w_568_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5075_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 19. -/
theorem hash_label_operand_19 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5082.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5082.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5082.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h372_0
  have hr0 := hash_family_at F.c20.h372_0 i hi
  have hr1 := hash_family_at F.c34.h584_0 i hi
  have hr2 := hash_family_at F.c35.h589_0 i hi
  have hr3 := hash_family_at F.c35.h590_0 i hi
  have hr4 := hash_family_at F.c35.h591_0 i hi
  have hr5 := hash_family_at F.c35.h592_0 i hi
  have hr6 := hash_family_at F.c322.h5079_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_372_0 c, parallel_sequential_generatedRoot_79_706.w_584_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_589_0 c, parallel_sequential_generatedRoot_79_706.w_590_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_591_0 c, parallel_sequential_generatedRoot_79_706.w_592_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5079_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 20. -/
theorem hash_label_operand_20 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5086.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5086.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5086.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h370_0
  have hr0 := hash_family_at F.c20.h370_0 i hi
  have hr1 := hash_family_at F.c36.h608_0 i hi
  have hr2 := hash_family_at F.c36.h613_0 i hi
  have hr3 := hash_family_at F.c36.h614_0 i hi
  have hr4 := hash_family_at F.c37.h615_0 i hi
  have hr5 := hash_family_at F.c37.h616_0 i hi
  have hr6 := hash_family_at F.c322.h5083_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_370_0 c, parallel_sequential_generatedRoot_79_706.w_608_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_613_0 c, parallel_sequential_generatedRoot_79_706.w_614_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_615_0 c, parallel_sequential_generatedRoot_79_706.w_616_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5083_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 21. -/
theorem hash_label_operand_21 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5090.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5090.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5090.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c20.h368_0
  have hr0 := hash_family_at F.c20.h368_0 i hi
  have hr1 := hash_family_at F.c37.h632_0 i hi
  have hr2 := hash_family_at F.c38.h637_0 i hi
  have hr3 := hash_family_at F.c38.h638_0 i hi
  have hr4 := hash_family_at F.c38.h639_0 i hi
  have hr5 := hash_family_at F.c38.h640_0 i hi
  have hr6 := hash_family_at F.c322.h5087_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_368_0 c, parallel_sequential_generatedRoot_79_706.w_632_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_637_0 c, parallel_sequential_generatedRoot_79_706.w_638_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_639_0 c, parallel_sequential_generatedRoot_79_706.w_640_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5087_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 22. -/
theorem hash_label_operand_22 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5107.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5107.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5107.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c40.h676_0
  have hr0 := hash_family_at F.c40.h676_0 i hi
  have hr1 := hash_family_at F.c40.h679_0 i hi
  have hr2 := hash_family_at F.c40.h682_0 i hi
  have hr3 := hash_family_at F.c40.h683_0 i hi
  have hr4 := hash_family_at F.c40.h684_0 i hi
  have hr5 := hash_family_at F.c40.h685_0 i hi
  have hr6 := hash_family_at F.c325.h5104_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_676_0 c, parallel_sequential_generatedRoot_79_706.w_679_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_682_0 c, parallel_sequential_generatedRoot_79_706.w_683_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_684_0 c, parallel_sequential_generatedRoot_79_706.w_685_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5104_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 23. -/
theorem hash_label_operand_23 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5163.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5163.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5163.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c58.h960_0
  have hr0 := hash_family_at F.c58.h960_0 i hi
  have hr1 := hash_family_at F.c59.h964_0 i hi
  have hr2 := hash_family_at F.c59.h969_0 i hi
  have hr3 := hash_family_at F.c59.h970_0 i hi
  have hr4 := hash_family_at F.c59.h971_0 i hi
  have hr5 := hash_family_at F.c60.h972_0 i hi
  have hr6 := hash_family_at F.c328.h5160_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_960_0 c, parallel_sequential_generatedRoot_79_706.w_964_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_969_0 c, parallel_sequential_generatedRoot_79_706.w_970_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_971_0 c, parallel_sequential_generatedRoot_79_706.w_972_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5160_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)

end Stage_evaluate
