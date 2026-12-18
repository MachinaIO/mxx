import LHScaledHashSites
import LHHashRelAlgebra

/-! Generated actual normalized label hash operand reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual normalized operand read at label multiplication 72. -/
theorem hash_label_operand_72 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5354.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5354.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5354.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c119.h1898_0
  have hr0 := hash_family_at F.c119.h1898_0 i hi
  have hr1 := hash_family_at F.c124.h1977_0 i hi
  have hr2 := hash_family_at F.c124.h1982_0 i hi
  have hr3 := hash_family_at F.c125.h1983_0 i hi
  have hr4 := hash_family_at F.c125.h1984_0 i hi
  have hr5 := hash_family_at F.c125.h1985_0 i hi
  have hr6 := hash_family_at F.c339.h5351_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1898_0 c, parallel_sequential_generatedRoot_79_706.w_1977_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_1982_0 c, parallel_sequential_generatedRoot_79_706.w_1983_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_1984_0 c, parallel_sequential_generatedRoot_79_706.w_1985_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5351_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 73. -/
theorem hash_label_operand_73 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5410.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5410.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5410.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c138.h2182_0
  have hr0 := hash_family_at F.c138.h2182_0 i hi
  have hr1 := hash_family_at F.c143.h2264_0 i hi
  have hr2 := hash_family_at F.c144.h2269_0 i hi
  have hr3 := hash_family_at F.c144.h2270_0 i hi
  have hr4 := hash_family_at F.c144.h2271_0 i hi
  have hr5 := hash_family_at F.c144.h2272_0 i hi
  have hr6 := hash_family_at F.c343.h5407_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2182_0 c, parallel_sequential_generatedRoot_79_706.w_2264_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2269_0 c, parallel_sequential_generatedRoot_79_706.w_2270_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2271_0 c, parallel_sequential_generatedRoot_79_706.w_2272_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5407_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 74. -/
theorem hash_label_operand_74 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5358.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5358.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5358.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c119.h1896_0
  have hr0 := hash_family_at F.c119.h1896_0 i hi
  have hr1 := hash_family_at F.c126.h2001_0 i hi
  have hr2 := hash_family_at F.c126.h2006_0 i hi
  have hr3 := hash_family_at F.c126.h2007_0 i hi
  have hr4 := hash_family_at F.c126.h2008_0 i hi
  have hr5 := hash_family_at F.c126.h2009_0 i hi
  have hr6 := hash_family_at F.c339.h5355_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1896_0 c, parallel_sequential_generatedRoot_79_706.w_2001_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2006_0 c, parallel_sequential_generatedRoot_79_706.w_2007_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2008_0 c, parallel_sequential_generatedRoot_79_706.w_2009_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5355_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 75. -/
theorem hash_label_operand_75 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5414.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5414.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5414.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c138.h2180_0
  have hr0 := hash_family_at F.c138.h2180_0 i hi
  have hr1 := hash_family_at F.c145.h2288_0 i hi
  have hr2 := hash_family_at F.c145.h2293_0 i hi
  have hr3 := hash_family_at F.c145.h2294_0 i hi
  have hr4 := hash_family_at F.c146.h2295_0 i hi
  have hr5 := hash_family_at F.c146.h2296_0 i hi
  have hr6 := hash_family_at F.c343.h5411_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2180_0 c, parallel_sequential_generatedRoot_79_706.w_2288_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2293_0 c, parallel_sequential_generatedRoot_79_706.w_2294_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2295_0 c, parallel_sequential_generatedRoot_79_706.w_2296_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5411_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 76. -/
theorem hash_label_operand_76 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5362.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5362.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5362.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c119.h1894_0
  have hr0 := hash_family_at F.c119.h1894_0 i hi
  have hr1 := hash_family_at F.c127.h2025_0 i hi
  have hr2 := hash_family_at F.c128.h2030_0 i hi
  have hr3 := hash_family_at F.c128.h2031_0 i hi
  have hr4 := hash_family_at F.c128.h2032_0 i hi
  have hr5 := hash_family_at F.c128.h2033_0 i hi
  have hr6 := hash_family_at F.c339.h5359_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1894_0 c, parallel_sequential_generatedRoot_79_706.w_2025_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2030_0 c, parallel_sequential_generatedRoot_79_706.w_2031_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2032_0 c, parallel_sequential_generatedRoot_79_706.w_2033_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5359_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 77. -/
theorem hash_label_operand_77 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5418.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5418.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5418.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c137.h2178_0
  have hr0 := hash_family_at F.c137.h2178_0 i hi
  have hr1 := hash_family_at F.c146.h2312_0 i hi
  have hr2 := hash_family_at F.c147.h2317_0 i hi
  have hr3 := hash_family_at F.c147.h2318_0 i hi
  have hr4 := hash_family_at F.c147.h2319_0 i hi
  have hr5 := hash_family_at F.c147.h2320_0 i hi
  have hr6 := hash_family_at F.c343.h5415_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2178_0 c, parallel_sequential_generatedRoot_79_706.w_2312_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2317_0 c, parallel_sequential_generatedRoot_79_706.w_2318_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2319_0 c, parallel_sequential_generatedRoot_79_706.w_2320_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5415_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 78. -/
theorem hash_label_operand_78 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5366.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5366.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5366.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c119.h1892_0
  have hr0 := hash_family_at F.c119.h1892_0 i hi
  have hr1 := hash_family_at F.c129.h2049_0 i hi
  have hr2 := hash_family_at F.c129.h2054_0 i hi
  have hr3 := hash_family_at F.c130.h2055_0 i hi
  have hr4 := hash_family_at F.c130.h2056_0 i hi
  have hr5 := hash_family_at F.c130.h2057_0 i hi
  have hr6 := hash_family_at F.c340.h5363_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1892_0 c, parallel_sequential_generatedRoot_79_706.w_2049_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2054_0 c, parallel_sequential_generatedRoot_79_706.w_2055_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2056_0 c, parallel_sequential_generatedRoot_79_706.w_2057_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5363_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 79. -/
theorem hash_label_operand_79 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5422.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5422.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5422.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c137.h2176_0
  have hr0 := hash_family_at F.c137.h2176_0 i hi
  have hr1 := hash_family_at F.c148.h2336_0 i hi
  have hr2 := hash_family_at F.c149.h2341_0 i hi
  have hr3 := hash_family_at F.c149.h2342_0 i hi
  have hr4 := hash_family_at F.c149.h2343_0 i hi
  have hr5 := hash_family_at F.c149.h2344_0 i hi
  have hr6 := hash_family_at F.c343.h5419_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2176_0 c, parallel_sequential_generatedRoot_79_706.w_2336_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2341_0 c, parallel_sequential_generatedRoot_79_706.w_2342_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2343_0 c, parallel_sequential_generatedRoot_79_706.w_2344_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5419_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 80. -/
theorem hash_label_operand_80 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5370.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5370.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5370.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c119.h1890_0
  have hr0 := hash_family_at F.c119.h1890_0 i hi
  have hr1 := hash_family_at F.c131.h2073_0 i hi
  have hr2 := hash_family_at F.c131.h2078_0 i hi
  have hr3 := hash_family_at F.c131.h2079_0 i hi
  have hr4 := hash_family_at F.c131.h2080_0 i hi
  have hr5 := hash_family_at F.c131.h2081_0 i hi
  have hr6 := hash_family_at F.c340.h5367_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1890_0 c, parallel_sequential_generatedRoot_79_706.w_2073_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2078_0 c, parallel_sequential_generatedRoot_79_706.w_2079_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2080_0 c, parallel_sequential_generatedRoot_79_706.w_2081_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5367_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 81. -/
theorem hash_label_operand_81 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5426.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5426.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5426.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c137.h2174_0
  have hr0 := hash_family_at F.c137.h2174_0 i hi
  have hr1 := hash_family_at F.c150.h2360_0 i hi
  have hr2 := hash_family_at F.c150.h2365_0 i hi
  have hr3 := hash_family_at F.c150.h2366_0 i hi
  have hr4 := hash_family_at F.c151.h2367_0 i hi
  have hr5 := hash_family_at F.c151.h2368_0 i hi
  have hr6 := hash_family_at F.c343.h5423_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2174_0 c, parallel_sequential_generatedRoot_79_706.w_2360_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2365_0 c, parallel_sequential_generatedRoot_79_706.w_2366_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2367_0 c, parallel_sequential_generatedRoot_79_706.w_2368_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5423_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 82. -/
theorem hash_label_operand_82 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5374.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5374.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5374.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c119.h1888_0
  have hr0 := hash_family_at F.c119.h1888_0 i hi
  have hr1 := hash_family_at F.c132.h2097_0 i hi
  have hr2 := hash_family_at F.c133.h2102_0 i hi
  have hr3 := hash_family_at F.c133.h2103_0 i hi
  have hr4 := hash_family_at F.c133.h2104_0 i hi
  have hr5 := hash_family_at F.c133.h2105_0 i hi
  have hr6 := hash_family_at F.c340.h5371_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1888_0 c, parallel_sequential_generatedRoot_79_706.w_2097_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2102_0 c, parallel_sequential_generatedRoot_79_706.w_2103_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2104_0 c, parallel_sequential_generatedRoot_79_706.w_2105_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5371_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 83. -/
theorem hash_label_operand_83 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5430.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5430.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5430.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c137.h2172_0
  have hr0 := hash_family_at F.c137.h2172_0 i hi
  have hr1 := hash_family_at F.c151.h2384_0 i hi
  have hr2 := hash_family_at F.c152.h2389_0 i hi
  have hr3 := hash_family_at F.c152.h2390_0 i hi
  have hr4 := hash_family_at F.c152.h2391_0 i hi
  have hr5 := hash_family_at F.c152.h2392_0 i hi
  have hr6 := hash_family_at F.c343.h5427_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2172_0 c, parallel_sequential_generatedRoot_79_706.w_2384_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2389_0 c, parallel_sequential_generatedRoot_79_706.w_2390_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2391_0 c, parallel_sequential_generatedRoot_79_706.w_2392_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5427_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 84. -/
theorem hash_label_operand_84 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5378.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5378.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5378.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c118.h1886_0
  have hr0 := hash_family_at F.c118.h1886_0 i hi
  have hr1 := hash_family_at F.c134.h2121_0 i hi
  have hr2 := hash_family_at F.c134.h2126_0 i hi
  have hr3 := hash_family_at F.c134.h2127_0 i hi
  have hr4 := hash_family_at F.c135.h2128_0 i hi
  have hr5 := hash_family_at F.c135.h2129_0 i hi
  have hr6 := hash_family_at F.c340.h5375_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1886_0 c, parallel_sequential_generatedRoot_79_706.w_2121_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2126_0 c, parallel_sequential_generatedRoot_79_706.w_2127_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2128_0 c, parallel_sequential_generatedRoot_79_706.w_2129_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5375_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 85. -/
theorem hash_label_operand_85 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5434.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5434.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5434.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c137.h2170_0
  have hr0 := hash_family_at F.c137.h2170_0 i hi
  have hr1 := hash_family_at F.c153.h2408_0 i hi
  have hr2 := hash_family_at F.c154.h2413_0 i hi
  have hr3 := hash_family_at F.c154.h2414_0 i hi
  have hr4 := hash_family_at F.c154.h2415_0 i hi
  have hr5 := hash_family_at F.c154.h2416_0 i hi
  have hr6 := hash_family_at F.c343.h5431_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2170_0 c, parallel_sequential_generatedRoot_79_706.w_2408_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2413_0 c, parallel_sequential_generatedRoot_79_706.w_2414_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2415_0 c, parallel_sequential_generatedRoot_79_706.w_2416_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5431_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 86. -/
theorem hash_label_operand_86 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5382.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5382.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5382.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c118.h1884_0
  have hr0 := hash_family_at F.c118.h1884_0 i hi
  have hr1 := hash_family_at F.c136.h2145_0 i hi
  have hr2 := hash_family_at F.c136.h2150_0 i hi
  have hr3 := hash_family_at F.c136.h2151_0 i hi
  have hr4 := hash_family_at F.c136.h2152_0 i hi
  have hr5 := hash_family_at F.c136.h2153_0 i hi
  have hr6 := hash_family_at F.c340.h5379_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1884_0 c, parallel_sequential_generatedRoot_79_706.w_2145_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2150_0 c, parallel_sequential_generatedRoot_79_706.w_2151_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2152_0 c, parallel_sequential_generatedRoot_79_706.w_2153_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5379_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 87. -/
theorem hash_label_operand_87 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5438.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5438.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5438.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c137.h2168_0
  have hr0 := hash_family_at F.c137.h2168_0 i hi
  have hr1 := hash_family_at F.c155.h2432_0 i hi
  have hr2 := hash_family_at F.c155.h2437_0 i hi
  have hr3 := hash_family_at F.c155.h2438_0 i hi
  have hr4 := hash_family_at F.c155.h2439_0 i hi
  have hr5 := hash_family_at F.c156.h2440_0 i hi
  have hr6 := hash_family_at F.c343.h5435_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2168_0 c, parallel_sequential_generatedRoot_79_706.w_2432_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2437_0 c, parallel_sequential_generatedRoot_79_706.w_2438_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2439_0 c, parallel_sequential_generatedRoot_79_706.w_2440_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5435_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 88. -/
theorem hash_label_operand_88 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5465.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5465.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5465.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2486_0
  have hr0 := hash_family_at F.c157.h2486_0 i hi
  have hr1 := hash_family_at F.c158.h2506_0 i hi
  have hr2 := hash_family_at F.c160.h2543_0 i hi
  have hr3 := hash_family_at F.c160.h2544_0 i hi
  have hr4 := hash_family_at F.c160.h2545_0 i hi
  have hr5 := hash_family_at F.c160.h2546_0 i hi
  have hr6 := hash_family_at F.c346.h5462_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2486_0 c, parallel_sequential_generatedRoot_79_706.w_2506_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2543_0 c, parallel_sequential_generatedRoot_79_706.w_2544_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2545_0 c, parallel_sequential_generatedRoot_79_706.w_2546_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5462_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 89. -/
theorem hash_label_operand_89 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5469.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5469.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5469.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2484_0
  have hr0 := hash_family_at F.c157.h2484_0 i hi
  have hr1 := hash_family_at F.c161.h2562_0 i hi
  have hr2 := hash_family_at F.c161.h2567_0 i hi
  have hr3 := hash_family_at F.c162.h2568_0 i hi
  have hr4 := hash_family_at F.c162.h2569_0 i hi
  have hr5 := hash_family_at F.c162.h2570_0 i hi
  have hr6 := hash_family_at F.c346.h5466_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2484_0 c, parallel_sequential_generatedRoot_79_706.w_2562_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2567_0 c, parallel_sequential_generatedRoot_79_706.w_2568_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2569_0 c, parallel_sequential_generatedRoot_79_706.w_2570_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5466_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 90. -/
theorem hash_label_operand_90 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5473.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5473.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5473.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2482_0
  have hr0 := hash_family_at F.c157.h2482_0 i hi
  have hr1 := hash_family_at F.c163.h2586_0 i hi
  have hr2 := hash_family_at F.c163.h2591_0 i hi
  have hr3 := hash_family_at F.c163.h2592_0 i hi
  have hr4 := hash_family_at F.c163.h2593_0 i hi
  have hr5 := hash_family_at F.c163.h2594_0 i hi
  have hr6 := hash_family_at F.c346.h5470_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2482_0 c, parallel_sequential_generatedRoot_79_706.w_2586_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2591_0 c, parallel_sequential_generatedRoot_79_706.w_2592_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2593_0 c, parallel_sequential_generatedRoot_79_706.w_2594_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5470_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 91. -/
theorem hash_label_operand_91 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5477.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5477.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5477.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2480_0
  have hr0 := hash_family_at F.c157.h2480_0 i hi
  have hr1 := hash_family_at F.c164.h2610_0 i hi
  have hr2 := hash_family_at F.c165.h2615_0 i hi
  have hr3 := hash_family_at F.c165.h2616_0 i hi
  have hr4 := hash_family_at F.c165.h2617_0 i hi
  have hr5 := hash_family_at F.c165.h2618_0 i hi
  have hr6 := hash_family_at F.c346.h5474_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2480_0 c, parallel_sequential_generatedRoot_79_706.w_2610_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2615_0 c, parallel_sequential_generatedRoot_79_706.w_2616_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2617_0 c, parallel_sequential_generatedRoot_79_706.w_2618_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5474_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 92. -/
theorem hash_label_operand_92 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5481.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5481.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5481.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2478_0
  have hr0 := hash_family_at F.c157.h2478_0 i hi
  have hr1 := hash_family_at F.c166.h2634_0 i hi
  have hr2 := hash_family_at F.c166.h2639_0 i hi
  have hr3 := hash_family_at F.c166.h2640_0 i hi
  have hr4 := hash_family_at F.c167.h2641_0 i hi
  have hr5 := hash_family_at F.c167.h2642_0 i hi
  have hr6 := hash_family_at F.c346.h5478_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2478_0 c, parallel_sequential_generatedRoot_79_706.w_2634_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2639_0 c, parallel_sequential_generatedRoot_79_706.w_2640_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2641_0 c, parallel_sequential_generatedRoot_79_706.w_2642_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5478_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 93. -/
theorem hash_label_operand_93 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5485.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5485.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5485.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2476_0
  have hr0 := hash_family_at F.c157.h2476_0 i hi
  have hr1 := hash_family_at F.c168.h2658_0 i hi
  have hr2 := hash_family_at F.c168.h2663_0 i hi
  have hr3 := hash_family_at F.c168.h2664_0 i hi
  have hr4 := hash_family_at F.c168.h2665_0 i hi
  have hr5 := hash_family_at F.c168.h2666_0 i hi
  have hr6 := hash_family_at F.c347.h5482_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2476_0 c, parallel_sequential_generatedRoot_79_706.w_2658_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2663_0 c, parallel_sequential_generatedRoot_79_706.w_2664_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2665_0 c, parallel_sequential_generatedRoot_79_706.w_2666_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5482_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 94. -/
theorem hash_label_operand_94 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5489.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5489.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5489.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2474_0
  have hr0 := hash_family_at F.c157.h2474_0 i hi
  have hr1 := hash_family_at F.c169.h2682_0 i hi
  have hr2 := hash_family_at F.c170.h2687_0 i hi
  have hr3 := hash_family_at F.c170.h2688_0 i hi
  have hr4 := hash_family_at F.c170.h2689_0 i hi
  have hr5 := hash_family_at F.c170.h2690_0 i hi
  have hr6 := hash_family_at F.c347.h5486_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2474_0 c, parallel_sequential_generatedRoot_79_706.w_2682_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2687_0 c, parallel_sequential_generatedRoot_79_706.w_2688_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2689_0 c, parallel_sequential_generatedRoot_79_706.w_2690_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5486_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
/-- Actual normalized operand read at label multiplication 95. -/
theorem hash_label_operand_95 {backend : BackendContext} {model : HashModel} {params : Params}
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
    ∃ i : Fin 1600, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5493.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      (scaled_site_parallel_sequential_generatedRoot_79_706_5493.ca c) B ∧
      scaled_site_parallel_sequential_generatedRoot_79_706_5493.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := parallel_sequential_generatedRoot_79_706.facts c hb
  obtain ⟨i, hi, _⟩ := F.c157.h2472_0
  have hr0 := hash_family_at F.c157.h2472_0 i hi
  have hr1 := hash_family_at F.c171.h2706_0 i hi
  have hr2 := hash_family_at F.c171.h2711_0 i hi
  have hr3 := hash_family_at F.c171.h2712_0 i hi
  have hr4 := hash_family_at F.c172.h2713_0 i hi
  have hr5 := hash_family_at F.c172.h2714_0 i hi
  have hr6 := hash_family_at F.c347.h5490_0 i hi
  refine ⟨i, ?_, ?_⟩
  · change Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2472_0 c, parallel_sequential_generatedRoot_79_706.w_2706_0 c],
        ![parallel_sequential_generatedRoot_79_706.w_2711_0 c, parallel_sequential_generatedRoot_79_706.w_2712_0 c]] _
        ![parallel_sequential_generatedRoot_79_706.w_2713_0 c, parallel_sequential_generatedRoot_79_706.w_2714_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      (parallel_sequential_generatedRoot_79_706.w_5490_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)

end Stage_evaluate
