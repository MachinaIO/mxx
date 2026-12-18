import Stage_evaluate_Facts
import LHLanes_Stage_evaluate
import LHSite

/-! Generated separately named actual first hash-state site contracts. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.Aa {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_43_0 ctx), (parallel_sequential_generatedRoot_79_526.w_53_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_69_0 ctx), (parallel_sequential_generatedRoot_79_526.w_73_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.ca {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_95_0 ctx), (parallel_sequential_generatedRoot_79_526.w_100_0 ctx)]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.As {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_23_0 ctx), (parallel_sequential_generatedRoot_79_526.w_49_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_59_0 ctx), (parallel_sequential_generatedRoot_79_526.w_65_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.cs {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_325_0 ctx), (parallel_sequential_generatedRoot_79_526.w_418_0 ctx)]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.payload {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : ExactMatrix modulus_0 8 1 1 :=
  (parallel_sequential_generatedRoot_79_526.w_349_0 ctx)

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.key {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_112_0 ctx), (parallel_sequential_generatedRoot_79_526.w_207_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_214_0 ctx), (parallel_sequential_generatedRoot_79_526.w_217_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_351.row {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_351_0 ctx), (parallel_sequential_generatedRoot_79_526.w_421_0 ctx)]

/-- The MulPublic site `hash_site_parallel_sequential_generatedRoot_79_526_351`. -/
theorem hash_site_parallel_sequential_generatedRoot_79_526_351 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 1) × Unit}
    (hbody : parallel_sequential_generatedRoot_79_526.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm α : ErrorPoly 8} {K : Nat} (hα : SmulGain α K) {Ba : Nat}
    (ha : Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_351.Aa ctx)
      (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G) (hash_site_parallel_sequential_generatedRoot_79_526_351.ca ctx) Ba)
    {ts : Fin 2 → ExactMatrix modulus_0 8 1 25} {Bs : Nat}
    (hs : Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_351.As ctx) ts (hash_site_parallel_sequential_generatedRoot_79_526_351.cs ctx) Bs)
    (hpayload : (hash_site_parallel_sequential_generatedRoot_79_526_351.payload ctx) = fun _ _ ↦ reducePoly modulus_0 8 α) :
    Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_351.key ctx) (fun j ↦ reducePoly modulus_0 8 α • ts j) (hash_site_parallel_sequential_generatedRoot_79_526_351.row ctx)
      ((25 + 25) * 8 * Ba * (L.base / 2) + K * Bs) := by
  have F := parallel_sequential_generatedRoot_79_526.facts ctx hbody
  have F4 := F.c4
  have F8 := F.c8
  have F9 := F.c9
  have F15 := F.c15
  have F18 := F.c18
  refine mul_public_facts (Y := ![(parallel_sequential_generatedRoot_79_526.w_326_0 ctx), (parallel_sequential_generatedRoot_79_526.w_419_0 ctx)]) (by norm_num) (by norm_num [modulus_0]) (by norm_num) L hL hexact hm hG hα ha hs hpayload
    (fun i t ↦ scope_127.lane hL hm (F4.h101_2 i) t)
    F4.h102_0 F4.h103_0 F4.h105_0 F4.h106_0 F4.h108_0 F4.h109_0
    (fun i current next hi h ↦ scope_1139.step hi h) F4.h111_2
    (fun k b ↦ ?_) (fun b ↦ ?_) (fun b ↦ ?_)
  · fin_cases k <;> fin_cases b
    · exact F4.h112_0
    · exact F8.h207_0
    · exact F8.h214_0
    · exact F9.h217_0
  · fin_cases b
    · exact F15.h326_0
    · exact F18.h419_0
  · fin_cases b <;> rfl

/-- The key blocks of the MulPublic site `hash_site_parallel_sequential_generatedRoot_79_526_351`. -/
theorem hash_site_parallel_sequential_generatedRoot_79_526_351_key {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 1) × Unit}
    (hbody : parallel_sequential_generatedRoot_79_526.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) :
    (hash_site_parallel_sequential_generatedRoot_79_526_351.key ctx) = fun k b ↦ MxxExponentLut.pairMul ((hash_site_parallel_sequential_generatedRoot_79_526_351.Aa ctx) k) (stackDigits (decOf L hm) ((hash_site_parallel_sequential_generatedRoot_79_526_351.As ctx) 0 b) ((hash_site_parallel_sequential_generatedRoot_79_526_351.As ctx) 1 b)) := by
  have F := parallel_sequential_generatedRoot_79_526.facts ctx hbody
  have F4 := F.c4
  have F8 := F.c8
  have F9 := F.c9
  refine action_key_facts (by norm_num) (decOf L hm) ![![(parallel_sequential_generatedRoot_79_526.w_43_0 ctx), (parallel_sequential_generatedRoot_79_526.w_53_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_69_0 ctx), (parallel_sequential_generatedRoot_79_526.w_73_0 ctx)]] ![(parallel_sequential_generatedRoot_79_526.w_95_0 ctx), (parallel_sequential_generatedRoot_79_526.w_100_0 ctx)] ![(parallel_sequential_generatedRoot_79_526.w_23_0 ctx), (parallel_sequential_generatedRoot_79_526.w_49_0 ctx)] ![(parallel_sequential_generatedRoot_79_526.w_59_0 ctx), (parallel_sequential_generatedRoot_79_526.w_65_0 ctx)]
    (fun i t ↦ scope_127.lane hL hm (F4.h101_2 i) t)
    F4.h102_0 F4.h103_0 F4.h105_0 F4.h106_0 F4.h108_0 F4.h109_0
    (fun i current next hi h ↦ scope_1139.step hi h) F4.h111_2 (fun k b ↦ ?_)
  fin_cases k <;> fin_cases b
  · exact F4.h112_0
  · exact F8.h207_0
  · exact F8.h214_0
  · exact F9.h217_0

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.Aa {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_136_0 ctx), (parallel_sequential_generatedRoot_79_526.w_140_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_144_0 ctx), (parallel_sequential_generatedRoot_79_526.w_148_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.ca {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_168_0 ctx), (parallel_sequential_generatedRoot_79_526.w_171_0 ctx)]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.As {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_23_0 ctx), (parallel_sequential_generatedRoot_79_526.w_49_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_59_0 ctx), (parallel_sequential_generatedRoot_79_526.w_65_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.cs {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_325_0 ctx), (parallel_sequential_generatedRoot_79_526.w_418_0 ctx)]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.payload {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : ExactMatrix modulus_0 8 1 1 :=
  (parallel_sequential_generatedRoot_79_526.w_378_0 ctx)

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.key {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_183_0 ctx), (parallel_sequential_generatedRoot_79_526.w_270_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_282_0 ctx), (parallel_sequential_generatedRoot_79_526.w_294_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_380.row {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_380_0 ctx), (parallel_sequential_generatedRoot_79_526.w_428_0 ctx)]

/-- The MulPublic site `hash_site_parallel_sequential_generatedRoot_79_526_380`. -/
theorem hash_site_parallel_sequential_generatedRoot_79_526_380 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 1) × Unit}
    (hbody : parallel_sequential_generatedRoot_79_526.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm α : ErrorPoly 8} {K : Nat} (hα : SmulGain α K) {Ba : Nat}
    (ha : Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_380.Aa ctx)
      (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G) (hash_site_parallel_sequential_generatedRoot_79_526_380.ca ctx) Ba)
    {ts : Fin 2 → ExactMatrix modulus_0 8 1 25} {Bs : Nat}
    (hs : Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_380.As ctx) ts (hash_site_parallel_sequential_generatedRoot_79_526_380.cs ctx) Bs)
    (hpayload : (hash_site_parallel_sequential_generatedRoot_79_526_380.payload ctx) = fun _ _ ↦ reducePoly modulus_0 8 α) :
    Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_380.key ctx) (fun j ↦ reducePoly modulus_0 8 α • ts j) (hash_site_parallel_sequential_generatedRoot_79_526_380.row ctx)
      ((25 + 25) * 8 * Ba * (L.base / 2) + K * Bs) := by
  have F := parallel_sequential_generatedRoot_79_526.facts ctx hbody
  have F6 := F.c6
  have F7 := F.c7
  have F11 := F.c11
  have F12 := F.c12
  have F13 := F.c13
  have F16 := F.c16
  have F18 := F.c18
  refine mul_public_facts (Y := ![(parallel_sequential_generatedRoot_79_526.w_356_0 ctx), (parallel_sequential_generatedRoot_79_526.w_426_0 ctx)]) (by norm_num) (by norm_num [modulus_0]) (by norm_num) L hL hexact hm hG hα ha hs hpayload
    (fun i t ↦ scope_128.lane hL hm (F6.h172_2 i) t)
    F6.h173_0 F7.h174_0 F7.h176_0 F7.h177_0 F7.h179_0 F7.h180_0
    (fun i current next hi h ↦ scope_1140.step hi h) F7.h182_2
    (fun k b ↦ ?_) (fun b ↦ ?_) (fun b ↦ ?_)
  · fin_cases k <;> fin_cases b
    · exact F7.h183_0
    · exact F11.h270_0
    · exact F12.h282_0
    · exact F13.h294_0
  · fin_cases b
    · exact F16.h356_0
    · exact F18.h426_0
  · fin_cases b <;> rfl

/-- The key blocks of the MulPublic site `hash_site_parallel_sequential_generatedRoot_79_526_380`. -/
theorem hash_site_parallel_sequential_generatedRoot_79_526_380_key {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 1) × Unit}
    (hbody : parallel_sequential_generatedRoot_79_526.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) :
    (hash_site_parallel_sequential_generatedRoot_79_526_380.key ctx) = fun k b ↦ MxxExponentLut.pairMul ((hash_site_parallel_sequential_generatedRoot_79_526_380.Aa ctx) k) (stackDigits (decOf L hm) ((hash_site_parallel_sequential_generatedRoot_79_526_380.As ctx) 0 b) ((hash_site_parallel_sequential_generatedRoot_79_526_380.As ctx) 1 b)) := by
  have F := parallel_sequential_generatedRoot_79_526.facts ctx hbody
  have F6 := F.c6
  have F7 := F.c7
  have F11 := F.c11
  have F12 := F.c12
  have F13 := F.c13
  refine action_key_facts (by norm_num) (decOf L hm) ![![(parallel_sequential_generatedRoot_79_526.w_136_0 ctx), (parallel_sequential_generatedRoot_79_526.w_140_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_144_0 ctx), (parallel_sequential_generatedRoot_79_526.w_148_0 ctx)]] ![(parallel_sequential_generatedRoot_79_526.w_168_0 ctx), (parallel_sequential_generatedRoot_79_526.w_171_0 ctx)] ![(parallel_sequential_generatedRoot_79_526.w_23_0 ctx), (parallel_sequential_generatedRoot_79_526.w_49_0 ctx)] ![(parallel_sequential_generatedRoot_79_526.w_59_0 ctx), (parallel_sequential_generatedRoot_79_526.w_65_0 ctx)]
    (fun i t ↦ scope_128.lane hL hm (F6.h172_2 i) t)
    F6.h173_0 F7.h174_0 F7.h176_0 F7.h177_0 F7.h179_0 F7.h180_0
    (fun i current next hi h ↦ scope_1140.step hi h) F7.h182_2 (fun k b ↦ ?_)
  fin_cases k <;> fin_cases b
  · exact F7.h183_0
  · exact F11.h270_0
  · exact F12.h282_0
  · exact F13.h294_0

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.Aa {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_206_0 ctx), (parallel_sequential_generatedRoot_79_526.w_213_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_223_0 ctx), (parallel_sequential_generatedRoot_79_526.w_227_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.ca {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_247_0 ctx), (parallel_sequential_generatedRoot_79_526.w_250_0 ctx)]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.As {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_114_0 ctx), (parallel_sequential_generatedRoot_79_526.w_209_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_216_0 ctx), (parallel_sequential_generatedRoot_79_526.w_219_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.cs {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_353_0 ctx), (parallel_sequential_generatedRoot_79_526.w_423_0 ctx)]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.payload {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : ExactMatrix modulus_0 8 1 1 :=
  (parallel_sequential_generatedRoot_79_526.w_406_0 ctx)

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.key {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![(parallel_sequential_generatedRoot_79_526.w_262_0 ctx), (parallel_sequential_generatedRoot_79_526.w_274_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_286_0 ctx), (parallel_sequential_generatedRoot_79_526.w_298_0 ctx)]]

noncomputable abbrev hash_site_parallel_sequential_generatedRoot_79_526_408.row {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) : Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![(parallel_sequential_generatedRoot_79_526.w_408_0 ctx), (parallel_sequential_generatedRoot_79_526.w_434_0 ctx)]

/-- The MulPublic site `hash_site_parallel_sequential_generatedRoot_79_526_408`. -/
theorem hash_site_parallel_sequential_generatedRoot_79_526_408 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 1) × Unit}
    (hbody : parallel_sequential_generatedRoot_79_526.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm α : ErrorPoly 8} {K : Nat} (hα : SmulGain α K) {Ba : Nat}
    (ha : Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_408.Aa ctx)
      (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G) (hash_site_parallel_sequential_generatedRoot_79_526_408.ca ctx) Ba)
    {ts : Fin 2 → ExactMatrix modulus_0 8 1 25} {Bs : Nat}
    (hs : Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_408.As ctx) ts (hash_site_parallel_sequential_generatedRoot_79_526_408.cs ctx) Bs)
    (hpayload : (hash_site_parallel_sequential_generatedRoot_79_526_408.payload ctx) = fun _ _ ↦ reducePoly modulus_0 8 α) :
    Rel sm (hash_site_parallel_sequential_generatedRoot_79_526_408.key ctx) (fun j ↦ reducePoly modulus_0 8 α • ts j) (hash_site_parallel_sequential_generatedRoot_79_526_408.row ctx)
      ((25 + 25) * 8 * Ba * (L.base / 2) + K * Bs) := by
  have F := parallel_sequential_generatedRoot_79_526.facts ctx hbody
  have F10 := F.c10
  have F11 := F.c11
  have F12 := F.c12
  have F13 := F.c13
  have F14 := F.c14
  have F16 := F.c16
  have F18 := F.c18
  refine mul_public_facts (Y := ![(parallel_sequential_generatedRoot_79_526.w_384_0 ctx), (parallel_sequential_generatedRoot_79_526.w_432_0 ctx)]) (by norm_num) (by norm_num [modulus_0]) (by norm_num) L hL hexact hm hG hα ha hs hpayload
    (fun i t ↦ scope_129.lane hL hm (F10.h251_2 i) t)
    F10.h252_0 F10.h253_0 F10.h255_0 F10.h256_0 F10.h258_0 F10.h259_0
    (fun i current next hi h ↦ scope_1141.step hi h) F11.h261_2
    (fun k b ↦ ?_) (fun b ↦ ?_) (fun b ↦ ?_)
  · fin_cases k <;> fin_cases b
    · exact F11.h262_0
    · exact F12.h274_0
    · exact F13.h286_0
    · exact F14.h298_0
  · fin_cases b
    · exact F16.h384_0
    · exact F18.h432_0
  · fin_cases b <;> rfl

/-- The key blocks of the MulPublic site `hash_site_parallel_sequential_generatedRoot_79_526_408`. -/
theorem hash_site_parallel_sequential_generatedRoot_79_526_408_key {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel} {params : Params} {i_0 : Nat} {i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_526.Ctx backend hashModel params i_0 i_1) {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 1) × Unit}
    (hbody : parallel_sequential_generatedRoot_79_526.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) :
    (hash_site_parallel_sequential_generatedRoot_79_526_408.key ctx) = fun k b ↦ MxxExponentLut.pairMul ((hash_site_parallel_sequential_generatedRoot_79_526_408.Aa ctx) k) (stackDigits (decOf L hm) ((hash_site_parallel_sequential_generatedRoot_79_526_408.As ctx) 0 b) ((hash_site_parallel_sequential_generatedRoot_79_526_408.As ctx) 1 b)) := by
  have F := parallel_sequential_generatedRoot_79_526.facts ctx hbody
  have F10 := F.c10
  have F11 := F.c11
  have F12 := F.c12
  have F13 := F.c13
  have F14 := F.c14
  refine action_key_facts (by norm_num) (decOf L hm) ![![(parallel_sequential_generatedRoot_79_526.w_206_0 ctx), (parallel_sequential_generatedRoot_79_526.w_213_0 ctx)], ![(parallel_sequential_generatedRoot_79_526.w_223_0 ctx), (parallel_sequential_generatedRoot_79_526.w_227_0 ctx)]] ![(parallel_sequential_generatedRoot_79_526.w_247_0 ctx), (parallel_sequential_generatedRoot_79_526.w_250_0 ctx)] ![(parallel_sequential_generatedRoot_79_526.w_114_0 ctx), (parallel_sequential_generatedRoot_79_526.w_209_0 ctx)] ![(parallel_sequential_generatedRoot_79_526.w_216_0 ctx), (parallel_sequential_generatedRoot_79_526.w_219_0 ctx)]
    (fun i t ↦ scope_129.lane hL hm (F10.h251_2 i) t)
    F10.h252_0 F10.h253_0 F10.h255_0 F10.h256_0 F10.h258_0 F10.h259_0
    (fun i current next hi h ↦ scope_1141.step hi h) F11.h261_2 (fun k b ↦ ?_)
  fin_cases k <;> fin_cases b
  · exact F11.h262_0
  · exact F12.h274_0
  · exact F13.h286_0
  · exact F14.h298_0

end Stage_evaluate
