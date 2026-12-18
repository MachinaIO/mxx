import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 576. -/
theorem hash_index_576 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_576_0 cS 0 = (((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h576_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_576, parallel_sequential_generatedRoot_79_576.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 577. -/
theorem hash_index_577 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_577_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h577_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_577, parallel_sequential_generatedRoot_79_577.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 578. -/
theorem hash_index_578 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_578_0 cS 0 = (((960 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h578_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_578, parallel_sequential_generatedRoot_79_578.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 579. -/
theorem hash_index_579 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_579_0 cS 0 = (((640 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h579_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_579, parallel_sequential_generatedRoot_79_579.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 580. -/
theorem hash_index_580 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_580_0 cS 0 = (((320 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h580_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_580, parallel_sequential_generatedRoot_79_580.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 581. -/
theorem hash_index_581 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_581_0 cS 0 = (((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h581_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_581, parallel_sequential_generatedRoot_79_581.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 582. -/
theorem hash_index_582 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_582_0 cS 0 = ((((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) + (64 * (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (320 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5)))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h582_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_582, parallel_sequential_generatedRoot_79_582.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 583. -/
theorem hash_index_583 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_583_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h583_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_583, parallel_sequential_generatedRoot_79_583.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 584. -/
theorem hash_index_584 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_584_0 cS 0 = (((960 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h584_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_584, parallel_sequential_generatedRoot_79_584.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 585. -/
theorem hash_index_585 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_585_0 cS 0 = (((640 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h585_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_585, parallel_sequential_generatedRoot_79_585.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 586. -/
theorem hash_index_586 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_586_0 cS 0 = (((320 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h586_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_586, parallel_sequential_generatedRoot_79_586.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 587. -/
theorem hash_index_587 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_587_0 cS 0 = (((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h587_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_587, parallel_sequential_generatedRoot_79_587.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 588. -/
theorem hash_index_588 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_588_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h588_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_588, parallel_sequential_generatedRoot_79_588.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 589. -/
theorem hash_index_589 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_589_0 cS 0 = (((960 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h589_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_589, parallel_sequential_generatedRoot_79_589.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 590. -/
theorem hash_index_590 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_590_0 cS 0 = (((640 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h590_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_590, parallel_sequential_generatedRoot_79_590.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 591. -/
theorem hash_index_591 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_591_0 cS 0 = (((320 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h591_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_591, parallel_sequential_generatedRoot_79_591.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 592. -/
theorem hash_index_592 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_592_0 cS 0 = (((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h592_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_592, parallel_sequential_generatedRoot_79_592.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 593. -/
theorem hash_index_593 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_593_0 cS 0 = ((((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h593_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_593, parallel_sequential_generatedRoot_79_593.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 594. -/
theorem hash_index_594 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_594_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h594_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_594, parallel_sequential_generatedRoot_79_594.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 595. -/
theorem hash_index_595 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_595_0 cS 0 = (((960 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h595_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_595, parallel_sequential_generatedRoot_79_595.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 596. -/
theorem hash_index_596 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_596_0 cS 0 = (((640 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h596_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_596, parallel_sequential_generatedRoot_79_596.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 597. -/
theorem hash_index_597 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_597_0 cS 0 = (((320 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h597_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_597, parallel_sequential_generatedRoot_79_597.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 598. -/
theorem hash_index_598 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_598_0 cS 0 = (((1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h598_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_598, parallel_sequential_generatedRoot_79_598.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 599. -/
theorem hash_index_599 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_599_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c30.h599_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_599, parallel_sequential_generatedRoot_79_599.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
