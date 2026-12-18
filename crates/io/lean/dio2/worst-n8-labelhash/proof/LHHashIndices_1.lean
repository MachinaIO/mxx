import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 552. -/
theorem hash_index_552 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_552_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h552_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_552, parallel_sequential_generatedRoot_79_552.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 553. -/
theorem hash_index_553 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_553_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h553_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_553, parallel_sequential_generatedRoot_79_553.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 554. -/
theorem hash_index_554 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_554_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h554_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_554, parallel_sequential_generatedRoot_79_554.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 555. -/
theorem hash_index_555 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_555_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h555_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_555, parallel_sequential_generatedRoot_79_555.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 556. -/
theorem hash_index_556 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_556_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h556_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_556, parallel_sequential_generatedRoot_79_556.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 557. -/
theorem hash_index_557 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_557_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h557_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_557, parallel_sequential_generatedRoot_79_557.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 558. -/
theorem hash_index_558 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_558_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h558_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_558, parallel_sequential_generatedRoot_79_558.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 559. -/
theorem hash_index_559 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_559_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h559_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_559, parallel_sequential_generatedRoot_79_559.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 560. -/
theorem hash_index_560 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_560_0 cS 0 = ((((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (320 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h560_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_560, parallel_sequential_generatedRoot_79_560.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 561. -/
theorem hash_index_561 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_561_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h561_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_561, parallel_sequential_generatedRoot_79_561.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 562. -/
theorem hash_index_562 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_562_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h562_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_562, parallel_sequential_generatedRoot_79_562.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 563. -/
theorem hash_index_563 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_563_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h563_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_563, parallel_sequential_generatedRoot_79_563.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 564. -/
theorem hash_index_564 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_564_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h564_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_564, parallel_sequential_generatedRoot_79_564.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 565. -/
theorem hash_index_565 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_565_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h565_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_565, parallel_sequential_generatedRoot_79_565.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 566. -/
theorem hash_index_566 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_566_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h566_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_566, parallel_sequential_generatedRoot_79_566.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 567. -/
theorem hash_index_567 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_567_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h567_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_567, parallel_sequential_generatedRoot_79_567.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 568. -/
theorem hash_index_568 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_568_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h568_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_568, parallel_sequential_generatedRoot_79_568.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 569. -/
theorem hash_index_569 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_569_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h569_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_569, parallel_sequential_generatedRoot_79_569.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 570. -/
theorem hash_index_570 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_570_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h570_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_570, parallel_sequential_generatedRoot_79_570.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 571. -/
theorem hash_index_571 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_571_0 cS 0 = ((((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (320 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h571_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_571, parallel_sequential_generatedRoot_79_571.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 572. -/
theorem hash_index_572 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_572_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h572_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_572, parallel_sequential_generatedRoot_79_572.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 573. -/
theorem hash_index_573 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_573_0 cS 0 = (((960 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h573_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_573, parallel_sequential_generatedRoot_79_573.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 574. -/
theorem hash_index_574 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_574_0 cS 0 = (((640 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c28.h574_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_574, parallel_sequential_generatedRoot_79_574.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 575. -/
theorem hash_index_575 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_575_0 cS 0 = (((320 + (1600 * (Int.fdiv ((1 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((1 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c29.h575_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_575, parallel_sequential_generatedRoot_79_575.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
