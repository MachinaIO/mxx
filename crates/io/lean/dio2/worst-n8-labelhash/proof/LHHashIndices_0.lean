import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 528. -/
theorem hash_index_528 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_528_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h528_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_528, parallel_sequential_generatedRoot_79_528.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 529. -/
theorem hash_index_529 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_529_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h529_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_529, parallel_sequential_generatedRoot_79_529.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 530. -/
theorem hash_index_530 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_530_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h530_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_530, parallel_sequential_generatedRoot_79_530.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 531. -/
theorem hash_index_531 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_531_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h531_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_531, parallel_sequential_generatedRoot_79_531.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 532. -/
theorem hash_index_532 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_532_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h532_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_532, parallel_sequential_generatedRoot_79_532.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 533. -/
theorem hash_index_533 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_533_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h533_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_533, parallel_sequential_generatedRoot_79_533.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 534. -/
theorem hash_index_534 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_534_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h534_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_534, parallel_sequential_generatedRoot_79_534.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 535. -/
theorem hash_index_535 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_535_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h535_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_535, parallel_sequential_generatedRoot_79_535.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 536. -/
theorem hash_index_536 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_536_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h536_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_536, parallel_sequential_generatedRoot_79_536.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 537. -/
theorem hash_index_537 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_537_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h537_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_537, parallel_sequential_generatedRoot_79_537.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 538. -/
theorem hash_index_538 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_538_0 cS 0 = ((((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) + (64 * (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (320 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5))) (5)))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h538_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_538, parallel_sequential_generatedRoot_79_538.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 539. -/
theorem hash_index_539 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_539_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h539_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_539, parallel_sequential_generatedRoot_79_539.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 540. -/
theorem hash_index_540 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_540_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h540_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_540, parallel_sequential_generatedRoot_79_540.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 541. -/
theorem hash_index_541 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_541_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h541_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_541, parallel_sequential_generatedRoot_79_541.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 542. -/
theorem hash_index_542 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_542_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c26.h542_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_542, parallel_sequential_generatedRoot_79_542.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 543. -/
theorem hash_index_543 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_543_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h543_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_543, parallel_sequential_generatedRoot_79_543.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 544. -/
theorem hash_index_544 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_544_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h544_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_544, parallel_sequential_generatedRoot_79_544.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 545. -/
theorem hash_index_545 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_545_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h545_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_545, parallel_sequential_generatedRoot_79_545.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 546. -/
theorem hash_index_546 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_546_0 cS 0 = (((640 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h546_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_546, parallel_sequential_generatedRoot_79_546.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 547. -/
theorem hash_index_547 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_547_0 cS 0 = (((320 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h547_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_547, parallel_sequential_generatedRoot_79_547.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 548. -/
theorem hash_index_548 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_548_0 cS 0 = (((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h548_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_548, parallel_sequential_generatedRoot_79_548.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 549. -/
theorem hash_index_549 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_549_0 cS 0 = ((((1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344))) + (320 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h549_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_549, parallel_sequential_generatedRoot_79_549.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 550. -/
theorem hash_index_550 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_550_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h550_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_550, parallel_sequential_generatedRoot_79_550.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 551. -/
theorem hash_index_551 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_551_0 cS 0 = (((960 + (1600 * (Int.fdiv ((4 * (Int.ofNat 0))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((4 * (Int.ofNat 0))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c27.h551_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_551, parallel_sequential_generatedRoot_79_551.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
