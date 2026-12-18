import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 648. -/
theorem hash_index_648 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_648_0 cS 0 = ((((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h648_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_648, parallel_sequential_generatedRoot_79_648.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 649. -/
theorem hash_index_649 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_649_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h649_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_649, parallel_sequential_generatedRoot_79_649.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 650. -/
theorem hash_index_650 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_650_0 cS 0 = (((960 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h650_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_650, parallel_sequential_generatedRoot_79_650.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 651. -/
theorem hash_index_651 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_651_0 cS 0 = (((640 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h651_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_651, parallel_sequential_generatedRoot_79_651.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 652. -/
theorem hash_index_652 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_652_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h652_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_652, parallel_sequential_generatedRoot_79_652.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 653. -/
theorem hash_index_653 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_653_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h653_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_653, parallel_sequential_generatedRoot_79_653.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 654. -/
theorem hash_index_654 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_654_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h654_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_654, parallel_sequential_generatedRoot_79_654.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 655. -/
theorem hash_index_655 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_655_0 cS 0 = (((960 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h655_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_655, parallel_sequential_generatedRoot_79_655.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 656. -/
theorem hash_index_656 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_656_0 cS 0 = (((640 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h656_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_656, parallel_sequential_generatedRoot_79_656.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 657. -/
theorem hash_index_657 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_657_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h657_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_657, parallel_sequential_generatedRoot_79_657.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 658. -/
theorem hash_index_658 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_658_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h658_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_658, parallel_sequential_generatedRoot_79_658.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 659. -/
theorem hash_index_659 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_659_0 cS 0 = ((((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h659_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_659, parallel_sequential_generatedRoot_79_659.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 660. -/
theorem hash_index_660 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_660_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h660_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_660, parallel_sequential_generatedRoot_79_660.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 661. -/
theorem hash_index_661 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_661_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h661_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_661, parallel_sequential_generatedRoot_79_661.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 662. -/
theorem hash_index_662 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_662_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h662_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_662, parallel_sequential_generatedRoot_79_662.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 663. -/
theorem hash_index_663 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_663_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h663_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_663, parallel_sequential_generatedRoot_79_663.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 664. -/
theorem hash_index_664 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_664_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h664_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_664, parallel_sequential_generatedRoot_79_664.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 665. -/
theorem hash_index_665 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_665_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h665_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_665, parallel_sequential_generatedRoot_79_665.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 666. -/
theorem hash_index_666 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_666_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h666_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_666, parallel_sequential_generatedRoot_79_666.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 667. -/
theorem hash_index_667 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_667_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h667_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_667, parallel_sequential_generatedRoot_79_667.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 668. -/
theorem hash_index_668 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_668_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h668_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_668, parallel_sequential_generatedRoot_79_668.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 669. -/
theorem hash_index_669 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_669_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h669_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_669, parallel_sequential_generatedRoot_79_669.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 670. -/
theorem hash_index_670 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_670_0 cS 0 = ((((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) + (64 * (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (320 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5)))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c34.h670_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_670, parallel_sequential_generatedRoot_79_670.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 671. -/
theorem hash_index_671 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_671_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h671_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_671, parallel_sequential_generatedRoot_79_671.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
