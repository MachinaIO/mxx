import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 624. -/
theorem hash_index_624 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_624_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h624_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_624, parallel_sequential_generatedRoot_79_624.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 625. -/
theorem hash_index_625 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_625_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h625_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_625, parallel_sequential_generatedRoot_79_625.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 626. -/
theorem hash_index_626 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_626_0 cS 0 = ((((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((Int.fmod (((3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)) + (5 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5))))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) + (64 * (Int.fmod (((3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (320 * (Int.fmod ((Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5))) (5)))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h626_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_626, parallel_sequential_generatedRoot_79_626.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 627. -/
theorem hash_index_627 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_627_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h627_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_627, parallel_sequential_generatedRoot_79_627.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 628. -/
theorem hash_index_628 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_628_0 cS 0 = (((960 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h628_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_628, parallel_sequential_generatedRoot_79_628.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 629. -/
theorem hash_index_629 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_629_0 cS 0 = (((640 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h629_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_629, parallel_sequential_generatedRoot_79_629.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 630. -/
theorem hash_index_630 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_630_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h630_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_630, parallel_sequential_generatedRoot_79_630.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 631. -/
theorem hash_index_631 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_631_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h631_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_631, parallel_sequential_generatedRoot_79_631.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 632. -/
theorem hash_index_632 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_632_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h632_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_632, parallel_sequential_generatedRoot_79_632.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 633. -/
theorem hash_index_633 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_633_0 cS 0 = (((960 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h633_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_633, parallel_sequential_generatedRoot_79_633.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 634. -/
theorem hash_index_634 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_634_0 cS 0 = (((640 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h634_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_634, parallel_sequential_generatedRoot_79_634.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 635. -/
theorem hash_index_635 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_635_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h635_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_635, parallel_sequential_generatedRoot_79_635.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 636. -/
theorem hash_index_636 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_636_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h636_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_636, parallel_sequential_generatedRoot_79_636.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 637. -/
theorem hash_index_637 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_637_0 cS 0 = ((((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h637_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_637, parallel_sequential_generatedRoot_79_637.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 638. -/
theorem hash_index_638 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_638_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c32.h638_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_638, parallel_sequential_generatedRoot_79_638.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 639. -/
theorem hash_index_639 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_639_0 cS 0 = (((960 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h639_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_639, parallel_sequential_generatedRoot_79_639.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 640. -/
theorem hash_index_640 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_640_0 cS 0 = (((640 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h640_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_640, parallel_sequential_generatedRoot_79_640.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 641. -/
theorem hash_index_641 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_641_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h641_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_641, parallel_sequential_generatedRoot_79_641.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 642. -/
theorem hash_index_642 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_642_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h642_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_642, parallel_sequential_generatedRoot_79_642.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 643. -/
theorem hash_index_643 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_643_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h643_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_643, parallel_sequential_generatedRoot_79_643.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 644. -/
theorem hash_index_644 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_644_0 cS 0 = (((960 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h644_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_644, parallel_sequential_generatedRoot_79_644.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 645. -/
theorem hash_index_645 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_645_0 cS 0 = (((640 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h645_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_645, parallel_sequential_generatedRoot_79_645.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 646. -/
theorem hash_index_646 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_646_0 cS 0 = (((320 + (1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h646_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_646, parallel_sequential_generatedRoot_79_646.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 647. -/
theorem hash_index_647 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_647_0 cS 0 = (((1600 * (Int.fdiv ((2 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((2 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c33.h647_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_647, parallel_sequential_generatedRoot_79_647.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
