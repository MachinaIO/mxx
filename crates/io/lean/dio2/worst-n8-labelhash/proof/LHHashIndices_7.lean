import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 696. -/
theorem hash_index_696 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_696_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h696_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_696, parallel_sequential_generatedRoot_79_696.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 697. -/
theorem hash_index_697 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_697_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h697_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_697, parallel_sequential_generatedRoot_79_697.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 698. -/
theorem hash_index_698 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_698_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h698_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_698, parallel_sequential_generatedRoot_79_698.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 699. -/
theorem hash_index_699 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_699_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h699_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_699, parallel_sequential_generatedRoot_79_699.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 700. -/
theorem hash_index_700 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_700_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h700_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_700, parallel_sequential_generatedRoot_79_700.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 701. -/
theorem hash_index_701 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_701_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h701_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_701, parallel_sequential_generatedRoot_79_701.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 702. -/
theorem hash_index_702 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_702_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h702_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_702, parallel_sequential_generatedRoot_79_702.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 703. -/
theorem hash_index_703 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_703_0 cS 0 = ((((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c37.h703_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_703, parallel_sequential_generatedRoot_79_703.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
