import LHHashContext

/-! Generated actual parity indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Captured parity index from actual primitive loop 672. -/
theorem hash_index_672 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_672_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h672_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_672, parallel_sequential_generatedRoot_79_672.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 673. -/
theorem hash_index_673 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_673_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h673_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_673, parallel_sequential_generatedRoot_79_673.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 674. -/
theorem hash_index_674 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_674_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h674_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_674, parallel_sequential_generatedRoot_79_674.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 675. -/
theorem hash_index_675 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_675_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h675_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_675, parallel_sequential_generatedRoot_79_675.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 676. -/
theorem hash_index_676 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_676_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h676_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_676, parallel_sequential_generatedRoot_79_676.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 677. -/
theorem hash_index_677 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_677_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h677_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_677, parallel_sequential_generatedRoot_79_677.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 678. -/
theorem hash_index_678 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_678_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h678_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_678, parallel_sequential_generatedRoot_79_678.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 679. -/
theorem hash_index_679 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_679_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h679_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_679, parallel_sequential_generatedRoot_79_679.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 680. -/
theorem hash_index_680 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_680_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h680_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_680, parallel_sequential_generatedRoot_79_680.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 681. -/
theorem hash_index_681 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_681_0 cS 0 = ((((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((1 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((1 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h681_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_681, parallel_sequential_generatedRoot_79_681.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 682. -/
theorem hash_index_682 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_682_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h682_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_682, parallel_sequential_generatedRoot_79_682.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 683. -/
theorem hash_index_683 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_683_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h683_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_683, parallel_sequential_generatedRoot_79_683.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 684. -/
theorem hash_index_684 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_684_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h684_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_684, parallel_sequential_generatedRoot_79_684.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 685. -/
theorem hash_index_685 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_685_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h685_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_685, parallel_sequential_generatedRoot_79_685.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 686. -/
theorem hash_index_686 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_686_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c35.h686_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_686, parallel_sequential_generatedRoot_79_686.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 687. -/
theorem hash_index_687 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_687_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h687_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_687, parallel_sequential_generatedRoot_79_687.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 688. -/
theorem hash_index_688 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_688_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h688_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_688, parallel_sequential_generatedRoot_79_688.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 689. -/
theorem hash_index_689 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_689_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h689_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_689, parallel_sequential_generatedRoot_79_689.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 690. -/
theorem hash_index_690 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_690_0 cS 0 = (((320 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h690_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_690, parallel_sequential_generatedRoot_79_690.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 691. -/
theorem hash_index_691 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_691_0 cS 0 = (((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (64 * (Int.fmod ((4 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h691_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_691, parallel_sequential_generatedRoot_79_691.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 692. -/
theorem hash_index_692 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_692_0 cS 0 = ((((1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344))) + (320 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (64 * (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h692_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_692, parallel_sequential_generatedRoot_79_692.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 693. -/
theorem hash_index_693 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_693_0 cS 0 = (((1280 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h693_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_693, parallel_sequential_generatedRoot_79_693.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 694. -/
theorem hash_index_694 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_694_0 cS 0 = (((960 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h694_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_694, parallel_sequential_generatedRoot_79_694.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

/-- Captured parity index from actual primitive loop 695. -/
theorem hash_index_695 {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness) :
    sequential_generatedRoot_79.w_695_0 cS 0 = (((640 + (1600 * (Int.fdiv ((3 + (4 * (Int.ofNat 0)))) (1344)))) + (64 * (Int.fmod ((1 + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) (5)))) + (Int.fmod ((63 + (Int.fmod (((64 + (Int.fmod ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) + (-1 * (MxxIR.selectInt (((5 * (Int.fmod ((2 + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5))) + (Int.fmod (((2 + (3 * (Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (320)))) + (Int.fmod ((Int.fdiv ((Int.fmod ((3 + (4 * (Int.ofNat 0)))) (1344))) (64))) (5)))) (5)))) [(0), (1), (62), (28), (27), (36), (44), (6), (55), (20), (3), (10), (43), (25), (39), (41), (45), (15), (21), (8), (18), (2), (61), (56), (14)])))) (64)))) (64))) := by
  have h := (sequential_generatedRoot_79.facts cS hbS).c36.h695_0 (0 : Fin 1)
  norm_num [parallel_sequential_generatedRoot_79_695, parallel_sequential_generatedRoot_79_695.constraints_0, sequential_generatedRoot_79.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h

end Stage_evaluate
