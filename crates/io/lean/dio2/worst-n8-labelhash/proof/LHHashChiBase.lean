import LHHashPairs
import LHHashSigns

/-! Generated clear chi arithmetic on actual label wires. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
local notation "mxxNat8" => 904625697163682872125158399399175198226681342373069820760217620276403972497
/-- The actual parity accumulator starts from literal one. -/
theorem hash_chi_initial  {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs outS cS.witness)
    (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step 0 c.inputs out c.witness) : parallel_sequential_generatedRoot_79_706.w_6580_0 c = 1 := by
  have h := (parallel_sequential_generatedRoot_79_706.facts c hb).c413.h6580_0
  norm_num only [parallel_sequential_generatedRoot_79_706.w_6561_0, parallel_sequential_generatedRoot_79_706.w_6562_0, parallel_sequential_generatedRoot_79_706.w_6563_0, parallel_sequential_generatedRoot_79_706.w_6564_0, parallel_sequential_generatedRoot_79_706.w_6565_0, parallel_sequential_generatedRoot_79_706.w_6566_0, parallel_sequential_generatedRoot_79_706.w_6567_0, parallel_sequential_generatedRoot_79_706.w_6568_0, parallel_sequential_generatedRoot_79_706.w_6569_0, parallel_sequential_generatedRoot_79_706.w_6570_0, parallel_sequential_generatedRoot_79_706.w_6571_0, parallel_sequential_generatedRoot_79_706.w_70_0] at h
  obtain ⟨i, hi, ho⟩ := h
  change (i.val : Int) = 2 at hi
  have he : i = (⟨2, by decide⟩ : Fin 3) := Fin.ext (by exact_mod_cast hi)
  subst i
  exact ho

end Stage_evaluate
