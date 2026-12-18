import LHDecStep353
import LHColumn

/-! The hint decoder's object source and both selected source keys are zero. -/
set_option autoImplicit false
namespace LHProof
open MxxRuntime

/-- Selection from two identical values preserves that value for every valid selector. -/
theorem select_two_same {α : Type} {i : Int} {x y : α} (h : select i [x, x] y) : y = x := by
  obtain ⟨p, _, rfl⟩ := h
  fin_cases p <;> rfl
end LHProof

namespace Stage_evaluate
open MxxRuntime LHProof

/-- The hint source is the zero row, independently of the column witness. -/
theorem hint_zero_source {backend : BackendContext} {model : HashModel} {params : Params}
    {i j : Nat} (c : parallel_sequential_generatedRoot_79_781.Ctx backend model params i j)
    {out : _}
    (hb : parallel_sequential_generatedRoot_79_781.body backend model params i j c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_781.w_29_0 c = 0 := by
  exact select_two_same (parallel_sequential_generatedRoot_79_781.facts c hb).c0.h29_0
end Stage_evaluate

namespace Stage_obfuscate
open MxxRuntime LHProof

/-- Both hint source key rows are zero, independently of the sample witness. -/
theorem hint_zero_source_keys {backend : BackendContext} {model : HashModel} {params : Params}
    {i j : Nat} (c : parallel_parallel_generatedRoot_100_197.Ctx backend model params i j)
    {out : _}
    (hb : parallel_parallel_generatedRoot_100_197.body backend model params i j c.inputs out c.witness) :
    parallel_parallel_generatedRoot_100_197.w_27_0 c = 0 ∧
      parallel_parallel_generatedRoot_100_197.w_236_0 c = 0 := by
  have F := parallel_parallel_generatedRoot_100_197.facts c hb
  exact ⟨select_two_same F.c1.h27_0, select_two_same F.c20.h236_0⟩
end Stage_obfuscate
