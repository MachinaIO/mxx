#!/usr/bin/env python3
"""Transport a refreshed invariant through one actual step's published outputs.

Retain the selected actual step witness instead of asking for the same integer
mask and payload witnesses for every possible implementation witness.
Usage: gen_lh_refresh_output_at.py
"""
from lh_nest import P
s=(P/'proof/LHRefreshOutput.lean').read_text()
a=s.index('theorem refresh_step_body');a=s.index('        (generatedRoot.w_79_0',a);b=s.index(' w ∧',a)
outputs=s[a:b].strip()
c='(⟨refreshStepInputs ctx, w⟩ : sequential_generatedRoot_79.Ctx backend hashModel params 0)'
text=f'''import LHRefreshOutput

/-! Actual-witness transport from the refreshed invariant to the last input. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- One actual refreshing body and its published outputs suffice for the final input. -/
theorem lastInput_of_refreshed_body {{backend : BackendContext}} {{hashModel : HashModel}}
    {{params : Params}} (ctx : generatedRoot.Ctx backend hashModel params)
    (w : sequential_generatedRoot_79.Witness)
    (hw : sequential_generatedRoot_79.body backend hashModel params 0 (refreshStepInputs ctx)
      {outputs} w)
    {{G : ExactMatrix modulus_0 8 1 25}} {{sm tp : ErrorPoly 8}} {{z B : Nat}}
    {{payload : Fin 1 → ErrorPoly 8}} {{anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}}
    (hS : refreshedInput {c} G sm tp z B payload anchor)
    (hp : ∀ r, sequential_generatedRoot_79.w_787_0 {c} r =
      fun _ _ ↦ reducePoly modulus_0 8 (payload r)) :
    lastInput ctx G sm tp z B payload anchor ∧
      ∀ r, generatedRoot.w_79_13 ctx r = fun _ _ ↦ reducePoly modulus_0 8 (payload r) := by
  let c : sequential_generatedRoot_79.Ctx backend hashModel params 0 := ⟨refreshStepInputs ctx, w⟩
  change refreshedInput c G sm tp z B payload anchor at hS
  change (∀ r, sequential_generatedRoot_79.w_787_0 c r =
    fun _ _ ↦ reducePoly modulus_0 8 (payload r)) at hp
  have hkey : sequential_generatedRoot_79.w_308_0 c = generatedRoot.w_26_0 ctx := rfl
'''
a=s.index('  have hout :=',s.index('theorem lastInput_of_refreshed'));b=s.index('\nend Stage_evaluate',a)
text+=s[a:b]+'\nend Stage_evaluate\n'
(P/'proof/LHRefreshOutputAt.lean').write_text(text)
print('Generated actual-witness last input boundary')
