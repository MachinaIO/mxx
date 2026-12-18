import LHRefreshOutput

/-! Actual-witness transport from the refreshed invariant to the last input. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- One actual refreshing body and its published outputs suffice for the final input. -/
theorem lastInput_of_refreshed_body {backend : BackendContext} {hashModel : HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    (w : sequential_generatedRoot_79.Witness)
    (hw : sequential_generatedRoot_79.body backend hashModel params 0 (refreshStepInputs ctx)
      (generatedRoot.w_79_0 ctx, generatedRoot.w_79_1 ctx, generatedRoot.w_79_2 ctx, generatedRoot.w_79_3 ctx, generatedRoot.w_79_4 ctx, generatedRoot.w_79_5 ctx, generatedRoot.w_79_6 ctx, generatedRoot.w_79_7 ctx, generatedRoot.w_79_8 ctx, generatedRoot.w_79_9 ctx, generatedRoot.w_79_10 ctx, generatedRoot.w_79_11 ctx, generatedRoot.w_79_12 ctx, generatedRoot.w_79_13 ctx, generatedRoot.w_79_14 ctx, ()) w)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {payload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (hS : refreshedInput (⟨refreshStepInputs ctx, w⟩ : sequential_generatedRoot_79.Ctx backend hashModel params 0) G sm tp z B payload anchor)
    (hp : ∀ r, sequential_generatedRoot_79.w_787_0 (⟨refreshStepInputs ctx, w⟩ : sequential_generatedRoot_79.Ctx backend hashModel params 0) r =
      fun _ _ ↦ reducePoly modulus_0 8 (payload r)) :
    lastInput ctx G sm tp z B payload anchor ∧
      ∀ r, generatedRoot.w_79_13 ctx r = fun _ _ ↦ reducePoly modulus_0 8 (payload r) := by
  let c : sequential_generatedRoot_79.Ctx backend hashModel params 0 := ⟨refreshStepInputs ctx, w⟩
  change refreshedInput c G sm tp z B payload anchor at hS
  change (∀ r, sequential_generatedRoot_79.w_787_0 c r =
    fun _ _ ↦ reducePoly modulus_0 8 (payload r)) at hp
  have hkey : sequential_generatedRoot_79.w_308_0 c = generatedRoot.w_26_0 ctx := rfl
  have hout := (sequential_generatedRoot_79.facts c hw).c40.hout
  dsimp only [sequential_generatedRoot_79.outs] at hout
  have e0 := congrArg (fun t ↦ t.1) hout
  have e1 := congrArg (fun t ↦ t.2.1) hout
  have e2 := congrArg (fun t ↦ t.2.2.1) hout
  have e3 := congrArg (fun t ↦ t.2.2.2.1) hout
  have e4 := congrArg (fun t ↦ t.2.2.2.2.1) hout
  have e5 := congrArg (fun t ↦ t.2.2.2.2.2.1) hout
  have e6 := congrArg (fun t ↦ t.2.2.2.2.2.2.1) hout
  have e7 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.1) hout
  have e8 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.1) hout
  have e9 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.2.1) hout
  have e10 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.2.2.1) hout
  have e11 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.2.2.2.1) hout
  have e12 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.2.2.2.2.1) hout
  have e13 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.2.2.2.2.2.1) hout
  have e14 := congrArg (fun t ↦ t.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1) hout
  dsimp only [] at e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14
  change sequential_generatedRoot_79.w_308_0 c = generatedRoot.w_26_0 ctx at hkey
  have eh := congrFun e12 0
  dsimp only [sequential_generatedRoot_79.w_786_0] at eh
  constructor
  · simpa only [lastInput, refreshedInput, hkey, Int.ofNat_zero, add_zero,
      ← e0, ← e1, ← e2, ← e3, ← e4, ← e5, ← e6, ← e7, ← e8, ← e9, ← e10, ← e11, ← e12, ← eh, sequential_generatedRoot_79.w_786_0] using hS
  · simpa only [← e13] using hp

end Stage_evaluate
