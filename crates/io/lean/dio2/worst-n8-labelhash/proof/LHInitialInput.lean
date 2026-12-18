import LHInitialStateLabel
import LHInitialHelper
import LHInitialHint

/-! Assemble the initial step invariant on the actual obfuscation output families. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The initial invariant on the families published by the obfuscation. -/
abbrev initialInput {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) (G : ExactMatrix modulus_0 8 1 25)
    (sm tp : ErrorPoly 8) (z : Nat) (payload : Fin 1 → ErrorPoly 8) : Prop :=
  StepInput model (generatedRoot.w_1_0 ctx) 0 G sm tp z 1
    ![generatedRoot.w_40_0 ctx 0, generatedRoot.w_40_1 ctx 0]
    ![generatedRoot.w_45_0 ctx 0, generatedRoot.w_45_1 ctx 0]
    (fun r ↦ ![generatedRoot.w_47_0 ctx r, generatedRoot.w_47_1 ctx r]) payload
    ![generatedRoot.w_42_0 ctx 0, generatedRoot.w_42_1 ctx 0]
    (fun k ↦ ![generatedRoot.w_50_0 ctx k, generatedRoot.w_50_1 ctx k])
    (anchorRow (generatedRoot.w_0_0 ctx 0)) (generatedRoot.w_43_0 ctx 0)

/-- The actual initial ciphertexts satisfy every field of the bound-one invariant. -/
theorem initial_input {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) {out : generatedRoot.OutputType}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z : Nat}
    (hs : generatedRoot.w_37_0 ctx 0 0 = reducePoly modulus_0 8 sm)
    (ht : generatedRoot.w_38_0 ctx 0 0 = reducePoly modulus_0 8 tp)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (hz : 2 * z < 16) (hzi : generatedRoot.w_44_0 ctx = (z : Int))
    (e : Fin 1 → Nat) (he : ∀ r, e r < 16)
    (hei : ∀ r, generatedRoot.w_46_0 ctx r = (e r : Int)) :
    initialInput ctx G sm tp z (fun r ↦ Xe (e r)) := by
  have F := (generatedRoot.facts ctx hb).c1
  refine ⟨initial_priv hs ht hG (F.h40_1 0), ?_, ?_, ?_,
    initial_pub hs hG (F.h42_1 0), ?_, initial_hint hs (F.h43_0 0)⟩
  · have h := F.h45_1 0
    rw [hzi] at h
    exact initial_state hz hs ht hG h
  · intro r
    have h := F.h47_1 r
    rw [hei r] at h
    exact initial_label (he r) hs hG h
  · intro r
    exact ⟨e r, he r, rfl⟩
  · intro k
    exact initial_helper k hs hG (F.h50_1 k)

end Stage_obfuscate
