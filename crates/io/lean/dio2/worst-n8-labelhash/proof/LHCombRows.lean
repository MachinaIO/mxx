import LHRefInput
import LHSamplerRows

/-!
# Shared combination rows of the refresh decoders

The public-one and hint errors come from the actual step input. The sampler
error comes from its chain relation. These witnesses are chosen before entering
any decoder's component, column, or prime loop, so they can be shared by all calls.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
open scoped BigOperators

/-- The shared public-one row selected by the step is component one of `S.pub`. -/
theorem comb_pub_wire {backend : BackendContext} {hashModel : HashModel} {params : Params}
    {i : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i) {out : _}
    (hb : sequential_generatedRoot_79.body backend hashModel params i ctx.inputs out ctx.witness) :
    sequential_generatedRoot_79.w_307_0 ctx = sequential_generatedRoot_79.w_67_0 ctx 0 := by
  have F := sequential_generatedRoot_79.facts ctx hb
  have hs := F.c18.h307_0
  norm_num only [sequential_generatedRoot_79.w_305_0, sequential_generatedRoot_79.w_304_0,
    sequential_generatedRoot_79.w_302_0, sequential_generatedRoot_79.w_303_0] at hs
  have h := select_two (by norm_num) (by norm_num) hs
  have h68 := familyGetStatic_eq (k := 0) (by norm_num) F.c1.h68_0
  simpa only [h68, Matrix.cons_val_one, Matrix.cons_val_fin_one] using h

/-- The public-one error and equation required by every decoder's `hg` premise. -/
theorem comb_pub_row {backend : BackendContext} {hashModel : HashModel} {params : Params}
    {i : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i) {out : _}
    (hb : sequential_generatedRoot_79.body backend hashModel params i ctx.inputs out ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {payload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput ctx G sm tp z B payload anchor) :
    ∃ e : ErrorMatrix 8 1 25, CoeffBound e B ∧
      sequential_generatedRoot_79.w_307_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ rootKey hashModel (sequential_generatedRoot_79.w_345_0 ctx) tagLabel
          [.bytes wMember, .integer 1] (Int.ofNat i) a 1) - G +
        reduceMatrix modulus_0 8 1 25 e := by
  obtain ⟨e, he, hc⟩ := S.pub
  refine ⟨e 1, he 1, ?_⟩
  rw [comb_pub_wire ctx hb]
  simpa [maskPart, unitPair] using hc 1

/-- The actual hint wire supplies one shared bounded anchor error to all decoder calls. -/
theorem comb_hint_row {backend : BackendContext} {hashModel : HashModel} {params : Params}
    {i : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i) {out : _}
    (hb : sequential_generatedRoot_79.body backend hashModel params i ctx.inputs out ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {payload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput ctx G sm tp z B payload anchor) :
    ∃ e : ErrorMatrix 8 1 54, CoeffBound e B ∧
      sequential_generatedRoot_79.w_1_0 ctx = maskPart (reducePoly modulus_0 8 sm) anchor +
        reduceMatrix modulus_0 8 1 54 e := by
  obtain ⟨e, he, hc⟩ := S.hint
  refine ⟨e, he, ?_⟩
  rw [familyGetStatic_eq (k := 0) (by norm_num)
    (sequential_generatedRoot_79.facts ctx hb).c0.h1_0]
  exact hc

/-- The actual sampler relation supplies a small next mask and its bounded shared row error. -/
theorem comb_sampler_row {backend : BackendContext} {hashModel : HashModel} {params : Params}
    {i : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm
      ![![sequential_generatedRoot_79.w_301_0 ctx, sequential_generatedRoot_79.w_301_1 ctx],
        ![sequential_generatedRoot_79.w_301_2 ctx, sequential_generatedRoot_79.w_301_3 ctx]]
      (∑ k : Fin 8, fun j ↦ reducePoly modulus_0 8
        (lutVal (fun a ↦ (Stage_obfuscate.table_r11 a : ErrorPoly 8)) (z k) *
          Xe (k : Nat) * unitPair tp j) • G)
      ![sequential_generatedRoot_79.w_301_4 ctx, sequential_generatedRoot_79.w_301_5 ctx] B) :
    ∃ (newMask : ErrorPoly 8) (e : ErrorMatrix 8 1 25),
      polyNorm newMask ≤ 1 ∧ CoeffBound e B ∧
      sequential_generatedRoot_79.w_301_5 ctx = maskPart (reducePoly modulus_0 8 sm)
        ![sequential_generatedRoot_79.w_301_1 ctx, sequential_generatedRoot_79.w_301_3 ctx] -
        reducePoly modulus_0 8 newMask • G + reduceMatrix modulus_0 8 1 25 e := by
  obtain ⟨z, hz⟩ := hchain
  obtain ⟨e, he, hc⟩ := sampler_second_row hz
  refine ⟨samplerMask z, e, samplerMask_bound z, he, ?_⟩
  simpa only [Matrix.cons_val_one, Matrix.cons_val_fin_one] using hc

/-- Key agreement transports the shared sampler source row to the obfuscation's key column. -/
theorem comb_sampler_agree {backend : BackendContext} {hashModel : HashModel} {params : Params}
    {i : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {B : Nat}
    {A : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25}
    (hkey : ![![sequential_generatedRoot_79.w_301_0 ctx,
        sequential_generatedRoot_79.w_301_1 ctx],
      ![sequential_generatedRoot_79.w_301_2 ctx, sequential_generatedRoot_79.w_301_3 ctx]] = A)
    (hchain : ∃ z : Fin 8 → Nat, Rel sm
      ![![sequential_generatedRoot_79.w_301_0 ctx, sequential_generatedRoot_79.w_301_1 ctx],
        ![sequential_generatedRoot_79.w_301_2 ctx, sequential_generatedRoot_79.w_301_3 ctx]]
      (∑ k : Fin 8, fun j ↦ reducePoly modulus_0 8
        (lutVal (fun a ↦ (Stage_obfuscate.table_r11 a : ErrorPoly 8)) (z k) *
          Xe (k : Nat) * unitPair tp j) • G)
      ![sequential_generatedRoot_79.w_301_4 ctx, sequential_generatedRoot_79.w_301_5 ctx] B) :
    ∃ (newMask : ErrorPoly 8) (e : ErrorMatrix 8 1 25),
      polyNorm newMask ≤ 1 ∧ CoeffBound e B ∧
      sequential_generatedRoot_79.w_301_5 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ A a 1) - reducePoly modulus_0 8 newMask • G +
          reduceMatrix modulus_0 8 1 25 e := by
  obtain ⟨newMask, e, hm, he, hc⟩ := comb_sampler_row ctx hchain
  refine ⟨newMask, e, hm, he, ?_⟩
  have hcol := congrArg (fun K ↦ fun a ↦ K a 1) hkey
  have hcol' : ![sequential_generatedRoot_79.w_301_1 ctx,
      sequential_generatedRoot_79.w_301_3 ctx] = (fun a ↦ A a 1) := by
    convert hcol using 1
    funext a
    fin_cases a <;> rfl
  rw [← hcol']
  exact hc

end Stage_evaluate
