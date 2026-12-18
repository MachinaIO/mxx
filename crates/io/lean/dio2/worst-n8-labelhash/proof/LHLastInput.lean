import LHLast
import LHStepInput

/-!
# The last step from its step input

The hypotheses of `LHLast` about the rows of the step input `S_1` (the outputs of the refreshing
loop, root node `79`) follow from `StepInput` and the root facts that read them.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- A loop of one iteration runs its body once. -/
theorem iterRuns_one {S : Type} {body : Nat → S → S → Prop} {init final : S}
    (h : MxxIR.IterRuns body 1 init final) : body 0 init final := by
  obtain ⟨cur, h0, h1⟩ := MxxIR.IterRuns.step_of_succ h
  cases h0
  exact h1

/-- A sampled matrix is the hash model's sample. -/
theorem hashSample_eq {q n r c : Nat} {model : HashModel} {pre : Blob}
    {comps : List HashTagComponent} {key : ByteArray} {x : ExactMatrix q n r c}
    (h : hashSample model pre comps key x) : x = model.sample q n r c key (completeHashTag pre comps) :=
  h.2.2

end LHProof

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The exponent of the evaluator bit `x₀`: `2 bit`. -/
theorem xbit_exponent {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness) :
    generatedRoot.w_108_0 ctx = 2 * generatedRoot.w_101_0 ctx ∧
      generatedRoot.w_124_0 ctx = 2 * generatedRoot.w_101_0 ctx ∧
      generatedRoot.w_162_0 ctx = 2 * generatedRoot.w_101_0 ctx := by
  have F := generatedRoot.facts ctx hbody
  have h105 := iterRuns_one F.c0.h105_1
  have h121 := iterRuns_one F.c1.h121_1
  have h159 := iterRuns_one F.c2.h159_1
  simp only [sequential_generatedRoot_105, sequential_generatedRoot_105.constraints_0,
    sequential_generatedRoot_121, sequential_generatedRoot_121.constraints_0,
    sequential_generatedRoot_159, sequential_generatedRoot_159.constraints_0] at h105 h121 h159
  simp only [generatedRoot.w_108_0, generatedRoot.w_106_0, generatedRoot.w_107_0,
    generatedRoot.w_124_0, generatedRoot.w_122_0, generatedRoot.w_123_0, generatedRoot.w_118_0,
    generatedRoot.w_117_0, generatedRoot.w_162_0, generatedRoot.w_160_0, generatedRoot.w_161_0,
    generatedRoot.w_156_0, generatedRoot.w_155_0, generatedRoot.w_101_0, generatedRoot.w_100_0]
  simp only [Prod.mk.injEq] at h105 h121 h159
  rw [h105.2.1, h121.2.1, h159.2.1]
  simp [generatedRoot.w_103_0, generatedRoot.w_102_0, generatedRoot.w_104_0, generatedRoot.w_120_0,
    generatedRoot.w_119_0, generatedRoot.w_158_0, generatedRoot.w_157_0]

/-- The step input rows of the last step. -/
abbrev lastInput {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) (G : ExactMatrix modulus_0 8 1 25)
    (sm tp : ErrorPoly 8) (z B : Nat) (labelPayload : Fin 1 → ErrorPoly 8)
    (anchor : Fin 2 → ExactMatrix modulus_0 8 1 54) : Prop :=
  StepInput hashModel (generatedRoot.w_26_0 ctx) 1 G sm tp z B
    ![generatedRoot.w_79_0 ctx 0, generatedRoot.w_79_1 ctx 0]
    ![generatedRoot.w_79_2 ctx 0, generatedRoot.w_79_3 ctx 0]
    (fun r ↦ ![generatedRoot.w_79_4 ctx r, generatedRoot.w_79_5 ctx r]) labelPayload
    ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]
    (fun k ↦ ![generatedRoot.w_79_8 ctx k, generatedRoot.w_79_9 ctx k]) anchor
    (generatedRoot.w_79_12 ctx 0)

/-- The `ONEPUB` and `STATE` hypotheses of `last_fn` from the step input. -/
theorem last_fn_inputs {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) :
    Rel sm ![![generatedRoot.w_99_0 ctx, generatedRoot.w_110_0 ctx],
        ![generatedRoot.w_112_0 ctx, generatedRoot.w_114_0 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![generatedRoot.w_116_0 ctx, generatedRoot.w_126_0 ctx] B ∧
    Rel sm (site_generatedRoot_165.As ctx)
      (fun j ↦ reducePoly modulus_0 8 (Xe (2 * z) * unitPair tp j) • G)
      (site_generatedRoot_165.cs ctx) B := by
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have F2 := F.c2
  have F3 := F.c3
  constructor
  · have hk : ![![generatedRoot.w_99_0 ctx, generatedRoot.w_110_0 ctx],
        ![generatedRoot.w_112_0 ctx, generatedRoot.w_114_0 ctx]] =
        rootKey hashModel (generatedRoot.w_26_0 ctx) tagLabel [.bytes wMember, .integer 1] 1 := by
      rw [LHProof.hashSample_eq F0.h99_0, LHProof.hashSample_eq F0.h110_0, LHProof.hashSample_eq F0.h112_0,
        LHProof.hashSample_eq F0.h114_0]
      rfl
    have hr : ![generatedRoot.w_116_0 ctx, generatedRoot.w_126_0 ctx] =
        ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0] := by
      rw [familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0,
        familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0]
      rfl
    rw [hk, hr]
    exact S.pub
  · have hr : site_generatedRoot_165.cs ctx =
        ![generatedRoot.w_79_2 ctx 0, generatedRoot.w_79_3 ctx 0] := by
      simp only [site_generatedRoot_165.cs]
      rw [familyGetStatic_eq (k := 0) (by norm_num) F2.h153_0,
        familyGetStatic_eq (k := 0) (by norm_num) F3.h167_0]
      rfl
    rw [hr]
    exact S.state

end Stage_evaluate
