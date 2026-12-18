import LHStepInput
import LHSite
import LHChainStep

/-!
# The refresh step's input

The step body (`sequential_generatedRoot_79`, step `i_0`) reads the step input `S_i` as its first
thirteen inputs (private one, state, labels, chain bits, helpers, `ONEPUB`, the anchor hint), the
same layout as the evaluation's final carry (`lastInput`). `refreshInput` is the step input
invariant on these wires; `slots_97` gives the PRF slot hypotheses of decoder `scope_97`'s chains
from it, given the decoder's input wires as the step body's.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **The step input invariant of the refresh step** on the step body's input wires. -/
abbrev refreshInput {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat} (sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    (G : ExactMatrix modulus_0 8 1 25) (sm tp : ErrorPoly 8) (z B : Nat)
    (labelPayload : Fin 1 → ErrorPoly 8) (anchor : Fin 2 → ExactMatrix modulus_0 8 1 54) : Prop :=
  StepInput hashModel (sequential_generatedRoot_79.w_345_0 sctx) (Int.ofNat i_0) G sm tp z B
    ![sequential_generatedRoot_79.w_95_0 sctx 0, sequential_generatedRoot_79.w_109_0 sctx 0]
    ![sequential_generatedRoot_79.w_434_0 sctx 0, sequential_generatedRoot_79.w_449_0 sctx 0]
    (fun r ↦ ![sequential_generatedRoot_79.w_58_0 sctx r, sequential_generatedRoot_79.w_65_0 sctx r])
    labelPayload
    ![sequential_generatedRoot_79.w_62_0 sctx 0, sequential_generatedRoot_79.w_67_0 sctx 0]
    (fun k ↦ ![sequential_generatedRoot_79.w_195_0 sctx k, sequential_generatedRoot_79.w_196_0 sctx k])
    anchor (sequential_generatedRoot_79.w_0_0 sctx 0)

/-- **The PRF slot inputs of decoder `scope_97`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_97.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_97.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_97.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_97.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_97.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_97.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_97.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_97.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_97.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_97.w_67_0 ctx 0, scope_97.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_97.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_97.w_71_0 ctx, scope_97.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_97.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_97.w_384_0 ctx, scope_97.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv

/-- **The PRF slot inputs of decoder `scope_98`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_98.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_98.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_98.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_98.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_98.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_98.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_98.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_98.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_98.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_98.w_67_0 ctx 0, scope_98.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_98.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_98.w_71_0 ctx, scope_98.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_98.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_98.w_384_0 ctx, scope_98.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv
/-- **The PRF slot inputs of decoder `scope_99`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_99.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_99.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_99.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_99.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_99.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_99.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_99.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_99.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_99.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_99.w_67_0 ctx 0, scope_99.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_99.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_99.w_71_0 ctx, scope_99.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_99.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_99.w_384_0 ctx, scope_99.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv
/-- **The PRF slot inputs of decoder `scope_100`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_100.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_100.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_100.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_100.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_100.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_100.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_100.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_100.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_100.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_100.w_67_0 ctx 0, scope_100.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_100.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_100.w_71_0 ctx, scope_100.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_100.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_100.w_384_0 ctx, scope_100.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv
/-- **The PRF slot inputs of decoder `scope_103`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_103.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_103.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_103.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_103.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_103.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_103.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_103.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_103.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_103.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_103.w_67_0 ctx 0, scope_103.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_103.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_103.w_71_0 ctx, scope_103.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_103.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_103.w_384_0 ctx, scope_103.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv
/-- **The PRF slot inputs of decoder `scope_104`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_104.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_104.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_104.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_104.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_104.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_104.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_104.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_104.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_104.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_104.w_67_0 ctx 0, scope_104.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_104.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_104.w_71_0 ctx, scope_104.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_104.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_104.w_384_0 ctx, scope_104.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv
/-- **The PRF slot inputs of decoder `scope_353`** from the step input: its label, `ONEPUB` and
private-one rows are the step input's. -/
theorem slots_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    {ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2}
    {sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput sctx G sm tp z B labelPayload anchor) {e : Nat} (he : labelPayload 0 = Xe e)
    (h340 : scope_353.w_340_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h351 : scope_353.w_351_0 ctx = sequential_generatedRoot_79.w_345_0 sctx)
    (h67 : scope_353.w_67_0 ctx = sequential_generatedRoot_79.w_58_0 sctx)
    (h73 : scope_353.w_73_0 ctx = sequential_generatedRoot_79.w_65_0 sctx)
    (h71 : scope_353.w_71_0 ctx = sequential_generatedRoot_79.w_62_0 sctx 0)
    (h75 : scope_353.w_75_0 ctx = sequential_generatedRoot_79.w_67_0 sctx 0)
    (h384 : scope_353.w_384_0 ctx = sequential_generatedRoot_79.w_95_0 sctx 0)
    (h396 : scope_353.w_396_0 ctx = sequential_generatedRoot_79.w_109_0 sctx 0) :
    Rel sm (rootKey hashModel (scope_353.w_340_0 ctx) tagLabel [.bytes wMember, .integer 0] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G)
      ![scope_353.w_67_0 ctx 0, scope_353.w_73_0 ctx 0] B ∧
    Rel sm (rootKey hashModel (scope_353.w_340_0 ctx) tagLabel [.bytes wMember, .integer 1] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![scope_353.w_71_0 ctx, scope_353.w_75_0 ctx] B ∧
    Rel sm (rootKey hashModel (scope_353.w_351_0 ctx) tagOnePrivate [] (Int.ofNat i_0))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G)
      ![scope_353.w_384_0 ctx, scope_353.w_396_0 ctx] B := by
  refine ⟨?_, ?_, ?_⟩
  · have h := S.label 0
    rw [he] at h
    rw [h340, h67, h73]
    exact h
  · rw [h340, h71, h75]
    exact S.pub
  · rw [h351, h384, h396]
    exact S.priv

end Stage_evaluate
