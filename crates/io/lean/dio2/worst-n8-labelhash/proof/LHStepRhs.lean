import LHObfRefRhs0
import LHSitesStep
import LHLut1Bridge

/-!
# The transition RHS of the refreshing step in the evaluation

The step body's private product (`site_sequential_generatedRoot_79_468`) reads its RHS top rows
from the refreshing hash key (domain `(i_0, chunk)`) and its bottom rows at member `w_427` of two
published families. When those are the obfuscation's `refresh_rhs0` families at instance `x`
(`i_0 = x / 2`, `chunk = x mod 2`, `w_427 = x`), the slot satisfies the RHS relation.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **The RHS hypothesis of the step's private product** from the published RHS relation. -/
theorem step_rhs {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    {outputs : sequential_generatedRoot_79.OutputType}
    (hbody : sequential_generatedRoot_79.body backend hashModel params i_0 ctx.inputs outputs ctx.witness)
    {seed : ByteArray} {Fb0 Fb1 : Fin 2 → ExactMatrix modulus_0 8 1 25} {x : Fin 2}
    {tp y : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    (h82 : sequential_generatedRoot_79.w_82_0 ctx = seed) (hd0 : (Int.ofNat i_0) = Int.fdiv (x : Nat) 2)
    (h7 : sequential_generatedRoot_79.w_7_0 ctx = Int.fmod (x : Nat) 2)
    (h423 : sequential_generatedRoot_79.w_423_0 ctx = Fb0)
    (h429 : sequential_generatedRoot_79.w_429_0 ctx = Fb1)
    (h427 : sequential_generatedRoot_79.w_427_0 ctx = ((x : Nat) : Int))
    (hF : ∀ j : Fin 2, reducePoly modulus_0 8 tp •
        ![Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs0 hashModel seed (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) 0 0,
          Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs0 hashModel seed (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) 0 1] j +
        ![Fb0 x, Fb1 x] j = reducePoly modulus_0 8 (y * unitPair tp j) • G) :
    ∀ j : Fin 2, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_79_468.top ctx j +
      site_sequential_generatedRoot_79_468.bot ctx j =
        reducePoly modulus_0 8 (y * unitPair tp j) • G + reduceMatrix modulus_0 8 1 25 0 := by
  have F := sequential_generatedRoot_79.facts ctx hbody
  have htop : site_sequential_generatedRoot_79_468.top ctx =
      ![Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs0 hashModel (sequential_generatedRoot_79.w_82_0 ctx)
          (Int.ofNat i_0) (sequential_generatedRoot_79.w_7_0 ctx) 0 0,
        Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs0 hashModel (sequential_generatedRoot_79.w_82_0 ctx)
          (Int.ofNat i_0) (sequential_generatedRoot_79.w_7_0 ctx) 0 1] := rfl
  have hbot : site_sequential_generatedRoot_79_468.bot ctx = ![Fb0 x, Fb1 x] := by
    show ![sequential_generatedRoot_79.w_428_0 ctx, sequential_generatedRoot_79.w_430_0 ctx] = _
    rw [familyGetDynamic_at F.c19.h428_0, familyGetDynamic_at F.c19.h430_0, h427, h423, h429,
      familyAtInt_coe, familyAtInt_coe]
  intro j
  rw [htop, hbot, h82, hd0, h7, hF j]
  have hz : reduceMatrix modulus_0 8 1 25 0 = 0 := by
    funext r c
    simp [reduceMatrix]
  rw [hz, add_zero]

end Stage_evaluate
