import LHObfPrfRef
import LHSite
import LHSitesStep

/-!
# The refresh decoders' PRF selector ciphertexts in the evaluation

A bucket slot of a refresh decoder reads its selector ciphertext's top rows from the RHS hash key
(member `s`, domain the step and chunk) and its bottom rows from the published families at
`off + s`, `off = K x` for the refreshing instance `x`. When the published members `K x + s`
satisfy `t top + bot = table[K x + s] (t, 1) G` (`Stage_obfuscate.prf_ref_*`), so does the slot
(`hsel_97_414`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **The stage-one smudge selector of decoder `scope_97`** (`site_scope_97_414`, RHS `RhsId(5)`). -/
theorem hsel_97_414 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {seed : ByteArray} {Fb0 Fb1 : Fin 176000 → ExactMatrix modulus_0 8 1 25} {tab : Fin 176000 → Int}
    {x : Fin 2} {tp : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    (h89 : scope_97.w_89_0 ctx = seed) (hd0 : (Int.ofNat i_0) = Int.fdiv (x : Nat) 2)
    (h90 : scope_97.w_90_0 ctx = Int.fmod (x : Nat) 2)
    (h374 : scope_97.w_374_0 ctx = Fb0) (h379 : scope_97.w_379_0 ctx = Fb1)
    (h375 : scope_97.w_375_0 ctx = 88000 * ((x : Nat) : Int))
    (hF : ∀ s : Int, 0 ≤ s → s < 88000 → ∀ j : Fin 2, reducePoly modulus_0 8 tp •
        ![Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs5 hashModel seed (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs5 hashModel seed (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
        ![familyAtInt Fb0 (88000 * ((x : Nat) : Int) + s), familyAtInt Fb1 (88000 * ((x : Nat) : Int) + s)] j =
        reducePoly modulus_0 8 (((familyAtInt tab (88000 * ((x : Nat) : Int) + s) : Int) : ErrorPoly 8) *
          unitPair tp j) • G)
    (hs : 0 ≤ scope_97.w_376_0 ctx ∧ scope_97.w_376_0 ctx < 88000) :
    ∀ j : Fin 2, reducePoly modulus_0 8 tp • site_scope_97_414.top ctx j + site_scope_97_414.bot ctx j =
      reducePoly modulus_0 8 (((familyAtInt tab (88000 * ((x : Nat) : Int) + scope_97.w_376_0 ctx) : Int) :
        ErrorPoly 8) * unitPair tp j) • G := by
  have F := (scope_97.facts ctx hbody).c23
  have htop : site_scope_97_414.top ctx =
      ![Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs5 hashModel (scope_97.w_89_0 ctx) (Int.ofNat i_0)
          (scope_97.w_90_0 ctx) (scope_97.w_376_0 ctx) 0,
        Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs5 hashModel (scope_97.w_89_0 ctx) (Int.ofNat i_0)
          (scope_97.w_90_0 ctx) (scope_97.w_376_0 ctx) 1] := rfl
  have hbot : site_scope_97_414.bot ctx =
      ![familyAtInt Fb0 (88000 * ((x : Nat) : Int) + scope_97.w_376_0 ctx),
        familyAtInt Fb1 (88000 * ((x : Nat) : Int) + scope_97.w_376_0 ctx)] := by
    show ![scope_97.w_378_0 ctx, scope_97.w_380_0 ctx] = _
    rw [familyGetDynamic_at F.h378_0, familyGetDynamic_at F.h380_0,
      show scope_97.w_377_0 ctx = scope_97.w_375_0 ctx + scope_97.w_376_0 ctx from rfl, h375, h374, h379]
  rw [htop, hbot, h89, hd0, h90]
  exact hF _ hs.1 hs.2

/-- **A one-hot selector pair**: slot relations at values `a`, `b` with `a + b = 1` and `a, b ≥ 0`
give the chain's selector hypothesis (`R1`/`R2` of `LHChainStep`). -/
theorem onehot_R {P0 P1 : Int → Prop} {a b : Int} (h0 : P0 a) (h1 : P1 b) (hab : a + b = 1)
    (ha : 0 ≤ a) (hb : 0 ≤ b) :
    ∃ sel : Nat → Int, P0 (sel 0) ∧ P1 (sel 1) ∧ ∃ k : Fin 2, sel k = 1 ∧ ∀ i : Fin 2, i ≠ k → sel i = 0 := by
  refine ⟨fun n ↦ if n = 0 then a else b, by simpa using h0, by simpa using h1, ?_⟩
  rcases (show (a = 1 ∧ b = 0) ∨ (a = 0 ∧ b = 1) by omega) with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact ⟨0, by simp, fun i hi ↦ by fin_cases i <;> simp_all⟩
  · exact ⟨1, by simp, fun i hi ↦ by fin_cases i <;> simp_all⟩

end Stage_evaluate
