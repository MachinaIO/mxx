import LHSwitchCoef
import LHNoiseTarget
import LHLut1Bridge
import LHSitesStep

/-!
# The refresh decoders' switching ciphertexts in the evaluation

A refresh decoder's LUT reads branch `i` of its four switching families at `off + i`, where `off`
is `8 m` for the refreshing instance `m`. When the families are the obfuscation's published ones,
whose members `8 m + i` satisfy the LUT's switching relation (`Stage_obfuscate.refresh_switching_*`),
the LUT's `hswitch` hypothesis of `LHChainStep` holds (`hswitch_97_535`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

theorem readoutT_eq : readoutT = fun k ↦ ((Stage_obfuscate.table_r10 k : Int) : ErrorPoly 8) := by
  funext k
  fin_cases k <;> rfl

/-- **The smudge readout LUT of decoder `scope_97`** satisfies the chain's switching hypothesis when
its families are the published `r10` families of instance `m`. -/
theorem hswitch_97_535 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    {ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4}
    {F0 F1 F2 F3 : Fin 16 → ExactMatrix modulus_0 8 1 25} {m : Fin 2}
    (h329 : scope_97.w_329_0 ctx = F0) (h334 : scope_97.w_334_0 ctx = F1)
    (h336 : scope_97.w_336_0 ctx = F2) (h338 : scope_97.w_338_0 ctx = F3)
    (h330 : scope_97.w_330_0 ctx = 8 * ((m : Nat) : Int)) {tp : ErrorPoly 8}
    {G : ExactMatrix modulus_0 8 1 25}
    (hF : ∀ (i : Fin 8) (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat)
      (j : Fin 2), reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![F0 ⟨8 * m + i, by omega⟩, F1 ⟨8 * m + i, by omega⟩] j +
      ![F2 ⟨8 * m + i, by omega⟩, F3 ⟨8 * m + i, by omega⟩] j =
      Stage_obfuscate.coef_r10 i • (reducePoly modulus_0 8 (unitPair tp j) • G)) :
    ∀ (i : Fin 8) j, reducePoly modulus_0 8 (substT (luttotal_scope_97_535.index ctx i).toNat tp) •
        luttotal_scope_97_535.bAt ctx i 0 j + luttotal_scope_97_535.bAt ctx i 1 j =
      lutCoef readoutT i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  intro i j
  have hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat := by
    fin_cases i <;> decide
  have hs : substT (luttotal_scope_97_535.index ctx i).toNat tp =
      substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp := by
    show substT (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat tp = _
    rw [substT_eq hodd]
  have hidx : scope_97.w_330_0 ctx + ((i : Nat) : Int) = (((⟨8 * m + i, by omega⟩ : Fin 16) : Nat) : Int) := by
    rw [h330]
    push_cast
    ring
  have e : luttotal_scope_97_535.bAt ctx i = ![![F0 ⟨8 * m + i, by omega⟩, F1 ⟨8 * m + i, by omega⟩],
      ![F2 ⟨8 * m + i, by omega⟩, F3 ⟨8 * m + i, by omega⟩]] := by
    show ![![familyAtInt _ _, familyAtInt _ _], ![familyAtInt _ _, familyAtInt _ _]] = _
    rw [h329, h334, h336, h338, hidx, familyAtInt_coe, familyAtInt_coe, familyAtInt_coe, familyAtInt_coe]
  rw [hs, e, readoutT_eq, ← coef_r10_eq]
  have h := hF i hodd j
  fin_cases j <;> exact h

end Stage_evaluate
