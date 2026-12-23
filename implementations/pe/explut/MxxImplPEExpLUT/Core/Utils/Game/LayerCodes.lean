import MxxImplPEExpLUT.Core.Utils.Game.Handlers
import MxxPrimitives.PECore.GrowingBranchingProgram

namespace AdvancedEncryption.PE.Generic
open SigabaNeo

/-- The growing-layer handler layout uses one byte per layer and one message bit. -/
def layerCodes {S n : ℕ} (hS : 0 < S) {σ : Type} {width : ℕ} (enc : Encode.FixedEnc σ width) :
    PE.Generic.Codes (PE.BranchingProgram.Growing.univ S hS n) σ where
  nA := 8*n
  nM := 1
  nS := width
  sig := enc
  len_attr := PE.BranchingProgram.Growing.attribute_length
  len_msg _ := rfl
  full_msg w hw := by match w, hw with | [b], _ => exact ⟨b,rfl⟩
  full_attr w hw := by
    let E := PE.BranchingProgram.Growing.encAttribute n
    let bits (x : PE.BranchingProgram.Growing.Attribute n) (i : Fin (8*n)) :=
      (E x)[i.val]'(by rw [PE.BranchingProgram.Growing.attribute_length]; exact i.isLt)
    have eq x : List.ofFn (bits x) = E x := List.ext_getElem
      (by simp [E,PE.BranchingProgram.Growing.attribute_length]) (fun _ _ _ => by simp [bits])
    have inj : Function.Injective bits := fun x y h => E.injective
      ((eq x).symm.trans ((congrArg List.ofFn h).trans (eq y)))
    have bij : Function.Bijective bits := by
      rw [Fintype.bijective_iff_injective_and_card]
      refine ⟨inj,?_⟩
      change Fintype.card (Fin n → Fin 256) = Fintype.card (Fin (8*n) → Bool)
      simp only [← Nat.card_eq_fintype_card,Nat.card_fun,Nat.card_fin,pow_mul]
      rw [Nat.card_eq_fintype_card,Fintype.card_bool,show (2 : ℕ)^8 = 256 by decide]
    obtain ⟨x,h⟩ := bij.2 (fun i => w[i.val]'(by rw [hw]; exact i.isLt))
    refine ⟨x,(eq x).symm.trans ?_⟩
    rw [h]
    exact List.ext_getElem (by simp [hw]) (fun _ _ _ => by simp)

end AdvancedEncryption.PE.Generic
