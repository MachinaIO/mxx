import SigabaNeoStd.Lattices.RingLWEInst
import Mathlib.Data.Fintype.Card
import Mathlib.Data.List.NodupEquivFin
import SigabaNeoStd.Encode.Enum

namespace AdvancedEncryption.RingBTVW.Prog
open SigabaNeo.Encode SigabaNeo.Lattices Cslib

/-! ### The explicit reindexing -/

/-- **The position in the explicit enumeration**, as an equivalence with `Fin |α|`. -/
def enumFin (α : Type) [Enum α] [Fintype α] [DecidableEq α] : α ≃ Fin (Fintype.card α) :=
  (List.Nodup.getEquivOfForallMemList (Enum.list (α := α)) Enum.nodup Enum.complete).symm.trans
    (finCongr (by
      simpa using Fintype.card_congr
        (List.Nodup.getEquivOfForallMemList (Enum.list (α := α)) Enum.nodup Enum.complete)))

theorem enumFin_apply {α : Type} [Enum α] [Fintype α] [DecidableEq α] (a : α) :
    (enumFin α a : ℕ) = Enum.index a := rfl

/-- The enumeration, reindexed, is `0, 1, …`. -/
theorem map_enumFin (α : Type) [Enum α] [Fintype α] [DecidableEq α] :
    (Enum.list (α := α)).map (enumFin α) = List.finRange (Fintype.card α) := by
  have hl : (Enum.list (α := α)).length = Fintype.card α := by
    simpa using Fintype.card_congr
      (List.Nodup.getEquivOfForallMemList (Enum.list (α := α)) Enum.nodup Enum.complete)
  apply List.ext_getElem (by simp [hl])
  intro i h1 h2
  simp only [List.getElem_map, List.getElem_finRange]
  ext
  simp only [enumFin_apply, Enum.index, Fin.val_cast]
  exact List.get_idxOf Enum.nodup ⟨i, by simpa using h1⟩

theorem flatMap_enumFin {α β : Type} [Enum α] [Fintype α] [DecidableEq α]
    (g : Fin (Fintype.card α) → List β) :
    (Enum.list (α := α)).flatMap (fun a => g (enumFin α a)) =
      (List.finRange (Fintype.card α)).flatMap g := by
  rw [← map_enumFin α, List.flatMap_map]

/-- The words of the registry's real and uniform laws are encoded pairs. -/
theorem mem_range_encodeRing (p : RingLWE.Params) {w : List Bool}
    (hw : haveI : NeZero p.q := ⟨p.q_pos.ne'⟩
      w ∈ (ModuleLWE.realLaw p.toModule).support ∨ w ∈ (ModuleLWE.idealLaw p.toModule).support) :
    haveI : NeZero p.q := ⟨p.q_pos.ne'⟩
    ∃ v : (Fin p.m → Negacyclic (ZMod p.q) p.N) × (Fin p.m → Negacyclic (ZMod p.q) p.N),
      encodeRing v = w := by
  have : NeZero p.q := ⟨p.q_pos.ne'⟩
  rcases hw with hw | hw
  · rw [ringLWE_realLaw_eq, PMF.support_map] at hw
    obtain ⟨v, -, rfl⟩ := hw
    exact ⟨v, rfl⟩
  · rw [ringLWE_idealLaw_eq, PMF.support_map] at hw
    obtain ⟨v, -, rfl⟩ := hw
    exact ⟨v, rfl⟩

end AdvancedEncryption.RingBTVW.Prog
