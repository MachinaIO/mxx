import LHStepInput
import LHColumn

/-!
# PRF slot inputs

A PRF bucket slot reads a step-input label member `mv ∈ {0, 1}` of the slot's member table:
member `0` is the label row with payload `X^e`, member `1` (`= v`) the public row `ONEPUB` with
payload `1`. The evaluation selects the rows and the clear payload by `mv = 1`
(`slot_rows`, `slot_payload`), so the slot's input encodes `X^(slotExp e mv) (s, 1) G` under the
label key of member `mv`.
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The payload exponent of a slot reading member `mv`: `e` for the label, `0` for `ONEPUB`. -/
def slotExp (e : Nat) (mv : Int) : Nat := if mv = 1 then 0 else e

theorem select_bit {α : Type} {mv : Int} {x y z : α}
    (h : select (if decide (mv = 1) then 1 else 0) [x, y] z) : z = if mv = 1 then y else x := by
  by_cases e : mv = 1
  · rw [select_two (by simp [e]) (by simp [e]) h]
    simp [e]
  · rw [select_two (by simp [e]) (by simp [e]) h]
    simp [e]

/-- **The rows of a slot**: the selected rows encode the slot's payload under the key of its
member. -/
theorem slot_rows {q c : Nat} {model : HashModel} {key : ByteArray} {dom : Int} {G : ExactMatrix q 8 1 c}
    {sm : ErrorPoly 8} {B e : Nat} {lab pub : Fin 2 → ExactMatrix q 8 1 c}
    (hlab : Rel sm (rootKey model key tagLabel [.bytes wMember, .integer 0] dom)
      (fun j ↦ reducePoly q 8 (Xe e * unitPair sm j) • G) lab B)
    (hpub : Rel sm (rootKey model key tagLabel [.bytes wMember, .integer 1] dom)
      (fun j ↦ reducePoly q 8 (unitPair sm j) • G) pub B)
    {mv : Int} (hmv : mv = 0 ∨ mv = 1) {r0 r1 : ExactMatrix q 8 1 c}
    (h0 : select (if decide (mv = 1) then 1 else 0) [lab 0, pub 0] r0)
    (h1 : select (if decide (mv = 1) then 1 else 0) [lab 1, pub 1] r1) :
    Rel sm (rootKey model key tagLabel [.bytes wMember, .integer mv] dom)
      (fun j ↦ reducePoly q 8 (Xe (slotExp e mv) * unitPair sm j) • G) ![r0, r1] B := by
  rw [select_bit h0, select_bit h1]
  rcases hmv with rfl | rfl
  · have er : ![lab 0, lab 1] = lab := by funext j; fin_cases j <;> rfl
    simpa [slotExp, er] using hlab
  · have er : ![pub 0, pub 1] = pub := by funext j; fin_cases j <;> rfl
    simpa [slotExp, er] using hpub

/-- **The clear payload of a slot**: `X^e` for the label (published as `lp`), `1` for `ONEPUB`. -/
theorem slot_payload {q : Nat} {e : Nat} {lp p : ExactMatrix q 8 1 1}
    (hlp : lp = fun _ _ ↦ reducePoly q 8 (Xe e)) {mv : Int}
    (h : select (if decide (mv = 1) then 1 else 0) [lp, (1 : ExactMatrix q 8 1 1)] p) :
    p = fun _ _ ↦ reducePoly q 8 (Xe (slotExp e mv)) := by
  rw [select_bit h]
  by_cases hm : mv = 1
  · simp only [hm, if_true, slotExp, Xe, pow_zero, map_one]
    funext a b
    rw [Subsingleton.elim a 0, Subsingleton.elim b 0]
    rfl
  · simp [hm, slotExp, hlp]

end LHProof
