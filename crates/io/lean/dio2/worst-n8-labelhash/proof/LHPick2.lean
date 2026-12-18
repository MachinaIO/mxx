import Mathlib
import RuntimeMatrixOps

/-!
# One-hot selector pairs

A PRF member's two selector bits `a, b` (one of them `1`, the other `0`) as the selection
function `pick2 a b` (`0 ↦ a`, otherwise `b`) and the selected position `pick2k a`.
-/

set_option autoImplicit false

namespace LHProof

/-- The selection function of a selector pair: `0 ↦ a`, otherwise `b`. -/
def pick2 (a b : Int) : Nat → Int := fun n ↦ if n = 0 then a else b

/-- The position of the selected member of a pair whose first bit is `a`. -/
def pick2k (a : Int) : Fin 2 := if a = 1 then 0 else 1

@[simp] theorem pick2_zero (a b : Int) : pick2 a b 0 = a := rfl

@[simp] theorem pick2_one (a b : Int) : pick2 a b 1 = b := rfl

/-- A pair of nonnegative bits summing to one is one-hot at `pick2k a`. -/
theorem pick2_onehot {a b : Int} (hab : a + b = 1) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    pick2 a b (pick2k a) = 1 ∧ ∀ s : Fin 2, s ≠ pick2k a → pick2 a b s = 0 := by
  rcases (show (a = 1 ∧ b = 0) ∨ (a = 0 ∧ b = 1) by omega) with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · refine ⟨rfl, fun s hs ↦ ?_⟩
    fin_cases s
    · exact absurd rfl hs
    · rfl
  · refine ⟨rfl, fun s hs ↦ ?_⟩
    fin_cases s
    · rfl
    · exact absurd rfl hs

/-- A selection from a list is unique. -/
theorem select_unique {α : Type} {i : Int} {l : List α} {x y : α} (hx : MxxRuntime.select i l x)
    (hy : MxxRuntime.select i l y) : x = y := by
  obtain ⟨p, hp, rfl⟩ := hx
  obtain ⟨q, hq, rfl⟩ := hy
  rw [Fin.ext (by omega : p.val = q.val)]

end LHProof
