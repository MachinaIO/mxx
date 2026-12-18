import LHSite

/-! Canonical deterministic values of runtime hash-key selectors. -/
set_option autoImplicit false
namespace LHProof
open MxxRuntime

/-- Any valid runtime selection equals the corresponding list lookup with zero fallback. -/
theorem hash_select_value {A : Type} [Zero A] {index : Int} {choices : List A} {out : A}
    (h : select index choices out) : out = choices.getD index.toNat 0 := by
  obtain ⟨i, hi, rfl⟩ := h
  rw [← hi]
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem, i.isLt]
end LHProof
