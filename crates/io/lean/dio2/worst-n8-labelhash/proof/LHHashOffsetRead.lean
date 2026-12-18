import LHLut1Bridge

/-! Reading a member of a selected 1600-member slice of a published hash family. -/
set_option autoImplicit false
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut

/-- Transport a valid read across the actual selected-family offset. -/
theorem hash_offset_read {A : Type} [Zero A] (x : Fin 2)
    {fe : Fin 1600 → A} {fo : Fin 3200 → A}
    (h : ∀ i, fe i = fo ⟨1600*x+i, by omega⟩)
    {e o : Int} (he : 0 ≤ e ∧ e < 1600) (ho : o = 1600 * Int.ofNat x + e) :
    familyAtInt fe e = familyAtInt fo o := by
  let i : Fin 1600 := ⟨e.toNat, by omega⟩
  have hi : (i.val : Int) = e := by dsimp [i]; omega
  let j : Fin 3200 := ⟨1600*x+i, by omega⟩
  have hj : (j.val : Int) = o := by
    dsimp only [j]
    rw [ho, Nat.cast_add, Nat.cast_mul, hi]
    rfl
  rw [← hi, ← hj, familyAtInt_coe, familyAtInt_coe]
  exact h i
/-- Four actual key families share the same valid selected-slice read. -/
theorem hash_offset_four {A : Type} [Zero A] (x : Fin 2)
    {e0 e1 e2 e3 : Fin 1600 → A} {o0 o1 o2 o3 : Fin 3200 → A}
    (h : ∀ i, ![![e0 i, e1 i], ![e2 i, e3 i]] =
      ![![o0 ⟨1600*x+i, by omega⟩, o1 ⟨1600*x+i, by omega⟩],
        ![o2 ⟨1600*x+i, by omega⟩, o3 ⟨1600*x+i, by omega⟩]])
    {e o : Int} (he : 0 ≤ e ∧ e < 1600) (ho : o = 1600 * Int.ofNat x + e) :
    ![![familyAtInt e0 e, familyAtInt e1 e], ![familyAtInt e2 e, familyAtInt e3 e]] =
      ![![familyAtInt o0 o, familyAtInt o1 o], ![familyAtInt o2 o, familyAtInt o3 o]] := by
  funext r j
  fin_cases r <;> fin_cases j
  · exact hash_offset_read x (fun i ↦ congrFun (congrFun (h i) 0) 0) he ho
  · exact hash_offset_read x (fun i ↦ congrFun (congrFun (h i) 0) 1) he ho
  · exact hash_offset_read x (fun i ↦ congrFun (congrFun (h i) 1) 0) he ho
  · exact hash_offset_read x (fun i ↦ congrFun (congrFun (h i) 1) 1) he ho
end LHProof
