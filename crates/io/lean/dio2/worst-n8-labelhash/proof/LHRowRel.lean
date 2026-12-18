import LHKeySlice

/-!
# A refreshed object's rows as a relation

A refresh decoder computes each column `j` of an object's component `k` row as the CRT value
`β (K₀ₖ)ⱼ + (K₁ₖ)ⱼ − (tₖ)ⱼ + Eₖⱼ`. Collected over the columns, the two component rows are a
relation for the new secret `β`, the destination key `K` and the targets `t`, with the fresh
errors `E` as the error.
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

variable {n : Nat}

/-- **The rows of a refreshed object** from their columns. -/
theorem rel_of_cols {q C : Nat} {sm : ErrorPoly n} {K : Fin 2 → Fin 2 → ExactMatrix q n 1 C}
    {t R : Fin 2 → ExactMatrix q n 1 C} {E : Fin 2 → Fin C → ErrorPoly n} {B : Nat}
    (hR : ∀ (k : Fin 2) (j : Fin C), R k 0 j =
      (reducePoly q n sm • RefreshTopProof.Gen.colOf (K 0 k) j + RefreshTopProof.Gen.colOf (K 1 k) j -
        RefreshTopProof.Gen.colOf (t k) j + reduceMatrix q n 1 1 (fun _ _ ↦ E k j)) 0 0)
    (hE : ∀ (k : Fin 2) (j : Fin C) (i : Fin n), ((E k j).coeff i).natAbs ≤ B) :
    Rel sm K t R B := by
  refine ⟨fun k _ j ↦ E k j, fun k _ j i ↦ hE k j i, fun k ↦ ?_⟩
  funext r j
  have hr : r = 0 := Subsingleton.elim _ _
  subst hr
  rw [hR k j]
  simp [RefreshTopProof.Gen.colOf, reduceMatrix, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply]

/-- The refreshed hint relation from its columns, with bounded fresh errors. -/
theorem hint_of_cols {q C : Nat} {sm : ErrorPoly n}
    {K : Fin 2 → ExactMatrix q n 1 C} {R : ExactMatrix q n 1 C}
    {E : Fin C → ErrorPoly n} {B : Nat}
    (hR : ∀ j : Fin C, R 0 j =
      (reducePoly q n sm • RefreshTopProof.Gen.colOf (K 0) j +
        RefreshTopProof.Gen.colOf (K 1) j +
        reduceMatrix q n 1 1 (fun _ _ ↦ E j)) 0 0)
    (hE : ∀ (j : Fin C) (i : Fin n), ((E j).coeff i).natAbs ≤ B) :
    ∃ eb : ErrorMatrix n 1 C, CoeffBound eb B ∧
      R = Mxx.ExponentLut.Refresh.maskPart (reducePoly q n sm) K +
        reduceMatrix q n 1 C eb := by
  refine ⟨fun _ j ↦ E j, fun _ j i ↦ hE j i, ?_⟩
  funext r j
  rw [Subsingleton.elim r 0, hR j]
  simp [Mxx.ExponentLut.Refresh.maskPart, RefreshTopProof.Gen.colOf, reduceMatrix,
    Matrix.add_apply, Matrix.smul_apply]

end LHProof
