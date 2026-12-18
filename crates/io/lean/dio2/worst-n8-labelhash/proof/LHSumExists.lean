import LHSite

/-!
# Member sums with existential members

`rel_sum_loop` sums members of fixed targets `T m`. A decoder smudge member's target depends on
its PRF digit, which only needs to satisfy a property (odd, bounded): `rel_sum_loop_exists`
sums members whose targets are `T d m` for some `d` with `P d`.
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut
open scoped BigOperators

variable {q n : Nat}

theorem rel_sum_loop_exists {r : Nat} {sm : ErrorPoly n} {D : Type}
    {body : Nat → (ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
      ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit) →
      (ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
      ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit) → Prop}
    {count : Nat} {init final : ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
      ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit}
    (P : D → Prop) (T : D → Nat → Fin 2 → ExactMatrix q n 1 r) {B : Nat}
    (hinit : ∃ d, P d ∧ Rel sm (keyOf init) (T d 0) (rowOf init) B)
    (hstep : ∀ i current next, i < count → body i current next →
      ∃ (d : D) (Km : Fin 2 → Fin 2 → ExactMatrix q n 1 r) (Rm : Fin 2 → ExactMatrix q n 1 r),
        P d ∧ Rel sm Km (T d (i + 1)) Rm B ∧ keyOf next = keyOf current + Km ∧
          rowOf next = rowOf current + Rm)
    (hloop : MxxIR.IterRuns body count init final) :
    ∃ δ : Fin (count + 1) → D, (∀ m, P (δ m)) ∧
      Rel sm (keyOf final) (∑ m : Fin (count + 1), T (δ m) m) (rowOf final) ((count + 1) * B) := by
  refine iterRuns_bounded (N := count)
    (P := fun i st ↦ ∃ δ : Fin (i + 1) → D, (∀ m, P (δ m)) ∧
      Rel sm (keyOf st) (∑ m : Fin (i + 1), T (δ m) m) (rowOf st) ((i + 1) * B))
    ?_ (fun i current next hi hP hb ↦ ?_) hloop le_rfl
  · obtain ⟨d, hd, hr⟩ := hinit
    exact ⟨fun _ ↦ d, fun _ ↦ hd, by simpa using hr⟩
  · obtain ⟨δ, hδ, hP⟩ := hP
    obtain ⟨d, Km, Rm, hd, hm, hk, hr⟩ := hstep i current next hi hb
    refine ⟨Fin.snoc δ d, fun m ↦ ?_, ?_⟩
    · refine Fin.lastCases ?_ (fun m ↦ ?_) m
      · simpa using hd
      · simpa using hδ m
    · rw [hk, hr, Fin.sum_univ_castSucc]
      simp only [Fin.snoc_castSucc, Fin.snoc_last, Fin.val_castSucc, Fin.val_last]
      exact (hP.add hm).mono (le_of_eq (by ring))

end LHProof
