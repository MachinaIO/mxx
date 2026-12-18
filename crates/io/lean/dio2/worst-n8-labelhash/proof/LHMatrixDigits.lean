import LHColumn

/-! Whole-row runtime decomposition agrees with the column action used in encoding proofs. -/
set_option autoImplicit false
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal

private theorem cast_exact_entry {q r n rows cols : Nat} (h : q = r)
    (A : ExactMatrix q n rows cols) (i : Fin rows) (j : Fin cols) :
    castExactMatrix h A i j = Eq.mp (congrArg (fun q ↦ ExactPoly q n) h) (A i j) := by
  cases h
  rfl

private theorem cast_rows_entry {q n rows rows' cols : Nat} (h : rows = rows')
    (A : ExactMatrix q n rows cols) (i : Fin rows') (j : Fin cols) :
    castMatrixRows h A i j = A (Fin.cast h.symm i) j := by
  cases h
  rfl

/-- A row decomposition is the matrix formed from its individual column digits. -/
theorem regular_decompose_columns {q n m c : Nat} (L : RegularLayout q)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    (A : ExactMatrix q n 1 c) :
    castMatrixRows hm (regularDecomposeMatrix L A) = colDigits (decOf L hm) A := by
  funext i k
  simp only [colDigits, decOf, cast_rows_entry, regularDecomposeMatrix,
    regularCorrectedTarget, hexact, if_pos rfl, fullDecomposeMatrix,
    cast_exact_entry, regularDigitsUnflattened, colOf]
  rfl

/-- Every actual whole-row runtime decomposition uses those same column digits. -/
theorem decompose_columns_eq {q n m c : Nat} {backend : BackendContext}
    {L : RegularLayout q} (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m) {base digits : Int}
    {A : ExactMatrix q n 1 c} {D : ExactMatrix q n m c}
    (h : gadgetDecomposeRuns backend base digits A D) :
    D = colDigits (decOf L hm) A := by
  obtain ⟨layout, hlayout, -, -, hwidth, hD, -⟩ := h
  rw [hL] at hlayout
  cases hlayout
  rw [hD]
  exact regular_decompose_columns L hexact hm A
end LHProof
