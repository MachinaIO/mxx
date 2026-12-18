import LHLast
import GenFinal

/-!
# The fresh-noise output of a refresh decoder

The CBD member sum encodes `σ (t, 1) G` (`σ` the fresh error polynomial); the decoder re-encodes
component `1` under the gadget (`· digits(G')`) and acts on the digits of `Q_q`:
`(x₁ D₁) D₂ = s (K₁ D₁ D₂) - Q_q σ + e` (`fresh_out_gen`), the `hf` form of `final_round`.
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut Mxx.ExponentLut.Refresh RefreshTopProof.GenFinal

variable {q : Nat}

theorem fresh_out_gen {n m : Nat} (hn : 0 < n) (hq : 1 < q) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm tp σ : ErrorPoly n} {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {x : Fin 2 → ExactMatrix q n 1 m} {B : Nat}
    (h : Rel sm K (fun j ↦ reducePoly q n (σ * unitPair tp j) • G) x B)
    {G1 : ExactMatrix q n 1 m} (hG1 : centeredRebaseRuns G G1)
    {D1' D1 : ExactMatrix q n m m} {b1 : Nat} (hD1' : gadgetDecomposeRuns backend base digits G1 D1')
    (hD1 : compactCenteredRebaseRuns b1 D1' D1)
    {Qq : Int} {D2' D2 : ExactMatrix q n m 1} {b2 : Nat}
    (hD2' : gadgetDecomposeRuns backend base digits (matrixPolynomial [Qq] : ExactMatrix q n 1 1) D2')
    (hD2 : compactCenteredRebaseRuns b2 D2' D2) :
    ∃ e : ErrorMatrix n 1 1, CoeffBound e (m * n * (m * n * B * b1) * b2) ∧
      matrixMul (matrixMul (x 1) D1) D2 =
        maskPart (reducePoly q n sm) (fun k ↦ K k 1 * D1 * D2) -
          ((Qq : Int) : ExactPoly q n) • reduceMatrix q n 1 1 (fun _ _ ↦ σ) + reduceMatrix q n 1 1 e := by
  obtain ⟨e, he, hx⟩ := h
  obtain ⟨DI1, hDI1, hb1⟩ := hD1.2.2.2
  obtain ⟨DI2, hDI2, hb2⟩ := hD2.2.2.2
  have hGD1 : G * D1 = G := by
    rw [compactRebase_self_gen hn hq hD1, gadget_mul_decompose hq hn L hL hexact hG hD1',
      centeredRebase_self hq hn hG1]
  have hGD2 : G * D2 = (matrixPolynomial [Qq] : ExactMatrix q n 1 1) := by
    rw [compactRebase_self_gen hn hq hD2, gadget_mul_decompose hq hn L hL hexact hG hD2']
  refine ⟨e 1 * DI1 * DI2, ?_, ?_⟩
  · exact coeffBound_mul hn (coeffBound_mul hn (he 1) hb1) hb2
  · rw [matrixMul, matrixMul, hx 1, reduceMatrix_mul, reduceMatrix_mul, ← hDI1, ← hDI2]
    simp only [unitPair, Matrix.cons_val_one, maskPart, Matrix.add_mul, Matrix.sub_mul,
      Matrix.smul_mul, Matrix.mul_assoc, hGD2, mul_one]
    rw [← Matrix.mul_assoc G D1 D2, hGD1, hGD2]
    congr 2
    funext a b
    simp [matrixPolynomial, reduceMatrix, mul_comm]

end LHProof
