import LHRound
import LHColumn
import GenFinalLink

/-!
# One prime of one refresh decoder (label-hash graph)

A refresh decoder of the label-hash step (`scope_97` and its siblings) computes, for one column
`col` of a target row and one CRT prime `q` of `R = Q_q q`:

* the combination `[g | c₁] D - cₓ Y`, with `D` the digits of `Q_q A'` (the column of the next
  root key) and `Y` the digits of column `col` of `s₁₀ s₉ G'` (all at `R`),
* `ζ = b P - ((comb + fresh) + smudge) - H`,
* the centered round-divide of `ζ` by `Q_q`, scaled by the CRT basis element `K`.

`prime_term_round` turns the forms of the summands into the CRT term (`TermOf`) of the intended
value `β A'₀ + A'₁ - (k x) G'_col + E` (`s₁₀ s₉ = Q_q k`).
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof RefreshTopProof.GenFinal GenDecode
  Mxx.ExponentLut.Refresh RefreshTopProof.Gen

variable {n : Nat}

/-- A modulus reduction to the same modulus is the identity. -/
theorem modulusReduce_same' (hn : 0 < n) {R rows cols : Nat} {x y : ExactMatrix R n rows cols}
    (h : modulusReduceRuns x y) : y = x := by
  have hR : 1 < R := h.1
  funext r c
  rw [modulusReduce_rho hn h r c, rho_self hn hR]

/-- The rows of `matrixScale Q_q A'` are `Q_q` times the rows of `A'`. -/
theorem scale_rows {R c : Nat} {Qq : Int} {A' z : ExactMatrix R n (1 + 1) c}
    (hz : z = matrixScale Qq A') (r : Fin (1 + 1)) :
    (fun _ k ↦ z r k : ExactMatrix R n 1 c) = ((Qq : Int) : ExactPoly R n) • rowOf A' r := by
  funext i k
  rw [hz]
  simp [matrixScale, rowOf]

set_option maxHeartbeats 16000000 in
/-- **One prime of one refresh decoder.** -/
theorem prime_term_round (hn : 0 < n) {R q Qq h m : Nat} (hRq : R = Qq * q) (hQq : 0 < Qq)
    (hq : 1 < q) (hodd : q % 2 = 1) (hR : 1 < R)
    {backend : BackendContext} {base digits : Int}
    (L : RegularLayout R) (hL : backend.regularLayout R n = some L) (hLx : L.droppedModuli = 0)
    -- the target column's digits: `Y = digits (col (s₁₀ s₉ G'))`
    {G : ExactMatrix R n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {G' : ExactMatrix R n 1 m} (hG' : centeredRebaseRuns G G')
    {w19 : ExactMatrix R n 1 m} (h19 : modulusReduceRuns G' w19)
    {s9 s10 k : Int} (hc : s10 * s9 = (Qq : Int) * k)
    {w21 : ExactMatrix R n 1 m} (h21 : w21 = matrixScale s10 (matrixScale s9 w19))
    {col : Nat} (hcol : col < m) {w22 : ExactMatrix R n 1 1}
    (h22 : sliceMatrix w21 0 1 (col : Int) (1 + (col : Int)) w22)
    {w23 Y : ExactMatrix R n m 1} (h23 : gadgetDecomposeRuns backend base digits w22 w23)
    {boundY : Nat} (h24 : compactCenteredRebaseRuns boundY w23 Y)
    {YI : ErrorMatrix n m 1} (hYI : Y = reduceMatrix R n m 1 YI) {BY : Nat} (hYb : CoeffBound YI BY)
    -- the combination's digits: `D = digits (Q_q A')`
    {A' : ExactMatrix R n (1 + 1) 1} {w12 : ExactMatrix R n (1 + 1) 1}
    (h12 : w12 = matrixScale (Qq : Int) A') {w13 D : ExactMatrix R n (m + m) 1}
    (h13 : gadgetDecomposeRuns backend base digits w12 w13)
    {boundD : Nat} (h14 : compactCenteredRebaseRuns boundD w13 D)
    {DI : ErrorMatrix n (m + m) 1} (hDI : D = reduceMatrix R n (m + m) 1 DI) {BD : Nat}
    (hDb : CoeffBound DI BD)
    {g c₁ : ExactMatrix R n 1 m} {gc : ExactMatrix R n 1 (m + m)} (h10 : concatColumns g c₁ gc)
    {cx : ExactMatrix R n 1 m}
    -- the rows of the combination
    {s β : ExactPoly R n} {x : ErrorPoly n}
    {Kg K₁ Kx : Fin 2 → ExactMatrix R n 1 m}
    {eg e₁ ex : ErrorMatrix n 1 m} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : g = maskPart s Kg - β • G + reduceMatrix R n 1 m eg)
    (hc₁ : c₁ = maskPart s K₁ - G + reduceMatrix R n 1 m e₁)
    (hcx : cx = maskPart s Kx - reducePoly R n x • G' + reduceMatrix R n 1 m ex)
    -- hint, preimage, fresh, smudge
    {b : ExactMatrix R n 1 h} {Bk : Fin 2 → ExactMatrix R n 1 h} {eb : ErrorMatrix n 1 h} {Beb : Nat}
    (hb : b = maskPart s Bk + reduceMatrix R n 1 h eb) (heb : CoeffBound eb Beb)
    {P : ExactMatrix R n h 1} {Pd : ErrorMatrix n h 1} {BP : Nat}
    (hP : P = reduceMatrix R n h 1 Pd) (hPd : CoeffBound Pd BP)
    {w7 : ExactMatrix R n 1 1} (h7 : modulusReduceRuns (matrixMul b P) w7)
    {Kf Ks : Fin 2 → ExactMatrix R n 1 1}
    (hpre : ∀ k', Bk k' * P =
      (Kg k' * topRows D + K₁ k' * bottomRows D - Kx k' * Y) + Kf k' + Ks k')
    {fresh : ExactMatrix R n 1 1} {E ef : ErrorMatrix n 1 1} {Bf : Nat}
    (hf : fresh = maskPart s Kf - ((Qq : Int) : ExactPoly R n) • reduceMatrix R n 1 1 E +
      reduceMatrix R n 1 1 ef) (hef : CoeffBound ef Bf)
    {smudge Tsm H : ExactMatrix R n 1 1} {es : ErrorMatrix n 1 1} {Bs : Nat}
    (hs : smudge = maskPart s Ks - Tsm + reduceMatrix R n 1 1 es) (hes : CoeffBound es Bs)
    {M : ErrorMatrix n 1 1} {BM : Nat} (hTH : Tsm - H = reduceMatrix R n 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (h * n * Beb * BP + (m * n * Beg * BD + m * n * Be1 * BD + m * n * Bex * BY) +
      Bf + Bs + BM) < Qq)
    -- the round-divide and the CRT term
    {l : ExactMatrix R n 1 1}
    (hl : centeredRoundDivideRuns (Qq : Int) (matrixSub (matrixSub w7 (matrixAdd (matrixAdd
      (matrixSub (matrixMul gc D) (matrixMul cx Y)) fresh) smudge)) H) l) (K : Int) :
    TermOf q K (matrixScale K l)
      (β • rowOf A' 0 + rowOf A' 1 - reducePoly R n (((k : Int) : ErrorPoly n) * x) • colOf G' ⟨col, hcol⟩ +
        reduceMatrix R n 1 1 E) := by
  -- the gadget at one modulus
  have hGG : G' = G := by
    rw [centeredRebaseRuns_reduce hG']
    exact reduceMatrix_centeredIntLift hR hn G
  have h19' : w19 = G' := modulusReduce_same' hn h19
  -- `G Y = (s₁₀ s₉) col G'`
  have hY24 : Y = w23 := compactRebase_self_gen hn hR h24
  have hGY : G * Y = w22 := by
    rw [hY24]
    exact gadget_mul_decompose hR hn L hL hLx hG h23
  have h22' : w22 = colOf w21 ⟨col, hcol⟩ := slice_colOf hcol h22
  have hact : (reducePoly R n x • G') * Y =
      ((Qq : Int) : ExactPoly R n) • (reducePoly R n (((k : Int) : ErrorPoly n) * x) • colOf G' ⟨col, hcol⟩) := by
    have hG'Y : G' * Y = w22 := by rw [hGG]; exact hGY
    rw [Matrix.smul_mul, hG'Y, h22', h21, h19']
    funext r c
    simp only [colOf, matrixScale, Matrix.smul_apply, smul_eq_mul, map_mul, map_intCast]
    have hc' : ((s10 : Int) : ExactPoly R n) * (s9 : ExactPoly R n) =
        (((Qq : Int) : ExactPoly R n)) * (k : ExactPoly R n) := by
      have := congrArg (fun z : Int ↦ (z : ExactPoly R n)) hc
      simpa using this
    linear_combination (reducePoly R n x * G' r ⟨col, hcol⟩) * hc'
  -- the combination's digits
  obtain ⟨h0, h1⟩ := decompose_rows_gen hn L hL hLx hR h13 h14 hG
  rw [scale_rows h12 0] at h0
  rw [scale_rows h12 1] at h1
  obtain ⟨ec, hec, hcomb⟩ := comb_bound_gen hn h10 hDI hDb h0 h1 hYI hYb hact heg he1 hex hg hc₁ hcx
  rw [modulusReduce_same' hn h7] at hl
  exact final_round hn hRq hQq hq hodd hb heb hP hPd hpre hcomb hec hf hef hs hes hTH hM hnoise rfl
    hl rfl (fun c i ↦ rfl)

end LHProof
