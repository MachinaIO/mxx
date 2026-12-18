import LHSite

/-!
# Public multiplication with a normalized right key

The label hash retains a small scaled left message, decomposes a modularly scaled
right key, and adds the right row multiplied by the normalized clear message.
Only the digit action acts on the left error. The right error is multiplied by
the normalized message, so no bound on a modular inverse times an integer error
is needed. This covers the inverse-two hash operands and inverse-256 publication.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal

/-- A certified integer modular inverse normalizes the message without scaling its error. -/
theorem scaled_nat_message {q n : Nat} (factor inverse quotient : Nat)
    (h : factor * inverse = 1 + quotient * q) (message : ErrorPoly n) :
    reducePoly q n ((factor : ErrorPoly n) * message) * (inverse : ExactPoly q n) =
      reducePoly q n message := by
  have hq : (q : ExactPoly q n) = 0 := by
    rw [← map_natCast (algebraMap (ZMod q) (ExactPoly q n)), ZMod.natCast_self, map_zero]
  have hi : (factor : ExactPoly q n) * (inverse : ExactPoly q n) = 1 := by
    rw [← Nat.cast_mul, h, Nat.cast_add, Nat.cast_mul, hq]
    simp
  rw [map_mul, map_natCast]
  calc
    _ = ((factor : ExactPoly q n) * (inverse : ExactPoly q n)) *
        reducePoly q n message := by ring
    _ = _ := by rw [hi, one_mul]

/-- Public multiplication with independently normalized payload and decomposed right key. -/
theorem mul_public_scaled_cols {q n m c : Nat}
    (hn : 0 < n) (hq : 1 < q) {backend : BackendContext} {base digits : Int}
    (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm raw normalized : ErrorPoly n} {scale : ExactPoly q n}
    (hscale : reducePoly q n raw * scale = reducePoly q n normalized)
    {K : Nat} (hgain : SmulGain normalized K)
    {Aa : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {ca : Fin 2 → ExactMatrix q n 1 m} {Ba : Nat}
    (ha : Rel sm Aa (fun j ↦ reducePoly q n (raw * unitPair sm j) • G) ca Ba)
    {As : Fin 2 → Fin 2 → ExactMatrix q n 1 c}
    {ts cs : Fin 2 → ExactMatrix q n 1 c} {Bs : Nat}
    (hs : Rel sm As ts cs Bs)
    {payload : ExactMatrix q n 1 1}
    (hpayload : payload = fun _ _ ↦ reducePoly q n normalized)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c}
    {c' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k j, A' k j = MxxExponentLut.pairMul (Aa k)
      (stackDigits (decOf L hm) (scale • As 0 j) (scale • As 1 j)))
    (hc' : ∀ j, c' j = MxxExponentLut.pairMul ca
      (stackDigits (decOf L hm) (scale • As 0 j) (scale • As 1 j)) +
        matrixMulScalarRight (cs j) payload) :
    Rel sm A' (fun j ↦ reducePoly q n normalized • ts j) c'
      ((m + m) * n * Ba * (L.base / 2) + K * Bs) := by
  have hact := column_rel hq hn L hm ha
    (fun j ↦ scale • As 0 j) (fun j ↦ scale • As 1 j)
  have ht : ∀ j, MxxExponentLut.pairMul
      (fun i ↦ reducePoly q n (raw * unitPair sm i) • G)
      (stackDigits (decOf L hm) (scale • As 0 j) (scale • As 1 j)) =
        reducePoly q n normalized • (reducePoly q n sm • As 0 j + As 1 j) := by
    intro j
    simp only [MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
      Matrix.smul_mul, gadget_colDigits hq hn L hL hexact hm hG, unitPair,
      Matrix.cons_val_zero, Matrix.cons_val_one, map_mul, mul_one]
    calc
      _ = (reducePoly q n raw * scale) •
          (reducePoly q n sm • As 0 j + As 1 j) := by module
      _ = _ := by rw [hscale]
  obtain ⟨ea, hea, hca⟩ := hact
  obtain ⟨es, hes, hcs⟩ := hs
  beta_reduce at hca
  refine ⟨fun j ↦ ea j + normalized • es j,
    fun j ↦ coeffBound_add (hea j) (hgain (hes j)), fun j ↦ ?_⟩
  beta_reduce
  rw [hc' j, hca j, ht j, matrixMulScalarRight_smul, hcs j, hpayload,
    hA' 0 j, hA' 1 j, reduceMatrix_add, reduceMatrix_smul]
  simp only [smul_add, smul_sub]
  abel

/-- The normalized multiplication rule instantiated by actual exported column-action facts. -/
theorem mul_public_scaled_facts {q n m c : Nat} (hn : 0 < n) (hq : 1 < q) (hc : 1 ≤ c) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm raw α : ErrorPoly n} {scale : ExactPoly q n}
    (hscale : reducePoly q n raw * scale = reducePoly q n α) {K : Nat} (hα : SmulGain α K)
    {Aa : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {ca : Fin 2 → ExactMatrix q n 1 m} {Ba : Nat}
    (ha : Rel sm Aa (fun j ↦ reducePoly q n (raw * unitPair sm j) • G) ca Ba)
    {As : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {ts cs : Fin 2 → ExactMatrix q n 1 c} {Bs : Nat}
    (hs : Rel sm As ts cs Bs)
    {payload : ExactMatrix q n 1 1} (hpayload : payload = fun _ _ ↦ reducePoly q n α)
    {F₀ F₁ F₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (c + c) i (laneAt (decOf L hm)
        (![Aa 0 0, Aa 1 0, ca 0] t) (![Aa 0 1, Aa 1 1, ca 1] t) (fun j ↦ scale • As 0 j) (fun j ↦ scale • As 1 j) i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {Y c' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b))
    (hY : ∀ b, sliceMatrix final.2.2.1 0 1 ((b.val * c : Nat) : Int) ((b.val * c + c : Nat) : Int)
      (Y b))
    (hc' : ∀ b, c' b = Y b + matrixMulScalarRight (cs b) payload) :
    Rel sm A' (fun j ↦ reducePoly q n α • ts j) c' ((m + m) * n * Ba * (L.base / 2) + K * Bs) := by
  have hact := action3_slice hc (decOf L hm) ![Aa 0 0, Aa 1 0, ca 0] ![Aa 0 1, Aa 1 1, ca 1]
    (fun j ↦ scale • As 0 j) (fun j ↦ scale • As 1 j) hlane g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop
  refine mul_public_scaled_cols hn hq L hL hexact hm hG hscale hα ha hs hpayload (fun k b ↦ ?_) (fun b ↦ ?_)
  · have := hact (![0, 1] k) b (S := A' k b) (by fin_cases k <;> exact hA' _ b)
    rw [this]
    fin_cases k <;> simp [pair_eta]
  · rw [hc' b, hact 2 b (hY b)]
    simp [pair_eta]


/-- The normalized multiplication rule instantiated by actual exported column-action facts. -/
theorem mul_public_scaled_key_facts {q n m c : Nat} (hn : 0 < n) (hq : 1 < q) (hc : 1 ≤ c) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm raw α : ErrorPoly n} {scale : ExactPoly q n}
    (hscale : reducePoly q n raw * scale = reducePoly q n α) {K : Nat} (hα : SmulGain α K)
    {Aa : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {ca : Fin 2 → ExactMatrix q n 1 m} {Ba : Nat}
    (ha : Rel sm Aa (fun j ↦ reducePoly q n (raw * unitPair sm j) • G) ca Ba)
    {As : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {ts cs : Fin 2 → ExactMatrix q n 1 c} {Bs : Nat}
    (hs : Rel sm As ts cs Bs)
    {decomposed : Fin 2 → Fin 2 → ExactMatrix q n 1 c}
    (hdecomp : decomposed = fun k j ↦ scale • As k j)
    {payload : ExactMatrix q n 1 1} (hpayload : payload = fun _ _ ↦ reducePoly q n α)
    {F₀ F₁ F₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (c + c) i (laneAt (decOf L hm)
        (![Aa 0 0, Aa 1 0, ca 0] t) (![Aa 0 1, Aa 1 1, ca 1] t) (decomposed 0) (decomposed 1) i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {Y c' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b))
    (hY : ∀ b, sliceMatrix final.2.2.1 0 1 ((b.val * c : Nat) : Int) ((b.val * c + c : Nat) : Int)
      (Y b))
    (hc' : ∀ b, c' b = Y b + matrixMulScalarRight (cs b) payload) :
    Rel sm A' (fun j ↦ reducePoly q n α • ts j) c' ((m + m) * n * Ba * (L.base / 2) + K * Bs) := by
  subst decomposed
  exact mul_public_scaled_facts hn hq hc L hL hexact hm hG hscale hα ha hs hpayload
    hlane g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop hA' hY hc'

end LHProof
