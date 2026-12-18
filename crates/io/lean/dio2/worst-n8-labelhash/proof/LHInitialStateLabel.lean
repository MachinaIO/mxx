import LHInitialPrivatePub
import GenRelLut

/-! Initial state and label rows with their actual monomial payloads. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- A scalar monomial matrix reduces the integer monomial used in step input payloads. -/
theorem initial_monomial_scalar {q : Nat} {e : Nat} (he : e < 16) :
    multiplyMonomial (1 : ExactMatrix q 8 1 1) (e : Int) 0 0 =
      reducePoly q 8 (Xe e) := by
  rw [RefreshTopProof.Gen.multiplyMonomial_eq_gen (1 : ExactMatrix q 8 1 1) he]
  simp

/-- The initial state output encodes `X^(2 z) (tp, 1)` at bound one. -/
theorem initial_state {backend : BackendContext} {model : HashModel} {params : Params} {i : Nat}
    {s t : ExactMatrix modulus_0 8 1 1} {seed : ByteArray}
    {c0 c1 G : ExactMatrix modulus_0 8 1 25} {z : Nat} (hz : 2 * z < 16)
    {sm tp : ErrorPoly 8} (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (ht : t 0 0 = reducePoly modulus_0 8 tp) (hG : gadgetMatrixRuns backend 4096 25 G)
    (h : parallel_generatedRoot_45 backend model params i (s, seed, (z : Int), t, ())
      (c0, c1, ())) :
    Rel sm (rootKey model seed tagState [] 0)
      (fun j ↦ reducePoly modulus_0 8 (Xe (2 * z) * unitPair tp j) • G) ![c0, c1] 1 := by
  obtain ⟨k00, k10, g, u0, v0, k01, k11, u1, v1,
    hk00, hk10, hg, hu0, hv0, hk01, hk11, hu1, hv1, hout⟩ := h
  have eg : g = G := gadgetMatrixRuns_unique hg hG
  subst g
  have ek : ![![k00, k01], ![k10, k11]] = rootKey model seed tagState [] 0 := by
    rw [LHProof.hashSample_eq hk00, LHProof.hashSample_eq hk10,
      LHProof.hashSample_eq hk01, LHProof.hashSample_eq hk11]
    rfl
  have hzexp : (z : Int) * 2 = ((2 * z : Nat) : Int) := by push_cast; ring
  rw [hzexp] at hout
  let mon := multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) ((2 * z : Nat) : Int)
  have hrel := initial_pair_rel hs (K := ![![k00, k01], ![k10, k11]])
    (T := ![matrixMulScalarLeft mon t, mon]) (G := G) (c := ![c0, c1])
    (u := ![u0, u1]) (v := ![v0, v1])
    (by intro j; fin_cases j <;> assumption)
    (by intro j; fin_cases j <;> assumption) (by
      intro j
      have h0 := congrArg Prod.fst hout
      have h1 := congrArg (fun p ↦ p.2.1) hout
      fin_cases j
      · simpa [matrixMulScalarLeft, mon] using h0
      · simpa [matrixMulScalarLeft, mon] using h1)
  rw [ek] at hrel
  have hmon : mon 0 0 = reducePoly modulus_0 8 (Xe (2 * z)) := initial_monomial_scalar hz
  convert hrel using 1
  funext j
  fin_cases j <;> simp [unitPair, matrixMulScalarLeft, matrixMul, Matrix.mul_apply, hmon, ht]

/-- An initial label member encodes its monomial times `(sm, 1)` at bound one. -/
theorem initial_label {backend : BackendContext} {model : HashModel} {params : Params} {i : Nat}
    {s : ExactMatrix modulus_0 8 1 1} {seed : ByteArray}
    {c0 c1 G : ExactMatrix modulus_0 8 1 25} {e : Nat} (he : e < 16)
    {sm : ErrorPoly 8} (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (h : parallel_generatedRoot_47 backend model params i (s, seed, (e : Int), ())
      (c0, c1, ())) :
    Rel sm (rootKey model seed tagLabel [.bytes wMember, .integer (Int.ofNat i)] 0)
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G) ![c0, c1] 1 := by
  obtain ⟨k00, k10, g, u0, v0, k01, k11, u1, v1,
    hk00, hk10, hg, hu0, hv0, hk01, hk11, hu1, hv1, hout⟩ := h
  have eg : g = G := gadgetMatrixRuns_unique hg hG
  subst g
  have ek : ![![k00, k01], ![k10, k11]] =
      rootKey model seed tagLabel [.bytes wMember, .integer (Int.ofNat i)] 0 := by
    rw [LHProof.hashSample_eq hk00, LHProof.hashSample_eq hk10,
      LHProof.hashSample_eq hk01, LHProof.hashSample_eq hk11]
    rfl
  simp only [mul_one] at hout
  let mon := multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) (e : Int)
  have hrel := initial_pair_rel hs (K := ![![k00, k01], ![k10, k11]])
    (T := ![matrixMulScalarLeft mon s, mon]) (G := G) (c := ![c0, c1])
    (u := ![u0, u1]) (v := ![v0, v1])
    (by intro j; fin_cases j <;> assumption)
    (by intro j; fin_cases j <;> assumption) (by
      intro j
      have h0 := congrArg Prod.fst hout
      have h1 := congrArg (fun p ↦ p.2.1) hout
      fin_cases j
      · simpa [matrixMulScalarLeft, mon] using h0
      · simpa [matrixMulScalarLeft, mon] using h1)
  rw [ek] at hrel
  have hmon : mon 0 0 = reducePoly modulus_0 8 (Xe e) := initial_monomial_scalar he
  convert hrel using 1
  funext j
  fin_cases j <;> simp [unitPair, matrixMulScalarLeft, matrixMul, Matrix.mul_apply, hmon, hs]

end Stage_obfuscate
