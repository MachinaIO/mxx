import LHInitialEncoding
import LHLastInput
import Stage_obfuscate

/-! The actual private-one and public-one initial encryptions. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The private-one initial output encodes `(tp, 1)` at coefficient bound one. -/
theorem initial_priv {backend : BackendContext} {model : HashModel} {params : Params} {i : Nat}
    {s t : ExactMatrix modulus_0 8 1 1} {seed : ByteArray}
    {c0 c1 G : ExactMatrix modulus_0 8 1 25}
    {sm tp : ErrorPoly 8} (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (ht : t 0 0 = reducePoly modulus_0 8 tp) (hG : gadgetMatrixRuns backend 4096 25 G)
    (h : parallel_generatedRoot_40 backend model params i (s, seed, t, 1, ()) (c0, c1, ())) :
    Rel sm (rootKey model seed tagOnePrivate [] 0)
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G) ![c0, c1] 1 := by
  obtain ⟨k00, k10, g, u0, v0, k01, k11, u1, v1,
    hk00, hk10, hg, hu0, hv0, hk01, hk11, hu1, hv1, hout⟩ := h
  have eg : g = G := gadgetMatrixRuns_unique hg hG
  subst g
  have ek : ![![k00, k01], ![k10, k11]] = rootKey model seed tagOnePrivate [] 0 := by
    rw [LHProof.hashSample_eq hk00, LHProof.hashSample_eq hk10,
      LHProof.hashSample_eq hk01, LHProof.hashSample_eq hk11]
    rfl
  have hrel := initial_pair_rel hs (K := ![![k00, k01], ![k10, k11]])
    (T := ![t, 1]) (G := G) (c := ![c0, c1]) (u := ![u0, u1]) (v := ![v0, v1])
    (by intro j; fin_cases j <;> assumption)
    (by intro j; fin_cases j <;> assumption) (by
      intro j
      have h0 := congrArg Prod.fst hout
      have h1 := congrArg (fun p ↦ p.2.1) hout
      fin_cases j
      · simpa [matrixMulScalarLeft] using h0
      · simpa [matrixMulScalarLeft] using h1)
  rw [ek] at hrel
  convert hrel using 1
  funext j
  fin_cases j <;> simp [unitPair, ht]

/-- The public-one initial output encodes `(sm, 1)` at coefficient bound one. -/
theorem initial_pub {backend : BackendContext} {model : HashModel} {params : Params} {i : Nat}
    {s : ExactMatrix modulus_0 8 1 1} {seed : ByteArray}
    {c0 c1 G : ExactMatrix modulus_0 8 1 25}
    {sm : ErrorPoly 8} (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (h : parallel_generatedRoot_42 backend model params i (s, seed, 1, ()) (c0, c1, ())) :
    Rel sm (rootKey model seed tagLabel [.bytes wMember, .integer 1] 0)
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G) ![c0, c1] 1 := by
  obtain ⟨k00, k10, g, u0, v0, k01, k11, u1, v1,
    hk00, hk10, hg, hu0, hv0, hk01, hk11, hu1, hv1, hout⟩ := h
  have eg : g = G := gadgetMatrixRuns_unique hg hG
  subst g
  have ek : ![![k00, k01], ![k10, k11]] =
      rootKey model seed tagLabel [.bytes wMember, .integer 1] 0 := by
    rw [LHProof.hashSample_eq hk00, LHProof.hashSample_eq hk10,
      LHProof.hashSample_eq hk01, LHProof.hashSample_eq hk11]
    rfl
  have hrel := initial_pair_rel hs (K := ![![k00, k01], ![k10, k11]])
    (T := ![s, 1]) (G := G) (c := ![c0, c1]) (u := ![u0, u1]) (v := ![v0, v1])
    (by intro j; fin_cases j <;> assumption)
    (by intro j; fin_cases j <;> assumption) (by
      intro j
      have h0 := congrArg Prod.fst hout
      have h1 := congrArg (fun p ↦ p.2.1) hout
      fin_cases j
      · simpa [matrixMulScalarLeft] using h0
      · simpa [matrixMulScalarLeft] using h1)
  rw [ek] at hrel
  convert hrel using 1
  funext j
  fin_cases j <;> simp [unitPair, hs]

end Stage_obfuscate
