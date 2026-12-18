import LHInitialStateLabel
import Stage_obfuscate_Facts

/-! Actual initial chain-bit encryptions for the label hash. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_obfuscate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- An initial chain bit encodes its signed monomial times `(sm, 1)` at bound one. -/
theorem initial_chain {backend : BackendContext} {model : HashModel} {params : Params} {i : Nat}
    {s : ExactMatrix modulus_0 8 1 1} {seed : ByteArray}
    {c0 c1 G : ExactMatrix modulus_0 8 1 25} (x : Int)
    {sm : ErrorPoly 8} (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (h : parallel_generatedRoot_49 backend model params i (s, seed, x, ())
      (c0, c1, ())) :
    Rel sm (rootKey model seed tagChain [.bytes wMember, .integer (Int.ofNat i)] 0)
      (fun j ↦ reducePoly modulus_0 8 (Xe ((8 * x) % 16).toNat * unitPair sm j) • G) ![c0, c1] 1 := by
  obtain ⟨k00, k10, g, u0, v0, k01, k11, u1, v1,
    hk00, hk10, hg, hu0, hv0, hk01, hk11, hu1, hv1, hout⟩ := h
  have eg : g = G := gadgetMatrixRuns_unique hg hG
  subst g
  have ek : ![![k00, k01], ![k10, k11]] =
      rootKey model seed tagChain [.bytes wMember, .integer (Int.ofNat i)] 0 := by
    rw [LHProof.hashSample_eq hk00, LHProof.hashSample_eq hk10,
      LHProof.hashSample_eq hk01, LHProof.hashSample_eq hk11]
    rfl
  simp only [mul_one] at hout
  let mon := multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) (x * 8)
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
  have hmon : mon 0 0 = reducePoly modulus_0 8 (Xe ((8 * x) % 16).toNat) := by
    simp [mon, multiplyMonomial, reducePoly_Xe, mul_comm]
  convert hrel using 1
  funext j
  fin_cases j <;> simp [unitPair, matrixMulScalarLeft, matrixMul, Matrix.mul_apply, hmon, hs]

/-- All actual initial chain rows share the supplied initial mask and bound one. -/
theorem initial_chain_rows {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) {out : _}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm : ErrorPoly 8}
    (hs : generatedRoot.w_37_0 ctx 0 0 = reducePoly modulus_0 8 sm)
    (hG : gadgetMatrixRuns backend 4096 25 G) (i : Fin 8) :
    Rel sm (rootKey model (generatedRoot.w_1_0 ctx) tagChain
      [.bytes wMember, .integer (Int.ofNat i)] 0)
      (fun j ↦ reducePoly modulus_0 8
        (Xe ((8 * generatedRoot.w_48_0 ctx i) % 16).toNat * unitPair sm j) • G)
      ![generatedRoot.w_49_0 ctx i, generatedRoot.w_49_1 ctx i] 1 := by
  exact initial_chain (generatedRoot.w_48_0 ctx i) hs hG
    ((generatedRoot.facts ctx hb).c1.h49_1 i)


end Stage_obfuscate
