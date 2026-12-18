import LHInitialPrivatePub
import ExponentAutomorphism

/-! Initial helper rows from the actual sampled keys and runtime automorphism. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- Every initial helper encodes the corresponding odd substitution of the mask. -/
theorem initial_helper {backend : BackendContext} {model : HashModel} {params : Params}
    (k : Fin 8) {s : ExactMatrix modulus_0 8 1 1} {seed : ByteArray}
    {c0 c1 G : ExactMatrix modulus_0 8 1 25} {sm : ErrorPoly 8}
    (hs : s 0 0 = reducePoly modulus_0 8 sm)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (h : parallel_generatedRoot_50 backend model params k (s, seed, ()) (c0, c1, ())) :
    Rel sm (rootKey model seed tagHelper [.integer (2 * k + 1)] 0)
      (fun j ↦ reducePoly modulus_0 8 (unitPair (helperMask (2 * k + 1) sm) j) • G)
      ![c0, c1] 1 := by
  obtain ⟨k00, k10, a, g, u0, v0, k01, k11, u1, v1,
    _, _, hk00, hk10, _, _, ha, hg, hu0, hv0, hk01, hk11, hu1, hv1, hout⟩ := h
  have hindex : MxxIR.selectInt (Int.ofNat k) [1,3,5,7,9,11,13,15] =
      2 * (k : Int) + 1 := by fin_cases k <;> rfl
  rw [hindex] at hk00 hk10 ha hk01 hk11
  have eg : g = G := gadgetMatrixRuns_unique hg hG
  subst g
  have ek : ![![k00, k01], ![k10, k11]] =
      rootKey model seed tagHelper [.integer (2 * k + 1)] 0 := by
    rw [LHProof.hashSample_eq hk00, LHProof.hashSample_eq hk10,
      LHProof.hashSample_eq hk01, LHProof.hashSample_eq hk11]
    rfl
  obtain ⟨hodd, ha⟩ := ringAutomorphismRuns_eq (by norm_num [modulus_0]) (by norm_num) ha
  have hn : (2 * (k : Int) + 1).toNat = 2 * (k : Nat) + 1 := by omega
  have ha0 : a 0 0 = reducePoly modulus_0 8 (helperMask (2 * k + 1) sm) := by
    rw [ha]
    dsimp only []
    rw [hs, ← reducePoly_substitution]
    congr 1
    rw [helperMask, ← substT_eq hodd, hn]
  have hrel := initial_pair_rel hs (K := ![![k00, k01], ![k10, k11]])
    (T := ![a, 1]) (G := G) (c := ![c0, c1]) (u := ![u0, u1]) (v := ![v0, v1])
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
  fin_cases j <;> simp [unitPair, ha0]

end Stage_obfuscate
