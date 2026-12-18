import LHObfRefLut0
import LHStepFn
import LHBridgeLast

/-!
# The refreshing step's transition LUT from the published switching ciphertexts

The step body reads the transition LUT's branches at `off + i` of four families that are the
obfuscation's packed `r7` families (`refresh_switching_r7`), with `off = 4 x` for the refreshing
instance `x`. This gives `step_fn`'s switching hypothesis (`Δ = 1`) and its Walsh identity for the
table `input_5[4 (x / 2) + j]`.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- **The switching ciphertexts and Walsh identity of the step's transition LUT.** -/
theorem step_switch {backend : MxxRuntime.BackendContext} {model : HashModel}
    {oparams : Stage_obfuscate.Params} (octx : Stage_obfuscate.generatedRoot.Ctx backend model oparams)
    {ooutputs : Stage_obfuscate.generatedRoot.OutputType}
    (hob : Stage_obfuscate.generatedRoot.body backend model oparams octx.inputs ooutputs octx.witness)
    (x : Fin 2) {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (htab : ∀ j : Fin 4, 0 ≤ Stage_obfuscate.generatedRoot.w_52_0 octx ⟨4 * (x / 2) + j, by omega⟩ ∧
      Stage_obfuscate.generatedRoot.w_52_0 octx ⟨4 * (x / 2) + j, by omega⟩ < 8)
    {params : Stage_evaluate.Params} {i_0 : Nat}
    (ctx : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model params i_0)
    (h369 : Stage_evaluate.sequential_generatedRoot_79.w_369_0 ctx = Stage_obfuscate.generatedRoot.w_102_0 octx)
    (h375 : Stage_evaluate.sequential_generatedRoot_79.w_375_0 ctx = Stage_obfuscate.generatedRoot.w_104_0 octx)
    (h377 : Stage_evaluate.sequential_generatedRoot_79.w_377_0 ctx = Stage_obfuscate.generatedRoot.w_106_0 octx)
    (h379 : Stage_evaluate.sequential_generatedRoot_79.w_379_0 ctx = Stage_obfuscate.generatedRoot.w_108_0 octx)
    (hoff : Stage_evaluate.sequential_generatedRoot_79.w_371_0 ctx = 4 * ((x : Nat) : Int)) :
    ∃ C : Fin 4 → ExactPoly Stage_evaluate.modulus_0 8,
      (∀ (i : Fin 4) (j : Fin 2), reducePoly Stage_evaluate.modulus_0 8
          (substT (Stage_evaluate.luttotal_sequential_generatedRoot_79_509.index ctx i).toNat tp) •
          Stage_evaluate.luttotal_sequential_generatedRoot_79_509.bAt ctx i 0 j +
          Stage_evaluate.luttotal_sequential_generatedRoot_79_509.bAt ctx i 1 j =
        (C i * reducePoly Stage_evaluate.modulus_0 8 (1 * unitPair tp j)) • G) ∧
      ∀ e : Nat, ∑ i : Fin 4, reducePoly Stage_evaluate.modulus_0 8
          (substT (Stage_evaluate.luttotal_sequential_generatedRoot_79_509.index ctx i).toNat
            (Xe (2 * e))) * C i =
        reducePoly Stage_evaluate.modulus_0 8 ((((-1 : Int) ^ (e / 2 ^ 2) : Int) : ErrorPoly 8) *
          Xe (n := 8) (2 * (Stage_obfuscate.generatedRoot.w_52_0 octx
            ⟨4 * (x / 2) + e % 4, by omega⟩).toNat)) := by
  obtain ⟨tab, htabeq, hbr⟩ := Stage_obfuscate.refresh_switching_r7 octx hob x
  have hodd : ∀ i : Fin 4, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat := by
    intro i
    fin_cases i <;> decide
  have hbr' : ∀ i : Fin 4, ∃ (C : ExactPoly Stage_obfuscate.modulus_0 8)
      (w9 : ExactMatrix Stage_obfuscate.modulus_0 8 1 1),
      (∀ j : Fin 2, reducePoly Stage_obfuscate.modulus_0 8
          (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat (hodd i) tp) •
          ![Stage_obfuscate.generatedRoot.w_102_0 octx ⟨4 * x + i, by omega⟩,
            Stage_obfuscate.generatedRoot.w_104_0 octx ⟨4 * x + i, by omega⟩] j +
        ![Stage_obfuscate.generatedRoot.w_106_0 octx ⟨4 * x + i, by omega⟩,
          Stage_obfuscate.generatedRoot.w_108_0 octx ⟨4 * x + i, by omega⟩] j =
        (C * unitPair (reducePoly Stage_obfuscate.modulus_0 8 tp) j) • G) ∧
      MxxIR.IterRuns (fun (k : Nat) (current next : ExactMatrix Stage_obfuscate.modulus_0 8 1 1) ↦
          Stage_obfuscate.scope_1186 backend model oparams x i k (current, (tab, ())) next)
          (Int.toNat 4) 0 w9 ∧
        C = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
          ExactPoly Stage_obfuscate.modulus_0 8) * w9 0 0 := by
    intro i
    obtain ⟨σt, C, G', haut, hG', hrel, w9, hloop, hC⟩ := hbr i
    rw [htp] at haut hrel
    have hσ := RefreshTopProof.Gen.ringAutomorphism_poly (by norm_num [Stage_obfuscate.modulus_0])
      (by norm_num) (hodd i) haut
    have hσ' : σt = reducePoly Stage_obfuscate.modulus_0 8
        (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat (hodd i) tp) :=
      congrFun (congrFun hσ 0) 0
    rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, hσ'] at hrel
    exact ⟨C, w9, hrel, hloop, hC⟩
  choose C w9 hrel hloop hC using hbr'
  have hsub : ∀ (i : Fin 4) (μ : ErrorPoly 8),
      substT (Stage_evaluate.luttotal_sequential_generatedRoot_79_509.index ctx i).toNat μ =
      substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat (hodd i) μ := by
    intro i μ
    exact congrFun (congrArg DFunLike.coe (substT_eq (hodd i))) μ
  refine ⟨C, fun i j ↦ ?_, fun e ↦ ?_⟩
  · have hfa : ∀ f : Fin 8 → ExactMatrix Stage_evaluate.modulus_0 8 1 25,
        familyAtInt f (Stage_evaluate.sequential_generatedRoot_79.w_371_0 ctx + ((i : Nat) : Int)) =
        f ⟨4 * x + i, by omega⟩ := by
      intro f
      have hz : Stage_evaluate.sequential_generatedRoot_79.w_371_0 ctx + ((i : Nat) : Int) =
          ((4 * x + i : Nat) : Int) := by
        rw [hoff]
        push_cast
        ring
      rw [hz, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
      congr 1
    have hu : reducePoly Stage_evaluate.modulus_0 8 (1 * unitPair tp j) =
        unitPair (reducePoly Stage_obfuscate.modulus_0 8 tp) j := by
      fin_cases j <;> simp [unitPair]
    rw [hu, hsub]
    have h := hrel i j
    simp only [Stage_evaluate.luttotal_sequential_generatedRoot_79_509.bAt, hfa, h369, h375, h377,
      h379]
    exact h
  · have htab' : ∀ j, 0 ≤ tab j ∧ tab j < 8 := by
      intro j
      rw [htabeq j]
      exact htab j
    have h := Stage_obfuscate.walsh_last htab' hloop hC hodd e
    simp only [hsub]
    rw [h, htabeq]
    congr 5

end LHProof
