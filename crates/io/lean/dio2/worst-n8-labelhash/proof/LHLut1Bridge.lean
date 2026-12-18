import LHAgreeLastRun
import LHObfLut1
import LHSitesLast_0

/-!
# The readout LUT's switching ciphertexts in a run

The evaluation's readout LUT (`luttotal_generatedRoot_442`) reads branch `i` of the published
packed switching families at `x · 8 + i`: in a run these are the obfuscation's chunk-`x`
ciphertexts `w_6_k i` (`lut1_bAt`), so `Stage_obfuscate.lut1_switching` gives the LUT's
switching relation (`lut1_hswitch`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

theorem familyAtInt_coe {α : Type} [Zero α] {K : Nat} (f : Fin K → α) (i : Fin K) :
    familyAtInt f ((i : Nat) : Int) = f i := by
  rw [familyAtInt, dif_pos ⟨by omega, by simp⟩]
  congr 1

theorem lut1_bAt {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness) (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int))
    (c : Stage_obfuscate.parallel_generatedRoot_58.Ctx Backend.backend model
      GeneratedClaim.stage_0_params x)
    (hc : Stage_obfuscate.parallel_generatedRoot_58.body Backend.backend model
      GeneratedClaim.stage_0_params x c.inputs
        (Stage_obfuscate.generatedRoot.w_58_0 octx x, Stage_obfuscate.generatedRoot.w_58_1 octx x,
          Stage_obfuscate.generatedRoot.w_58_2 octx x, Stage_obfuscate.generatedRoot.w_58_3 octx x,
          Stage_obfuscate.generatedRoot.w_58_4 octx x, Stage_obfuscate.generatedRoot.w_58_5 octx x,
          Stage_obfuscate.generatedRoot.w_58_6 octx x, Stage_obfuscate.generatedRoot.w_58_7 octx x,
          Stage_obfuscate.generatedRoot.w_58_8 octx x, Stage_obfuscate.generatedRoot.w_58_9 octx x,
          Stage_obfuscate.generatedRoot.w_58_10 octx x, Stage_obfuscate.generatedRoot.w_58_11 octx x,
          Stage_obfuscate.generatedRoot.w_58_12 octx x, Stage_obfuscate.generatedRoot.w_58_13 octx x,
          Stage_obfuscate.generatedRoot.w_58_14 octx x, ())
        c.witness)
    (i : Fin 8) :
    Stage_evaluate.luttotal_generatedRoot_442.bAt (evalCtx (model := model) external execution witness) i =
      ![![Stage_obfuscate.parallel_generatedRoot_58.w_6_0 c i, Stage_obfuscate.parallel_generatedRoot_58.w_6_1 c i],
        ![Stage_obfuscate.parallel_generatedRoot_58.w_6_2 c i, Stage_obfuscate.parallel_generatedRoot_58.w_6_3 c i]] := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hout := OF.c5.hout
  have hco := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hco
  have e82 : Stage_evaluate.generatedRoot.w_233_0 (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.generatedRoot.w_68_0 octx := by
    show (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = _
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e83 : Stage_evaluate.generatedRoot.w_239_0 (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.generatedRoot.w_70_0 octx := by
    show (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = _
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e84 : Stage_evaluate.generatedRoot.w_241_0 (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.generatedRoot.w_72_0 octx := by
    show (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = _
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e85 : Stage_evaluate.generatedRoot.w_243_0 (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.generatedRoot.w_74_0 octx := by
    show (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = _
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eoff : Stage_evaluate.generatedRoot.w_235_0 (evalCtx (model := model) external execution witness) +
      ((i : Nat) : Int) = Int.ofNat x * 8 + ((i : Nat) : Int) := by
    show Stage_evaluate.generatedRoot.w_82_0 _ * 8 + _ = _
    rw [hx]
    rfl
  have h0 : (0 : Int) ≤ ((i : Nat) : Int) := by omega
  have h1 : ((i : Nat) : Int) < ((8 : Nat) : Int) := by have := i.isLt; omega
  have pk : ∀ {f : Fin 2 → Fin 8 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25}
      {o : Fin (2 * 8) → ExactMatrix Stage_obfuscate.modulus_0 8 1 25},
      (∀ m : Fin (2 * 8), ∃ (w4 : Fin 8 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
        (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((8 : Nat) : Int) ≠ 0 ∧
        0 ≤ ((m : Nat) : Int) / ((8 : Nat) : Int) ∧ ((m : Nat) : Int) / ((8 : Nat) : Int) < 2 ∧
        familyGetDynamic f (((m : Nat) : Int) / ((8 : Nat) : Int)) w4 ∧ ((8 : Nat) : Int) ≠ 0 ∧
        0 ≤ ((m : Nat) : Int) % ((8 : Nat) : Int) ∧ ((m : Nat) : Int) % ((8 : Nat) : Int) < ((8 : Nat) : Int) ∧
        familyGetDynamic w4 (((m : Nat) : Int) % ((8 : Nat) : Int)) w6 ∧ o m = w6) →
      familyAtInt o (Int.ofNat x * 8 + ((i : Nat) : Int)) = f x i := by
    intro f o hpk
    rw [pack_member' (S := 8) (s := 8) rfl hpk x h0 h1, familyAtInt_coe]
  funext a j
  fin_cases a <;> fin_cases j
  · show familyAtInt (Stage_evaluate.generatedRoot.w_233_0 _) (Stage_evaluate.generatedRoot.w_235_0 _ + ((i : Nat) : Int)) = _
    rw [e82, eoff, pk (fun m ↦ OF.c2.h68_0 m)]
    exact congrFun hco.2.2.2.2.1 i
  · show familyAtInt (Stage_evaluate.generatedRoot.w_239_0 _) (Stage_evaluate.generatedRoot.w_235_0 _ + ((i : Nat) : Int)) = _
    rw [e83, eoff, pk (fun m ↦ OF.c2.h70_0 m)]
    exact congrFun hco.2.2.2.2.2.1 i
  · show familyAtInt (Stage_evaluate.generatedRoot.w_241_0 _) (Stage_evaluate.generatedRoot.w_235_0 _ + ((i : Nat) : Int)) = _
    rw [e84, eoff, pk (fun m ↦ OF.c2.h72_0 m)]
    exact congrFun hco.2.2.2.2.2.2.1 i
  · show familyAtInt (Stage_evaluate.generatedRoot.w_243_0 _) (Stage_evaluate.generatedRoot.w_235_0 _ + ((i : Nat) : Int)) = _
    rw [e85, eoff, pk (fun m ↦ OF.c2.h74_0 m)]
    exact congrFun hco.2.2.2.2.2.2.2.1 i

/-- **The readout LUT's switching relation in a run**: branch `i` of the evaluation's readout LUT
switches under the last secret `tp` to the obfuscation's readout coefficient `readoutCoef i`. -/
theorem lut1_hswitch {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness) (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int))
    (c : Stage_obfuscate.parallel_generatedRoot_58.Ctx Backend.backend model
      GeneratedClaim.stage_0_params x)
    (hc : Stage_obfuscate.parallel_generatedRoot_58.body Backend.backend model
      GeneratedClaim.stage_0_params x c.inputs
        (Stage_obfuscate.generatedRoot.w_58_0 octx x, Stage_obfuscate.generatedRoot.w_58_1 octx x,
          Stage_obfuscate.generatedRoot.w_58_2 octx x, Stage_obfuscate.generatedRoot.w_58_3 octx x,
          Stage_obfuscate.generatedRoot.w_58_4 octx x, Stage_obfuscate.generatedRoot.w_58_5 octx x,
          Stage_obfuscate.generatedRoot.w_58_6 octx x, Stage_obfuscate.generatedRoot.w_58_7 octx x,
          Stage_obfuscate.generatedRoot.w_58_8 octx x, Stage_obfuscate.generatedRoot.w_58_9 octx x,
          Stage_obfuscate.generatedRoot.w_58_10 octx x, Stage_obfuscate.generatedRoot.w_58_11 octx x,
          Stage_obfuscate.generatedRoot.w_58_12 octx x, Stage_obfuscate.generatedRoot.w_58_13 octx x,
          Stage_obfuscate.generatedRoot.w_58_14 octx x, ())
        c.witness)
    (hc1 : c.inputs.2.1 = Stage_obfuscate.generatedRoot.w_38_0 octx) {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    (i : Fin 8) (j : Fin 2) :
    reducePoly Stage_evaluate.modulus_0 8
        (substT (Stage_evaluate.luttotal_generatedRoot_442.index
          (evalCtx (model := model) external execution witness) i).toNat tp) •
        Stage_evaluate.luttotal_generatedRoot_442.bAt (evalCtx (model := model) external execution witness) i 0 j +
      Stage_evaluate.luttotal_generatedRoot_442.bAt (evalCtx (model := model) external execution witness) i 1 j =
      Stage_obfuscate.readoutCoef i • (reducePoly Stage_evaluate.modulus_0 8 (unitPair tp j) • G) := by
  have hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat := by
    fin_cases i <;> decide
  have h := Stage_obfuscate.lut1_switching octx x c hc hc1 htp hG i hodd j
  rw [lut1_bAt octx hob witness x hx c hc i]
  have hs : substT (Stage_evaluate.luttotal_generatedRoot_442.index
      (evalCtx (model := model) external execution witness) i).toNat tp =
      substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp := by
    show substT (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat tp = _
    rw [substT_eq hodd]
  rw [hs]
  fin_cases j <;> exact h

end LHProof
