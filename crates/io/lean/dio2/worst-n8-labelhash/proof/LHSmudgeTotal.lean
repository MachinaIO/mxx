import LHSmudgeLoopRun

/-!
# The decoder smudge of the last step in a run

The member loop sums the eight members (`member0_run`, `memberL_run`): the decoder smudge
encodes `σ = Σ_m δ_m X^m` with odd digits `|δ_m| ≤ 7` under `(t̄, 1)` (`smudge_run`), so
`smudge_out` gives the decoder's smudge term (`smudge_terms_run`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut
open scoped BigOperators

/-- **The decoder smudge in a run** encodes `smudgePoly δ` for odd digits `δ` of the readout LUT. -/
theorem smudge_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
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
    (hcin : c.inputs = (Stage_obfuscate.generatedRoot.w_51_0 octx, Stage_obfuscate.generatedRoot.w_38_0 octx,
        Stage_obfuscate.generatedRoot.w_52_0 octx, Stage_obfuscate.generatedRoot.w_53_0 octx,
        Stage_obfuscate.generatedRoot.w_54_0 octx, Stage_obfuscate.generatedRoot.w_55_0 octx,
        Stage_obfuscate.generatedRoot.w_0_0 octx, Stage_obfuscate.generatedRoot.w_0_1 octx,
        Stage_obfuscate.generatedRoot.w_1_0 octx, Stage_obfuscate.generatedRoot.w_56_0 octx,
        Stage_obfuscate.generatedRoot.w_57_0 octx, ()))
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {sm : ErrorPoly 8} {z B e : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 54}
    (S : Stage_evaluate.lastInput (evalCtx (model := model) external execution witness) G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness) 0 =
      fun _ _ ↦ reducePoly Stage_evaluate.modulus_0 8 (Xe e))
    (hreq : ∀ i : Nat, i < 16 →
      familyAtInt external.input_10 (2 * (i : Int)) + familyAtInt external.input_10 (2 * (i : Int) + 1) = 1 ∧
        familyAtInt external.input_11 (2 * (i : Int)) + familyAtInt external.input_11 (2 * (i : Int) + 1) = 1) :
    ∃ δ : Fin 8 → Int, (∀ m, Odd (δ m)) ∧ (∀ m, |δ m| ≤ 7) ∧
      Rel sm ![![Stage_evaluate.generatedRoot.w_451_0 (evalCtx (model := model) external execution witness), Stage_evaluate.generatedRoot.w_451_1 (evalCtx (model := model) external execution witness)],
          ![Stage_evaluate.generatedRoot.w_451_2 (evalCtx (model := model) external execution witness), Stage_evaluate.generatedRoot.w_451_3 (evalCtx (model := model) external execution witness)]]
        (fun j ↦ reducePoly Stage_evaluate.modulus_0 8 (Stage_evaluate.smudgePoly δ * unitPair tp j) • G)
        ![Stage_evaluate.generatedRoot.w_451_4 (evalCtx (model := model) external execution witness), Stage_evaluate.generatedRoot.w_451_5 (evalCtx (model := model) external execution witness)]
        ((7 + 1) * (8 * ((25 + 25) * 8 * B * (Backend.layout0.base / 2) + (25 + 25) * 8 *
        (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (Backend.layout0.base / 2) + 1 *
          (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (Backend.layout0.base / 2) + 1 * B)) *
            (Backend.layout0.base / 2) + 8 * 1 * 0)))) * (Backend.layout0.base / 2) + 8 * 1 * 0)) *
        (Backend.layout0.base / 2)) + 8 * (8 * 1 * 0))) := by
  obtain ⟨z0, h0⟩ := member0_run hvalid octx hin hob witness hbody x hx c hc hcin htp hG S hle hlp hreq
  have F21 := (Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness) hbody).c21
  obtain ⟨d, -, hR⟩ := rel_sum_loop_exists (count := 7) (D := Nat) (P := fun _ ↦ True)
    (fun (d : Nat) (m : Nat) (j : Fin 2) ↦ reducePoly Stage_evaluate.modulus_0 8
      (((Stage_evaluate.readoutDigit d : Int) : ErrorPoly 8) * Xe m * unitPair tp j) • G)
    ⟨z0, trivial, h0⟩ (fun i current next hi hrun ↦ by
      obtain ⟨w, hb⟩ := hrun
      have hout := (Stage_evaluate.sequential_generatedRoot_451.facts (⟨_, w⟩ :
        Stage_evaluate.sequential_generatedRoot_451.Ctx Backend.backend model GeneratedClaim.stage_1_params i) hb).c13.hout
      obtain ⟨zm, hm⟩ := memberL_run hvalid octx hin hob witness hbody x hx c hc hcin htp hG S hle hlp hreq
        hi ⟨_, w⟩ current rfl hb
      refine ⟨zm, _, _, trivial, hm, ?_, ?_⟩
      · rw [hout]
        funext k j
        fin_cases k <;> fin_cases j <;> rfl
      · rw [hout]
        funext j
        fin_cases j <;> rfl) F21.h451_5
  refine ⟨fun m ↦ Stage_evaluate.readoutDigit (d m), fun m ↦ (Stage_evaluate.readoutDigit_odd _).1,
    fun m ↦ (Stage_evaluate.readoutDigit_odd _).2, ?_⟩
  refine Rel.target_eq hR (funext fun j ↦ ?_)
  rw [Finset.sum_apply]
  simp only [Stage_evaluate.smudgePoly, Finset.sum_mul, map_sum, Finset.sum_smul]

end LHProof
