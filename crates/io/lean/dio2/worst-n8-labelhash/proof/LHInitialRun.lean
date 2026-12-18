import LHInitialInput
import LHInitialArtifacts
import LHRefreshOutput
import LHRefInput
import LHRunSetup

/-! Transport the initial invariant through the actual run's published output tuple. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The evaluator's initial clear label is the same monomial as its initial ciphertext. -/
theorem initial_label_payload {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hv : GeneratedClaim.ValidExternals external)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hb : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness) (r : Fin 1) :
    Stage_evaluate.generatedRoot.w_17_0 (evalCtx (model := model) external execution witness) r =
      fun _ _ ↦ reducePoly Stage_evaluate.modulus_0 8 (Xe (external.input_0 r).toNat) := by
  have h := (Stage_evaluate.generatedRoot.facts
    (evalCtx (model := model) external execution witness) hb).c0.h17_0 r
  change _ = multiplyMonomial (1 : ExactMatrix Stage_evaluate.modulus_0 8 1 1)
    (external.input_0 r * 1) at h
  have hr := hv.1 r
  have he : external.input_0 r = ((external.input_0 r).toNat : Int) :=
    (Int.toNat_of_nonneg hr.1).symm
  rw [mul_one, he] at h
  rw [h]
  funext row column
  have hrow : row = 0 := Subsingleton.elim _ _
  have hcol : column = 0 := Subsingleton.elim _ _
  subst row
  subst column
  exact Stage_obfuscate.initial_monomial_scalar (by omega)

/-- The initial invariant becomes the input of the unique refreshing step in a run. -/
theorem initial_refresh {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z : Nat}
    {payload : Fin 1 → ErrorPoly 8}
    (S : Stage_obfuscate.initialInput octx G sm tp z payload)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (stepWitness : Stage_evaluate.sequential_generatedRoot_79.Witness) :
    Stage_evaluate.refreshInput
      (⟨Stage_evaluate.refreshStepInputs (evalCtx (model := model) external execution witness),
        stepWitness⟩ : Stage_evaluate.sequential_generatedRoot_79.Ctx
          Backend.backend model GeneratedClaim.stage_1_params 0)
      G sm tp z 1 payload (anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0)) := by
  have hseed : external.input_4 = Stage_obfuscate.generatedRoot.w_1_0 octx := by
    change external.input_4 = octx.inputs.1
    rw [hin]
  simp only [Stage_evaluate.refreshInput,
    Stage_evaluate.sequential_generatedRoot_79.w_95_0,
    Stage_evaluate.sequential_generatedRoot_79.w_109_0,
    Stage_evaluate.sequential_generatedRoot_79.w_434_0,
    Stage_evaluate.sequential_generatedRoot_79.w_449_0,
    Stage_evaluate.sequential_generatedRoot_79.w_58_0,
    Stage_evaluate.sequential_generatedRoot_79.w_65_0,
    Stage_evaluate.sequential_generatedRoot_79.w_62_0,
    Stage_evaluate.sequential_generatedRoot_79.w_67_0,
    Stage_evaluate.sequential_generatedRoot_79.w_195_0,
    Stage_evaluate.sequential_generatedRoot_79.w_196_0,
    Stage_evaluate.sequential_generatedRoot_79.w_345_0,
    Stage_evaluate.sequential_generatedRoot_79.w_0_0, Stage_evaluate.refreshStepInputs]
  rw [art_3 octx hob witness,
    art_4 octx hob witness,
    art_5 octx hob witness,
    art_6 octx hob witness,
    art_7 octx hob witness,
    art_8 octx hob witness,
    art_11 octx hob witness,
    art_12 octx hob witness,
    art_13 octx hob witness,
    art_14 octx hob witness,
    art_15 octx hob witness]
  change StepInput model external.input_4 0 G sm tp z 1 _ _ _ payload _ _ _ _
  rw [hseed]
  exact S

/-- Initialization in a valid run supplies bounded integer masks and the complete `S_0`. -/
theorem initial_input_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hv : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness) :
    ∃ sm tp : ErrorPoly 8, polyNorm sm ≤ 1 ∧ polyNorm tp ≤ 1 ∧
      Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 =
        reducePoly Stage_obfuscate.modulus_0 8 sm ∧
      Stage_obfuscate.generatedRoot.w_38_0 octx 0 0 =
        reducePoly Stage_obfuscate.modulus_0 8 tp ∧
      ∀ stepWitness : Stage_evaluate.sequential_generatedRoot_79.Witness,
        Stage_evaluate.refreshInput
          (⟨Stage_evaluate.refreshStepInputs (evalCtx (model := model) external execution witness),
            stepWitness⟩ : Stage_evaluate.sequential_generatedRoot_79.Ctx
              Backend.backend model GeneratedClaim.stage_1_params 0)
          runGadget sm tp external.input_24.toNat 1
          (fun r ↦ Xe (external.input_0 r).toNat)
          (anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0)) := by
  have F := (Stage_obfuscate.generatedRoot.facts octx hob).c1
  obtain ⟨sm, hsm, hs⟩ := initial_scalar_mask (by norm_num) (by norm_num) F.h37_0
  obtain ⟨tp, htp, ht⟩ := initial_scalar_mask (by norm_num) (by norm_num) F.h38_0
  have hz : 0 ≤ external.input_24 ∧ external.input_24 ≤ 1 := hv.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have hzi : Stage_obfuscate.generatedRoot.w_44_0 octx = (external.input_24.toNat : Int) := by
    change octx.inputs.2.1 = _
    rw [hin]
    exact (Int.toNat_of_nonneg hz.1).symm
  have hei : ∀ r, Stage_obfuscate.generatedRoot.w_46_0 octx r =
      ((external.input_0 r).toNat : Int) := by
    intro r
    change octx.inputs.2.2.1 r = _
    rw [hin]
    exact (Int.toNat_of_nonneg (hv.1 r).1).symm
  have S := Stage_obfuscate.initial_input octx hob hs ht runGadget_runs
    (by omega) hzi (fun r ↦ (external.input_0 r).toNat)
    (by intro r; have h := hv.1 r; dsimp only; omega) hei
  exact ⟨sm, tp, hsm, htp, hs, ht, initial_refresh octx hin hob S witness⟩

end LHProof
