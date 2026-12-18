import Claim
import LHIdeal
import LHDecode
import Stage_evaluate_Facts

/-!
# Reduction of the label-hash DIO2 claim to the final switched matrix

`CorrectInputs.final` is the remaining evaluator obligation: for every run, the evaluation's
final modulus-switched `1 x 1` matrix (`Stage_evaluate.generatedRoot.w_{S}_0`) is the monomial
`X^(2 z)` of the ideal output `z`, for the ideal run's table indices. `correct` combines it with the
exported decoder (`decode_output`) and the ideal program (`ideal_value`).
-/

namespace LHProof

open Stage_evaluate

/-- The final switched matrix is the monomial `X^(2 value)`. -/
def FinalMonomial (plaintext : Mxx.Primitives.ExactMatrix modulus_1 8 1 1) (value : Nat) : Prop :=
  ∀ index : Fin 8, (((plaintext 0 0).coeff index).val : Int) =
    if index.val = 2 * value then 1 else 0

/-- The evaluation's inputs in a run: the obfuscation's outputs and the external inputs, as
`GeneratedClaim.Runs` passes them. -/
def evalInputs (external : GeneratedClaim.ExternalInputs) (execution : GeneratedClaim.Execution) :
    generatedRoot.InputType :=
  {EVALINPUTS}

/-- The remaining evaluator obligation. -/
structure CorrectInputs : Prop where
  final : ∀ {model : MxxRuntime.HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}, GeneratedClaim.Runs model external execution →
    ∀ (index0 index1 : Fin 4),
      (index0.val : Int) = external.input_24 + external.input_22 0 + external.input_23 0 →
      (index1.val : Int) = idealEntry external.input_5 0 index0 + external.input_22 1 +
        external.input_23 1 →
    ∀ (witness : generatedRoot.Witness),
      generatedRoot.body Backend.backend model GeneratedClaim.{EVALSTAGE}_params
        (evalInputs external execution) execution.«{EVALSTAGE}» witness →
      FinalMonomial (generatedRoot.w_{S}_0 (⟨evalInputs external execution, witness⟩ :
        generatedRoot.Ctx Backend.backend model GeneratedClaim.{EVALSTAGE}_params))
        (idealEntry external.input_5 1 index1).toNat

/-- The exported evaluation returns `value` when its final switched matrix is `X^(2 value)`. -/
theorem output_of_final {model : MxxRuntime.HashModel} {inputs : generatedRoot.InputType}
    {witness : generatedRoot.Witness} {output : Int} {value : Nat} (hsmall : 2 * value < 8)
    (hbody : generatedRoot.body Backend.backend model GeneratedClaim.{EVALSTAGE}_params inputs output
      witness)
    (hmono : FinalMonomial (generatedRoot.w_{S}_0 (⟨inputs, witness⟩ :
      generatedRoot.Ctx Backend.backend model GeneratedClaim.{EVALSTAGE}_params)) value) :
    output = value := by
  let ctx : generatedRoot.Ctx Backend.backend model GeneratedClaim.{EVALSTAGE}_params :=
    ⟨inputs, witness⟩
  have hfacts := (generatedRoot.facts ctx hbody).c{G}
  refine decode_output (backend := Backend.backend) (model := model)
    (params := GeneratedClaim.{EVALSTAGE}_params) hsmall hmono ⟨rfl, rfl, rfl⟩ ?_ rfl
    hfacts.{ITER} hfacts.{SELECT} hfacts.{OUT}
  intro hcount hinvalid heven
  simp [generatedRoot.w_{S+14}_0, generatedRoot.w_{S+13}_0, generatedRoot.w_{S+12}_0, generatedRoot.w_{S+11}_0,
    generatedRoot.w_{S+10}_0, generatedRoot.w_{S+9}_0, generatedRoot.w_{S+8}_0, generatedRoot.w_{S+7}_0,
    generatedRoot.w_{S+6}_0, generatedRoot.w_{S+5}_0, generatedRoot.w_{S+4}_0, generatedRoot.w_{S+3}_0,
    generatedRoot.w_{S+2}_0, hcount, hinvalid, heven]

/-- Every run decodes the ideal output, given the evaluator obligation. -/
theorem correct (inputs : CorrectInputs) : GeneratedClaim.CorrectnessClaim := by
  intro model external execution hrun
  have hvalid := hrun.1
  obtain ⟨index0, index1, h0, h1, hideal⟩ := ideal_value hrun{RUNIDEAL}
  obtain ⟨witness, hbody⟩ := hrun{RUNEVAL}
  have hentry := hvalid.2.2.2.2.2.1 ⟨4 * 1 + index1.val, by omega⟩
  set value := idealEntry external.input_5 1 index1 with hvalue
  have hvalueNat : value = (value.toNat : Int) := (Int.toNat_of_nonneg hentry.1).symm
  have hsmall : 2 * value.toNat < 8 := by
    have : value ≤ 1 := hentry.2
    omega
  rw [output_of_final hsmall hbody (inputs.final hrun index0 index1 h0 h1 witness hbody),
    hideal, ← hvalueNat]

end LHProof
