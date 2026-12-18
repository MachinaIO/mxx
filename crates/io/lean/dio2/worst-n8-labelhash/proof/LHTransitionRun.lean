import LHTransitionSwitchRun
import LHTransitionRhsRun
import LHStepFn
import LHLastRun

/-! The refreshing transition's actual state target and its exact chain bound. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut Stage_evaluate
open scoped BigOperators

/-- The state index selected by the first transition, before refreshing. -/
def initialTransitionIndex (external : GeneratedClaim.ExternalInputs) : Nat :=
  (external.input_22 0).toNat + external.input_24.toNat + (external.input_23 0).toNat

/-- The first transition's index is in its four-entry table. -/
theorem initialTransitionIndex_lt {external : GeneratedClaim.ExternalInputs}
    (hv : GeneratedClaim.ValidExternals external) : initialTransitionIndex external < 4 := by
  have hx := hv.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 0
  have hy := hv.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 0
  have hz := hv.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  unfold initialTransitionIndex
  omega

/-- The exact transition-chain error bound at initial encoding bound one. -/
abbrev initialTransitionBound : Nat :=
  4 * (50 * 8 * 1 * 2048 + 50 * 8 *
    (50 * 8 * (50 * 8 * 1 * 2048 + 1 * 1) * 2048 + 8 * 1 * 0) * 2048) + 4 * (8 * 1 * 0)

/-- The actual transition row encodes the selected table value without operational premises. -/
theorem transition_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {out : _}
    (hb : sequential_generatedRoot_79.body Backend.backend model GeneratedClaim.stage_1_params 0
      cS.inputs out cS.witness)
    (x : Fin 2) (hxbit : familyAtInt external.input_22 0 = Int.ofNat x)
    {tp sm : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {payload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput cS G sm tp external.input_24.toNat 1 payload anchor) :
    Rel sm (luttotal_sequential_generatedRoot_79_509.key cS Backend.layout0 layout0_digits)
      (fun j ↦ reducePoly modulus_0 8
        (Xe (2 * (external.input_5 ⟨initialTransitionIndex external, by
          have := initialTransitionIndex_lt hvalid; omega⟩).toNat) * unitPair tp j) • G)
      (luttotal_sequential_generatedRoot_79_509.row cS Backend.layout0 layout0_digits)
      initialTransitionBound := by
  have h381 : sequential_generatedRoot_79.w_381_0 cS = sequential_generatedRoot_79.w_345_0 cS := by
    simp only [sequential_generatedRoot_79.w_381_0, sequential_generatedRoot_79.w_345_0,
      hctx, refreshStepInputs]
  have h393 : sequential_generatedRoot_79.w_393_0 cS = sequential_generatedRoot_79.w_345_0 cS := by
    simp only [sequential_generatedRoot_79.w_393_0, sequential_generatedRoot_79.w_345_0,
      hctx, refreshStepInputs]
  have h27 : sequential_generatedRoot_79.w_27_0 cS = sequential_generatedRoot_79.w_345_0 cS := by
    simp only [sequential_generatedRoot_79.w_27_0, sequential_generatedRoot_79.w_345_0,
      hctx, refreshStepInputs]
  have hrhs := transition_rhs_run hvalid octx hin hob witness cS hctx hb x hxbit htp hG
  obtain ⟨C, hsw, hwal⟩ := transition_switch_run hvalid octx hin hob witness cS hctx hb x hxbit htp hG
  have hx : sequential_generatedRoot_79.w_7_0 cS = Int.ofNat x := by
    have h := familyGetDynamic_at (sequential_generatedRoot_79.facts cS hb).c0.h7_0
    simp only [sequential_generatedRoot_79.w_6_0, sequential_generatedRoot_79.w_3_0,
      hctx, refreshStepInputs, generatedRoot.w_21_0, evalCtx, evalInputs] at h
    exact h.trans hxbit
  have hbit : sequential_generatedRoot_79.w_384_0 cS = ((external.input_22 0).toNat : Int) := by
    have hxx : external.input_22 0 = Int.ofNat x := by simpa only [familyAtInt_coe] using hxbit
    fin_cases x <;> simp [sequential_generatedRoot_79.w_384_0,
      sequential_generatedRoot_79.w_383_0, hx, hxx]
  have he := initialTransitionIndex_lt hvalid
  let e := initialTransitionIndex external
  change Rel sm _ _ _ _
  refine step_trans cS hb backend_layout rfl layout0_digits hG S h381 h393 h27 _
    (y := Xe (2 * (external.input_23 0).toNat)) (eB := fun _ ↦ 0) (BB := 0)
    (fun _ ↦ coeffBound_zero') hrhs
    (Δ := 1) (ν := (((-1 : Int) ^ (e / 2 ^ 2) : Int) : ErrorPoly 8) *
      Xe (2 * (external.input_5 ⟨e % 4, by omega⟩).toNat))
    (C := C) (eS := fun _ _ ↦ 0) (BS := 0)
    (fun i j ↦ by rw [hsw i j, reduceMatrix_zero', add_zero])
    (fun _ _ ↦ coeffBound_zero') ?_ ?_ ?_
  · intro bit _ i
    rw [Xe_three]
    exact polyNorm_substT_Xe _ _
  · intro bit hb
    rw [hbit] at hb
    have hb' : bit = (external.input_22 0).toNat := by exact_mod_cast hb.symm
    subst hb'
    rw [Xe_three]
    exact hwal e
  · have h4 : e / 2 ^ 2 = 0 := Nat.div_eq_of_lt (by norm_num; exact he)
    have h5 : e % 4 = e := Nat.mod_eq_of_lt he
    simp only [h4, pow_zero, Int.cast_one, one_mul]
    congr 4
    apply Fin.ext
    exact h5

end LHProof
