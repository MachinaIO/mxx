#!/usr/bin/env python3
"""Assemble the toy label-hash correctness claim from its actual complete run.

Choose the actual obfuscation and refresh witnesses, construct the shared
initial/sampler invariant, refresh the proved encrypted label hash, and carry
its invariant and payload through the final decoder. Export CorrectInputs
and the unchanged GeneratedClaim.CorrectnessClaim via LHCorrect.correct.
Usage: gen_lh_correct_run.py
"""
from lh_nest import P
text='''import LHLabelRefreshRun
import LHInitialFullSampler
import LHRefreshInvariantRun
import LHRefreshOutputAt
import LHRunFinal

/-!
# Complete toy label-hash DIO2 correctness

The actual run supplies every initialization, encrypted-hash, normalized-source,
refresh and final-decoder obligation. This module constructs `CorrectInputs`
and applies the existing reduction to the frozen generated correctness claim.
-/
set_option autoImplicit false
set_option maxHeartbeats 8000000
set_option maxRecDepth 200000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut Stage_evaluate

/-- The actual toy run discharges the final evaluator obligation unconditionally. -/
theorem correctInputs : CorrectInputs := by
  refine ⟨?_⟩
  intro model external execution hrun index0 index1 hindex0 hindex1 witness hbroot
  obtain ⟨ow, hob⟩ := hrun.2.1
  let octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params :=
    ⟨obfInputs external execution, ow⟩
  have hbo : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness := hob
  let root := evalCtx (model := model) external execution witness
  obtain ⟨ws, hbs, _⟩ := refresh_step_body root hbroot
  let cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0 :=
    ⟨refreshStepInputs root, ws⟩
  obtain ⟨sm, tp, newMask, eg, _, _, _, hs, htp, S, heg, hrow, hfull⟩ :=
    initial_full_sampler_with_mask_run hrun octx rfl hbo witness hbroot cS rfl hbs
  have hxv := hrun.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 0
  let x : Fin 2 := ⟨(external.input_22 0).toNat, by omega⟩
  have hxbit : familyAtInt external.input_22 0 = Int.ofNat x := by
    have h : familyAtInt external.input_22 0 = external.input_22 0 := rfl
    exact h.trans (Int.toNat_of_nonneg hxv.1).symm
  obtain ⟨wl, hbl⟩ := Stage_obfuscate.refresh_lane_body octx hbo x
  let cL : Stage_obfuscate.parallel_generatedRoot_100.Ctx Backend.backend model GeneratedClaim.stage_0_params x :=
    ⟨Stage_obfuscate.refreshLaneInputs octx, wl⟩
  have hm : 1 * Backend.layout0.digitCount = 25 := by simpa using layout0_digits
  obtain ⟨e, he, Hlabel, Hpayload⟩ := label_refresh_run hrun octx rfl hbo witness hbroot
    cS rfl hbs x hxbit cL rfl hbl backend_layout rfl hm runGadget_runs S hs htp heg hrow
  have hlabel : ∀ r : Fin 1,
      Rel newMask (rootKey model (sequential_generatedRoot_79.w_308_0 cS)
        tagLabel [.bytes wMember, .integer r] 1)
        (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair newMask j) • runGadget)
        ![sequential_generatedRoot_79.w_707_0 cS r, sequential_generatedRoot_79.w_707_1 cS r] 1 := by
    intro r
    rw [Subsingleton.elim r 0]
    exact Hlabel
  have SR := refresh_invariant_of_label hrun octx rfl hbo witness hbroot cS rfl hbs
    x hxbit cL rfl hbl runGadget_runs S htp heg hrow hfull hlabel (fun _ ↦ ⟨e, he, rfl⟩)
  have hanchor : sequential_generatedRoot_79.w_780_0 cS 0 =
      Stage_obfuscate.generatedRoot.w_0_0 octx 0 := by
    have hout := (Stage_obfuscate.generatedRoot.facts octx hbo).c5.hout
    simp only [cS, sequential_generatedRoot_79.w_780_0, refreshStepInputs,
      generatedRoot.w_78_0, root, evalCtx, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  rw [hanchor] at SR
  have hz : (external.input_5 ⟨initialTransitionIndex external, by
      have := initialTransitionIndex_lt hrun.1; omega⟩).toNat =
      (idealEntry external.input_5 0 index0).toNat := by
    have hy := hrun.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 0
    have hz0 := hrun.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
    have hi : initialTransitionIndex external = index0.val := by
      unfold initialTransitionIndex
      omega
    simp [idealEntry, hi]
  rw [hz] at SR
  have hp : ∀ r : Fin 1, sequential_generatedRoot_79.w_787_0 cS r =
      fun _ _ ↦ reducePoly modulus_0 8 (Xe e) := by
    intro r
    rw [Subsingleton.elim r 0]
    exact Hpayload
  obtain ⟨SL, hpL⟩ := lastInput_of_refreshed_body root ws hbs SR hp
  exact final_of_lastInput hrun octx rfl hbo index0 index1 hindex1 witness hbroot htp
    runGadget_runs SL hpL

/-- The frozen generated toy DIO2 label-hash correctness claim. -/
theorem correctness : GeneratedClaim.CorrectnessClaim := correct correctInputs
end LHProof
'''
(P/'proof/LHCorrectRun.lean').write_text(text)
print('Generated complete toy correctness assembly')
