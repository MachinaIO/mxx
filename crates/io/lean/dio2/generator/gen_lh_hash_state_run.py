#!/usr/bin/env python3
"""Connect the uniform encrypted hash-state family to the actual initial execution.

Use the retained initial mask identity, initial chain rows and the shared step
invariant's public-one rows. Clear input messages come from the root body Facts.
Usage: gen_lh_hash_state_run.py
"""
from lh_nest import P
params=(P/'proof/LHRefreshInvariantRun.lean').read_text().split('theorem refresh_invariant_of_label',1)[1].split('    (x : Fin 2)',1)[0]
params=params.replace(' (hrun : GeneratedClaim.Runs model external execution)','')
parent='sequential_generatedRoot_79'
outs=[f'{parent}.w_526_{j} cS i' for j in range(7)]
text='''import LHHashStateFamily
import LHInitialChainRun
import LHHashClearRun
import LHRefInput

/-! Generated actual encrypted hash-state run proof. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
text+=f'''/-- Actual initial execution supplies every first-layer encrypted hash-state operand. -/
theorem hash_state_run{params}    {{G : ExactMatrix modulus_0 8 1 25}} {{sm tp : ErrorPoly 8}}
    (hs : Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 = reducePoly modulus_0 8 sm)
    {{L : RegularLayout modulus_0}} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {{z : Nat}} {{payload : Fin 1 → ErrorPoly 8}}
    {{anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}}
    (S : refreshInput cS G sm tp z 1 payload anchor) (i : Fin 1600) :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm ![![{outs[0]}, {outs[1]}], ![{outs[2]}, {outs[3]}]]
        (fun j ↦ reducePoly modulus_0 8 ((2 * α) * unitPair sm j) • G)
        ![{outs[4]}, {outs[5]}] (4 * ((25 + 25) * 8 * (L.base / 2)) + 4) ∧
      {outs[6]} = fun _ _ ↦ reducePoly modulus_0 8 (2 * α) := by
  let μ : Fin 8 → ErrorPoly 8 := fun r ↦ Xe ((8 * external.input_1 r) % 16).toNat
  have hseed : {parent}.w_520_0 cS = {parent}.w_345_0 cS := by
    simp only [{parent}.w_520_0, {parent}.w_345_0, hctx, refreshStepInputs]
  apply hash_state_family cS hbS μ hL hexact hm hG
  · intro r
    exact hash_error_sign_monomial (external.input_1 r)
  · intro r
    have hc := (generatedRoot.facts (evalCtx (model := model) external execution witness)
      hbroot).c0.h19_0 r
    change generatedRoot.w_19_0 (evalCtx (model := model) external execution witness) r =
      multiplyMonomial 1 (generatedRoot.w_18_0
        (evalCtx (model := model) external execution witness) r * 8) at hc
    simp only [{parent}.w_525_0, hctx, refreshStepInputs]
    rw [hc]
    funext a b
    fin_cases a; fin_cases b
    simp [μ, multiplyMonomial, reducePoly_Xe, generatedRoot.w_18_0,
      evalCtx, evalInputs, mul_comm]
  · intro r
    rw [hseed]
    exact initial_chain_input_run octx hin hob witness cS hctx hs hG r
  · have h0 := ({parent}.facts cS hbS).c25.h522_0
    have h1 := ({parent}.facts cS hbS).c25.h524_0
    have h0 := hash_family_at h0 0 rfl
    have h1 := hash_family_at h1 0 rfl
    rw [hseed, h0, h1]
    exact S.pub
end Stage_evaluate
'''
(P/'proof/LHHashStateRun.lean').write_text(text)
print('Generated actual encrypted hash-state run')
