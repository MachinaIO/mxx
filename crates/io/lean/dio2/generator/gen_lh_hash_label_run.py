#!/usr/bin/env python3
"""Connect the complete encrypted label hash to the actual initial execution.

Choose one signed-message family from the proved preceding state, transport
its actual keys, rows and clear payloads into the label call, and identify the
final reduced target with the already proved bounded clear monomial.
Usage: gen_lh_hash_label_run.py
"""
import re
from lh_nest import P,ef
sc='parallel_sequential_generatedRoot_79_706';parent='sequential_generatedRoot_79'
params=(P/'proof/LHHashStateRun.lean').read_text().split('theorem hash_state_run',1)[1].split(' (i : Fin 1600) :',1)[0]
keys=[f'{parent}.w_706_{j} cS 0' for j in range(4)]
K='!['+', '.join('!['+', '.join(r)+']' for r in [keys[:2],keys[2:]])+']'
# Keep parentheses around the uniform state bound in the raw label expression.
B='331760 * ((25+25)*8*(4*((25+25)*8*(L.base/2)) + 4)*(L.base/2)) + 20736'
group=re.search(r'^structure '+sc+r'\.Facts_(\d+).*?\n(?:(?:  .*\n))*?  hout : outputs =',ef,re.M)[1]
text='''import LHHashLabelEncoding
import LHHashStateRun

/-! Generated actual encrypted label-hash run with its bounded monomial target. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''+f'''/-- The actual raw label ciphertext encodes the same bounded monomial as publication. -/
theorem hash_label_run_with_raw{params} :
    ∃ e : Nat, e < 16 ∧ Rel sm {K}
      (fun j ↦ reducePoly modulus_0 8 ((256 * Xe e) * unitPair sm j) • G)
      ![{parent}.w_706_4 cS 0, {parent}.w_706_5 cS 0] ({B}) ∧
      {parent}.w_706_6 cS 0 = (fun _ _ ↦ reducePoly modulus_0 8 (256 * Xe e)) ∧
      {parent}.w_787_0 cS 0 = (fun _ _ ↦ reducePoly modulus_0 8 (Xe e)) := by
  classical
  choose μ hsign hstate hclear using fun i ↦ hash_state_run octx hin hob witness hbroot
    cS hctx hbS hs hL hexact hm hG S i
  obtain ⟨c, hinHash, hbc⟩ := hash_context706 cS hbS
  have hcs : ∀ i, Rel sm
      ![![{sc}.w_46_0 c i, {sc}.w_95_0 c i],
        ![{sc}.w_107_0 c i, {sc}.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![{sc}.w_111_0 c i, {sc}.w_113_0 c i]
      (4*((25+25)*8*(L.base/2)) + 4) := by
    intro i
    simpa only [{', '.join(sc+f'.w_{w}_0' for w in [46,95,107,109,111,113])}, hinHash,
      hashInputs706] using hstate i
  have hcp : ∀ i, {sc}.w_4991_0 c i =
      fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i) := by
    intro i
    simpa only [{sc}.w_4991_0, hinHash, hashInputs706] using hclear i
  have hpub : Rel sm (rootKey model ({sc}.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] 0)
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![{sc}.w_4933_0 c, {sc}.w_5919_0 c] 1 := by
    simp only [{sc}.w_12_0, {sc}.w_4933_0, {sc}.w_5919_0, hinHash, hashInputs706]
    have hseed : {parent}.w_519_0 cS = {parent}.w_345_0 cS := by
      simp only [{parent}.w_519_0, {parent}.w_345_0, hctx, refreshStepInputs]
    have h0 := hash_family_at ({parent}.facts cS hbS).c37.h704_0 0 rfl
    have h1 := hash_family_at ({parent}.facts cS hbS).c37.h705_0 0 rfl
    rw [hseed, h0, h1]
    exact S.pub
  obtain ⟨ρ, Hρ, Pρ⟩ := hash_label_encoding c hbc μ hcs hcp hsign hL hexact hm hG hpub
  have ho := ({sc}.facts c hbc).c{group}.hout
'''
# Read actual output wires directly from the final trace entry.
import json
t=next(t for t in json.loads((P/'trace.json').read_text()) if t['lowering']==14814343354807005356 and t['output']==222 and next(iter(t['values'].values()))[0]==sc)
actual=[t['values'][f'key.{a}.{j}'][1] for a in range(2) for j in range(2)]+[t['values'][f'row.{j}'][1] for j in range(2)]+[t['values']['payload'][1]]
for j,w in enumerate(actual):
 proj='.2'*j+'.1'
 text+=f'''  have ho{j} : {parent}.w_706_{j} cS 0 = {sc}.w_{w}_0 c := by
    exact congrArg (fun v ↦ v{proj}) ho
'''
text+=f'''  obtain ⟨e, he, hraw⟩ := hash_clear_raw
    (evalCtx (model := model) external execution witness) hbroot cS hctx hbS
  have hpoly : reducePoly modulus_0 8 ρ = reducePoly modulus_0 8 (256 * Xe e) := by
    have hh := congrArg (fun m ↦ m 0 0) ((ho6.trans Pρ).symm.trans hraw)
    simpa only [map_mul, map_ofNat, reducePoly_Xe] using hh
  refine ⟨e, he, ?_, ?_, ?_⟩
  · rw [ho0, ho1, ho2, ho3, ho4, ho5]
    apply Hρ.target_eq
    funext j r column
    simp only [Matrix.smul_apply, smul_eq_mul, map_mul, hpoly]
  · simpa only [map_mul, map_ofNat, reducePoly_Xe] using hraw
  · exact hash_pack_publish (({parent}.facts cS hbS).c40.h787_0 (0 : Fin 1)) e hraw

/-- The actual raw label ciphertext encodes the same bounded monomial as publication. -/
theorem hash_label_run{params} :
    ∃ e : Nat, e < 16 ∧ Rel sm {K}
      (fun j ↦ reducePoly modulus_0 8 ((256 * Xe e) * unitPair sm j) • G)
      ![{parent}.w_706_4 cS 0, {parent}.w_706_5 cS 0] ({B}) ∧
      {parent}.w_787_0 cS 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e) := by
  obtain ⟨e, he, H, _, hp⟩ := hash_label_run_with_raw octx hin hob witness hbroot
    cS hctx hbS hs hL hexact hm hG S
  exact ⟨e, he, H, hp⟩
end Stage_evaluate
'''
(P/'proof/LHHashLabelRun.lean').write_text(text)
print('Generated actual encrypted label-hash run')
