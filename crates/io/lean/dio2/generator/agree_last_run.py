#!/usr/bin/env python3
"""Emit `LHAgreeLastRun.agree_last_run`: the root leaves of the last step's key agreement,
discharged in a run (packed published families, external tables, root hash keys)."""
import re
from pathlib import Path

P = Path('../worst-n8-labelhash/proof')
gen = (P / 'LHAgreeLastGen.lean').read_text()
root = gen[gen.index('theorem agree_generatedRoot__parallel_generatedRoot_23'):]
stmt = root[:root.index(':= by\n')]
leaves = re.findall(r'\n    \((leaf\d+) : (.*?)\)(?=\n    \(leaf|\s*:\n)', stmt, re.S)
concl = stmt[stmt.rindex(') :\n') + 4:].strip()

EVAL = {16: 'external.input_22', 21: 'external.input_4', 79: 'external.input_2',
        86: 'external.input_19', 87: 'external.input_18'}
PACK = {75: (25, 4, 0), 76: (27, 4, 1), 77: (29, 4, 2), 78: (31, 4, 3), 80: (41, 1, 8), 81: (43, 1, 9),
        82: (33, 8, 4), 83: (35, 8, 5), 84: (37, 8, 6), 85: (39, 8, 7), 88: (45, 16, 10),
        89: (47, 16, 11), 90: (49, 16, 12), 91: (51, 16, 13)}
OBF = {8: 'external.input_4', 0: 'external.input_2', 9: 'external.input_19', 10: 'external.input_18'}
CHUNK = {0: 'w_5_0', 1: 'w_5_1', 2: 'w_5_2', 3: 'w_5_3', 4: 'w_6_0', 5: 'w_6_1', 6: 'w_6_2',
         7: 'w_6_3', 8: 'w_11_2', 9: 'w_11_3', 10: 'w_16_2', 11: 'w_16_3', 12: 'w_20_2', 13: 'w_20_3'}
GROUP = {25: 0, 27: 0, 29: 0, 31: 0, 33: 0, 35: 0, 37: 1, 39: 1, 41: 1, 43: 1, 45: 1, 47: 1, 49: 1, 51: 1}
ECTX = '(evalCtx (model := model) external execution witness)'

lines = []
for k, v in EVAL.items():
    lines.append(f'  have eE{k} : (evalInputs external execution){".2" * k}.1 = {v} := rfl')
for k, (w, S, j) in PACK.items():
    lines.append(f'  have eE{k} : (evalInputs external execution){".2" * k}.1 = Stage_obfuscate.generatedRoot.w_{w}_0 octx := by')
    lines.append('    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]')
for k, v in OBF.items():
    lines.append(f'  have eO{k} : c.inputs{".2" * k}.1 = {v} := by')
    lines.append('    rw [hcin]')
    lines.append(f'    show octx.inputs{".2" * {8: 0, 0: 4, 9: 9, 10: 10}[k]}.1 = _')
    lines.append('    rw [hin]')
for j, wire in CHUNK.items():
    lines.append(f'  have eC{j} : Stage_obfuscate.parallel_generatedRoot_23.{wire} c = '
                 f'Stage_obfuscate.generatedRoot.w_23_{j} octx x := by rw [hco.{".2." * j}1] ' if False else
                 f'  have eC{j} : Stage_obfuscate.parallel_generatedRoot_23.{wire} c = '
                 f'Stage_obfuscate.generatedRoot.w_23_{j} octx x := (hco{".2" * j}.1).symm')
for w, g in GROUP.items():
    S = next(S for (ww, S, j) in PACK.values() if ww == w)
    lines.append(f'  have hpk{w} : ∀ m : Fin (2 * {S}), ∃ (w4 : Fin {S} → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)')
    lines.append(f'      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), (({S} : Nat) : Int) ≠ 0 ∧')
    lines.append(f'      0 ≤ ((m : Nat) : Int) / (({S} : Nat) : Int) ∧ ((m : Nat) : Int) / (({S} : Nat) : Int) < 2 ∧')
    j = next(j for (ww, S2, j) in PACK.values() if ww == w)
    lines.append(f'      familyGetDynamic (Stage_obfuscate.generatedRoot.w_23_{j} octx) (((m : Nat) : Int) / (({S} : Nat) : Int)) w4 ∧ (({S} : Nat) : Int) ≠ 0 ∧')
    lines.append(f'      0 ≤ ((m : Nat) : Int) % (({S} : Nat) : Int) ∧ ((m : Nat) : Int) % (({S} : Nat) : Int) < (({S} : Nat) : Int) ∧')
    lines.append(f'      familyGetDynamic w4 (((m : Nat) : Int) % (({S} : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_{w}_0 octx m = w6 := by')
    lines.append('    intro m')
    lines.append(f'    obtain ⟨w4, w6, hcc⟩ := OF.c{g}.h{w}_0 m')
    lines.append('    exact ⟨w4, w6, hcc⟩')

proofs = []
for name, text in leaves:
    vs = re.findall(r'∀ (\w+) : Nat, \1 < (\d+) →', text)
    used_e = sorted({int(m.group(1).count('.2')) for m in re.finditer(r'ce\.inputs((?:\.2)*)\.1', text)})
    used_o = sorted({int(m.group(1).count('.2')) for m in re.finditer(r'co\.inputs((?:\.2)*)\.1', text)})
    chunks = sorted({j for j, wire in CHUNK.items() if f'parallel_generatedRoot_23.{wire} co' in text})
    intro = ('intro ' + ' '.join(f'{v} h{v}' for v, _ in vs) + '; ') if vs else ''
    simps = [f'eE{k}' for k in used_e] + [f'eO{k}' for k in used_o] + [f'eC{j}' for j in chunks]
    if 16 in used_e:
        simps.append('hxb')
    tac = intro + (f'simp only [{", ".join(simps)}]; ' if simps else '')
    packs = [k for k in used_e if k in PACK]
    cases = ''.join(f'interval_cases {v} <;> ' for v, _ in vs)
    for k in packs:
        w, S, j = PACK[k]
        tac += f"rw [pack_member' (S := {S}) (s := {S}) rfl hpk{w} x (by {cases}decide) (by {cases}decide)]; "
    tac += 'all_goals rfl'
    if name == 'leaf2':
        tac = 'exact loopconst'
    proofs.append(f'  · {tac}')

out = f'''
/-- **The last step's keys agree in a run**: the transition LUT's key and the decoder smudge's
accumulated keys of the evaluation are the obfuscation's of the evaluator's chunk. -/
theorem agree_last_run {{model : HashModel}} {{external : GeneratedClaim.ExternalInputs}}
    {{execution : GeneratedClaim.Execution}}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_2_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_2_params
      octx.inputs execution.«stage_2» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_3_params
      (evalInputs external execution) execution.«stage_3» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 {ECTX} = ((x.val : Nat) : Int))
    (c : Stage_obfuscate.parallel_generatedRoot_23.Ctx Backend.backend model
      GeneratedClaim.stage_2_params x)
    (hc : Stage_obfuscate.parallel_generatedRoot_23.body Backend.backend model
      GeneratedClaim.stage_2_params x c.inputs
        (Stage_obfuscate.generatedRoot.w_23_0 octx x, Stage_obfuscate.generatedRoot.w_23_1 octx x,
          Stage_obfuscate.generatedRoot.w_23_2 octx x, Stage_obfuscate.generatedRoot.w_23_3 octx x,
          Stage_obfuscate.generatedRoot.w_23_4 octx x, Stage_obfuscate.generatedRoot.w_23_5 octx x,
          Stage_obfuscate.generatedRoot.w_23_6 octx x, Stage_obfuscate.generatedRoot.w_23_7 octx x,
          Stage_obfuscate.generatedRoot.w_23_8 octx x, Stage_obfuscate.generatedRoot.w_23_9 octx x,
          Stage_obfuscate.generatedRoot.w_23_10 octx x, Stage_obfuscate.generatedRoot.w_23_11 octx x,
          Stage_obfuscate.generatedRoot.w_23_12 octx x, Stage_obfuscate.generatedRoot.w_23_13 octx x,
          Stage_obfuscate.generatedRoot.w_23_14 octx x, ())
        c.witness)
    (hcin : c.inputs = (Stage_obfuscate.generatedRoot.w_16_0 octx, Stage_obfuscate.generatedRoot.w_3_0 octx,
        Stage_obfuscate.generatedRoot.w_17_0 octx, Stage_obfuscate.generatedRoot.w_18_0 octx,
        Stage_obfuscate.generatedRoot.w_19_0 octx, Stage_obfuscate.generatedRoot.w_20_0 octx,
        Stage_obfuscate.generatedRoot.w_0_0 octx, Stage_obfuscate.generatedRoot.w_0_1 octx,
        Stage_obfuscate.generatedRoot.w_2_0 octx, Stage_obfuscate.generatedRoot.w_21_0 octx,
        Stage_obfuscate.generatedRoot.w_22_0 octx, ())) :
    {concl.replace(' ce)', f' {ECTX})').replace('(ce.', f'({ECTX}.').replace(' co)', ' c)').replace('ce L hm', f'{ECTX} Backend.layout0 layout0_digits')} := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hout := OF.c4.hout
  have hco := (Stage_obfuscate.parallel_generatedRoot_23.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_23.outs, Prod.mk.injEq] at hco
  have EF := Stage_evaluate.generatedRoot.facts {ECTX} hbody
  have hxb : familyAtInt external.input_22 1 = Int.ofNat x := by
    have h := familyGetDynamic_at EF.c0.h82_0
    rw [hx] at h
    exact h.symm
  have loopconst : Stage_evaluate.generatedRoot.w_105_1 {ECTX} =
      Stage_obfuscate.parallel_generatedRoot_23.w_33_1 c := by
    have h105 := iterRuns_one EF.c0.h105_1
    have h33 := iterRuns_one' (Stage_obfuscate.parallel_generatedRoot_23.facts c hc).c0.h33_1
    simp only [Stage_evaluate.sequential_generatedRoot_105, Stage_evaluate.sequential_generatedRoot_105.constraints_0,
      Stage_obfuscate.sequential_parallel_generatedRoot_23_33,
      Stage_obfuscate.sequential_parallel_generatedRoot_23_33.constraints_0, Prod.mk.injEq] at h105 h33
    rw [h105.2.1, h33.2.1]
    simp [Stage_evaluate.generatedRoot.w_103_0, Stage_evaluate.generatedRoot.w_102_0, Stage_evaluate.generatedRoot.w_104_0,
      Stage_obfuscate.parallel_generatedRoot_23.w_30_0, Stage_obfuscate.parallel_generatedRoot_23.w_31_0,
      Stage_obfuscate.parallel_generatedRoot_23.w_32_0]
''' + '\n'.join(lines) + f'''
  refine agree_generatedRoot__parallel_generatedRoot_23 {ECTX} c hbody hc backend_layout layout0_digits
    {" ".join("?_" for _ in leaves)}
''' + '\n'.join(proofs) + '\n'
src = (P / 'LHAgreeLastRun.lean').read_text()
a = src.index('\nend LHProof')
src = src[:a]
marker = '\n/-- **The last step\'s keys agree in a run**'
if marker in src:
    src = src[:src.index(marker)]
(P / 'LHAgreeLastRun.lean').write_text(src + out + '\nend LHProof\n')
print(len(leaves), 'leaves')
