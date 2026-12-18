#!/usr/bin/env python3
"""Identify the two actual copies of the first chi layer's B operand.

Use hash sampling and family-read determinism, plus the equal literal selector
tables. This is equality of the actual key/row outputs, independent of the
existential integer messages chosen by the operand relation theorems.

Usage: gen_lh_hash_operand_shared.py
"""
import re
from lh_nest import P, ef
sc='parallel_sequential_generatedRoot_79_526'
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
facts={}
for m in re.finditer(r'^structure '+sc+r'\.Facts_(\d+) .*?\n((?:  \S.*\n)+)',ef,re.M):
    for fm in re.finditer(r'  (h\d+_\d+) : (.*)',m[2]):facts[fm[1]]=(int(m[1]),fm[2])
def select(n):
    g,t=facts[f'h{n}_0'];ws=[int(w) for w in re.findall(sc+r'\.w_(\d+)_0',t)]
    assert len(ws)==5
    return g,ws[0],ws[1:4]
header='''import LHHashSigns
import LHLastInput

/-! Generated equality of actual duplicated initial chi operands. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
text=header
for a,b in zip([136,140,144,148,168,171],[206,213,223,227,247,250]):
    ga,ia,aa=select(a);gb,ib,bb=select(b)
    text+=f'''/-- Actual duplicate operand outputs {a} and {b} agree. -/
theorem hash_operand_shared_{a}_{b} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member : Nat}} (c : {sc}.Ctx backend model params step member) {{out : _}}
    (hb : {sc}.body backend model params step member c.inputs out c.witness) :
    {sc}.w_{a}_0 c = {sc}.w_{b}_0 c := by
  have F := {sc}.facts c hb
'''
    for branch in [0,2]:
        av,bv=aa[branch],bb[branch]
        text+=f'  have h{branch} : {sc}.w_{av}_0 c = {sc}.w_{bv}_0 c := by\n'
        if a<160:
            text+='    rw ['+', '.join(f'LHProof.hashSample_eq F.c{facts[f"h{v}_0"][0]}.h{v}_0' for v in [av,bv])+']\n    all_goals rfl\n'
        elif branch==0:
            text+=f'    exact (familyGetDynamic_at F.c{facts[f"h{av}_0"][0]}.h{av}_0).trans\n      (familyGetDynamic_at F.c{facts[f"h{bv}_0"][0]}.h{bv}_0).symm\n'
        else:text+='    rfl\n'
    exponent=int(re.findall(sc+r'\.w_(\d+)_0',d[f'w_{aa[1]}_0'])[1])
    text+=f'''  have h1 : {sc}.w_{aa[1]}_0 c = {sc}.w_{bb[1]}_0 c := by
    change multiplyMonomial ({sc}.w_{aa[2]}_0 c) ({sc}.w_{exponent}_0 c) =
      multiplyMonomial ({sc}.w_{bb[2]}_0 c) ({sc}.w_{exponent}_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v ({sc}.w_{exponent}_0 c)) h2
  apply hash_select_unique F.c{ga}.h{a}_0
  have h := F.c{gb}.h{b}_0
  change select ({sc}.w_{ia}_0 c)
    [{', '.join(sc+f'.w_{v}_0 c' for v in bb)}] ({sc}.w_{b}_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

'''
text+='end Stage_evaluate\n'
(P/'proof/LHHashOperandShared.lean').write_text(text)
