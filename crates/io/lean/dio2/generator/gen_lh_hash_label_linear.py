#!/usr/bin/env python3
"""Prove all actual label chi additions, signed shifts and packing operations.

Propagate integer messages and bounds through all 44 non-public trace nodes.
The two literal public-base reads are retained as input contracts for assembly.
Usage: gen_lh_hash_label_linear.py
"""
import json,re
from lh_nest import P,ef
sc='parallel_sequential_generatedRoot_79_706'
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
trace=[x for x in json.loads((P/'trace.json').read_text()) if x['lowering']==14814343354807005356 and next(iter(x['values'].values()))[0]==sc]
byid={t['output']:t for t in trace}
def wires(t):return [t['values'][f'key.{a}.{j}'][1] for a in range(2) for j in range(2)]+[t['values'][f'row.{j}'][1] for j in range(2)]+[t['values']['payload'][1]]
def refs(w):return [int(x) for x in re.findall(sc+r'\.w_(\d+)_0',d[f'w_{w}_0'])]
def key(ws):return '!['+', '.join('!['+', '.join(sc+f'.w_{v}_0 c' for v in rr)+']' for rr in [ws[:2],ws[2:4]])+']'
def row(ws):return '!['+', '.join(sc+f'.w_{v}_0 c' for v in ws[4:6])+']'
def pl(ws):return sc+f'.w_{ws[6]}_0 c'
def closure(roots,stops):
 seen=set()
 def go(w):
  if w in seen or w in stops:return
  seen.add(w);v=d[f'w_{w}_0'];assert not v.startswith(('ctx.inputs','ctx.witness')),(w,v)
  for a in refs(w):go(a)
 for w in roots:go(w)
 return ', '.join(sc+f'.w_{n}_0' for n in sorted(seen))
header='''import LHHashRelAlgebra
import Stage_evaluate_Facts

/-! Generated actual label chi and packing linear operations. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
nonpub=[t for t in trace if not t['step'].startswith('MulPublic ')];assert len(nonpub)==44
chunks=[]
for block in range(4):
 text=header
 for t in nonpub[11*block:11*(block+1)]:
  i=t['output'];out=wires(t);st=t['step'];kind=st.split(' {')[0]
  isadd=kind=='Add'
  scalarids=[int(v) for v in re.findall(r'(?:input|lhs|rhs): Scalar\(WireId\((\d+)\)\)',st)]
  if isadd:
   if len(scalarids)==2:left,right=[wires(byid[x]) for x in scalarids]
   else:
    assert 'lhs: Member' in st and len(scalarids)==1
    right=wires(byid[scalarids[0]]);left=[refs(w)[0] for w in out]
   msg='ν + ρ';bound='B + C';action='hash_rel_add_message HA HB';inputs=[left,right];phase=None
  else:
   assert kind=='MulSmallConstant'
   coef=int(re.search(r'coefficients: \[(-?\d+)\]',st)[1])
   left=wires(byid[scalarids[0]]) if scalarids else [refs(w)[0] for w in out]
   inputs=[left]
   zero='shift: Const(0)' in st
   phase=None
   if not zero:
    cur=out[0]
    while not d[f'w_{cur}_0'].startswith('MxxRuntime.multiplyMonomial'):
     cur=refs(cur)[0]
    phase=refs(cur)[1]
   if coef==2:
    assert zero;msg='ν + ν';bound='B + B';action='hash_rel_add_message HA HA'
   elif coef==-1 and zero:msg='-ν';bound='B';action='hash_rel_neg_message HA'
   else:
    assert coef in [-1,1] and not zero
    msg=('' if coef==1 else '-')+f'(Xe (({sc}.w_{phase}_0 c) % 16).toNat * ν)'
    bound='B'
    action=f'hash_rel_shift_message ({sc}.w_{phase}_0 c) HA'
    if coef==-1:action=f'hash_rel_neg_message ({action})'
  text+=f'''/-- Actual linear label trace node {i}. -/
theorem hash_label_linear_{i} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member : Nat}} (c : {sc}.Ctx backend model params step member)
    {{sm ν : ErrorPoly 8}} {{G : ExactMatrix modulus_0 8 1 25}} {{B : Nat}}
    (HA : Rel sm {key(left)}
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) {row(left)} B)
    (PA : {pl(left)} = fun _ _ ↦ reducePoly modulus_0 8 ν)
'''
  if isadd:
   text+=f'''    {{ρ : ErrorPoly 8}} {{C : Nat}}
    (HB : Rel sm {key(right)}
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) {row(right)} C)
    (PB : {pl(right)} = fun _ _ ↦ reducePoly modulus_0 8 ρ)
'''
  text+=f'''    : Rel sm {key(out)}
      (fun j ↦ reducePoly modulus_0 8 (({msg}) * unitPair sm j) • G) {row(out)} ({bound}) ∧
      {pl(out)} = fun _ _ ↦ reducePoly modulus_0 8 ({msg}) := by
  constructor
  · convert {action} using 1
'''
  stops=set(sum(inputs,[]))
  if phase is not None:
   stops.add(phase)
   stops.update(int(w.split('_')[1]) for w,v in d.items() if v==d[f'w_{phase}_0'])
  rules=closure(out[:6],stops)
  text+=f'''    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [{rules}, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [{rules}, matrixAdd, matrixScale, multiplyMonomial,
          Matrix.add_apply, Matrix.neg_apply, Pi.add_apply, Pi.neg_apply]
      all_goals ring
      all_goals rfl
  · funext r column
    fin_cases r; fin_cases column
    simp only [{closure([out[6]],stops)}, PA{', PB' if isadd else ''}]
    norm_num only [matrixAdd, matrixScale, multiplyMonomial, Matrix.add_apply,
      map_add, map_neg, map_mul, reducePoly_Xe]
    all_goals ring
    all_goals rfl
'''
  if i in [52,53]:print('initial base',i,left)
 name=f'LHHashLabelLinear_{block}';chunks.append(name);(P/f'proof/{name}.lean').write_text(text+'\nend Stage_evaluate\n')
(P/'proof/LHHashLabelLinear.lean').write_text('\n'.join('import '+n for n in chunks)+'\n')
print('Generated all 44 actual label linear operations')
