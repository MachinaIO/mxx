#!/usr/bin/env python3
"""Generate canonical first hash-state site keys under distinct declaration names.

Preserve existing raw-encoding site signatures. Add separately named current
site contracts for evaluator/obfuscator key agreement without import collisions.
Usage: gen_lh_hash_state_sites.py
"""
import json
from lh_nest import P
import gen_lh_sites as S
f,b,o=S.load_facts(P/'generated');S.FIELDS.update(f)
scopes=json.loads((P/'scopes.json').read_text());cache={}
def scope(n):
 if n not in cache:cache[n]=S.Scope(n,scopes['evaluate/'+n],f)
 return cache[n]
pieces=[]
for t in json.loads((P/'trace.json').read_text()):
 if t['lowering']!=2555351990946549580 or not t['step'].startswith('MulPublic '):continue
 v=t['values']['row.0'];s=scope(v[0]);name='hash_site_'+s.name+'_'+str(v[1])
 pieces.append(S.emit_product(name,s,[tuple(t['values'][f'row.{j}'][1:]) for j in range(2)],'MulPublic',P/'proof',b,o))
text='''import Stage_evaluate_Facts
import LHLanes_Stage_evaluate
import LHSite

/-! Generated separately named actual first hash-state site contracts. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''+''.join(pieces)+'\nend Stage_evaluate\n'
(P/'proof/LHHashStateSites_0.lean').write_text(text)
(P/'proof/LHHashStateSites.lean').write_text('import LHHashStateSites_0\n')
print('Generated three separately named first hash-state sites')
