#!/usr/bin/env python3
"""Generate only missing key-only lane adapters needed by both actual label hashes.

Read the trace to find the required column lanes and member-sum loops. Preserve
all existing lane modules and emit separate bounded chunks, avoiding unrelated
regeneration and keeping each elaboration well below ten minutes.
Usage: gen_lh_hash_key_lanes.py
"""
import re,json
from lh_nest import P
import gen_lh_sites as S
import gen_lh_lanes as L
S.STAGE='obfuscate';S.MODULE='Stage_obfuscate'
f,b,o=S.load_facts(P/'generated');S.FIELDS.update(f)
scopes=json.loads((P/'scopes.json').read_text());cache={}
def scope(n):
 if n not in cache:cache[n]=S.Scope(n,scopes['obfuscate/'+n],f)
 return cache[n]
required_lanes=set();required_steps=set()
for t in json.loads((P/'trace_obfuscate.json').read_text()):
 if t['lowering'] not in [2555351990946549580,14814343354807005356] or not t['step'].startswith('MulPublic '):continue
 v=t['values']['key.0.0'];s=scope(v[0]);loop=s.args(v[1])[0][0]
 act=S.key_action(s,loop)
 required_lanes.add(act['lane_scope']);required_steps.add(act['step_scope'])
existing=''.join(p.read_text() for p in (P/'proof').glob('LHLanes_Stage_obfuscate_[0-9]*.lean'))+''.join(p.read_text() for p in (P/'proof').glob('LHSums_Stage_obfuscate_[0-9]*.lean'))
blocks={};nota={}
for _,text in L.module_text(P/'generated','Stage_obfuscate'):
 blocks.update(L.blocks(text));nota.update(L.notations(text))
pieces=[]
for sc in sorted(required_lanes|set(required_steps)):
 if re.search(r'^theorem '+sc+r'\.(?:lane|step) ',existing,re.M):continue
 _,header,body=blocks[sc]
 pieces.append(L.adapter(sc,header,body,blocks,nota) if sc in required_lanes else L.sum_adapter(sc,header,body,blocks,nota))
notes='\n'.join(f'local notation "{k}" => {v}' for k,v in nota.items())
chunks=[]
for start in range(0,len(pieces),30):
 name=f'LHLanes_Stage_obfuscate_hash_{len(chunks)}';chunks.append(name)
 text='''import Stage_obfuscate
import LHColumn2

/-! Generated missing key-only hash column lanes and sums. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
set_option linter.unusedVariables false
namespace Stage_obfuscate
'''+notes+'\n'+''.join(pieces[start:start+30])+'\nend Stage_obfuscate\n'
 (P/f'proof/{name}.lean').write_text(text)
(P/'proof/LHHashKeyLanes.lean').write_text('import LHLanes_Stage_obfuscate\n'+''.join('import '+n+'\n' for n in chunks))
print(f'Generated {len(pieces)} missing hash lane/sum adapters in {len(chunks)} chunks')
