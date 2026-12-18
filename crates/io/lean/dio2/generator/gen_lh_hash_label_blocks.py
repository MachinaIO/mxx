#!/usr/bin/env python3
"""Assemble the four actual encrypted label hash blocks with their packing steps.

Use the real interleaved A/B/C/D dependency paths. Each block preserves its
actual clear payload and propagates the uniform bound 176*T + 12*I, where
T is one normalized multiplication's contribution from the preceding state.
Usage: gen_lh_hash_label_blocks.py
"""
import re,json
from lh_nest import P
sc='parallel_sequential_generatedRoot_79_706'
trace=[x for x in json.loads((P/'trace.json').read_text()) if x['lowering']==14814343354807005356 and next(iter(x['values'].values()))[0]==sc];byid={t['output']:t for t in trace}
def ws(t):return [t['values'][f'key.{a}.{j}'][1] for a in range(2) for j in range(2)]+[t['values'][f'row.{j}'][1] for j in range(2)]+[t['values']['payload'][1]]
def key(w):return '!['+', '.join('!['+', '.join(sc+f'.w_{v}_0 c' for v in rr)+']' for rr in [w[:2],w[2:4]])+']'
def row(w):return '!['+', '.join(sc+f'.w_{v}_0 c' for v in w[4:6])+']'
params=(P/'proof/LHHashLabelProducts_0.lean').read_text().split('theorem hash_label_product_0',1)[1].split('    {ν : ErrorPoly 8}',1)[0]
chunks=[]
for b in range(4):
 a=4*b;prod=(P/f'proof/LHHashLabelProducts_{a}.lean').read_text();inputparams=prod.split('    {ν : ErrorPoly 8}',1)[1].split(' :\n    ∃ ρ',1)[0]
 inputparams='    {ν : ErrorPoly 8}'+inputparams
 firstsite=re.search(r'\(hinput : Rel sm \((\S+)\.sourceKey c\)',inputparams)[1]
 # First block's literal public base appears in three independent captures.
 extra=''
 if b==0:
  for k,w in enumerate([[41,1267,1294,1320,4957,5924,6556],[21,1263,1290,1316,4939,5921,6536]],1):
   extra+=f'''    (hbase{k} : Rel sm {key(w)}
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) {row(w)} I)
    (pbase{k} : {sc}.w_{w[6]}_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
'''
 out=ws(byid[57+55*b])
 text='\n'.join(f'import LHHashLabelProducts_{a+k}' for k in range(4))+f'\nimport LHHashLabelLinear_{b}\n\n'+'''/-! Generated actual encrypted label block assembly. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''+f'''/-- Actual label block {b}, including its chi sum and packing operation. -/
theorem hash_label_block_{b}{params}{inputparams}
{extra}    : ∃ ρ : ErrorPoly 8, Rel sm {key(out)}
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) {row(out)}
      (176 * ((25+25)*8*B*(L.base/2)) + 12*I) ∧
      {sc}.w_{out[6]}_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
'''
 for k,dep in enumerate(['input','A','A','B']):
  letter='ABCD'[k]
  h,p=('hinput','hpinput') if dep=='input' else ('H'+dep,'P'+dep)
  text+=f'  obtain ⟨ν{letter}, H{letter}, P{letter}⟩ := hash_label_product_{a+k} c hb μ hstate hclear hμ hL hexact hm hG {h} {p}\n'
 ops=[('B',None),('A','47'),('48','C'),('49','D'),('50',None),('base1',None),('base2','52'),('53',None),('51',None),('51','55'),('54','56')]
 for k,(x,y) in enumerate(ops,47):
  def arg(z):
   if z.startswith('base'):
    return f'h{z} p{z}' if b==0 else 'hinput hpinput'
   return 'H'+z+' P'+z
  yy=str(int(y)+55*b) if y is not None and y.isdigit() else y
  xx=str(int(x)+55*b) if x.isdigit() else x
  text+=f'  obtain ⟨H{k+55*b}, P{k+55*b}⟩ := hash_label_linear_{k+55*b} c {arg(xx)}'+(' '+arg(yy) if yy else '')+'\n'
 text+=f'''  refine ⟨_, H{57+55*b}.mono ?_, P{57+55*b}⟩
  omega
end Stage_evaluate
'''
 name=f'LHHashLabelBlocks_{b}';chunks.append(name);(P/f'proof/{name}.lean').write_text(text)
(P/'proof/LHHashLabelBlocks.lean').write_text('\n'.join('import '+n for n in chunks)+'\n')
print('Generated four actual encrypted label hash blocks')
