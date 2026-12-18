#!/usr/bin/env python3
"""Close actual public-one base selectors of the first label parity product and packing inputs.

The captured member index is literal sixteen, selecting the public-one branch.
Derive every selected key and ciphertext from its Facts and the shared public
encoding, retaining the actual clear base payload.
Usage: gen_lh_hash_label_bases.py
"""
import json,re
from lh_nest import P,ef
sc='parallel_sequential_generatedRoot_79_706'
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
ss=''.join(p.read_text() for p in sorted((P/'proof').glob('LHScaledHashSites_*.lean')))
facts={}
for m in re.finditer(r'^structure '+sc+r'\.Facts_(\d+).*?\n((?:  \S.*\n)+)',ef,re.M):
 for fm in re.finditer(r'  (h\d+_\d+) : (.*)',m[2]):facts[fm[1]]=(int(m[1]),fm[2])
pubs=[x for x in json.loads((P/'trace.json').read_text()) if x['lowering']==14814343354807005356 and next(iter(x['values'].values()))[0]==sc and x['step'].startswith('MulPublic ')]
def closure(w):
 seen=set()
 def go(w):
  if w in seen:return
  seen.add(w);v=d[f'w_{w}_0'];assert not v.startswith(('ctx.inputs','ctx.witness')),(w,v)
  for a in re.findall(sc+r'\.w_(\d+)_0',v):go(int(a))
 go(w)
 return ', '.join(sc+f'.w_{n}_0' for n in sorted(seen))
def ws(site,name):
 v=re.search(r'noncomputable abbrev '+site+r'\.'+name+r' [^\n]*\n[^\n]* :=\n  ([^\n]*)',ss)[1]
 return [int(n) for n in re.findall(sc+r'\.w_(\d+)_0',v)]
def key(k):return '!['+ ', '.join('!['+', '.join(sc+f'.w_{v}_0 c' for v in r)+']' for r in [k[:2],k[2:]])+']'
text='''import LHHashLabelOperands
import LHLastInput

/-! Generated actual public bases for the label parity products. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
for seg in range(3):
 t=pubs[0];site='scaled_site_'+sc+'_'+str(t['values']['row.0'][1])
 if seg==0:
  ks=ws(site,'sourceKey');rs=ws(site,'cs')
  pin=int(re.findall(sc+r'\.w_(\d+)_0',d['w_'+str(t['values']['payload'][1])+'_0'])[1])
 else:
  cfg=[41,1267,1294,1320,4957,5924,6556] if seg==1 else [21,1263,1290,1316,4939,5921,6536]
  ks,rs,pin=cfg[:4],cfg[4:6],cfg[6]
 keytype=f'({site}.sourceKey c)' if seg==0 else key(ks)
 rowtype=f'({site}.cs c)' if seg==0 else '!['+', '.join(sc+f'.w_{v}_0 c' for v in rs)+']'
 branches=[];eqs=[]
 for k,w in enumerate(ks+rs+[pin]):
  group,ft=facts[f'h{w}_0'];ww=[int(a) for a in re.findall(sc+r'\.w_(\d+)_0',ft)];assert 'select' in ft and len(ww)==5
  ix,*choices,_=ww;branch=choices[2];branches.append(branch)
  eqs.append(f'''  have hs{k} := hash_select_at F.c{group}.h{w}_0 (⟨2, by decide⟩ : Fin 3)
    (by norm_num [{closure(ix)}])
  change {sc}.w_{w}_0 c = {sc}.w_{branch}_0 c at hs{k}
''')
 assert branches[4:6]==[4933,5919]
 text+=f'''/-- The actual parity base {seg} is the shared public-one encoding. -/
theorem hash_label_base_{seg} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member : Nat}} (c : {sc}.Ctx backend model params step member) {{out : _}}
    (hb : {sc}.body backend model params step member c.inputs out c.witness)
    {{sm : ErrorPoly 8}} {{G : ExactMatrix modulus_0 8 1 25}}
    (hpub : Rel sm (rootKey model ({sc}.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![{sc}.w_4933_0 c, {sc}.w_5919_0 c] 1) :
    Rel sm {keytype}
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G)
      {rowtype} 1 ∧
      {sc}.w_{pin}_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
  have F := {sc}.facts c hb
'''+''.join(eqs)
 text+=f'''  have hk : {key(branches[:4])} = rootKey model ({sc}.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step) := by
    rw [{', '.join(f'LHProof.hashSample_eq F.c{facts[f"h{w}_0"][0]}.h{w}_0' for w in branches[:4])}]
    rfl
  constructor
  · change Rel sm {key(ks)} _ ![{sc}.w_{rs[0]}_0 c, {sc}.w_{rs[1]}_0 c] 1
    rw [hs0, hs1, hs2, hs3, hs4, hs5, hk]
    simpa only [one_mul] using hpub
  · rw [hs6]
    funext r column
    fin_cases r; fin_cases column
    simp only [map_one]
    rfl
'''
(P/'proof/LHHashLabelBases.lean').write_text(text+'\nend Stage_evaluate\n')
print('Generated three actual initial public-one label bases')
