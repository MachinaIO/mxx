#!/usr/bin/env python3
"""Lift the first encrypted hash layer over its actual 1600-member parent loop.

Retain the actual output keys, rows and clear family. All members share the
same mask and bound; no independently chosen loop witnesses are identified.
Usage: gen_lh_hash_state_family.py
"""
import re
from lh_nest import P, ef, call
parent='sequential_generatedRoot_79'
sc='parallel_sequential_generatedRoot_79_526'
f,g,width,_,txt=call(ef,parent,sc)
assert width==1600
whole='('+txt
level=0
for k,ch in enumerate(whole):
    level+=(ch=='(')-(ch==')')
    if level==0:break
inputs=whole[:k+1].replace('ctx','cS')
params=(P/'proof/LHHashStateEncoding.lean').read_text().split('theorem hash_state_encoding',1)[1].split(' :\n    ∃ α',1)[0]
params=params.replace('{step member : Nat}', '{step : Nat}')
params=params.replace(f'(c : {sc}.Ctx backend model params step member)', f'(cS : {parent}.Ctx backend model params step)')
params=params.replace(f'(hb : {sc}.body backend model params step member c.inputs out c.witness)', f'(hbS : {parent}.body backend model params step cS.inputs out cS.witness)')
for a,b in [(12,520),(338,525),(85,521),(96,523),(89,522),(98,524)]:
    params=params.replace(f'{sc}.w_{a}_0 c',f'{parent}.w_{b}_0 cS')
outs=[f'{parent}.w_526_{j} cS i' for j in range(7)]
K=f'![_KEY_]'.replace('_KEY_',f'![{outs[0]}, {outs[1]}], ![{outs[2]}, {outs[3]}]')
text='''import LHHashStateEncoding
import LHRefreshOutput

/-! Generated uniform encrypted hash-state family. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
text+=f'''/-- Every actual hash-state member encodes its signed-two clear payload. -/
theorem hash_state_family{params} (i : Fin 1600) :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm {K} (fun j ↦ reducePoly modulus_0 8 ((2 * α) * unitPair sm j) • G)
        ![{outs[4]}, {outs[5]}] (4 * ((25 + 25) * 8 * (L.base / 2)) + 4) ∧
      {outs[6]} = fun _ _ ↦ reducePoly modulus_0 8 (2 * α) := by
  obtain ⟨w, hw⟩ := ({parent}.facts cS hbS).c{g}.{f} i
  let c : {sc}.Ctx backend model params step i := ⟨{inputs}, w⟩
  have hbc : {sc}.body backend model params step i c.inputs _ c.witness := hw
  obtain ⟨α, hα, hrel, hpayload⟩ := hash_state_encoding c hbc μ hL hexact hm hG
    hμ hclear hchain hpub
  have ho := ({sc}.facts c hbc).c30.hout
  have hout : ({', '.join(outs)}, ()) =
      ({', '.join(f'{sc}.w_{v}_0 c' for v in [267,279,291,303,413,439,478])}, ()) := by
    exact ho
  refine ⟨α, hα, ?_, ?_⟩
  · have h0 := congrArg (fun v ↦ v.1) hout
    have h1 := congrArg (fun v ↦ v.2.1) hout
    have h2 := congrArg (fun v ↦ v.2.2.1) hout
    have h3 := congrArg (fun v ↦ v.2.2.2.1) hout
    have h4 := congrArg (fun v ↦ v.2.2.2.2.1) hout
    have h5 := congrArg (fun v ↦ v.2.2.2.2.2.1) hout
    dsimp only at h0 h1 h2 h3 h4 h5
    rw [h0, h1, h2, h3, h4, h5]
    exact hrel
  · have h6 := congrArg (fun v ↦ v.2.2.2.2.2.2.1) hout
    dsimp only at h6
    rw [h6]
    exact hpayload
end Stage_evaluate
'''
# Output tuples are right-nested, as in the generated IR.
def tup(v):
    return '('+v[0]+', '+tup(v[1:])+')' if v else '()'
text=text.replace('('+', '.join(outs)+', ())',tup(outs))
text=text.replace('('+', '.join(f'{sc}.w_{v}_0 c' for v in [267,279,291,303,413,439,478])+', ())',tup([f'{sc}.w_{v}_0 c' for v in [267,279,291,303,413,439,478]]))
# Locate the final Facts group without depending on chunk numbering.
m=re.search(r'^structure '+sc+r'\.Facts_(\d+).*?\n(?:(?:  .*\n))*?  hout : outputs =',ef,re.M)
text=text.replace('.c30.hout',f'.c{m[1]}.hout')
(P/'proof/LHHashStateFamily.lean').write_text(text)
print('Generated actual uniform hash-state family')
