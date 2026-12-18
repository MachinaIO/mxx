#!/usr/bin/env python3
"""Compose the sixteen eleven-factor encrypted label parity products.

Each segment propagates its actual input relation and clear payload through
normalized public multiplication, retaining one old mask and the sharp linear
error bound. Initial public-one selectors are a separate boundary contract.
Usage: gen_lh_hash_label_products.py
"""
import json,re
from lh_nest import P,ef
sc='parallel_sequential_generatedRoot_79_706'
trace=[x for x in json.loads((P/'trace.json').read_text()) if x['lowering']==14814343354807005356 and next(iter(x['values'].values()))[0]==sc]
pubs=[x for x in trace if x['step'].startswith('MulPublic ')]
operand_index={t['output']:i for i,t in enumerate(pubs)}
paths=[]
for b in range(4):
 block=pubs[44*b:44*(b+1)]
 paths.extend([block[:11],block[11:22],block[22::2],block[23::2]])
assert len(pubs)==176
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
params=(P/'proof/LHHashLabelOperands_0.lean').read_text().split('theorem hash_label_operand_0',1)[1].split(' :\n    ∃ i',1)[0]
# B is the uniform raw-state error bound; I is the input product's error bound.
params+='''
    (hμ : ∀ i, μ i = 1 ∨ μ i = -1)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns backend 4096 25 G)'''
header='''import LHHashLabelOperands

/-! Generated actual eleven-factor label parity products. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
def site(t):return 'scaled_site_'+sc+'_'+str(t['values']['row.0'][1])
def payload(t):return sc+'.w_'+str(t['values']['payload'][1])+'_0 c'
chunks=[]
for seg in range(16):
 ts=paths[seg];first,last=site(ts[0]),site(ts[-1])
 p_in=int(re.findall(sc+r'\.w_(\d+)_0',d['w_'+str(ts[0]['values']['payload'][1])+'_0'])[1])
 text=header+f'''/-- Actual parity product {seg}, with eleven normalized signed factors. -/
theorem hash_label_product_{seg}{params}
    {{ν : ErrorPoly 8}} {{I : Nat}}
    (hinput : Rel sm ({first}.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ({first}.cs c) I)
    (hpinput : {sc}.w_{p_in}_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν) :
    ∃ ρ : ErrorPoly 8, Rel sm ({last}.key c)
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ({last}.row c)
      (11 * ((25+25)*8*B*(L.base/2)) + I) ∧
      {payload(ts[-1])} = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  let ν0 := ν
  have H0 := hinput
  have P0 := hpinput
'''
 bound="I"
 for k,t in enumerate(ts,1):
  si=site(t);num=operand_index[t['output']];pnum=t['values']['payload'][1]
  bound=f"((25+25)*8*B*(L.base/2) + 1*{bound})"
  text+=f'''  obtain ⟨i{k}, HA{k}, PA{k}⟩ := hash_label_operand_{num} c hb μ hstate hclear
  let ν{k} : ErrorPoly 8 := μ i{k} * ν{k-1}
  have H{k} : Rel sm ({si}.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν{k} * unitPair sm j) • G) ({si}.row c)
      {bound} := ({si} c hb hL hexact hm hG
    (hash_sign_gain (hμ i{k})) HA{k} H{k-1} PA{k}).target_eq (by
      funext j r column
      simp only [ν{k}, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P{k} : {payload(t)} = fun _ _ ↦ reducePoly modulus_0 8 ν{k} := by
    change {sc}.w_{pnum}_0 c = _
    simp only [{si}.payload] at PA{k}
    rw [{sc}.w_{pnum}_0, PA{k}, P{k-1}]
    funext r column
    simp only [ν{k}, ν0, matrixMulScalarLeft, map_mul]
'''
 text+=f'''  refine ⟨ν11, H11.mono ?_, P11⟩
  omega
end Stage_evaluate
'''
 name=f'LHHashLabelProducts_{seg}';chunks.append(name)
 (P/f'proof/{name}.lean').write_text(text)
(P/'proof/LHHashLabelProducts.lean').write_text('\n'.join('import '+n for n in chunks)+'\n')
print('Generated sixteen actual eleven-factor label products')
