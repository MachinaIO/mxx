#!/usr/bin/env python3
"""Compose all four actual encrypted label blocks and retain the raw clear payload.

No injectivity of coefficient reduction is required: the integer message is
retained existentially with its actual reduced payload, allowing the already
proved clear monomial theorem to identify the final target.
Usage: gen_lh_hash_label_encoding.py
"""
from lh_nest import P
import json
sc='parallel_sequential_generatedRoot_79_706'
params=(P/'proof/LHHashLabelBlocks_0.lean').read_text().split('theorem hash_label_block_0',1)[1].split('    {ν : ErrorPoly 8}',1)[0]
pub=(P/'proof/LHHashLabelBases.lean').read_text().split('    (hpub :',1)[1].split(' :\n    Rel sm',1)[0]
t=next(t for t in json.loads((P/'trace.json').read_text()) if t['lowering']==14814343354807005356 and t['output']==222 and next(iter(t['values'].values()))[0]==sc)
k=[t['values'][f'key.{a}.{j}'][1] for a in range(2) for j in range(2)];r=[t['values'][f'row.{j}'][1] for j in range(2)];p=t['values']['payload'][1]
def key(k):return '!['+', '.join('!['+', '.join(sc+f'.w_{v}_0 c' for v in rr)+']' for rr in [k[:2],k[2:]])+']'
text='''import LHHashLabelBlocks
import LHHashLabelBases

/-! Generated complete actual encrypted raw label hash. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''+f'''/-- All 220 actual label trace steps encode their final clear payload. -/
theorem hash_label_encoding{params}    (hpub :{pub} :
    ∃ ρ : ErrorPoly 8, Rel sm {key(k)}
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G)
      ![{sc}.w_{r[0]}_0 c, {sc}.w_{r[1]}_0 c]
      (331760 * ((25+25)*8*B*(L.base/2)) + 20736) ∧
      {sc}.w_{p}_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  obtain ⟨H0, P0⟩ := hash_label_base_0 c hb hpub
  obtain ⟨HB1, PB1⟩ := hash_label_base_1 c hb hpub
  obtain ⟨HB2, PB2⟩ := hash_label_base_2 c hb hpub
  obtain ⟨ν1, H1, P1⟩ := hash_label_block_0 c hb μ hstate hclear hμ hL hexact hm hG
    H0 P0 HB1 PB1 HB2 PB2
'''
for b in range(1,4):
 text+=f'''  obtain ⟨ν{b+1}, H{b+1}, P{b+1}⟩ := hash_label_block_{b} c hb μ hstate hclear hμ hL hexact hm hG H{b} P{b}
'''
text+='''  refine ⟨ν4, H4.mono ?_, P4⟩
  omega
end Stage_evaluate
'''
(P/'proof/LHHashLabelEncoding.lean').write_text(text)
print('Generated complete 220-step actual raw encrypted label hash')
