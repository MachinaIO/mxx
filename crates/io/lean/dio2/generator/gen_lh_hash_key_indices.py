#!/usr/bin/env python3
"""Match all actual label operand indices across evaluator and flattened obfuscation.

The evaluator indexes a 1600-member family. Obfuscation indexes the published
3200-member family at 1600 times the selected chunk plus that same member.
Prove this from the two actual primitive loop Facts in bounded chunks.
Usage: gen_lh_hash_key_indices.py
"""
import re
from dio2_meta import flat_tuple
from lh_nest import P,ef,of,call

def inputs(t,p,c):
 whole='('+call(t,p,c)[-1];bal=0
 for k,ch in enumerate(whole):
  bal+=(ch=='(')-(ch==')')
  if bal==0:return flat_tuple(whole[:k+1])
E='sequential_generatedRoot_79';O='parallel_generatedRoot_20'
ie=inputs(ef,E,'parallel_sequential_generatedRoot_79_706');io=inputs(of,O,'parallel_parallel_generatedRoot_20_186')
leaves=re.findall(r'^    \(leaf\d+ : (.*)\)',(P/'proof/LHHashLabelAgree.lean').read_text(),re.M)
pairs=[]
for leaf in leaves:
 m=re.match(r'\(familyAtInt \(ce.inputs[.21]+\) \(ce.inputs((?:\.2)*)\.1\)\)',leaf)
 if not m:continue
 ps=re.findall(r'\(c[eo].inputs((?:\.2)*)\.1\)',leaf);ke=ps[1].count('.2');ko=ps[3].count('.2')
 a=int(re.search(E+r'\.w_(\d+)_0',ie[ke])[1]);b=int(re.search(O+r'\.w_(\d+)_0',io[ko])[1]);
 if (a,b) not in pairs:pairs.append((a,b))
assert len(pairs)==176,len(pairs)
src=''.join(f.read_text() for f in (P/'generated').glob('Stage_obfuscate_Part_*.lean'))
header='''import LHHashIndices
import Stage_obfuscate_Facts

/-! Generated matching actual label hash operand indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut
'''
chunks=[]
for start in range(0,len(pairs),24):
 name=f'LHHashKeyIndices_{len(chunks)}';chunks.append(name);text=header
 for a,b in pairs[start:start+24]:
  sc=f'parallel_parallel_generatedRoot_20_{b}';f,g,_,_,_=call(of,O,sc)
  text+=f'''/-- Actual parity index {a}/{b}, with the selected published-family offset. -/
theorem hash_key_index_{a} {{backend : BackendContext}} {{model : HashModel}}
    {{pe : Stage_evaluate.Params}} {{po : Stage_obfuscate.Params}}
    (cS : Stage_evaluate.{E}.Ctx backend model pe 0) {{outE : _}}
    (hbS : Stage_evaluate.{E}.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.{O}.Ctx backend model po x) {{outO : _}}
    (hbP : Stage_obfuscate.{O}.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.{O}.w_{b}_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.{E}.w_{a}_0 cS 0 := by
  have h := (Stage_obfuscate.{O}.facts cP hbP).c{g}.{f} (0 : Fin 1)
  rw [Stage_evaluate.hash_index_{a} cS hbS]
  norm_num [Stage_obfuscate.{sc}, Stage_obfuscate.{sc}.constraints_0,
    Stage_obfuscate.{O}.w_6_0, Stage_obfuscate.{O}.w_5_0,
    Stage_obfuscate.{O}.w_3_0, Stage_obfuscate.{O}.w_2_0,
    Stage_obfuscate.{O}.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
'''
 (P/f'proof/{name}.lean').write_text(text+'end LHProof\n')
(P/'proof/LHHashKeyIndices.lean').write_text(''.join('import '+n+'\n' for n in chunks))
print('Generated',len(pairs),'actual matching label indices')
