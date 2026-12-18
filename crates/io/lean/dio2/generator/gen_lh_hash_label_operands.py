#!/usr/bin/env python3
"""Prove actual normalized left-operand contracts for all 176 label multiplications.

Match seven dynamic reads to one finite position in the preceding hash-state
family. Normalize only the clear payload by inverse two; preserve the raw
ciphertext's integer error bound. Split generated proofs into bounded chunks.
Usage: gen_lh_hash_label_operands.py
"""
import re
from lh_nest import P,ef
sc='parallel_sequential_generatedRoot_79_706'
source=''.join(p.read_text() for p in sorted((P/'proof').glob('LHScaledHashSites_*.lean')))
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
facts={}
for m in re.finditer(r'^structure '+sc+r'\.Facts_(\d+).*?\n((?:  \S.*\n)+)',ef,re.M):
 for fm in re.finditer(r'  (h\d+_\d+) : (.*)',m[2]):facts[fm[1]]=(int(m[1]),fm[2])
sites=re.findall(r'theorem (scaled_site_'+sc+r'_\d+) ',source)
assert len(sites)==176
base='''import LHScaledHashSites
import LHHashRelAlgebra

/-! Generated actual normalized label hash operand reads. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
params=f''' {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member : Nat}} (c : {sc}.Ctx backend model params step member) {{out : _}}
    (hb : {sc}.body backend model params step member c.inputs out c.witness)
    {{sm : ErrorPoly 8}} {{G : ExactMatrix modulus_0 8 1 25}} {{B : Nat}}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![{sc}.w_46_0 c i, {sc}.w_95_0 c i],
        ![{sc}.w_107_0 c i, {sc}.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![{sc}.w_111_0 c i, {sc}.w_113_0 c i] B)
    (hclear : ∀ i, {sc}.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i))'''
chunks=[]
for start in range(0,len(sites),24):
 text=base
 for num,site in enumerate(sites[start:start+24],start):
  def ws(name):
   v=re.search(r'noncomputable abbrev '+site+r'\.'+name+r' [^\n]*\n[^\n]* :=\n  ([^\n]*)',source)[1]
   return [int(w) for w in re.findall(sc+r'\.w_(\d+)_0',v)]
  keys=ws('Aa');rows=ws('ca');norm=ws('payload')[0]
  raw=int(re.findall(sc+r'\.w_(\d+)_0',d[f'w_{norm}_0'])[0])
  fields=keys+rows+[raw]
  reads=[]
  for n in fields:
   group,ft=facts[f'h{n}_0'];r=[int(w) for w in re.findall(sc+r'\.w_(\d+)_0',ft)]
   assert len(r)==3 and 'familyGetDynamic' in ft,(site,n,ft)
   reads.append((group,*r))
  assert len({r[2] for r in reads})==1
  assert [r[1] for r in reads]==[46,95,107,109,111,113,4991]
  text+=f'''/-- Actual normalized operand read at label multiplication {num}. -/
theorem hash_label_operand_{num}{params} :
    ∃ i : Fin 1600, Rel sm ({site}.Aa c)
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ({site}.ca c) B ∧
      {site}.payload c = fun _ _ ↦ reducePoly modulus_0 8 (μ i) := by
  have F := {sc}.facts c hb
  obtain ⟨i, hi, _⟩ := F.c{reads[0][0]}.h{keys[0]}_0
'''
  for k,(group,fam,ix,n) in enumerate(reads):
   text+=f'  have hr{k} := hash_family_at F.c{group}.h{n}_0 i hi\n'
  text+='  refine ⟨i, ?_, ?_⟩\n'
  text+=f'''  · change Rel sm ![![{sc}.w_{keys[0]}_0 c, {sc}.w_{keys[1]}_0 c],
        ![{sc}.w_{keys[2]}_0 c, {sc}.w_{keys[3]}_0 c]] _
        ![{sc}.w_{rows[0]}_0 c, {sc}.w_{rows[1]}_0 c] B
    rw [hr0, hr1, hr2, hr3, hr4, hr5]
    exact hstate i
  · change matrixScale 904625697163682872125158399399175198226681342373069820760217620276403972497
      ({sc}.w_{raw}_0 c) = _
    rw [hr6, hclear i]
    funext r column
    change (904625697163682872125158399399175198226681342373069820760217620276403972497 : ExactPoly modulus_0 8) *
      reducePoly modulus_0 8 (2 * μ i) = reducePoly modulus_0 8 (μ i)
    rw [mul_comm]
    exact scaled_nat_message 2
      904625697163682872125158399399175198226681342373069820760217620276403972497 1
      (by norm_num [modulus_0]) (μ i)
'''
 name=f'LHHashLabelOperands_{len(chunks)}';chunks.append(name)
 (P/f'proof/{name}.lean').write_text(text+'\nend Stage_evaluate\n')
(P/'proof/LHHashLabelOperands.lean').write_text('\n'.join('import '+n for n in chunks)+'\n')
print(f'Generated {len(sites)} actual normalized label operands in {len(chunks)} chunks')
