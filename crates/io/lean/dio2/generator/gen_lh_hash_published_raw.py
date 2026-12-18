#!/usr/bin/env python3
"""Transport decoder lane 187's four actual raw-hash key reads to published hashes.

Unpack the root's one-member hash families, then use the actual lane read Facts.
Prove the packed member index from the selected chunk and bounded column/prime.
Usage: gen_lh_hash_published_raw.py
"""
import re
from lh_nest import P
import gen_lh_agree as A
M=A.load('obfuscate','Stage_obfuscate',P);sc='parallel_parallel_generatedRoot_100_187';parent='parallel_generatedRoot_100'
def closure(n,stop):
 seen=set()
 def go(n):
  if n in seen or n in stop:return
  seen.add(n);v=M.DEFS[sc][n,0];assert not v.startswith('ctx.witness')
  for k in re.findall(sc+r'\.w_(\d+)_0',v):go(int(k))
 go(n);return ', '.join(sc+f'.w_{n}_0' for n in sorted(seen))
rawrules=closure(43,{34,37});selrules=closure(18,set())
text='''import LHHashSourceKey
import LHDecStep99
import LHRefreshKeyRun
import LHHashRelAlgebra

/-! Generated actual published raw-hash reads of the normalized label decoder. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_obfuscate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
text+=f'''/-- Flattening the sole raw-label member preserves all four published keys. -/
theorem hash_label_published {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    (octx : generatedRoot.Ctx backend model params) {{out : _}}
    (hob : generatedRoot.body backend model params octx.inputs out octx.witness) (x : Fin 2) :
    ![![generatedRoot.w_22_0 octx x, generatedRoot.w_24_0 octx x],
      ![generatedRoot.w_26_0 octx x, generatedRoot.w_28_0 octx x]] =
    ![![generatedRoot.w_20_0 octx x 0, generatedRoot.w_20_1 octx x 0],
      ![generatedRoot.w_20_2 octx x 0, generatedRoot.w_20_3 octx x 0]] := by
  have F := generatedRoot.facts octx hob
'''
for j,n in enumerate([22,24,26,28]):
 text+=f'''  have p{j} := F.c0.h{n}_0 x
  simp only [parallel_generatedRoot_{n}, parallel_generatedRoot_{n}.constraints_0,
    generatedRoot.w_{n-1}_0, Int.ediv_one, Int.emod_one] at p{j}
  obtain ⟨a{j}, b{j}, h{j}⟩ := p{j}
  have o{j} := hash_family_at h{j}.2.2.2.1 x (by rfl)
  have i{j} := hash_family_at h{j}.2.2.2.2.2.2.2.1 (0 : Fin 1) (by rfl)
  have e{j} : generatedRoot.w_{n}_0 octx x = generatedRoot.w_20_{j} octx x 0 := by
    rw [h{j}.2.2.2.2.2.2.2.2, i{j}, o{j}]
'''
text+='  rw [e0, e1, e2, e3]\n\n'
text+=f'''/-- Decoder lane 187 reads the selected raw hash member of the published family. -/
theorem hash_raw_source187 {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    (octx : generatedRoot.Ctx backend model params) {{out : _}}
    (hob : generatedRoot.body backend model params octx.inputs out octx.witness)
    (x : Fin 2) (cL : {parent}.Ctx backend model params x)
    (hlctx : cL.inputs = refreshLaneInputs octx)
    (jk jcol jp : Nat) (hjk : jk < 2) (hc : jcol < 25) (hp : jp < 5)
    (wo : {sc}.Witness) {{outO : _}}
    (hb : {sc}.body backend model params x (jk*125+jcol*5+jp)
      (octx_187 (i := jk*125+jcol*5+jp) cL wo).inputs outO wo) :
    hashSourceRaw187 (octx_187 (i := jk*125+jcol*5+jp) cL wo) =
      ![![generatedRoot.w_20_0 octx x 0, generatedRoot.w_20_1 octx x 0],
        ![generatedRoot.w_20_2 octx x 0, generatedRoot.w_20_3 octx x 0]] := by
  let co := octx_187 (i := jk*125+jcol*5+jp) cL wo
  have F := {sc}.facts co hb
  have hx := x.isLt
  have hi : {sc}.w_43_0 co = Int.ofNat x := by
    simp only [co, {rawrules}, octx_187_w_34_0, octx_187_w_37_0,
      {parent}.w_5_0, {parent}.w_21_0,
      {parent}.w_3_0, {parent}.w_4_0, {parent}.w_20_0,
      Int.ofNat_eq_natCast]
    omega
'''
for j,(w,g,field,n) in enumerate([(44,1,33,183),(49,1,48,184),(271,20,270,185),(274,20,273,186)]):
 text+=f'''  have r{j} := hash_family_at F.c{g}.h{w}_0 x (by rw [hi]; rfl)
  have e{j} : {sc}.w_{w}_0 co = generatedRoot.w_{22+2*j}_0 octx x := by
    simpa only [co, octx_187_w_{field}_0, {parent}.w_{n}_0,
      hlctx, refreshLaneInputs] using r{j}
'''
text+=f'''  change hashSourceRaw187 co = _
  rw [hashSourceRaw187, e0, e1, e2, e3]
  exact hash_label_published octx hob x

/-- The source selector is the actual component bit. -/
theorem hash_selector187 {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{x jk jcol jp : Nat}} (hjk : jk < 2) (hc : jcol < 25) (hp : jp < 5)
    (c : {sc}.Ctx backend model params x (jk*125+jcol*5+jp)) :
    {sc}.w_18_0 c = Int.ofNat jk := by
  simp only [{selrules}, Int.ofNat_eq_natCast]
  omega
end Stage_obfuscate
'''
(P/'proof/LHHashPublishedRaw.lean').write_text(text)
print('Generated actual published raw hash source reads')
