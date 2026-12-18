#!/usr/bin/env python3
"""Discharge every label-key agreement leaf from actual published keys and indices.

Extract independent actual hash contexts. Read the 176 captured parity indices
using their proved selected-family offsets and the first-layer key family theorem.
No key, index or selector equality remains a hypothesis of the run theorem.
Usage: gen_lh_hash_label_key_run.py
"""
import re
from dio2_meta import flat_tuple
from lh_nest import P,ef,of,call

def args(t,p,c,ctx,idx):
 f,g,n,_,text=call(t,p,c);whole='('+text;bal=0
 for k,ch in enumerate(whole):
  bal+=(ch=='(')-(ch==')')
  if bal==0:break
 return f,g,whole[:k+1].replace('ctx',ctx).replace(') i)',f') {idx})'),whole[k+1:].strip()[:-1].replace('ctx',ctx).replace(') i)',f') {idx})')
E='sequential_generatedRoot_79';O='parallel_generatedRoot_20'
CE='parallel_sequential_generatedRoot_79_706';CO='parallel_parallel_generatedRoot_20_186'
_,_,ie,_=args(ef,E,CE,'cS','(0 : Fin 1)')
_,_,ip,op=args(of,'generatedRoot',O,'octx','x')
f,g,io,oo=args(of,O,CO,'cP','(0 : Fin 1)')
ieflat=flat_tuple(ie);ioflat=flat_tuple(io)
source=(P/'proof/LHHashLabelAgree.lean').read_text()
leaves=re.findall(r'^    \(leaf(\d+) : (.*)\)',source,re.M)
base=(P/'proof/LHHashStateKeyFamily.lean').read_text().split('theorem hash_state_keys_run',1)[1].split(' (i : Fin 1600) :',1)[0]
text='''import LHHashLabelAgree
import LHHashStateKeyFamily
import LHHashKeyIndices
import LHHashOffsetRead

/-! Generated complete actual label hash key agreement. -/
set_option autoImplicit false
set_option maxHeartbeats 12000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
ke=lambda a,c:'![!['+', '.join(f'{E}.w_706_{j} cS 0' for j in [0,1])+'], !['+', '.join(f'{E}.w_706_{j} cS 0' for j in [2,3])+']]'
ko='![!['+', '.join(f'Stage_obfuscate.generatedRoot.w_20_{j} octx x 0' for j in [0,1])+'], !['+', '.join(f'Stage_obfuscate.generatedRoot.w_20_{j} octx x 0' for j in [2,3])+']]'
text+=f'''/-- The actual complete label hash uses the published raw obfuscation keys. -/
theorem hash_label_keys_run{base} :
    {ke(None,None)} = {ko} := by
  have F := Stage_obfuscate.generatedRoot.facts octx hob
  obtain ⟨wp, hp⟩ := F.c0.h20_7 x
  let cP : Stage_obfuscate.{O}.Ctx Backend.backend model GeneratedClaim.stage_0_params x :=
    ⟨{ip.replace('generatedRoot.','Stage_obfuscate.generatedRoot.')}, wp⟩
  obtain ⟨ce, hce, he⟩ := hash_context706 cS hbS
  obtain ⟨wo, ho⟩ := (Stage_obfuscate.{O}.facts cP hp).c{g}.{f} (0 : Fin 1)
  let co : Stage_obfuscate.{CO}.Ctx Backend.backend model GeneratedClaim.stage_0_params x 0 :=
    ⟨{io.replace(O+'.','Stage_obfuscate.'+O+'.')}, wo⟩
  have hstate := hash_state_keys_run octx hin hob witness cS hctx hbS x hx hL hm
'''
# Normalize only pure captured-input accessors, preserving actual parent witnesses.
import gen_lh_agree as A
M=A.load('obfuscate','Stage_obfuscate',P)
inputrules=[f'Stage_obfuscate.{O}.w_{n}_{port}' for (n,port),v in M.DEFS[O].items() if v.startswith('ctx.inputs')]
rules=', '.join(['hce','hashInputs706','co','cP']+inputrules)
read_names={};leaf_args={}
for num,leaf in leaves:
 ps=re.findall(r'\(c[eo].inputs((?:\.2)*)\.1\)',leaf)
 if not leaf.startswith('(familyAtInt'):continue
 ke=ps[1].count('.2');ko_=ps[3].count('.2');a=int(re.search(E+r'\.w_(\d+)_0',ieflat[ke])[1]);b=int(re.search(O+r'\.w_(\d+)_0',ioflat[ko_])[1])
 rfield=ps[0].count('.2');ofield=ps[2].count('.2')
 eval_family=ieflat[rfield];obf_family=ioflat[ofield]
 port=int(re.search(r'w_526_(\d+)',eval_family)[1])
 if a not in read_names:
  nm=f'read_{a}';read_names[a]=nm
  ev=[next(v for v in ieflat if f'w_526_{j}' in v) for j in range(4)]
  ov=[]
  for j in range(4):
   ov.append(f'Stage_obfuscate.generatedRoot.w_{[4,6,8,10][j]}_0 octx')
  em='![!['+', '.join(f'familyAtInt ({v}) ({E}.w_{a}_0 cS 0)' for v in ev[:2])+'], !['+', '.join(f'familyAtInt ({v}) ({E}.w_{a}_0 cS 0)' for v in ev[2:])+']]'
  om='![!['+', '.join(f'familyAtInt ({v}) (Stage_obfuscate.{O}.w_{b}_0 cP 0)' for v in ov[:2])+'], !['+', '.join(f'familyAtInt ({v}) (Stage_obfuscate.{O}.w_{b}_0 cP 0)' for v in ov[2:])+']]'
  text+=f'''  have {nm} : {em} = {om} := by
    have hbound : 0 ≤ {E}.w_{a}_0 cS 0 ∧ {E}.w_{a}_0 cS 0 < 1600 := by
      rw [hash_index_{a} cS hbS]
      decide
    have hoff := hash_key_index_{a} cS hbS x cP hp
    exact hash_offset_four x hstate hbound hoff
'''
 leaf_args[num]=f'(by simpa only [{rules}] using congrFun (congrFun {read_names[a]} {port//2}) {port%2})'
text+='  have H := agree_'+CE+'__'+CO+' ce co he ho hL hm\n'
for num,leaf in leaves:
 if num in leaf_args:text+='    '+leaf_args[num]+'\n'
 elif num=='4':text+=f'''    (by simp only [{rules}, {E}.w_519_0, hctx, refreshStepInputs,
      generatedRoot.w_26_0, evalCtx, evalInputs, Stage_obfuscate.generatedRoot.w_1_0, hin, obfInputs])
'''
 elif num=='5':text+='    (by fin_cases x <;> norm_num [Int.fdiv])\n'
 elif num=='6':text+=f'''    (by
      have h := familyGetDynamic_at ({E}.facts cS hbS).c0.h7_0
      have hx' : {E}.w_7_0 cS = Int.ofNat x := by
        simpa [{E}.w_6_0, {E}.w_3_0, hctx, refreshStepInputs,
          generatedRoot.w_21_0, evalCtx, evalInputs, hx] using h
      simp only [{rules}, hx', Stage_obfuscate.{O}.w_3_0,
        Stage_obfuscate.{O}.w_1_0, Stage_obfuscate.{O}.w_2_0]
      have hxlt := x.isLt
      norm_num [Int.fmod]
      omega)
'''
 else:text+='    (by norm_num [Int.fdiv, Int.fmod])\n'
text+=f'''  have heo := congrArg (fun v ↦ ![![v.1, v.2.1], ![v.2.2.1, v.2.2.2.1]])
    ({CE}.facts ce he).c414.hout
  have hoo := congrArg (fun v ↦ ![![v.1, v.2.1], ![v.2.2.1, v.2.2.2.1]])
    (Stage_obfuscate.{CO}.facts co ho).c272.hout
  have hpo := (Stage_obfuscate.{O}.facts cP hp).c13.hout
  dsimp only [{CE}.outs, Stage_obfuscate.{CO}.outs] at heo hoo
  simp only [Stage_obfuscate.{O}.outs, Prod.mk.injEq] at hpo
  rw [heo, H, ← hoo]
  simp only [hpo.1, hpo.2.1, hpo.2.2.1, hpo.2.2.2.1]
end Stage_evaluate
'''
(P/'proof/LHHashLabelKeyRun.lean').write_text(text)
print('Generated actual label key agreement with',len(read_names),'proved reads')
