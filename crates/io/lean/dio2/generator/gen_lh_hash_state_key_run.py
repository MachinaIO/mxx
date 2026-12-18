#!/usr/bin/env python3
"""Lift first-layer hash key agreement to the actual published 1600-member families.

Extract both independent witnesses from their parent Facts. The conditional
family theorem retains only the shared seed and selected chunk; the run wrapper
will discharge them from the actual root inputs. No witness equality is used.
Usage: gen_lh_hash_state_key_run.py
"""
from lh_nest import P,ef,of,call

def args(t,p,c,ctx,idx):
 f,g,n,_,text=call(t,p,c);whole='('+text;bal=0
 for k,ch in enumerate(whole):
  bal+=(ch=='(')-(ch==')')
  if bal==0:break
 ins=whole[:k+1];outs=whole[k+1:].strip()[:-1]
 return f,g,ins.replace('ctx',ctx).replace(') i)',f') {idx})'),outs.replace('ctx',ctx).replace(') i)',f') {idx})')
E='parallel_sequential_generatedRoot_79_526';O='parallel_parallel_generatedRoot_2_4';S='sequential_generatedRoot_79';Q='parallel_generatedRoot_2'
fe,ge,ie,oe=args(ef,S,E,'cS','i')
fo,go,io,oo=args(of,Q,O,'cP','i')
def matrix(ns,scope,ctx,ws):return '!['+', '.join('!['+', '.join(f'{ns}.{scope}.w_{w}_{port} {ctx}' for w,port in row)+']' for row in [ws[:2],ws[2:]])+']'
def outmat(var):return '!['+', '.join('!['+', '.join('('+var+'.2'*k+'.1)' for k in row)+']' for row in [[0,1],[2,3]])+']'
text='''import LHHashStateAgree
import LHHashStateRun

/-! Generated actual published first-layer hash key agreement. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut

/-- Flattening preserves the indexed outer and inner members. -/
theorem hash_pack_member {A : Type} {M : Nat} {f : Fin M → Fin 1600 → A}
    {x : Fin M} {i : Fin 1600} {w : Fin 1600 → A} {o : A}
    (hdiv : familyGetDynamic f (((1600 * x.val + i.val : Nat) : Int) / 1600) w)
    (hmod : familyGetDynamic w (((1600 * x.val + i.val : Nat) : Int) % 1600) o) :
    o = f x i := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have hx := x.isLt
  have hi := i.isLt
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = i := Fin.ext (by omega)
  rw [e1, e2]

end LHProof
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
text+=f'''/-- Every first-layer evaluator key is the actual obfuscation's published key. -/
theorem hash_state_keys_family {{backend : BackendContext}} {{model : HashModel}}
    {{pe : Params}} {{po : Stage_obfuscate.Params}}
    (cS : {S}.Ctx backend model pe 0) {{out : _}}
    (hbS : {S}.body backend model pe 0 cS.inputs out cS.witness)
    (octx : Stage_obfuscate.generatedRoot.Ctx backend model po) {{outO : _}}
    (hob : Stage_obfuscate.generatedRoot.body backend model po octx.inputs outO octx.witness)
    (x : Fin 2)
    (hseed : {S}.w_520_0 cS = Stage_obfuscate.generatedRoot.w_1_0 octx)
    (hchunk : {S}.w_7_0 cS = Int.ofNat x)
    {{L : RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) (i : Fin 1600) :
    {matrix('Stage_evaluate',S,'cS',[(526,k) for k in range(4)]).replace('cS]', 'cS i]')} =
    ![![Stage_obfuscate.generatedRoot.w_4_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_6_0 octx ⟨1600*x+i, by omega⟩],
      ![Stage_obfuscate.generatedRoot.w_8_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_10_0 octx ⟨1600*x+i, by omega⟩]] := by
  have F := Stage_obfuscate.generatedRoot.facts octx hob
  obtain ⟨wp, hp⟩ := F.c0.h2_3 x
  let cP : Stage_obfuscate.{Q}.Ctx backend model po x :=
    ⟨Stage_obfuscate.generatedRoot.w_1_0 octx, wp⟩
  obtain ⟨we, he⟩ := ({S}.facts cS hbS).c{ge}.{fe} i
  let ce : {E}.Ctx backend model pe 0 i := ⟨{ie}, we⟩
  obtain ⟨wo, ho⟩ := (Stage_obfuscate.{Q}.facts cP hp).c{go}.{fo} i
  let co : Stage_obfuscate.{O}.Ctx backend model po x i := ⟨{io.replace(Q+'.','Stage_obfuscate.'+Q+'.')}, wo⟩
  have H := agree_{E}__{O} ce co he ho hL hm
    (by simpa only [ce, co, Stage_obfuscate.{Q}.w_0_0, cP] using hseed)
    (by rfl)
    (by fin_cases x <;> norm_num [Int.fdiv])
    (by simpa only [ce, co, Stage_obfuscate.{Q}.w_3_0,
      Stage_obfuscate.{Q}.w_1_0, Stage_obfuscate.{Q}.w_2_0] using
        hchunk.trans (show Int.ofNat x = Int.ofNat x % 2 by have hx := x.isLt; simp only [Int.ofNat_eq_natCast]; omega))
    (by rfl) (by rfl) (by rfl)
  have heo := congrArg (fun v ↦ {outmat('v')}) ({E}.facts ce he).c20.hout
  have hoo := congrArg (fun v ↦ {outmat('v')}) (Stage_obfuscate.{O}.facts co ho).c13.hout
  have hpo := (Stage_obfuscate.{Q}.facts cP hp).c0.hout
  simp only [Stage_obfuscate.{Q}.outs, Prod.mk.injEq] at hpo
'''
for j,n in enumerate([4,6,8,10]):
 text+=f'''  have p{j} := F.c0.h{n}_0 (⟨1600*x+i, by omega⟩ : Fin 3200)
  simp only [Stage_obfuscate.parallel_generatedRoot_{n}, Stage_obfuscate.parallel_generatedRoot_{n}.constraints_0,
    Stage_obfuscate.generatedRoot.w_{n-1}_0] at p{j}
  obtain ⟨a{j}, b{j}, h{j}⟩ := p{j}
  have f{j} := hash_pack_member (x := x) (i := i) h{j}.2.2.2.1 h{j}.2.2.2.2.2.2.2.1
  rw [← h{j}.2.2.2.2.2.2.2.2] at f{j}
'''
text+='''  dsimp only [parallel_sequential_generatedRoot_79_526.outs, Stage_obfuscate.parallel_parallel_generatedRoot_2_4.outs] at heo hoo
  rw [heo, H, ← hoo]
  rw [f0, f1, f2, f3]
  simp only [hpo.1, hpo.2.1, hpo.2.2.1, hpo.2.2.2.1]
end Stage_evaluate
'''
# All four evaluator parent outputs are families, with the same actual member.
text=text.replace('w_526_0 cS,','w_526_0 cS i,').replace('w_526_2 cS,','w_526_2 cS i,')
text=text.replace('end Stage_evaluate\n', '')
text += '''
/-- The actual root input wiring supplies both remaining first-layer key inputs. -/
theorem hash_state_keys_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {out : _} (hbS : sequential_generatedRoot_79.body Backend.backend model
      GeneratedClaim.stage_1_params 0 cS.inputs out cS.witness)
    (x : Fin 2) (hx : familyAtInt external.input_22 0 = Int.ofNat x)
    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) (i : Fin 1600) :
    ![![sequential_generatedRoot_79.w_526_0 cS i, sequential_generatedRoot_79.w_526_1 cS i],
      ![sequential_generatedRoot_79.w_526_2 cS i, sequential_generatedRoot_79.w_526_3 cS i]] =
    ![![Stage_obfuscate.generatedRoot.w_4_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_6_0 octx ⟨1600*x+i, by omega⟩],
      ![Stage_obfuscate.generatedRoot.w_8_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_10_0 octx ⟨1600*x+i, by omega⟩]] := by
  apply hash_state_keys_family cS hbS octx hob x ?_ ?_ hL hm i
  · simp only [sequential_generatedRoot_79.w_520_0, Stage_obfuscate.generatedRoot.w_1_0,
      hctx, refreshStepInputs, evalCtx, generatedRoot.w_26_0, evalInputs, hin, obfInputs]
  · have h := familyGetDynamic_at (sequential_generatedRoot_79.facts cS hbS).c0.h7_0
    simpa [sequential_generatedRoot_79.w_6_0, sequential_generatedRoot_79.w_3_0,
      hctx, refreshStepInputs, evalCtx, generatedRoot.w_21_0, evalInputs, hx] using h
end Stage_evaluate
'''
(P/'proof/LHHashStateKeyFamily.lean').write_text(text)
print('Generated actual first-layer key family agreement')
