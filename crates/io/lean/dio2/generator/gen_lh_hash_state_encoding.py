#!/usr/bin/env python3
"""Compose all 12 actual first-layer encrypted hash steps under one shared mask.

Reuse the same B operand for its duplicate C read. Propagate the sharp public
multiplication and signed-monomial bounds, identify the integer chi message,
and relate that message to the actual clear output. No new witnesses are
identified unless deterministic runtime Facts prove their equality.

Usage: gen_lh_hash_state_encoding.py
"""
import json,re
from lh_nest import P, ef
sc='parallel_sequential_generatedRoot_79_526'
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
trace=[t for t in json.loads((P/'trace.json').read_text()) if t['lowering']==2555351990946549580]
assert len(trace)==12
params=(P/'proof/LHHashOperand0.lean').read_text().split('theorem hash_operand_0',1)[1].split(' :\n    ∃ α',1)[0]
# G must precede hG in its binder scope.
params=params.replace('    (hμ :', '''    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (hμ :''')
def key(ws):return '!['+', '.join('!['+', '.join(f'{sc}.w_{v}_0 c' for v in rr)+']' for rr in [ws[:2],ws[2:]])+']'
def row(ws):return '!['+', '.join(f'{sc}.w_{v}_0 c' for v in ws)+']'
def keys(t):return [t['values'][f'key.{i}.{j}'][1] for i in range(2) for j in range(2)]
def rows(t):return [t['values'][f'row.{i}'][1] for i in range(2)]
K={0:key([21,47,57,63])};R={0:row([323,416])};B={0:'1'};M={0:'αbase'}
for t in trace:K[t['output']]=key(keys(t));R[t['output']]=row(rows(t))
text='''import LHHashOperand0
import LHHashOperand1
import LHHashOperand3
import LHHashOperandShared
import LHHashStateSigns
import LHSitesHash

/-! Generated actual first encrypted hash-state layer. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
text+=f'''/-- The actual first hash layer encodes a signed two with its concrete uniform bound. -/
theorem hash_state_encoding{params} :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm {K[12]} (fun j ↦ reducePoly modulus_0 8 ((2 * α) * unitPair sm j) • G)
        {R[12]} (4 * ((25 + 25) * 8 * (L.base / 2)) + 4) ∧
      {sc}.w_478_0 c = fun _ _ ↦ reducePoly modulus_0 8 (2 * α) := by
  obtain ⟨αa, hαa, HA, hPA⟩ := hash_operand_0 c hb μ hμ hclear hchain hpub
  obtain ⟨αb, hαb, HB, hPB⟩ := hash_operand_1 c hb μ hμ hclear hchain hpub
  obtain ⟨αbase, hαbase, H0, hPbase⟩ := hash_operand_3 c hb μ hμ hclear hchain hpub
  have HC : Rel sm {key([206,213,223,227])}
      (fun j ↦ reducePoly modulus_0 8 (αb * unitPair sm j) • G) {row([247,250])} 1 := by
    simpa only [{', '.join('← hash_operand_shared_'+str(a)+'_'+str(b)+' c hb' for a,b in zip([136,140,144,148,168,171],[206,213,223,227,247,250]))}] using HB
  have hPC : {sc}.w_406_0 c = fun _ _ ↦ reducePoly modulus_0 8 αb := by
    rw [← hash_state_shared c hb]
    exact hPB
'''
phases={}
for t in trace:
    i=t['output'];step=t['step'];kind=step.split(' {')[0]
    if kind=='MulPublic':
        rhs=int(re.search(r'rhs: Scalar\(WireId\((\d+)\)\)',step)[1]);srcop={2:('αa','hαa','HA','hPA'),4:('αb','hαb','HB','hPB'),5:('αb','hαb','HC','hPC')}[i]
        alpha,sign,hr,hp=srcop;M[i]=f'{alpha} * m{rhs}';B[i]=f'((25+25)*8*1*(L.base/2) + 1*{B[rhs]})';site='site_'+sc+'_'+str(rows(t)[0])
        text+=f'''  let m{i} : ErrorPoly 8 := {M[i]}
  have H{i} : Rel sm {K[i]} (fun j ↦ reducePoly modulus_0 8 (m{i} * unitPair sm j) • G)
      {R[i]} {B[i]} := by
    apply ({site} c hb hL hexact hm hG (hash_sign_gain {sign}) {hr} H{rhs} {hp}).target_eq
    funext j r column
    simp only [m{i}, Matrix.smul_apply, smul_eq_mul, map_mul]
    ring
'''
    elif kind=='MulSmallConstant':
        match=re.search(r'input: Scalar\(WireId\((\d+)\)\)',step);prev=int(match[1]) if match else 0
        coef=int(re.search(r'coefficients: \[(-?\d+)\]',step)[1]);assert coef in [-1,1]
        if coef==1:
            v=d[f'w_{rows(t)[0]}_0'];assert 'multiplyMonomial' in v
            shift=int(re.findall(sc+r'\.w_(\d+)_0',v)[1]);phases[i]=shift
            text+=f'  let β{i} : ErrorPoly 8 := Xe (({sc}.w_{shift}_0 c) % 16).toNat\n'
            M[i]=f'β{i} * '+(f'm{prev}' if prev else 'αbase');B[i]=B[prev]
            action=f'hash_rel_shift_message ({sc}.w_{shift}_0 c) H{prev}'
        else:M[i]=f'-m{prev}';B[i]=B[prev];action=f'hash_rel_neg_message H{prev}'
        text+=f'''  let m{i} : ErrorPoly 8 := {M[i]}
  have H{i} : Rel sm {K[i]} (fun j ↦ reducePoly modulus_0 8 (m{i} * unitPair sm j) • G)
      {R[i]} {B[i]} := by
    convert {action} using 1
    · funext a j
      fin_cases a <;> fin_cases j <;> {('rfl' if coef == 1 else '(ext r column; norm_num [matrixScale, parallel_sequential_generatedRoot_79_526.w_115_0, parallel_sequential_generatedRoot_79_526.w_268_0, parallel_sequential_generatedRoot_79_526.w_280_0, parallel_sequential_generatedRoot_79_526.w_292_0, parallel_sequential_generatedRoot_79_526.w_354_0, parallel_sequential_generatedRoot_79_526.w_424_0])')}
    · funext j
      fin_cases j <;> {('rfl' if coef == 1 else '(ext r column; norm_num [matrixScale, parallel_sequential_generatedRoot_79_526.w_115_0, parallel_sequential_generatedRoot_79_526.w_268_0, parallel_sequential_generatedRoot_79_526.w_280_0, parallel_sequential_generatedRoot_79_526.w_292_0, parallel_sequential_generatedRoot_79_526.w_354_0, parallel_sequential_generatedRoot_79_526.w_424_0])')}
'''
    elif kind=='Add':
        pp=[int(v) for v in re.findall(r'(?:lhs|rhs): Scalar\(WireId\((\d+)\)\)',step)];assert len(pp)==2
        a,b=pp;M[i]=f'm{a} + m{b}';B[i]=f'({B[a]} + {B[b]})'
        text+=f'''  let m{i} : ErrorPoly 8 := {M[i]}
  have H{i} : Rel sm {K[i]} (fun j ↦ reducePoly modulus_0 8 (m{i} * unitPair sm j) • G)
      {R[i]} {B[i]} := by
    convert hash_rel_add_message H{a} H{b} using 1
    · funext a j
      fin_cases a <;> fin_cases j <;> rfl
    · funext j
      fin_cases j <;> rfl
'''
    else:raise ValueError(kind)
# Bound and integer chi message, independent of coefficient reduction.
for i,shift in phases.items():
    expr=d[f'w_{shift}_0'];assert expr.startswith('(8 * '),expr[:100]
    inner=expr[5:-1].replace('ctx','c').replace('i_1','member')
    text+=f'''  have hβ{i} : β{i} = 1 ∨ β{i} = -1 := by
    simpa only [β{i}, {sc}.w_{shift}_0] using hash_error_sign_monomial {inner}
'''
text+='''  have hβ76 : β7 = β6 := rfl
  obtain ⟨bit, hbit⟩ := hash_chi_shared (β12 * β1 * αbase) (β3 * αa) (β6 * αb) 1
    (hash_sign_mul (hash_sign_mul hβ12 hβ1) hαbase)
    (hash_sign_mul hβ3 hαa) (hash_sign_mul hβ6 hαb)
  have hmsg : m12 = (if bit then -2 else 2) := by
    rw [← mul_one (if bit then (-2 : ErrorPoly 8) else 2), ← hbit]
    dsimp only ['''+', '.join('m'+str(i) for i in range(1,13))+''']
    rw [hβ76]
    ring
'''
def closure(roots,stops):
    seen=set()
    def visit(w):
        if w in seen or w in stops:return
        seen.add(w);v=d[f'w_{w}_0'];assert not v.startswith(('ctx.witness','ctx.inputs')),(w,v)
        for dep in re.findall(sc+r'\.w_(\d+)_0',v):visit(int(dep))
    for w in roots:visit(w)
    return ', '.join(sc+f'.w_{w}_0' for w in sorted(seen))
rules=closure([478],{349,378,406,461,462,465,470,474,477})
for a,b in [(462,324),(465,352),(470,381),(474,409),(477,412)]:
    text+=f'  have phase{a} : {sc}.w_{a}_0 c = {sc}.w_{b}_0 c := rfl\n'
text+=f'''  have hpayload : {sc}.w_478_0 c = fun _ _ ↦ reducePoly modulus_0 8 m12 := by
    funext r column
    fin_cases r; fin_cases column
    simp only [{rules}, hPA, hPB, hPC, hPbase, phase462, phase465, phase470, phase474, phase477]
    norm_num only [matrixAdd, Matrix.add_apply, matrixScale, matrixMulScalarLeft,
      multiplyMonomial, map_mul, map_add, map_neg, {', '.join('m'+str(i) for i in range(1,13))},
      {', '.join('β'+str(i) for i in phases)}, reducePoly_Xe]
    ring
    all_goals rfl
  refine ⟨(if bit then -1 else 1), ?_, ?_, ?_⟩
  · cases bit <;> simp
  · have hm : m12 = 2 * (if bit then (-1 : ErrorPoly 8) else 1) := by
      rw [hmsg]
      cases bit <;> norm_num
    rw [← hm]
    exact H12.mono (by omega)
  · rw [hpayload, hmsg]
    cases bit <;> norm_num

end Stage_evaluate
'''
(P/'proof/LHHashStateEncoding.lean').write_text(text)
print('Generated 12-step initial encrypted hash-state composition')
