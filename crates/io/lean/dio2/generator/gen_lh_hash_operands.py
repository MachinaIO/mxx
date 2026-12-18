#!/usr/bin/env python3
"""Prove the four actual input-operand contracts of the first label-hash layer.

Select initial chain bits, public-one rows shifted by a known sign monomial,
or public one. Match each independent runtime key, row and clear selector to
one common selector position, and retain the corresponding integer message.

Usage: gen_lh_hash_operands.py
"""
import re
from lh_nest import P, ef
sc='parallel_sequential_generatedRoot_79_526'
src=ef+''.join(p.read_text() for p in (P/'generated').glob('Stage_evaluate_Part_*.lean'))
d=dict(re.findall(r'(?:noncomputable )?def '+sc+r'\.(w_\d+_\d+) .*?\n  (.*)',src))
facts={}
for m in re.finditer(r'^structure '+sc+r'\.Facts_(\d+) .*?\n((?:  \S.*\n)+)',ef,re.M):
    for fm in re.finditer(r'  (h\d+_\d+) : (.*)',m[2]): facts[fm[1]]=(int(m[1]),fm[2])
def sel(n):
    g,t=facts[f'h{n}_0']
    ws=[int(w) for w in re.findall(sc+r'\.w_(\d+)_0',t)]
    assert len(ws)==5,(n,ws)
    return g,ws[0],ws[1:4]
def key(ws):return '!['+', '.join('!['+', '.join(f'{sc}.w_{v}_0 c' for v in row)+']' for row in [ws[:2],ws[2:]])+']'
def row(ws):return '!['+', '.join(f'{sc}.w_{v}_0 c' for v in ws)+']'
def closure(roots,stops):
    seen=set()
    def visit(w):
        if w in seen or w in stops:return
        seen.add(w);v=d[f'w_{w}_0'];assert not v.startswith(('ctx.witness','ctx.inputs')),(w,v)
        for dep in re.findall(sc+r'\.w_(\d+)_0',v):visit(int(dep))
    for w in roots:visit(w)
    return ', '.join(sc+f'.w_{w}_0' for w in sorted(seen))
header='''import LHHashRelAlgebra
import LHHashSigns
import LHLastInput
import Stage_evaluate_Facts
import GenRel

/-! Generated initial hash-operand contracts from actual selectors. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof RefreshTopProof.Gen
'''
configs=[([43,53,69,73],[95,100],349),([136,140,144,148],[168,171],378),([206,213,223,227],[247,250],406),([21,47,57,63],[323,416],461)]
for num,(ks,rs,pl) in enumerate(configs):
    choices=[sel(n)[2] for n in ks+rs+[pl]]
    K=[key([c[b] for c in choices[:4]]) for b in range(3)]
    R=[row([c[b] for c in choices[4:6]]) for b in range(3)]
    raw=choices[4][0];graw,rawfact=facts[f'h{raw}_0']
    fw=[int(w) for w in re.findall(sc+r'\.w_(\d+)_0',rawfact)]
    assert len(fw)==3
    fam,ix,_=fw
    # The normalized bit used by the monomial branch is shared across all inputs.
    mono=choices[6][1]
    exp=int(re.findall(sc+r'\.w_(\d+)_0',d[f'w_{mono}_0'])[1])
    expdeps=[int(w) for w in re.findall(sc+r'\.w_(\d+)_0',d[f'w_{exp}_0'])]
    bit=next(w for w in expdeps if d[f'w_{w}_0'].startswith('if '))
    phase=f'(({sc}.w_{exp}_0 c) % 16).toNat'
    mu=f'(Xe {phase} : ErrorPoly 8)'
    text=header+f'''/-- Actual input operand {num}: a selected initial bit or known public sign. -/
theorem hash_operand_{num} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member : Nat}} (c : {sc}.Ctx backend model params step member) {{out : _}}
    (hb : {sc}.body backend model params step member c.inputs out c.witness)
    {{sm : ErrorPoly 8}} {{G : ExactMatrix modulus_0 8 1 25}} (μ : Fin 8 → ErrorPoly 8)
    (hμ : ∀ i, μ i = 1 ∨ μ i = -1)
    (hclear : ∀ i, {sc}.w_338_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (μ i))
    (hchain : ∀ i : Fin 8, Rel sm (rootKey model ({sc}.w_12_0 c) tagChain
      [.bytes wMember, .integer (Int.ofNat i)] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (μ i * unitPair sm j) • G)
      ![{sc}.w_85_0 c i, {sc}.w_96_0 c i] 1)
    (hpub : Rel sm (rootKey model ({sc}.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![{sc}.w_89_0 c, {sc}.w_98_0 c] 1) :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm {key(ks)} (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G)
        {row(rs)} 1 ∧ {sc}.w_{pl}_0 c = fun _ _ ↦ reducePoly modulus_0 8 α := by
  have F := {sc}.facts c hb
  obtain ⟨pos, hpos, hread⟩ := F.c{graw}.h{raw}_0
'''
    # Prove raw key and public key identities without expanding the selector tables.
    for b,name in [(0,'chain'),(2,'pub')]:
        member=f'(Int.ofNat pos)' if b==0 else '1'
        tag='tagChain' if b==0 else 'tagLabel'
        index_expr=d[f'w_{ix}_0']; source_index=int(re.findall(sc+r'\.w_(\d+)_0',index_expr)[0])
        mbr=f'Int.fmod ({sc}.w_{source_index}_0 c) 8' if b==0 else '1'
        text+=f'  have hkey_{name} : {K[b]} = rootKey model ({sc}.w_12_0 c) {tag}\n      [.bytes wMember, .integer ({mbr})] (Int.ofNat step) := by\n'
        fields=[f'LHProof.hashSample_eq F.c{facts[f"h{choices[k][b]}_0"][0]}.h{choices[k][b]}_0' for k in range(4)]
        text+='    rw ['+', '.join(fields)+']\n    rfl\n'
    ixrules=closure([ix],{source_index})
    text+=f'''  have hpos' : Int.ofNat pos = Int.fmod ({sc}.w_{source_index}_0 c) 8 := by
    simpa only [{ixrules}, Int.fmod_eq_emod_of_nonneg _ (by decide : (0 : Int) ≤ 8)] using hpos
  rw [← hpos'] at hkey_chain
  have hR0 : {R[0]} = ![{sc}.w_85_0 c pos, {sc}.w_96_0 c pos] := by
    funext j
    fin_cases j
'''
    for rr in choices[4:6]:
        n=rr[0];gr,ft=facts[f'h{n}_0']; readidx=int(re.findall(sc+r'\.w_(\d+)_0',ft)[1])
        text+=f'    · exact hash_family_at F.c{gr}.h{n}_0 pos hpos\n'
    text+=f'''  have h0 : Rel sm {K[0]}
      (fun j ↦ reducePoly modulus_0 8 (μ pos * unitPair sm j) • G) {R[0]} 1 := by
    rw [hkey_chain, hR0]
    exact hchain pos
  have h2 : Rel sm {K[2]}
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G) {R[2]} 1 := by
    rw [hkey_pub]
    simpa only [one_mul] using hpub
  have hphase : {phase} < 16 := by
    have h0 := Int.emod_nonneg ({sc}.w_{exp}_0 c) (by decide : (16 : Int) ≠ 0)
    have h1 := Int.emod_lt_of_pos ({sc}.w_{exp}_0 c) (by decide : (0 : Int) < 16)
    omega
  have h1 : Rel sm {K[1]}
      (fun j ↦ reducePoly modulus_0 8 ({mu} * unitPair sm j) • G) {R[1]} 1 := by
    have h := hash_rel_scale_message (smulGain_root_pow (n := 8) (by decide) {phase}) h2
    simp only [mul_one, one_mul] at h
    convert h using 1
'''
    # Pure monomial branches are the corresponding public key/row shifted by one common phase.
    monorules=closure([choices[k][1] for k in range(6)],set([choices[k][2] for k in range(6)]+[int(w.split('_')[1]) for w,v in d.items() if v.startswith(('if ', 'decide '))]))
    text+=f'''    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [{monorules}, {sc}.w_{exp}_0, {sc}.w_{expdeps[-1]}_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [{monorules}, {sc}.w_{exp}_0, {sc}.w_{expdeps[-1]}_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
  have hP0 : {sc}.w_{choices[6][0]}_0 c = fun _ _ ↦ reducePoly modulus_0 8 (μ pos) := by
    have h := hash_family_at F.c{facts[f'h{choices[6][0]}_0'][0]}.h{choices[6][0]}_0 pos hpos
    exact h.trans (hclear pos)
  have hP1 : {sc}.w_{mono}_0 c = fun _ _ ↦ reducePoly modulus_0 8 {mu} := by
    funext i j
    fin_cases i; fin_cases j
    simp only [{sc}.w_{mono}_0, {sc}.w_{mono-5}_0, multiplyMonomial,
      Matrix.one_apply_eq, one_mul, reducePoly_Xe]
    all_goals rfl
  have hP2 : {sc}.w_{choices[6][2]}_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [map_one]; rfl
  obtain ⟨b, hr, hp⟩ := hash_rel_select
    (![μ pos, {mu}, 1]) (![ {', '.join(K)} ]) (![ {', '.join(R)} ])
    (by intro b; fin_cases b <;> assumption)
    (A := {key(ks)}) (c := {row(rs)}) (payload := {sc}.w_{pl}_0 c)
'''
    # Selector positions and phase expressions are definitionally identical at all seven paths.
    text+='    (by intro a j; fin_cases a <;> fin_cases j\n'
    for k in range(4):text+=f'        · exact F.c{sel(ks[k])[0]}.h{ks[k]}_0\n'
    text+='    )\n    (by intro j; fin_cases j\n'
    for r in rs:text+=f'        · exact F.c{sel(r)[0]}.h{r}_0\n'
    text+='    )\n'
    gp=sel(pl)[0]
    text+=f'''    (by simpa only [List.ofFn_succ, List.ofFn_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, hP0, hP1, hP2] using F.c{gp}.h{pl}_0)
  refine ⟨![μ pos, {mu}, 1] b, ?_, hr, hp⟩
  fin_cases b
  · exact hμ pos
  · simpa only [{sc}.w_{exp}_0, {sc}.w_{expdeps[-1]}_0, mul_comm] using
      hash_error_sign_monomial ({sc}.w_{bit}_0 c)
  · exact Or.inl rfl

end Stage_evaluate
'''
    (P/f'proof/LHHashOperand{num}.lean').write_text(text)
print('Generated four actual initial hash operands')
