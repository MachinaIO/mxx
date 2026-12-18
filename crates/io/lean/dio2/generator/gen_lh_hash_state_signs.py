#!/usr/bin/env python3
"""Prove sign closure of the preceding 1600-member clear hash-state family.

Work uniformly in the member index. Literal tables remain abstract wherever the
arithmetic only needs a multiple-of-eight monomial. Duplicate selectors and round
signs are identified definitionally, not by enumerating all 1600 members.

Usage: gen_lh_hash_state_signs.py
"""
import re
from lh_nest import P, ef
sc = 'parallel_sequential_generatedRoot_79_526'
src = ef + ''.join(p.read_text() for p in sorted((P / 'generated').glob('Stage_evaluate_Part_*.lean')))
d = dict(re.findall(r'(?:noncomputable )?def ' + sc + r'\.(w_\d+_\d+) .*?\n  (.*)', src))
facts = {}
for m in re.finditer(r'^structure ' + sc + r'\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', ef, re.M):
    for fm in re.finditer(r'  (h\d+_\d+) : (.*)', m[2]):
        facts[fm[1]] = (int(m[1]), fm[2])
header = '''import LHHashSigns
import Stage_evaluate_Facts

/-! Generated uniform preceding hash-state sign proof. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
params = f''' {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member : Nat}} (c : {sc}.Ctx backend model params step member) {{out : _}}
    (hb : {sc}.body backend model params step member c.inputs out c.witness)'''
text = header
text += f'''/-- Identical selector tables and read indices give identical clear parity inputs. -/
theorem hash_state_shared {params} : {sc}.w_378_0 c = {sc}.w_406_0 c := by
  have F := {sc}.facts c hb
'''
for a,b in [(370,398)]:
    ga,_=facts[f'h{a}_0'];gb,_=facts[f'h{b}_0']
    text += f'''  have hread : {sc}.w_{a}_0 c = {sc}.w_{b}_0 c := by
    exact (familyGetDynamic_at F.c{ga}.h{a}_0).trans (familyGetDynamic_at F.c{gb}.h{b}_0).symm
'''
ga,_=facts['h378_0'];gb,_=facts['h406_0']
text += f'''  apply hash_select_unique F.c{ga}.h378_0
  have h := F.c{gb}.h406_0
  change select ({sc}.w_367_0 c)
    [{sc}.w_398_0 c, {sc}.w_376_0 c, {sc}.w_377_0 c] ({sc}.w_406_0 c) at h
  simpa only [← hread] using h
'''
text += f'''/-- The chi output is a signed two when its input clear bit family consists of signs. -/
theorem hash_state_sign {params}
    (hs : ∀ i : Fin 8, {sc}.w_338_0 c i 0 0 = 1 ∨
      {sc}.w_338_0 c i 0 0 = -1) :
    ∃ bit : Bool, {sc}.w_478_0 c 0 0 = (if bit then -2 else 2) := by
  have F := {sc}.facts c hb
'''
for selected,raw,mono,one,start in [(349,341,347,348,342),(378,370,376,377,371),(461,453,459,460,454)]:
    gr,_=facts[f'h{raw}_0'];gs,_=facts[f'h{selected}_0']
    rules=', '.join(sc + f'.w_{w}_0' for w in [mono,start,start+3,start+4])
    text += f'''  have h{raw} : {sc}.w_{raw}_0 c 0 0 = 1 ∨ {sc}.w_{raw}_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c{gr}.h{raw}_0
    simpa only [ho] using hs i
  have h{mono} : {sc}.w_{mono}_0 c 0 0 = 1 ∨ {sc}.w_{mono}_0 c 0 0 = -1 := by
    simpa only [{rules}, multiplyMonomial, Matrix.one_apply_eq, one_mul, mul_comm] using
      (hash_sign_monomial (q := modulus_0) ({sc}.w_{start+2}_0 c))
  have h{selected} : {sc}.w_{selected}_0 c 0 0 = 1 ∨ {sc}.w_{selected}_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c{gs}.h{selected}_0
    rw [ho]
    fin_cases i
    · exact h{raw}
    · exact h{mono}
    · left; rfl
'''
text += f'''  have hbase := hash_sign_shift h461 ({sc}.w_462_0 c / 8)
  have hA := hash_sign_shift h349 ({sc}.w_465_0 c / 8)
  have hB := hash_sign_shift h378 ({sc}.w_470_0 c / 8)
'''
# Use the integer inside each literal eight-times-round expression directly.
for name,w in [('base',462),('A',465),('B',470)]:
    v=d[f'w_{w}_0'];assert v.startswith('(8 * ')
    inner=v[5:-1]
    text=text.replace(f'({sc}.w_{w}_0 c / 8)',inner.replace('i_1','member').replace('ctx','c'))
# Avoid duplicating the huge tables in the chi calculation: name their wire values.
text += f'''  have hb0 : {sc}.w_463_0 c 0 0 = 1 ∨ {sc}.w_463_0 c 0 0 = -1 := by
    simpa only [{sc}.w_463_0, {sc}.w_462_0, multiplyMonomial] using hbase
  have ha0 : {sc}.w_349_0 c 0 0 * (X modulus_0 : ExactPoly modulus_0 8) ^
      (({sc}.w_465_0 c) % 16).toNat = 1 ∨
      {sc}.w_349_0 c 0 0 * (X modulus_0 : ExactPoly modulus_0 8) ^
      (({sc}.w_465_0 c) % 16).toNat = -1 := by
    simpa only [{sc}.w_465_0] using hA
  have hb1 : {sc}.w_378_0 c 0 0 * (X modulus_0 : ExactPoly modulus_0 8) ^
      (({sc}.w_470_0 c) % 16).toNat = 1 ∨
      {sc}.w_378_0 c 0 0 * (X modulus_0 : ExactPoly modulus_0 8) ^
      (({sc}.w_470_0 c) % 16).toNat = -1 := by
    simpa only [{sc}.w_470_0] using hB
  obtain ⟨bit, hbit⟩ := hash_chi_shared
    ({sc}.w_463_0 c 0 0)
    ({sc}.w_349_0 c 0 0 * (X modulus_0 : ExactPoly modulus_0 8) ^ (({sc}.w_465_0 c) % 16).toNat)
    ({sc}.w_378_0 c 0 0 * (X modulus_0 : ExactPoly modulus_0 8) ^ (({sc}.w_470_0 c) % 16).toNat)
    1 hb0 ha0 hb1
  have he : {sc}.w_476_0 c 0 0 = (if bit then -2 else 2) := by
    rw [← mul_one (if bit then (-2 : ExactPoly modulus_0 8) else 2), ← hbit]
    simp only [{', '.join(sc+f'.w_{w}_0' for w in [476,472,468,467,466,464,471,469,475,473])},
      multiplyMonomial, matrixMulScalarLeft, matrixScale, matrixAdd, Matrix.add_apply, Pi.add_apply]
    rw [← hash_state_shared c hb]
    change _ = _
    have hround : {sc}.w_474_0 c = {sc}.w_470_0 c := rfl
    rw [hround]
    ring
  obtain ⟨result, hr⟩ := hash_round_constant (1 : ExactPoly modulus_0 8) bit
    {d['w_477_0'][5:-1].replace('i_1','member').replace('ctx','c')}
  refine ⟨result, ?_⟩
  simp only [{sc}.w_478_0, multiplyMonomial, {sc}.w_477_0]
  rw [he]
  simpa (disch := omega) only [mul_one, Int.fmod_eq_emod_of_nonneg, Int.emod_emod] using hr

end Stage_evaluate
'''
(P / 'proof/LHHashStateSigns.lean').write_text(text)
