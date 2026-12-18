#!/usr/bin/env python3
"""Prove the actual duplicated C/D parity reads coincide in all four chi blocks.

The two paths carry different captured input slots. Evaluate their parent index
loops at member zero and use deterministic family reads; never identify independent
ciphertext or gadget witnesses.

Usage: gen_lh_hash_pairs.py
"""
import re
from lh_nest import P, ef
from gen_lh_hash_context import inputs, child, parent, header
src = ef + ''.join(p.read_text() for p in sorted((P / 'generated').glob('Stage_evaluate_Part_*.lean')))
defs = dict(re.findall(r'(?:noncomputable )?def ' + child + r'\.(w_\d+_\d+) .*?\n  (.*)', src))

def flatten(s):
    s = s.strip()
    if s == '()':
        return []
    assert s[0] == '(' and s[-1] == ')'
    level = 0
    for i, ch in enumerate(s[1:-1], 1):
        level += (ch == '(') - (ch == ')')
        if ch == ',' and level == 0:
            return [s[1:i].strip()] + flatten(s[i + 1:-1])
    raise ValueError(s[:100])

args = flatten(inputs)
gets = {}
for m in re.finditer(r'^structure ' + child + r'\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', ef, re.M):
    for fm in re.finditer(r'  (h\d+_\d+) : MxxRuntime.familyGetDynamic \(' + child + r'\.(w_\d+_\d+) ctx\) \(' + child + r'\.(w_\d+_\d+) ctx\) \(' + child + r'\.(w_\d+_\d+) ctx\)', m[2]):
        gets[fm[4]] = (int(m[1]), fm[1], fm[2], fm[3])
parts = []
for block, start in enumerate([5104, 5339, 5574, 5809]):
    for k in range(11):
        a, b = f'w_{start + 4*k}_0', f'w_{start + 56 + 4*k}_0'
        ga, fa, familya, ia = gets[a]
        gb, fb, familyb, ib = gets[b]
        assert familya == familyb
        indices = []
        for iw in [ia, ib]:
            projection = defs[iw]
            slot = projection.count('.2')
            arg = args[slot]
            n = re.search(r'\.w_(\d+)_0', arg)[1]
            assert 528 <= int(n) <= 703, arg
            indices.append(n)
        na, nb = indices
        parts.append(f'''/-- The two actual chi parity paths share read {k} in block {block}. -/
theorem hash_pair_{block}_{k} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step : Nat}} (cS : {parent}.Ctx backend model params step) {{outS : _}}
    (hbS : {parent}.body backend model params step cS.inputs outS cS.witness)
    (c : {child}.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {{out : _}}
    (hb : {child}.body backend model params step 0 c.inputs out c.witness) :
    {child}.{a} c = {child}.{b} c := by
  have hi : {child}.{ia} c = {child}.{ib} c := by
    simp only [{child}.{ia}, {child}.{ib}, hin, hashInputs706]
    rw [hash_index_{na} cS hbS, hash_index_{nb} cS hbS] <;>
      norm_num [Int.fmod, Int.fdiv, MxxIR.selectInt]
  have F := {child}.facts c hb
  exact (familyGetDynamic_at F.c{ga}.{fa}).trans
    (hi ▸ (familyGetDynamic_at F.c{gb}.{fb}).symm)
''')
text = 'import LHHashIndices\n\n/-! Generated actual duplicated parity reads. -/\n' + header
(P / 'proof/LHHashPairs.lean').write_text(text + '\n'.join(parts) + '\nend Stage_evaluate\n')
print('Generated 44 paired parity reads')
