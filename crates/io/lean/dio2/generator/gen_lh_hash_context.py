#!/usr/bin/env python3
"""Expose actual label-hash inputs and evaluate its captured parity indices.

Each index loop is pure at the sole label member zero. Its output equation is
proved from the actual parent Facts; the generator never supplies index axioms.
Separate chunks keep elaboration bounded. The context uses the actual witness
chosen by the parent call, so no independent witness equality is needed.

Usage: gen_lh_hash_context.py
"""
import re
from lh_nest import P, ef, call

parent = 'sequential_generatedRoot_79'
child = 'parallel_sequential_generatedRoot_79_706'
src = ''.join(p.read_text() for p in sorted((P / 'generated').glob('Stage_evaluate_Part_*.lean')))
f, g, width, _, text = call(ef, parent, child)
assert width == 1
whole = '(' + text
balance = 0
for split, char in enumerate(whole):
    balance += (char == '(') - (char == ')')
    if balance == 0:
        break
inputs = whole[:split + 1].replace('ctx', 'cS').replace(') i)', ') (0 : Fin 1))')
outputs = whole[split + 1:].strip()[:-1].replace('ctx', 'cS').replace(') i)', ') (0 : Fin 1))')
assert inputs.count('(') == inputs.count(')')
assert outputs.count('(') == outputs.count(')')
header = '''set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
base = 'import LHHashPackingRun\n\n/-! Generated actual label hash context. -/\n' + header
base += f'''\n/-- Exact input tuple passed to the sole label-hash call. -/
noncomputable def hashInputs706 {{backend : BackendContext}} {{model : HashModel}} {{params : Params}} {{step : Nat}}
    (cS : {parent}.Ctx backend model params step) : {child}.InputType :=
  {inputs}

/-- Extract the actual label-hash body and retain its parent input tuple. -/
theorem hash_context706 {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step : Nat}} (cS : {parent}.Ctx backend model params step) {{out : _}}
    (hbS : {parent}.body backend model params step cS.inputs out cS.witness) :
    ∃ c : {child}.Ctx backend model params step 0,
      c.inputs = hashInputs706 cS ∧
      {child}.body backend model params step 0 c.inputs {outputs} c.witness := by
  obtain ⟨w, hw⟩ := ({parent}.facts cS hbS).c{g}.{f} (0 : Fin 1)
  exact ⟨⟨hashInputs706 cS, w⟩, rfl, hw⟩
'''
(P / 'proof/LHHashContext.lean').write_text(base + '\nend Stage_evaluate\n')
chunks = []
for start in range(528, 704, 24):
    parts = []
    for n in range(start, min(start + 24, 704)):
        scope = f'parallel_sequential_generatedRoot_79_{n}'
        field, group, width, _, _ = call(ef, parent, scope)
        assert width == 1
        body = re.search(r'^def ' + scope + r' .*?(?=\n\n)', src, re.M | re.S)[0]
        expression = re.search(r'let w_1_0 : Int := (.*)', body)[1].replace('i_1', '0')
        parts.append(f'''/-- Captured parity index from actual primitive loop {n}. -/
theorem hash_index_{n} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step : Nat}} (cS : {parent}.Ctx backend model params step) {{out : _}}
    (hbS : {parent}.body backend model params step cS.inputs out cS.witness) :
    {parent}.w_{n}_0 cS 0 = {expression} := by
  have h := ({parent}.facts cS hbS).c{group}.{field} (0 : Fin 1)
  norm_num [{scope}, {scope}.constraints_0, {parent}.w_527_0,
    MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  exact h
''')
    name = f'LHHashIndices_{len(chunks)}'
    chunks.append(name)
    (P / f'proof/{name}.lean').write_text('import LHHashContext\n\n/-! Generated actual parity indices. -/\n' + header + '\n'.join(parts) + '\nend Stage_evaluate\n')
(P / 'proof/LHHashIndices.lean').write_text('\n'.join('import ' + c for c in chunks) + '\n')
print('Generated actual hash context and 176 index equations')
