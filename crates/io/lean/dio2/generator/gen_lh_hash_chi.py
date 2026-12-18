#!/usr/bin/env python3
"""Connect actual clear label chi blocks to signed parity arithmetic.

Retain a uniform sign property of the normalized preceding hash state. Discharge
all actual family reads and duplicated C/D index correlations from body Facts.
The four output equations then match the existing packing theorem exactly.

Usage: gen_lh_hash_chi.py
"""
import re
from lh_nest import P, ef
from gen_lh_hash_pairs import child, parent, header, defs, gets
header += 'local notation \"mxxNat8\" => 904625697163682872125158399399175198226681342373069820760217620276403972497\n'

def closure(roots, stops):
    seen = set()
    def visit(w):
        if w in seen or w in stops:
            return
        seen.add(w)
        value = defs[w]
        assert not value.startswith(('ctx.witness', 'ctx.inputs')), (w, value)
        for dep in re.findall(child + r'\.(w_\d+_\d+)', value):
            visit(dep)
    for w in roots:
        visit(w)
    return ', '.join(child + '.' + w for w in sorted(seen))

params = f''' {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step : Nat}} (cS : {parent}.Ctx backend model params step) {{outS : _}}
    (hbS : {parent}.body backend model params step cS.inputs outS cS.witness)
    (c : {child}.Ctx backend model params step 0)
    (hin : c.inputs = hashInputs706 cS) {{out : _}}
    (hb : {child}.body backend model params step 0 c.inputs out c.witness)'''
text = 'import LHHashPairs\nimport LHHashSigns\n\n/-! Generated clear chi arithmetic on actual label wires. -/\n' + header
base_rules = closure(['w_6571_0'], set())
text += f'''/-- The actual parity accumulator starts from literal one. -/
theorem hash_chi_initial {params} : {child}.w_6580_0 c = 1 := by
  have h := ({child}.facts c hb).c413.h6580_0
  norm_num only [{base_rules}] at h
  obtain ⟨i, hi, ho⟩ := h
  change (i.val : Int) = 2 at hi
  have he : i = (⟨2, by decide⟩ : Fin 3) := Fin.ext (by exact_mod_cast hi)
  subst i
  exact ho
'''
(P / 'proof/LHHashChiBase.lean').write_text(text + '\nend Stage_evaluate\n')
for block, (start, chi, prev) in enumerate([(4992, 6630, 6580), (5227, 6689, 6635), (5462, 6748, 6694), (5697, 6807, 6753)]):
    arrays = [[start + off + 4*k + 1 for k in range(11)] for off in [0,55,112,168]]
    factors = [f'w_{w}_0' for array in arrays for w in array]
    p = f'{child}.w_{prev}_0 c 0 0'
    products = ['([' + ', '.join(f'{child}.w_{w}_0 c 0 0' for w in array) + '] : List (ExactPoly modulus_0 8)).prod' for array in arrays[:3]]
    a,b,cc = products
    # Stop the raw scalar graph at the four normalized parity chains and prior payload.
    rules = closure([f'w_{chi-2}_0'], set(factors + [f'w_{prev}_0']))
    t = 'import LHHashChiBase\n\n/-! Generated actual signed chi block. -/\n' + header
    t += f'''/-- Actual chi block {block}, conditional only on signs of its input hash state. -/
theorem hash_chi_{block} {params}
    (hs : ∀ i : Fin 1600,
      (matrixScale mxxNat8 ({child}.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale mxxNat8 ({child}.w_4991_0 c i)) 0 0 = -1) :
    ∃ bit : Bool, {child}.w_{chi}_0 c 0 0 = (if bit then -2 else 2) * ({p}) := by
  have F := {child}.facts c hb
'''
    for w in arrays[0]+arrays[1]+arrays[2]:
        raw=f'w_{w-1}_0';g,f,family,idx=gets[raw]
        t += f'''  have hs{w} : {child}.w_{w}_0 c 0 0 = 1 ∨ {child}.w_{w}_0 c 0 0 = -1 := by
    obtain ⟨i, _, ho⟩ := F.c{g}.{f}
    simpa only [{child}.w_{w}_0, ho] using hs i
'''
    for name, array, prod in zip(['A','B','C'],arrays[:3],products):
        t += f'  have h{name} : {prod} = 1 ∨ {prod} = -1 := by\n'
        t += '    simp only [List.prod_cons, List.prod_nil, mul_one]\n'
        # List product right-associated; tactic applications binary split.
        for w in array[:-1]:t += f'    apply hash_sign_mul hs{w}\n'
        t += f'    exact hs{array[-1]}\n'
    t += f'''  have he : {child}.w_{chi-2}_0 c 0 0 =
      ({a} - {b} * {a} + {cc} * {a} + {cc} * {b} * {a}) * ({p}) := by
    simp only [{rules}, matrixMulScalarLeft, matrixAdd, matrixScale]
'''
    t += '    simp only [' + ', '.join(child + '.' + f for f in factors) + ']\n'
    t += '    rw [' + ', '.join(f'← hash_pair_{block}_{k} cS hbS c hin hb' for k in range(11)) + ']\n'
    t += '    norm_num only [List.prod_cons, List.prod_nil, mul_one, matrixScale, matrixMulScalarLeft, matrixAdd, Matrix.add_apply, Pi.add_apply]\n    ring\n'
    t += f'''  obtain ⟨bit, hbit⟩ := hash_chi_shared ({a}) ({b}) ({cc}) ({p}) hA hB hC
  have hraw := he.trans hbit
  obtain ⟨result, hr⟩ := hash_round_constant ({p}) bit
    (({child}.w_{chi-1}_0 c).fdiv 8)
  refine ⟨result, ?_⟩
  simp only [{child}.w_{chi}_0, multiplyMonomial]
  rw [hraw]
  convert hr using 1 <;>
    norm_num [{child}.w_{chi-1}_0, MxxIR.selectInt, Int.fmod, Int.fdiv, Int.toNat]
'''
    # At member zero round constants of blocks 1..3 might nonzero; simplify actual shift first.
    (P / f'proof/LHHashChi_{block}.lean').write_text(t + '\nend Stage_evaluate\n')
(P / 'proof/LHHashChi.lean').write_text('\n'.join(f'import LHHashChi_{k}' for k in range(4)) + '\n')
