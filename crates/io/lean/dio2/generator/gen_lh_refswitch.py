#!/usr/bin/env python3
"""The switching hypotheses of the refresh step's LUTs from the obfuscation's published families.

For every LUT `luttotal_<S>_<L>` of the evaluation's step whose branches read four switching
families at `off + i`, trace the families to the evaluation's root inputs, find the refresh LUT
`r<k>` of the obfuscation that publishes them, and emit

  theorem hswitch_<S>_<L> (h_a : S.w_a ctx = F0) … (hoff : S.w_off ctx = 8 m) (hF : <published
    relation of r<k> at members 8 m + i>) : <the chain's hswitch for T = r<k>'s table>

Usage: gen_lh_refswitch.py <package dir> <out module> <S>_<L>...
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('gen_lh_inputs', HERE / 'gen_lh_inputs.py')
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)

# The obfuscation's refresh LUTs: their tables' kind (integer values or monomial exponents).
INT_TABLES = {'r10', 'r11', 'r13'}
MONO_TABLES = {'r8', 'r9'}


def main():
    package = Path(sys.argv[1])
    out_name = sys.argv[2]
    luts = sys.argv[3:]
    gen = package / 'generated'
    parts = ''.join(p.read_text() for p in sorted(gen.glob('Stage_evaluate_Part_*.lean')))
    facts = ''.join(p.read_text() for p in sorted(gen.glob('Stage_evaluate_Facts_Part_*.lean')))
    sites = ''.join(p.read_text() for p in sorted((package / 'proof').glob('LHSitesStep_*.lean')))
    obf_facts = ''.join(p.read_text() for p in sorted(gen.glob('Stage_obfuscate_Facts_Part_*.lean')))
    stages = json.loads((gen / 'stages.json').read_text())
    scopes = json.loads((package / 'scopes.json').read_text())
    obf_outs = inputs.components(re.search(
        r'def generatedRoot\.outs\s*\(ctx : \S+\) : [^\n]*:=\n  (.*)\n', obf_facts).group(1))

    def up(child, wires):
        m = re.search(rf'^abbrev (\S+)\.constraints_\d+ [^\n]*\n(?:  [^\n]*\n)*?  [^\n]*\b{re.escape(child)} '
                      r'backend hashModel params ', parts, re.M)
        if not m:
            return None, {}
        parent = m.group(1)
        call = parts.index(f'{child} backend hashModel params ', m.start())
        line = parts[parts.rindex('\n', 0, call) + 1:parts.index('\n', call)]
        after = line[line.index(f'{child} backend hashModel params ') + len(f'{child} backend hashModel params '):]
        tup, _ = inputs.balanced(after, after.index('('))
        comps = inputs.components(tup)
        acc = dict(re.findall(rf'^(?:noncomputable )?def {re.escape(child)}\.(w_\d+_\d+)  \(ctx : \S+\) : .* :=\n'
                              r'  ctx\.inputs((?:\.2)*)\.1$', parts + facts, re.M))
        return parent, {w: comps[acc[w].count('.2')].strip('() ') for w in wires if w in acc}

    def root_wire(scope, wire):
        """The evaluation root input a scope's input wire is, following the parents."""
        while scope != 'generatedRoot':
            parent, res = up(scope, [wire])
            if parent is None or wire not in res or not re.fullmatch(r'w_\d+_\d+', res[wire]):
                return None
            scope, wire = parent, res[wire]
        return wire

    def lut_of(root_input):
        """The refresh LUT `r<k>` publishing the evaluation root input `w_<n>_0`."""
        n = int(root_input.split('_')[1])
        # The root node's input name; artifact inputs are named `artifact:<name>`.
        kind = scopes['evaluate/generatedRoot'][n][1]
        name = re.search(r'Input \{ name: "artifact:(.*?)", wire_type', kind).group(1)
        k = stages['obfuscate']['outputs'].index(name)
        node = int(re.fullmatch(r'\(?generatedRoot\.w_(\d+)_0 ctx\)?', obf_outs[k]).group(1))
        port = (node - 102) // 2
        return f'r{7 + port // 4}', name

    lemmas = []
    for spec_name in luts:
        scope, lut = spec_name.rsplit('_', 1)
        m = re.search(rf'abbrev luttotal_{scope}_{lut}\.bAt (\{{.*?)\n    \(ctx : (\S+)\.Ctx backend hashModel params ([^)]*)\) : '
                      r'Nat → Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=\n  (.*)\n', sites)
        binders, _, idx, body = m.groups()
        fams = re.findall(rf'familyAtInt \({scope}\.(w_\d+_\d+) ctx\) \(\({scope}\.(w_\d+_\d+) ctx\) \+ \(i : Int\)\)', body)
        wires = [f for f, _ in fams]
        off = fams[0][1]
        assert all(o == off for _, o in fams)
        roots = [root_wire(scope, w) for w in wires]
        r, name = lut_of(roots[0])
        assert all(lut_of(x)[0] == r for x in roots)
        table = (f'(fun k ↦ ((Stage_obfuscate.table_{r} k : Int) : ErrorPoly 8))' if r in INT_TABLES
                 else f'(fun k ↦ Xe (Stage_obfuscate.table_{r} k))')
        hyps = '\n'.join(f'    (h{w.split("_")[1]} : {scope}.{w} ctx = F{k})' for k, w in enumerate(wires))
        names = ', '.join(f'h{w.split("_")[1]}' for w in wires)
        lemmas.append(f'''
/-- **The switching hypothesis of `luttotal_{scope}_{lut}`** (published LUT `{r}`, `{name}`). -/
theorem hswitch_{scope}_{lut} {binders}
    {{ctx : {scope}.Ctx backend hashModel params {idx}}}
    {{F0 F1 F2 F3 : Fin 16 → ExactMatrix modulus_0 8 1 25}} {{m : Fin 2}}
{hyps}
    (hoff : {scope}.{off} ctx = 8 * ((m : Nat) : Int)) {{tp : ErrorPoly 8}}
    {{G : ExactMatrix modulus_0 8 1 25}}
    (hF : ∀ (i : Fin 8) (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat)
      (j : Fin 2), reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![F0 ⟨8 * m + i, by omega⟩, F1 ⟨8 * m + i, by omega⟩] j +
      ![F2 ⟨8 * m + i, by omega⟩, F3 ⟨8 * m + i, by omega⟩] j =
      Stage_obfuscate.coef_{r} i • (reducePoly modulus_0 8 (unitPair tp j) • G)) :
    ∀ (i : Fin 8) j, reducePoly modulus_0 8 (substT (luttotal_{scope}_{lut}.index ctx i).toNat tp) •
        luttotal_{scope}_{lut}.bAt ctx i 0 j + luttotal_{scope}_{lut}.bAt ctx i 1 j =
      lutCoef {table} i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  intro i j
  have hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat := by
    fin_cases i <;> decide
  have hs : substT (luttotal_{scope}_{lut}.index ctx i).toNat tp =
      substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp := by
    show substT (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat tp = _
    rw [substT_eq hodd]
  have hidx : {scope}.{off} ctx + ((i : Nat) : Int) = (((⟨8 * m + i, by omega⟩ : Fin 16) : Nat) : Int) := by
    rw [hoff]
    push_cast
    ring
  have e : luttotal_{scope}_{lut}.bAt ctx i = ![![F0 ⟨8 * m + i, by omega⟩, F1 ⟨8 * m + i, by omega⟩],
      ![F2 ⟨8 * m + i, by omega⟩, F3 ⟨8 * m + i, by omega⟩]] := by
    show ![![familyAtInt _ _, familyAtInt _ _], ![familyAtInt _ _, familyAtInt _ _]] = _
    rw [{names}, hidx, familyAtInt_coe, familyAtInt_coe, familyAtInt_coe, familyAtInt_coe]
  rw [hs, e, ← coef_{r}_eq]
  have h := hF i hodd j
  fin_cases j <;> exact h
''')
    header = '''import LHSwitchCoef
import LHLut1Bridge
import LHSitesStep

/-! Generated by `generator/gen_lh_refswitch.py`: the refresh LUTs' switching hypotheses. -/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
    (package / 'proof' / f'{out_name}.lean').write_text(header + ''.join(lemmas) + '\nend Stage_evaluate\n')
    print(f'{len(lemmas)} lemmas')


if __name__ == '__main__':
    main()
