#!/usr/bin/env python3
"""The refresh decoders' preimage relations in the evaluation (`decpre_<D>`).

For each pair (evaluation decoder `scope_<D>`, obfuscation lane `100_<N>`) this emits the bridge
from the lane's sampled preimage (`refresh_preimage_<N>`) to the decoder's `hpre`, given the
deterministic agreement of the digit matrices (`LHDetDec`) and the key agreement of the chains
(`LHAgreeDec<D>`). The lane's target rows are `(K_c D - K_x Y) + K_f[1] f1 f2 + K_s[1] g` with
`K_c = concatColumns K_g K_1`; the generator follows their definitions to find every wire.

Usage: gen_lh_decpre.py <package dir> <out module> <D>:<N>...
"""
import re
import sys
from pathlib import Path


def main():
    pkg = Path(sys.argv[1])
    out = sys.argv[2]
    pairs = [tuple(s.split(':')) for s in sys.argv[3:]]
    gen = pkg / 'generated'
    text = ''.join(p.read_text() for p in sorted(gen.glob('Stage_obfuscate_Part_*.lean')) +
                   sorted(gen.glob('Stage_obfuscate_Facts_Part_*.lean')))
    etext = ''.join(p.read_text() for p in sorted(gen.glob('Stage_evaluate_Part_*.lean')))
    lemmas = []
    for d, n in pairs:
        S = f'parallel_parallel_generatedRoot_100_{n}'
        O = f'Stage_obfuscate.{S}'
        E = f'Stage_evaluate.scope_{d}'

        def df(w):
            return re.search(rf'def {S}\.w_{w}  \(ctx : \S+\) : .* :=\n  (.*)', text).group(1)

        def args(w):
            return re.findall(rf'\({S}\.w_(\d+_\d+) ctx\)', df(w))

        def group(field):
            for m in re.finditer(rf'^structure {S}\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', text, re.M):
                fm = re.search(rf'^  {field} : (.*)$', m.group(2), re.M)
                if fm:
                    return m.group(1), fm.group(1)
            raise KeyError(field)

        pw = re.search(rf'preimageRunsDispatched backend \({S}\.w_1_0 ctx\) \({S}\.w_3_0 ctx\) '
                       rf'\({S}\.w_(\d+)_0 ctx\) \(Int\.toNat \(\d+\)\) \({S}\.w_(\d+)_0 ctx\)', text)
        tw, P = pw.groups()
        top, bot = re.search(rf'concatRows \({S}\.w_(\d+_\d+) ctx\) \({S}\.w_(\d+_\d+) ctx\) '
                             rf'\({S}\.w_{tw}_0 ctx\)', text).groups()

        def row(w):
            """Unfolded wires, (concat, sel, D, Y, f1, f2, g, cbd, sm) of one target row."""
            unf = [w]
            a, b = args(w)                   # comb + fresh, smudge
            sm, g = args(b)
            unf += [a, b]
            c, f = args(a)                   # comb, fresh
            unf += [c, f]
            e, f2 = args(f)
            cbd, f1 = args(e)
            unf.append(e)
            m1, m2 = args(c)
            unf += [m1, m2]
            kc, D = args(m1)
            ks, Y = args(m2)
            return unf, kc, ks, D, Y, f1, f2, g, cbd, sm
        u0, kc0, ks0, D, Y, f1, f2, g, cbd0, sm0 = row(top)
        u1, kc1, ks1, _, _, _, _, _, cbd1, sm1 = row(bot)
        cbd, sm = cbd0.rsplit('_', 1)[0], sm0.rsplit('_', 1)[0]
        g0, t0 = group(f'h{kc0}')
        g1, t1 = group(f'h{kc1}')
        L0, R0 = re.match(rf'MxxRuntime\.concatColumns \({S}\.w_(\d+_\d+) ctx\) \({S}\.w_(\d+_\d+) ctx\)', t0).groups()
        L1, R1 = re.match(rf'MxxRuntime\.concatColumns \({S}\.w_(\d+_\d+) ctx\) \({S}\.w_(\d+_\d+) ctx\)', t1).groups()
        nb = len(re.search(rf'^def scope_{d} \(.*?\(inputs', etext, re.M).group(0).split('(i_')) - 1
        eb = ' '.join(f'e_{k}' for k in range(nb))
        ow = lambda w: f'{O}.w_{w} co'
        ew = lambda w: f'{E}.w_{w} ce'
        mat = lambda f, base: f'![![{f(base + "_0")}, {f(base + "_1")}], ![{f(base + "_2")}, {f(base + "_3")}]]'
        unfold = lambda us: ', '.join(f'{O}.w_{u}' for u in dict.fromkeys(us))
        ROLES[(d, n)] = {'255_0': P + '_0', '31_0': D, '43_0': Y, '141_0': f1, '145_0': f2, '237_0': g,
                         '4_0': L0, '240_0': L1, '6_0': R0, '241_0': R1, '35_0': ks0, '246_0': ks1,
                         **{f'137_{k}': f'{cbd.rsplit("_", 1)[0] if False else cbd}_{k}' for k in range(4)},
                         **{f'232_{k}': f'{sm}_{k}' for k in range(4)}}
        lemmas.append(f'''
/-- **The preimage relation of decoder `scope_{d}`** from the obfuscation's lane `100_{n}`. -/
theorem decpre_{d} {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{pe : Stage_evaluate.Params}} {{po : Stage_obfuscate.Params}} {{{eb} i_0 i_1 : Nat}}
    (ce : {E}.Ctx backend hashModel pe {eb})
    (co : {O}.Ctx backend hashModel po i_0 i_1)
    {{oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}}
    (hbo : {O}.body backend hashModel po i_0 i_1 co.inputs oo co.witness)
    {{A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}}
    {{T : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}}
    {{sigma : Rat}} {{base digits cutoff : Int}} (htd : trapdoorSample backend sigma base digits cutoff A T)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = T)
    (hP : {ew("5_0")} = {ow(P + "_0")})
    (h14 : {ew("14_0")} = {ow(D)}) (h24 : {ew("24_0")} = {ow(Y)})
    (h321 : {ew("321_0")} = {ow(f1)}) (h325 : {ew("325_0")} = {ow(f2)})
    (h549 : {ew("549_0")} = {ow(g)})
    (h317 : {mat(ew, "317")} = {mat(ow, cbd)})
    (h544 : {mat(ew, "544")} = {mat(ow, sm)}) :
    ∃ Pd : ErrorMatrix 8 54 1, {ew("5_0")} = reduceMatrix Stage_evaluate.modulus_0 8 54 1 Pd ∧
      CoeffBound Pd 22011706 ∧
      ∀ k' : Fin 2, anchorRow A k' * {ew("5_0")} =
        (![{ow(L0)}, {ow(L1)}] k' * topRows ({ew("14_0")}) +
          ![{ow(R0)}, {ow(R1)}] k' * bottomRows ({ew("14_0")}) -
          ![{ow(ks0)}, {ow(ks1)}] k' * {ew("24_0")}) +
        {mat(ew, "317")} k' 1 * {ew("321_0")} * {ew("325_0")} +
        {mat(ew, "544")} k' 1 * {ew("549_0")} := by
  obtain ⟨Pd, hPd, hb, hrow⟩ := Stage_obfuscate.refresh_preimage_{n} co hbo htd hA hT
  refine ⟨Pd, hP.trans hPd, hb, fun k' ↦ ?_⟩
  have F := {O}.facts co hbo
  rw [hP, hrow k', h14, h24, h321, h325, h549, h317, h544]
  fin_cases k'
  · show {O}.w_{top} co = _
    simp only [{unfold(u0)}, matrixAdd, matrixSub, matrixMul, concatColumns_mul F.c{g0}.h{kc0}]
    simp
  · show {O}.w_{bot} co = _
    simp only [{unfold(u1)}, matrixAdd, matrixSub, matrixMul, concatColumns_mul F.c{g1}.h{kc1}]
    simp
''')
    header = '''import LHObfRefPre
import LHDetDec

/-! Generated by `generator/gen_lh_decpre.py`: the refresh decoders' preimage relations. -/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut
'''
    (pkg / 'proof' / f'{out}.lean').write_text(header + ''.join(lemmas) + '\nend LHProof\n')
    print(f'{len(lemmas)} lemmas')
    emit_decterm(pkg, pairs)


ROLES = {}


def emit_decterm(pkg, pairs):
    """`decterm_<D>` from the hand-written `decterm_98` (`LHDecTerm.lean`) by substitution."""
    path = pkg / 'proof' / 'LHDecTerm.lean'
    text = path.read_text()
    i = text.index('/-- **One prime of the state decoder**')
    j = text.index('\nend LHProof')
    head, tmpl = text[:i], text[i:j]
    tmpl = tmpl.split('\n/-- **One prime of decoder', 1)[0]
    out = [tmpl]
    for d, n in pairs:
        if d == '98':
            continue
        t = tmpl.replace('One prime of the state decoder** (`scope_98`)', f'One prime of decoder** `scope_{d}`')
        roles = ROLES[(d, n)]
        t = re.sub(r'parallel_parallel_generatedRoot_100_181\.w_(\d+_\d+)',
                   lambda m: f'parallel_parallel_generatedRoot_100_{n}.w_{roles.get(m.group(1), "UNMAPPED_" + m.group(1))}', t)
        t = t.replace('parallel_parallel_generatedRoot_100_181', f'parallel_parallel_generatedRoot_100_{n}')
        t = re.sub(r'\bscope_98\b', f'scope_{d}', t)
        for name in ('decterm', 'decpre', 'freshout', 'smudgenoise', 'decoder'):
            t = re.sub(rf'\b{name}_98\b', f'{name}_{d}', t)
        t = re.sub(r'\bdecoder98(_v)?\b', lambda m: f'decoder{d}' + (m.group(1) or ''), t)
        if d == '353':
            t = t.replace('{e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}', '{e_0 e_1 e_2 i_0 i_1 : Nat}')
            t = t.replace('pe e_0 e_1 e_2 e_3 e_4', 'pe e_0 e_1 e_2')
            t = t.replace('(hi3 : e_3 < 25) (hi4 : e_4 < 5)', '(hi3 : e_1 % 25 < 25) (hi4 : e_2 < 5)')
            t = t.replace('⟨e_3, hi3⟩', '⟨e_1 % 25, hi3⟩')
            t = re.sub(r'\be_4\b', 'e_2', t)
        assert 'UNMAPPED' not in t, (d, re.findall(r'UNMAPPED_\S+', t)[:3])
        out.append(t)
    path.write_text(head + ''.join(out) + '\nend LHProof\n')


if __name__ == '__main__':
    main()
