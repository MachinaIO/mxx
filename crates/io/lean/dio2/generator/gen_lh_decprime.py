#!/usr/bin/env python3
"""One CRT prime of a refresh decoder at the refreshing step, assembled (`decprime_<D>`).

Combines the step-level lifts of decoder D: the prime term (`decterm_<D>_step`), the
deterministic agreement of its digit matrices (`detagree_…_step`, whose destination key comes from
`detagree_<column scope>…_step`), the chains' key agreement (`decagree_<D>_step`) and its fresh and
smudge chains (`fresh_<D>_step`, `smudge_<D>_step`). Hypotheses discharged by another lift are
proven here; the others (prefixed by their source) remain the assembled theorem's hypotheses.

Usage: gen_lh_decprime.py <D> <lane> <column scope>
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lh_stmt  # noqa: E402
from lh_nest import P  # noqa: E402

D, LANE, CSC = sys.argv[1:4]
OUT = f'LHDecPrime{D}'


def load(module, name):
    t = (P / 'proof' / f'{module}.lean').read_text()
    i = t.index(f'theorem {name} ')
    st = t[i:t.index(':= by', i)]
    bs, concl = lh_stmt.binders(st)
    return [(k, lh_stmt.named(b)[0], lh_stmt.named(b)[1]) for k, b in bs], concl


LANEN = f'parallel_parallel_generatedRoot_100_{LANE}'
SUBS = {
    'dt': (f'LHDecTermStep{D}', f'decterm_{D}_step'),
    'fr': (f'LHFreshStep{D}', f'fresh_{D}_step'),
    'sg': (f'LHSmudgeStep{D}', f'smudge_{D}_step'),
    'dd': (f'LHDetStep{D}', f'detagree_scope_{D}__{LANEN}_step'),
    'dk': (f'LHDetKeyStep{D}', f'detagree_{CSC}__{LANEN}_step'),
    'ag': (f'LHDecStep{D}', f'decagree_{D}_step'),
}
TH = {k: load(*v) for k, v in SUBS.items()}
SHARED = {'backend', 'hashModel', 'pe', 'po', 'cS', 'cL', 'jm', 'jk', 'jcol', 'jp', 'hb_jm', 'hb_jk',
          'hb_jcol', 'hb_jp', 'w1', 'w2', 'w3', 'w4', 'wo', 'L', 'hL', 'hexact', 'G', 'hG', 'sm', 'tp',
          'B', 'e', 'tab0', 'tab1', 'zS', 'labelPayload', 'anchor', 'S', 'xi', 'hxi', 'x'}


def hyps_of(key):
    return [(k, ns, ty) for k, ns, ty in TH[key][0]]


E, O = 'Stage_evaluate', 'Stage_obfuscate'
NL = 4 if D != '353' else 2
VARS = ['jm', 'jk', 'jcol', 'jp'] if NL == 4 else ['jcol', 'jp']
IDX = 'jm * 250 + jk * 125 + jcol * 5 + jp' if NL == 4 else 'jcol * 5 + jp'
CE = 'cS'
from lh_nest import chain_of, ef  # noqa: E402
chain = chain_of(ef, f'scope_{D}', 'sequential_generatedRoot_79')
for l in range(1, NL + 1):
    CE = f'(dctx_{D}_{l} (i := {VARS[l - 1]}) {CE} w{l})'
LV = 3 if NL == 4 else 1
CC = 'cS'
for l in range(1, LV + 1):
    CC = f'(dctx_{D}_{l} (i := {VARS[l - 1]}) {CC} w{l})'
CO = f'(octx_{LANE} (i := {IDX}) cL wo)'

DISCHARGED = {'dt': {'hs_hi4', 'hs_hA'}}
# decterm: classify its step hypotheses by content
dt_bind = TH['dt'][0]
dt_hs = [(ns[0], ty) for k, ns, ty in dt_bind if ns[0].startswith('hs_')]


def kind_of(ty):
    if re.match(r'\S+\.w_45_0 cL 0 = A$', ty) or re.match(r'\S+\.w_46_0 cL 0 = Tr$', ty):
        return 'trap'
    m = re.match(rf'scope_{D}\.(w_\d+_\d+) .* = Stage_obfuscate\.{LANEN}\.(w_\d+_\d+) ', ty)
    if m and m.group(1) != 'w_5_0':
        return 'det'
    if ty.startswith('![![') and '.w_317_0' in ty.split('=')[0]:
        return 'ag317'
    if ty.startswith('![![') and '.w_544_0' in ty.split('=')[0]:
        return 'ag544'
    if ty.startswith('MxxExponentLut.Rel') and '.w_317_0' in ty:
        return 'fresh'
    if ty.startswith('∃') and '.w_544_0' in ty:
        return 'smudge'
    return 'keep'


det_order = ['w_14_0', 'w_24_0', 'w_321_0', 'w_325_0', 'w_549_0']
det_proj = ['.1', '.2.1', '.2.2.1', '.2.2.2.1', '.2.2.2.2']
binders = []      # assembled theorem binders
seen = set()


def add(b, name):
    if name not in seen:
        seen.add(name)
        binders.append(b)


def balanced(t, j):
    d = 0
    for k in range(j, len(t)):
        d += t[k] == '('
        d -= t[k] == ')'
        if d == 0:
            return t[j:k + 1]


fc = TH['fr'][1]
jl = fc.index('lutVal (') + len('lutVal ')
TT = balanced(fc, jl)
jc = fc.index('(cbdIndex ', jl)
ZF = balanced(fc, jc)
AW = f'({O}.parallel_generatedRoot_100.w_45_0 cL 0)'
TW = f'({O}.parallel_generatedRoot_100.w_46_0 cL 0)'


def last_group(t):
    t = t.rstrip()
    d = 0
    for k in range(len(t) - 1, -1, -1):
        d += t[k] == ')'
        d -= t[k] == '('
        if d == 0:
            return t[k:]


BF0 = last_group(TH['fr'][1])
BS0 = last_group(TH['sg'][1])


def subst_at(t):
    t = re.sub(r'(?<![\w.])Bf0(?![\w.])', BF0, t)
    t = re.sub(r'(?<![\w.])Bs0(?![\w.])', BS0, t)
    t = re.sub(r'(?<![\w.])A(?![\w.])', AW, t)
    t = re.sub(r'(?<![\w.])Tr(?![\w.])', TW, t)
    t = re.sub(r'lutVal T \(zf m\)', f'lutVal {TT} {ZF}', t)
    return t


# The shared variables (from decterm and fresh, which have them all).
XNAT = '(x : Nat)'
for k, ns, ty in TH['dt'][0]:
    n0 = ns[0]
    if n0 == 'cS':
        add('(x : Fin 2)', 'x')
    if n0.startswith('hs_') or n0 in ('xi', 'hxi'):
        continue
    ty = re.sub(r'(?<![\w.])xi(?![\w.])', XNAT, ty)
    if n0 == 'x' and 'ErrorPoly' in ty:
        add('{xv : ErrorPoly 8}', 'xv')
        continue
    if n0 in ('A', 'Tr', 'htd', 'Bf0', 'Bs0'):
        continue
    o, c = ('{', '}') if k == '{' else ('(', ')')
    add(f'{o}{" ".join(ns)} : {ty}{c}', n0)
add('(x : Fin 2)', 'x')
for k, ns, ty in TH['fr'][0]:
    n0 = ns[0]
    if n0.startswith('hs_') or n0 in seen or n0 == 'x':
        continue
    o, c = ('{', '}') if k == '{' else ('(', ')')
    add(f'{o}{" ".join(ns)} : {ty}{c}', n0)
for k, ns, ty in TH['sg'][0]:
    n0 = ns[0]
    if n0 in ('tab0', 'tab1'):
        add(f'(sg_{n0} : {ty})', f'sg_{n0}')
add(f'{{oe3 : _}}', 'oe3')
add(f'(hbe3 : {E}.{chain[LV]}.body backend hashModel pe {" ".join((["0"] + VARS)[:LV + 1])} {CC}.inputs oe3 w{LV})', 'hbe3')
add(f'{{oS : _}}', 'oS')
add(f'(hbS : {E}.sequential_generatedRoot_79.body backend hashModel pe 0 cS.inputs oS cS.witness)', 'hbS')
add(f'{{oL : _}}', 'oL')
add(f'(hbL : {O}.parallel_generatedRoot_100.body backend hashModel po (x : Nat) cL.inputs oL cL.witness)', 'hbL')
add(f'(hA : trapdoorSample backend sigma base digits cutoff ({O}.parallel_generatedRoot_100.w_45_0 cL 0) ({O}.parallel_generatedRoot_100.w_46_0 cL 0))', 'hA')
XI = '(xi := (x : Nat))'


def subst_x(t, kind):
    if kind == 'nat':
        return re.sub(r'(?<![\w.])x(?![\w.])', '(x : Nat)', t)
    if kind == 'dt':
        t = re.sub(r'(?<![\w.])xi(?![\w.])', '(x : Nat)', t)
        return re.sub(r'(?<![\w.])x(?![\w.])', 'xv', t)
    return t


kept = {}
for n, ty in dt_hs:
    kd = kind_of(ty)
    if kd == 'keep':
        nm = 'dt_' + n
        kept[n] = nm
        add(f'({nm} : {subst_at(subst_x(ty, "dt"))})', nm)
for key, src in (('fr', 'fr'), ('sg', 'sg'), ('dk', 'dk')):
    for k, ns, ty in TH[key][0]:
        if ns[0].startswith('hs_'):
            t = ty
            if key == 'sg':
                t = re.sub(r'(?<![\w.])tab([01])(?![\w.])', r'sg_tab\1', t)
            add(f'({key}_{ns[0]} : {subst_x(t, "nat" if key == "dk" else "")})', f'{key}_{ns[0]}')
for k, ns, ty in TH['ag'][0]:
    if re.match(r'h[epq]_', ns[0]):
        add(f'(ag_{ns[0]} : {subst_x(ty, "nat")})', f'ag_{ns[0]}')


def call(key, name, mapping, implicit=''):
    """Positional application of a sub-theorem: each explicit binder mapped by `mapping`."""
    args = []
    for k, ns, ty in TH[key][0]:
        if k != '(':
            continue
        for n in ns:
            args.append(mapping(n, ty))
    return f'{name} {implicit} ' + ' '.join(args)


def ident(prefix):
    def f(n, ty):
        if n.startswith('hs_') or re.match(r'h[epq]_', n):
            return f'{prefix}_{n}'
        return {'hxi': 'hxi', 'hbe': 'hbe'}.get(n, n)
    return f


name = lambda key: SUBS[key][1]
lines = ['  have hxi : (x : Nat) < 2 := x.isLt']
dkmap = ident('dk')
lines.append(f'  have hdk := {call("dk", name("dk"), lambda n, t: "hbe3" if n == "hbe" else dkmap(n, t), "(xi := (x : Nat))")}')
ddmap = ident('dd')
lines.append(f'  have hdd := {call("dd", name("dd"), lambda n, t: "hdk" if n.startswith("hs_") else ddmap(n, t), "(xi := (x : Nat))")}')
AGM = {'hdc': 'hm', 'hx': 'hxi', 'm': 'jm', 'k': 'jk', 'col': 'jcol', 'p': 'jp', 'hm': 'hb_jm', 'hk': 'hb_jk',
       'hcol': 'hb_jcol', 'hp': 'hb_jp'} if NL == 4 else {'hdc': 'hm', 'hx': 'hxi', 'col': 'jcol', 'p': 'jp',
                                                           'hcol': 'hb_jcol', 'hp': 'hb_jp'}
agm = ident('ag')
lines.append(f'  have hag := {call("ag", name("ag"), lambda n, t: AGM.get(n, agm(n, t)), "(x := (x : Nat))")}')
frm = ident('fr')
lines.append(f'  have hfr := {call("fr", name("fr"), frm)}')
sgm = ident('sg')
lines.append(f'  have hsg := {call("sg", name("sg"), lambda n, t: ("sg_" + n) if n in ("tab0", "tab1") else sgm(n, t))}')


def dtmap(n, ty):
    if n.startswith('hs_'):
        kd = kind_of(ty)
        if kd == 'trap':
            return 'rfl'
        if kd == 'det':
            w = re.match(rf'scope_{D}\.(w_\d+_\d+)', ty).group(1)
            return f'hdd{det_proj[det_order.index(w)]}'
        if kd == 'ag317':
            return 'hag.1'
        if kd == 'ag544':
            return 'hag.2'
        if kd == 'fresh':
            return 'hfr'
        if kd == 'smudge':
            return 'hsg'
        return kept[n]
    if n == 'htd':
        return 'hA'
    if n == 'T':
        return TT
    if n == 'zf':
        return f'(fun m : Fin 8 ↦ {ZF})'
    return {'hxi': 'hxi'}.get(n, n)


lines.append(f'  exact {call("dt", name("dt"), dtmap, "(xi := (x : Nat)) (x := xv)")}')
concl = subst_at(subst_x(TH['dt'][1], 'dt'))
out = f"""import LHDecTermStep{D}
import LHFreshStep{D}
import LHSmudgeStep{D}
import LHDetStep{D}
import LHDetKeyStep{D}
import LHDecStep{D}

/-! Generated by `generator/gen_lh_decprime.py`: one CRT prime of decoder `scope_{D}` at the refreshing
step, from its lifted prime term, chains and agreements. -/

set_option maxHeartbeats 8000000
set_option maxRecDepth 200000
set_option autoImplicit false
set_option linter.unusedVariables false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh RefreshTopProof GenDecode

theorem decprime_{D} {chr(10).join('    ' + b for b in binders).lstrip()} :
    {concl} := by
""" + '\n'.join(lines) + '\n\nend Stage_evaluate\n'
(P / 'proof' / f'{OUT}.lean').write_text(out)
print(len(binders), 'binders')
