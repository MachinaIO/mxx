#!/usr/bin/env python3
"""A refresh decoder's key agreement lifted to the refreshing step (`LHDecStep<D>`).

Defines the nested contexts from the step body down to decoder `scope_<D>` (`dctx_<D>_<l>`) and of
the obfuscation lane (`octx_<lane>`), with `rfl` lemmas for their input wires, and instantiates
`agree_scope_<D>__..._<lane>` there. Run once without a residue log (prototype: every leaf ends in
`trace_state; sorry`), elaborate it, then run again with that log: the leaves' residues become
the theorem's step/lane hypotheses (`lh_dechyps.py`, proven in a run by `dec_atoms_run.py`) and
the leaves are discharged by them and index arithmetic.

Usage: gen_lh_decstep.py <D> <lane> [<prototype log>]
"""
import re, sys
from lh_nest import call, ef, of, P

def bal(s):
    """Leading balanced-paren group of s (starting with '(') and the rest."""
    d = 0
    for i, ch in enumerate(s):
        d += ch == '('
        d -= ch == ')'
        if d == 0:
            return s[:i + 1], s[i + 1:]
    raise ValueError

D, LANE = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else 'proto'
E, O = 'Stage_evaluate', 'Stage_obfuscate'
import glob
esrc = ''.join(open(q).read() for q in sorted(glob.glob(str(P / 'generated/Stage_evaluate_*.lean'))))
osrc = ''.join(open(q).read() for q in sorted(glob.glob(str(P / 'generated/Stage_obfuscate_*.lean'))))
def flat(t):
    t = t.strip()
    xs = []
    while True:
        inner = t[1:-1]
        d = 0
        for i, ch in enumerate(inner):
            d += ch in '(['
            d -= ch in ')]'
            if ch == ',' and d == 0:
                break
        xs.append(inner[:i].strip())
        t = inner[i + 1:].strip()
        if t == '()':
            return xs
def wire_lemmas(src, stage, child, name, args, tup):
    comps = flat(tup)
    out, names = [f'theorem {name}_inputs {args} :\n    ({name} (i := i) c w).inputs = {tup} := rfl'], [f'{name}_inputs']
    for m in re.finditer(rf'def {re.escape(child)}\.(w_\d+_\d+)  \(ctx : \S+\) : .* :=\n  ctx\.inputs((?:\.2)*)\.1\n', src):
        w, k = m.group(1), m.group(2).count('.2')
        nm = f'{name}_{w}'
        names.append(nm)
        out.append(f'theorem {nm} {args} :\n    {stage}.{child}.{w} ({name} (i := i) c w) = {comps[k]} := rfl')
    return out, names
WL = []
WN = []
from lh_nest import chain_of
chain = chain_of(ef, f'scope_{D}', 'sequential_generatedRoot_79')
NL = len(chain) - 1
if NL == 4:
    VARS = ['m', 'k', 'col', 'p']
    IDX = 'm * 250 + k * 125 + col * 5 + p'
    Q = '((m : Int) * 2 + k) * 25 + col'
    IX = [(f'(({IDX} : Nat) : Int) / 5', Q), (f'(({IDX} : Nat) : Int) % 5', '(p : Int)'),
          (f'({Q}) / 25', '(m : Int) * 2 + k'), (f'({Q}) % 25', '(col : Int)')]
else:
    VARS = ['col', 'p']
    IDX = 'col * 5 + p'
    IX = [(f'(({IDX} : Nat) : Int) / 5', '(col : Int)'), (f'(({IDX} : Nat) : Int) % 5', '(p : Int)')]
BOUNDS = [call(ef, chain[l - 1], chain[l])[2] for l in range(1, len(chain))]
abbrevs = []
steps = []
for lvl in range(1, len(chain)):
    par, ch = chain[lvl - 1], chain[lvl]
    f, g, N, idx, rest = call(ef, par, ch)
    tup, _ = bal('(' + rest)
    tup = re.sub(r'\(' + re.escape(par) + r'\.(w_\d+_\d+) ctx\)', lambda m: f'({E}.{par}.{m.group(1)} c)', tup)
    tup = re.sub(r'\b' + re.escape(par) + r'\.', f'{E}.{par}.', tup) if False else tup
    # parent and child index binders
    pn = len(idx) - 1
    pidx = ' '.join(f'i_{j}' for j in range(pn))
    targs = f'''{{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{pe : {E}.Params}} {{{pidx + ' ' if pidx else ''}i : Nat}} (c : {E}.{par}.Ctx backend hashModel pe {pidx})
    (w : {E}.{ch}.Witness)'''
    a, b = wire_lemmas(esrc, E, ch, f'dctx_{D}_{lvl}', targs, tup)
    WL.extend(a); WN.extend(b)
    abbrevs.append(f'''noncomputable def dctx_{D}_{lvl} {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{pe : {E}.Params}} {{{pidx + ' ' if pidx else ''}i : Nat}} (c : {E}.{par}.Ctx backend hashModel pe {pidx})
    (w : {E}.{ch}.Witness) : {E}.{ch}.Ctx backend hashModel pe {pidx} i :=
  ⟨{tup}, w⟩''')
    steps.append((par, ch, f, g, N))
f, g, N, idx, rest = call(of, 'parallel_generatedRoot_100', f'parallel_parallel_generatedRoot_100_{LANE}')
tup, _ = bal('(' + rest)
tup = re.sub(r'\(parallel_generatedRoot_100\.(w_\d+_\d+) ctx\)', lambda m: f'({O}.parallel_generatedRoot_100.{m.group(1)} c)', tup)
targs = f'''{{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{po : {O}.Params}} {{i_0 i : Nat}} (c : {O}.parallel_generatedRoot_100.Ctx backend hashModel po i_0)
    (w : {O}.parallel_parallel_generatedRoot_100_{LANE}.Witness)'''
a, b = wire_lemmas(osrc, O, f'parallel_parallel_generatedRoot_100_{LANE}', f'octx_{LANE}', targs, tup)
WL.extend(a); WN.extend(b)
abbrevs.append(f'''noncomputable def octx_{LANE} {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{po : {O}.Params}} {{i_0 i : Nat}} (c : {O}.parallel_generatedRoot_100.Ctx backend hashModel po i_0)
    (w : {O}.parallel_parallel_generatedRoot_100_{LANE}.Witness) : {O}.parallel_parallel_generatedRoot_100_{LANE}.Ctx backend hashModel po i_0 i :=
  ⟨{tup}, w⟩''')
ostep = (f, g, N)
agree = open(P / f'proof/LHAgreeDec{D}.lean').read()
top = agree[agree.index(f'theorem agree_scope_{D}__parallel_parallel_generatedRoot_100_{LANE}'):]
stmt = top[:top.index(':= by\n')]
leaves = re.findall(r'\n    \((leaf\d+) : (.*?)\)(?=\n    \(leaf|\s*:\n)', stmt, re.S)
concl = stmt[stmt.rindex(') :\n') + 4:].strip()
cc = 'cS'
for l in range(1, NL + 1):
    cc = f'(dctx_{D}_{l} (i := {VARS[l - 1]}) {cc} w{l})'
c4 = cc
coc = f'(octx_{LANE} (i := {IDX}) cL wo)'
EVARS = ' '.join(['0'] + VARS)
wbind = ' '.join(f'(w{l} : {E}.{chain[l]}.Witness)' for l in range(1, NL + 1))
vbind = ' '.join(VARS)
bbind = ' '.join(f'(h{v} : {v} < {b})' for v, b in zip(VARS, BOUNDS))
ixhave = '\n'.join(f'  have ix{j + 1} : {a} = {b} := by omega' for j, (a, b) in enumerate(IX))
ixnames = ', '.join(f'ix{j + 1}' for j in range(len(IX)))
concl2 = concl.replace(' ce)', f' {c4})').replace(' co)', f' {coc})')
defs_e = ', '.join(f'dctx_{D}_{l}' for l in range(1, 5))
hyps_txt, hyp_names = [], []
if mode != 'proto':
    import lh_dechyps as dec_hyps
    e_, p_, o_ = dec_hyps.hyps(dec_hyps.residues(mode))
    hyps_txt, hyp_names = dec_hyps.hyp_text(e_, p_, o_)
he_names = [n for n in hyp_names if n.startswith('he_') or n.startswith('hq_')]
hp_names = [n for n in hyp_names if n.startswith('hp_')]
ARITH = ('((try simp (disch := omega) only [Int.fdiv_eq_ediv_of_nonneg, Int.fmod_eq_emod_of_nonneg, '
         'Int.ofNat_eq_natCast, Int.reduceDiv, Int.reduceMod]) <;> (try simp only [' + ixnames + ']) <;> omega)')
proofs = []
for name, text in leaves:
    vs = re.findall(r'∀ (\w+) : Nat, \1 < (\d+) →', text)
    intro = ('intro ' + ' '.join(f'{v} h{v}' for v, _ in vs) + '\n    ') if vs else ''
    if mode == 'proto':
        proofs.append(f'  · {intro}try simp only [{", ".join(WN)}]\n    trace_state\n    sorry')
    else:
        proofs.append(f"  · {intro}try simp only [{', '.join(WN)}]\n"
                      f'    all_goals (try simp only [{", ".join(he_names + ["Int.ofNat_eq_natCast"])}])\n'
                      + (f'    all_goals (try simp (disch := {ARITH}) only [{", ".join(hp_names)}])\n' if hp_names else '')
                      + f'    all_goals first | with_reducible rfl | {ARITH} | (exact congrArg (familyAtInt _) (by {ARITH}))')
out = f'''import LHAgreeDec{D}

/-! Generated by `generator/gen_lh_decstep.py`: decoder `scope_{D}`'s key agreement at the refreshing step's level. -/

set_option maxHeartbeats 8000000
set_option maxRecDepth 4000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

''' + '\n\n'.join(abbrevs) + '\n\n' + '\n\n'.join(WL) + f'''

theorem decagree_{D}_step {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{pe : {E}.Params}} {{po : {O}.Params}} {{x : Nat}}
    (cS : {E}.sequential_generatedRoot_79.Ctx backend hashModel pe 0) {{oS : _}}
    (hbS : {E}.sequential_generatedRoot_79.body backend hashModel pe 0 cS.inputs oS cS.witness)
    (cL : {O}.parallel_generatedRoot_100.Ctx backend hashModel po x) {{oL : _}}
    (hbL : {O}.parallel_generatedRoot_100.body backend hashModel po x cL.inputs oL cL.witness)
    {{L : MxxRuntime.RegularLayout {E}.modulus_0}}
    (hL : backend.regularLayout {E}.modulus_0 8 = some L) (hdc : 1 * L.digitCount = 25)
    (hx : x < 2) ({vbind} : Nat) {bbind}
    {wbind} {{oe : _}}
    (hbe : {E}.scope_{D}.body backend hashModel pe {EVARS} {c4}.inputs oe w{NL})
    (wo : {O}.parallel_parallel_generatedRoot_100_{LANE}.Witness) {{oo : _}}
    (hbo : {O}.parallel_parallel_generatedRoot_100_{LANE}.body backend hashModel po x ({IDX})
      {coc}.inputs oo wo)''' + ''.join('\n    ' + h for h in hyps_txt) + f''' :
    {concl2} := by
{ixhave}
  refine agree_scope_{D}__parallel_parallel_generatedRoot_100_{LANE} {c4} {coc} hbe hbo hL hdc
    {" ".join("?_" for _ in leaves)}
''' + '\n'.join(proofs) + '\n\nend LHProof\n'
(P / f'proof/LHDecStep{D}.lean').write_text(out)
print(len(leaves), 'leaves')
