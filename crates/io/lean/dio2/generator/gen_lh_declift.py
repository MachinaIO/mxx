#!/usr/bin/env python3
"""A decoder-level theorem lifted to the refreshing step (`<theorem>_step`).

Instantiates a theorem about decoder `scope_<D>`'s context (`ctx`/`ce`, optionally its
preprocessing lane's context `co`) at the step-level contexts of `LHDecStep<D>` (`dctx_<D>_<l>`,
`octx_<lane>`). Hypotheses that mention those contexts or the loop indices become leaves: a
prototype run (no residue log) simplifies each by the contexts' wire lemmas and traces it; with
the prototype's log, the residues become the lifted theorem's step/lane hypotheses and the
leaves are discharged by them or by index arithmetic.

Usage: gen_lh_declift.py [--level L] <D> <lane> <theorem> <source module> <out module> [<prototype log>]
(`--level L`: the theorem is about the context of the L-th scope of the decoder's chain, e.g. its
column scope, instead of the decoder's.)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lh_stmt  # noqa: E402
from lh_nest import P, call, chain_of, ef  # noqa: E402

LEVEL = None
if '--level' in sys.argv:
    k = sys.argv.index('--level')
    LEVEL = int(sys.argv[k + 1])
    del sys.argv[k:k + 2]
D, LANE, THM, SRC, OUT = sys.argv[1:6]
LOG = sys.argv[6] if len(sys.argv) > 6 else None
E, O = 'Stage_evaluate', 'Stage_obfuscate'
text = (P / 'proof' / f'{SRC}.lean').read_text()
stmt = text[text.index(f'theorem {THM} '):]
stmt = stmt[:stmt.index(':= by\n')]
bs, concl = lh_stmt.binders(stmt)
dec = (P / 'proof' / f'LHDecStep{D}.lean').read_text()
WN = re.findall(r'^theorem ((?:dctx|octx)_\S+) ', dec, re.M)
chain = chain_of(ef, f'scope_{D}', 'sequential_generatedRoot_79')
NL = len(chain) - 1
if NL == 4:
    VARS = ['jm', 'jk', 'jcol', 'jp']
    IDX = 'jm * 250 + jk * 125 + jcol * 5 + jp'
    Q = '((jm : Int) * 2 + jk) * 25 + jcol'
    IX = [(f'(({IDX} : Nat) : Int) / 5', Q), (f'(({IDX} : Nat) : Int) % 5', '(jp : Int)'),
          (f'({Q}) / 25', '(jm : Int) * 2 + jk'), (f'({Q}) % 25', '(jcol : Int)')]
else:
    VARS = ['jcol', 'jp']
    IDX = 'jcol * 5 + jp'
    IX = [(f'(({IDX} : Nat) : Int) / 5', '(jcol : Int)'), (f'(({IDX} : Nat) : Int) % 5', '(jp : Int)')]
BOUNDS = [call(ef, chain[l - 1], chain[l])[2] for l in range(1, len(chain))]
EVALS = ['0'] + VARS          # i_0 .. i_NL of the decoder context
LV = NL if LEVEL is None else LEVEL
C4 = 'cS'
for l in range(1, LV + 1):
    C4 = f'(dctx_{D}_{l} (i := {VARS[l - 1]}) {C4} w{l})'
EVALS_L = (['0'] + VARS)[:LV + 1]
COC = f'(octx_{LANE} (i := {IDX}) cL wo)'   # the lane of refreshing instance `xi`
CTX_NAMES = ('ctx', 'ce')


def mentions(t, names):
    return any(re.search(rf'\b{re.escape(n)}\b', t) for n in names)


uses_co = any(lh_stmt.named(b)[0][0] == 'co' for _, b in bs)
SPLIT = any(lh_stmt.named(b)[0][0] == 'e_0' for _, b in bs)
# The evaluation's index binders (`e_k` when the theorem also has the obfuscation's `i_0 i_1`).
IDXN = [f'e_{j}' for j in range(LV + 1)] if SPLIT else [f'i_{j}' for j in range(LV + 1)]
OIDX = ['i_0', 'i_1'] if SPLIT else []
dep = list(CTX_NAMES) + (['co'] if uses_co else []) + IDXN + OIDX
copied, leaves, args, named_args = [], [], [], []
for kind, b in bs:
    ns, ty = lh_stmt.named(b)
    n0 = ns[0]
    if n0 in ('backend', 'hashModel', 'params', 'pe', 'po', 'outputs', 'oe', 'oo') or n0 in IDXN or n0 in OIDX:
        continue
    if n0 in CTX_NAMES or n0 == 'co':
        if kind == '(':
            args.append(C4 if n0 in CTX_NAMES else COC)
        continue
    if re.fullmatch(r'(hbody|hbe)', n0):
        args.append('hbe')
        continue
    if n0 == 'hbo':
        args.append('hbo')
        continue
    if kind == '{':
        if n0 != 'sctx':
            copied.append('{' + b + '}')
            named_args.extend(f'({n} := {n})' for n in ns)
        else:
            named_args.append('(sctx := cS)')
        continue
    if mentions(ty, dep):
        for n in ns:
            leaves.append((n, ty))
            args.append('?_')
    else:
        copied.append('(' + b + ')')
        args += ns


def at_step(t):
    t = re.sub(r'\bsctx\b', 'cS', t)
    t = re.sub(r'\b(ctx|ce)\b', C4, t)
    if uses_co:
        t = re.sub(r'\bco\b', COC, t)
    for j, v in enumerate(EVALS_L):
        t = re.sub(rf'\b{IDXN[j]}\b', f'({v})', t)
    if SPLIT:
        t = re.sub(r'\bi_0\b', '(xi)', t)
        t = re.sub(r'\bi_1\b', f'({IDX})', t)
    return t


esrc = ''.join(q.read_text() for q in sorted((P / 'generated').glob('Stage_evaluate_*.lean')))
CSC = chain[LV]
DDEFS = {m.group(1): m.group(2) for m in re.finditer(
    rf'def {re.escape(CSC)}\.(w_\d+_\d+)  \(ctx : \S+\) : .* :=\n  (.*)\n', esrc)}


def dclosure(ws):
    seen, todo = [], list(ws)
    while todo:
        w = todo.pop()
        if w in seen or w not in DDEFS:
            continue
        seen.append(w)
        d = DDEFS[w]
        if d.startswith('ctx.'):
            continue
        todo += re.findall(rf'{re.escape(CSC)}\.(w_\d+_\d+) ctx', d)
    return [f'{E}.{CSC}.{w}' for w in seen if not DDEFS[w].startswith('ctx.')]


UNF = dclosure(w for _, ty in leaves for w in re.findall(rf'{re.escape(CSC)}\.(w_\d+_\d+) (?:ctx|ce)\b', ty))
osrc = ''.join(q.read_text() for q in sorted((P / 'generated').glob('Stage_obfuscate_*.lean')))
if uses_co:
    for m in re.finditer(rf'def parallel_parallel_generatedRoot_100_{LANE}\.(w_\d+_\d+)  \(ctx : \S+\) : Int :=\n  (.*)\n', osrc):
        if not m.group(2).startswith('ctx.'):
            UNF.append(f'{O}.parallel_parallel_generatedRoot_100_{LANE}.{m.group(1)}')
# Index arithmetic of the enclosing scopes (component and column indices read by the context).
for sc in chain[1:LV]:
    for m in re.finditer(rf'def {re.escape(sc)}\.(w_\d+_\d+)  \(ctx : \S+\) : Int :=\n  (.*)\n', esrc):
        if not m.group(2).startswith('ctx.'):
            UNF.append(f'{E}.{sc}.{m.group(1)}')
ARITH = ('((try simp (disch := omega) only [Int.fdiv_eq_ediv_of_nonneg, Int.fmod_eq_emod_of_nonneg, '
         'Int.ofNat_eq_natCast, Int.reduceDiv, Int.reduceMod]) <;> (try simp only [' +
         ', '.join(f'ix{j + 1}' for j in range(len(IX))) + ']) <;> omega)')
LISTEQ = ("((simp only [List.cons.injEq, MxxRuntime.HashTagComponent.integer.injEq, "
          "MxxRuntime.HashTagComponent.u64Le.injEq, true_and, and_true]) <;> (repeat' apply And.intro) <;> "
          f"first | {ARITH} | (congr 1 <;> {ARITH}))")
def leafnames_out(t):
    """A leaf hypothesis named in the conclusion (a bound proof of a `Fin`) becomes `by omega`."""
    for n, _ in leaves:
        t = re.sub(rf'(?<![\w.]){re.escape(n)}(?![\w.])', '(by omega)', t)
    return t


res_hyps, leaf_tac = [], []
if LOG:
    t = Path(LOG).read_text()
    got = {j: None for j in range(len(leaves))}
    seen = {}
    for mm in re.finditer(r'_LEAF_(\d+) : True\n(?:[^\n]*\n)*?⊢ ([^\n]*(?:\n[ \t][^\n]*)*)', t):
        j = int(mm.group(1))
        seen[j] = seen.get(j, 0) + 1
        if seen[j] >= 2:     # Last trace is after the wire lemmas, even with error contexts.
            got[j] = re.sub(r'\s+', ' ', mm.group(2)).strip().replace(', ⋯⟩', ', by omega⟩')
            # Pretty-printed bounded quantifiers omit a type which cannot always
            # be inferred after parsing the residue (Nat casts may become Int).
            for var, ty in re.findall(r'∀ (\w+) : (\w+),', leaves[j][1]):
                got[j] = re.sub(rf'∀ {var} < ([^,]+),',
                                rf'∀ {var} : {ty}, {var} < \1 →', got[j])
    present = set(seen)
    assert len(got) == len(leaves), (len(got), len(leaves))
    names = {}
    for j, (n, _) in enumerate(leaves):
        g = got[j]
        if g is None:
            leaf_tac.append(None)
            continue
        words = set(re.findall(r'[A-Za-z_][A-Za-z_0-9.]*', g)) - {
            'jm', 'jk', 'jcol', 'jp', 'x', 'xi', 'Int.ofNat', 'Int.fdiv', 'Int.fmod', 'fdiv', 'fmod', 'Nat', 'Int',
            'HashTagComponent.integer', 'HashTagComponent.u64Le', 'HashTagComponent.bytes', 'MxxIR.selectInt',
            'Nat.cast', 'IntCast.intCast', 'NatCast.natCast'}
        if not words:
            leaf_tac.append('ARITH')
            continue
        if g in names:
            leaf_tac.append(names[g])
            continue
        hn = f'hs_{n}'
        names[g] = hn
        res_hyps.append(f'({hn} : {g})')
        leaf_tac.append(hn)
binders = (['{backend : MxxRuntime.BackendContext}', '{hashModel : MxxRuntime.HashModel}',
            f'{{pe : {E}.Params}}'] + ([f'{{po : {O}.Params}}', '{xi : Nat}'] if uses_co else []) +
           [f'(cS : {E}.sequential_generatedRoot_79.Ctx backend hashModel pe 0)'] +
           ([f'(cL : {O}.parallel_generatedRoot_100.Ctx backend hashModel po xi)'] if uses_co else []) +
           (['(hxi : xi < 2)'] if uses_co else []) +
           [f'({" ".join(VARS)} : Nat)'] + [f'(hb_{v} : {v} < {b})' for v, b in zip(VARS, BOUNDS)] +
           [f'(w{l} : {E}.{chain[l]}.Witness)' for l in range(1, LV + 1)] +
           ['{oe : _}', f'(hbe : {E}.{chain[LV]}.body backend hashModel pe {" ".join(EVALS_L)} {C4}.inputs oe w{LV})'] +
           ([f'(wo : {O}.parallel_parallel_generatedRoot_100_{LANE}.Witness)', '{oo : _}',
             f'(hbo : {O}.parallel_parallel_generatedRoot_100_{LANE}.body backend hashModel po xi ({IDX}) '
             f'{COC}.inputs oo wo)'] if uses_co else []) +
           [at_step(c) for c in copied] + res_hyps)
proofs = []
for j, (n, ty) in enumerate(leaves):
    if LOG and j not in present:
        continue
    if LOG:
        tac = '' if not leaf_tac[j] else (f'\n    all_goals first | {ARITH} | {LISTEQ}' if leaf_tac[j] == 'ARITH' else
                                          f'\n    all_goals first | exact {leaf_tac[j]} | {ARITH}')
        proofs.append(f'  · try simp only [{", ".join(UNF + WN)}]{tac}')
    else:
        proofs.append(f'  · have _LEAF_{j} : True := trivial\n    trace_state\n    try simp only [{", ".join(UNF + WN)}]\n'
                      f'    all_goals trace_state\n    all_goals sorry')
ixhave = '\n'.join(f'  have ix{j + 1} : {a} = {b} := by omega' for j, (a, b) in enumerate(IX))
out = f'''import LHDecStep{D}
import {SRC}

/-! Generated by `generator/gen_lh_declift.py`: `{THM}` at the refreshing step. -/

set_option maxHeartbeats 8000000
set_option maxRecDepth 4000
set_option autoImplicit false
set_option linter.unusedVariables false
{"" if LOG else "set_option pp.analyze true" + chr(10) + "set_option pp.funBinderTypes true"}

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
{chr(10).join(sorted(set(re.findall(r'^open .*$', text, re.M))))}
{"open GenDecode" if "TermOf" in stmt else ""}

theorem {THM}_step {chr(10).join("    " + b for b in binders).lstrip()} :
    {leafnames_out(at_step(concl))} := by
{ixhave}
{"  have hx2 : (x : Nat) < 2 := x.isLt" if any(re.match(r"\(x : Fin 2\)", c) for c in copied) else ""}
  refine {THM} {" ".join(named_args)} {" ".join(args)}
''' + '\n'.join(proofs) + '\n\nend Stage_evaluate\n'
(P / 'proof' / f'{OUT}.lean').write_text(out)
print(len(leaves), 'leaves;', len(res_hyps), 'hypotheses')
