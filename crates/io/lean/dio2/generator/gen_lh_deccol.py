#!/usr/bin/env python3
"""A refresh decoder's column at the refreshing step: its CRT sum (`deccol_<D>`).

`col_value_<D>` (LHPartSum) gives the column scope's output as `v` when every prime's decoder
output is a CRT term of `v`; each prime's term is `decprime_<D>` at that prime. Hypotheses of
`decprime_<D>` that depend on the prime (its index, the prime decoder's witness or body) are
quantified over the prime; `hv` states that every prime's term is of the same `v`.

With --vary-lane, emit deccol_<D>_vary in LHDecColVary<D>. Each prime may use
its own obfuscation-lane witness and output, extracted from the obfuscation
lane's body. Lane-dependent hypotheses are quantified over that witness and body.
The original fixed-witness theorem is preserved without this flag.

Usage: gen_lh_deccol.py <D> [--vary-lane]
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lh_stmt  # noqa: E402
from lh_nest import P, chain_of, ef, of, call  # noqa: E402

D = sys.argv[1]
VARY = '--vary-lane' in sys.argv[2:]
OUT = f'LHDecColVary{D}' if VARY else f'LHDecCol{D}'
NAME = f'deccol_{D}_vary' if VARY else f'deccol_{D}'
t = (P / 'proof' / f'LHDecPrime{D}.lean').read_text()
i = t.index(f'theorem decprime_{D} ')
st = t[i:t.index(':= by\n', i)]
bs, concl = lh_stmt.binders(st)
chain = chain_of(ef, f'scope_{D}', 'sequential_generatedRoot_79')
NL = len(chain) - 1
VARS = ['jm', 'jk', 'jcol', 'jp'][4 - NL:]
LV = NL - 1
CSC = chain[LV]
C3 = 'cS'
for l in range(1, LV + 1):
    C3 = f'(dctx_{D}_{l} (i := {VARS[l - 1]}) {C3} w{l})'
CE_RE = re.escape(f'(dctx_{D}_{NL} (i := jp) {C3} w{NL})')
PDEP = ['jp', 'hb_jp', f'w{NL}', 'oe', 'hbe']


def mentions(ty, names):
    return any(re.search(rf'(?<![\w.]){re.escape(n)}(?![\w.])', ty) for n in names)


# The prime binders (quantified per prime): jp, its bound, the witness and the body.
QB = f'(jp : Nat) (hb_jp : jp < 5) (w{NL} : Stage_evaluate.scope_{D}.Witness) {{oe : _}} ' \
     f'(hbe : Stage_evaluate.scope_{D}.body backend hashModel pe {" ".join(["0"] + VARS)} ' \
     f'(dctx_{D}_{NL} (i := jp) {C3} w{NL}).inputs oe w{NL})'
if VARY:
    types = {n: ty for _, b in bs for ns, ty in [lh_stmt.named(b)] for n in ns}
    lane_type = types['hbo']
    lane_witness = types['wo']
    QB += f' (wo : {lane_witness}) {{oo : _}} (hbo : {lane_type})'
    PDEP += ['wo', 'oo', 'hbo']
binders, args_named = [], []
for kind, b in bs:
    ns, ty = lh_stmt.named(b)
    if VARY and ns[0] in ('oe3', 'hbe3'):
        continue
    if ns[0] in PDEP or (len(ns) > 1 and 'jp' in ns):
        if ns == VARS:
            binders.append(f'({" ".join(VARS[:-1])} : Nat)')
        continue
    o, c = ('{', '}') if kind == '{' else ('(', ')')
    if kind == '(' and mentions(ty, PDEP):
        binders.append(f'({ns[0]} : ∀ {QB}, {ty})')
        args_named.append((ns[0], True))
    else:
        binders.append(f'{o}{" ".join(ns)} : {ty}{c}')
        if kind == '(':
            args_named.append((ns[0], False))
def balanced(t, j):
    d = 0
    for k in range(j, len(t)):
        d += t[k] == '('
        d -= t[k] == ')'
        if d == 0:
            return k + 1


j0 = concl.index('(scope_')
VAL = concl[balanced(concl, j0):].strip()
vt = (P / 'proof' / f'LHDecVal{D}.lean').read_text()
vst = vt[vt.index(f'theorem decval_{D} '):]
vst = vst[:vst.index(':= by\n')]
vbs, vconcl = lh_stmt.binders(vst)
V = vconcl[vconcl.index(VAL) + len(VAL):].strip()
assert V.startswith('= ')
V = V[2:]
VARGS = []
for kind, b in vbs:
    ns, ty = lh_stmt.named(b)
    if kind == '{':
        VARGS += [f'({n} := {n})' for n in ns if n not in ('backend', 'hashModel', 'pe', 'po', 'oe', 'oo')]
        continue
    if kind != '(':
        continue
    for n in ns:
        VARGS.append({'jp': 'i', 'hb_jp': 'i.isLt', f'w{NL}': 'cw', 'hbe': 'hb'}.get(n, n))
call_args = []
for kind, b in bs:
    ns, ty = lh_stmt.named(b)
    if kind != '(':
        continue
    for n in ns:
        if n in ('jm', 'jk', 'jcol') or n in VARS[:-1]:
            call_args.append(n)
        elif n == 'jp':
            call_args.append('i')
        elif n == 'hb_jp':
            call_args.append('i.isLt')
        elif n == f'w{NL}':
            call_args.append('cw')
        elif n == 'hbe':
            call_args.append('hb')
        elif VARY and n == 'hbe3':
            call_args.append('hb3')
        elif dict(args_named).get(n):
            call_args.append(f'({n} i i.isLt cw hb' + (' wo hbo)' if VARY else ')'))
        else:
            call_args.append(n)
ps = (P / 'proof' / 'LHPartSum.lean').read_text()
cv = ps[ps.index(f'theorem col_value_{D} '):]
cv = cv[:cv.index(':= by')]
OUTW = re.search(r'(\S+\.w_\d+_\d+) ctx = v\s*$', cv).group(1).split('.')[-1]
CHOOSE = ''
if VARY:
    obf_scope = re.search(r'Stage_obfuscate\.(\S+)\.Witness', lane_witness).group(1)
    field, group, count, _, _ = call(of, 'parallel_generatedRoot_100', obf_scope)
    index = re.search(r'body backend hashModel po \(x : Nat\) \((.*?)\) \(octx_', lane_type).group(1)
    index = re.sub(r'\bjp\b', '(i : Nat)', index)
    CHOOSE = f"""  have hidx : {index} < {count} := by omega
  obtain ⟨wo, hbo⟩ := (Stage_obfuscate.parallel_generatedRoot_100.facts cL hbL).c{group}.{field}
    ⟨{index}, hidx⟩
"""
out = f"""import LHDecVal{D}
import LHPartSum

/-! Generated by `generator/gen_lh_deccol.py`: decoder `scope_{D}`'s column (CRT sum over the primes)
at the refreshing step. -/

set_option maxHeartbeats 8000000
set_option maxRecDepth 200000
set_option autoImplicit false
set_option linter.unusedVariables false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh RefreshTopProof GenDecode

theorem {NAME} {chr(10).join('    ' + b for b in binders).lstrip()}
    {{o3 : _}} (hb3 : {CSC}.body backend hashModel pe {" ".join(["0"] + VARS[:-1])} {C3}.inputs o3 w{LV}) :
    {CSC}.{OUTW} {C3} = {V} := by
  refine col_value_{D} {C3} hb3 (fun i c o hc hb ↦ ?_)
  obtain ⟨ci, cw⟩ := c
  simp only at hc
  subst hc
{CHOOSE}  have h := decprime_{D} {' '.join(call_args)}
  rw [decval_{D} {' '.join(VARGS)}] at h
  exact h

end Stage_evaluate
"""
(P / 'proof' / f'{OUT}.lean').write_text(out)
print(len(binders), 'binders')
