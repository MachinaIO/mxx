"""Pass 1 of the decoder chain plumbing: probe the step-level form of nested-scope wires.

Usage: gen_lh_chainprobe.py <D> <chain lemma name> <chain file> <out module>
Writes proof/<out>.lean with one `example` per (nested scope, wire): `P (wire ctx)` simplified
by the nested scope's definitions and the decoder lift's wire lemmas, then `trace_state`.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lh_stmt  # noqa: E402

P = Path(__file__).resolve().parent.parent / 'worst-n8-labelhash'
D, NAME, FILE, OUT = sys.argv[1:5]
text = (P / 'proof' / FILE).read_text()
stmt = text[text.index(f'theorem {NAME} '):]
stmt = stmt[:stmt.index(':= by\n')]
bs, concl = lh_stmt.binders(stmt)
H = {lh_stmt.named(b)[0][0]: lh_stmt.named(b)[1] for _, b in bs}
sel = (P / 'proof' / 'LHRefSelGen.lean').read_text()
esrc = ''.join(p.read_text() for p in sorted((P / 'generated').glob('Stage_evaluate_*.lean')))


def defs(scope):
    return {m.group(1): m.group(2) for m in re.finditer(
        rf'def {re.escape(scope)}\.(w_\d+_\d+)  \(ctx : \S+\) : .* :=\n  (.*)\n', esrc)}


DEFS = {}


def closure(scope, wire):
    if scope not in DEFS:
        DEFS[scope] = defs(scope)
    seen, todo = [], [wire]
    while todo:
        w = todo.pop()
        if w in seen:
            continue
        seen.append(w)
        d = DEFS[scope].get(w, '')
        if d.startswith('ctx.'):
            continue
        todo += re.findall(rf'{re.escape(scope)}\.(w_\d+_\d+) ctx', d)
    return [f'Stage_evaluate.{scope}.{w}' for w in seen]


def deep_closure(scope, wire, ctxt):
    """Definitions to unfold for `scope.wire` in context text `ctxt`: the wire's own closure and,
    for every wire of an enclosing nested scope that appears in the context, its closure."""
    out = closure(scope, wire)
    for sc, w in re.findall(r'(scope_\d+)\.(w_\d+_\d+) \(⟨', ctxt):
        for d in closure(sc, w):
            if d not in out:
                out.append(d)
    # Wires the unfolded definitions read from enclosing scopes appear only after unfolding:
    # include every wire of the enclosing scopes named in the context.
    for sc in set(re.findall(r'⟩ : (scope_\d+)\.Ctx', ctxt)):
        if sc == scope:
            continue
        if sc not in DEFS:
            DEFS[sc] = defs(sc)
        for w in DEFS[sc]:
            d = f'Stage_evaluate.{sc}.{w}'
            if d not in out:
                out.append(d)
    return out


# Nested contexts as they appear in the statement: (⟨TUPLE, w⟩ : scope_Y.Ctx ... ).
def ctx_at(s, j):
    """The balanced `(⟨...⟩ : scope_Y.Ctx ...)` starting at s[j] == '(' and its scope."""
    d = 0
    for k in range(j, len(s)):
        d += s[k] == '('
        d -= s[k] == ')'
        if d == 0:
            t = s[j:k + 1]
            m = re.search(r'⟩ : (scope_\d+)\.Ctx backend hashModel params[^()]*\)$', t)
            return (t, m.group(1)) if m else (None, None)
    return None, None


probes = []
for m in re.finditer(r'(site_(\S+?)\.top |(scope_\d+)\.(w_\d+_\d+) )\(⟨', stmt):
    t, scope = ctx_at(stmt, m.end() - 2)
    if t is None:
        continue
    if m.group(2):
        hs = re.search(rf'theorem hsel_{m.group(2)} .*?:= by', sel, re.S).group(0)
        for w in re.findall(rf'{scope}\.(w_\d+_\d+) ctx', hs):
            probes.append((scope, w, t))
    elif m.group(3) == scope:
        probes.append((scope, m.group(4), t))
seen = set()
uniq = []
for p in probes:
    key = (p[0], p[1], re.sub(r'\s+', ' ', p[2]))
    if key not in seen:
        seen.add(key)
        uniq.append(p)
# Free variables of the nested contexts: the Hloop binders and nested binders.
hl = H.get('Hloop', '')
mh = re.match(r'∀ i, i < 7 → ∀ \(cur : (.*?)\) \(w : (scope_\d+)\.Witness\)', hl, re.S)
curT = mh.group(1) if mh else None
c4 = None
out = []
SCN = 'sequential_generatedRoot_79' if D == 'S79' else f'scope_{D}'
IDXS = ' '.join(re.search(rf'{SCN}\.Ctx backend hashModel params ((?:i_\d+ ?)+)', H['ctx']).group(1).split())


def wit_binders(t):
    ws = dict(re.findall(r", (w'?)⟩ : (scope_\d+)\.Ctx", t))
    return ' '.join(f'({n} : {sc}.Witness)' for n, sc in ws.items())


for k, (scope, w, ctxt) in enumerate(uniq):
    ex = f'''example {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}} {{params : Params}}
    {{{IDXS} : Nat}} (ctx : {SCN}.Ctx backend hashModel params {IDXS})
    (i : Nat) (cur cur' : {curT}) {wit_binders(ctxt)} (Pr : _ → Prop) :
    Pr ({scope}.{w} {ctxt}) := by
  simp only [{", ".join(deep_closure(scope, w, ctxt))}]
  trace_state
  sorry
'''
    out.append(ex)
src = f'''import LHDChainStep
import LHChainStep
import LHChainSampler
import LHRefSelGen

set_option maxHeartbeats 4000000
set_option autoImplicit true

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

''' + '\n'.join(out) + '\nend Stage_evaluate\n'
(P / 'proof' / f'{OUT}.lean').write_text(src)
print(len(uniq), 'probes')
for s, w, _ in uniq:
    print(' ', s, w)


def results(log):
    """Probe results in order: the simplified argument of `Pr`."""
    t = Path(log).read_text()
    gs = re.findall(r'⊢ Pr(.*?)(?=\n/home|\n\S|\Z)', t, re.S)
    return [re.sub(r'\s+', ' ', g).strip() for g in gs]
