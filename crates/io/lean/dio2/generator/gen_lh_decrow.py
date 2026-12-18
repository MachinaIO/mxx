#!/usr/bin/env python3
"""A refresh decoder's component row at the refreshing step (`decrow_<D>`).

`comp_column_<comp>` (LHPartSum) gives column `j` of the component scope's row as column `j`'s
CRT sum, which `deccol_<D>` evaluates. Hypotheses of `deccol_<D>` that depend on the column (its
index, the column scope's witness or body) are quantified over the column.

With --vary-lane, consume LHDecColVary<D> and emit decrow_<D>_vary in
LHDecRowVary<D>. Obfuscation witnesses may vary independently by column and
prime; all lane-dependent premises remain quantified over those calls.

Usage: gen_lh_decrow.py <D> [--vary-lane]
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lh_stmt  # noqa: E402
from lh_nest import P, chain_of, ef  # noqa: E402

D = sys.argv[1]
VARY = '--vary-lane' in sys.argv[2:]
OUT = f'LHDecRowVary{D}' if VARY else f'LHDecRow{D}'
COLFILE = f'LHDecColVary{D}' if VARY else f'LHDecCol{D}'
COLNAME = f'deccol_{D}_vary' if VARY else f'deccol_{D}'
ROWNAME = f'decrow_{D}_vary' if VARY else f'decrow_{D}'
t = (P / 'proof' / f'{COLFILE}.lean').read_text()
i = t.index(f'theorem {COLNAME} ')
st = t[i:t.index(':= by\n', i)]
bs, concl = lh_stmt.binders(st)
chain = chain_of(ef, f'scope_{D}', 'sequential_generatedRoot_79')
COMP, COL = chain[2], chain[3]
C2 = f'(dctx_{D}_2 (i := jk) (dctx_{D}_1 (i := jm) cS w1) w2)'
C3 = f'(dctx_{D}_3 (i := jcol) {C2} w3)'
PDEP = ['jcol', 'hb_jcol', 'w3', 'o3', 'hb3']
ps = (P / 'proof' / 'LHPartSum.lean').read_text()
cc = ps[ps.index(f'theorem comp_column_{COMP[6:]} '):]
cc = cc[:cc.index(':= by')]
ROWW = re.search(rf'{COMP}\.(w_\d+_\d+) ctx 0 j =', cc).group(1)
OUTW3 = re.search(rf'ctx 0 j = {COL}\.(w_\d+_\d+) c 0 0', cc).group(1)


def mentions(ty, names):
    return any(re.search(rf'(?<![\w.]){re.escape(n)}(?![\w.])', ty) for n in names)


QB = f'(jcol : Nat) (hb_jcol : jcol < 25) (w3 : Stage_evaluate.{COL}.Witness) {{o3 : _}} ' \
     f'(hb3 : Stage_evaluate.{COL}.body backend hashModel pe 0 jm jk jcol {C3}.inputs o3 w3)'
binders, quant = [], {}
for kind, b in bs:
    ns, ty = lh_stmt.named(b)
    if ns[0] in PDEP or 'jcol' in ns:
        if 'jcol' in ns:
            rest = [n for n in ns if n != 'jcol']
            if rest:
                binders.append(f'({" ".join(rest)} : Nat)')
        continue
    o, c = ('{', '}') if kind == '{' else ('(', ')')
    if kind == '(' and mentions(ty, PDEP):
        binders.append(f'({ns[0]} : ∀ {QB}, {ty})')
        quant[ns[0]] = True
    else:
        binders.append(f'{o}{" ".join(ns)} : {ty}{c}')
# deccol's hb3 is its last explicit binder (after the theorem's binders)
m = re.search(r'\{o3 : _\} \(hb3 : (.*)\) :\s*$', st[:st.rindex(':=')] if ':=' in st else st, re.S)
VAL = concl[concl.index(' = ') + 3:].strip()
call = []
for kind, b in bs:
    ns, ty = lh_stmt.named(b)
    if kind != '(':
        continue
    for n in ns:
        call.append({'jcol': '(j : Nat)', 'hb_jcol': 'j.isLt', 'w3': 'cw', 'hb3': 'hb'}.get(n, n) if not quant.get(n)
                    else f'({n} j j.isLt cw hb)')
VALj = re.sub(r'(?<![\w.])jcol(?![\w.])', '(j : Nat)', VAL).replace('hb_jcol', 'j.isLt')
# the destination key in root key form
dk = (P / 'proof' / 'LHDecKey.lean').read_text()
dks = dk[dk.index(f'theorem deckey_{D} '):]
dks = dks[:dks.index(':= by')]
DEST, SEL = re.search(r'rowOf \(Stage_evaluate\.\S+\.(w_\d+_\d+) ctx\) a', dks).group(1), \
    re.search(r'\(hsel : Stage_evaluate\.\S+\.(w_\d+_\d+) ctx =', dks).group(1)
KEYE = re.search(r'RefreshTopProof\.Gen\.colOf \((rootKey hashModel .*) a k\)\s*⟨', dks, re.S).group(1)
dec = (P / 'proof' / f'LHDecStep{D}.lean').read_text()
WN3 = re.findall(rf'^theorem (dctx_{D}_3_\S+) ', dec, re.M)
proj = {}
for m in re.finditer(rf'^theorem dctx_{D}_3_(w_\d+_\d+) .*?:\n    Stage_evaluate\.{COL}\.\1 \(dctx_{D}_3 \(i := i\) c w\) = (.*?) := rfl', dec, re.M | re.S):
    proj[m.group(1)] = m.group(2).replace(' c)', f' {C2})')


esrc0 = ''.join(q.read_text() for q in sorted((P / 'generated').glob('Stage_evaluate_*.lean')))
CDEFS = {m.group(1): m.group(2) for m in re.finditer(
    rf'def {re.escape(COL)}\.(w_\d+_\d+)  \(ctx : \S+\) : .* :=\n  (.*)\n', esrc0)}


def col_wire(w):
    if w in proj:
        return proj[w]
    d = CDEFS.get(w, '')
    if d and not d.startswith('ctx.'):
        d = re.sub(rf'\({re.escape(COL)}\.(w_\d+_\d+) ctx\)', lambda m: col_wire(m.group(1)), d)
        return f'({d})'
    raise KeyError(w)


def at_c2(t):
    t = re.sub(rf'\(Stage_evaluate\.{COL}\.(w_\d+_\d+) ctx\)', lambda m: col_wire(m.group(1)), t)
    t = re.sub(r'\bi_0\b', '0', t)
    t = re.sub(r'\bi_1\b', 'jm', t)
    t = re.sub(r'\bi_2\b', 'jk', t)
    return re.sub(r'\bi_3\b', '(j : Nat)', t)


KEY = at_c2(KEYE)
C3j = f'(dctx_{D}_3 (i := (j : Nat)) {C2} cw)'
def bal_end(t, j):
    d = 0
    for k in range(j, len(t)):
        d += t[k] == '('
        d -= t[k] == ')'
        if d == 0:
            return k + 1


while True:
    m = re.search(rf'MxxExponentLut\.rowOf \((?:Stage_evaluate\.)?{COL}\.{DEST} ', VALj)
    if not m:
        break
    e = bal_end(VALj, m.start() + len('MxxExponentLut.rowOf '))
    a = re.match(r' (\d)', VALj[e:]).group(1)
    VALj = VALj[:m.start()] + f'RefreshTopProof.Gen.colOf ({KEY} {a} ⟨jk, hb_jk⟩) ⟨j, j.isLt⟩' + VALj[e + 2:]
assert 'w3' not in VALj, VALj[:600]
esrc = ''.join(q.read_text() for q in sorted((P / 'generated').glob('Stage_evaluate_*.lean')))
UNFI = []
for sc in (COMP, COL):
    for m in re.finditer(rf'def {re.escape(sc)}\.(w_\d+_\d+)  \(ctx : \S+\) : Int :=\n  (.*)\n', esrc):
        if not m.group(2).startswith('ctx.'):
            UNFI.append(f'Stage_evaluate.{sc}.{m.group(1)}')
WN12 = re.findall(rf'^theorem (dctx_{D}_[12]_\S+) ', dec, re.M)
out = f"""import {COLFILE}
import LHDecKey

/-! Generated by `generator/gen_lh_decrow.py`: decoder `scope_{D}`'s component row at the refreshing
step. -/

set_option maxHeartbeats 8000000
set_option maxRecDepth 200000
set_option autoImplicit false
set_option linter.unusedVariables false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh RefreshTopProof GenDecode

theorem {ROWNAME} {chr(10).join('    ' + b for b in binders).lstrip()}
    {{o2 : _}} (hb2 : {COMP}.body backend hashModel pe 0 jm jk {C2}.inputs o2 w2) (j : Fin 25) :
    {COMP}.{ROWW} {C2} 0 j = ({VALj} : ExactMatrix modulus_0 8 1 1) 0 0 := by
  obtain ⟨c, o, hc, hb, he⟩ := comp_column_{COMP[6:]} {C2} hb2 j
  obtain ⟨ci, cw⟩ := c
  simp only at hc
  subst hc
  rw [he]
  have h := {COLNAME} {' '.join(call)}
  have hsel : Stage_evaluate.{COL}.{SEL} {C3j} = (((⟨jk, hb_jk⟩ : Fin 2) : Nat) : Int) := by
    simp only [{", ".join(UNFI + WN3 + WN12)}]
    simp (disch := omega) only [Int.fdiv_eq_ediv_of_nonneg, Int.fmod_eq_emod_of_nonneg, Int.ofNat_eq_natCast,
      Int.reduceDiv, Int.reduceMod, Fin.val_mk]
    omega
  have hk := deckey_{D} {C3j} hb hsel j.isLt
  change Stage_evaluate.{COL}.{OUTW3} {C3j} 0 0 = _
  rw [h, hk 0, hk 1]
  rfl

end Stage_evaluate
"""
(P / 'proof' / f'{OUT}.lean').write_text(out)
print(len(binders), 'binders')
