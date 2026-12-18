#!/usr/bin/env python3
"""Lift a nested scope's input wires to its parent's wires.

For every child scope named, find the parent constraint that runs it (a parallel loop
`∀ i : Fin N, C … i (tuple) …` or a sequential loop `IterRuns (fun i current next ↦ C … i
(tuple) next) …`) and emit

  theorem <C>_in (pctx : P.Ctx …) (i) (c : C.Ctx … i) [(cur : T)] (hc : c.inputs = tuple') :
    C.w_a_0 c = … ∧ …

where `tuple'` is the parent's tuple with its wires read from `pctx` (and the loop carry as
`cur`), and the conjunction equates each input wire of `C` the parent passes from its own wires
(or the carry) with that component. Only the wires listed (`C:w_a,w_b`) are emitted, or all.

Usage: gen_lh_inputs.py <package dir> <stage> <out module> <child[:w_a,w_b,...]>...
"""
import re
import sys
from pathlib import Path


def balanced(text, start):
    """The parenthesized group starting at `text[start] == '('`, and the index after it."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == '(':
            depth += 1
        elif text[k] == ')':
            depth -= 1
            if depth == 0:
                return text[start:k + 1], k + 1
    raise ValueError('unbalanced')


def components(tuple_text):
    """The components of a right-nested tuple `(a, (b, (c, ())))`."""
    out = []
    t = tuple_text.strip()
    while t != '()':
        assert t.startswith('(') and t.endswith(')'), t[:80]
        inner = t[1:-1]
        depth = 0
        for k, ch in enumerate(inner):
            if ch in '([':
                depth += 1
            elif ch in ')]':
                depth -= 1
            elif ch == ',' and depth == 0:
                out.append(inner[:k].strip())
                t = inner[k + 1:].strip()
                break
        else:
            raise ValueError(t[:80])
    return out


def main():
    package, stage, out_name, *children = sys.argv[1:]
    gen = Path(package) / 'generated'
    parts = ''.join(p.read_text() for p in sorted(gen.glob(f'Stage_{stage}_Part_*.lean')))
    facts = ''.join(p.read_text() for p in sorted(gen.glob(f'Stage_{stage}_Facts_Part_*.lean')))
    lemmas = []
    for spec in children:
        child, _, wanted = spec.partition(':')
        wanted = set(wanted.split(',')) if wanted else None
        # The parent constraint running the child.
        m = re.search(rf'^abbrev (\S+)\.constraints_\d+ [^\n]*\n(?:  [^\n]*\n)*?  [^\n]*\b{re.escape(child)} backend hashModel params ',
                      parts, re.M)
        parent = m.group(1)
        call = parts.index(f'{child} backend hashModel params ', m.start())
        line_start = parts.rindex('\n', 0, call) + 1
        line = parts[line_start:parts.index('\n', call)]
        sequential = 'MxxIR.IterRuns' in line
        after = line[line.index(f'{child} backend hashModel params ') + len(f'{child} backend hashModel params '):]
        idx_args = after[:after.index('(')].split()
        tup, _ = balanced(after, after.index('('))
        comps = components(tup)
        pidx = idx_args[:-1]
        ivar = idx_args[-1]
        # Parent wires read from the parent's context; the carry is `cur`.
        def lift(expr):
            expr = re.sub(r'\bw_(\d+)_(\d+)\b', rf'({parent}.w_\1_\2 pctx)', expr)
            return re.sub(r'\bcurrent\b', 'cur', expr)
        comps = [lift(c) for c in comps]
        carry = ''
        if sequential:
            ty = re.search(r'\(current next : (.*?)\) =>', line).group(1)
            # Expand the generated files' local notations (`mxxMat2`, ...).
            notations = dict(re.findall(r'^local notation "(mxx\w+)" => (.*)$', parts, re.M))
            ty = re.sub(r'\bmxx\w+\b', lambda mm: f'({notations[mm.group(0)]})' if mm.group(0) in notations else mm.group(0), ty)
            carry = f'\n    (cur : {ty})'
            ibind = '{i : Nat}'
        else:
            n = re.search(r'∀ i : Fin (\S+),', line).group(1)
            ibind = f'(i : Fin {n})'
        # The child's input wires and their tuple positions.
        accessors = re.findall(rf'^(?:noncomputable )?def {re.escape(child)}\.(w_\d+_\d+)  \(ctx : \S+\) : .* :=\n  ctx\.inputs((?:\.2)*)\.1$',
                               parts + facts, re.M)
        conj = []
        names = []
        for wire, proj in accessors:
            k = proj.count('.2')
            if wanted is not None and wire not in wanted:
                continue
            conj.append(f'{child}.{wire} c = {comps[k]}')
            names.append(f'{child}.{wire}')
        pctx_args = ' '.join(pidx)
        binders = ' '.join(f'{{{v} : Nat}}' for v in pidx if re.fullmatch(r'i_\d+', v))
        stmt = (f'theorem {child}_in {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}\n'
                f'    {{params : Params}} {binders}\n'
                f'    (pctx : {parent}.Ctx backend hashModel params {pctx_args}) {ibind}\n'
                f'    (c : {child}.Ctx backend hashModel params {pctx_args} {"i" if sequential else "i"}){carry}\n'
                f'    (hc : c.inputs = {"(" + ", (".join(comps) + ", ()" + ")" * len(comps)}) :\n'
                f'    ' + ' ∧\n      '.join(conj) + ' := by\n'
                f'  simp only [{", ".join(names)}, hc, and_self]\n')
        stmt = stmt.replace(f'{parent}.Ctx backend hashModel params  ', f'{parent}.Ctx backend hashModel params ')
        lemmas.append(stmt)
    header = f'''import Stage_{stage}_Facts

/-! Input wires of nested scopes as their parents' wires (generated by `gen_lh_inputs.py`). -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_{stage}

'''
    (Path(package) / 'proof' / f'{out_name}.lean').write_text(header + '\n'.join(lemmas) + f'\nend Stage_{stage}\n')
    print(f'{len(lemmas)} lemmas')


if __name__ == '__main__':
    main()
