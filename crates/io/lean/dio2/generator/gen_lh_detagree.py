#!/usr/bin/env python3
"""Agreement of deterministically computed matrices between an evaluation and an obfuscation scope.

For paired wires `(e, o)` (an evaluation wire of scope `E` and an obfuscation wire of scope `O`)
computed by the same chain of deterministic operations (gadget constants, decompositions,
rebases, reductions, slices, concatenations, family reads, hash samples and let-bound matrix
arithmetic), this writes one theorem

  theorem detagree_<E>__<O> (ce) (co) (hbe) (hbo) (leaf_k : <input-level equalities>) :
    E.w_e ce = O.w_o co ∧ …

proved by unfolding both chains in lockstep: a pair of witness wires produced by the same
primitive agrees by the primitive's uniqueness lemma once its arguments agree; a pair of let-bound
applications of the same function agrees by congruence. Anything else is a leaf (an equality of
the two stages' inputs or index terms), discharged where the scopes are instantiated.

Usage: gen_lh_detagree.py <package> <module> <E> <O> <binders E> <binders O> e:o...
  binders: comma-separated index binder names for each scope's context (e.g. e_0,e_1,e_2,e_3,e_4)
"""
import re
import sys
from pathlib import Path

import lh_terms as T

UNIQUE = {
    'gadgetMatrixRuns': 'MxxExponentLut.gadgetMatrixRuns_unique',
    'gadgetDecomposeRuns': 'MxxExponentLut.gadgetDecomposeRuns_unique',
    'centeredRebaseRuns': 'MxxExponentLut.centeredRebaseRuns_unique',
    'modulusReduceRuns': 'MxxExponentLut.modulusReduceRuns_unique',
    'compactCenteredRebaseRuns': 'MxxExponentLut.compactCenteredRebaseRuns_unique',
    'sliceMatrix': 'MxxExponentLut.sliceMatrix_unique',
    'concatRows': 'MxxExponentLut.concatRows_unique',
    'concatColumns': 'MxxExponentLut.concatColumns_unique',
    'familyGetDynamic': 'MxxExponentLut.familyGetDynamic_unique',
    'hashSample': 'RefreshTopProof.Gen.hashSample_unique',
    'select': 'LHProof.select_unique',
}


class Stage:
    def __init__(self, pkg, stage, scope, ctx, binders):
        self.ns = 'Stage_' + stage
        self.scope, self.ctx = scope, ctx
        gen = pkg / 'generated'
        # Each generated file has its own local notations: expand them per file.
        texts = []
        for path in sorted(gen.glob(f'{self.ns}_Part_*.lean')) + sorted(gen.glob(f'{self.ns}_Facts_Part_*.lean')):
            t = path.read_text()
            nots = {k: v for k, v in re.findall(r'^local notation "(\w+)" => (.*)$', t, re.M) if k.startswith('mxx')}
            if nots:
                t = re.sub(r'\b(' + '|'.join(map(re.escape, nots)) + r')\b',
                           lambda m: f'({nots[m.group(1)]})' if m.group(1).startswith('mxxNat') else nots[m.group(1)],
                           t.replace('local notation', '-- local notation'))
            texts.append(t)
        text = ''.join(texts)
        self.defs = {}
        for m in re.finditer(rf'^(?:noncomputable )?def {re.escape(scope)}\.w_(\d+)_(\d+)  \(ctx : \S+\) : .* :=\n  (.*)$',
                             text, re.M):
            body = m.group(3)
            # `(f args : T)` -> `f args`
            asc = re.fullmatch(r'\((MxxRuntime\.\w+ .*) : [^:()]*(?:\([^()]*\))?[^:()]*\)', body)
            self.defs[(int(m.group(1)), int(m.group(2)))] = asc.group(1) if asc else body
        self.facts = {}
        for m in re.finditer(rf'^structure {re.escape(scope)}\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', text, re.M):
            for fm in re.finditer(r'^  (h\d+_\d+) : (.*)$', m.group(2), re.M):
                self.facts[fm.group(1)] = (int(m.group(1)), fm.group(2))
        self.binders = binders

    def producer(self, n, p):
        """The fact `(group, field, primitive, args)` whose last argument is wire (n, p)."""
        f = self.facts.get(f'h{n}_{p}')
        if not f:
            return None
        k, txt = f
        m = re.fullmatch(r'MxxRuntime\.(\w+) (.*)', txt)
        if not m or m.group(1) not in UNIQUE:
            return None
        args = split_args(m.group(2))
        if args[-1] != f'({self.scope}.w_{n}_{p} ctx)':
            return None
        return k, f'h{n}_{p}', m.group(1), args[:-1]

    def lean(self, text):
        t = re.sub(rf'\(({re.escape(self.scope)})\.w_(\d+)_(\d+) ctx\)', rf'({self.ns}.\1.w_\2_\3 {self.ctx})', text)
        t = re.sub(r'(?<![\w.])modulus_0\b', f'{self.ns}.modulus_0', t)
        for i, b in enumerate(self.binders):
            t = re.sub(rf'\bi_{i}\b', b, t)
        return t.replace('ctx.inputs', f'{self.ctx}.inputs')


def split_args(text):
    """Top-level arguments of an application's argument string."""
    out, depth, cur = [], 0, ''
    for ch in text:
        if ch in '([' and not (ch == '[' and False):
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch == ' ' and depth == 0:
            if cur:
                out.append(cur)
            cur = ''
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def enclosed(t):
    """Whether `t` is one parenthesized group."""
    if not (t.startswith('(') and t.endswith(')')):
        return False
    depth = 0
    for i, ch in enumerate(t):
        depth += ch == '('
        depth -= ch == ')'
        if depth == 0 and i < len(t) - 1:
            return False
    return True


def unparen(t):
    """`((x))` -> `(x)`; a parenthesized atom keeps one pair."""
    while enclosed(t) and enclosed(t[1:-1].strip()):
        t = t[1:-1].strip()
    return t


def split_list(text):
    out, depth, cur = [], 0, ''
    for ch in text:
        depth += ch in '(['
        depth -= ch in ')]'
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


WIRE = re.compile(r'\((\S+)\.w_(\d+)_(\d+) ctx\)$')


class Gen:
    def __init__(self, E, O):
        self.E, self.O = E, O
        self.lines, self.leaves, self.done = [], [], {}
        self.groups_e, self.groups_o = set(), set()

    def leaf(self, a, b):
        la, lb = self.E.lean(a), self.O.lean(b)
        if la.strip().lstrip('(').startswith('[.'):
            # A hash tag's component list: its literal needs the element type.
            la = f'({la} : List MxxRuntime.HashTagComponent)'
        if la == lb:
            return None
        for name, x, y in self.leaves:
            if (x, y) == (la, lb):
                return name
        name = f'leaf{len(self.leaves)}'
        self.leaves.append((name, la, lb))
        return name

    def term(self, a, b):
        """Fact names whose rewrites turn term `b` (obf) into term `a` (eval); none when equal."""
        a, b = unparen(a.strip()), unparen(b.strip())
        ma, mb = WIRE.match(a), WIRE.match(b)
        if ma and mb and ma.group(1) == self.E.scope and mb.group(1) == self.O.scope:
            n = self.wire((int(ma.group(2)), int(ma.group(3))), (int(mb.group(2)), int(mb.group(3))))
            return [n] if n else []
        if self.E.lean(a) == self.O.lean(b):
            return []
        # The same function applied to arguments: agree argument-wise.
        app = lambda t: re.fullmatch(r'\((MxxIR\.\w+|MxxRuntime\.\w+|Int\.\w+) (.*)\)', t)
        fa, fb = app(a), app(b)
        if fa and fb and fa.group(1) == fb.group(1):
            xa, xb = split_args(fa.group(2)), split_args(fb.group(2))
            if len(xa) == len(xb):
                return [n for x, y in zip(xa, xb) for n in self.term(x, y)]
        # Lists agree elementwise.
        if a.startswith('[') and b.startswith('[') and a.endswith(']') and b.endswith(']'):
            xa, xb = split_list(a[1:-1]), split_list(b[1:-1])
            if len(xa) == len(xb):
                return [n for x, y in zip(xa, xb) for n in self.term(x, y)]
        return [self.leaf(a, b)]

    def wire(self, e, o):
        if (e, o) in self.done:
            return self.done[(e, o)]
        name = f'eq_{e[0]}_{e[1]}__{o[0]}_{o[1]}'
        self.done[(e, o)] = name
        lhs = f'({self.E.ns}.{self.E.scope}.w_{e[0]}_{e[1]} ce)'
        rhs = f'({self.O.ns}.{self.O.scope}.w_{o[0]}_{o[1]} co)'
        de, do = self.E.defs.get(e), self.O.defs.get(o)
        if de is None or do is None:
            self.done[(e, o)] = self.leaf(f'({self.E.scope}.w_{e[0]}_{e[1]} ctx)',
                                          f'({self.O.scope}.w_{o[0]}_{o[1]} ctx)')
            return self.done[(e, o)]
        pe, po = self.E.producer(*e), self.O.producer(*o)
        if de.startswith('ctx.witness') and do.startswith('ctx.witness') and pe and po and pe[2] == po[2] \
                and len(pe[3]) == len(po[3]):
            subs = list(dict.fromkeys(n for x, y in zip(pe[3], po[3]) for n in self.term(x, y)))
            # Rewrite the larger obfuscation terms first (a leaf's term may contain another's).
            size = {n: len(b) for n, _, b in self.leaves}
            subs.sort(key=lambda n: -size.get(n, 0))
            self.groups_e.add(pe[0])
            self.groups_o.add(po[0])
            rw = f'    rw [{", ".join("← " + s for s in subs)}] at h\n' if subs else ''
            self.lines.append(f'  have {name} : {lhs} = {rhs} := by\n'
                              f'    have h := FO{po[0]}.{po[1]}\n{rw}'
                              f'    exact {UNIQUE[pe[2]]} FE{pe[0]}.{pe[1]} h')
            return name
        fe = re.fullmatch(r'MxxRuntime\.(\w+) (.*)', de)
        fo = re.fullmatch(r'MxxRuntime\.(\w+) (.*)', do)
        if fe and fo and fe.group(1) == fo.group(1):
            ae, ao = split_args(fe.group(2)), split_args(fo.group(2))
            if len(ae) == len(ao):
                subs = list(dict.fromkeys(n for x, y in zip(ae, ao) for n in self.term(x, y)))
                rw = f'    rw [{", ".join(subs)}]\n' if subs else ''
                self.lines.append(f'  have {name} : {lhs} = {rhs} := by\n'
                                  f'    show MxxRuntime.{fe.group(1)} {self.E.lean(fe.group(2)).replace("(Stage_evaluate.", "(Stage_evaluate.")} = _\n'
                                  f'{rw}    rfl')
                return name
        self.done[(e, o)] = self.leaf(f'({self.E.scope}.w_{e[0]}_{e[1]} ctx)',
                                      f'({self.O.scope}.w_{o[0]}_{o[1]} ctx)')
        return self.done[(e, o)]


def main():
    pkg = Path(sys.argv[1])
    out = sys.argv[2]
    se, so = sys.argv[3], sys.argv[4]
    be, bo = sys.argv[5].split(','), sys.argv[6].split(',')
    pairs = [tuple(int(x) for x in s.split(':')) for s in sys.argv[7:] if s != '--append']
    E = Stage(pkg, 'evaluate', se, 'ce', be)
    O = Stage(pkg, 'obfuscate', so, 'co', bo)
    G = Gen(E, O)
    concl = []
    for e, o in pairs:
        n = G.wire((e, 0), (o, 0))
        concl.append((n, f'({E.ns}.{se}.w_{e}_0 ce) = ({O.ns}.{so}.w_{o}_0 co)'))
    binders = ' '.join(f'{{{b} : Nat}}' for b in dict.fromkeys(be + bo))
    leaves = '\n'.join(f'    ({n} : {a} = {b})' for n, a, b in G.leaves)
    hdr = [f'  have FE{k} := (Stage_evaluate.{se}.facts ce hbe).c{k}' for k in sorted(G.groups_e)] + \
          [f'  have FO{k} := (Stage_obfuscate.{so}.facts co hbo).c{k}' for k in sorted(G.groups_o)]
    names = [n for n, _ in concl]
    text = f'''
/-- Deterministic agreement of `{se}` and `{so}`. -/
theorem detagree_{se}__{so} {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{pe : Stage_evaluate.Params}} {{po : Stage_obfuscate.Params}} {binders}
    (ce : Stage_evaluate.{se}.Ctx backend hashModel pe {' '.join(be)})
    (co : Stage_obfuscate.{so}.Ctx backend hashModel po {' '.join(bo)})
    {{oe : _}} {{oo : _}}
    (hbe : Stage_evaluate.{se}.body backend hashModel pe {' '.join(be)} ce.inputs oe ce.witness)
    (hbo : Stage_obfuscate.{so}.body backend hashModel po {' '.join(bo)} co.inputs oo co.witness)
{leaves} :
    {' ∧ '.join(st for _, st in concl)} := by
''' + '\n'.join(hdr + G.lines) + f'\n  exact {names[0] if len(names) == 1 else "⟨" + ", ".join(names) + "⟩"}\n'
    path = pkg / 'proof' / f'{out}.lean'
    header = '''import Stage_evaluate_Facts
import Stage_obfuscate_Facts
import ExponentFunctional
import ExponentPublic
import LHPick2
import GenEnc

/-! Generated by `generator/gen_lh_detagree.py`: deterministic agreement of paired scopes. -/

set_option maxHeartbeats 4000000
set_option linter.unusedVariables false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut
'''
    body = path.read_text().rsplit('\nend LHProof', 1)[0] if path.exists() and '--append' in sys.argv else header
    path.write_text(body + text + '\nend LHProof\n')
    print(f'{len(G.leaves)} leaves, {len(G.lines)} steps')


if __name__ == '__main__':
    main()
