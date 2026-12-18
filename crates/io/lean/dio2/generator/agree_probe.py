#!/usr/bin/env python3
"""Probe: pair the two stages' traced key sites of a lowering and list the leaf equalities that
their canonical key operands leave after normalization."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import lh_terms as T

HERE = Path(__file__).parent


def load(stage, module):
    spec = importlib.util.spec_from_file_location(f'sites_{stage}', HERE / 'gen_lh_sites.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.STAGE, m.MODULE = stage, module
    return m


def abbrevs(paths):
    d = {}
    for p in paths:
        t = p.read_text()
        for m in re.finditer(r'^noncomputable abbrev (\S+) .*?:=\n  (.*?)\n\n', t, re.M | re.S):
            d[m.group(1)] = m.group(2)
    return d


def main():
    pkg = Path(sys.argv[1])
    low = int(sys.argv[2])
    E = load('evaluate', 'Stage_evaluate')
    O = load('obfuscate', 'Stage_obfuscate')
    for M in (E, O):
        f, b, o = M.load_facts(pkg / 'generated')
        M.FIELDS.update(f)
        M.BIND = b
        for path in sorted((pkg / 'generated').glob(f'{M.MODULE}_Part_*.lean')):
            text = path.read_text()
            for mm in re.finditer(r'^noncomputable def (\S+)\.w_(\d+)_(\d+)  \(ctx : \S+\) : (.*) :=\n  (.*)$', text, re.M):
                M.DEFS.setdefault(mm.group(1), {}).setdefault((int(mm.group(2)), int(mm.group(3))), mm.group(5))
    AE = abbrevs(sorted((pkg / 'proof').glob('LHSitesLast_*.lean')))
    AO = abbrevs(sorted((pkg / 'proof').glob('LHKeysLast_*.lean')))
    te = [x for x in json.loads((pkg / 'trace.json').read_text()) if x['lowering'] == low]
    to = [x for x in json.loads((pkg / 'trace_obfuscate.json').read_text()) if x['lowering'] == low]
    assert len(te) == len(to), (len(te), len(to))
    ag = {}  # eval atom -> obf atom

    def norm(M, scope, tree, depth=0):
        if isinstance(tree, tuple):
            _, S, N, P = tree
            d = M.DEFS.get(S, {}).get((N, P))
            if d is None or depth > 30:
                return tree
            if d.startswith('ctx.inputs'):
                return ('in', S, d)
            if d.startswith('ctx.witness'):
                for f, (k, txt) in M.FIELDS.get(S, {}).items():
                    if not re.fullmatch(rf'h{N}_{P}(?:_\d+)?', f):
                        continue
                    mm = re.match(rf'MxxRuntime\.familyGet(?:Dynamic|Static) (\(.*\)) (\(.*\)) \({re.escape(S)}\.w_{N}_{P} ctx\)$', txt)
                    if mm:
                        return ['familyAtInt', norm(M, scope, T.parse(mm.group(1))[0], depth + 1),
                                norm(M, scope, T.parse(mm.group(2))[0], depth + 1)]
                    mm = re.match(rf'MxxRuntime\.hashSample \(hashModel\) (.*) \({re.escape(S)}\.w_{N}_{P} ctx\)$', txt)
                    if mm:
                        return ['sample', norm(M, scope, T.parse(mm.group(1)), depth + 1)]
                return tree
            return norm(M, scope, T.parse(d), depth + 1)
        if isinstance(tree, list):
            return [norm(M, scope, t, depth) for t in tree]
        return tree

    def rename(tree, mp):
        if isinstance(tree, list):
            return [rename(t, mp) for t in tree]
        if isinstance(tree, str):
            return mp.get(tree, tree)
        return tree

    def subst(tree):
        if isinstance(tree, tuple) and tree[0] == 'w' and tree in ag:
            return ag[tree]
        if isinstance(tree, list):
            return [subst(t) for t in tree]
        return tree
    for e, o in zip(te, to):
        kind = e['step'].split(' ')[0]
        ve, vo = e['values'], o['values']
        ko = [vo.get(f'key.{k}.{b}') for k in (0, 1) for b in (0, 1)]
        if kind in ('MulPublic', 'MulPrivate'):
            se, ne = ve['row.0'][0], ve['row.0'][1]
            so, no = ko[0][0], ko[0][1]
            en, on = f'site_{se}_{ne}', f'keysite_{so}_{no}'
            if kind == 'MulPublic':
                ops_e = [AE[f'{en}.Aa'], AE[f'{en}.As']]
            else:
                ops_e = [AE[f'{en}.A'], f"![{AE[f'{en}.top']}, {AE[f'{en}.bot']}]"]
            ops_o = [AO[f'{on}.A'], f"![{AO[f'{on}.a0']}, {AO[f'{on}.a1']}]"]
            be, bo = E.BIND.get(se, []), O.BIND.get(so, [])
            mp = {x: bo[len(bo) - len(be) + i] for i, x in enumerate(be)}
            leaves = []
            for a, b in zip(ops_e, ops_o):
                ta = subst(rename(norm(E, se, T.parse(a)), mp))
                tb = norm(O, so, T.parse(b))
                T.diff(ta, tb, leaves)
            print(f'== {e["output"]} {kind} {en} ~ {on}')
            for a, b in leaves:
                print('   ', T.show(a)[:160], '=', T.show(b)[:160])
            ke = AE[f'{en}.key']
            koT = AO[f'{on}.key']
            for x, y in zip(re.findall(r'\((\S+)\.w_(\d+)_(\d+) ctx\)', ke),
                            re.findall(r'\((\S+)\.w_(\d+)_(\d+) ctx\)', koT)):
                ag[('w', x[0], int(x[1]), int(x[2]))] = ('w', y[0], int(y[1]), int(y[2]))
        else:
            print(f'== {e["output"]} {kind} (not probed)', ve.get('key.0.0'), ko[0])


if __name__ == '__main__':
    main()
