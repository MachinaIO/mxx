#!/usr/bin/env python3
"""Write the key-agreement theorems of a lowering between the evaluation and the obfuscation.

Both stages lower the same Program steps (`trace.json`, `trace_obfuscate.json` pair them in
order). The site theorems give every step's keys in a canonical form of its operands
(`<site>_key` of `gen_lh_sites.py` and `gen_lh_keys.py`). For a pair of scopes this writes one
theorem: if the leaf operands agree (the equalities the generator could not reduce: hash keys,
published artifacts, chunk bits; they are its hypotheses), the keys of every paired step agree.

Normalized public sites are selected by their `scaled_site_` prefix when the
provided site module contains the canonical normalized key contract. Existing
ordinary site resolution is unchanged. `--out-ports 0,1,2,3` exports final key
ports, `--family-leaves` separates family agreement from member-index agreement,
and `--split` keeps the stages' enclosing loop indices independent.

Usage: gen_lh_agree.py <package> <lowering> <module> <eval sites module> <obf keys module>
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import lh_terms as T

HERE = Path(__file__).parent
C = 25
SPLIT = False
FAMILY_LEAVES = False


def load(stage, module, pkg):
    spec = importlib.util.spec_from_file_location(f'sites_{stage}', HERE / 'gen_lh_sites.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.STAGE, m.MODULE = stage, module
    f, b, o = m.load_facts(pkg / 'generated')
    m.FIELDS.update(f)
    m.BIND, m.OUTT = b, o
    paths = sorted((pkg / 'generated').glob(f'{module}_Facts_Part_*.lean'))
    paths += sorted((pkg / 'generated').glob(f'{module}_Part_*.lean'))
    for path in paths:
        text = path.read_text()
        notes = dict(re.findall(r'^local notation "(mxxNat\d+)" => (.+)$', text, re.M))
        expand = lambda v: re.sub(r'\bmxxNat\d+\b', lambda mm: notes[mm.group(0)], v)
        for mm in re.finditer(r'^(?:noncomputable )?def (\S+)\.outs  \(ctx : \S+\) : .* :=\n  (.*)$', text, re.M):
            m.OUTS[mm.group(1)] = [(int(a), int(b)) for a, b in
                re.findall(rf'\({re.escape(mm.group(1))}\.w_(\d+)_(\d+) ctx\)', mm.group(2))]
        for mm in re.finditer(r'^(?:noncomputable )?def (\S+)\.w_(\d+)_(\d+)  \(ctx : \S+\) : (.*) :=\n  (.*)$',
                              text, re.M):
            m.DEFS.setdefault(mm.group(1), {})[(int(mm.group(2)), int(mm.group(3)))] = expand(mm.group(5))
    return m


def abbrevs(paths):
    d = {}
    for p in paths:
        t = p.read_text()
        for m in re.finditer(r'^noncomputable abbrev (\S+) .*?:=\n  (.*?)\n\n', t, re.M | re.S):
            d[m.group(1)] = m.group(2)
    return d


class Side:
    """One stage's view of a scope: normalization of its terms and the proof steps it takes."""

    def __init__(self, M, scope, ctx):
        self.M, self.scope, self.ctx = M, scope, ctx
        self.unfold = set()     # let-bound wires the normalization expanded
        self.rewrites = []      # witness rewrites: (lean term)
        self.groups = set()
        self.ns = 'Stage_evaluate' if M.STAGE == 'evaluate' else 'Stage_obfuscate'
        self.ren = {}           # index renaming applied to expanded definitions (`--split`)

    def norm_op(self, tree, keep=()):
        self.unfold, self.rewrites = set(), []
        self.keep = set(keep)
        t = self.norm(tree)
        return t, sorted(self.unfold), list(dict.fromkeys(self.rewrites))

    def fact(self, N, P, needle):
        for f, (k, txt) in self.M.FIELDS.get(self.scope, {}).items():
            if re.fullmatch(rf'h{N}_{P}(?:_\d+)?', f) and txt.startswith(needle):
                return f, k, txt
        return None

    def norm(self, tree, depth=0):
        if isinstance(tree, tuple):
            if tree[0] != 'w' or tree[1] != self.scope:
                return tree
            _, S, N, P = tree
            d = self.M.DEFS.get(S, {}).get((N, P))
            if tree in getattr(self, 'keep', ()):
                return tree
            if d is None or depth > 40:
                return tree
            if d.startswith('ctx.inputs'):
                self.unfold.add(f'{S}.w_{N}_{P}')
                return ('in', S, d[len('ctx.'):])
            if d.startswith('ctx.witness'):
                hit = self.fact(N, P, 'MxxRuntime.familyGet')
                if hit:
                    f, k, txt = hit
                    parts = rename_tree(T.parse(txt), self.ren)
                    if len(parts) == 4:
                        self.groups.add(k)
                        self.rewrites.append(f'familyGetDynamic_at F{self.tag}{k}.{f}')
                        return ['(', 'familyAtInt', self.norm(parts[1], depth + 1),
                                self.norm(parts[2], depth + 1)]
                hit = self.fact(N, P, 'MxxRuntime.select')
                if hit:
                    f, k, txt = hit
                    parts = rename_tree(T.parse(txt), self.ren)
                    if len(parts) == 4:
                        self.groups.add(k)
                        self.rewrites.append(f'hash_select_value F{self.tag}{k}.{f}')
                        return ['(', 'List.getD', self.norm(parts[2], depth + 1),
                                ['(', 'Int.toNat', self.norm(parts[1], depth + 1)], '0']
                hit = self.fact(N, P, 'MxxRuntime.hashSample')
                if hit:
                    f, k, txt = hit
                    self.groups.add(k)
                    self.rewrites.append(f'(F{self.tag}{k}.{f}).2.2')
                    parts = rename_tree(T.parse(txt), self.ren)
                    if len(parts) == 6:
                        return ['(', 'SAMPLE', self.norm(parts[4], depth + 1), parts[2], parts[3]]
                return tree
            self.unfold.add(f'{S}.w_{N}_{P}')
            return self.norm(rename_tree(T.strip(T.parse(d)), self.ren), depth + 1)
        if isinstance(tree, list):
            return [self.norm(t, depth) for t in tree]
        return tree


def lean(tree, side):
    """A normalized tree as Lean text in the side's context."""
    if isinstance(tree, tuple):
        if tree[0] == 'in':
            return f'({side.ctx}.{tree[2]})'
        return f'({side.ns}.{tree[1]}.w_{tree[2]}_{tree[3]} {side.ctx})'
    if isinstance(tree, list):
        if tree and tree[0] == '(' and len(tree) > 1 and tree[1] == 'SAMPLE':
            raise ValueError('a leaf inside a hash sample')
        if tree and tree[0] in ('(', '[', '!['):
            close = ')' if tree[0] == '(' else ']'
            body = ' '.join(lean(t, side) for t in tree[1:]).replace(' , ', ', ')
            return f'{tree[0]}{body}{close}'
        return ' '.join(lean(t, side) for t in tree)
    if tree == 'modulus_0':
        return f'{side.ns}.modulus_0'
    return tree


def nsq(text, ns, ctx):
    """Qualify the wire atoms of an abbreviation's text and name its context."""
    text = text.replace(' ctx)', f' {ctx})')
    return re.sub(r'\((\w+)\.w_(\d+)_(\d+) ' + ctx + r'\)', rf'({ns}.\1.w_\2_\3 {ctx})', text)


def proj(var, port):
    return var + '.2' * port + '.1'


def rename_tree(tree, mp):
    if isinstance(tree, list):
        return [rename_tree(t, mp) for t in tree]
    if isinstance(tree, str):
        return mp.get(tree, tree)
    return tree


def qual(t, ns):
    t = re.sub(r'(?<![\w.])modulus_0\b', f'{ns}.modulus_0', t)
    return re.sub(r'\b(\w+)\.OutputType', rf'{ns}.\1.OutputType', t)


def loop_body(M, scope, loop):
    """The IterRuns fact (field, group, text) of a loop node and its body scope."""
    for f, (k, txt) in M.FIELDS.get(scope, {}).items():
        if re.fullmatch(rf'h{loop}_\d+(?:_\d+)?', f) and 'IterRuns' in txt:
            body = re.search(r'=> (\S+) backend', txt).group(1)
            return f, k, txt, body
    raise KeyError((scope, loop))


def parents(M):
    """Child scope -> parent scope, from the parents' loop facts."""
    par = {}
    for sc, fields in M.FIELDS.items():
        for _, txt in fields.values():
            for c in re.findall(r'(?:=>|Fin \d+,) (\S+) backend', txt):
                par.setdefault(c, sc)
    return par


def realign_blocks(te, to, blocks, pe, po):
    """Place each obfuscation block (the trace entries under a paired scope) at its evaluation
    block's position. The stages may emit paired scopes (e.g. the refresh decoders) in different
    orders; entries outside every block stay in place, an entry on a block's enclosing scope (other
    than the trace's top scope) joins the block that follows it."""
    def owner(scope, par, roots):
        while scope is not None and scope not in roots:
            scope = par.get(scope)
        return scope

    def assign(entries, scope_of, par, roots):
        own = [owner(scope_of(x), par, roots) for x in entries]
        for i in range(len(own) - 2, -1, -1):
            nxt = own[i + 1]
            if own[i] is None and nxt is not None and par.get(nxt) == scope_of(entries[i]) \
                    and scope_of(entries[i]) != scope_of(entries[0]):
                own[i] = nxt
        return own

    def es(x):
        v = x['values']
        r = v.get('row.0') if isinstance(v.get('row.0'), list) else v.get('row.1')
        return r[0] if isinstance(r, list) else None

    def os_(x):
        k = x['values'].get('key.0.0')
        return k[0] if isinstance(k, list) else None
    emap = dict(blocks)
    oe = assign(te, es, pe, set(emap))
    oo = assign(to, os_, po, set(emap.values()))
    oblock = {}
    for x, o in zip(to, oo):
        if o is not None:
            oblock.setdefault(o, []).append(x)
    out, used = [], {}
    rest = iter([x for x, o in zip(to, oo) if o is None])
    for x, e in zip(te, oe):
        if e is None:
            out.append(next(rest))
        else:
            o = emap[e]
            k = used.get(o, 0)
            out.append(oblock[o][k])
            used[o] = k + 1
    for o, xs in oblock.items():
        assert used.get(o, 0) == len(xs), (o, used.get(o, 0), len(xs))
    return out


class Gen:
    def __init__(self, pkg, low, sites, keys, blocks=()):
        self.pkg = pkg
        self.E = load('evaluate', 'Stage_evaluate', pkg)
        self.O = load('obfuscate', 'Stage_obfuscate', pkg)
        self.AE = abbrevs(sorted((pkg / 'proof').glob(f'{sites}_*.lean')))
        self.AO = abbrevs(sorted((pkg / 'proof').glob(f'{keys}_*.lean')))
        self.TO = {}
        for p in sorted((pkg / 'proof').glob(f'{keys}_*.lean')):
            for m in re.finditer(r'^theorem (luttotalkey_\S+) .*?:\n    .*? = ∑ i ∈ Finset\.range (\d+), (.*?) := by$',
                                 p.read_text(), re.M | re.S):
                self.TO[m.group(1)] = (int(m.group(2)), m.group(3))
        te = [x for x in json.loads((pkg / 'trace.json').read_text()) if x['lowering'] == low]
        to = [x for x in json.loads((pkg / 'trace_obfuscate.json').read_text()) if x['lowering'] == low]
        assert len(te) == len(to)
        if blocks:
            to = realign_blocks(te, to, blocks, parents(self.E), parents(self.O))
        # The stages may record a step at different positions (a lane's steps interleave
        # differently); move the obfuscation's matching step into place.
        for i, e in enumerate(te):
            if to[i]['step'] != e['step']:
                j = next(j for j in range(i + 1, len(to)) if to[j]['step'] == e['step'])
                to.insert(i, to.pop(j))
        self.entries = list(zip(te, to))
        self.done = {}
        self.texts = []

    def pair(self, se, so, extra=None, goal=None, nested=False):
        key = (se, so)
        if key not in self.done:
            P = Pair(self, se, so, extra or [], goal, nested)
            P.run()
            self.done[key] = P
            self.texts.append(P.text)
        return self.done[key]


class Pair:
    def __init__(self, G, se, so, extra, goal, nested=False):
        self.G = G
        self.se = Side(G.E, se, 'ce')
        self.so = Side(G.O, so, 'co')
        self.se.tag, self.so.tag = 'E', 'O'
        self.be, self.bo = G.E.BIND.get(se, []), G.O.BIND.get(so, [])
        if SPLIT:
            # `--split`: the evaluation's indices (step, column, prime) are not the obfuscation's
            # (refreshing instance, flat member); they are binders of their own and the leaves
            # relate them. A loop body paired in lockstep shares its own loop index.
            if nested is False:
                self.rename = {x: 'e' + x[1:] for x in self.be}
            else:
                # A loop body: its own index is the obfuscation body's, the enclosing indices
                # are the parent's.
                self.rename = {x: nested.get(x, x) for x in self.be[:-1]}
                if self.be and self.bo:
                    self.rename[self.be[-1]] = self.bo[-1]
        else:
            self.rename = {x: self.bo[len(self.bo) - len(self.be) + i] for i, x in enumerate(self.be)}
        self.leaves = []     # (name, lhs, rhs, quantified)
        self.lines = []
        self.ag = {}         # eval atom -> obf atom
        self.agname = {}     # eval atom -> fact name
        self.extra = extra   # extra loops: (eval loop, obf loop, eval ports, obf ports)
        self.goal = goal     # the conclusion: (eval matrix text, obf matrix text) or None
        self.n = 0
        self.exports = []    # (fact name, statement)
        self.name = f'agree_{se}__{so}'
        self.concl = None

    # -- leaves and operand equalities ---------------------------------------------------
    def leaf(self, a, b, quant):
        la, lb = lean(a, self.se), lean(b, self.so)
        la = re.sub(r'(?<![\w.])modulus_0\b', 'Stage_evaluate.modulus_0', la)
        lb = re.sub(r'(?<![\w.])modulus_0\b', 'Stage_obfuscate.modulus_0', lb)
        for name, x, y, q in self.leaves:
            if (x, y) == (la, lb):
                return name
        name = f'leaf{len(self.leaves)}'
        self.leaves.append((name, la, lb, quant))
        return name

    def prove(self, ta, tb, quant=(), renamed=False):
        """Tactic lines proving `ta = tb` (raw parsed trees of both stages' terms; `renamed`:
        the evaluation term already uses this pair's index names)."""
        if SPLIT:
            # Rename the given term (unless it already is) and every expanded definition.
            self.se.ren = self.rename
            na, ue, re_ = self.se.norm_op(ta if renamed else rename_tree(ta, self.rename),
                                          keep=self.ag.keys())
        else:
            na, ue, re_ = self.se.norm_op(ta, keep=self.ag.keys())
            na = rename_tree(na, self.rename)
        nb, uo, ro = self.so.norm_op(tb, keep=self.ag.values())
        lv = []
        if FAMILY_LEAVES:
            def family_diff(a, b):
                if T.is_app(a, 'familyAtInt') and T.is_app(b, 'familyAtInt'):
                    T.diff(a[2], b[2], lv)
                    T.diff(a[3], b[3], lv)
                elif T.pure(a) and T.pure(b):
                    T.diff(a, b, lv)
                elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
                    for x, y in zip(a, b):
                        family_diff(x, y)
                else:
                    T.diff(a, b, lv)
            family_diff(na, nb)
        else:
            T.diff(na, nb, lv)
        rws = []
        for a, b in lv:
            if isinstance(a, tuple) and a in self.ag and self.ag[a] == b:
                rws.append(self.agname[a])
                continue
            q = [(v, B) for v, B in (quant or ()) if has_tok(a, v) or has_tok(b, v)]
            name = self.leaf(a, b, q)
            rws.append(' '.join([name] + [f'{v} h{v}' for v, _ in q]))
        unf = [f'Stage_evaluate.{u}' for u in ue] + [f'Stage_obfuscate.{u}' for u in uo] + re_ + ro
        out = []
        if unf:
            out.append(f'simp only [{", ".join(unf)}]')
        rws = list(dict.fromkeys(rws))
        # A leaf whose left side contains another's rewrites first.
        size = {n: len(a) for n, a, _, _ in self.leaves}
        rws.sort(key=lambda r: -size.get(r.split()[0], 10 ** 9))
        if rws:
            out.append(f'simp only [{", ".join(rws)}]')
        out.append('all_goals rfl')
        return out

    def have(self, name, stmt, tactics, prefix=None):
        self.lines.append(f'  have {name} : {stmt} := by')
        for t in (prefix or []) + tactics:
            self.lines.append(f'    {t}')

    def record(self, ke_atoms, ko_atoms, src):
        """Entrywise agreement facts of a key matrix agreement `src`."""
        for j, (x, y) in enumerate(zip(ke_atoms, ko_atoms)):
            nm = f'{src}_{j}'
            self.lines.append(f'  have {nm} : (Stage_evaluate.{x[0]}.w_{x[1]}_{x[2]} ce) = '
                              f'(Stage_obfuscate.{y[0]}.w_{y[1]}_{y[2]} co) :=')
            self.lines.append(f'    congrFun (congrFun {src} {j // 2}) {j % 2}')
            ea = ('w', x[0], int(x[1]), int(x[2]))
            self.ag[ea] = ('w', y[0], int(y[1]), int(y[2]))
            self.agname[ea] = nm

    # -- steps ----------------------------------------------------------------------------
    def run(self):
        G = self.G
        se_name, so_name = self.se.scope, self.so.scope
        for e, o in G.entries:
            kind = e['step'].split(' ')[0]
            ve, vo = e['values'], o['values']
            ko = [vo.get(f'key.{k}.{b}') for k in (0, 1) for b in (0, 1)]
            if not isinstance(ko[0], list) or ko[0][0] != so_name:
                continue
            ref_e = ve.get('row.0') if isinstance(ve.get('row.0'), list) else ve.get('row.1')
            if not isinstance(ref_e, list) or ref_e[0] != se_name:
                continue
            if kind in ('MulPublic', 'MulPrivate'):
                self.product(kind, e, o, ko)
            elif kind == 'Sum':
                ke = [ve.get(f'key.{k}.{b}') for k in (0, 1) for b in (0, 1)]
                self.loop(ke[0][1], ko[0][1], [x[2] for x in ke], [x[2] for x in ko])
            elif kind == 'Lut':
                self.lut(e, o, ko)
            elif kind in ('MulSmallConstant', 'Add'):
                ke = [ve.get(f'key.{k}.{b}') for k in (0, 1) for b in (0, 1)]
                self.direct(ke, ko)
        for le, lo, pe, po in self.extra:
            self.loop(le, lo, pe, po)
        self.finish()

    def product(self, kind, e, o, ko):
        G = self.G
        en = f'site_{self.se.scope}_{e["values"]["row.0"][1]}'
        for prefix in ('scaled_', 'hash_'):
            if f'{en}.key' not in G.AE and f'{prefix}{en}.key' in G.AE:
                en = f'{prefix}{en}'
        on = f'keysite_{self.so.scope}_{ko[0][1]}'
        if kind == 'MulPublic':
            ops = [('A', f'{en}.Aa', None), ('a0', f'{en}.As', '0'), ('a1', f'{en}.As', '1')]
        else:
            ops = [('A', f'{en}.A', None), ('a0', f'{en}.top', None), ('a1', f'{en}.bot', None)]
        hs = []
        for oname, eab, idx in ops:
            ta = T.parse(G.AE[eab])
            if idx is not None:
                r = T.row(ta, int(idx))
                ta = r if r is not None else [['(', ta[0], idx]]
            tb = T.parse(G.AO[f'{on}.{oname}'])
            hn = f'h{self.n}_{oname}'
            lhs = f'(Stage_evaluate.{eab} ce)' + (f' {idx}' if idx is not None else '')
            self.have(hn, f'{lhs} = (Stage_obfuscate.{on}.{oname} co)', self.prove(ta, tb),
                      [f'simp only [Stage_evaluate.{eab}, Stage_obfuscate.{on}.{oname}]'])
            hs.append(hn)
        name = f'ag{self.n}'
        self.n += 1
        self.have(name, f'(Stage_evaluate.{en}.key ce) = (Stage_obfuscate.{on}.key co)',
                  [f'rw [Stage_evaluate.{en}_key ce hbe hL hm, Stage_obfuscate.{on}_key co hbo hL hm, '
                   f'{", ".join(hs)}]'])
        ke = re.findall(r'\((\S+)\.w_(\d+)_(\d+) ctx\)', G.AE[f'{en}.key'])
        kob = re.findall(r'\((\S+)\.w_(\d+)_(\d+) ctx\)', G.AO[f'{on}.key'])
        self.record(ke, kob, name)

    def direct(self, ke, ko):
        """A step whose key wires are let-bound expressions of earlier keys."""
        mat_e = '![![' + ', '.join(f'({ke[i][0]}.w_{ke[i][1]}_{ke[i][2]} ctx)' for i in (0, 1)) + '], ![' + \
            ', '.join(f'({ke[i][0]}.w_{ke[i][1]}_{ke[i][2]} ctx)' for i in (2, 3)) + ']]'
        mat_o = '![![' + ', '.join(f'({ko[i][0]}.w_{ko[i][1]}_{ko[i][2]} ctx)' for i in (0, 1)) + '], ![' + \
            ', '.join(f'({ko[i][0]}.w_{ko[i][1]}_{ko[i][2]} ctx)' for i in (2, 3)) + ']]'
        name = f'ag{self.n}'
        self.n += 1
        self.have(name, f'{nsq(mat_e, "Stage_evaluate", "ce")} = {nsq(mat_o, "Stage_obfuscate", "co")}',
                  self.prove(T.parse(mat_e), T.parse(mat_o)))
        self.record([tuple(x) for x in ke], [tuple(x) for x in ko], name)

    def lut(self, e, o, ko):
        G = self.G
        ve = e['values']
        rows = [ve.get('row.0'), ve.get('row.1')]
        rn = min(r[1] for r in rows if isinstance(r, list))
        en = f'luttotal_{self.se.scope}_{rn}'
        loop = ko[0][1]
        on = f'luttotalkey_{self.so.scope}_{loop}'
        W, gterm = G.TO[on]
        g = T.parse(gterm)
        # (fun (i : Nat) ↦ lutBranchKey dec IDX A B P) i
        lam = g[0]
        toks = [t for t in lam[1:]]
        k = toks.index('lutBranchKey')
        idx_o, A_o, B_o, P_o = toks[k + 2], toks[k + 3], toks[k + 4], toks[k + 5]
        hA = f'h{self.n}_A'
        self.have(hA, f'(Stage_evaluate.{en}.A ce) = {lean_raw(A_o, "Stage_obfuscate", "co")}',
                  self.prove(T.parse(G.AE[f'{en}.A']), [A_o]),
                  [f'simp only [Stage_evaluate.{en}.A]'])
        hb = f'h{self.n}_b'
        bAt = T.parse(G.AE[f'{en}.bAt'])
        bAt_i = [['(', bAt[0], 'i']]
        self.lines.append(f'  have {hb} : ∀ i : Nat, i < {W} → (Stage_evaluate.{en}.bAt ce i) = '
                          f'{lean_raw(B_o, "Stage_obfuscate", "co")} := by')
        self.lines.append('    intro i hi')
        self.lines.append(f'    simp only [Stage_evaluate.{en}.bAt]')
        for t in self.prove(beta(bAt_i), [B_o], quant=[('i', W)]):
            self.lines.append(f'    {t}')
        hP = f'h{self.n}_P'
        Pf = T.parse(G.AE[f'{en}.P'])
        assert Pf[0] == 'fun' and Pf[2] == '↦', Pf[:3]
        Pbody = rename_tree(Pf[3:], {Pf[1]: 'i'})
        self.lines.append(f'  have {hP} : ∀ i : Nat, i < {W} → (Stage_evaluate.{en}.P ce i) = '
                          f'{lean_raw(P_o, "Stage_obfuscate", "co")} := by')
        self.lines.append('    intro i hi')
        self.lines.append(f'    simp only [Stage_evaluate.{en}.P]')
        for t in self.prove(Pbody, [P_o], quant=[('i', W)]):
            self.lines.append(f'    {t}')
        # The branch index need not be constant across the enclosing scope.
        # Agreement of P's hash tags alone does not rewrite this separate argument.
        hidx = f'h{self.n}_index'
        idxf = T.parse(G.AE[f'{en}.index'])
        assert idxf[0] == 'fun' and idxf[2] == '↦', idxf[:3]
        idxbody = rename_tree(idxf[3:], {idxf[1]: 'i'})
        self.lines.append(f'  have {hidx} : ∀ i : Nat, i < {W} → '
                          f'(Stage_evaluate.{en}.index ce i) = '
                          f'{lean_raw(idx_o, "Stage_obfuscate", "co")} := by')
        self.lines.append('    intro i hi')
        self.lines.append(f'    simp only [Stage_evaluate.{en}.index]')
        for t in self.prove(idxbody, [idx_o], quant=[('i', W)]):
            self.lines.append(f'    {t}')
        keyw = [x for x in [ve.get(f'key.{a}.{b}') for a in (0, 1) for b in (0, 1)] if isinstance(x, list)]
        mat_o = '![![' + ', '.join(f'(Stage_obfuscate.{ko[i][0]}.w_{ko[i][1]}_{ko[i][2]} co)' for i in (0, 1)) + \
            '], ![' + ', '.join(f'(Stage_obfuscate.{ko[i][0]}.w_{ko[i][1]}_{ko[i][2]} co)' for i in (2, 3)) + ']]'
        name = f'ag{self.n}'
        self.n += 1
        core = [f'rw [Stage_evaluate.{en}_key ce hbe hL hm, Stage_obfuscate.{on} co hbo hL hm, Finset.sum_range]',
                'refine Finset.sum_congr rfl (fun i _ ↦ ?_)',
                'beta_reduce',
                f'rw [{hA}, {hb} i i.isLt, {hP} i i.isLt, {hidx} i i.isLt]',
                'all_goals rfl']
        if len(keyw) == 4:
            mat_e = '![![' + ', '.join(f'(Stage_evaluate.{keyw[i][0]}.w_{keyw[i][1]}_{keyw[i][2]} ce)' for i in (0, 1)) + \
                '], ![' + ', '.join(f'(Stage_evaluate.{keyw[i][0]}.w_{keyw[i][1]}_{keyw[i][2]} ce)' for i in (2, 3)) + ']]'
            self.have(f'{name}k', f'(Stage_evaluate.{en}.key ce L hm) = {mat_o}', core)
            self.have(name, f'{mat_e} = {mat_o}',
                      [f'rw [← {name}k, Stage_evaluate.{en}_keywires ce hbe hL hm]',
                       'funext k j', 'fin_cases k <;> fin_cases j <;> rfl'])
            self.record([tuple(x) for x in keyw], [tuple(x) for x in ko], name)
        else:
            self.have(name, f'(Stage_evaluate.{en}.key ce L hm) = {mat_o}', core)
            self.exports.append((name, f'(Stage_evaluate.{en}.key ce L hm) = {mat_o}'))

    def loop(self, le, lo, pe, po):
        """Two loops in lockstep: their carried keys at ports `pe`, `po` agree."""
        G = self.G
        fe, ke_, txe, be = loop_body(G.E, self.se.scope, le)
        fo, ko_, txo, bo = loop_body(G.O, self.so.scope, lo)
        self.se.groups.add(ke_)
        self.so.groups.add(ko_)
        body = G.pair(be, bo, goal=('outs', pe, po), nested=self.rename)
        ce_ = G.E.loop_tuple(txe, be)
        co_ = G.O.loop_tuple(txo, bo)
        count, inite, finale = G.E.loop_bounds(txe)
        _, inito, finalo = G.O.loop_bounds(txo)
        R = (f'fun se so ↦ ![![{proj("se", pe[0])}, {proj("se", pe[1])}], ![{proj("se", pe[2])}, {proj("se", pe[3])}]] = '
             f'![![{proj("so", po[0])}, {proj("so", po[1])}], ![{proj("so", po[2])}, {proj("so", po[3])}]]')
        mat = lambda xs, ns, c: '![![' + ', '.join(nsq(xs[i], ns, c) for i in (0, 1)) + '], ![' + \
            ', '.join(nsq(xs[i], ns, c) for i in (2, 3)) + ']]'
        fe_m = mat([finale[p] for p in pe], 'Stage_evaluate', 'ce')
        fo_m = mat([finalo[p] for p in po], 'Stage_obfuscate', 'co')
        ie_m = '![![' + ', '.join(inite[p] for p in pe[:2]) + '], ![' + ', '.join(inite[p] for p in pe[2:]) + ']]'
        io_m = '![![' + ', '.join(inito[p] for p in po[:2]) + '], ![' + ', '.join(inito[p] for p in po[2:]) + ']]'
        name = f'ag{self.n}'
        self.n += 1
        self.lines.append(f'  have {name} : {fe_m} = {fo_m} := by')
        self.lines.append(f'    refine iterRuns_rel2 ({R}) FE{ke_}.{fe} FO{ko_}.{fo} ?_ ?_')
        self.lines.append(f'    · show {nsq(ie_m, "Stage_evaluate", "ce")} = {nsq(io_m, "Stage_obfuscate", "co")}')
        for t in self.prove(T.parse(ie_m), T.parse(io_m)):
            self.lines.append(f'      {t}')
        self.lines.append("    · intro i se so se' so' hi hR hbe' hbo'")
        self.lines.append("      obtain ⟨we, hbe'⟩ := hbe'")
        self.lines.append("      obtain ⟨wo, hbo'⟩ := hbo'")
        bE, bO = f'Stage_evaluate.{be}', f'Stage_obfuscate.{bo}'
        ctxE = f'(⟨_, we⟩ : {bE}.Ctx backend hashModel pe {" ".join(body.be_parent(self, "i"))})'
        ctxO = f'(⟨_, wo⟩ : {bO}.Ctx backend hashModel po {" ".join(body.bo_parent(self, "i"))})'
        he = G.E.FIELDS[be]['hout'][0]
        ho = G.O.FIELDS[bo]['hout'][0]
        self.lines.append(f"      have hoe := ({bE}.facts {ctxE} hbe').c{he}.hout")
        self.lines.append(f"      have hoo := ({bO}.facts {ctxO} hbo').c{ho}.hout")
        self.lines.append("      subst hoe hoo")
        args = []
        self.cur_count = count
        for lname, la, lb, q in body.leaves:
            args.append(self.instantiate(body, la, lb, q, ce_, co_, pe, po))
        self.lines.append(f"      exact {body.name} {ctxE} {ctxO} hbe' hbo' hL hm")
        for a in args:
            self.lines.append(f'        {a}')
        self.record([parse_atom(finale[p]) for p in pe], [parse_atom(finalo[p]) for p in po], name)
        if (le, lo, pe, po) in self.extra:
            self.exports.append((name, f'{fe_m} = {fo_m}'))

    def instantiate(self, body, la, lb, q, tup_e, tup_o, pe, po):
        """A proof of a body leaf at the parent's iteration `i`; the leaf's own loop variables
        are renamed after `i`."""
        shift = {'i': 'j', 'j': 'k', 'k': 'l', 'l': 'm'}
        qv = [(shift[v], B) for v, B in q]

        def sub(text, tup, ctx, cur):
            for v, _ in reversed(q):
                text = re.sub(rf'\b{v}\b', shift[v], text)
                text = re.sub(rf'\bh{v}\b', 'h' + shift[v], text)

            def rep(m):
                k = m.group(1).count('.2')
                return f'({tup[k]})'
            t = re.sub(rf'\({ctx}\.inputs((?:\.2)*)\.1\)', rep, text)
            return t.replace('current.', f'{cur}.')
        # The parent's carried terms use the evaluation's raw index names: rename them as the
        # parent's statement does before the child's loop index is mapped.
        ren = lambda t: re.sub(r'\bi_\d+\b', lambda m: self.rename.get(m.group(0), m.group(0)), t)
        ta = sub(la, [ren(t) for t in tup_e], 'ce', 'se')
        tb = sub(lb, tup_o, 'co', 'so')
        # Only the child's own loop index maps to the parent's iteration.
        mp_e = {body.bo[-1]: 'i'} if body.bo else {}
        if f'.{body.se.scope}.w_' in ta or f'.{body.so.scope}.w_' in tb:
            raise ValueError(f'{body.name}: a leaf on body wires: {ta[:200]} = {tb[:200]}')
        mp = body.parent_binders(self, 'i')
        for x, y in (mp_e if SPLIT else mp).items():
            ta = re.sub(rf'\b{x}\b', y, ta)
        for x, y in mp.items():
            tb = re.sub(rf'\b{x}\b', y, tb)
        m1 = re.fullmatch(r'\(se((?:\.2)*)\.1\)', ta)
        m2 = re.fullmatch(r'\(so((?:\.2)*)\.1\)', tb)
        if m1 and m2:
            p1, p2 = m1.group(1).count('.2'), m2.group(1).count('.2')
            if p1 in pe and pe.index(p1) == (po.index(p2) if p2 in po else -1):
                j = pe.index(p1)
                return f'(congrFun (congrFun hR {j // 2}) {j % 2})'
            raise ValueError(f'carried leaf {ta} {tb}')
        tac = self.prove(T.parse(unq(ta)), T.parse(unq(tb)), quant=[('i', self.cur_count)] + qv,
                         renamed=SPLIT)
        lhs = qualify(ta, 'Stage_evaluate', 'ce')
        rhs = qualify(tb, 'Stage_obfuscate', 'co')
        lam = f'fun {" ".join(f"{v} h{v}" for v, _ in qv)} ↦ ' if qv else ''
        return f'({lam}by show {lhs} = {rhs}; ' + '; '.join(tac) + ')'

    def be_parent(self, parent, ivar):
        """The eval body's binders as the parent instantiates them."""
        mp = self.parent_binders(parent, ivar)
        return [mp.get(self.rename.get(x, x), self.rename.get(x, x)) for x in self.be]

    def bo_parent(self, parent, ivar):
        mp = self.parent_binders(parent, ivar)
        return [mp.get(x, x) for x in self.bo]

    def parent_binders(self, parent, ivar):
        """Body binders (obf names) -> parent terms: the last is the loop index."""
        mp = {x: x for x in self.bo}
        mp[self.bo[-1]] = ivar
        return mp

    # -- the theorem ------------------------------------------------------------------------
    def finish(self):
        G = self.G
        se, so = self.se.scope, self.so.scope
        bo = self.bo
        hdr = []
        for k in sorted(self.se.groups):
            hdr.append(f'  have FE{k} := FE.c{k}')
        for k in sorted(self.so.groups):
            hdr.append(f'  have FO{k} := FO.c{k}')
        if self.goal and self.goal[0] == 'outs':
            _, pe, po = self.goal
            oe, oo = G.E.OUTS[se], G.O.OUTS[so]
            me = '![![' + ', '.join(f'(Stage_evaluate.{se}.w_{oe[p][0]}_{oe[p][1]} ce)' for p in pe[:2]) + '], ![' + \
                ', '.join(f'(Stage_evaluate.{se}.w_{oe[p][0]}_{oe[p][1]} ce)' for p in pe[2:]) + ']]'
            mo = '![![' + ', '.join(f'(Stage_obfuscate.{so}.w_{oo[p][0]}_{oo[p][1]} co)' for p in po[:2]) + '], ![' + \
                ', '.join(f'(Stage_obfuscate.{so}.w_{oo[p][0]}_{oo[p][1]} co)' for p in po[2:]) + ']]'
            concl = f'{me} = {mo}'
            raw_e = me.replace('Stage_evaluate.', '').replace(' ce)', ' ctx)')
            raw_o = mo.replace('Stage_obfuscate.', '').replace(' co)', ' ctx)')
            self.lines.append(f'  show {concl}')
            for t in self.prove(T.parse(raw_e), T.parse(raw_o)):
                self.lines.append(f'  {t}')
        else:
            concl = ' ∧\n    '.join(st for _, st in self.exports)
            names = [n for n, _ in self.exports]
            self.lines.append(f'  exact {names[0]}' if len(names) == 1 else f'  exact ⟨{", ".join(names)}⟩')
        bin_ = ' '.join(f'{{{x} : Nat}}' for x in bo + [v for v in dict.fromkeys(self.rename.values()) if v.startswith('e_')])
        be_names = ' '.join(self.rename.get(x, x) for x in self.be)
        leaf_lines = '\n'.join(
            f'    ({n} : ' + ''.join(f'∀ {v} : Nat, {v} < {B} → ' for v, B in q) + f'{a} = {b})'
            for n, a, b, q in self.leaves)
        self.text = f"""
/-- Key agreement of `{se}` and `{so}`. -/
theorem {self.name} {{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}}
    {{pe : Stage_evaluate.Params}} {{po : Stage_obfuscate.Params}} {bin_}
    (ce : Stage_evaluate.{se}.Ctx backend hashModel pe {be_names})
    (co : Stage_obfuscate.{so}.Ctx backend hashModel po {' '.join(bo)})
    {{oe : {qual(G.E.OUTT[se], 'Stage_evaluate')}}} {{oo : {qual(G.O.OUTT[so], 'Stage_obfuscate')}}}
    (hbe : Stage_evaluate.{se}.body backend hashModel pe {be_names} ce.inputs oe ce.witness)
    (hbo : Stage_obfuscate.{so}.body backend hashModel po {' '.join(bo)} co.inputs oo co.witness)
    {{L : MxxRuntime.RegularLayout Stage_evaluate.modulus_0}}
    (hL : backend.regularLayout Stage_evaluate.modulus_0 8 = some L) (hm : 1 * L.digitCount = {C})
{leaf_lines} :
    {concl} := by
  have FE := Stage_evaluate.{se}.facts ce hbe
  have FO := Stage_obfuscate.{so}.facts co hbo
""" + '\n'.join(hdr + self.lines) + '\n'


def has_tok(tree, tok):
    if isinstance(tree, list):
        return any(has_tok(t, tok) for t in tree)
    return tree == tok


def beta(tree):
    """`((fun i ↦ body) i)` -> body."""
    if isinstance(tree, list) and len(tree) == 1 and isinstance(tree[0], list) and len(tree[0]) == 3 \
            and tree[0][0] == '(' and tree[0][1] == 'fun':
        return tree
    t = tree
    while isinstance(t, list) and len(t) == 1:
        t = t[0]
    if isinstance(t, list) and t and t[0] == '(' and isinstance(t[1], list) and t[1] and t[1][0] == '(' \
            and len(t[1]) > 3 and t[1][1] == 'fun' and t[1][3] == '↦':
        return t[1][4:]
    return tree


def lean_raw(tree, ns, ctx):
    return re.sub(r'(?<![\w.])modulus_0\b', f'{ns}.modulus_0', nsq(T.show([tree]), ns, ctx))


def parse_atom(text):
    m = re.fullmatch(r'\((\S+)\.w_(\d+)_(\d+) ctx\)', text.strip())
    return (m.group(1), m.group(2), m.group(3))


def unq(text):
    text = re.sub(r'\(Stage_(?:evaluate|obfuscate)\.(\S+?)\.w_(\d+)_(\d+) c[eo]\)', r'(\1.w_\2_\3 ctx)', text)
    return text


def qualify(text, ns, ctx):
    return nsq(text, ns, ctx)


def main():
    global SPLIT, FAMILY_LEAVES
    if '--family-leaves' in sys.argv:
        sys.argv.remove('--family-leaves')
        FAMILY_LEAVES = True
    goal = None
    if '--out-ports' in sys.argv:
        k = sys.argv.index('--out-ports')
        ps = [int(p) for p in sys.argv[k + 1].split(',')]
        goal = ('outs', ps, ps)
        del sys.argv[k:k + 2]
    if '--split' in sys.argv:
        sys.argv.remove('--split')
        SPLIT = True
    blocks = []
    if '--blocks' in sys.argv:
        k = sys.argv.index('--blocks')
        blocks = [tuple(b.split(':')) for b in sys.argv[k + 1].split(',')]
        del sys.argv[k:k + 2]
    pkg = Path(sys.argv[1])
    low = int(sys.argv[2])
    out_name = sys.argv[3]
    G = Gen(pkg, low, sys.argv[4], sys.argv[5], blocks)
    extra = []
    for spec in sys.argv[8:]:
        le, lo = spec.split(':')
        extra.append((int(le), int(lo), [0, 1, 2, 3], [0, 1, 2, 3]))
    G.pair(sys.argv[6], sys.argv[7], extra=extra, goal=goal)
    header = f"""import LHHashSelectValue
import {sys.argv[4]}
import {sys.argv[5]}

/-! Generated by `generator/gen_lh_agree.py`: key agreement of lowering {low}. -/

set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
set_option linter.unusedVariables false
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut
"""
    (pkg / 'proof' / f'{out_name}.lean').write_text(header + ''.join(G.texts) + '\nend LHProof\n')
    for P in G.done.values():
        print(P.name, len(P.leaves), 'leaves')


if __name__ == '__main__':
    main()
