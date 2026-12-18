#!/usr/bin/env python3
"""Write the Program-step site theorems of a label-hash DIO2 evaluation export.

The claim test writes `<package>/trace.json` (every Program step output of every lowering with the
graph wires of its row, key and payload) and `<package>/scopes.json` (the nodes of every exported
scope). For each traced public or private multiplication this writes one theorem: the step's
exported facts (the column-action lanes, `LHLanes_*`, the member sums, `LHSums_*`, the static
reads and slices, named `h<node>_<port>` in the scope's `Facts` structures) instantiate
`LHSite.mul_public_facts` or `LHSite.mul_private_facts`, leaving the encoding relations of the
operands as hypotheses.

Usage: gen_lh_sites.py <package dir> <lowering> <module name> [<scope>:<loop node> ...]

The optional `<scope>:<loop node>` arguments name accumulation loops of the scheme (the decoder
smudge sums) that are member sums without a Program `Sum` step.

Pass `--normalized-public` to generate separately named public sites whose raw left message,
normalized payload, and scaled decomposed right key are distinct. Read the power-of-two scale
from the trace and prove the concrete inverse and pure key-scaling equalities from the graph.
Operand encodings and the normalized payload remain explicit hypotheses; modular scaling of
an error is never assumed to preserve its integer bound. This mode does not emit private sites
or PRF derived theorems.
"""
import json
import re
import sys
from pathlib import Path

STAGE = 'evaluate'
MODULE = 'Stage_evaluate'
C = 25


class Skip(Exception):
    pass


OUTS = {}
DEFS = {}
TYPES = {}
PRODUCTS = []
SUMS = []
FIELDS = {}


def max_c(scope_name):
    return FIELDS[scope_name]['hout'][0]


def load_facts(gdir):
    """Facts fields: scope -> field -> (structure index, field text); Ctx binders; notations."""
    fields, binders, outputs = {}, {}, {}
    for path in sorted(gdir.glob(f'{MODULE}_Facts_Part_*.lean')):
        text = path.read_text()
        nota = dict(re.findall(r'^local notation "(mxx(?:Mat|Nat)\d+)" => (.+)$', text, re.M))
        expand = lambda s: re.sub(r'mxx(?:Mat|Nat)\d+\b', lambda m: f'({nota[m.group(0)]})'
                                  if m.group(0) in nota else m.group(0), s)
        for m in re.finditer(r'^def (\S+)\.w_(\d+)_(\d+)  \(ctx : \S+\) : (.*) :=\n  (.*)$', text, re.M):
            DEFS.setdefault(m.group(1), {})[(int(m.group(2)), int(m.group(3)))] = m.group(5)
            TYPES.setdefault(m.group(1), {})[(int(m.group(2)), int(m.group(3)))] = expand(m.group(4))
        for m in re.finditer(r'^def (\S+)\.outs  \(ctx : \S+\) : .* :=\n  (.*)$', text, re.M):
            OUTS[m.group(1)] = [(int(a), int(b)) for a, b in
                                re.findall(rf'\({re.escape(m.group(1))}\.w_(\d+)_(\d+) ctx\)', m.group(2))]
        cur = None
        for line in text.split('\n'):
            m = re.match(r'structure (\S+)\.Facts_(\d+) ', line)
            if m:
                cur = (m.group(1), int(m.group(2)))
                continue
            m = re.match(r'theorem (\S+)\.facts  \(ctx : \S+\) \{outputs : (.*)\}$', line)
            if m:
                outputs[m.group(1)] = expand(m.group(2))
                cur = ('body', m.group(1))
                continue
            m = re.match(r'    \(h : (\S+)\.body backend hashModel params (.*?) ?ctx\.inputs', line)
            if m and cur == ('body', m.group(1)):
                binders[m.group(1)] = m.group(2).split()
                cur = None
                continue
            if not line.startswith('  '):
                cur = None
                continue
            if cur and cur[0] != 'body':
                m = re.match(r'  (h\w+) : (.*)$', line)
                if m:
                    fields.setdefault(cur[0], {})[m.group(1)] = (cur[1], expand(m.group(2)))
    return fields, binders, outputs




class Scope:
    def __init__(self, name, nodes, fields):
        self.name = name
        self.nodes = {n[0]: n for n in nodes}
        self.fields = fields.get(name, {})
        self.users = {}
        for n in nodes:
            for a in n[3]:
                self.users.setdefault(tuple(a), []).append(n[0])

    def kind(self, node):
        return self.nodes[node][1]

    def args(self, node):
        return [tuple(a) for a in self.nodes[node][3]]

    def w(self, node, port=0):
        return f'({self.name}.w_{node}_{port} ctx)'

    def fact(self, node, needle=None):
        """The facts field of a node (the one whose text contains `needle`)."""
        hits = [(f, k, t) for f, (k, t) in self.fields.items()
                if re.fullmatch(rf'h{node}_\d+(?:_\d+)?', f) and (needle is None or needle in t)]
        if len(hits) != 1:
            raise Skip(f'{self.name}: facts of node {node} ({needle}): {[h[0] for h in hits]}')
        f, k, _ = hits[0]
        return f'F{k}.{f}', k

    def slices(self, source):
        """Slice nodes of an output, by start column."""
        out = {}
        for user in self.users.get(source, []):
            m = re.match(r'Slice \{ rows: None, columns: Some\(IndexRange \{ start: Const\((\d+)\), '
                         r'end: Const\((\d+)\) \}\) \}', self.kind(user))
            if m:
                out[int(m.group(1))] = user
        return out


def static_read(scope, node, family, index):
    if scope.kind(node) != f'FamilyGetStatic {{ index: Const({index}) }}' or \
            scope.args(node) != [family]:
        raise Skip(f'{scope.name}: node {node} is not member {index} of {family}')


def column_action(scope, loop):
    """The column action summed by `loop`: its lanes, static reads, step and facts."""
    if not scope.kind(loop).startswith('SequentialLoop'):
        raise Skip(f'{scope.name}: {loop} is not a loop')
    args = scope.args(loop)
    par = args[3][0]
    if args[3:6] != [(par, 0), (par, 1), (par, 2)] or not scope.kind(par).startswith('ParallelLoop'):
        raise Skip(f'{scope.name}: {loop} does not sum a parallel action')
    gets = []
    for t in range(3):
        init = args[t][0]
        if scope.kind(init) != 'MatrixBinary(Add)':
            raise Skip(f'{scope.name}: init {init}')
        a, b = scope.args(init)
        static_read(scope, a[0], (par, t), 0)
        static_read(scope, b[0], (par, t), 1)
        gets += [a[0], b[0]]
    lane_fact, _ = scope.fact(par, '∀ i : Fin 50')
    lane_text = scope.fields[lane_fact.split('.')[1]][1]
    lane_scope = re.search(r'∀ i : Fin 50, (\S+) backend', lane_text).group(1)
    loop_fact, _ = scope.fact(loop, 'IterRuns')
    loop_text = scope.fields[loop_fact.split('.')[1]][1]
    step_scope = re.search(r'=> (\S+) backend', loop_text).group(1)
    return dict(par=par, loop=loop, gets=gets, lane_scope=lane_scope, step_scope=step_scope,
                lane_fact=lane_fact, loop_fact=loop_fact,
                inputs=scope.args(par))


def lane_terms(proof_dir, lane_scope, scope, inputs):
    """left, right (three each) and the two entry pairs of a lane adapter, as scope terms."""
    text = None
    for path in sorted(proof_dir.glob(f'LHLanes_{MODULE}_*.lean')):
        body = path.read_text()
        m = re.search(rf'^theorem {re.escape(lane_scope)}\.lane (.*?) := by$', body, re.M | re.S)
        if m:
            nota = dict(re.findall(r'^local notation "(mxxNat\d+)" => (.+)$', body, re.M))
            text = re.sub(r'mxxNat\d+\b', lambda mm: nota.get(mm.group(0), mm.group(0)),
                          m.group(1))
            break
    if text is None:
        raise Skip(f'no lane adapter {lane_scope}')
    m = re.search(r'LHProof\.laneAt \(LHProof\.decOf L hm\) \(!\[(.*?)\] t\) \(!\[(.*?)\] t\)\s*'
                  r'!\[(.*)\] !\[(.*)\] i_\d+\)$', text, re.S)
    if not m:
        raise Skip(f'unparsed lane adapter {lane_scope}')

    def term(s):
        s = s.strip()

        def path(mm):
            k = mm.group(1).count('.2')
            node, port = inputs[k]
            return scope.w(node, port)
        return re.sub(r'inputs((?:\.2)*)\.1\b', path, s)

    def split(s):
        parts, depth, cur = [], 0, ''
        for ch in s:
            if ch in '([' and True:
                depth += 1
            elif ch in ')]':
                depth -= 1
            if ch == ',' and depth == 0:
                parts.append(cur)
                cur = ''
            else:
                cur += ch
        parts.append(cur)
        return [term(p) for p in parts]
    return split(m.group(1)), split(m.group(2)), split(m.group(3)), split(m.group(4))


def mat(rows):
    return '![' + ', '.join(rows) + ']'


KEY = f'Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 {C}'
ROW = f'Fin 2 → ExactMatrix modulus_0 8 1 {C}'


def named(name, scope, binders, items):
    """Abbreviations `name.<field> ctx` for the terms of a site; returns (text, refs)."""
    names = binders[scope.name]
    ib = ' '.join(f'{{{n} : Nat}}' for n in names)
    ctx = f'{scope.name}.Ctx backend hashModel params {" ".join(names)}'.rstrip()
    text, refs = [], {}
    for item in items:
        field, ty, term = item[:3]
        extra = item[3] if len(item) > 3 else ''
        binder = (f' (L : MxxRuntime.RegularLayout modulus_0) (hm : 1 * L.digitCount = {C})'
                  if extra == 'L' else '')
        text.append(f'noncomputable abbrev {name}.{field} {{backend : MxxRuntime.BackendContext}} '
                    f'{{hashModel : MxxRuntime.HashModel}} {{params : Params}} {ib}\n'
                    f'    (ctx : {ctx}){binder} : {ty} :=\n  {term}\n')
        refs[field] = f'({name}.{field} ctx L hm)' if extra == 'L' else f'({name}.{field} ctx)'
    return '\n' + '\n'.join(text), refs


def facts_header(scope, binders, outputs):
    names = binders[scope.name]
    ib = ' '.join(f'{{{n} : Nat}}' for n in names)
    idx = ' '.join(names)
    ctx = f'{scope.name}.Ctx backend hashModel params {idx}'.rstrip()
    out = outputs[scope.name]
    return (f'{{backend : MxxRuntime.BackendContext}} {{hashModel : MxxRuntime.HashModel}} '
            f'{{params : Params}} {ib}\n    (ctx : {ctx}) {{outputs : {out}}}\n'
            f'    (hbody : {scope.name}.body backend hashModel params {idx} ctx.inputs outputs '
            f'ctx.witness)'), idx


def emit_product(name, scope, rows, kind, proof_dir, binders, outputs, normalized=False,
                 raw_factor=1):
    """A MulPublic or MulPrivate site with output rows `rows` (two (node, port) pairs)."""
    r0, r1 = rows
    ys, extras = [], []
    loop = None
    for r in rows:
        node = r[0]
        if kind == 'MulPublic':
            if scope.kind(node) != 'MatrixBinary(Add)':
                raise Skip(f'{name}: row {node}')
            y, mm = scope.args(node)
            if scope.kind(mm[0]) != 'MatrixBinary(Multiply)':
                raise Skip(f'{name}: payload product {mm}')
            cs, pay = scope.args(mm[0])
            extras.append((cs, pay))
        else:
            y = r
        if not scope.kind(y[0]).startswith('Slice'):
            raise Skip(f'{name}: block {y}')
        (src,) = scope.args(y[0])
        loop = src[0] if loop is None else loop
        if src != (loop, 2):
            raise Skip(f'{name}: block source {src}')
        ys.append(y)
    act = column_action(scope, loop)
    left, right, a0, a1 = lane_terms(proof_dir, act['lane_scope'], scope, act['inputs'])
    keys = {k: scope.slices((loop, k)) for k in (0, 1)}
    if any(sorted(keys[k]) != [0, C] for k in (0, 1)):
        raise Skip(f'{name}: key slices {keys}')
    if sorted(scope.slices((loop, 2))) != [0, C] or \
            [scope.slices((loop, 2))[0], scope.slices((loop, 2))[C]] != [ys[0][0], ys[1][0]]:
        raise Skip(f'{name}: row slices')
    header, _ = facts_header(scope, binders, outputs)
    used = set()

    def fact(node, needle=None):
        f, k = scope.fact(node, needle)
        used.add(k)
        return f
    key_terms = [[scope.w(keys[k][0]), scope.w(keys[k][C])] for k in (0, 1)]
    keyA = mat([mat(key_terms[0]), mat(key_terms[1])])
    rowsT = mat([scope.w(*r0), scope.w(*r1)])
    lane = (f'(fun i t ↦ {act["lane_scope"]}.lane hL hm ({act["lane_fact"]} i) t)')
    gets = ' '.join(fact(g) for g in act['gets'])
    step = f'(fun i current next hi h ↦ {act["step_scope"]}.step hi h)'
    key_proof = '\n'.join(f'    · exact {fact(keys[k][b])}' for k in (0, 1) for b in (0, C))
    row_proof = '\n'.join(f'    · exact {fact(ys[b][0])}' for b in (0, 1))
    PRODUCTS.append(dict(name=name, scope=scope.name, kind=kind, key=keyA, row=rowsT,
                         A=mat([mat([left[0], right[0]]), mat([left[1], right[1]])]),
                         x=mat([left[2], right[2]]), header=None))
    proof_prelude = ''
    if kind == 'MulPublic':
        Aa = mat([mat([left[0], right[0]]), mat([left[1], right[1]])])
        ca = mat([left[2], right[2]])
        As = mat([mat(a0), mat(a1)])
        cs = mat([scope.w(*extras[0][0]), scope.w(*extras[1][0])])
        pay = scope.w(*extras[0][1])
        if extras[1][1] != extras[0][1]:
            raise Skip(f'{name}: payloads differ')
        items = [
            ('Aa', KEY, Aa), ('ca', ROW, ca), ('As', KEY, As), ('cs', ROW, cs),
            ('payload', 'ExactMatrix modulus_0 8 1 1', pay), ('key', KEY, keyA), ('row', ROW, rowsT)]
        if normalized:
            source, scales, scale_defs = [], set(), []
            for terms in (a0, a1):
                row = []
                for term in terms:
                    match = re.fullmatch(r'\(' + re.escape(scope.name) +
                                         r'\.w_(\d+)_(\d+) ctx\)', term)
                    if not match:
                        raise Skip(f'{name}: non-wire scaled key {term}')
                    node, port = map(int, match.groups())
                    match = re.fullmatch(r'MatrixScale \{ scalar: Const\((\d+)\) \}',
                                         scope.kind(node))
                    if not match or port != 0:
                        raise Skip(f'{name}: non-constant key scale {node}:{port}')
                    scales.add(int(match.group(1)))
                    (original,) = scope.args(node)
                    row.append(scope.w(*original))
                    scale_defs.append(f'{scope.name}.w_{node}_{port}')
                source.append(mat(row))
            if len(scales) != 1:
                raise Skip(f'{name}: inconsistent right-key scales {scales}')
            inverse = scales.pop()
            items += [('sourceKey', KEY, mat(source)),
                      ('scale', 'ExactPoly modulus_0 8', str(inverse))]
        defs, ref = named(name, scope, binders, items)
        Aa, ca, As, cs, pay, keyA, rowsT = (ref[k] for k in ('Aa', 'ca', 'As', 'cs', 'payload', 'key', 'row'))
        hyps = f'''    {{sm α : ErrorPoly 8}} {{K : Nat}} (hα : SmulGain α K) {{Ba : Nat}}
    (ha : Rel sm {Aa}
      (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G) {ca} Ba)
    {{ts : Fin 2 → ExactMatrix modulus_0 8 1 {C}}} {{Bs : Nat}}
    (hs : Rel sm {As} ts {cs} Bs)
    (hpayload : {pay} = fun _ _ ↦ reducePoly modulus_0 8 α) :
    Rel sm {keyA} (fun j ↦ reducePoly modulus_0 8 α • ts j) {rowsT}
      (({C} + {C}) * 8 * Ba * (L.base / 2) + K * Bs)'''
        ytm = mat([scope.w(*ys[0]), scope.w(*ys[1])])
        call = (f'mul_public_facts (Y := {ytm}) (by norm_num) (by norm_num [modulus_0]) (by norm_num) '
                f'L hL hexact hm hG hα ha hs hpayload')
        if normalized:
            hyps = hyps.replace('(α * unitPair sm j)',
                                f'(({raw_factor} : ErrorPoly 8) * α * unitPair sm j)')
            hyps = hyps.replace(f'(hs : Rel sm {As}', f'(hs : Rel sm {ref["sourceKey"]}')
            proof_prelude = f'''
  have hscale : reducePoly modulus_0 8 (({raw_factor} : ErrorPoly 8) * α) *
      {ref['scale']} = reducePoly modulus_0 8 α := by
    exact scaled_nat_message {raw_factor} {inverse}
      (({raw_factor} * {inverse} - 1) / modulus_0) (by norm_num [modulus_0]) α
  have hdecomp : {As} = fun k j ↦ {ref['scale']} • {ref['sourceKey']} k j := by
    funext k j
    fin_cases k <;> fin_cases j <;>
      norm_num [{name}.As, {name}.sourceKey, {name}.scale,
        {', '.join(scale_defs)}, matrixScale, Matrix.smul_apply, smul_eq_mul]
    all_goals rfl
'''
            call = (f'mul_public_scaled_key_facts (Y := {ytm}) (by norm_num) '
                    f'(by norm_num [modulus_0]) (by norm_num) '
                    'L hL hexact hm hG hscale hα ha hs hdecomp hpayload')
        tail = '(fun k b ↦ ?_) (fun b ↦ ?_) (fun b ↦ ?_)'
        last = '  · fin_cases b <;> rfl'
    else:
        A = mat([mat([left[0], right[0]]), mat([left[1], right[1]])])
        x = mat([left[2], right[2]])
        defs, ref = named(name, scope, binders, [
            ('A', KEY, A), ('x', ROW, x), ('top', ROW, mat(a0)), ('bot', ROW, mat(a1)),
            ('key', KEY, keyA), ('row', ROW, rowsT)])
        A, x, keyA, rowsT = ref['A'], ref['x'], ref['key'], ref['row']
        a0, a1 = None, None
        top, bot = ref['top'], ref['bot']
        hyps = f'''    {{sm sp μ : ErrorPoly 8}} {{B : Nat}}
    (henc : Rel sm {A} (fun j ↦ reducePoly modulus_0 8 (μ * unitPair sp j) • G) {x} B)
    {{T : Fin 2 → ExactMatrix modulus_0 8 1 {C}}} {{eB : Fin 2 → ErrorMatrix 8 1 {C}}} {{BB : Nat}}
    (hrhs : ∀ j, reducePoly modulus_0 8 sp • {top} j + {bot} j =
      T j + reduceMatrix modulus_0 8 1 {C} (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB) (hμ : polyNorm μ ≤ 1) :
    Rel sm {keyA} (fun j ↦ reducePoly modulus_0 8 μ • T j) {rowsT}
      (({C} + {C}) * 8 * B * (L.base / 2) + 8 * 1 * BB)'''
        call = (f'mul_private_facts (by norm_num) (by norm_num [modulus_0]) (by norm_num) '
                f'L hL hexact hm hG henc hrhs heB hμ')
        tail = '(fun k b ↦ ?_) (fun b ↦ ?_)'
        last = ''
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used | {0}))
    body = f'''
/-- The {kind} site `{name}`. -/
theorem {name} {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = {C})
    {{G : ExactMatrix modulus_0 8 1 {C}}} (hG : gadgetMatrixRuns backend 4096 {C} G)
{hyps} := by
  have F := {scope.name}.facts ctx hbody
@@FACTS@@
  refine {call}
    {lane}
    {gets}
    {step} {act["loop_fact"]}
    {tail}
  · fin_cases k <;> fin_cases b
{key_proof}
  · fin_cases b
{row_proof}
{last}
'''
    # The facts named in the proof, including the lane, gets and loop.
    for k in re.findall(r'\bF(\d+)\.', body):
        used.add(int(k))
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    PRODUCTS[-1]['header'] = header
    # The key blocks as stacked products of the operands' keys (for the key agreement).
    if kind == 'MulPublic':
        lhs_key, d0, d1 = ref['Aa'], f"({ref['As']} 0 b)", f"({ref['As']} 1 b)"
    else:
        lhs_key, d0, d1 = ref['A'], f"({ref['top']} b)", f"({ref['bot']} b)"
    lhsA = mat([mat([left[0], right[0]]), mat([left[1], right[1]])])
    lhsx = mat([left[2], right[2]])
    a0t = mat(a0) if a0 is not None else ref['top']
    a1t = mat(a1) if a1 is not None else ref['bot']
    key_used = set()
    for k in re.findall(r'\bF(\d+)\.', lane + gets + act['loop_fact'] + key_proof):
        key_used.add(int(k))
    key_facts = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(key_used))
    key_thm = f'''
/-- The key blocks of the {kind} site `{name}`. -/
theorem {name}_key {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {keyA} = fun k b ↦ MxxExponentLut.pairMul ({lhs_key} k) (stackDigits (decOf L hm) {d0} {d1}) := by
  have F := {scope.name}.facts ctx hbody
{key_facts}
  refine action_key_facts (by norm_num) (decOf L hm) {lhsA} {lhsx} {a0t} {a1t}
    {lane}
    {gets}
    {step} {act["loop_fact"]} (fun k b ↦ ?_)
  fin_cases k <;> fin_cases b
{chr(10).join(line[2:] for line in key_proof.split(chr(10)))}
'''
    return defs + body.replace('@@FACTS@@', facts_lines + proof_prelude).rstrip() + '\n' + key_thm


def key_action(scope, loop):
    """The key-only column action summed by `loop`."""
    if not scope.kind(loop).startswith('SequentialLoop'):
        raise Skip(f'{scope.name}: {loop} is not a loop')
    args = scope.args(loop)
    par = args[2][0]
    if args[2:4] != [(par, 0), (par, 1)] or not scope.kind(par).startswith('ParallelLoop'):
        raise Skip(f'{scope.name}: {loop} does not sum a key action')
    gets = []
    for t in range(2):
        init = args[t][0]
        if scope.kind(init) != 'MatrixBinary(Add)':
            raise Skip(f'{scope.name}: init {init}')
        a, b = scope.args(init)
        static_read(scope, a[0], (par, t), 0)
        static_read(scope, b[0], (par, t), 1)
        gets += [a[0], b[0]]
    lane_fact, _ = scope.fact(par, '∀ i : Fin 50')
    lane_text = scope.fields[lane_fact.split('.')[1]][1]
    lane_scope = re.search(r'∀ i : Fin 50, (\S+) backend', lane_text).group(1)
    loop_fact, _ = scope.fact(loop, 'IterRuns')
    loop_text = scope.fields[loop_fact.split('.')[1]][1]
    step_scope = re.search(r'=> (\S+) backend', loop_text).group(1)
    return dict(par=par, loop=loop, gets=gets, lane_scope=lane_scope, step_scope=step_scope,
                lane_fact=lane_fact, loop_fact=loop_fact, inputs=scope.args(par))


def first_group(text):
    """The first balanced parenthesized group of `text`."""
    start = text.index('(')
    depth = 0
    for i in range(start, len(text)):
        depth += text[i] == '('
        depth -= text[i] == ')'
        if depth == 0:
            return text[start:i + 1]
    raise Skip('unbalanced')


def emit_lut_body_key(name, scope, binders, outputs, proof_dir, three=False, info=None):
    """The key of a LUT branch body: the carried keys plus `lutBranchKey`. With `three`, the
    body is an encoding lowering's (three-row actions, keys in `LutState.keys`)."""
    outs = OUTS[scope.name]
    if three:
        outs = outs[2:6]
    if len(outs) != 4:
        raise Skip(f'{name}: outputs {outs}')
    action = column_action if three else key_action
    used = set()

    def fact(node, needle=None):
        f, k = scope.fact(node, needle)
        used.add(k)
        return f
    cur, ks = [], []
    for o in outs:
        if scope.kind(o[0]) != 'MatrixBinary(Add)':
            raise Skip(f'{name}: output {o}')
        c, k = scope.args(o[0])
        cur.append(scope.w(*c))
        ks.append(k)
    mask_loop = scope.args(ks[0][0])[0][0]
    mask = action(scope, mask_loop)
    pl, pr, m0, m1 = lane_terms(proof_dir, mask['lane_scope'], scope, mask['inputs'])
    for k in (0, 1):
        for j in (0, 1):
            node = ks[2 * k + j][0]
            if scope.args(node) != [(mask_loop, k)] or scope.slices((mask_loop, k)).get(j * C) != node:
                raise Skip(f'{name}: mask block {node}')
    msl = [scope.args(int(re.search(r'w_(\d+)_', t).group(1)))[0][0] for t in m0]
    sw_loop = msl[0]
    sw = action(scope, sw_loop)
    rl, rr, b0, b1 = lane_terms(proof_dir, sw['lane_scope'], scope, sw['inputs'])
    ra = [[rl[0], rr[0]], [rl[1], rr[1]]]
    # Switching ciphertexts read from families at the branch index, as `familyAtInt`.
    b_rewrites = []

    def at_int(term):
        m = re.fullmatch(rf'\({re.escape(scope.name)}\.w_(\d+)_0 ctx\)', term)
        if not m or not scope.kind(int(m.group(1))).startswith('FamilyGetDynamic'):
            return term
        f = fact(int(m.group(1)))
        text = scope.fields[f.split('.')[1]][1]
        mm = re.match(r'MxxRuntime\.familyGetDynamic \((\S+ ctx)\) \((\S+ ctx)\) \(\S+ ctx\)$', text)
        if not mm:
            raise Skip(f'{name}: switching read {text}')
        b_rewrites.append(f'familyGetDynamic_at {f}')
        return f'(familyAtInt ({mm.group(1)}) ({mm.group(2)}))'
    b0_at = [at_int(t) for t in b0]
    b1_at = [at_int(t) for t in b1]
    A, auts, idx = [], [], None
    for k in (0, 1):
        row = []
        for i in (0, 1):
            node = int(re.fullmatch(r'\(\S+\.w_(\d+)_0 ctx\)', ra[k][i]).group(1))
            if not scope.kind(node).startswith('RingAutomorphism'):
                raise Skip(f'{name}: routed {node}')
            f = fact(node)
            text = scope.fields[f.split('.')[1]][1]
            g = first_group(text.split('ringAutomorphismRuns', 1)[1])
            if idx is not None and g != idx:
                raise Skip(f'{name}: indices differ')
            idx = g
            auts.append(f)
            row.append(scope.w(*scope.args(node)[0]))
        A.append(row)
    header, _ = facts_header(scope, binders, outputs)
    Aterm = mat([mat(r) for r in A])
    RA = mat([mat(r) for r in ra])
    bterm = mat([mat(b0), mat(b1)])
    bterm_at = mat([mat(b0_at), mat(b1_at)])
    Pterm = mat([mat([pl[0], pr[0]]), mat([pl[1], pr[1]])])
    Mterm = mat([mat(m0), mat(m1)])
    Kterm = mat([mat([scope.w(*ks[0]), scope.w(*ks[1])]), mat([scope.w(*ks[2]), scope.w(*ks[3])])])
    curT = mat([mat(cur[:2]), mat(cur[2:])])
    m_slices = ', '.join(fact(int(re.search(r'w_(\d+)_', t).group(1))) for t in m0 + m1)
    k_slices = ', '.join(fact(k[0]) for k in ks)
    gets_sw = ' '.join(fact(g) for g in sw['gets'])
    gets_mk = ' '.join(fact(g) for g in mask['gets'])
    body = (f'{sw["lane_fact"]} {sw["loop_fact"]} {mask["lane_fact"]} {mask["loop_fact"]}')
    for k in re.findall(r'\bF(\d+)\.', body):
        used.add(int(k))
    lhs = ('LutState.keys outputs' if three else
           '![![outputs.1, outputs.2.1], ![outputs.2.2.1, outputs.2.2.2.1]]')
    lemma = 'lut_branch_keys3' if three else 'lut_branch_keys2'
    extra = (f'{mat([rl[2], rr[2]])} {bterm} {Pterm} {mat([pl[2], pr[2]])}' if three
             else f'{bterm} {Pterm}')
    hout_k = FIELDS[scope.name]['hout'][0]
    used.add(hout_k)
    if info is not None:
        info.update(idx=idx, A=Aterm, b=bterm_at, P=Pterm)
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    return f'''
/-- The key of the key-only LUT branch body `{scope.name}`. -/
theorem {name} {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {lhs} = {curT} +
      lutBranchKey (decOf L hm) {idx} {Aterm} {bterm_at} {Pterm} := by
  have F := {scope.name}.facts ctx hbody
{facts_lines}
  have hrA : ∀ k i, ringAutomorphismRuns {idx} ({Aterm} k i) ({RA} k i) := by
    intro k i
    fin_cases k <;> fin_cases i
    exacts [{', '.join(auts)}]
  have hM : ∀ (k j : Fin 2), sliceMatrix (![{scope.w(sw_loop, 0)}, {scope.w(sw_loop, 1)}] k) 0 1
      ((j.val * {C} : Nat) : Int) ((j.val * {C} + {C} : Nat) : Int) ({Mterm} k j) := by
    intro k j
    fin_cases k <;> fin_cases j
    exacts [{m_slices}]
  have hK : ∀ (k j : Fin 2), sliceMatrix (![{scope.w(mask_loop, 0)}, {scope.w(mask_loop, 1)}] k) 0 1
      ((j.val * {C} : Nat) : Int) ((j.val * {C} + {C} : Nat) : Int) ({Kterm} k j) := by
    intro k j
    fin_cases k <;> fin_cases j
    exacts [{k_slices}]
  have e := {lemma} (by norm_num) (decOf L hm) hrA {extra}
    (fun i t ↦ {sw["lane_scope"]}.lane hL hm ({sw["lane_fact"]} i) t)
    {gets_sw}
    (fun i current next hi h ↦ {sw["step_scope"]}.step hi h) {sw["loop_fact"]} hM
    (fun i t ↦ {mask["lane_scope"]}.lane hL hm ({mask["lane_fact"]} i) t)
    {gets_mk}
    (fun i current next hi h ↦ {mask["step_scope"]}.step hi h) {mask["loop_fact"]} hK
  {('rw [' + ', '.join(b_rewrites) + '] at e' + chr(10) + '  ') if b_rewrites else ''}rw [← e, F{hout_k}.hout]
  funext k j
  fin_cases k <;> fin_cases j <;> rfl
'''


def emit_slots():
    """A public multiplication of the accumulator followed by a private multiplication by a
    selector ciphertext (a PRF slot): one theorem per pair, from the two site theorems."""
    out = []
    for p in PRODUCTS:
        if p['kind'] != 'MulPrivate':
            continue
        qs = [q for q in PRODUCTS if q['kind'] == 'MulPublic' and q['scope'] == p['scope'] and
              q['key'] == p['A'] and q['row'] == p['x']]
        if len(qs) != 1:
            continue
        q = qs[0]
        P, Q = p['name'], q['name']
        bound = f'((({C} + {C}) * 8 * Ba * (L.base / 2) + K * Bs))'
        out.append(f'''
/-- The PRF slot `{Q}` then `{P}`: public input `α` times the accumulator `acc`, times the
selector `sel`. -/
theorem slot_{P} {p["header"]}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = {C})
    {{G : ExactMatrix modulus_0 8 1 {C}}} (hG : gadgetMatrixRuns backend 4096 {C} G)
    {{sm tp α acc : ErrorPoly 8}} {{sel : Int}} {{Ba Bs K : Nat}} (hα : SmulGain α K)
    (hαacc : polyNorm (α * acc) ≤ 1)
    (hpub : Rel sm ({Q}.Aa ctx) (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G)
      ({Q}.ca ctx) Ba)
    (hacc : Rel sm ({Q}.As ctx) (fun j ↦ reducePoly modulus_0 8 (acc * unitPair tp j) • G)
      ({Q}.cs ctx) Bs)
    (hpay : {Q}.payload ctx = fun _ _ ↦ reducePoly modulus_0 8 α)
    {{eB : Fin 2 → ErrorMatrix 8 1 {C}}} {{BB : Nat}}
    (hrhs : ∀ j, reducePoly modulus_0 8 tp • {P}.top ctx j + {P}.bot ctx j =
      reducePoly modulus_0 8 ((sel : ErrorPoly 8) * unitPair tp j) • G +
        reduceMatrix modulus_0 8 1 {C} (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB) :
    Rel sm ({P}.key ctx)
      (fun j ↦ reducePoly modulus_0 8 ((sel : ErrorPoly 8) * (α * acc) * unitPair tp j) • G)
      ({P}.row ctx) (({C} + {C}) * 8 * {bound} * (L.base / 2) + 8 * 1 * BB) := by
  have hq := {Q} ctx hbody hL hexact hm hG hα hpub hacc hpay
  have hq' : Rel sm ({P}.A ctx) (fun j ↦ reducePoly modulus_0 8 ((α * acc) * unitPair tp j) • G)
      ({P}.x ctx) {bound} := by
    refine Rel.target_eq hq (funext fun j ↦ ?_)
    simp only [map_mul, smul_smul, mul_assoc]
  have hp := {P} ctx hbody hL hexact hm hG hq' hrhs heB hαacc
  refine Rel.target_eq hp (funext fun j ↦ ?_)
  simp only [map_mul, smul_smul, mul_comm, mul_left_comm]
''')
    return out


def emit_lut_branch(name, scope, rows, proof_dir, binders, outputs, outs=None):
    """A LUT branch whose row component `b` is `rows[b]` = `prev + (Y_b + X_b)` (or None).

    With `outs` (the ten outputs of a branch-loop body) the theorem also states the body's
    update of the carried row sums, key sums and next switching ciphertext."""
    ys, xs = {}, {}
    for b, r in rows.items():
        if r is None:
            continue
        if scope.kind(r[0]) != 'MatrixBinary(Add)':
            raise Skip(f'{name}: row {r}')
        _, inner = scope.args(r[0])
        if scope.kind(inner[0]) != 'MatrixBinary(Add)':
            raise Skip(f'{name}: branch sum {inner}')
        ys[b], xs[b] = scope.args(inner[0])
    if not ys:
        raise Skip(f'{name}: no rows')
    (ysrc,) = {scope.args(y[0])[0] for y in ys.values()}
    (xsrc,) = {scope.args(x[0])[0] for x in xs.values()}
    if ysrc[1] != 2 or xsrc[1] != 2:
        raise Skip(f'{name}: row blocks')
    act1 = column_action(scope, xsrc[0])
    act2 = column_action(scope, ysrc[0])
    l1, r1, b0, b1 = lane_terms(proof_dir, act1['lane_scope'], scope, act1['inputs'])
    l2, r2, m0, m1 = lane_terms(proof_dir, act2['lane_scope'], scope, act2['inputs'])
    used = set()

    def fact(node, needle=None):
        f, k = scope.fact(node, needle)
        used.add(k)
        return f
    # The routed inputs.
    routed = [[l1[0], r1[0]], [l1[1], r1[1]], [l1[2], r1[2]]]
    sources, route_facts, index = [], [], None
    for row in routed:
        src_row, fact_row = [], []
        for term in row:
            m = re.fullmatch(rf'\({re.escape(scope.name)}\.w_(\d+)_0 ctx\)', term)
            if not m or not scope.kind(int(m.group(1))).startswith('RingAutomorphism'):
                raise Skip(f'{name}: routed {term}')
            node = int(m.group(1))
            f = fact(node)
            text = scope.fields[f.split('.')[1]][1]
            mm = re.match(r'MxxRuntime\.ringAutomorphismRuns (\(.*\)) \((\S+ ctx)\) \(\S+ ctx\)$', text)
            if not mm:
                raise Skip(f'{name}: routing fact {text}')
            index = mm.group(1) if index is None else index
            if mm.group(1) != index:
                raise Skip(f'{name}: indices differ')
            src_row.append(f'({mm.group(2)})')
            fact_row.append(f)
        sources.append(src_row)
        route_facts.append(fact_row)
    # The switched key blocks are the second action's entries.
    mslices = {k: scope.slices((xsrc[0], k)) for k in (0, 1)}
    if any(sorted(mslices[k]) != [0, C] for k in (0, 1)):
        raise Skip(f'{name}: switched key slices')
    M = [[scope.w(mslices[k][0]), scope.w(mslices[k][C])] for k in (0, 1)]
    if [m0, m1] != M:
        raise Skip(f'{name}: mask action entries {m0} {m1} vs {M}')
    A = mat([mat(sources[0]), mat(sources[1])])
    x = mat(sources[2])
    P = mat([mat([l2[0], r2[0]]), mat([l2[1], r2[1]])])
    h = mat([l2[2], r2[2]])
    # The helper rows are members of the helper families at the branch's index.
    fams, hfacts, sel = [], [], None
    for term in (l2[2], r2[2]):
        m = re.fullmatch(rf'\({re.escape(scope.name)}\.w_(\d+)_0 ctx\)', term)
        if not m or not scope.kind(int(m.group(1))).startswith('FamilyGet'):
            raise Skip(f'{name}: helper {term}')
        node = int(m.group(1))
        f = fact(node)
        text = scope.fields[f.split('.')[1]][1]
        mm = re.match(r'MxxRuntime\.familyGet(?:Static|Dynamic) \((\S+ ctx)\) (\(.*\)) \(\S+ ctx\)$', text)
        if not mm:
            raise Skip(f'{name}: helper fact {text}')
        sel = mm.group(2) if sel is None else sel
        if mm.group(2) != sel:
            raise Skip(f'{name}: helper indices differ')
        fams.append(f'({mm.group(1)})')
        hfacts.append(f)
    bm = mat([mat(b0), mat(b1)])
    Mm = mat([mat(M[0]), mat(M[1])])
    rx = mat([l1[2], r1[2]])
    X, Y, xproof, yproof = [], [], [], []
    for b in (0, 1):
        virtual_x = f'MxxExponentLut.pairMul {rx} (stackDigits (decOf L hm) ({mat(b0)} {b}) ({mat(b1)} {b}))'
        virtual_y = f'MxxExponentLut.pairMul {h} (stackDigits (decOf L hm) ({mat(M[0])} {b}) ({mat(M[1])} {b}))'
        if b in xs:
            X.append(scope.w(*xs[b]))
            xproof.append(f'    · exact actX 2 {b} {fact(xs[b][0])}')
            Y.append(scope.w(*ys[b]))
            yproof.append(f'    · exact actY 2 {b} {fact(ys[b][0])}')
        else:
            X.append(f'({virtual_x})')
            xproof.append('    · rfl')
            Y.append(f'({virtual_y})')
            yproof.append('    · rfl')
    header, _ = facts_header(scope, binders, outputs)
    extra_stmt, extra_open, extra_proof = '', '', ''
    if outs is not None:
        def first_arg(o):
            if scope.kind(o[0]) != 'MatrixBinary(Add)':
                raise Skip(f'{name}: carried output {o}')
            return scope.args(o[0])
        rarg = [scope.w(*first_arg(outs[b])[0]) for b in (0, 1)]
        karg, kslice = [], []
        for o in outs[2:6]:
            a, sl = first_arg(o)
            karg.append(scope.w(*a))
            kslice.append(sl)
        nxt = [scope.w(*o) for o in outs[6:10]]
        Kexpr = f'(fun k j ↦ MxxExponentLut.pairMul ({P} k) (stackDigits (decOf L hm) ({Mm} 0 j) ({Mm} 1 j)))'
        extra_stmt = f''' ∧
      LutState.keys outputs = {mat([mat(karg[0:2]), mat(karg[2:4])])} + {Kexpr} ∧
      LutState.rows outputs = {mat(rarg)} + (fun j ↦ {mat(Y)} j + {mat(X)} j) ∧
      LutState.next outputs = {mat([mat(nxt[0:2]), mat(nxt[2:4])])}'''
        extra_open = 'refine ⟨?_, ?_, ?_, ?_⟩\n  '
        kproof = []
        for idx, (k, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            kproof.append(f'    · exact congrArg (MxxRuntime.matrixAdd {karg[idx]}) '
                          f'(actY {k} {j} {fact(kslice[idx][0])})')
        if 'hout' not in scope.fields:
            raise Skip(f'{name}: no output fact')
        out_fact = f'F{scope.fields["hout"][0]}.hout'
        extra_proof = f'''
  · rw [{out_fact}]
    funext k j
    fin_cases k <;> fin_cases j
{chr(10).join(kproof)}
  · rw [{out_fact}]
    funext j
    fin_cases j <;> rfl
  · rw [{out_fact}]
    rfl'''
    lane1 = f'(fun i t ↦ {act1["lane_scope"]}.lane hL hm ({act1["lane_fact"]} i) t)'
    lane2 = f'(fun i t ↦ {act2["lane_scope"]}.lane hL hm ({act2["lane_fact"]} i) t)'
    gets1 = ' '.join(fact(g) for g in act1['gets'])
    gets2 = ' '.join(fact(g) for g in act2['gets'])
    step1 = f'(fun i current next hi h ↦ {act1["step_scope"]}.step hi h)'
    step2 = f'(fun i current next hi h ↦ {act2["step_scope"]}.step hi h)'
    route_proof = '\n'.join(f'    · exact {route_facts[k][i]}' for k in (0, 1) for i in (0, 1))
    routex_proof = '\n'.join(f'    · exact {route_facts[2][i]}' for i in (0, 1))
    mproof = '\n'.join(f'    · exact {fact(mslices[k][j])}' for k in (0, 1) for j in (0, C))
    body = f'''
/-- The LUT branch `{name}`. -/
theorem {name} {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = {C})
    {{G : ExactMatrix modulus_0 8 1 {C}}} (hG : gadgetMatrixRuns backend 4096 {C} G)
    (hodd : Odd ({index}).toNat) {{sm sp μ : ErrorPoly 8}} {{B : Nat}}
    (henc : Rel sm {A} (fun j ↦ reducePoly modulus_0 8 (μ * unitPair sp j) • G) {x} B)
    {{Bh : Nat}} (hhelp : ∀ pos : Fin _, ((pos : Nat) : Int) = {sel} → Rel sm {P}
      (fun j ↦ reducePoly modulus_0 8 (unitPair (substitution ({index}).toNat hodd sm) j) • G)
      ![{fams[0]} pos, {fams[1]} pos] Bh) :
    Rel sm (fun k j ↦ MxxExponentLut.pairMul ({P} k) (stackDigits (decOf L hm) ({Mm} 0 j) ({Mm} 1 j)))
      (fun j ↦ reducePoly modulus_0 8 (substitution ({index}).toNat hodd μ) •
        (reducePoly modulus_0 8 (substitution ({index}).toNat hodd sp) • {bm} 0 j + {bm} 1 j))
      (fun j ↦ {mat(Y)} j + {mat(X)} j)
      (({C} + {C}) * 8 * Bh * (L.base / 2) + ({C} + {C}) * 8 * B * (L.base / 2)){extra_stmt} := by
  have F := {scope.name}.facts ctx hbody
@@FACTS@@
  obtain ⟨p0, hp0, e0⟩ := familyGetDynamic_pos {hfacts[0]}
  obtain ⟨p1, hp1, e1⟩ := familyGetDynamic_pos {hfacts[1]}
  have hp : p1 = p0 := Fin.ext (by omega)
  have hhelp' : Rel sm {P}
      (fun j ↦ reducePoly modulus_0 8 (unitPair (substitution ({index}).toNat hodd sm) j) • G)
      {h} Bh := by
    rw [e0, e1, hp]
    exact hhelp p0 hp0
  have actX := action3_slice (by norm_num) (decOf L hm) {mat(l1)} {mat(r1)} {mat(b0)} {mat(b1)}
    {lane1} {gets1} {step1} {act1["loop_fact"]}
  have actY := action3_slice (by norm_num) (decOf L hm) {mat(l2)} {mat(r2)} {mat(m0)} {mat(m1)}
    {lane2} {gets2} {step2} {act2["loop_fact"]}
  {extra_open}refine lut_branch_facts (X := {mat(X)}) (Y := {mat(Y)}) (A := {A}) (x := {x})
    (rA := {mat([mat(routed[0]), mat(routed[1])])}) (rx := {rx}) (P := {P}) (h := {h}) (M := {Mm})
    (by norm_num) (by norm_num [modulus_0])
    (by norm_num) L hL hexact hm hG (by norm_num : (8 : Nat) = 2 ^ 3) hodd henc
    (fun k i ↦ ?_) (fun i ↦ ?_) {bm} hhelp'
    {lane1} {gets1} {step1} {act1["loop_fact"]}
    (fun k j ↦ ?_) (fun j ↦ ?_)
    {lane2} {gets2} {step2} {act2["loop_fact"]}
    (fun j ↦ ?_)
  · fin_cases k <;> fin_cases i
{route_proof}
  · fin_cases i
{routex_proof}
  · fin_cases k <;> fin_cases j
{mproof}
  · fin_cases j
{chr(10).join(xproof)}
  · fin_cases j
{chr(10).join(yproof)}{extra_proof}
'''
    for k in re.findall(r'\bF(\d+)\.', body):
        used.add(int(k))
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    info = dict(A=A, x=x, P=P, h=h, sel=sel, fams=fams, index=index, bm=bm, Y=mat(Y), X=mat(X),
                Mm=Mm, nexts=None)
    switch = ''
    if outs is None:
        rA = mat([mat(routed[0]), mat(routed[1])])
        sw_used = set()
        for k in re.findall(r'\bF(\d+)\.', lane1 + gets1 + act1['loop_fact'] + route_proof + mproof):
            sw_used.add(int(k))
        sw_facts = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(sw_used))
        switch = f'''
/-- The switched key blocks of the LUT branch `{name}`. -/
theorem {name}_switch {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {Mm} = fun k j ↦ MxxExponentLut.pairMul (fun i ↦ ringAutomorphism ({index}).toNat ({A} k i))
      (stackDigits (decOf L hm) ({bm} 0 j) ({bm} 1 j)) := by
  have F := {scope.name}.facts ctx hbody
{sw_facts}
  have hrA : ∀ k i, ringAutomorphismRuns ({index}) ({A} k i) ({rA} k i) := by
    intro k i
    fin_cases k <;> fin_cases i
{route_proof}
  refine (action_key_facts (A' := {Mm}) (by norm_num) (decOf L hm) {rA} {rx} {mat(b0)} {mat(b1)}
    {lane1} {gets1} {step1} {act1["loop_fact"]} (fun k j ↦ ?_)).trans ?_
  · fin_cases k <;> fin_cases j
{mproof}
  · funext k j
    rw [show {rA} k = ![{rA} k 0, {rA} k 1] from (pair_eta _).symm, routed_eq hrA k]
    try rfl
'''
        kslices = {k: scope.slices((ysrc[0], k)) for k in (0, 1)}
        if all(sorted(kslices[k]) == [0, C] for k in (0, 1)):
            Kw = mat([mat([scope.w(kslices[k][0]), scope.w(kslices[k][C])]) for k in (0, 1)])
            kproof = '\n'.join(f'  · exact {fact(kslices[k][j])}' for k in (0, 1) for j in (0, C))
            mk_used = set()
            for k in re.findall(r'\bF(\d+)\.', lane2 + gets2 + act2['loop_fact'] + kproof):
                mk_used.add(int(k))
            mk_facts = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(mk_used))
            switch += f'''
/-- The masked key blocks of the LUT branch `{name}`. -/
theorem {name}_maskkey {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {Kw} = fun k j ↦ MxxExponentLut.pairMul ({P} k) (stackDigits (decOf L hm) ({Mm} 0 j) ({Mm} 1 j)) := by
  have F := {scope.name}.facts ctx hbody
{mk_facts}
  refine action_key_facts (A' := {Kw}) (by norm_num) (decOf L hm) {P} {h} {mat(m0)} {mat(m1)}
    {lane2} {gets2} {step2} {act2["loop_fact"]} (fun k j ↦ ?_)
  fin_cases k <;> fin_cases j
{kproof}
'''
            info['maskkey'] = Kw
    if outs is not None:
        info['next_facts'] = []
        for o in outs[6:10]:
            f = fact(o[0])
            text = scope.fields[f.split('.')[1]][1]
            mm = re.match(r'MxxRuntime\.familyGetDynamic \((\S+ ctx)\) \((\S+ ctx)\) \(\S+ ctx\)$', text)
            if not mm:
                raise Skip(f'{name}: next read {text}')
            info['next_facts'].append((f, f'({mm.group(1)})', f'({mm.group(2)})'))
    return body.replace('@@FACTS@@', facts_lines).rstrip() + '\n' + switch, info


def split_pairs(text):
    """The elements of a nested pair `(a, (b, (c, ())))`."""
    items = []
    t = text.strip()
    while t != '()':
        assert t[0] == '(' and t[-1] == ')', t
        inner = t[1:-1]
        depth = 0
        for k, ch in enumerate(inner):
            if ch in '([':
                depth += 1
            elif ch in ')]':
                depth -= 1
            elif ch == ',' and depth == 0:
                items.append(inner[:k].strip())
                t = inner[k + 1:].strip()
                break
        else:
            raise Skip(f'unparsed tuple {t[:80]}')
    return items


def balanced(text, start):
    """The balanced parenthesized expression of `text` starting at `start`."""
    depth = 0
    for e in range(start, len(text)):
        if text[e] == '(':
            depth += 1
        elif text[e] == ')':
            depth -= 1
            if depth == 0:
                return text[start:e + 1], e + 1
    raise Skip('unbalanced')


def loop_bounds(text):
    """The count, initial and final tuples of an `IterRuns` fact."""
    k = text.index('(Int.toNat ')
    count_text, e = balanced(text, k)
    expr = count_text[len('(Int.toNat '):-1]
    while True:
        new = re.sub(r'Int\.fdiv \(([^()]*)\) \(([^()]*)\)', r'((\1) // (\2))', expr)
        new = re.sub(r'Int\.fmod \(([^()]*)\) \(([^()]*)\)', r'((\1) % (\2))', new)
        if new == expr:
            break
        expr = new
    count = max(0, eval(expr, {}))
    init_text, e = balanced(text, e + 1)
    final_text, _ = balanced(text, e + 1)
    return count, split_pairs(init_text), split_pairs(final_text)


def loop_tuple(text, body_name):
    """The inputs tuple a loop fact passes to its body scope."""
    start = text.index(f'=> {body_name} backend hashModel params ')
    k = text.index('(', start + len(f'=> {body_name} backend hashModel params '))
    depth = 0
    for e in range(k, len(text)):
        if text[e] == '(':
            depth += 1
        elif text[e] == ')':
            depth -= 1
            if depth == 0:
                return split_pairs(text[k:e + 1])
    raise Skip('unbalanced loop tuple')


def to_parent(term, body_name, binder, elements, ivar):
    """A body-scope term as the parent sees it at iteration `ivar`."""
    def repl(m):
        node, port = int(m.group(1)), int(m.group(2))
        d = DEFS[body_name][(node, port)]
        mm = re.fullmatch(r'ctx\.inputs((?:\.2)*)\.1', d)
        if mm:
            return elements[mm.group(1).count('.2')]
        if 'ctx.' in d and f'{body_name}.w_' not in d:
            raise Skip(f'body wire {node} is not closed: {d}')
        d = re.sub(rf'\b{binder}\b', ivar, d)
        return to_parent(d, body_name, binder, elements, ivar)
    return re.sub(rf'\({re.escape(body_name)}\.w_(\d+)_(\d+) ctx\)', repl, term)


def emit_lut_total(name, ps, rows, last_name, last, body_name, body, loop, binders, outputs):
    """A whole LUT: the branch loop `loop` of `ps` with body `body_name`, then the last branch."""
    used = set()

    def fact(node, needle=None):
        f, k = ps.fact(node, needle)
        used.add(k)
        return f
    loop_fact = fact(loop, 'IterRuns')
    text = ps.fields[loop_fact.split('.')[1]][1]
    elements = loop_tuple(text, body_name)
    m = re.search(r'\(Int\.toNat \((\d+)\)\) ', text)
    W = int(m.group(1)) + 1
    m = re.search(r'\(Int\.toNat \(\d+\)\) (\(.*\)) (\(.*\))$', text)
    init = split_pairs(m.group(1))
    final = split_pairs(m.group(2))
    binder = binders[body_name][-1]
    tp = lambda t, iv='i': re.sub(rf'\b{binder}\b', iv, to_parent(t, body_name, binder, elements, iv))
    index = tp(body['index'])
    sel = tp(body['sel'])
    P = tp(body['P'])
    fams = [tp(f) for f in body['fams']]
    nf = body['next_facts']
    famN = [tp(f[1]) for f in nf]
    # The index of the next read is `base + (i + 1)`.
    idx_text = DEFS[body_name]
    base = None
    for f in nf:
        mm = re.fullmatch(rf'\({re.escape(body_name)}\.w_(\d+)_0 ctx\)', f[2])
        d = DEFS[body_name][(int(mm.group(1)), 0)]
        m2 = re.fullmatch(rf'\(\({re.escape(body_name)}\.w_(\d+)_0 ctx\) \+ \({re.escape(body_name)}\.w_(\d+)_0 ctx\)\)', d)
        if not m2:
            raise Skip(f'{name}: next index {d}')
        b = tp(f'({body_name}.w_{m2.group(1)}_0 ctx)')
        base = b if base is None else base
        if b != base:
            raise Skip(f'{name}: next bases differ')
    bAt = (f'(fun i ↦ ![![familyAtInt {famN[0]} ({base} + (i : Int)), familyAtInt {famN[1]} ({base} + (i : Int))], '
           f'![familyAtInt {famN[2]} ({base} + (i : Int)), familyAtInt {famN[3]} ({base} + (i : Int))]])')
    # The initial next ciphertext reads.
    init_next = []
    init_idx = []
    for e in init[6:10]:
        mm = re.fullmatch(rf'\({re.escape(ps.name)}\.w_(\d+)_0 ctx\)', e)
        if not mm:
            raise Skip(f'{name}: initial next {e}')
        fn = fact(int(mm.group(1)))
        init_next.append(fn)
        ftext = ps.fields[fn.split('.')[1]][1]
        mi = re.match(r'MxxRuntime\.familyGetDynamic (\(\S+ ctx\)) (\(\S+ ctx\)) ', ftext)
        init_idx.append(mi.group(2) if mi else None)
    # A single-branch LUT reads its branch at the initial index, which may carry an offset that the
    # (never executed) body does not see: read the branch there.
    rebased = False
    if W == 1 and init_idx[0] is not None and init_idx[0] != base and all(x == init_idx[0] for x in init_idx):
        base = init_idx[0]
        rebased = True
        bAt = (f'(fun i ↦ ![![familyAtInt {famN[0]} ({base} + (i : Int)), familyAtInt {famN[1]} ({base} + (i : Int))], '
               f'![familyAtInt {famN[2]} ({base} + (i : Int)), familyAtInt {famN[3]} ({base} + (i : Int))]])')
    header, idx = facts_header(ps, binders, outputs)
    fam_type = None
    for f in body['fams']:
        mm = re.fullmatch(rf'\({re.escape(body_name)}\.w_(\d+)_(\d+) ctx\)', f)
        fam_type = TYPES[body_name][(int(mm.group(1)), int(mm.group(2)))]
    rowsT = f'(fun j ↦ {mat(final[0:2])} j + ({last["Y"]} j + {last["X"]} j))'
    keysT = f'({mat([mat(final[2:4]), mat(final[4:6])])} + (fun k j ↦ MxxExponentLut.pairMul ({last["P"]} k) (stackDigits (decOf L hm) ({last["Mm"]} 0 j) ({last["Mm"]} 1 j))))'
    idx_i = index.replace('(Int.ofNat i)', '(Int.ofNat i)')
    sel_i = sel
    body_ctx = f'(⟨_, w⟩ : {body_name}.Ctx backend hashModel params {" ".join(binders[body_name][:-1])} i)'
    next_proof = '\n'.join(f'      · exact familyGetDynamic_at ({body_name}.facts {body_ctx} hb).c{f[0][1:].split(".")[0]}.{f[0].split(".")[1]}'
                           for f in nf)
    if rebased:
        init_proof = '\n'.join(f'    · exact (familyGetDynamic_at {f}).trans (by simp)' for f in init_next)
    else:
        init_proof = '\n'.join(f'    · exact familyGetDynamic_at {f}' for f in init_next)
    last_index = last['index']
    keysT0 = keysT
    defs, ref = named(name, ps, binders, [
        ('A', KEY, last['A']), ('x', ROW, last['x']),
        ('P', f'Nat → {KEY}', f'fun i ↦ {P}'), ('fam0', fam_type, fams[0]), ('fam1', fam_type, fams[1]),
        ('index', 'Nat → Int', f'fun i ↦ {idx_i}'), ('sel', 'Nat → Int', f'fun i ↦ {sel_i}'),
        ('bAt', f'Nat → {KEY}', bAt), ('key', KEY, keysT, 'L'), ('row', ROW, rowsT, 'L')])
    text_out = f'''
/-- The LUT `{name}`: the branch loop `{body_name}` and the last branch `{last_name}`. -/
theorem {name} {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = {C})
    {{G : ExactMatrix modulus_0 8 1 {C}}} (hG : gadgetMatrixRuns backend 4096 {C} G)
    (hodd : ∀ i : Nat, i < {W} → Odd ({ref["index"]} i).toNat) {{sm sp μ : ErrorPoly 8}} {{B : Nat}}
    (henc : Rel sm {ref["A"]} (fun j ↦ reducePoly modulus_0 8 (μ * unitPair sp j) • G) {ref["x"]} B)
    {{Bh : Nat}} (hhelp : ∀ i : Nat, (hi : i < {W}) → ∀ pos : Fin _, ((pos : Nat) : Int) = {ref["sel"]} i →
      Rel sm ({ref["P"]} i)
        (fun j ↦ reducePoly modulus_0 8 (unitPair (substitution ({ref["index"]} i).toNat (hodd i hi) sm) j) • G)
        ![{ref["fam0"]} pos, {ref["fam1"]} pos] Bh) :
    Rel sm {ref["key"]}
      (∑ i : Fin {W}, branchTarget ({ref["index"]} i) sp μ ({ref["bAt"]} i))
      {ref["row"]}
      ({W} * (({C} + {C}) * 8 * Bh * (L.base / 2) + ({C} + {C}) * 8 * B * (L.base / 2))) := by
  have F := {ps.name}.facts ctx hbody
@@FACTS@@
  refine lut_total' (W := {W}) {bAt} (fun i ↦ {idx_i}) sp μ ?_ ?_ ?_
    (fun i current next hi hrun ↦ ?_) {loop_fact} (by norm_num) ?_ rfl
  · funext j
    fin_cases j <;> rfl
  · funext k j
    fin_cases k <;> fin_cases j <;> rfl
  · funext r j
    fin_cases r <;> fin_cases j
{init_proof}
  · obtain ⟨w, hb⟩ := hrun
    have hB := lutbody_{body_name} (ctx := {body_ctx}) hb hL hexact hm hG (hodd i (by omega)) henc
      (hhelp i (by omega))
    refine ⟨_, _, ?_, hB.2.1, hB.2.2.1, ?_⟩
    · rw [← branchTarget_eq (hodd i (by omega))]
      exact hB.1
    · rw [hB.2.2.2]
      funext r j
      fin_cases r <;> fin_cases j
{next_proof}
  · rw [← branchTarget_eq (hodd {W - 1} (by norm_num))]
    exact {last_name} ctx hbody hL hexact hm hG (hodd {W - 1} (by norm_num)) henc
      (hhelp {W - 1} (by norm_num))
'''
    houtk = FIELDS[body_name]['hout'][0]
    final_tuple = '(' + ', '.join(final) + ', ())'
    klast = (f'(fun k j ↦ MxxExponentLut.pairMul ({last["P"]} k) (stackDigits (decOf L hm) '
             f'({last["Mm"]} 0 j) ({last["Mm"]} 1 j)))')
    key_out = f'''
/-- The key of the LUT `{name}`: the canonical keys of its branches. -/
theorem {name}_key {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {ref["key"]} = ∑ i : Fin {W}, lutBranchKey (decOf L hm) ({ref["index"]} i) {ref["A"]}
      ({ref["bAt"]} i) ({ref["P"]} i) := by
  have F := {ps.name}.facts ctx hbody
@@FACTS@@
  show LutState.keys {final_tuple} + {klast} = _
  refine lut_keys_total (W := {W}) {bAt}
    (fun i b ↦ lutBranchKey (decOf L hm) ({ref["index"]} i) {ref["A"]} b ({ref["P"]} i)) ?_ ?_
    (fun i current next hi hrun ↦ ?_) {loop_fact} (by norm_num) ?_
  · funext k j
    fin_cases k <;> fin_cases j <;> rfl
  · funext r j
    fin_cases r <;> fin_cases j
{init_proof}
  · obtain ⟨w, hb⟩ := hrun
    refine ⟨lutkey_{body_name} (ctx := {body_ctx}) hb hL hm, ?_⟩
    rw [({body_name}.facts {body_ctx} hb).c{houtk}.hout]
    funext r j
    fin_cases r <;> fin_cases j
{next_proof.replace('      · exact', '    · exact')}
  · rw [{last_name}_switch ctx hbody hL hm]
    rfl
'''
    if 'maskkey' in last:
        key_out += f'''
/-- The key of the LUT `{name}` as its materialized wires. -/
theorem {name}_keywires {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {ref["key"]} = {mat([mat(final[2:4]), mat(final[4:6])])} + {last["maskkey"]} := by
  rw [{last_name}_maskkey ctx hbody hL hm]
'''
    text_out = text_out + key_out
    if rebased:
        # No branch-loop iteration: its step obligations are vacuous.
        text_out = re.sub(r'^  · obtain ⟨w, hb⟩ := hrun\n.*?(?=^  · rw \[)', '  · exact absurd hi (by norm_num)\n',
                          text_out, flags=re.S | re.M)
    for k in re.findall(r'\bF(\d+)\.', text_out):
        used.add(int(k))
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    return defs + text_out.replace('@@FACTS@@', facts_lines)


def emit_sum_total(name, ps, rows, binders, outputs):
    """A member sum: a loop over members `1 ..` added to member `0`, rows at its ports 4, 5."""
    loop = rows[0][0]
    if rows != [(loop, 4), (loop, 5)] or not ps.kind(loop).startswith('SequentialLoop'):
        raise Skip(f'{name}: sum rows {rows}')
    used = set()

    def fact(node, needle=None):
        f, k = ps.fact(node, needle)
        used.add(k)
        return f
    loop_fact = fact(loop, 'IterRuns')
    text = ps.fields[loop_fact.split('.')[1]][1]
    body_name = re.search(r'=> (\S+) backend', text).group(1)
    count, init, final = loop_bounds(text)
    outs = OUTS[body_name]
    if len(outs) != 6:
        raise Skip(f'{name}: body outputs {outs}')
    sb = Scope(body_name, [], {})
    members = []
    for o in outs:
        d = DEFS[body_name][o]
        mm = re.fullmatch(rf'MxxRuntime\.matrixAdd \(({re.escape(body_name)}\.w_\d+_\d+) ctx\) '
                          rf'\(({re.escape(body_name)}\.w_\d+_\d+) ctx\)', d)
        if not mm:
            raise Skip(f'{name}: body output {d}')
        members.append(f'({mm.group(2)} ctx)')
    header, _ = facts_header(ps, binders, outputs)
    bidx = ' '.join(binders[body_name][:-1])
    sum_header = header
    bctx = f'{body_name}.Ctx backend hashModel params {bidx} i'
    elements = [re.sub(r'\bcurrent\b', 'cur', e) for e in loop_tuple(text, body_name)]
    tuple_ = ''.join(f'({e}, ' for e in elements) + '()' + ')' * len(elements)
    carried = re.search(r'\(current next : (.*?)\) =>', text).group(1)
    cterm = f'(⟨{tuple_}, w⟩ : {bctx})'
    key_raw = mat([mat(members[0:2]), mat(members[2:4])])
    row_raw = mat(members[4:6])
    members = [m_.replace(' ctx)', f' {cterm})') for m_ in members]
    Km = mat([mat(members[0:2]), mat(members[2:4])])
    Rm = mat(members[4:6])
    SUMS.append(dict(name=name, ps=ps.name, body=body_name, count=count, header=None,
                     init_key=mat([mat(init[0:2]), mat(init[2:4])]), init_row=mat(init[4:6]),
                     key=Km, row=Rm, final_key=mat([mat(final[0:2]), mat(final[2:4])]),
                     final_row=mat(final[4:6]), bidx=bidx, bctx=bctx, bout=outputs[body_name],
                     tuple=tuple_, carried=carried, cterm=cterm, key_raw=key_raw,
                     row_raw=row_raw))
    text_out = f'''
/-- The member sum `{name}` (body `{body_name}`, {count + 1} members). -/
theorem {name} {header}
    {{sm : ErrorPoly 8}} (T : Nat → Fin 2 → ExactMatrix modulus_0 8 1 {C}) {{B : Nat}}
    (hfirst : Rel sm {mat([mat(init[0:2]), mat(init[2:4])])} (T 0) {mat(init[4:6])} B)
    (hmember : ∀ i, i < {count} → ∀ (cur : {carried}) (w : {body_name}.Witness)
      {{o : {outputs[body_name]}}},
      {body_name}.body backend hashModel params {bidx} i {tuple_} o w →
      Rel sm {Km} (T (i + 1)) {Rm} B) :
    Rel sm {mat([mat(final[0:2]), mat(final[2:4])])} (∑ m : Fin {count + 1}, T m) {mat(final[4:6])}
      ({count + 1} * B) := by
  have F := {ps.name}.facts ctx hbody
@@FACTS@@
  refine rel_sum_loop (count := {count}) T hfirst (fun i current next hi hrun ↦ ?_) {loop_fact}
  obtain ⟨w, hb⟩ := hrun
  have hout := ({body_name}.facts (⟨_, w⟩ : {bctx}) hb).c{max_c(body_name)}.hout
  refine ⟨_, _, hmember i hi current w hb, ?_, ?_⟩
  · rw [hout]
    funext k j
    fin_cases k <;> fin_cases j <;> rfl
  · rw [hout]
    funext j
    fin_cases j <;> rfl
'''
    for k in re.findall(r'\bF(\d+)\.', text_out):
        used.add(int(k))
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    SUMS[-1]['header'] = sum_header
    return text_out.replace('@@FACTS@@', facts_lines)


def emit_buckets():
    """A member sum whose members are PRF slots with one-hot selectors (a PBC bucket)."""
    out = []
    for sm_ in SUMS:
        first = [p for p in PRODUCTS if p['kind'] == 'MulPrivate' and p['scope'] == sm_['ps'] and
                 p['key'] == sm_['init_key'] and p['row'] == sm_['init_row']]
        member = [p for p in PRODUCTS if p['kind'] == 'MulPrivate' and p['scope'] == sm_['body'] and
                  p['key'] == sm_['key_raw'] and p['row'] == sm_['row_raw']]
        if len(first) != 1 or len(member) != 1:
            continue
        P0, P1 = first[0]['name'], member[0]['name']
        pubs = {}
        for P in (P0, P1):
            pp = next(p for p in PRODUCTS if p['name'] == P)
            q = [x for x in PRODUCTS if x['kind'] == 'MulPublic' and x['scope'] == pp['scope'] and
                 x['key'] == pp['A'] and x['row'] == pp['x']]
            if len(q) != 1:
                break
            pubs[P] = q[0]['name']
        else:
            Q0, Q1 = pubs[P0], pubs[P1]
            n = sm_['count'] + 1
            slot_bound = f'(({C} + {C}) * 8 * ((({C} + {C}) * 8 * Ba * (L.base / 2) + K * Bs)) * (L.base / 2) + 8 * 1 * BB)'
            out.append(f'''
/-- The PBC bucket `{sm_["name"]}`: slot `0` (`slot_{P0}`) and slots `i + 1` (`slot_{P1}`), with
one-hot selectors. -/
theorem bucket_{sm_["name"]} {sm_["header"]}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = {C})
    {{G : ExactMatrix modulus_0 8 1 {C}}} (hG : gadgetMatrixRuns backend 4096 {C} G)
    {{sm tp acc : ErrorPoly 8}} {{Ba Bs K BB : Nat}} (α : Nat → ErrorPoly 8) (sel : Nat → Int)
    (hα : ∀ i, SmulGain (α i) K) (hαacc : ∀ i, polyNorm (α i * acc) ≤ 1)
    (hpub : Rel sm ({Q0}.Aa ctx) (fun j ↦ reducePoly modulus_0 8 (α 0 * unitPair sm j) • G)
      ({Q0}.ca ctx) Ba)
    (hacc : Rel sm ({Q0}.As ctx) (fun j ↦ reducePoly modulus_0 8 (acc * unitPair tp j) • G)
      ({Q0}.cs ctx) Bs)
    (hpay : {Q0}.payload ctx = fun _ _ ↦ reducePoly modulus_0 8 (α 0))
    {{eB : Fin 2 → ErrorMatrix 8 1 {C}}}
    (hrhs : ∀ j, reducePoly modulus_0 8 tp • {P0}.top ctx j + {P0}.bot ctx j =
      reducePoly modulus_0 8 ((sel 0 : ErrorPoly 8) * unitPair tp j) • G +
        reduceMatrix modulus_0 8 1 {C} (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB)
    (hslots : ∀ i, i < {sm_["count"]} → ∀ (cur : {sm_["carried"]}) (w : {sm_["body"]}.Witness)
      {{o : {sm_["bout"]}}},
      {sm_["body"]}.body backend hashModel params {sm_["bidx"]} i {sm_["tuple"]} o w →
      Rel sm ({Q1}.Aa {sm_["cterm"]}) (fun j ↦ reducePoly modulus_0 8 (α (i + 1) * unitPair sm j) • G)
        ({Q1}.ca {sm_["cterm"]}) Ba ∧
      Rel sm ({Q1}.As {sm_["cterm"]}) (fun j ↦ reducePoly modulus_0 8 (acc * unitPair tp j) • G)
        ({Q1}.cs {sm_["cterm"]}) Bs ∧
      {Q1}.payload {sm_["cterm"]} = (fun _ _ ↦ reducePoly modulus_0 8 (α (i + 1))) ∧
      ∃ eB : Fin 2 → ErrorMatrix 8 1 {C}, (∀ j, CoeffBound (eB j) BB) ∧
        ∀ j, reducePoly modulus_0 8 tp • {P1}.top {sm_["cterm"]} j + {P1}.bot {sm_["cterm"]} j =
          reducePoly modulus_0 8 ((sel (i + 1) : ErrorPoly 8) * unitPair tp j) • G +
            reduceMatrix modulus_0 8 1 {C} (eB j))
    {{k : Fin {n}}} (hk : sel k = 1) (hother : ∀ i : Fin {n}, i ≠ k → sel i = 0) :
    Rel sm {sm_["final_key"]} (fun j ↦ reducePoly modulus_0 8 ((α k * acc) * unitPair tp j) • G)
      {sm_["final_row"]} ({n} * {slot_bound}) := by
  have h := {sm_["name"]} ctx hbody
    (fun i j ↦ reducePoly modulus_0 8 ((sel i : ErrorPoly 8) * (α i * acc) * unitPair tp j) • G)
    (slot_{P0} ctx hbody hL hexact hm hG (hα 0) (hαacc 0) hpub hacc hpay hrhs heB)
    (fun i hi cur w o hb ↦ by
      obtain ⟨h1, h2, h3, eB', heB', hrhs'⟩ := hslots i hi cur w hb
      exact slot_{P1} {sm_["cterm"]} hb hL hexact hm hG (hα (i + 1)) (hαacc (i + 1)) h1 h2 h3
        hrhs' heB')
  refine Rel.target_eq h (funext fun j ↦ ?_)
  rw [Finset.sum_apply, Finset.sum_eq_single k]
  · beta_reduce
    rw [hk, Int.cast_one, one_mul]
  · intro i _ hi
    beta_reduce
    rw [hother i hi, Int.cast_zero, zero_mul, zero_mul, map_zero, zero_smul]
  · intro h
    exact absurd (Finset.mem_univ k) h
''')
    return out


def main():
    package = Path(sys.argv[1])
    lowering = int(sys.argv[2])
    out_name = sys.argv[3]
    normalized = '--normalized-public' in sys.argv[4:]
    gdir = package / 'generated'
    proof_dir = package / 'proof'
    scopes = json.loads((package / 'scopes.json').read_text())
    trace = json.loads((package / 'trace.json').read_text())
    fields, binders, outputs = load_facts(gdir)
    FIELDS.update(fields)
    cache = {}

    def scope(name):
        if name not in cache:
            cache[name] = Scope(name, scopes[f'{STAGE}/{name}'], fields)
        return cache[name]
    pieces, skipped = [], []
    seen, bodies = set(), {}
    for entry in trace:
        if entry['lowering'] != lowering:
            continue
        kind = entry['step'].split(' ')[0]
        if normalized and kind != 'MulPublic':
            continue
        if kind == 'Lut':
            vals = [entry['values'].get('row.0'), entry['values'].get('row.1')]
            rows = {b: tuple(v[1:]) for b, v in enumerate(vals) if isinstance(v, list)}
            names = {v[0] for v in vals if isinstance(v, list)}
            if len(names) != 1:
                skipped.append((entry['output'], kind, 'rows'))
                continue
            (sname,) = names
            key = (sname, min(r[0] for r in rows.values()))
            if key in seen:
                continue
            seen.add(key)
            try:
                ps = scope(sname)
                last_name = f'lut_{sname}_{key[1]}'
                text_last, last = emit_lut_branch(last_name, ps, rows, proof_dir, binders, outputs)
                group = [text_last]
                r = next(iter(rows.values()))
                (loop, _), _ = ps.args(r[0])
                loop_fact, _ = ps.fact(loop, 'IterRuns')
                body_name = re.search(r'=> (\S+) backend', ps.fields[loop_fact.split('.')[1]][1]).group(1)
                outs = OUTS[body_name]
                if body_name not in bodies:
                    bodies[body_name] = emit_lut_branch(f'lutbody_{body_name}', scope(body_name),
                                                        {0: outs[0], 1: outs[1]}, proof_dir,
                                                        binders, outputs, outs=outs)
                    group.append(bodies[body_name][0])
                    group.append(emit_lut_body_key(f'lutkey_{body_name}', scope(body_name), binders,
                                                   outputs, proof_dir, three=True))
                group.append(emit_lut_total(f'luttotal_{sname}_{key[1]}', ps, rows, last_name, last,
                                            body_name, bodies[body_name][1], loop, binders, outputs))
                pieces.append(''.join(group))
            except Skip as e:
                skipped.append((entry['output'], kind, str(e)))
            continue
        if kind == 'Sum':
            vals = [entry['values'].get('row.0'), entry['values'].get('row.1')]
            if any(not isinstance(v, list) for v in vals) or vals[0][0] != vals[1][0]:
                skipped.append((entry['output'], kind, 'rows'))
                continue
            key = (vals[0][0], vals[0][1])
            if key in seen:
                continue
            seen.add(key)
            try:
                pieces.append(emit_sum_total(f'sum_{vals[0][0]}_{vals[0][1]}', scope(vals[0][0]),
                                             [tuple(v[1:]) for v in vals], binders, outputs))
            except Skip as e:
                skipped.append((entry['output'], kind, str(e)))
            continue
        if kind not in ('MulPublic', 'MulPrivate'):
            continue
        rows = [entry['values'].get('row.0'), entry['values'].get('row.1')]
        if any(not isinstance(r, list) for r in rows) or rows[0][0] != rows[1][0]:
            skipped.append((entry['output'], kind, 'rows'))
            continue
        sname = rows[0][0]
        key = (sname, rows[0][1])
        if key in seen:
            continue
        seen.add(key)
        name = f'{"scaled_site" if normalized else "site"}_{sname}_{rows[0][1]}'
        try:
            raw_factor = 1
            if normalized:
                if 'lhs_scale: None' not in entry['step']:
                    raise Skip(f'{name}: custom left scale is not supported')
                raw_factor = 1 << int(re.search(r'lhs_scale_log2: (\d+)', entry['step']).group(1))
            pieces.append(emit_product(name, scope(sname), [tuple(r[1:]) for r in rows], kind,
                                       proof_dir, binders, outputs, normalized=normalized,
                                       raw_factor=raw_factor))
        except Skip as e:
            skipped.append((entry['output'], kind, str(e)))
    # Accumulation loops of the scheme (decoder smudges) that no Program step names.
    for extra in sys.argv[4:]:
        if extra == '--normalized-public':
            continue
        sname, node = extra.split(':')
        try:
            pieces.append(emit_sum_total(f'sum_{sname}_{node}', scope(sname),
                                         [(int(node), 4), (int(node), 5)], binders, outputs))
        except Skip as e:
            skipped.append((extra, 'Sum', str(e)))
    derived = [] if normalized else emit_slots() + emit_buckets()
    chunk = 40
    names = []
    for k in range(0, max(len(pieces), 1), chunk):
        part = f'{out_name}_{k // chunk}'
        names.append(part)
        header = f'''import {MODULE}_Facts
import LHLanes_{MODULE}
import LHSite
import LHKey2

/-! Generated by `generator/gen_lh_sites.py`: multiplication sites of lowering {lowering}. -/

set_option maxHeartbeats 4000000
set_option linter.unusedVariables false
set_option autoImplicit false

namespace {MODULE}

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
        if normalized:
            header = header.replace('import LHSite\n', 'import LHScaledPublic\n')
        (proof_dir / f'{part}.lean').write_text(header + ''.join(pieces[k:k + chunk]) +
                                                f'\nend {MODULE}\n')
    header = header.replace(f'import LHSite\n', ''.join(f'import {n}\n' for n in names))
    header = header.replace('multiplication sites of lowering', 'PRF slots and buckets of lowering')
    (proof_dir / f'{out_name}_derived.lean').write_text(header + ''.join(derived) +
                                                         f'\nend {MODULE}\n')
    (proof_dir / f'{out_name}.lean').write_text(''.join(f'import {n}\n' for n in names) +
                                                f'import {out_name}_derived\n')
    print(f'{len(pieces)} sites, {len(skipped)} skipped')
    for s in skipped:
        print('  skip', s)


if __name__ == '__main__':
    main()
