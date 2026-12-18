#!/usr/bin/env python3
"""Write the column-action lane adapters of a label-hash DIO2 export.

A column-action lane (`ColumnDecomposition::right_multiply_rows_pair`,
`crates/exponent-lut/src/rns_bgg/mod.rs`) is a parallel body over the `c + c` columns of two key
blocks: it slices column `j % c` of the top and bottom entries of both blocks, selects block
`j / c`, decomposes and rebases each selection, and places three row products at column `j` (two
in the key-only lanes of the obfuscation stage). The entries and rows are either loop inputs or
hash samples of the lane.

For every such scope `S` of the given stage modules this writes `S.lane`: the lane's outputs are
the placed `laneAt` values (`LHColumn.lane3'`, or `LHColumn2.lane2'` for two rows) of closed-form
rows and entries (loop inputs, or `model.sample …` for hash samples). For every member-sum step `S`
following such lanes (a sequential loop over three or two families) it writes `S.step`
(`LHColumn.member_step3`, `LHColumn2.member_step2`). A stage with two-row lanes or steps imports
`LHColumn2` in all its adapters.

Usage: gen_lh_lanes.py <generated dir> <proof dir> <Stage module> [<Stage module> ...]
"""
import re
import sys
from pathlib import Path

ATOM_SLICE = re.compile(r'MxxRuntime\.sliceMatrix (w_\d+_\d+) 0 1 \(Int\.fmod \(\(Int\.ofNat (i_\d+)\)\) \((\d+)\)\) '
                        r'\(1 \+ \(Int\.fmod \(\(Int\.ofNat i_\d+\)\) \(\d+\)\)\) (w_\d+_\d+)$')
ATOM_SELECT = re.compile(r'MxxRuntime\.select (w_\d+_\d+) \[(w_\d+_\d+), (w_\d+_\d+)\] (w_\d+_\d+)$')
ATOM_DECOMPOSE = re.compile(r'MxxRuntime\.gadgetDecomposeRuns (\w+) (\d+) (\d+) (w_\d+_\d+) (w_\d+_\d+)$')
ATOM_REBASE = re.compile(r'MxxRuntime\.compactCenteredRebaseRuns (\d+) (w_\d+_\d+) (w_\d+_\d+)$')
ATOM_TENSOR = re.compile(r'MxxRuntime\.tensorRuns (w_\d+_\d+) (w_\d+_\d+) (w_\d+_\d+)$')
ATOM_HASH = re.compile(r'MxxRuntime\.hashSample \((\w+)\) (\(\[[^\]]*\]\)) (\(\[.*\]\)) \((w_\d+_\d+)\) (w_\d+_\d+)$')
ATOM_OUT = re.compile(r'outputs = \((w_\d+_\d+), \((w_\d+_\d+), \((w_\d+_\d+), \(\)\)\)\)$')
ATOM_OUT2 = re.compile(r'outputs = \((w_\d+_\d+), \((w_\d+_\d+), \(\)\)\)$')


def match_out(atom):
    """The output wires of a three- or two-row `outputs = …` atom."""
    m = ATOM_OUT.match(atom) or ATOM_OUT2.match(atom)
    return m.groups() if m else None
ATOM_LT = re.compile(r'\(\(Int\.ofNat (i_\d+)\)\) < (\d+)$')
LET = re.compile(r'let (w_\d+_\d+) : [^=]+ := (.+)$')
EXISTS = re.compile(r'∃ \((w_\d+_\d+) : ([^)]+)\),$')


class Skip(Exception):
    pass


def module_text(gdir, module):
    """The text of a stage's parts in import order."""
    paths = sorted(gdir.glob(f'{module}_Part_*.lean'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    return [(p.stem, p.read_text()) for p in paths]


def notations(text):
    return dict(re.findall(r'^local notation "(mxx(?:Mat|Nat)\d+)" => (.+)$', text, re.M))


def blocks(text):
    """Top-level declarations: name -> (kind, header, body lines)."""
    out = {}
    for m in re.finditer(r'^(def|abbrev) (\S+) (.*?) :=\n((?:  .*\n|\n(?=  ))*)', text, re.M):
        out[m.group(2)] = (m.group(1), m.group(3), m.group(4).rstrip('\n').split('\n'))
    return out


def constraint_groups(blocks_, scope, body):
    """The constraint calls of a scope body, each with its atoms."""
    calls = re.findall(r'(' + re.escape(scope) + r'\.constraints_\d+) ([^\n]*?)(?: ∧)?$',
                       '\n'.join(body), re.M)
    groups = []
    for name, args in calls:
        kind, header, lines = blocks_[name]
        params = re.findall(r'\((\w+) : ', header)
        actual = args.split()
        if len(params) != len(actual) or any(p != a for p, a in zip(params, actual)
                                             if p.startswith('w_') or p == 'outputs'):
            raise Skip(f'{name}: renamed parameters')
        atoms = [line.strip().removesuffix(' ∧') for line in lines if line.strip()]
        groups.append(atoms)
    return groups


def projection(hyp, index, total):
    return hyp + '.2' * index + ('.1' if index < total - 1 else '')


def matrix_type(ty, notation):
    full = notation.get(ty.strip(), ty.strip())
    m = re.fullmatch(r'Mxx\.Primitives\.ExactMatrix (\S+) (\d+) (\d+) (\d+)', full)
    if not m:
        raise Skip(f'not a matrix type: {ty}')
    return m.groups()


def adapter(scope, header, body, blocks_, notation):
    groups = constraint_groups(blocks_, scope, body)
    if not groups:
        raise Skip('no constraints')
    atoms = [(g, k, len(group), atom) for g, group in enumerate(groups) for k, atom in enumerate(group)]
    found = {name: [] for name in ('slice', 'select', 'decompose', 'rebase', 'tensor', 'hash', 'out', 'lt')}
    for g, k, total, atom in atoms:
        for name, pattern in (('slice', ATOM_SLICE), ('select', ATOM_SELECT),
                              ('decompose', ATOM_DECOMPOSE), ('rebase', ATOM_REBASE),
                              ('tensor', ATOM_TENSOR), ('hash', ATOM_HASH), ('out', ATOM_OUT),
                              ('out', ATOM_OUT2), ('lt', ATOM_LT)):
            m = pattern.match(atom)
            if m:
                found[name].append((projection(f'hc{g}', k, total), m.groups()))
    row_count = len(found['tensor'])
    if (len(found['select']), len(found['decompose']), len(found['rebase']), len(found['out'])) != (2, 2, 2, 1) \
            or row_count not in (2, 3) or len(found['out'][0][1]) != row_count:
        raise Skip('not a column lane')
    lets = {}
    witnesses = []
    for line in body:
        line = line.strip()
        m = LET.match(line)
        if m:
            lets[m.group(1)] = m.group(2)
        m = EXISTS.match(line)
        if m:
            witnesses.append((m.group(1), m.group(2)))
    binders = re.findall(r'\((\w+) : ([^()]*(?:\([^()]*\)[^()]*)*)\)', header)
    names = [name for name, _ in binders]
    model = names[1] if names[1] != '_' else 'model'
    indices = [name for name, ty in binders if ty == 'Nat']
    lane = found['lt'][0][1][0] if found['lt'] else None
    if lane is None:
        raise Skip('no lane bound')
    count = int(found['lt'][0][1][1])
    columns = int(found['slice'][0][1][2])
    if count != 2 * columns:
        raise Skip('lane count is not two blocks')
    hashes = {out: (proj, args) for proj, (*args, out) in found['hash']}
    witness_types = dict(witnesses)

    def term(wire):
        if wire in lets:
            value = lets[wire]
            if value.startswith('inputs'):
                return value
            raise Skip(f'unsupported let {wire} := {value}')
        if wire in hashes:
            _, (m, prefix, components, key) = hashes[wire]
            q, n, r, c = matrix_type(witness_types[wire], notation)
            components = re.sub(r'w_\d+_\d+', lambda x: term(x.group(0)), components)
            return (f'({model}.sample {q} {n} {r} {c} {term(key)} '
                    f'(MxxRuntime.completeHashTag {prefix} {components}))')
        if wire in witness_types:
            raise Skip(f'witness {wire} has no closed form')
        raise Skip(f'unknown wire {wire}')

    slices = {out: (proj, src) for proj, (src, _i, _c, out) in found['slice']}
    decompose = {src: (proj, out) for proj, (_b, _base, _digits, src, out) in found['decompose']}
    rebase = {src: (proj, out) for proj, (_bound, src, out) in found['rebase']}
    sides = []
    for proj, (_index, first, second, out) in found['select']:
        dproj, dout = decompose[out]
        rproj, rout = rebase[dout]
        sides.append(dict(select=proj, slices=[slices[first], slices[second]], decompose=dproj,
                          rebase=rproj, digits=rout))
    by_digits = {side['digits']: side for side in sides}
    rows = []
    for proj, (_unit, value, out) in found['tensor']:
        m = re.fullmatch(r'MxxRuntime\.matrixAdd (w_\d+_\d+) (w_\d+_\d+)', lets.get(value, ''))
        if not m:
            raise Skip(f'tensor value {value}')
        products = []
        for product in m.groups():
            p = re.fullmatch(r'MxxRuntime\.matrixMul (w_\d+_\d+) (w_\d+_\d+)', lets.get(product, ''))
            if not p:
                raise Skip(f'product {product}')
            products.append(p.groups())
        rows.append((proj, out, products))
    top_digits, bottom_digits = rows[0][2][0][1], rows[0][2][1][1]
    if any(r[2][0][1] != top_digits or r[2][1][1] != bottom_digits for r in rows):
        raise Skip('rows do not share the digits')
    top, bottom = by_digits[top_digits], by_digits[bottom_digits]
    out_order = found['out'][0][1]
    if [r[1] for r in rows] != list(out_order):
        raise Skip('tensor order differs from the outputs')
    first_type = witness_types.get(top['slices'][0][1]) or None
    q, n, _, _ = matrix_type(witness_types[top['digits']], notation)
    m = matrix_type(witness_types[top['digits']], notation)[2]

    def vec(items):
        return '![' + ', '.join(items) + ']'

    left = vec([term(r[2][0][0]) for r in rows])
    right = vec([term(r[2][1][0]) for r in rows])
    a0 = vec([term(s[1]) for s in top['slices']])
    a1 = vec([term(s[1]) for s in bottom['slices']])
    outputs = vec(['outputs.1', 'outputs.2.1', 'outputs.2.2.1'][:row_count])
    params = ' '.join(f'{{{name if name != "_" else ("model" if ty.strip() == "MxxRuntime.HashModel" else "x_" + str(i))} : {ty}}}'
                      for i, (name, ty) in enumerate(binders))
    call_args = ' '.join(name if name != '_' else ('model' if ty.strip() == 'MxxRuntime.HashModel' else 'x_' + str(i))
                         for i, (name, ty) in enumerate(binders))
    backend = names[0]
    hash_lines = []
    for wire, (proj, _) in hashes.items():
        hash_lines.append(f'  have e_{wire} : {wire} = {term(wire)} := ({proj}).2.2')
    substs = ' '.join(f'e_{wire}' for wire in hashes)
    hyps = [top['slices'][0][0], top['slices'][1][0], top['select'], top['decompose'], top['rebase'],
            bottom['slices'][0][0], bottom['slices'][1][0], bottom['select'], bottom['decompose'],
            bottom['rebase']]
    tensors = ', '.join(r[0] for r in rows)
    obtain = ', '.join([w for w, _ in witnesses] + [f'hc{g}' for g in range(len(groups))])
    out_proj = found['out'][0][0]
    lt_proj = found['lt'][0][0]
    return f'''/-- The column-action lane `{scope}`. -/
theorem {scope}.lane {params} {{L : MxxRuntime.RegularLayout {q}}}
    (hL : {backend}.regularLayout {q} {n} = some L) (hm : 1 * L.digitCount = {m})
    (h : {scope} {call_args}) :
    ∀ t : Fin {row_count}, RefreshTopProof.Gen.castRow
        ({outputs} t : Mxx.Primitives.ExactMatrix {q} {n} (1 * 1) (({columns} + {columns}) * 1)) =
      RefreshTopProof.Gen.placeCol ({columns} + {columns}) {lane}
        (LHProof.laneAt (LHProof.decOf L hm) ({left} t) ({right} t)
          {a0} {a1} {lane}) := by
  obtain ⟨{obtain}⟩ := h
{chr(10).join(hash_lines)}
  have hj : {lane} < {columns} + {columns} := by
    have := {lt_proj}
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := {out_proj}
  subst hout{' ' + substs if substs else ''}
  exact LHProof.lane{row_count}' (q := {q}) (n := {n}) (m := {m}) (c := {columns}) (by norm_num) hL hm
    (by norm_num) (by norm_num [{q}]) hj {' '.join(hyps)}
    (fun t ↦ by fin_cases t <;> first | {' | '.join(f'exact {r[0]}' for r in rows)})
'''


ATOM_GET = re.compile(r'MxxRuntime\.familyGetDynamic (w_\d+_\d+) (w_\d+_\d+) (w_\d+_\d+)$')


def sum_adapter(scope, header, body, blocks_, notation):
    """`S.step`: a three- or two-family member-sum step adds member `i + 2` of each family."""
    groups = constraint_groups(blocks_, scope, body)
    if len(groups) != 1:
        raise Skip('not one group')
    atoms = groups[0]
    gets = [(projection('hc0', k, len(atoms)), ATOM_GET.match(a).groups())
            for k, a in enumerate(atoms) if ATOM_GET.match(a)]
    outs = [a for a in atoms if match_out(a)]
    if len(gets) not in (2, 3) or len(outs) != 1 or len(atoms) != 3 * len(gets) + 1 \
            or len(match_out(outs[0])) != len(gets):
        raise Skip('not a member step')
    lets = {}
    witnesses = []
    for line in body:
        line = line.strip()
        m = LET.match(line)
        if m:
            lets[m.group(1)] = m.group(2)
        m = EXISTS.match(line)
        if m:
            witnesses.append(m.group(1))
    binders = re.findall(r'\((\w+) : ([^()]*(?:\([^()]*\)[^()]*)*)\)', header)
    index = [name for name, ty in binders if ty == 'Nat'][-1]
    shift = lets.get(gets[0][1][1])
    if not shift or not re.fullmatch(r'\(w_\d+_\d+ \+ w_\d+_\d+\)', shift):
        raise Skip('no shifted index')
    families = [lets.get(f) for _, (f, _i, _x) in gets]
    if any(not f or not f.startswith('inputs') for f in families):
        raise Skip('families are not inputs')
    out_wires = match_out(outs[0])
    currents = []
    for wire, (_, (_f, _i, x)) in zip(out_wires, gets):
        m = re.fullmatch(r'MxxRuntime\.matrixAdd (w_\d+_\d+) (w_\d+_\d+)', lets.get(wire, ''))
        if not m or m.group(2) != x or not lets.get(m.group(1), '').startswith('inputs'):
            raise Skip('outputs are not current plus member')
        currents.append(lets[m.group(1)])
    count = int(re.search(r'Fin (\d+) →', header).group(1))
    params = ' '.join(f'{{{name if name != "_" else ("model" if ty.strip() == "MxxRuntime.HashModel" else "x_" + str(i))} : {ty}}}'
                      for i, (name, ty) in enumerate(binders))
    call_args = ' '.join(name if name != '_' else ('model' if ty.strip() == 'MxxRuntime.HashModel' else 'x_' + str(i))
                         for i, (name, ty) in enumerate(binders))
    obtain = ', '.join(witnesses + ['hc0'])
    member = lambda f: f'{f} ⟨{index} + 2, hi⟩'
    return f'''/-- The member-sum step `{scope}`. -/
theorem {scope}.step {params} (hi : {index} + 2 < {count})
    (h : {scope} {call_args}) :
    outputs = ({', '.join(currents)}, ()) +
      ({', '.join(member(f) for f in families)}, ()) := by
  obtain ⟨{obtain}⟩ := h
  exact LHProof.member_step{len(gets)} hi {' '.join(g[0] for g in gets)} {projection('hc0', len(atoms) - 1, len(atoms))}
'''


def main():
    gdir, pdir = Path(sys.argv[1]), Path(sys.argv[2])
    for module in sys.argv[3:]:
        parts = module_text(gdir, module)
        all_blocks = {}
        notation = {}
        for _, text in parts:
            all_blocks.update(blocks(text))
            notation.update(notations(text))
        theorems, skipped = [], {}
        sums = []
        for name, (kind, header, body) in all_blocks.items():
            if kind != 'def' or '.' in name:
                continue
            try:
                sums.append(sum_adapter(name, header, body, all_blocks, notation))
                continue
            except Skip:
                pass
            try:
                theorems.append(adapter(name, header, body, all_blocks, notation))
            except Skip as reason:
                if 'not a column lane' not in str(reason) and 'no constraints' not in str(reason):
                    skipped[name] = str(reason)
        column = 'LHColumn2' if any('LHProof.lane2\'' in t for t in theorems) or \
            any('LHProof.member_step2' in t for t in sums) else 'LHColumn'
        notes = '\n'.join(f'local notation "{k}" => {v}' for k, v in notation.items())
        # Chunks of `CHUNK` lanes, each one module (compiled in parallel, a few minutes each).
        CHUNK = 80
        for old in list(pdir.glob(f'LHLanes_{module}*.lean')) + list(pdir.glob(f'LHSums_{module}*.lean')):
            old.unlink()
        chunks = [theorems[i:i + CHUNK] for i in range(0, len(theorems), CHUNK)]
        for index, chunk in enumerate(chunks):
            text = f'''import {module}
import {column}

/-! Generated by `generator/gen_lh_lanes.py`: column-action lanes of `{module}` (chunk {index}). -/

set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
set_option linter.unusedVariables false

namespace {module}

{notes}

{chr(10).join(chunk)}
end {module}
'''
            (pdir / f'LHLanes_{module}_{index}.lean').write_text(text)
        for index in range(0, len(sums), 200):
            (pdir / f'LHSums_{module}_{index // 200}.lean').write_text(f'''import {module}
import {column}

/-! Generated by `generator/gen_lh_lanes.py`: member-sum steps of `{module}`. -/

set_option maxHeartbeats 4000000
set_option linter.unusedVariables false

namespace {module}

{notes}

{chr(10).join(sums[index:index + 200])}
end {module}
''')
        index_text = ''.join(f'import LHLanes_{module}_{i}\n' for i in range(len(chunks)))
        index_text += ''.join(f'import LHSums_{module}_{i // 200}\n' for i in range(0, len(sums), 200))
        (pdir / f'LHLanes_{module}.lean').write_text(index_text)
        print(f'{module}: {len(theorems)} lanes, {len(sums)} sum steps, {len(skipped)} skipped')
        for name, reason in sorted(skipped.items())[:20]:
            print(f'  skip {name}: {reason}')


if __name__ == '__main__':
    main()
