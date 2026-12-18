#!/usr/bin/env python3
"""Write the key theorems of the obfuscation's key-only Program-step sites.

The obfuscation lowers the label-hash program in key-only form (`PublicKeyLowering`): every public
or private multiplication is a two-row column action. `<package>/trace_obfuscate.json` names the
graph wires of each traced step's key blocks (`key.<row>.<block>`). For each multiplication this
writes `<site>_key`: the key blocks are the stacked products of the left key rows with the
right operand's stacked digits (`LHKey2.action_key_facts2`), the same canonical form as the
evaluation's `<site>_key` (`gen_lh_sites.py`).

Usage: gen_lh_keys.py <package dir> <lowering> <module name> [--lane-import MODULE]

The optional lane import adds separately generated adapters without regenerating
the existing shared lane modules; the default import is unchanged.
"""
import json
import re
import sys
from pathlib import Path

import gen_lh_sites as S

S.STAGE = 'obfuscate'
S.MODULE = 'Stage_obfuscate'
C = S.C


key_action = S.key_action


def emit_key(name, scope, keys, kind, proof_dir, binders, outputs):
    """`keys[k][b]` = (node, port) of key block `b` of row `k`."""
    loop = None
    for k in (0, 1):
        for b in (0, 1):
            node, port = keys[k][b]
            if not scope.kind(node).startswith('Slice'):
                raise S.Skip(f'{name}: key block {node}')
            (src,) = scope.args(node)
            loop = src[0] if loop is None else loop
            if src != (loop, k):
                raise S.Skip(f'{name}: key block source {src}')
            if scope.slices((loop, k)).get(b * C) != node:
                raise S.Skip(f'{name}: key block slice {node}')
    act = key_action(scope, loop)
    left, right, a0, a1 = S.lane_terms(proof_dir, act['lane_scope'], scope, act['inputs'])
    header, _ = S.facts_header(scope, binders, outputs)
    used = set()

    def fact(node, needle=None):
        f, k = scope.fact(node, needle)
        used.add(k)
        return f
    keyA = S.mat([S.mat([scope.w(*keys[k][0]), scope.w(*keys[k][1])]) for k in (0, 1)])
    A = S.mat([S.mat([left[0], right[0]]), S.mat([left[1], right[1]])])
    defs, ref = S.named(name, scope, binders, [
        ('A', S.KEY, A), ('a0', S.ROW, S.mat(a0)), ('a1', S.ROW, S.mat(a1)), ('key', S.KEY, keyA)])
    lane = f'(fun i t ↦ {act["lane_scope"]}.lane hL hm ({act["lane_fact"]} i) t)'
    gets = ' '.join(fact(g) for g in act['gets'])
    step = f'(fun i current next hi h ↦ {act["step_scope"]}.step hi h)'
    key_proof = '\n'.join(f'  · exact {fact(keys[k][b][0])}' for k in (0, 1) for b in (0, 1))
    body = (f'{gets} {act["lane_fact"]} {act["loop_fact"]} {key_proof}')
    for k in re.findall(r'\bF(\d+)\.', body):
        used.add(int(k))
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    return defs + f'''
/-- The key blocks of the key-only {kind} site `{name}`. -/
theorem {name}_key {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {ref["key"]} = fun k b ↦ MxxExponentLut.pairMul ({ref["A"]} k)
      (stackDigits (decOf L hm) ({ref["a0"]} b) ({ref["a1"]} b)) := by
  have F := {scope.name}.facts ctx hbody
{facts_lines}
  refine action_key_facts2 (by norm_num) (decOf L hm) {A} {S.mat(a0)} {S.mat(a1)}
    {lane}
    {gets}
    {step} {act["loop_fact"]} (fun k b ↦ ?_)
  fin_cases k <;> fin_cases b
{key_proof}
'''


emit_lut_body_key = S.emit_lut_body_key


def emit_lut_total_key(name, ps, loop, body_name, info, binders, outputs):
    """The keys of a key-only LUT: the sum of its branches' canonical keys."""
    used = set()
    loop_fact, kf = ps.fact(loop, 'IterRuns')
    used.add(kf)
    text = ps.fields[loop_fact.split('.')[1]][1]
    elements = S.loop_tuple(text, body_name)
    count, init, final = S.loop_bounds(text)
    binder = binders[body_name][-1]
    tp = lambda t: re.sub(rf'\b{binder}\b', 'i', S.to_parent(t, body_name, binder, elements, 'i'))
    idx, A, b, P = (tp(info[x]) for x in ('idx', 'A', 'b', 'P'))
    for e in init:
        mm = re.fullmatch(rf'\({re.escape(ps.name)}\.w_(\d+)_(\d+) ctx\)', e)
        if not mm or not re.fullmatch(r'\(0 : mxxMat\d+\)', S.DEFS[ps.name][(int(mm.group(1)), int(mm.group(2)))]):
            raise S.Skip(f'{name}: initial keys {e}')
    header, _ = S.facts_header(ps, binders, outputs)
    finT = S.mat([S.mat(final[0:2]), S.mat(final[2:4])])
    body_ctx = (f'(⟨_, w⟩ : {body_name}.Ctx backend hashModel params '
                f'{" ".join(binders[body_name][:-1])} i)')
    g = f'(fun (i : Nat) ↦ lutBranchKey (decOf L hm) {idx} {A} {b} {P})'
    facts_lines = '\n'.join(f'  have F{k} := F.c{k}' for k in sorted(used))
    return f'''
/-- The keys of the key-only LUT `{name}`: the sum of its branches' canonical keys. -/
theorem {name} {header}
    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = {C}) :
    {finT} = ∑ i ∈ Finset.range {count}, {g} i := by
  have F := {ps.name}.facts ctx hbody
{facts_lines}
  have h := iterRuns_add_sum
    (fun st : ExactMatrix modulus_0 8 1 {C} × ExactMatrix modulus_0 8 1 {C} ×
      ExactMatrix modulus_0 8 1 {C} × ExactMatrix modulus_0 8 1 {C} × Unit ↦
      ![![st.1, st.2.1], ![st.2.2.1, st.2.2.2.1]]) {g}
    (fun i current next hi hrun ↦ by
      obtain ⟨w, hb⟩ := hrun
      exact lutkey_{body_name} (ctx := {body_ctx}) hb hL hm) {loop_fact}
  refine h.trans ?_
  beta_reduce
  rw [show ![![{init[0]}, {init[1]}], ![{init[2]}, {init[3]}]] = 0 by
    funext k j
    fin_cases k <;> fin_cases j <;> rfl, zero_add]
  rfl
'''


def main():
    lane_import = None
    if '--lane-import' in sys.argv:
        at = sys.argv.index('--lane-import')
        lane_import = sys.argv[at + 1]
        del sys.argv[at:at + 2]
    three = '--evaluate' in sys.argv
    if three:
        sys.argv.remove('--evaluate')
        S.STAGE = 'evaluate'
        S.MODULE = 'Stage_evaluate'
    package = Path(sys.argv[1])
    lowering = int(sys.argv[2])
    out_name = sys.argv[3]
    gdir = package / 'generated'
    proof_dir = package / 'proof'
    scopes = json.loads((package / 'scopes.json').read_text())
    trace = json.loads((package / ('trace.json' if three else 'trace_obfuscate.json')).read_text())
    fields, binders, outputs = S.load_facts(gdir)
    S.FIELDS.update(fields)
    cache = {}

    def scope(name):
        if name not in cache:
            cache[name] = S.Scope(name, scopes[f'{S.STAGE}/{name}'], fields)
        return cache[name]
    pieces, skipped, seen = [], [], set()
    for entry in trace:
        if entry['lowering'] != lowering:
            continue
        kind = entry['step'].split(' ')[0]
        if kind == 'Lut':
            v = entry['values'].get('key.0.0')
            if three:
                v = entry['values'].get('row.1')
            if not isinstance(v, list):
                skipped.append((entry['output'], kind, 'keys'))
                continue
            ps = scope(v[0])
            try:
                loop = ps.args(v[1])[0][0] if three else v[1]
                loop_fact, _ = ps.fact(loop, 'IterRuns')
                body_name = re.search(r'=> (\S+) backend',
                                      ps.fields[loop_fact.split('.')[1]][1]).group(1)
                if body_name in seen:
                    continue
                seen.add(body_name)
                info = {}
                text = emit_lut_body_key(f'lutkey_{body_name}', scope(body_name), binders,
                                         outputs, proof_dir, three, info)
                if not three:
                    text += emit_lut_total_key(f'luttotalkey_{v[0]}_{loop}', ps, loop, body_name,
                                               info, binders, outputs)
                pieces.append(text)
            except S.Skip as e:
                skipped.append((entry['output'], kind, str(e)))
            continue
        if kind not in ('MulPublic', 'MulPrivate') or three:
            continue
        vals = [[entry['values'].get(f'key.{k}.{b}') for b in (0, 1)] for k in (0, 1)]
        flat = [v for r in vals for v in r]
        if any(not isinstance(v, list) for v in flat) or len({v[0] for v in flat}) != 1:
            skipped.append((entry['output'], kind, 'keys'))
            continue
        sname = flat[0][0]
        key = (sname, flat[0][1])
        if key in seen:
            continue
        seen.add(key)
        name = f'keysite_{sname}_{flat[0][1]}'
        try:
            pieces.append(emit_key(name, scope(sname),
                                   [[tuple(v[1:]) for v in r] for r in vals], kind, proof_dir,
                                   binders, outputs))
        except S.Skip as e:
            skipped.append((entry['output'], kind, str(e)))
    chunk = 40
    names = []
    for k in range(0, max(len(pieces), 1), chunk):
        part = f'{out_name}_{k // chunk}'
        names.append(part)
        header = f'''import {S.MODULE}_Facts
import {lane_import or "LHLanes_" + S.MODULE}
import LHKey2
import LHSite

/-! Generated by `generator/gen_lh_keys.py`: key-only multiplication sites of lowering {lowering}. -/

set_option maxHeartbeats 4000000
set_option linter.unusedVariables false
set_option autoImplicit false

namespace {S.MODULE}

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
        (proof_dir / f'{part}.lean').write_text(header + ''.join(pieces[k:k + chunk]) +
                                                f'\nend {S.MODULE}\n')
    (proof_dir / f'{out_name}.lean').write_text(''.join(f'import {n}\n' for n in names))
    print(f'{len(pieces)} key sites, {len(skipped)} skipped')
    for s in skipped:
        print('  skip', s)


if __name__ == '__main__':
    main()
