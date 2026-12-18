#!/usr/bin/env python3
"""Generate the PRF slot-input lemmas of a label-hash package.

Usage: gen_lh_slots.py <package dir> <sites module prefix> <out module>

A PRF bucket slot (`site_<scope>_<n>` with fields Aa/ca/As/cs/payload, emitted by
`gen_lh_sites.py`) reads a label member `mv ∈ {0, 1}` of a member table: its rows select the
label rows (`mv = 0`) or ONEPUB (`mv = 1`), its clear payload the published label payload or `1`.
For every such slot this emits `slotin_<scope>_<n>`: the slot's rows, accumulator and payload from
hypotheses on the scope's own wires (the label, ONEPUB and ONEPRIV rows, the payload family).
"""
import glob
import re
import sys
from collections import defaultdict
from pathlib import Path

TAG_LABEL = '[114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]'
TAG_PRIV = '[114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]'


def load_sites(proof, prefix):
    txt = ''
    for f in sorted(glob.glob(str(proof / f'{prefix}_*.lean'))):
        txt += open(f).read()
    pat = re.compile(r'noncomputable abbrev (site_\w+?)\.(Aa|ca|As|cs|payload|top|bot) ([^\n]*)\n'
                     r'    \(ctx : ([^)]*)\) : [^\n]*:=\n  ([^\n]*)')
    sites = defaultdict(dict)
    for m in pat.finditer(txt):
        sites[m.group(1)][m.group(2)] = dict(binders=m.group(3), ctx=m.group(4), body=m.group(5))
    return sites


def load_facts(gen):
    """Facts fields per scope: name -> (group, text)."""
    facts = defaultdict(dict)
    defs = defaultdict(dict)
    for f in sorted(glob.glob(str(gen / 'Stage_evaluate_Facts_Part_*.lean'))) + \
            sorted(glob.glob(str(gen / 'Stage_evaluate_Part_*.lean'))):
        lines = open(f).read().split('\n')
        grp = None
        for i, l in enumerate(lines):
            m = re.match(r'structure (\S+)\.Facts_(\d+) ', l)
            if m:
                grp = (m.group(1), int(m.group(2)))
                continue
            if l.startswith('theorem') or l.startswith('structure') or l.startswith('def ') or \
                    l.startswith('abbrev') or l.startswith('noncomputable'):
                grp = None if not l.startswith('  ') else grp
            if grp is not None:
                m = re.match(r'  (h\w+) : (.*)', l)
                if m:
                    facts[grp[0]][m.group(1)] = (grp[1], m.group(2))
            m = re.match(r'(?:noncomputable )?def (\S+)\.(w_\d+_\d+)\s+\(ctx[^)]*\) : (.*) :=$', l)
            if m:
                defs[m.group(1)][m.group(2)] = lines[i + 1].strip()
    return facts, defs


def find_fact(facts, scope, pred):
    hits = [(k, g, t) for k, (g, t) in facts[scope].items() if pred(t)]
    if len(hits) != 1:
        raise ValueError(f'{scope}: {len(hits)} facts')
    return hits[0]


def wire(scope, w):
    return f'({scope}.{w} ctx)'


def emit_slot(name, d, facts, defs):
    aa = d['Aa']['body']
    if TAG_LABEL not in aa:
        return None
    scope = re.match(r'(\S+)\.Ctx', d['Aa']['ctx']).group(1)
    ctxT = d['Aa']['ctx']
    binders = d['Aa']['binders']
    m = re.search(rf'hashModel\.sample modulus_0 8 1 25 \(({re.escape(scope)}\.w_\d+_0) ctx\) '
                  rf'\(MxxRuntime\.completeHashTag \({re.escape(TAG_LABEL)}\) \(\[\.bytes \[109, 101, 109, 98, 101, 114\], '
                  rf'\.integer \(({re.escape(scope)}\.(w_\d+_0)) ctx\), \.bytes \[100, 111, 109, 97, 105, 110\], '
                  rf'\.u64Le \((.*?)\), \.bytes \[99, 111, 109, 112, 111', aa)
    seedL, member, memw, dom = m.group(1), m.group(2), m.group(3), m.group(4)
    asb = d['As']['body']
    m = re.search(rf'hashModel\.sample modulus_0 8 1 25 \(({re.escape(scope)}\.w_\d+_0) ctx\) '
                  rf'\(MxxRuntime\.completeHashTag \({re.escape(TAG_PRIV)}\) \(\[\.bytes \[100, 111, 109, 97, 105, 110\], '
                  rf'\.u64Le \((.*?)\), \.bytes \[99', asb)
    stage2 = not m
    seedP, domP = (m.group(1), m.group(2)) if m else (None, None)
    ca = re.findall(rf'\({re.escape(scope)}\.(w_\d+_\d+) ctx\)', d['ca']['body'])
    cs = re.findall(rf'\({re.escape(scope)}\.(w_\d+_\d+) ctx\)', d['cs']['body'])
    pay = re.findall(rf'\({re.escape(scope)}\.(w_\d+_\d+) ctx\)', d['payload']['body'])[0]
    used = set()

    def fact(pred):
        k, g, t = find_fact(facts, scope, pred)
        used.add(g)
        return f'F{g}.{k}', t

    # the rows: `select bit [lab, pub] r`, `familyGetDynamic labfam idx lab`
    rows = []
    for r in ca:
        fk, t = fact(lambda t, r=r: t.startswith('MxxRuntime.select') and t.endswith(f'({scope}.{r} ctx)'))
        mm = re.match(rf'MxxRuntime\.select \({scope}\.(w_\d+_\d+) ctx\) \[\({scope}\.(w_\d+_\d+) ctx\), \({scope}\.(w_\d+_\d+) ctx\)\]', t)
        bit, lab, pub = mm.groups()
        fl, tl = fact(lambda t, lab=lab: t.startswith('MxxRuntime.familyGetDynamic') and t.endswith(f'({scope}.{lab} ctx)'))
        ml = re.match(rf'MxxRuntime\.familyGetDynamic \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.(w_\d+_\d+) ctx\)', tl)
        labfam, idx = ml.groups()
        rows.append(dict(sel=fk, bit=bit, lab=lab, pub=pub, labfam=labfam, idx=idx, labfact=fl))
    # the payload: `select bit [pl, one] p`, `familyGetDynamic plfam idx pl`
    fp, tp_ = fact(lambda t: t.startswith('MxxRuntime.select') and t.endswith(f'({scope}.{pay} ctx)'))
    mm = re.match(rf'MxxRuntime\.select \({scope}\.(w_\d+_\d+) ctx\) \[\({scope}\.(w_\d+_\d+) ctx\), \({scope}\.(w_\d+_\d+) ctx\)\]', tp_)
    pbit, pl, pone = mm.groups()
    fpl, tpl = fact(lambda t: t.startswith('MxxRuntime.familyGetDynamic') and t.endswith(f'({scope}.{pl} ctx)'))
    mm = re.match(rf'MxxRuntime\.familyGetDynamic \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.(w_\d+_\d+) ctx\)', tpl)
    plfam, pidx = mm.groups()
    # the member read
    fm, tm = fact(lambda t: t.startswith('MxxRuntime.familyGetDynamic') and t.endswith(f'({scope}.{memw} ctx)'))
    mm = re.match(rf'MxxRuntime\.familyGetDynamic \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.(w_\d+_\d+) ctx\)', tm)
    table, off = mm.groups()

    # A row wire read statically from a family (`familyGetStatic fam 0 x`) is named by the read.
    def source(w):
        hits = [(k, g, t) for k, (g, t) in facts[scope].items()
                if t.startswith('MxxRuntime.familyGetStatic') and t.endswith(f'({scope}.{w} ctx)')]
        if hits:
            k, g, t = hits[0]
            used.add(g)
            fam = re.match(rf'MxxRuntime\.familyGetStatic \({scope}\.(w_\d+_\d+) ctx\) \(0\)', t).group(1)
            return f'({scope}.{fam} ctx 0)', f'familyGetStatic_eq (k := 0) (by norm_num) F{g}.{k}'
        return wire(scope, w), None
    pubs = [source(r['pub']) for r in rows]
    privs = [source(c) for c in cs] if not stage2 else [('', None), ('', None)]
    lab0 = f'({scope}.{rows[0]["labfam"]} ctx 0)'
    lab1 = f'({scope}.{rows[1]["labfam"]} ctx 0)'
    hdr_ctx = f'(ctx : {ctxT})'
    pub_rw = '\n'.join(f'  have hp{i} : {scope}.{rows[i]["pub"]} ctx = {pubs[i][0]} := {pubs[i][1]}'
                       for i in range(2) if pubs[i][1])
    priv_rw = [f'{privs[i][1]}' for i in range(2) if privs[i][1]]
    sel_rw = []
    for i, r in enumerate(rows):
        rw = [f'hl{i}'] + ([f'hp{i}'] if pubs[i][1] else [])
        sel_rw.append(f'    have hs{i} := {r["sel"]}\n    rw [{", ".join(rw)}] at hs{i}')
    text = f'''
/-- The slot inputs of `{name}`: the rows of label member `{scope}.{memw}`, the accumulator and
the clear payload. -/
theorem slotin_{name[5:]} {binders} {hdr_ctx}
    {{outputs : _}} (hbody : {scope}.body backend hashModel params {' '.join(re.findall(r'\{(i_\d+) : Nat\}', binders))} ctx.inputs outputs ctx.witness)
    {{G : ExactMatrix modulus_0 8 1 25}} {{sm tp : ErrorPoly 8}} {{B e : Nat}}
    (hlab : Rel sm (rootKey hashModel ({seedL} ctx) tagLabel [.bytes wMember, .integer 0] ({dom}))
      (fun j ↦ reducePoly modulus_0 8 (Xe e * unitPair sm j) • G) ![{lab0}, {lab1}] B)
    (hpub : Rel sm (rootKey hashModel ({seedL} ctx) tagLabel [.bytes wMember, .integer 1] ({dom}))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G) ![{pubs[0][0]}, {pubs[1][0]}] B)
    (hpriv : Rel sm (rootKey hashModel ({seedP} ctx) tagOnePrivate [] ({domP}))
      (fun j ↦ reducePoly modulus_0 8 (unitPair tp j) • G) ![{privs[0][0]}, {privs[1][0]}] B)
    (hlp : {scope}.{plfam} ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmv : {member} ctx = 0 ∨ {member} ctx = 1) :
    Rel sm ({name}.Aa ctx)
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e ({member} ctx)) * unitPair sm j) • G)
        ({name}.ca ctx) B ∧
      Rel sm ({name}.As ctx) (fun j ↦ reducePoly modulus_0 8 (Xe 0 * unitPair tp j) • G)
        ({name}.cs ctx) B ∧
      {name}.payload ctx =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e ({member} ctx))) := by
  have F := {scope}.facts ctx hbody
@@FACTS@@
  have hi0 : {scope}.{rows[0]["idx"]} ctx = 0 := Int.emod_one _
  have hi1 : {scope}.{rows[1]["idx"]} ctx = 0 := Int.emod_one _
  have hip : {scope}.{pidx} ctx = 0 := Int.emod_one _
  have hl0 : {scope}.{rows[0]["lab"]} ctx = {lab0} := by
    rw [familyGetDynamic_at {rows[0]["labfact"]}, hi0]
    rfl
  have hl1 : {scope}.{rows[1]["lab"]} ctx = {lab1} := by
    rw [familyGetDynamic_at {rows[1]["labfact"]}, hi1]
    rfl
{pub_rw}
  refine ⟨?_, ?_, ?_⟩
  · have hdummy : True := trivial
{sel_rw[0]}
{sel_rw[1]}
    have hA : {name}.Aa ctx = rootKey hashModel ({seedL} ctx) tagLabel [.bytes wMember, .integer ({member} ctx)] ({dom}) := rfl
    rw [hA]
    exact slot_rows (lab := ![{lab0}, {lab1}]) (pub := ![{pubs[0][0]}, {pubs[1][0]}]) hlab hpub hmv hs0 hs1
  · have hr : {name}.cs ctx = ![{privs[0][0]}, {privs[1][0]}] := by
      simp only [{name}.cs]{(chr(10) + '      rw [' + ', '.join(priv_rw) + ']' + chr(10) + '      try rfl') if priv_rw else ''}
    rw [hr]
    simpa [Xe] using hpriv
  · have hpl : {scope}.{pl} ctx = {scope}.{plfam} ctx 0 := by
      rw [familyGetDynamic_at {fpl}, hip]
      rfl
    have hsp := {fp}
    rw [hpl, hlp] at hsp
    exact slot_payload rfl hsp
'''
    # indent the selection rewrites inside the first bullet
    if stage2:
        text = re.sub(r'    \(hpriv : .*?\n.*?\n', '', text, count=1)
        text = re.sub(r'      Rel sm \(' + re.escape(name) + r'\.As ctx\).*?\n.*?\n', '', text, count=1)
        text = text.replace('  refine ⟨?_, ?_, ?_⟩', '  refine ⟨?_, ?_⟩')
        text = re.sub(r'  · have hr : .*?simpa \[Xe\] using hpriv\n', '', text, flags=re.S)
        text = text.replace('the slot inputs of', 'the stage-two slot inputs of')
    facts_lines = '\n'.join(f'  have F{g} := F.c{g}' for g in sorted(used))
    return text.replace('@@FACTS@@', facts_lines)


def main():
    package = Path(sys.argv[1])
    prefix = sys.argv[2]
    out = sys.argv[3]
    proof = package / 'proof'
    sites = load_sites(proof, prefix)
    facts, defs = load_facts(package / 'generated')
    chunks = []
    skipped = []
    for name in sorted(sites):
        d = sites[name]
        if not set(d) >= {'Aa', 'ca', 'As', 'cs', 'payload'}:
            continue
        try:
            t = emit_slot(name, d, facts, defs)
        except Exception as ex:  # noqa: BLE001
            skipped.append((name, str(ex)))
            continue
        if t:
            chunks.append(t)
    header = f'''import {prefix}
import LHPrfSlot

/-! Generated by `generator/gen_lh_slots.py`: the PRF slot inputs of `{prefix}`. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
    (proof / f'{out}.lean').write_text(header + ''.join(chunks) + '\nend Stage_evaluate\n')
    print(f'{len(chunks)} slots, {len(skipped)} skipped')
    for s in skipped[:20]:
        print('  skip', s)


if __name__ == '__main__':
    main()
