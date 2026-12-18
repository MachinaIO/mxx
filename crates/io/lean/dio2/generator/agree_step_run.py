#!/usr/bin/env python3
"""Run-level refreshing-step key agreement (`LHAgreeStepRun.agree_step_run`).

Instantiates `agree_sequential_generatedRoot_79__parallel_generatedRoot_100` (LHAgreeStepGen) on the
evaluation step-body call of root loop 79 and the obfuscation lane `parallel_generatedRoot_100` of
instance x, discharging every leaf by root artifact equalities (LHArtifacts), external inputs,
lane outputs and the packed published families (`pack_member'`). `agree_step_run_tables.json`
maps each packed root family wire to (lane count, lane port, stride wire) and lists the lane ports.

Usage: agree_step_run.py <package dir>
"""
import json
import re, glob, sys
from pathlib import Path
P = Path(sys.argv[1])
ef = ''.join(open(p).read() for p in sorted(glob.glob(str(P/'generated/Stage_evaluate_Facts_Part_*.lean'))))
of = ''.join(open(p).read() for p in sorted(glob.glob(str(P/'generated/Stage_obfuscate_Facts_Part_*.lean'))))
# eval loop 79 call tuple (init carries + args) and types
m = re.search(r'^  h79_14 : MxxIR\.IterRuns \(fun \(i : Nat\) \(current next : (.*?)\) => sequential_generatedRoot_79 backend hashModel params i \((.*)\) next\) \(Int\.toNat \(1\)\) (\(.*?\)) (\(\(generatedRoot\.w_79_0.*)$', ef, re.M)
curT, call, init = m.group(1), m.group(2), m.group(3)
# substitute current.k -> init components
def comps(t):
    t = t.strip()
    assert t[0] == '(' and t[-1] == ')'
    out, d, cur = [], 0, ''
    for ch in t[1:-1]:
        if ch in '([': d += 1
        if ch in ')]': d -= 1
        if ch == ',' and d == 0:
            out.append(cur.strip()); cur = ''
        else:
            cur += ch
    out.append(cur.strip())
    return out
def flat(t):
    """Nested pair tuple text -> list of components (drops trailing ())."""
    xs = []
    while True:
        c = comps(t)
        if len(c) != 2:
            raise ValueError(t[:80])
        xs.append(c[0])
        if c[1] == '()':
            return xs
        t = c[1]
initc = flat(init)
callc = flat('(' + call + ')') if not call.startswith('(') else flat(call)
def subcur(x):
    mm = re.fullmatch(r'current((?:\.2)*)\.1', x)
    return initc[mm.group(1).count('.2')] if mm else x
tuple_e = [subcur(x) for x in callc]
E = '(evalCtx (model := model) external execution witness)'
tup_e = '(' + ', '.join(re.sub(r'\bctx\b', E, x) for x in tuple_e) + ', ())'
mo = re.search(r'^  h100_48 : \(∀ i : Fin 2, parallel_generatedRoot_100 backend hashModel params i \((.*?)\) \(\(\(generatedRoot\.w_100_0 ctx\) i\)', of, re.M)
tup_o_list = flat('(' + mo.group(1) + ')')
tup_o = '(' + ', '.join(re.sub(r'\bctx\b', 'octx', x) for x in tup_o_list) + ', ())'

T = json.load(open(Path(__file__).with_name('agree_step_run_tables.json')))
pk = {int(k): v for k, v in T['pk'].items()}
lane = T['lane']
src = ''.join(open(p).read() for p in sorted(glob.glob(str(P / 'generated/Stage_obfuscate_*.lean'))))
of_groups = {}
for m in re.finditer(r'^structure generatedRoot\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', of, re.M):
    for f in re.findall(r'^  (h\d+_\d+) :', m.group(2), re.M):
        of_groups[f] = int(m.group(1))
lane_groups = {}
for m in re.finditer(r'^structure parallel_generatedRoot_100\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', of, re.M):
    if re.search(r'^  hout :', m.group(2), re.M):
        lane_hout = int(m.group(1))
stride = {}
for w, (N, p, q) in pk.items():
    d = re.search(rf'def generatedRoot\.w_{q}_0  \(ctx : \S+\) : .* :=\n  (.*)', src).group(1).strip()
    stride[w] = int(d)
art = {}
for m in re.finditer(r'theorem art_(\d+) .*?=\n      Stage_obfuscate\.generatedRoot\.w_(\d+)_0 octx', open(P / 'proof/LHArtifacts.lean').read(), re.S):
    art[int(m.group(1))] = int(m.group(2))
agree = open(P / 'proof/LHAgreeStepGen.lean').read()
top = agree[agree.index('theorem agree_sequential_generatedRoot_79__parallel_generatedRoot_100'):]
stmt = top[:top.index(':= by\n')]
leaves = re.findall(r'\n    \((leaf\d+) : (.*?)\)(?=\n    \(leaf|\s*:\n)', stmt, re.S)
concl = stmt[stmt.rindex(') :\n') + 4:].strip()
tup_e_q = tup_e.replace('(generatedRoot.', '(Stage_evaluate.generatedRoot.')
tup_o_q = tup_o.replace('(generatedRoot.', '(Stage_obfuscate.generatedRoot.')
EC = '(evalCtx (model := model) external execution witness)'
CE = f'(⟨{tup_e_q}, w⟩ : Stage_evaluate.sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)'
CO = f'(⟨{tup_o_q}, wo⟩ : Stage_obfuscate.parallel_generatedRoot_100.Ctx Backend.backend model GeneratedClaim.stage_0_params x)'
outs_o = '(' + ', '.join(f'Stage_obfuscate.generatedRoot.w_100_{k}_0 octx x'.replace('_0_0', '_0') if False else f'Stage_obfuscate.generatedRoot.w_100_{k} octx x' for k in range(49)) + ', ())'
ewires = sorted(set(int(n) for n in re.findall(r'Stage_evaluate\.generatedRoot\.w_(\d+)_0', tup_e_q)))
used_art = [n for n in ewires if n in art]
used_pk = sorted({art[n] for n in used_art if art[n] in pk})
lines = []
for n in used_art:
    lines.append(f'  have eE{n} := art_{n} (external := external) (execution := execution) octx hob witness')
for wv in used_pk:
    N, p, q = pk[wv]
    S = stride[wv]
    g = of_groups[f'h{wv}_0']
    lines.append(f'''  have pm{wv} : ∀ off : Int, 0 ≤ off → off < {S} →
      familyAtInt (Stage_obfuscate.generatedRoot.w_{wv}_0 octx) (Int.ofNat x * {S} + off) =
        familyAtInt (Stage_obfuscate.generatedRoot.w_100_{p} octx x) off := by
    intro off h0 h1
    refine pack_member' (S := {S}) rfl (fun m ↦ ?_) x h0 h1
    obtain ⟨w4, w6, hcc⟩ := OF.c{g}.h{wv}_0 m
    exact ⟨w4, w6, hcc⟩
  have pz{wv} : familyAtInt (Stage_obfuscate.generatedRoot.w_{wv}_0 octx) (Int.ofNat x * {S}) =
      familyAtInt (Stage_obfuscate.generatedRoot.w_100_{p} octx x) 0 := by
    simpa using pm{wv} 0 (by norm_num) (by norm_num)''' + (f'''
  have p1{wv} : familyAtInt (Stage_obfuscate.generatedRoot.w_{wv}_0 octx) (Int.ofNat x) =
      familyAtInt (Stage_obfuscate.generatedRoot.w_100_{p} octx x) 0 := by
    simpa using pm{wv} 0 (by norm_num) (by norm_num)''' if S == 1 else ''))
# external inputs: evaluation root wires that are external, obfuscation root wires that are inputs
corr = open(P / 'proof/LHCorrect.lean').read()
ev = re.search(r'generatedRoot\.InputType :=\n  \((.*)\)\n', corr).group(1)
evc = [c.strip() for c in ev.split(', ')]
esrc = ''.join(open(q).read() for q in sorted(glob.glob(str(P / 'generated/Stage_evaluate_*.lean'))))
ext_e = {}
for n in ewires:
    d = re.search(rf'def generatedRoot\.w_{n}_0  \(ctx : \S+\) : .* :=\n  ctx\.inputs((?:\.2)*)\.1\n', esrc)
    if d and evc[d.group(1).count('.2')].startswith('external.'):
        ext_e[n] = evc[d.group(1).count('.2')]
for n, v in ext_e.items():
    lines.append(f'  have eX{n} : Stage_evaluate.generatedRoot.w_{n}_0 {EC} = {v} := rfl')
bf = open(P / 'proof/LHBridgeLast.lean').read()
ob = re.search(r'abbrev obfInputs .*?:=\n  \((.*)\)\n', bf, re.S).group(1)
obc = [c.strip() for c in ob.split(', ')]
owires = sorted(set(int(n) for n in re.findall(r'Stage_obfuscate\.generatedRoot\.w_(\d+)_0 octx', tup_o_q)))
ext_o = {}
for n in owires:
    d = re.search(rf'def generatedRoot\.w_{n}_0  \(ctx : \S+\) : .* :=\n  ctx\.inputs((?:\.2)*)\.1\n', src)
    if d:
        k = d.group(1).count('.2')
        ext_o[n] = (k, obc[k])
for n, (k, v) in ext_o.items():
    lines.append(f'  have oX{n} : Stage_obfuscate.generatedRoot.w_{n}_0 octx = {v} := by\n'
                 f'    show octx.inputs{".2" * k}.1 = _\n    rw [hin]')
lines.append(f'''  have hoL := ((Stage_obfuscate.parallel_generatedRoot_100.facts {CO} hbo).c{lane_hout}).hout
  simp only [Stage_obfuscate.parallel_generatedRoot_100.outs, Prod.mk.injEq] at hoL''')
for p, lw in enumerate(lane):
    lines.append(f'  have hL{p} : Stage_obfuscate.generatedRoot.w_100_{p} octx x = '
                 f'Stage_obfuscate.parallel_generatedRoot_100.{lw} {CO} := hoL{".2" * p}.1')
lines.append('''  have hz0 : Int.ofNat 0 * 2 + Int.ofNat x = Int.ofNat x := by simp''')
lines.append('''  have hx2 : (Int.ofNat x) % 2 = Int.ofNat x := by have := x.isLt; simp only [Int.ofNat_eq_coe]; omega
  have hxf : (Int.ofNat x).fmod 2 = Int.ofNat x := by
    rw [Int.fmod_eq_emod_of_nonneg _ (by norm_num)]; exact hx2
  have hxd : (Int.ofNat x).fdiv 2 = 0 := by
    have := x.isLt
    rw [Int.fdiv_eq_ediv_of_nonneg _ (by norm_num)]; simp only [Int.ofNat_eq_coe]; omega''')
simpset = ', '.join([f'eX{n}' for n in ext_e] + [f'oX{n}' for n in ext_o] + [f'eE{n}' for n in used_art] + [f'hL{p}' for p in range(len(lane))] +
                    ['hxbit', 'hz0', 'hx2', 'hxf', 'hxd', 'Int.ofNat_zero', 'zero_mul', 'zero_add', 'mul_one', 'add_zero'])
pms = ', '.join([f'pm{wv}' for wv in used_pk] + [f'pz{wv}' for wv in used_pk] +
                [f'p1{wv}' for wv in used_pk if stride[wv] == 1])
proofs = []
for name, text in leaves:
    vs = re.findall(r'∀ (\w+) : Nat, \1 < (\d+) →', text)
    intro = ('intro ' + ' '.join(f'{v} h{v}' for v, _ in vs) + '\n    ') if vs else ''
    if 'w_388_1' in text:
        proofs.append('  · exact loopconst')
        continue
    pmrw = (f'\n    all_goals (try simp (disch := ((try simp only [Int.ofNat_eq_coe] at *); omega)) only [{pms}])'
            f'\n    all_goals (try simp only [{", ".join(f"hL{p}" for p in range(len(lane)))}])') if pms else ''
    proofs.append(f'  · {intro}simp only [{simpset}]{pmrw}\n    all_goals (try rfl)')
c2 = concl.replace(' ce)', f' {CE})').replace(' co)', f' {CO})').replace('ce L hm', f'{CE} Backend.layout0 layout0_digits')
out = f'''import LHAgreeStepGen
import LHArtifacts
import LHAgreeLastRun

/-! The refreshing step's key agreement in a run: its leaves discharged. -/

set_option maxHeartbeats 8000000
set_option autoImplicit false
set_option linter.unusedSimpArgs false
set_option linter.unreachableTactic false
set_option linter.unusedTactic false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

theorem agree_step_run {{model : HashModel}} {{external : GeneratedClaim.ExternalInputs}}
    {{execution : GeneratedClaim.Execution}}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (x : Fin 2) (hxbit : familyAtInt external.input_22 (Int.ofNat 0) = Int.ofNat x)
    (w : Stage_evaluate.sequential_generatedRoot_79.Witness) {{oe : _}}
    (hb : Stage_evaluate.sequential_generatedRoot_79.body Backend.backend model GeneratedClaim.stage_1_params 0
      {tup_e_q} oe w)
    (wo : Stage_obfuscate.parallel_generatedRoot_100.Witness)
    (hbo : Stage_obfuscate.parallel_generatedRoot_100.body Backend.backend model GeneratedClaim.stage_0_params x
      {tup_o_q} {outs_o} wo)
    (loopconst : Stage_evaluate.sequential_generatedRoot_79.w_388_1 {CE} =
      Stage_obfuscate.parallel_generatedRoot_100.w_143_1 {CO}) :
    {c2} := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
''' + '\n'.join(lines) + f'''
  refine agree_sequential_generatedRoot_79__parallel_generatedRoot_100 {CE} {CO} hb hbo backend_layout layout0_digits
    {" ".join("?_" for _ in leaves)}
''' + '\n'.join(proofs) + '\n\nend LHProof\n'
if __name__ == '__main__':
    (P / 'proof/LHAgreeStepRun.lean').write_text(out)
    print(len(leaves), 'leaves', used_art, used_pk)
