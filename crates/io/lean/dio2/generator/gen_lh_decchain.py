"""Pass 2: a decoder's fresh (CBD) or smudge chain with its selectors, helpers and switching
supplied.

Usage: gen_lh_decchain.py <D> fresh|smudge <probe log>
Emits `fresh_<D>` (the conclusion of `dcbdchain_scope_<D>_317` for explicit tables and member
exponents) or `smudge_<D>` (that of `chain_scope_<D>_544`) under decoder-level atomic hypotheses
(published selector/switching relations, offsets, selector pairs, helper wires), to stdout.

The probe log is the elaboration output of `gen_lh_chainprobe.py`'s module for the same chain
(the decoder-level form of the nested scopes' wires). `proof/LHChains<D>.lean` holds both chains.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lh_stmt  # noqa: E402
import lh_sites_sel as SS  # noqa: E402

D, KIND, LOG = sys.argv[1], sys.argv[2], sys.argv[3]
P = SS.P
FRESH = KIND == 'fresh'
SAMPLER = D == 'S79'
CHAIN = 'cbdchain_sequential_generatedRoot_79_301' if SAMPLER else (
    f'dcbdchain_scope_{D}_317' if FRESH else f'chain_scope_{D}_544')
CFILE = 'LHChainSampler.lean' if SAMPLER else ('LHDChainStep.lean' if FRESH else 'LHChainStep.lean')
sys.argv = ['x', D, CHAIN, CFILE, f'LHTmpProbe{D}']
probe_src = (Path(__file__).parent / 'gen_lh_chainprobe.py').read_text().replace(
    "(P / 'proof' / f'{OUT}.lean').write_text(src)", '').replace("print(len(uniq), 'probes')", '').replace(
    "for s, w, _ in uniq:\n    print(' ', s, w)", '')
G = {'__file__': str(Path(__file__).parent / 'gen_lh_chainprobe.py')}
exec(probe_src, G)
uniq, results, deep_closure = G['uniq'], G['results'], G['deep_closure']
PROBE = {}
for (sc, w, ctxt), e in zip(uniq, results(LOG)):
    PROBE[(sc, w, re.sub(r'\s+', ' ', ctxt))] = e
stmt = G['stmt']
bs, concl = lh_stmt.binders(stmt)
order = [lh_stmt.named(b)[0] for _, b in bs]
H = {}
for kind, b in bs:
    ns, ty = lh_stmt.named(b)
    for n in ns:
        H[n] = (kind, ty)
SC = 'sequential_generatedRoot_79' if SAMPLER else f'scope_{D}'
help_src = (P / 'proof' / 'LHRefHelpGen.lean').read_text() + (P / 'proof' / 'LHRefHelpSampler.lean').read_text()
sw_src = (P / 'proof' / 'LHRefSwitchGen.lean').read_text() + (P / 'proof' / 'LHRefSwitchSampler.lean').read_text()


def norm(t):
    return re.sub(r'\s+', ' ', t)


def probe(sc, w, ctxt):
    return PROBE[(sc, w, norm(ctxt))]


def defs_for(ctxt, extra=()):
    out = []
    for sc, w in extra:
        for d in deep_closure(sc, w, ctxt):
            if d not in out:
                out.append(d)
    return out


ARITH = ('((try simp (disch := omega) only [Int.fdiv_eq_ediv_of_nonneg, Int.fmod_eq_emod_of_nonneg, '
         'Int.ofNat_eq_natCast, Int.reduceDiv, Int.reduceMod]) <;> omega)')

# ---- the selector pairs ----------------------------------------------------------------------
# Each `R`: (∀ j, top site) ∧ (∀ cur w o, nested body → ∀ j, nested site) ∧ one-hot.
groups = {}       # tag -> (table name, top-level site fields)
hyps = []         # extra binders of fresh_D
facts = []        # proof lines


def group(tag, size):
    if tag not in groups:
        groups[tag] = f'tab{len(groups)}'
        hyps.append(f'({groups[tag]} : Fin {size} → Int)')
    return groups[tag]


def R_parts(text):
    """(top site, nested site, nested ctx text, nested binder prefix) of an R text."""
    top = re.search(r'site_(\S+?)\.top', text).group(1)
    nest = re.findall(r'site_(\S+?)\.top \(⟨', text)
    j = text.index(f'site_{nest[0]}.top (⟨') + len(f'site_{nest[0]}.top ')
    ctxt, _ = G['ctx_at'](text, j)
    return top, nest[0], ctxt


top_hyp_names = set()


def add_hyp(name, text):
    if name not in top_hyp_names:
        top_hyp_names.add(name)
        hyps.append(f'({name} : {text})')


def site_value(site, ctxt, tab, fld):
    """The selector value of a site: `familyAtInt tab (mult * x + index)`."""
    if fld['scope'] == SC and ctxt is None:
        idx = f'{SC}.{fld["hs"]}_0 ctx'.replace('_0_0', '_0')
        idx = f'{SC}.{fld["hs"]} ctx'
    else:
        idx = probe(fld['scope'], fld['hs'], ctxt)
    return f'familyAtInt {tab} ({fld["mult"]} * ((x : Nat) : Int) + {idx})'


def sel_premises(fld, tab, ctxt, top):
    """Arguments of `hsel_<site>` after the context and body: seed..hs."""
    sc = fld['scope']
    if ctxt is None:
        args = (f'(seed := {SC}.{fld["seed"]} ctx) (Fb0 := {SC}.{fld["f0"]} ctx) '
                f'(Fb1 := {SC}.{fld["f1"]} ctx) (tab := {tab}) (x := x) (tp := tp) (G := G) rfl hd0 '
                f'hd1_{fld["d1"]} rfl rfl hoff_{fld["off"]} hF_{top} ?_')
        return args
    ds = ', '.join(defs_for(ctxt, [(sc, fld[k]) for k in ('seed', 'd1', 'f0', 'f1', 'off', 'hs')]))
    tf = SS.hsel(top)
    return (f'(tab := {tab}) (x := x) (tp := tp) (G := G) rfl hd0 '
            f'(by simp only [{ds}]; exact hd1_{tf["d1"]}) rfl rfl '
            f'(by simp only [{ds}]; exact hoff_{tf["off"]}) (by simp only [{ds}]; exact hF_{top}) '
            f'(by simp only [{ds}]; constructor <;> {ARITH})')


GROUP_TOP = {}


def top_site_hyps(top):
    f = SS.hsel(top)
    tab = group(f['tag'], f['size'])
    GROUP_TOP.setdefault(f['tag'], top)
    add_hyp(f'hd1_{f["d1"]}', f'{SC}.{f["d1"]} ctx = Int.fmod (x : Nat) 2')
    add_hyp(f'hoff_{f["off"]}', f'{SC}.{f["off"]} ctx = {f["mult"]} * ((x : Nat) : Int)')
    hF = f['hF'].replace('hashModel seed', f'hashModel ({SC}.{f["seed"]} ctx)').replace(
        'familyAtInt Fb0', f'familyAtInt ({SC}.{f["f0"]} ctx)').replace(
        'familyAtInt Fb1', f'familyAtInt ({SC}.{f["f1"]} ctx)').replace('familyAtInt tab', f'familyAtInt {tab}')
    add_hyp(f'hF_{top}', hF)
    return f, tab


import lh_nest  # noqa: E402
_chain = [SC] if SAMPLER else lh_nest.chain_of(lh_nest.ef, SC, 'sequential_generatedRoot_79')
for _l in range(1, len(_chain)):
    add_hyp(f'hi{_l}', f'i_{_l} < {lh_nest.call(lh_nest.ef, _chain[_l - 1], _chain[_l])[2]}')
add_hyp('hd0', '(Int.ofNat i_0) = Int.fdiv (x : Nat) 2')

# Top-level R1, R2.
sel_defs = {}
proof = []


def R_proof(rn, text, seln, kn, a, b, pair, nn, hA_line, nest_line, ds_n, indent, exist):
    """Proof lines of a selector relation `text` with selection `pick2 a b`."""
    oh = f'(pick2_onehot {pair} {nn}.1 {nn}.2)'
    p = ' ' * indent
    if exist:
        head = f'{p}refine ⟨pick2 ({a}) ({b}), fun j ↦ ?_, fun cur\' w\' o\' hb\' j ↦ ?_, pick2k ({a}), {oh}.1, {oh}.2⟩'
    else:
        head = f'{p}refine ⟨fun j ↦ ?_, fun cur\' w\' o\' hb\' j ↦ ?_, {oh}.1, {oh}.2⟩'
    return [head,
            f'{p}· {hA_line}',
            f'{p}  simpa only [pick2_zero] using hA j' if not ds_n[0] else f'{p}  simpa only [{ds_n[0]}, pick2_zero] using hA j',
            f'{p}· {nest_line}',
            f'{p}  simpa only [{ds_n[1]}, pick2_one] using hB j']


for rn, seln, kn in [('R1', 'sel1', 'k1'), ('R2', 'sel2', 'k2')]:
    text = H[rn][1]
    exist = text.startswith('∃ sel')
    if exist:
        seln, kn = 'sel', 'k'
    top, nest, nctx = R_parts(text)
    f, tab = top_site_hyps(top)
    nf = SS.hsel(nest)
    a = site_value(top, None, tab, f)
    b = site_value(nest, nctx, tab, nf)
    add_hyp(f'hpair_{rn}', f'{a} + {b} = 1')
    add_hyp(f'hnn_{rn}', f'0 ≤ {a} ∧ 0 ≤ {b}')
    if not exist:
        sel_defs[seln] = f'(pick2 ({a}) ({b}))'
        sel_defs[kn] = f'(pick2k ({a}))'
        stmt_r = text.replace(f"{seln} ", sel_defs[seln] + " ").replace(f"({kn})", sel_defs[kn])
    else:
        stmt_r = text
    ds = ', '.join(defs_for(nctx, [(nf['scope'], nf[k]) for k in ('seed', 'd1', 'f0', 'f1', 'off', 'hs')]))
    hA = f'have hA := hsel_{top} ctx hbody {sel_premises(f, tab, None, top).replace(" ?_", "")} (by simp only [{", ".join(G["closure"](SC, f["hs"]))}]; constructor <;> {ARITH})'
    hB = f'have hB := hsel_{nest} (⟨_, w\'⟩ : {nctx.split("⟩ : ")[-1].rstrip(")")}) hb\' {sel_premises(nf, tab, nctx, top)}'
    proof.append(f'  have {rn} : {stmt_r} := by')
    proof += R_proof(rn, text, seln, kn, a, b, f'hpair_{rn}', f'hnn_{rn}', hA, hB, ('', ds), 4, exist)


# ---- LUT helpers and switching ---------------------------------------------------------------
def provider(src, name):
    t = re.search(rf'theorem {name} .*?:= by', src, re.S).group(0)
    b, c = lh_stmt.binders(t[:-len(':= by')])
    return b, c


S_ADDED = []


def help_top(lut):
    b, c = provider(help_src, f'hhelp_{lut}')
    if not S_ADDED:
        hyps.extend(([] if SAMPLER else ['{sctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0}']) +
                    ['{zS : Nat} {labelPayload : Fin 1 → ErrorPoly 8}',
                     '{anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}',
                     f'(S : refreshInput {"ctx" if SAMPLER else "sctx"} G sm tp zS B labelPayload anchor)'])
        S_ADDED.append(1)
    args = []
    for kind, bt in b:
        ns, ty = lh_stmt.named(bt)
        if kind == '(' and ns[0] != 'S':
            add_hyp(f'{ns[0]}_{lut}', re.sub(r'\bsctx\b', 'ctx', ty) if SAMPLER else ty)
            args.append(f'{ns[0]}_{lut}')
    return f'hhelp_{lut} (ctx := ctx) S {" ".join(args)}'


def switch_top(lut):
    b, c = provider(sw_src, f'hswitch_{lut}')
    F = {}
    args = []
    for kind, bt in b:
        ns, ty = lh_stmt.named(bt)
        m = re.fullmatch(r'(\S+\.w_\d+_\d+ ctx) = (F\d)', ty)
        if kind == '(' and m:
            F[m.group(2)] = m.group(1)
            args.append('rfl')
    tex = {}
    for kind, bt in b:
        ns, ty = lh_stmt.named(bt)
        if kind == '(' and ns[0] in ('hoff', 'hF'):
            t = ty.replace('((m : Nat) : Int)', '((x : Nat) : Int)').replace('8 * m + i', '8 * (x : Nat) + i')
            for f, w in F.items():
                t = re.sub(rf'\b{f}\b', f'({w})', t)
            add_hyp(f'{ns[0]}_{lut}', t)
            args.append(f'{ns[0]}_{lut}')
    m = re.search(r'lutCoef \((fun k ↦ .*?)\) i •', c)
    return f'hswitch_{lut} (ctx := ctx) (m := x) (tp := tp) (G := G) {" ".join(args)}', m.group(1)


luts_top = [re.search(r'luttotal_(\S+?)\.P ctx', H[n][1]).group(1) for n in ('hhelp1', 'hhelp') if n in H]
tabfuns = []
for k, lut in enumerate(luts_top):
    proof.append(f'  have hh{k} := {help_top(lut)}')
    sw, tf = switch_top(lut)
    proof.append(f'  have hs{k} := {sw}')
    tabfuns.append(tf)
TT = tabfuns[-1]
T1 = re.fullmatch(r'fun k ↦ Xe \((\S+) k\)', tabfuns[0]).group(1) if 't1' in H else None

# ---- the loop members ------------------------------------------------------------------------
hl = H['Hloop'][1]
mh = re.match(r'∀ i, i < 7 → ∀ \(cur : (.*?)\) \(w : (scope_\d+)\.Witness\) \{o : (.*?)\},\n\s*(.*?) →\n\s*(.*)$', hl, re.S)
conj = mh.group(5)


def split_conj(t):
    parts, d, cur, i = [], 0, '', 0
    while i < len(t):
        ch = t[i]
        if ch in '([{⟨':
            d += 1
        if ch in ')]}⟩':
            d -= 1
        if d == 0 and t.startswith(' ∧', i):
            parts.append(cur.strip())
            cur = ''
            i += 2
            continue
        cur += ch
        i += 1
    parts.append(cur.strip())
    return parts


cj = split_conj(conj)
jc = conj.index('(⟨')
C, _ = G['ctx_at'](conj, jc)


def ctx_type(ctxt):
    return re.search(r'⟩ : (scope_\d+\.Ctx backend hashModel params[^()]*)\)$', ctxt).group(1)


def nested_sel_args(fld, tab, ctxt):
    sc = fld['scope']
    top = GROUP_TOP[fld['tag']]
    tf = SS.hsel(top)
    ds = ', '.join(defs_for(ctxt, [(sc, fld[k]) for k in ('seed', 'd1', 'f0', 'f1', 'off', 'hs')]))
    return ds, (f'(tab := {tab}) (x := x) (tp := tp) (G := G) rfl hd0 '
                f'(by simp only [{ds}]; exact hd1_{tf["d1"]}) rfl rfl (by simp only [{ds}]; exact hoff_{tf["off"]}) '
                f'(by simp only [{ds}]; exact hF_{top}) (by simp only [{ds}]; constructor <;> {ARITH})')


loop_R = []
names = iter([('selL1', 'kL1'), ('selL2', 'kL2')])
for k, text in enumerate(cj):
    if 'site_' not in text.split('\n')[0] and not text.startswith('(∃ sel'):
        continue
    seln, kn = next(names)
    body = text[1:-1] if text.startswith('(∃ sel') else text
    exist = body.startswith('∃ sel')
    top = re.search(r'site_(\S+?)\.top', body).group(1)
    nest = re.findall(r'site_(\S+?)\.top \(⟨', body)[1]
    jn = body.index(f'site_{nest}.top (⟨') + len(f'site_{nest}.top ')
    nctx, _ = G['ctx_at'](body, jn)
    f, nf = SS.hsel(top), SS.hsel(nest)
    tab = group(f['tag'], f['size'])
    a = f'familyAtInt {tab} ({f["mult"]} * ((x : Nat) : Int) + {probe(f["scope"], f["hs"], C)})'
    b = f'familyAtInt {tab} ({nf["mult"]} * ((x : Nat) : Int) + {probe(nf["scope"], nf["hs"], nctx)})'
    add_hyp(f'hpair_{seln}', f'∀ i, i < 7 → {a} + {b} = 1')
    add_hyp(f'hnn_{seln}', f'∀ i, i < 7 → 0 ≤ {a} ∧ 0 ≤ {b}')
    if not exist:
        sel_defs[seln] = f'(fun i ↦ pick2 ({a}) ({b}))'
        sel_defs[kn] = f'(fun i ↦ pick2k ({a}))'
    loop_R.append((k, top, nest, nctx, f, nf, tab, seln, a, b, exist))


def project_all(t):
    """Replace nested-scope wires applied to a nested context by their probed decoder form."""
    out, pos = '', 0
    for m in re.finditer(r'\((scope_\d+)\.(w_\d+_\d+) \(⟨', t):
        if m.start() < pos:
            continue
        ctxt, sc = G['ctx_at'](t, m.end() - 2)
        if sc != m.group(1):
            continue
        end = m.end() - 2 + len(ctxt) + 1
        out += t[pos:m.start()] + probe(sc, m.group(2), ctxt)
        pos = end
    return out + t[pos:]


def subst_sel(t):
    if 'sel1' in sel_defs:
        t = t.replace('sel1 ', sel_defs['sel1'] + ' ').replace('sel2 ', sel_defs['sel2'] + ' ')
        t = t.replace('(k1)', sel_defs['k1']).replace('(k2)', sel_defs['k2'])
        t = re.sub(r'\bk1\b', sel_defs['k1'], t)
        t = re.sub(r'\bk2\b', sel_defs['k2'], t)
    for n in ('selL1', 'selL2', 'kL1', 'kL2'):
        if n in sel_defs:
            t = re.sub(rf'\b{n} i\b', f'({sel_defs[n]} i)', t)
    return t


def subst_tabs(t):
    if T1:
        t = re.sub(r'\bt1\b', T1, t)
    return re.sub(r'lutCoef T i', f'lutCoef ({TT}) i', t)


ZL = ZFUN = None
if 'z' in H:
    hz0_text = H['hz0'][1]
    Z0s = subst_sel(hz0_text[:hz0_text.rindex(' = z 0')])
    hzc = next(c for c in cj if c.startswith('slotExp'))
    ZL = subst_sel(project_all(hzc[:hzc.rindex(' = z (i + 1)')]))
    ZFUN = f'(fun m : Nat ↦ Nat.rec (motive := fun _ ↦ Nat) ({Z0s}) (fun i _ ↦ {ZL}) m)'

hl_s = subst_tabs(subst_sel(hl))
if ZL:
    hl_s = hl_s.replace('z (i + 1)', f'({ZL})')
loop_lines = ['  have Hloop : ' + hl_s + ' := by',
              '    intro i hi cur w o hb',
              '    refine ⟨' + ', '.join('?_' for _ in cj) + '⟩']
Rk = {r[0]: r for r in loop_R}
for k, c in enumerate(cj):
    if k in Rk:
        _, top, nest, nctx, f, nf, tab, seln, a, b, exist = Rk[k]
        ds_top, args_top = nested_sel_args(f, tab, C)
        ds_n, args_n = nested_sel_args(nf, tab, nctx)
        hA = f'have hA := hsel_{top} (⟨_, w⟩ : {ctx_type(C)}) hb {args_top}'
        hB = f'have hB := hsel_{nest} (⟨_, w\'⟩ : {ctx_type(nctx)}) hb\' {args_n}'
        lines = R_proof(seln, c, seln, None, a, b, f'(hpair_{seln} i hi)', f'(hnn_{seln} i hi)', hA, hB,
                        (ds_top, ds_n), 6, exist)
        loop_lines.append('    · ' + lines[0].strip())
        loop_lines += lines[1:]
    elif c.startswith('slotExp'):
        hz_wires = re.findall(r'\((scope_\d+)\.(w_\d+_\d+) \(⟨', c)
        loop_lines.append(f'    · simp only [{", ".join(defs_for(C, hz_wires))}]')
    elif re.search(r'luttotal_(\S+?)\.(P|bAt) \(⟨', c):
        m = re.search(r'luttotal_(\S+?)\.(P|bAt) \(⟨', c)
        lut = m.group(1)
        if m.group(2) == 'P':
            b_, _ = provider(help_src, f'hhelp_{lut}')
            ws = []
            for kind, bt in b_:
                ns, ty = lh_stmt.named(bt)
                if kind == '(' and ns[0] != 'S':
                    ws += re.findall(rf'({re.escape(lut.rsplit("_", 1)[0])})\.(w_\d+_\d+) ctx', ty)
            ds = ', '.join(defs_for(C, ws))
            n = sum(1 for kind, bt in b_ if kind == '(' and lh_stmt.named(bt)[0][0] != 'S')
            loop_lines.append(f'    · exact hhelp_{lut} (ctx := {C}) S ' +
                              ' '.join(f'(by simp only [{ds}] <;> assumption)' for _ in range(n)))
        else:
            b_, _ = provider(sw_src, f'hswitch_{lut}')
            ws, nrfl = [], 0
            for kind, bt in b_:
                ns, ty = lh_stmt.named(bt)
                if kind == '(':
                    ws += re.findall(rf'({re.escape(lut.rsplit("_", 1)[0])})\.(w_\d+_\d+) ctx', ty)
                    if re.fullmatch(r'\S+\.w_\d+_\d+ ctx = F\d', ty):
                        nrfl += 1
            ds = ', '.join(defs_for(C, ws))
            loop_lines.append(f'    · exact hswitch_{lut} (ctx := {C}) (m := x) (tp := tp) (G := G) ' +
                              ' '.join('rfl' for _ in range(nrfl)) +
                              f' (by simp only [{ds}]; assumption) (by simp only [{ds}]; assumption)')
    else:
        loop_lines.append('    · exp_tac')
proof += loop_lines
LUTN = {'hhelp1': 'hh0', 'hswitch1': 'hs0', 'hhelp': f'hh{len(luts_top) - 1}', 'hswitch': f'hs{len(luts_top) - 1}'}
args = []
for kind, b in bs:
    if kind != '(':
        continue
    for n in lh_stmt.named(b)[0]:
        if n == 't1':
            args.append(T1)
        elif n == 'T':
            args.append(f'({TT})')
        elif n in sel_defs:
            args.append(sel_defs[n])
        elif n == 'z':
            args.append(ZFUN)
        elif n == 'hz0':
            args.append('rfl')
        elif n in LUTN:
            args.append(LUTN[n])
        elif n == 'hexp':
            args.append('(by exp_tac)')
        else:
            args.append(n)
proof.append(f'  exact {CHAIN} {" ".join(args)}')
CONCL = concl
if T1:
    CONCL = re.sub(r'\bt1\b', T1, CONCL)
CONCL = re.sub(r'lutVal T ', f'lutVal ({TT}) ', CONCL)
if ZFUN:
    CONCL = re.sub(r'\(z m\)', f'({ZFUN} m)', CONCL)
KEEP = ['backend', 'hashModel', 'params', 'i_0', 'i_1', 'i_2', 'i_3', 'i_4', 'ctx', 'outputs', 'hbody', 'L',
        'hL', 'hexact', 'hm', 'G', 'hG', 'sm', 'tp', 'B', 'e', 'hlab', 'hpub', 'hpriv', 'hlp', 'hmem1', 'hmem2']


def keep_binders():
    out = []
    for kind, b in bs:
        ns, ty = lh_stmt.named(b)
        ks = [n for n in ns if n in KEEP]
        if ks:
            o, c = ('{', '}') if kind == '{' else ('(', ')')
            out.append(f'{o}{" ".join(ks)} : {ty}{c}')
    return out


def emit(name, concl_text, body):
    return (f'theorem {name} ' + '\n    '.join(keep_binders() + ['(x : Fin 2)'] + hyps) +
            f' :\n    {concl_text} := by\n' + body)


NAME = 'sampler_79' if SAMPLER else (f'fresh_{D}' if FRESH else f'smudge_{D}')
print(emit(NAME, CONCL, '\n'.join(proof) + '\n'))
