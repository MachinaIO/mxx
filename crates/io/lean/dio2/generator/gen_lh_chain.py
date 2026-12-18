#!/usr/bin/env python3
"""Compose a PRF readout chain: two bucket stages, the readout LUT, members 1.. in a loop, summed.

Usage: gen_lh_chain.py <package dir> <out module> <spec>...
  spec = D:L:s1:s2:ls1:ls2:lut:llut:sum  (e.g. scope_97:scope_985:416:479:97:160:535:226:544)

Emits `chain_<D>_<sum>`: the member sum encodes `Σ_m lutVal T (z_m) X^m (t, 1) G` for some PRF
values `z_m`, from the slot inputs, the member tables, the selector ciphertexts (existential
one-hot selectors), the helpers and the switching ciphertexts of every member.
"""
import re
import sys
from pathlib import Path


def thm(txt, name):
    m = re.search(rf'\ntheorem {re.escape(name)} (.*?) := by\n', txt, re.S)
    if not m:
        raise ValueError(name)
    return m.group(1)


def hyp(stmt, h):
    m = re.search(rf'\n    \({h} : (.*?)\)(?=\n    [\(\{{]|\s*:\n    Rel| :\n    Rel)', stmt, re.S)
    return m.group(1) if m else None


def ctxsub(text, C, idx=None):
    text = re.sub(r'\bcur\b', "cur'", text)
    text = re.sub(r'\bw\b', "w'", text)
    if idx:
        text = re.sub(rf'\b{idx}\b', 'i', text)
    return re.sub(r'\bctx\b', '@@C@@', text).replace('@@C@@', C)


def emit(spec, buckets, luts, sums):
    if spec.startswith('cbd:'):
        return emit_cbd(spec[4:], buckets, luts, sums)
    if spec.startswith('dcbd:'):
        return emit_dcbd(spec[5:], buckets, luts, sums)
    D, Lp, s1, s2, ls1, ls2, lut, llut, sm = spec.split(':')
    b1 = thm(buckets, f'bucketin_{D}_{s1}')
    b2 = thm(buckets, f'bucketin_{D}_{s2}')
    lb1 = thm(buckets, f'bucketin_{Lp}_{ls1}')
    lb2 = thm(buckets, f'bucketin_{Lp}_{ls2}')
    lu = thm(luts, f'lutmember_{D}_{lut}')
    llu = thm(luts, f'lutmember_{Lp}_{llut}')
    su = thm(sums, f'sumex_{D}_{sm}')
    binders = b1[:b1.index('\n')]
    ctxline = re.search(r'\n    \(ctx : .*?\) \{outputs : .*?\}\n', su).group(0)
    hbody = re.search(r'\n    \(hbody : .*?\)\n', su).group(0)
    # the loop body context and tuple (from the sum's hmember)
    mm = re.search(r'∀ \(cur : (.*?)\) \(w : (\S+)\.Witness\)\n      \{o : .*?\},\n      (\S+)\.body backend hashModel params (.*?) i (\(cur\.1.*?) o w →', su, re.S)
    curT, lbody, nb, tup = mm.group(1), mm.group(3), mm.group(4), mm.group(5)
    C = f'(⟨{tup}, w⟩ : {lbody}.Ctx backend hashModel params {nb} i)'
    Lidx = f'i_{len(nb.split())}'
    key = re.search(r'Rel sm (!\[!\[\(\S+ ctx\), \(\S+ ctx\)\], !\[\(\S+ ctx\), \(\S+ ctx\)\]\]) \(∑', su).group(1)
    row = re.search(r'\(∑ m : Fin 8, T \(δ m\) m\) (!\[.*?\])\n', su).group(1)

    def rhs(stmt, C=None):
        r0, r1 = hyp(stmt, 'hrhs0'), hyp(stmt, 'hrhs1')
        t = f'∃ sel : Nat → Int, ({r0}) ∧ ({r1}) ∧ ∃ k : Fin 2, sel k = 1 ∧ ∀ i : Fin 2, i ≠ k → sel i = 0'
        return ctxsub(t, C, Lidx) if C else t

    def lhyp(stmt, h, C=None):
        t = hyp(stmt, h).replace(') Bh)', ') B)').replace('] Bh', '] B')
        return ctxsub(t, C, Lidx) if C else t
    hexp0 = re.search(r'\(hexp : (.*?) = \(\(m : Nat\) : Int\)\)', lu, re.S).group(1)
    hexpL = re.search(r'\(hexp : (.*?) = \(\(m : Nat\) : Int\)\)', llu, re.S).group(1)
    base = ('(2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * B)) * (L.base / 2) + 8 * 1 * 0))')
    b2bound = (f'(2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * {base})) * (L.base / 2) + 8 * 1 * 0))')
    mbound = f'(8 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 * {b2bound} * (L.base / 2)) + 8 * (8 * 1 * 0))'
    out = f'''
/-- **The PRF readout chain `{D}`/{sm}**: members `0` (`{D}`) and `1..` (`{Lp}`), summed. -/
theorem chain_{D}_{sm} {binders}{ctxline}{hbody}    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {{G : ExactMatrix modulus_0 8 1 25}} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {{sm tp : ErrorPoly 8}} {{B e : Nat}}
    (hlab : {hyp(b1, 'hlab')})
    (hpub : {hyp(b1, 'hpub')})
    (hpriv : {hyp(b1, 'hpriv')})
    (hlp : {hyp(b1, 'hlp')})
    (hmem1 : {hyp(b1, 'hmem')})
    (hmem2 : {hyp(b2, 'hmem')})
    (R1 : {rhs(b1)})
    (R2 : {rhs(b2)})
    (hhelp : {lhyp(lu, 'hhelp')})
    (hswitch : {lhyp(lu, 'hswitch')})
    (hexp : {hexp0} = ((0 : Nat) : Int))
    (Hloop : ∀ i, i < 7 → ∀ (cur : {curT}) (w : {lbody}.Witness) {{o : {curT}}},
      {lbody}.body backend hashModel params {nb} i {tup} o w →
      ({rhs(lb1, C)}) ∧
      ({rhs(lb2, C)}) ∧
      ({lhyp(llu, 'hhelp', C)}) ∧
      ({lhyp(llu, 'hswitch', C)}) ∧
      {ctxsub(hexpL, C, Lidx)} = ((i + 1 : Nat) : Int)) :
    ∃ δ : Fin 8 → Nat, Rel sm {key}
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      {row} (8 * {mbound}) := by
  obtain ⟨sel1, r10, r11, k1, hk1, ho1⟩ := R1
  have P1 := bucketin_{D}_{s1} ctx hbody hL hexact hm hG hlab hpub hpriv hlp hmem1 sel1 r10 r11 hk1 ho1
  rw [show ∀ a : Nat, Xe (n := 8) a * Xe 0 = Xe a from fun a ↦ by simp [Xe]] at P1
  obtain ⟨sel2, r20, r21, k2, hk2, ho2⟩ := R2
  have P2 := bucketin_{D}_{s2} ctx hbody hL hexact hm hG (tp := tp) hlab hpub hlp P1 hmem2 sel2 r20 r21 hk2 ho2
  rw [← pow_add] at P2
  have M0 := lutmember_{D}_{lut} ctx hbody hL hexact hm hG T P2 hhelp hswitch hexp (by norm_num)
  refine Exists.elim (sumex_{D}_{sm} ctx hbody (P := fun _ ↦ True)
    (fun (d : Nat) (m : Nat) (j : Fin 2) ↦ reducePoly modulus_0 8 (lutVal T d * Xe m * unitPair tp j) • G)
    ⟨_, trivial, M0⟩ (fun i hi cur w o hb ↦ ?_)) (fun δ h ↦ ⟨δ, h.2⟩)
  obtain ⟨⟨sel1', r10', r11', k1', hk1', ho1'⟩, ⟨sel2', r20', r21', k2', hk2', ho2'⟩, hh', hs', he'⟩ :=
    Hloop i hi cur w hb
  have Q1 := bucketin_{Lp}_{ls1} {C} hb hL hexact hm hG hlab hpub hpriv hlp hmem1 sel1' r10' r11' hk1' ho1'
  rw [show ∀ a : Nat, Xe (n := 8) a * Xe 0 = Xe a from fun a ↦ by simp [Xe]] at Q1
  have Q2 := bucketin_{Lp}_{ls2} {C} hb hL hexact hm hG (tp := tp) hlab hpub hlp Q1 hmem2 sel2' r20' r21' hk2' ho2'
  rw [← pow_add] at Q2
  exact ⟨_, trivial, lutmember_{Lp}_{llut} {C} hb hL hexact hm hG T Q2 hh' hs' he' (by omega)⟩
'''
    return out


def emit_cbd(spec, buckets, luts, sums):
    D, Lp, s1, s2, ls1, ls2, lut1, lut, llut1, llut, sm = spec.split(':')
    b1 = thm(buckets, f'bucketin_{D}_{s1}')
    b2 = thm(buckets, f'bucketin_{D}_{s2}')
    lb1 = thm(buckets, f'bucketin_{Lp}_{ls1}')
    lb2 = thm(buckets, f'bucketin_{Lp}_{ls2}')
    lu1 = thm(luts, f'lutmember_{D}_{lut1}')
    llu1 = thm(luts, f'lutmember_{Lp}_{llut1}')
    lu = thm(luts, f'lutmember_{D}_{lut}')
    llu = thm(luts, f'lutmember_{Lp}_{llut}')
    su = thm(sums, f'sumex_{D}_{sm}')
    binders = b1[:b1.index('\n')]
    ctxline = re.search(r'\n    \(ctx : .*?\) \{outputs : .*?\}\n', su).group(0)
    hbody = re.search(r'\n    \(hbody : .*?\)\n', su).group(0)
    # the loop body context and tuple (from the sum's hmember)
    mm = re.search(r'∀ \(cur : (.*?)\) \(w : (\S+)\.Witness\)\n      \{o : .*?\},\n      (\S+)\.body backend hashModel params (.*?) i (\(cur\.1.*?) o w →', su, re.S)
    curT, lbody, nb, tup = mm.group(1), mm.group(3), mm.group(4), mm.group(5)
    C = f'(⟨{tup}, w⟩ : {lbody}.Ctx backend hashModel params {nb} i)'
    Lidx = f'i_{len(nb.split())}'
    key = re.search(r'Rel sm (!\[!\[\(\S+ ctx\), \(\S+ ctx\)\], !\[\(\S+ ctx\), \(\S+ ctx\)\]\]) \(∑', su).group(1)
    row = re.search(r'\(∑ m : Fin 8, T \(δ m\) m\) (!\[.*?\])\n', su).group(1)

    def rhs(stmt, C=None):
        r0, r1 = hyp(stmt, 'hrhs0'), hyp(stmt, 'hrhs1')
        t = f'∃ sel : Nat → Int, ({r0}) ∧ ({r1}) ∧ ∃ k : Fin 2, sel k = 1 ∧ ∀ i : Fin 2, i ≠ k → sel i = 0'
        return ctxsub(t, C, Lidx) if C else t

    def lhyp(stmt, h, C=None):
        t = hyp(stmt, h).replace(') Bh)', ') B)').replace('] Bh', '] B')
        return ctxsub(t, C, Lidx) if C else t
    m0 = re.search(r'\(hexp : (.*?) = \(\(m : Nat\) : Int\)\)', lu, re.S)
    hexp0 = m0.group(1) if m0 else None
    hexpL = re.search(r'\(hexp : (.*?) = \(\(m : Nat\) : Int\)\)', llu, re.S).group(1)
    base = ('(2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * B)) * (L.base / 2) + 8 * 1 * 0))')
    b2bound = (f'(2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * {base})) * (L.base / 2) + 8 * 1 * 0))')
    l1bound = f'(8 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 * {b2bound} * (L.base / 2)) + 8 * (8 * 1 * 0))'
    mbound = f'(8 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 * {l1bound} * (L.base / 2)) + 8 * (8 * 1 * 0))'
    hexp_hyp = f'    (hexp : {hexp0} = ((0 : Nat) : Int))\n' if hexp0 else ''
    # The member loop reads the rows it is passed: where it is passed the parent's
    # `familyGetStatic` read of a family member, convert the hypothesis to that read.
    from gen_lh_slots import load_facts
    facts = FACTS[0] if FACTS else FACTS.append(load_facts(PKG[0] / 'generated')[0]) or FACTS[0]
    conv, margs = [], {}
    for h in ('hlab', 'hpub', 'hpriv', 'hlp'):
        text, used = hyp(b1, h), []
        for fam in dict.fromkeys(re.findall(rf'\(({D}\.w_\d+_\d+) ctx 0\)', text)):
            hit = [(k, v) for k, v in facts[D].items()
                   if v[1] == f'MxxRuntime.familyGetStatic ({fam} ctx) (0) ({D}.w_{k[1:]} ctx)']
            if hit and f'({D}.w_{hit[0][0][1:]} ctx)' in tup:
                k, (g, _) = hit[0]
                text = text.replace(f'({fam} ctx 0)', f'({D}.w_{k[1:]} ctx)')
                used.append(f'familyGetStatic_eq (k := 0) (by norm_num) FD.c{g}.{k}')
        if used:
            conv.append(f'  have {h}M : {text} := by\n    rw [{", ".join(used)}]\n    exact {h}')
            margs[h] = f'{h}M'
        else:
            margs[h] = h
    conv_lines = ('  have FD := ' + D + '.facts ctx hbody\n' + '\n'.join(conv) + '\n') if conv else ''
    lh = ' '.join(margs[h] for h in ('hlab', 'hpub', 'hpriv', 'hlp'))
    lh2 = ' '.join(margs[h] for h in ('hlab', 'hpub', 'hlp'))
    if hexp0:
        m0_lines = f'  have M0 := lutmember_{D}_{lut} ctx hbody hL hexact hm hG T M1 hhelp hswitch hexp (by norm_num)\n'
    else:
        # A member 0 without a monomial shift: its target is `lutVal T z * Xe 0`.
        m0_lines = (f'  have M0 := Rel.target_eq (lutmember_{D}_{lut} ctx hbody hL hexact hm hG T M1 hhelp hswitch)\n'
                    f'    (t\' := fun j ↦ reducePoly modulus_0 8 (lutVal T _ * Xe ((0 : Nat)) * unitPair tp j) • G)\n'
                    f'    (funext fun j ↦ by rw [show Xe (n := 8) 0 = 1 from pow_zero _, mul_one])\n')
    out = f'''
/-- **The PRF CBD chain `{D}`/{sm}**: members `0` (`{D}`) and `1..` (`{Lp}`), summed. -/
theorem cbdchain_{D}_{sm} {binders}{ctxline}{hbody}    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {{G : ExactMatrix modulus_0 8 1 25}} (hG : gadgetMatrixRuns backend 4096 25 G)
    (t1 : Fin 8 → Nat) (T : Fin 8 → ErrorPoly 8) {{sm tp : ErrorPoly 8}} {{B e : Nat}}
    (hlab : {hyp(b1, 'hlab')})
    (hpub : {hyp(b1, 'hpub')})
    (hpriv : {hyp(b1, 'hpriv')})
    (hlp : {hyp(b1, 'hlp')})
    (hmem1 : {hyp(b1, 'hmem')})
    (hmem2 : {hyp(b2, 'hmem')})
    (R1 : {rhs(b1)})
    (R2 : {rhs(b2)})
    (hhelp1 : {lhyp(lu1, 'hhelp')})
    (hswitch1 : {lhyp(lu1, 'hswitch').replace('lutCoef T i', 'lutCoef (fun k ↦ Xe (t1 k)) i')})
    (hhelp : {lhyp(lu, 'hhelp')})
    (hswitch : {lhyp(lu, 'hswitch')})
{hexp_hyp}    (Hloop : ∀ i, i < 7 → ∀ (cur : {curT}) (w : {lbody}.Witness) {{o : {curT}}},
      {lbody}.body backend hashModel params {nb} i {tup} o w →
      ({rhs(lb1, C)}) ∧
      ({rhs(lb2, C)}) ∧
      ({lhyp(llu1, 'hhelp', C)}) ∧
      ({lhyp(llu1, 'hswitch', C).replace('lutCoef T i', 'lutCoef (fun k ↦ Xe (t1 k)) i')}) ∧
      ({lhyp(llu, 'hhelp', C)}) ∧
      ({lhyp(llu, 'hswitch', C)}) ∧
      {ctxsub(hexpL, C, Lidx)} = ((i + 1 : Nat) : Int)) :
    ∃ δ : Fin 8 → Nat, Rel sm {key}
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      {row} (8 * {mbound}) := by
{conv_lines}  obtain ⟨sel1, r10, r11, k1, hk1, ho1⟩ := R1
  have P1 := bucketin_{D}_{s1} ctx hbody hL hexact hm hG hlab hpub hpriv hlp hmem1 sel1 r10 r11 hk1 ho1
  rw [show ∀ a : Nat, Xe (n := 8) a * Xe 0 = Xe a from fun a ↦ by simp [Xe]] at P1
  obtain ⟨sel2, r20, r21, k2, hk2, ho2⟩ := R2
  have P2 := bucketin_{D}_{s2} ctx hbody hL hexact hm hG (tp := tp) hlab hpub hlp P1 hmem2 sel2 r20 r21 hk2 ho2
  rw [← pow_add] at P2
  have M1 := lutmember_{D}_{lut1} ctx hbody hL hexact hm hG (fun k ↦ Xe (t1 k)) P2 hhelp1 hswitch1
  rw [lutVal_monomial] at M1
{m0_lines}  refine Exists.elim (sumex_{D}_{sm} ctx hbody (P := fun _ ↦ True)
    (fun (d : Nat) (m : Nat) (j : Fin 2) ↦ reducePoly modulus_0 8 (lutVal T d * Xe m * unitPair tp j) • G)
    ⟨_, trivial, M0⟩ (fun i hi cur w o hb ↦ ?_)) (fun δ h ↦ ⟨δ, h.2⟩)
  obtain ⟨⟨sel1', r10', r11', k1', hk1', ho1'⟩, ⟨sel2', r20', r21', k2', hk2', ho2'⟩, hh1', hs1', hh', hs', he'⟩ :=
    Hloop i hi cur w hb
  have Q1 := bucketin_{Lp}_{ls1} {C} hb hL hexact hm hG {lh} hmem1 sel1' r10' r11' hk1' ho1'
  rw [show ∀ a : Nat, Xe (n := 8) a * Xe 0 = Xe a from fun a ↦ by simp [Xe]] at Q1
  have Q2 := bucketin_{Lp}_{ls2} {C} hb hL hexact hm hG (tp := tp) {lh2} Q1 hmem2 sel2' r20' r21' hk2' ho2'
  rw [← pow_add] at Q2
  have Q3 := lutmember_{Lp}_{llut1} {C} hb hL hexact hm hG (fun k ↦ Xe (t1 k)) Q2 hh1' hs1'
  rw [lutVal_monomial] at Q3
  exact ⟨_, trivial, lutmember_{Lp}_{llut} {C} hb hL hexact hm hG T Q3 hh' hs' he' (by omega)⟩
'''
    return out


def emit_dcbd(spec, buckets, luts, sums):
    """`emit_cbd` with explicit selectors and PRF sums `z m`: the target is a function of them."""
    D, Lp, s1, s2, ls1, ls2, lut1, lut, llut1, llut, sm = spec.split(':')
    b1 = thm(buckets, f'bucketin_{D}_{s1}')
    b2 = thm(buckets, f'bucketin_{D}_{s2}')
    lb1 = thm(buckets, f'bucketin_{Lp}_{ls1}')
    lb2 = thm(buckets, f'bucketin_{Lp}_{ls2}')
    lu1 = thm(luts, f'lutmember_{D}_{lut1}')
    llu1 = thm(luts, f'lutmember_{Lp}_{llut1}')
    lu = thm(luts, f'lutmember_{D}_{lut}')
    llu = thm(luts, f'lutmember_{Lp}_{llut}')
    su = thm(sums, f'sumex_{D}_{sm}')  # the statement's shape; the proof uses `sum_`
    binders = b1[:b1.index('\n')]
    ctxline = re.search(r'\n    \(ctx : .*?\) \{outputs : .*?\}\n', su).group(0)
    hbody = re.search(r'\n    \(hbody : .*?\)\n', su).group(0)
    # the loop body context and tuple (from the sum's hmember)
    mm = re.search(r'∀ \(cur : (.*?)\) \(w : (\S+)\.Witness\)\n      \{o : .*?\},\n      (\S+)\.body backend hashModel params (.*?) i (\(cur\.1.*?) o w →', su, re.S)
    curT, lbody, nb, tup = mm.group(1), mm.group(3), mm.group(4), mm.group(5)
    C = f'(⟨{tup}, w⟩ : {lbody}.Ctx backend hashModel params {nb} i)'
    Lidx = f'i_{len(nb.split())}'
    key = re.search(r'Rel sm (!\[!\[\(\S+ ctx\), \(\S+ ctx\)\], !\[\(\S+ ctx\), \(\S+ ctx\)\]\]) \(∑', su).group(1)
    row = re.search(r'\(∑ m : Fin 8, T \(δ m\) m\) (!\[.*?\])\n', su).group(1)

    def rhs(stmt, sel, k, C=None):
        r0, r1 = hyp(stmt, 'hrhs0'), hyp(stmt, 'hrhs1')
        r0, r1 = (re.sub(r'\bsel\b', sel, r) for r in (r0, r1))
        t = f'({r0}) ∧ ({r1}) ∧ {sel} ({k}) = 1 ∧ ∀ s : Fin 2, s ≠ ({k}) → {sel} s = 0'
        return ctxsub(t, C, Lidx) if C else t

    def expo(stmt, acc, k, C=None):
        """The bucket's exponent `slotExp e (...)` at slot `k`."""
        m = re.search(r'reducePoly modulus_0 8 \(\(Xe \((slotExp e .*?)\) \* ' + re.escape(acc) + r'\) \* unitPair', stmt, re.S)
        t = re.sub(r'\s+', ' ', m.group(1)).replace('((k : Nat) : Int)', f'(({k} : Nat) : Int)')
        return ctxsub(t, C, Lidx) if C else t

    def lhyp(stmt, h, C=None):
        t = hyp(stmt, h).replace(') Bh)', ') B)').replace('] Bh', '] B')
        return ctxsub(t, C, Lidx) if C else t
    m0 = re.search(r'\(hexp : (.*?) = \(\(m : Nat\) : Int\)\)', lu, re.S)
    hexp0 = m0.group(1) if m0 else None
    hexpL = re.search(r'\(hexp : (.*?) = \(\(m : Nat\) : Int\)\)', llu, re.S).group(1)
    base = ('(2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * B)) * (L.base / 2) + 8 * 1 * 0))')
    b2bound = (f'(2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * {base})) * (L.base / 2) + 8 * 1 * 0))')
    l1bound = f'(8 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 * {b2bound} * (L.base / 2)) + 8 * (8 * 1 * 0))'
    mbound = f'(8 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 * {l1bound} * (L.base / 2)) + 8 * (8 * 1 * 0))'
    hexp_hyp = f'    (hexp : {hexp0} = ((0 : Nat) : Int))\n' if hexp0 else ''
    # The member loop reads the rows it is passed: where it is passed the parent's
    # `familyGetStatic` read of a family member, convert the hypothesis to that read.
    from gen_lh_slots import load_facts
    facts = FACTS[0] if FACTS else FACTS.append(load_facts(PKG[0] / 'generated')[0]) or FACTS[0]
    conv, margs = [], {}
    for h in ('hlab', 'hpub', 'hpriv', 'hlp'):
        text, used = hyp(b1, h), []
        for fam in dict.fromkeys(re.findall(rf'\(({D}\.w_\d+_\d+) ctx 0\)', text)):
            hit = [(k, v) for k, v in facts[D].items()
                   if v[1] == f'MxxRuntime.familyGetStatic ({fam} ctx) (0) ({D}.w_{k[1:]} ctx)']
            if hit and f'({D}.w_{hit[0][0][1:]} ctx)' in tup:
                k, (g, _) = hit[0]
                text = text.replace(f'({fam} ctx 0)', f'({D}.w_{k[1:]} ctx)')
                used.append(f'familyGetStatic_eq (k := 0) (by norm_num) FD.c{g}.{k}')
        if used:
            conv.append(f'  have {h}M : {text} := by\n    rw [{", ".join(used)}]\n    exact {h}')
            margs[h] = f'{h}M'
        else:
            margs[h] = h
    conv_lines = ('  have FD := ' + D + '.facts ctx hbody\n' + '\n'.join(conv) + '\n') if conv else ''
    lh = ' '.join(margs[h] for h in ('hlab', 'hpub', 'hpriv', 'hlp'))
    lh2 = ' '.join(margs[h] for h in ('hlab', 'hpub', 'hlp'))
    if hexp0:
        m0_lines = f'  have M0 := lutmember_{D}_{lut} ctx hbody hL hexact hm hG T M1 hhelp hswitch hexp (by norm_num)\n'
    else:
        # A member 0 without a monomial shift: its target is `lutVal T z * Xe 0`.
        m0_lines = (f'  have M0 := Rel.target_eq (lutmember_{D}_{lut} ctx hbody hL hexact hm hG T M1 hhelp hswitch)\n'
                    f'    (t\' := fun j ↦ reducePoly modulus_0 8 (lutVal T _ * Xe ((0 : Nat)) * unitPair tp j) • G)\n'
                    f'    (funext fun j ↦ by rw [show Xe (n := 8) 0 = 1 from pow_zero _, mul_one])\n')
    out = f'''
/-- **The PRF CBD chain `{D}`/{sm}**: members `0` (`{D}`) and `1..` (`{Lp}`), summed. -/
theorem dcbdchain_{D}_{sm} {binders}{ctxline}{hbody}    {{L : MxxRuntime.RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {{G : ExactMatrix modulus_0 8 1 25}} (hG : gadgetMatrixRuns backend 4096 25 G)
    (t1 : Fin 8 → Nat) (T : Fin 8 → ErrorPoly 8) {{sm tp : ErrorPoly 8}} {{B e : Nat}}
    (hlab : {hyp(b1, 'hlab')})
    (hpub : {hyp(b1, 'hpub')})
    (hpriv : {hyp(b1, 'hpriv')})
    (hlp : {hyp(b1, 'hlp')})
    (hmem1 : {hyp(b1, 'hmem')})
    (hmem2 : {hyp(b2, 'hmem')})
    (sel1 sel2 : Nat → Int) (k1 k2 : Fin 2)
    (R1 : {rhs(b1, 'sel1', 'k1')})
    (R2 : {rhs(b2, 'sel2', 'k2')})
    (z : Nat → Nat) (hz0 : {expo(b2, 'Xe a', 'k2')} + {expo(b1, 'Xe 0', 'k1')} = z 0)
    (selL1 selL2 : Nat → Nat → Int) (kL1 kL2 : Nat → Fin 2)
    (hhelp1 : {lhyp(lu1, 'hhelp')})
    (hswitch1 : {lhyp(lu1, 'hswitch').replace('lutCoef T i', 'lutCoef (fun k ↦ Xe (t1 k)) i')})
    (hhelp : {lhyp(lu, 'hhelp')})
    (hswitch : {lhyp(lu, 'hswitch')})
{hexp_hyp}    (Hloop : ∀ i, i < 7 → ∀ (cur : {curT}) (w : {lbody}.Witness) {{o : {curT}}},
      {lbody}.body backend hashModel params {nb} i {tup} o w →
      ({rhs(lb1, 'selL1 i', 'kL1 i', C)}) ∧
      ({rhs(lb2, 'selL2 i', 'kL2 i', C)}) ∧
      {expo(lb2, 'Xe a', 'kL2 i', C)} + {expo(lb1, 'Xe 0', 'kL1 i', C)} = z (i + 1) ∧
      ({lhyp(llu1, 'hhelp', C)}) ∧
      ({lhyp(llu1, 'hswitch', C).replace('lutCoef T i', 'lutCoef (fun k ↦ Xe (t1 k)) i')}) ∧
      ({lhyp(llu, 'hhelp', C)}) ∧
      ({lhyp(llu, 'hswitch', C)}) ∧
      {ctxsub(hexpL, C, Lidx)} = ((i + 1 : Nat) : Int)) :
    Rel sm {key}
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (cbdIndex t1 (z m)) * Xe (m : Nat) * unitPair tp j) • G)
      {row} (8 * {mbound}) := by
{conv_lines}  obtain ⟨r10, r11, hk1, ho1⟩ := R1
  have P1 := bucketin_{D}_{s1} ctx hbody hL hexact hm hG hlab hpub hpriv hlp hmem1 sel1 r10 r11 hk1 ho1
  rw [show ∀ a : Nat, Xe (n := 8) a * Xe 0 = Xe a from fun a ↦ by simp [Xe]] at P1
  obtain ⟨r20, r21, hk2, ho2⟩ := R2
  have P2 := bucketin_{D}_{s2} ctx hbody hL hexact hm hG (tp := tp) hlab hpub hlp P1 hmem2 sel2 r20 r21 hk2 ho2
  rw [← pow_add, hz0] at P2
  have M1 := lutmember_{D}_{lut1} ctx hbody hL hexact hm hG (fun k ↦ Xe (t1 k)) P2 hhelp1 hswitch1
  rw [lutVal_cbdIndex] at M1
{m0_lines}  refine sum_{D}_{sm} ctx hbody
    (fun (m : Nat) (j : Fin 2) ↦ reducePoly modulus_0 8 (lutVal T (cbdIndex t1 (z m)) * Xe m * unitPair tp j) • G)
    M0 (fun i hi cur w o hb ↦ ?_)
  obtain ⟨⟨r10', r11', hk1', ho1'⟩, ⟨r20', r21', hk2', ho2'⟩, hz', hh1', hs1', hh', hs', he'⟩ :=
    Hloop i hi cur w hb
  have Q1 := bucketin_{Lp}_{ls1} {C} hb hL hexact hm hG {lh} hmem1 (selL1 i) r10' r11' hk1' ho1'
  rw [show ∀ a : Nat, Xe (n := 8) a * Xe 0 = Xe a from fun a ↦ by simp [Xe]] at Q1
  have Q2 := bucketin_{Lp}_{ls2} {C} hb hL hexact hm hG (tp := tp) {lh2} Q1 hmem2 (selL2 i) r20' r21' hk2' ho2'
  rw [← pow_add, hz'] at Q2
  have Q3 := lutmember_{Lp}_{llut1} {C} hb hL hexact hm hG (fun k ↦ Xe (t1 k)) Q2 hh1' hs1'
  rw [lutVal_cbdIndex] at Q3
  exact lutmember_{Lp}_{llut} {C} hb hL hexact hm hG T Q3 hh' hs' he' (by omega)
'''
    return out


FACTS, PKG = [], []


def main():
    pkg = Path(sys.argv[1])
    PKG.append(pkg)
    out = sys.argv[2]
    proof = pkg / 'proof'
    buckets = open(proof / 'LHBucketsStep.lean').read()
    luts = open(proof / 'LHLutMembersStep.lean').read()
    sums = open(proof / 'LHSumExStep.lean').read()
    # The sampler's member sum lives in its own module.
    extra = proof / 'LHSumExSampler.lean'
    if extra.exists():
        sums += extra.read_text()
    texts = [emit(s, buckets, luts, sums) for s in sys.argv[3:]]
    header = '''import LHBucketsStep
import LHLutMembersStep
import LHSumExStep
import LHSumExSampler
import LHSumStepSampler_0
import LHCbdIndex

/-! Generated by `generator/gen_lh_chain.py`: PRF readout chains. -/

set_option autoImplicit false
set_option maxHeartbeats 16000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
open scoped BigOperators

'''
    (proof / f'{out}.lean').write_text(header + ''.join(texts) + '\nend Stage_evaluate\n')
    print(len(texts), 'chains')


if __name__ == '__main__':
    main()
