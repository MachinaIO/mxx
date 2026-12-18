#!/usr/bin/env python3
"""The refresh step's PRF selector slots from the obfuscation's published selector families.

For every selector site `site_<S>_<N>` of the evaluation's step (a MulPrivate slot whose top rows
are sampled with an RHS tag `RhsId(k)`), emit

  theorem hsel_<S>_<N> (ctx) (hbody) (h_seed : S.w_seed ctx = seed) (hd0 : i_0 = x / 2)
    (hd1 : S.w_chunk ctx = x % 2) (h_f0 : S.w_f0 ctx = Fb0) (h_f1 : S.w_f1 ctx = Fb1)
    (hoff : S.w_off ctx = K x) (hF : <published relation at K x + s>) (hs : 0 ≤ m < K) :
    ∀ j, t • site.top ctx j + site.bot ctx j = table[K x + m] (t, 1) G

where the slot reads its bottom rows at `off + m` and `m = S.w_m ctx` is its member.

Usage: gen_lh_refsel.py <package dir> <out module> [site...]   (all selector sites by default)
"""
import re
import sys
from pathlib import Path

STRIDE = {1: 16, 2: 16, 3: 17600, 4: 17600, 5: 88000, 6: 88000}


def main():
    package = Path(sys.argv[1])
    out_name = sys.argv[2]
    wanted = set(sys.argv[3:])
    gen = package / 'generated'
    parts = ''.join(p.read_text() for p in sorted(gen.glob('Stage_evaluate_Part_*.lean')))
    facts = ''.join(p.read_text() for p in sorted(gen.glob('Stage_evaluate_Facts_Part_*.lean')))
    sites = ''.join(p.read_text() for p in sorted((package / 'proof').glob('LHSitesStep_*.lean')))
    defs = parts + facts

    def wire_def(scope, wire):
        m = re.search(rf'^(?:noncomputable )?def {re.escape(scope)}\.{wire}  \(ctx : \S+\) : [^\n]* :=\n  (.*)$', defs, re.M)
        return m.group(1) if m else None

    def fact(scope, field):
        """The facts group and statement of `field` of `scope`."""
        for m in re.finditer(rf'^structure {re.escape(scope)}\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', facts, re.M):
            fm = re.search(rf'^  {field} : (.*)$', m.group(2), re.M)
            if fm:
                return m.group(1), fm.group(1)
        return None, None

    lemmas = []
    for m in re.finditer(r'^noncomputable abbrev (site_(\S+)_(\d+))\.top (\{.*?)\n    \(ctx : (\S+)\.Ctx backend hashModel params ([^)]*)\) : '
                         r'Fin 2 → ExactMatrix modulus_0 8 1 25 :=\n  (.*)$', sites, re.M):
        site, scope, node, binders, scope2, idx, body = m.groups()
        if wanted and site not in wanted:
            continue
        tag = re.search(r'completeHashTag \(\[([\d, ]+)\]\)', body)
        if not tag:
            continue
        tagtext = bytes(int(b) for b in tag.group(1).split(', ')).decode()
        rid = re.fullmatch(r'rns-bgg/rhs/RhsId\((\d+)\)/\d+/\d+', tagtext)
        if not rid:
            continue
        rid = int(rid.group(1))
        if rid not in STRIDE:
            # Not a PRF selector slot (e.g. the transition's RHS).
            continue
        K = STRIDE[rid]
        seed = re.search(rf'sample modulus_0 8 1 25 \({scope}\.(w_\d+_\d+) ctx\)', body).group(1)
        dom = re.search(rf'\.u64Le \(\(Int\.ofNat (i_\d+)\)\), \.u64Le \({scope}\.(w_\d+_\d+) ctx\)', body)
        d0, chunk = dom.groups()
        bm = re.search(rf'abbrev {site}\.bot [^\n]*\n[^\n]*\n  !\[\({scope}\.(w_\d+_\d+) ctx\), \({scope}\.(w_\d+_\d+) ctx\)\]', sites)
        b0, b1 = bm.groups()
        g0, f0 = fact(scope, f'h{b0.split("_")[1]}_0')
        g1, f1 = fact(scope, f'h{b1.split("_")[1]}_0')
        fam0, ixw = re.fullmatch(rf'MxxRuntime\.familyGetDynamic \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.{b0} ctx\)', f0).groups()
        fam1, ixw1 = re.fullmatch(rf'MxxRuntime\.familyGetDynamic \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.(w_\d+_\d+) ctx\) \({scope}\.{b1} ctx\)', f1).groups()
        assert ixw == ixw1, site
        off, mem = re.fullmatch(rf'\(\({scope}\.(w_\d+_\d+) ctx\) \+ \({scope}\.(w_\d+_\d+) ctx\)\)', wire_def(scope, ixw)).groups()
        n = lambda w: w.split('_')[1]
        top = lambda k: (f'Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs{rid} hashModel ({scope}.{seed} ctx) '
                         f'(Int.ofNat {d0}) ({scope}.{chunk} ctx) ({scope}.{mem} ctx) {k}')
        lemmas.append(f'''
/-- **The selector slot `{site}`** (`{tagtext}`). -/
theorem hsel_{scope}_{node} {binders}
    (ctx : {scope}.Ctx backend hashModel params {idx}) {{outputs : _}}
    (hbody : {scope}.body backend hashModel params {idx} ctx.inputs outputs ctx.witness)
    {{seed : ByteArray}} {{Fb0 Fb1 : Fin {2 * K} → ExactMatrix modulus_0 8 1 25}} {{tab : Fin {2 * K} → Int}}
    {{x : Fin 2}} {{tp : ErrorPoly 8}} {{G : ExactMatrix modulus_0 8 1 25}}
    (hseed : {scope}.{seed} ctx = seed) (hd0 : (Int.ofNat {d0}) = Int.fdiv (x : Nat) 2)
    (hd1 : {scope}.{chunk} ctx = Int.fmod (x : Nat) 2)
    (hf0 : {scope}.{fam0} ctx = Fb0) (hf1 : {scope}.{fam1} ctx = Fb1)
    (hoff : {scope}.{off} ctx = {K} * ((x : Nat) : Int))
    (hF : ∀ s : Int, 0 ≤ s → s < {K} → ∀ j : Fin 2, reducePoly modulus_0 8 tp •
        ![Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs{rid} hashModel seed (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          Stage_obfuscate.prfTopR Stage_obfuscate.tagRefRhs{rid} hashModel seed (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
        ![familyAtInt Fb0 ({K} * ((x : Nat) : Int) + s), familyAtInt Fb1 ({K} * ((x : Nat) : Int) + s)] j =
        reducePoly modulus_0 8 (((familyAtInt tab ({K} * ((x : Nat) : Int) + s) : Int) : ErrorPoly 8) *
          unitPair tp j) • G)
    (hs : 0 ≤ {scope}.{mem} ctx ∧ {scope}.{mem} ctx < {K}) :
    ∀ j : Fin 2, reducePoly modulus_0 8 tp • {site}.top ctx j + {site}.bot ctx j =
      reducePoly modulus_0 8 (((familyAtInt tab ({K} * ((x : Nat) : Int) + {scope}.{mem} ctx) : Int) :
        ErrorPoly 8) * unitPair tp j) • G := by
  have F0 := ({scope}.facts ctx hbody).c{g0}
  have F1 := ({scope}.facts ctx hbody).c{g1}
  have htop : {site}.top ctx = ![{top(0)}, {top(1)}] := rfl
  have hbot : {site}.bot ctx =
      ![familyAtInt Fb0 ({K} * ((x : Nat) : Int) + {scope}.{mem} ctx),
        familyAtInt Fb1 ({K} * ((x : Nat) : Int) + {scope}.{mem} ctx)] := by
    show ![{scope}.{b0} ctx, {scope}.{b1} ctx] = _
    rw [familyGetDynamic_at F0.h{n(b0)}_0, familyGetDynamic_at F1.h{n(b1)}_0,
      show {scope}.{ixw} ctx = {scope}.{off} ctx + {scope}.{mem} ctx from rfl, hoff, hf0, hf1]
  rw [htop, hbot, hseed, hd0, hd1]
  exact hF _ hs.1 hs.2
''')
    header = '''import LHObfPrfRef
import LHSite
import LHSitesStep

/-! Generated by `generator/gen_lh_refsel.py`: the refresh step's PRF selector slots. -/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
    (package / 'proof' / f'{out_name}.lean').write_text(header + ''.join(lemmas) + '\nend Stage_evaluate\n')
    print(f'{len(lemmas)} lemmas')


if __name__ == '__main__':
    main()
