"""Atomic step-body/lane hypotheses of a decoder lift, read from its prototype's residual goals."""
import re, glob
from pathlib import Path
P = Path(__file__).resolve().parent.parent / 'worst-n8-labelhash'
osrc = ''.join(open(q).read() for q in sorted(glob.glob(str(P / 'generated/Stage_obfuscate_*.lean'))))
SE = 'Stage_evaluate.sequential_generatedRoot_79.'
SO = 'Stage_obfuscate.parallel_generatedRoot_100.'
EW = r'Stage_evaluate\.sequential_generatedRoot_79\.(w_\d+_\d+) cS'
OW = r'Stage_obfuscate\.parallel_generatedRoot_100\.(w_\d+_\d+) cL'
def lane_len(w):
    m = re.search(rf'def parallel_generatedRoot_100\.{w}  \(ctx : \S+\) : Fin (\d+) →', osrc)
    return int(m.group(1))
def residues(log):
    t = open(log).read()
    return [re.sub(r'\s+', ' ', g).strip() for g in re.findall(r'⊢ (.*?)(?=\n/home|\n\S|\Z)', t, re.S)]
def hyps(goals):
    eqs, packs, other = {}, {}, {}
    for g in goals:
        ef = re.findall(rf'familyAtInt \({EW}\) \({EW} \+', g)
        of_ = re.findall(rf'familyAtInt \({OW}\) (?:\({OW} \+)?', g)
        if ef or of_:
            assert len(ef) == len(of_), g[:300]
            for (a, b), (c, d) in zip(ef, of_):
                if d:
                    eqs[(a, c)] = 1; eqs[(b, d)] = 1
                else:
                    packs[(a, b, c)] = lane_len(c)
            continue
        m = re.fullmatch(rf'{EW} = {OW}', g)
        if m:
            eqs[(m.group(1), m.group(2))] = 1; continue
        if re.search(EW, g) or re.search(OW, g):
            other[g] = 1
    return list(eqs), packs, list(other)
def hyp_text(eqs, packs, other):
    out, names = [], []
    for a, c in eqs:
        n = f'he_{a}'
        out.append(f'({n} : {SE}{a} cS = {SO}{c} cL)'); names.append(n)
    for (a, b, c), K in packs.items():
        n = f'hp_{a}'
        out.append(f'({n} : ∀ t : Int, 0 ≤ t → t < {K} → familyAtInt ({SE}{a} cS) ({SE}{b} cS + t) = familyAtInt ({SO}{c} cL) t)')
        names.append(n)
    for k, g in enumerate(other):
        n = f'hq_{k}'
        out.append(f'({n} : {g})'); names.append(n)
    return out, names
if __name__ == '__main__':
    import sys
    e, p, o = hyps(residues(sys.argv[1]))
    for h in hyp_text(e, p, o)[0]: print(h[:200])
