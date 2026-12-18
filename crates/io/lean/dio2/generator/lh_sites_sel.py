"""Fields of the generated selector lemmas `hsel_<site>` (LHRefSelGen)."""
import re
from pathlib import Path

P = Path(__file__).resolve().parent.parent / 'worst-n8-labelhash'
SEL = (P / 'proof' / 'LHRefSelGen.lean').read_text()


def hsel(site):
    t = re.search(rf'theorem hsel_{site} .*?:= by', SEL, re.S).group(0)
    sc = re.search(r'\(ctx : (\S+)\.Ctx', t).group(1)
    g = lambda pat: re.search(pat, t).group(1)
    return {
        'scope': sc,
        'seed': g(rf'\(hseed : {sc}\.(w_\d+_\d+) ctx = seed\)'),
        'd1': g(rf'\(hd1 : {sc}\.(w_\d+_\d+) ctx ='),
        'f0': g(rf'\(hf0 : {sc}\.(w_\d+_\d+) ctx = Fb0\)'),
        'f1': g(rf'\(hf1 : {sc}\.(w_\d+_\d+) ctx = Fb1\)'),
        'off': g(rf'\(hoff : {sc}\.(w_\d+_\d+) ctx ='),
        'mult': int(g(r'\(hoff : \S+ ctx = (\d+) \*')),
        'hs': g(rf'\(hs : 0 ≤ {sc}\.(w_\d+_\d+) ctx'),
        'tag': g(r'Stage_obfuscate\.(tagRefRhs\d+)'),
        'size': int(g(r'\{Fb0 Fb1 : Fin (\d+) →')),
        'hF': re.search(r'\(hF : (.*?)\)\n    \(hs :', t, re.S).group(1),
    }


if __name__ == '__main__':
    for s in ['scope_98_133', 'scope_988_85', 'scope_98_196', 'scope_991_88', 'scope_998_107',
              'scope_1446_85', 'scope_998_170', 'scope_1449_88', 'scope_98_414', 'scope_98_477']:
        h = hsel(s)
        print(s, {k: v for k, v in h.items() if k != 'hF'})
