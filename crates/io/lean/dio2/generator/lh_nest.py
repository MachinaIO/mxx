"""Nested loop calls of the generated stages (scope chains and their argument tuples)."""
import re, glob, sys
from pathlib import Path
P = Path(__file__).resolve().parent.parent / 'worst-n8-labelhash'
ef = ''.join(open(p).read() for p in sorted(glob.glob(str(P/'generated/Stage_evaluate_Facts_Part_*.lean'))))
of = ''.join(open(p).read() for p in sorted(glob.glob(str(P/'generated/Stage_obfuscate_Facts_Part_*.lean'))))
def call(text, parent, child):
    """(field, group, N, index args, tuple text, outputs text) of parent's facts for child."""
    for m in re.finditer(rf'^structure {re.escape(parent)}\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', text, re.M):
        for fm in re.finditer(rf'^  (h\d+_\d+) : \(∀ i : Fin (\d+), {re.escape(child)} backend hashModel params ((?:[i_0-9]+ )*)\((.*)$', m.group(2), re.M):
            return fm.group(1), int(m.group(1)), int(fm.group(2)), fm.group(3).split(), fm.group(4)
    raise KeyError((parent, child))
def parent(text, child):
    for m in re.finditer(r'^structure (\S+)\.Facts_(\d+) .*?\n((?:  \S.*\n)+)', text, re.M):
        if re.search(rf'^  h\d+_\d+ : \(∀ i : Fin \d+, {re.escape(child)} backend', m.group(3), re.M):
            return m.group(1)
    return None

def chain_of(text, leaf, top):
    c = [leaf]
    while c[-1] != top:
        p = parent(text, c[-1])
        if p is None:
            raise KeyError(c)
        c.append(p)
    return c[::-1]
