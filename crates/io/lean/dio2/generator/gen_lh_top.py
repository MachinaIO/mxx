#!/usr/bin/env python3
"""Write the top-level modules of a label-hash DIO2 proof from their templates.

`templates/LHDecode.lean` and `templates/LHCorrect.lean` name the evaluation's final modulus
switch `w_{S}_0` and the wires the decoder derives from it relative to it (`w_{S+k}_0`), the
decoder loop `sequential_generatedRoot_{S+1}` and the root constraint group `{G}` that runs it.
This fills them from the export: `S` is the root's last `ModulusSwitch` node (from the scope map
the claim test writes) and `G` the root constraint group whose `IterRuns` runs the decoder loop.

Usage: gen_lh_top.py <package dir>   (reads <package>/scopes.json and <package>/generated)
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fill(text, switch, group, fields):
    text = re.sub(r'\{S\+(\d+)\}', lambda m: str(switch + int(m.group(1))), text)
    for key, value in fields.items():
        text = text.replace('{' + key + '}', str(value))
    return text.replace('{S}', str(switch)).replace('{G}', str(group))


def main():
    package = Path(sys.argv[1])
    scopes = json.loads((package / 'scopes.json').read_text())
    root = scopes['evaluate/generatedRoot']
    switch = max(node[0] for node in root if node[1].startswith('ModulusSwitch'))
    loop = f'sequential_generatedRoot_{switch + 1}'
    group = None
    for path in sorted((package / 'generated').glob('Stage_evaluate_Part_*.lean')):
        for m in re.finditer(r'^abbrev generatedRoot\.constraints_(\d+) .*?(?=^abbrev |\Z)',
                             path.read_text(), re.M | re.S):
            if f'{loop} backend' in m.group(0):
                group = int(m.group(1))
                atoms = [line.strip() for line in m.group(0).split(':=', 1)[1].strip().split('\n')
                         if line.strip()]
    # The 1-based fields of the group's Facts structure: one per conjunct, in order.
    position = lambda prefix: 1 + next(i for i, atom in enumerate(atoms) if atom.startswith(prefix))
    fields = dict(ITER=position('MxxIR.IterRuns'), SELECT=position('MxxRuntime.select'),
                  OUT=position('outputs ='))
    if group is None:
        sys.exit(f'no root constraint group runs {loop}')
    # The evaluation's inputs of a run, as `GeneratedClaim.Runs` passes them.
    claim = (package / 'generated' / 'Claim.lean').read_text()
    m = re.search(r'Stage_evaluate\.generatedRoot Backend\.backend hashModel (stage_\d+)_params ', claim)
    k = m.end()
    fields['EVALSTAGE'] = m.group(1)
    # The projections of `GeneratedClaim.Runs` onto the evaluation and the ideal conjuncts.
    runs = claim[claim.index('def Runs'):claim.index('def CorrectnessClaim')]
    conjuncts = [line.strip() for line in runs.split('\n')[2:] if line.startswith('  ') and line.strip()]
    project = lambda prefix: '.2' * next(i for i, c in enumerate(conjuncts) if c.startswith(prefix)) + '.1'
    fields['RUNEVAL'] = project('Stage_evaluate.generatedRoot')
    fields['RUNIDEAL'] = project('Ideal.generatedRoot')
    depth = 0
    for e in range(k, len(claim)):
        if claim[e] == '(':
            depth += 1
        elif claim[e] == ')':
            depth -= 1
            if depth == 0:
                break
    tuple_text = claim[k + 1:e]
    tuple_text = tuple_text.replace('execution.«stage', 'execution.«stage').replace(
        'external.', 'external.')
    fields['EVALINPUTS'] = tuple_text
    for name in ('LHDecode', 'LHCorrect'):
        source = (HERE / 'templates' / f'{name}.lean').read_text()
        (package / 'proof' / f'{name}.lean').write_text(fill(source, switch, group, fields))
    shown = {k: v for k, v in fields.items() if k not in ('EVALINPUTS', 'EVALSTAGE', 'RUNEVAL', 'RUNIDEAL')}
    print(f'switch w_{switch}_0, decoder {loop}, root group {group}, fields {shown}')


if __name__ == '__main__':
    main()
