"""Pure input-wire rewriting for a bounded nested decoder context.

Stop at the step context and reject witness-dependent wires. This gives explicit
simp sets rather than unfolding generated input tuples during elaboration.
"""
import re
from lh_nest import chain_of, ef


def decoder_wire_rules(package, decoder, level, roots):
    chain = chain_of(ef, f'scope_{decoder}', 'sequential_generatedRoot_79')[:level + 1]
    source = ''.join(f.read_text() for f in (package / 'generated').glob('Stage_evaluate*.lean'))
    lifted = (package / f'proof/LHDecStep{decoder}.lean').read_text()
    defs = {c: dict(re.findall(r'def ' + c + r'\.(w_\d+_\d+)  .*? :=\n  (.*)', source)) for c in chain}
    rules, seen = [], set()
    todo = [(chain[-1], w) for w in roots]
    while todo:
        c, w = todo.pop()
        if (c, w) in seen or c == chain[0]:
            continue
        seen.add((c, w))
        definition = defs[c][w]
        if definition.startswith('ctx.inputs'):
            name = f'dctx_{decoder}_{chain.index(c)}_{w}'
            match = re.search('theorem ' + name + r'\b.*? := rfl', lifted, re.S)
            assert match, name
            parent, wire = re.search(r'= \(Stage_evaluate\.(\S+)\.(w_\d+_\d+) c\)', match[0]).groups()
            rules.append(name)
            todo.append((parent, wire))
        else:
            assert not definition.startswith('ctx.witness'), (c, w)
            rules.append(c + '.' + w)
            todo += [(c, wire) for wire in re.findall(c + r'\.(w_\d+_\d+)', definition)]
    return rules
