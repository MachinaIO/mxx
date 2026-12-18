"""Lean term trees for the key-agreement generator.

A term is parsed into a tree of tokens: a list for each parenthesized or bracketed group (its
first element is the opening token), strings for the other tokens. Wire atoms `(S.w_N_P ctx)`
become tuples `('w', S, N, P)`.
"""
import re

OPS = {'+', '-', '*', '/', '%', '•', '^', '∘', '=', '<', '≤'}
TOKEN = re.compile(r'!\[|\(|\)|\[|\]|,|[^\s()\[\],]+')


def parse(text):
    tokens = TOKEN.findall(text)
    pos = 0

    def group(close):
        nonlocal pos
        out = []
        while pos < len(tokens):
            t = tokens[pos]
            pos += 1
            if t in ('(', '[', '!['):
                inner = group(')' if t == '(' else ']')
                out.append([t] + inner)
            elif t == close:
                return out
            else:
                out.append(t)
        return out
    tree = group(None)
    return atoms(tree)


def atoms(tree):
    if isinstance(tree, list):
        if len(tree) == 3 and tree[0] == '(' and isinstance(tree[1], str) and tree[2] == 'ctx':
            m = re.fullmatch(r'(\S+)\.w_(\d+)_(\d+)', tree[1])
            if m:
                return ('w', m.group(1), int(m.group(2)), int(m.group(3)))
        return [atoms(t) for t in tree]
    return tree


def show(tree, ctx='ctx'):
    if isinstance(tree, tuple):
        if tree[0] == 'in':
            return f'<{tree[1]}:{tree[2]}>'
        return f'({tree[1]}.w_{tree[2]}_{tree[3]} {ctx})'
    if isinstance(tree, list):
        if tree and tree[0] in ('(', '[', '!['):
            close = ')' if tree[0] == '(' else ']'
            body = ' '.join(show(t, ctx) for t in tree[1:])
            body = body.replace(' , ', ', ')
            return f'{tree[0]}{body}{close}'
        return ' '.join(show(t, ctx) for t in tree)
    return tree


def strip(tree):
    """Drop redundant single parentheses `((x))` -> `(x)`."""
    if isinstance(tree, list):
        t = [strip(x) for x in tree]
        while len(t) == 2 and t[0] == '(' and isinstance(t[1], list) and t[1] and t[1][0] == '(':
            t = t[1]
        return t
    return tree


def is_app(t, head):
    return isinstance(t, list) and len(t) > 1 and t[0] == '(' and t[1] == head


ARITH = re.compile(r'(\d+|[ie]_\d+|[ijklm]|Int\.ofNat|Int\.fdiv|Int\.fmod|[-+*/%])$')


def pure(t):
    """An integer expression of numerals and index variables only."""
    if isinstance(t, tuple):
        return False
    if isinstance(t, list):
        items = t[1:] if t and t[0] == '(' else t
        return bool(items) and all(pure(x) for x in items)
    return bool(ARITH.match(t))


def diff(a, b, out):
    """Maximal differing subterm pairs of two trees. A family read is compared as a whole when
    its families differ (its member is the leaf)."""
    if a == b:
        return
    if is_app(a, 'familyAtInt') and is_app(b, 'familyAtInt') and a[2] != b[2]:
        out.append((a, b))
        return
    head = lambda t: t[0] if t and isinstance(t[0], str) else None
    # Index arithmetic (numerals, indices, `+ * / %`, `Int.fdiv`/`Int.fmod`/`Int.ofNat`) is
    # compared as a whole: the leaf is an integer identity of the indices.
    if pure(a) and pure(b):
        out.append((a, b))
        return
    # Applications of different functions (not infix expressions) differ as a whole.
    fun = lambda t: (isinstance(t, list) and len(t) > 2 and t[0] == '(' and isinstance(t[1], str)
                     and not (isinstance(t[2], str) and t[2] in OPS) and re.match(r'[A-Za-z]', t[1]))
    if fun(a) and fun(b) and a[1] != b[1]:
        out.append((a, b))
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and head(a) == head(b):
        # Infix expressions of different shapes differ as a whole.
        op = lambda t: isinstance(t, str) and t in OPS
        if any((op(x) or op(y)) and x != y for x, y in zip(a, b)):
            out.append((a, b))
            return
        for x, y in zip(a, b):
            diff(x, y, out)
        return
    out.append((a, b))


def row(tree, k):
    """Row `k` of a literal `![r0, r1]` (a parsed term list holding it)."""
    t = tree
    while isinstance(t, list) and len(t) == 1:
        t = t[0]
    if isinstance(t, list) and t and t[0] == '![':
        items = [x for x in t[1:] if x != ',']
        return [items[k]]
    return None
