"""Parse a generated theorem statement into binders and conclusion."""
import re


def binders(stmt):
    """[(kind, text)] of the top-level binders `(..)`/`{..}` after the theorem name, and the
    conclusion text."""
    stmt = re.sub(r'--[^\n]*', '', stmt)
    i = stmt.index(' ', stmt.index('theorem ') + 8)
    out, d, start, kind = [], 0, None, None
    j = i
    while j < len(stmt):
        ch = stmt[j]
        if d == 0 and ch in '({[':
            start, kind = j, ch
        if ch in '({[⟨':
            d += 1
        elif ch in ')}]⟩':
            d -= 1
            if d == 0 and start is not None:
                out.append((kind, stmt[start + 1:j]))
                start = None
        elif d == 0 and stmt.startswith(' :', j) and (j + 2 >= len(stmt) or stmt[j + 2] in ' \n'):
            return out, stmt[j + 2:].strip()
        j += 1
    raise ValueError('no conclusion')


def named(b):
    """Split a binder text `names : type` into (names, type)."""
    k = b.index(' : ')
    return b[:k].split(), b[k + 3:]
