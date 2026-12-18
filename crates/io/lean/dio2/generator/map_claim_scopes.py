#!/usr/bin/env python3
"""Match the graph scopes (and their wires) of two Lean exports of the DIO2 correctness claim.

A proof written against one export names that export's scopes: `scope_<id>`, the stage root
`generatedRoot`, and the named top-level operations `parallel_generatedRoot_<id>`,
`sequential_generatedRoot_<id>`, `parallel_parallel_generatedRoot_<id>_<id>`, ... of a stage, and
the wires `<scope>.w_<k>_<j>` of their `Facts` modules. After the graph changes (other
parameters, the label hash inserted into the evaluation step, a new protocol stage), the same
computation carries other ids, and a scope whose body gained or lost a constraint numbers its
wires differently.

Every scope gets signatures computed bottom-up from its definition text:

* the fine signature replaces every scope name by its child's fine signature and every numeric
  literal by `#`; equal fine signatures mean the same computation up to parameter sizes, with the
  same wire numbering;
* the coarse signature is the sequence of runtime primitives (`MxxRuntime.*`) and child coarse
  signatures of the body with consecutive repetitions collapsed, so bodies that differ only in
  per-tower/per-digit repetition counts (27 versus 43 CRT towers, ...) still agree.

Alignment is top-down from each stage's `generatedRoot`. Within an aligned pair the calls are
paired ignoring their order of first reference (it follows the exporter's constraint grouping):
first calls with equal fine signatures, then equal coarse signatures, then equal shapes (kind of
name and set of primitives used below), each time the i-th unpaired old call of a signature with
the i-th new one; the rest best-first by the similarity of their primitive profiles (log-scaled
weighted Jaccard of the primitive counts below the scope, same kind of name, at least 0.85).
A scope that is called from several aligned parents is aligned at its first visit. Old scopes
left unaligned get a reason; new scopes left unaligned are reported at their top as `copy` (an
extra repetition of an aligned computation, e.g. a further CRT tower) or `new` (new
computation, e.g. the label hash rounds).

Wires of an aligned pair are matched in steps: definitions `def <scope>.w_k_j` without wire
references (projections, constants) by their exact text with old literals translated by the
literal table below; the outputs of a conjunct that calls one aligned child (unique on both
sides) position by position; then, repeated while it makes progress, constraint conjuncts and wire
definitions whose already mapped wires agree (exact text after translating the mapped wires and
literals, the unmapped wires as holes that then map position by position, unique matches only);
finally the rest by order: conjuncts paired like calls (equal normalized text, then equal
primitive) with their wires position by position, and normalized definitions. Every step keeps
the map injective and never overrides an earlier step. For fine-equal scopes this is the identity and is not stored.
This is a heuristic: a proof about a changed scope still has to be rechecked.

Output JSON:
  {"stages": {stage: {"scopes": {old: new}, "fine": [old, ...], "wires": {old: {w: w'}},
                      "unmatched": {old: reason}, "new_only": {new: {...}}}},
   "stage_names": {old_stage: new_stage},
   "numerals": {old_literal: {"new", "count", "occurrences", "unchanged", "consistent"}},
   "proof": {stage: coverage of the scopes the proof names}}
Wire maps are computed only for the non-identical scopes a proof names.

Usage: map_claim_scopes.py OLD_GENERATED NEW_GENERATED OUTPUT.json [--proof PROOF_DIR ...]
With --proof, it reports for the scopes and wires the proof modules name how many map, and
writes the unmatched references with reasons to OUTPUT.json too (key "proof").
"""

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

NAME = r"(?:scope_\d+|(?:(?:parallel|sequential)_)*generatedRoot(?:_\d+)*)"
DEFINITION = re.compile(r"^(?:private\s+)?(?:def|abbrev|theorem|lemma|inductive|structure)\s+(" + NAME + r")(?=[.\s])")
STANDALONE_LITERAL = re.compile(r"(?<![A-Za-z0-9_.])\d+(?![A-Za-z0-9_])")
WIRE_DEFINITION = re.compile(r"^(?:noncomputable\s+)?def\s+(" + NAME + r")\.(w_\d+_\d+)\b")
SCOPE = re.compile(r"(?<![A-Za-z0-9_.])(" + NAME + r")(?![A-Za-z0-9_])")
NUMBER = re.compile(r"\d+")
PRIMITIVE = re.compile(r"MxxRuntime\.[A-Za-z]+|(?<![A-Za-z0-9_.])" + NAME + r"(?![A-Za-z0-9_])")
PRIMITIVE_ONLY = re.compile(r"MxxRuntime\.[A-Za-z]+")
CONSTRAINT_LINE = re.compile(r"^  \S")
WIRE = re.compile(r"\bw_(\d+)_(\d+)\b")
STAGE_RENAMES = {"input_prf_0": "input_artifacts_0", "input_prf_1": "input_artifacts_1"}


def stage_files(directory: Path) -> dict[str, list[Path]]:
    """Every definition file of each stage (`Stage_<name>.lean` and its parts, not facts)."""
    stages = collections.defaultdict(list)
    for path in sorted(directory.glob("Stage_*.lean"),
                       key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)]):
        if "_Facts" in path.stem:
            continue
        name = re.sub(r"_Part_\d+$", "", path.stem)[len("Stage_"):]
        stages[name].append(path)
    return stages


class Stage:
    """The scopes of one stage: definition texts, calls, constraints and signatures."""

    def __init__(self, paths: list[Path]):
        texts = collections.defaultdict(list)
        self.wire_defs: dict[str, dict[str, list[str]]] = collections.defaultdict(dict)
        for path in paths:
            current = None
            wire = None
            with path.open() as handle:
                for line in handle:
                    line = line.rstrip("\n")
                    if line and not line[0].isspace():
                        match = DEFINITION.match(line)
                        current = match.group(1) if match else None
                        match = WIRE_DEFINITION.match(line)
                        wire = None
                        if match:
                            wire = []
                            self.wire_defs[match.group(1)][match.group(2)] = wire
                    if current is not None:
                        texts[current].append(line)
                    if wire is not None:
                        wire.append(line)
        self.lines = dict(texts)
        self.texts = {scope: "\n".join(lines) for scope, lines in texts.items()}
        self.calls = {}
        for scope, text in self.texts.items():
            seen = []
            for child in SCOPE.findall(text):
                if child != scope and child in self.texts and child not in seen:
                    seen.append(child)
            self.calls[scope] = seen
        self.fine, self.coarse, self.shape, self.profile = {}, {}, {}, {}
        for scope in self.texts:
            self._signatures(scope)

    def _signatures(self, root: str) -> None:
        # Iterative post-order (the call graph is deep).
        stack = [(root, False)]
        active = set()
        while stack:
            scope, done = stack.pop()
            if scope in self.fine:
                continue
            if not done:
                active.add(scope)
                stack.append((scope, True))
                for child in self.calls[scope]:
                    if child not in self.fine and child not in active:
                        stack.append((child, False))
                continue
            active.discard(scope)
            text = self.texts[scope]

            def fine_name(match: re.Match) -> str:
                child = match.group(1)
                if child == scope:
                    return "SELF"
                return f"S[{self.fine.get(child, 'external')[:16]}]"

            normalized = NUMBER.sub("#", SCOPE.sub(fine_name, text))
            self.fine[scope] = hashlib.sha256(normalized.encode()).hexdigest()
            tokens = []
            for token in PRIMITIVE.findall(text):
                if token.startswith("MxxRuntime."):
                    item = token
                elif token == scope or token not in self.texts:
                    continue
                else:
                    item = "C" + self.coarse.get(token, "external")[:16]
                if not tokens or tokens[-1] != item:
                    tokens.append(item)
            self.coarse[scope] = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
            primitives = {t for t in tokens if t.startswith("MxxRuntime.")}
            for child in self.calls[scope]:
                primitives |= self.shape.get(child, (None, frozenset()))[1]
            self.shape[scope] = (kind(scope), frozenset(primitives))
            profile = collections.Counter(PRIMITIVE_ONLY.findall(text))
            for child in self.calls[scope]:
                profile.update(self.profile.get(child, {}))
            self.profile[scope] = dict(profile)

    def constraints(self, scope: str) -> list[str]:
        """The constraint conjuncts of the body (`constraints_*` blocks), in order."""
        result = []
        for line in self.lines.get(scope, []):
            stripped = line.strip()
            if not CONSTRAINT_LINE.match(line) or stripped.startswith(("∃", "|", "--")):
                continue
            if ".constraints_" in stripped:
                continue  # the body's conjunction of the constraint groups
            if re.match(r"(w_\d+_\d+|h\d+_\d+|t\d+|unused_w_\d+_\d+) :", stripped):
                continue  # structure fields (witness, facts), not constraints
            result.append(stripped.rstrip("∧").strip())
        return result


def kind(scope: str) -> str:
    """`scope`, `generatedRoot`, `parallel_`, `sequential_parallel_`, ... (the name without ids)."""
    return re.sub(r"_\d+", "", scope)


def lcs(a: list, b: list) -> list[tuple[int, int]]:
    """Index pairs of a longest common subsequence (difflib-free, O(len(a) len(b)))."""
    if not a or not b:
        return []
    if len(a) * len(b) > 4_000_000:
        # Too large for the table: greedy unique-anchor matching.
        positions = collections.defaultdict(list)
        for j, item in enumerate(b):
            positions[item].append(j)
        pairs, last = [], -1
        for i, item in enumerate(a):
            for j in positions.get(item, []):
                if j > last:
                    pairs.append((i, j))
                    last = j
                    break
        return pairs
    n, m = len(a), len(b)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, below = table[i], table[i + 1]
        for j in range(m - 1, -1, -1):
            row[j] = below[j + 1] + 1 if a[i] == b[j] else max(below[j], row[j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def align_lists(old: list, new: list, keys: list, similarity=None, threshold: float = 0.9) -> list[tuple]:
    """Pair two call lists, ignoring their order of first reference (which follows the
    exporter's constraint grouping, not the computation). For each key in turn, the still
    unpaired items with equal keys are paired in list order (the i-th old item with key K with the
    i-th new item with key K, up to the smaller count). The rest are paired greedily by
    `similarity` (best first) when it is at least `threshold`."""
    paired: dict[int, int] = {}
    used: set[int] = set()
    for key_old, key_new in keys:
        groups_old, groups_new = collections.defaultdict(list), collections.defaultdict(list)
        for i, item in enumerate(old):
            if i not in paired:
                groups_old[key_old(item)].append(i)
        for j, item in enumerate(new):
            if j not in used:
                groups_new[key_new(item)].append(j)
        for key, members in groups_old.items():
            for i, j in zip(members, groups_new.get(key, [])):
                paired[i] = j
                used.add(j)
    rest_old = [i for i in range(len(old)) if i not in paired]
    rest_new = [j for j in range(len(new)) if j not in used]
    if similarity is not None and rest_old and rest_new:
        # Greedy best-first pairing of the rest by profile similarity.
        scored = []
        for i in rest_old:
            for j in rest_new:
                score = similarity(old[i], new[j])
                if score >= threshold:
                    scored.append((-score, i, j))
        scored.sort()
        for _, i, j in scored:
            if i not in paired and j not in used:
                paired[i] = j
                used.add(j)
    return [(old[i], new[j]) for i, j in sorted(paired.items())]


def wire_map(old: Stage, new: Stage, old_scope: str, new_scope: str, mapping: dict,
             numerals: dict | None = None) -> dict:
    """Wire renaming `w_k_j -> w_k'_j` from the alignment of the two constraint lists."""
    a, b = old.constraints(old_scope), new.constraints(new_scope)

    def normal(stage: Stage, text: str, translate) -> str:
        text = SCOPE.sub(lambda m: translate(m.group(1)), text)
        text = NUMBER.sub("#", WIRE.sub("w", re.sub(r"mxx(Nat|Mat)\d+", r"mxx\1", text)))
        return re.sub(r"(?:\((?:mxxNat|#)\),\s*)+\((?:mxxNat|#)\)", "LIST", text)

    def old_name(scope: str) -> str:
        return "N:" + mapping.get(scope, "?" + scope) if scope in old.texts else scope

    def new_name(scope: str) -> str:
        return "N:" + scope if scope in new.texts else scope

    pairs = align_lists(list(range(len(a))), list(range(len(b))),
                        [(lambda i: normal(old, a[i], old_name), lambda j: normal(new, b[j], new_name)),
                         (lambda i: re.sub(r"\(.*", "", a[i]), lambda j: re.sub(r"\(.*", "", b[j]))])
    result = {}
    # Wires defined by a `def <scope>.w_k_j` (projections, constants, computed values): pair
    # equal normalized definitions in order. These come first; constraint outputs fill the rest.
    numerals = numerals or {}

    def literal(match: re.Match) -> str:
        return numerals.get(match.group(0), match.group(0))

    def wire_key(translate, lines: list[str], level: int, translate_literals: bool) -> str:
        header = lines[0].split(") :", 1)[-1] if lines else ""
        body = "\n".join(lines[1:])
        if body.strip().startswith("ctx.witness."):
            # Witness wires are named by the constraint that binds them, not by a definition.
            return f"{'old' if translate_literals else 'new'}:{id(lines)}"
        if translate_literals:
            header = STANDALONE_LITERAL.sub(literal, header)
            body = STANDALONE_LITERAL.sub(literal, body)
        text = SCOPE.sub(lambda m: translate(m.group(1)), header + "\n" + body)
        text = re.sub(r"mxx(Nat|Mat)\d+", r"mxx\1", text)
        # Tuple projection chains (`inputs.1.2.2.1`) shift when inputs are inserted.
        text = re.sub(r"(\.\d+)+(?![\d_])", ".P", text)
        if level == 0:
            return text
        if level == 1:
            # Keep the (translated) type, normalize the definition.
            head, _, rest = text.partition("\n")
            # Tuple projection chains (`inputs.1.2.2.1`) shift when inputs are inserted.
            return head + "\n" + re.sub(r"(\.#)+", ".P", NUMBER.sub("#", WIRE.sub("w", rest)))
        text = re.sub(r"(\.#)+", ".P", NUMBER.sub("#", WIRE.sub("w", text)))
        # Literal lists whose length is a parameter (one entry per CRT tower, ...).
        return re.sub(r"(?:\((?:mxxNat|#)\),\s*)+\((?:mxxNat|#)\)", "LIST", text)

    defs_old = old.wire_defs.get(old_scope, {})
    defs_new = new.wire_defs.get(new_scope, {})
    keys = [(lambda w, level=level: wire_key(old_name, defs_old[w], level, True),
             lambda w, level=level: wire_key(new_name, defs_new[w], level, False))
            for level in (0, 1, 2)]
    def numeric(wire: str) -> tuple[int, int]:
        k, j = wire[2:].split("_")
        return int(k), int(j)

    names_old, names_new = sorted(defs_old, key=numeric), sorted(defs_new, key=numeric)
    taken: set[str] = set()

    def assign(pairs_: list) -> None:
        for wo, wn in pairs_:
            if wo not in result and wn not in taken:
                result[wo] = wn
                taken.add(wn)

    # 1. Definitions without wire references (projections, constants), exact up to literals.
    plain_old = [w for w in names_old if not WIRE.search("\n".join(defs_old[w][1:]))]
    plain_new = [w for w in names_new if not WIRE.search("\n".join(defs_new[w][1:]))]
    assign(align_lists(plain_old, plain_new, keys[:1]))
    # 3. Definitions whose wire references are already mapped: exact match after translating
    #    the references, repeated while it makes progress.
    def translated(lines: list[str], mapping_: dict | None) -> str | None:
        text = wire_key(old_name if mapping_ is not None else new_name, [lines[0], ""], 0,
                        mapping_ is not None) + "\n".join(lines[1:])
        if mapping_ is not None:
            text = STANDALONE_LITERAL.sub(literal, text)
            missing = False

            def wire(m: re.Match) -> str:
                nonlocal missing
                name = m.group(0)
                if name not in mapping_:
                    missing = True
                return mapping_.get(name, name)

            text = WIRE.sub(wire, text)
            if missing:
                return None
        text = SCOPE.sub(lambda m: (old_name if mapping_ is not None else new_name)(m.group(1)), text)
        return re.sub(r"(\.\d+)+(?![\d_])", ".P", re.sub(r"mxx(Nat|Mat)\d+", r"mxx\1", text))

    # 2. Constraint conjuncts whose known wires agree: the old text with mapped wires translated
    #    and unmapped wires as holes equals the new text with unassigned wires as holes; the holes
    #    then map position by position. Interleaved with step 3, repeated while it makes progress.
    def holes(text: str, known, translate_literals: bool) -> tuple[str, list[str]]:
        open_wires = []

        def wire(m: re.Match) -> str:
            name = m.group(0)
            target = known(name)
            if target is None:
                open_wires.append(name)
                return "?"
            return target

        text = WIRE.sub(wire, text)
        # Path nodes are wire numbers (the node of the call): not compared.
        text = re.sub(r"path \+\+ \[\d+", "path ++ [N", text)
        if translate_literals:
            text = STANDALONE_LITERAL.sub(literal, text)
        text = SCOPE.sub(lambda m: (old_name if translate_literals else new_name)(m.group(1)), text)
        text = re.sub(r"mxx(Nat|Mat)\d+", r"mxx\1", text)
        return re.sub(r"(?:\((?:mxxNat|\d+)\),\s*)+\((?:mxxNat|\d+)\)", "LIST", text), open_wires

    def constraint_round() -> bool:
        index = collections.defaultdict(list)
        for j, text in enumerate(b):
            key, open_new = holes(text, lambda w: w if w in taken else None, False)
            if open_new:
                index[key].append((j, open_new))
        progress = False
        for i, text in enumerate(a):
            key, open_old = holes(text, result.get, True)
            if not open_old or len(index.get(key, [])) != 1:
                continue
            _, open_new = index[key][0]
            if len(open_new) == len(open_old):
                before = len(result)
                assign(list(zip(open_old, open_new)))
                progress = progress or len(result) > before
        return progress

    # Calls of a child scope: a conjunct calling exactly one aligned child, uniquely on both
    # sides, binds the child's outputs (its last argument group) position by position, even when
    # the input tuples differ in length (one entry per CRT tower, ...).
    def last_group(text: str) -> str:
        depth, end = 0, None
        for position in range(len(text) - 1, -1, -1):
            char = text[position]
            if char == ")":
                if depth == 0:
                    end = position
                depth += 1
            elif char == "(":
                depth -= 1
                if depth == 0 and end is not None:
                    return text[position:end + 1]
        return ""

    def calls(lines: list[str], translate) -> dict:
        found = collections.defaultdict(list)
        for index, text in enumerate(lines):
            names = {m.group(1) for m in SCOPE.finditer(text)}
            if len(names) == 1:
                found[translate(names.pop())].append(index)
        return {key: value[0] for key, value in found.items() if len(value) == 1}

    calls_old, calls_new = calls(a, old_name), calls(b, new_name)
    for key, i in calls_old.items():
        j = calls_new.get(key)
        if j is None or not key.startswith("N:"):
            continue
        wo = WIRE.findall(last_group(a[i].rstrip(")")))
        wn = WIRE.findall(last_group(b[j].rstrip(")")))
        if wo and len(wo) == len(wn):
            assign([(f"w_{ko}_{jo}", f"w_{kn}_{jn}") for (ko, jo), (kn, jn) in zip(wo, wn)])

    for _ in range(10000):
        constraint_progress = constraint_round()
        index = collections.defaultdict(list)
        for w in names_new:
            if w not in taken:
                index[translated(defs_new[w], None)].append(w)
        progress = False
        for w in names_old:
            if w in result:
                continue
            key = translated(defs_old[w], result)
            if key is not None and len(index.get(key, [])) == 1:
                target = index[key][0]
                if target not in taken:
                    result[w] = target
                    taken.add(target)
                    progress = True
        if not progress and not constraint_progress:
            break
    # 4. The rest: constraint conjuncts paired by normalized text, then normalized definitions,
    #    in order.
    for i, j in pairs:
        wo = [w for w in WIRE.findall(a[i])]
        wn = [w for w in WIRE.findall(b[j])]
        if len(wo) == len(wn):
            assign([(f"w_{ko}_{jo}", f"w_{kn}_{jn}") for (ko, jo), (kn, jn) in zip(wo, wn)])
    assign(align_lists([w for w in names_old if w not in result],
                       [w for w in names_new if w not in taken], keys))
    return result


def match(old: Stage, new: Stage) -> tuple[dict, dict]:
    """Top-down alignment from `generatedRoot`; returns (mapping, reasons for unaligned calls)."""
    mapping: dict[str, str] = {}
    reasons: dict[str, str] = {}
    roots_old = [s for s in old.texts if s == "generatedRoot"] or sorted(
        set(old.texts) - {c for cs in old.calls.values() for c in cs})
    roots_new = [s for s in new.texts if s == "generatedRoot"] or sorted(
        set(new.texts) - {c for cs in new.calls.values() for c in cs})
    stack = list(zip(roots_old, roots_new))
    keys = [(lambda s: old.fine[s], lambda s: new.fine[s]),
            (lambda s: old.coarse[s], lambda s: new.coarse[s]),
            (lambda s: old.shape[s], lambda s: new.shape[s])]

    def similar(a: str, b: str) -> float:
        if kind(a) != kind(b):
            return 0.0
        pa, pb = old.profile[a], new.profile[b]
        keys_ = set(pa) | set(pb)
        if not keys_:
            return 1.0 if old.calls[a] == [] and new.calls[b] == [] else 0.0
        low = sum(min(math.log1p(pa.get(k, 0)), math.log1p(pb.get(k, 0))) for k in keys_)
        high = sum(max(math.log1p(pa.get(k, 0)), math.log1p(pb.get(k, 0))) for k in keys_)
        size = min(len(old.texts[a]), len(new.texts[b])) / max(len(old.texts[a]), len(new.texts[b]))
        return low / high - 0.01 * (1 - size)

    while stack:
        old_scope, new_scope = stack.pop()
        if old_scope in mapping:
            continue
        mapping[old_scope] = new_scope
        reasons.pop(old_scope, None)
        pairs = align_lists(old.calls[old_scope], new.calls[new_scope], keys, similar, 0.85)
        paired = {o for o, _ in pairs}
        for child in old.calls[old_scope]:
            if child not in paired and child not in mapping:
                reasons.setdefault(child, f"no counterpart among the calls of {old_scope} -> {new_scope}")
        stack.extend(reversed(pairs))
    for scope in old.texts:
        if scope not in mapping and scope not in reasons:
            reasons[scope] = "caller not aligned"
    return mapping, reasons


LITERAL = re.compile(r"(?<![A-Za-z0-9_.])\d+(?![A-Za-z0-9_])")
ANY_DIGITS = re.compile(r"\d+")


def numeral_pairs(old: Stage, new: Stage, mapping: dict, counter: collections.Counter) -> None:
    """Count (old literal, new literal) pairs at equal positions of fine-identical scopes."""
    for old_scope, new_scope in mapping.items():
        if old.fine[old_scope] != new.fine[new_scope]:
            continue
        a, b = old.texts[old_scope], new.texts[new_scope]
        runs_a = [(m.group(), standalone(a, m.start(), m.end())) for m in ANY_DIGITS.finditer(a)]
        runs_b = [m.group() for m in ANY_DIGITS.finditer(b)]
        if len(runs_a) != len(runs_b):
            continue
        for (x, alone), y in zip(runs_a, runs_b):
            if alone:
                counter[(x, y)] += 1


def standalone(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start else " "
    after = text[end] if end < len(text) else " "
    return not (before.isalnum() or before in "_.") and not (after.isalnum() or after == "_")


def numeral_map(counter: collections.Counter, stages: dict) -> dict:
    """For every literal that changes somewhere: its most frequent new value, how often, how often
    it changes at all and how often it stays. A literal is `consistent` when at least 98% of its
    occurrences change to that one value (so a textual replacement in a proof is safe)."""
    by_old = collections.defaultdict(collections.Counter)
    for (x, y), count in counter.items():
        by_old[x][y] += count
    result = {}
    for x, targets in by_old.items():
        changed = {y: c for y, c in targets.items() if y != x}
        if not changed:
            continue
        y, count = max(changed.items(), key=lambda kv: kv[1])
        total = sum(targets.values())
        result[x] = {"new": y, "count": count, "occurrences": total,
                     "unchanged": targets.get(x, 0), "consistent": count >= 0.98 * total}
    return result


def new_only(old: Stage, new: Stage, mapping: dict) -> dict:
    """The new scopes no old scope aligns with, reported at their top (every caller aligned):
    `copy` when an aligned new scope has the same fine or coarse signature (an extra repetition,
    e.g. one more CRT tower), `new` otherwise (new computation, e.g. the label hash rounds)."""
    image = set(mapping.values())
    callers = collections.defaultdict(list)
    for scope, calls in new.calls.items():
        for child in calls:
            callers[child].append(scope)
    fine = {new.fine[s] for s in image}
    coarse = {new.coarse[s] for s in image}
    result = {}
    for scope in new.texts:
        if scope in image or not all(c in image for c in callers[scope]):
            continue
        seen, stack = set(), [scope]
        while stack:
            for child in new.calls[stack.pop()]:
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        result[scope] = {"callers": callers[scope][:3], "descendants": len(seen),
                         "class": "copy" if new.fine[scope] in fine or new.coarse[scope] in coarse
                         else "new"}
    return result


def proof_references(proof_dirs: list[Path]) -> dict[str, collections.Counter]:
    """Scope references of the proof modules per stage (by the stage opened or qualified)."""
    refs = collections.defaultdict(collections.Counter)
    qualified = re.compile(r"\bStage_(\w+?)\.(" + NAME + r")(?![A-Za-z0-9_])")
    for directory in proof_dirs:
        for path in directory.glob("*.lean"):
            current = None
            for line in path.read_text().splitlines():
                opened = re.findall(r"\bStage_([a-z_0-9]+)\b", line) if line.startswith(("open", "namespace")) else []
                if opened:
                    current = opened[-1]
                for stage, scope in qualified.findall(line):
                    refs[stage][scope] += 1
                if current:
                    stripped = qualified.sub("", line)
                    for scope in SCOPE.findall(stripped):
                        refs[current][scope] += 1
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--proof", type=Path, action="append", default=[])
    parser.add_argument("--no-wires", action="store_true")
    args = parser.parse_args()
    old_stages, new_stages = stage_files(args.old), stage_files(args.new)
    result = {"stage_names": {}, "stages": {}}
    loaded = {}
    for stage in sorted(old_stages):
        target = STAGE_RENAMES.get(stage, stage)
        if target not in new_stages:
            print(f"{stage}: no counterpart stage")
            continue
        result["stage_names"][stage] = target
        old, new = Stage(old_stages[stage]), Stage(new_stages[target])
        loaded[stage] = (old, new)
        aligned, reasons = match(old, new)
        fine = sorted(o for o, n in aligned.items() if old.fine[o] == new.fine[n])
        entry = {"scopes": aligned, "fine": fine, "unmatched": reasons, "wires": {},
                 "new_only": new_only(old, new, aligned)}
        classes = collections.Counter(v["class"] for v in entry["new_only"].values())
        result["stages"][stage] = entry
        print(f"{stage} -> {target}: {len(old.texts)} old scopes, {len(new.texts)} new, "
              f"{len(aligned)} aligned, {len(fine)} fine-identical; new-only tops {dict(classes)}",
              flush=True)
    counter = collections.Counter()
    for stage, (old, new) in loaded.items():
        numeral_pairs(old, new, result["stages"][stage]["scopes"], counter)
    result["numerals"] = numeral_map(counter, loaded)
    print("numeral changes:", {x: v["new"] for x, v in sorted(result["numerals"].items(),
          key=lambda kv: -kv[1]["count"])[:25]})
    literal_table = {x: v["new"] for x, v in result["numerals"].items() if v["consistent"]}
    if args.proof:
        refs = proof_references(args.proof)
        report = {}
        for stage, counter in refs.items():
            if stage not in result["stages"]:
                report[stage] = {"named": len(counter), "aligned": 0, "note": "stage has no counterpart"}
                continue
            entry = result["stages"][stage]
            old, new = loaded[stage]
            named = {s for s in counter if s in old.texts}
            hit = {s for s in named if s in entry["scopes"]}
            fine = hit & set(entry["fine"])
            if not args.no_wires:
                for scope in sorted(hit - fine):
                    entry["wires"][scope] = wire_map(old, new, scope, entry["scopes"][scope],
                                                     entry["scopes"], literal_table)
            missing = {s: entry["unmatched"].get(s, "?") for s in sorted(named - hit)}
            report[stage] = {"named": len(named), "aligned": len(hit), "fine_identical": len(fine),
                             "references": sum(counter[s] for s in named),
                             "aligned_references": sum(counter[s] for s in hit),
                             "unmatched": missing}
            print(f"proof names {len(named)} {stage} scopes; {len(hit)} aligned "
                  f"({len(fine)} fine-identical); references {report[stage]['aligned_references']}"
                  f"/{report[stage]['references']}", flush=True)
        result["proof"] = report
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
