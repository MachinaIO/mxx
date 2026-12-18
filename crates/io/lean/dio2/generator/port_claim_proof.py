#!/usr/bin/env python3
"""Rewrite proof modules written against one DIO2 claim export so they name another export.

Input is the scope map of `map_claim_scopes.py` (old export -> new export) and the old proof
modules. For every module this tool

* renames scope references (`scope_<id>`, `*generatedRoot*`) by the stage they belong to (an
  explicit `Stage_<name>.` qualifier, or else the stage most recently opened with `open` or
  `namespace`), simultaneously, so renamed ids never collide with ids still to be renamed;
* renames the wires `<scope>.w_<k>_<j>` of scopes whose body changed (not fine-identical) with
  the wire map, and counts wires it cannot map;
* rewrites facts fields `(<scope>.facts ...).c<g>.h<k>_<j>` (also through a local
  `have f := (<scope>.facts ...).c<g>` alias) of changed scopes: the node through the wire map,
  the group `c<g>` through the new export's `Facts_<g>` structures; and renumbers path nodes
  `path ++ [k, ...]` when the module names exactly one changed scope whose wire map knows k;
* regenerates "access" definitions, which restate the input/output tuples and path of a child
  call chosen from a parent's facts field (`⟨XInputs ctx, Classical.choose ((P.facts ctx body)
  .c<g>.h<k>_<j> v)⟩`), from the new export's field: these tuples enumerate per-tower wires;
* renames stages that changed name (`Stage_input_prf_<i>` -> `Stage_input_artifacts_<i>`) and
  replaces imports of individual generated parts by the stage modules (`Stage_evaluate_Facts`
  imports every evaluation facts part; the part boundaries differ between exports);
* replaces parameter literals: the literals that change consistently between fine-identical
  scopes of the two exports (at least 98% of their occurrences, old value at least 100), the
  Backend moduli/composite modulus, and the context rules of `CONTEXT_RULES` (literals that are
  too common to replace everywhere, such as the gadget base 64 and the tower count 27);
* classifies the module: `excluded` (the old six-stage transport, see `EXCLUDE`, and modules that
  import it), `label-design` (about the dense public-IP label products that the TurboSHAKE128
  label hash replaced: by name, or it names an old scope that multiplies by a label monomial),
  `structure-changed` (it names a scope whose body changed, so its statements may need repair),
  or `ported`. Only excluded modules are not written.

A module edited by hand after porting (its file differs from the recorded port output) is kept
and marked `hand_edited`, so the tool can be rerun after the map improves.

It writes the rewritten modules to OUTPUT_DIR and `port-manifest.json` there.

Usage: port_claim_proof.py MAP.json OLD_GENERATED NEW_GENERATED OUTPUT_DIR OLD_PROOF_DIR... \
           [--modules M ...] [--closure-of M ...]
The first proof directory that contains a module wins (the newer proof first).
"""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

NAME = r"(?:scope_\d+|(?:(?:parallel|sequential)_)*generatedRoot(?:_\d+)*)"
SCOPE_REF = re.compile(r"(?<![A-Za-z0-9_])(?:Stage_(\w+?)\.)?(" + NAME + r")(?:\.(w_\d+_\d+))?(?![A-Za-z0-9_])")
LITERAL = re.compile(r"(?<![A-Za-z0-9_.'])(\d+)(?![A-Za-z0-9_])")
STAGE_NAMES = {"input_prf_0": "input_artifacts_0", "input_prf_1": "input_artifacts_1"}
IMPORT_RENAMES = [
    (re.compile(r"^Stage_evaluate_Facts_Part_\d+$"), "Stage_evaluate_Facts"),
    (re.compile(r"^Stage_obfuscate_Facts_Part_\d+$"), "Stage_obfuscate_Facts"),
    (re.compile(r"^Stage_evaluate_Part_\d+$"), "Stage_evaluate"),
    (re.compile(r"^Stage_obfuscate_Part_\d+$"), "Stage_obfuscate"),
    (re.compile(r"^Stage_input_prf_(\d+)$"), r"Stage_input_artifacts_\1"),
    (re.compile(r"^Stage_input_prf_(\d+)_Facts$"), r"Stage_input_artifacts_\1_Facts"),
]
# Literals that also occur with other meanings; replaced only in these contexts (old -> new).
CONTEXT_RULES = [
    (re.compile(r"\b(gadget(?:Matrix|Decompose)Runs (?:Backend\.)?backend) 64 270\b"), r"\1 1073741824 86"),
    (re.compile(r"\b(compactCenteredRebaseRuns) 32\b"), r"\1 536870912"),
    (re.compile(r"\b(PreimageWithin (?:\([^()]*\)|\S+)) 32\b"), r"\1 536870912"),
    (re.compile(r"\b(ringAutomorphismRuns) 49153\b"), r"\1 98305"),
    # The four terminal automorphisms X -> X^(1 + k n / 2), k < 4.
    (re.compile(r"\[1,\s*16385,\s*32769,\s*49153\]"), "[1,32769,65537,98305]"),
    (re.compile(r"\bFin 27\b"), "Fin 43"),
    (re.compile(r"(\+ 2 < )27\b"), r"\g<1>43"),
    (re.compile(r"(count ≤ )25\b"), r"\g<1>41"),
    (re.compile(r"(count ≤ )304\b"), r"\g<1>490"),
    (re.compile(r"\bFin 305\b"), "Fin 491"),
    (re.compile(r"\b305 \+ 1\b"), "491 + 1"),
    (re.compile(r"\btwenty-seven\b"), "forty-three"),
    (re.compile(r"(member\)\)? \(?)27\b"), r"\g<1>43"),
    (re.compile(r"(member \+ \d+\)\)? \(?)27\b"), r"\g<1>43"),
    (re.compile(r"\bFin 65535\b"), "Fin 131071"),
    (re.compile(r"\b(Int\.toNat \(?)65535\b"), r"\g<1>131071"),
]
# Stage positions of the protocol: old (input_prf_0, input_prf_1, obfuscate, evaluate,
# requirement, ideal) = 0..5; new: input_artifacts_0/1 = 0, 1, hash_keys_0..22 = 2..24,
# obfuscate = 25, evaluate = 26, requirement = 27, ideal = 28.
STAGE_POSITIONS = {"2": "25", "3": "26", "4": "27", "5": "28"}
STAGE_RULES = [
    (re.compile(r"«stage_([2-3])»"), lambda m: f"«stage_{STAGE_POSITIONS[m.group(1)]}»"),
    (re.compile(r"\bstage_([2-3])_params\b"), lambda m: f"stage_{STAGE_POSITIONS[m.group(1)]}_params"),
    (re.compile(r"\btape \[([2-5])\]"), lambda m: f"tape [{STAGE_POSITIONS[m.group(1)]}]"),
    (re.compile(r"(\(path\s*:=\s*\[)([23]),"), lambda m: f"{m.group(1)}{STAGE_POSITIONS[m.group(2)]},"),
    # The new export has one more external input before the old input_4 (the function table):
    # old input_n is new input_(n+1) for n >= 4 (checked on the Ideal stage arguments).
    (re.compile(r"\b(external\.input_)(\d+)\b"),
     lambda m: m.group(1) + (str(int(m.group(2)) + 1) if int(m.group(2)) >= 4 else m.group(2))),
]
# Parameter literals derived from the ring dimension that the consistent-literal table misses,
# and the gadget-product bound n * columns * (base / 2) (65536 * 270 * 32 -> 131072 * 86 * 2^29)
# and its sum over the columns (times 270 -> times 86); the anchor width 2 * 270 + 4 and twice
# the column count.
EXTRA_LITERALS = {"544": "176", "540": "172", "566231040": "6051711999279104", "152882380800": str(86 * 6051711999279104), "65535": "131071", "32768": "65536", "65536": "131072", "131072": "262144"}
# Modules about the old design with no counterpart in the new export.
EXCLUDE = [
    (re.compile(r"^OriginalWorkflowExact$"),
     "old four-stage/six-stage identity-publication equivalence (the new export's protocol has the "
     "input publication stages itself; this transport has no counterpart)"),
]
# Modules about the dense public-IP label products, which the TurboSHAKE128 label hash replaced.
# They are still ported (some lemmas are design independent) but flagged.
LABEL_DESIGN = re.compile(r"^DenseLabel|LabelCipher|^NativeLabelProduct|^ProductionLabel")


def backend_literals(old: Path, new: Path) -> dict[str, str]:
    """The composite modulus and the CRT moduli (by tower index) of the two Backend modules."""
    def parse(path: Path):
        text = path.read_text()
        moduli = re.search(r"def moduli0 : List Nat := \[([^\]]*)\]", text).group(1)
        modulus = re.search(r"RegularLayout (\d+)", text).group(1)
        return [m.strip() for m in moduli.split(",")], modulus
    old_moduli, old_modulus = parse(old / "Backend.lean")
    new_moduli, new_modulus = parse(new / "Backend.lean")
    result = {old_modulus: new_modulus}
    for a, b in zip(old_moduli, new_moduli):
        result.setdefault(a, b)
    return result


def literal_map(mapping: dict, old_generated: Path, new_generated: Path) -> dict[str, str]:
    result = {}
    for old, entry in mapping.get("numerals", {}).items():
        # Rare entries (fewer than 10 occurrences) are coincidences, not parameters.
        if entry["consistent"] and int(old) >= 100 and entry["unchanged"] == 0 and entry["count"] >= 10:
            result[old] = entry["new"]
    result.update(EXTRA_LITERALS)
    result.update(backend_literals(old_generated, new_generated))
    return result


def facts_groups(generated: Path) -> dict:
    """{stage: {scope: {"h<k>_<j>": group}}} of the `Facts_<group>` structures of an export."""
    result = collections.defaultdict(dict)
    header = re.compile(r"^structure (" + NAME + r")\.Facts_(\d+)\b")
    field = re.compile(r"^  (h\d+_\d+|hout) :")
    for path in sorted(generated.glob("Stage_*_Facts*.lean")):
        stage = re.sub(r"_Facts(_Part_\d+)?$", "", path.stem)[len("Stage_"):]
        current = None
        with path.open() as handle:
            for line in handle:
                if line.startswith("structure "):
                    match = header.match(line)
                    current = None
                    if match:
                        current = result[stage].setdefault(match.group(1), {})
                        group = int(match.group(2))
                    continue
                if current is not None:
                    match = field.match(line)
                    if match:
                        current[match.group(1)] = group
                    elif line and not line[0].isspace():
                        current = None
    return result


FACTS_FIELD = re.compile(r"(?<![A-Za-z0-9_])(?:Stage_(\w+?)\.)?(" + NAME + r")\.facts\b"
                         r"((?:\s+[^\s()]+|\s*\([^()]*\))*)\)\.c(\d+)\.h(?:(\d+)_(\d+)|(out))\b")


def module_text(module: str, dirs: list[Path]) -> tuple[Path, str] | None:
    for directory in dirs:
        path = directory / f"{module}.lean"
        if path.exists():
            return path, path.read_text()
    return None


def imports_of(text: str) -> list[str]:
    result = []
    in_comment = False
    for line in text.splitlines():
        stripped = line.strip()
        if in_comment or stripped.startswith("/-") and not stripped.startswith("/-!"):
            in_comment = "-/" not in (stripped if in_comment else stripped[2:])
            continue
        if stripped.startswith("import "):
            result.extend(stripped.split()[1:])
        elif stripped and not stripped.startswith("--"):
            break
    return result


class Porter:
    def __init__(self, mapping: dict, literals: dict[str, str], label_scopes: set,
                 groups: dict | None = None):
        self.groups = groups or {}
        self.node_maps: dict = {}
        self.stages = mapping["stages"]
        self.stage_names = mapping["stage_names"]
        self.fine = {stage: set(entry["fine"]) for stage, entry in self.stages.items()}
        self.literals = literals
        self.label_scopes = label_scopes

    def facts_aliases(self, text: str, stats: collections.Counter) -> str:
        """`have f := (P.facts ctx body).c<g>` followed by `f.h<k>_<j>`: map the fields through
        the wire map and move the group to the one holding the first mapped field."""
        alias = re.compile(r"\bhave (\w+)\s*:=\s*\((?:Stage_(\w+?)\.)?(" + NAME + r")\.facts\b"
                           r"(?:[^()]|\([^()]*\))*?\)\.c(\d+)\b")
        for match in list(alias.finditer(text)):
            name, qualifier, scope, _ = match.groups()
            stage = stage_of(text, match.start(), qualifier)
            entry = self.stages.get(stage) if stage else None
            if entry is None or scope in self.fine[stage] or scope not in entry["scopes"]:
                continue
            end = text.find("\ntheorem ", match.end())
            end = len(text) if end < 0 else end
            region = text[match.end():end]
            groups = self.groups.get(STAGE_NAMES.get(stage, stage), {}).get(entry["scopes"][scope], {})
            chosen = []

            def field(use: re.Match) -> str:
                if use.group(2) == "out":
                    new = "hout"
                else:
                    wire = entry["wires"].get(scope, {}).get(f"w_{use.group(2)}")
                    if wire is None:
                        stats["unmapped_fact"] += 1
                        return use.group(0)
                    new = "h" + wire[2:]
                if new in groups:
                    chosen.append(groups[new])
                stats["fact"] += 1
                return f"{use.group(1)}.{new}"

            region = re.sub(r"\b(" + re.escape(name) + r")\.h(\d+_\d+|out)\b", field, region)
            head = text[:match.end()]
            if chosen:
                head = head[:match.start(4) - 0] + str(chosen[0]) + head[match.end(4):]
            text = head + region + text[end:]
        return text

    def path_nodes(self, text: str, stats: collections.Counter) -> str:
        """`path ++ [k, ...]` names node k of a parent scope. When the module names exactly one
        changed scope whose wire map knows node k, renumber k through it."""
        changed = []
        for match in SCOPE_REF.finditer(text):
            stage = stage_of(text, match.start(), match.group(1))
            entry = self.stages.get(stage) if stage else None
            name = match.group(2)
            if entry and name in entry["wires"] and (stage, name) not in changed:
                changed.append((stage, name))

        def node(match: re.Match) -> str:
            k = match.group(2)
            targets = set()
            for stage, name in changed:
                key = (stage, name)
                if key not in self.node_maps:
                    nodes = collections.defaultdict(set)
                    for w, v in self.stages[stage]["wires"][name].items():
                        nodes[w.split("_")[1]].add(v.split("_")[1])
                    self.node_maps[key] = nodes
                mapped = self.node_maps[key].get(k)
                if mapped:
                    targets |= {(stage, name, m) for m in mapped}
            if len({m for _, _, m in targets}) != 1 or len({(s, n) for s, n, _ in targets}) != 1:
                return match.group(0)
            new = next(iter(targets))[2]
            if new != k:
                stats["path_node"] += 1
            return match.group(1) + new

        return re.sub(r"(path\s*\+\+\s*\[)(\d+)(?=[,\]])", node, text)

    def rewrite(self, text: str) -> tuple[str, collections.Counter, set]:
        stats = collections.Counter()
        changed_scopes = set()
        text = self.facts_aliases(text, stats)
        text = self.path_nodes(text, stats)
        lines = text.splitlines()
        out = []
        current = None
        in_header = True
        in_comment = False
        imports = []
        header_comments = []
        for line in lines:
            stripped = line.strip()
            if in_header and (in_comment or stripped.startswith(("--", "/-"))
                              and not stripped.startswith("/-!")):
                # Comments before or between the imports move after them.
                header_comments.append(line)
                if stripped.startswith("/-") or in_comment:
                    in_comment = "-/" not in stripped[2 if not in_comment else 0:]
                continue
            if in_header and stripped.startswith("import "):
                for module in stripped.split()[1:]:
                    for pattern, replacement in IMPORT_RENAMES:
                        if pattern.match(module):
                            module = pattern.sub(replacement, module)
                            break
                    if module not in imports:
                        imports.append(module)
                continue
            if in_header and stripped:
                in_header = False
                out.extend(f"import {module}" for module in imports)
                out.extend(header_comments)
            if line.startswith(("open ", "namespace ", "section ")) or " open " in line[:12]:
                opened = re.findall(r"\bStage_([a-z_0-9]+)\b", line)
                if opened:
                    current = opened[-1]

            def scope(match: re.Match) -> str:
                qualifier, name, wire = match.group(1), match.group(2), match.group(3)
                stage = qualifier or current
                entry = self.stages.get(stage) if stage else None
                if entry is None:
                    return match.group(0)
                new = entry["scopes"].get(name)
                if new is None:
                    if name in entry["unmatched"]:
                        stats["unmapped_scope"] += 1
                    return match.group(0)
                stats["scope"] += 1
                if (stage, name) in self.label_scopes and name not in self.fine[stage]:
                    stats["label_scope"] += 1
                if name not in self.fine[stage]:
                    changed_scopes.add(f"{stage}:{name}")
                    stats["changed_scope"] += 1
                if wire is not None and name not in self.fine[stage]:
                    mapped = entry["wires"].get(name, {}).get(wire)
                    if mapped is None:
                        stats["unmapped_wire"] += 1
                    else:
                        wire = mapped
                        stats["wire"] += 1
                prefix = f"Stage_{STAGE_NAMES.get(qualifier, qualifier)}." if qualifier else ""
                return prefix + new + (f".{wire}" if wire else "")

            def facts_field(match: re.Match) -> str:
                # `(X.facts ctx body).c<g>.h<k>_<j>` of a changed scope: map the node through the
                # wire map and the group through the new export's Facts structures.
                qualifier, name = match.group(1), match.group(2)
                stage = qualifier or current
                entry = self.stages.get(stage) if stage else None
                if entry is None or name in self.fine[stage] or name not in entry["scopes"]:
                    return match.group(0)
                if match.group(7):
                    field = "hout"
                else:
                    wire = entry["wires"].get(name, {}).get(f"w_{match.group(5)}_{match.group(6)}")
                    if wire is None:
                        stats["unmapped_fact"] += 1
                        return match.group(0)
                    field = "h" + wire[2:]
                group = self.groups.get(STAGE_NAMES.get(stage, stage), {}).get(
                    entry["scopes"][name], {}).get(field)
                if group is None:
                    stats["unmapped_fact"] += 1
                    return match.group(0)
                stats["fact"] += 1
                head = match.group(0)[:match.start(4) - match.start(0) - 2]
                return f"{head}.c{group}.{field}"

            line = FACTS_FIELD.sub(facts_field, line)
            line = SCOPE_REF.sub(scope, line)
            line = re.sub(r"\bStage_input_prf_(\d+)", r"Stage_input_artifacts_\1", line)
            for pattern, replacement in STAGE_RULES:
                line, count = pattern.subn(replacement, line)
                stats["stage_rule"] += count
            for pattern, replacement in CONTEXT_RULES:
                line, count = pattern.subn(replacement, line)
                stats["context_literal"] += count

            def literal(match: re.Match) -> str:
                new = self.literals.get(match.group(1))
                if new is None:
                    return match.group(0)
                stats["literal"] += 1
                return new

            line = LITERAL.sub(literal, line)
            out.append(line)
        if in_header:
            out.extend(f"import {module}" for module in imports)
            out.extend(header_comments)
        return "\n".join(out) + "\n", stats, changed_scopes


def label_scope_set(mapping_path: Path, old_generated: Path) -> set:
    """Old evaluation scopes whose own body multiplies by a label monomial (the dense public-IP
    label products). The new export has no `multiplyMonomial` in its evaluation step, so such a
    scope counts as label design when its counterpart is not fine-identical."""
    result = set()
    for path in sorted(old_generated.glob("Stage_evaluate_Part_*.lean")):
        current = None
        for line in path.open():
            if line and not line[0].isspace():
                match = re.match(r"^(?:def|abbrev|structure)\s+(" + NAME + r")(?=[.\s])", line)
                current = match.group(1) if match else None
            if current and "MxxRuntime.multiplyMonomial" in line:
                result.add(("evaluate", current))
    return result


ACCESS = re.compile(r"⟨(\w+) ctx,\s*Classical\.choose \(\((?:Stage_(\w+?)\.)?(" + NAME + r")\.facts ctx body\)"
                    r"\.c\d+\.(h\d+_\d+)(?: (\w+))?\)⟩")


def stage_of(text: str, position: int, qualifier: str | None) -> str | None:
    if qualifier:
        return qualifier
    opened = None
    for match in re.finditer(r"^(?:open|namespace)\b[^\n]*", text[:position], re.M):
        found = re.findall(r"\bStage_([a-z_0-9]+)\b", match.group(0))
        if found:
            opened = found[-1]
    return opened


def access_needs(text: str) -> set:
    """(stage, scope, field) of every `⟨inputs ctx, Classical.choose ((P.facts ctx body).c.h)⟩`."""
    needs = set()
    for match in ACCESS.finditer(text):
        stage = stage_of(text, match.start(), match.group(2))
        if stage:
            needs.add((STAGE_NAMES.get(stage, stage), match.group(3), match.group(4)))
    return needs


def access_fields(generated: Path, needs: set) -> dict:
    """The text of the needed facts fields of the new export."""
    wanted = collections.defaultdict(set)
    for stage, scope, field in needs:
        wanted[stage].add((scope, field))
    result = {}
    header = re.compile(r"^structure (" + NAME + r")\.Facts_\d+\b")
    for stage, pairs in wanted.items():
        scopes = {scope for scope, _ in pairs}
        for path in sorted(generated.glob(f"Stage_{stage}_Facts*.lean")):
            current = None
            with path.open() as handle:
                for line in handle:
                    if line.startswith("structure "):
                        match = header.match(line)
                        current = match.group(1) if match and match.group(1) in scopes else None
                        continue
                    if current and line.startswith("  h"):
                        field = line[2:line.index(" :")]
                        if (current, field) in pairs:
                            result[(stage, current, field)] = line.rstrip("\n")
    return result


def call_groups(text: str) -> list[str]:
    """Top-level parenthesized groups of a facts field (after its `params ... ` arguments)."""
    groups, depth, start = [], 0, None
    for position, char in enumerate(text):
        if char == "(":
            if depth == 0:
                start = position
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                break
            if depth == 0:
                groups.append(text[start:position + 1])
    return groups


def regenerate_access(text: str, fields: dict) -> tuple[str, int]:
    """Rewrite access definitions from the new export's facts field they choose from.

    Old modules select the witness of a child call with
    `def X ... := ⟨XInputs ctx, Classical.choose ((P.facts ctx body).c<g>.h<k>_<j> v)⟩` and
    restate the call's input tuple (`def XInputs ... : C.InputType := TUPLE`), its outputs (the
    tuple between `(X body v).inputs` and `(X body v).witness`) and its path `path ++ [k, ...]`.
    Those enumerate wires (one per CRT tower, ...), so they are copied from the new field."""
    count = 0
    for match in list(ACCESS.finditer(text)):
        inputs_def, qualifier, parent, field, variable = match.groups()
        stage = stage_of(text, match.start(), qualifier)
        if not stage:
            continue
        line = fields.get((STAGE_NAMES.get(stage, stage), parent, field))
        if line is None or " params " not in line:
            continue
        node = re.search(r"\(path \+\+ \[(\d+)", line)
        groups = call_groups(line[line.index(" params ") + len(" params "):])
        if node is None or len(groups) < 2:
            continue
        inputs, outputs = groups[-2], groups[-1]
        if variable:
            outputs = re.sub(r"\) i\)", f") {variable})", outputs)
            inputs = re.sub(r"\) i\)", f") {variable})", inputs)
        opened = re.search(r"^open\b[^\n]*\bStage_" + re.escape(stage) + r"\b", text, re.M)
        if not opened:
            qualify = lambda s: SCOPE_QUALIFY.sub(lambda m: f"{m.group(1)}Stage_{stage}.{m.group(2)}", s)
            inputs, outputs = qualify(inputs), qualify(outputs)
        # The definition of the input tuple.
        definition = re.search(r"def " + re.escape(inputs_def) + r"\b[^\n]*?(?:\n[^\n]*?)*?:=[ \t]*\n", text)
        if definition:
            end = text.index("\n", definition.end())
            text = text[:definition.end()] + "  " + inputs + text[end:]
        # The choosing definition and the theorem restating the call's outputs.
        owner = None
        for found in re.finditer(r"def (\w+)\b", text[:text.find("⟨" + inputs_def + " ctx")]):
            owner = found.group(1)
        if owner:
            call = f"({owner} body{' ' + variable if variable else ''})"
            pattern = re.compile(re.escape(call + ".inputs") + r"\s*\n(.*?)" + re.escape(call + ".witness"), re.S)
            text = pattern.sub(lambda m: call + ".inputs\n      " + outputs + " " + call + ".witness", text)
            start = text.find("def " + owner)
            stop = text.find(call + ".witness", start)
            if start >= 0 and stop >= 0:
                text = text[:start] + re.sub(r"path \+\+ \[\d+", "path ++ [" + node.group(1),
                                             text[start:stop]) + text[stop:]
        count += 1
    return text, count


SCOPE_QUALIFY = re.compile(r"(\()(" + NAME + r"\.w_\d+_\d+)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("map", type=Path)
    parser.add_argument("old_generated", type=Path)
    parser.add_argument("new_generated", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("proof", type=Path, nargs="+")
    parser.add_argument("--modules", nargs="*", default=None)
    parser.add_argument("--closure-of", nargs="*", default=None)
    args = parser.parse_args()
    mapping = json.loads(args.map.read_text())
    literals = literal_map(mapping, args.old_generated, args.new_generated)
    porter = Porter(mapping, literals, label_scope_set(args.map, args.old_generated),
                    facts_groups(args.new_generated))
    available = {}
    for directory in reversed(args.proof):
        for path in directory.glob("*.lean"):
            available[path.stem] = path
    if args.modules:
        modules = list(args.modules)
    elif args.closure_of:
        modules, seen, stack = [], set(), list(args.closure_of)
        while stack:
            module = stack.pop()
            if module in seen or module not in available:
                continue
            seen.add(module)
            modules.append(module)
            stack.extend(imports_of(available[module].read_text()))
    else:
        modules = sorted(available)
    deps = {m: [d for d in imports_of(available[m].read_text()) if d in available] for m in modules}
    status, reason = {}, {}
    for module in modules:
        for pattern, why in EXCLUDE:
            if pattern.search(module):
                status[module], reason[module] = "excluded", why
                break
    # A module importing an excluded module is excluded too (it cannot be compiled).
    changed = True
    while changed:
        changed = False
        for module in modules:
            if module in status:
                continue
            bad = [d for d in deps[module] if status.get(d) == "excluded"]
            if bad:
                status[module], reason[module] = "excluded", f"imports excluded {bad[0]}"
                changed = True
    args.output.mkdir(parents=True, exist_ok=True)
    previous_path = args.output / "port-manifest.json"
    previous = json.loads(previous_path.read_text())["modules"] if previous_path.exists() else {}
    manifest = {"literals": literals, "modules": {}}
    rewritten = {}
    for module in sorted(modules):
        if status.get(module) != "excluded":
            rewritten[module] = porter.rewrite(available[module].read_text())
    fields = access_fields(args.new_generated,
                           {need for new_text, _, _ in rewritten.values()
                            for need in access_needs(new_text)})
    for module in sorted(modules):
        source = available[module]
        text = source.read_text()
        entry = {"source": str(source), "source_sha256": hashlib.sha256(text.encode()).hexdigest()}
        target = args.output / f"{module}.lean"
        if status.get(module) == "excluded":
            entry.update(status="excluded", reason=reason[module])
            if target.exists():
                target.unlink()
        else:
            new_text, stats, changed_scopes = rewritten[module]
            new_text, regenerated = regenerate_access(new_text, fields)
            stats["access_regenerated"] = regenerated
            entry.update(stats)
            if stats["label_scope"] or LABEL_DESIGN.search(module):
                entry["status"] = "label-design"
            elif changed_scopes:
                entry["status"] = "structure-changed"
                entry["changed_scopes"] = sorted(changed_scopes)[:50]
            else:
                entry["status"] = "ported"
            port_sha = hashlib.sha256(new_text.encode()).hexdigest()
            entry["port_sha256"] = port_sha
            if target.exists():
                on_disk = hashlib.sha256(target.read_bytes()).hexdigest()
                earlier = previous.get(module, {}).get("port_sha256")
                if on_disk not in (port_sha, earlier) or previous.get(module, {}).get("hand_edited"):
                    # Edited by hand after porting: keep the edit.
                    entry["hand_edited"] = True
                    entry["port_sha256"] = earlier or port_sha
                    manifest["modules"][module] = entry
                    continue
            target.write_text(new_text)
        manifest["modules"][module] = entry
    counts = collections.Counter(e["status"] for e in manifest["modules"].values())
    manifest["summary"] = dict(counts)
    (args.output / "port-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
