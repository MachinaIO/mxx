#!/usr/bin/env python3
"""Re-gate the lemma groups of the old proof's gate records on the ported proof.

The old proof recorded its checked lemma groups as `*-proof-gates.json` (modules, public
theorem count, allowed axioms, frozen claim hash). For every such group whose modules all
compiled against the new export (last status `pass` in the `lean_build.py` log), this tool
runs `proof_gates.py` on those modules and writes `<group>-proof-gates.json` to OUTPUT_DIR
with the old scope description prefixed. It writes `summary.json` there: per group the
number of modules that pass, fail, were skipped, or were not ported.

Usage: port_gate_groups.py OLD_GATES_DIR BUILD_LOG.jsonl MANIFEST.json OUTPUT_DIR -- \
           <proof_gates.py arguments without --scope/--output/modules>
"""

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old_gates", type=Path)
    parser.add_argument("build_log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("gate_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    gate_args = [a for a in args.gate_args if a != "--"]
    last = {}
    for line in args.build_log.read_text().splitlines():
        entry = json.loads(line)
        last[entry["module"]] = entry["status"]
    manifest = json.loads(args.manifest.read_text())["modules"]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in sorted(args.old_gates.glob("*-proof-gates.json")):
        group = path.name[:-len("-proof-gates.json")]
        old = json.loads(path.read_text())
        modules = [m["module"] if isinstance(m, dict) else m for m in old.get("modules", [])]
        counts = collections.Counter()
        for module in modules:
            if module not in manifest or manifest[module]["status"] == "excluded":
                counts["not-ported"] += 1
            else:
                counts[last.get(module, "not-built")] += 1
        entry = {"modules": len(modules), **counts, "old_scope": old.get("scope", "")}
        if modules and counts["pass"] == len(modules):
            output = args.output / path.name
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent / "proof_gates.py"),
                 *gate_args, "--scope", "Ported from the n=2^16 proof: " + old.get("scope", ""),
                 "--output", str(output), *modules], text=True, capture_output=True)
            entry["gate"] = "pass" if result.returncode == 0 and output.exists() and \
                json.loads(output.read_text())["exit_code"] == 0 else "fail"
        summary[group] = entry
        print(group, {k: v for k, v in entry.items() if k != "old_scope"}, flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
