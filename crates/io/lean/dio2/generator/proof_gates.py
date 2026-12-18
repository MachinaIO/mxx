#!/usr/bin/env python3
"""Axiom gate for compiled proof modules: write a `*-proof-gates.json` record.

For the given modules (all compiled by `lean_build.py` into BUILD), this tool

* scans each source for `sorry`, `admit`, `native_decide`, `axiom` declarations, `unsafe` and
  `implemented_by`/`extern` attributes (any of them rejects the module);
* runs Lean once per batch on a generated audit file that imports the batch and calls
  `Lean.CollectAxioms.collect` (one shared visited set) on every non-private theorem declared in
  those modules, failing on any axiom outside `propext`, `Classical.choice`, `Quot.sound`
  (`sorryAx` and the `ofReduceBool` axiom of `native_decide` included);
* writes the record: frozen claim hash (SHA-256 of the export's `Claim.lean`), per module the
  source and `.olean` SHA-256, the theorem count, the union of axioms, and the audit log path.

Usage: proof_gates.py --environment ENV --build BUILD --root DIR [--root DIR ...] \
           --claim CLAIM.lean --scope "description" --output NAME-proof-gates.json MODULE...
           [--modules-from build-log.jsonl] [--batch 150]
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lean_build import environment_paths  # noqa: E402

ALLOWED = ["propext", "Classical.choice", "Quot.sound"]
FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide|unsafe)\b|^\s*axiom\s|implemented_by|@\[extern")

AUDIT = """{imports}
import Lean.Util.CollectAxioms
import Lean.Elab.Command
set_option maxRecDepth 131072
set_option maxHeartbeats 0
run_elab do
  let env ← Lean.getEnv
  let modules : Array Lean.Name := #[{modules}]
  let mut roots : Array Lean.Name := #[]
  for module in modules do
    let some index := env.getModuleIdx? module | throwError "module not loaded: {{module}}"
    let mut count := 0
    for name in env.header.moduleData[index.toNat]!.constNames do
      if Lean.isPrivateName name || name.isInternal then continue
      match env.find? name with
      | some (.thmInfo _) => roots := roots.push name; count := count + 1
      | _ => pure ()
    Lean.logInfo m!"GATE_MODULE {{module}} {{count}}"
  let (_, state) := ((roots.forM Lean.CollectAxioms.collect).run env).run {{}}
  for ax in state.axioms do
    unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
      throwError "Nonstandard axiom: {{ax}}"
  Lean.logInfo m!"GATE_PASS roots={{roots.size}} axioms={{state.axioms}}"
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--batch", type=int, default=150)
    parser.add_argument("--modules-from", type=Path,
                        help="a lean_build.py log: gate every module whose last status is pass")
    parser.add_argument("--only-root", type=Path,
                        help="with --modules-from: keep the modules whose source is in this root")
    parser.add_argument("modules", nargs="*")
    args = parser.parse_args()
    modules = list(args.modules)
    if args.modules_from:
        last = {}
        for line in args.modules_from.read_text().splitlines():
            entry = json.loads(line)
            last[entry["module"]] = entry["status"]
        modules += [m for m, s in last.items() if s == "pass"]
    roots = [r.resolve() for r in args.root]
    build = args.build.resolve()

    def source(module: str) -> Path | None:
        rel = Path(*module.split(".")).with_suffix(".lean")
        return next((r / rel for r in roots if (r / rel).exists()), None)

    if args.only_root:
        only = args.only_root.resolve()
        modules = [m for m in modules if source(m) and source(m).resolve().is_relative_to(only)]
    modules = sorted(set(modules))
    lean, lean_path = environment_paths(args.environment.resolve())
    env = dict(os.environ, LEAN_PATH=str(build) + os.pathsep + lean_path)
    log_dir = (args.log_dir or args.output.parent / "validation").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (args.output.stem + ".log")
    records, rejected, theorems, axioms = [], {}, 0, set()
    with log_path.open("w") as log:
        for module in modules:
            path = source(module)
            text = path.read_text()
            hits = sorted({m.group(0).strip() for m in FORBIDDEN.finditer(text)
                           if not _in_comment(text, m.start())})
            if hits:
                rejected[module] = f"forbidden tokens {hits}"
        good = [m for m in modules if m not in rejected]
        for start in range(0, len(good), args.batch):
            batch = good[start:start + args.batch]
            with tempfile.TemporaryDirectory(prefix="dio2-gate-") as directory:
                audit = Path(directory) / "GateAudit.lean"
                audit.write_text(AUDIT.format(
                    imports="\n".join(f"import {m}" for m in batch),
                    modules=", ".join(f"`{m}" for m in batch)))
                result = subprocess.run([lean, f"--root={directory}", str(audit)], env=env,
                                        text=True, capture_output=True)
            output = result.stdout + result.stderr
            log.write(f"BATCH {start} {len(batch)}\n{output}\nEXIT {result.returncode}\n")
            log.flush()
            passed = result.returncode == 0 and "GATE_PASS" in output
            counts = dict(re.findall(r"GATE_MODULE (\S+) (\d+)", output))
            if passed:
                found = re.search(r"axioms=\[([^\]]*)\]", output)
                axioms |= {a.strip() for a in found.group(1).split(",") if a.strip()} if found else set()
            for module in batch:
                if not passed:
                    rejected[module] = "audit batch failed (see log)"
                    continue
                olean = build / Path(*module.split(".")).with_suffix(".olean")
                count = int(counts.get(module, 0))
                theorems += count
                records.append({"module": module, "source_sha256": sha(source(module)),
                                "olean_sha256": sha(olean), "public_theorems": count})
            print(f"batch {start}: {'pass' if passed else 'FAIL'} ({len(batch)} modules)", flush=True)
    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "frozen_claim_sha256": sha(args.claim),
        "scope": args.scope,
        "method": "Lean CollectAxioms.collect over every non-private theorem of every module "
                  "(one shared visited set per audit batch); axiom union restricted to the "
                  "standard three; sources scanned for sorry/admit/native_decide/axiom/unsafe/"
                  "implemented_by/extern.",
        "modules": records,
        "public_theorems": theorems,
        "axioms_allowed": ALLOWED,
        "axioms_used": sorted(axioms),
        "rejected": rejected,
        "audit_log": str(log_path),
        "exit_code": 0 if not rejected else 1,
    }
    args.output.write_text(json.dumps(gate, indent=1) + "\n")
    print(f"{len(records)} modules pass the gate, {len(rejected)} rejected, {theorems} theorems")


def _in_comment(text: str, position: int) -> bool:
    """True when the position lies in a `--` line comment or a `/- -/` block comment."""
    line_start = text.rfind("\n", 0, position) + 1
    if "--" in text[line_start:position]:
        return True
    return text.rfind("/-", 0, position) > text.rfind("-/", 0, position)


if __name__ == "__main__":
    main()
