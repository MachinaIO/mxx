#!/usr/bin/env python3
"""Kernel-check the local workload certificate using an existing Lean environment.

Dependency artifacts are read from --environment. All new build products and logs
are written in the local proof package; no dependency build directory is symlinked.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def check(package, environment, execution_fixtures=None):
    package = package.resolve()
    environment = environment.resolve()
    probe = subprocess.run([
        "lake", "env", "python3", "-c",
        "import json,os,shutil; print(json.dumps({'lean':shutil.which('lean'),"
        "'path':os.environ['LEAN_PATH']}))",
    ], cwd=environment, check=True, text=True, capture_output=True)
    dependencies = json.loads(probe.stdout)
    build = package / ".lake/build/lib/lean"
    logs = package / "validation"
    build.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    manifest = json.loads((package / "certificate-sources.json").read_text())
    module = manifest["publication_module"]
    for name in (f"{module}.lean", "Ideal.lean"):
        expected = [digest for source, digest in manifest["sources"].items()
                    if Path(source).name == name]
        actual = hashlib.sha256((package / "generated" / name).read_bytes()).hexdigest()
        if expected != [actual]:
            raise RuntimeError(f"native source snapshot changed: {name}")
    env = dict(os.environ, LEAN_PATH=str(build) + os.pathsep + dependencies["path"])
    ir = Path(__file__).resolve().parents[2] / "ir-core/lean"
    sources = [ir / "IRIterRuns.lean", ir / "IRCost.lean", ir / "MxxIR.lean",
               package / f"generated/{module}.lean", package / "generated/Ideal.lean",
               package / "PerformanceModel.lean", package / "Certificate.lean"]
    if execution_fixtures is not None:
        fixtures = sorted(execution_fixtures.resolve().glob("*_Cost.lean"))
        if not fixtures:
            raise RuntimeError("no execution-cost fixtures found")
        for companion in fixtures:
            sources.extend([companion.with_name(companion.name.replace("_Cost.lean", ".lean")),
                            companion])
    with (logs / "lean-check.log").open("w") as log:
        for source in sources:
            command = [dependencies["lean"], "--root=" + str(source.parent), str(source),
                       "-o", str(build / (source.stem + ".olean"))]
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            output = result.stdout + result.stderr
            log.write(f"FILE {source.name}\n{output}\nEXIT {result.returncode}\n")
            log.flush()
            if result.returncode or "sorryAx" in output or "warning:" in output:
                raise RuntimeError(f"Lean gate failed for {source.name}:\n{output}")
            print(f"PASS {source.name}", flush=True)
        # Check that the certificate is tied to the predictor output, not merely reflexivity.
        total = manifest["prediction"]["total_raw_prf_bits"]
        text = (package / "Certificate.lean").read_text()
        needle = f"      {total} := by"
        if text.count(needle) != 1:
            raise RuntimeError("cannot locate the exact predictor total for the negative gate")
        with tempfile.TemporaryDirectory(prefix="dio2-cost-negative-") as directory:
            bad = Path(directory) / "BadCertificate.lean"
            bad.write_text(text.replace(needle, f"      {total + 1} := by"))
            result = subprocess.run([dependencies["lean"], "--root=" + directory, str(bad)],
                                    env=env, text=True, capture_output=True)
            output = result.stdout + result.stderr
            log.write(f"NEGATIVE_GATE\n{output}\nEXIT {result.returncode}\n")
            if not result.returncode or "error:" not in output:
                raise RuntimeError("changing the predicted bit total must fail Lean checking")
        print("PASS altered-bit-count rejection", flush=True)
    print(f"Evidence: {logs / 'lean-check.log'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True,
                        help="existing Lake package with built mathlib and mxx-ir-core")
    parser.add_argument("--package", type=Path,
                        default=Path(__file__).resolve().parents[1] / "lean/dio2/performance-model")
    parser.add_argument("--execution-fixtures", type=Path,
                        help="also check actual IR-generated native/costed relation pairs")
    args = parser.parse_args()
    check(args.package, args.environment, args.execution_fixtures)


if __name__ == "__main__":
    main()
