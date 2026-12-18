#!/usr/bin/env python3
"""Kernel-check the native execution-cost/time certificate and its negative gate."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dependency_fingerprint(dependencies):
    """Pin compiled imports and the checker executable before reusing kernel results."""
    result = hashlib.sha256()
    result.update(digest(dependencies["lean"]).encode())
    result.update(digest(__file__).encode())
    for directory in dependencies["path"].split(os.pathsep):
        root = Path(directory)
        for path in sorted(root.rglob("*")):
            if path.is_file() and (".olean" in path.suffixes or path.suffix in {".ir", ".so"}):
                result.update(str(path).encode() + b"\0" + digest(path).encode())
    return result.hexdigest()


def reusable_prefix(sources, build, records, dependency_hash):
    """Only a contiguous, unchanged, previously successful prefix may be reused."""
    retained = []
    for source, record in zip(sources, records):
        artifact = build / (source.stem + ".olean")
        if (record.get("source") != str(source) or
                record.get("source_sha256") != digest(source) or
                record.get("dependencies_sha256") != dependency_hash or
                not artifact.is_file() or record.get("olean_sha256") != digest(artifact) or
                set(record.get("reported_axioms", [])) - {"propext", "Classical.choice", "Quot.sound"}):
            break
        retained.append(record)
    return retained


def check(package, environment, resume=False):
    package, environment = package.resolve(), environment.resolve()
    probe = subprocess.run([
        "lake", "env", "python3", "-c",
        "import json,os,shutil; print(json.dumps({'lean':shutil.which('lean'),"
        "'path':os.environ['LEAN_PATH']}))",
    ], cwd=environment, check=True, text=True, capture_output=True)
    dependencies = json.loads(probe.stdout)
    build, logs = package / ".lake/build/lib/lean", package / "validation"
    build.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    result_path = logs / "verification-result.json"
    result_path.unlink(missing_ok=True)
    manifest = json.loads((package / "execution-certificate.json").read_text())
    for name, expected in manifest["sources"].items():
        if Path(name).name != name or hashlib.sha256((package / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"execution certificate source changed: {name}")
    ir = Path(__file__).resolve().parents[2] / "ir-core/lean"
    sources = [ir / name for name in ("IRIterRuns.lean", "IRCost.lean", "MxxIR.lean")]
    sources += [package / name for name in manifest["module_order"]]
    env = dict(os.environ, LEAN_PATH=str(build) + os.pathsep + dependencies["path"])
    dependency_hash = dependency_fingerprint(dependencies)
    progress_path = logs / "verification-progress.json"
    records = []
    if resume and progress_path.exists():
        records = reusable_prefix(sources, build, json.loads(progress_path.read_text()), dependency_hash)
    progress_path.write_text(json.dumps(records, indent=2) + "\n")
    checked_axioms = set()
    for record in records:
        checked_axioms.update(record["reported_axioms"])
        print(f"REUSE {Path(record['source']).name} (verified source/import/artifact hashes)", flush=True)
    with (logs / "lean-execution-check.log").open("a" if records else "w") as log:
        for source in sources[len(records):]:
            result = subprocess.run([
                dependencies["lean"], "-j1", "--tstack=65536", "--root=" + str(source.parent), str(source),
                "-o", str(build / (source.stem + ".olean")),
            ], env=env, text=True, capture_output=True)
            output = result.stdout + result.stderr
            log.write(f"FILE {source.name}\n{output}\nEXIT {result.returncode}\n")
            log.flush()
            if result.returncode or "sorryAx" in output or "warning:" in output:
                diagnostics = [line[:350] for line in output.splitlines()
                               if "error:" in line or "warning:" in line][:10]
                raise RuntimeError(
                    f"Lean execution gate failed for {source.name}:\n" +
                    "\n".join(diagnostics) +
                    f"\nFull output: {logs / 'lean-execution-check.log'}")
            source_axioms = set()
            for axioms in re.findall(r"depends on axioms: \[([^]]*)\]", output):
                used = set(axioms.replace("\n", "").replace(" ", "").split(",")) - {""}
                if used - {
                    "propext", "Classical.choice", "Quot.sound",
                }:
                    raise RuntimeError(f"nonstandard axioms in {source.name}: {axioms}")
                checked_axioms.update(used)
                source_axioms.update(used)
            records.append({
                "source": str(source), "source_sha256": digest(source),
                "olean_sha256": digest(build / (source.stem + ".olean")),
                "dependencies_sha256": dependency_hash,
                "reported_axioms": sorted(source_axioms),
            })
            progress_path.write_text(json.dumps(records, indent=2) + "\n")
            print(f"PASS {source.name}", flush=True)
        # A wrong actual execution count must fail the graph-derived recurrence theorem.
        text = (package / "ExecutionCertificate.lean").read_text()
        actual = manifest["prediction"]["prf_outputs"]["cbd"]
        needle = f"cbd := {actual},"
        if text.count(needle) != 1:
            raise RuntimeError("cannot locate actual CBD count for the negative gate")
        with tempfile.TemporaryDirectory(prefix="dio2-execution-negative-") as directory:
            bad = Path(directory) / "BadExecutionCertificate.lean"
            bad.write_text(text.replace(needle, f"cbd := {actual + 1},"))
            result = subprocess.run([
                dependencies["lean"], "-j1", "--tstack=65536", "--root=" + directory, str(bad),
            ], env=env, text=True, capture_output=True)
            output = result.stdout + result.stderr
            log.write(f"NEGATIVE_GATE\n{output}\nEXIT {result.returncode}\n")
            if not result.returncode or "error:" not in output:
                raise RuntimeError("changing actual execution work must fail Lean checking")
        print("PASS altered-execution-count rejection", flush=True)
    result_path.write_text(json.dumps({
        "status": "passed",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "graph_spec_hash": manifest["graph_spec_hash"],
        "certificate_manifest_sha256": hashlib.sha256(
            (package / "execution-certificate.json").read_bytes()).hexdigest(),
        "checked_sources": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()
                            for source in sources},
        "reported_axioms": sorted(checked_axioms),
        "altered_execution_count_rejected": True,
        "dependencies_sha256": dependency_hash,
    }, indent=2) + "\n")
    print(f"Evidence: {logs / 'lean-execution-check.log'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="reuse only kernel-checked prefixes with unchanged source/import/artifact hashes")
    args = parser.parse_args()
    check(args.package, args.environment, args.resume)


if __name__ == "__main__":
    main()
