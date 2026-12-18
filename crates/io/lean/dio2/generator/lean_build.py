#!/usr/bin/env python3
"""Compile Lean modules from several source roots in dependency order, in parallel.

The ported DIO2 correctness proof is checked against a large generated claim export, the
repository's `ir-core` and `exponent-lut` libraries, and an existing Lean environment (a Lake
package with built Mathlib and `mxx-ir-core`, as for `crates/io/scripts/check_performance_proof.py`).
Rather than a Lake package (whose manifest would have to list ~20,000 roots), this tool resolves
each import against the given source roots in order, compiles every module of the import closure
of the requested targets with `lean -o`, and writes the `.olean` files to one build directory
that precedes the environment's `LEAN_PATH`. A module is rebuilt when its source or one of its
dependencies changed (a content hash is recorded next to every `.olean`).

A module that does not resolve to a source root must be provided by the environment.

Usage:
  lean_build.py --environment ENV --build BUILD --root DIR [--root DIR ...] \
      [--jobs N] [--keep-going] [--log LOG.jsonl] MODULE [MODULE ...]

The log has one JSON line per module of the closure: module, status (pass, fail,
skip-dependency), seconds and the first error lines; an up-to-date module is logged as a cached
pass. Exit status is 0 when every target compiled.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

IMPORT = re.compile(r"^import\s+(.+)$")


def environment_paths(environment: Path) -> tuple[str, str]:
    probe = subprocess.run(
        ["lake", "env", "python3", "-c",
         "import json,os,shutil; print(json.dumps({'lean':shutil.which('lean'),"
         "'path':os.environ['LEAN_PATH']}))"],
        cwd=environment, check=True, text=True, capture_output=True)
    data = json.loads(probe.stdout)
    return data["lean"], data["path"]


def imports_of(path: Path) -> list[str]:
    result = []
    in_comment = False
    with path.open() as handle:
        for line in handle:
            stripped = line.strip()
            if in_comment or stripped.startswith("/-") and not stripped.startswith("/-!"):
                in_comment = "-/" not in (stripped if in_comment else stripped[2:])
                continue
            if not stripped or stripped.startswith("--"):
                continue
            match = IMPORT.match(stripped)
            if not match:
                break
            result.extend(match.group(1).split())
    return result


class Graph:
    def __init__(self, roots: list[Path]):
        self.roots = roots
        self.paths: dict[str, Path | None] = {}
        self.deps: dict[str, list[str]] = {}

    def resolve(self, module: str) -> Path | None:
        if module not in self.paths:
            relative = Path(*module.split(".")).with_suffix(".lean")
            self.paths[module] = next(
                (root / relative for root in self.roots if (root / relative).exists()), None)
        return self.paths[module]

    def closure(self, targets: list[str]) -> list[str]:
        order, state = [], {}
        for target in targets:
            stack = [(target, False)]
            while stack:
                module, done = stack.pop()
                if done:
                    if state.get(module) != 2:
                        state[module] = 2
                        order.append(module)
                    continue
                if state.get(module):
                    continue
                path = self.resolve(module)
                if path is None:
                    state[module] = 2
                    continue
                state[module] = 1
                self.deps[module] = [d for d in imports_of(path) if self.resolve(d) is not None]
                stack.append((module, True))
                for dependency in reversed(self.deps[module]):
                    if not state.get(dependency):
                        stack.append((dependency, False))
        return order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--list", action="store_true", help="print the closure and exit")
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    roots = [root.resolve() for root in args.root]
    graph = Graph(roots)
    order = graph.closure(args.targets)
    if args.list:
        print("\n".join(order))
        return
    lean, lean_path = environment_paths(args.environment.resolve())
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LEAN_PATH=str(build) + os.pathsep + lean_path)
    log = args.log.open("a") if args.log else None

    digests: dict[str, str] = {}
    status: dict[str, str] = {}

    def digest(module: str) -> str:
        source = graph.resolve(module).read_bytes()
        h = hashlib.sha256(source)
        for dependency in graph.deps[module]:
            h.update(digests[dependency].encode())
        return h.hexdigest()

    def compile_module(module: str) -> tuple[str, str, float, str]:
        path = graph.resolve(module)
        out = build / Path(*module.split(".")).with_suffix(".olean")
        out.parent.mkdir(parents=True, exist_ok=True)
        root = next(r for r in roots if path.is_relative_to(r))
        start = time.time()
        try:
            result = subprocess.run(
                [lean, "--tstack=1000000", f"--root={root}", str(path), "-o", str(out)],
                env=env, text=True, capture_output=True, timeout=args.timeout)
            output, code = result.stdout + result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            output, code = "timeout", -1
        seconds = time.time() - start
        ok = code == 0 and "declaration uses 'sorry'" not in output
        if not ok and out.exists():
            out.unlink()
        return module, "pass" if ok else "fail", seconds, output

    # Indegree scheduling: a module is ready when all its source dependencies passed; a failed or
    # skipped dependency skips it (recorded in the log).
    users: dict[str, list[str]] = {m: [] for m in order}
    waiting: dict[str, int] = {}
    for module in order:
        for dependency in graph.deps[module]:
            users[dependency].append(module)
        waiting[module] = len(graph.deps[module])
    ready = [m for m in order if waiting[m] == 0]
    running: dict[concurrent.futures.Future, str] = {}
    failed = False
    stop = False

    def finish(module: str, result: str) -> None:
        status[module] = result
        stack = [module]
        while stack:
            current = stack.pop()
            for user in users[current]:
                if user in status:
                    continue
                if status[current] == "pass":
                    waiting[user] -= 1
                    if waiting[user] == 0:
                        ready.append(user)
                else:
                    status[user] = "skip-dependency"
                    if log:
                        log.write(json.dumps({"module": user, "status": "skip-dependency",
                                              "dependency": module}) + "\n")
                    stack.append(user)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        while (ready and not stop) or running:
            while ready and not stop and len(running) < args.jobs:
                module = ready.pop(0)
                if module in status:
                    continue
                digests[module] = digest(module)
                stamp = build / Path(*module.split(".")).with_suffix(".srchash")
                olean = stamp.with_suffix(".olean")
                if olean.exists() and stamp.exists() and stamp.read_text() == digests[module]:
                    if log:
                        log.write(json.dumps({"module": module, "status": "pass",
                                              "cached": True}) + "\n")
                    finish(module, "pass")
                    continue
                running[pool.submit(compile_module, module)] = module
            if not running:
                continue
            done, _ = concurrent.futures.wait(
                running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                module, result, seconds, output = future.result()
                del running[future]
                stamp = build / Path(*module.split(".")).with_suffix(".srchash")
                if result == "pass":
                    stamp.write_text(digests[module])
                else:
                    failed = True
                    if stamp.exists():
                        stamp.unlink()
                errors = [line for line in output.splitlines() if "error" in line][:20]
                print(f"{result.upper()} {module} {seconds:.1f}s", flush=True)
                if result != "pass":
                    print("\n".join(errors or output.splitlines()[:20]), flush=True)
                if log:
                    log.write(json.dumps({"module": module, "status": result,
                                          "seconds": round(seconds, 1),
                                          "errors": [] if result == "pass" else
                                          (errors or output.splitlines()[:20])}) + "\n")
                    log.flush()
                finish(module, result)
                if result != "pass" and not args.keep_going:
                    stop = True
    if log:
        log.close()
    bad = [t for t in args.targets if status.get(t) != "pass" and graph.resolve(t) is not None]
    sys.exit(1 if bad or (failed and not args.keep_going) else 0)


if __name__ == "__main__":
    main()
