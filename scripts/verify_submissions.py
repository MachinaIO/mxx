#!/usr/bin/env python3
"""Two-tier submission verification for mxx:

- `--mode fast` (default, development & PR CI):
    Incremental `lake build` + exact approved-snapshot source match +
    static source-policy audit (no `sorry`/`admit`/`axiom`/`unsafe`/`partial`/
    `implemented_by`/`extern`/meta escape hatches) + Lean axiom & submission-goal
    binding check (`#print axioms` restricted to standard axioms only).
    Runs in seconds by reusing local `.lake` build caches.

- `--mode full` (final release & submission gate ONLY):
    Invokes `SigabaNeo`'s `sigaba_cli.py verify --against` for full clean-room
    recompilation and Lean kernel replay (`base.toKernelEnv.replay`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


@dataclass(frozen=True)
class Target:
    name: str
    project: str
    module: str
    theorem: str
    problem_module: str
    problem: str
    snapshot: str


TARGETS: dict[str, Target] = {
    "bgv": Target(
        name="bgv",
        project="schemes/fhe/bgv",
        module="Bgv",
        theorem="Bgv.Bgv",
        problem_module="Bgv.Problem",
        problem="Bgv.BgvFHE",
        snapshot="approved/fhe-bgv.problem.json",
    ),
    "tfhe": Target(
        name="tfhe",
        project="schemes/fhe/tfhe",
        module="Tfhe",
        theorem="Tfhe.Tfhe",
        problem_module="Tfhe.Problem",
        problem="Tfhe.TfheFHE",
        snapshot="approved/fhe-tfhe.problem.json",
    ),
    "explut": Target(
        name="explut",
        project="schemes/pe/explut",
        module="ExpLUT",
        theorem="ExpLUT.ExpLUT",
        problem_module="ExpLUT.Problem",
        problem="ExpLUT.GrowingBranchingPE",
        snapshot="approved/pe-explut.problem.json",
    ),
}

PACKAGE_DIRS: dict[str, Path] = {
    "Lattices": REPO_ROOT / "std",
    "FHE": REPO_ROOT / "schemes/fhe",
    "PE": REPO_ROOT / "schemes/pe",
    "IO": REPO_ROOT / "schemes/io",
    "LatticeIR": REPO_ROOT / "irs/lattice-ir",
    "RingBTVW": REPO_ROOT / "schemes/pe/ring-btvw",
    "Bgv": REPO_ROOT / "schemes/fhe/bgv",
    "Tfhe": REPO_ROOT / "schemes/fhe/tfhe",
    "ExpLUT": REPO_ROOT / "schemes/pe/explut",
}

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("partial", re.compile(r"(?m)^\s*(?:private\s+|protected\s+|noncomputable\s+)*partial\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"@\[[^\]]*\bextern\b")),
    ("initialize", re.compile(r"(?m)^\s*(?:builtin_)?initialize\b")),
    ("env_mutation", re.compile(r"\b(?:addDecl|setEnv|unsafeCast)\b")),
]


def strip_lean_comments_and_strings(src: str) -> str:
    """Remove Lean `--` line comments, nested `/- ... -/` block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        if depth > 0:
            if src[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif src[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        elif in_str:
            if src[i] == "\\" and i + 1 < n:
                i += 2
            elif src[i] == '"':
                in_str = False
                i += 1
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            if src[i : i + 2] == "--":
                while i < n and src[i] != "\n":
                    i += 1
            elif src[i : i + 2] == "/-":
                depth = 1
                i += 2
            elif src[i] == '"':
                in_str = True
                i += 1
            else:
                out.append(src[i])
                i += 1
    return "".join(out)


def audit_snapshot(target: Target) -> list[str]:
    snap_path = REPO_ROOT / target.snapshot
    if not snap_path.is_file():
        return [f"missing approved snapshot: {target.snapshot}"]
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if snap.get("format") != "sigaba-problem-v1":
        errors.append(f"{target.snapshot}: unexpected format {snap.get('format')!r}")
    if snap.get("module") != target.problem_module or snap.get("problem") != target.problem:
        errors.append(
            f"{target.snapshot}: expected ({target.problem_module}, {target.problem}), "
            f"got ({snap.get('module')}, {snap.get('problem')})"
        )
    modules = snap.get("modules")
    if not isinstance(modules, list) or not modules:
        errors.append(f"{target.snapshot}: missing or empty modules closure")
        return errors
    seen_problem_module = False
    for idx, mod in enumerate(modules):
        if not isinstance(mod, dict):
            errors.append(f"{target.snapshot}: modules[{idx}] is not an object")
            continue
        name = mod.get("module")
        pkg = mod.get("package")
        rel = mod.get("source")
        text = mod.get("text")
        if not isinstance(name, str) or not isinstance(pkg, str) or not isinstance(rel, str) or not isinstance(text, str):
            errors.append(f"{target.snapshot}: modules[{idx}] missing required string fields")
            continue
        if name == target.problem_module:
            seen_problem_module = True
        if pkg not in PACKAGE_DIRS:
            continue
        local_file = PACKAGE_DIRS[pkg] / rel
        if not local_file.is_file():
            errors.append(f"{target.snapshot}: missing local source {local_file.relative_to(REPO_ROOT)}")
        elif local_file.read_bytes() != text.encode("utf-8"):
            errors.append(f"{target.snapshot}: drift detected in {local_file.relative_to(REPO_ROOT)}")
    if not seen_problem_module:
        errors.append(f"{target.snapshot}: modules closure does not include {target.problem_module}")
    return errors


def audit_source_policy(dirs: list[Path]) -> list[str]:
    issues: list[str] = []
    seen: set[Path] = set()
    for base in dirs:
        for lean_file in sorted(base.rglob("*.lean")):
            if ".lake" in lean_file.parts:
                continue
            resolved = lean_file.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            cleaned = strip_lean_comments_and_strings(lean_file.read_text(encoding="utf-8"))
            for label, pat in FORBIDDEN_PATTERNS:
                m = pat.search(cleaned)
                if m:
                    line = cleaned[: m.start()].count("\n") + 1
                    rel = lean_file.relative_to(REPO_ROOT)
                    issues.append(f"{rel}:{line}: forbidden token/construct '{label}'")
    return issues


def lean_env() -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = Path.home() / ".elan/bin"
    if elan_bin.is_dir():
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def run_fast(target: Target, skip_build: bool, stream_build: bool = False) -> dict[str, object]:
    t0 = time.monotonic()
    proj_dir = REPO_ROOT / target.project
    env = lean_env()

    snap_errors = audit_snapshot(target)
    if snap_errors:
        return {"target": target.name, "mode": "fast", "ok": False, "phase": "snapshot", "errors": snap_errors}

    policy_dirs = [*PACKAGE_DIRS.values(), proj_dir]
    policy_errors = audit_source_policy(policy_dirs)
    if policy_errors:
        return {"target": target.name, "mode": "fast", "ok": False, "phase": "source_policy", "errors": policy_errors}

    lake_bin = shutil.which("lake", path=env.get("PATH", "")) or "lake"

    if not skip_build:
        if stream_build:
            print(f"[verify] lake build {target.module} (in {target.project})", file=sys.stderr, flush=True)
            build = subprocess.run(
                [lake_bin, "build", target.module],
                cwd=proj_dir,
                env=env,
                stdout=sys.stderr,
                stderr=sys.stderr,
                text=True,
            )
            if build.returncode != 0:
                return {
                    "target": target.name,
                    "mode": "fast",
                    "ok": False,
                    "phase": "lake_build",
                    "returncode": build.returncode,
                }
        else:
            build = subprocess.run(
                [lake_bin, "build", target.module],
                cwd=proj_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            if build.returncode != 0:
                return {
                    "target": target.name,
                    "mode": "fast",
                    "ok": False,
                    "phase": "lake_build",
                    "stderr": build.stderr[-4000:],
                    "stdout": build.stdout[-4000:],
                }

    probe = f"""
import Lean
import {target.module}

open Lean

#eval show MetaM Unit from do
  let env ← getEnv
  let u : Name := `{target.theorem}
  let expectedProb : Name := `{target.problem}
  let expectedOwner : Name := `{target.problem_module}
  let some (.thmInfo proof) := env.find? u | throwError "missing theorem {{u}}"
  let some (.defnInfo target) := env.find? (u ++ `target) | throwError "missing {{u}}.target"
  let some (.defnInfo data) := env.find? (u ++ `data) | throwError "missing {{u}}.data"
  let ty := data.type.consumeMData
  unless proof.levelParams.isEmpty && proof.type == mkConst (u ++ `target) &&
      target.levelParams.isEmpty && data.levelParams.isEmpty &&
      target.safety == .safe && data.safety == .safe &&
      ty.isAppOfArity `SigabaNeo.Submission 2 &&
      data.value.consumeMData.isAppOfArity `SigabaNeo.Submission.mk 6 do
    throwError "malformed closed submission {{u}}"
  let primitive := ty.appFn!.appArg!.consumeMData
  let some p := primitive.getAppFn.constName? | throwError "cannot resolve primitive head"
  unless p == expectedProb do
    throwError "expected problem {{expectedProb}}, got {{p}}"
  let modOf (n : Name) : Option Name :=
    (env.getModuleIdxFor? n).bind fun i => env.header.moduleNames[i.toNat]?
  unless modOf p == some expectedOwner do
    throwError "expected problem owner {{expectedOwner}}, got {{modOf p}}"
  let some (.defnInfo families) := env.find? (p ++ `assumptions) | throwError "missing assumptions"
  let .forallE _ index _ _ := families.type.consumeMData | throwError "invalid assumptions type"
  let goal := mkApp4 (mkConst `SigabaNeo.Submission.Goal) index primitive
    (mkConst (p ++ `assumptions)) (mkConst (u ++ `data))
  unless ty.appArg!.consumeMData == mkConst (p ++ `registry) &&
      target.value.consumeMData == goal do
    throwError "submission target/registry mismatch for {{u}}"
  let axioms ← Lean.collectAxioms u
  let std : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  for ax in axioms do
    unless std.contains ax do
      throwError "non-standard axiom: {{ax}}"
  IO.println s!"AXIOMS:{{axioms.toList.map toString}}"
"""
    check = subprocess.run(
        [lake_bin, "env", "lean", "--stdin"],
        cwd=proj_dir,
        env=env,
        input=probe,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        return {
            "target": target.name,
            "mode": "fast",
            "ok": False,
            "phase": "binding_and_axioms",
            "stderr": check.stderr[-4000:],
            "stdout": check.stdout[-4000:],
        }

    lines = [line for line in check.stdout.splitlines() if line.startswith("AXIOMS:")]
    match = re.fullmatch(r"AXIOMS:\[([^\[\]]*)\]", lines[0]) if len(lines) == 1 else None
    if not match:
        return {
            "target": target.name, "mode": "fast", "ok": False, "phase": "axioms_format",
            "error": "Expected a single AXIOMS:[...] line from Lean",
        }
    axioms = [a.strip() for a in match[1].split(",")] if match[1].strip() else []

    nonstandard = [a for a in axioms if a not in STANDARD_AXIOMS]
    if nonstandard:
        return {
            "target": target.name,
            "mode": "fast",
            "ok": False,
            "phase": "axioms",
            "axioms": axioms,
            "nonstandardAxioms": nonstandard,
        }

    return {
        "target": target.name,
        "mode": "fast",
        "ok": True,
        "module": target.module,
        "theorem": target.theorem,
        "problem": target.problem,
        "snapshot": target.snapshot,
        "axioms": sorted(axioms),
        "elapsedSeconds": round(time.monotonic() - t0, 2),
    }


def run_full(target: Target, sigaba_cli: Path, timeout: int) -> dict[str, object]:
    t0 = time.monotonic()
    prim_dep = (
        f"PE={REPO_ROOT / 'schemes/pe'}"
        if target.name == "explut"
        else f"FHE={REPO_ROOT / 'schemes/fhe'}"
    )
    cmd = [
        sys.executable,
        str(sigaba_cli),
        "verify",
        "--project",
        str(REPO_ROOT / target.project),
        "--dependency",
        f"Lattices={REPO_ROOT / 'std'}",
        "--dependency",
        prim_dep,
        "--dependency",
        f"LatticeIR={REPO_ROOT / 'irs/lattice-ir'}",
        *(["--dependency", f"RingBTVW={REPO_ROOT / 'schemes/pe/ring-btvw'}"] if target.name == "explut" else []),
        "--against",
        str(REPO_ROOT / target.snapshot),
        "--module",
        target.module,
        "--theorem",
        target.theorem,
        "--timeout",
        str(timeout),
        "--json",
    ]
    proc = subprocess.run(cmd, env=lean_env(), capture_output=True, text=True)
    payload: object
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "target": target.name, "mode": "full", "ok": False, "phase": "verifier_output",
            "error": str(exc), "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:],
        }
    ok = proc.returncode == 0 and isinstance(payload, dict) and payload.get("verdict") == "verified"
    return {
        "target": target.name,
        "mode": "full",
        "ok": ok,
        "returncode": proc.returncode,
        "elapsedSeconds": round(time.monotonic() - t0, 2),
        "result": payload,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-tier Lean submission verifier for mxx.")
    parser.add_argument(
        "--mode",
        choices=["fast", "full"],
        default="fast",
        help="'fast' for dev/PR lightweight audit (default); 'full' for final SigabaNeo kernel replay gate.",
    )
    parser.add_argument(
        "--target",
        choices=["all", *TARGETS.keys()],
        default="all",
        help="Implementation target to verify.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="In fast mode, skip `lake build` and run snapshot/policy/axiom checks on existing .olean files.",
    )
    parser.add_argument(
        "--stream-build",
        action="store_true",
        help="In fast mode, stream `lake build` output to stderr instead of capturing it.",
    )
    parser.add_argument(
        "--sigaba-cli",
        type=Path,
        default=Path(os.environ["SIGABA_CLI"]) if "SIGABA_CLI" in os.environ else None,
        help="Path to SigabaNeo/python/sigaba_cli.py (required for --mode full unless SIGABA_CLI is set).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=10800,
        help="Per-target timeout in seconds for --mode full (default: 10800).",
    )
    args = parser.parse_args()

    selected = list(TARGETS.values()) if args.target == "all" else [TARGETS[args.target]]
    if args.mode == "full":
        if args.sigaba_cli is None or not args.sigaba_cli.is_file():
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "--mode full requires --sigaba-cli <path/to/sigaba_cli.py> or SIGABA_CLI env var",
                    },
                    indent=2,
                )
            )
            return 2

    results = []
    all_ok = True
    for target in selected:
        try:
            res = (
                run_fast(target, skip_build=args.skip_build, stream_build=args.stream_build)
                if args.mode == "fast"
                else run_full(target, args.sigaba_cli, args.timeout)
            )
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            res = {
                "target": target.name, "mode": args.mode, "ok": False,
                "phase": "snapshot" if isinstance(exc, json.JSONDecodeError) else "execution",
                "error": str(exc),
            }
        results.append(res)
        if not res.get("ok"):
            all_ok = False

    print(json.dumps({"ok": all_ok, "mode": args.mode, "results": results}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
