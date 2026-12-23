"""Regression checks for scripts/verify_submissions.py and PTX manifest integrity."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "verify_submissions", REPO_ROOT / "scripts/verify_submissions.py"
)
verify = importlib.util.module_from_spec(SPEC)
sys.modules["verify_submissions"] = verify
SPEC.loader.exec_module(verify)


class VerifySubmissionsTests(unittest.TestCase):
    def test_strip_comments_and_strings_ignores_nested_and_escaped(self) -> None:
        src = (
            '-- sorry axiom unsafe\n'
            '/- outer /- nested sorry partial -/ still comment -/\n'
            'def s := "sorry \\"axiom\\" unsafe"\n'
            'def ok := 1\n'
        )
        cleaned = verify.strip_lean_comments_and_strings(src)
        self.assertEqual(cleaned.count("\n"), src.count("\n"))
        self.assertNotIn("sorry", cleaned)
        self.assertNotIn("axiom", cleaned)
        self.assertNotIn("unsafe", cleaned)
        self.assertIn("def ok := 1", cleaned)

    def test_source_policy_rejects_forbidden_constructs(self) -> None:
        samples = [
            ("sorry", "theorem t : True := by sorry\n"),
            ("admit", "theorem t : True := by admit\n"),
            ("axiom", "private axiom bad : False\n"),
            ("unsafe", "unsafe def f : Unit := ()\n"),
            ("partial", "noncomputable partial def loop (n : Nat) : Nat := loop n\n"),
            ("implemented_by", "@[implemented_by foo] def bar := 0\n"),
            ("extern", '@[extern "c_foo"] opaque bar : Nat\n'),
            ("initialize", "builtin_initialize ref : IO.Ref Nat ← IO.mkRef 0\n"),
            ("env_mutation", "def f := addDecl\n"),
        ]
        for label, code in samples:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                (base / "Bad.lean").write_text(code, encoding="utf-8")
                orig_root = verify.REPO_ROOT
                try:
                    verify.REPO_ROOT = base
                    issues = verify.audit_source_policy([base])
                finally:
                    verify.REPO_ROOT = orig_root
                self.assertTrue(
                    any(f"'{label}'" in item for item in issues),
                    f"expected '{label}' to be rejected, got {issues}",
                )

    def test_snapshot_audit_passes_repo_snapshots_and_detects_drift(self) -> None:
        for target in verify.TARGETS.values():
            self.assertEqual(verify.audit_snapshot(target), [], f"snapshot failed for {target.name}")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            snap = base / "bad.problem.json"
            snap.write_text(
                json.dumps(
                    {
                        "format": "sigaba-problem-v1",
                        "module": "Bgv.Problem",
                        "problem": "Bgv.WrongProblem",
                        "modules": [],
                    }
                ),
                encoding="utf-8",
            )
            fake = verify.Target(
                name="fake",
                project="schemes/fhe/bgv",
                module="Bgv",
                theorem="Bgv.Bgv",
                problem_module="Bgv.Problem",
                problem="Bgv.BgvFHE",
                snapshot=str(snap),
            )
            errors = verify.audit_snapshot(fake)
            self.assertTrue(any("expected (Bgv.Problem, Bgv.BgvFHE)" in e for e in errors))
            self.assertTrue(any("missing or empty modules closure" in e for e in errors))

            bad_mod = base / "bad_mod.problem.json"
            bad_mod.write_text(
                json.dumps(
                    {
                        "format": "sigaba-problem-v1",
                        "module": "Bgv.Problem",
                        "problem": "Bgv.BgvFHE",
                        "modules": [{"module": "Other.Mod", "package": "Bgv", "source": 123, "text": ""}],
                    }
                ),
                encoding="utf-8",
            )
            fake_mod = verify.Target(
                name="fake_mod",
                project="schemes/fhe/bgv",
                module="Bgv",
                theorem="Bgv.Bgv",
                problem_module="Bgv.Problem",
                problem="Bgv.BgvFHE",
                snapshot=str(bad_mod),
            )
            mod_errors = verify.audit_snapshot(fake_mod)
            self.assertTrue(any("missing required string fields" in e for e in mod_errors))
            self.assertTrue(any("does not include Bgv.Problem" in e for e in mod_errors))

    def test_primitives_are_implementation_agnostic(self) -> None:
        for rel in ("schemes/fhe/FHE.lean", "schemes/pe/PE.lean", "schemes/io/IO.lean"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("Lattices", text, f"{rel} must not depend on Lattices")
            self.assertNotIn("SigabaNeoStd.Lattices", text, f"{rel} must not depend on SigabaNeoStd.Lattices")

    def test_ptx_manifest_and_abiv1_digests_match_disk(self) -> None:
        cuda_root = REPO_ROOT / "irs/lattice-ir/cuda"
        manifest = json.loads((cuda_root / "kernels.json").read_text(encoding="utf-8"))
        opcodes = manifest["opcodes"]
        self.assertGreaterEqual(len(opcodes), 25)

        seen_op_ids: set[str] = set()
        digests_by_name: dict[str, str] = {}
        for entry in opcodes:
            op_id = entry["opId"]
            self.assertNotIn(op_id, seen_op_ids)
            seen_op_ids.add(op_id)
            ptx_path = (cuda_root / entry["path"]).resolve()
            self.assertTrue(ptx_path.is_file(), f"missing PTX file: {ptx_path}")
            data = ptx_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(entry["sha256"], digest, f"digest mismatch for {op_id}")
            text = data.decode("utf-8")
            self.assertIsNone(
                re.search(r"(?<!\S)\.global\b|%envreg|prefetch\.global|\btrap\b|\.cc\.", text),
                f"forbidden PTX construct in {ptx_path}",
            )
            digests_by_name[ptx_path.name] = digest

        abi_text = (REPO_ROOT / "irs/lattice-ir/LatticeIR/AbiV1.lean").read_text(encoding="utf-8")
        self.assertIn(
            f'def latticeDigest := "{digests_by_name["lattice_ir_abi_v1.ptx"]}"',
            abi_text,
        )
        self.assertIn(
            f'def rotationDigest := "{digests_by_name["tfhe_blind_rotation_abi_v1.ptx"]}"',
            abi_text,
        )


if __name__ == "__main__":
    unittest.main()
