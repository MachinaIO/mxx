"""Check that resuming never reuses stale or altered kernel evidence."""

from pathlib import Path
import tempfile
import unittest

from check_execution_proof import dependency_fingerprint, digest, reusable_prefix


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.build = self.root / "build"
        self.build.mkdir()
        self.sources = [self.root / f"Part{i}.lean" for i in range(3)]
        self.records = []
        for source in self.sources:
            source.write_text("theorem checked : True := trivial\n")
            artifact = self.build / (source.stem + ".olean")
            artifact.write_bytes(source.stem.encode())
            self.records.append({
                "source": str(source), "source_sha256": digest(source),
                "olean_sha256": digest(artifact), "dependencies_sha256": "imports",
                "reported_axioms": [],
            })

    def reuse(self):
        return reusable_prefix(self.sources, self.build, self.records, "imports")

    def test_only_unchanged_contiguous_prefix_is_reused(self):
        self.assertEqual(len(self.reuse()), 3)
        self.sources[1].write_text("theorem changed : True := trivial\n")
        self.assertEqual(len(self.reuse()), 1)

    def test_altered_or_missing_compiled_artifact_invalidates_followers(self):
        artifact = self.build / "Part0.olean"
        artifact.write_bytes(b"altered")
        self.assertEqual(self.reuse(), [])
        artifact.unlink()
        self.assertEqual(self.reuse(), [])

    def test_changed_dependencies_or_nonstandard_axioms_are_rejected(self):
        self.records[0]["dependencies_sha256"] = "changed"
        self.assertEqual(self.reuse(), [])
        self.records[0]["dependencies_sha256"] = "imports"
        self.records[0]["reported_axioms"] = ["sorryAx"]
        self.assertEqual(self.reuse(), [])

    def test_dependency_fingerprint_pins_private_imports_and_executable(self):
        executable = self.root / "lean"
        executable.write_bytes(b"compiler")
        dependency = self.build / "Runtime.olean.private"
        dependency.write_bytes(b"original")
        context = {"lean": str(executable), "path": str(self.build)}
        original = dependency_fingerprint(context)
        dependency.write_bytes(b"changed")
        self.assertNotEqual(original, dependency_fingerprint(context))
        dependency.write_bytes(b"original")
        executable.write_bytes(b"other compiler")
        self.assertNotEqual(original, dependency_fingerprint(context))


if __name__ == "__main__":
    unittest.main()
