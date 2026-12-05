"""Behavioral gates for shared source archives and private mutable build trees."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "cmake/PlanckDependencySources.cmake"


class DependencySourcesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="planck-source-cache-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.seed = self.root / "seeds/example"
        self.seed.mkdir(parents=True)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Dependency fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        (self.seed / "input.txt").write_text("pinned source\n")
        self.git("add", "input.txt")
        self.git("-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture")
        self.revision = self.git("rev-parse", "HEAD").strip()
        # Uncommitted seed changes must never leak into a pinned archive.
        (self.seed / "input.txt").write_text("uncommitted local changes\n")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.seed), *args], text=True)

    def prepare(self, name, seed=True, offline=True):
        build = self.root / name
        build.mkdir(exist_ok=True)
        script = build / "prepare.cmake"
        script.write_text(f'''cmake_minimum_required(VERSION 3.24)
set(CMAKE_BINARY_DIR "{build.as_posix()}")
set(PLANCK_DEPENDENCY_CACHE "{self.root.as_posix()}/cache" CACHE PATH "")
set(PLANCK_DEPENDENCY_SEEDS "{(self.root / 'seeds').as_posix() if seed else ''}" CACHE PATH "")
set(PLANCK_DEPENDENCIES_OFFLINE {'ON' if offline else 'OFF'} CACHE BOOL "")
include("{MODULE.as_posix()}")
planck_dependency_source(example "{self.seed.as_posix()}" {self.revision} source)
file(WRITE "{build.as_posix()}/source-path" "${{source}}")
''')
        return subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)

    def source(self, name):
        return Path((self.root / name / "source-path").read_text())

    def test_offline_cache_miss_names_missing_dependency(self):
        result = self.prepare("missing", seed=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Offline dependency example is unavailable", result.stderr)

    def test_shared_archive_does_not_share_mutable_sources(self):
        first = self.prepare("first")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual((self.source("first") / "input.txt").read_text(), "pinned source\n")
        (self.source("first") / "input.txt").write_text("build-generated mutation")
        second = self.prepare("second", seed=False)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual((self.source("second") / "input.txt").read_text(), "pinned source\n")
        self.assertNotEqual(self.source("first"), self.source("second"))

    def test_concurrent_first_population_publishes_one_valid_archive(self):
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(self.prepare, ("one", "two")))
        for result in results:
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list((self.root / "cache").glob("*.tar"))), 1)
        for name in ("one", "two"):
            self.assertEqual((self.source(name) / "input.txt").read_text(), "pinned source\n")

    def test_corrupt_archive_fails_before_extraction(self):
        self.assertEqual(self.prepare("first").returncode, 0)
        archive = next((self.root / "cache").glob("*.tar"))
        with archive.open("ab") as stream:
            stream.write(b"corruption")
        result = self.prepare("second", seed=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)

    def test_fetch_path_pins_commit_and_then_works_offline(self):
        result = self.prepare("fetched", seed=False, offline=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.source("fetched") / "input.txt").read_text(), "pinned source\n")
        result = self.prepare("offline", seed=False)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
