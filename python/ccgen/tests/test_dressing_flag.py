"""Supported CLI dressing modes and explicit migration errors."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "generate_planck_cc_kernels.py"


def _run(out_dir, *args):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "--output-dir", str(out_dir),
         "--methods", "ccsd", "--engine", "diagram", *args],
        capture_output=True, text=True)


class DressingFlagTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _emit(self, sub, *args):
        out = self.tmp / sub
        proc = _run(out, *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        files = sorted(out.glob("*.cpp"))
        self.assertTrue(files, f"no TU emitted for {args}")
        return b"".join(f.read_bytes() for f in files)

    def test_retired_options_fail_before_writing(self):
        for index, args in enumerate((
            ("--dress-operators",), ("--dressing", "recognized"),
            ("--no-spin-adapt",),
            ("--ccsd-t", "--dressing", "recognized"),
        )):
            with self.subTest(args=args):
                out = self.tmp / str(index)
                proc = _run(out, *args)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("retired", proc.stderr)
                self.assertFalse(out.exists())

    def test_default_is_spatial(self):
        self.assertEqual(self._emit("spatial"), self._emit("explicit", "--spin-adapt"))

    def test_default_is_undressed_and_explicit_none_matches(self):
        self.assertEqual(self._emit("c"), self._emit("d", "--dressing", "none"))

    def test_dressing_changes_the_output(self):
        """Guards against the enum being accepted and then ignored."""
        self.assertNotEqual(self._emit("e", "--dressing", "none"),
                            self._emit("f", "--dressing", "derived"))

    def test_derived_emits_its_own_translation_unit(self):
        """W3.2 wired `derived`; it was refused at W3.1.

        This test previously asserted the refusal. That assertion was correct
        for W3.1 and is exactly what caught the behaviour change when W3.2
        landed -- kept as a positive assertion rather than deleted, so the route
        cannot silently regress to a no-op.
        """
        self.assertNotEqual(self._emit("g", "--dressing", "derived"),
                            self._emit("j", "--dressing", "none"))

    def test_both_spellings_together_is_an_error(self):
        proc = _run(self.tmp / "h", "--dressing", "recognized", "--dress-operators")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("retired", proc.stderr)

    def test_factorize_tau_mutual_exclusion_survives(self):
        proc = _run(self.tmp / "i", "--dressing", "derived", "--factorize-tau")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("mutually exclusive", proc.stderr)


if __name__ == "__main__":
    unittest.main()
