"""Prevent empty or skipped subsets from being reported as CI coverage."""
import io
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

import run_unlicensed_checks as ci


class RequiredCoverageTests(unittest.TestCase):
    def test_invalid_oracle_graph_stops_before_native_build(self):
        with patch.object(ci.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "graph")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                ci.run_native(Path("unconfigured-build"), 1)
        self.assertEqual(run.call_count, 1)
        self.assertIn("--configured-only", run.call_args.args[0])

    def test_passing_test_is_accepted(self):
        suite = unittest.TestSuite([unittest.FunctionTestCase(lambda: None)])
        self.assertEqual(ci.run_python_suite(suite, io.StringIO()), 0)

    def test_empty_suite_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "empty"):
            ci.run_python_suite(unittest.TestSuite(), io.StringIO())

    def test_skipped_test_is_rejected(self):
        @unittest.skip("dependency unavailable")
        def skipped():
            pass
        self.assertEqual(ci.run_python_suite(
            unittest.TestSuite([unittest.FunctionTestCase(skipped)]), io.StringIO()), 1)

    def test_expected_failure_is_not_counted_as_coverage(self):
        class HistoricalFailure(unittest.TestCase):
            @unittest.expectedFailure
            def test_old_mode(self):
                self.fail("historical defect")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(HistoricalFailure)
        self.assertEqual(ci.run_python_suite(suite, io.StringIO()), 1)

    def test_missing_test_name_fails(self):
        suite = unittest.defaultTestLoader.loadTestsFromName("unlicensed_ci_nonexistent_module")
        self.assertEqual(ci.run_python_suite(suite, io.StringIO()), 1)

    def test_compiler_group_requires_explicit_prerequisites(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CXX"):
                ci.require_dependencies("compiler")
        with patch.dict("os.environ", {"CXX": "c++", "EIGEN_INCLUDE_DIR": ""}, clear=True), \
                patch.object(ci.shutil, "which", return_value="/compiler"):
            with self.assertRaisesRegex(RuntimeError, "EIGEN_INCLUDE_DIR"):
                ci.require_dependencies("compiler")

    def test_native_report_requires_every_test_and_no_skips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.xml"
            for body in ('', '<testcase name="first"/>',
                         '<testcase name="first"/><testcase name="second"><skipped/></testcase>',
                         '<testcase name="first"/><testcase name="second" status="notrun"/>',
                         '<testcase name="first"/><testcase name="first"/>',
                         '<testcase name="first"/><testcase name="second"><failure/></testcase>'):
                with self.subTest(body=body):
                    path.write_text(f"<testsuite>{body}</testsuite>")
                    with self.assertRaises(RuntimeError):
                        ci.check_native_report(path, ("first", "second"))
            path.write_text('<testsuite><testcase name="first"/><testcase name="second"/></testsuite>')
            ci.check_native_report(path, ("first", "second"))


if __name__ == "__main__":
    unittest.main()
