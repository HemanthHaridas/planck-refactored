"""Production entry points cannot emit known-defective historical kernels."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ccgen.generate import print_cpp_planck
from ccgen.reproduction import print_historical_cpp_planck

ROOT = Path(__file__).resolve().parents[3]


class SupportedConfigurationTests(unittest.TestCase):
    def test_retired_modes_fail_before_equation_generation(self):
        with patch("ccgen.generate.generate_cc_equations") as generate:
            for kwargs in ({"spin_adapt": False}, {"dressing": "recognized"},
                           {"dress_operators": True},
                           {"ucc": True, "dressing": "recognized"}):
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "retired"):
                    print_cpp_planck("ccsdtq", **kwargs)
            generate.assert_not_called()

    def test_conflicting_spin_modes_fail_before_generation(self):
        with patch("ccgen.generate.generate_cc_equations") as generate:
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                print_cpp_planck("ccsdtq", ucc=True, spin_adapt=True)
            generate.assert_not_called()

    def test_supported_defaults_preserve_existing_spatial_and_ucc_output(self):
        for ucc in (False, True):
            for dressing in ("none", "derived"):
                with self.subTest(ucc=ucc, dressing=dressing):
                    self.assertEqual(
                        print_cpp_planck("ccsd", ucc=ucc, dressing=dressing),
                        print_historical_cpp_planck(
                            "ccsd", ucc=ucc, spin_adapt=not ucc, dressing=dressing))

    def test_explicit_unadapted_ucc_is_valid(self):
        self.assertEqual(print_cpp_planck("ccsd", ucc=True),
                         print_cpp_planck("ccsd", ucc=True, spin_adapt=False))

    def test_secondary_cli_rejects_retired_modes_before_generation(self):
        import sys
        for args in (("--dress-operators",), ("--dressing", "recognized")):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "python/generate_ccsdt_cpp.py"),
                     "ccsd", "--planck", *args], text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("retired", result.stderr)
                self.assertNotIn("Generating", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_cmake_rejects_retired_cache_values_before_project(self):
        for option in ("PLANCK_CC_SPIN_ADAPT=OFF", "PLANCK_CC_DRESSING=recognized"):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    ["cmake", "-S", str(ROOT), "-B", directory, "-D" + option,
                     "-DCMAKE_CXX_COMPILER=/no/compiler/needed"],
                    text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("retired", result.stderr)
                self.assertNotIn("compiler identification", result.stdout)
                self.assertFalse((Path(directory) / "external").exists())

    def test_cmake_consumes_valid_legacy_cache_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "check.cmake"
            script.write_text(
                'set(PLANCK_CC_SPIN_ADAPT ON CACHE BOOL "")\n'
                'set(PLANCK_CC_DRESSING derived CACHE STRING "")\n'
                f'include("{ROOT}/cmake/PlanckCCConfiguration.cmake")\n'
                'if(DEFINED CACHE{PLANCK_CC_SPIN_ADAPT} OR DEFINED CACHE{PLANCK_CC_DRESSING})\n'
                'message(FATAL_ERROR "Retired options remained in cache")\nendif()\n')
            result = subprocess.run(["cmake", "-P", str(script)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_regression_manifest_has_no_retired_gate(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("b6_regressions", ROOT / "tests/run_regressions.py")
        import sys
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        manifest = json.loads((ROOT / "tests/regression_cases.json").read_text())
        for case in manifest["cases"]:
            # This raises if a removed option could silently skip a future case.
            runner.missing_build_option(case, {})
        with self.assertRaisesRegex(ValueError, "mandatory"):
            runner.missing_build_option({"requires_build_option": "PLANCK_CC_SPIN_ADAPT"}, {})
        self.assertIsNone(runner.missing_build_option({}, {}))
        self.assertEqual(runner.missing_build_option(
            {"requires_build_option": "PLANCK_CC_UCC"}, {}), "PLANCK_CC_UCC")


if __name__ == "__main__":
    unittest.main()
