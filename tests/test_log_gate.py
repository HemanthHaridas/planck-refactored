"""The log gate tells timing noise from a real change; no build."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from log_gate import SELECT, compare_json, compare_logs, selected_cases


class LogGateTests(unittest.TestCase):
    def dirs(self, logs_a, logs_b, json_a=None, json_b=None):
        root = Path(tempfile.mkdtemp())
        a, b = root / "a", root / "b"
        for d, logs, js in ((a, logs_a, json_a), (b, logs_b, json_b)):
            d.mkdir()
            for name, text in logs.items():
                (d / name).write_text(text)
            for name, data in (js or {}).items():
                (d / name).write_text(json.dumps(data))
        return a, b

    def test_timing_tokens_are_not_differences(self):
        a, b = self.dirs({"x.omp1.log": "Iter 3   0.123s  E -1.0\nProgram Planck starts on Mon\n"},
                         {"x.omp1.log": "Iter 3   0.456s  E -1.0\nProgram Planck starts on Tue\n"})
        n, timing, bad = compare_logs(a, b)
        self.assertEqual((n, timing, bad), (1, 1, []))

    def test_profile_timings_and_memory_are_not_differences(self):
        line = "FCIQMC_PROFILE: phase=x id={} nuclear_e=0.5 build_s={} setup_peak_rss_bytes={}\n"
        a, b = self.dirs({"x.omp1.log": line.format("a1", "0.000187", 171)},
                         {"x.omp1.log": line.format("a1", "0.000196", 172)})
        self.assertEqual(compare_logs(a, b), (1, 1, []))
        a, b = self.dirs({"x.omp1.log": line.format("a1", "0.000187", 171)},
                         {"x.omp1.log": line.format("a2", "0.000196", 172)})
        self.assertEqual(len(compare_logs(a, b)[2]), 1)

    def test_a_changed_number_or_line_is_a_difference(self):
        for new in ("Iter 3   0.123s  E -1.1\n", "Iter 3   0.123s  E -1.0\nextra\n"):
            a, b = self.dirs({"x.omp1.log": "Iter 3   0.123s  E -1.0\n"}, {"x.omp1.log": new})
            self.assertTrue(compare_logs(a, b)[2], new)

    def test_missing_run_and_changed_json_are_differences(self):
        a, b = self.dirs({"x.omp1.log": "", "y.omp1.log": ""}, {"x.omp1.log": ""})
        self.assertTrue(compare_logs(a, b)[2])
        a, b = self.dirs({}, {}, {"x.json": {"energy": -1.0}}, {"x.json": {"energy": -1.0, "new": 1}})
        self.assertEqual(len(compare_json(a, b)[1]), 1)
        a, b = self.dirs({}, {}, {"x.json": {"energy": -1.0}}, {"x.json": {"energy": -1.0}})
        self.assertEqual(compare_json(a, b)[1], [])

    def test_selection(self):
        for text in ("    calculation gradient\n", "  calculation tddft\n", "    stability_check .true.\n",
                     "    polarizability .true.\n", "    exchange            b2plyp\n"):
            self.assertTrue(SELECT.search(text), text)
        for text in ("    calculation energy\n", "    exchange pbe\n", "    stability_check .false.\n"):
            self.assertFalse(SELECT.search(text), text)

    def test_hf_selects_every_hartree_fock_case(self):
        manifest = {"cases": [{"id": "single_point", "input": "none"},
                              {"id": "named", "input": "none", "executable": "hartree-fock"},
                              {"id": "dft", "input": "none", "executable": "planck-dft"},
                              {"id": "driver", "input": "none", "executable": "tests/x.py"}]}
        for env, expected in (({"HF": "1"}, ["single_point", "named"]), ({}, [])):
            with mock.patch.dict("os.environ", env, clear=True):
                self.assertEqual([c["id"] for c in selected_cases(manifest)], expected)


if __name__ == "__main__":
    unittest.main()
