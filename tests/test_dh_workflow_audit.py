"""Fast checks of the DH workflow audit's own oracle; no compiler or molecular calculation.

The driver routing these tests once read from the C++ source is now checked by
behaviour (B3, docs/BUILD_CONTRACTS.md "Workflow routing by behaviour"):
tests/workflow_seams.cpp, tests/working_state_rebuild.cpp and the RKS/UKS
double-hybrid regression cases."""
import unittest

from dh_workflow_audit import DEFAULT, matrix_difference, render, require_close, symmetric_hessian
from dh_channel_fd_audit import parse_geometry


class WorkflowOracleTests(unittest.TestCase):
    def test_bohr_roundtrip_and_modes(self):
        source = DEFAULT.read_text()
        symbols, xyz, charge, mult = parse_geometry(source)
        xyz[1][0] = 1.2345678901234567
        for mode in ("gradient", "energy", "geomopt", "freq", "geomoptfreq"):
            for opt in ("cartesian", "internal"):
                result = render(source, symbols, xyz, charge, mult, mode, opt)
                self.assertEqual(parse_geometry(result), (symbols, xyz, charge, mult))
                self.assertIn(f"calculation {mode}", result)
                self.assertIn("coord_units bohr", result)
                self.assertIn(f"opt_coords {opt}", result)
                self.assertEqual(result.count("opt_coords"), 1)
                self.assertIn("exchange            b2plyp", result)

    def test_hessian_orientation_and_symmetrization(self):
        # Columns of deliberately nonsymmetric raw derivative [[2,4],[6,8]].
        plus, minus = [[2., 6.], [4., 8.]], [[-2., -6.], [-4., -8.]]
        self.assertEqual(symmetric_hessian(plus, minus, 1.), [[2., 5.], [5., 8.]])

    def test_render_preserves_user_scf_limit(self):
        source = DEFAULT.read_text()
        symbols, xyz, charge, mult = parse_geometry(source)
        for cycles in (1, 100, 400):
            template = source.replace("max_cycles  50", f"max_cycles  {cycles}")
            for mode in ("geomopt", "freq", "geomoptfreq"):
                result = render(template, symbols, xyz, charge, mult, mode, "cartesian")
                self.assertIn(f"max_cycles  {cycles}\n", result)

    def test_bad_matrices_and_thresholds_fail_closed(self):
        for a, b in (([], []), ([[1]], [[1, 2]]), ([[float("nan")]], [[0]])):
            with self.assertRaises(ValueError):
                matrix_difference(a, b)
        for error in (1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                require_close(error, 1e-5, "test")
        for h in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                symmetric_hessian([[1]], [[0]], h)


if __name__ == "__main__":
    unittest.main()
