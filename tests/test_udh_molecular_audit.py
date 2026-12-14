"""U10/U11 molecular-audit runner math; no build. The driver wiring these tests
once read from the C++ source is covered by the UKS DH regression cases (B3,
docs/BUILD_CONTRACTS.md "DH and UDH source policies")."""
import math
import unittest

from udh_molecular_audit import (bohr_separation, centered_fourth_order, continuity,
                                 eigenvalues_symmetric, matmul, maxdiff, requested_matrix, transpose)



class MolecularMathTests(unittest.TestCase):
    def test_bohr_denominator_uses_executable_coordinates(self):
        plus = dict(coordinates_requested=[[0.2, 0.3, 0.4]])
        minus = dict(coordinates_requested=[[0.198, 0.3, 0.4]])
        self.assertAlmostEqual(bohr_separation(plus, minus, 0, 0), .002)
        with self.assertRaises(ValueError):
            bohr_separation(minus, plus, 0, 0)

    def test_fourth_order_oracle_cancels_cubic_without_analytic_input(self):
        f = lambda x: 2*x + 3*x*x + 7*x**3
        for h, wide in ((.01, .02), (.01, .0200001)):
            fourth, second = centered_fourth_order((f(h), f(-h)), (f(wide), f(-wide)), 2*h, 2*wide)
            self.assertAlmostEqual(fourth, 2., places=12)
            self.assertAlmostEqual(second, 2+7*h*h, places=12)
        # Quintic remainder decays as h^4 rather than being fitted away.
        error = []
        for h in (.1, .05):
            fourth, _ = centered_fourth_order((h**5, -h**5), ((2*h)**5, -(2*h)**5), 2*h, 4*h)
            self.assertAlmostEqual(fourth, -4*h**4, places=14)
            error.append(fourth)
        self.assertAlmostEqual(error[0]/error[1], 16.)
        for radii in ((0., 1.), (1., 1.), (2., 1.), (1., math.nan)):
            with self.assertRaises(ValueError):
                centered_fourth_order((1., -1.), (2., -2.), *radii)

    def test_jacobi_spectrum(self):
        values = sorted(eigenvalues_symmetric([[2., 1.], [1., 2.]]))
        self.assertAlmostEqual(values[0], 1.)
        self.assertAlmostEqual(values[1], 3.)
        self.assertEqual(eigenvalues_symmetric([[.4]]), [.4])

    def state(self):
        return dict(converged=True, nalpha=2, nbeta=0, s2=2.,
                    occupied_alpha=[[1., 0.], [0., 1.], [0., 0.]], occupied_beta=[[], [], []],
                    cross_overlap_reference_current=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])

    def test_subspace_phase_and_internal_rotation_invariance(self):
        center = self.state(); endpoint = self.state()
        endpoint["occupied_alpha"] = [[.8, -.6], [.6, .8], [0., 0.]]
        self.assertAlmostEqual(continuity(center, endpoint)["alpha"], 1.)
        self.assertEqual(continuity(center, endpoint)["beta"], 1.)

    def test_subspace_switch_and_spin_switch_fail(self):
        center = self.state()
        for key, value in (("occupied_alpha", [[1., 0.], [0., 0.], [0., 1.]]),
                           ("nbeta", 1), ("s2", 2.2), ("s2", math.nan), ("converged", False)):
            endpoint = self.state(); endpoint[key] = value
            with self.assertRaises(ValueError):
                continuity(center, endpoint)

    def test_explicit_frame_mapping(self):
        standard = [[0., 0., 0.], [1., 0., 0.], [.3, 1., .4]]
        rotation = [[.8, -.6, 0.], [.48, .64, -.6], [.36, .48, .8]]
        requested = [[x+t for x, t in zip(row, [.2, .3, -.4])] for row in matmul(standard, rotation)]
        gradient = [[.3, .4, -.1], [.5, -.6, .3], [.1, .7, -.2]]
        state = dict(coordinates_standard=standard, coordinates_requested=requested, gradient=gradient)
        self.assertLess(maxdiff(requested_matrix(state, "gradient"), matmul(gradient, rotation)), 1e-14)
        self.assertLess(maxdiff(matmul(rotation, transpose(rotation)), [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]), 1e-14)


if __name__ == "__main__":
    unittest.main()
