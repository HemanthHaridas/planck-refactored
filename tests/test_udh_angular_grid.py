"""No-build checks of the grid-orientation audit's input rewriting and rotations."""
import re
import unittest

from udh_molecular_audit import (FIXTURES, matmul, maxdiff, transpose,
                                 with_angular_points, with_radial_points, with_grid_policy)
from udh_grid_orientation_audit import rotations


class AngularControlTests(unittest.TestCase):
    def test_input_override_changes_only_dft_angular_control(self):
        original = (FIXTURES/'h2o2_cation_c1_b2plyp_sto3g.hfinp').read_text()
        changed = with_angular_points(original, 974)
        strip = lambda x: re.sub(r'^    grid_angular_points \d+\n', '', x, flags=re.M)
        self.assertEqual(strip(changed), original)
        self.assertIn('grid                ultrafine', changed)
        self.assertIn('max_cycles  200', changed)
        self.assertEqual(with_angular_points(original, None), original)
        replaced = with_angular_points(changed, 1454)
        self.assertEqual(replaced.count('grid_angular_points'), 1)
        self.assertIn('grid_angular_points 1454', replaced)
        for n in (-1, 1, 5811):
            with self.assertRaises(ValueError):
                with_angular_points(original, n)
        with self.assertRaises(ValueError):
            with_angular_points('no dft section', 974)

    def test_radial_override_changes_only_dft_radial_control(self):
        original = (FIXTURES/'h2o2_cation_c1_b2plyp_sto3g.hfinp').read_text()
        changed = with_radial_points(original, 120)
        strip = lambda x: re.sub(r'^    grid_radial_points \d+\n', '', x, flags=re.M)
        self.assertEqual(strip(changed), original)
        self.assertEqual(with_radial_points(changed, 96).count('grid_radial_points'), 1)
        self.assertIn('grid_radial_points 96', with_radial_points(changed, 96))
        self.assertEqual(with_radial_points(original, None), original)
        for n in (-1, 1.5):
            with self.assertRaises(ValueError):
                with_radial_points(original, n)

    def test_grid_policy_changes_only_dft_policy_control(self):
        original = (FIXTURES/'h2o2_cation_c1_b2plyp_sto3g.hfinp').read_text()
        changed = with_grid_policy(original, 'pyscf-nwchem-2.13')
        strip = lambda x: re.sub(r'^    grid_policy [^\n]+\n', '', x, flags=re.M)
        self.assertEqual(strip(changed), original)
        self.assertEqual(with_grid_policy(changed, 'legacy-unpruned-max').count('grid_policy'), 1)
        with self.assertRaises(ValueError):
            with_grid_policy(original, 'unknown')

    def test_two_proper_rotations(self):
        identity = [[float(i == j) for j in range(3)] for i in range(3)]
        for r in rotations():
            self.assertLess(maxdiff(matmul(r, transpose(r)), identity), 1e-14)
            determinant = sum(r[0][i]*(r[1][(i+1)%3]*r[2][(i+2)%3]-r[1][(i+2)%3]*r[2][(i+1)%3]) for i in range(3))
            self.assertAlmostEqual(determinant, 1.)


if __name__ == '__main__':
    unittest.main()
