"""Derived production dressing and the historical unadapted bridge oracle.

Supported spatial/UCC output is covered by test_supported_configuration and
numerical oracles. The raw-equation bridge comparison is explicitly historical.
"""
import unittest


class DressingDerivedTests(unittest.TestCase):
    def test_historical_unadapted_emit_matches_the_standalone_bridge(self):
        """The whole point of W3.2: a caller, with no behaviour change.

        M4 made `merge_transposes` unconditional for `derived`, and production
        also factors builder bodies (M3.0, 2026-11-21). The bridge -- which
        defaults both False, and has no production caller -- must be asked for
        the same settings or this compares two different emits. The
        property under test is unchanged: production must not grow behaviour the
        value gate never covered.
        """
        from ccgen.generate import generate_cc_equations
        from ccgen.optimization.factorize import emit_factorized_from_equations
        from ccgen.reproduction import print_historical_cpp_planck
        via_historical = print_historical_cpp_planck("ccsd", dressing="derived")
        eqs = generate_cc_equations("ccsd", engine="diagram", canonical_fock=True)
        via_bridge = emit_factorized_from_equations("ccsd", eqs,
                                                    merge_transposes=True,
                                                    factor_builder_bodies=True)
        self.assertEqual(via_historical, via_bridge)

    def test_production_actually_merges(self):
        """M4: guard the setting above from being silently relaxed.

        If production stopped merging, the assertion above would still pass by
        matching an unmerged bridge -- so pin the direction explicitly.
        """
        from ccgen.generate import generate_cc_equations, print_cpp_planck
        from ccgen.optimization.factorize import emit_factorized_from_equations

        eqs = generate_cc_equations("ccsd", engine="diagram", canonical_fock=True)
        unmerged = emit_factorized_from_equations("ccsd", eqs,
                                                  merge_transposes=False)
        self.assertNotEqual(print_cpp_planck("ccsd", dressing="derived"), unmerged)

    def test_none_is_the_undressed_default(self):
        from ccgen.generate import print_cpp_planck
        self.assertEqual(print_cpp_planck("ccsd"),
                         print_cpp_planck("ccsd", dressing="none"))

    def test_retired_dressing_is_rejected(self):
        from ccgen.generate import print_cpp_planck
        for kwargs in ({"dress_operators": True}, {"dressing": "recognized"}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "retired"):
                print_cpp_planck("ccsd", **kwargs)

    def test_supported_routes_are_distinct(self):
        from ccgen.generate import print_cpp_planck
        self.assertNotEqual(print_cpp_planck("ccsd", dressing="none"),
                            print_cpp_planck("ccsd", dressing="derived"))

    def test_derived_composes_with_spin_adapt(self):
        """Production emits spatial kernels; derived must survive adaptation."""
        from ccgen.generate import print_cpp_planck
        tu = print_cpp_planck("ccsd", dressing="derived", spin_adapt=True)
        self.assertIn("build_", tu)

    def test_interaction_points_match_recognized(self):
        from ccgen.generate import print_cpp_planck

        with self.assertRaises(ValueError):
            print_cpp_planck("ccsd", dressing="derived", factorize_tau=True)
        # CSE forced off, and engine/canonical_fock overridden, exactly as for
        # `recognized` -- these are properties of DRESSING, not of the route.
        self.assertEqual(
            print_cpp_planck("ccsd", dressing="derived", include_intermediates=True),
            print_cpp_planck("ccsd", dressing="derived"))
        self.assertEqual(
            print_cpp_planck("ccsd", dressing="derived", engine="wick",
                             canonical_fock=False),
            print_cpp_planck("ccsd", dressing="derived"))

    def test_axis_is_validated(self):
        from ccgen.generate import print_cpp_planck
        with self.assertRaises(ValueError):
            print_cpp_planck("ccsd", dressing="bogus")
        with self.assertRaises(ValueError):
            print_cpp_planck("ccsd", dressing="derived", dress_operators=True)


if __name__ == "__main__":
    unittest.main()
