"""Named static policies of the double-hybrid gradient code (B3 slice 2).

These are the source-text checks B3 keeps: properties that hold by absence or
by construction, which no numerical test can observe. Everything else the
DH/UDH contract modules once asserted about the source moved to behaviour
(docs/BUILD_CONTRACTS.md, "DH and UDH source policies"): the C++ oracles prove
the formulas, regression cases prove the refusals.

None of these names a call order or a position in a production file, so
moving code between files or functions (A3) does not break them; a new file
under src/dft/ is covered by the globbed policies.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
DFT = ROOT / "src" / "dft"


def text(path):
    return (ROOT / path).read_text()


def dh_sources():
    """Every DH and UDH gradient source, present and future."""
    return sorted(p for p in DFT.iterdir()
                  if p.suffix in (".h", ".cpp") and re.match(r"u?dh_", p.name))


class MatrixFreePolicy(unittest.TestCase):
    """The DH Z-vector is solved matrix-free (GMRES); production has no dense
    Jacobian or factorization to fall back on. The dense solve exists only as
    a test oracle (tests/dh_zvector_oracle.h)."""

    def test_no_dense_zvector_solver(self):
        for path in dh_sources() + [DFT / "udh_driver.cpp"]:
            source = path.read_text()
            for dense in ("JacobiSVD", "HouseholderQR", "colPivHouseholderQr", "DenseReference"):
                self.assertNotIn(dense, source, f"{path.name}: {dense}")


class StreamedTensorPolicy(unittest.TestCase):
    """The DH two-particle density and the UKS MO integrals are streamed or
    built per sector; no full four-index AO or MO tensor is stored
    (docs/DH_IMPLEMENTATION.md, docs/UDH_GRADIENT_ONE_ARCHITECTURE.md)."""

    def test_no_dense_four_index_objects(self):
        retired = ("UDHERICoefficients", "UDHFullMOIntegrals", "DHGammaStorage",
                   "eri_eightfold_symmetrize", "build_dh_eq47_nonseparable_raw_ao(",
                   "std::vector<double> nonseparable_raw_ao")
        for path in dh_sources():
            source = path.read_text()
            for token in retired:
                self.assertNotIn(token, source, f"{path.name}: {token}")

    def test_uks_path_builds_no_full_mo_transform(self):
        for path in dh_sources():
            if path.name.startswith("udh_"):
                self.assertNotIn("transform_eri(", path.read_text(), path.name)


class EnvironmentPolicy(unittest.TestCase):
    """No environment variable switches the DH gradient
    (docs/RUNTIME_ENV_OVERRIDES.md). The DFT driver reads only two debug
    variables, neither of which changes a result."""

    def test_no_environment_switch(self):
        for path in dh_sources():
            self.assertNotIn("getenv", path.read_text(), path.name)
        names = set(re.findall(r'getenv\("([A-Z0-9_]+)"\)', text("src/dft/driver.cpp")))
        self.assertLessEqual(names, {"PLANCK_DFT_GRADIENT_DEBUG", "PLANCK_DEBUG_GRID_ACC"})


class TestOnlyOptionPolicy(unittest.TestCase):
    """Validation hooks stay in the test front end (tests/udh_gradient_main.cpp):
    no production entry point or input parser exposes them."""

    def test_validation_hooks_not_in_production_front_ends(self):
        for path in ("src/dft/main.cpp", "src/mpi/main.cpp", "src/io/io.cpp"):
            self.assertNotIn("udh_gradient_validation", text(path), path)
        for path in (ROOT / "src").rglob("*.[ch]*"):
            source = path.read_text(errors="replace")
            self.assertNotIn("--fixed-xc-", source, str(path.relative_to(ROOT)))


class PerPointSigmaPolicy(unittest.TestCase):
    """|∇ρ|² is evaluated once per grid, not once per point
    (tests/dh_grid_sigma.cpp measures the cost)."""

    def test_no_per_point_gradient_squared(self):
        for path in DFT.glob("*.cpp"):
            self.assertNotRegex(path.read_text(), r"gradient_squared\s*\(\s*\)\s*\(", path.name)


# (oracle file, start of its reference function, end, tokens it must not use)
INDEPENDENT_REFERENCES = (
    ("tests/udh_pt2_stationary.cpp", "residual_oracle(const SpinOrbital", "UDHPT2StationaryScalar eval",
     ("build_udh", "dprime", "Dprime")),
    ("tests/udh_zvector.cpp", "AO jk(", "UDHKSResponseOperator response", ("apply_udh",)),
    ("tests/udh_pt2_orbital.cpp", "double scalar(", "void pair_checks(", ("build_udh",)),
    ("tests/udh_relaxed_density.cpp", "double scalar(", "void fixture(", ("symmetric_mo", "transform_udh")),
    ("tests/udh_overlap_density.cpp", "std::array<double,13> scalar(", "std::array<const Orb*,13> channels",
     ("build_udh_overlap", "apply_channels")),
    ("tests/udh_two_particle_density.cpp", "std::array<double,8> scalar(", "Integrals model(",
     ("build_udh_two_particle", "dense_non_xc", "literal_pair", "symmetric_ao")),
    ("tests/udh_xc_ii_lda.cpp", "double scalar(", "std::size_t crossings(",
     ("evaluate_lda_fxc", "build_udh_lda", "drho_channel", "partition_owner_derivatives")),
    ("tests/udh_xc_ii_gga.cpp", "double scalar(", "std::size_t crossings(",
     ("build_udh_gga", "evaluate_gga_fxc", "udh_gga_xc_ii_partials", "dg_axis_spin")),
    ("tests/udh_stationary_transfer.cpp", "V amplitude_action(", "M amplitude_matrix", ("build_udh_",)),
    ("tests/udh_stationary_transfer.cpp", "std::array<double,8> scalar(", "double total(", ("build_udh_",)),
)


class OracleIndependencePolicy(unittest.TestCase):
    """Each UDH oracle's reference is built independently of the production
    builder it checks; a reference that called the builder would agree with
    it by construction. These read test files only."""

    def test_references_do_not_call_the_checked_builder(self):
        for path, start, end, forbidden in INDEPENDENT_REFERENCES:
            with self.subTest(oracle=path, reference=start):
                source = text(path)
                self.assertIn(start, source)
                body = source.split(start, 1)[1].split(end, 1)[0]
                for token in forbidden:
                    self.assertNotIn(token, body)

    def test_delegated_dh_oracles_run(self):
        # The grid-sigma, O4, O5 and Z-vector oracles run inside
        # planck-dh-pt2-amplitude-density; dropping a call would drop its
        # check without failing the test.
        main = text("tests/dh_pt2_amplitude_density.cpp")
        for oracle in ("test_dh_grid_sigma", "test_dh_o4_contractions",
                       "test_dh_o5_backtransform", "test_dh_zvector"):
            self.assertRegex(main, r"ok &= delegated_gate\([^;]*" + oracle + r"\(\)\)", oracle)


if __name__ == "__main__":
    unittest.main()
