#!/usr/bin/env python3
"""Explicit CI subsets that need no Planck license; skips are not coverage."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

# Deliberate selections, not discovery of every test_*.py: the latter includes
# licensed executable tests, long rank-4 work, and historical expected failures.
PYTHON_TESTS = (
    "test_unlicensed_ci_runner",
    "test_build_contracts",
    "test_lookup_build_ownership",
    "test_basis_build_ownership",
    "test_integral_build_ownership",
    "test_symmetry_build_ownership",
    "test_ri_eri_build_ownership",
    "test_transforms_build_ownership",
    "test_scf_build_ownership",
    "test_population_build_ownership",
    "test_mp2_build_ownership",
    "test_dft_build_ownership",
    "test_cc_build_ownership",
    "test_opt_freq_build_ownership",
    "test_dft_boundary_contract",
    "test_executable_sources_contract",
    "test_solvation_gradient_build_ownership",
    "test_io_build_ownership",
    "test_target_dependencies",
    "test_dh_o4_contractions",
    "test_udh_stationary_transfer_contract",
    "ccgen.tests.test_supported_configuration",
    "ccgen.tests.test_dressing_flag",
    "test_regression_metrics",
    "test_udh_molecular_audit",
    "test_dh_workflow_audit",
    "test_dh_grid_sigma_hoist",
    "test_dh_o3_zvector",
    "test_dh_o5_backtransform",
    "test_udh_u0_fixtures",
    "test_udh_pt2_stationary_contract",
    "test_udh_ks_response_contract",
    "test_udh_pt2_orbital_contract",
    "test_udh_zvector_contract",
    "test_udh_relaxed_density_contract",
    "test_udh_overlap_density_contract",
    "test_udh_two_particle_density_contract",
    "test_udh_xc_ii_lda_contract",
    "test_udh_xc_ii_gga_contract",
    "ccgen.tests.test_canon_sign_bug",
    "ccgen.tests.test_canonical_fock",
    "ccgen.tests.test_eri_symmetry_tables",
    "ccgen.tests.test_optimizations.BackendIRExtTests",
    "ccgen.tests.test_optimizations.MemoryLayoutTests",
    "ccgen.tests.test_optimizations.BLASEmissionTests",
    "ccgen.tests.test_diagram.WellformednessTests",
    "ccgen.tests.test_diagram.CanonicalFormTests",
    "ccgen.tests.test_diagram.DiagramWeightOracleTests",
    "ccgen.tests.test_regressions.RelabelingTests",
    "ccgen.tests.test_regressions.EquationRegressionTests.test_diagram_engine_matches_wick_residual",
    "ccgen.tests.test_regressions.EquationRegressionTests.test_diagram_engine_emits_equivalent_kernels",
)
COMPILE_TESTS = (
    "ccgen.tests.test_ucc_loop_bounds.UccLoopBoundsAreSpinResolvedTests",
    "ccgen.tests.test_ucc_loop_bounds.UccPreambleAndShapeTests",
    "ccgen.tests.test_ucc_loop_bounds.UccChunkedKernelTests",
    "ccgen.tests.test_ucc_loop_bounds.RccEmitIsUnchangedTests",
    "ccgen.tests.test_ucc_loop_bounds.UccTranslationUnitCompilesTests.test_rank2_ucc_tu_compiles",
    "ccgen.tests.test_ucc_loop_bounds.UccTranslationUnitCompilesTests.test_rank3_ucc_tu_compiles",
)
EXTENDED_TESTS = (
    "ccgen.tests.test_ucc_loop_bounds.UccTranslationUnitCompilesTests.test_spin_adapted_tu_still_compiles",
    "ccgen.tests.test_regressions.EquationRegressionTests.test_ccsd_singles_linear_seed_matches_pyscf",
    "ccgen.tests.test_regressions.EquationRegressionTests.test_ccsd_doubles_linear_seed_matches_pyscf",
)
GROUPS = {"python": PYTHON_TESTS, "compiler": COMPILE_TESTS, "extended": EXTENDED_TESTS}

# Build and run the same exact set, rather than a regex that could silently
# match nothing or select an unbuilt/new licensed test. Rys uses its own
# quadrature path; its box-invariance test does not initialize the Boys loader.
NATIVE_TESTS = (
    "planck-resource-paths",
    "planck-dependency-sources",
    "planck-cc-tensor-validation",
    "planck-cc-tensor-index",
    "planck-cc-gemm-contract",
    "planck-cc-arbitrary-solver",
    "planck-cc-ucc-denominator",
    "planck-diis-conditioning",
    "planck-semicanonical-rohf",
    "planck-fciqmc-walkers",
    "planck-fciqmc-accumulator",
    "planck-rys-roots",
    "planck-rys-box-invariance",
)


def require_dependencies(group: str) -> None:
    for module in {"python": ("numpy", "opt_einsum"),
                   "compiler": (), "extended": ("numpy", "pyscf")}[group]:
        try:
            importlib.import_module(module)
        except ImportError as exc:
            raise RuntimeError(f"{group} requires {module}; install the documented dependencies") from exc
    if group in ("compiler", "extended"):
        cxx = os.environ.get("CXX", "")
        if not cxx or not shutil.which(cxx):
            raise RuntimeError("set CXX to a C++23 compiler executable (not a command with flags)")
        eigen = os.environ.get("EIGEN_INCLUDE_DIR", "")
        if not eigen or not (Path(eigen) / "Eigen/Core").is_file():
            raise RuntimeError("set EIGEN_INCLUDE_DIR to the directory containing Eigen/Core")


def run_python_suite(suite: unittest.TestSuite, stream=None) -> int:
    if suite.countTestCases() == 0:
        raise RuntimeError("selected Python suite is empty")
    result = unittest.TextTestRunner(verbosity=2, stream=stream).run(suite)
    if result.skipped or result.expectedFailures:
        print("Required CI subset contains skipped or expected-failure tests; refusing a green result.",
              file=stream or sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


def check_native_report(path: Path, expected=NATIVE_TESTS) -> None:
    cases = ET.parse(path).getroot().findall(".//testcase")
    names = [case.get("name") for case in cases]
    if len(names) != len(expected) or set(names) != set(expected):
        raise RuntimeError("CTest report does not contain exactly the selected native tests")
    for case in cases:
        if (case.get("status", "run") != "run" or
                any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))):
            raise RuntimeError(f"native test did not pass: {case.get('name')}")


def run_native(build_dir: Path, jobs: int) -> int:
    build_dir = build_dir.resolve()
    subprocess.run([sys.executable, str(ROOT / "tests/check_build_contracts.py"),
                    "--build-dir", str(build_dir), "--config", "Release",
                    "--configured-only"], check=True)
    regex = "^(" + "|".join(re.escape(name) for name in NATIVE_TESTS) + ")$"
    ctest = ["ctest", "--test-dir", str(build_dir), "-C", "Release", "-R", regex]
    listing = subprocess.run([*ctest, "--show-only=json-v1"], check=True,
                             text=True, capture_output=True)
    names = [test["name"] for test in json.loads(listing.stdout)["tests"]]
    if len(names) != len(NATIVE_TESTS) or set(names) != set(NATIVE_TESTS):
        raise RuntimeError("configured build is missing one or more selected native tests")
    subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release",
                    "--parallel", str(jobs), "--target", *NATIVE_TESTS], check=True)
    report = build_dir / "unlicensed-tests.xml"
    report.unlink(missing_ok=True)
    subprocess.run([*ctest, "--output-on-failure", "--no-tests=error", "--output-junit", str(report)],
                   check=True)
    check_native_report(report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=(*GROUPS, "native"))
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-unlicensed")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--list", action="store_true", help="print selected test names without running")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.list:
        print("\n".join(NATIVE_TESTS if args.group == "native" else GROUPS[args.group]))
        return 0
    try:
        if args.group == "native":
            return run_native(args.build_dir, args.jobs)
        require_dependencies(args.group)
        suite = unittest.defaultTestLoader.loadTestsFromNames(GROUPS[args.group])
        return run_python_suite(suite)
    except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError, ET.ParseError) as exc:
        print(f"Unlicensed CI check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
