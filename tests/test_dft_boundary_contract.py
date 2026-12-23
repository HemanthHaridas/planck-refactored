"""The DFT targets must reach no CC, CASSCF/RASSCF/CI source, no generated CC kernels and no kernel generator."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, check_dft_boundary


PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(dft_boundary LANGUAGES CXX)
set(SRC "${CMAKE_CURRENT_SOURCE_DIR}/src")
# MP2 and the AO->MO transforms live in post_hf/ too, and the DFT side may use them.
add_library(planck_scf STATIC "${SRC}/scf/scf.cpp" "${SRC}/post_hf/mp2.cpp" "${SRC}/post_hf/integrals.cpp")
add_executable(planck-dft "${SRC}/dft/main.cpp")
target_link_libraries(planck-dft planck_scf)
if(NOT MODE STREQUAL "dft_only")
    add_executable(planck-udh-validation "${SRC}/dft/main.cpp")
    add_executable(planck-ri-cphf-matrix "${SRC}/dft/main.cpp")
    target_link_libraries(planck-udh-validation planck_scf)
endif()
# hartree-fock may build all of it.
add_executable(hartree-fock "${SRC}/dft/main.cpp" "${SRC}/post_hf/cc/ccsd.cpp" "${SRC}/post_hf/fci.cpp")
add_custom_target(planck_cc_generated)
add_dependencies(hartree-fock planck_cc_generated)
add_custom_target(ccgen-planck-kernels)
add_dependencies(hartree-fock ccgen-planck-kernels)

if(MODE STREQUAL "direct_cc")
    target_sources(planck-dft PRIVATE "${SRC}/post_hf/cc/ccsd.cpp")
elseif(MODE STREQUAL "casscf_via_library")
    add_library(casscf_lib STATIC "${SRC}/post_hf/casscf/casscf.cpp")
    target_link_libraries(planck_scf PUBLIC casscf_lib)
elseif(MODE STREQUAL "fci_in_test")
    target_sources(planck-udh-validation PRIVATE "${SRC}/post_hf/fci.cpp")
elseif(MODE STREQUAL "generated_cc")
    add_dependencies(planck-ri-cphf-matrix planck_cc_generated)
elseif(MODE STREQUAL "generator")
    add_dependencies(planck-dft ccgen-planck-kernels)
endif()
'''


class DFTBoundaryContractTests(unittest.TestCase):
    def check(self, mode="valid"):
        temporary = tempfile.TemporaryDirectory(prefix="planck-dft-boundary-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        for relative in ("dft/main.cpp", "scf/scf.cpp", "post_hf/mp2.cpp", "post_hf/integrals.cpp",
                         "post_hf/cc/ccsd.cpp", "post_hf/casscf/casscf.cpp", "post_hf/fci.cpp"):
            path = source / "src" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            name = path.stem
            path.write_text("int main() { return 0; }\n" if name == "main" else f"int {name}_value() {{ return 1; }}\n")
        project = PROJECT
        if mode == "no_dft":
            project = project.replace("planck-dft", "planck-dft-renamed")
        (source / "CMakeLists.txt").write_text(project)
        query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run(["cmake", "-S", str(source), "-B", str(build), f"-DMODE={mode}"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        check_dft_boundary(build, expected_source=source)

    def test_mp2_and_transforms_are_allowed_and_hartree_fock_is_not_checked(self):
        self.check()

    def test_missing_test_targets_are_skipped(self):
        self.check("dft_only")

    def test_missing_planck_dft_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing DFT target: planck-dft"):
            self.check("no_dft")

    def test_directly_compiled_cc_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "planck-dft: forbidden correlated-method source .*ccsd.cpp via planck-dft"):
            self.check("direct_cc")

    def test_casscf_through_an_intermediate_library_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "forbidden correlated-method source .*casscf.cpp via casscf_lib"):
            self.check("casscf_via_library")

    def test_fci_in_a_test_target_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "planck-udh-validation: forbidden correlated-method source .*fci.cpp"):
            self.check("fci_in_test")

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "planck-ri-cphf-matrix: forbidden correlated-method target planck_cc_generated"):
            self.check("generated_cc")

    def test_waiting_on_the_kernel_generator_is_rejected(self):
        # An order-only edge links nothing, but reruns the generator for a DFT build.
        with self.assertRaisesRegex(ValueError, "planck-dft: forbidden correlated-method target ccgen-planck-kernels"):
            self.check("generator")


if __name__ == "__main__":
    unittest.main()
