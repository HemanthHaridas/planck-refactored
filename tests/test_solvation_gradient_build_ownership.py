"""Exercise the real solvation and gradient-primitive policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership


MODULES = ("basis", "integral", "ECP", "Rys roots", "RI ERI", "solvation", "gradient")
BASIS = ("basis", "gaussian", "gbs_parser", "rifit", "spherical", "spherical_recurrence")
INTEGRALS = ("hgp", "multipole", "os", "rys", "screening", "shellpair", "rys_roots")

PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(solvation_gradient_ownership LANGUAGES CXX)
set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(PLANCK_CONFIG_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${PLANCK_CONFIG_INCLUDE_DIR}")
add_library(planck_eigen INTERFACE)
target_compile_definitions(planck_eigen INTERFACE EIGEN_DONT_PARALLELIZE)
add_library(planck_elements STATIC element.cpp)
add_library(planck_boys_loader STATIC boys.cpp)
add_library(ecpint STATIC ecpint.cpp)
add_library(MPI::MPI_CXX INTERFACE IMPORTED)
if(USE_OPENMP)
    # Metadata fixtures use a compiler OpenMP flag without requiring the host's
    # OpenMP package. Real OpenMP compilation is covered by the native gates.
    set(OpenMP_CXX_FOUND TRUE)
    add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED)
    target_compile_options(OpenMP::OpenMP_CXX INTERFACE -fopenmp)
endif()
include("${POLICY_MODULE}")

function(consumer name policy)
    add_executable(${name} main.cpp)
    planck_link_basis(${name} ${policy})
    planck_link_integrals(${name} ${policy})
    planck_link_ecp(${name} ${policy})
    planck_link_ri_eri(${name} ${policy})
    planck_link_solvation(${name} ${policy})
    planck_link_gradient(${name} ${policy})
    if(policy STREQUAL "mpi")
        target_compile_definitions(${name} PRIVATE USE_MPI)
    endif()
    if(USE_OPENMP AND NOT policy STREQUAL "serial")
        target_link_libraries(${name} OpenMP::OpenMP_CXX)
        if(NOT policy STREQUAL "openmp_runtime")
            target_compile_definitions(${name} PRIVATE USE_OPENMP)
        endif()
    endif()
endfunction()
foreach(policy serial openmp openmp_runtime mpi)
    consumer(consumer_${policy} ${policy})
endforeach()

if(MODE STREQUAL "pcm_copied")
    target_sources(consumer_serial PRIVATE "${SRC_DIR}/solvation/pcm.cpp")
elseif(MODE STREQUAL "gradient_copied")
    target_sources(consumer_serial PRIVATE "${SRC_DIR}/gradient/gradient.cpp")
elseif(MODE STREQUAL "mpi_on_openmp")
    add_executable(mpi_on_openmp main.cpp)
    planck_link_gradient(mpi_on_openmp openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "wrong_solvation")
    # Without OpenMP the non-MPI basis and ECP are serial on both sides, so this
    # mixes solvation variants (and engines through them) alone.
    target_link_libraries(planck_gradient_serial PUBLIC planck_solvation_mpi)
elseif(MODE STREQUAL "pcm_on_ecpint")
    add_library(libecpint_ep STATIC unrelated.cpp)
    target_link_libraries(planck_solvation_serial PRIVATE libecpint_ep)
elseif(MODE STREQUAL "generated_cc")
    add_custom_target(planck_cc_generated)
    add_dependencies(planck_gradient_serial planck_cc_generated)
endif()
'''


class SolvationGradientOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-solvation-gradient-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        for directory, names in (("basis", BASIS), ("integrals", INTEGRALS)):
            for name in names:
                path = source / "src" / directory / (name + ".cpp")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "src/integrals/ecp.cpp").write_text(
            "int ecpint_value(); int element_value();\n"
            "int ecp_value() { return ecpint_value() * element_value(); }\n")
        (source / "src/post_hf/ri").mkdir(parents=True)
        (source / "src/post_hf/ri/ri_eri.cpp").write_text(
            "int rifit_value(); int boys_value();\n"
            "int ri_eri_value() { return rifit_value() * boys_value(); }\n")
        # PCM calls the engines, basis and the element data.
        (source / "src/solvation").mkdir(parents=True)
        (source / "src/solvation/pcm.cpp").write_text(
            "int os_value(); int spherical_value(); int element_value();\n"
            "int pcm_value() { return os_value() * spherical_value() * element_value(); }\n")
        # The gradient calls PCM, the engines, RI, ECP, Rys roots and the Boys loader.
        (source / "src/gradient").mkdir(parents=True)
        (source / "src/gradient/gradient.cpp").write_text(
            "int pcm_value(); int os_value(); int ri_eri_value(); int ecp_value();\n"
            "int rys_roots_value(); int boys_value();\n"
            "int gradient_value() { return pcm_value() * os_value() * ri_eri_value()"
            " * ecp_value() * rys_roots_value() * boys_value(); }\n")
        for name in ("boys", "ecpint", "element"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        (source / "main.cpp").write_text(
            "int gradient_value();\nint main() { return gradient_value() == 1 ? 0 : 1; }\n")
        (source / "CMakeLists.txt").write_text(PROJECT)
        query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run([
            "cmake", "-S", str(source), "-B", str(build),
            f"-DPOLICY_MODULE={ROOT / 'cmake/PlanckPolicyLibraries.cmake'}",
            f"-DUSE_OPENMP={'ON' if openmp else 'OFF'}", f"-DMODE={mode}"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return source, build

    def check(self, mode="valid", openmp=True, modules=MODULES):
        source, build = self.configure(mode, openmp)
        check_policy_ownership(build, expected_source=source, modules=modules)
        return build

    def build_and_run(self, build, targets):
        result = subprocess.run(["cmake", "--build", str(build), "--parallel", "2", "--target", *targets],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for target in targets:
            subprocess.run([str(build / target)], check=True)

    def test_policies_follow_the_engines(self):
        build = self.check()
        self.build_and_run(build, ["consumer_serial"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_openmp", "consumer_mpi"])

    def test_executable_owned_pcm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one solvation owner per policy"):
            self.check("pcm_copied")

    def test_executable_owned_gradient_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one gradient owner per policy"):
            self.check("gradient_copied")

    def test_mpi_consumer_on_openmp_gradient_is_rejected(self):
        # Checked alone: the gradient module's own policy rule, not an earlier one.
        with self.assertRaisesRegex(ValueError, "incompatible gradient library"):
            self.check("mpi_on_openmp", modules=("gradient",))

    def test_gradient_on_other_solvation_variant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mixed solvation variants"):
            self.check("wrong_solvation", openmp=False, modules=("solvation", "gradient"))

    def test_solvation_on_libecpint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated solvation dependencies"):
            self.check("pcm_on_ecpint")

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated gradient dependencies"):
            self.check("generated_cc")


if __name__ == "__main__":
    unittest.main()
