"""Exercise the real symmetry policy libraries and their evaluated boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership


MODULES = ("basis", "integral", "Rys roots", "symmetry", "symmetry integral")
CORE = ("fock_symmetrization", "integral_symmetry", "symmetry", "vibrational_symmetry")
ENGINE = ("group_operations", "hgp_symm", "mo_symmetry", "os_symm", "rys_symm")
BASIS = ("basis", "gaussian", "gbs_parser", "rifit", "spherical", "spherical_recurrence")
INTEGRALS = ("hgp", "multipole", "os", "rys", "screening", "shellpair", "rys_roots")

PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(symmetry_ownership LANGUAGES CXX)
set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(PLANCK_CONFIG_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${PLANCK_CONFIG_INCLUDE_DIR}")
add_library(planck_eigen INTERFACE)
target_compile_definitions(planck_eigen INTERFACE EIGEN_DONT_PARALLELIZE)
add_library(planck_elements STATIC element.cpp)
add_library(planck_boys_loader STATIC boys.cpp)
add_custom_target(libmsym)
add_library(planck_msym STATIC msym.cpp)
add_dependencies(planck_msym libmsym)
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
    planck_link_symmetry(${name})
    planck_link_symmetry_integrals(${name} ${policy})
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
add_executable(detect_consumer detect_main.cpp)
planck_link_symmetry(detect_consumer)

if(MODE STREQUAL "wrong_engines")
    # Without OpenMP every non-MPI basis policy is serial, so this mixes engine
    # variants alone; with OpenMP the integrals' own basis variant would differ
    # too and the basis check would fire first.
    target_link_libraries(planck_symmetry_integrals_serial PUBLIC planck_integrals_mpi)
elseif(MODE STREQUAL "missing")
    get_target_property(sources planck_symmetry_integrals_serial SOURCES)
    list(REMOVE_ITEM sources "${SRC_DIR}/symmetry/os_symm.cpp")
    set_property(TARGET planck_symmetry_integrals_serial PROPERTY SOURCES "${sources}")
elseif(MODE STREQUAL "core_openmp")
    target_link_libraries(planck_symmetry PRIVATE OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "core_xc")
    add_custom_target(libxc)
    add_dependencies(planck_symmetry libxc)
endif()
'''


class SymmetryOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-symmetry-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        for directory, names in (("basis", BASIS), ("integrals", INTEGRALS), ("symmetry", CORE + ENGINE)):
            for name in names:
                path = source / "src" / directory / (name + ".cpp")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"int {name}_value() {{ return 1; }}\n")
        # Engine-dependent symmetry calls the engines and libmsym; detection calls libmsym.
        (source / "src/symmetry/group_operations.cpp").write_text(
            "int os_value(); int msym_value();\n"
            "int group_operations_value() { return os_value() * msym_value(); }\n")
        (source / "src/symmetry/symmetry.cpp").write_text(
            "int msym_value();\nint symmetry_value() { return msym_value(); }\n")
        for name in ("boys", "element", "msym"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        used = CORE + ENGINE
        (source / "main.cpp").write_text(
            "\n".join(f"int {name}_value();" for name in used)
            + "\nint main() { return (" + " + ".join(f"{name}_value()" for name in used)
            + f") == {len(used)} ? 0 : 1; }}\n")
        (source / "detect_main.cpp").write_text(
            "int symmetry_value();\nint main() { return symmetry_value() == 1 ? 0 : 1; }\n")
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

    def check(self, mode="valid", openmp=True):
        source, build = self.configure(mode, openmp)
        check_policy_ownership(build, expected_source=source, modules=MODULES)
        return build

    def build_and_run(self, build, targets):
        result = subprocess.run(["cmake", "--build", str(build), "--parallel", "2", "--target", *targets],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for target in targets:
            subprocess.run([str(build / target)], check=True)

    def test_policies_follow_engines_and_detection_links_alone(self):
        build = self.check()
        self.build_and_run(build, ["consumer_serial", "detect_consumer"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_openmp", "consumer_mpi", "detect_consumer"])

    def test_symmetry_on_other_engine_variant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mixed integral variants"):
            self.check("wrong_engines", openmp=False)

    def test_missing_engine_dependent_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one symmetry integral owner per policy"):
            self.check("missing")

    def test_policy_on_policy_free_library_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incorrect symmetry compile policy"):
            self.check("core_openmp")

    def test_unrelated_dependency_on_detection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated symmetry dependencies"):
            self.check("core_xc")


if __name__ == "__main__":
    unittest.main()
