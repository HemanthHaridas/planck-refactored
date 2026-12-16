"""Exercise the real integral/ECP/Rys-roots policy libraries and their evaluated boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership


MODULES = ("integral", "ECP", "Rys roots")
ENGINES = ("hgp", "multipole", "os", "rys", "screening", "shellpair")
BASIS = ("basis", "gaussian", "gbs_parser", "rifit", "spherical", "spherical_recurrence")

PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(integral_ownership LANGUAGES CXX)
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
    planck_link_integrals(${name} ${policy})
    planck_link_ecp(${name} ${policy})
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
add_executable(rys_consumer rys_main.cpp)
planck_link_rys_roots(rys_consumer)
if(TARGET planck_ecp_mpi)
    message(FATAL_ERROR "ECP ignores USE_MPI and must serve MPI consumers from openmp")
endif()

if(MODE STREQUAL "mpi_on_openmp")
    add_executable(consumer_bad main.cpp)
    planck_link_integrals(consumer_bad openmp)
    target_compile_definitions(consumer_bad PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(consumer_bad OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "missing")
    get_target_property(sources planck_integrals_serial SOURCES)
    list(REMOVE_ITEM sources "${SRC_DIR}/integrals/screening.cpp")
    set_property(TARGET planck_integrals_serial PROPERTY SOURCES "${sources}")
elseif(MODE STREQUAL "rys_duplicate")
    target_sources(consumer_serial PRIVATE src/integrals/rys_roots.cpp)
elseif(MODE STREQUAL "ecp_mpi_macro")
    target_compile_definitions(planck_ecp_openmp PRIVATE USE_MPI)
elseif(MODE STREQUAL "ecp_on_engines")
    add_library(libecpint_ep STATIC unrelated.cpp)
    target_link_libraries(planck_integrals_serial PRIVATE libecpint_ep)
endif()
'''


class IntegralOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-integral-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        names = (*ENGINES, "ecp", "rys_roots")
        for name in names:
            path = source / "src/integrals" / (name + ".cpp")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"int {name}_value() {{ return 1; }}\n")
        # The integrals library links the basis library of its policy.
        for name in BASIS:
            path = source / "src/basis" / (name + ".cpp")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"int {name}_value() {{ return 1; }}\n")
        # Multipole lifts spherical densities through basis.
        (source / "src/integrals/multipole.cpp").write_text(
            "int spherical_value();\nint multipole_value() { return spherical_value(); }\n")
        # Engines need Boys and Rys roots; ECP needs libecpint and elements.
        (source / "src/integrals/os.cpp").write_text(
            "int boys_value(); int rys_roots_value();\n"
            "int os_value() { return boys_value() * rys_roots_value(); }\n")
        (source / "src/integrals/ecp.cpp").write_text(
            "int ecpint_value(); int element_value();\n"
            "int ecp_value() { return ecpint_value() * element_value(); }\n")
        for name in ("boys", "ecpint", "element"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        used = (*ENGINES, "ecp")
        (source / "main.cpp").write_text(
            "\n".join(f"int {name}_value();" for name in used)
            + "\nint main() { return (" + " + ".join(f"{name}_value()" for name in used)
            + f") == {len(used)} ? 0 : 1; }}\n")
        (source / "rys_main.cpp").write_text(
            "int rys_roots_value();\nint main() { return rys_roots_value() == 1 ? 0 : 1; }\n")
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

    def test_four_engine_policies_and_serial_link_requirements(self):
        build = self.check()
        self.build_and_run(build, ["consumer_serial", "rys_consumer"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_openmp", "consumer_mpi", "rys_consumer"])

    def test_mpi_consumer_on_openmp_engines_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible integral library"):
            self.check("mpi_on_openmp")

    def test_missing_engine_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one integral owner per policy"):
            self.check("missing")

    def test_duplicate_rys_roots_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one Rys roots owner per policy"):
            self.check("rys_duplicate")

    def test_mpi_definition_on_ecp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible ECP compile definitions"):
            self.check("ecp_mpi_macro")

    def test_ecp_dependency_on_engines_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated integral dependencies"):
            self.check("ecp_on_engines")


if __name__ == "__main__":
    unittest.main()
