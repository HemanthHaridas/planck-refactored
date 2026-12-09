"""Exercise the real basis module and evaluated ownership/variant boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_basis_ownership


PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(basis_ownership LANGUAGES CXX)
set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(PLANCK_CONFIG_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${PLANCK_CONFIG_INCLUDE_DIR}")
add_library(planck_eigen INTERFACE)
target_compile_definitions(planck_eigen INTERFACE EIGEN_DONT_PARALLELIZE)
add_library(planck_elements STATIC element.cpp)
if(USE_OPENMP)
    # Metadata fixtures use a compiler OpenMP flag without requiring the host's
    # OpenMP package. Real OpenMP compilation is covered by the native gates.
    set(OpenMP_CXX_FOUND TRUE)
    add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED)
    target_compile_options(OpenMP::OpenMP_CXX INTERFACE ${OPENMP_FLAG})
endif()
include("${BASIS_MODULE}")
foreach(policy serial openmp openmp_runtime)
    add_executable(consumer_${policy} main.cpp)
    planck_link_basis(consumer_${policy} ${policy})
    if(USE_OPENMP AND NOT policy STREQUAL "serial")
        target_link_libraries(consumer_${policy} OpenMP::OpenMP_CXX)
        if(policy STREQUAL "openmp")
            target_compile_definitions(consumer_${policy} PRIVATE USE_OPENMP)
        endif()
    endif()
endforeach()
if(MODE STREQUAL "missing")
    get_target_property(sources planck_basis_serial SOURCES)
    list(REMOVE_ITEM sources "${SRC_DIR}/basis/gaussian.cpp")
    set_property(TARGET planck_basis_serial PROPERTY SOURCES "${sources}")
elseif(MODE STREQUAL "duplicate")
    target_sources(consumer_serial PRIVATE src/basis/basis.cpp)
elseif(MODE STREQUAL "wrong_consumer")
    target_compile_definitions(consumer_openmp_runtime PRIVATE USE_OPENMP)
elseif(MODE STREQUAL "wrong_library")
    target_compile_definitions(planck_basis_openmp_runtime PRIVATE USE_OPENMP)
elseif(MODE STREQUAL "mixed")
    add_library(adapter INTERFACE)
    target_link_libraries(adapter INTERFACE planck_basis_openmp)
    target_link_libraries(consumer_serial adapter)
elseif(MODE STREQUAL "macro_leak")
    target_compile_definitions(planck_basis_serial PRIVATE USE_MPI)
elseif(MODE STREQUAL "dependency_leak")
    add_library(libmsym STATIC unrelated.cpp)
    add_library(adapter INTERFACE)
    target_link_libraries(adapter INTERFACE libmsym)
    target_link_libraries(planck_basis_serial PRIVATE adapter)
endif()
'''


class BasisOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True, openmp_flag="-fopenmp"):
        temporary = tempfile.TemporaryDirectory(prefix="planck-basis-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        names = ("basis", "gaussian", "gbs_parser", "rifit", "spherical", "spherical_recurrence")
        for name in names:
            path = source / "src/basis" / (name + ".cpp")
            path.parent.mkdir(parents=True, exist_ok=True)
            text = f"int {name}_value() {{ return 1; }}\n"
            if name == "basis":
                text = "int element_value();\nint basis_value() { return element_value(); }\n"
            path.write_text(text)
        (source / "element.cpp").write_text("int element_value() { return 1; }\n")
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        (source / "main.cpp").write_text(
            "\n".join(f"int {name}_value();" for name in names)
            + "\nint main() { return (" + " + ".join(f"{name}_value()" for name in names) + ") == 6 ? 0 : 1; }\n")
        (source / "CMakeLists.txt").write_text(PROJECT)
        query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run([
            "cmake", "-S", str(source), "-B", str(build),
            f"-DBASIS_MODULE={ROOT / 'cmake/PlanckPolicyLibraries.cmake'}",
            f"-DUSE_OPENMP={'ON' if openmp else 'OFF'}", f"-DMODE={mode}",
            f"-DOPENMP_FLAG={openmp_flag}"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return source, build

    def check(self, mode="valid", openmp=True):
        source, build = self.configure(mode, openmp)
        check_basis_ownership(build, expected_source=source)
        return build

    def test_three_explicit_policies_and_serial_link_requirements(self):
        build = self.check()
        result = subprocess.run(["cmake", "--build", str(build), "--target", "consumer_serial", "--parallel", "2"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        subprocess.run([str(build / "consumer_serial")], check=True)

    def test_openmp_disabled_collapses_all_consumers_to_serial(self):
        build = self.check(openmp=False)
        result = subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for policy in ("serial", "openmp", "openmp_runtime"):
            subprocess.run([str(build / ("consumer_" + policy))], check=True)

    def test_cmake_compiler_openmp_flag_spellings(self):
        for flag in ("-fopenmp=libomp", "-openmp", "-openmp:llvm", "/openmp",
                     "-qopenmp", "-fiopenmp", "-Qopenmp", "-Qiopenmp"):
            with self.subTest(flag=flag):
                source, build = self.configure(openmp_flag=flag)
                check_basis_ownership(build, expected_source=source)

    def test_missing_basis_implementation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one basis owner per policy"):
            self.check("missing")

    def test_duplicate_executable_owned_implementation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one basis owner per policy"):
            self.check("duplicate")

    def test_wrong_consumer_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible basis library"):
            self.check("wrong_consumer")

    def test_wrong_library_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incorrect basis compile policy"):
            self.check("wrong_library")

    def test_transitive_mixed_variants_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "mixed basis variants"):
            self.check("mixed")

    def test_unrelated_compile_definitions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible basis compile definitions"):
            self.check("macro_leak")

    def test_transitive_scientific_dependencies_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated basis dependencies"):
            self.check("dependency_leak")


if __name__ == "__main__":
    unittest.main()
