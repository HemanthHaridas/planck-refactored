"""Build real consumers of the dependency interfaces, including fresh headers."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_dependency_isolation, read_configured_targets


PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(dependency_fixture LANGUAGES CXX)
set(eigen_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/eigen")
set(MSYM_INSTALL_DIR "${CMAKE_BINARY_DIR}/external/libmsym/install")
set(LIBXC_INSTALL_DIR "${CMAKE_BINARY_DIR}/external/libxc/install")
foreach(package msym xc)
    if(package STREQUAL "msym")
        set(prefix "${MSYM_INSTALL_DIR}")
    else()
        set(prefix "${LIBXC_INSTALL_DIR}")
    endif()
    add_custom_command(OUTPUT "${prefix}/include/${package}_fixture.h"
        COMMAND ${CMAKE_COMMAND} -E copy
            "${CMAKE_CURRENT_SOURCE_DIR}/${package}_fixture.h" "${prefix}/include/${package}_fixture.h"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${package}_fixture.h")
    add_library(lib${package} STATIC ${package}.cpp "${prefix}/include/${package}_fixture.h")
    target_include_directories(lib${package} PRIVATE "${prefix}/include")
    set_target_properties(lib${package} PROPERTIES OUTPUT_NAME ${package}
        ARCHIVE_OUTPUT_DIRECTORY "${prefix}/lib")
endforeach()
add_library(blas_stub STATIC blas.cpp)
add_library(BLAS::BLAS ALIAS blas_stub)
add_library(dftd3 INTERFACE)
target_compile_definitions(dftd3 INTERFACE HAVE_D3)
add_library(dftd4 INTERFACE)
target_compile_definitions(dftd4 INTERFACE HAVE_D4)
include("${PLANCK_MODULE}")

add_executable(eigen_consumer eigen.cpp)
target_link_libraries(eigen_consumer PRIVATE planck_eigen)
target_compile_definitions(eigen_consumer PRIVATE EXPECT_BLAS=$<BOOL:${PLANCK_EIGEN_BLAS}>)
add_executable(external_consumer external.cpp)
target_link_libraries(external_consumer PRIVATE planck_msym planck_xc)
add_executable(dispersion_consumer dispersion.cpp)
target_link_libraries(dispersion_consumer PRIVATE planck_dispersion)
target_compile_definitions(dispersion_consumer PRIVATE
    EXPECT_D3=$<BOOL:${PLANCK_WITH_DFTD3}> EXPECT_D4=$<BOOL:${PLANCK_WITH_DFTD4}>)
add_executable(unrelated unrelated.cpp)
if(MODE STREQUAL "transitive_leak")
    add_library(adapter INTERFACE)
    target_link_libraries(adapter INTERFACE planck_msym)
    target_link_libraries(unrelated PRIVATE adapter)
elseif(MODE STREQUAL "global_leak")
    link_libraries(planck_eigen)
endif()
planck_check_dependency_scope()
'''

FILES = {
    "eigen/Eigen/Core": "int blas_value();\n",
    "blas.cpp": "int blas_value() { return 7; }\n",
    "msym_fixture.h": "int msym_value();\n",
    "xc_fixture.h": "int xc_value();\n",
    "msym.cpp": '#include <msym_fixture.h>\nint msym_value() { return 2; }\n',
    "xc.cpp": '#include <xc_fixture.h>\nint xc_value() { return 3; }\n',
    "external.cpp": '#include <msym_fixture.h>\n#include <xc_fixture.h>\n'
                    'int main() { return msym_value() + xc_value() == 5 ? 0 : 1; }\n',
    "eigen.cpp": r'''
#include <Eigen/Core>
#ifndef EIGEN_DONT_PARALLELIZE
#error Eigen must not create a nested thread pool
#endif
#if EXPECT_BLAS
#ifndef EIGEN_USE_BLAS
#error BLAS policy was lost
#endif
int main() { return blas_value() == 7 ? 0 : 1; }
#else
#ifdef EIGEN_USE_BLAS
#error Pure Eigen unexpectedly acquired BLAS
#endif
int main() { return 0; }
#endif
''',
    "dispersion.cpp": r'''
#if EXPECT_D3 != defined(HAVE_D3) || EXPECT_D4 != defined(HAVE_D4)
#error Dispersion feature dependencies do not match the configuration
#endif
int main() { return 0; }
''',
    "unrelated.cpp": r'''
#if defined(EIGEN_USE_BLAS) || defined(EIGEN_DONT_PARALLELIZE) || defined(HAVE_D3) || defined(HAVE_D4)
#error Unrelated target inherited scientific usage requirements
#endif
int main() { return 0; }
''',
}


class TargetDependencyTests(unittest.TestCase):
    def configure(self, *, blas=True, d3=True, d4=True, mode="valid", succeeds=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-dependencies-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        for name, text in {**FILES, "CMakeLists.txt": PROJECT}.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run([
            "cmake", "-S", str(source), "-B", str(build),
            f"-DPLANCK_MODULE={ROOT / 'cmake/PlanckTargetDependencies.cmake'}",
            f"-DPLANCK_EIGEN_BLAS={'ON' if blas else 'OFF'}",
            f"-DPLANCK_WITH_DFTD3={'ON' if d3 else 'OFF'}",
            f"-DPLANCK_WITH_DFTD4={'ON' if d4 else 'OFF'}", f"-DMODE={mode}"],
            capture_output=True, text=True)
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return source, build, result.stdout + result.stderr

    def build_and_run(self, build, *names):
        result = subprocess.run(["cmake", "--build", str(build), "--parallel", "2", "--target", *names],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for name in names:
            result = subprocess.run([str(build / name)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_eigen_blas_policy_and_unrelated_target_isolation(self):
        source, build, _ = self.configure()
        self.build_and_run(build, "eigen_consumer", "unrelated")
        check_dependency_isolation(build, expected_source=source, isolated_targets=("unrelated",))

    def test_pure_eigen_has_no_blas_dependency(self):
        source, build, _ = self.configure(blas=False)
        self.build_and_run(build, "eigen_consumer", "unrelated")
        _, targets = read_configured_targets(build, expected_source=source)
        consumer = next(t for t in targets.values() if t["name"] == "eigen_consumer")
        self.assertFalse(consumer.get("dependencies"))

    def test_imported_targets_order_fresh_headers_and_archives(self):
        _, build, _ = self.configure()
        self.assertFalse((build / "external/libmsym/install/include/msym_fixture.h").exists())
        self.assertFalse((build / "external/libxc/install/include/xc_fixture.h").exists())
        self.build_and_run(build, "external_consumer")

    def test_dispersion_dependencies_follow_enabled_features(self):
        for d3, d4 in ((False, False), (True, False), (True, True)):
            with self.subTest(d3=d3, d4=d4):
                _, build, _ = self.configure(d3=d3, d4=d4)
                self.build_and_run(build, "dispersion_consumer", "unrelated")

    def test_directory_wide_links_are_rejected(self):
        _, _, output = self.configure(mode="global_leak", succeeds=False)
        self.assertIn("Directory-wide link dependencies are forbidden", output)

    def test_transitive_scientific_dependencies_on_small_targets_are_rejected(self):
        source, build, _ = self.configure(mode="transitive_leak")
        with self.assertRaisesRegex(ValueError, "unrelated scientific dependency libmsym"):
            check_dependency_isolation(build, expected_source=source, isolated_targets=("unrelated",))


if __name__ == "__main__":
    unittest.main()
