"""Exercise the real io library and its evaluated boundary."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership


MODULES = ("io",)
IO = ("checkpoint", "fcidump", "io")

PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(io_ownership LANGUAGES CXX)
set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(PLANCK_CONFIG_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${PLANCK_CONFIG_INCLUDE_DIR}")
add_library(planck_eigen INTERFACE)
target_compile_definitions(planck_eigen INTERFACE EIGEN_DONT_PARALLELIZE)
add_library(planck_elements STATIC element.cpp)
add_library(planck_boys_loader STATIC boys.cpp)
add_library(MPI::MPI_CXX INTERFACE IMPORTED)
if(USE_OPENMP)
    # Metadata fixtures use a compiler OpenMP flag without requiring the host's
    # OpenMP package. Real OpenMP compilation is covered by the native gates.
    set(OpenMP_CXX_FOUND TRUE)
    add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED)
    target_compile_options(OpenMP::OpenMP_CXX INTERFACE -fopenmp)
endif()
include("${POLICY_MODULE}")

# io is policy-free: consumers of every policy link the same library.
function(consumer name policy)
    add_executable(${name} main.cpp)
    planck_link_io(${name})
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

if(MODE STREQUAL "missing")
    get_target_property(sources planck_io SOURCES)
    list(REMOVE_ITEM sources "${SRC_DIR}/io/fcidump.cpp")
    set_property(TARGET planck_io PROPERTY SOURCES "${sources}")
elseif(MODE STREQUAL "executable_copy")
    # A front end compiling io.cpp itself, as every consumer did before 2d.
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/io/io.cpp")
elseif(MODE STREQUAL "openmp")
    target_link_libraries(planck_io PRIVATE OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "libxc")
    add_custom_target(libxc)
    add_dependencies(planck_io libxc)
endif()
'''


class IOOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-io-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        for name in IO:
            path = source / "src/io" / (name + ".cpp")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"int {name}_value() {{ return 1; }}\n")
        # The parser reads element data.
        (source / "src/io/io.cpp").write_text("int element_value();\nint io_value() { return element_value(); }\n")
        for name in ("boys", "element"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "main.cpp").write_text(
            "\n".join(f"int {name}_value();" for name in IO)
            + "\nint main() { return (" + " + ".join(f"{name}_value()" for name in IO)
            + f") == {len(IO)} ? 0 : 1; }}\n")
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

    def test_every_policy_links_one_copy(self):
        build = self.check()
        self.build_and_run(build, ["consumer_serial"])

    def test_openmp_disabled_still_links_one_copy(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_mpi"])

    def test_missing_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected one io owner per policy"):
            self.check("missing")

    def test_executable_copy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected one io owner per policy"):
            self.check("executable_copy")

    def test_policy_on_policy_free_library_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incorrect io compile policy"):
            self.check("openmp")

    def test_libxc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated io dependencies"):
            self.check("libxc")


if __name__ == "__main__":
    unittest.main()
