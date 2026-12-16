"""An executable compiles no src/ source of its own outside the listed ones."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, check_executable_sources


PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(executable_sources LANGUAGES CXX)
set(SRC "${CMAKE_CURRENT_SOURCE_DIR}/src")
add_library(planck_scf STATIC "${SRC}/scf/scf.cpp")
# A front end may compile the listed sources and its own tests/ sources.
add_executable(hartree-fock "${SRC}/driver.cpp" "${SRC}/post_hf/fci.cpp")
add_executable(planck-test "${CMAKE_CURRENT_SOURCE_DIR}/tests/test.cpp")
target_link_libraries(hartree-fock planck_scf)
if(MODE STREQUAL "unowned")
    target_sources(hartree-fock PRIVATE "${SRC}/post_hf/new_method.cpp")
elseif(MODE STREQUAL "library_copy")
    target_sources(planck-test PRIVATE "${SRC}/scf/scf.cpp")
endif()
'''


class ExecutableSourcesContractTests(unittest.TestCase):
    def check(self, mode="valid"):
        temporary = tempfile.TemporaryDirectory(prefix="planck-executable-sources-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        for relative in ("src/driver.cpp", "src/scf/scf.cpp", "src/post_hf/fci.cpp",
                         "src/post_hf/new_method.cpp", "tests/test.cpp"):
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            name = path.stem
            path.write_text("int main() { return 0; }\n" if name in ("driver", "test")
                            else f"int {name}_value() {{ return 1; }}\n")
        (source / "CMakeLists.txt").write_text(PROJECT)
        query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run(["cmake", "-S", str(source), "-B", str(build), f"-DMODE={mode}"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        check_executable_sources(build, expected_source=source,
                                 allowed=("src/driver.cpp", "src/post_hf/fci.cpp"))

    def test_listed_and_test_sources_are_allowed(self):
        self.check()

    def test_unlisted_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "hartree-fock: unowned implementation source .*new_method.cpp"):
            self.check("unowned")

    def test_library_source_copied_into_an_executable_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "planck-test: unowned implementation source .*scf.cpp"):
            self.check("library_copy")


if __name__ == "__main__":
    unittest.main()
