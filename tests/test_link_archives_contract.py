"""No executable names the same static archive twice on its link line."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, check_link_archives


PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(link_archives LANGUAGES CXX)
add_library(planck_basis STATIC basis.cpp)
add_library(planck_integrals STATIC integrals.cpp)
target_link_libraries(planck_integrals PRIVATE planck_basis)
add_executable(planck-test main.cpp)
if(MODE STREQUAL "redundant")
    # basis listed before the library that already brings it: CMake repeats it.
    target_link_libraries(planck-test planck_basis planck_integrals)
else()
    target_link_libraries(planck-test planck_integrals)
endif()
'''


class LinkArchivesContractTests(unittest.TestCase):
    def check(self, mode="valid"):
        temporary = tempfile.TemporaryDirectory(prefix="planck-link-archives-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        source.mkdir()
        (source / "basis.cpp").write_text("int basis_value() { return 1; }\n")
        (source / "integrals.cpp").write_text("int basis_value();\nint integrals_value() { return basis_value(); }\n")
        (source / "main.cpp").write_text("int integrals_value();\nint main() { return integrals_value() - 1; }\n")
        (source / "CMakeLists.txt").write_text(PROJECT)
        query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run(["cmake", "-S", str(source), "-B", str(build), f"-DMODE={mode}"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        check_link_archives(build, expected_source=source)

    def test_transitive_archive_once(self):
        self.check()

    def test_redundant_direct_link_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "planck-test: archives linked twice: .*planck_basis"):
            self.check("redundant")


if __name__ == "__main__":
    unittest.main()
