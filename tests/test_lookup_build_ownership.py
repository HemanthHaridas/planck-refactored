"""Guard source ownership and compile isolation using real CMake metadata."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, check_lookup_ownership


PROJECT = """
cmake_minimum_required(VERSION 3.24)
project(lookup_ownership LANGUAGES CXX)
set(element_source src/lookup/elements.cpp)
if(MODE STREQUAL "missing")
    set(element_source unrelated.cpp)
endif()
add_library(planck_elements STATIC ${element_source})
add_library(planck_boys_loader STATIC src/lookup/loader/license.cpp)
if(MODE STREQUAL "duplicate")
    add_library(another_owner STATIC src/lookup/elements.cpp)
elseif(MODE STREQUAL "variant")
    target_compile_definitions(planck_boys_loader PRIVATE USE_MPI)
elseif(MODE STREQUAL "threaded")
    target_compile_options(planck_boys_loader PRIVATE -fopenmp)
elseif(MODE STREQUAL "eigen")
    target_compile_definitions(planck_boys_loader PRIVATE EIGEN_DONT_PARALLELIZE)
endif()
"""


class LookupOwnershipTests(unittest.TestCase):
    def check_project(self, mode):
        with tempfile.TemporaryDirectory(prefix="planck-lookup-ownership-") as directory:
            source = Path(directory) / "source with spaces"
            build = Path(directory) / "build"
            for name in ("src/lookup/elements.cpp", "src/lookup/loader/license.cpp", "unrelated.cpp"):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("// Ownership fixture; compilation is covered by native gates.\n")
            (source / "CMakeLists.txt").write_text(PROJECT)
            query = build / ".cmake/api/v1/query" / CLIENT / "codemodel-v2"
            query.parent.mkdir(parents=True)
            query.touch()
            result = subprocess.run(["cmake", "-S", str(source), "-B", str(build), f"-DMODE={mode}"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            check_lookup_ownership(build, expected_source=source)

    def test_separate_static_owners_pass(self):
        self.check_project("valid")

    def test_duplicate_compilation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sole owner"):
            self.check_project("duplicate")

    def test_omitted_implementation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sole owner"):
            self.check_project("missing")

    def test_scientific_variants_cannot_enter_shared_lookup_objects(self):
        for mode in ("variant", "threaded", "eigen"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "scientific compile variants"):
                self.check_project(mode)


if __name__ == "__main__":
    unittest.main()
