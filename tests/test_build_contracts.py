"""Exercise build-boundary checks against actual CMake projects and link failures."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, check_contracts


PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(contract_fixture LANGUAGES CXX)
enable_testing()
add_executable(other other.cpp)
if(NOT MODE STREQUAL "missing_target")
    # Deliberately use helpers/target_sources rather than an add_executable list.
    function(add_oracle name)
        add_executable(${name})
        target_sources(
            ${name}
            PRIVATE main.cpp
        )
    endfunction()
    add_oracle(oracle)
    if(SHAPE STREQUAL "direct")
        target_sources(oracle PRIVATE original.cpp)
    else()
        add_library(kernel ${SHAPE})
        target_sources(kernel PRIVATE extracted/renamed.cpp)
        add_library(adapter STATIC extracted/adapter.cpp)
        target_link_libraries(adapter PUBLIC kernel)
        if(NOT MODE STREQUAL "missing_link")
            target_link_libraries(oracle PRIVATE adapter)
        endif()
    endif()
    if(MODE STREQUAL "driver_direct")
        target_sources(oracle PRIVATE src/dft/driver.cpp)
    elseif(MODE STREQUAL "driver_transitive")
        add_library(workflow STATIC src/dft/driver.cpp)
        target_link_libraries(kernel PUBLIC workflow)
    endif()
endif()
if(NOT MODE STREQUAL "missing_test")
    if(MODE STREQUAL "wrong_test" OR MODE STREQUAL "missing_target")
        add_test(NAME oracle COMMAND other)
    else()
        add_test(NAME oracle COMMAND oracle)
    endif()
    if(MODE STREQUAL "disabled")
        set_tests_properties(oracle PROPERTIES DISABLED TRUE)
    endif()
endif()
'''


class BuildContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="planck-build-contract-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source with spaces"
        self.source.mkdir()
        files = {
            "CMakeLists.txt": PROJECT,
            "main.cpp": "int calculate(); int main() { return calculate() == 7 ? 0 : 1; }\n",
            "original.cpp": "int calculate() { return 7; }\n",
            "extracted/renamed.cpp": "int renamed_primitive() { return 7; }\n",
            "extracted/adapter.cpp": "int renamed_primitive(); int calculate() { return renamed_primitive(); }\n",
            "other.cpp": "int main() { return 0; }\n",
            "src/dft/driver.cpp": "void unrelated_workflow_driver() {}\n",
        }
        for name, content in files.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    def configure(self, mode="valid", shape="direct", shared_query=False):
        build = self.root / f"build {mode} {shape}"
        query = build / ".cmake/api/v1/query"
        if not shared_query:
            query /= CLIENT
        query /= "codemodel-v2"
        query.parent.mkdir(parents=True)
        query.touch()
        result = subprocess.run(
            ["cmake", "-S", str(self.source), "-B", str(build),
             "-DCMAKE_BUILD_TYPE=Release", f"-DMODE={mode}", f"-DSHAPE={shape}"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return build

    def build(self, build):
        return subprocess.run(["cmake", "--build", str(build), "--parallel", "1"],
                              capture_output=True, text=True)

    def check(self, build, **kwargs):
        check_contracts(build, oracles=("oracle",), expected_source=self.source, **kwargs)

    def test_helpers_and_extraction_into_static_or_object_libraries_survive(self):
        for shape in ("direct", "STATIC", "OBJECT"):
            with self.subTest(shape=shape):
                build = self.configure(shape=shape)
                self.check(build, configured_only=True)
                result = self.build(build)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.check(build)
                # The linked primitive must still execute, after file/function
                # renaming and extraction behind two library targets.
                result = subprocess.run(["ctest", "--test-dir", str(build), "-R", "^oracle$",
                                         "--output-on-failure"], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_implementation_link_fails_instead_of_counting_source_text(self):
        build = self.configure("missing_link", "STATIC")
        self.check(build, configured_only=True)
        result = self.build(build)
        self.assertNotEqual(result.returncode, 0, "missing primitive unexpectedly linked")
        self.assertIn("calculate", result.stdout + result.stderr)
        with self.assertRaisesRegex(ValueError, "build the oracle"):
            self.check(build)

    def test_direct_and_transitive_driver_dependencies_fail_before_build(self):
        for mode, shape in (("driver_direct", "direct"), ("driver_transitive", "STATIC"),
                            ("driver_transitive", "OBJECT")):
            with self.subTest(mode=mode, shape=shape):
                with self.assertRaisesRegex(ValueError, "forbidden driver dependency"):
                    self.check(self.configure(mode, shape), configured_only=True)

    def test_missing_target_registration_and_disabled_tests_fail(self):
        for mode, diagnostic in (("missing_target", "Missing oracle target"),
                                 ("missing_test", "CTest registration"),
                                 ("disabled", "disabled")):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    self.check(self.configure(mode), configured_only=True)

    def test_routing_to_another_successful_executable_is_rejected(self):
        build = self.configure("wrong_test")
        result = self.build(build)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with self.assertRaisesRegex(ValueError, "different executable"):
            self.check(build)

    def test_unbuilt_oracles_are_not_reported_as_full_coverage(self):
        build = self.configure()
        self.check(build, configured_only=True)
        with self.assertRaisesRegex(ValueError, "build the oracle"):
            self.check(build)

    def test_shared_query_reply_is_supported(self):
        # cmake_file_api(QUERY) emits the same shared stateless response.
        build = self.configure(shared_query=True)
        self.check(build, configured_only=True)

    def test_missing_reply_wrong_source_and_wrong_configuration_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "reconfigure"):
            self.check(self.root / "absent")
        build = self.configure()
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.check(build, configured_only=True, config="Debug")
        with self.assertRaisesRegex(ValueError, "different source"):
            check_contracts(build, configured_only=True, expected_source=self.root)


if __name__ == "__main__":
    unittest.main()
