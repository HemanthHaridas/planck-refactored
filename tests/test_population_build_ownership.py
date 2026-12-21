"""Exercise the real population, ESP, polarizability and bsse policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership
import test_scf_build_ownership as scf


MODULES = (*scf.MODULES, "populations", "ESP", "polarizability", "bsse")
POPULATIONS = ("bond-order", "lodwin", "mulliken")

PROJECT = scf.PROJECT.split("foreach(policy serial")[0] + r'''
foreach(policy serial openmp openmp_runtime mpi)
    add_executable(consumer_${policy} main.cpp)
    planck_link_populations(consumer_${policy})
    planck_link_esp(consumer_${policy} ${policy})
    planck_link_polarizability(consumer_${policy} ${policy})
    planck_link_bsse(consumer_${policy})
    planck_link_scf(consumer_${policy} ${policy}) # nothing above needs the SCF loops
    consumer_policy(consumer_${policy} ${policy})
endforeach()
# The two narrow tests: population analyses alone, and ESP without SCF code.
add_executable(populations_serial populations_main.cpp)
planck_link_populations(populations_serial)
add_executable(esp_openmp esp_main.cpp)
planck_link_esp(esp_openmp openmp)
consumer_policy(esp_openmp openmp)

if(MODE STREQUAL "mulliken_copied")
    target_sources(populations_serial PRIVATE "${SRC_DIR}/populations/mulliken.cpp")
elseif(MODE STREQUAL "esp_copied")
    target_sources(esp_openmp PRIVATE "${SRC_DIR}/populations/esp.cpp")
elseif(MODE STREQUAL "counterpoise_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/bsse/counterpoise.cpp")
elseif(MODE STREQUAL "mpi_on_openmp")
    add_executable(mpi_on_openmp main.cpp)
    planck_link_populations(mpi_on_openmp)
    planck_link_esp(mpi_on_openmp mpi)
    planck_link_polarizability(mpi_on_openmp openmp)
    planck_link_bsse(mpi_on_openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "esp_on_scf")
    target_link_libraries(planck_esp_openmp PUBLIC planck_scf_openmp)
elseif(MODE STREQUAL "populations_on_ecpint")
    add_library(libecpint_ep STATIC unrelated.cpp)
    target_link_libraries(planck_populations PRIVATE libecpint_ep)
elseif(MODE STREQUAL "generated_cc")
    add_custom_target(planck_cc_generated)
    add_dependencies(planck_bsse planck_cc_generated)
endif()
'''

CALLS = {
    **scf.CALLS,
    "src/populations/esp.cpp": ("os", "spherical", "element"),
    "src/populations/polarizability.cpp": ("orbital_hessian", "multipole", "spherical"),
    "src/bsse/counterpoise.cpp": (),
}


def symbol(stem):
    return stem.replace("-", "_") + "_value"


class PopulationOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-population-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        sources = [f"src/basis/{n}.cpp" for n in scf.BASIS] + [f"src/integrals/{n}.cpp" for n in scf.INTEGRALS]
        sources += [f"src/symmetry/{n}.cpp" for n in scf.SYMMETRY + scf.SYMMETRY_INTEGRALS]
        sources += [f"src/io/{n}.cpp" for n in scf.IO] + [f"src/scf/{n}.cpp" for n in scf.SOLVERS]
        sources += [f"src/populations/{n}.cpp" for n in POPULATIONS] + [*CALLS]
        for relative in sources:
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            calls = CALLS.get(relative, ())
            declarations = "".join(f"int {symbol(c)}(); " for c in calls)
            body = " * ".join(f"{symbol(c)}()" for c in calls) or "1"
            path.write_text(f"{declarations}\nint {symbol(path.stem)}() {{ return {body}; }}\n")
        for name in ("boys", "ecpint", "element", "msym"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        mains = {
            "main.cpp": ("bond-order", "esp", "polarizability", "counterpoise"),
            "populations_main.cpp": ("mulliken", "lodwin"),
            "esp_main.cpp": ("esp",),
        }
        for name, calls in mains.items():
            declarations = "".join(f"int {symbol(c)}(); " for c in calls)
            product = " * ".join(f"{symbol(c)}()" for c in calls)
            (source / name).write_text(f"{declarations}\nint main() {{ return {product} == 1 ? 0 : 1; }}\n")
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

    def test_policies_follow_their_callees(self):
        build = self.check()
        # Serial targets only: the fixture's OpenMP flag is metadata (see PROJECT).
        self.build_and_run(build, ["consumer_serial", "populations_serial"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_mpi"])

    def test_esp_reaching_scf_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated ESP dependencies"):
            self.check("esp_on_scf")

    def test_executable_owned_population_analysis_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one populations owner per policy"):
            self.check("mulliken_copied")

    def test_executable_owned_esp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one ESP owner per policy"):
            self.check("esp_copied")

    def test_executable_owned_counterpoise_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one bsse owner per policy"):
            self.check("counterpoise_copied")

    def test_mpi_consumer_on_openmp_polarizability_is_rejected(self):
        # The module's own policy rule, checked before the SCF operators', which
        # would also reject. Modules sharing src/populations/ are checked together.
        with self.assertRaisesRegex(ValueError, "incompatible polarizability library"):
            self.check("mpi_on_openmp", modules=("polarizability", "populations", "ESP", "SCF solvers", "SCF", "SCF operators"))

    def test_populations_on_libecpint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated populations dependencies"):
            self.check("populations_on_ecpint")

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated bsse dependencies"):
            self.check("generated_cc")


if __name__ == "__main__":
    unittest.main()
