"""Exercise the real geometry-optimization and Hessian policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership
import test_mp2_build_ownership as mp2
import test_population_build_ownership as population
import test_scf_build_ownership as scf


MODULES = (*scf.MODULES, "gradient", "polarizability", "MP2 T2 storage", "MP2", "opt/freq")

PROJECT = scf.PROJECT.split("foreach(policy serial")[0] + r'''
foreach(policy serial openmp openmp_runtime mpi)
    add_executable(consumer_${policy} main.cpp)
    planck_link_opt_freq(consumer_${policy} ${policy})
    consumer_policy(consumer_${policy} ${policy})
endforeach()

if(MODE STREQUAL "hessian_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/freq/hessian.cpp")
elseif(MODE STREQUAL "mpi_on_openmp")
    add_executable(mpi_on_openmp main.cpp)
    planck_link_opt_freq(mpi_on_openmp openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "generated_cc")
    add_custom_target(planck_cc_generated)
    add_dependencies(planck_opt_freq_serial planck_cc_generated)
endif()
'''

CALLS = {
    **population.CALLS,
    **mp2.CALLS,
    "src/opt/intcoords.cpp": (),
    "src/opt/geomopt.cpp": ("intcoords", "scf", "mp2_gradient", "gradient", "pcm", "spherical"),
    "src/opt/irc.cpp": ("geomopt", "hessian"),
    "src/freq/hessian.cpp": ("geomopt", "os", "polarizability", "vibrational_symmetry"),
    "src/freq/analytic_hessian.cpp": ("hessian", "gradient", "ri_eri", "orbital_hessian", "ecp", "spherical"),
}
CALLS.pop("src/bsse/counterpoise.cpp")
CALLS.pop("src/populations/esp.cpp")


class OptFreqOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-opt-freq-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        sources = [f"src/basis/{n}.cpp" for n in scf.BASIS] + [f"src/integrals/{n}.cpp" for n in scf.INTEGRALS]
        sources += [f"src/symmetry/{n}.cpp" for n in scf.SYMMETRY + scf.SYMMETRY_INTEGRALS]
        sources += [f"src/io/{n}.cpp" for n in scf.IO] + [f"src/scf/{n}.cpp" for n in scf.SOLVERS]
        sources += [*CALLS]
        for relative in sources:
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            calls = CALLS.get(relative, ())
            declarations = "".join(f"int {c}_value(); " for c in calls)
            body = " * ".join(f"{c}_value()" for c in calls) or "1"
            path.write_text(f"{declarations}\nint {path.stem}_value() {{ return {body}; }}\n")
        for name in ("boys", "ecpint", "element", "msym"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "main.cpp").write_text(
            "int analytic_hessian_value(); int geomopt_value();\n"
            "int main() { return analytic_hessian_value() * geomopt_value() == 1 ? 0 : 1; }\n")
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

    def test_policies_follow_the_scf_loops(self):
        build = self.check()
        # Serial targets only: the fixture's OpenMP flag is metadata (see scf.PROJECT).
        self.build_and_run(build, ["consumer_serial"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_mpi"])

    def test_executable_owned_hessian_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one opt/freq owner per policy"):
            self.check("hessian_copied")

    def test_mpi_consumer_on_openmp_library_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible opt/freq library"):
            self.check("mpi_on_openmp", modules=("opt/freq",))

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated opt/freq dependencies"):
            self.check("generated_cc")


if __name__ == "__main__":
    unittest.main()
