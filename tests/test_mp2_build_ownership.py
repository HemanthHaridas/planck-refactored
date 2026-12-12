"""Exercise the real MP2 and MP2 T2-storage policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership
import test_scf_build_ownership as scf


# What MP2 reaches: no SCF loop, symmetry integral or io library exists here.
MODULES = ("basis", "integral", "ECP", "Rys roots", "RI ERI", "transforms", "solvation", "symmetry",
           "SCF solvers", "SCF operators", "gradient", "MP2 T2 storage", "MP2")
MP2 = ("mp2", "mp2_gradient", "mp2_internal", "mp2_rmp2", "mp2_ump2", "rhf_response", "uhf_response")

PROJECT = scf.PROJECT.split("foreach(policy serial")[0] + r'''
foreach(policy serial openmp openmp_runtime mpi)
    add_executable(consumer_${policy} main.cpp)
    planck_link_mp2(consumer_${policy} ${policy})
    consumer_policy(consumer_${policy} ${policy})
endforeach()
# The DFT core's use: the T2 storage alone.
add_executable(t2_serial t2_main.cpp)
planck_link_mp2_t2_storage(t2_serial)

if(MODE STREQUAL "gradient_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/post_hf/mp2_gradient.cpp")
elseif(MODE STREQUAL "t2_copied")
    target_sources(t2_serial PRIVATE "${SRC_DIR}/post_hf/mp2_t2_storage.cpp")
elseif(MODE STREQUAL "mpi_on_openmp")
    add_executable(mpi_on_openmp main.cpp)
    planck_link_mp2(mpi_on_openmp openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "t2_on_ecpint")
    add_library(libecpint_ep STATIC unrelated.cpp)
    target_link_libraries(planck_mp2_t2_storage PRIVATE libecpint_ep)
elseif(MODE STREQUAL "generated_cc")
    add_custom_target(planck_cc_generated)
    add_dependencies(planck_mp2_serial planck_cc_generated)
endif()
'''

CALLS = {
    **scf.CALLS,
    "src/gradient/gradient.cpp": ("pcm", "os", "ri_eri", "ecp", "rys_roots", "boys"),
    "src/post_hf/mp2_t2_storage.cpp": (),
    "src/post_hf/mp2_internal.cpp": ("integrals", "ri_eri"),
    "src/post_hf/mp2_rmp2.cpp": ("mp2_internal", "mp2_t2_storage"),
    "src/post_hf/mp2_ump2.cpp": ("mp2_internal", "semicanonical"),
    "src/post_hf/mp2.cpp": ("mp2_rmp2",),
    "src/post_hf/rhf_response.cpp": ("orbital_hessian",),
    "src/post_hf/uhf_response.cpp": ("orbital_hessian",),
    "src/post_hf/mp2_gradient.cpp": ("mp2_rmp2", "mp2_ump2", "rhf_response", "uhf_response", "gradient",
                                     "fock_build", "os", "rys_roots", "boys"),
}


class MP2OwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-mp2-ownership-")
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
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        (source / "main.cpp").write_text(
            "int mp2_value(); int mp2_gradient_value();\n"
            "int main() { return mp2_value() * mp2_gradient_value() == 1 ? 0 : 1; }\n")
        (source / "t2_main.cpp").write_text(
            "int mp2_t2_storage_value();\nint main() { return mp2_t2_storage_value() == 1 ? 0 : 1; }\n")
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

    def test_policies_follow_the_engines(self):
        build = self.check()
        # Serial targets only: the fixture's OpenMP flag is metadata (see PROJECT).
        self.build_and_run(build, ["consumer_serial", "t2_serial"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_mpi"])

    def test_executable_owned_mp2_gradient_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one MP2 owner per policy"):
            self.check("gradient_copied")

    def test_executable_owned_t2_storage_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one MP2 T2 storage owner per policy"):
            self.check("t2_copied")

    def test_mpi_consumer_on_openmp_mp2_is_rejected(self):
        # The MP2 module's own policy rule, checked before the libraries it links.
        with self.assertRaisesRegex(ValueError, "incompatible MP2 library"):
            self.check("mpi_on_openmp", modules=("MP2",))

    def test_t2_storage_on_libecpint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated MP2 T2 storage dependencies"):
            self.check("t2_on_ecpint")

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated MP2 dependencies"):
            self.check("generated_cc")


if __name__ == "__main__":
    unittest.main()
