"""Exercise the real CC core and CC block-cache policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership
import test_scf_build_ownership as scf


# What the CC libraries reach: the transforms and below. No SCF library exists here.
MODULES = ("basis", "integral", "Rys roots", "RI ERI", "transforms", "CC core", "CC blocks")
CORE = ("amplitudes", "cc_amplitude_checkpoint", "common", "diis", "generated_arbitrary_runtime",
        "solver_arbitrary", "tensor_optimized")

PROJECT = scf.PROJECT.split("foreach(policy serial")[0] + r'''
foreach(policy serial openmp openmp_runtime mpi)
    add_executable(consumer_${policy} main.cpp)
    planck_link_cc_blocks(consumer_${policy} ${policy})
    consumer_policy(consumer_${policy} ${policy})
endforeach()
# A serial tensor test on the core alone, and the generated kernels on the core.
add_executable(core_serial core_main.cpp)
planck_link_cc_core(core_serial)
add_library(planck_cc_generated STATIC generated.cpp)
target_link_libraries(planck_cc_generated PUBLIC planck_cc_core)

if(MODE STREQUAL "common_copied")
    target_sources(core_serial PRIVATE "${SRC_DIR}/post_hf/cc/common.cpp")
elseif(MODE STREQUAL "ucc_blocks_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/post_hf/cc/ucc_blocks.cpp")
elseif(MODE STREQUAL "mpi_on_openmp")
    add_executable(mpi_on_openmp main.cpp)
    planck_link_cc_blocks(mpi_on_openmp openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "core_on_transforms")
    target_link_libraries(planck_cc_core PRIVATE planck_transforms_serial)
elseif(MODE STREQUAL "blocks_on_generated")
    add_dependencies(planck_cc_blocks_serial planck_cc_generated)
endif()
'''

CALLS = {
    "src/post_hf/ri/ri_eri.cpp": ("rifit", "boys"),
    "src/post_hf/integrals.cpp": ("os", "ri_eri", "spherical"),
    "src/post_hf/cc/common.cpp": (),
    "src/post_hf/cc/amplitudes.cpp": ("common",),
    "src/post_hf/cc/cc_amplitude_checkpoint.cpp": ("common",),
    "src/post_hf/cc/diis.cpp": (),
    "src/post_hf/cc/solver_arbitrary.cpp": ("amplitudes", "common", "diis"),
    "src/post_hf/cc/generated_arbitrary_runtime.cpp": ("amplitudes", "common", "diis", "solver_arbitrary"),
    "src/post_hf/cc/tensor_optimized.cpp": (),
    "src/post_hf/cc/mo_blocks.cpp": ("integrals", "common"),
    "src/post_hf/cc/tensor_backend_state.cpp": ("integrals", "amplitudes", "common"),
    "src/post_hf/cc/ucc_blocks.cpp": ("integrals", "common", "tensor_backend_state"),
    "src/post_hf/cc/generated_arbitrary_prepare.cpp": ("amplitudes", "common", "generated_arbitrary_runtime",
                                                       "tensor_backend_state", "ucc_blocks"),
}


class CCOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-cc-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        sources = [f"src/basis/{n}.cpp" for n in scf.BASIS] + [f"src/integrals/{n}.cpp" for n in scf.INTEGRALS]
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
        mains = {
            "main.cpp": ("generated_arbitrary_prepare", "mo_blocks"),
            "core_main.cpp": ("common", "amplitudes"),
        }
        for name, calls in mains.items():
            declarations = "".join(f"int {c}_value(); " for c in calls)
            product = " * ".join(f"{c}_value()" for c in calls)
            (source / name).write_text(f"{declarations}\nint main() {{ return {product} == 1 ? 0 : 1; }}\n")
        (source / "generated.cpp").write_text(
            "int common_value(); int generated_arbitrary_runtime_value();\n"
            "int generated_value() { return common_value() * generated_arbitrary_runtime_value(); }\n")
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
            if target != "planck_cc_generated":
                subprocess.run([str(build / target)], check=True)

    def test_blocks_follow_the_transforms_and_the_core_is_one_copy(self):
        build = self.check()
        # Serial targets only: the fixture's OpenMP flag is metadata (see scf.PROJECT).
        self.build_and_run(build, ["consumer_serial", "core_serial", "planck_cc_generated"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_mpi"])

    def test_executable_owned_common_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one CC core owner per policy"):
            self.check("common_copied")

    def test_executable_owned_ucc_blocks_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one CC blocks owner per policy"):
            self.check("ucc_blocks_copied")

    def test_mpi_consumer_on_openmp_blocks_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible CC blocks library"):
            self.check("mpi_on_openmp", modules=("CC blocks",))

    def test_core_reaching_the_transforms_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated CC core dependencies"):
            # The CC core's own rule, checked before the mixed basis variants the
            # injected link also creates.
            self.check("core_on_transforms", modules=("CC core",))

    def test_blocks_above_generated_kernels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated CC blocks dependencies"):
            self.check("blocks_on_generated")


if __name__ == "__main__":
    unittest.main()
