"""Exercise the real SCF, SCF-operator and SCF-solver policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership


MODULES = ("basis", "integral", "ECP", "Rys roots", "RI ERI", "transforms", "solvation",
           "symmetry", "symmetry integral", "io", "SCF solvers", "SCF operators", "SCF")
BASIS = ("basis", "gaussian", "gbs_parser", "rifit", "spherical", "spherical_recurrence")
INTEGRALS = ("hgp", "multipole", "os", "rys", "screening", "shellpair", "rys_roots")
SYMMETRY = ("fock_symmetrization", "integral_symmetry", "symmetry", "vibrational_symmetry")
SYMMETRY_INTEGRALS = ("group_operations", "hgp_symm", "mo_symmetry", "os_symm", "rys_symm")
IO = ("checkpoint", "fcidump", "io")
SOLVERS = ("aug_hessian", "orbital_rotation", "semicanonical")

PROJECT = r'''
cmake_minimum_required(VERSION 3.24)
project(scf_ownership LANGUAGES CXX)
set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(PLANCK_CONFIG_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${PLANCK_CONFIG_INCLUDE_DIR}")
add_library(planck_eigen INTERFACE)
target_compile_definitions(planck_eigen INTERFACE EIGEN_DONT_PARALLELIZE)
add_library(planck_elements STATIC element.cpp)
add_library(planck_boys_loader STATIC boys.cpp)
add_library(ecpint STATIC ecpint.cpp)
add_custom_target(libmsym)
add_library(planck_msym STATIC msym.cpp)
add_dependencies(planck_msym libmsym)
add_library(MPI::MPI_CXX INTERFACE IMPORTED)
if(USE_OPENMP)
    # Metadata fixtures use a compiler OpenMP flag without requiring the host's
    # OpenMP package. Real OpenMP compilation is covered by the native gates.
    set(OpenMP_CXX_FOUND TRUE)
    add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED)
    target_compile_options(OpenMP::OpenMP_CXX INTERFACE -fopenmp)
endif()
include("${POLICY_MODULE}")

function(consumer_policy name policy)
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
    add_executable(consumer_${policy} main.cpp)
    planck_link_scf(consumer_${policy} ${policy})
    consumer_policy(consumer_${policy} ${policy})
endforeach()
# A serial test of the working state alone, and one of a solver alone.
add_executable(operators_serial operators_main.cpp)
planck_link_scf_operators(operators_serial serial)
add_executable(solvers_serial solvers_main.cpp)
planck_link_scf_solvers(solvers_serial)

if(MODE STREQUAL "scf_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/scf/scf.cpp")
elseif(MODE STREQUAL "orbital_hessian_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/post_hf/orbital_hessian.cpp")
elseif(MODE STREQUAL "solver_copied")
    target_sources(solvers_serial PRIVATE "${SRC_DIR}/scf/semicanonical.cpp")
elseif(MODE STREQUAL "stray_scf_source")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/scf/stray.cpp")
elseif(MODE STREQUAL "mpi_on_openmp")
    add_executable(mpi_on_openmp main.cpp)
    planck_link_scf(mpi_on_openmp openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "wrong_operators")
    # Without OpenMP the non-MPI libraries are serial on both sides, so this
    # mixes operator variants (and engines through them) alone.
    target_link_libraries(planck_scf_serial PUBLIC planck_scf_operators_mpi)
elseif(MODE STREQUAL "solvers_on_ecpint")
    add_library(libecpint_ep STATIC unrelated.cpp)
    target_link_libraries(planck_scf_solvers PRIVATE libecpint_ep)
elseif(MODE STREQUAL "generated_cc")
    add_custom_target(planck_cc_generated)
    add_dependencies(planck_scf_serial planck_cc_generated)
endif()
'''

# Each stub calls what the real source calls, so a missing link fails the build.
CALLS = {
    "src/integrals/ecp.cpp": ("ecpint", "element"),
    "src/post_hf/ri/ri_eri.cpp": ("rifit", "boys"),
    "src/post_hf/integrals.cpp": ("os", "ri_eri", "spherical"),
    "src/solvation/pcm.cpp": ("os", "spherical", "element"),
    "src/symmetry/group_operations.cpp": ("os", "msym"),
    "src/symmetry/symmetry.cpp": ("msym",),
    "src/io/checkpoint.cpp": ("element",),
    "src/scf/working_state.cpp": ("os", "ecp", "spherical", "integral_symmetry"),
    "src/scf/fock_build.cpp": ("os", "ri_eri", "spherical"),
    "src/post_hf/orbital_hessian.cpp": ("fock_build",),
    "src/scf/scf.cpp": ("orbital_hessian", "aug_hessian", "orbital_rotation", "pcm", "os_symm",
                        "fock_symmetrization", "ri_eri", "sad"),
    "src/scf/sad.cpp": ("os", "ecp", "element"),
    "src/scf/stability.cpp": ("integrals", "scf"),
    "src/scf/capabilities.cpp": (),
    "src/scf/checkpoint_projection.cpp": ("checkpoint", "gbs_parser", "os"),
}


class SCFOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-scf-ownership-")
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name) / "source with spaces"
        build = Path(temporary.name) / "build with spaces"
        sources = [f"src/basis/{n}.cpp" for n in BASIS] + [f"src/integrals/{n}.cpp" for n in INTEGRALS]
        sources += [f"src/symmetry/{n}.cpp" for n in SYMMETRY + SYMMETRY_INTEGRALS]
        sources += [f"src/io/{n}.cpp" for n in IO] + [f"src/scf/{n}.cpp" for n in SOLVERS]
        sources += ["src/scf/stray.cpp", *CALLS]
        for relative in sources:
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            name = path.stem
            calls = CALLS.get(relative, ())
            declarations = "".join(f"int {c}_value(); " for c in calls)
            body = " * ".join(f"{c}_value()" for c in calls) or "1"
            path.write_text(f"{declarations}\nint {name}_value() {{ return {body}; }}\n")
        for name in ("boys", "ecpint", "element", "msym"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        (source / "main.cpp").write_text(
            "int stability_value(); int checkpoint_projection_value();\n"
            "int main() { return stability_value() * checkpoint_projection_value() == 1 ? 0 : 1; }\n")
        (source / "operators_main.cpp").write_text(
            "int working_state_value();\nint main() { return working_state_value() == 1 ? 0 : 1; }\n")
        (source / "solvers_main.cpp").write_text(
            "int semicanonical_value();\nint main() { return semicanonical_value() == 1 ? 0 : 1; }\n")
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
        self.build_and_run(build, ["consumer_serial", "operators_serial", "solvers_serial"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_openmp", "consumer_mpi"])

    def test_executable_owned_scf_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one SCF owner per policy"):
            self.check("scf_copied")

    def test_executable_owned_orbital_hessian_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one SCF operators owner per policy"):
            self.check("orbital_hessian_copied")

    def test_executable_owned_solver_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one SCF solvers owner per policy"):
            self.check("solver_copied")

    def test_unowned_scf_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected SCF.* implementation source .*stray.cpp"):
            self.check("stray_scf_source")

    def test_mpi_consumer_on_openmp_scf_is_rejected(self):
        # The SCF module's own policy rule, checked before the operators' (which
        # would also reject). The solvers and operators share src/scf/.
        with self.assertRaisesRegex(ValueError, "incompatible SCF library"):
            self.check("mpi_on_openmp", modules=("SCF solvers", "SCF", "SCF operators"))

    def test_scf_on_other_operators_variant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mixed SCF operators variants"):
            self.check("wrong_operators", openmp=False, modules=("SCF solvers", "SCF operators", "SCF"))

    def test_solvers_on_libecpint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated SCF solvers dependencies"):
            self.check("solvers_on_ecpint")

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated SCF dependencies"):
            self.check("generated_cc")


if __name__ == "__main__":
    unittest.main()
