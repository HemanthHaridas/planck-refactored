"""Exercise the real DFT support, XC, core and workflow policy libraries and their boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_build_contracts import CLIENT, ROOT, check_policy_ownership
import test_mp2_build_ownership as mp2
import test_opt_freq_build_ownership as opt_freq
import test_population_build_ownership as population
import test_scf_build_ownership as scf


MODULES = (*scf.MODULES, "gradient", "ESP", "polarizability", "bsse", "MP2 T2 storage", "MP2", "opt/freq",
           "DFT support", "DFT XC", "DFT core", "DFT SCF", "DFT workflow")

PROJECT = scf.PROJECT.split("foreach(policy serial")[0].replace("include(", r'''
add_custom_target(libxc)
add_library(planck_xc STATIC xc.cpp)
add_dependencies(planck_xc libxc)
add_custom_target(dftd3_ep)
add_library(dftd3 STATIC dftd3.cpp)
add_dependencies(dftd3 dftd3_ep)
add_library(planck_dispersion INTERFACE)
target_link_libraries(planck_dispersion INTERFACE dftd3)
include(''', 1) + r'''
foreach(policy serial openmp openmp_runtime mpi)
    add_executable(consumer_${policy} main.cpp)
    planck_link_dft_workflow(consumer_${policy} ${policy})
    consumer_policy(consumer_${policy} ${policy})
endforeach()
# The narrow tests: a prepared-system test on the DFT SCF layer, a DH oracle on the core, a grid test on the XC layer and a
# serial helper test on the support library.
add_executable(core_openmp core_main.cpp)
planck_link_dft_core(core_openmp openmp)
consumer_policy(core_openmp openmp)
add_executable(dft_scf_openmp dft_scf_main.cpp)
planck_link_dft_scf(dft_scf_openmp openmp)
consumer_policy(dft_scf_openmp openmp)
add_executable(xc_openmp xc_main.cpp)
planck_link_dft_xc(xc_openmp openmp)
consumer_policy(xc_openmp openmp)
add_executable(support_serial support_main.cpp)
planck_link_dft_support(support_serial)

if(MODE STREQUAL "driver_copied")
    target_sources(consumer_openmp PRIVATE "${SRC_DIR}/dft/driver.cpp")
elseif(MODE STREQUAL "xc_grid_copied")
    target_sources(xc_openmp PRIVATE "${SRC_DIR}/dft/xc_grid.cpp")
elseif(MODE STREQUAL "support_copied")
    target_sources(support_serial PRIVATE "${SRC_DIR}/dft/uks_level_shift.cpp")
elseif(MODE STREQUAL "mpi_on_openmp_core")
    add_executable(mpi_on_openmp core_main.cpp)
    planck_link_dft_core(mpi_on_openmp openmp)
    target_compile_definitions(mpi_on_openmp PRIVATE USE_MPI USE_OPENMP)
    target_link_libraries(mpi_on_openmp OpenMP::OpenMP_CXX)
elseif(MODE STREQUAL "core_on_msym")
    target_link_libraries(planck_dft_core_openmp PRIVATE planck_msym)
elseif(MODE STREQUAL "core_on_dispersion")
    target_link_libraries(planck_dft_core_openmp PRIVATE planck_dispersion)
elseif(MODE STREQUAL "xc_on_boys")
    target_link_libraries(planck_dft_xc_openmp PRIVATE planck_boys_loader)
elseif(MODE STREQUAL "generated_cc")
    add_custom_target(planck_cc_generated)
    add_dependencies(planck_dft_workflow_serial planck_cc_generated)
endif()
'''

CALLS = {
    **population.CALLS,
    **mp2.CALLS,
    **{k: v for k, v in opt_freq.CALLS.items() if k.startswith(("src/opt/", "src/freq/"))},
    "src/dft/response_eigensolver.cpp": (),
    "src/dft/response_packing.cpp": (),
    "src/dft/udh_pt2_gradient.cpp": (),
    "src/dft/uks_level_shift.cpp": (),
    "src/dft/xc_grid.cpp": ("xc",),
    "src/dft/analytic_hessian.cpp": ("xc_grid",),
    "src/dft/dft_gradient.cpp": ("xc_grid",),
    "src/dft/ks_matrix.cpp": (),
    "src/dft/udh_relaxed_density.cpp": (),
    "src/dft/udh_two_particle_density.cpp": ("udh_pt2_gradient", "udh_relaxed_density"),
    "src/dft/udh_xc_ii.cpp": ("dft_gradient", "xc_grid"),
    "src/dft/udh_xc_ii_gga.cpp": ("dft_gradient", "xc_grid"),
    "src/dft/vv10_kernel.cpp": ("xc_grid",),
    "src/dft/dh_pt2_gradient.cpp": ("analytic_hessian", "dft_gradient", "os"),
    "src/dft/ks_orbital_hessian.cpp": ("analytic_hessian", "vv10_kernel", "response_packing", "spherical", "os", "ri_eri"),
    "src/dft/udh_ks_response.cpp": ("analytic_hessian", "os"),
    "src/dft/udh_overlap_density.cpp": ("udh_ks_response", "udh_relaxed_density"),
    "src/dft/udh_pt2_orbital.cpp": ("udh_ks_response", "udh_pt2_gradient"),
    "src/dft/udh_zvector.cpp": ("udh_ks_response",),
    "src/dft/dispersion.cpp": ("dftd3",),
    "src/dft/ks_potential.cpp": ("xc_grid", "spherical", "os", "ri_eri"),
    "src/dft/dh_integrals.cpp": ("gradient", "os", "integrals"),
    "src/dft/udh_driver.cpp": ("udh_zvector", "udh_overlap_density", "udh_pt2_orbital",
                               "udh_two_particle_density", "udh_xc_ii", "udh_xc_ii_gga", "integrals",
                               "ks_potential", "dh_integrals"),
    "src/dft/prepared_system.cpp": ("xc_grid", "scf", "sad", "working_state", "checkpoint", "symmetry",
                                    "mo_symmetry", "pcm"),
    "src/dft/ks_scf.cpp": ("ks_potential", "ks_orbital_hessian", "uks_level_shift", "scf"),
    "src/dft/ks_response.cpp": ("ks_potential", "ks_orbital_hessian", "analytic_hessian", "polarizability"),
    "src/dft/tddft.cpp": ("response_eigensolver", "ks_response", "prepared_system", "spherical", "os"),
    "src/dft/ks_evaluator.cpp": ("ks_scf", "ks_response", "ks_potential", "dh_integrals", "dh_pt2_gradient",
                                 "udh_driver", "dft_gradient", "dispersion", "mp2", "gradient", "pcm"),
    "src/dft/capabilities.cpp": ("prepared_system",),
    # The CLI run in report.cpp calls back into DFT::Driver::run; the stubs
    # model calls by recursion, so that edge (inside one library) is left out.
    "src/dft/report.cpp": ("counterpoise", "esp", "pcm", "scf"),
    "src/dft/driver.cpp": ("capabilities", "report", "ks_evaluator", "ks_response", "tddft", "prepared_system", "ks_scf", "dh_pt2_gradient", "ks_orbital_hessian", "ks_matrix", "uks_level_shift",
                           "ks_potential", "dh_integrals",
                           "udh_driver", "dispersion", "scf", "mp2", "mp2_gradient", "counterpoise",
                           "esp", "polarizability", "gradient", "checkpoint", "symmetry", "os_symm",
                           "geomopt", "freq_analytic_hessian"),
}


def symbol(stem):
    return stem.replace("-", "_") + "_value"


def stub_symbol(relative):
    # dft/ and freq/ both have an analytic_hessian.cpp; the real symbols differ.
    return symbol("freq_analytic_hessian" if relative == "src/freq/analytic_hessian.cpp" else Path(relative).stem)


class DFTOwnershipTests(unittest.TestCase):
    def configure(self, mode="valid", openmp=True):
        temporary = tempfile.TemporaryDirectory(prefix="planck-dft-ownership-")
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
            declarations = "".join(f"int {symbol(c)}(); " for c in calls)
            body = " * ".join(f"{symbol(c)}()" for c in calls) or "1"
            path.write_text(f"{declarations}\nint {stub_symbol(relative)}() {{ return {body}; }}\n")
        for name in ("boys", "ecpint", "element", "msym", "xc", "dftd3"):
            (source / (name + ".cpp")).write_text(f"int {name}_value() {{ return 1; }}\n")
        (source / "unrelated.cpp").write_text("int unrelated() { return 0; }\n")
        mains = {
            "main.cpp": ("driver",),
            "core_main.cpp": ("udh_zvector", "dh_pt2_gradient", "udh_driver"),
            "dft_scf_main.cpp": ("prepared_system", "ks_scf"),
            "xc_main.cpp": ("xc_grid", "analytic_hessian"),
            "support_main.cpp": ("uks_level_shift", "response_packing"),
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

    def test_layers_follow_their_callees(self):
        build = self.check()
        # Serial targets only: the fixture's OpenMP flag is metadata (see scf.PROJECT).
        self.build_and_run(build, ["consumer_serial", "support_serial"])

    def test_openmp_disabled_keeps_mpi_distinct_and_collapses_the_rest(self):
        build = self.check(openmp=False)
        self.build_and_run(build, ["consumer_serial", "consumer_mpi", "core_openmp", "dft_scf_openmp", "xc_openmp"])

    def test_executable_owned_driver_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one DFT workflow owner per policy"):
            self.check("driver_copied")

    def test_executable_owned_xc_grid_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one DFT XC owner per policy"):
            self.check("xc_grid_copied")

    def test_executable_owned_support_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one DFT support owner per policy"):
            self.check("support_copied")

    def test_mpi_consumer_on_openmp_core_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible DFT core library"):
            self.check("mpi_on_openmp_core", modules=("DFT core",))

    def test_core_reaching_the_hf_scf_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated DFT core dependencies"):
            self.check("core_on_msym")

    def test_core_reaching_dispersion_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated DFT core dependencies"):
            self.check("core_on_dispersion")

    def test_xc_reaching_the_boys_loader_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated DFT XC dependencies"):
            self.check("xc_on_boys")

    def test_generated_cc_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrelated DFT workflow dependencies"):
            self.check("generated_cc")


if __name__ == "__main__":
    unittest.main()
