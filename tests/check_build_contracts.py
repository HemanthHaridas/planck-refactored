#!/usr/bin/env python3
"""Check evaluated ownership and dependency boundaries without parsing CMake text.

Positive implementation requirements are exercised by linking and running the
native oracle tests. Policies cover lookup ownership, external-build isolation,
target/test identity, and exclusion of the DFT workflow driver from detached
oracles, including dependencies through intermediate libraries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIENT = "client-planck-contracts"
ORACLES = (
    "planck-udh-pt2-stationary",
    "planck-udh-ks-response",
    "planck-udh-pt2-orbital",
    "planck-udh-zvector",
    "planck-udh-relaxed-density",
    "planck-udh-overlap-density",
    "planck-udh-two-particle-density",
    "planck-udh-xc-ii-lda",
    "planck-udh-xc-ii-gga",
    "planck-udh-stationary-transfer",
    "planck-dh-pt2-amplitude-density",
)

# The DFT side must not build or link coupled cluster, CASSCF/RASSCF/CI or the
# generated CC kernels (docs/POSTHF_DFT_BOUNDARY.md). These are compiled
# directly by hartree-fock and planck-mpi, so the rule is stated on sources.
DFT_TARGETS = ("planck-dft", "planck-udh-validation", "planck-ri-cphf-matrix")
CORRELATED_SOURCES = ("src/post_hf/casscf", "src/post_hf/ci", "src/post_hf/cc",
                      "src/post_hf/dispatch.cpp", "src/post_hf/fci.cpp", "src/post_hf/fciqmc_driver.cpp")
# The generated CC kernels and the generator targets that emit them: a DFT
# target that waits on the generator reruns it after every generator change.
CORRELATED_TARGETS = ("planck_cc_generated", "ccgen-planck-kernels", "ccgen-planck-ucc-kernels")

# The only src/ sources an executable may compile itself; every other one is
# owned by a library (docs/BUILD_SHARED_OBJECTS.md, "What stays with the
# executables"). A new source outside this list needs an owner.
EXECUTABLE_SOURCES = tuple("src/" + p + ".cpp" for p in (
    "driver", "hf_driver", "hf_report", "dft/main", "mpi/main",
    "post_hf/cc/ccsd", "post_hf/cc/ccsd_t", "post_hf/cc/ccsdt", "post_hf/cc/determinant_space",
    "post_hf/cc/generated_kernel_registry", "post_hf/cc/rccgen", "post_hf/cc/tensor_backend",
    "post_hf/cc/uccgen",
    "post_hf/casscf/aug-hessian-orbital", "post_hf/casscf/casscf", "post_hf/casscf/casscf_driver_internal",
    "post_hf/casscf/follow", "post_hf/casscf/gradient",
    "post_hf/casscf/orbital", "post_hf/casscf/response", "post_hf/ci/ci", "post_hf/ci/fciqmc",
    "post_hf/ci/rdm", "post_hf/ci/strings", "post_hf/dispatch", "post_hf/fci", "post_hf/fciqmc_driver"))

ISOLATED_TARGETS = (
    "planck_elements", "planck_boys_loader", "planck-resource-paths",
    "planck-boys-vec", "planck-boys-validation", "planck-cc-tensor-validation", "planck-cc-tensor-index",
    "planck-cc-gemm-contract", "planck-cc-ucc-denominator", "planck-cc-arbitrary-solver",
    "planck_rys_roots",
)


def check_dependency_isolation(build_dir: Path, config="", expected_source: Path = ROOT,
                               isolated_targets=ISOLATED_TARGETS):
    """Small runtime/CC primitives must not build unrelated scientific packages."""
    _, targets = read_configured_targets(build_dir, config, expected_source)
    by_name = {target["name"]: target for target in targets.values()}
    forbidden = {"libmsym", "libxc", "libecpint_ep", "dftd3_ep", "dftd4_ep"}
    names = list(isolated_targets)
    if "planck_cc_generated" in by_name:
        names.append("planck_cc_generated")
    for name in names:
        if name not in by_name:
            raise ValueError(f"Missing isolated target: {name}")
        pending = list(by_name[name].get("dependencies", []))
        seen = set()
        while pending:
            target_id = pending.pop()["id"]
            if target_id in seen:
                continue
            seen.add(target_id)
            target = targets[target_id]
            if target["name"] in forbidden:
                raise ValueError(f"{name}: unrelated scientific dependency {target['name']}")
            pending.extend(target.get("dependencies", []))


def read_configured_targets(build_dir: Path, config="", expected_source: Path = ROOT):
    build_dir = build_dir.resolve()
    reply = build_dir / ".cmake/api/v1/reply"
    indexes = sorted(reply.glob("index-*.json"))
    if not indexes:
        raise ValueError("Missing CMake File API reply; reconfigure this build first")
    index = json.loads(indexes[-1].read_text())
    responses = index["reply"]
    response = responses.get(CLIENT, responses)["codemodel-v2"]
    if "error" in response:
        raise ValueError(f"CMake codemodel query failed: {response['error']}")
    model = json.loads((reply / response["jsonFile"]).read_text())
    source_root = Path(model["paths"]["source"]).resolve()
    if source_root != expected_source.resolve() or Path(model["paths"]["build"]).resolve() != build_dir:
        raise ValueError("CMake reply belongs to a different source or build directory")
    configurations = model["configurations"]
    matches = [c for c in configurations if c["name"] == config]
    if not matches and len(configurations) == 1 and (not config or not configurations[0]["name"]):
        matches = configurations
    if len(matches) != 1:
        raise ValueError(f"Select an available CMake configuration, got {config!r}")
    targets = {}
    for reference in matches[0]["targets"]:
        targets[reference["id"]] = json.loads((reply / reference["jsonFile"]).read_text())
    return source_root, targets


def check_lookup_ownership(build_dir: Path, config="", expected_source: Path = ROOT):
    """Lookup implementation belongs to two variant-independent static libraries."""
    source_root, targets = read_configured_targets(build_dir, config, expected_source)
    libraries = {"planck_elements": source_root / "src/lookup",
                 "planck_boys_loader": source_root / "src/lookup/loader"}
    expected = {path.resolve(): name for name, directory in libraries.items()
                for path in directory.glob("*.cpp")}
    by_name = {target["name"]: target for target in targets.values()}
    for name in libraries:
        if name not in by_name or by_name[name]["type"] != "STATIC_LIBRARY":
            raise ValueError(f"{name}: expected a static lookup library")
        if name not in expected.values():
            raise ValueError(f"{name}: lookup source selection is empty")
        for group in by_name[name].get("compileGroups", []):
            definitions = {d["define"].split("=", 1)[0] for d in group.get("defines", [])}
            forbidden = {"USE_MPI", "USE_OPENMP", "USING_Libxc",
                         "EIGEN_DONT_PARALLELIZE", "EIGEN_USE_BLAS",
                         "PLANCK_CC_MAXORDER", "PLANCK_CC_UCC",
                         "PLANCK_CC_DRESS_OPERATORS", "PLANCK_CC_ARBITRARY_LOWER_RANKS"}
            flags = " ".join(f["fragment"] for f in group.get("compileCommandFragments", []))
            if definitions & forbidden or "-fopenmp" in flags or "/openmp" in flags:
                raise ValueError(f"{name}: lookup library acquired scientific compile variants")
    owners = {path: [] for path in expected}
    for target in targets.values():
        for source in target.get("sources", []):
            if "compileGroupIndex" not in source:
                continue
            path = (source_root / source["path"]).resolve()
            if path in owners:
                owners[path].append(target["name"])
            elif path.is_relative_to(source_root / "src/lookup"):
                raise ValueError(f"Unexpected lookup implementation source: {path}")
    for path, owner in expected.items():
        if owners[path] != [owner]:
            raise ValueError(f"{path}: expected sole owner {owner}, got {owners[path]}")


COMPILER_OPENMP = re.compile(r"(?:-fopenmp|-qopenmp|-fiopenmp|[/-]Q(?:i)?openmp|[/-]openmp)(?:[=: ]|$)")
SCIENTIFIC_DEFINITIONS = {"USING_Libxc", "PLANCK_CC_MAXORDER", "PLANCK_CC_UCC",
                          "PLANCK_CC_DRESS_OPERATORS", "PLANCK_CC_ARBITRARY_LOWER_RANKS"}
EXTERNAL_BUILDS = {"libmsym", "libxc", "libecpint_ep", "dftd3_ep", "dftd4_ep", "planck_cc_generated"}
THREADING = ("serial", "openmp", "openmp_runtime")

# Implementation modules compiled once per threading policy (cmake/PlanckPolicyLibraries.cmake).
# A module whose sources ignore USE_MPI serves MPI consumers from its openmp library.
POLICY_MODULES = {
    "basis": dict(directory="src/basis", sources=None,
                  libraries={"planck_basis_" + p: p for p in THREADING}, mpi_distinct=False,
                  forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    "integral": dict(directory="src/integrals", sources=("hgp", "multipole", "os", "rys", "screening", "shellpair"),
                     libraries={"planck_integrals_" + p: p for p in (*THREADING, "mpi")}, mpi_distinct=True,
                     forbidden=EXTERNAL_BUILDS),
    "ECP": dict(directory="src/integrals", sources=("ecp",),
                libraries={"planck_ecp_" + p: p for p in THREADING}, mpi_distinct=False,
                forbidden=EXTERNAL_BUILDS - {"libecpint_ep"} | {"planck_boys_loader"}),
    # Identical under every policy: one serial copy for all consumers.
    "Rys roots": dict(directory="src/integrals", sources=("rys_roots",),
                      libraries={"planck_rys_roots": "serial"}, mpi_distinct=False, any_consumer=True,
                      forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    "symmetry": dict(directory="src/symmetry",
                     sources=("fock_symmetrization", "integral_symmetry", "symmetry", "vibrational_symmetry"),
                     libraries={"planck_symmetry": "serial"}, mpi_distinct=False, any_consumer=True,
                     forbidden=EXTERNAL_BUILDS - {"libmsym"} | {"planck_boys_loader"}),
    # Policy follows the engines these sources call, so MPI is distinct.
    "symmetry integral": dict(directory="src/symmetry",
                              sources=("group_operations", "hgp_symm", "mo_symmetry", "os_symm", "rys_symm"),
                              libraries={"planck_symmetry_integrals_" + p: p for p in (*THREADING, "mpi")},
                              mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libmsym"}),
    # USE_MPI stripes the RI builds; compiler OpenMP alone changes the object.
    "RI ERI": dict(directory="src/post_hf/ri", sources=("ri_eri",),
                   libraries={"planck_ri_eri_" + p: p for p in (*THREADING, "mpi")},
                   mpi_distinct=True, forbidden=EXTERNAL_BUILDS),
    # The source ignores USE_MPI but calls the engines and RI, whose MPI variants
    # are distinct, so the transforms follow them.
    # post_hf/ is only partly owned (docs/POSTHF_DFT_BOUNDARY.md), so
    # this module claims integrals.cpp alone, not the directory.
    "transforms": dict(directory="src/post_hf", sources=("integrals",), partial_directory=True,
                       libraries={"planck_transforms_" + p: p for p in (*THREADING, "mpi")},
                       mpi_distinct=True, forbidden=EXTERNAL_BUILDS),
    # PCM and the gradient primitives call the engines, so they follow them; the
    # gradient also reads USE_MPI itself through integrals/base.h.
    "solvation": dict(directory="src/solvation", sources=("pcm",),
                      libraries={"planck_solvation_" + p: p for p in (*THREADING, "mpi")},
                      mpi_distinct=True, forbidden=EXTERNAL_BUILDS),
    "gradient": dict(directory="src/gradient", sources=("gradient",),
                     libraries={"planck_gradient_" + p: p for p in (*THREADING, "mpi")},
                     mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libecpint_ep"}),
    # Identical under every policy. libxc is forbidden: front ends pass its name
    # lookup to parse_input instead.
    "io": dict(directory="src/io", sources=("checkpoint", "fcidump", "io"),
               libraries={"planck_io": "serial"}, mpi_distinct=False, any_consumer=True,
               forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    # Eigen-only solvers, identical under every policy: one copy.
    "SCF solvers": dict(directory="src/scf", sources=("aug_hessian", "orbital_rotation", "semicanonical"),
                        libraries={"planck_scf_solvers": "serial"}, mpi_distinct=False, any_consumer=True,
                        forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    # The working state, Fock builds and orbital Hessian call the engines, so they
    # follow them. They span scf/ and post_hf/, so the module claims its sources by
    # path from src/ rather than a directory.
    "SCF operators": dict(directory="src", sources=("post_hf/orbital_hessian", "scf/fock_build", "scf/working_state"),
                          partial_directory=True,
                          libraries={"planck_scf_operators_" + p: p for p in (*THREADING, "mpi")},
                          mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libecpint_ep", "libmsym"}),
    # The SCF loops read USE_MPI (base/mpi_env.h) and call MPI-distinct engines.
    "SCF": dict(directory="src/scf", sources=("capabilities", "checkpoint_projection", "sad", "scf", "stability"),
                libraries={"planck_scf_" + p: p for p in (*THREADING, "mpi")},
                mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libecpint_ep", "libmsym"}),
    # Population analyses call nothing else in the project: one copy.
    "populations": dict(directory="src/populations", sources=("bond-order", "lodwin", "mulliken"),
                        libraries={"planck_populations": "serial"}, mpi_distinct=False, any_consumer=True,
                        forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    # ESP follows the engines, polarizability the SCF operators; bsse calls neither.
    # ESP must reach no SCF code, which keeps planck-esp-points small.
    "ESP": dict(directory="src/populations", sources=("esp",),
                libraries={"planck_esp_" + p: p for p in (*THREADING, "mpi")},
                mpi_distinct=True, forbidden=EXTERNAL_BUILDS | {
                    f"planck_scf{kind}_{p}" for kind in ("", "_operators") for p in (*THREADING, "mpi")}),
    "polarizability": dict(directory="src/populations", sources=("polarizability",),
                           libraries={"planck_polarizability_" + p: p for p in (*THREADING, "mpi")},
                           mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libecpint_ep", "libmsym"}),
    # MP2 sits on the SCF operators, the gradient primitives and the transforms,
    # so it follows the engines. Its T2 storage calls nothing: one copy, which two
    # DH tests link without the rest of MP2. post_hf/ is partly owned.
    "MP2 T2 storage": dict(directory="src/post_hf", sources=("mp2_t2_storage",), partial_directory=True,
                           libraries={"planck_mp2_t2_storage": "serial"}, mpi_distinct=False, any_consumer=True,
                           forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    "MP2": dict(directory="src/post_hf",
                sources=("mp2", "mp2_gradient", "mp2_internal", "mp2_rmp2", "mp2_ump2", "rhf_response", "uhf_response"),
                partial_directory=True, libraries={"planck_mp2_" + p: p for p in (*THREADING, "mpi")},
                mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libecpint_ep", "libmsym"}),
    "bsse": dict(directory="src/bsse", sources=("counterpoise",),
                 libraries={"planck_bsse": "serial"}, mpi_distinct=False, any_consumer=True,
                 forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    # dft/ is owned in four layers; main.cpp stays with planck-dft, so each claims
    # its sources. The support helpers call nothing: one copy. The XC layer calls
    # no engine and ignores USE_MPI; the core builds the KS potential and J/K,
    # reads USE_MPI and reaches libecpint through the gradient library; the
    # workflow alone may reach D3/D4.
    "DFT support": dict(directory="src/dft", sources=("response_eigensolver", "response_packing", "udh_pt2_gradient",
                                                            "uks_level_shift"),
                        partial_directory=True, libraries={"planck_dft_support": "serial"},
                        mpi_distinct=False, any_consumer=True,
                        forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    "DFT XC": dict(directory="src/dft",
                   sources=("analytic_hessian", "dft_gradient", "ks_matrix", "udh_relaxed_density",
                            "udh_two_particle_density", "udh_xc_ii", "udh_xc_ii_gga", "vv10_kernel", "xc_grid"),
                   partial_directory=True, libraries={"planck_dft_xc_" + p: p for p in THREADING},
                   mpi_distinct=False, forbidden=EXTERNAL_BUILDS - {"libxc"} | {"planck_boys_loader"}),
    "DFT core": dict(directory="src/dft",
                     sources=("dh_integrals", "dh_pt2_gradient", "ks_orbital_hessian", "ks_potential",
                              "udh_driver", "udh_ks_response", "udh_overlap_density", "udh_pt2_orbital",
                              "udh_zvector"),
                     partial_directory=True, libraries={"planck_dft_core_" + p: p for p in (*THREADING, "mpi")},
                     mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libxc", "libecpint_ep"}),
    # The prepared system runs the HF guess and symmetry detection, so it sits
    # above the core and may reach libmsym; the KS SCF (S3) converges it.
    "DFT SCF": dict(directory="src/dft", sources=("ks_response", "ks_scf", "prepared_system", "tddft"),
                    partial_directory=True, libraries={"planck_dft_scf_" + p: p for p in (*THREADING, "mpi")},
                    mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libxc", "libecpint_ep", "libmsym"}),
    "DFT workflow": dict(directory="src/dft", sources=("capabilities", "dispersion", "driver", "ks_evaluator", "report"),
                         partial_directory=True,
                         libraries={"planck_dft_workflow_" + p: p for p in (*THREADING, "mpi")},
                         mpi_distinct=True, forbidden={"planck_cc_generated"}),
    # Geometry optimization and the Hessians run the SCF loops and MP2, and the
    # Hessians read USE_MPI. They span opt/ and freq/, so the module claims its
    # sources by path from src/, like the SCF operators.
    "opt/freq": dict(directory="src", sources=("freq/analytic_hessian", "freq/hessian", "opt/geomopt", "opt/intcoords", "opt/irc"),
                     partial_directory=True, libraries={"planck_opt_freq_" + p: p for p in (*THREADING, "mpi")},
                     mpi_distinct=True, forbidden=EXTERNAL_BUILDS - {"libecpint_ep", "libmsym"}),
    # The CC core calls nothing outside CC and is what the generated kernels call:
    # one copy, below planck_cc_generated. The integral caches call the
    # transforms, so they follow them. The CC drivers stay with the front ends,
    # so both modules claim their sources, not post_hf/cc/.
    "CC core": dict(directory="src/post_hf/cc",
                    sources=("amplitudes", "cc_amplitude_checkpoint", "common", "diis",
                             "generated_arbitrary_runtime", "solver_arbitrary", "tensor_optimized"),
                    partial_directory=True, libraries={"planck_cc_core": "serial"},
                    mpi_distinct=False, any_consumer=True,
                    forbidden=EXTERNAL_BUILDS | {"planck_boys_loader"}),
    "CC blocks": dict(directory="src/post_hf/cc",
                      sources=("generated_arbitrary_prepare", "mo_blocks", "tensor_backend_state", "ucc_blocks"),
                      partial_directory=True, libraries={"planck_cc_blocks_" + p: p for p in (*THREADING, "mpi")},
                      mpi_distinct=True, forbidden=EXTERNAL_BUILDS),
}


def compile_policy(group, mpi_distinct=False):
    """Threading policy of a compile group; 'mpi' (or 'mpi/<threading>' without OpenMP
    loops) only for modules whose sources depend on USE_MPI."""
    definitions = {d["define"].split("=", 1)[0] for d in group.get("defines", [])}
    flags = " ".join(f["fragment"] for f in group.get("compileCommandFragments", []))
    compiler_openmp = bool(COMPILER_OPENMP.search(flags))
    if "USE_OPENMP" in definitions:
        if not compiler_openmp:
            raise ValueError("Policy enables OpenMP loops without compiler OpenMP")
        threading = "openmp"
    else:
        threading = "openmp_runtime" if compiler_openmp else "serial"
    if mpi_distinct and "USE_MPI" in definitions:
        return "mpi" if threading == "openmp" else "mpi/" + threading
    return threading


def check_policy_ownership(build_dir: Path, config="", expected_source: Path = ROOT, modules=None):
    """Each policy library owns one copy of its module; consumers select one compatible policy."""
    modules = {name: POLICY_MODULES[name] for name in (modules or POLICY_MODULES)}
    source_root, targets = read_configured_targets(build_dir, config, expected_source)
    by_name = {t["name"]: t for t in targets.values()}

    def module_sources(spec):
        directory = source_root / spec["directory"]
        if spec["sources"] is None:
            return {p.resolve() for p in directory.glob("*.cpp")}
        return {(directory / (name + ".cpp")).resolve() for name in spec["sources"]}

    def dependencies(target):
        pending = [d["id"] for d in target.get("dependencies", [])]
        seen = set()
        while pending:
            target_id = pending.pop()
            if target_id in seen:
                continue
            seen.add(target_id)
            dependency = targets[target_id]
            yield dependency
            pending.extend(d["id"] for d in dependency.get("dependencies", []))

    # A module claims its whole directory: any other compiled source there is an
    # error. A partial_directory module claims only its listed sources, for a
    # directory whose other files are not owned yet.
    claimed = {l: s for l, s in modules.items() if not s.get("partial_directory")}
    directories = {(source_root / s["directory"]).resolve() for s in claimed.values()}
    known = set().union(*(module_sources(s) for s in modules.values()))
    owners = {path: [] for path in known}
    all_libraries = {}
    for label, spec in modules.items():
        if not module_sources(spec):
            raise ValueError(f"{label} source selection is empty")
        libraries = set(spec["libraries"]) & set(by_name)
        if not libraries:
            raise ValueError(f"Missing {label} implementation libraries")
        all_libraries.update({name: label for name in libraries})

    for target in targets.values():
        name = target["name"]
        for source in target.get("sources", []):
            if "compileGroupIndex" not in source:
                continue
            path = (source_root / source["path"]).resolve()
            if path in owners:
                owners[path].append(name)
            elif name in all_libraries or any(path.is_relative_to(d) for d in directories):
                label = all_libraries.get(name) or next(
                    l for l, s in claimed.items() if path.is_relative_to(source_root / s["directory"]))
                raise ValueError(f"{name}: unexpected {label} implementation source {path}")

    for label, spec in modules.items():
        libraries = set(spec["libraries"]) & set(by_name)
        for name in libraries:
            target = by_name[name]
            if target["type"] != "STATIC_LIBRARY":
                raise ValueError(f"{name}: expected a static {label} library")
            expected = spec["libraries"][name]
            for group in target.get("compileGroups", []):
                definitions = {d["define"].split("=", 1)[0] for d in group.get("defines", [])}
                allowed_mpi = spec["mpi_distinct"] and expected == "mpi"
                if (definitions & SCIENTIFIC_DEFINITIONS or ("USE_MPI" in definitions and not allowed_mpi)
                        or "EIGEN_DONT_PARALLELIZE" not in definitions):
                    raise ValueError(f"{name}: incompatible {label} compile definitions")
                actual = compile_policy(group, spec["mpi_distinct"])
                if actual != expected and not (expected == "mpi" and actual.startswith("mpi")):
                    raise ValueError(f"{name}: incorrect {label} compile policy")
        for path in module_sources(spec):
            actual = owners[path]
            if sorted(actual) != sorted(libraries):
                raise ValueError(f"{path}: expected one {label} owner per policy {sorted(libraries)}, got {actual}")

        for target in targets.values():
            if target["type"] not in {"EXECUTABLE", "STATIC_LIBRARY", "OBJECT_LIBRARY"}:
                continue
            reached = {t["name"]: t for t in dependencies(target)}
            if target["name"] in libraries:
                forbidden = set(reached) & spec["forbidden"]
                if forbidden:
                    raise ValueError(f"{target['name']}: unrelated {label} dependencies {sorted(forbidden)}")
            selected = set(reached) & libraries
            if len(selected) > 1:
                raise ValueError(f"{target['name']}: mixed {label} variants {sorted(selected)}")
            if selected and target["type"] == "EXECUTABLE" and not spec.get("any_consumer"):
                library = by_name[next(iter(selected))]
                expected = {compile_policy(g, spec["mpi_distinct"]) for g in library.get("compileGroups", [])}
                if any(compile_policy(g, spec["mpi_distinct"]) not in expected
                       for g in target.get("compileGroups", [])):
                    raise ValueError(f"{target['name']}: incompatible {label} library {library['name']}")


def check_basis_ownership(build_dir: Path, config="", expected_source: Path = ROOT):
    check_policy_ownership(build_dir, config, expected_source, modules=("basis",))


def reachable(targets, target_id):
    """Every target in the build dependency graph of target_id, itself included.

    This is the build dependency graph, not a reconstructed linker command, so
    excluding something from it is intentionally stricter than excluding only
    directly compiled sources. Cycles terminate via seen."""
    pending, seen = [target_id], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        yield targets[current]
        pending.extend(d["id"] for d in targets[current].get("dependencies", []))


def compiled_sources(source_root, targets, target_id):
    """(owner, path) of every compiled source in the build graph of target_id."""
    for obj in reachable(targets, target_id):
        for source in obj.get("sources", []):
            if "compileGroupIndex" in source:
                yield obj["name"], (source_root / source["path"]).resolve()


def check_executable_sources(build_dir: Path, config="", expected_source: Path = ROOT,
                             allowed=EXECUTABLE_SOURCES) -> None:
    """An executable compiles no src/ source of its own outside `allowed`."""
    source_root, targets = read_configured_targets(build_dir.resolve(), config, expected_source)
    src = (source_root / "src").resolve()
    allowed = {(source_root / p).resolve() for p in allowed}
    for target in targets.values():
        if target["type"] != "EXECUTABLE":
            continue
        for source in target.get("sources", []):
            path = (source_root / source["path"]).resolve()
            if "compileGroupIndex" in source and path.is_relative_to(src) and path not in allowed:
                raise ValueError(f"{target['name']}: unowned implementation source {path}")


def check_link_archives(build_dir: Path, config="", expected_source: Path = ROOT) -> None:
    """No executable names the same static archive twice on its link line. A
    consumer that links a library another of its libraries already brings (a
    hand link of libmsym or libxc, or `basis` beside `integrals`) puts the
    archive there twice, and the linker warns and ignores the second."""
    _, targets = read_configured_targets(build_dir.resolve(), config, expected_source)
    for target in targets.values():
        if target["type"] != "EXECUTABLE":
            continue
        archives = [f["fragment"] for f in target.get("link", {}).get("commandFragments", [])
                    if f.get("role") == "libraries" and f["fragment"].endswith(".a")]
        repeated = sorted({a for a in archives if archives.count(a) > 1})
        if repeated:
            raise ValueError(f"{target['name']}: archives linked twice: {', '.join(repeated)}")


def check_dft_boundary(build_dir: Path, config="", expected_source: Path = ROOT, dft_targets=DFT_TARGETS,
                       sources=CORRELATED_SOURCES, forbidden_targets=CORRELATED_TARGETS) -> None:
    """The DFT targets reach no correlated-method source or target. planck-dft is
    always configured; the test targets are checked when the build has them."""
    source_root, targets = read_configured_targets(build_dir.resolve(), config, expected_source)
    by_name = {target["name"]: target_id for target_id, target in targets.items()}
    if dft_targets[0] not in by_name:
        raise ValueError(f"Missing DFT target: {dft_targets[0]}")
    roots = [(source_root / p).resolve() for p in sources]
    for name in (n for n in dft_targets if n in by_name):
        for obj in reachable(targets, by_name[name]):
            if obj["name"] in forbidden_targets:
                raise ValueError(f"{name}: forbidden correlated-method target {obj['name']}")
        for owner, path in compiled_sources(source_root, targets, by_name[name]):
            if any(path == r or path.is_relative_to(r) for r in roots):
                raise ValueError(f"{name}: forbidden correlated-method source {path} via {owner}")


def check_contracts(build_dir: Path, *, config: str = "", configured_only=False,
                    oracles=ORACLES, forbidden_sources=("src/dft/driver.cpp",),
                    expected_source: Path = ROOT) -> None:
    build_dir = build_dir.resolve()
    source_root, targets = read_configured_targets(build_dir, config, expected_source)
    by_name = {target["name"]: target_id for target_id, target in targets.items()}

    def target(target_id):
        return targets[target_id]

    command = ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1"]
    if config:
        command += ["-C", config]
    inventory = json.loads(subprocess.run(command, check=True, text=True, capture_output=True).stdout)
    tests = inventory["tests"]
    forbidden = {(source_root / p).resolve() for p in forbidden_sources}
    if not oracles:
        raise ValueError("Oracle contract selection is empty")
    for name in oracles:
        if name not in by_name:
            raise ValueError(f"Missing oracle target: {name}")
        obj = target(by_name[name])
        if obj["type"] != "EXECUTABLE" or len(obj.get("artifacts", [])) != 1:
            raise ValueError(f"{name}: expected an executable artifact")
        registrations = [t for t in tests if t["name"] == name]
        if len(registrations) != 1:
            raise ValueError(f"{name}: expected exactly one CTest registration")
        test = registrations[0]
        if any(p["name"] == "DISABLED" and p["value"] for p in test.get("properties", [])):
            raise ValueError(f"{name}: CTest registration is disabled")
        for owner, path in compiled_sources(source_root, targets, by_name[name]):
            if path in forbidden:
                raise ValueError(f"{name}: forbidden driver dependency {path} via {owner}")
        artifact = (build_dir / obj["artifacts"][0]["path"]).resolve()
        invocation = test.get("command", [])
        # CTest omits command when an executable has not been built. The early
        # configured-only gate checks graph/registration; the full gate must bind
        # the actual built artifact. It never treats absent binaries as coverage.
        if not configured_only and (not artifact.is_file() or not invocation):
            raise ValueError(f"{name}: build the oracle before checking its executable binding")
        if invocation and Path(invocation[0]).resolve() != artifact:
            raise ValueError(f"{name}: CTest invokes a different executable: {invocation[0]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--config", default="")
    parser.add_argument("--configured-only", action="store_true")
    args = parser.parse_args()
    try:
        check_lookup_ownership(args.build_dir, config=args.config)
        check_policy_ownership(args.build_dir, config=args.config)
        check_dependency_isolation(args.build_dir, config=args.config)
        check_executable_sources(args.build_dir, config=args.config)
        check_dft_boundary(args.build_dir, config=args.config)
        check_link_archives(args.build_dir, config=args.config)
        check_contracts(args.build_dir, config=args.config, configured_only=args.configured_only)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Build contract failed: {exc}", file=sys.stderr)
        return 1
    mode = "configured graph/registration" if args.configured_only else "built target/test binding"
    print(f"Validated lookup/basis/integral/symmetry/RI ERI/transforms/solvation/gradient/io/SCF/population/bsse/MP2/opt-freq/DFT/CC ownership, external dependency isolation, the DFT/post-HF boundary, single archives on every link line, and {len(ORACLES)} oracle boundaries ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
