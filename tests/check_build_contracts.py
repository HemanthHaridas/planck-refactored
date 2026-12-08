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

ISOLATED_TARGETS = (
    "planck_elements", "planck_boys_loader", "planck-resource-paths",
    "planck-boys-vec", "planck-cc-tensor-validation", "planck-cc-tensor-index",
    "planck-cc-gemm-contract", "planck-cc-ucc-denominator", "planck-cc-arbitrary-solver",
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


def basis_compile_policy(group):
    definitions = {d["define"].split("=", 1)[0] for d in group.get("defines", [])}
    flags = " ".join(f["fragment"] for f in group.get("compileCommandFragments", []))
    compiler_openmp = bool(re.search(
        r"(?:-fopenmp|-qopenmp|-fiopenmp|[/-]Q(?:i)?openmp|[/-]openmp)(?:[=: ]|$)", flags))
    if "USE_OPENMP" in definitions:
        if not compiler_openmp:
            raise ValueError("Basis policy enables OpenMP loops without compiler OpenMP")
        return "openmp"
    return "openmp_runtime" if compiler_openmp else "serial"


def check_basis_ownership(build_dir: Path, config="", expected_source: Path = ROOT):
    """Each basis policy owns one copy; consumers must select one compatible policy."""
    source_root, targets = read_configured_targets(build_dir, config, expected_source)
    directory = source_root / "src/basis"
    expected = {p.resolve() for p in directory.glob("*.cpp")}
    if not expected:
        raise ValueError("Basis source selection is empty")
    by_name = {t["name"]: t for t in targets.values()}
    policies = {"planck_basis_" + p: p for p in ("serial", "openmp", "openmp_runtime")}
    libraries = set(policies) & set(by_name)
    if not libraries:
        raise ValueError("Missing basis implementation libraries")
    owners = {p: [] for p in expected}
    forbidden_definitions = {"USE_MPI", "USING_Libxc", "PLANCK_CC_MAXORDER", "PLANCK_CC_UCC",
                             "PLANCK_CC_DRESS_OPERATORS", "PLANCK_CC_ARBITRARY_LOWER_RANKS"}
    for target in targets.values():
        name = target["name"]
        for source in target.get("sources", []):
            if "compileGroupIndex" not in source:
                continue
            path = (source_root / source["path"]).resolve()
            if path in owners:
                owners[path].append(name)
            elif path.is_relative_to(directory) or name in libraries:
                raise ValueError(f"{name}: unexpected basis implementation source {path}")
        if name in libraries:
            if target["type"] != "STATIC_LIBRARY":
                raise ValueError(f"{name}: expected a static basis library")
            for group in target.get("compileGroups", []):
                definitions = {d["define"].split("=", 1)[0] for d in group.get("defines", [])}
                if definitions & forbidden_definitions or "EIGEN_DONT_PARALLELIZE" not in definitions:
                    raise ValueError(f"{name}: incompatible basis compile definitions")
                if basis_compile_policy(group) != policies[name]:
                    raise ValueError(f"{name}: incorrect basis compile policy")
    for path, actual in owners.items():
        if sorted(actual) != sorted(libraries):
            raise ValueError(f"{path}: expected one basis owner per policy {sorted(libraries)}, got {actual}")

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

    forbidden_dependencies = {"libmsym", "libxc", "libecpint_ep", "dftd3_ep", "dftd4_ep",
                              "planck_boys_loader", "planck_cc_generated"}
    for target in targets.values():
        if target["type"] not in {"EXECUTABLE", "STATIC_LIBRARY", "OBJECT_LIBRARY"}:
            continue
        reached = {t["name"] for t in dependencies(target)}
        if target["name"] in libraries:
            forbidden = reached & forbidden_dependencies
            if forbidden:
                raise ValueError(f"{target['name']}: unrelated basis dependencies {sorted(forbidden)}")
        selected = reached & libraries
        if len(selected) > 1:
            raise ValueError(f"{target['name']}: mixed basis variants {sorted(selected)}")
        if selected and target["type"] == "EXECUTABLE":
            library = next(iter(selected))
            if any(basis_compile_policy(g) != policies[library] for g in target.get("compileGroups", [])):
                raise ValueError(f"{target['name']}: incompatible basis library {library}")


def check_contracts(build_dir: Path, *, config: str = "", configured_only=False,
                    oracles=ORACLES, forbidden_sources=("src/dft/driver.cpp",),
                    expected_source: Path = ROOT) -> None:
    build_dir = build_dir.resolve()
    source_root, targets = read_configured_targets(build_dir, config, expected_source)
    by_name = {target["name"]: target_id for target_id, target in targets.items()}

    def target(target_id):
        return targets[target_id]

    def dependency_sources(target_id):
        # This is the build dependency graph, not a reconstructed linker command.
        # Requiring the whole graph to exclude the driver is intentionally stricter
        # than excluding only directly compiled sources. Cycles terminate via seen.
        pending, seen = [target_id], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            obj = target(current)
            for source in obj.get("sources", []):
                if "compileGroupIndex" in source:
                    yield obj["name"], (source_root / source["path"]).resolve()
            pending.extend(d["id"] for d in obj.get("dependencies", []))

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
        for owner, path in dependency_sources(by_name[name]):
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
        check_basis_ownership(args.build_dir, config=args.config)
        check_dependency_isolation(args.build_dir, config=args.config)
        check_contracts(args.build_dir, config=args.config, configured_only=args.configured_only)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Build contract failed: {exc}", file=sys.stderr)
        return 1
    mode = "configured graph/registration" if args.configured_only else "built target/test binding"
    print(f"Validated lookup/basis ownership, external dependency isolation, and {len(ORACLES)} oracle boundaries ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
