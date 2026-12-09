#!/usr/bin/env python3
"""Check configured oracle boundaries, without parsing handwritten CMake lists.

Positive implementation requirements are exercised by linking and running the
native oracle tests. This checks target/test identity and the static policy that
detached oracles must not depend on the DFT workflow driver, even through libraries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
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


def check_contracts(build_dir: Path, *, config: str = "", configured_only=False,
                    oracles=ORACLES, forbidden_sources=("src/dft/driver.cpp",),
                    expected_source: Path = ROOT) -> None:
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
    references = {t["id"]: t for t in matches[0]["targets"]}
    by_name = {t["name"]: t["id"] for t in references.values()}
    loaded = {}

    def target(target_id):
        if target_id not in loaded:
            loaded[target_id] = json.loads((reply / references[target_id]["jsonFile"]).read_text())
        return loaded[target_id]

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
        check_contracts(args.build_dir, config=args.config, configured_only=args.configured_only)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Build contract failed: {exc}", file=sys.stderr)
        return 1
    mode = "configured graph/registration" if args.configured_only else "built target/test binding"
    print(f"Validated {len(ORACLES)} oracle boundaries ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
