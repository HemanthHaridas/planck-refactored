# How independent builds own artifacts and locate runtime resources

Each build directory owns its configured headers, extracted dependency sources,
dependency build/install trees, generated CC kernels, and default runtime directory.
Only pinned source archives are shared when `PLANCK_DEPENDENCY_CACHE` names a common
cache. This addresses B4 in the [infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).
CMake 3.24 or newer is required.

## Artifact ownership

| Artifact | Location and owner |
| --- | --- |
| Configured resource headers | `<build>/generated/include/planck/config/` |
| Generated CC kernels | `<build>/generated/cc/` |
| Extracted upstream sources | `<build>/external/sources/<dependency>-<revision>/` |
| ExternalProject stamps, build outputs, installed libraries | `<build>/external/<dependency>/` |
| Pinned source archives | `PLANCK_DEPENDENCY_CACHE`, default `<build>/_source-cache` |
| Uninstalled license and encrypted Boys cache | `PLANCK_BUILD_RUNTIME_DIR`, default `<build>/runtime` |

All consumers include the new `planck/config/` namespace. An ignored legacy
`src/base/basis.h` cannot shadow it through `types.h`'s quoted include search.
Legacy generated headers and `src/external` artifacts are left in place but are
not consumed by the new build. No cleanup of developer artifacts is automatic.
Dependency package-registry export is disabled so build-specific paths are not
published into the user's CMake registry.

## Shared sources and offline builds

[PlanckDependencySources.cmake](../cmake/PlanckDependencySources.cmake) prepares
pinned sources at configure time. Git dependencies are fetched at exact commit
IDs and exported as archives; Eigen uses its versioned archive and a fixed SHA-256.
The cache holds sources, not compiler-specific libraries. Each new configuration
compiles its own dependencies; subsequent builds within that configuration are
incremental. Sharing compiled outputs across configurations is deliberately outside
this contract.

Archive publication uses a per-archive lock and temporary file/rename. Completed
archives are not rewritten. Git archive digests are stored and checked on reuse to
detect damaged cache entries; the initial commit is verified against the pin. The
cache is trusted local build input, not an authenticated distribution channel.
Keep the archive and its `.sha256` sidecar together when copying the cache. Lock
files are writable metadata; archive contents remain immutable. Upstream sources
are extracted separately for each build because upstream configuration can write
into its own source tree.

```sh
# Prepare sources online, including D3/D4 and their nested dependencies.
cmake -S . -B build-a -DCMAKE_BUILD_TYPE=Release \
  -DPLANCK_DEPENDENCY_CACHE=/path/to/planck-source-cache

# Another configuration reuses those archives without network access.
cmake -S . -B build-b -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=OFF \
  -DPLANCK_DEPENDENCY_CACHE=/path/to/planck-source-cache \
  -DPLANCK_DEPENDENCIES_OFFLINE=ON
cmake --build build-b --parallel 4
```

Populate the cache with the options needed offline. If Fortran is unavailable
during population, D3/D4 disable themselves and their archives are not prepared.
Offline mode reports the missing dependency and cache path rather than fetching.
Corrupt/incomplete archives also fail explicitly; they are not silently replaced.
To repair an entry, move the damaged archive and sidecar aside, then populate it
again from the pinned source.

Existing Git checkouts can seed the cache without a network fetch. Set
`PLANCK_DEPENDENCY_SEEDS` to a directory containing repositories (or symlinks to
repositories) named `libmsym`, `libxc`, `libecpint`, `dftd3`, `dftd4`, `mctc-lib`,
`toml-f`, `multicharge`, and `mstore`. Each repository must contain the pinned
commit. Only committed content is exported; working-tree modifications are ignored.
Copy the verified `eigen-3.4.0.tar.gz` into the cache separately. The existing
`FETCHCONTENT_SOURCE_DIR_EIGEN` override remains available for development; a
caller-supplied source tree is outside the private-extraction guarantee.

D3's mctc-lib/toml-f and D4's multicharge/mstore inputs follow the same cache
contract. D4 consumes the mctc-lib installed by the **same build's** D3 target.
Nested FetchContent runs disconnected with explicit source directories; upstream
test targets are disabled. Dependency pins and numerical options are unchanged.

## Resource discovery and relocation

| Execution context | Basis default | License | Encrypted Boys cache |
| --- | --- | --- | --- |
| Configured build directory (or standard Debug/Release subdirectory) | `<source>/basis-sets` | `<build runtime>/license.json` | `<build runtime>/boys_cache` |
| Installed executable in `<prefix>/bin` | `<prefix>/share/basis-sets` | `<prefix>/license.json` | `<prefix>/boys_cache` |

[resource_paths.h](../src/base/resource_paths.h) locates the actual executable,
resolving symlinks, rather than inferring a prefix from the working directory or
`argv[0]`. Linux and macOS use OS executable discovery; the Windows path exists
but is not qualified here. An executable copied outside its configured build
directory or an installation's `bin` directory fails with an explicit diagnostic.
Custom runtime output directories/configuration names are not covered by this
initial contract. `cmake --install --prefix` and moving an installation preserve
discovery because installed paths are executable-relative, not compiled prefixes.

`BASIS_PATH` remains the explicit basis override. There is no environment override
for license or cache paths. The production loader still verifies signatures and
expiry, decrypts authenticated blobs, and applies its existing freshness policy.
Dependency offline mode does not change that separate Boys runtime policy.

For an uninstalled build, provision the issued license in `<build>/runtime`, or
configure `-DPLANCK_BUILD_RUNTIME_DIR=/existing/runtime` to select an existing
directory containing `license.json`. CI writes its secret into `build/runtime`
and no longer sets the install prefix to the checkout merely to run CTest. The
early CI jobs provision no license. CTest retains its source basis override.

CMake never copies or installs licenses or encrypted runtime caches. Install the
issued license separately at the destination. The `RuntimeData` install component
ships basis files and `share/doc/planck/libecpint-LICENSE` from the current private
dependency source tree. Full installation also installs production executables;
the resource probe is excluded unless the `BuildIsolationTests` component is
explicitly requested.

## Verification

`planck-resource-paths` exercises the production getters and signature verifier:
build-tree defaults, component installation, relocation, paths containing spaces,
symlinks, basis overrides, missing/invalid licenses, and unsupported executable
placement. It does not require a private license. `planck-dependency-sources`
checks concurrent archive publication, offline cache reuse, seed working-tree
isolation, damaged-cache rejection, and independent mutable source trees.
Both tests are included in the strict early native CI selection.

```sh
cmake --build build --target planck-resource-paths
ctest --test-dir build --output-on-failure \
  -R '^planck-(resource-paths|dependency-sources)$'
```

## Local qualification on 2026-12-05

Two clean Release build trees, `build-b4-serial` and `build-b4-openmp`, used GCC 15,
different install prefixes, OpenMP off/on, and dispersion off/on. Their builds ran
concurrently. Both used one source archive cache, seeded from the previously pinned
Git checkouts and Eigen archive. All five external libraries and D3/D4's nested
sources built offline. Reconfiguring the OpenMP build with an empty seed path also
passed in offline mode. The original ignored source headers and cached archive
hashes remained unchanged; dependency include paths and libraries were private to
each build.

Both strict native selections passed all 13 tests with no license at the configured
runtime path. The OpenMP runtime was temporarily moved aside for that gate and
restored afterward. The selection includes five behavioral cache tests and the
resource relocation/signature fixture. The final Python selection passed all 150
tests; all 16 generator compiler checks also passed. Actionlint 1.7.12 accepted both adjusted
workflows, and whitespace/link checks passed. ShellCheck was unavailable.

The OpenMP/dispersion-enabled configuration built `hartree-fock` and `planck-dft`.
Using the existing issued license/cache through the new build-runtime directory,
these six current-manifest cases passed without skips or tolerance changes:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 tests/run_regressions.py \
  --build-dir build-b4-openmp --suite all \
  --case h2_rmp2_sto3g --case hi_rhf_def2svp_ecp --case water_spherical_ccsd_sto3g \
  --case water_rks_b3lyp_d3bj_sto3g --case water_rks_b3lyp_d4_sto3g \
  --case water_rks_r2scan_d4_631gd
```

The licensed `planck-boys-vec` CTest passed from the build tree. Full
`cmake --install --prefix` succeeded, shipping both scientific executables and an
exact copy of the pinned libecpint license notice, without installing a private
license or the test probe. After moving that installation, its HF/MP2 and DFT/D4
executables passed the existing `h2_rmp2_sto3g` and `water_rks_b3lyp_d4_sto3g`
checks from another working directory with `BASIS_PATH` unset. Checks used the
runner's current PySCF reference overrides as well as manifest expectations.

This qualifies the local macOS/GCC configuration and resource relocation on that
machine. Hosted Linux, Windows, MPI, custom output directories, and redistribution
to machines with different system runtime libraries remain unqualified. This work
does not claim performance changes or alter the licensed Boys cache freshness policy.
