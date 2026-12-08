# A1 build ownership: status, implementation, and remaining scope

## Current status

**As of 2026-12-08, A1 is partially complete.** Lookup and external-dependency
ownership are published and locally qualified. Basis ownership is committed on
`codex/basis-libraries` and locally qualified; it is not yet published. Integral
ownership is committed on top of it and locally qualified.

| Slice | Implementation and publication | Qualification |
| --- | --- | --- |
| Lookup libraries | `f45ff49f`, draft [PR #199](https://github.com/HemanthHaridas/planck-refactored/pull/199), stacked on #198 | Completed locally, including molecular and MPI gates |
| External dependency ownership | `6b02b9e6`, draft [PR #200](https://github.com/HemanthHaridas/planck-refactored/pull/200), stacked on #199 | Completed locally: full build, 192 Python tests, both 13-test native subsets, 102 CTests and 297 core cases at one/four threads, eleven generated-CC cases, and two MPI cases |
| Basis implementation ownership | Committed on `codex/basis-libraries`, unpublished | Completed locally: preprocessing, all 98 targets, 202 Python tests, both native subsets, 102 CTests and 297 core cases at one/four threads, eleven generated-CC cases, and two MPI cases |
| Integral implementation ownership | Committed on `codex/basis-libraries`, unpublished | Completed locally: variant and library preprocessing, command comparison, full build, 209 Python tests, both native subsets, 102 CTests and 297 core cases at one/four threads, eleven generated-CC cases, and two MPI cases |
| Symmetry and other scientific ownership | Not implemented | Symmetry is next; its variant analysis is done (below) |

These are bounded slices of
[the infrastructure/design scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).
The earlier proposal for one universal `planck_core` is superseded: actual
source dependencies and compile variants determine which objects can be shared.
No teaching-value constraint limits the resulting boundaries. The current step is
the symmetry extraction, which follows the integral extraction.

The lookup and external-dependency slices are pushed and published for review;
neither is merged. Basis and integral ownership are committed locally and not yet pushed.

## External dependency ownership — locally qualified and published

**Problem.** Directory-wide `link_libraries` made unrelated targets inherit
OpenSSL, BLAS/LAPACK, ECP, and D3/D4 requirements. Raw libmsym/libxc archive paths,
include directories, and `add_dependencies` were repeated at each consumer. A
missing ordering declaration could fail a fresh build while an existing install
hid it. Global Eigen macros also reached code that never included Eigen.

**How it was found.** CMake File API target graphs, exported compile commands,
link commands, and active source ownership were inspected against `f45ff49f`.
Only 42 targets compile ECP implementation and four compile dispersion, but all
92 targets declared after those global settings inherited both packages. Even the
generated CC library acquired unrelated external build dependencies. Header
dependency inspection supplements source/symbol inspection because a compile-time
header dependency can exist without an archive symbol reference.

**Solution.** [PlanckTargetDependencies.cmake](../cmake/PlanckTargetDependencies.cmake)
defines `planck_eigen`, imported `planck_msym`/`planck_xc`, and
`planck_dispersion`. Consumers declare their dependencies next to their targets:

- `planck_eigen` carries Eigen's include path, `EIGEN_DONT_PARALLELIZE`, and the
  optional `EIGEN_USE_BLAS`/`BLAS::BLAS` requirement. Generated and handwritten
  scientific objects keep the same Eigen policy; non-Eigen targets lose it.
- Imported libmsym/libxc targets carry their headers, archives, and external-build
  ordering. The libmsym install archive is declared as a build byproduct too.
- ECP consumers explicitly link `ecpint`. Only dispersion consumers link the
  conditional D3/D4 interface. D4 still depends on `multicharge`, which owns its
  `mctc_lib` and LAPACK requirements, preserving static link order.
- OpenSSL remains private to the Boys loader, with static link requirements
  propagated to consumers. No root directory-wide link settings remain; a CMake
  guard rejects their reintroduction.
- Evaluated graph checks reject scientific external-build dependencies on small
  lookup/CC targets, including dependencies hidden behind an intermediate library.

**Blast radius.** Compile/include and link commands for all 95 primary Planck
targets change, requiring a normal rebuild. Compiler/optimization, MPI/OpenMP,
and CC flags are unchanged; Eigen macros change only on ten non-Eigen targets.
Archive selection and dependency build order change, including removal of Fortran
runtime links from unrelated executables. Numerical C++ sources, inputs, reference
values, and tolerances are unchanged. This does not yet consolidate scientific
implementation lists or remove build-path includes in the symmetry headers.

| Evaluated dependency footprint | Lookup milestone | Scoped dependencies |
| --- | ---: | ---: |
| Targets receiving ECP include requirements | 92 | 42 |
| Targets receiving D3 or D4 include requirements, each | 92 | 4 |
| Executables linking crypto | 92 | 58 |
| Executables linking the Fortran runtime | 91 | 4 |
| Targets receiving Eigen compile policy | 95 | 85 |

These are configured requirements, not measured runtime load or binary-size
reductions. The linked HF binary has no direct Fortran runtime dependency; DFT
retains it for dispersion. Source ownership remains eight lookup compilations and
1,264 total handwritten production compilations.

### Qualification of external dependency ownership

Evidence is retained under `build/a1-dependencies-validation/`. Each row describes
this slice; the completed lookup milestone's evidence is recorded separately below.

| Gate | Current result |
| --- | --- |
| Full primary build, two compiler jobs | All 95 Planck targets passed; 5,246.45 s |
| Strict Python selection | 192 passed in 31.70 s; no skips or expected failures |
| Unlicensed native variants | All 13 tests passed in each true-serial/D3-D4-off and OpenMP/D3-D4-on configuration |
| Full non-regression CTest suite | All 102 passed at one thread (519.28 s) and four threads (508.53 s), without skips |
| Core molecular regressions | All 297 passed at one thread (1,011.02 s) and four threads (420.53 s), without skips |
| Selected generated-CC molecular regressions | All eleven passed in 24.31 s, without skips |
| Serial versus two-rank MPI | RHF and DFT smoke cases passed in 2.62 s |

The full rebuild reflects changed command lines across the project. Its time is
not a before/after clean-build speedup measurement. Only the selected native
targets were rebuilt in the two auxiliary build trees; all enabled targets were
rebuilt in the primary tree. Tests and builds run sequentially.

Structural verification passed:

- All 95 target source inventories and 106 generated CC source/header hashes are
  unchanged. All 1,461 compile commands preserve non-include options, including
  per-test `-UNDEBUG` and per-source definitions, except the intended removal of
  Eigen macros on ten non-Eigen targets.
- Inspection of 1,461 active object dependency files found no missing external
  header-install ordering edges. D4 archive order remains valid for all consumers.
- Six new CMake fixture tests cover interface isolation, BLAS on/off, fresh
  imported headers/archives, conditional dispersion, forbidden global links, and
  transitive dependency leakage. Evaluated ownership, isolation, and eleven
  oracle-binding checks pass.
- A final reconfigure preserved all 190 compile-flag/link-command files. The
  OpenMP native tree's license was restored after its unlicensed gate.

**Provisioning incident.** The first licensed CTest attempt required a Boys cache
fetch and failed when the sandbox denied DNS resolution. A Boys check passed with
network access and then passed inside the sandbox using the cache. Both full CTest
runs subsequently passed. The failed attempt is retained separately; no source,
cache policy, reference, or tolerance changed to obtain those passes. MPI ran
outside the sandbox to permit OpenMPI's local socket binding.

The retained native configurations use `PLANCK_EIGEN_BLAS=ON`; the pure-Eigen
interface is covered by a compiled fixture, not a second full molecular regression
suite. BLAS/LAPACK discovery remains a configure-time requirement even when a
particular target has no link dependency on those packages. Hosted Linux and other
platforms remain unqualified. The core runs inherit one/four threads except for
two CASSCF cases that explicitly pin their own one/four-thread comparison.

## Lookup-library milestone — completed

| Target | Owns | Dependencies and consumers |
| --- | --- | --- |
| `planck_elements` | `lookup/elements.cpp` | Standard C++ only; element-only consumers can link this archive directly. |
| `planck_boys_loader` | Seven `lookup/loader/*.cpp` implementations | Private `OpenSSL::Crypto` and platform dynamic-loader libraries; used directly by resource verification. |
| `planck_lookup` | An interface target, no objects | Links both static libraries for scientific consumers that need both APIs. |

[PlanckLookup.cmake](../cmake/PlanckLookup.cmake) owns the implementation lists.
Fifty-seven scientific/test consumers now link `planck_lookup` instead of copying
`LOOKUP_SRC` into executable declarations. The auxiliary-basis test selects
`planck_elements`; resource verification selects `planck_boys_loader`. Static
archive extraction includes only objects needed by each executable. The internal
archives do not become separately installed runtime libraries.

The lookup libraries do not acquire BLAS/LAPACK, libecpint, dispersion, libxc, MPI,
or OpenMP build dependencies. The Boys loader owns its crypto and dynamic-loader
link requirements explicitly. The lookup milestone initially retained legacy
global links for scientific executables; the current slice above removes those.

### Lookup problem and how it was found

Executable source lists duplicated lookup implementations and their dependencies
throughout `CMakeLists.txt`. Updating a source list or dependency required updating
many consumers, and full builds repeatedly compiled identical implementation.

The lookup milestone's baseline CMake File API graph and exported compile commands
were inspected before editing. That primary Release build had 92 Planck executables, generated
rank-4 RCC/UCC kernels, derived dressing, MPI/OpenMP, and D3/D4 enabled. Excluding
third-party targets and generated CC sources, it requested 1,715 compile actions
for 118 distinct production files. Eight lookup implementation files accounted
for 459 actions: 57 full copies, two resource-verification sources, and one
element-only source.

Include and conditional-compilation inspection found a cycle-free boundary.
These sources use standard C++, OpenSSL, platform loading, and build/runtime path
headers; they do not include scientific state, Eigen, MPI wrappers, or OpenMP
algorithms. The old consumers nevertheless supplied differing MPI/OpenMP/libxc
and CC definitions. All 48 distinct source/definition variants were preprocessed
with the configured GCC 15 toolchain and matched the shared-library versions.
This establishes why sharing is valid for this boundary; it is not a reason to
share scientific objects with different definitions.

### Lookup solution and blast radius

Two static implementation libraries and one interface target replace repeated
lookup source ownership. `planck-build-contracts` now also checks that each source
under the two lookup implementation directories has exactly one expected static
library owner. It rejects omitted or multiply compiled sources and scientific
compile variants on these libraries. Four CMake fixture tests exercise those
failures using evaluated metadata, without parsing handwritten executable lists.

The affected consumers include HF/DFT/MPI front ends, numerical oracle targets,
resource verification, and auxiliary-basis loading. Runtime path discovery,
license verification, cache freshness, Boys dispatch, scientific algorithms,
public entry points, and tolerances are unchanged. Each executable still has its
own loader state; the archive is not a shared runtime singleton.

At the lookup milestone, existing scientific compile flags stayed byte-identical.
Only the resource test's
flags lose an unnecessary OpenSSL header-search path. Generated CC objects are
outside the ownership change, and their 106 generated source/header files match
the previous B6 hashes. The full build refreshed older generated objects because some prerequisite
headers and generated-file timestamps changed earlier in the stack. Those objects
are now current.

Future source changes that introduce MPI/OpenMP, scientific state, or new
conditional behavior into lookup code must revisit this boundary. Current guards
check source ownership and target variants; they do not prove semantic
independence for arbitrary future C++ changes. Resource configuration remains
private to each build, so archives must not be copied across build directories.

### Lookup measurements and completed local evidence

Lookup qualification configuration: macOS, GCC 15, Release, primary build described above.
Artifacts and exact inventories are retained under `build/a1-validation/`.

| Measurement | Before | After |
| --- | ---: | ---: |
| Lookup compile actions | 459 | 8 |
| All handwritten production compile actions | 1,715 | 1,264 |
| Distinct handwritten production files | 118 | 118 |
| Planck executables | 92 | 92 |
| Planck static libraries | 1 | 3 |
| Representative clean lookup compilations | 27 | 8 |
| Representative clean compile time, sequential | 14.58 s | 4.36 s |
| Maximum compiler resident memory in that replay | 261.3 MiB | 260.7 MiB |

The clean compile replay used actual exported commands for `hartree-fock`,
`planck-mpi`, `planck-boys-vec`, `planck-resource-paths`, and
`planck-aux-basis-load`, writing fresh objects into isolated measurement directories.
The after measurement compiled the eight shared sources once, sufficient for
those same consumers. These are affected-source compile timings, excluding
archive creation, linking, and dependencies. They are not whole-build speedups or
clean hosted-build timings. The configured production compile count falls by
451 actions (26.3%); actual wall-time savings depend on the selected targets and
whether unchanged objects are reused.

Completed local evidence (2026-12-05 through 2026-12-07):

- The normal full build passed in 749.01 s with two compiler jobs, including all
  92 enabled Planck executables and three static libraries. This includes the
  earlier generated-CC refresh and is not a clean before/after build comparison.
- All 102 non-regression CTests passed at `OMP_NUM_THREADS=1` (568.49 s)
  and at four threads, without skipped tests. The four-thread gate completed in
  two segments: 58 tests before a session interruption and the remaining 44
  after resuming (420.26 s for that second segment).
- All 297 core regression cases passed at one thread (1,000.35 s) and four
  threads (436.51 s), with no failures or skips.
- Both thirteen-test native subsets passed without a runtime license: true serial
  with D3/D4 off, and OpenMP with D3/D4 on. The OpenMP tree's existing license was
  temporarily moved for the gate and restored afterward.
- Eleven selected generated-CC molecular cases passed (26.32 s), covering
  rank-3/rank-4 RCC, UCC2/3/4, lambda, spherical basis, and perturbative triples.
- RHF and DFT MPI smoke cases passed (3.16 s), comparing serial and two-rank
  energies. OpenMPI required execution outside the sandbox because the sandbox
  denied local socket binding; the initial launch failures were environmental.
- All 48 source/definition preprocessing comparisons matched.
- All 186 strict Python checks passed, including the four new ownership fixtures
  and the existing B3 library-extraction/misrouting checks, with no skips or
  expected failures.
- Configured ownership and eleven detached-oracle boundary checks passed.
- Existing scientific target flag files are unchanged; no numerical C++ source,
  reference value, or tolerance was edited.

These gates qualify this lookup extraction locally. Hosted Linux and other
platform qualification remain separate; local results do not establish hosted CI
success. The serial/OpenMP native subsets do not establish a full serial molecular
regression gate, and the two MPI cases do not cover every distributed algorithm.

## Reproducing the gates

Use a configured build with its dependencies and runtime resources provisioned as
in [README.md](../README.md). Run these commands sequentially; the full build can
refresh unrelated objects whose prerequisites changed earlier in the stack.

```sh
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel 2
python3 tests/check_build_contracts.py --build-dir build --config Release
# Use the Python environment containing the documented test extras.
python3 tests/run_unlicensed_checks.py python
for threads in 1 4; do
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1 \
        ctest --test-dir build --output-on-failure --no-tests=error -E '^planck-regression-'
done
for threads in 1 4; do
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1 \
        python3 tests/run_regressions.py --build-dir build --suite core
done
```

The unlicensed serial/OpenMP configurations use the explicit native runner from
[CI.md](CI.md). Their runtime directories must contain no license during that gate.
Keep compiled artifacts private to each configuration. Tests of configurations
that are not available locally remain explicit qualification gaps.

For the retained serial/OpenMP build trees, reconfigure each before its native
gate and run them sequentially:

```sh
cmake -S . -B build-b4-serial
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 tests/run_unlicensed_checks.py native --build-dir build-b4-serial --jobs 2
cmake -S . -B build-b4-openmp
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    python3 tests/run_unlicensed_checks.py native --build-dir build-b4-openmp --jobs 2
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    python3 tests/run_regressions.py --build-dir build --suite all \
        --case water_rhf_mpi_smoke --case water_dft_mpi_smoke
```

The retained serial tree disables OpenMP and D3/D4; the OpenMP tree enables
D3/D4. These native subsets test build/link and resource behavior, not a complete
serial scientific regression suite. The primary licensed regression gate provides
the molecular checks. The selected MPI cases compare serial and two-rank energies.

## Integral implementation ownership — current slice

**Status.** Committed on `codex/basis-libraries` on top of the basis commit
`b30039cb`, and locally qualified: every gate below passed.

**Problem at this slice's baseline.** Seven integral implementations were compiled
379 times across 57 targets: the five engine files (OS, HGP, Rys, screening, shell
pairs) and `rys_roots.cpp` in 56–57 targets each, and `ecp.cpp` in 42. Forty-two
consumers also linked `ecpint`, so every source they compiled received libecpint
include paths although only `ecp.cpp` includes libecpint.

**How it was found.** Read-only analysis of the existing build tree, with evidence
under `build/a1-integral-analysis/`:

- `integral-symmetry-analysis.json`: compile multiplicity and definition/OpenMP
  groups per source; strong project-symbol definitions and references from the HF
  objects (`nm`), giving the dependency graph and its strongly connected
  components; and the conditional identifiers in each source's actual header
  closure (`.o.d` files).
- `preprocessing.json`: all 131 full command variants of the 16 integral and
  symmetry sources preprocessed with GCC 15 and compared with a narrowed command
  per policy.
- `consumer-policies.json`: each of the 57 consumers' policy, ECP use, and engine
  set, read from its pre-migration compile commands.

The symbol graph has one cycle, HGP ↔ screening (`schwarz_table_hgp` and
`HeadGordonPople::_contracted_eri_elem`). Rys calls OS, HGP, screening, and
`rys_roots`; OS calls `rys_roots`. Outside the module, the engines reference only
the Boys entry points (defined in `lookup/loader/orchestrator.cpp`, i.e.
`planck_boys_loader`), and `ecp.cpp` only libecpint and element lookup. Symmetry
depends on integrals (OS overlap, shell pairs, engine elements) but not the
reverse, so it is a separate, later slice.

Unlike basis, MPI is a real variant here. `base/mpi_env.h` is in the header
closure of `os`, `hgp`, and `rys`, and `USE_MPI` changes their preprocessed
output (rank striping and `allreduce` in the conventional ERI builds). Distinct
preprocessed outputs per source:

| Sources | Distinct outputs |
| --- | --- |
| `os.cpp`, `hgp.cpp`, `rys.cpp` | Three: serial (= compiler OpenMP only), OpenMP, MPI |
| `ecp.cpp` | Two: serial, OpenMP (MPI identical to OpenMP) |
| `screening.cpp`, `shellpair.cpp`, `rys_roots.cpp` | One under every policy |
| `os_symm`, `hgp_symm`, `rys_symm` (symmetry slice) | Two: serial, OpenMP (MPI identical) |
| Other six symmetry sources | One |

All 131 variants matched their narrowed policy command; `USING_Libxc` and the
`PLANCK_CC_*` definitions other than spin adaptation never reach these sources.

**Solution.** `cmake/PlanckBasis.cmake` became
[PlanckPolicyLibraries.cmake](../cmake/PlanckPolicyLibraries.cmake): one helper
creates a static library per module and policy on first use, and each module is a
`planck_link_<module>(consumer policy)` function on top of it.

| Library | Policies | Notes |
| --- | --- | --- |
| `planck_integrals_<policy>` | serial, openmp, openmp_runtime, mpi | OS, HGP, Rys, screening, shell pairs in one archive (the HGP/screening cycle and Rys's callers); links `planck_boys_loader` privately |
| `planck_ecp_<policy>` | serial, openmp, openmp_runtime | MPI consumers use the OpenMP library; libecpint is a private requirement |
| `planck_rys_roots` | one copy | Identical under every policy; the Rys-roots test links it alone, without the Boys loader's OpenSSL link |

The `mpi` policy adds `USE_MPI` and links `MPI::MPI_CXX`, plus the OpenMP policy
when OpenMP is enabled. `planck_link_basis` is unchanged in behaviour. All 57
consumers were rewritten from `consumer-policies.json`
(`rewrite_consumers.py`); the `INT_SRC` glob and the 42 consumer `ecpint` links
are gone, so only the three ECP libraries receive libecpint headers.

`check_build_contracts.py` generalizes the basis check into
`check_policy_ownership` over four modules (basis, integral, ECP, Rys roots),
keeping the basis error messages. It requires one owner per source per policy;
rejects unexpected, duplicated, or omitted sources and mixed variants through
intermediate libraries; checks each library's policy and forbidden definitions
(`USE_MPI` only on `planck_integrals_mpi`); requires consumers' compile groups to
match their library's policy, with MPI distinct only where the module depends on
it; and forbids unrelated external builds (libecpint only on ECP, the Boys loader
only on the engines). `planck_rys_roots` joins the isolated targets. Seven fixtures
in `tests/test_integral_build_ownership.py` build and run serial consumers with
OpenMP on and off and reject an MPI consumer on OpenMP engines, a missing engine
source, a duplicated Rys-roots copy, `USE_MPI` on an ECP library, and libecpint on
the engines. The strict Python selection grows to 209.

**Command comparison.** After reconfiguring, every pre-migration compile command
is accounted for (`command-comparison.json`): 379 integral commands removed, 24
library commands added, 657 identical, 491 in 41 targets that lose only the
libecpint include paths, and 95 `planck-mpi` commands whose system includes are
reordered (open-mpi before dftd3/dftd4, which share no header names). Nothing
else differs. Handwritten production compilation falls from 976 to 621 actions.

One unrelated difference is excluded from that comparison: every target now has
`-arch arm64`. CMake 4.2 adds the host architecture when
`sysctl -q hw.optional.arm64` succeeds at configure time
(`Platform/Darwin-Initialize.cmake`). Earlier configures of this build tree ran
where that query failed, so their commands lacked the flag. It is a no-op on this
arm64 host but forces a full rebuild, and the tree changes back if it is
reconfigured in such an environment. Setting `CMAKE_OSX_ARCHITECTURES` explicitly
would make it stable; that is not part of this slice.

| Clean affected-source replay | Before | After |
| --- | ---: | ---: |
| Compile actions (HF, DFT, MPI, RI CPHF, CASSCF-internal, Rys roots) | 36 | 24 |
| Sequential elapsed compile time | 232.01 s | 167.74 s |
| Maximum compiler resident memory | 1167.78 MiB | 1115.16 MiB |

Single local replays excluding archives and links (the after commands carry
`-arch arm64`); not a whole-build benchmark.

**Blast radius.** Fifty-seven consumers, every integral engine path (SCF Fock
builds, conventional ERIs, gradients, Hessians, RI), ECP integrals, MPI ERI
striping, and their compile/link commands. The risks are the same as for basis,
plus linking an MPI consumer to non-MPI engines, which would silently drop rank
striping; the policy check rejects that. No public API, reference, tolerance, or
algorithm changes.

| Gate | Current result |
| --- | --- |
| Variant preprocessing (131 original commands) | All matched their narrowed policy command |
| Configured contracts and ownership fixtures | Passed; 17 fixtures (10 basis, 7 integral) |
| Clean affected-source replay | Before/after completed; results above |
| Full build | All targets built with four jobs in 1,667.06 s; a full rebuild because of `-arch arm64` (above), not a measure of this slice |
| Built contracts and library preprocessing | Passed; all 24 library commands preprocess identically to the original consumer variants of their policy, `-arch arm64` included |
| Strict Python selection | 209 passed in 41.12 s, without skips or expected failures |
| True-serial and OpenMP native subsets | All 13 passed in each (202.93 s, 207.02 s); runtime licenses absent during the gates and restored afterward where present |
| Full CTests at one/four threads | All 102 passed (541.10 s, 505.95 s), without skips |
| Core regressions at one/four threads | All 297 passed (959.52 s, 398.58 s), without skips |
| Generated-CC and MPI molecular cases | Eleven generated-CC cases passed (24.64 s); RHF and DFT serial-versus-two-rank MPI cases passed (2.47 s) |

All gates ran sequentially and unsandboxed (OpenMPI needs local sockets) from
`build/a1-integral-analysis/qualify.py`. This completes local qualification of the
integral slice. Hosted/platform qualification remains separate.

## Basis implementation ownership — completed

**Status.** The bounded extraction is committed (`b30039cb`) and locally qualified. All 60
consumers select an explicit basis policy. Preprocessed-output comparisons, the
full build, the strict Python gate, both native subsets, CTests and core
regressions at one/four threads, generated-CC, and MPI gates passed.
Integral engines followed in the next slice (above).

**Problem at this slice's baseline.** Six basis implementations were compiled 306
times across 60 targets. Consumers repeated subsets of the same implementations,
so adding or moving a basis function required updating executable source lists.
Sharing all these objects indiscriminately would change threading behavior in
existing serial tests.

**How it was found.** The current primary build's exported compile commands were
grouped by source, target, definitions, and compiler options. Existing object
symbol tables and their actual compiler-generated header dependency files were
inspected without recompiling. Evidence is under `build/a1-scientific-analysis/`:
`compile-inventory.json`, `basis-variants.json`,
`basis-full-variants.json`, `basis-header-symbol-closure.json`, and
`undefined-project-symbols.json`.

| Candidate area | Implementation files | Baseline compile actions | Consumers |
| --- | ---: | ---: | ---: |
| Basis | 6 | 306 | 60 |
| Integrals | 7 | 379 | 57 |
| Symmetry | 9 | 76 | 14 |

The six basis sources are `basis.cpp` (56 copies), `gaussian.cpp` (54),
`gbs_parser.cpp` (56), `rifit.cpp` (22), `spherical.cpp` (59), and
`spherical_recurrence.cpp` (59), all under `src/basis/`. Their existing HF objects
reference other basis functions and `planck_elements`; no inspected project-symbol
reference reaches an integral engine, libmsym, libxc, a Boys function, or a
workflow driver. The Gaussian and spherical objects also have direct BLAS calls
through Eigen. This supports an explicit `planck_eigen`/`planck_elements` boundary.
It does not remove their dependence on shared `base/types.h` or solve A2 state
ownership.

The project header closures contain no MPI, libxc, or CC conditional identifiers.
Only `spherical.cpp` uses `USE_OPENMP`, around four transform loops. Nevertheless,
six distinct definition/compiler-option groups exist today:

| Existing basis consumers | Count | Threading and extra definitions |
| --- | ---: | --- |
| HF front end | 1 | `USE_OPENMP` and compiler OpenMP; generated RCC/UCC options |
| DFT and UDH validation | 2 | `USE_OPENMP` and compiler OpenMP; libxc and RCC options |
| MPI front end | 1 | `USE_MPI`, `USE_OPENMP`, compiler OpenMP; libxc and RCC/UCC options |
| OpenMP numerical targets | 33 | `USE_OPENMP` and compiler OpenMP; common Eigen/spin-adapt policy |
| Serial numerical targets | 22 | Neither `USE_OPENMP` nor compiler OpenMP |
| RI CPHF matrix | 1 | Compiler OpenMP enabled, but `USE_OPENMP` absent; libxc and RCC options |

Across all 306 existing object dependency files, each basis source resolves to the
same project-header set in every consumer. Include-path differences still produce
65 full command variants across the six sources (11/11/11/8/12/12 respectively
in the source order above), after removing output/dependency-file arguments.
These variants form the preprocessing comparison inventory.

The last row is a real third threading configuration. It cannot silently be
assigned to the OpenMP-loop variant. All 65 original command variants matched
narrowed basis requirements, and all 18 actual library commands matched their
previous consumer variants. Serial and compiler-OpenMP/serial-loop preprocessing
is identical; the compiler policy is nevertheless preserved separately. The only
preprocessed-code difference across policies is the OpenMP loops in
`spherical.cpp`. This is local GCC 15 evidence, not a proof for arbitrary future
headers or compilers.

**Solution.** `PlanckBasis.cmake` (now part of
[PlanckPolicyLibraries.cmake](../cmake/PlanckPolicyLibraries.cmake)) owns all six
implementations in static libraries created when a consumer selects that policy:

| Library | Compiler OpenMP | `USE_OPENMP` loops |
| --- | --- | --- |
| `planck_basis_serial` | Off | Off |
| `planck_basis_openmp` | On | On |
| `planck_basis_openmp_runtime` | On | Off |

`planck_link_basis` records each consumer's existing policy next to its link
requirements. When OpenMP is disabled or unavailable, every requested policy maps
to the serial library. A build with only OpenMP production consumers need not
create the unused serial variants. Eigen and element lookup are explicit
dependencies; compiler OpenMP reaches consumers as a link-only requirement and
does not change their compile definitions or flags. Public APIs and numerical
entry points are unchanged. Static archive extraction selects needed objects for
narrow consumers, such as the spherical-transform tests.

The repeated basis source lists and `BASIS_SRC` glob are removed. Evaluated
contracts require one owner per source per active policy, reject mixed variants
through intermediate libraries, require compatible executable/library policies,
and forbid unrelated scientific dependencies or compile definitions on basis
libraries. Ten CMake fixture tests exercise those rules, including actual serial
link/execution, OpenMP-disabled policy collapse, and CMake's GCC/Clang/Intel/MSVC
OpenMP flag spellings. The flag-spelling case was added during review after the
initial nine passed; the expanded 202-test strict gate then passed.

The primary graph now requests 18 basis compilations instead of 306. All
handwritten production compilation falls from 1,264 to 976 actions for the same
118 files. All existing target flag files and all 1,673 non-basis compile commands
(including third-party commands) are unchanged. These configured reductions are
not whole-build timing measurements.

**Why engines waited.** Existing symbols show an HGP/screening cycle:
`hgp.cpp` calls `schwarz_table_hgp`, while `screening.cpp` calls an HGP primitive.
Rys calls both OS and HGP primitives, and OS calls Rys root generation.
Symmetry's group-operation object calls OS overlap integrals and shell-pair
construction as well as libmsym. The integral slice above resolves this by
keeping the coupled engines in one archive; symmetry remains separate.

**Blast radius.** Sixty executable consumers, basis loading/normalization,
Cartesian/spherical transforms, RI auxiliary basis loading, downstream molecular
calculations, and their compile/link commands. The primary risks are changing
serial/OpenMP behavior, mixing incompatible inline definitions, and hiding a
missing transitive link through old executable-owned objects. No public API,
reference, tolerance, runtime provisioning, integral algorithm, or workflow change
is needed for this extraction.

**Qualification.** Evidence is under `build/a1-basis-validation/`. The baseline
replayed 29 basis compilations from HF, DFT, MPI, RI CPHF, and RI 2-center targets
into fresh isolated objects, sequentially. The after replay compiled the 18 library
objects needed by those consumers. Resource measurement uses
macOS `time` outside the sandbox because its resource-counter access is blocked
inside; the initial measurement failure is retained. No concurrent build or test
pipeline runs during these measurements.

| Affected-source replay | Before | After |
| --- | ---: | ---: |
| Compile actions for the selected consumers | 29 | 18 |
| Sequential elapsed compile time | 98.25 s | 58.18 s |
| Maximum compiler resident memory | 909.78 MiB | 953.67 MiB |

These are single local replays excluding archive creation and linking, not a
whole-build benchmark. Peak compiler memory did not improve in this measurement;
the benefit is fewer compile actions and lower total affected-source compile time.

| Gate | Current result |
| --- | --- |
| Preprocessing equivalence | All 65 baseline variants and 18 actual library commands matched |
| Evaluated graph and basis fixtures | All ten passed, including the added flag-spelling fixture; final build contracts passed |
| Clean affected-source replay | Before/after completed; results above |
| Full primary build and strict Python selection | All 98 targets built in 49.54 s; only 18 basis objects compiled; initial 201 Python tests passed in 37.56 s; final 202 passed in 40.60 s, without skips or expected failures |
| True-serial and OpenMP native subsets | All 13 passed in each; runtime licenses absent during the gates and restored afterward where present |
| Full CTests and core regressions at one/four threads | All 102 CTests passed at one thread (555.35 s) and four threads (544.32 s); all 297 core cases passed at one thread (961.54 s) and four threads (416.98 s); no skips |
| Generated-CC and MPI molecular cases | Eleven generated-CC cases passed (24.62 s); RHF and DFT serial-versus-two-rank MPI cases passed (2.63 s, outside the sandbox) |

The first one-thread core attempt stopped after its header line with no case
result (the pipeline process exited between sessions); it is retained as
`core-omp1-interrupted.log` and the stage was rerun from the start with the
unchanged binaries. This completes local qualification of the basis slice.
Hosted/platform qualification remains separate.

## What remains in A1

1. **Scientific library boundaries.** Basis and integrals are locally qualified.
   Symmetry is next: nine sources compiled 76 times across 14
   consumers, depending one way on integrals, basis (`spherical`) and libmsym.
   Only `os_symm`, `hgp_symm` and `rys_symm` differ between serial and OpenMP
   (MPI identical to OpenMP); the other six are policy-independent. After it,
   `post_hf/ri/ri_eri.cpp` (21 copies) if its dependencies stay below the
   workflow layer. Then break or isolate `scf`/`gradient`/`freq` ↔ `post_hf`/`dft` cycles.
   Keep the property that DFT targets do not build or link CASSCF, CC, or
   generated CC, but not the curated `POSTHF_DFT_SRC` list that enforces it today:
   [POSTHF_DFT_BOUNDARY_SCOPE.md](POSTHF_DFT_BOUNDARY_SCOPE.md) scopes moving the
   SCF solvers out of `post_hf/casscf/`, splitting `post_hf` into libraries, and
   checking the property with an evaluated build contract.
2. **Compile variants.** Share objects only when definitions and source properties
   agree. Preserve `USE_MPI`, `USE_OPENMP`, `USING_Libxc`, and the relevant
   `PLANCK_CC_*` variants. `_OPENMP` on generated kernels is distinct from
   `USE_OPENMP` in handwritten code. Keep per-test `-UNDEBUG` and the dedicated
   Release tensor-validation contract out of production library flags.
3. **Consumer cleanup.** Replace remaining per-executable implementation lists,
   include duplication, and repeated setup with explicit library dependencies and
   small helpers where repetition warrants them. Retain the B3 graph, binding,
   and numerical-oracle gates.
4. **Complete qualification and measurement.** Capture clean baselines before
   each further extraction; build all enabled targets and run affected CTests and
   core regressions at one and multiple threads. Include a true
   `USE_OPENMP=OFF` build, dispersion off/on, available MPI variants, and rank-3/4
   generated CC. Measure build time, memory, and compile multiplicity without
   assuming every source should compile once across incompatible configurations.
   Hosted/platform qualification of the completed local slices remains separate.

MPI wrappers remain inline and configuration-dependent. Reusing lookup objects
does not authorize sharing other MPI-sensitive objects. Moving MPI wrappers out
of headers is a separate possible step, gated by multi-rank numerical/bitwise
checks. Unity builds, precompiled headers, ccache, generated-kernel sharding,
and shared runtime libraries are outside this milestone.

## Historical investigation

The 2026-11-07 full-rebuild log recorded 930 compile jobs across 70 rebuilt
targets: 860 production-source jobs for 82 files, including 778 repeated jobs.
Basis/integral sources compiled roughly 48–53 times each. Three test executables
failed to link when shared dependencies changed; CI did not then build all of
those targets. Those measurements motivated the original scope but are not the
current baseline above.

The original proposal assumed one broad `planck_core`, a small DFT library, and
an additional MPI copy. It also anticipated changing historically serial test
objects to OpenMP. The current scope instead requires explicit dependency and
variant analysis before each consolidation. Historical source counts, proposed
930-to-250 compile estimates, and an unmeasured whole-build speedup are not
acceptance evidence for this implementation.
