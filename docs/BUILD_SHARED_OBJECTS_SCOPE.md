# A1 build ownership: status, implementation, and remaining scope

## Current status

**As of 2026-12-07, A1 is partially complete.** Lookup ownership is committed;
external dependency ownership is implemented and locally qualified. Basis
ownership is the next analyzed slice; no scientific library extraction has started.

| Slice | Implementation and publication | Qualification |
| --- | --- | --- |
| Lookup libraries | `f45ff49f`, draft [PR #199](https://github.com/HemanthHaridas/planck-refactored/pull/199), stacked on #198 | Completed locally, including molecular and MPI gates |
| External dependency ownership | `6b02b9e6`, draft [PR #200](https://github.com/HemanthHaridas/planck-refactored/pull/200), stacked on #199 | Completed locally: full build, 192 Python tests, both 13-test native subsets, 102 CTests and 297 core cases at one/four threads, eleven generated-CC cases, and two MPI cases |
| Scientific source ownership | Basis boundary analyzed; no implementation started | Preprocessing equivalence, clean baseline, and extraction gates remain |

These are bounded slices of
[the infrastructure/design scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).
The earlier proposal for one universal `planck_core` is superseded: actual
source dependencies and compile variants determine which objects can be shared.
No teaching-value constraint limits the resulting boundaries. The next step is
preprocessing equivalence and baseline measurement for the basis extraction.

Both implementation slices are pushed and published for review; neither is merged.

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

## Next slice analysis: basis implementation ownership

**Status.** Initial source/object analysis completed on 2026-12-07 while the
external-dependency gates ran; those gates have now passed. No new build or
extraction has started for this next slice.
The recommended next implementation is a bounded basis-library extraction;
integral engines and symmetry implementations follow separately.

**Problem.** Six basis implementations are compiled 306 times across 60 targets.
Consumers repeat subsets of the same implementations, so adding or moving a
basis function requires updating executable source lists. Sharing all these
objects indiscriminately would change threading behavior in existing serial tests.

**How it was found.** The current primary build's exported compile commands were
grouped by source, target, definitions, and compiler options. Existing object
symbol tables and their actual compiler-generated header dependency files were
inspected without recompiling. Evidence is under `build/a1-scientific-analysis/`:
`compile-inventory.json`, `basis-variants.json`,
`basis-full-variants.json`, `basis-header-symbol-closure.json`, and
`undefined-project-symbols.json`.

| Candidate area | Implementation files | Current compile actions | Consumers |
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
assigned to the OpenMP-loop variant. Absence of project macro uses alone does not
prove equivalence: Eigen/system headers, include resolution, and compiler built-in
macros also matter. Preprocessing comparisons across all six groups are still
required before dropping irrelevant definitions or merging variants.

**Proposed solution.** Own all six implementation files in a small basis CMake
module, with explicit static-library variants selected by each consumer's existing
compile policy. Begin conservatively with separate serial, OpenMP-loop, and
compiler-OpenMP-with-serial-loop policies; reduce that set only with evidence.
Do not derive selection solely from the build-wide `USE_OPENMP` option, since
this build intentionally contains serial tests alongside OpenMP production code.
Link Eigen and element lookup explicitly. Preserve public headers and numerical
entry points. Remove basis implementations from executable lists only after their
replacement library is linked; extend evaluated ownership checks to reject mixed
or duplicate variants within one executable's transitive graph.

If preprocessing permits three policies for all six files, the straightforward
design would request 18 basis compilations instead of 306; two policies would
request 12. These are conditional design counts, not achieved reductions or
measured speedups. Sharing individual invariant files further is optional and
must justify the extra library structure.

**Why engines wait.** Existing symbols show an HGP/screening cycle:
`hgp.cpp` calls `schwarz_table_hgp`, while `screening.cpp` calls an HGP primitive.
Rys calls both OS and HGP primitives, and OS calls Rys root generation.
Symmetry's group-operation object calls OS overlap integrals and shell-pair
construction as well as libmsym. These boundaries require separate treatment;
directory names alone do not define independent archives. `rys_roots.cpp` is a
smaller later candidate (57 copies), but is outside the proposed basis slice.

**Blast radius.** Up to 60 executable consumers, basis loading/normalization,
Cartesian/spherical transforms, RI auxiliary basis loading, downstream molecular
calculations, and their compile/link commands. The primary risks are changing
serial/OpenMP behavior, mixing incompatible inline definitions, and hiding a
missing transitive link through old executable-owned objects. No public API,
reference, tolerance, runtime provisioning, integral algorithm, or workflow change
is needed for this extraction.

**Required implementation evidence.** Capture a clean affected-source timing/memory
baseline and compare
preprocessed output across definition/include variants. Verify one compatible
owner per source per policy and no mixed variants per consumer. Build every enabled
target; run basis/spherical/RI tests, the full affected numerical and core gates at
one/four threads, true serial and OpenMP configurations, generated-CC cases, and
MPI smoke checks. Compare compile multiplicity and actual measurements afterward.
This analysis does not qualify the proposed extraction.

## What remains in A1

1. **Scientific library boundaries.** Start with the basis boundary analyzed above,
   after preprocessing and baseline measurements. Consolidate integral and other
   shared sources separately, including integrals ↔ symmetry dependencies.
   Break or isolate `scf`/`gradient`/`freq` ↔ `post_hf`/`dft` cycles. Preserve the
   deliberate `POSTHF_DFT_SRC` subset so DFT does not acquire full CASSCF or
   generated CC merely through a broad archive.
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
