# How does Planck share implementation objects between targets?

## Current status

A1's first slice, lookup-library extraction, is implemented and locally qualified
on `codex/lookup-libraries` as of 2026-12-07. The milestone is local and has not been published. A1 as a whole remains open. The next slice removes directory-wide
external dependencies and establishes the next scientific library boundary.

This is a bounded first step in
[the infrastructure/design scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).
The earlier proposal for one universal `planck_core` is superseded: actual
source dependencies and compile variants determine which objects can be shared.
No teaching-value constraint limits the resulting boundaries.

## What changed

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

The new libraries are declared before scientific directory-wide link settings,
so they do not acquire BLAS/LAPACK, libecpint, dispersion, libxc, MPI, or OpenMP
build dependencies. The Boys loader owns its crypto and dynamic-loader link
requirements explicitly. Existing scientific executables still inherit legacy
global links; removing those is the next slice, not a completed claim here.

## Problem and how it was found

Executable source lists duplicated lookup implementations and their dependencies
throughout `CMakeLists.txt`. Updating a source list or dependency required updating
many consumers, and full builds repeatedly compiled identical implementation.

The current CMake File API graph and exported compile commands were inspected
before editing. The primary Release build has 92 Planck executables, generated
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

## Solution and blast radius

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

Existing scientific compile flags are byte-identical. Only the resource test's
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

## Measurements and local evidence

Configuration: macOS, GCC 15, Release, existing primary build described above.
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

## What remains in A1

1. **External dependency ownership.** Replace global `link_libraries` with
   target-scoped usage requirements, including OpenSSL, BLAS/LAPACK, libecpint,
   D3/D4, and imported libmsym/libxc targets. Preserve D4 → multicharge → mctc-lib
   archive ordering. Remove the temporary global OpenSSL setting when legacy
   consumers have explicit dependencies; do not carry it indefinitely.
2. **Scientific library boundaries.** Consolidate basis/integral and other shared
   sources using the active graph, including integrals ↔ symmetry dependencies.
   Break or isolate `scf`/`gradient`/`freq` ↔ `post_hf`/`dft` cycles. Preserve the
   deliberate `POSTHF_DFT_SRC` subset so DFT does not acquire full CASSCF or
   generated CC merely through a broad archive.
3. **Compile variants.** Share objects only when definitions and source properties
   agree. Preserve `USE_MPI`, `USE_OPENMP`, `USING_Libxc`, and the relevant
   `PLANCK_CC_*` variants. `_OPENMP` on generated kernels is distinct from
   `USE_OPENMP` in handwritten code. Keep per-test `-UNDEBUG` and the dedicated
   Release tensor-validation contract out of production library flags.
4. **Consumer cleanup.** Replace remaining per-executable implementation lists,
   include duplication, and repeated setup with explicit library dependencies and
   small helpers where repetition warrants them. Retain the B3 graph, binding,
   and numerical-oracle gates.
5. **Complete qualification and measurement.** Capture clean baselines before
   each further extraction; build all enabled targets and run affected CTests and
   core regressions at one and multiple threads. Include a true
   `USE_OPENMP=OFF` build, dispersion off/on, available MPI variants, and rank-3/4
   generated CC. Measure build time, memory, and compile multiplicity without
   assuming every source should compile once across incompatible configurations.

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
