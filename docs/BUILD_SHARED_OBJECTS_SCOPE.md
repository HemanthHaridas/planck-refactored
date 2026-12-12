# How should scientific implementations be owned by build targets? (A1)

Each implementation file is compiled by static libraries that own it, once per
compile policy its consumers actually need, instead of being copied into every
executable that uses it. Consumers declare the policy their own sources already
compile with; the library variants and their dependencies follow from that. An
evaluated build contract checks ownership, policies, and forbidden dependencies
on every configure. This is A1 of
[the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).

## Current status (2026-12-10)

Lookup, external dependencies, basis, integrals and symmetry are owned by
libraries, qualified locally and on hosted Ubuntu; RI ERI is locally qualified in
[#203](https://github.com/HemanthHaridas/planck-refactored/pull/203), whose hosted PR run passed.
Handwritten production compilation has fallen from 1,715 to 552 configured
actions for the same 118 files.

| Module | Libraries | Compile actions | State |
| --- | --- | ---: | --- |
| Lookup | `planck_elements`, `planck_boys_loader` (+ interface `planck_lookup`) | 459 → 8 | `f45ff49f`, merged in [#199](https://github.com/HemanthHaridas/planck-refactored/pull/199); qualified |
| External dependencies | `planck_eigen`, `planck_msym`, `planck_xc`, `planck_dispersion` (usage requirements, no global links) | n/a | `6b02b9e6`, merged in [#200](https://github.com/HemanthHaridas/planck-refactored/pull/200); qualified |
| Basis | `planck_basis_{serial,openmp,openmp_runtime}` | 306 → 18 | `b30039cb`, merged in [#201](https://github.com/HemanthHaridas/planck-refactored/pull/201); qualified |
| Integrals | `planck_integrals_{serial,openmp,openmp_runtime,mpi}`, `planck_ecp_{serial,openmp,openmp_runtime}`, `planck_rys_roots` | 379 → 24 | `404a7a97`, merged in [#201](https://github.com/HemanthHaridas/planck-refactored/pull/201); qualified |
| Symmetry | `planck_symmetry`, `planck_symmetry_integrals_{serial,openmp,openmp_runtime,mpi}` | 76 → 24 | `2ed5691c`, merged in [#202](https://github.com/HemanthHaridas/planck-refactored/pull/202); qualified |
| RI ERI | `planck_ri_eri_{serial,openmp,openmp_runtime,mpi}` | 21 → 4 | `1d95963e`, [#203](https://github.com/HemanthHaridas/planck-refactored/pull/203); qualified |
| Multipole integrals (into the integrals libraries) | `planck_integrals_*`, which now link the basis of their policy | 7 → 4 | `52fb8ae6`, [#205](https://github.com/HemanthHaridas/planck-refactored/pull/205) (boundary step 2a); qualified |
| AO→MO transforms | `planck_transforms_{serial,openmp,openmp_runtime,mpi}` | 12 → 4 | `56583c10`, [#207](https://github.com/HemanthHaridas/planck-refactored/pull/207) (boundary step 2b); qualified |
| PCM and gradient primitives | `planck_solvation_*`, `planck_gradient_*` (built in `openmp`, `openmp_runtime`, `mpi`) | 12 → 6 | `a29be28d`, `a1/solvation-gradient-libraries` (boundary step 2c); qualified |
| io (parser, checkpoints, FCIDUMP writer) | `planck_io`, one policy-free library | 15 → 3 | `37125de3`, `a1/io-library` (boundary step 2d); qualified |

"Qualified" means the full local gate set below passed on macOS/GCC 15. Every
qualified slice is merged into `devel` (#199 through #202, 2026-12-09). The first
hosted run on the merged `devel`,
[48341943202](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48341943202), passed every job: Python, the
generated-UCC compiler, both unlicensed native subsets and both licensed
Ubuntu/GCC builds (CC max order 3 and 4). #203's hosted PR run,
[48347425092](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48347425092), passed the same set.

## Remaining work

1. **Review and merge #203** (RI ERI).
2. **Replace `POSTHF_DFT_SRC`** and break the `scf`/`gradient`/`freq` ↔
   `post_hf`/`dft` cycles. Scoped separately in
   [POSTHF_DFT_BOUNDARY_SCOPE.md](POSTHF_DFT_BOUNDARY_SCOPE.md): move SCF's two
   CASSCF-hosted solvers (step 1, #204), break the multipole and MP2-gradient
   cycles (2a, #205), own the transforms (2b, #207), PCM and the gradient
   primitives (2c), io (2d), then break the last cycle by moving the Fock
   builders out of `scf.cpp` (2e) and split the rest of `post_hf`
   along its call graph, and enforce "DFT reaches no CC, CASSCF or generated CC" by contract.
   The largest repeat counts are here: `src/dft` 172 compiles of 21 files,
   `src/post_hf/cc` 80 of 19, `src/post_hf` 63 of 12, `src/populations` 36 of 6,
   `src/scf` 32 of 6.
3. **Consumer cleanup.** Remove the remaining per-executable implementation lists
   and repeated include/OpenMP setup once their modules have owners; add a helper
   only where repetition warrants it.
4. **Decide the `-arch arm64` question** (see [caveats](#environment-caveats)):
   pin `CMAKE_OSX_ARCHITECTURES` or accept the flag changing with the configure
   environment.
5. **Coverage gaps that remain:**
   - hosted platforms other than Ubuntu/GCC
   - a full molecular suite in a `USE_OPENMP=OFF` build (only the 13-test native
     subset runs serially)
   - MPI beyond the two smoke cases
   - the pure-Eigen (`PLANCK_EIGEN_BLAS=OFF`) path, covered by a compiled fixture only

Out of A1: moving MPI wrappers out of headers (a separate behaviour-sensitive
step with multi-rank gates), unity builds, precompiled headers, ccache,
generated-kernel sharding, and shared runtime libraries.

## How ownership works

### Policies

| Policy | Compiler OpenMP | `USE_OPENMP` loops | `USE_MPI` |
| --- | --- | --- | --- |
| `serial` | off | off | off |
| `openmp` | on | on | off |
| `openmp_runtime` | on | off | off |
| `mpi` | on when OpenMP is on | on when OpenMP is on | on |

`openmp_runtime` exists because one consumer, the RI CPHF matrix oracle, compiles
with the OpenMP runtime but without `USE_OPENMP`. A module whose sources and
dependencies ignore `USE_MPI` serves MPI consumers from its `openmp` library.
Without OpenMP, every non-MPI policy collapses to `serial`. Libraries are created
on first use, so a build compiles only the variants its consumers request.

[PlanckPolicyLibraries.cmake](../cmake/PlanckPolicyLibraries.cmake) implements
this with one helper, `_planck_policy_library`, and one `planck_link_<module>`
function per module. Compiler OpenMP reaches consumers as a link-only requirement,
so a library never changes its consumer's compile flags.
[PlanckLookup.cmake](../cmake/PlanckLookup.cmake) and
[PlanckTargetDependencies.cmake](../cmake/PlanckTargetDependencies.cmake) own the
lookup libraries and the external usage requirements.

### Modules

| Module | MPI distinct? | Depends on | Why it is shaped this way |
| --- | --- | --- | --- |
| Basis (6 files) | no | Eigen, `planck_elements` | Only `spherical.cpp` has `USE_OPENMP` loops; no MPI, libxc or CC conditionals in its closure |
| Integral engines: OS, HGP, Rys, screening, shell pairs | yes | `planck_rys_roots`, `planck_boys_loader` | HGP ↔ screening is a symbol cycle and Rys calls OS and HGP, so one archive; `base/mpi_env.h` gives OS/HGP/Rys rank striping and `allreduce` under `USE_MPI` |
| ECP | no | libecpint (private), `planck_elements` | Only `ecp.cpp` includes libecpint, so consumers no longer receive its headers |
| Rys roots | one copy | Eigen | Identical under every policy; the Rys-roots test links it without the Boys loader's OpenSSL link |
| Symmetry: detection, vibrational, ERI-orbit tables, Fock symmetrization | one copy | libmsym (public) | No engine calls; identical under every policy; `symmetry.h` and `wrapper.h` expose libmsym types |
| Symmetry: group operations, MO symmetry, `os_symm`/`rys_symm`/`hgp_symm` | yes | engines and basis of the same policy, libmsym | They call the engines. A library shared by MPI and OpenMP consumers would give `planck-mpi` both engine variants, and the linker could take non-MPI ERI objects |
| RI ERI (`post_hf/ri/ri_eri.cpp`) | yes | basis of the same policy (public), `planck_boys_loader` | Its symbol graph reaches only basis and the Boys loader, so it sits below the workflow layer. `base/mpi_env.h` splits its builds across ranks under `USE_MPI`. Its loops are unguarded `#pragma omp`: compiler OpenMP changes the object although `USE_OPENMP` is unread. `openmp_runtime` gives the same object as `openmp` but keeps its own library, so the RI CPHF oracle reaches one basis variant |

### The check

`tests/check_build_contracts.py` reads CMake's evaluated File API graph. For every
module it requires:

- exactly one owner per source per active policy, and no executable-owned copies
- no unexpected or omitted sources
- each library's policy, and no `USE_MPI`, libxc or CC definitions except
  `USE_MPI` on MPI-distinct libraries
- consumers compiling with the policy of the library they link
- no mixed variants of one module reached through intermediate libraries
- no external builds the module may not reach (for example, libecpint only below
  ECP, the Boys loader only below the engines)

Lookup libraries have their own ownership check, and small runtime/CC targets an
external-build isolation check.
[BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) describes the contract modes and the
fixtures. The checker is a policy guard: it does not prove that a future C++
change stays variant-independent.

### Method for a new module

Each extraction is independently reviewable and follows the same steps:

1. **Baseline.** Save `compile_commands.json` and every `flags.make`/`link.txt` hash.
2. **Symbol graph.** Run `nm` over existing objects to get strong definitions and
   references, the module's strongly connected components, and what it needs
   outside itself. Directory names do not define boundaries.
3. **Header closure.** List the conditional identifiers (`USE_*`, `PLANCK_*`,
   `USING_*`) reached through each source's `.o.d` file.
4. **Variant preprocessing.** Preprocess every existing full command variant
   (`-E -P`) and compare it with a narrowed command per policy. Sources that differ
   only by flags their closure ignores can share one object.
5. **Consumer map.** Read each consumer's policy and source subset from the
   baseline commands, then rewrite the consumers from it.
6. **Command comparison.** After reconfiguring, every old compile command must be
   accounted for: removed module commands, added library commands, identical
   commands, and explained differences only.
7. **Gates.** Run the full gate set below and a clean compile replay of the
   affected sources (before and after, sequential, nothing else running).

### Gate set

Each qualified slice passed all of these, sequentially:

- full build of every enabled target
- built-binary contracts, and preprocessing of every library command against the
  original variants of its policy
- the strict Python selection, without skips or expected failures
- both 13-test unlicensed native subsets: true serial with D3/D4 off, and OpenMP
  with D3/D4 on, with runtime licenses absent during the gate
- 102 CTests and 297 core regressions, each at one and four threads
- eleven generated-CC cases (rank-3/rank-4 RCC, UCC2/3/4, lambda, spherical, (T))
- RHF and DFT serial-versus-two-rank MPI cases

Commands are in [Reproducing the gates](#reproducing-the-gates). Each slice's
`qualify.py` under `build/a1-*-analysis/` runs them and can resume.

## Evidence

### Compile multiplicity

| Module | Files | Consumers | Before | After | Variants compared by preprocessing |
| --- | ---: | ---: | ---: | ---: | --- |
| Lookup | 8 | 57 full + 2 narrow | 459 | 8 | 48 source/definition variants |
| Basis | 6 | 60 | 306 | 18 | 65 command variants + 18 library commands |
| Integrals | 7 | 57 | 379 | 24 | 131 variants (integral and symmetry) + 24 library commands |
| Symmetry | 9 | 14 | 76 | 24 | (covered by the 131) + library commands in its gates |
| RI ERI | 1 | 21 | 21 | 4 | 21 consumer commands (7 variants) + 4 library commands |

Handwritten production compilation: 1,715 → 1,264 (lookup) → 976 (basis) → 621
(integrals) → 569 (symmetry) → 552 (RI ERI). These are configured actions, not
build timings.

Distinct preprocessed outputs per policy, which decide the library shapes:

| Sources | Distinct outputs |
| --- | --- |
| `spherical.cpp` | serial, OpenMP |
| other basis sources | one |
| `os.cpp`, `hgp.cpp`, `rys.cpp` | serial (= compiler OpenMP only), OpenMP, MPI |
| `ecp.cpp` | serial, OpenMP (MPI = OpenMP) |
| `screening.cpp`, `shellpair.cpp`, `rys_roots.cpp` | one |
| `os_symm`, `hgp_symm`, `rys_symm` | serial, OpenMP (MPI = OpenMP) |
| other symmetry sources | one |
| `ri_eri.cpp` | one non-MPI, MPI; but the serial object differs from the OpenMP ones |

Preprocessing cannot separate serial from OpenMP when a source's OpenMP is
unguarded `#pragma omp`: the pragmas pass through `-E` unchanged and only code
generation reads `-fopenmp`. `ri_eri.cpp` therefore needed an object check
(OpenMP runtime references in its `nm -u` output) as well as preprocessing.

### Clean compile replays

The affected sources of selected consumers, compiled one after another into fresh
objects with their exported commands, excluding archives and links. These are not
whole-build benchmarks.

| Slice | Consumers replayed | Compiles | Time | Peak compiler RSS |
| --- | --- | --- | --- | --- |
| Lookup | HF, MPI, Boys-vector, resource paths, auxiliary basis | 27 → 8 | 14.58 → 4.36 s | 261.3 → 260.7 MiB |
| Basis | HF, DFT, MPI, RI CPHF, RI 2-center | 29 → 18 | 98.25 → 58.18 s | 909.78 → 953.67 MiB |
| Integrals | HF, DFT, MPI, RI CPHF, CASSCF-internal, Rys roots | 36 → 24 | 232.01 → 167.74 s | 1167.78 → 1115.16 MiB |
| Symmetry | HF, MPI, RI CPHF, CASSCF-internal | 36 → 24 | 130.85 → 94.79 s | 1011.92 → 1005.44 MiB |
| RI ERI | all 21 consumers | 21 → 4 | 378.58 → 76.26 s | 1780.08 → 1664.16 MiB |

Peak memory did not improve for basis; the gain is fewer compiles and less total
compile time. The integral and symmetry "after" commands carry `-arch arm64`.

### Gate results

| Gate | Lookup | External deps | Basis | Integrals | Symmetry | RI ERI |
| --- | --- | --- | --- | --- | --- | --- |
| Full build | 749.01 s, 2 jobs | 5,246.45 s, 2 jobs | 49.54 s, 2 jobs | 1,667.06 s, 4 jobs | 114.71 s, 4 jobs | 41.58 s, 4 jobs |
| Strict Python | 186 | 192 (31.70 s) | 202 (40.60 s) | 209 (41.12 s) | 215 (49.47 s) | 221 (51.01 s); 225 after merging `devel` (52.21 s) |
| Native subsets, 13 each | passed | passed | passed | passed (202.93 s, 207.02 s) | passed (121.60 s, 129.19 s) | passed (122.19 s, 129.18 s) |
| CTests 1 / 4 threads (102) | 568.49 s / passed | 519.28 / 508.53 s | 555.35 / 544.32 s | 541.10 / 505.95 s | 516.85 / 506.73 s | 517.44 / 508.91 s |
| Core 1 / 4 threads (297) | 1,000.35 / 436.51 s | 1,011.02 / 420.53 s | 961.54 / 416.98 s | 959.52 / 398.58 s | 973.89 / 409.88 s | 978.83 / 421.11 s |
| Generated CC (11) | 26.32 s | 24.31 s | 24.62 s | 24.64 s | 24.16 s | 24.62 s |
| MPI (2) | 3.16 s | 2.62 s | 2.63 s | 2.47 s | 2.35 s | 2.58 s |

The full-build times are not comparable: the external-dependency and integral
builds were full rebuilds (changed command lines; `-arch arm64`), the basis,
symmetry and RI ERI builds recompiled only what changed. Evidence is under `build/a1-validation/`,
`build/a1-dependencies-validation/`, `build/a1-basis-validation/`,
`build/a1-integral-analysis/`, `build/a1-symmetry-analysis/`, and
`build/a1-ri-eri-analysis/`.

### Command comparisons

- **Lookup:** existing scientific flag files byte-identical; the resource test lost
  an unneeded OpenSSL include. 106 generated CC files unchanged.
- **External dependencies:** all 95 target source inventories and 106 generated CC
  hashes unchanged. All 1,461 compile commands keep their non-include options
  (including per-test `-UNDEBUG`), except removing Eigen macros from ten
  non-Eigen targets. No missing header-install ordering edge in 1,461 object
  dependency files. Dependency footprint:

  | Configured requirement | Before | After |
  | --- | ---: | ---: |
  | Targets receiving ECP includes | 92 | 42 (0 after the integral slice, except the ECP libraries) |
  | Targets receiving D3 or D4 includes, each | 92 | 4 |
  | Executables linking crypto | 92 | 58 |
  | Executables linking the Fortran runtime | 91 | 4 |
  | Targets receiving Eigen compile policy | 95 | 85 |

- **Basis:** all existing target flag files and all 1,673 non-basis commands unchanged.
- **Integrals:**
  - 379 removed and 24 added; 657 identical.
  - 491 commands in 41 targets lose only libecpint includes.
  - 95 `planck-mpi` commands reorder system includes (open-mpi before
    dftd3/dftd4, no shared header names).
- **Symmetry:**
  - 76 removed and 24 added; 1,187 identical.
  - 4 commands (`planck-eri-class-share`, `planck-fock-accumulate`) gain libmsym's
    include directory through `planck_symmetry`.
- **RI ERI:**
  - 21 removed and 4 added; 1,263 identical, none changed. No existing
    `flags.make` changed; the 21 consumers' `link.txt` files did.
  - Each library command preprocesses to its policy's original output: serial,
    `openmp` and `openmp_runtime` to one digest, `mpi` to another. The serial
    object has no OpenMP runtime references; the other three do, and only the
    `mpi` object references MPI.

### Findings the analysis turned up

- **Stale libmsym headers.** Four symmetry sources included
  `"external/libmsym/install/include/libmsym/msym.h"`. Because `-I src` precedes
  `-I build`, every build read a gitignored `src/external/libmsym` copy left from
  before B4's build isolation. The copy is identical today; a fresh clone used the
  other one. The symmetry slice includes `<libmsym/msym.h>` through `planck_msym`.
- **Dead files in `POSTHF_DFT_SRC`.** `cc/diis.cpp` and
  `casscf/aug-hessian-orbital.cpp` were compiled into `planck-dft` with nothing in
  it referencing them. Removed by boundary step 1 (`aa188ac9`, with the solver
  moves); see [POSTHF_DFT_BOUNDARY_SCOPE.md](POSTHF_DFT_BOUNDARY_SCOPE.md).
- **Stale object.** `build/CMakeFiles/hartree-fock.dir/src/lookup/boys.cpp.o`
  (September) has no source; symbol analysis must use live sources.

## Environment caveats

- **`-arch arm64`.** CMake 4.2 adds the host architecture when
  `sysctl -q hw.optional.arm64` succeeds at configure time
  (`Platform/Darwin-Initialize.cmake`). Earlier configures of the primary build ran
  where it failed, so their commands lacked the flag. It is a no-op on this host
  but forces a full rebuild whenever the configure environment changes. Pinning
  `CMAKE_OSX_ARCHITECTURES` would make it stable.
- **Sandboxed runs.** OpenMPI needs local socket binding and `/usr/bin/time -l`
  needs resource counters, so MPI gates and replays run unsandboxed. A Boys cache
  fetch once failed under a DNS-restricted sandbox; provisioning with network
  access fixed it, with no policy, reference or tolerance change.
- **Interrupted runs** are retained, not discarded: the lookup slice's four-thread
  CTests completed in two segments, and the basis slice's first one-thread core
  run (`core-omp1-interrupted.log`) was rerun from the start on unchanged binaries.

## Reproducing the gates

Use a configured build with dependencies and runtime resources provisioned as in
[README.md](../README.md). Run sequentially.

```sh
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel 4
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

The unlicensed serial and OpenMP trees use the native runner from [CI.md](CI.md);
their runtime directories must hold no license during the gate:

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

The serial tree disables OpenMP and D3/D4; the OpenMP tree enables D3/D4. These
subsets test build, link and resource behaviour, not the full scientific suite.

## Ruled out

- **One universal `planck_core` library.** It would force every dependency into
  every executable, merge incompatible compile variants, and turn historically
  serial test objects into OpenMP ones.
- **Compiling every source exactly once.** Intentionally different variants
  (serial loops, MPI striping) must stay distinct.
- **One broad archive per directory.** Static extraction would keep binaries
  small, but CMake would still propagate the archive's build dependencies; for
  `post_hf` that means `planck_cc_generated`.
- **The 2026-11-07 measurements as a baseline.** 930 compile jobs, 860
  production-source jobs for 82 files, three link failures, and a proposed
  930 → 250 estimate motivated the scope. They are not acceptance evidence.
