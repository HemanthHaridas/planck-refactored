# How should scientific implementations be owned by build targets?

Answered 2026-12-12 (opened as a scope 2026-11-07). Status lives in
`vault/Status/`.

## Answer

**Each implementation file is owned by one static library per compile policy its
consumers actually use, and consumers link it instead of compiling a copy.**
Consumers declare the policy their own sources already compile with; the library
variant and its dependencies follow from that. An evaluated build contract checks
ownership, policies and forbidden dependencies on every configure.

This is A1 of [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).
Applied so far to lookup, the external dependencies, basis, integrals, ECP,
symmetry, RI ERI, the AO→MO transforms, PCM, the gradient primitives, io, SCF,
populations, ESP, polarizability, bsse, MP2, DFT, opt/freq and the CC core and
integral caches: the handwritten production sources compile 282 times instead of
1,715 (120 files; configured actions, not
timings). How this let `planck-dft` stay free of CC and CASSCF by contract is
answered in [POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md).

## Policies

| Policy | Compiler OpenMP | `USE_OPENMP` loops | `USE_MPI` |
| --- | --- | --- | --- |
| `serial` | off | off | off |
| `openmp` | on | on | off |
| `openmp_runtime` | on | off | off |
| `mpi` | on when OpenMP is on | on when OpenMP is on | on |

`openmp_runtime` exists because one consumer, the RI CPHF matrix oracle, compiles
with the OpenMP runtime but without `USE_OPENMP`. Without OpenMP, every non-MPI
policy collapses to `serial`. Libraries are created on first use, so a build
compiles only the variants its consumers request.

Two rules decide how many libraries a module gets:

- **A module follows the engines it calls.** If `USE_MPI` changes the module or
  anything it calls, it has a distinct `mpi` library, even when its own object is
  identical to the `openmp` one (`planck_transforms_mpi`). A library shared by MPI
  and OpenMP consumers would give `planck-mpi` both engine variants, and the
  linker could take non-MPI ERI objects.
- **One policy-free library when nothing differs.** A module whose sources and
  callees preprocess and compile identically under every policy is built once
  (`planck_symmetry`, `planck_io`, `planck_rys_roots`, `planck_scf_solvers`,
`planck_populations`, `planck_mp2_t2_storage`, `planck_dft_support`,
`planck_cc_core`).

[PlanckPolicyLibraries.cmake](../cmake/PlanckPolicyLibraries.cmake) implements
this with one helper, `_planck_policy_library`, and one `planck_link_<module>`
function per module. A helper that both creates and links a library is split into
`_planck_<module>_library` and `planck_link_<module>` when a higher library must
link it. Compiler OpenMP reaches consumers as a link-only requirement, so a
library never changes its consumer's compile flags.
[PlanckLookup.cmake](../cmake/PlanckLookup.cmake) and
[PlanckTargetDependencies.cmake](../cmake/PlanckTargetDependencies.cmake) own the
lookup libraries and the external usage requirements (`planck_eigen`,
`planck_msym`, `planck_xc`, `planck_dispersion`), which replaced directory-wide
`link_libraries`.

## The owned modules

| Module | Libraries | Compiles before → after | Why this shape |
| --- | --- | ---: | --- |
| Lookup (8 files) | `planck_elements`, `planck_boys_loader` (+ interface `planck_lookup`) | 459 → 8 | Identical everywhere |
| Basis (6) | `planck_basis_{serial,openmp,openmp_runtime}` | 306 → 18 | Only `spherical.cpp` has `USE_OPENMP` loops; nothing reads `USE_MPI` |
| Integral engines: OS, HGP, Rys, screening, shell pairs, multipole | `planck_integrals_{serial,openmp,openmp_runtime,mpi}` | 379 → 24, multipole 7 → 4 | HGP ↔ screening is a symbol cycle and Rys calls OS and HGP, so one archive; `base/mpi_env.h` stripes ERI builds over ranks under `USE_MPI`. Each links the basis of its policy |
| ECP | `planck_ecp_{serial,openmp,openmp_runtime}` | (in the 379) | Only `ecp.cpp` includes libecpint, now private; MPI = OpenMP |
| Rys roots | `planck_rys_roots` | (in the 379) | Identical everywhere; its test links it without the Boys loader's OpenSSL |
| Symmetry: detection, vibrational, ERI-orbit tables, Fock symmetrization | `planck_symmetry` | 76 → 24 | No engine calls; libmsym public because `symmetry.h` exposes its types |
| Symmetry: group operations, MO symmetry, `os_symm`/`rys_symm`/`hgp_symm` | `planck_symmetry_integrals_{serial,openmp,openmp_runtime,mpi}` | (in the 76) | They call the engines, so they follow them |
| RI ERI (`post_hf/ri/ri_eri.cpp`) | `planck_ri_eri_{serial,openmp,openmp_runtime,mpi}` | 21 → 4 | Reaches only basis and the Boys loader. Its loops are unguarded `#pragma omp`, so compiler OpenMP changes the object although `USE_OPENMP` is unread |
| AO→MO transforms (`post_hf/integrals.cpp`) | `planck_transforms_{serial,openmp,openmp_runtime,mpi}` | 12 → 4 | Follows the engines; claims only its own source in `post_hf/` (`partial_directory`) |
| PCM (`solvation/pcm.cpp`) | `planck_solvation_*` | 12 → 6, with the gradient primitives | Follows the engines; built in `openmp`, `openmp_runtime`, `mpi` |
| Gradient primitives (`gradient/gradient.cpp`) | `planck_gradient_*` | (in the 12) | `integrals/base.h` brings `USE_MPI`, and one `#pragma omp` is unguarded |
| io (parser, checkpoints, FCIDUMP writer) | `planck_io` | 15 → 3 | Identical once the libxc lookup became a parser parameter and the FCIDUMP writer took an integral builder |
| SCF solvers (`aug_hessian`, `orbital_rotation`, `semicanonical`) | `planck_scf_solvers` | 17 → 3 | Eigen only, no `#pragma omp` |
| SCF operators (`working_state`, `fock_build`, `post_hf/orbital_hessian`) | `planck_scf_operators_{serial,openmp,openmp_runtime,mpi}` | 16 → 12 | Follow the engines; claimed by path from `src/` because they span `scf/` and `post_hf/` |
| SCF loops (`scf`, `sad`, `stability`, `checkpoint_projection`) | `planck_scf_{openmp,openmp_runtime,mpi}` | 20 → 12 | `scf.cpp` reads `USE_MPI` and calls MPI-distinct engines; no serial consumer |
| Population analyses (Mulliken, Löwdin, Mayer) | `planck_populations` | 18 → 3 | Call nothing else in the project |
| ESP | `planck_esp_{openmp,openmp_runtime,mpi}` | 6 → 3 | Follows the engines; the contract forbids it any SCF library, which keeps `planck-esp-points` free of SCF code |
| Polarizability | `planck_polarizability_{openmp,openmp_runtime,mpi}` | 5 → 3 | Follows the SCF operators |
| Counterpoise (`bsse/`) | `planck_bsse_{openmp,openmp_runtime,mpi}` | 5 → 3 | Follows the SCF loops; the KS sub-run arrives as a callback |
| MP2 T2 storage | `planck_mp2_t2_storage` | 7 → 1 | Calls nothing; two DH tests (`planck-dh-pt2-amplitude-density`, `planck-dft-coulomb-response`) link it without the rest of MP2 |
| MP2 and the CPHF solvers | `planck_mp2_{openmp,openmp_runtime,mpi}` | 35 → 21 | Follow the gradient primitives, SCF operators and transforms; no SCF loop |
| DFT support (`response_packing`, `udh_pt2_gradient`, `uks_level_shift`) | `planck_dft_support` | 22 → 3 | Eigen only, no `#pragma omp`; four serial tests link it without the XC grid |
| DFT XC (`xc_grid`, `analytic_hessian`, `dft_gradient`, `ks_matrix`, `udh_relaxed_density`, `udh_two_particle_density`, `udh_xc_ii`, `udh_xc_ii_gga`) | `planck_dft_xc_{openmp,openmp_runtime}` | 86 → 16 | Call no engine and ignore `USE_MPI`, so MPI folds into OpenMP; libxc public. The grid tests reach neither the engines nor the Boys loader |
| DFT core (`dh_pt2_gradient`, `ks_orbital_hessian`, `udh_ks_response`, `udh_overlap_density`, `udh_pt2_orbital`, `udh_zvector`) | `planck_dft_core_{openmp,openmp_runtime,mpi}` | 51 → 18 | Build J/K through the engines and RI, so they follow them; the DH oracles link this, never the workflow |
| DFT workflow (`driver`, `udh_driver`, `dispersion`) | `planck_dft_workflow_{openmp,openmp_runtime,mpi}` | 12 → 9 | The drivers read `USE_MPI` and call the SCF loops, MP2, bsse and the property code; D3/D4 reach only this library. It links opt/freq |
| Geometry optimization and Hessians (`opt/geomopt`, `opt/intcoords`, `freq/hessian`, `freq/analytic_hessian`) | `planck_opt_freq_{openmp,openmp_runtime,mpi}` | 20 → 12 | `geomopt` runs the SCF loops, MP2, the gradient primitives and PCM; both Hessians read `USE_MPI`. Internal coordinates call nothing but stay here rather than form a module for two compiles |
| CC core (`common`, `amplitudes`, `cc_amplitude_checkpoint`, `diis`, `solver_arbitrary`, `generated_arbitrary_runtime`, `tensor_optimized`) | `planck_cc_core` | 42 → 7 | Call nothing outside CC, no `#pragma omp`, ignore the CC feature definitions. `planck_cc_generated` links it: the generated kernels call it and no other hand-written CC code |
| CC integral caches (`mo_blocks`, `tensor_backend_state`, `ucc_blocks`, `generated_arbitrary_prepare`) | `planck_cc_blocks_{serial,openmp,mpi}` | 19 → 12 | Call the transforms, so they follow them |

Handwritten production compilation, by slice: 1,715 → 1,264 (lookup) → 976
(basis) → 621 (integrals) → 569 (symmetry) → 552 (RI ERI) → 520 (boundary steps
1–2d) → 525 (step 2e adds `scf/fock_build.cpp`) → 499 (SCF libraries) → 477
(populations and bsse) → 457 (MP2) → 332 (DFT) → 290 (CC) → 282 (opt/freq).

Distinct preprocessed outputs per policy, which decide the shapes:

| Sources | Distinct outputs |
| --- | --- |
| `spherical.cpp` | serial, OpenMP |
| other basis sources, `screening.cpp`, `shellpair.cpp`, `rys_roots.cpp`, the policy-free symmetry sources, io | one |
| `os.cpp`, `hgp.cpp`, `rys.cpp` | serial (= compiler OpenMP only), OpenMP, MPI |
| `ecp.cpp`, `os_symm`, `hgp_symm`, `rys_symm` | serial, OpenMP (MPI = OpenMP) |
| `ri_eri.cpp` | one non-MPI, MPI; the serial object differs from the OpenMP ones |
| `post_hf/integrals.cpp` | one, but `openmp_runtime` adds `-fopenmp` and `openmp` = `mpi` |
| `dft/` support sources | one |
| other `dft/` sources except the drivers | OpenMP (= MPI), `openmp_runtime`; `USING_Libxc` and the `PLANCK_CC_*` definitions change none |
| `dft/driver.cpp`, `dft/udh_driver.cpp` | OpenMP, MPI, `openmp_runtime` |
| `opt/` sources | one |
| `freq/hessian.cpp` | OpenMP (= `openmp_runtime`), MPI |
| `freq/analytic_hessian.cpp` | OpenMP, MPI, `openmp_runtime` |
| `post_hf/cc/` sources except the three below | one, under every policy and without the CC feature definitions |
| `post_hf/cc/ccsd_t.cpp` | OpenMP (= MPI), serial |
| `generated_kernel_registry`, `rccgen`, `tensor_backend` | one per CC feature configuration; policy-free otherwise |

Preprocessing cannot separate serial from OpenMP when a source's OpenMP is
unguarded `#pragma omp`: the pragmas pass through `-E` unchanged and only code
generation reads `-fopenmp`. Such sources need an object check (OpenMP runtime
references in `nm -u`) as well as preprocessing.

## The contract

`tests/check_build_contracts.py` reads CMake's evaluated File API graph. For every
module it requires:

- exactly one owner per source per active policy, and no executable-owned copies
- no unexpected or omitted sources; a module claims its whole directory unless it
  sets `partial_directory`
- each library's policy, and no `USE_MPI`, libxc or CC definitions except
  `USE_MPI` on MPI-distinct libraries
- consumers compiling with the policy of the library they link
- no mixed variants of one module reached through intermediate libraries
- no external builds the module may not reach (libecpint only below ECP, the
  Boys loader only below the engines, no libxc in io)

Each module has an ownership fixture test (`tests/test_*_build_ownership.py`) in
the strict Python selection. [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) describes
the contract modes and fixtures. The checker is a policy guard: it does not prove
that a future C++ change stays variant-independent.

## Method for a new module

1. **Baseline.** Save `compile_commands.json` and every `flags.make`/`link.txt` hash.
2. **Symbol graph.** Run `nm` over the live objects (those listed in
   `compile_commands.json`, not every object in `CMakeFiles/`) for strong
   definitions and references, the strongly connected components, and what the
   module needs outside itself. Directory names do not define boundaries.
3. **Header closure.** List the conditional identifiers (`USE_*`, `PLANCK_*`,
   `USING_*`) reached through each source's `.o.d` file.
4. **Variant preprocessing.** Preprocess every existing command variant (`-E -P`)
   and compare it with the library command of its policy; add the object check
   for unguarded pragmas.
5. **Consumer map.** Read each consumer's policy from the baseline commands and
   rewrite the consumers from it.
6. **Command comparison.** After reconfiguring, every old command is accounted
   for: removed module commands, added library commands, identical commands and
   explained differences only.
7. **Gates**, sequentially on one build: full build and built contracts; the
   strict Python selection without skips; both 13-test unlicensed native subsets
   (true serial with D3/D4 off, OpenMP with D3/D4 on, no license present); 102
   CTests and 297 core regressions at one and four threads; eleven generated-CC
   cases (rank-3/rank-4 RCC, UCC2/3/4, lambda, spherical, (T)); serial-versus-two-
   rank MPI cases.

## Evidence

Each slice passed the gates above on macOS/GCC 15. The lookup through symmetry
slices are merged (#199–#202) and passed hosted Ubuntu CI on `devel`
([48341943202](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48341943202)),
both licensed builds included; RI ERI passed its hosted PR run
([48347425092](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48347425092)).
RI ERI and the boundary slices merged on 2026-12-12 (#203–#215, `429c8e6f`);
the boundary slices passed their first hosted run, the `devel` push [48952606143](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48952606143). The DFT slice merged the same day (#218, `dee63d49`); it passed its first hosted run, the `devel` push [48991747043](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48991747043). Their
local gates are in
[POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md#evidence).

The DFT slice (`a1/dft-libraries`, `8b66322f`) passed, sequentially on one
build on 2026-12-12: the full build and the built contract; both 13-test
unlicensed native subsets; the strict Python selection (288 tests); the 77
SOSCF/CASSCF/RASSCF/FCI logs, identical to the step-2c baseline apart from
timing values; 102 CTests and 297 core cases at one and four threads; eleven
generated-CC cases; 29 MP2 gradient cases; three MPI smoke cases at two ranks.
Its 171 consumer objects stayed in the build trees after the reconfigure and
were removed; no link line referenced them.

The CC and opt/freq slices (`a1/cc-libraries`) are built in a fresh tree, and
the built contract passes. All 31 library commands preprocess to the output of
the consumer compiles they replace (after normalising the build-directory paths
that each build configures from `cmake/paths.h.in`), and no other command
changed. They then passed, sequentially on that build on 2026-12-12: both
13-test unlicensed native subsets; the strict Python selection (300 tests); the
77 SOSCF/CASSCF/RASSCF/FCI logs, identical to the step-2c baseline apart from
timing values once the repository path (another worktree) is normalised; 101
CTests and 297 core cases at one and four threads; eleven generated-CC cases; 29
MP2 gradient cases; three MPI smoke cases at two ranks. The 102nd CTest,
`planck-pyscf-equivalence`, is registered only when configure finds a PySCF
interpreter, which the fresh tree did not; run by hand with the PySCF venv
against the same binaries, it passed 20/20.

Clean compile replays of the affected sources of selected consumers, compiled one
after another with their exported commands (not whole-build benchmarks):

| Slice | Compiles | Time | Peak compiler RSS |
| --- | --- | --- | --- |
| Lookup | 27 → 8 | 14.58 → 4.36 s | 261.3 → 260.7 MiB |
| Basis | 29 → 18 | 98.25 → 58.18 s | 909.78 → 953.67 MiB |
| Integrals | 36 → 24 | 232.01 → 167.74 s | 1167.78 → 1115.16 MiB |
| Symmetry | 36 → 24 | 130.85 → 94.79 s | 1011.92 → 1005.44 MiB |
| RI ERI | 21 → 4 | 378.58 → 76.26 s | 1780.08 → 1664.16 MiB |

Peak memory did not improve; the gain is fewer compiles and less total compile
time.

Command comparisons kept every scientific flag. The external-dependency slice
kept all 95 target source inventories and the non-include options of all 1,461
commands, and changed the dependency footprint:

| Configured requirement | Before | After |
| --- | ---: | ---: |
| Targets receiving ECP includes | 92 | 0, except the ECP libraries |
| Targets receiving D3 or D4 includes, each | 92 | 4 |
| Executables linking crypto | 92 | 58 |
| Executables linking the Fortran runtime | 91 | 4 |
| Targets receiving Eigen compile policy | 95 | 85 |

The analysis also found:

- **Stale libmsym headers.** Four symmetry sources included a gitignored
  `src/external/libmsym` copy left from before build isolation, because `-I src`
  precedes `-I build`. They now include `<libmsym/msym.h>` through `planck_msym`.
- **Dead files in `POSTHF_DFT_SRC`.** `cc/diis.cpp` and
  `casscf/aug-hessian-orbital.cpp` were compiled into `planck-dft` with nothing
  referencing them; removed by boundary step 1.
- **Stale objects fake edges.** Objects from before each extraction stay in
  `CMakeFiles/<target>.dir`; a symbol graph read from the directories shows edges
  that no longer exist.

## The executables' own sources

Every implementation source is owned by a library or listed as staying with the
executables (#221, 2026-12-13). The header-only globs (`BASE_SRC`, `SCF_SRC`,
`POPULATIONS_SRC`, `OPT_SRC`, `FREQ_SRC`, `BSSE_SRC`, `DFT_LIB_SRC`) are gone,
and `POSTHF_SRC` is a positive list (CASSCF, CI, FCI, FCIQMC and the eight CC
drivers; `CASSCF_CORE_SRC` is shared with `planck-casscf-internal`), so a new
`post_hf/` source is no longer compiled into `hartree-fock` and `planck-mpi`
unasked. `check_executable_sources` fails on any `src/` source an executable
compiles outside `EXECUTABLE_SOURCES` (23 files). The header-only GMRES and
Lebedev headers moved from `dft/` to `base/`, where their post-HF, freq,
polarizability and PCM includers stand ([POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md)).
All 997 compile commands were identical before and after; the full gate chain
passed (built contract, both native subsets, 303 strict Python tests, 101
CTests and 297 core cases at one and four threads, eleven generated-CC cases, 29
MP2 cases, three MPI smoke cases).

## The consumer helper

Every consumer declares its policy and modules in one call (2026-12-14):
`planck_consumer(<target> <policy> <modules...>)` in
`cmake/PlanckPolicyLibraries.cmake` links each module's library at the policy
and sets the target's own compile policy (`openmp`: compiler OpenMP and
`USE_OPENMP`; `openmp_runtime`: OpenMP only; `mpi`: the openmp policy, with
MPI left to `planck-mpi`, which finds MPI after its libraries are declared).
Each call names only modules no other listed module reaches, so
`hartree-fock` is `populations esp bsse opt_freq cc_blocks`.

It replaced 311 `planck_link_*` calls on 78 targets, their consumer OpenMP
blocks and the `${SRC_DIR}`-only includes, which every library exports
(CMakeLists.txt −644 lines net). The `planck_link_*` functions stay as per-module
primitives for the ownership contract fixtures, which mix policies on purpose.

Evidence: every target's `flags.make` and `link.txt` before and after, in the
OpenMP+MPI build and the `USE_OPENMP=OFF` build. Compile lines are identical
except that four targets (`planck-dft`, `planck-mpi`, `planck-ri-cphf-matrix`,
`planck-udh-validation`; three without MPI) list the libxc and libmsym include
directories in swapped order; their headers share no names. Link lines lose
only duplicate libraries. The "ignoring duplicate" warnings left after it went
on 2026-12-17: libxc and libmsym were linked by hand to consumers that
already reach them through `planck_dft_xc_*` and `planck_symmetry` (six libxc
oracles that link no such library keep the hand link), and 30 test consumers
named `basis` or `ecp` beside a module that brings it. Every executable keeps
the same archive set and identical compile flags, and `check_link_archives`
now fails any executable whose link line names an archive twice. Gates: the full build, 303
strict Python tests, 101 CTests and the core suite. A hosted Linux run before
merge settles link order under GNU ld.

## Environment caveats

- **`-arch arm64`.** CMake 4.2 adds the host architecture when
  `sysctl -q hw.optional.arm64` succeeds at configure time
  (`Platform/Darwin-Initialize.cmake`), so a configure from a sandbox flipped
  every compile command and forced a full rebuild. `CMakeLists.txt` now pins
  `CMAKE_OSX_ARCHITECTURES` to `arm64` when that probe succeeds (FORCE only over
  the empty default, so a value you set is kept); the commands are unchanged on
  this host.
- **Sandboxed runs.** OpenMPI needs local socket binding and `/usr/bin/time -l`
  needs resource counters, so MPI gates and replays run unsandboxed.

## Reproducing the gates

Use a configured build with dependencies and runtime resources provisioned as in
[README.md](../README.md). Run sequentially.

```sh
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel 4
python3 tests/check_build_contracts.py --build-dir build --config Release
python3 tests/run_unlicensed_checks.py python
for threads in 1 4; do
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1 \
        ctest --test-dir build --output-on-failure --no-tests=error -E '^planck-regression-'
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

## Ruled out

- **One universal `planck_core` library.** It would force every dependency into
  every executable, merge incompatible compile variants, and turn serial test
  objects into OpenMP ones.
- **Compiling every source exactly once.** Serial-loop and MPI variants must stay
  distinct.
- **One broad archive per directory.** The linker would extract only referenced
  objects, but CMake propagates an archive's target dependencies; for `post_hf`
  that means `planck_cc_generated` in `planck-dft`.
- **The 2026-11-07 measurements as a baseline.** 930 compile jobs and a proposed
  930 → 250 estimate motivated the scope; they are not acceptance evidence.

## Not done

- **What stays with the executables,** 49 compiles of 23 files, by decision:
  - **The CC drivers** (`ccsd`, `ccsd_t`, `ccsdt`, `determinant_space`,
    `generated_kernel_registry`, `rccgen`, `tensor_backend`, `uccgen`; 16
    compiles). Each compiles once per front end already, so a library per policy
    saves nothing; three read the CC feature definitions, which the contract
    forbids in libraries; `determinant_space` calls `ci/strings`.
  - **CASSCF/CI with FCI and FCIQMC** (28 compiles of 11 files): only
    `hartree-fock` and `planck-mpi` and a serial subset compile them, and a copy
    per policy would be more.
  - The entry points and the HF driver (5 compiles of 4 files).
- Coverage: hosted platforms other than Ubuntu/GCC, a full molecular suite with
  `USE_OPENMP=OFF` (only the 13-test subset runs serially), MPI beyond the smoke
  cases, `PLANCK_EIGEN_BLAS=OFF` beyond a compiled fixture.

## Not in this scope

Moving MPI wrappers out of headers (a behaviour-sensitive step with multi-rank
gates), unity builds, precompiled headers, ccache, generated-kernel sharding and
shared runtime libraries.
