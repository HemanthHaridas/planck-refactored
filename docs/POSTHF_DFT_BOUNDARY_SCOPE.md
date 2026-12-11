# How should `planck-dft` stay independent of CC and CASSCF without a hand-maintained source list?

Part of A1 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). The
mechanical library slices are in [BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md);
this document covers the part that moves code and changes ownership. Done and open
work are tracked in [Open Work](../vault/Status/Open%20Work.md).

## Answer in brief

Keep the **property**: the DFT binary does not build or link coupled cluster,
CASSCF/RASSCF/CI, or `planck_cc_generated`. Drop the **mechanism**: the curated
`POSTHF_DFT_SRC` list in `CMakeLists.txt`. Three things replace it:

1. **Move misplaced code below the boundary.** SCF's augmented-Hessian solver and
   orbital rotation lived in CASSCF; the multipole integrals lived in
   `populations/`; the MP2 gradient workflows lived in `gradient/`.
2. **Own `post_hf` and its neighbours in static libraries along the measured call
   graph**, one per module per compile policy its consumers use, from the bottom
   up. The graph is a DAG once the moves are made, except `scf` ↔
   `orbital_hessian`, which become one library.
3. **Enforce the property by contract:** `planck-dft`, `planck-udh-validation`
   and `planck-ri-cphf-matrix` must not reach the CC, CASSCF/CI or generated-CC
   targets in their transitive build graph. Then delete `POSTHF_DFT_SRC`.

## Why a list cannot keep the property

`POSTHF_DFT_SRC` named the `post_hf` files that the three DFT-side targets compile
instead of the full `POSTHF_SRC`, justified by a comment that traced call chains by
hand. Nothing checked it:

- A new call from DFT, SCF, gradient or frequency code into an unlisted file fails
  to link only in the DFT targets, with an undefined symbol far from its cause.
- Files that stop being needed stay listed. Two of the original 15 were dead in
  `planck-dft` (`casscf/aug-hessian-orbital.cpp`, `cc/diis.cpp`), and two more were
  there for one function each.
- The list hid misplaced modules: three CASSCF files were listed only because
  SOSCF called two general solvers that lived under `post_hf/casscf/`.

One broad `post_hf` archive would not keep the property either. The linker would
extract only the referenced objects, but CMake propagates an archive's target
dependencies, so `planck-dft` would wait for and link `planck_cc_generated`, the
generated rank-3/4 kernels that dominate the build.

## The design

### Layering

Lower rows never call higher ones. Measured on `hartree-fock`, `planck-dft` and
`planck-mpi`, which share one module graph.

| Layer | Library | Contents | Calls | State |
| --- | --- | --- | --- | --- |
| 0 | existing | lookup, basis, integrals (+ `multipole`), ECP, symmetry, RI | — | owned |
| 1 | transforms | `post_hf/integrals.cpp` | layer 0 | owned (2b) |
| 1 | solvation | `solvation/pcm.cpp` | engines, basis | owned (2c) |
| 1 | gradient primitives | `gradient/gradient.cpp` | solvation, engines, RI, ECP | owned (2c) |
| 1 | io | `io/` | lookup (transforms until 2d moves the FCIDUMP transform to `hf_driver.cpp`) | analysed (2d) |
| 3 | scf | `scf/`, `post_hf/orbital_hessian.cpp` | io, solvation, transforms | open |
| 4 | populations, bsse | `populations/`, `bsse/` | scf | open |
| 4 | MP2 | `mp2*.cpp`, `rhf_response`, `uhf_response` | gradient, scf, transforms | open |
| 5 | opt, freq | `opt/`, `freq/` | gradient, MP2, scf, populations | open |
| 5 | CASSCF/CI | `casscf/`, `ci/`, `fci`, `fciqmc_driver` | scf, transforms | open |
| 6 | CC | `post_hf/cc/` | CASSCF/CI (`ci/strings`), transforms, `planck_cc_generated` | open |
| top | front ends | `dft/`, `driver.cpp`, `hf_driver.cpp`, `mpi/` | anything below | — |

`planck-dft` already reaches neither CASSCF/CI nor CC on this graph, so the
contract in step 3 holds once it can be stated.

### How the cycles were resolved

| Edge | Cause | Resolution |
| --- | --- | --- |
| `scf` → CASSCF | SOSCF called `solve_augmented_hessian` (Eigen only) and `apply_orbital_rotation` (1 of `casscf/orbital.cpp`'s 94 symbols) | Both moved to `scf/aug_hessian` and `scf/orbital_rotation`, namespace `SCF`; CASSCF calls them there |
| `scf`, `bsse`, `cc` → `populations` | All three called `ObaraSaika::_compute_multipole_matrices`, integral code in `populations/multipole.cpp` (also called from `integrals/base.h`) | `multipole` joined the integrals libraries, which now link the basis of their policy (`to_working`) |
| `gradient` ↔ `mp2` | `gradient.cpp`'s `compute_{r,u}mp2_gradient` ran the MP2 kernel; `mp2_gradient.cpp` uses the gradient primitives | The two wrappers moved to `mp2_gradient.{h,cpp}`, still in namespace `Gradient`; the nuclear-repulsion gradient became a public primitive |
| `scf` ↔ `orbital_hessian` | SOSCF uses `OrbitalHessian`; it calls `SCF::fock_batch` | Not split: the orbital Hessian is the SCF's own response operator (SOSCF, stability, polarizability, the analytic Hessian's CPHF), so both go in one library |

The CPHF solvers (`rhf_response`, `uhf_response`) call `orbital_hessian`, and only
`mp2_gradient.cpp` includes them, so they belong to the MP2 library, not a bottom
layer.

### How each library is shaped

- **One library per module per policy its consumers use**
  (`cmake/PlanckPolicyLibraries.cmake`), created on first use: `serial`,
  `openmp`, `openmp_runtime` (compiler OpenMP, serial loops) and `mpi`. A module
  that calls an MPI-distinct library follows it, even if its own source ignores
  `USE_MPI`, so an MPI consumer reaches only MPI engines.
- **A library owns its source; consumers link it.** The source leaves every
  glob and explicit list, and each consumer calls `planck_link_<module>` at the
  policy it already compiled with. A helper that both creates and links a library
  is split into `_planck_<module>_library` and `planck_link_<module>` when a
  higher library must link it (done for RI and ECP).
- **Each library is checked by `tests/check_build_contracts.py`**: one owner per
  source per policy, the right policy and definitions, no mixed variants through
  intermediate libraries, no forbidden external builds. A module claims its
  whole directory, so any other compiled source there is rejected; a module in a
  partly owned directory sets `partial_directory` and claims only its listed
  sources (transforms in `post_hf/`). When a directory becomes fully owned its
  modules should claim it again.

## Status

| Step | Change | Compiles | PR |
| --- | --- | --- | --- |
| 1 | SOSCF solvers moved from CASSCF to `scf/`; `POSTHF_DFT_SRC` 15 → 11 files | — | [#204](https://github.com/HemanthHaridas/planck-refactored/pull/204) |
| 2a | `multipole` into the integrals libraries; MP2 gradient wrappers into MP2 | `multipole` 7 → 4 | [#205](https://github.com/HemanthHaridas/planck-refactored/pull/205) |
| 2b | `planck_transforms_*` | 12 → 4 | [#207](https://github.com/HemanthHaridas/planck-refactored/pull/207) |
| 2c | `planck_solvation_*`, `planck_gradient_*` | 12 → 6 | `a1/solvation-gradient-libraries` |
| 2d onward | io, scf, populations/bsse, MP2, opt/freq, CASSCF/CI, CC | — | open |
| 3 | DFT boundary contract; delete `POSTHF_DFT_SRC` | — | open |

All are stacked on #203 and qualified locally on macOS/GCC 15 (2c on 2026-12-11).

## Evidence

### Symbols

Strong `Correlation::CASSCF` symbols per binary (`nm -C`, `T`):

| Binary | Before step 1 | After |
| --- | ---: | ---: |
| `planck-dft` | 38 | 0 |
| `planck-udh-validation`, `planck-ri-cphf-matrix` | — | 0 |
| `hartree-fock`, `planck-mpi` | 74 | 72 (the two moved functions) |

The module graph maps every undefined symbol of each live object to the one live
object or library archive that strongly defines it; weak (inline and template)
definitions are ignored. After 2a each binary has one cycle, `scf` ↔
`orbital_hessian`.

### Compile variants of the owned sources

Grouped by consumer policy, preprocessed output (`-E -P`) and code-generation flags:

| Source | Consumers by policy | Distinct objects | Calls |
| --- | --- | --- | --- |
| `post_hf/integrals.cpp` | `serial`: six tests; `openmp_runtime`: `planck-ri-cphf-matrix`; `openmp`: `hartree-fock`, `planck-dft`, `planck-udh-validation`, `planck-transform-eri`; `mpi`: `planck-mpi` | 3: `serial`, `openmp_runtime` (same preprocessed, compiled with `-fopenmp`), `openmp` = `mpi` | engines, RI, basis |
| `solvation/pcm.cpp` | `openmp`: the three main targets and two PCM FD tests; `mpi`; `openmp_runtime` | 1 | engines, basis, elements |
| `gradient/gradient.cpp` | `openmp`: three targets; `mpi`; `openmp_runtime` | 3: `integrals/base.h` brings `base/mpi_env.h` (`USE_MPI`), and one `#pragma omp` is unguarded | solvation, engines, RI, ECP, Rys roots, Boys loader |
| `integrals/multipole.cpp` | 7 consumers, one per integrals policy they already linked | one per policy | basis |

Every old consumer compile of each source preprocesses identically, with
identical code-generation flags, to the library object of its policy, and no
other target compiles it.

### Gates

| Gate | Step 1 | 2a | 2b | 2c |
| --- | --- | --- | --- | --- |
| Full build, real-tree contract check | pass | pass | pass | pass |
| Preprocessing vs the library of each policy | — | 7/7 | 12/12 | 7/7, 5/5 |
| Strict Python selection | 225 | 225 | 232 | 240 |
| Every non-MPI SOSCF/CASSCF/RASSCF/FCI case (48 cases, 90 runs), logs against the step 1 baseline with timings removed | 90/90 identical | 90/90 | 90/90 | n/a (see below) |
| CTests at one and four threads | 102 | 102 | 102 | 102 |
| Core regressions at one and four threads | 297 | 297 | 297 | 297 |
| Generated CC (eleven cases) | — | — | 11/11 | 11/11 |
| MP2 gradient, geomopt and frequency cases | — | 30/30 | 30/30 | 29/29 (one case fewer matches the selection now) |
| MPI smoke (RHF, DFT, RI SOSCF; 2 ranks) | 3/3 | 3/3 | 3/3 | 3/3 |

The identical logs include every augmented-Hessian step line (`|g|`, `ah_iters`,
`ah_residual`, `cap_fired`) and both SA-2 SAD policies. The MP2 cases are checked
against their references, not bitwise: the step 1 binaries were rebuilt.

2c moves no source, and its owned sources preprocess identically to the old
consumer compiles, so the log comparison does not apply. The step 1 baseline
logs were lost, and the 48-case selection cannot be rebuilt from the manifest.
2c's logs are the new baseline for 2d: 40 cases, 77 runs, all exit 0, selected
by `record_mcscf_logs.py` (inputs naming `soscf`, `casscf`, `rasscf` or `fci`,
no FCIQMC or MPI) and stored in `build/a1-posthf-analysis/gates-2c/mcscf-logs/`.

## Remaining work

In layer order: **io; the scf library** (`scf/` with
`orbital_hessian`); **populations and bsse; MP2** with the CPHF solvers; **opt and
freq; CASSCF/CI; CC.** Each needs the per-source analysis above before it is built.
Known for those slices:

- **io (2d), analysed 2026-12-11.** The three io sources compile 15 times
  (five targets each) into five objects:

  | Source | Objects | Calls | Why |
  | --- | --- | --- | --- |
  | `io/io.cpp` | 3: no libxc (`hartree-fock`); libxc + `USE_OPENMP` (`planck-dft`, `planck-udh-validation`, `planck-mpi`); libxc without it (`planck-ri-cphf-matrix`) | lookup | `resolve_libxc_name_or_id` (lines 111–131) includes `dft/base/wrapper.h`, which pulls `<omp.h>` under `USE_OPENMP`. With `-DUSING_Libxc` removed, all five commands preprocess identically. |
  | `io/checkpoint.cpp` | 1 | nothing in the project | — |
  | `io/fcidump.cpp` | 1 | transforms (`ensure_eri`, `transform_eri_internal`) | Its only caller is `hf_driver.cpp`, built into `hartree-fock` and `planck-mpi`; it is dead code in the three DFT-side targets. |

  Chosen design: no libxc axis and no policies.
  1. **Pass the libxc lookup in.** `parse_input` and `_parse_dft` take an
     optional functional-name resolver. `dft/main.cpp`, `mpi/main.cpp` and
     `udh_gradient_main.cpp` pass `DFT::XC::functional_id`, and `driver.cpp`
     passes nothing. Error messages and when they fire stay the same, and
     `io.cpp` drops `USING_Libxc`.
  2. **Split computing the FCIDUMP from writing it.** `hf_driver.cpp` builds
     `h_mo` and the MO ERIs (`ensure_eri`, `transform_eri_internal`) and passes
     them to `write_fcidump`, which only formats and writes. io then calls only
     lookup and drops to layer 1.
  3. **One policy-free `planck_io`** (`io.cpp`, `checkpoint.cpp`,
     `fcidump.cpp`) linking `planck_elements`, like `planck_symmetry`.

  Compiles go from 15 to 3.

  Alternatives considered:
  - **Resolve names in the DFT driver** (store the name, resolve at setup):
    cleaner layering, but name errors move from parsing to DFT setup, and
    `hartree-fock` would quietly accept a name it rejects today.
  - **Choose the resolver at link time** (two sources define one symbol, each
    binary links one): no signature change, but an implicit link rule that
    needs its own contract check.
  - **A libxc axis in `PlanckPolicyLibraries.cmake`**, or **libxc in
    `hartree-fock`**: both leave two objects, because `dft/base/wrapper.h`
    includes `<omp.h>` under `USE_OPENMP`; the second also changes what
    `hartree-fock` accepts.
  - **Move `fcidump.cpp` to `post_hf/`** and compile it with the HF driver:
    15 → 4, and a source the front ends compile themselves. **Put it in the
    transforms library**: 15 → 6, with an unrelated writer in that library.
    **io in the transforms policies**: 15 → 9.
- `rhf_response`, `uhf_response` and `orbital_hessian` compile to one object across
  `openmp`, `openmp_runtime` and `mpi`; their libraries still follow the engines
  they reach through scf.
- Lower layers include header-only code from `dft/`: `dft/response_gmres.h` (GMRES)
  from `rhf_response`, `uhf_response`, `polarizability` and `analytic_hessian`;
  `dft/base/angular.h` (5,030-line Lebedev quadrature, namespace `DFT`) from
  `solvation/pcm.cpp`; `dft/base/wrapper.h` from `io/io.cpp` under `USING_Libxc`.
  They add no link edge, but they belong below `dft/`. Move each as its own
  change, not inside a library slice; `angular.h` also needs its namespace
  renamed.

**Step 3:** a negative boundary in `tests/check_build_contracts.py`, beside the
rule that detached oracles must not reach `src/dft/driver.cpp`. A fixture shows it
rejects a direct link and one routed through an intermediate library. Then delete
`POSTHF_DFT_SRC` and its comment.

## How to qualify a slice

1. **Baseline first:** save `compile_commands.json` and, for a move touching SCF
   or CASSCF, the logs of the 90 SOSCF/CASSCF/RASSCF/FCI runs.
2. **Analyse:** the module graph, each source's compile variants, and what each
   object calls.
3. **Build, delete stale objects, check:** the real-tree contract; each old
   consumer compile against the library of its policy; a rebuild that compiles
   nothing.
4. **Gate set,** sequentially, on that build: strict Python; the 90 runs against
   the baseline; CTests and core at one and four threads; generated CC; MP2
   gradients; MPI.

No public numerical result, reference value or tolerance changes.

The helpers live in the local, untracked `build/a1-posthf-analysis/`:
`symbol_graph.py`, `variants.py`, `preprocess_owned.py`, `stale_objects.py`,
`record_mcscf_logs.py` (the SOSCF/CASSCF log baseline). The strict Python gate
needs `PYTHONPATH=build/a1-dependencies-validation/python-deps` for `opt_einsum`.

**Pitfalls met so far:**

- **Stale objects fake edges.** Objects from before each library extraction stay in
  `CMakeFiles/<target>.dir`. A symbol graph read from the directories showed basis,
  integral and RI edges that no longer exist. Read the objects listed in
  `compile_commands.json`, and delete the rest after each build; the first cleanup
  removed 1,358 (153 MiB).
- **Fixtures copy the library's sources.** The ownership fixtures run the real
  policy module against stub trees. Adding a source or a link to a library breaks
  every fixture that builds it until the stubs gain it; 2a failed 13 tests this way.
- **Earlier checks fire first.** An integral variant carries its basis variant, so
  a mismatched-engine fixture now trips the basis check. Build such fixtures with
  OpenMP off, where both sides share the serial basis, or check the module alone.
- **Do not switch branches while gates run.** CTest runs the contract checker from
  the working tree; a switch to the next slice ran its checker against this build.

## Decisions

- **The moved solvers live in `scf/`,** namespace `HartreeFock::SCF`. Their only
  callers outside CASSCF are `scf/scf.cpp` and `dft/driver.cpp`, and CASSCF
  depending on `scf/` points the right way.
- **`scf` and `orbital_hessian` are one library.** They are the only mutual pair
  the graph keeps after the moves.
- **A library follows the engines it calls** even when that duplicates an object
  (`planck_transforms_mpi` equals `planck_transforms_openmp`); MPI consumers must
  not reach OpenMP engines.

**Open:** how this meets A3. The DFT driver calls the solvers directly; if A3
extracts an SCF service first, its interface should take them.

## Ruled out

- **One `post_hf` archive:** it propagates `planck_cc_generated` to `planck-dft`.
- **One library per directory:** directory lines are not the call graph
  (`multipole.cpp`, the CASSCF-hosted solvers, the MP2 wrappers).
- **Splitting `scf` from `orbital_hessian`:** both call each other through
  interfaces that belong together.
- **Moving the `dft/` headers inside a library slice:** no link edge depends on
  them, and `angular.h` also needs a namespace change.
