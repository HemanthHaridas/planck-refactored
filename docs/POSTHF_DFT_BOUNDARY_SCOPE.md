# How should `planck-dft` stay independent of CC and CASSCF without a hand-maintained source list?

Part of A1 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). The
mechanical library slices are in [BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md);
this document covers the part that moves code and changes ownership. Done and open
work are tracked in [Open Work](../vault/Status/Open%20Work.md).

## Status (2026-12-12)

| Step | What it does | Compiles | State |
| --- | --- | --- | --- |
| 1 | SOSCF solvers out of CASSCF into `scf/` | — | qualified, [#204](https://github.com/HemanthHaridas/planck-refactored/pull/204) |
| 2a | `multipole` into the integrals libraries; MP2 gradient wrappers into MP2 | 7 → 4 | qualified, [#205](https://github.com/HemanthHaridas/planck-refactored/pull/205) |
| 2b | `planck_transforms_*` | 12 → 4 | qualified, [#207](https://github.com/HemanthHaridas/planck-refactored/pull/207) |
| 2c | `planck_solvation_*`, `planck_gradient_*` | 12 → 6 | qualified, `a1/solvation-gradient-libraries` |
| 2d | `planck_io` | 15 → 3 | qualified, `a1/io-library` |
| 2e | Fock builders out of `scf.cpp`, breaking `scf` ↔ `orbital_hessian` | — | qualified, `a1/fock-build` |
| **2f** | **`planck_scf_*`, `planck_response_*`, `planck_scf_solvers`** | **53 → 31** | **analysed; depends on 2e** |
| 2g onward | populations/bsse, MP2, opt/freq, CASSCF/CI, CC | — | open |
| 3 | DFT boundary contract; delete `POSTHF_DFT_SRC` | — | open |

Every step is stacked on #203 and qualified locally on macOS/GCC 15.

Where the property stands today:

- `planck-dft`, `planck-udh-validation` and `planck-ri-cphf-matrix` define no
  `Correlation::CASSCF` symbol (38 in `planck-dft` before step 1).
- `POSTHF_DFT_SRC` is down from 15 files to 11: MP2, the CPHF solvers and
  `orbital_hessian`.
- The module graph has no cycle since 2e: `scf` → `orbital_hessian` →
  `scf/fock_build` → engines, RI, basis.

2e passed every gate (table under [Gates](#gates)). A smoke run of the 206
cases that write an FCIDUMP or name a libxc functional also passed, except the
four `*_rccsdt_sto3g` cases, which fail on routing before 2d.

**Decisions needed:** the shape of the SCF library slice (2f), proposed below,
and whether to delete the uncalled `SCF::exchange_matrix` (2e kept it).

## Answer in brief

Keep the **property**: the DFT binary does not build or link coupled cluster,
CASSCF/RASSCF/CI, or `planck_cc_generated`. Drop the **mechanism**: the curated
`POSTHF_DFT_SRC` list in `CMakeLists.txt`. Three things replace it:

1. **Move misplaced code below the boundary.** SCF's augmented-Hessian solver and
   orbital rotation lived in CASSCF; the multipole integrals lived in
   `populations/`; the MP2 gradient workflows lived in `gradient/`.
2. **Own `post_hf` and its neighbours in static libraries along the measured call
   graph**, one per module per compile policy its consumers use, from the bottom
   up. The graph is a DAG once the moves are made; the last cycle, `scf` ↔
   `orbital_hessian`, broke by moving the Fock builders out of `scf.cpp` (2e).
3. **Enforce the property by contract:** `planck-dft`, `planck-udh-validation`
   and `planck-ri-cphf-matrix` must not reach the CC, CASSCF/CI or generated-CC
   targets in their transitive build graph. Then delete `POSTHF_DFT_SRC`.

## Why a list cannot keep the property

`POSTHF_DFT_SRC` names the `post_hf` files that the three DFT-side targets compile
instead of the full `POSTHF_SRC`, justified by a comment that traced call chains by
hand. Nothing checks it:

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
| 1 | transforms | `post_hf/integrals.cpp` | layer 0 | owned |
| 1 | solvation | `solvation/pcm.cpp` | engines, basis | owned |
| 1 | gradient primitives | `gradient/gradient.cpp` | solvation, engines, RI, ECP | owned |
| 1 | io | `io/` | lookup | 2d |
| 2 | response | `scf/fock_build.cpp` (new), `post_hf/orbital_hessian.cpp` | engines, basis, RI | 2e, 2f |
| 2 | scf | `scf/` | response, engines, basis, RI, ECP, symmetry, io, solvation, transforms | 2f |
| 3 | populations, bsse | `populations/`, `bsse/` | scf | open |
| 3 | MP2 | `mp2*.cpp`, `rhf_response`, `uhf_response` | gradient, scf, transforms | open |
| 4 | opt, freq | `opt/`, `freq/` | gradient, MP2, scf, populations | open |
| 4 | CASSCF/CI | `casscf/`, `ci/`, `fci`, `fciqmc_driver` | scf, transforms | open |
| 5 | CC | `post_hf/cc/` | CASSCF/CI (`ci/strings`), transforms, `planck_cc_generated` | open |
| top | front ends | `dft/`, `driver.cpp`, `hf_driver.cpp`, `mpi/` | anything below | — |

`planck-dft` already reaches neither CASSCF/CI nor CC on this graph, so the
contract in step 3 holds once it can be stated.

### How the cycles and misplaced edges were resolved

| Edge | Cause | Resolution |
| --- | --- | --- |
| `scf` → CASSCF | SOSCF called `solve_augmented_hessian` (Eigen only) and `apply_orbital_rotation` (1 of `casscf/orbital.cpp`'s 94 symbols) | Both moved to `scf/aug_hessian` and `scf/orbital_rotation`, namespace `SCF` (step 1) |
| `scf`, `bsse`, `cc` → `populations` | All three called `ObaraSaika::_compute_multipole_matrices`, integral code in `populations/multipole.cpp` | `multipole` joined the integrals libraries, which link the basis of their policy (2a) |
| `gradient` ↔ `mp2` | `gradient.cpp`'s `compute_{r,u}mp2_gradient` ran the MP2 kernel; `mp2_gradient.cpp` uses the gradient primitives | The wrappers moved to `mp2_gradient.{h,cpp}`, namespace `Gradient`; the nuclear-repulsion gradient became a public primitive (2a) |
| io → libxc | `io.cpp` resolved custom functional names with `DFT::XC::functional_id` under `USING_Libxc`, which also pulled `<omp.h>`: three objects | `parse_input` takes an optional resolver; the DFT and MPI front ends pass `DFT::XC::functional_id`, `hartree-fock` passes nothing (2d) |
| io → transforms | `fcidump.cpp` built the MO ERIs itself; its only caller is `hf_driver.cpp` | `write_fcidump` takes an `MOERIBuilder`, which `hf_driver.cpp` supplies; it runs after the reference checks, so a rejected reference computes nothing (2d) |
| `scf` ↔ `orbital_hessian` | SOSCF uses `OrbitalHessian`; its only call back is `SCF::fock_batch` | The four Fock builders moved from `scf.cpp` to `scf/fock_build.cpp`, below both (2e) |

The CPHF solvers (`rhf_response`, `uhf_response`) call `orbital_hessian`, and only
`mp2_gradient.cpp` includes them, so they belong to the MP2 library.

### How each library is shaped

- **One library per module per policy its consumers use**
  (`cmake/PlanckPolicyLibraries.cmake`), created on first use: `serial`,
  `openmp`, `openmp_runtime` (compiler OpenMP, serial loops) and `mpi`. A module
  that calls an MPI-distinct library follows it, even if its own source ignores
  `USE_MPI`, so an MPI consumer reaches only MPI engines.
- **One policy-free library when nothing differs.** A module whose sources and
  callees are the same under every policy is built once (`planck_symmetry`,
  `planck_io`).
- **A library owns its source; consumers link it.** The source leaves every
  glob and explicit list, and each consumer calls `planck_link_<module>` at the
  policy it already compiled with. A helper that both creates and links a library
  is split into `_planck_<module>_library` and `planck_link_<module>` when a
  higher library must link it.
- **Each library is checked by `tests/check_build_contracts.py`**: one owner per
  source per policy, the right policy and definitions, no mixed variants through
  intermediate libraries, no forbidden external builds (io forbids libxc). A
  module claims its whole directory, so any other compiled source there is
  rejected; a module in a partly owned directory sets `partial_directory` and
  claims only its listed sources (transforms in `post_hf/`). Each module has an
  ownership fixture test (`tests/test_*_build_ownership.py`).

### The owned libraries

| Source | Before (objects) | Library | Why that shape | Calls |
| --- | --- | --- | --- | --- |
| `post_hf/integrals.cpp` | 3: `serial`, `openmp_runtime` (same preprocessed, `-fopenmp`), `openmp` = `mpi` | `planck_transforms_*` | follows the engines | engines, RI, basis |
| `solvation/pcm.cpp` | 1 | `planck_solvation_*` | follows the engines | engines, basis, elements |
| `gradient/gradient.cpp` | 3: `integrals/base.h` brings `base/mpi_env.h` (`USE_MPI`), and one `#pragma omp` is unguarded | `planck_gradient_*` | follows the engines | solvation, engines, RI, ECP, Rys roots, Boys loader |
| `integrals/multipole.cpp` | one per policy | `planck_integrals_*` | integral code | basis |
| `io/io.cpp`, `checkpoint.cpp`, `fcidump.cpp` | `io.cpp` 3 (libxc; see above), the others 1 | `planck_io` | identical once libxc and the transform left | lookup |

Every old consumer compile of each source preprocesses identically, with
identical code-generation flags, to the library object of its policy, and no
other target compiles it. For io, whose sources 2d edits, the old commands run
on the new sources with `-DUSING_Libxc` removed; `planck_io` drops their
`-fopenmp`, which changes nothing because no io object contains `#pragma omp`.

## Breaking the last cycle (2e)

`scf.cpp` → `orbital_hessian.cpp` is SOSCF's use of `OrbitalHessian::rhf`,
`::uhf` and its `operator()`. The other direction is one symbol,
`SCF::fock_batch`.

`fock_batch` belongs to a group in `scf.cpp` (lines 396–537) that the SCF loops
never call: four public builders of J/K for given densities.

| Function | Callers | Calls |
| --- | --- | --- |
| `fock_batch` | `orbital_hessian.cpp`, `freq/analytic_hessian.cpp` | engines (`_compute_2e_fock_batch`), RI (`build_ri_j`, `build_ri_k`), basis lifts |
| `two_electron_fock`, `two_electron_fock_uhf` | `mp2_gradient.cpp` | engines, RI (`build_ri_fock_*`), basis lifts |
| `exchange_matrix` | none in code (`docs/IR_RAMAN_SPECTRA.md` still describes it) | engines, RI, basis lifts |

All four also use `integral_ops(calc)`, three lines in `scf.cpp`'s anonymous
namespace that the SCF loop's direct builders use too. Nothing else in `scf.cpp`
is needed. (`dft/ks_orbital_hessian.cpp` calls the engine-level
`_compute_2e_fock_batch` directly, not `fock_batch`.)

Done: the four builders moved to `scf/fock_build.{h,cpp}`, unchanged, keeping
namespace `HartreeFock::SCF` and their signatures. `integral_ops` is a public
inline in `fock_build.h`, which `scf.h` includes, so no caller changed;
`orbital_hessian.cpp` includes only `fock_build.h`. The `scf/` glob picks the new
file up, and every target that compiles `orbital_hessian.cpp` also compiles
`SCF_SRC`. On the live objects of `hartree-fock`, `planck-dft` and `planck-mpi`
(`symbol_graph.py`, with `scf/fock_build.cpp` mapped as its own module):

| Module | Calls |
| --- | --- |
| `fock_build` | basis, integrals, RI |
| `response` (`orbital_hessian`, CPHF) | `fock_build` |
| `scf` | basis, integrals, io, lookup, response, RI, solvation, symmetry, transforms |

No cycles. A rebuild after the build compiles nothing.

`exchange_matrix` still has no caller; 2e moved it rather than deciding. Delete
it, or keep it for the dynamic-Raman route the docs describe.

## Next: the SCF libraries (2f)

`scf/` (nine sources since 2e) and `post_hf/orbital_hessian.cpp` compile 53
times: 5 for each of the ten in the main targets, plus three serial tests that each compile
one file (`planck-casscf-internal`: `orbital_rotation`;
`planck-semicanonical-rohf`: `semicanonical`; `planck-working-state-rebuild`:
`working_state`).

| Source | Objects | Calls |
| --- | --- | --- |
| `scf.cpp` | 3: `openmp`, `openmp_runtime`, `mpi`. `base/mpi_env.h` reads `USE_MPI`, and `symmetry/skeleton_eri.h` has four `#pragma omp atomic write` under `USE_OPENMP` | engines, basis, RI, solvation, symmetry, `orbital_hessian` |
| `sad.cpp`, `checkpoint_projection.cpp`, `working_state.cpp` | 1 each | engines, basis, ECP, symmetry, lookup; `checkpoint_projection` calls io (`Checkpoint::project_density`) |
| `stability.cpp` | 1 | transforms, `scf.cpp` |
| `post_hf/orbital_hessian.cpp` | 1 | `scf/fock_build.cpp` (`fock_batch`) |
| `scf/fock_build.cpp` (2e) | 1 (5 compiles, identical across `openmp`, `openmp_runtime`, `mpi`) | engines, basis, RI |
| `aug_hessian.cpp`, `orbital_rotation.cpp`, `semicanonical.cpp` | 1 each | nothing in the project (Eigen only) |

The serial tests differ from the others only by `-fopenmp`, and none of the
nine single-object sources (with `fock_build.cpp`) contains `#pragma omp`.

Proposed design:

1. **`planck_response_{serial,openmp,openmp_runtime,mpi}`** owning
   `scf/fock_build.cpp` and `post_hf/orbital_hessian.cpp` (a
   `partial_directory` claim). Like the two symmetry modules, the scf and
   response modules share `src/scf/` and list their sources. It follows the engines and links that policy's
   integrals, basis and RI. `freq/analytic_hessian.cpp` and, later, the MP2
   library link it.
2. **`planck_scf_{serial,openmp,openmp_runtime,mpi}`** owning `scf.cpp`,
   `sad.cpp`, `stability.cpp`, `checkpoint_projection.cpp` and
   `working_state.cpp`. It links the response library of its policy, plus that
   policy's integrals, basis, RI, ECP, solvation, transforms and symmetry
   libraries and `planck_io`.
3. **A policy-free `planck_scf_solvers`** owning `aug_hessian.cpp`,
   `orbital_rotation.cpp` and `semicanonical.cpp`. The SCF libraries link it, and
   so do CASSCF and the two serial tests that use one solver.

That is 3 + 2 × 4 + 5 × 4 = 31 compiles instead of 53. Without 2e, one SCF library holding
`orbital_hessian` gives 27; without the solvers library, 36.

## Later slices and step 3

In layer order after 2f: **populations and bsse; MP2** with the CPHF solvers;
**opt and freq; CASSCF/CI; CC.** Each needs the per-source analysis above before it
is built. Known so far:

- `rhf_response`, `uhf_response` and `orbital_hessian` compile to one object across
  `openmp`, `openmp_runtime` and `mpi`; their libraries still follow the engines
  they reach through scf.
- Lower layers include header-only code from `dft/`: `dft/response_gmres.h` (GMRES)
  from `rhf_response`, `uhf_response`, `polarizability` and `analytic_hessian`;
  `dft/base/angular.h` (5,030-line Lebedev quadrature, namespace `DFT`) from
  `solvation/pcm.cpp`. They add no link edge, but they belong below `dft/`. Move
  each as its own change, not inside a library slice; `angular.h` also needs its
  namespace renamed.

**Step 3:** a negative boundary in `tests/check_build_contracts.py`, beside the
rule that detached oracles must not reach `src/dft/driver.cpp`. A fixture shows it
rejects a direct link and one routed through an intermediate library. Then delete
`POSTHF_DFT_SRC` and its comment.

## Gates

| Gate | 1 | 2a | 2b | 2c | 2d | 2e |
| --- | --- | --- | --- | --- | --- | --- |
| Full build, real-tree contract check | pass | pass | pass | pass | pass | pass |
| Old consumer compiles vs the library of their policy (preprocessed) | — | 7/7 | 12/12 | 7/7, 5/5 | 15/15 | — (no library) |
| Strict Python selection | 225 | 225 | 232 | 240 | 246 | 246 |
| SOSCF/CASSCF/RASSCF/FCI logs against the baseline, timings ignored | 90/90 | 90/90 | 90/90 | baseline recorded | 77/77 | 77/77 |
| CTests at one and four threads | 102 | 102 | 102 | 102 | 102 | 102 |
| Core regressions at one and four threads | 297 | 297 | 297 | 297 | 297 | 297 |
| Generated CC (eleven cases) | — | — | 11/11 | 11/11 | 11/11 | 11/11 |
| MP2 gradient, geomopt and frequency cases | — | 30/30 | 30/30 | 29/29 | 29/29 | 29/29 |
| MPI smoke (RHF, DFT, RI SOSCF; 2 ranks) | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

The log baseline is now 2c's 40 cases and 77 runs (inputs naming `soscf`,
`casscf`, `rasscf` or `fci`; no FCIQMC or MPI), stored in
`build/a1-posthf-analysis/gates-2c/mcscf-logs/`. Steps 1 to 2b used a 48-case,
90-run selection whose logs and selection rule were lost. The compared logs
include every augmented-Hessian step line (`|g|`, `ah_iters`, `ah_residual`,
`cap_fired`) and both SA-2 SAD policies. The MP2 count fell from 30 to 29 because
one fewer case matches the selection in today's manifest. MP2 cases are checked
against their references, not bitwise.

## How to qualify a slice

1. **Baseline first:** save `compile_commands.json`.
2. **Analyse:** the module graph, each source's compile variants, and what each
   object calls.
3. **Build, delete stale objects, check:** the real-tree contract; each old
   consumer compile against the library of its policy; a rebuild that compiles
   nothing.
4. **Gate set,** sequentially, on that build: strict Python; the 77 SOSCF/CASSCF
   runs against the baseline; CTests and core at one and four threads; generated
   CC; MP2 gradients; MPI.

No public numerical result, reference value or tolerance changes.

The helpers live in the local, untracked `build/a1-posthf-analysis/`:

| Helper | Does |
| --- | --- |
| `symbol_graph.py` | module graph of the live objects and owned archives |
| `variants.py` | compile variants of a source, by policy and preprocessed output |
| `preprocess_owned.py` | old consumer compiles against a policy library |
| `stale_objects.py` | lists or deletes objects no target compiles any more |
| `record_mcscf_logs.py` | records the 77 SOSCF/CASSCF/RASSCF/FCI logs |
| `compare_mcscf_logs.py` | compares two recordings, ignoring the start time and timing tokens |

The strict Python gate needs `PYTHONPATH=build/a1-dependencies-validation/python-deps`
for `opt_einsum`.

**Pitfalls:**

- **Stale objects fake edges.** Objects from before each library extraction stay in
  `CMakeFiles/<target>.dir`, and a symbol graph read from the directories shows
  edges that no longer exist. Read the objects listed in `compile_commands.json`,
  and delete the rest after each build.
- **Map each new archive in `symbol_graph.py`.** An unmapped archive drops its
  edges silently; the `scf` → io edge only appeared once `planck_io` was mapped.
- **Fixtures copy the library's sources.** The ownership fixtures run the real
  policy module against stub trees. Adding a source or a link to a library breaks
  every fixture that builds it until the stubs gain it.
- **Earlier checks fire first.** An integral variant carries its basis variant, so
  a mismatched-engine fixture trips the basis check. Build such fixtures with
  OpenMP off, where both sides share the serial basis, or check the module alone.
- **Do not switch branches while gates run.** CTest runs the contract checker from
  the working tree.

## Decisions

- **The moved solvers live in `scf/`,** namespace `HartreeFock::SCF`. Their only
  callers outside CASSCF are `scf/scf.cpp` and `dft/driver.cpp`, and CASSCF
  depending on `scf/` points the right way.
- **A library follows the engines it calls** even when that duplicates an object
  (`planck_transforms_mpi` equals `planck_transforms_openmp`); MPI consumers must
  not reach OpenMP engines.
- **The parser takes the libxc lookup as a parameter** rather than resolving
  names in the DFT driver: messages and their timing stay the same, and
  `hartree-fock` still rejects a libxc name.
- **`write_fcidump` takes a builder for its integrals** rather than moving to
  `post_hf/`: io stays plain I/O and the reference checks still run first.

**Open:** how this meets A3. The DFT driver calls the solvers directly; if A3
extracts an SCF service first, its interface should take them.

## Ruled out

- **One `post_hf` archive:** it propagates `planck_cc_generated` to `planck-dft`.
- **One library per directory:** directory lines are not the call graph
  (`multipole.cpp`, the CASSCF-hosted solvers, the MP2 wrappers).
- **Moving the `dft/` headers inside a library slice:** no link edge depends on
  them, and `angular.h` also needs a namespace change.
- **For the libxc lookup in io:** resolving names in the DFT driver (errors move
  to DFT setup, and `hartree-fock` would accept names it rejects today); choosing
  a resolver at link time (an implicit link rule needing its own contract); a
  libxc axis in the policy libraries, or libxc in `hartree-fock` (both still two
  objects, because `dft/base/wrapper.h` includes `<omp.h>` under `USE_OPENMP`).
- **For `fcidump.cpp`:** moving it to `post_hf/` with the HF driver (15 → 4, and
  front ends compiling a source themselves); putting it in the transforms library
  (15 → 6); building io in the transforms policies (15 → 9).
