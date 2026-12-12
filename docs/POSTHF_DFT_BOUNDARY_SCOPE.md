# How should `planck-dft` stay independent of CC and CASSCF without a hand-maintained source list?

Part of A1 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).
How a module is owned by policy libraries, and the contract that checks it, are
answered in [BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md); this scope covers
the part that moves code and changes ownership. Status lives in
[Open Work](../vault/Status/Open%20Work.md).

## Steps

| Step | What it does | Compiles | PR |
| --- | --- | --- | --- |
| 1 | SOSCF solvers out of CASSCF into `scf/` | — | [#204](https://github.com/HemanthHaridas/planck-refactored/pull/204) |
| 2a | `multipole` into the integrals libraries; MP2 gradient wrappers into MP2 | 7 → 4 | [#205](https://github.com/HemanthHaridas/planck-refactored/pull/205) |
| 2b | `planck_transforms_*` | 12 → 4 | [#207](https://github.com/HemanthHaridas/planck-refactored/pull/207) |
| 2c | `planck_solvation_*`, `planck_gradient_*` | 12 → 6 | [#208](https://github.com/HemanthHaridas/planck-refactored/pull/208) |
| 2d | `planck_io` | 15 → 3 | [#209](https://github.com/HemanthHaridas/planck-refactored/pull/209) |
| 2e | Fock builders out of `scf.cpp`, breaking `scf` ↔ `orbital_hessian` | — | [#210](https://github.com/HemanthHaridas/planck-refactored/pull/210) |
| 2f | `planck_scf_*`, `planck_scf_operators_*`, `planck_scf_solvers` | 53 → 27 | `a1/scf-libraries` |
| 2g | `planck_populations`, `planck_esp_*`, `planck_polarizability_*`, `planck_bsse_*` | 34 → 12 | `a1/population-libraries` |
| **2h** | **`planck_mp2_t2_storage`, `planck_mp2_*`; `POSTHF_DFT_SRC` becomes empty** | **42 → 22** | **analysed; proposed below** |
| **3** | **DFT boundary contract; delete `POSTHF_DFT_SRC`** | — | **after 2h** |
| 4 | Further compile consolidation: DFT core and workflow, CC, opt/freq | ~269 → ~105 | analysed in outline |

Steps 1–2g are implemented and locally qualified on macOS/GCC 15, stacked on
#203 (RI ERI); none is merged. Where the property stands:

- `planck-dft`, `planck-udh-validation` and `planck-ri-cphf-matrix` define no
  `Correlation::CASSCF` symbol (38 in `planck-dft` before step 1).
- `POSTHF_DFT_SRC` is down from 15 files to 11: MP2, the CPHF solvers and
  `orbital_hessian`.
- The module graph of `hartree-fock`, `planck-dft` and `planck-mpi` has no cycle.

Decided (2026-12-12): 2h as proposed, then step 3, then stop and merge; the
consolidation slices follow from `devel`, CASSCF/CI excluded. 2h deletes the
uncalled `SCF::exchange_matrix`: the non-symmetric K of dynamic response goes
through `fock_batch`.

## Answer in brief

Keep the **property**: the DFT binary does not build or link coupled cluster,
CASSCF/RASSCF/CI, or `planck_cc_generated`. Drop the **mechanism**: the curated
`POSTHF_DFT_SRC` list in `CMakeLists.txt`. Three things replace it:

1. **Move misplaced code below the boundary.** SCF's augmented-Hessian solver and
   orbital rotation lived in CASSCF; the multipole integrals in `populations/`;
   the MP2 gradient workflows in `gradient/`; the SCF's J/K builders for given
   densities in `scf.cpp`, above the orbital Hessian that calls them.
2. **Own `post_hf` and its neighbours in static libraries along the measured call
   graph**, one per module per compile policy its consumers use, from the bottom
   up. The graph is now a DAG, so every module can be owned.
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

Lower rows never call higher ones. Measured on the live objects of
`hartree-fock`, `planck-dft` and `planck-mpi`, which share one module graph.

| Layer | Library | Contents | Calls | State |
| --- | --- | --- | --- | --- |
| 0 | existing | lookup, basis, integrals (+ `multipole`), ECP, symmetry, RI | — | owned |
| 1 | transforms | `post_hf/integrals.cpp` | layer 0 | owned |
| 1 | solvation | `solvation/pcm.cpp` | engines, basis | owned |
| 1 | gradient primitives | `gradient/gradient.cpp` | solvation, engines, RI, ECP | owned |
| 1 | io | `io/` | lookup | owned |
| 2 | SCF solvers | `scf/aug_hessian`, `orbital_rotation`, `semicanonical` | — (Eigen) | 2f |
| 2 | SCF operators | `scf/working_state`, `scf/fock_build`, `post_hf/orbital_hessian` | engines, basis, RI, ECP, symmetry | 2f |
| 2 | populations | `populations/mulliken`, `lodwin`, `bond-order` | — (Eigen) | 2g |
| 2 | ESP | `populations/esp.cpp` | engines, basis, elements | 2g |
| 3 | scf | `scf/scf`, `sad`, `stability`, `checkpoint_projection` | operators, solvers, engines, basis, RI, ECP, symmetry, io, solvation, transforms | 2f |
| 3 | polarizability | `populations/polarizability.cpp` | SCF operators, engines, basis | 2g |
| 4 | bsse | `bsse/counterpoise.cpp` | scf, engines, basis, ECP | 2g |
| 4 | MP2 | `mp2*.cpp`, `rhf_response`, `uhf_response` | gradient, scf, SCF operators, transforms | open |
| 5 | opt, freq | `opt/`, `freq/` | gradient, MP2, scf, polarizability | open |
| 4 | CASSCF/CI | `casscf/`, `ci/`, `fci`, `fciqmc_driver` | scf, SCF solvers, transforms | open |
| 5 | CC | `post_hf/cc/` | CASSCF/CI (`ci/strings`), transforms, `planck_cc_generated` | open |
| top | front ends | `dft/`, `driver.cpp`, `hf_driver.cpp`, `mpi/` | anything below | — |

`planck-dft` already reaches neither CASSCF/CI nor CC on this graph, so the
contract in step 3 holds once it can be stated.

### How the cycles and misplaced edges were resolved

| Edge | Cause | Resolution |
| --- | --- | --- |
| `scf` → CASSCF | SOSCF called `solve_augmented_hessian` (Eigen only) and `apply_orbital_rotation` (1 of `casscf/orbital.cpp`'s 94 symbols) | Both moved to `scf/aug_hessian` and `scf/orbital_rotation`, namespace `SCF` (1) |
| `scf`, `bsse`, `cc` → `populations` | All three called `ObaraSaika::_compute_multipole_matrices`, integral code in `populations/multipole.cpp` | `multipole` joined the integrals libraries, which link the basis of their policy (2a) |
| `gradient` ↔ `mp2` | `gradient.cpp`'s `compute_{r,u}mp2_gradient` ran the MP2 kernel; `mp2_gradient.cpp` uses the gradient primitives | The wrappers moved to `mp2_gradient.{h,cpp}`, namespace `Gradient`; the nuclear-repulsion gradient became a public primitive (2a) |
| io → libxc | `io.cpp` resolved custom functional names with `DFT::XC::functional_id` under `USING_Libxc`, which also pulled `<omp.h>`: three objects | `parse_input` takes an optional resolver; the DFT and MPI front ends pass `DFT::XC::functional_id`, `hartree-fock` passes nothing (2d) |
| io → transforms | `fcidump.cpp` built the MO ERIs itself; its only caller is `hf_driver.cpp` | `write_fcidump` takes an `MOERIBuilder`, which `hf_driver.cpp` supplies; it runs after the reference checks, so a rejected reference computes nothing (2d) |
| `scf` ↔ `orbital_hessian` | SOSCF uses `OrbitalHessian`; its only call back was `SCF::fock_batch` | `fock_batch`, `two_electron_fock`, `two_electron_fock_uhf` and `exchange_matrix` (uncalled; deleted in 2h) moved unchanged from `scf.cpp` to `scf/fock_build.{h,cpp}`, with `integral_ops` a public inline there; `scf.h` includes it, so no caller changed (2e) |

After 2e: `fock_build` → basis, integrals, RI; `response` (`orbital_hessian`, the
CPHF solvers) → `fock_build`; `scf` → response and the lower libraries. The CPHF
solvers (`rhf_response`, `uhf_response`) call `orbital_hessian`, and only
`mp2_gradient.cpp` includes them, so they belong to the MP2 library.

### The owned libraries

| Source | Before (objects) | Library | Calls |
| --- | --- | --- | --- |
| `integrals/multipole.cpp` | one per policy | `planck_integrals_*` | basis |
| `post_hf/integrals.cpp` | 3: `serial`, `openmp_runtime` (same preprocessed, `-fopenmp`), `openmp` = `mpi` | `planck_transforms_*` | engines, RI, basis |
| `solvation/pcm.cpp` | 1 | `planck_solvation_*` | engines, basis, elements |
| `gradient/gradient.cpp` | 3: `integrals/base.h` brings `base/mpi_env.h` (`USE_MPI`), and one `#pragma omp` is unguarded | `planck_gradient_*` | solvation, engines, RI, ECP, Rys roots, Boys loader |
| `io/io.cpp`, `checkpoint.cpp`, `fcidump.cpp` | `io.cpp` 3 (libxc), the others 1 | `planck_io` | lookup |

Every old consumer compile of each source preprocesses identically, with
identical code-generation flags, to the library object of its policy, and no
other target compiles it. For io, whose sources 2d edits, the old commands run
on the new sources with `-DUSING_Libxc` removed; `planck_io` drops their
`-fopenmp`, which changes nothing because no io object contains `#pragma omp`.

## The SCF libraries (2f)

`scf/` (nine sources since 2e) and `post_hf/orbital_hessian.cpp` compiled 53
times: 5 for each of the ten in the main targets, plus three serial tests that
each compiled one file (`planck-casscf-internal`: `orbital_rotation`;
`planck-semicanonical-rohf`: `semicanonical`; `planck-working-state-rebuild`:
`working_state`). Every source except `scf.cpp` compiled to one object across
`openmp`, `openmp_runtime` and `mpi`; `scf.cpp` to three (`base/mpi_env.h` reads
`USE_MPI`, and `symmetry/skeleton_eri.h` has four `#pragma omp atomic write` under
`USE_OPENMP`). The serial tests differed only by `-fopenmp`, and none of the
single-object sources contains `#pragma omp`.

| Library | Owns | Compiles | Calls |
| --- | --- | --- | --- |
| `planck_scf_solvers` (one copy) | `aug_hessian`, `orbital_rotation`, `semicanonical` | 3 | nothing in the project |
| `planck_scf_operators_{serial,openmp,openmp_runtime,mpi}` | `working_state`, `fock_build`, `post_hf/orbital_hessian` | 12 | engines, basis, RI, ECP, `planck_symmetry` |
| `planck_scf_{openmp,openmp_runtime,mpi}` | `scf`, `sad`, `stability`, `checkpoint_projection` | 12 | operators, solvers, engines, basis, RI, ECP, symmetry integrals, transforms, solvation, io |

53 compiles become 27. The proposal before implementation put `working_state.cpp`
in the SCF-loop library (31 compiles). Its one serial consumer,
`planck-working-state-rebuild`, would then have needed a `planck_scf_serial`, and
with it serial `scf.cpp` and `pcm.cpp` objects that no build had compiled.
`working_state.cpp` calls only basis, ECP, the engines and `planck_symmetry`, so it
sits with the other operators the SCF loop builds on.

The operators module spans `scf/` and `post_hf/`, so its contract entry claims
its sources by path from `src/` (`partial_directory`); the SCF and solver modules
share `src/scf/` and list their sources. All 53 old compiles preprocess to their
library's object with the same code-generation flags (the solvers' up to
`-fopenmp`), and no other target compiles them.

## Populations, properties and bsse (2g)

`populations/` (five sources) and `bsse/counterpoise.cpp` compile 34 times. Every
source preprocesses identically under every policy; the one serial test,
`planck-population-analysis`, differs only by `-fopenmp`, and none contains
`#pragma omp`.

| Source | Compiles | Consumers | Calls |
| --- | --- | --- | --- |
| `mulliken.cpp`, `lodwin.cpp`, `bond-order.cpp` | 6 each | main targets; `planck-population-analysis` (serial) | nothing in the project (Eigen, BLAS) |
| `esp.cpp` | 6 | main targets; `planck-esp-points` (openmp) | `_compute_electronic_potential`, `to_cartesian`, `element_from_z` |
| `polarizability.cpp` | 5 | main targets | `OrbitalHessian`, `_compute_multipole_matrices`, `to_working` |
| `bsse/counterpoise.cpp` | 5 | main targets | `run_rhf`/`run_uhf`/`run_rohf`, `read_gbs_basis`, the one-electron and ECP integrals |

The layering assumed all of populations sits above SCF. Measured, only
counterpoise calls the SCF loops; polarizability needs only the orbital Hessian,
ESP only the engines, and the three population analyses nothing. Callers: the HF
and DFT front ends use all six; `freq/` uses polarizability's response solvers
(`solve_frequency_response`, `compute_scf_polarizability`). Counterpoise takes
the KS sub-calculation as a `std::function`, so it reaches nothing in `dft/`.

Shape:

1. **A policy-free `planck_populations`** owning the Mulliken, Löwdin and Mayer
   analyses. The main targets and the serial test link it.
2. **`planck_esp_{openmp,openmp_runtime,mpi}`**, following the engines, linking
   their integrals, basis and `planck_elements`. `planck-esp-points` links
   `planck_esp_openmp`, which keeps that test free of SCF code as its CMake
   comment requires; that is why ESP does not share a library with
   polarizability.
3. **`planck_polarizability_{openmp,openmp_runtime,mpi}`**, linking the SCF
   operators, integrals and basis of its policy.
4. **`planck_bsse_{openmp,openmp_runtime,mpi}`**, linking `planck_scf_*` and the
   integrals, ECP and basis of its policy.

No serial variant of the last three is needed: no serial consumer exists. That
is 3 + 3 × 3 = 12 compiles instead of 34. Implemented as proposed; the contract
also forbids the ESP library any SCF library. The three population modules share
`src/populations/` and list their sources; bsse claims its directory.

## Next: MP2 (2h)

After 2g, 343 compiles of 66 files remain outside libraries. MP2 and the CPHF
solvers are eight of those files, 42 compiles, and they are everything left in
`POSTHF_DFT_SRC`.

| Source | Compiles | Objects | Calls (outside MP2) |
| --- | --- | --- | --- |
| `mp2.cpp` | 5 | 1 | — |
| `mp2_internal.cpp` | 5 | 2 (`mpi` distinct) | transforms, RI |
| `mp2_rmp2.cpp`, `mp2_ump2.cpp` | 5 each | 2 (`mpi` distinct) | SCF solvers (`ump2`: semicanonical) |
| `mp2_gradient.cpp` | 5 | 3; four unguarded `#pragma omp` | gradient primitives, SCF operators, transforms, RI, engines, basis, Rys roots, Boys loader |
| `rhf_response.cpp`, `uhf_response.cpp` | 5 each | 1 | SCF operators (`OrbitalHessian`) |
| `mp2_t2_storage.cpp` | 7 | 1; no `#pragma omp` | nothing; also compiled by `planck-dh-pt2-amplitude-density` and `planck-dft-coulomb-response` |

MP2 does not call the SCF loops: it sits on the SCF operators and solvers.
Its callers are the front ends, `opt/geomopt.cpp` and `dft/driver.cpp`. Within
MP2: `mp2` → `rmp2`; `rmp2` → `internal`, `t2_storage`; `ump2` → `internal`;
`mp2_gradient` → `rmp2`, `ump2`, the two CPHF solvers.

Proposed:

1. **A policy-free `planck_mp2_t2_storage`.** The DFT core needs it without the
   rest of MP2 (`dft/dh_pt2_gradient.cpp`, and the two DH tests that compile it
   alone); a copy inside `planck_mp2_*` would make them depend on the gradient
   and SCF-operator libraries.
2. **`planck_mp2_{openmp,openmp_runtime,mpi}`** owning the other seven, following
   the engines, linking the transforms, RI, gradient primitives, SCF operators and
   solvers and `planck_mp2_t2_storage` of its policy. No serial consumer exists.

That is 1 + 7 × 3 = 22 compiles instead of 42, and it leaves `POSTHF_DFT_SRC`
empty, so 2h deletes it. The CPHF solvers' include of `dft/response_gmres.h`
stays a header-only edge (see below).

## Step 3: the boundary contract

Once `POSTHF_DFT_SRC` is gone, the property needs its own check. CASSCF/CI and
CC are compiled directly by `hartree-fock` and `planck-mpi`, not owned by
libraries, so the contract is stated on sources: no target in the transitive
build graph of `planck-dft`, `planck-udh-validation` or `planck-ri-cphf-matrix`
compiles a source under `post_hf/casscf/`, `post_hf/ci/`, `post_hf/cc/`,
`post_hf/fci.cpp` or `post_hf/fciqmc_driver.cpp`, and none reaches
`planck_cc_generated`. `check_build_contracts.py` already checks the same kind of
rule for the oracles and `src/dft/driver.cpp` (`forbidden_sources`). A fixture
shows a direct source, one routed through an intermediate library and a
`planck_cc_generated` link are rejected. Step 3 does not need CASSCF or CC
libraries.

## After step 3: compile consolidation

These no longer bear on the boundary property; they reduce compile actions.
Measured on the file-level call graph (`build/a1-posthf-analysis/2h/`):

- **DFT (172 compiles of 21 files).** `driver.cpp` and `udh_driver.cpp` call each
  other and are the only DFT files that call opt, freq and MP2. The other 18
  (besides `main.cpp`) call only libraries and each other. A DFT core library (following the engines;
  libxc public), a policy-free library for the three files with serial test
  consumers that call nothing (`response_packing`, `udh_pt2_gradient`,
  `uks_level_shift`), and a DFT workflow library for `driver`, `udh_driver` and
  `dispersion` (so D3/D4 stay out of the core and the oracles still reach no
  `driver.cpp`) give about 55 compiles. `planck-dft` keeps `main.cpp`.
- **CC (77 compiles of 19 files).** Only `generated_kernel_registry`, `rccgen`,
  `uccgen`, `tensor_backend` and `ccsdt` reach `planck_cc_generated`. `common`,
  `amplitudes`, `diis`, `cc_amplitude_checkpoint`, `solver_arbitrary`,
  `generated_arbitrary_runtime` and `tensor_optimized` call nothing outside CC and
  contain no `#pragma omp`: one policy-free copy instead of 42 compiles (their
  ten serial CC tests account for most). The transform-dependent files and the
  generated layer follow the engines. About 38 compiles.
- **opt and freq (20 compiles of 4 files).** `freq/hessian.cpp` calls
  `opt/geomopt.cpp`; neither calls DFT. `planck_opt_*` and `planck_freq_*` in
  three policies give 12.
- **CASSCF/CI (28 compiles of 11 files): not worth a library.** Only
  `hartree-fock` and `planck-mpi` (one shared object) and a serial subset in
  `planck-casscf-internal` compile them. Following the engines would need serial,
  OpenMP and MPI copies of all eleven: 33 compiles, more than today.

Known edges that need no library: lower layers include header-only code from
`dft/`. `dft/response_gmres.h` (GMRES) is included by `rhf_response`,
`uhf_response`, `polarizability` and `analytic_hessian`; `dft/base/angular.h`
(5,030-line Lebedev quadrature, namespace `DFT`) by `solvation/pcm.cpp`. They add
no link edge, but they belong below `dft/`. Move each as its own change;
`angular.h` also needs its namespace renamed.

## Gates

| Gate | 1 | 2a | 2b | 2c | 2d | 2e | 2f | 2g |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full build, real-tree contract check | pass | pass | pass | pass | pass | pass | pass | pass |
| Old consumer compiles vs the library of their policy (preprocessed) | — | 7/7 | 12/12 | 7/7, 5/5 | 15/15 | — (no library) | 53/53 | 34/34 |
| Unlicensed native subsets, serial and OpenMP (13 each) | — | — | — | — | — | — | pass | pass |
| Strict Python selection | 225 | 225 | 232 | 240 | 246 | 246 | 256 | 265 |
| SOSCF/CASSCF/RASSCF/FCI logs against the baseline, timings ignored | 90/90 | 90/90 | 90/90 | baseline recorded | 77/77 | 77/77 | 77/77 | 77/77 |
| CTests at one and four threads | 102 | 102 | 102 | 102 | 102 | 102 | 102 | 102 |
| Core regressions at one and four threads | 297 | 297 | 297 | 297 | 297 | 297 | 297 | 297 |
| Generated CC (eleven cases) | — | — | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 |
| MP2 gradient, geomopt and frequency cases | — | 30/30 | 30/30 | 29/29 | 29/29 | 29/29 | 29/29 | 29/29 |
| MPI smoke (RHF, DFT, RI SOSCF; 2 ranks) | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

The log baseline is 2c's 40 cases and 77 runs (inputs naming `soscf`, `casscf`,
`rasscf` or `fci`; no FCIQMC or MPI), stored in
`build/a1-posthf-analysis/gates-2c/mcscf-logs/`. Steps 1 to 2b used a 48-case,
90-run selection whose logs and selection rule were lost. The compared logs
include every augmented-Hessian step line (`|g|`, `ah_iters`, `ah_residual`,
`cap_fired`) and both SA-2 SAD policies. The MP2 count fell from 30 to 29 because
one fewer case matches the selection in today's manifest. MP2 cases are checked
against their references, not bitwise. 2f ran the native subsets because
`planck-semicanonical-rohf` is in them; the OpenMP tree's license was moved aside
for the gate and restored. 2d also passed a smoke run of the 206
cases that write an FCIDUMP or name a libxc functional, except the four
`*_rccsdt_sto3g` cases, which fail on routing before 2d.

## How to qualify a slice

1. **Baseline first:** save `compile_commands.json`.
2. **Analyse:** the module graph, each source's compile variants, and what each
   object calls.
3. **Build, delete stale objects, check:** the real-tree contract; each old
   consumer compile against the library of its policy; a rebuild that compiles
   nothing.
4. **Gate set,** sequentially, on that build (`run_gates.sh` under
   `build/a1-posthf-analysis/<step>/gates/`): strict Python; the 77
   SOSCF/CASSCF runs against the baseline; CTests and core at one and four
   threads; generated CC; MP2 gradients; MPI.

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

- **Stale objects fake edges.** Read the objects listed in
  `compile_commands.json`, and delete the rest after each build.
- **Map each new module in `symbol_graph.py`.** An unmapped archive drops its
  edges silently (the `scf` → io edge only appeared once `planck_io` was mapped),
  and a source mapped by directory hides a moved module (`scf/fock_build.cpp`
  reads as `scf` until mapped on its own).
- **Fixtures copy the library's sources.** The ownership fixtures run the real
  policy module against stub trees. Adding a source or a link to a library breaks
  every fixture that builds it until the stubs gain it.
- **Earlier checks fire first.** An integral variant carries its basis variant, so
  a mismatched-engine fixture trips the basis check. Build such fixtures with
  OpenMP off, where both sides share the serial basis, or check the module alone.
- **Do not switch branches while gates run.** CTest runs the contract checker from
  the working tree. Use a separate worktree for other work.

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
- **The cycle was broken before the SCF library slice** (2e), so every module
  boundary is acyclic. Keeping `orbital_hessian` inside one SCF library would
  have compiled 27 times instead of 31.

**Open:** how this meets A3. The DFT driver calls the solvers directly; if A3
extracts an SCF service first, its interface should take them.

## Ruled out

- **One `post_hf` archive:** it propagates `planck_cc_generated` to `planck-dft`.
- **One library per directory:** directory lines are not the call graph
  (`multipole.cpp`, the CASSCF-hosted solvers, the MP2 wrappers, the Fock
  builders).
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
