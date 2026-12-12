# How should `planck-dft` stay independent of CC and CASSCF without a hand-maintained source list?

Answered 2026-12-12 (opened as a scope 2026-12-08). Status lives in
`vault/Status/`.

## Answer

**By a build contract on the DFT targets' dependency graph, made possible by
moving misplaced code below the boundary and owning everything the DFT side uses
in policy libraries.** `planck-dft`, `planck-udh-validation` and
`planck-ri-cphf-matrix` reach no source under `post_hf/casscf/`, `post_hf/ci/` or
`post_hf/cc/`, nor `post_hf/fci.cpp` or `post_hf/fciqmc_driver.cpp`, and no
`planck_cc_generated`; `tests/check_build_contracts.py` checks it on every
configure. The curated `POSTHF_DFT_SRC` list is deleted.

Three things replaced the list:

1. **Misplaced code moved below the boundary.** SCF's augmented-Hessian solver and
   orbital rotation lived in CASSCF; the multipole integrals in `populations/`;
   the MP2 gradient workflows in `gradient/`; the SCF's J/K builders for given
   densities in `scf.cpp`, above the orbital Hessian that calls them.
2. **Everything the DFT side uses is owned by libraries** along the measured call
   graph, one per module per compile policy its consumers use, from the bottom
   up ([BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)). The module graph has
   no cycle.
3. **The property is a contract on sources.** CASSCF/CI and CC are compiled
   directly by `hartree-fock` and `planck-mpi`, so the rule names their sources
   and needs no library for them.

Part of A1 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).

## Why a list could not keep the property

`POSTHF_DFT_SRC` named the `post_hf` files that the three DFT-side targets
compiled instead of the full `POSTHF_SRC`, justified by a comment that traced
call chains by hand. Nothing checked it:

- A new call from DFT, SCF, gradient or frequency code into an unlisted file
  failed to link only in the DFT targets, with an undefined symbol far from its
  cause.
- Files that stopped being needed stayed listed. Two of the original 15 were dead
  in `planck-dft` (`casscf/aug-hessian-orbital.cpp`, `cc/diis.cpp`; both are live
  in CASSCF and CC), and two more were there for one function each.
- The list hid misplaced modules: three CASSCF files were listed only because
  SOSCF called two general solvers that lived under `post_hf/casscf/`.

One broad `post_hf` archive would not keep the property either. The linker
extracts only referenced objects, but CMake propagates an archive's target
dependencies, so `planck-dft` would wait for and link `planck_cc_generated`, the
generated rank-3/4 kernels that dominate the build.

## The layering

Lower rows never call higher ones. Measured on the live objects of
`hartree-fock`, `planck-dft` and `planck-mpi`, which share one module graph.

![Planck module DAG: front ends, workflows, libraries and the correlated-method
nodes the DFT targets cannot reach](posthf_dft_boundary_dag.svg)

The figure is generated from a built tree by `docs/render_boundary_dag.py`
(`python3 docs/render_boundary_dag.py build`): library edges from CMake's File
API, edges of consumer-compiled code from `nm`, transitively reduced, so an arrow
is a direct dependency. No path leads from `planck-dft` or any DFT library to a
red node; `hartree-fock` and `planck-mpi` reach CC through the HF workflow. The
red nodes are what `check_dft_boundary` forbids: the CC and CASSCF/CI sources,
in libraries or not, and `planck_cc_generated`. Rendered from the
`a1/cc-libraries` build, after the DFT, CC and opt/freq sources gained
libraries; the HF workflow, CASSCF/CI and the CC drivers are still compiled by
their consumers. In the table, the row is the figure's, counted from the bottom.

| Row | Library | Contents | Calls |
| --- | --- | --- | --- |
| 0–2 | lookup, basis, integrals (+ multipole), ECP, symmetry, RI | — | — |
| 0 | `planck_scf_solvers` | `scf/aug_hessian`, `orbital_rotation`, `semicanonical` | — (Eigen) |
| 0 | `planck_populations` | `populations/mulliken`, `lodwin`, `bond-order` | — (Eigen) |
| 0 | `planck_mp2_t2_storage` | `post_hf/mp2_t2_storage.cpp` | — (Eigen) |
| 0 | `planck_cc_core` | the CC tensor core: `common`, `amplitudes`, the solvers, DIIS, checkpoint | — (Eigen) |
| 0–1 | `planck_dft_support`, `planck_dft_xc_*` | DFT packing and level shift; grid, XC kernel and XC gradient | libxc, basis |
| 1 | `planck_io` | `io/` | lookup |
| 1 | `planck_cc_generated` | the ccgen-generated CC kernels | CC core |
| 3 | `planck_transforms_*` | `post_hf/integrals.cpp` | rows 0–2 |
| 3 | `planck_solvation_*` | `solvation/pcm.cpp` | engines, basis |
| 3 | `planck_scf_operators_*` | `scf/working_state`, `scf/fock_build`, `post_hf/orbital_hessian` | engines, basis, RI, ECP, symmetry |
| 3 | `planck_esp_*` | `populations/esp.cpp` | engines, basis, elements |
| 3 | `planck_dft_core_*` | DH gradient, KS orbital Hessian, UDH response | DFT XC, engines, RI, basis |
| 4 | `planck_gradient_*` | `gradient/gradient.cpp` | solvation, engines, RI, ECP |
| 4 | `planck_scf_*` | `scf/scf`, `sad`, `stability`, `checkpoint_projection` | operators, solvers, engines, basis, RI, ECP, symmetry, io, solvation, transforms |
| 4 | `planck_polarizability_*` | `populations/polarizability.cpp` | SCF operators, engines, basis |
| 4 | `planck_cc_blocks_*` | `mo_blocks`, `ucc_blocks`, `tensor_backend_state`, `generated_arbitrary_prepare` | CC core, transforms |
| 4 | (compiled by consumers) | CASSCF/CI: `casscf/`, `ci/`, `fci`, `fciqmc_driver` | SCF solvers, transforms, RI, symmetry integrals |
| 5 | `planck_mp2_*` | `mp2*.cpp`, `rhf_response`, `uhf_response` | gradient, SCF operators, SCF solvers, transforms, RI, T2 storage |
| 5 | `planck_bsse_*` | `bsse/counterpoise.cpp` | scf, engines, basis, ECP |
| 5 | (compiled by consumers) | CC drivers: `ccsd`, `ccsd_t`, `ccsdt`, `determinant_space`, the generated-kernel registry, `rccgen`, `uccgen`, `tensor_backend` | CASSCF/CI (`ci/strings`), CC blocks, transforms, `planck_cc_generated` |
| 6 | `planck_opt_freq_*` | `opt/`, `freq/` | gradient, MP2, scf, polarizability |
| 7 | `planck_dft_workflow_*` | `dft/driver`, `udh_driver`, `dispersion` | DFT core, SCF, MP2, bsse, ESP, opt/freq, D3/D4 |
| 7 | (compiled by consumers) | HF workflow: `hf_driver.cpp` | SCF, MP2, CC drivers, CASSCF/CI, opt/freq, properties |
| 8 | front ends | `driver.cpp`, `dft/main.cpp`, `mpi/main.cpp` | the workflows |

Measured, not assumed: populations was expected to sit above SCF, but only
counterpoise calls the SCF loops; neither MP2 nor CASSCF calls them either.

## How the cycles and misplaced edges were resolved

| Edge | Cause | Resolution |
| --- | --- | --- |
| `scf` → CASSCF | SOSCF called `solve_augmented_hessian` (Eigen only) and `apply_orbital_rotation` (1 of `casscf/orbital.cpp`'s 94 symbols) | Both moved to `scf/aug_hessian` and `scf/orbital_rotation`, namespace `SCF` |
| `scf`, `bsse`, `cc` → `populations` | All three called `ObaraSaika::_compute_multipole_matrices`, integral code in `populations/multipole.cpp` | `multipole` joined the integrals libraries, which link the basis of their policy |
| `gradient` ↔ `mp2` | `gradient.cpp`'s `compute_{r,u}mp2_gradient` ran the MP2 kernel; `mp2_gradient.cpp` uses the gradient primitives | The wrappers moved to `mp2_gradient.{h,cpp}`, namespace `Gradient`; the nuclear-repulsion gradient became a public primitive |
| io → libxc | `io.cpp` resolved custom functional names with `DFT::XC::functional_id` under `USING_Libxc`, which also pulled `<omp.h>`: three objects | `parse_input` takes an optional resolver; the DFT and MPI front ends pass `DFT::XC::functional_id`, `hartree-fock` passes nothing and still rejects a libxc name with the same message |
| io → transforms | `fcidump.cpp` built the MO ERIs itself; its only caller is `hf_driver.cpp` | `write_fcidump` takes an `MOERIBuilder`, which `hf_driver.cpp` supplies after the reference checks, so a rejected reference computes nothing |
| `scf` ↔ `orbital_hessian` | SOSCF uses `OrbitalHessian`; its only call back was `SCF::fock_batch` | `fock_batch`, `two_electron_fock` and `two_electron_fock_uhf` moved unchanged to `scf/fock_build.{h,cpp}`, with `integral_ops` a public inline; `scf.h` includes it, so no caller changed. The uncalled `exchange_matrix` was deleted: the non-symmetric K of dynamic response is a `fock_batch` channel |

## The libraries

| Slice | Libraries | Compiles | Shape |
| --- | --- | --- | --- |
| Transforms ([#207](https://github.com/HemanthHaridas/planck-refactored/pull/207)) | `planck_transforms_{serial,openmp,openmp_runtime,mpi}` | 12 → 4 | Follows the engines; claims only its own source in `post_hf/` (`partial_directory`) |
| PCM, gradient primitives ([#208](https://github.com/HemanthHaridas/planck-refactored/pull/208)) | `planck_solvation_*`, `planck_gradient_*` | 12 → 6 | Follow the engines; the gradient also reads `USE_MPI` through `integrals/base.h` |
| io ([#209](https://github.com/HemanthHaridas/planck-refactored/pull/209)) | `planck_io` | 15 → 3 | One copy once the libxc lookup and the FCIDUMP transform left |
| SCF ([#213](https://github.com/HemanthHaridas/planck-refactored/pull/213)) | `planck_scf_solvers`, `planck_scf_operators_*`, `planck_scf_{openmp,openmp_runtime,mpi}` | 53 → 27 | Solvers call nothing; `working_state` sits with the operators, so its one serial test needs no serial SCF loop (which would have meant serial `scf.cpp` and `pcm.cpp` objects no build had compiled) |
| Populations, ESP, polarizability, bsse ([#214](https://github.com/HemanthHaridas/planck-refactored/pull/214)) | `planck_populations`, `planck_esp_*`, `planck_polarizability_*`, `planck_bsse_*` | 34 → 12 | Split by what each calls; ESP is forbidden any SCF library, which keeps `planck-esp-points` free of SCF code |
| MP2 ([#215](https://github.com/HemanthHaridas/planck-refactored/pull/215)) | `planck_mp2_t2_storage`, `planck_mp2_{openmp,openmp_runtime,mpi}` | 42 → 22 | T2 storage is one copy, which two DH tests link without the rest of MP2 (nothing in `dft/` calls it); MP2 follows the engines |

The multipole integrals joined `planck_integrals_*` (7 → 4). Every old consumer
compile of every owned source preprocesses (`-E -P`) to the library object of its
policy, with the same code-generation flags (policy-free libraries up to
`-fopenmp`, which none of their sources uses), and no other target compiles it.
For io, whose sources changed, the old commands were run on the new sources with
`-DUSING_Libxc` removed.

## The contract

`check_dft_boundary` in `tests/check_build_contracts.py` walks each DFT target's
build dependency graph (`reachable`, `compiled_sources`, shared with the rule that
the detached oracles reach no `src/dft/driver.cpp`) and rejects any compiled
source under the CASSCF, CI and CC directories, `fci.cpp` or `fciqmc_driver.cpp`,
and any `planck_cc_generated` dependency. `planck-dft` must exist; the two test
targets are checked when the build has them. MP2 and the transforms, which also
live in `post_hf/`, are allowed.

`tests/test_dft_boundary_contract.py` accepts that layout and rejects a missing
`planck-dft`, a directly compiled CC source, CASSCF through an intermediate
library, FCI in a test target and a `planck_cc_generated` dependency. A disposable
mutation adding `cc/diis.cpp` to `planck-dft` failed the real-tree check with
`planck-dft: forbidden correlated-method source …/cc/diis.cpp via planck-dft`.

## Evidence

Each change was qualified sequentially on one build, macOS/GCC 15:

| Gate | Solvers out of CASSCF | Cycles (2a) | Transforms | PCM, gradient | io | Fock builders | SCF | Populations, bsse | MP2, contract |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full build, real-tree contract check | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| Old compiles vs their library (preprocessed) | — | 7/7 | 12/12 | 7/7, 5/5 | 15/15 | — | 53/53 | 34/34 | 42/42 |
| Unlicensed native subsets (13 each) | — | — | — | — | — | — | pass | pass | pass |
| Strict Python selection | 225 | 225 | 232 | 240 | 246 | 246 | 256 | 265 | 279 |
| SOSCF/CASSCF/RASSCF/FCI logs vs the baseline | 90/90 | 90/90 | 90/90 | baseline | 77/77 | 77/77 | 77/77 | 77/77 | 77/77 |
| CTests at one and four threads | 102 | 102 | 102 | 102 | 102 | 102 | 102 | 102 | 102 |
| Core regressions at one and four threads | 297 | 297 | 297 | 297 | 297 | 297 | 297 | 297 | 297 |
| Generated CC (eleven cases) | — | — | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 |
| MP2 gradient, geomopt and frequency cases | — | 30/30 | 30/30 | 29/29 | 29/29 | 29/29 | 29/29 | 29/29 | 29/29 |
| MPI smoke (RHF, DFT, RI SOSCF; 2 ranks) | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

No public numerical result, reference value or tolerance changed. The log
baseline is 40 cases and 77 runs (inputs naming `soscf`, `casscf`, `rasscf` or
`fci`; no FCIQMC or MPI), recorded before the PCM/gradient change; the first three
changes used a 48-case, 90-run selection whose logs and selection rule were lost.
The compared logs include every augmented-Hessian step line and both SA-2 SAD
policies. MP2 cases are checked against their references, not bitwise; the count
fell from 30 to 29 because one fewer case matched the selection in a later
manifest. The io change also passed a smoke run of the 206 cases that write an
FCIDUMP or name a libxc functional, except the four `*_rccsdt_sto3g` cases, which
fail on routing before it. Handwritten production compilation went from 552 to
457 actions over these changes (1,715 before A1).

### Method and pitfalls

For each library: save `compile_commands.json`; read the module graph, each
source's compile variants and what each object calls; build, delete stale
objects, run the real-tree contract and compare every old compile with its
library; then the gates above. The helpers live in the local, untracked
`build/a1-posthf-analysis/` (`symbol_graph.py`, `source_callees.py`,
`variants.py`, `preprocess_owned.py`, `preprocess_policy_free.py`,
`stale_objects.py`, `record_mcscf_logs.py`, `compare_mcscf_logs.py`, and one
`run_gates.sh` per change). The strict Python gate needs
`PYTHONPATH=build/a1-dependencies-validation/python-deps` for `opt_einsum`.

- **Stale objects fake edges.** Read the objects listed in
  `compile_commands.json`, and delete the rest after each build.
- **A module-level graph hides calls within a module.** `aug-hessian-orbital.cpp`
  and `cc/diis.cpp` looked dead until the file-level graph showed CASSCF and CC
  calling them.
- **Map each new archive in `symbol_graph.py`,** most specific prefix first
  (`planck_scf_operators` before `planck_scf`); an unmapped archive drops its
  edges silently.
- **Fixtures run the real policy module against stub trees.** Their OpenMP flag is
  metadata (Apple clang rejects `-fopenmp`), so only serial consumers are built
  with OpenMP on. A subset check must include every module that claims a shared
  directory (`src/scf/`).
- **The OpenMP native tree holds a license,** which the native gate requires to be
  absent; move it aside and restore it.
- **Do not switch branches while gates run.** CTest runs the contract checker from
  the working tree; use a separate worktree for other work.

## Decisions

- **The moved solvers live in `scf/`,** namespace `HartreeFock::SCF`. Their only
  callers outside CASSCF are `scf/scf.cpp` and `dft/driver.cpp`, and CASSCF
  depending on `scf/` points the right way.
- **A library follows the engines it calls** even when that duplicates an object
  (`planck_transforms_mpi` equals `planck_transforms_openmp`); MPI consumers must
  not reach OpenMP engines.
- **The parser takes the libxc lookup as a parameter** rather than resolving names
  in the DFT driver: messages and their timing stay the same.
- **`write_fcidump` takes a builder for its integrals** rather than moving to
  `post_hf/`: io stays plain I/O and the reference checks still run first.
- **The contract is stated on sources,** so CASSCF/CI and CC need no library:
  owning CASSCF/CI would raise its compiles (28 → 33, a copy per policy).

## Ruled out

- **One `post_hf` archive:** it propagates `planck_cc_generated` to `planck-dft`.
- **One library per directory:** directory lines are not the call graph
  (`multipole.cpp`, the CASSCF-hosted solvers, the MP2 wrappers, the Fock
  builders, ESP and polarizability).
- **Moving the `dft/` headers inside a library change:** no link edge depends on
  them, and `angular.h` also needs a namespace change.
- **For the libxc lookup in io:** resolving names in the DFT driver (errors move to
  DFT setup, and `hartree-fock` would accept names it rejects today); choosing a
  resolver at link time (an implicit link rule needing its own contract); a libxc
  axis in the policy libraries, or libxc in `hartree-fock` (both still two
  objects, because `dft/base/wrapper.h` includes `<omp.h>` under `USE_OPENMP`).
- **For `fcidump.cpp`:** moving it to `post_hf/` with the HF driver, putting it in
  the transforms library, or building io in the transforms policies (15 → 4, 6
  and 9 compiles against 3).

## Not done

- **Hosted CI of the merged stack.** RI ERI (#203) and every change above
  merged into `devel` on 2026-12-12 (#203–#215, `429c8e6f`). Only #203 had a
  hosted run before merging; the stacked PRs targeted their predecessors, which
  CI does not run on. The `devel` push run [48952606143](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48952606143) is their first hosted
  qualification.
- **Header-only edges into `dft/`.** `dft/response_gmres.h` (GMRES) is included by
  `rhf_response`, `uhf_response`, `polarizability` and `freq/analytic_hessian`;
  `dft/base/angular.h` (5,030-line Lebedev quadrature, namespace `DFT`) by
  `solvation/pcm.cpp`. They add no link edge but belong below `dft/`; move each
  as its own change, `angular.h` with its namespace.
- **The A3 seam.** The DFT driver calls the SCF solvers directly; if A3 extracts
  an SCF service first, its interface should take them.

## Not in this scope

The compile consolidation that followed (the DFT, CC and opt/freq libraries)
and the consumer cleanup still to come, which do not bear on the boundary
([BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)).
