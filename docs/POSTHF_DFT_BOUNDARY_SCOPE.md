# How should `planck-dft` stay independent of CC and CASSCF without a hand-maintained source list?

Scoped 2026-12-08. Step 1 implemented 2026-12-10 on branch `a1/scf-solvers`
(stacked on #203) and locally qualified; steps 2 and 3 not started. Part of A1 in
[the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md), separate from the
mechanical library slices in [BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md)
because it moves code and changes ownership, not only build targets.

## Answer in brief

Keep the **property**: the DFT binary does not build or link coupled cluster,
CASSCF/RASSCF/CI, or `planck_cc_generated`. Drop the **mechanism**, the curated
`POSTHF_DFT_SRC` list in `CMakeLists.txt`. Replace it with three things:

1. Move the general solvers that SCF uses out of `post_hf/casscf/`.
2. Split `post_hf` into static libraries along its actual call graph.
3. Enforce the property with an evaluated build contract: `planck-dft` must not
   reach the CC, CASSCF, or generated-CC targets.

## Problem

`POSTHF_DFT_SRC` lists 15 of the `post_hf` implementation files that
`planck-dft`, `planck-udh-validation`, and `planck-ri-cphf-matrix` compile instead
of the full `POSTHF_SRC`. A comment above it justifies the files by
tracing call chains by hand. The list encodes a dependency graph that nothing
checks:

- A new call from DFT, SCF, gradient, or frequency code into a `post_hf` file
  outside the list fails to link only in the DFT targets, with an undefined-symbol
  error far from its cause.
- A file that stops being needed stays in the list indefinitely. This has
  already happened (below).
- Three of the listed files exist only because SCF's SOSCF branch calls two
  general solvers that live under `post_hf/casscf/`. The list hides a misplaced
  module rather than expressing a real boundary.

Replacing the list with one broad `post_hf` archive would not preserve the
property. Static linking would extract only referenced objects, so the binary
would be unchanged, but CMake would propagate the archive's target dependencies:
`planck-dft` would wait for and link `planck_cc_generated`, the generated rank-3/4
kernels that dominate the build.

## How it was found

Read-only inspection on 2026-12-08 of `CMakeLists.txt`, includes, and the existing
`planck-dft` objects (`nm` strong definitions and undefined references, the same
method as the integral slice).

**Who references each subset object in `planck-dft`:**

| Object | Referenced by |
| --- | --- |
| `post_hf/integrals.cpp` | DFT and UDH drivers, `scf/stability`, `io/fcidump`, MP2, `casscf/orbital` |
| `mp2*.cpp`, `mp2_t2_storage.cpp` | DFT driver (double hybrids), `gradient`, `opt/geomopt`, DH gradients, each other |
| `rhf_response.cpp`, `uhf_response.cpp` | MP2 gradient, DH relaxed density |
| `orbital_hessian.cpp` | `scf/scf`, `freq/analytic_hessian`, `populations/polarizability`, the response solvers |
| `ri/ri_eri.cpp` | DFT driver, KS orbital Hessian, gradients, analytic Hessian, SCF, MP2 |
| `casscf/orbital.cpp` | `scf/scf`, DFT driver: **only `apply_orbital_rotation`**, 1 of its 94 defined symbols |
| `casscf/aug-hessian.cpp` | `scf/scf`, DFT driver: **only `solve_augmented_hessian`**, 1 of 30 |
| `casscf/aug-hessian-orbital.cpp` | **nothing in `planck-dft`** |
| `cc/diis.cpp` | **nothing in `planck-dft`**; `cc/diis.h` has no includer outside `post_hf/cc/` |

So two of the 15 listed implementations are dead weight in the DFT targets today,
and two more are needed for one function each. `casscf/orbital.cpp` (992 lines)
includes `integrals/os.h`, `post_hf/integrals.h`, and `post_hf/ri/ri_eri.h` to
serve CASSCF orbital gradients and Hessian actions. SCF needs none of that, only
the orbital rotation. `post_hf/fci.cpp` also includes `casscf/orbital.h`.

Only `hartree-fock` and `planck-mpi` link `planck_cc_generated`; `planck-mpi`
compiles the full `POSTHF_SRC`, since it serves both HF and DFT.

## Proposed solution

Three steps, each a separately reviewable change.

### 1. Move the general solvers (pure moves)

- `apply_orbital_rotation` and its helpers leave `casscf/orbital.cpp` for a small
  orbital-rotation unit that SCF owns or that sits in a shared numerics location.
  `CASSCF` keeps its gradient and Hessian machinery and calls the moved function.
- `solve_augmented_hessian` (with `AugHessianOptions`/`AugHessianResult`) moves
  out of `casscf/aug-hessian.cpp` the same way; `aug-hessian-orbital.cpp`, its
  CASSCF-specific wrapper, stays with CASSCF.
- `cc/diis.cpp` drops out of the DFT set; it is CC-only.

Namespaces and call sites change (`Correlation::CASSCF::` → the new owner);
algorithms do not. Function moves and algorithm changes stay in separate commits.
After this step, SCF no longer includes anything under `post_hf/casscf/` or
`post_hf/cc/`.

**Implemented** in three commits, each a pure move:

| Commit | Change |
| --- | --- |
| `4f5589b5` | `casscf/aug-hessian.{h,cpp}` → `scf/aug_hessian.{h,cpp}` (`git mv`), namespace `SCF`; it depended on Eigen alone |
| `97c9420b` | `apply_orbital_rotation` → `scf/orbital_rotation.{h,cpp}`, body unchanged; CASSCF, `scf.cpp`, the DFT driver and `planck-casscf-internal` call `SCF::apply_orbital_rotation` |
| `aa188ac9` | `POSTHF_DFT_SRC` 15 → 11 files: `casscf/orbital`, `casscf/aug-hessian-orbital` and `cc/diis` leave it |

`scf/` and `dft/` now include nothing under `post_hf/casscf/` or `post_hf/cc/`.
Strong `Correlation::CASSCF` symbols defined per binary (`nm -C`, `T`), at the
baseline `d5342b5f` and after:

| Binary | Before | After |
| --- | ---: | ---: |
| `planck-dft` | 38 | 0 |
| `planck-udh-validation`, `planck-ri-cphf-matrix` | (not counted) | 0 |
| `hartree-fock`, `planck-mpi` | 74 | 72 (the two moved functions) |

Locally qualified 2026-12-10 on macOS/GCC 15, sequential gates on one build:

| Gate | Result |
| --- | --- |
| Full build, `check_build_contracts.py` | pass |
| Strict Python selection | 225 tests, no skips or expected failures |
| Every non-MPI SOSCF, CASSCF, RASSCF and FCI case (48 cases, 90 runs: both thread counts, or the one a case pins), logs diffed against the same runs on the baseline `d5342b5f` with timings and the start time removed | 90 of 90 identical, including every augmented-Hessian step line (`|g|`, `ah_iters`, `ah_residual`, `cap_fired`) and both SA-2 SAD policies |
| CTests (`-E '^planck-regression-'`) | 102 of 102 at one thread; at four threads 101, plus the contract test (below) |
| Core regressions | 297 of 297 at one thread (957 s) and at four (405 s) |
| MPI: `water_rhf_mpi_smoke`, `water_dft_mpi_smoke`, `water_rhf_rijk_soscf_stability_631gd_mpi_smoke` (2 ranks) | 3 of 3 |

The four-thread `planck-build-contracts` run failed once: the working tree had
been switched to the step 2a branch while the gates ran, so CTest ran 2a's
checker (which expects `multipole.cpp` in the integrals library) against this
build. Step 1's own checker passed on the same build.

### 2. Split `post_hf` along the call graph

**Measured 2026-12-10** on the step 1 build (`aa188ac9`) with
`build/a1-posthf-analysis/symbol_graph.py`. It reads `nm -P` of every object the
target compiles now according to `compile_commands.json`: stale objects left in
`CMakeFiles/*.dir` are excluded, which matters because basis, integral, symmetry
and RI objects from before their extractions are still on disk. Library symbols
resolve to their archive. Each undefined symbol is mapped to the one live object
that strongly defines it; weak (inline and template) definitions are ignored.
`hartree-fock`, `planck-dft` and `planck-mpi` give the same module graph.

Three edges make the only cycles:

| Cycle | Edges and symbols | Resolution |
| --- | --- | --- |
| `scf` → `populations` | `scf/sad.cpp`, `scf/working_state.cpp` → `ObaraSaika::_compute_multipole_matrices` in `populations/multipole.cpp` | `multipole.cpp` is integral code (`ObaraSaika::` multipole matrices, dipole derivatives and moments; `integrals/base.h` calls it too). Move it into the integrals library. That also removes the `bsse` and `cc` edges into `populations`, which are the same symbol |
| `scf` ↔ `orbital_hessian` | SOSCF in `scf.cpp` calls `OrbitalHessian::{rhf,uhf,operator()}`; `orbital_hessian.cpp` calls `SCF::fock_batch` | The orbital Hessian is the SCF's own response operator (SOSCF, stability, polarizability, the analytic Hessian's CPHF). One library holds both: `scf/*` plus `post_hf/orbital_hessian.cpp` |
| `gradient` ↔ `mp2` | `gradient.cpp`'s `compute_{r,u}mp2_gradient` call `rmp2_kernel`/`ump2_kernel` and `build_{r,u}mp2_gradient_intermediates`; `mp2_gradient.cpp` calls `Gradient::one_electron_gradient`, `compute_eri_deriv_dispatch` and `detail::build_{shell_atom_map,pair_schwarz_table}` | The two 15-line wrappers move to `post_hf/mp2_gradient.cpp`; callers are `hf_driver.cpp` and `opt/geomopt.cpp`. `gradient` is then derivative primitives below MP2 |

`rhf_response` and `uhf_response` call `orbital_hessian` (3 and 2 symbols), an
edge inside the measured "response" module, so they sit above the scf library.
Only `mp2_gradient.cpp` includes them, so they join the MP2 library (corrected
2026-12-10; the first draft of this table had them at layer 1). The audit's
`freq → dft` and `io → dft` do not appear at symbol level, so they need an
include-level check. `io → post_hf/integrals.cpp` is `io/fcidump.cpp`.

With those three resolved, the layering is a DAG (lower rows may not call
higher ones):

| Layer | Library | Contents | Calls |
| --- | --- | --- | --- |
| 0 | existing | lookup, basis, integrals (+ `multipole`), ECP, symmetry, RI | — |
| 1 | transforms | `post_hf/integrals.cpp` | layer 0 |
| 1 | solvation, gradient primitives | `solvation/`, `gradient/` | layer 0 (gradient → solvation) |
| 2 | io | `io/` | transforms |
| 3 | scf | `scf/`, `post_hf/orbital_hessian.cpp` | io, solvation, transforms |
| 4 | populations, bsse | `populations/`, `bsse/` | scf |
| 4 | MP2 | `mp2*.cpp`, `rhf_response`, `uhf_response` | gradient, scf (the orbital Hessian), transforms |
| 5 | opt, freq | `opt/`, `freq/` | gradient, MP2, scf, populations |
| 5 | CASSCF/CI | `casscf/`, `ci/`, `fci`, `fciqmc_driver` | scf, transforms |
| 6 | CC | `post_hf/cc/` | CASSCF/CI (`ci/strings`), transforms, `planck_cc_generated` |
| top | front ends | `dft/`, `driver.cpp`, `hf_driver.cpp`, `mpi/` | anything below |

`planck-dft` already reaches neither CASSCF/CI nor CC, so step 3's contract
holds on this graph.

**Slices.** Each is separately reviewable and qualified with the gate set below.

- **2a: cycle-breaking moves.** `multipole.{h,cpp}` into `planck_integrals_*`,
  and the MP2 gradient wrappers into `mp2_gradient.cpp`. Pure moves, no library
  for post-HF yet. Check: the module graph has no cycle apart from
  `scf` ⊃ `orbital_hessian`.

  Locally qualified 2026-12-10 (`52fb8ae6`, `4e192997`, fixture fix
  `1a0887c6`), sequential gates on one build:

  | Gate | Result |
  | --- | --- |
  | Full build, `check_build_contracts.py` | pass |
  | Symbol graph of `hartree-fock`, `planck-dft`, `planck-mpi` | one cycle each, `scf` ↔ `orbital_hessian` |
  | `multipole.cpp` preprocessed (`-E -P`) with each of its 7 old consumer commands against the integrals library of that consumer's policy (`build/a1-posthf-analysis/preprocess_multipole.py`) | identical; code-generation flags identical too |
  | Strict Python selection | 225 tests, after `1a0887c6` |
  | The 90 SOSCF/CASSCF/RASSCF/FCI runs against the step 1 baseline logs | 90 of 90 identical |
  | CTests | 102 of 102 at one and at four threads |
  | Core regressions | 297 of 297 at one (954 s) and at four (415 s) threads |
  | MPI smoke (RHF, DFT, RI SOSCF; 2 ranks) | 3 of 3 |
  | Every non-refusal MP2 gradient, geomopt and frequency case (RMP2/UMP2, RI, spherical, FD; 30 cases, 4 threads) | 30 of 30 |

  The first strict Python run failed 13 tests: the integral and symmetry
  ownership fixtures run the real policy module against stub trees that lacked
  `integrals/multipole.cpp` and the basis sources the integrals library now
  links. `1a0887c6` adds them. One negative test then reached the basis-variant
  check first, because an integral variant now carries its basis variant; it
  now builds its mismatch with OpenMP off, where both sides share the serial
  basis, so it still exercises the integral-variant check. The MP2 cases are
  checked against their references, not bitwise: this build replaced the step 1
  binaries. The build's 1,358 stale objects (153 MiB; copies from before the
  library extractions, 63 without a source, and 15 generated-CC density shards
  of an earlier sharding) were deleted, and a rebuild compiled nothing.
- **2b: the transforms library.** Analysed 2026-12-10
  (`build/a1-posthf-analysis/variants.py`, which groups each source's compiles by
  consumer policy, preprocessed output and code-generation flags).
  `post_hf/integrals.cpp` has 12 compiles:

  | Policy | Consumers | Object |
  | --- | --- | --- |
  | `serial` | `planck-casscf-internal`, `planck-cc-ucc-spin-blocks`, `planck-cc-all-sectors-bundle`, `planck-cc-amplitude-sector-seed`, `planck-ri-transform-equivalence`, `planck-ri-gamma3` | A |
  | `openmp_runtime` | `planck-ri-cphf-matrix` | A preprocessed, but compiled with `-fopenmp` |
  | `openmp` | `hartree-fock`, `planck-dft`, `planck-udh-validation`, `planck-transform-eri` | B |
  | `mpi` | `planck-mpi` | B (the source never reads `USE_MPI`) |

  Its four OpenMP loops are guarded by `USE_OPENMP`. It calls the integral engines
  (8 symbols), RI (4) and basis (1), and every consumer already links those at
  its own policy. Since the engines and RI are MPI-distinct, an MPI consumer must
  reach only their MPI variants. So the library follows the engines, as the
  symmetry-integral one does: `planck_transforms_{serial,openmp,openmp_runtime,mpi}`
  linking `planck_integrals_*`, `planck_ri_eri_*` and the basis of its policy.
  12 compiles become 4 (the `mpi` object duplicates `openmp`, the price of
  following the engines). The file leaves `POSTHF_DFT_SRC`, the `POSTHF_SRC`
  glob and seven explicit test lists.

  **Implemented and locally qualified 2026-12-10** (`56583c10`, branch
  `a1/transforms-library`). `planck_link_transforms` builds the four libraries;
  the RI helper was split into `_planck_ri_eri_library` and `planck_link_ri_eri`
  so the transforms can link the RI variant of their policy. All 12 consumers
  link the library at the policy above. The contract checker gains a
  `transforms` module, which needed one rule change: a module claims its whole
  directory (any other compiled source there is an error), which would reject
  every MP2, CASSCF and CC source still compiled per executable in `post_hf/`.
  A `partial_directory` module claims only its listed sources; the other
  modules keep their whole-directory claim. `tests/test_transforms_build_ownership.py`
  (7 tests) pins it: another `post_hf` source in an executable is accepted,
  which fails without the flag, and a copy owned by an executable, an MPI
  consumer on the OpenMP library, the library on another engine variant and a
  generated-CC dependency are rejected. The MPI-consumer test checks the
  transforms module alone, because the engine-variant check rejects that build
  first.

  | Gate | Result |
  | --- | --- |
  | Full build, `check_build_contracts.py` on the real tree | pass |
  | `integrals.cpp`: each of the 12 old consumer compiles (2a build) against the transforms library of its policy (`build/a1-posthf-analysis/preprocess_owned.py`) | 12 of 12 identical, preprocessed and code-generation flags; no other target compiles it |
  | Strict Python selection | 232 tests (225 + 7 transforms fixtures) |
  | The 90 SOSCF/CASSCF/RASSCF/FCI runs against the step 1 baseline logs | 90 of 90 identical |
  | CTests | 102 of 102 at one and at four threads |
  | Core regressions | 297 of 297 at one (951 s) and at four (404 s) threads |
  | Generated CC (the eleven `build/b6-validation/case-selection.json` cases) | 11 of 11 |
  | MP2 gradient, geomopt and frequency cases | 30 of 30 |
  | MPI smoke (RHF, DFT, RI SOSCF; 2 ranks) | 3 of 3 |

  The 12 per-executable `integrals.cpp` objects left stale were deleted, and a
  rebuild compiled nothing.
- **2c: the solvation and gradient-primitive libraries.** Analysed 2026-12-10
  on the 2b build (`variants.py`, `symbol_graph.py`, `nm` per object). After 2a
  neither source reaches MP2 or SCF:

  | Source | Compiles | Distinct objects | Calls |
  | --- | ---: | --- | --- |
  | `solvation/pcm.cpp` | 7: `hartree-fock`, `planck-dft`, `planck-udh-validation`, `planck-pcm-cavity-gradient-fd`, `planck-pcm-qv-gradient-fd` (`openmp`); `planck-mpi` (`mpi`); `planck-ri-cphf-matrix` (`openmp_runtime`) | 1 across all three policies; no serial consumer | engines (3 symbols), basis (2), elements (1) |
  | `gradient/gradient.cpp` | 5: `hartree-fock`, `planck-dft`, `planck-udh-validation` (`openmp`); `planck-mpi`; `planck-ri-cphf-matrix` | 3, one per policy: `integrals/base.h` brings `base/mpi_env.h` (`USE_MPI`), and one `#pragma omp` is unguarded | engines (6), PCM (5), RI (2), basis, ECP, Rys roots, Boys loader (1 each) |

  Both call the MPI-distinct engines, so both follow them:
  `planck_solvation_*` (PUBLIC engines and basis of its policy, PRIVATE
  `planck_elements`) and `planck_gradient_*` (PUBLIC solvation, engines, RI,
  basis, ECP and Rys roots, PRIVATE the Boys loader). Only the policies
  consumers ask for are built: `mpi`, `openmp` and `openmp_runtime`. 12
  compiles become 6 (7 → 3, 5 → 3). Each directory holds one implementation
  file, so both contract modules claim their whole directory, no
  `partial_directory`. Consumers: the `SOLVATION_SRC` and `GRADIENT_SRC`
  globs (`hartree-fock`, `planck-dft`, `planck-mpi`, `planck-udh-validation`,
  `planck-ri-cphf-matrix`) and the two PCM FD tests' explicit lists. Each
  already links the engines, RI and ECP at its own policy.

  `pcm.cpp` includes `dft/base/angular.h`, a 5,030-line header-only Lebedev
  quadrature in namespace `DFT`, also included by `dft/base/grid.h` and one
  test. It adds no link edge, and moving it means renaming its namespace too,
  so it stays where it is for 2c and moves as its own change.

  **Implemented 2026-12-10** (`a29be28d`, branch
  `a1/solvation-gradient-libraries`); **not yet qualified.** `_planck_solvation_library`,
  `planck_link_solvation` and `planck_link_gradient` build the libraries; the
  ECP helper was split into `_planck_ecp_library` and `planck_link_ecp` so the
  gradient links the ECP of its policy. The two single-file globs and their 10
  references are gone, and the two PCM FD tests no longer list `pcm.cpp`. The
  contract checker gains `solvation` and `gradient` modules (only the gradient
  may reach libecpint). `tests/test_solvation_gradient_build_ownership.py`
  (8 tests) covers both OpenMP configurations, an executable-owned copy of
  each source, an MPI consumer on the OpenMP gradient (gradient module alone),
  the gradient on another solvation variant (OpenMP off, solvation and
  gradient modules), PCM on libecpint and a generated-CC dependency. A stale
  CMake comment about `mp2_gradient.cpp`'s callers was corrected.

  | Check so far | Result |
  | --- | --- |
  | Full build, `check_build_contracts.py` on the real tree | pass |
  | Each old consumer compile vs the library of its policy (`preprocess_owned.py`) | `pcm.cpp` 7 of 7, `gradient.cpp` 5 of 5 identical; no other target compiles either |
  | Symbol graph | one cycle, `scf` ↔ `orbital_hessian` |
  | Strict Python selection | 240 tests (232 + 8) |
  | Stale objects | 12 removed; a rebuild compiles nothing |

  Still to run before calling it qualified: the 90 SOSCF/CASSCF/RASSCF/FCI
  runs against the baseline, CTests and core at one and four threads, the
  generated-CC, MP2 gradient and MPI cases. PCM is exercised by the core
  suite's PCM energy, gradient, geomopt and frequency cases.
- **Later slices, in order:** io; the scf
  library (`scf/`, `orbital_hessian`); populations and bsse; MP2 (with the CPHF
  solvers); opt and freq; CASSCF/CI; CC. Each needs the same per-source analysis.
  Found while analysing 2b, for those slices:
  - `io/io.cpp` has two objects in the `openmp` policy: `hartree-fock` compiles
    it without `USING_Libxc`, `planck-dft` and `planck-udh-validation` with it.
    An io library needs a libxc axis, which `PlanckPolicyLibraries.cmake` does
    not model yet.
  - Lower layers include headers from `dft/`: `dft/response_gmres.h` (a
    header-only GMRES) from `rhf_response`, `uhf_response`, `polarizability` and
    `analytic_hessian`; `dft/base/angular.h` from `solvation/pcm.cpp`;
    `dft/base/wrapper.h` from `io/io.cpp` under `USING_Libxc`. They add no link
    edge, but they belong below `dft/`. Move each as its own change, not inside
    a library slice: `angular.h` also needs its namespace renamed (see 2c).
  - `rhf_response`, `uhf_response` and `orbital_hessian` each compile to one
    object across `openmp`, `openmp_runtime` and `mpi`; their libraries still
    follow the engines they reach through scf.

### 3. Enforce the property

Extend `tests/check_build_contracts.py` with a negative boundary, alongside the
existing rule that detached oracles must not reach `src/dft/driver.cpp`:
`planck-dft`, `planck-udh-validation`, and `planck-ri-cphf-matrix` must not reach
the CC library, the CASSCF/CI library, or `planck_cc_generated` in their
transitive build graph. A fixture project demonstrates that the rule rejects a
direct link and one routed through an intermediate library. `POSTHF_DFT_SRC` and
its justification comment are then deleted.

## Blast radius

- **Step 1:** SCF (RHF/UHF/RKS/UKS SOSCF), the DFT driver, CASSCF and FCI call
  sites, and their headers. The risk is a behavioural change hidden in a move,
  for example the trust-region cap comment in `scf.cpp` that refers to CASSCF
  callers. Gate with the SOSCF and CASSCF regressions.
- **Step 2:** every target that compiles `post_hf` sources, which includes the HF,
  DFT and MPI front ends and the response, MP2, RI, CASSCF and CC tests. Mixed
  compile variants and `USE_MPI` handling carry the same risks as in the integral
  slice. Generated CC must keep its own `_OPENMP` policy.
- **Step 3:** CMake metadata and the contract checker only.

No public numerical result, reference value, or tolerance should change.

## Acceptance gates

- Before each step, capture a baseline: compile commands, the target inventory,
  and the symbol graph.
- **Step 1:** bitwise-identical SOSCF behaviour, checked on the SOSCF regression
  cases (RHF, UHF, RKS, UKS) at one and four threads. All CASSCF PySCF gates and
  both SA-2 SAD policies (`--suite all --case`), as the CASSCF rule in Open Work
  requires. Plus the full core suite.
- **Step 2:** the same gate set as the integral slice:
  - preprocessing equivalence per policy
  - command comparison against the baseline
  - full build
  - strict Python, both native subsets, CTests and core regressions at one and
    four threads
  - generated CC and MPI
- **Step 3:** the new contract passes on the real build, and its fixtures reject
  the violations.
- **Overall:** `planck-dft` no longer depends on CC, CASSCF, or generated CC by
  any route, and no hand-maintained subset list remains.

## Open decisions

- ~~Where the moved solvers live.~~ Decided 2026-12-10: `scf/`, namespace
  `HartreeFock::SCF`. Their only callers outside `post_hf/casscf/` are
  `scf/scf.cpp` and `dft/driver.cpp`, and CASSCF depending on `scf/` points the
  right way for step 2.
- ~~Whether the mutually dependent `scf`/`post_hf` core becomes one library.~~
  Measured 2026-12-10: the only mutual pair left is `scf` ↔ `orbital_hessian`, and
  it becomes one library (the orbital Hessian is the SCF's own response
  operator). Everything else is broken by the step 2a moves.
- How this interacts with A3: the DFT driver currently calls the solvers directly.
  If A3 extracts an SCF service first, its interface should take the moved solvers.
