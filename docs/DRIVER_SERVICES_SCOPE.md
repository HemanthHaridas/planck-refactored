# Which services make up the HF and DFT drivers, and how was each move proven?

Answered 2026-12-19 (opened as a scope 2026-12-14). Status lives in `vault/Status/`.
This is the answer to A3 of [the infrastructure audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md#a3-workflow-drivers-own-numerical-services).
It rests on A1 (one library per module and policy,
[BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)), A2 (one geometry transition and
published results, [CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md))
and B3 (behavioural workflow tests, [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md)).

## Short answer

Each driver is now a sequence of calls to services. `dft/driver.cpp` went from
6,055 lines to 413 and `hf_driver.cpp` from 1,983 to 1,209, in twelve steps that
**moved code without changing it** (#228–#248) and a last one, R, that renamed
the namespaces.

The DFT services, lowest layer first:

| Service | File in `src/dft/` | Library | Namespace |
| --- | --- | --- | --- |
| Packed-response helpers, level shift | `response_packing`, `uks_level_shift` | `planck_dft_support` | `DFT` |
| XC kernel | `analytic_hessian` | `planck_dft_xc_*` | `DFT` |
| KS potential, orbital Hessian, DH integrals, UKS DH correction | `ks_potential`, `ks_orbital_hessian`, `dh_integrals`, `udh_driver` | `planck_dft_core_*` | `DFT` |
| Prepared system, KS SCF, response, TDDFT | `prepared_system`, `ks_scf`, `ks_response`, `tddft` | `planck_dft_scf_*` | `DFT` |
| KS evaluator, capabilities, reporting, workflows | `ks_evaluator`, `capabilities`, `report`, `driver` | `planck_dft_workflow_*` | `DFT::Driver` |

So `DFT::Driver` names exactly what the workflow library holds (dispersion has its
own `DFT::Dispersion`), and a file below it that names `DFT::Driver` is reaching up.
`InitializedFunctionals` (`functionals.h`) is in `DFT`, because the response layer
reads it.

Every move was proven the same way: identical output on the before/after log gate,
the B3 behavioural tests, and a unit test that links the new service without the
workflow library.

## What the drivers were

Measured before the work, at 2026-12-14.

### The DFT driver ([driver.cpp](../src/dft/driver.cpp), 6,055 lines)

Functions grouped by what they do (lines of function bodies; 172 lines are
includes and namespace scaffolding):

| Responsibility | Lines | Main functions |
| --- | ---: | --- |
| Response | 1,439 | `run_linear_response` (505), `davidson_lowest_eigenpairs` (160), `solve_response_problem`, UV-Vis spectrum, XC kernel blocks, `build_spin_conserving_ks_hessian`, `analyze_{r,u}ks_stability`, `compute_ks_polarizability` |
| KS SCF | 1,371 | `run_ks_scf_scaffold` (1,152: an RKS loop of ~460 lines and a UKS loop of ~650, each with its own DIIS, SOSCF, level shift and DH-stationarity logic), guess, restart, diagonalization |
| KS potential | 523 | `assemble_current_ks_potential` (269), `evaluate_current_density_and_xc`, XC and VV10 assembly, MPI grid slicing |
| Reporting and CLI | 495 | gradient, frequency, MO, ESP and multipole reports, the CLI `run` |
| Workflows | 451 | `run` (191), `run_initial_single_point`, `run_geometry_optimization`, `run_frequency_analysis` |
| Capabilities | 449 | `validate_workflow_support` (103) and six other `validate_*`, `initialize_functionals`, `resolve_functional_id` |
| Double hybrid | 412 | `apply_post_ks_double_hybrid_correction`, `compute_analytic_dh_gradient`, Eq. 33 contractions, Eq. 41 Z-vector |
| Prepared system | 410 | grids, `setup_symmetry`, SAO basis, `prepare`, `prepare_current_geometry` |
| Gradients | 333 | `compute_analytic_ks_gradient` (143), `compute_numeric_gradient`, `run_analytic_gradient_current_geometry` |

What this cost:

- **A dependency cycle.** `driver.cpp` calls `build_udh_gradient_correction` in
  [udh_driver.cpp](../src/dft/udh_driver.cpp), which calls four functions defined in
  `driver.cpp` and exported through [driver.h](../src/dft/driver.h):
  `evaluate_current_density_and_xc`, `assemble_current_ks_potential`,
  `build_dh_eq33_derivative_integrals` and `build_dh_eq40_mo_eri_blocks_direct`.
  Both files sit in `planck_dft_workflow`, so it links, but the UKS DH gradient
  cannot move below the workflow, and the audit counts a split that keeps a cycle
  as incomplete.
- **Algorithms reachable only through the workflow library.**
  [response_packing.h](../src/dft/response_packing.h) exists only so a test can
  avoid linking the driver. `driver.h` exports the XC-kernel-block builders,
  `transition_density_matrix` and the Eq. 41 Z-vector, which nothing outside
  `driver.cpp` calls, and `PreparedSystem`, which half of `dft/` needs.
- **Over-linking.** `planck-ri-cphf-matrix` links all of `dft_workflow` (with D3/D4)
  for an RI CPHF test whose includes stop at `post_hf/orbital_hessian.h`.
- **A misleading namespace.** `DFT::Driver` also names code in
  `analytic_hessian.cpp`, `ks_orbital_hessian.cpp`, `response_packing.cpp` and
  `udh_driver.cpp`, so "in the driver namespace" does not mean "in the driver".

### The HF driver ([hf_driver.cpp](../src/hf_driver.cpp), 1,983 lines)

`HartreeFock::Driver::run` is one 1,660-line function that runs, in order:
counterpoise early exit, checkpoint geometry restore, symmetry, basis and ECP
setup, three capability gates (spherical, RI-MP2, RI-JK; ~170 lines), integrals or
checkpoint load, SAO setup, the SCF dispatch, stability, MO table, checkpoint save,
properties, FCIDUMP, the post-HF dispatch (~235 lines), the analytic gradient
(~110), imaginary-mode following (~80), geometry optimization (~200) and
frequencies (~120). Its per-geometry evaluation is already a service,
`Opt::run_scf_gradient` (in the `opt_freq` libraries), which geometry optimization
and the Hessian call; the DFT driver has no equivalent. Reporting is file-static
(`log_multipole_report`, `log_population_report`).

### Seams that exist

- **C4 runners:** `Opt::GradientRunner` and `Freq::DisplacementRunner`, tested by
  `planck-workflow-seams` with controlled evaluators (B3 slice 1).
- **The geometry transition:** `SCF::move_to_geometry` (A2); DFT's
  `prepare_current_geometry` calls it and adds grids and PCM.
- **Published results:** `Calculator::Results`, cleared by every move (A2).
- **Behavioural coverage of the routing B3 moved off source text:** the RKS and
  UKS DH optimization/frequency and gradient cases, the DH refusals, and
  `planck-dh-static-policies`.

## The layers

```
capabilities          validate an input against what each workflow supports (CAPABILITIES.md)
prepared system       grids, AO blocks, PCM, VV10 grid, symmetry, SAO and the initial guess for one geometry
KS potential          density and XC on the grid, J/K, the KS Fock matrices
KS SCF                converge the KS equations for a prepared system
response              Davidson, TDDFT, stability, polarizability on a converged state
KS evaluator          one geometry: prepare → SCF → corrections → energy, gradient, properties
workflows             single point, gradient, geomopt, frequencies: sequences of evaluator calls
reporting             format Calculator::Results; no computation
```

Each layer calls only the layers above it in this list. A service takes the
calculator and its inputs and returns `std::expected`; failure propagates, nothing
prints a result it did not compute.

## The rules the split followed

1. **Moving and changing are separate changes.** Every move took code with its
   comments and changed only what the move forced: includes, declarations, the
   linkage of formerly file-local helpers. The two KS SCF loops moved as they were.
   Merging them, or sharing convergence logic with `scf/scf.cpp`, is an algorithm
   change that needs its own scope and numerical gates.
2. **The SCF service owns convergence; the evaluator owns corrections.** DIIS,
   SOSCF, level shifts and the convergence test stay inside the KS SCF. The double
   hybrid's demand for a stationary state enters as an SCF option. The PT2 correction, the DH and UDH gradients
   and dispersion belong to the evaluator, which is the one place that decides
   what "the energy at this geometry" includes; B3's mutations (a KS gradient in
   frequencies, a stale PT2 result) guard exactly this.
3. **Dispersion is outside the SCF.** The build contract allows only
   `planck_dft_workflow_*` to reach D3/D4, so the KS SCF takes the dispersion energy
   as an input computed by the evaluator. The value and where it is added did not
   change.
4. **Library placement follows the A1 rules.** The KS potential, prepared system,
   KS SCF and response read `USE_MPI` (grid slicing, reductions) or call the
   MPI-distinct engines, so each is MPI-distinct. The potential is in
   `planck_dft_core_*`; the rest are in `planck_dft_scf_*`, a layer of its own because
   core's consumers must not see the SCF. Each module has its `POLICY_MODULES` entry
   and contract fixtures. The evaluator and workflows are in `planck_dft_workflow_*`.
5. **No execution framework.** There is no generic pipeline, registry or task
   graph; workflows are plain functions that call services in order.
6. **The namespace waited for the moves, and is one namespace.** Moved code kept
   `DFT::Driver` so each move changed no call site. Step R then put the lower
   layers in plain `DFT`, beside the grid, `xc_grid` and `ks_matrix` they build on.
   One namespace per layer was rejected: the library contracts already enforce the
   layers, and no names collide.
7. **The HF driver follows the DFT pattern, not the reverse.** The DFT side had the
   cycle, the over-linking and five times the code; the HF driver already had its
   evaluator. The HF steps reused what the DFT steps established.

## How each move was proven

Each move was one PR, or shared one, with this common gate (G):

- full build and the build contracts; strict Python selection; every CTest;
  core suite at one and four threads; MPI smoke cases;
- **the log gate:** `tests/log_gate.py record <bin dir> <out dir>` with the
  build before and after the move, then `compare`: 239 cases (gradient,
  optimization, frequency, TDDFT, stability, polarizability and double-hybrid
  inputs) at one and four threads, logs and results JSON identical apart from
  timings. The "before" binaries sit in a `build/<config name>/` directory
  (`RelWithDebInfo`, `MinSizeRel`), where they still find the build's
  runtime;
- the B3 tests: `planck-workflow-seams`, `planck-working-state-rebuild`,
  `planck-dh-static-policies`, the DH and refusal cases.

| Step | Moves | To | Its own gate |
| --- | --- | --- | --- |
| **S0** (merged, #228) | `planck-ri-cphf-matrix` links what it includes (the SCF operators and transforms, no DFT, D3/D4 or libxc); the log gate is `tests/log_gate.py` with `tests/test_log_gate.py`; the XC kernel-block builders, `transition_density_matrix` and the Eq. 41 Z-vector are file-local again | — | the test passes on its own links; the log gate on S0 against its parent |
| **S1** (merged, #229) | KS potential (`evaluate_current_density_and_xc`, `assemble_current_ks_potential`, `add_vv10`, `density_trace_product`, the MPI slice and reduce) to `dft/ks_potential.{h,cpp}`; DH integrals (the Eq. 33 helpers, `build_dh_eq33_derivative_integrals`, `build_dh_eq40_mo_eri_blocks_direct`) to `dft/dh_integrals.{h,cpp}`; the `PreparedSystem` struct to `dft/prepared_system.h` (S2 adds its construction); `udh_driver.cpp` includes neither `driver.h` nor anything above core | `planck_dft_core_*`, which now links the gradient and transforms libraries and so may reach libecpint (every core consumer already linked `ecp`; a separate DH-integral layer was rejected because `udh_driver` would have to join it) | the ownership fixture's core-only executable calls `udh_driver` without the workflow; log gate identical (478 logs, 370 JSON) |
| **S2** (merged, #230) | The prepared system's construction (`prepare`, `prepare_current_geometry`, `prepare_quadrature_for_calculator`, `build_prepared_grids`, `resolve_calculator_grid_spec`, symmetry, basis, SAO) with `Options`, and the initial KS guess and checkpoint restart, which only the prepare paths call, to `dft/prepared_system.{h,cpp}` | a new `planck_dft_scf_*` above core: it runs the HF guess, SAD, checkpoint projection and `move_to_geometry` and reaches libmsym through symmetry detection, which core's oracle tests must not see (decision 4); S3's KS SCF joins it | `planck-dft-prepared-system` builds a prepared water/STO-3G PBE system through `planck_dft_scf_openmp` alone: C2v, 7 AOs, 28 AO pairs, 90,058 grid points, AO blocks covering the grid, SAO blocks partitioning the basis, a 10-electron guess; the ownership fixture rejects libmsym in core |
| **S3** (merged, #231) | KS SCF (`run_ks_scf_scaffold`, now `run_ks_scf`, with `diagonalize_in_ao_basis`, `density_from_orbitals` and the DIIS stall floor) and `Result` to `dft/ks_scf.{h,cpp}`; dispersion and DH stationarity arrive in `KsScfInputs` (decisions 2, 3), filled by a `driver.cpp` wrapper that S4 moves into the evaluator. The dispersion energy is now computed before the SCF's dimension and orthogonalizer checks, which changes only which error an input failing both reports | `planck_dft_scf_*` | `planck-dft-ks-scf` converges RKS and UKS water/STO-3G PBE and B3LYP through `planck_dft_scf_openmp` alone: RKS B3LYP and UKS PBE equal their regression references, RKS PBE and UKS B3LYP equal `planck-dft` on the same inputs, to 1e-9; log gate against S1 identical (478 logs, 370 JSON) |
| **S4** (merged, #233) | KS evaluator (`run_ks_scf_scaffold`, `apply_post_ks_double_hybrid_correction`, `compute_analytic_{ks,dh,udh}_gradient` with the Eq. 41 Z-vector, `run_analytic_gradient_current_geometry`) to `dft/ks_evaluator.{h,cpp}`, with `make_gradient_runner` and `make_displacement_runner` (the lambdas the optimization and frequency workflows held); `InitializedFunctionals` to `dft/functionals.h`; `compute_ks_polarizability` declared in `dft/ks_response.h`, its body in `driver.cpp` until S5 (the evaluator calls it inside the workflow library until then). `compute_numeric_gradient` and `run_single_point_current_geometry` had no caller and are deleted, not moved | workflow | `planck-dft-ks-evaluator`: the evaluator's displacement runner drives `compute_hessian` on water PBE/STO-3G without `DFT::Driver::run` and equals `planck-dft`'s frequencies on the same input (a separate test, so `planck-workflow-seams` keeps linking only `opt_freq`) |
| **S5** (merged, #234) | Response: Davidson, the spin-conserving KS Hessian, `analyze_{r,u}ks_stability` and `compute_ks_polarizability` to `dft/ks_response.{h,cpp}`; `run_linear_response` with the XC kernel blocks, `transition_density_matrix`, the dense Casida/TDA solve, `ResponseExcitationSpace`/`ResponseEigenpair` (from `driver.h`) and its root and UV-Vis printing to `dft/tddft.{h,cpp}`. The printing moves with it, because `run_linear_response` prints before it returns; S7 separates it. `log_stability_report` stays for S7. `driver.cpp` 2,976 → 1,446 lines | `planck_dft_scf_*`, not core: response runs on a converged state (above the KS SCF in the target layering), its test needs the SCF to make one, and the CPKS solvers bring `planck_polarizability_*`, which core does not link | `planck-dft-ks-response` converges water/STO-3G RKS B3LYP through `planck_dft_scf_openmp` alone, then equals `planck-dft` on the same input: both stability eigenvalues, the static α diagonal and the four Casida roots and oscillator strengths |
| **S6** (merged, #236) | Capabilities (`initialize_functionals` and the five `validate_*_support` checks public; `resolve_functional_id`, `workflow_label`, the grid-qualification and DH PT2 option checks file-local) to `dft/capabilities.{h,cpp}`. `rotate_gradient_rows` stays: the driver calls it. `driver.cpp` 1,446 → 935 lines | workflow | all 28 `*_rejected` cases, messages unchanged; log gate against R10/R12 identical (478 logs, 370 JSON) |
| **S7** (merged, #238) | Reporting (`log_stability_report`, `print_gradient_report`, `store_frequency_result`, `print_frequency_report`, the optimization report, the CLI `run` with its MO, ESP and multipole blocks, and the TDDFT root table and UV-Vis output from `tddft.cpp`) to `dft/report.{h,cpp}`. `run_linear_response` returns a `LinearResponseResult` instead of printing, because `tddft.cpp` sits in `planck_dft_scf_*` below the report; the driver prints it at once. The ESP and multipole blocks still compute (shell pairs, PCM cavity), left for a later change. `driver.cpp` 935 → about 460 lines | workflow | the log gate: 478 logs identical apart from timings, 370 JSON and every exit code identical |
| **S8** (merged, #238) | `driver.cpp` keeps `run`, `run_initial_single_point`, the optimization and frequency sequencing. Its last numerics, the gradient's rotation back to the input frame (`rotate_gradient_to_requested_frame_if_needed`), move to the KS evaluator, and the includes S6 and S7 left dead go: 413 lines | — | the file contains no numerical algorithm; S7 and S8 share one gate against the S6 build |
| **H1** (merged, #247) | `HartreeFock::Driver::run` into 19 file-static phase functions in the same file. A phase returns the process exit code, so every `return EXIT_FAILURE` moved verbatim; a phase's outer condition stays in `run`, which is now the sequence (about 180 lines, from 1,660). The MO table, written out twice, is one `log_mo_table`, and the final symmetry SCF's two `goto`s are returns | — | the log gate on every HF case: `HF=1 tests/log_gate.py`, which adds the single points and refusals the default selection skips (269 cases, 526 runs). Every exit code is identical and the logs and JSON match apart from timings in all but two cases, which the old binary does not reproduce against itself either: `dihydrogen_rmp2_ccpvdz` (3e-15 Eh roundoff and the rotation of degenerate natural orbitals: 6 different logs in 6 runs) and the irrep labels of `hi_rhf_def2tzvp_ecp_sad_symm` (an out-of-bounds read in the linear-molecule labelling, since fixed in its own commit) |
| **H2** (merged, #247) | The HF capability gates to `scf/capabilities.{h,cpp}`: `validate_spherical_support`, `validate_ri_mp2_support` and `validate_ri_jk_support` each return the refusal message, and the driver logs it under its tag | `planck_scf_*` | the HF log gate, and four new `*_rejected` cases: no case reached any of the three checks, so the existing refusals would have passed with one broken. The four were run on the pre-H1 binary first, and their messages are identical. The log gate against H1 differs only in `dihydrogen_rmp2_ccpvdz` (as above) and in the labels of the two HI cases the label fix corrects |
| **H3** (merged, #248) | The post-HF dispatch, its energy report and the checkpoint update, verbatim, to `post_hf/dispatch.{h,cpp}`. `hf_driver.cpp` 1,924 → 1,670 lines | the executables, not `planck_mp2_*`: it calls the CC, CASSCF and CI drivers, which only they compile; `check_dft_boundary` forbids it to the DFT targets | the HF log gate against H2 (MP2, CC, CASSCF, FCI and FCIQMC cases included): only `dihydrogen_rmp2_ccpvdz` differs, as in H1 |
| **H4** (merged, #248) | The HF reports (input options, coordinates, stability channels, MO table, populations, multipoles, gradient, optimization, frequencies) to `hf_report.{h,cpp}`. The irrep labelling the MO table did stays in the driver. `log_multipole_report` moved as it is and still computes the moments, as its KS twin does | the front ends, beside `hf_driver.cpp`: one consumer, so no library and no `report/` directory | the HF log gate against H3: only `dihydrogen_rmp2_ccpvdz` differs, as in H1 |
| **R** (merged, #252) | The eleven modules below the workflow library, and `InitializedFunctionals`, leave `DFT::Driver` for `DFT` (decision 6). Names only | — | `hartree-fock` is byte-identical; the DFT log gate (238 logs, 196 results JSON files) differs only in timings; build, strict Python, all 104 CTests, 325 core cases at one and four threads and 25 MPI smoke cases pass |

After S8 and H4 the two drivers' geometry workflows (optimization, frequencies,
imaginary-mode following) differ only in the evaluator they pass, and merging
them is a possible later change with its own scope.

## What guards the structure now

| If this breaks | this fails |
| --- | --- |
| A correction applied twice or not at all at a displaced geometry | B3's mutations already fail on both; the S4 DFT seam case; the DH and UKS DH cases |
| Changed convergence policy (iteration counts, DIIS restarts, level-shift release) | the log gate compares every iteration line, not only final energies |
| Reporting before state is restored | the frequency and optimization cases compare the published geometry and energy; `planck-workflow-seams` checks restoration |
| A static initialization order change when helpers leave the anonymous namespace | duplicate-symbol failures surface at link; the log gate catches a changed default |
| MPI ranks diverging after slicing code moves | `*_mpi_smoke` with `--timeout`; a dropped reduction hangs rather than miscomputes (see the MPI memory note) |
| A split that keeps the cycle | S1's File API check; the contract fixtures for each new module |
| Build fan-out for a new library | the build contracts count compile actions per source |

## Ruled out

- **Unifying the RKS and UKS SCF loops inside A3.** It changes the algorithm;
  the loops differ in DIIS coupling, SOSCF packing and level-shift handling, and
  merging them needs its own numerical gate (decision 1).
- **One SCF service for HF and KS.** The HF loops in `scf/scf.cpp` and the KS
  loops share DIIS classes but not their convergence rules; sharing them is the
  same algorithm change.
- **Starting with the HF driver.** It had its evaluator already and no cycle; the
  DFT driver is where reuse was blocked.
- **A generic workflow engine or plugin registry** (decision 5, and the audit).
- **Splitting by line count.** Each service is chosen by what it computes and who
  calls it, so a later caller can link it alone.

## Not done

- The `WorkingState` grouping (A2 stage 2c), which the split made possible: the
  prepared system and the KS SCF now own the fields they write ([CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md#not-done)).
- `log_esp_report_dft` and both `log_multipole_report`s still compute what they print.
- Merging the two KS SCF loops, and the two drivers' geometry workflows (above).
