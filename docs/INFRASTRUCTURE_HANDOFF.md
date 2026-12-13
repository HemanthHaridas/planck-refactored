# Infrastructure audit: remaining work, ordered by dependency

Handoff, 2026-12-13. Collects the open steps of A1 (build ownership) and A2
(calculation-state ownership) and what follows them in
[the audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). The answer docs hold the
design, measurements and ruled-out routes; this file holds only the order and
the state of the branches. Delete it once the steps below are done or moved into
their docs. Status of record stays in `vault/Status/`.

Sources: [CALCULATION_STATE_OWNERSHIP_SCOPE.md](CALCULATION_STATE_OWNERSHIP_SCOPE.md),
[BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md),
[BUILD_CONTRACTS.md](BUILD_CONTRACTS.md),
[POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md).

## Where things stand

| Item | Branch / PR | State |
| --- | --- | --- |
| A1 through the DFT libraries | merged (#203–#215, #218) | hosted green: `devel` runs 48952606143 and 48991747043 |
| A1 CC and opt/freq libraries | `a1/cc-libraries`, [#219](https://github.com/HemanthHaridas/planck-refactored/pull/219) | locally qualified, hosted checks green, mergeable; **waits for the owner's merge** |
| A1 consumer cleanup, steps 1, 3, 4 | `a1/consumer-cleanup` (worktree `../planck-cc`), [#221](https://github.com/HemanthHaridas/planck-refactored/pull/221), stacked on #219 | configure-level gates pass; **not built** (checklist in the PR) |
| A1 consumer cleanup, step 2 | — | not started |
| A2 stage 0, scope | [#211](https://github.com/HemanthHaridas/planck-refactored/pull/211), #212 (stacked) | open; `devel` merged into both on 2026-12-13 so the stack's diffs stay clean |
| A2 stages 1, 2a, 2b, 3, 4 | `a2/geometry-transition`, [#220](https://github.com/HemanthHaridas/planck-refactored/pull/220), stacked on #212 | locally qualified; hosted run pending |
| A2 2c, density frame | — | deferred (A3; no consumer) |
| B3, A3, B1, B2 | — | not started |

## A2: finish

1. **Merge the A2 stack in order: #211, #212, #220** (owner). #220 holds stage 1
   (`60df101b`) and 2a, 2b, 3 with the qualification (`d8faea4c`); the evidence
   is in the scope doc's [Evidence](CALCULATION_STATE_OWNERSHIP_SCOPE.md#evidence-2026-12-13)
   section. Stacked PRs get no hosted run (CI runs on PRs to `devel`), so the
   first Linux qualification is the `devel` push after the merge, as for the A1
   stack. Merge order against
   A1 does not matter: A2 touches sources, A1 touches CMake; the one shared line
   is `planck_link_transforms(planck-working-state-rebuild serial)` in
   `CMakeLists.txt`, which `a1/consumer-cleanup` step 2 will fold into the helper.
2. **Peak-memory gate** (scope "Gates"), not run: one large conventional and one
   RI case, `/usr/bin/time -l` (unsandboxed), against the baseline binaries. The
   change adds no tensor copy (`Results` holds only results; `_eri` moves), so a
   difference would be a finding. Baseline binaries are in `build/Release/`
   (built from `ad05dfb9`; the multi-config directory name lets them find the
   runtime).
3. **Re-run tooling, kept outside git** in `build/a2-validation/`:
   `record_logs.py <bin dir> <out dir>` (the 161 gradient/optimization/frequency
   cases at one and four threads, logs and `--json`; `ONLY=<regex>` filters by
   input text), `compare_logs.py` and `compare_json.py`. Baseline logs are in
   `logs-baseline/`, the qualified ones in `logs-final/`. Worth moving into
   `tests/` if A3 will need the same before/after log gate.

Deferred, with a trigger each:

- **2c, the `WorkingState` grouping** (~300 references): with A3, when the
  drivers that write the fields are split, or when a third reused cache appears.
- **The frame in `DensityProvenance`**: when a caller wants to reuse a density
  across a reorientation. Today none does (the Final Symmetry SCF starts fresh).
- **Immutable configuration**: ruled out until after A3 (the scope's
  [Ruled out](CALCULATION_STATE_OWNERSHIP_SCOPE.md#ruled-out)).

## A1: finish

1. **Merge #219** (owner).
2. **Qualify `a1/consumer-cleanup` (steps 1, 3, 4)** in `../planck-cc`:
   - What it does. Step 1: the header-only source globs are gone, `POSTHF_SRC`
     is a positive list (CASSCF/CI/FCI/FCIQMC and the eight CC drivers;
     `CASSCF_CORE_SRC` shared with `planck-casscf-internal`), and a new contract,
     `check_executable_sources`, fails on any `src/` source an executable compiles
     outside `EXECUTABLE_SOURCES` (three fixtures in
     `tests/test_executable_sources_contract.py`, in the strict selection). Step
     3: `CMAKE_OSX_ARCHITECTURES` pinned to `arm64` when the CMake probe succeeds
     (FORCE only over the empty default). Step 4: `response_gmres.h` and
     `angular.h` moved from `dft/` to `src/base/`; `angular.h` is now namespace
     `HartreeFock::Lebedev`.
   - Done: all 997 compile commands identical before and after the reconfigure
     (`build/a1-cleanup/compile_commands-before.json`); the contract passes on
     the configured graph; the strict Python selection 303/303 (needs
     `PYTHONPATH=…/planck-refactored/build/a1-dependencies-validation/python-deps`
     for `opt_einsum`).
   - Left: the full build (the header moves change sources), the built
     contract, 102 CTests and 297 core cases at one and four threads, both
     unlicensed native subsets, the eleven generated-CC cases and MPI smoke, as in
     [BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md#reproducing-the-gates).
     Do not build it while another tree builds or runs gates (8 GB host).
   - Then the docs: BUILD_SHARED_OBJECTS "Not done" (steps 1, 3, 4 done, the
     `-arch arm64` caveat resolved), POSTHF_DFT_BOUNDARY "Not done" (the
     header-only edges), the teaching and architecture sites
     (`docs/build_teaching_site.py`, `docs/build_architecture_site.py`; the guide
     cites the moved path), `vault/Status/`, on #221.
3. **Step 2, one consumer helper**, its own PR: `planck_consumer(<target>
   <policy> <modules...>)` sets the target's compile policy and links each module
   at that policy, dropping the transitively reached ones. It replaces 92
   include lines, 40 OpenMP blocks and most of the 311 `planck_link_*` calls.
   Gate: every consumer compile command identical apart from removed duplicate
   `-I`; link lines differ only by the dropped duplicates; the full gate chain;
   **hosted Linux CI before merge**, since GNU ld is order-sensitive where macOS
   ld is not (the multicharge → mctc-lib case).

What stays with the executables, by decision, is listed in BUILD_SHARED_OBJECTS
("What stays with the executables") and is now the contract's allow-list.

## After A1 and A2

In the audit's order:

1. **B3, driver/source-policy behavioural tests.** Next new item. Replaces
   source-text assertions like `test_dh_workflow_audit.py`'s (two went stale in
   A2) with behavioural checks; `SCF::move_to_geometry` and `Calculator::Results`
   are seams it can test directly. Test-only, so it can proceed while A1/A2 PRs
   wait on hosted CI.
2. **A3, driver boundaries**, one service at a time, on the A1 libraries, the
   A2 transition and B3's tests; 2c folds in here.
3. **B1** (tensor layout and spin types) with the A3 extraction that touches
   them; **B2** (capability representation) after the first A3 extraction.

Independent: B5 (fork-PR qualification, required checks), B7 (runtime
provisioning), B8 (structured results; `Calculator::Results` is its natural
source), the A4 follow-up.

## Machine notes

- 8 GB host: one build or gate chain at a time; `-j4`.
- A run during host sleep can time out CTests at four threads
  (`planck-hessian-terms`, `planck-rys-box-invariance` did once); rerun alone
  before calling it a regression.
- MPI gates and `/usr/bin/time -l` need an unsandboxed shell.
