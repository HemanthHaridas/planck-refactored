# Infrastructure audit: remaining work, ordered by dependency

Handoff, 2026-12-15. Holds the merge order of the open PRs and the order of the
work left in [the audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). The answer docs
hold the design, measurements and ruled-out routes; this file holds only the
order and the state of the branches. Delete it once the steps below are done or
moved into their docs. Status of record stays in `vault/Status/`.

## Where things stand

| Item | Branch / PR | State |
| --- | --- | --- |
| A1 build ownership, all libraries, cleanup steps 1–4 | merged (#199–#221, [#224](https://github.com/HemanthHaridas/planck-refactored/pull/224) on 2026-12-14) | complete |
| A2 calculation-state ownership, stages 0–4 and the peak-memory gate | merged (#211, #212, #220, [#226](https://github.com/HemanthHaridas/planck-refactored/pull/226)) | complete apart from the deferred items below |
| RI cache test fix | merged ([#222](https://github.com/HemanthHaridas/planck-refactored/pull/222)) | `devel` run 49206403235 green on every job |
| B5 licensed-validation gate, MPI smoke cases in CI | merged ([#223](https://github.com/HemanthHaridas/planck-refactored/pull/223)) | `devel` protected 2026-12-14 (below) |
| B3 slices 1 and 2, the A3 scope / audit / handoff docs | merged ([#225](https://github.com/HemanthHaridas/planck-refactored/pull/225), [#227](https://github.com/HemanthHaridas/planck-refactored/pull/227) on 2026-12-14) | complete |
| A3 S0, S1 (with the MP2/CC results-JSON fix), S2 | merged ([#228](https://github.com/HemanthHaridas/planck-refactored/pull/228), [#229](https://github.com/HemanthHaridas/planck-refactored/pull/229), [#230](https://github.com/HemanthHaridas/planck-refactored/pull/230) on 2026-12-15) | complete; hosted runs green |
| A3 S3 | `a3/s3`, on `devel` | locally qualified: log gate against S1 identical (478 logs, 370 JSON), 94 CTests, 247 strict Python, core 305/305 at one and four threads, all 23 MPI smoke cases |
| A3 S4 | `a3/s4`, on `a3/s3` | locally qualified: log gate against S1 identical (478 logs, 370 JSON), 95 CTests, 247 strict Python, core 305/305 at one and four threads, all 23 MPI smoke cases |
| A3 S5–S8, H1–H4 | — | S5 next ([DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md)) |
| A2 2c (`WorkingState`), the density frame | — | deferred, triggers below |
| B1, B2, B7, B8, A4 follow-up | — | not started |

**Branch protection on `devel`** (applied 2026-12-14): required checks are
Python contracts and generator oracles, Generated UCC compiler checks,
Unlicensed C++ (OpenMP=ON) and (OpenMP=OFF), both licensed builds and Licensed
validation; admins exempt; PRs need not be up to date
([CI.md](CI.md#required-checks-and-fork-pull-requests)). A PR whose last run
predates a required check has to run again: `gh pr update-branch <n>` starts it.

Merged branches and their worktrees are deleted. `docs/ccgen-optimization-notes`
(#206) is open and outside this work; `main` is kept.

## Merge order

1. **S3:** PR #231 on `devel`; merge when its hosted run (~70–80 min) is
   green. Expect conflicts only in this file and `vault/Status/Open Work.md`:
   keep the newer text.
2. **S4:** after S3 merges, rebase `a3/s4` on `devel` and open its PR.

## A3: next

Order, decisions and gates are in [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md):
eight DFT services lowest layer first, then four HF steps, each a pure move.
S0–S2 are merged; each step's record is its row in the scope.

**S3** is done on `a3/s3`: the KS SCF left `driver.cpp` for `dft/ks_scf.cpp` in
`planck_dft_scf_*`, with `Result` in `ks_scf.h`. The SCF takes the dispersion
energy and the PT2-stationarity flag in `KsScfInputs`; a file-local
`run_ks_scf_scaffold` wrapper in `driver.cpp` fills them, and S4 moves it into
the evaluator. `planck-dft-ks-scf` converges RKS and UKS water through the
library alone. The before binaries for the log gate (S1, output identical to S2)
are in `build/MinSizeRel/`.

**S4** is done on `a3/s4`: `dft/ks_evaluator.{h,cpp}` in the workflow library
holds the dispersion-filling SCF wrapper, the PT2 correction, the KS, DH and UDH
gradients and `run_analytic_gradient_current_geometry`, and returns the C4
runners (`make_gradient_runner`, `make_displacement_runner`).
`InitializedFunctionals` is in `dft/functionals.h`. `compute_ks_polarizability`
is declared in `dft/ks_response.h` but still defined in `driver.cpp`, so the
evaluator calls back into the driver inside one library until **S5** (response,
next) moves it. `planck-dft-ks-evaluator` drives `compute_hessian` through the
evaluator alone.

## Deferred, with a trigger each

- **A2 2c, the `WorkingState` grouping** (~300 references): with A3, once S2 and
  S3 own the fields they write, or when a third reused cache appears.
- **The frame in `DensityProvenance`:** when a caller reuses a density across a
  reorientation; none does today.
- **Immutable configuration:** ruled out until after A3
  ([CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md#ruled-out)).
- **B1** (tensor layout and spin types) with the A3 step that touches them;
  **B2** (capability representation) on A3's S6 and H2.
- **B5's leftover:** a real fork PR. GitHub does not let the owner fork their own
  repository, so it needs a second account.
- **Independent, any time:** B7 (runtime provisioning), B8 (structured results,
  from `Calculator::Results`), the A4 follow-up (public tensor fields, raw-pointer
  view lifetimes).

## Machine notes

- 8 GB host: one build or gate chain at a time; `-j4`.
- A run during host sleep can time out CTests at four threads
  (`planck-hessian-terms`, `planck-rys-box-invariance` did once); rerun alone
  before calling it a regression.
- MPI gates and `/usr/bin/time -l` need an unsandboxed shell. Run the smoke
  cases one `--case` at a time with stdin from `/dev/null`: `mpirun` otherwise
  reads a loop's remaining input and the loop ends after one case.
- The strict Python selection needs `opt_einsum`: install `python[test]` in a
  venv (`pip install -e './python[test]'`); the conda and PySCF environments
  lack it.
- A full `ctest` without `-E '^planck-regression-'` also runs the extended suite
  (~21 min) and reports the four known `rccsdt` routing failures; CI excludes it.
- Mutation gates: apply one edit, rebuild only the target, run its test, restore
  with `git checkout`. Check the anchor string is unique first; one that matched
  inside a longer expression failed to compile and was first misread as a miss.
  Afterwards `touch` every mutated file and rebuild before the final gates: a
  restore in the same second as the mutated object leaves make thinking the
  object is current (it failed `planck-udh-stationary-transfer` on clean source).
