# What does CI build and run, and how does it fit on a GitHub runner?

CI builds every target on Linux and runs the unit tests and the core
regression suite. It is green since run 46226099698 (`847b23c6`,
2026-11-29). Workflow: `.github/workflows/cmake-multi-platform.yml`.

## What runs

Triggers: push and pull request to `devel`, and `workflow_dispatch` (any
branch: `gh workflow run cmake-multi-platform.yml --ref <branch>`). Pull
requests from forks skip both jobs, because the licensed Boys core needs the
`PLANCK_LICENSE` secret and forks cannot read it.

Two jobs on `ubuntu-latest`, g++ and gfortran, Release:

| Job | Build | Unit tests (`ctest`) | Regression |
|---|---|---|---|
| `PLANCK_CC_MAXORDER=3` | every target, ~83 min | 93 tests, ~6 min | `run_regressions.py --suite core`, 186 cases, ~4 min |
| `PLANCK_CC_MAXORDER=4` | every target, also the rank-4 kernels, ~80 min | 93 tests, ~5 min | none: the rank-4 cases are too slow here |

About 95 min end to end. Each job's steps: free runner disk, install
gfortran and OpenSSL, write the licence, configure, build, report disk use,
`ctest`, regression.

- `ctest` runs with `-E '^planck-regression-'`. The regression suites are
  also registered as CTest tests; under ctest they duplicated core and ran
  extended past ctest's 1500 s timeout.
- The smoke and extended suites stay local. The four
  `{h2,lih,water,ch4}_rccsdt_sto3g` routing failures are in extended, so
  core has no known failures.
- `BASIS_PATH` points at the source tree's `basis-sets/`, for ctest and the
  runner alike.

## Keeping it green: what macOS hides

The developer machine is macOS; CI is the only Linux build. Each of these
passed locally and failed on the runner, and each is a rule now:

- **File names are case-sensitive.** Inputs ask for `cc-pvdz`, the file is
  `cc-pVDZ`. `read_gbs_basis` (`src/basis/gaussian.cpp`) searches the basis
  directory for a case-insensitive match; anything else that opens a file
  by a user-given name needs the same care.
- **Gitignored files are absent.** `inputs/` is ignored; eight MP2 cases read
  inputs from it until they moved to `tests/inputs/regression/mp2_validation/`.
  A test input must live under `tests/`.
- **Floating point differs between compilers and TUs.** g++ on Linux
  contracts products differently, so `planck-spherical-density-lift`'s
  bitwise comparison of `C M Cᵀ` across two TUs failed. Compare across TUs
  with a relative tolerance.
- **Tolerances must cover the platform, not one machine.** `hi_casscf_def2svp_ecp`
  stopped one macro iteration early at the default `tol_mcscf_grad`: 1e-10
  from PySCF on macOS, 1.2e-9 on Linux against atol 1e-9. A gate tighter
  than its own convergence threshold passes by luck.
- **Every test binary links on its own source list.** `planck-cc-arbitrary-solver`
  broke when a shared file gained a call into a file it does not link
  (`docs/BUILD_SHARED_OBJECTS_SCOPE.md` removes this hazard).
- **Source-grep tests go stale when code moves.**
  `test_udh_molecular_audit` looked for DIIS scaling in `types.h` after it
  moved to `diis_coefficients.h`.

## Disk is not a constraint

The plan that preceded this doc assumed ~14 GB free. Measured on the runner
(`MAXORDER=4`):

| Point | Free on `/` (145 GB) |
|---|---|
| job start | 87 GB |
| after the cleanup step | 109 GB |
| after the build | 105 GB |

The build tree is 2.1 GB and `src/external` 1.9 GB. So there is no caching of
the external projects and no `-g0`, and the shared-objects change is not
needed for CI; it would still cut the build time. The cleanup step is kept:
it costs seconds. Why runs in April 2026 ran out of disk was not
investigated.

## Not covered

Callgraph Profiling (`callgraph.yml`) is disabled. No macOS or Windows
runners, sanitizers, timing, or the smoke and extended suites.
