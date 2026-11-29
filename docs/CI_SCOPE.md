# What does CI build and run, and how does it fit on a GitHub runner?

Answer, 2026-11-29 (was a scope opened 2026-11-10). CI is re-enabled and
builds every target on Linux. Status lives in `vault/Status/Open Work.md`
(priority 5).

## What runs

`.github/workflows/cmake-multi-platform.yml`, on push and pull request to
`devel` and on `workflow_dispatch`. Two jobs on `ubuntu-latest`, g++ and
gfortran, Release:

| Job | Build | `ctest` | Regression |
|---|---|---|---|
| `PLANCK_CC_MAXORDER=3` | every target | unit tests | `run_regressions.py --suite core` |
| `PLANCK_CC_MAXORDER=4` | every target (also compiles and links the rank-4 kernels) | unit tests | none (the rank-4 cases are too slow here) |

`ctest` runs with `-E '^planck-regression-'`: the regression suites are
also registered as CTest tests, and running them there duplicated core and
ran extended past ctest's 1500 s timeout. Smoke and extended suites stay
local.

Fork pull requests skip both jobs: the licensed Boys core needs the
`PLANCK_LICENSE` secret, which forks cannot read.

## Disk was never the limit

The scope assumed ~14 GB free and planned around it. Measured on run
46217453619 (`MAXORDER=4`):

| Point | Free on `/` (145 GB) |
|---|---|
| job start | 87 GB |
| after the cleanup step | 109 GB |
| after the build | 105 GB |

The build tree is 2.1 GB and `src/external` 1.9 GB. Why the April runs ran
out of disk was not investigated. So no caching of the external
projects, no `-g0`, and the shared-objects change
(`docs/BUILD_SHARED_OBJECTS_SCOPE.md`) is not needed for CI. That change is
still worth doing for build time (the build step takes 77–79 min) and for the
hand-written per-test source lists. The cleanup step is kept; it costs
seconds.

## What the first Linux runs found

Each of these passed on macOS and failed only on the runner:

- **A link error** (run 46212410192): `seed_amplitudes`, from `b92f7583`,
  was called from a file that `planck-cc-arbitrary-solver` links alone.
  Fixed in `a102ff05`.
- **Case-sensitive file names.** Inputs ask for `cc-pvdz`, the file is
  `cc-pVDZ`. macOS ignores case, so the lookup's lowercase retry looked
  sufficient. `read_gbs_basis` (`src/basis/gaussian.cpp`) now searches the
  basis directory for a case-insensitive match.
- **Gitignored inputs.** Eight MP2 cases read inputs from `inputs/`, which
  `.gitignore` excludes. Moved to `tests/inputs/regression/mp2_validation/`.
- **A bitwise test.** `planck-spherical-density-lift` required `C M Cᵀ` to
  agree bitwise between two translation units; g++ on Linux contracts the
  product differently. It now uses a 1e-14 relative tolerance.
- **A stale source-grep test.** `test_udh_molecular_audit` looked for the
  DIIS scaling in `types.h`; it moved to `diis_coefficients.h`.
- **An under-converged gate.** `hi_casscf_def2svp_ecp` stopped one macro
  iteration early at the default `tol_mcscf_grad`, 1e-10 off PySCF on macOS
  and 1.2e-9 on Linux (atol 1e-9). It now sets `tol_mcscf_grad 1e-8` and
  matches PySCF to every printed digit.

Fixed in `847b23c6`. The run of that commit (46226099698) is the first that
can be green end to end.

## Not done

Callgraph Profiling (`callgraph.yml`) is still disabled. No macOS or
Windows runners, sanitizers, or performance tracking.
