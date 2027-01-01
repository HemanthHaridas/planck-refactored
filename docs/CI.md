# How does CI separate early checks from licensed numerical validation?

CI runs explicit Python, generator-compiler, and native test subsets without a
Planck license, including on fork pull requests. The full rank-3/rank-4 native
builds and licensed numerical regressions remain separate. Workflow:
[cmake-multi-platform.yml](../.github/workflows/cmake-multi-platform.yml).

## What runs

Triggers: push and pull request to `devel`, and `workflow_dispatch`. The early
jobs use read-only repository permissions, do not receive `PLANCK_LICENSE`, and
do not depend on the licensed build. Checkout credentials are not persisted in
these jobs. Forks skip only the licensed matrix; a skipped licensed job is not
numerical-validation evidence. No `pull_request_target` execution is introduced.

| Job | Required dependencies | Coverage and cost boundary |
| --- | --- | --- |
| Python contracts and generator oracles | Python 3.12, CMake 3.24+, a C++ compiler, `python[test]` extras (NumPy and opt_einsum) | Explicit workflow/runner and supported-generator contracts (including early CMake rejection), algebra and IR checks, ERI symmetry, and independent Wick/diagram residual and emitted-kernel comparisons. Small isolated CMake/link fixtures; no Planck native build or PySCF. |
| Generated UCC compiler checks | Python 3.12, C++23 g++, system Eigen headers | Spin bounds/shapes and actual syntax compilation of generated rank-2/rank-3 UCC translation units. No CMake configure, license, NumPy, or PySCF. |
| Unlicensed C++ (`USE_OPENMP=ON` and `OFF`), with GCC and with Clang 19 | CMake 3.24+, git, Python, g++ or clang++, OpenSSL, BLAS/LAPACK, cached dependency sources | Lookup source-ownership checks and configured graph/registration checks for 11 detached oracles, then the same 13 selected CTests in both Release configurations: tensor/solver/GEMM/denominator checks, DIIS, semicanonical ROHF, FCIQMC state/accumulation, Rys roots and box invariance, plus dependency-cache and resource-relocation checks. No generated CC production build, D3/D4, or license. |
| Extended generator checks | Compiler/Eigen plus NumPy, opt_einsum and PySCF | Manual opt-in: rank-4 spin-adapted translation-unit compilation and two PySCF-backed CCSD residual checks. |
| Licensed build matrix (`CC_MAXORDER=3` and `4`) | Full native dependencies and `PLANCK_LICENSE` | Builds every enabled target and runs existing unit/numerical gates plus built oracle/CTest binding checks. Starts after the early Python job passes. The rank-3 job also builds `planck-mpi` against OpenMPI (MPI required at configure) and runs five MPI smoke cases. |
| Licensed validation | none | Passes only when the whole licensed matrix succeeded. A skipped matrix (a fork PR) fails it, since a skipped required check counts as passed. |

The exact selected Python tests and native target/test names live in
[run_unlicensed_checks.py](../tests/run_unlicensed_checks.py). This is deliberately
not discovery of the entire `ccgen` suite: other modules include long experiments,
historical expected failures, or different dependencies. Selection is visible with
`python tests/run_unlicensed_checks.py <group> --list`.

The runner rejects missing prerequisites, empty selections, skipped tests, and
expected failures. Native checks verify CTest registration before building, build
exactly the selected targets, and require a JUnit report containing every selected
test without skips or failures. A renamed or removed target cannot silently reduce
coverage. Ordinary standalone unittest invocations retain their existing optional
skip behavior; CI invokes the strict runner.

The [B3 build contracts](BUILD_CONTRACTS.md) use CMake File API metadata, including
transitive build dependencies, rather than handwritten source lists. Early native
jobs check configured boundaries before building their selected targets; the full
`planck-build-contracts` CTest requires all 11 oracle executables to exist. Their
separate numerical CTests remain mandatory in the licensed matrix. CI pre-creates
the query for CMake 3.24–3.26; local first-configure instructions are in that document.
Both modes also enforce [A1 lookup ownership](BUILD_SHARED_OBJECTS.md):
lookup sources belong to their two static libraries, with no duplicate compilation
or scientific compile variants. The current strict Python selection contains 246
tests (four of them from #195's `test_regression_metrics`), including four lookup-ownership, six external-dependency, ten basis, seven
integral, six symmetry, six RI ERI, seven transforms, eight solvation/gradient and six io ownership/policy fixtures. Basis contracts reject missing/duplicate ownership,
incompatible compile policies, and mixed variants through intermediate libraries.
Both contract modes also check transitive external-dependency isolation. All 192
strict checks passed for the published dependency slice, and all 202 passed for
the basis slice. The 186-test result below remains historical evidence
for the lookup milestone.

Compiler checks require explicit `CXX` and `EIGEN_INCLUDE_DIR`. The workflow
installs `libeigen3-dev` and uses `/usr/include/eigen3`; it does not rely on a
developer's preconfigured `build/_deps/eigen-src` directory. An invalid explicit
path does not fall back to an unrelated local installation.

## Required checks and fork pull requests

`devel` is protected: a merge needs these checks green on the PR's head commit
(the job names above):

- Python contracts and generator oracles
- Generated UCC compiler checks
- Unlicensed C++ (OpenMP=ON) and (OpenMP=OFF); the two Clang jobs run but are not required
- build (ubuntu, gcc, CC_MAXORDER=3) and (CC_MAXORDER=4)
- Licensed validation

Admins are exempt, and a PR need not be up to date with `devel` (each update
would rerun the ~80 min licensed builds). A stacked PR targets another branch,
so it gets no run; once retargeted to `devel` it needs a push before it can merge.

A fork PR runs the early jobs without secrets and fails Licensed validation.
To validate it, a maintainer pushes its head to a branch of this repository and
opens a PR from that branch, where the licensed jobs run; the fork PR is then
closed in favour of it or merged once that run is green.

## Full numerical gate

Both licensed jobs use `ubuntu-latest`, g++ and gfortran, Release. The following
timings and counts are historical measurements from 2026-11-29, not a report of
the current run or a fixed test inventory:

| Job | Build | Unit tests (`ctest`) | Regression |
|---|---|---|---|
| `PLANCK_CC_MAXORDER=3` | every target, ~83 min | 93 tests, ~6 min | `run_regressions.py --suite core`, 186 cases, ~4 min |
| `PLANCK_CC_MAXORDER=4` | every target, also the rank-4 kernels, ~80 min | 93 tests, ~5 min | none: the rank-4 cases are too slow here |

About 95 min end to end in that measurement. Each licensed job's steps: free runner disk, install
gfortran and OpenSSL, write the licence, configure, build, report disk use,
`ctest`, regression.

- `ctest` runs with `-E '^planck-regression-'`. The regression suites are
  also registered as CTest tests; under ctest they duplicated core and ran
  extended past ctest's 1500 s timeout.
- Molecular smoke and extended suites stay outside this workflow's default gate.
  Select routing fixtures that match the configured CC backend; a fixture that
  requires a prototype banner is not suitable for a generated-backend build.
- `BASIS_PATH` points at the source tree's `basis-sets/`, for ctest and the
  runner alike.
- MPI (rank-3 job): `water_rhf_mpi_smoke`, `water_dft_mpi_smoke`,
  `water_rhf_631gd_conventional_auto_mpi_smoke`, `water_rhf_rijk_631gd_mpi_smoke`
  and `water_rccsd_t_631g_mpi_smoke`, at 2 and 3 ranks with one thread each.
  `PLANCK_REQUIRE_MPI=1` turns `mpi_smoke_compare.py`'s skip on a missing
  `planck-mpi` or `mpirun` into a failure.

## Running the early checks locally

Use an isolated Python environment with `python -m pip install -e './python[test]'`:

```sh
python tests/run_unlicensed_checks.py python
CXX=g++ EIGEN_INCLUDE_DIR=/usr/include/eigen3 python tests/run_unlicensed_checks.py compiler
```

For native checks, configure the same restricted build as CI (repeat with
`USE_OPENMP=ON` for the parallel variant):

```sh
cmake -S . -B build-unlicensed -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_INSTALL_PREFIX="$PWD/build-unlicensed/install" \
  -DBUILD_TESTING=ON -DBUILD_MPI=OFF -DBUILD_TOOLS=OFF -DUSE_OPENMP=OFF \
  -DPLANCK_CC_MAXORDER=2 -DPLANCK_WITH_DFTD3=OFF -DPLANCK_WITH_DFTD4=OFF
python tests/run_unlicensed_checks.py native --build-dir build-unlicensed --jobs 2
```

The CI job verifies that the build runtime directory contains no `license.json`.
The Rys box-invariance fixture evaluates Rys quadrature without initializing the
licensed Boys loader, and compiles integral code with and without `USE_OPENMP`.
This does not substitute for licensed HF/DFT energies or OS/HGP runtime tests.
Build variants own separate generated headers and dependency artifacts; they can
share pinned source archives through `PLANCK_DEPENDENCY_CACHE`. See
[build isolation and runtime resources](BUILD_ISOLATION.md). Hosted matrix jobs
use separate runner workspaces. The licensed job provisions `build/runtime/license.json`
and no longer needs to use the checkout as its install prefix.

The optional extended group additionally needs PySCF and explicit compiler/Eigen
paths. Run `python tests/run_unlicensed_checks.py extended`, or dispatch it with:

```sh
gh workflow run cmake-multi-platform.yml --ref <branch> -f extended_generator=true
```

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
  (policy libraries remove it module by module: `docs/BUILD_SHARED_OBJECTS.md`).
- **Source-grep tests go stale when code moves.**
  `test_udh_molecular_audit` looked for DIIS scaling in `types.h` after it
  moved to `diis_coefficients.h`.

## Thread-count identity with OpenBLAS (R11)

Fixed in #243 for CASSCF, with the gate back at `atol 0`. What remains is accepted, with a tolerance (last paragraph).

`water_casscf44_c1_ccpvdz_threads4` differed from one thread in the tenth decimal on some hosted Linux runs only (run 50026783708: -76.0781256221 against -76.0781256216). Cause: a large Eigen product called from serial code goes to OpenBLAS, and the OpenMP OpenBLAS threads it by `omp_get_max_threads()` without reading `OPENBLAS_NUM_THREADS` (`num_cpu_avail` in 0.3.26), so the CI pin did nothing. Above MNK 262144 the call takes the threaded driver at four threads and the serial one at one, which round differently on some runner CPUs; that is why identical code passed on some runs. macOS Accelerate does not follow `OMP_NUM_THREADS`, so it never reproduced. A `DYLD_INSERT_LIBRARIES` shim around `dgemm_`/`dgemv_` (logging calls made outside an OpenMP region above the threading threshold) on a Homebrew-OpenBLAS build found two sites in this case: `transform_eri`'s GEMMs from `paper`, now run inside Planck's own loops over fixed blocks, and the Krylov Gram matrix `Vᵀ HV` in `solve_orbital_action_system` (CI-relaxed CASSCF response), whose full rebuild crosses the threshold past ~45 subspace vectors; its subspace algebra now runs under `SerialBlasScope` (`omp_set_num_threads(1)` around the BLAS calls only, never the Hessian action). The first fix alone (`c7ab5e6e`) still failed in PR #243. Results equal the old one-thread values; water aug-cc-pVTZ CAS(4,4) 11.76–11.77 s against 11.76–11.80 s on `devel`, same 15 macro-iterations and energy. A variant that rewrote the subspace algebra with `lazyProduct` changed the rounding and took 17 macro-iterations (+9 %), so it was dropped. Accepted (2027-01-01): at nb ≥ 65 every nb³ product (Cᵀ M C) in serial code is still
threaded by OpenBLAS on Linux, so the last digits there may depend on the thread count. Forcing serial BLAS
would fix them at the cost of speed on large molecules. `h2o2_c1_rmp2_spherical_ccpvtz_threads{1,4}` (nb 88)
requires 1e-10 Eh instead.

## Running the full gates on the 8 GB laptop

- Run one build or gate chain at a time, with `-j4`, under `caffeinate -i` and plugged in.
  A sleeping host makes wall times look like regressions and can time out CTests; rerun
  a timed-out test alone before calling it a regression.
- MPI smoke cases need an unsandboxed shell, one `--case` at a time, with stdin from
  `/dev/null`: `mpirun` otherwise reads the rest of the loop's input.
- The strict Python selection needs `opt_einsum`: `pip install -e './python[test]'` in a venv.
- `HF=1 tests/log_gate.py` selects every `hartree-fock` case. `dihydrogen_rmp2_ccpvdz`
  always differs in it, at roundoff; one binary does not reproduce it either.
- Binaries run only from their build directory or an install's `bin`. Keep "before"
  binaries in `build/Release/`, built with the same `PLANCK_CC_*` options.
- Compare the 17-digit `--json` output for thread identity; the 8-decimal log hides 1e-16.
- For a mutation test, rebuild the target by name and check that it was rebuilt. Afterwards
  restore, `touch` the files and rebuild before the final gates.

## Disk is not a constraint

The plan that preceded this doc assumed ~14 GB free. Measured on the runner
(`MAXORDER=4`):

| Point | Free on `/` (145 GB) |
|---|---|
| job start | 87 GB |
| after the cleanup step | 109 GB |
| after the build | 105 GB |

Those historical sizes were 2.1 GB for the build tree and 1.9 GB for the old
`src/external` tree. B4 now keeps dependencies inside each build and permits a
shared source archive cache; these measurements do not describe its disk usage.
CI reports the new build/external/cache paths. Compiled dependency artifacts are
not shared across configurations. The runner cleanup step remains. Why runs in
April 2026 ran out of disk was not investigated.

## Not covered

Callgraph Profiling (`callgraph.yml`) is disabled. The workflow does not cover
macOS or Windows runners, MPI beyond the five smoke cases, sanitizers,
performance, the full `ccgen` suite or the molecular smoke and extended suites.
A real fork PR has not been exercised, and that is accepted (2027-01-01): GitHub
does not let the owner fork their own repository, so it needs a second account.
What it would show follows from the workflow: the `build` condition skips the
licensed matrix for a head repository other than this one, and Licensed
validation then fails.
