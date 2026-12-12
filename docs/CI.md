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
| Unlicensed C++ (`USE_OPENMP=ON` and `OFF`) | CMake 3.24+, git, Python, g++, OpenSSL, BLAS/LAPACK, cached dependency sources | Lookup source-ownership checks and configured graph/registration checks for 11 detached oracles, then the same 13 selected CTests in both Release configurations: tensor/solver/GEMM/denominator checks, DIIS, semicanonical ROHF, FCIQMC state/accumulation, Rys roots and box invariance, plus dependency-cache and resource-relocation checks. No generated CC production build, D3/D4, or license. |
| Extended generator checks | Compiler/Eigen plus NumPy, opt_einsum and PySCF | Manual opt-in: rank-4 spin-adapted translation-unit compilation and two PySCF-backed CCSD residual checks. |
| Licensed build matrix (`CC_MAXORDER=3` and `4`) | Full native dependencies and `PLANCK_LICENSE` | Builds every enabled target and runs existing unit/numerical gates plus built oracle/CTest binding checks. Starts after the early Python job passes. |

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
Both modes also enforce [A1 lookup ownership](BUILD_SHARED_OBJECTS_SCOPE.md):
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

## A1 integral-library qualification — merged (2026-12-08)

Merged into `devel` in #201 on 2026-12-09. The pipeline in
`build/a1-integral-analysis/qualify.py` passed every gate sequentially: full
build, built contracts, library preprocessing, the 209-test strict Python gate,
both thirteen-test native subsets, 102 CTests and 297 core cases at one/four
threads, eleven generated-CC cases, and two MPI cases. Design and evidence:
[BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md#integral-implementation-ownership--completed).

## A1 basis-library qualification — merged (2026-12-08)

Merged into `devel` in #201 on 2026-12-09. The full build passed for
all 98 Planck targets in 49.54 s with two compiler jobs, compiling only the 18 new
basis objects and relinking consumers. All existing target flags and non-basis
commands stayed unchanged; 106 generated CC files match their previous hashes.
The 65 original command variants and 18 actual library commands passed
preprocessing comparisons. All nine basis fixtures passed independently, and the
initial expanded strict gate passed all 201 tests in 37.56 s. Both thirteen-test
unlicensed serial/OpenMP subsets passed. All 102 CTests and 297 core cases passed
at one and four threads, as did eleven generated-CC cases and two MPI cases. The
202-test rerun, including the compiler-flag fixture added during review, passed.

Basis compilation falls from 306 to 18 actions across three policies, retaining
serial loops both with and without compiler OpenMP. The clean affected-source
replay, its peak-memory results, blast radius, and coverage limits are in
[BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md#basis-implementation-ownership--completed).
Evidence is retained under `build/a1-basis-validation/`. Hosted qualification is
separate from these local checks.

## A1 external-dependency qualification — merged (2026-12-07)

Implemented as `6b02b9e6`, locally qualified, and merged into `devel` in
[PR #200](https://github.com/HemanthHaridas/planck-refactored/pull/200) on 2026-12-09.
The full primary build
passed for all 95 Planck targets in 5,246.45 s with two compiler jobs. This broad
rebuild followed compile/include/link command changes and is not a clean-build
speedup measurement. All 192 strict Python checks, evaluated ownership/isolation
and oracle-binding checks, and both thirteen-test unlicensed native subsets passed.
The auxiliary trees cover true serial with D3/D4 off and OpenMP with D3/D4 on;
only their selected native targets were rebuilt.

All 102 non-regression CTests passed without skips at one thread (519.28 s) and
four threads (508.53 s). All 297 core regressions passed at one thread
(1,011.02 s) and four threads (420.53 s), without skips. Eleven selected
generated-CC molecular cases passed in 24.31 s; the RHF and DFT serial-versus-two-rank
MPI cases passed in 2.62 s. Tests and builds ran sequentially. The core runs inherit
the selected thread count except for two CASSCF cases that explicitly pin their
own one/four-thread comparison. MPI ran outside the sandbox for local socket binding.

The first licensed CTest attempt failed when a required Boys cache fetch hit the
sandbox's DNS restriction. Provisioning with network access passed, a cached
sandbox retry passed, and both full CTest runs then passed. The failed attempt
is retained alongside the successful results; cache policy, numerical references,
and tolerances are unchanged. Evidence is under
`build/a1-dependencies-validation/` and detailed in
[the A1 scope](BUILD_SHARED_OBJECTS_SCOPE.md#qualification-of-external-dependency-ownership).
Hosted Linux qualification remains separate. Full native configurations use
Eigen's BLAS path; BLAS-off is covered by a compiled fixture only.

## A1 lookup-library qualification — merged (2026-12-07)

The first A1 slice is committed as `f45ff49f`, locally qualified, and merged into
`devel` in [PR #199](https://github.com/HemanthHaridas/planck-refactored/pull/199) on 2026-12-09. All 186 strict
Python checks, configured ownership/oracle boundaries, and 48 preprocessing
comparisons passed. The full enabled-target build passed in 749.01 s with two
compiler jobs. All 102 non-regression CTests passed at both one and four threads;
the four-thread run completed in two segments after a session interruption.
All 297 core regressions passed at both thread counts, with no skips. Both
thirteen-test serial/OpenMP native subsets passed without a runtime license;
eleven selected generated-CC cases and two serial-versus-two-rank MPI smoke cases
also passed. MPI required execution outside the sandbox to permit local sockets.

The library design, clean compile measurements, coverage limits, and remaining A1
work are recorded in [BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md).
This local macOS/GCC 15 qualification does not establish hosted Linux CI success.

## B3 CMake-contract qualification (2026-12-05)

The strict Python selection passed all 182 tests, including eight actual CMake
configure/link fixtures. All 23 affected CTests passed, including the eleven native
oracles and their built-target binding check. The serial and OpenMP early runners
passed configured graph checks and their thirteen runtime tests. See
[BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) for the unlicensed runtime qualification,
assertion mapping, negative mutations, and supported library extractions.
Native binaries and compile/link commands were unchanged. Hosted qualification
and the broader driver/source-policy portion of B3 remain open.

## B6 generator configuration qualification (2026-12-05)

The strict Python selection now includes supported API/CLI settings, early CMake
rejection/cache migration, and obsolete regression-gate detection: all 165 tests
passed locally without skips or expected failures. All 16 compiler checks passed.
The broader historical selection is separate from this strict gate; its four
known expected failures remain explicitly confined to reproduction tests. Full
local evidence and migration instructions are in [CC_GENERATOR_MODES.md](CC_GENERATOR_MODES.md).
Hosted qualification remains open.

## B5 local qualification before B4 (2026-12-05)

On macOS with GCC 15 and Python 3.14, all 150 Python tests, 16 compiler checks,
and three extended generator checks passed without skips. Both Release native
variants passed all 11 selected tests with no license file at their configured
prefixes: serial in 119.48 s and OpenMP in 127.87 s (test time only). Compile flags
confirmed that the serial variant omitted `USE_OPENMP`/`-fopenmp` and the parallel
variant included them. Both JUnit reports passed the runner's coverage checks.

Actionlint 1.7.12 accepted the workflow; ShellCheck was not installed. These local
builds reused existing dependency sources/artifacts, so their timings do not
measure a clean hosted build. Ubuntu/Python 3.12 execution, fork PR execution,
and required-check settings still need hosted qualification after publication.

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

Those historical sizes were 2.1 GB for the build tree and 1.9 GB for the old
`src/external` tree. B4 now keeps dependencies inside each build and permits a
shared source archive cache; these measurements do not describe its disk usage.
CI reports the new build/external/cache paths. Compiled dependency artifacts are
not shared across configurations. The runner cleanup step remains. Why runs in
April 2026 ran out of disk was not investigated.

## Remaining coverage

Callgraph Profiling (`callgraph.yml`) is disabled. The default workflow still
does not cover macOS/Windows runners, MPI, sanitizers, performance qualification,
the full `ccgen` suite, or molecular smoke/extended suites. Alternate compiler and
platform coverage remains follow-up B5 work. The early jobs are useful on forks,
but their local validation is not proof that a hosted fork run or branch-protection
configuration has been exercised. Required-check settings must account for the
new job names separately from the licensed matrix.
