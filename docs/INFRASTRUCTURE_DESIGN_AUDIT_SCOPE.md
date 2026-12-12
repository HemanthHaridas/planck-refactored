# What infrastructure and design work does Planck still need, and in what order?

A static audit of `a37ad27a` (2026-12-05) sorted Planck's structure into three
buckets: **A**, unmaintainable liabilities that need replacement or containment;
**B**, working designs that multiply the cost of adding capabilities; and **C**,
good designs to preserve. Six milestones have since been delivered and A1 is part
done. This document lists what remains, in dependency order, with each finding's
evidence, solution, blast radius and acceptance gates.

The governing objectives are maintainability, explicit ownership, testability,
correct failure behaviour, reproducibility and extensibility. **Teaching value is
not a constraint**: introduce abstraction, encapsulation and module boundaries
wherever they enforce a useful contract. The teaching rationale of the
[Calculator note](CALCULATOR_REFACTOR_SCOPE.md) is superseded here; its
observations about shared state lifetimes still hold.

[Open Work](../vault/Status/Open%20Work.md) and
[Completion](../vault/Status/Completion.md) are the canonical status records.
Each delivered milestone's design and evidence live in its own document.

## Order of work

| Order | Item | Depends on | Blast radius |
| --- | --- | --- | --- |
| 1 | **A1** remaining build ownership: `ri_eri.cpp` (#203, hosted checks green, awaiting merge), then the workflow cycles and `POSTHF_DFT_SRC`, starting with the CASSCF solver move (#204), the cycle-breaking moves (#205) the transforms library (#207), the PCM and gradient libraries (2c), the io library (2d) and breaking `scf` ↔ `orbital_hessian` (2e), all locally qualified; next, the SCF libraries (2f) | nothing | Repository-wide compilation and linking |
| 2 | **A2** calculation-state ownership, in stages | nothing; foundation for A3 | Every calculation workflow |
| 3 | **B3** driver/source-policy behavioural tests | before or alongside A3 | Workflow tests and interfaces |
| 4 | **A3** driver boundaries, one service at a time | initial A1/A2 and B3 seams | HF/DFT workflows and module consumers |
| 5 | **B1** tensor layout and spin types | with the interface extraction that touches them | CC and response interfaces |
| 6 | **B2** capability representation | initial A3 extraction | Input acceptance and method dispatch |
| — | **B5** hosted CI and broader coverage | the PR stack reaching `devel` | Contributor and release feedback |
| — | **B7** runtime provisioning | independent deployment work | Startup, caches, offline and MPI use |
| — | **B8** structured results | independent, incremental | Frontends, regression tooling |
| — | **A4** remaining caller obligations | independent follow-up | Tensor writers and view consumers |
| always | **C1–C6** preservation | — | Numerical and architectural validation |

Priority is remediation order. It is not evidence that a currently valid
calculation is wrong.

## Delivered

Delivered means implemented, locally qualified on macOS/GCC 15, and merged into
`devel`: the stack #193 → #202 merged on 2026-12-09 (merge commits `82a7b4c0`
through `4e328744`). #197 needed one conflict resolved against #195, which had
merged separately: both added entries to the strict Python selection, and both
were kept. The first hosted run on the merged `devel`
([48341943202](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48341943202), push of `4e328744`, ~98 min) passed
every job: Python contracts, generated UCC compiler checks, both unlicensed
native subsets (OpenMP on and off) and both licensed Ubuntu/GCC builds (CC max
order 3 and 4). That qualifies the stack on hosted Ubuntu for a push to `devel`;
fork PRs and required checks are still unqualified (see [B5](#b5-hosted-qualification-and-broader-ci-coverage)).

| Milestone | Commit, PR | What changed | Design and evidence |
| --- | --- | --- | --- |
| A4 checked tensor boundaries | `8986675c`, #193 | `std::expected` factories, checked access and view binding, storage validation at solver boundaries; shared dummy slots removed; the 12 unchecked hot accessors unchanged | [CC_TENSOR_VALIDATION.md](CC_TENSOR_VALIDATION.md) |
| B5 early unlicensed CI | `b9801b37`, #194 | Independent Python, generated-compiler and serial/OpenMP native jobs for fork PRs; a strict runner that rejects skips, expected failures and missing prerequisites | [CI.md](CI.md) |
| B4 build and resource isolation | `a16b3644`, #196 | Generated headers and mutable dependency trees per build; shared pinned source archives; build-runtime and executable-relative resource discovery; CMake ≥ 3.24 | [BUILD_ISOLATION.md](BUILD_ISOLATION.md) |
| B6 supported generator modes | `6c72f1e5`, #197 | Spatial RCC mandatory; recognized dressing and unadapted RCC rejected early; historical output only through an explicit reproduction API | [CC_GENERATOR_MODES.md](CC_GENERATOR_MODES.md) |
| B3 CMake contracts | `20dc3de5`, #198 | Twelve modules' source-list assertions replaced by evaluated File API boundaries, CTest bindings and eleven linked numerical oracles | [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) |
| A1 lookup ownership | `f45ff49f`, #199 | Eight lookup sources owned by two libraries; 459 compile actions → 8 | [BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md) |
| A1 external dependencies | `6b02b9e6`, #200 | Target usage requirements replace global `link_libraries`; ECP include consumers 92 → 42, D3/D4 92 → 4 | same |
| A1 basis | `b30039cb`, #201 | Three policy libraries; 306 → 18 | same |
| A1 integrals | `404a7a97`, #201 | Engines in four policies (MPI distinct), ECP in three, Rys roots one copy; 379 → 24 | same |
| A1 symmetry | `2ed5691c`, #202 | One policy-free library plus engine-dependent libraries in four policies; libmsym no longer read from a stale `src/external` copy; 76 → 24 | same |

A4 kept checks out of inner loops because out-of-line indexing had once cost a
13.5× rank-3 slowdown. Its remaining caller obligations are listed under
[A4](#a4-remaining-caller-obligations).

## Open findings

Each finding keeps its problem, how it was found, the solution, blast radius and
acceptance gates. Before implementing any of them, capture the affected compile
variants, numerical outputs, resource use and clean build costs.

### A1 Manual per-executable dependency graphs

**State.** Lookup, external dependencies, basis, integrals and symmetry are owned
and locally qualified, and the merged slices passed hosted CI. RI ERI is locally
qualified in #203 and its hosted PR run
([48347425092](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48347425092)) passed; it is not yet merged. Handwritten
production compilation has fallen from 1,715 to 552 configured actions for the same 118
files. The method, policies, contract checker and per-slice evidence are in
[BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md). **A1 is not
complete** until the workflow cycles are broken and the curated lists removed.

**Problem at the audit baseline.** Executables repeated handwritten source files,
include directories, definitions and dependencies, so a module gaining a
dependency forced edits to consumers that should not know its implementation.
Directory-wide `link_libraries` (OpenSSL, BLAS/LAPACK, `ecpint`, `dftd3`, `dftd4`)
pushed unrelated requirements into every executable. Cross-module cycles
(`scf` ↔ `post_hf`, `gradient` → `post_hf`, `freq` → `dft`/`post_hf`, `io` →
`dft`) force `planck-dft` to keep a curated `POSTHF_DFT_SRC` list to stay clear of
CASSCF and generated CC.

**How it was found.** Inspection of `CMakeLists.txt` (production and test
declarations, `POSTHF_DFT_SRC`, global links, repeated OpenMP setup) and
`#include` tracing through `src/scf/scf.cpp`, `src/gradient/gradient.cpp`,
`src/freq/analytic_hessian.cpp` and `src/io/io.cpp` (under `USING_Libxc`).

**Remaining work, in order.**

1. Merge #203: `post_hf/ri/ri_eri.cpp` (21 → 4 compiles in
   `planck_ri_eri_{serial,openmp,openmp_runtime,mpi}`, locally qualified). Why it has four libraries, and the object check that preprocessing
   alone could not replace, are in
   [BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md#modules).
2. Replace `POSTHF_DFT_SRC` and break the `scf`/`gradient`/`freq` ↔
   `post_hf`/`dft` cycles, as scoped in
   [POSTHF_DFT_BOUNDARY_SCOPE.md](POSTHF_DFT_BOUNDARY_SCOPE.md). `planck-dft` must
   not absorb `planck_cc_generated`, CC or CASSCF. The largest repeat counts are
   here: `src/dft` 172 compiles of 21 files, `src/post_hf/cc` 80 of 19. Its
   step 1, moving `solve_augmented_hessian` and `apply_orbital_rotation` out of
   `post_hf/casscf/` into `scf/`, is locally qualified on `a1/scf-solvers`
   (SOSCF/CASSCF logs bitwise identical, core suite at one and four threads): `planck-dft` goes from 38 `Correlation::CASSCF`
   symbols to 0 and `POSTHF_DFT_SRC` from 15 files to 11. Step 2a (#205)
   breaks the `scf` → `populations` and `gradient` ↔ `mp2` cycles, leaving
   `scf` ↔ `orbital_hessian`, which 2e breaks by moving the Fock builders out
   of `scf.cpp`; step 2b owns the AO→MO
   transforms in four policy libraries (12 compiles → 4). Both are locally
   qualified. Step 2c owns PCM and the gradient primitives (12 compiles → 6)
   and step 2d the io sources in one policy-free library (15 → 3); both are
   locally qualified.
3. Remove the remaining per-executable implementation lists and repeated
   include/OpenMP setup; add a test-target helper only where repetition warrants it.

**Constraints.** Objects may be shared only where compile settings agree:
`USE_MPI`, `USE_OPENMP` (against `planck_cc_generated`'s `_OPENMP`), `USING_Libxc`,
`PLANCK_WITH_DFTD3`/`DFTD4`, the `PLANCK_CC_*` options (including `PLANCK_CC_UCC`
being absent on `planck-dft`, `planck-udh-validation` and
`planck-ri-cphf-matrix`), and source properties. Directory lines are not clean
boundaries; the symbol graph decides. One object library injected into every test
is not a substitute: it forces unrelated dependencies into every executable.
Retain the imported targets, target-scoped requirements and B3's evaluated
contracts.

**Blast radius.** Every executable and test, generated CC integration, archive
ordering on Linux and macOS, MPI variants, serial engine coverage, incremental
rebuilds. Sharing incompatible objects can change behaviour or violate the
one-definition rule. Moving tests onto an OpenMP library removes `#ifndef
USE_OPENMP` serial coverage unless a `USE_OPENMP=OFF` build is tested.

**Acceptance gates.** Per slice, the gate set in
[BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md#gate-set): baseline
commands and hashes, accounted command comparison, full build, contracts, strict
Python, both unlicensed native subsets, CTests and core regressions at one and
four threads, generated CC rank-3/rank-4, and MPI. Report measured build
improvement; do not require every source to compile exactly once across
intentionally different variants. Still uncovered: hosted platforms other than
Ubuntu/GCC, a full molecular suite with `USE_OPENMP=OFF`, MPI beyond two
smoke cases, and `PLANCK_EIGEN_BLAS=OFF` beyond a compiled fixture.

### A2 Implicit calculation state lifetimes

**Problem.** [Calculator](../src/base/types.h) combines parsed options, molecule
and basis data, working matrices, geometry-dependent caches, convergence state
and results. Public mutation lets these fields describe different stages or
geometries at once, and a new cache must join a reset protocol that nothing
enforces.

**How it was found.** Inspection of `Calculator`, `Molecule`,
`prepare_current_geometry` in the [DFT driver](../src/dft/driver.cpp),
`run_scf_gradient` in [geomopt.cpp](../src/opt/geomopt.cpp), `Final Symmetry SCF`
in [hf_driver.cpp](../src/hf_driver.cpp) and RI invalidation in
[ri_eri.cpp](../src/post_hf/ri/ri_eri.cpp) shows live discrepancies:

- `geomopt.cpp` and `hf_driver.cpp` call `set_scf_mode_auto(working_nbasis())`;
  `Calculator::initialize()` and `prepare_current_geometry()` pass Cartesian
  `_shells.nbasis()`.
- `run_scf_gradient()` does not clear `_eri` or `_symm_skeleton_eri`, and
  `ri_invalidate_if_geometry_moved()` keys only on `_molecule._standard`, not on
  auxiliary basis, `ri_lindep`, spherical mode or orbital basis identity.
- `prepare_coordinates()` (`_is_bohr`) and `initialize()` (`_info._scf.is_init`)
  silently become no-ops when called again after mutation.
- `DFT::Driver::run` copies `Result::total_energy` into `_total_energy` only just
  before `dump_results_json()`, while the double-hybrid correction mutates both.

`MP2Result` already groups some outputs; that grouping is not redone here.

**Solution.** Explicit owners for configuration, geometry (with units and frame),
prepared geometry/basis state, iterative solver state and published results.
Centralize the transition to a new geometry or basis: reconcile
`set_scf_mode_auto()` sizing and keep `_eri`, `_symm_skeleton_eri`, SAO/group
operations and `Result`/`Calculator` totals consistent. Cache identities include
every dependency (basis, auxiliary basis, linear-dependence threshold, spherical
representation, kernel parameters, grid policy), through identities or revision
tokens whose mutation the owner controls; a counter that public fields bypass is
useless. Migrate one family at a time, starting with geometry-derived working
state and result invalidation; each temporary adapter needs a removal step.
Validate prior-density reuse on basis, spin, charge and frame, not dimensions.
Do not make deep copies of large tensors the default transition mechanism.

**Blast radius.** Input parsing, HF/DFT SCF, MP2, CC, active-space methods, RI,
symmetry, gradients, optimization, frequencies, restart and result serialization.
Risks: stale data, Direct/Conventional flips in spherical optimization, lost
restart guesses, density reuse across rotated frames, unintended copies, and
JSON/CLI reporting mismatched DFT/DH energies. This does not make process-global
runtime facilities thread-safe.

**Acceptance gates.** Extend
[working-state rebuild](../tests/working_state_rebuild.cpp) and
[RI invalidation](../tests/ri_cache_invalidation.cpp) tests to geometry, frame,
auxiliary and orbital basis, spherical mode and cache parameters. A failed or
displaced calculation must not publish stale results, and JSON must match
`Result` for DH and non-DH workflows. Preserve SCF limits, compatible density
reuse, checkpoint restarts, optimization and frequencies; measure memory and copy
costs on representative systems.

### A3 Workflow drivers own numerical services

**Problem.** Large drivers mix orchestration, algorithms and presentation. The DFT
driver holds SCF iteration, Davidson/response machinery, support validation,
geometry preparation, gradients, double-hybrid assembly, optimization, frequency
analysis and reporting, so reusing one service can mean linking most of the
driver.

**How it was found.** Responsibility tracing through
[driver.cpp](../src/dft/driver.cpp) and [driver.h](../src/dft/driver.h) shows
algorithm helpers exposed to other features while implemented in the driver.
[response_packing.h](../src/dft/response_packing.h) records that it exists only to
avoid the driver's transitive link dependencies. The HF driver and SCF need the
same review.

**Solution.** Extract services around stable inputs and outputs: prepared-system
construction, SCF solving, response operators and solvers, derivative assembly,
result publication. Decide which layer owns convergence decisions and post-SCF
corrections; workflow code sequences services and propagates failure; reporting
moves behind result interfaces. No generic execution framework before these
interfaces exist. Moving code and changing algorithms are separate changes.

**Blast radius.** DFT and HF execution order, DH and unrestricted workflows,
response properties, derivatives, restart, downstream headers and test linkage.
Risks: a correction applied twice or omitted at a displaced geometry, changed
convergence policy, reporting before state is restored. A split that keeps the
same dependency cycle is incomplete.

**Acceptance gates.** B3's behavioural tests first. One service per reviewable
change, its unit tests linked without the full driver where its dependencies
allow. Compare energies, gradients, optimization, frequencies, response and
failure paths; keep tolerances and result ordering.

### B1 Informal index layouts and spin representations

**Problem.** Plain Eigen matrices and strings carry scientifically distinct
meanings; equal dimensions do not imply equal occupied/virtual ordering or spin
convention. `CanonicalRHFCCReference` represents unrestricted data by filling
extra fields and leaving restricted ones unused.

**How it was found.** [response_packing.h](../src/dft/response_packing.h)
distinguishes virtual-major CPHF packing from occupied-major excitation packing;
[tensor_backend.h](../src/post_hf/cc/tensor_backend.h) documents mutually unused
restricted/unrestricted storage and string-tagged spin blocks. The conversion
helper is a safeguard, not a defect.

**Solution.** Lightweight validated types or views for excitation layout, orbital
partitions and spin blocks; explicit RCC/UCC variants where invariants differ;
conversion and validation at boundaries, contiguous storage inside. Units and
frames belong to A2's geometry contract.

**Blast radius.** CPHF, TDDFT, orbital Hessians, stability, SOSCF, CC references,
generated tensor adapters, restart projection. The main risk is a valid shape with
wrong semantics, which square fixtures hide. Serialized layouts need not change.

**Acceptance gates.** Unequal occupied/virtual dimensions and alpha/beta
populations; round-trip conversions and operators checked against independent
layouts; incompatible views rejected before contraction; generated-kernel storage
contracts kept until their adapters migrate.

### B2 Procedural capability checks scale poorly

**Problem.** Support depends on method, reference/spin, basis representation,
functional, RI, solvation and requested properties. Rules spread across parsing
and workflow validation make a new axis expensive and entry points inconsistent.

**How it was found.** The [DFT driver](../src/dft/driver.cpp) has separate
`validate_spherical_support`, `validate_vv10_support`, `validate_meta_gga_support`,
`validate_ri_jk_support` and `validate_workflow_support`. They are valuable
checks; their procedural composition hides the total contract.

**Solution.** Typed calculation requests with shared capability predicates or
tables returning structured rejection reasons. Numerical preconditions stay with
their algorithms. Express existing rules first; representability in a table must
not enable a combination.

**Blast radius.** Accepted inputs, diagnostics, rejection timing, dispatch and
every frontend. Too broad enables unsupported science; too narrow removes a
working calculation.

**Acceptance gates.** Inventory current supported/rejected combinations first;
table-driven positive and negative tests including cross-axis interactions;
numerical confirmation of each advertised capability, without running the whole
Cartesian product in CI.

### B3 Source-layout assertions substitute for behavioral contracts

**State.** The CMake portion is delivered (#198). Driver/workflow and other C++
source-policy assertions remain; they are the prerequisite for A3.

**Problem.** Literal callback names, ordering markers and file/function boundaries
stand in for executable workflow contracts: refactoring breaks a correct test,
while matching text does not prove that the right callback or correction runs or
that state is restored on failure.

**How it was found.** [test_dh_workflow_audit.py](../tests/test_dh_workflow_audit.py)
reads the DFT, frequency and geometry drivers for callback strings and orderings
(alongside behavioural tests worth keeping). UDH contract modules U1–U9 inspect C++
for driver non-enablement and oracle policy.
[test_ucc_eri_symmetry.py](../python/ccgen/tests/test_ucc_eri_symmetry.py)
inspects C++ and symbolic source; it never scraped CMake.

**Solution.** Expose workflow seams and exercise callback selection, correction
application, state restoration and failure propagation with controlled
evaluators (C4 provides the seam). Keep molecular checks for end-to-end
correctness; keep source-text assertions only for named genuine static policies.

**Blast radius.** Workflow tests, U1–U9 and DH O4/O5 source assertions, `ccgen`
symmetry parity checks, and interfaces exposed for testing. The main risk is
deleting an implicit requirement before its replacement exists.

**Acceptance gates.** Map each removed assertion to a requirement and replacement
test. Disposable mutations (misrouted callback, omitted correction, skipped
restoration) must fail, and are removed before commit. Renaming, reformatting and
file extraction must not break the new tests.

### B5 Hosted qualification and broader CI coverage

**State.** Early jobs and the strict runner are delivered (#194). Hosted Ubuntu
is qualified for a push to `devel`: run
[48341943202](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48341943202) (`4e328744`, 2026-12-09) passed the
Python, generated-compiler, both unlicensed native and both licensed build jobs,
and same-repository PRs (#203,
[48347425092](https://github.com/HemanthHaridas/planck-refactored/actions/runs/48347425092)) run the same set. `devel` has **no branch
protection** (GitHub API 404 on 2026-12-10), so no check is required to merge.

**Problem.** Fork PR execution without secrets is still unexercised, and nothing
enforces the checks before a merge. The matrix covers no alternate platform or
MPI; `callgraph.yml` is disabled.

**Solution and gates.**

- Qualify an unlicensed fork PR: early jobs run without secrets, licensed gates
  run only in authorized contexts.
- Protect `devel` and require the early jobs and both licensed builds. A stacked
  PR with no reported checks never counted as passed.
- Add alternate compiler/platform and MPI configurations according to support
  commitments; decide which slow suites run periodically or manually.
- Keep `USE_OPENMP=OFF` validation alongside threaded configurations through A1.

**Blast radius.** Workflow triggers and matrices, dependencies, branch protection,
fork feedback, CI cost. Do not count skips as coverage.

### B7 Provisioning and numerical startup are intertwined

**Problem.** Startup couples license validation, cache freshness, HTTP retrieval,
decryption, dynamic loading and process-global symbol publication (`g_boys_*`).
`curl` runs through `popen` without deadlines, a 7-day cache TTL sends offline
runs with older blobs to the network, and serial and MPI entry points set up the
environment differently.

**How it was found.** [orchestrator.cpp](../src/lookup/loader/orchestrator.cpp)
loads into global pointers and sets `kBoysCacheMaxAge = 7 days`;
[cache.cpp](../src/lookup/loader/cache.cpp) treats older entries as a hard miss;
[fetch.cpp](../src/lookup/loader/fetch.cpp) passes no `--connect-timeout` or
`--max-time`; [driver.cpp](../src/driver.cpp) and
[dft/main.cpp](../src/dft/main.cpp) call `reexec_without_malloc_large_cache(argv)`
and [mpi/main.cpp](../src/mpi/main.cpp) does not.

**Solution.** Separate provision/validate/acquire from activation and use. A
documented preprovisioned/offline contract that keeps full Ed25519 verification
and AES-256-GCM integrity checks but does not fail on wall-clock cache age.
Explicit deadlines and bounded retries. Explicit initialization ownership,
allocator/environment hooks and concurrency rules across serial and MPI. Test
seams for transport, clock and activation that production cannot reach by
accident.

**Blast radius.** Startup, licensed integrals, cache expiry on offline HPC jobs,
packaging, MPI startup and broadcast. Risks: inconsistent rank initialization,
stale or unverified artifacts, duplicate downloads, unintended license-policy
change.

**Acceptance gates.** Preprovisioned startup (including blobs older than 7 days
offline), unavailable network, deadline expiry, corrupt cache, failed
decryption, missing symbols, repeated initialization; authorization stays
mandatory; MPI initialization, broadcast and handle ownership confirmed.
Network-independent tests are not validation of the licensing service.

### B8 Regression automation depends on presentation text

**Problem.** Most regression checks parse human-readable logs, and the JSON output
omits key fields and can be invalid on non-finite values.

**How it was found.** [run_regressions.py](../tests/run_regressions.py) holds a
large `METRIC_PATTERNS` table; `tests/regression_cases.json` had 432 `checks`
against 22 `json_checks` at the audit baseline.
[results_json.h](../src/io/results_json.h), consumed by
[python/planck.py](../python/planck.py), formats doubles with
`std::format("{:.17g}", v)` (bare `nan`/`inf` break `json.loads`) and omits
convergence status, method/reference/units metadata, and TDDFT roots, CASSCF
roots, FCIQMC uncertainties, BSSE components and CC density/dipole results.

**Solution.** A versioned schema with units, method/reference identity, explicit
convergence and failure semantics, optional-result availability and a
non-finite policy. Extend it only with results the calculation owns and
validates, keeping `planck.py` and `results_json.h` in step. Migrate `checks` to
`json_checks` incrementally, keeping log assertions for presentation and
diagnostics. Checkpoint format evolution stays separate.

**Blast radius.** JSON consumers, `planck.py`, regression manifests, analysis
scripts, results from failed runs. Risks: absent values read as zeros, non-finite
values breaking parsing, unit changes silently altering comparisons.

**Acceptance gates.** Schema compatibility, round-trip precision, optional
fields, convergence/failure semantics, the non-finite policy. During migration,
compare JSON-derived and log-derived metrics on representative cases; a log
formatting change must not break a migrated check.

### A4 Remaining caller obligations

Public tensor fields can still be mutated after validation, and callers must keep
owners alive while views are borrowed. Invalid unchecked access remains undefined
behaviour in Release. Writer encapsulation and lifetime-aware views are follow-up
work ([CC_TENSOR_VALIDATION.md](CC_TENSOR_VALIDATION.md)).

## Designs to preserve

These already solve a problem; the risk is losing them during the work above.

| Design | Where | What it solves | Preserve by |
| --- | --- | --- | --- |
| **C1** backend-neutral symbolic compiler | [tensor_ir.py](../python/ccgen/tensor_ir.py), [generator regressions](../python/ccgen/tests/test_regressions.py) | Algebra, optimization and emission in separate representations, with exact rational coefficients; Wick and diagram routes cross-checked | Keep the IR boundary and independent derivations; validate each optimization enabled and disabled; keep coefficient/sign and cross-engine checks and production-kernel regressions at supported ranks |
| **C2** independent numerical oracles | [fock_accumulate.cpp](../tests/fock_accumulate.cpp), [eri_derivative_kernels.cpp](../tests/eri_derivative_kernels.cpp), RI equivalence/invalidation, FD and molecular references | Optimized code cannot agree with a test that repeats its mistake | Keep slow reference paths, tolerances and provenance; do not share helpers with an oracle; reference updates need a scientific reason independent of the refactor |
| **C3** reusable integral contraction primitives | [fock_accumulate.h](../src/integrals/fock_accumulate.h), [fused_fock.h](../src/integrals/fused_fock.h) | Common ERI-orbit accumulation across engines via templated evaluation | Keep engine evaluation separate from contraction semantics; benchmark hot-loop changes separately from target extraction; keep cross-engine and thread-count checks |
| **C4** displaced-geometry evaluators | `DisplacementRunner`/`DisplacedResult` in [hessian.h](../src/freq/hessian.h), `GradientRunner` in [geomopt.h](../src/opt/geomopt.h) | Optimization and frequencies consume a method without owning it | Make geometry identity, convergence, units and property availability explicit (A2); use as B3 and A3 seams; callbacks include full method corrections |
| **C5** prepared state apart from policy and per-iteration results | [ResolvedGridSpec](../src/dft/base/grid.h), [PCMState/PCMResult](../src/solvation/pcm.h) | Different lifetimes for choices, geometry preparation and density-dependent outputs | Use as A2's pattern; the grid fingerprint describes policy and is not a full geometry cache key; keep grid and PCM FD tests |
| **C6** explicit parallel ownership | [mpi_env.h](../src/base/mpi_env.h), fixed partitions in [fciqmc.h](../src/post_hf/ci/fciqmc.h) | No duplicate or missing contributions; reproducibility independent of thread count | Never mix serial and MPI inline definitions in one executable (A1's MPI-distinct libraries); moving MPI out of headers is a separate behaviour-sensitive step; keep thread/rank and fixed-seed FCIQMC checks. Not a claim of universal bitwise equality |

## Policy for every change

1. Name the finding and the exact behaviour or interface changed, and the source,
   build, deployment and numerical consumers affected.
2. Run the smallest meaningful checks first, then the gates its blast radius
   requires; record commands, configuration and results.
3. Compare against the baseline without relaxing tolerances or replacing
   references. Keep documented bitwise contracts.
4. Record any compatibility change and its migration path.
5. Remove the obsolete list, policy or adapter once its replacement is proven;
   keeping both is not completion.
6. Keep each change revertible by an ordinary revert. Never roll back by
   re-enabling known-defective generator output or disabling scientific checks;
   handle checkpoint and schema compatibility with explicit readers.

Select coverage from the existing manifest as the change requires: restricted and
unrestricted HF/DFT, Cartesian and spherical; direct and RI; geometry/basis
changes and restart; energies, gradients, optimization, frequency/IR/Raman and
response; DH sequencing and capability rejection; hand-written and generated CC,
RCC/UCC, rank 3 and 4; D3/D4 on and off; serial, OpenMP and MPI; PCM and
fixed-seed FCIQMC when shared state or parallel mechanisms change.

Public inputs, successful results, checkpoint compatibility and executable names
stay stable. The documented exceptions so far: invalid checked tensor operations
now fail explicitly, defective generator modes left the supported surface, and
structured output may gain additive metadata.

## Decisions

**Resolved.**

- **B3:** evaluated target and CTest boundaries plus linked oracles replace
  positive source lists; the early gate checks configured structure, the full gate
  built bindings.
- **B6:** spatial RCC mandatory, UCC opt-in, dressing undressed or derived; legacy
  caches migrate, defective values fail early, historical output only through the
  named reproduction API.
- **B4:** immutable source archives shared, extraction and compilation private per
  build; build-tree licenses and caches in a configured runtime directory,
  installed resources executable-relative. Boys cache-age policy unchanged.
- **A4:** factories and checked access return `std::expected`; constructors and
  vector accessors throw; hot accessors unchanged and `noexcept`.
- **B5:** serial/OpenMP native subsets, Python and compiler checks on ordinary PRs
  to `devel`; rank-4 compilation and PySCF checks manual opt-in.
- **A1:** one library per module per compile policy that its consumers actually
  use, MPI distinct only where `USE_MPI` changes the module or its dependencies;
  ownership enforced by the File API contract
  ([BUILD_SHARED_OBJECTS_SCOPE.md](BUILD_SHARED_OBJECTS_SCOPE.md)).

**Open.**

- Static-library boundaries and cycle breaking across `scf`, `gradient`, `freq`,
  `io`, `post_hf` and `dft` ([POSTHF_DFT_BOUNDARY_SCOPE.md](POSTHF_DFT_BOUNDARY_SCOPE.md)).
- Pinning `CMAKE_OSX_ARCHITECTURES`, or accepting that CMake 4.2's `-arch arm64`
  follows the configure environment and forces full rebuilds when it changes.
- The configuration, geometry, working-state and result types: ownership of large
  matrices, `set_scf_mode_auto()` sizing, full cache keys, frame-compatible
  density reuse.
- Which compiler/platform and MPI configurations run continuously versus
  periodically, and which slow suites justify their CI cost.
- Offline Boys cache-age handling within the authorization constraints (B7).
- Result schema versioning, the non-finite policy, and the `checks` →
  `json_checks` migration.

## Ruled out and out of scope

- **One universal core library or one object library for all tests**: forces every
  dependency into every executable and merges incompatible variants.
- **One library per directory**: directory lines are not cycle-free boundaries,
  and a broad `post_hf` archive would propagate `planck_cc_generated`.
- **Compiling every source exactly once**: serial-loop and MPI variants must stay
  distinct.
- **The 2026-11-07 build measurements as a baseline** (930 jobs, 860 for 82
  production files, a 930 → 250 estimate): they motivated A1 but are not
  acceptance evidence.
- Changing equations, convergence thresholds, default grids or physical models as
  part of a structural change; replacing Eigen, rewriting engines or adding a
  plugin framework without a demonstrated need; changing licensing policy;
  claiming performance before measuring it, or numerical equivalence because
  compilation succeeds.
- A smaller driver file, a renamed aggregate or green compilation alone does not
  resolve an architectural finding. The remediation is complete when each finding
  has its acceptance evidence, the new boundaries own their invariants, and
  obsolete parallel paths are gone.

## Original audit evidence

Observations of `a37ad27a`, not of the current branch:

| Observation | Evidence |
| --- | --- |
| `CMakeLists.txt`: 4,011 lines, 90 `add_executable`, 6 `add_library`, 85 link declarations | Includes conditional targets (`BUILD_MPI`, `BUILD_TOOLS`, `BUILD_TESTING`); global `link_libraries` applied OpenSSL, BLAS/LAPACK, `ecpint`, `dftd3`, `dftd4` directory-wide |
| Handwritten source lists recur across executables | `planck_cc_generated` already existed; `planck-dft` used the curated `POSTHF_DFT_SRC` |
| `Calculator` combines configuration, caches and outputs | `src/base/types.h` was 1,714 lines; callers `prepare_current_geometry`, `run_scf_gradient`, `ri_invalidate_if_geometry_moved` |
| The DFT driver is 6,099 lines | Responsibilities and exposed helpers inspected; size alone is not the criterion |
| Checked tensor paths assert and fall back or hit Release UB | `src/post_hf/cc/common.cpp` constructors and vector accessors reset or returned shared dummy slots; inline `noexcept` `operator()` in `common.h` had no `NDEBUG` fallback; `-UNDEBUG` on tests hid Release behaviour |
| CI: Ubuntu/GCC, CC max order 3 and 4 | `.github/workflows/cmake-multi-platform.yml`; fork PRs skipped the build; `run_regressions.py` read `CMakeCache.txt` flags |

The audit was static: it did not rerun suites, benchmark an architecture, or show
that a valid calculation gave a wrong answer. Starting points for a follow-up
audit:

```sh
git rev-parse HEAD
git status --short
git ls-files src python tests docs .github
wc -l CMakeLists.txt src/dft/driver.cpp src/base/types.h
git grep -n -E 'add_executable\(|add_library\(|link_libraries\(' CMakeLists.txt
git grep -n -E 'configure_file|PREFIX|ExternalProject' CMakeLists.txt
git grep -n -E 'NDEBUG|UNDEBUG' CMakeLists.txt
git grep -n -E 'unittest|pytest|ccgen/tests' CMakeLists.txt .github/workflows
git grep -n 'read_text' tests/*.py python/ccgen/tests/*.py
```

Measure build costs from a clean configured build's active compile commands; old
`DependInfo.cmake` directories survive target removal and are not a current
inventory.
