# Planck infrastructure and design remediation scope

Scope date: 2026-12-05. Source baseline: `a37ad27a`.
Progress reviewed: 2026-12-05, through the B3 CMake-contract milestone and local qualification described below.

Planck's largest architectural liabilities are the manually maintained build
dependency graph, calculation state whose validity depends on caller discipline,
and workflow drivers that own too many algorithms. The numerical implementation
also contains useful boundaries worth preserving: contraction primitives,
independent reference calculations, a backend-neutral generator IR, and explicit
interfaces for displaced-geometry evaluation.

This scope converts the repository-wide architecture audit into bounded work.
Every finding records the problem, how it was found, the proposed solution, the
blast radius, and the evidence required to accept the change. The three buckets
are:

- **A — Unmaintainable:** structural liabilities that require replacement or
  explicit containment as development continues. This does not mean every
  current calculation is broken.
- **B — Difficult to extend:** designs that work today but multiply the cost or
  risk of adding capabilities.
- **C — Good:** existing designs to preserve and use as patterns during the
  remediation. For these entries, “problem” describes the problem already solved
  and the risk of losing that property.

This document marks completed milestones alongside the remaining scope.
[Open Work](../vault/Status/Open%20Work.md) and
[Completion](../vault/Status/Completion.md) remain the canonical status records.
“Complete” below means the named implementation milestone and its recorded local
checks are complete; it does not assert merge status or hosted CI success.
Completed designs have separate architecture answers linked from their sections.

## Completed milestones and remaining work

- [x] **A4 — Checked tensor boundaries:** implemented in `8986675c`
  ([PR #193](https://github.com/HemanthHaridas/planck-refactored/pull/193)).
  Release failure checks, five focused CTests, nine molecular cases, and selected
  rank-3/rank-4 timing comparisons passed. Public storage mutation and borrowed
  pointer lifetimes still require caller discipline; see [the contract](CC_TENSOR_VALIDATION.md).
- [x] **B5 — Early unlicensed CI implementation:** implemented in `b9801b37`
  ([PR #194](https://github.com/HemanthHaridas/planck-refactored/pull/194), stacked
  on #193). Python, generator-compiler, and serial/OpenMP native subsets passed
  locally; see [coverage and evidence](CI.md).
- [ ] **B5 — Hosted qualification and broader coverage:** verify Ubuntu and fork
  runs, required-check settings, and the retained licensed gate; add alternate
  compiler/platform and MPI coverage according to support commitments.
- [x] **B4 — Build isolation and resource discovery:** implemented and locally
  qualified. Both 13-test native gates, offline dependencies,
  licensed regressions, and full installation/relocation passed; see
  [BUILD_ISOLATION.md](BUILD_ISOLATION.md).
- [x] **B6 — Supported generator configurations:** normal build/API/CLI paths reject
  defective modes; historical tests use an explicit reproduction API. Cache and
  regression migrations passed, with unchanged supported generated output; see
  [CC_GENERATOR_MODES.md](CC_GENERATOR_MODES.md).
- [x] **B3 — CMake-contract milestone before A1:** replaced twelve modules'
  CMake-text assertions with evaluated target boundaries, executable bindings,
  and existing linked numerical oracles; see [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md).
- [ ] **Next implementation milestone — A1:** consolidate target dependency
  ownership incrementally, preserving each compile variant.
- [ ] **Remaining remediation:** A1–A3, B1–B2, the driver/source-policy portion of B3,
  and B7–B8 remain open. C1–C6 are
  preservation requirements throughout the work, rather than completed refactors.

## Architecture objectives and boundaries

The governing objectives are maintainability, explicit ownership, testability,
correct failure behavior, reproducibility, and extensibility. **Preserving the
source code's teaching value is not a constraint.** The code has grown beyond
the point where a flat, directly traceable structure justifies unclear ownership
or implicit state transitions. Necessary abstractions, encapsulation, and module
boundaries should be introduced when they enforce a useful contract.

The teaching rationale in the earlier
[Calculator architecture note](CALCULATOR_REFACTOR_SCOPE.md) is superseded for
this remediation. Its observations about shared state lifetimes remain useful.
Broad input, working-state, and result boundaries are eligible changes; they
should be sequenced by dependency and validated behavior, not ruled out to
preserve the old aggregate's shape.

The existing [shared-build scope](BUILD_SHARED_OBJECTS_SCOPE.md) remains useful
for compile-definition differences and static-library tradeoffs. Its historical
target counts and timings are dated measurements, not current baselines. This
scope does not assume that one library per directory is the right end state:
actual dependency cycles and compile variants must determine the initial target
boundaries.

### In scope

- Build dependency ownership, configuration isolation, and CI feedback.
- Calculation configuration, geometry, caches, working state, and result lifetimes.
- Driver decomposition and interfaces between scientific modules.
- Tensor validation, index layouts, spin representations, and capability checks.
- Generator configuration, behavioral tests, structured results, and provisioning.
- Preservation of numerical oracles and reproducibility mechanisms.

### Outside this scope

- Changing scientific equations, convergence thresholds, default grids, or
  supported physical models as part of a structural change.
- Replacing Eigen, rewriting integral engines, or introducing a general plugin
  framework without a demonstrated requirement.
- Changing licensing or authorization policy.
- Claiming performance improvements before measuring them, or claiming numerical
  equivalence solely because compilation succeeds.

Public inputs, successful calculation results, checkpoint compatibility, and
supported executable names should remain stable during structural migrations.
Exceptions require a documented migration: invalid checked tensor operations now
report explicit failures, historical defective generator modes will leave the supported
configuration surface, and structured output may gain additive schema metadata.

## How the audit was performed

The audit inspected tracked source layout, CMake declarations, the GitHub Actions
workflow, public and internal headers, representative implementations, test
registration, and existing architecture scopes. It traced geometry preparation,
response packing, tensor error paths, generated-kernel configuration, runtime
library loading, and result consumption across module boundaries.

Concrete baseline observations include:

| Observation | Evidence and interpretation |
| --- | --- |
| `CMakeLists.txt` has 4,011 lines, 90 `add_executable`, 6 `add_library`, and 85 `link_libraries`/`target_link_libraries` declarations | Counted in the tracked baseline. Declarations include conditional targets (`BUILD_MPI`, `BUILD_TOOLS`, `BUILD_TESTING`); global `link_libraries` applies `OpenSSL::Crypto`, BLAS/LAPACK, `ecpint`, `dftd3`, and `dftd4` directory-wide. |
| Handwritten source lists recur across executables | Inspected production and test target definitions. Generated CC code already has `planck_cc_generated`, and `planck-dft` uses a curated `POSTHF_DFT_SRC` subset to avoid pulling full CASSCF/CC sources. |
| `Calculator` combines configuration, caches, and outputs | Inspected `src/base/types.h` (1,714 lines) and geometry-preparation callers (`prepare_current_geometry`, `run_scf_gradient`, `ri_invalidate_if_geometry_moved`). `MP2Result` already groups some outputs. |
| The DFT driver is 6,099 lines | Inspected `src/dft/driver.cpp` responsibilities and exposed helpers. Size alone is not the classification criterion. |
| Checked tensor paths assert and fall back or hit Release UB | Out-of-line constructors and vector accessors in `src/post_hf/cc/common.cpp` assert and reset/return shared dummy slots; inlined `noexcept` hot-path `operator()` in `src/post_hf/cc/common.h` has no fallback under `NDEBUG`. |
| Main CI runs Ubuntu/GCC with CC maximum orders 3 and 4 | Inspected `.github/workflows/cmake-multi-platform.yml` (`cc_maxorder: [3, 4]`), plus `callgraph.yml` and `main.yml`. Fork PRs skip the build job; `tests/run_regressions.py` relies on `CMakeCache.txt` `BOOL` flags. |

The original audit was static. It did not rerun the numerical suites, benchmark a new
architecture, or establish that a currently valid calculation yields an incorrect
answer. In particular, A4 identifies behavior on invalid tensor inputs; its
Release-mode regression test on checked interfaces was a required implementation
gate and has since passed. Subsequent A4/B5 validation is recorded separately below;
the baseline observations above are not a description of every current code path.

Reproducible starting points for a follow-up audit are:

```sh
git rev-parse HEAD
git status --short
git ls-files src python tests docs .github
wc -l CMakeLists.txt src/dft/driver.cpp src/base/types.h
git grep -n -E 'add_executable\(|add_library\(|link_libraries\(' CMakeLists.txt
git grep -n -E 'configure_file|PREFIX|ExternalProject' CMakeLists.txt
git grep -n -E 'tensor_error_slot|assert\(false' src/post_hf/cc/common.cpp
git grep -n -E 'NDEBUG|UNDEBUG' CMakeLists.txt
git grep -n -E 'unittest|pytest|ccgen/tests' CMakeLists.txt .github/workflows
git grep -n 'read_text' tests/*.py python/ccgen/tests/*.py
```

For build-cost measurements, use a clean configured build and its active compile
commands. Old `DependInfo.cmake` directories can survive target removal and must
not be treated as a reliable current build inventory.

## Scope register

Priority expresses remediation order, not a claim of an observed incident.
“Immediate” applies to the invalid-input failure contract; “foundation” work
reduces the cost and risk of later changes. Blast radius includes indirect
behavioral effects, not just the number of files edited.

| ID | Bucket | Work | Status | Priority | Change blast radius |
| --- | --- | --- | --- | --- | --- |
| A1 | Unmaintainable | Build dependency ownership | Open | Foundation (B3 CMake gate complete) | Repository-wide builds and linking |
| A2 | Unmaintainable | Calculation state ownership | Open | Foundation, staged | All calculation workflows |
| A3 | Unmaintainable | Driver responsibility boundaries | Open | After initial A1/A2 and B3 boundaries | HF/DFT workflows and module consumers |
| A4 | Unmaintainable | Tensor validation failure behavior | Checked-boundary milestone complete; local gates passed | Immediate milestone delivered | Checked/unchecked CC tensor construction and access |
| B1 | Difficult to extend | Explicit tensor and spin conventions | Open | With affected module extraction | CC and response interfaces |
| B2 | Difficult to extend | Capability representation | Open | After initial driver extraction | Input acceptance and method dispatch |
| B3 | Difficult to extend | Behavioral workflow tests | Partial; CMake milestone complete locally | Driver tests before A3 remain open | Test contracts and refactor confidence |
| B4 | Difficult to extend | Isolated build artifacts | Complete; local gates passed | Early, separate from A1 | Configure, packaging, dependency builds |
| B5 | Difficult to extend | CI coverage and feedback order | Partial: early jobs complete locally; hosted qualification and broader coverage open | Early, staged | Contributor and release feedback |
| B6 | Difficult to extend | Historical generator configurations | Complete; local gates passed | Early milestone delivered | Generator API, CLI, CMake, tests |
| B7 | Difficult to extend | Runtime provisioning boundary | Open | Separate deployment work | Startup, cache, offline and MPI use |
| B8 | Difficult to extend | Structured result contract | Open | Incremental | Frontend, regression tooling, consumers |
| C1–C6 | Good | Preserve proven boundaries | Ongoing preservation | Throughout | Validation constraints on other work |

## A — Unmaintainable

### A1 Manual per-executable dependency graphs

**Problem.** Executables repeat the handwritten source files, include directories,
compile definitions, and dependencies needed by scientific modules. A module
gaining a dependency requires updates to consumers that should not need to know
its implementation. Directory-wide `link_libraries` calls (`OpenSSL::Crypto`,
`BLAS::BLAS`/`LAPACK::LAPACK`, `ecpint`, `dftd3`, `dftd4`) push unrelated link
requirements into all 90 executables, while cross-module include cycles (`scf` ↔
`post_hf`, `gradient` → `post_hf`, `freq` → `dft`/`post_hf`, `io` → `dft`)
force targets like `planck-dft` to maintain a fragile curated source list
(`POSTHF_DFT_SRC`) just to stay decoupled from full CASSCF and generated CC.
Repeated compilation increases feedback cost.

**How it was found.** Inspection of [CMakeLists.txt](../CMakeLists.txt), especially
the production executable declarations, test declarations, `POSTHF_DFT_SRC`,
directory-wide `link_libraries`, and repeated OpenMP setup, shows dependency
ownership spread throughout the file. Cross-module `#include` tracing confirms
bidirectional coupling across `src/scf/scf.cpp`, `src/gradient/gradient.cpp`,
`src/freq/analytic_hessian.cpp`, and `src/io/io.cpp` (under `USING_Libxc`).
The earlier [build investigation](BUILD_SHARED_OBJECTS_SCOPE.md) also records
repeated compiles, missing-source link failures, and ~16 test executables that
compile integral engines without `USE_OPENMP`. The recent D4 dependency-order
fix at the audit baseline illustrates why transitive static library dependencies
must be represented explicitly; that fix itself is already present and should be
retained.

**Solution.** Inventory active targets and their compile requirements, then put
handwritten implementation sources behind reusable static-library targets.
Start from the actual cycle-free boundaries rather than assuming directory lines
are clean: separate or break the `scf`/`gradient`/`freq` ↔ `post_hf`/`dft` cycles
(or isolate the shared `POSTHF_DFT_SRC` subset explicitly so `planck-dft` does
not unexpectedly absorb `planck_cc_generated` and CASSCF). Replace global
`link_libraries` with imported targets and target-scoped dependencies. Add a
small helper for genuinely repeated test-target setup. The B3 CMake-contract milestone now permits deleting per-executable source
lists; preserve its evaluated boundary checks and numerical oracle gates.

Objects may be shared only when their compile settings agree. Explicitly account
for `USE_MPI`, `USE_OPENMP` (versus `planck_cc_generated`'s `_OPENMP`),
`USING_Libxc`, `PLANCK_WITH_DFTD3`/`PLANCK_WITH_DFTD4`, the `PLANCK_CC_*`
options (including `PLANCK_CC_UCC` omission on `planck-dft`,
`planck-udh-validation`, and `planck-ri-cphf-matrix`), and source properties.
One object library injected into every test is not an adequate substitute: it
can force unrelated dependencies into every executable.

**Blast radius.** Every executable and test target, CMake-scraping contract tests,
generated CC integration, third-party archive ordering, Linux and macOS linking,
MPI variants, serial engine compile coverage, and incremental rebuild behavior.
Accidentally sharing incompatible objects can change runtime behavior or violate
the one-definition rule. Consolidating tests onto an OpenMP-compiled library
removes `#ifndef USE_OPENMP` serial engine coverage unless a `-DUSE_OPENMP=OFF`
build configuration is explicitly tested.

**Acceptance gates.** Record a clean baseline of compile commands, definitions,
target inventory, build time, peak resource use, and source compile multiplicity.
Update or replace CMake-scraping UDH contract tests before removing their targets'
handwritten lists. Build every enabled target after migration. Run affected
CTests and core regressions with `OMP_NUM_THREADS=1` and multi-thread settings,
plus a `-DUSE_OPENMP=OFF` build to preserve serial code-path validation. Validate
D3/D4 enabled and disabled configurations and available MPI variants. Preserve
generated CC rank-3/rank-4 coverage. Report measured build improvement; do not
require every source to compile exactly once across intentionally different variants.

### A2 Implicit calculation state lifetimes

**Problem.** [Calculator](../src/base/types.h) combines parsed options, molecule
and basis data, working matrices, geometry-dependent caches, convergence state,
and results. Public mutation allows these fields to describe different stages or
different geometries simultaneously. A new cache or workflow must participate in
a reset protocol that the type system and ownership structure do not enforce.

**How it was found.** Inspection of `Calculator`, `Molecule`,
`prepare_current_geometry` in the [DFT driver](../src/dft/driver.cpp),
`run_scf_gradient` in [geomopt.cpp](../src/opt/geomopt.cpp),
`Final Symmetry SCF` in [hf_driver.cpp](../src/hf_driver.cpp), and RI cache
invalidation in [ri_eri.cpp](../src/post_hf/ri/ri_eri.cpp) reveals live
state-sync discrepancies:
- `geomopt.cpp` and `hf_driver.cpp` call `set_scf_mode_auto(working_nbasis())`,
  whereas `Calculator::initialize()` and `prepare_current_geometry()` pass
  Cartesian `_shells.nbasis()`.
- `run_scf_gradient()` does not clear `_eri` or `_symm_skeleton_eri`, and
  `ri_invalidate_if_geometry_moved()` keys solely on `_molecule._standard`
  equality without checking auxiliary basis name/path, `ri_lindep`, spherical
  mode, or orbital basis identity.
- `Calculator::prepare_coordinates()` (`_is_bohr`) and `Calculator::initialize()`
  (`_info._scf.is_init`) silently become no-ops if invoked again after mutation.
- `DFT::Driver::run` copies `Result::total_energy` back into
  `calculator._total_energy` only right before `dump_results_json()`, while
  double-hybrid correction mutates both.

The existing [Calculator note](CALCULATOR_REFACTOR_SCOPE.md) independently
identifies the shared geometry/basis lifetime. `MP2Result` already groups some
outputs; this scope does not propose redoing that completed grouping.

**Solution.** Define explicit ownership boundaries for calculation configuration,
geometry with stated units/frame, prepared geometry/basis state, iterative solver
state, and published results. Centralize the transition to a new geometry or
basis, reconciling `set_scf_mode_auto()` sizing and ensuring `_eri`,
`_symm_skeleton_eri`, SAO/group operations, and `Result`/`Calculator` totals stay
consistent. Cache identities must include all relevant dependencies: geometry
alone is insufficient for caches affected by basis, auxiliary basis, linear
dependence threshold, spherical representation, kernel parameters, or grid
policy. Use dependency identities or revision tokens with mutation controlled by
the owner; a revision counter is ineffective if callers can bypass it through
public fields.

Migrate one coherent family at a time. Begin with geometry-derived working state
and result invalidation, then move configuration and solver/result interfaces to
their intended owners. Temporary adapters can keep consumers compiling, but each
adapter needs a defined removal step. Keep prior-density reuse explicit and
validate compatibility (basis, spin, charge, and frame/alignment transform, not
matrix dimensions alone) before reuse. Do not make deep copies of all large
tensors the default mechanism for safe state transitions.

**Blast radius.** Input parsing, HF/DFT SCF, MP2, CC, active-space methods, RI,
symmetry, gradients, optimization, frequencies, restart, and result serialization.
The principal risks are stale data, unintended auto-mode Direct/Conventional flips
in spherical optimization, loss of valid restart guesses, density reuse across
rotated coordinate frames, unintended matrix copies, and JSON/CLI output
reporting mismatched DFT/DH energies. Independent calculation objects become
easier to support, but this work alone does not make process-global runtime
facilities thread-safe.

**Acceptance gates.** Extend [working-state rebuild tests](../tests/working_state_rebuild.cpp)
and [RI invalidation tests](../tests/ri_cache_invalidation.cpp) to cover changes of
geometry, frame/orientation, auxiliary/orbital basis, spherical/Cartesian mode,
and relevant cache parameters. Check that a failed or displaced calculation
cannot publish stale results and that JSON output matches `Result` across DH and
non-DH workflows. Verify preservation of explicit SCF limits, compatible density
reuse, checkpoint restarts, optimization and frequency behavior. Measure
memory/copy costs on representative systems.

### A3 Workflow drivers own numerical services

**Problem.** Large drivers combine orchestration with algorithms and presentation.
The DFT driver contains SCF iteration, Davidson/response machinery, support
validation, geometry preparation, gradients, double-hybrid assembly, optimization,
frequency analysis, and reporting. Reusing one service can require linking most
of the driver and its dependencies.

**How it was found.** Responsibility tracing through
[driver.cpp](../src/dft/driver.cpp) and [driver.h](../src/dft/driver.h) shows
algorithm helpers exposed for other features and verification while remaining
implemented in the driver. The explanation in
[response_packing.h](../src/dft/response_packing.h) explicitly records the need
for a small utility to avoid the driver's transitive link dependencies. The HF
driver and SCF implementation should be reviewed with the same criterion.

**Solution.** Extract services around stable inputs and outputs: prepared-system
construction, SCF solving, response operators/solvers, derivative assembly, and
result publication. Define which layer owns convergence decisions and post-SCF
corrections. Keep workflow code responsible for sequencing these services and
propagating failure. Move formatting/reporting behind result interfaces.
Do not introduce a generic execution framework before these concrete interfaces
exist. Functionality moves and algorithm changes must be separate changes.

**Blast radius.** DFT and HF execution order, DH and unrestricted workflows,
response properties, analytic/numerical derivatives, restart, downstream headers,
and test linkage. Risks include applying a correction twice, omitting it on a
displaced geometry, changing convergence policy, or reporting before state is
restored. A source split that leaves the same dependency cycle is incomplete.

**Acceptance gates.** Start with executable behavioral tests from B3. Extract one
service per reviewable change; link its unit tests without the full driver where
its actual dependencies permit. Compare representative energy, gradient,
optimization, frequency, response, and failure paths. Preserve existing numerical
tolerances and result ordering unless a separately justified change requires it.

### A4 Checked tensor boundaries — completed milestone

**Status.** Implemented in `8986675c`; local acceptance checks passed on
2026-12-05. [CC tensor validation](CC_TENSOR_VALIDATION.md) describes the current
API, integration boundaries, measurements, and remaining caller obligations.

**Problem at the audit baseline.** Constructors and vector indexers in
[common.cpp](../src/post_hf/cc/common.cpp) asserted and returned empty tensors or
shared dummy references on invalid input. Inline `noexcept` accessors in
[common.h](../src/post_hf/cc/common.h) became unchecked memory access under
`NDEBUG`. Public dimensions/storage could invalidate constructor-time checks.

**How it was found.** Tracing `checked_product`, `flatten_index`, constructors,
and indexing exposed the fallback branches and unchecked fast paths. CMake
applied `-UNDEBUG` to ordinary test sources, so those tests did not establish
Release behavior for inline checked access. The historical 13.5× rank-3 slowdown
from out-of-line indexing also established why checks must stay out of inner loops.

**Implemented solution.** Checked construction, access, view binding, and solver
boundaries now establish storage invariants before numerical kernels:

- [x] Added `std::expected` factories, checked `.at(...)`/`.set(...)`, and checked
  owning/fixed-rank view binding.
- [x] Replaced silent constructor/vector-index failures with standard exceptions
  and removed both shared dummy slots.
- [x] Added storage validation at amplitude/denominator access, residual updates,
  generated-kernel entry, and residual publication. Rejection preserves amplitudes
  and DIIS history.
- [x] Preserved valid construction/layout and all 12 unchecked hot accessor bodies.
  Public storage writers remain compatible and are checked at integration boundaries.

**Blast radius.** Tensor construction, checked access and views, amplitude/residual
handling, and generated solver boundaries. Invalid checked operations now report
errors. Valid layouts and unchecked inner-loop interfaces are unchanged. These
checks do not establish spin/orbital meaning, allocation lifetime, or the safety
of arbitrary unchecked access.

**Completed acceptance evidence.**

- [x] Dedicated `NDEBUG` fixture covers invalid dimensions, overflow, size mismatch,
  storage mutation, wrong index counts, invalid indices/views, and empty/scalar cases.
- [x] Five focused CTests, including indexing, GEMM, solver, and denominator checks,
  passed against Release production objects.
- [x] Nine representative molecular CC cases passed across rank-3/rank-4 builds.
- [x] Alternating before/after residual measurements showed no material regression
  on the selected fixtures: rank-3 median 0.142 → 0.141 s; rank-4 0.631 → 0.632 s,
  with unchanged energies and iteration counts. This is bounded local evidence,
  not a universal zero-overhead guarantee.

**Remaining boundary.** Public fields can still be mutated after validation;
callers must revalidate and keep owners alive while views are borrowed. Full writer
encapsulation and lifetime-aware views are separate follow-up work. Invalid
unchecked access remains undefined behavior in Release.

## B — Difficult to extend

### B1 Informal index layouts and spin representations

**Problem.** Ordinary Eigen matrices and strings carry scientifically distinct
meanings. Identical dimensions do not imply identical occupied/virtual ordering
or spin conventions. `CanonicalRHFCCReference` also represents unrestricted data
by populating additional fields while leaving restricted fields unused.

**How it was found.** [Response packing](../src/dft/response_packing.h) explicitly
distinguishes virtual-major CPHF packing from occupied-major excitation-space
packing. [tensor_backend.h](../src/post_hf/cc/tensor_backend.h) documents mutually
unused restricted/unrestricted storage and string-tagged spin blocks. The
conversion helper is a useful existing safeguard, not itself a defect.

**Solution.** Introduce lightweight, validated types or views for excitation
layout, orbital partitions, and spin blocks. Make RCC/UCC representation variants
explicit where their invariants differ. Centralize conversion and validation at
boundaries; retain efficient contiguous storage internally. Include units and
coordinate frames in the A2 geometry contract.

**Blast radius.** CPHF, TDDFT, orbital Hessians, stability, SOSCF, CC references,
generated tensor adapters, and restart projection. The primary risk is a valid
shape with incorrect semantics, especially when square fixtures conceal a
transposition. Changing C++ representation need not change serialized layouts.

**Acceptance gates.** Use unequal occupied/virtual dimensions and unequal alpha/
beta populations. Check round-trip conversions and numerical operators against
independent layouts. Reject incompatible views before contraction. Preserve
generated-kernel storage contracts until their adapters are migrated explicitly.

### B2 Procedural capability checks scale poorly

**Problem.** Support depends on combinations of method, reference/spin, basis
representation, functional, RI, solvation, and requested properties. Rules spread
across parsing and workflow validation make adding an axis difficult and invite
inconsistent acceptance between entry points.

**How it was found.** The [DFT driver](../src/dft/driver.cpp) contains separate
`validate_spherical_support`, `validate_vv10_support`, `validate_meta_gga_support`,
`validate_ri_jk_support`, and `validate_workflow_support` functions. These are
valuable checks, but their procedural composition makes the total capability
contract difficult to inspect.

**Solution.** Define typed calculation requests and shared capability predicates
or tables. Return a structured rejection reason that the frontend can explain.
Centralize policy while leaving numerical preconditions with their owning
algorithms. Begin by expressing existing rules; do not accidentally enable a
combination merely because it can be represented in a table.

**Blast radius.** Accepted inputs, user diagnostics, early rejection timing,
method dispatch, and all frontends using the affected workflows. An overly broad
rule can enable unsupported science; an overly restrictive rule can remove a
working calculation.

**Acceptance gates.** Build an inventory of current supported/rejected combinations
before migration. Add table-driven positive and negative tests, including
interactions between axes. Confirm the numerical implementation for each advertised
capability. Avoid multiplying the entire Cartesian product into expensive CI jobs.

### B3 Source-layout assertions substitute for behavioral contracts

**Problem.** Many tests inspect literal C++ source and `CMakeLists.txt` text
instead of invoking the behavior they are intended to protect. Formatting changes,
renames, target consolidation (A1), or driver extractions (A3) break those tests
without changing behavior, while matching strings do not prove that the right
callback or build configuration executes.

**Status.** CMake-contract milestone implemented and locally qualified on
2026-12-05. [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) maps every removed CMake
assertion to replacement coverage, mutation checks, and the remaining limits.
Driver/workflow and other C++ source-policy migrations remain open.

**How it was found.** At the audit baseline, ten UDH contract modules (U1–U9)
split `CMakeLists.txt` at literal `add_executable(...)` markers and asserted source
filenames; two DH O4/O5 modules checked filenames anywhere in that file. These
checks could reject a correct library extraction and accept ineffective source
text. They now use evaluated build boundaries and linked numerical oracles.
Separately, [test_dh_workflow_audit.py](../tests/test_dh_workflow_audit.py) reads
DFT, frequency, and geometry drivers and checks callback strings/orderings; it
also contains valuable behavioral Python checks that must be retained.
[test_ucc_eri_symmetry.py](../python/ccgen/tests/test_ucc_eri_symmetry.py) inspects
C++ and symbolic source, but does not scrape CMake. Its migration remains separate.

**Solution.** Split the migration into two gates:
1. **Complete locally:** before A1, replaced CMake-scraping UDH and DH O4/O5
   assertions with File API dependency/CTest identity checks and existing linked
   numerical oracles. Fixtures prove helpers, formatting, renamed internals, and
   static/object library extraction survive; missing links, wrong test routing,
   and direct/transitive driver dependencies fail. No positive `.cpp` list remains.
2. Before or alongside A3 driver extraction, extract testable workflow seams and
   exercise callback selection, correction application, state restoration, and
   failure propagation with controlled evaluators. Retain numerical molecular checks
   for end-to-end correctness, and keep source-text assertions only for genuine
   static source policies.

**Blast radius.** Workflow tests, U1–U9 and DH O4/O5 contract tests, `ccgen` symmetry parity
checks, and interfaces exposed to support them. Deleting an implicit requirement
before a behavioral test covers it is the primary migration risk; failing to
migrate CMake-scraping UDH tests before A1 will stall CTest during build-target
work.

**Acceptance gates.** Map each removed textual assertion (both workflow markers
and `CMakeLists.txt` checks) to a behavioral or target-boundary requirement and
replacement test. Deliberately misroute a callback, omit a correction, or skip
restoration in a temporary local mutation and confirm the relevant test fails;
remove the mutation before committing. Confirm the replaced tests survive
A1 target extraction, formatting, function renaming, and file extraction.

### B4 Build artifact and resource isolation — completed milestone

**Status.** Implemented and locally qualified on 2026-12-05.
[Build isolation](BUILD_ISOLATION.md) describes the current ownership/resource contract, migration, and qualification.

**Problem at the audit baseline.** Configured headers and dependency artifacts
lived under `src`, allowing independent builds to overwrite one another. License
and encrypted-cache paths were compiled from the install prefix, so CI set that
prefix to the checkout just to run uninstalled tests.

**How it was found.** CMake configured `base/basis.h`, `license_path.h`, and
`cache_path.h` into the source tree and placed five ExternalProject prefixes under
`src/external`. The libecpint notice installation hardcoded that layout. During
implementation, `types.h`'s quoted local include was also found to prefer an old
source header over a generated include directory; moving output files alone would
not have established isolation. Fresh offline dependency builds additionally
exposed upstream TOML-F test targets trying to use an unprovisioned test dependency.

**Implemented solution.**

- [x] Configured headers live under each build's `generated/include/planck/config`;
  consumers use that unique namespace so ignored old headers cannot shadow them.
- [x] Each build owns extracted upstream sources and all five dependencies' mutable
  configure/build/install/stamp trees. In-source Planck builds are rejected, and
  dependency package-registry export is disabled.
- [x] Pinned source archives can be shared through `PLANCK_DEPENDENCY_CACHE`, with
  locked publication and integrity checks. Offline builds use that cache or
  committed local seeds without network fallback. D3/D4's nested dependencies are
  provisioned explicitly; their upstream test targets stay disabled.
- [x] Uninstalled binaries use a separately configured runtime directory, default
  `<build>/runtime`; installations resolve resources relative to the real executable.
  `BASIS_PATH` still overrides basis discovery. License verification is unchanged.
- [x] CI provisions the build runtime directly, the libecpint notice installs from
  the private source tree, and existing developer artifacts are preserved.

**Blast radius.** Configure/build/install, source-download timing, CMake minimum
version (now 3.24), dependency disk usage, generated-header includes, CI paths, and
runtime resource discovery. Compiled dependency libraries are not shared between
configurations; only source archives are shared. Existing scientific sources change
only their configured-header includes. Developers must provision the new runtime
location or configure `PLANCK_BUILD_RUNTIME_DIR` to an existing licensed directory.

**Completed acceptance evidence.**

- [x] Two independent Release configurations built concurrently with distinct
  prefixes, serial/OpenMP settings, and dispersion off/on. Original source headers
  and cached archives remained unchanged; mutable dependencies stayed private.
- [x] All five dependencies built from local pinned snapshots, including nested
  D3/D4 dependencies. Cache-only offline reconfiguration passed after seed removal.
- [x] Both 13-test native subsets passed without a license at their configured
  runtime paths. The resource and cache tests cover relocation, signature rejection,
  concurrent publication, corruption, missing sources, and private extraction.
- [x] Both scientific executables built; six selected HF/DFT regressions and the
  licensed Boys-vector CTest passed using the build-runtime contract.
- [x] Full installation passed, with the exact libecpint notice and no private
  license installed. Relocated HF/MP2 and DFT/D4 runs passed current numerical
  references without `BASIS_PATH`.

**Qualification limits.** Evidence and commands are in
[BUILD_ISOLATION.md](BUILD_ISOLATION.md). Hosted Linux, Windows, MPI,
custom runtime-output directories, and cross-machine binary redistribution are
not claimed by this local qualification. Boys network/cache freshness policy is
unchanged and remains B7 work.

### B5 CI feedback — early implementation complete, qualification open

**Status.** Early unlicensed jobs and the strict runner are implemented in
`b9801b37`, with local qualification complete. B5 remains **partially complete**:
hosted execution, required-check settings, and broader configuration coverage
remain open. [CI.md](CI.md) records exact selections, commands, and evidence.

**Problem at the audit baseline.** Independent checks waited for a full native
build, the matrix covered only Ubuntu/GCC rank 3/4, and fork PRs skipped the
licensed build without receiving native coverage elsewhere.

**How it was found.** Workflow inspection showed the fork guard and CTest running
only after every target built. The generator tests mixed fast structural checks,
compiler checks, PySCF dependencies, long rank-4 work, and historical expected
failures. Compilation tests silently skipped when configured Eigen headers were
missing. This required explicit selection and dependencies rather than whole-suite
discovery that could report skipped checks as coverage.

**Implemented solution.**

- [x] Added independent Python/contracts, generated rank-2/rank-3 compiler, and
  unlicensed C++ jobs without secrets or dependence on the licensed job. Checkout
  credentials are not persisted in the new jobs.
- [x] Added Release native variants with `USE_OPENMP=ON` and `OFF`, building and
  running the same explicit 11-test subset without a license file.
- [x] Installed dependencies explicitly; compiler checks require `CXX` and
  `EIGEN_INCLUDE_DIR`. The runner rejects missing prerequisites, empty selections,
  skips, expected failures, missing native registrations, and incomplete reports.
- [x] Added manual opt-in rank-4 compiler and PySCF reference checks.
- [x] Retained the licensed rank-3/rank-4 numerical gate, starting after the early
  Python job passes. Hosted verification of that gate remains outstanding.

**Blast radius.** The main CMake workflow, generator compiler-test configuration,
new test selection/runner, dependency installation, CI consumption, fork feedback,
and required-check expectations. Scientific implementation and licensing policy
are unchanged. `callgraph.yml` remains disabled; broader workflow work is open.

**Completed local acceptance evidence.**

- [x] 150 Python tests, 16 compiler checks, and three extended checks passed without
  skips on macOS/GCC 15/Python 3.14.
- [x] All 11 native tests passed in each Release variant with no license file;
  compile flags and exact JUnit coverage were verified. Serial test time was
  119.48 s; OpenMP test time was 127.87 s.
- [x] Actionlint 1.7.12 and whitespace checks passed. ShellCheck was not installed.

**Remaining acceptance gates and coverage.**

- [ ] Qualify hosted Ubuntu/Python 3.12 and an unlicensed fork PR context; confirm
  that all early jobs run without secrets and that licensed gates remain enforced
  in authorized contexts. Local runs do not satisfy this hosted gate.
- [ ] Verify required-check settings. The PR is stacked on #193, while automatic
  PR triggers target `devel`; hosted execution requires manual dispatch or
  retargeting after the parent merges.
- [ ] Add alternate compiler/platform and MPI coverage according to support
  commitments, and decide which additional slow suites run periodically/manually.
- [ ] Preserve serial engine coverage through the later A1 target migration.

The original B5 qualification ran variants sequentially because the old build
rewrote source-tree headers. B4 now provides independent build artifacts; hosted
matrix jobs also use separate runner workspaces. The historical B5 timings do not
measure clean hosted builds.

### B6 Supported generator configurations — completed milestone

**Status.** Implemented and locally qualified on 2026-12-05. The supported
configuration and migration contract is [CC_GENERATOR_MODES.md](CC_GENERATOR_MODES.md).
Hosted CI qualification remains separate under B5.

**Problem.** Normal configuration surfaces retained modes documented as producing
incorrect historical kernels. Generator tests and molecular regression gates still
actively depended on those switches, making removal liable to disable coverage.

**How it was found.** At the audit baseline, [CMakeLists.txt](../CMakeLists.txt)
exposed `PLANCK_CC_SPIN_ADAPT=OFF` and `PLANCK_CC_DRESSING=recognized`.
[generate.py](../python/ccgen/generate.py) and both generation CLIs accepted the
recognized route; Planck's Python emitter even defaulted to unadapted RCC.
`requires_build_option` in [regression_cases.json](../tests/regression_cases.json)
gated four generated CC cases on `PLANCK_CC_SPIN_ADAPT`. Removing that cache entry
alone would silently skip them. Historical dressing, tau, byte-pin, layout, and
co-inclusion tests also called these modes directly.

**Implemented solution.**

- Normal Planck generation defaults to spatial RCC, or spin-blocked UCC when
  explicitly selected. A shared validator rejects unadapted RCC, recognized
  dressing, and its legacy boolean alias before equation generation.
- CMake rejects retired values before compiler detection or dependency work.
  Valid old `ON`/`derived` cache entries migrate automatically and are removed;
  spatial RCC is mandatory, and the existing dressing toggle selects derived
  dressing. The native spin-adaptation definition remains constant at `1`.
- Historical research uses `ccgen.reproduction.print_historical_cpp_planck`;
  dependent tests explicitly import that unsupported entry point. Independent
  Wick/diagram and numerical reference paths remain active.
- The four obsolete manifest gates are removed atomically with the cache options.
  The runner rejects any future gate on the removed option, while retaining real
  opt-in gates such as UCC and arbitrary lower ranks.
- Early unlicensed CI includes the new API/CLI/cache/manifest contracts. Broader
  validation repaired stale hash, sharded-output, registry-header, and expected-
  failure fixtures after checking baseline behavior; numerical references and
  tolerances are unchanged.

**Blast radius.** CMake cache users, generator API/CLI callers, generator test
fixtures, regression-manifest authors, and installation/generator documentation.
Supported CMake output is unchanged. Python callers relying on the defective
implicit RCC default now receive spatial kernels; explicit defective settings
receive migration errors. No scientific input, checkpoint, or license policy changes.

**Completed acceptance evidence.**

- 165 strict Python checks and 16 generated-C++ compiler checks passed without skips.
- The affected 248-test selection passed with four documented historical expected
  failures and no skips; those expected failures are excluded from the strict gate.
- Primary CMake migration and the complete kernel-generation target passed.
  All 106 generated files and eight native compile/link command files matched
  their saved baselines exactly; the existing binaries were therefore reused.
- Eleven molecular cases passed without skips, including all four formerly gated
  cases, spatial CCSD/CCSD(T), restricted rank-3/rank-4 CC, UCC ranks 2/3/4, and
  restricted/unrestricted lambda solves. Existing rank-4/UCC/MPI/OpenMP settings
  were preserved. No numerical tolerance or reference value changed.

### B7 Provisioning and numerical startup are intertwined

**Problem.** Scientific startup couples license validation, cache freshness,
HTTP retrieval, decryption, dynamic loading, and process-global symbol
publication (`g_boys_*`). Network acquisition uses `curl` via `popen` without
connection/total-time limits, a 7-day cache TTL causes offline runs with older
blobs to fall back to the network, and serial vs MPI entry points diverge on
startup environment setup (`reexec_without_malloc_large_cache`).

**How it was found.** [orchestrator.cpp](../src/lookup/loader/orchestrator.cpp)
coordinates verification/loading into global pointers and sets
`kBoysCacheMaxAge = 7 days`; [cache.cpp](../src/lookup/loader/cache.cpp) treats
entries older than `max_age` as a hard miss; [fetch.cpp](../src/lookup/loader/fetch.cpp)
invokes `curl` through `popen` with no `--connect-timeout` or `--max-time`; and
[driver.cpp](../src/driver.cpp) / [dft/main.cpp](../src/dft/main.cpp) invoke
`reexec_without_malloc_large_cache(argv)` while [mpi/main.cpp](../src/mpi/main.cpp)
omits it.

**Solution.** Separate provision/validate/acquire from activation and numerical
use. Provide a documented preprovisioned/offline artifact contract that still
performs full Ed25519 license verification and AES-256-GCM decryption/integrity
checks without failing on wall-clock cache age when offline or preprovisioned.
Add explicit acquisition deadlines (`--connect-timeout`, `--max-time`) and
bounded retry policy. Make initialization ownership, allocator/environment startup
hooks, and concurrency rules explicit across serial and MPI entry points.
Introduce test seams for transport, clock/cache freshness, and library activation
without making a fake provider reachable by production accident.

**Blast radius.** Executable startup, licensed integral use, cache expiration and
offline HPC jobs, deployment packaging, and MPI startup/broadcast behavior. Risks
include inconsistent initialization across ranks, stale/unverified artifacts,
duplicate downloads, or unintended changes to license policy. Network-independent
tests must not be misrepresented as validation of the production licensing service.

**Acceptance gates.** Exercise valid preprovisioned startup (including cached
blobs older than 7 days in offline mode), unavailable network, deadline expiry,
corrupt cache, failed decryption, missing symbols, and repeated initialization.
Verify authorization checks remain mandatory. Confirm MPI initialization/broadcast
behavior and loaded handle ownership.

### B8 Regression automation depends on presentation text

**Problem.** The vast majority of regression checks still parse human-readable
logs rather than structured output, while the current JSON output omits key
fields and can emit syntactically invalid JSON on non-finite values.

**How it was found.** [run_regressions.py](../tests/run_regressions.py) defines
a large `METRIC_PATTERNS` dictionary, and `tests/regression_cases.json` contains
432 `checks` entries versus only 22 `json_checks`. [results_json.h](../src/io/results_json.h)
provides a single serializer consumed by [python/planck.py](../python/planck.py),
but formats doubles directly with `std::format("{:.17g}", v)` (emitting unquoted
`nan`/`inf`, which fails `json.loads`), omits explicit convergence status,
method/reference/units metadata, and several domain outputs (TDDFT roots, CASSCF
roots, FCIQMC uncertainties, BSSE components, CC density/dipole properties).

**Solution.** Define and version the structured result schema, including units,
method/reference identity, explicit convergence/failure semantics, optional-result
availability, and an explicit non-finite-value serialization policy (avoiding
invalid bare `nan`/`inf` tokens). Extend the schema only with results owned and
validated by the calculation, keeping `python/planck.py` and `results_json.h`
synchronized. Migrate regression metrics from `checks` to `json_checks`
incrementally while retaining log assertions for presentation and diagnostic
requirements. Keep checkpoint format evolution as a separate concern unless a
result ownership change requires an adapter.

**Blast radius.** JSON consumers, [python/planck.py](../python/planck.py),
regression manifests, analysis scripts, and publication of results from
failed/non-converged runs. Risks include absent values being confused with zeros,
non-finite numbers breaking JSON parsing, and unit/schema changes silently
altering comparisons.

**Acceptance gates.** Test schema compatibility, numeric round-trip precision,
optional fields, convergence/failure semantics, and invalid-JSON rejection /
non-finite policy. During migration, compare JSON-derived and existing log-derived
metrics on representative cases. A human-log formatting change must not break
migrated numerical checks.

## C — Good designs to preserve

### C1 Backend-neutral symbolic compiler pipeline

**Problem addressed.** Scientific algebra, optimization, and code emission need
different representations. Coupling them would make every backend change an
algebra change and make optimized output difficult to verify.

**How it was found.** [tensor_ir.py](../python/ccgen/tensor_ir.py) provides explicit
contraction metadata and exact rational coefficients between canonical terms and
emitters. [Generator regression tests](../python/ccgen/tests/test_regressions.py)
compare Wick and diagram routes and emitted calculations.

**Solution to preserve and extend.** Keep the IR boundary and independent
derivations. Define optimization preconditions and validate new emitters against
reference evaluations. Add missing CI coverage through B5 rather than removing
oracles to simplify the build.

**Blast radius.** Changes to canonicalization, IR semantics, spin adaptation, or
contraction optimization can affect every generated CC method and backend. The
positive classification applies to the separation and verification strategy, not
to every historical mode or optimization implementation.

**Acceptance gates.** Preserve coefficient/sign and cross-engine comparisons,
independent numeric evaluations, and production-kernel regressions at the
supported ranks. Validate a changed optimization with it both enabled and disabled.

### C2 Independent numerical oracles

**Problem addressed.** Optimized scientific implementations can agree with tests
that repeat the same indexing or algebra mistake. Independent reference paths
reduce that risk.

**How it was found.** [Fock accumulation tests](../tests/fock_accumulate.cpp)
compare optimized accumulation with explicit full contractions.
[ERI derivative tests](../tests/eri_derivative_kernels.cpp), RI equivalence and
invalidation tests, finite-difference checks, and molecular reference cases
exercise different levels of the calculation.

**Solution to preserve and extend.** Retain slow, simple reference calculations
and externally sourced reference data where applicable. Organize fast local
invariants separately from expensive molecular checks. Associate every structural
change with the scientific invariants it could affect.

**Blast radius.** Removing or weakening an oracle can conceal regressions across
integrals, derivatives, correlation, and response. Sharing implementation helpers
with an allegedly independent oracle can reduce its independence.

**Acceptance gates.** Preserve existing tolerances, reference provenance, and
nontrivial fixtures. Demonstrate that representative indexing/sign mistakes are
detected. Reference updates need a scientific explanation independent of the
refactor under test.

### C3 Reusable integral contraction primitives

**Problem addressed.** Multiple integral engines need common symmetry handling
and contraction logic without duplicating every Fock-building algorithm.

**How it was found.** [fock_accumulate.h](../src/integrals/fock_accumulate.h)
centralizes ERI-orbit accumulation, while
[fused_fock.h](../src/integrals/fused_fock.h) accepts engine-specific evaluation
through templated interfaces. Tests compare the optimized traversal/accumulation
against reference contractions.

**Solution to preserve and extend.** Keep engine evaluation separate from common
contraction semantics. Give these primitives clear target ownership in A1.
Maintain distinct reference implementations where they are useful oracles.

**Blast radius.** An error in shared multiplicities, screening, or contraction
ordering affects all engines using the helper. Changing scheduling may affect
memory, throughput, and reproducibility even if the formula is unchanged.

**Acceptance gates.** Retain cross-engine and explicit-contraction checks,
restricted/unrestricted cases, nontrivial shell symmetries, and appropriate
thread-count comparisons. Benchmark changes to hot traversal code separately
from build-target extraction.

### C4 Explicit displaced-geometry evaluator interfaces

**Problem addressed.** Optimization and frequency analysis should consume a
method's evaluations without owning every method's energy/gradient implementation.

**How it was found.** [hessian.h](../src/freq/hessian.h) defines
`DisplacementRunner` and `DisplacedResult`; [geomopt.h](../src/opt/geomopt.h)
defines `GradientRunner`. These provide existing seams for method-specific
behavior and workflow testing.

**Solution to preserve and extend.** Keep the evaluator boundary while improving
its inputs/outputs alongside A2. Make geometry identity, convergence, units, and
property availability explicit. Use it for B3's behavioral tests and A3's driver
extractions; avoid requiring callers to mutate undocumented fields.

**Blast radius.** Every method used by optimization, finite-difference Hessians,
IR, or Raman evaluation. Callback contracts must include full method corrections
and consistent results for the same displaced geometry.

**Acceptance gates.** Verify full-gradient selection, failure propagation,
property/geometry consistency, units, and restoration/publication behavior.
Compare complete optimization/frequency workflows after interface migration.

### C5 Prepared state separated from policy and per-iteration results

**Problem addressed.** Immutable choices, geometry-dependent preparation, and
density-dependent outputs have different lifetimes. Recomputing or retaining them
at the wrong stage wastes work or produces stale data.

**How it was found.** [ResolvedGridSpec](../src/dft/base/grid.h) records resolved
quadrature policy and a fingerprint. [PCMState and PCMResult](../src/solvation/pcm.h)
separate geometry-dependent surface/factorization data from per-iteration charges,
potential, and energy. The grid fingerprint describes policy; it is not by itself
a complete geometry-dependent cache key.

**Solution to preserve and extend.** Use these lifetime distinctions as patterns
for A2. Make owners and compatibility checks explicit. Keep expensive prepared
objects reusable for compatible calculations without treating all state as immutable
or copying large matrices on each iteration.

**Blast radius.** Grid-dependent energies and derivatives, PCM SCF coupling,
geometry displacement, and cache reuse. Misclassifying a density-dependent value
as prepared state can silently corrupt iterative calculations.

**Acceptance gates.** Check policy identity, preparation invalidation, compatible
reuse, PCM energy/gradient consistency, and displaced-geometry behavior. Preserve
existing grid and PCM finite-difference tests.

### C6 Explicit parallel ownership and reproducibility policies

**Problem addressed.** Distributed ownership, local evaluation, and stochastic
accumulation need clear rules to avoid duplicate work, missing contributions,
and worker-count-dependent behavior.

**How it was found.** [mpi_env.h](../src/base/mpi_env.h) provides striping,
collective helpers, and scoped local execution. [fciqmc.h](../src/post_hf/ci/fciqmc.h)
uses a fixed partition count independent of OpenMP thread count for its
reproducibility policy.

**Solution to preserve and extend.** Keep ownership and partitioning explicit when
changing target variants or state interfaces. If MPI implementation is moved out
of headers to permit object sharing, do so as a separate behavior-sensitive step.
Do not replace fixed logical partitions with worker-count-dependent partitions
without a deliberate change to the reproducibility contract.

**Blast radius.** MPI numerical reductions, local-only evaluations, FCIQMC random
streams and accumulation, and performance. These designs do not establish universal
bitwise equality across every platform, method, or reduction in the repository.

**Acceptance gates.** Run existing thread/rank reproducibility checks for the
affected methods, fixed-seed FCIQMC fixtures, and local-versus-distributed
equivalence tests. Check compile-definition consistency during A1 and avoid mixing
serial/MPI inline definitions in the same executable.

## Delivery sequence and dependency gates

Each stage should produce independently reviewable changes. Documentation creation
does not authorize treating all implementation work as completed or validated.

| Stage | Deliverable | Status | Entry and exit conditions |
| --- | --- | --- | --- |
| 0 | Baseline and contract inventory | Audit complete; measurements continue per change | Static baseline captured; A4/B5 have local evidence. Capture affected compile variants, numerical outputs, and resource measurements before each remaining implementation. |
| 1 | Explicit invalid-tensor failures | Complete: A4 checked-boundary milestone | Checked factories/accessors, boundary validation, and dummy-slot removal delivered. Release negative-path, numerical, and selected performance gates passed; public-field and borrowed-view obligations remain explicit. |
| 2 | Early feedback, build isolation, and retired modes | Partial: B4, B6, and early B5 complete locally | B4 isolation and B6 supported-mode/cache/manifest gates passed. Finish B5 hosted qualification and broader coverage; B3 CMake-contract migration is complete locally; next implementation is A1. |
| 3 | CMake test migration and build target ownership | Partial: B3 CMake gate complete locally; A1 open | Implement A1 incrementally, breaking/isolating cross-directory cycles, replacing global `link_libraries`, retaining compile variants (`USE_MPI`, `USE_OPENMP`, `USING_Libxc`, `PLANCK_CC_*`), and running serial + threaded gates. |
| 4 | State and behavioral boundaries | Open | Implement A2 ownership/invalidation boundaries (reconciling `set_scf_mode_auto`, `_eri`/`_symm_skeleton_eri`/RI keys, frame-aware density reuse, and `Result` synchronization) and replace driver-text B3 assertions (`test_dh_workflow_audit.py`). Apply B1 where interfaces expose layout/spin ambiguity. |
| 5 | Driver extraction | Open | Implement A3 service by service. Migrate B2 policy checks without changing supported combinations. Preserve C1–C6 and measure memory/performance where ownership changes affect them. |
| 6 | Deployment and output contracts | Open | Complete B7 (offline cache freshness, `curl` deadlines, serial/MPI startup alignment) and B8 (schema versioning, convergence/non-finite JSON policy, incremental `json_checks` migration) through compatible adapters and explicit migrations. |

A single large refactor spanning CMake, state, algorithms, and outputs is outside
the intended delivery shape. Build changes, scientific behavior changes, and
compatibility changes need separate explanations and gates even when they belong
to the same overall objective.

## Validation and acceptance policy

### Required evidence for each implementation change

1. Identify the finding IDs addressed and the exact behavior/interface changed.
2. State which source, build, deployment, and numerical consumers are affected.
3. Run the smallest meaningful local checks first, followed by the existing gates
   required by that blast radius. Record commands, configuration, and results.
4. Compare against the baseline without silently relaxing tolerances or replacing
   reference values. Preserve documented bitwise contracts; elsewhere use existing
   justified numerical tolerances.
5. Record any intentional compatibility change and its migration path.
6. Remove obsolete source lists, duplicate policy, or temporary adapters once their
   replacements are proven; leaving both indefinitely is not completion.

### Representative coverage

The exact case list should be selected from the existing manifest/tests before
implementation. It must cover the affected combinations, including as applicable:

- Restricted and unrestricted HF/DFT, Cartesian and spherical representations.
- Direct and RI paths, geometry/basis changes, and checkpoint restart.
- Single-point energies, gradients, optimization, frequency/IR/Raman, and response.
- DH correction sequencing and unsupported-capability rejection.
- Manual and generated CC, supported RCC/UCC variants, and rank-3/rank-4 builds.
- D3/D4 enabled and disabled builds, serial/OpenMP variants, and MPI when affected.
- PCM preparation/evaluation and fixed-seed FCIQMC when shared state or parallel
  mechanisms change.

This is a coverage selection guide, not a requirement to run every possible
combination for every documentation or localized code change.

### Review and rollback boundaries

Keep each extraction or target migration reversible through a normal commit
revert. Preserve the old public interface through a short-lived adapter where
needed, rather than making every consumer migrate in one change. Do not implement
rollback by silently switching back to known-defective generator output or by
disabling scientific checks. Checkpoint and result-schema compatibility must be
handled through explicit readers/adapters, not assumptions about internal layout.

## Resolved decisions

- **B6 supported generator modes:** spatial RCC is mandatory; UCC remains opt-in.
  Dressing is undressed or derived. Valid legacy caches migrate, defective values
  fail early, and historical output is available only through an explicitly named
  unsupported reproduction API. Independent reference engines remain supported.

- **B4 artifact/resource ownership:** share immutable source archives; extract and
  compile privately per build. Build-tree licenses/caches live in a configured
  runtime directory; installed resources are executable-relative. Source caching
  does not alter Boys cache-age or authorization policy.

- **A4 failure API:** factories and checked access return `std::expected`;
  existing constructors/vector accessors throw on invalid arguments. Hot accessors
  remain unchanged and `noexcept`. Storage validation at integration boundaries
  preserves compatibility with public writers; encapsulation is separate work.
- **B5 initial CI split:** serial/OpenMP native subsets run on ordinary PRs to
  `devel`, alongside Python and compiler checks. Compiler jobs install system Eigen
  explicitly. Required dependency/skip checks are enforced; rank-4 compilation and
  PySCF checks are manual opt-in. Hosted qualification is still open.

## Decisions to resolve during implementation

These decisions require dependency inspection or measurement; they do not block
acceptance of this scope:

- The initial static-library boundaries and cycle-breaking strategy across
  `scf`, `gradient`, `freq`, `io`, `post_hf`, and `dft` (including `POSTHF_DFT_SRC`,
  replacing global `link_libraries`, and explicit `USE_MPI`/`USE_OPENMP` variants).
- The exact configuration, geometry, working-state, and result types, including
  ownership of large matrices, `set_scf_mode_auto()` sizing, full cache keys,
  and rules for frame-compatible prior density reuse.
- Which additional compiler/platform and MPI configurations run continuously
  versus periodically, and which remaining slow suites justify their CI cost.
- Offline Boys cache-age handling within existing authorization constraints
  remains B7 work; dependency-cache layout and uninstalled license discovery are
  resolved by B4.
- The structured-results schema versioning, non-finite JSON handling, and
  incremental migration from `checks` to `json_checks` in `regression_cases.json`.

The remediation is complete when the selected findings have their acceptance
evidence, the new boundaries own their invariants, and obsolete parallel paths
have been removed. A smaller driver file, a renamed aggregate, or green compilation
alone does not establish that the architectural problem has been resolved.
