# What infrastructure and design work does Planck still need, and in what order?

A static audit of `a37ad27a` (2026-12-05) sorted Planck's structure into three
buckets: **A**, unmaintainable liabilities that need replacement or containment;
**B**, working designs that multiply the cost of adding capabilities; and **C**,
good designs to preserve. As of 2026-12-18, build ownership (A1), calculation-state
ownership (A2), behavioural workflow tests (B3), build isolation (B4), hosted CI
(B5) and generator modes (B6) are done, and so is A4's core. The driver split
(A3) is merged (#228–#248, #252).
The first slices of B1 and B2 are merged (#249), and B2 slice 2 is merged (#253).
B2 slice 3, the last of `hartree-fock`'s separate checks, is 2026-12-28 (#282).
B1 slice 2 (the CC references) is done on `b1/cc-references`.
The audits of the `paper` branch are in [the handoff](INFRASTRUCTURE_HANDOFF.md#what-the-paper-audits-found)
and [OPTIMIZATION_INVESTIGATIONS.md](OPTIMIZATION_INVESTIGATIONS.md#post-paper-audit-fixes).
This document lists what remains, in dependency order,
with each open finding's evidence, solution, blast radius and acceptance gates.

The governing objectives are maintainability, explicit ownership, testability,
correct failure behaviour, reproducibility and extensibility. **Teaching value is
not a constraint**: introduce abstraction, encapsulation and module boundaries
wherever they enforce a useful contract. The teaching rationale of the old
Calculator note is superseded here.

[Open Work](../vault/Status/Open%20Work.md) and
[Completion](../vault/Status/Completion.md) are the canonical status records;
[the handoff](INFRASTRUCTURE_HANDOFF.md) holds the active working notes and merge order. Each
delivered milestone's design and evidence live in its own document.

## Order of the remaining work

| Order | Item | Depends on | Blast radius |
| --- | --- | --- | --- |
| 1 | **B1** tensor layout and spin types: the CC references (slice 1, orbital rotations, is merged) | — | CC and response interfaces |
| 2 | **B2** capability representation: slices 1 (methods, #249) and 2 (functionals and the parser's rules, #253) are merged; slice 3 (the spherical, RI-MP2 and RI-JK checks, 2026-12-28) is in review | — | Input acceptance and method dispatch |
| — | **B7** runtime provisioning | independent | Startup, caches, offline and MPI use |
| — | **B8** structured results: slice 1 (schema version, identity, status and failure record, non-finite policy; [RESULTS_SCHEMA.md](RESULTS_SCHEMA.md)) is 2026-12-28; slice 2 (the omitted FCIQMC, TDDFT, CC-dipole and CASSCF results, from `Calculator::Results`) 2026-12-29; left: migrating `checks` to `json_checks` | independent; `Calculator::Results` (A2) is its source | Frontends, regression tooling |
| — | **A4** remaining caller obligations | independent | Tensor writers and view consumers |
| — | **B5** leftovers: a real fork PR, other platforms | a second GitHub account; support commitments | Contributor feedback, CI cost |
| always | **C1–C6** preservation | — | Numerical and architectural validation |

Priority is remediation order. It is not evidence that a currently valid
calculation is wrong.

## Delivered

Delivered means implemented, locally qualified on macOS/GCC 15, and green on
hosted Ubuntu. The state column says whether it is merged into `devel`.

| Milestone | PR | State | What changed | Design and evidence |
| --- | --- | --- | --- | --- |
| A4 checked tensor boundaries | #193 (`8986675c`) | merged 2026-12-09 | `std::expected` factories, checked access and view binding, storage validation at solver boundaries; shared dummy slots removed; the 12 unchecked hot accessors unchanged | [CC_TENSOR_VALIDATION.md](CC_TENSOR_VALIDATION.md) |
| B5 early unlicensed CI | #194 (`b9801b37`) | merged 2026-12-09 | Python, generated-compiler and serial/OpenMP native jobs for fork PRs; a strict runner that rejects skips, expected failures and missing prerequisites | [CI.md](CI.md) |
| B4 build and resource isolation | #196 (`a16b3644`) | merged 2026-12-09 | Generated headers and dependency trees per build; shared pinned source archives; executable-relative resources; CMake ≥ 3.24 | [BUILD_ISOLATION.md](BUILD_ISOLATION.md) |
| B6 supported generator modes | #197 (`6c72f1e5`) | merged 2026-12-09 | Spatial RCC mandatory; dressing and unadapted RCC rejected early; historical output only through a reproduction API | [CC_GENERATOR_MODES.md](CC_GENERATOR_MODES.md) |
| B3 CMake contracts | #198 (`20dc3de5`) | merged 2026-12-09 | Source-list assertions replaced by evaluated File API boundaries, CTest bindings and eleven linked numerical oracles | [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) |
| A1 lookup, external dependencies, basis, integrals, symmetry | #199–#202 | merged 2026-12-09 | Lookup 459 → 8 compile actions; target usage requirements replace global `link_libraries` (D3/D4 consumers 92 → 4); basis 306 → 18; integrals 379 → 24; symmetry 76 → 24 | [BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md) |
| A1 RI ERI and the DFT/post-HF boundary | #203–#215 | merged 2026-12-12 | Module cycles broken; transforms, PCM, gradient primitives, io, SCF, populations, bsse and MP2 owned; `POSTHF_DFT_SRC` replaced by `check_dft_boundary` | [POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md) |
| A1 DFT libraries | #218 | merged 2026-12-12 | Support, XC, core and workflow layers; 171 → 46 | [BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md) |
| A1 CC and opt/freq libraries | #219 | merged 2026-12-13 | CC core one copy, CC integral caches 61 → 19, opt/freq 20 → 12; 282 configured actions in all (1,715 at the baseline) | same |
| A1 executable sources | #221 | merged 2026-12-13 | Every source owned or listed (`check_executable_sources`); header-only globs gone; macOS architecture pinned; two headers moved below `dft/` | same |
| A1 consumer helper | #224 | merged 2026-12-14 | `planck_consumer(<target> <policy> <modules...>)` replaces 311 `planck_link_*` calls, the consumer OpenMP blocks and the `SRC_DIR` includes; compile lines unchanged, link lines without duplicate archives | same, "The consumer helper" |
| A2 calculation-state ownership | #211, #212, #220 | merged 2026-12-13 | One geometry transition (`SCF::move_to_geometry`); `_eri` and RI caches keyed; `Calculator::Results` cleared by every move | [CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md) |
| Hosted qualification of A1/A2 | #222 | merged 2026-12-14 | The RI cache test compared a freed pointer, which glibc reuses; with it fixed, `devel` run [49206403235](https://github.com/HemanthHaridas/planck-refactored/actions/runs/49206403235) passed every job | — |
| A2 peak memory | #226 | merged 2026-12-14 | Unchanged against the pre-transition binaries: conventional 489.0 → 487.7 MB, RI 101.30 → 101.29 MB, identical energies | [CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md#peak-memory-2026-12-14) |
| B5 required checks and MPI in CI | #223 | merged 2026-12-14; `devel` protected | A "Licensed validation" job that fails a skipped licensed matrix (a fork PR); the rank-3 job builds `planck-mpi` against OpenMPI and runs five MPI smoke cases; `devel` protection to apply on merge | [CI.md](CI.md#required-checks-and-fork-pull-requests) |
| B3 workflow routing (slice 1) | #225 | merged 2026-12-14 | Controlled-runner seam tests for `compute_hessian` and the IC fallback, `max_cycles` across moves, an RKS DH optimization-plus-frequency case and three refusals; seven mutations caught | [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md#workflow-routing-by-behaviour-b3-slice-1-2026-12-14) |
| B3 DH and UDH source policies (slice 2) | #227 | merged 2026-12-14 | 16 of 19 source-reading modules removed, formulas proven by the C++ oracles under 12 mutations; absence properties kept as named policies (`test_dh_static_policies.py`, 6 mutations); two UKS DH refusals; the UKS DH gradient case in `core` | [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md#dh-and-udh-source-policies-b3-slice-2-2026-12-14) |
| A3 DFT driver services (S0–S8) | #228–#231, #233, #234, #236, #238 | merged 2026-12-18 | KS potential, prepared system, KS SCF, evaluator, response, capabilities and reporting out of `dft/driver.cpp` | [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md) |
| A3 HF driver services (H1–H4) | #247, #248 | merged 2026-12-18 | Phase functions, `scf/capabilities`, `post_hf/dispatch` and `hf_report`; `HF=1 tests/log_gate.py` covers every HF case; a symmetry-label bug fixed | same |
| R11 CASSCF thread identity | #243 | merged 2026-12-18 | Large BLAS products called from serial code no longer depend on the thread count in CASSCF | [handoff](INFRASTRUCTURE_HANDOFF.md#what-the-paper-audits-found) |
| B1 slice 1, orbital rotations | #249 | merged 2026-12-18 | `RotationBlock` replaces the hand-written packing in CPHF, SOSCF, the KS orbital Hessian, polarizability and the double-hybrid Z-vectors; results unchanged | [B1](#b1-informal-index-layouts-and-spin-representations) |
| B2 slice 1, method support | #249 | merged 2026-12-18 | One table decides workflow, reference and method before the SCF; CASSCF derivatives that were silently Hartree-Fock ones are refused | [CAPABILITIES.md](CAPABILITIES.md) |

## Closed findings

Their problem statements and evidence live in the answer docs. What stays here is
what still binds later work.

### A1 Manual per-executable dependency graphs

Closed: one static library per module per compile policy its consumers use,
MPI distinct only where `USE_MPI` changes the module or its dependencies,
ownership checked by the File API contract, and one consumer helper
([BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)). The CC drivers, CASSCF/CI
and the entry points stay with the executables by decision; the contract's
allow-list names them.

Still binding on every new module, including A3's:

- Objects may be shared only where compile settings agree: `USE_MPI`,
  `USE_OPENMP` (against `planck_cc_generated`'s `_OPENMP`), `USING_Libxc`,
  `PLANCK_WITH_DFTD3`/`DFTD4`, the `PLANCK_CC_*` options, and source properties.
  The symbol graph, not the directory, decides a boundary.
- Only `planck_dft_workflow_*` may reach D3/D4; no DFT target may reach CASSCF,
  CI, CC or `planck_cc_generated` (`check_dft_boundary`).
- A new module gets a `POLICY_MODULES` entry and its contract fixtures; a
  consumer names it in `planck_consumer` and lists only modules no other listed
  module reaches.
- Keep `USE_OPENMP=OFF` coverage: moving a test onto an OpenMP library removes its
  serial path unless the serial build runs it.

### A2 Implicit calculation state lifetimes

Closed: one geometry transition, keys on the two reused caches, published results
cleared by every move, density reuse checked by provenance
([CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md)). Deferred with
triggers: the `WorkingState` grouping (with A3's S2 and S3), the frame in
`DensityProvenance` (when a caller reuses a density across a reorientation), and
immutable configuration (after A3). The transition does not make process-global
runtime facilities thread-safe.

### B3 Source-layout assertions substitute for behavioral contracts

Closed for the CMake contracts, the driver workflow routing and the DH/UDH source
policies ([BUILD_CONTRACTS.md](BUILD_CONTRACTS.md)). Source text is kept only for
named static policies that hold by absence. `test_ucc_eri_symmetry.py` was left
unchanged by decision; any other C++ source-text check found later follows the
same rule: map it to a requirement and a replacement, prove the replacement with
a disposable mutation, then delete it.

### B5 Hosted qualification and broader CI coverage

Closed for same-repository PRs: early jobs, both licensed builds, MPI smoke
cases, and the Licensed validation gate that required checks rely on
([CI.md](CI.md)). Open: exercising a real fork PR (needs a second account), and
which other platforms, compilers and MPI configurations run continuously; the
callgraph workflow stays disabled. Skips never count as coverage.

## Open findings

Each finding keeps its problem, how it was found, the solution, blast radius and
acceptance gates. Before implementing any of them, capture the affected compile
variants, numerical outputs, resource use and clean build costs.

### A3 Workflow drivers own numerical services

**State.** Scoped in [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md): eight
DFT services lowest layer first (the first breaks the `driver.cpp` ↔
`udh_driver.cpp` cycle), then four HF steps, each a pure move gated by a
before/after log comparison (`tests/log_gate.py`). All twelve are merged
(#228–#248): `dft/driver.cpp` is 413 lines (from 6,055) and `hf_driver.cpp`
1,209 (from 1,983). R (#252) leaves `DFT::Driver` to the workflow library
and puts the layers below it in `DFT`.

**Problem.** Large drivers mix orchestration, algorithms and presentation. The
DFT driver (6,055 lines) holds the KS SCF, Davidson and response, support
validation, geometry preparation, gradients, double-hybrid assembly, optimization,
frequency analysis and reporting; the HF driver is one 1,660-line function.
Reusing one service can mean linking most of a driver.

**How it was found.** Responsibility tracing through
[driver.cpp](../src/dft/driver.cpp), [driver.h](../src/dft/driver.h) and
[hf_driver.cpp](../src/hf_driver.cpp). `driver.h` exports algorithm helpers;
[response_packing.h](../src/dft/response_packing.h) exists only to avoid the
driver's link dependencies; `udh_driver.cpp` and `driver.cpp` call each other;
`planck-ri-cphf-matrix` links the whole DFT workflow for an RI CPHF test.

**Solution.** Extract services around stable inputs and outputs: KS potential,
prepared system, KS SCF, a per-geometry KS evaluator (the DFT twin of
`Opt::run_scf_gradient`), response, capability validation, reporting. The SCF
owns convergence; the evaluator owns post-SCF corrections and dispersion.
Workflows sequence services and propagate failure. No generic execution
framework. Moving code and changing algorithms are separate changes: the RKS and
UKS loops move as they are.

**Blast radius.** DFT and HF execution order, DH and unrestricted workflows,
response properties, derivatives, restart, downstream headers and test linkage.
Risks: a correction applied twice or omitted at a displaced geometry, changed
convergence policy, reporting before state is restored. A split that keeps the
same dependency cycle is incomplete.

**Acceptance gates.** B3's behavioural tests (done). One service per reviewable
change, its unit test linked without the workflow library where its dependencies
allow. The before/after log gate on the gradient, optimization, frequency,
response and DH cases; tolerances and result ordering unchanged.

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

**Slice 1 (orbital rotations; merged, #249).** `HartreeFock::RotationBlock`
([rotation_block.h](../src/base/rotation_block.h)) is the one packing of an
orbital rotation: virtual-major, beta after alpha. It replaces hand-written index
loops in CPHF, SOSCF (HF and KS), the KS orbital Hessian, polarizability and both
double-hybrid Z-vectors. A wrong shape gives NaN, because Release builds drop
Eigen's size asserts. TDDFT keeps its occupied-major
`ResponseExcitationSpace::flat_index`. Places that map a matrix product straight
into row-major storage, and the per-element helper in `stability.cpp`, are
unchanged.

**Slice 2, the CC references: done 2026-12-29 (`b1/cc-references`).**
`CanonicalRHFCCReference` carries both: RCC kernels read `orbital_partition` and
`f_oo`/`f_ov`/`f_vv`; UCC kernels read `n_occ_alpha`… and `spin_block(...)`, and
each family leaves the other's fields empty. The generator writes the type into
every kernel signature (40,492 in `build/generated`), and the runtime between
the drivers and the kernels (`GeneratedArbitraryOrderKernels`,
`GeneratedLambdaKernels`, `GeneratedDensityKernels`,
`ArbitraryOrderTensorCCState`, `generated_arbitrary_runtime.cpp`,
`generated_arbitrary_prepare.cpp`, the registry) is shared by RCC and UCC with
one `std::function` signature.

- Two types, `RCCReference` (orbital partition and spin-free Fock blocks) and
  `UCCReference` (spin counts and spin-resolved Fock blocks), with no fields
  for the other family.
- The runtime is templated on the reference type and explicitly instantiated
  for both; its code stays in its `.cpp` files. A kernel bound to the wrong
  family does not compile. A `std::variant` was rejected: a kernel has no
  error path for the wrong alternative.
- The emitter writes the type each kernel takes (it already carries `ucc`).
- The semicanonical ROHF reference (f_ov ≠ 0, Open Work §1 CC side) becomes a
  third type later, not more fields.
- Result: all 107 regenerated files hold the baseline's lines once the new
  type names map back to the old one; only the split of some methods across
  shard files moved (the shorter name changes the sizes the sharder
  balances). So no kernel's arithmetic changed. The runtime's density
  function no longer guesses the family from a block name's length; a UCC
  test's runtime check that `orbital_partition` stays empty is now a
  compile-time assertion that a `UCCReference` has none. CTests 112/112
  (core suite included), the CC regression cases (bar the two known RCCSDT
  routing failures), and the 253 ccgen Python tests pass.

**Acceptance gates.** Unequal occupied/virtual dimensions and alpha/beta
populations; round-trip conversions and operators checked against independent
layouts; incompatible views rejected before contraction; generated-kernel storage
contracts kept until their adapters migrate.

### B2 Procedural capability checks scale poorly

**Problem.** Support depends on method, reference/spin, basis representation,
functional, RI, solvation and requested properties. Rules spread across parsing
and workflow validation make a new axis expensive and entry points inconsistent.

**How it was found.** The [DFT driver](../src/dft/driver.cpp) had separate
`validate_spherical_support`, `validate_vv10_support`, `validate_meta_gga_support`,
`validate_ri_jk_support`, `validate_dh_gradient_pt2_options`,
`validate_qualified_uks_dh_grid` and `validate_workflow_support`; the HF driver
inlined its spherical, RI-MP2 and RI-JK gates. They are valuable checks; their
procedural composition hides the total contract.

**Solution.** Typed calculation requests with shared capability predicates or
tables returning structured rejection reasons, built on A3's capability services
(S6, H2). Numerical preconditions stay with their algorithms. Express existing
rules first; representability in a table must not enable a combination.

**Blast radius.** Accepted inputs, diagnostics, rejection timing, dispatch and
every frontend. Too broad enables unsupported science; too narrow removes a
working calculation.

**Acceptance gates.** Inventory current supported and rejected combinations first
(the `*_rejected` regression cases are the start); table-driven positive and
negative tests including cross-axis interactions; numerical confirmation of each
advertised capability, without running the whole Cartesian product in CI.

**Slice 1 (methods; merged, #249).** The inventory ran 1,359
inputs and found CASSCF and RASSCF derivatives that were silently Hartree-Fock
ones. `hartree-fock` now decides workflow, reference and method from one table,
before the SCF.

**Slice 2 (functionals and the parser's rules; #253).** One
table over functional features replaces the five KS checks named above, and the
parser's rules moved beside the method table. It found that `hartree-fock`
counterpoise ignored the method and printed the Hartree-Fock interaction energy.

**Slice 3 (the HF driver's inlined gates; 2026-12-28).** The spherical,
RI-MP2 and RI-JK gates named above are gone from the HF driver:
- RI-MP2 and RI-JK derivatives became columns of `METHOD_SUPPORT`;
- the spherical gate, whose one remaining refusal (TDDFT) the method table
  already made, is deleted.

An exhaustive old-versus-new comparison over the 99,840 combinations of the
inputs they read found no change ([CAPABILITIES.md](CAPABILITIES.md#slice-3-the-spherical-ri-mp2-and-ri-jk-checks)).
[CAPABILITIES.md](CAPABILITIES.md) has both slices' findings and what is open.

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
non-finite policy, read from `Calculator::Results` (A2). Extend it only with
results the calculation owns and validates, keeping `planck.py` and
`results_json.h` in step. Migrate `checks` to `json_checks` incrementally, keeping
log assertions for presentation and diagnostics. Checkpoint format evolution stays
separate.

**Blast radius.** JSON consumers, `planck.py`, regression manifests, analysis
scripts, results from failed runs. Risks: absent values read as zeros, non-finite
values breaking parsing, unit changes silently altering comparisons.

**Acceptance gates.** Schema compatibility, round-trip precision, optional
fields, convergence/failure semantics, the non-finite policy. During migration,
compare JSON-derived and log-derived metrics on representative cases; a log
formatting change must not break a migrated check.

**Slice 1 (the schema's foundation; 2026-12-28,
[RESULTS_SCHEMA.md](RESULTS_SCHEMA.md)).** Every record now carries
`schema_version`, `program` and `status`:
- an `"ok"` record names the calculation (workflow, reference, method or
  functional, basis, SCF convergence) and its units;
- a `"failed"` record carries the exit code and the error. Both binaries
  write it on any exit without results.

Non-finite numbers are `null`, and `correlation_energy` is added.
`planck.py` and the regression runner parse strictly. Still open: the omitted
results (TDDFT roots, FCIQMC uncertainties, CC density, the `_cas_*` fields)
and the migration of `checks` to `json_checks`.

### A4 Remaining caller obligations

Public tensor fields can still be mutated after validation, and callers must keep
owners alive while views are borrowed. Invalid unchecked access remains undefined
behaviour in Release. Writer encapsulation and lifetime-aware views are follow-up
work ([CC_TENSOR_VALIDATION.md](CC_TENSOR_VALIDATION.md)). A4 kept checks out of
inner loops because out-of-line indexing once cost a 13.5× rank-3 slowdown; any
follow-up keeps that constraint.

## Designs to preserve

These already solve a problem; the risk is losing them during the work above.

| Design | Where | What it solves | Preserve by |
| --- | --- | --- | --- |
| **C1** backend-neutral symbolic compiler | [tensor_ir.py](../python/ccgen/tensor_ir.py), [generator regressions](../python/ccgen/tests/test_regressions.py) | Algebra, optimization and emission in separate representations, with exact rational coefficients; Wick and diagram routes cross-checked | Keep the IR boundary and independent derivations; validate each optimization enabled and disabled; keep coefficient/sign and cross-engine checks and production-kernel regressions at supported ranks |
| **C2** independent numerical oracles | [fock_accumulate.cpp](../tests/fock_accumulate.cpp), [eri_derivative_kernels.cpp](../tests/eri_derivative_kernels.cpp), the UDH and DH oracles, RI equivalence/invalidation, FD and molecular references | Optimized code cannot agree with a test that repeats its mistake | Keep slow reference paths, tolerances and provenance; an oracle's reference never calls the builder it checks (`test_dh_static_policies.py` enforces this for the DH oracles); reference updates need a scientific reason independent of the refactor |
| **C3** reusable integral contraction primitives | [fock_accumulate.h](../src/integrals/fock_accumulate.h), [fused_fock.h](../src/integrals/fused_fock.h) | Common ERI-orbit accumulation across engines via templated evaluation | Keep engine evaluation separate from contraction semantics; benchmark hot-loop changes separately from target extraction; keep cross-engine and thread-count checks |
| **C4** displaced-geometry evaluators | `DisplacementRunner`/`DisplacedResult` in [hessian.h](../src/freq/hessian.h), `GradientRunner` in [geomopt.h](../src/opt/geomopt.h) | Optimization and frequencies consume a method without owning it | Tested by `planck-workflow-seams` with controlled runners (B3); A3's KS evaluator supplies them for DFT; callbacks include full method corrections |
| **C5** prepared state apart from policy and per-iteration results | [ResolvedGridSpec](../src/dft/base/grid.h), [PCMState/PCMResult](../src/solvation/pcm.h) | Different lifetimes for choices, geometry preparation and density-dependent outputs | The grid fingerprint describes policy and is not a full geometry cache key; keep grid and PCM FD tests |
| **C6** explicit parallel ownership | [mpi_env.h](../src/base/mpi_env.h), fixed partitions in [fciqmc.h](../src/post_hf/ci/fciqmc.h) | No duplicate or missing contributions; reproducibility independent of thread count | Never mix serial and MPI inline definitions in one executable (A1's MPI-distinct libraries); moving MPI out of headers is a separate behaviour-sensitive step; keep thread/rank, MPI smoke and fixed-seed FCIQMC checks. Not a claim of universal bitwise equality |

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
7. Merge only on a green hosted run against `devel`; a stacked PR is retargeted
   and pushed first.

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

- **A1:** one library per module per compile policy that its consumers use, MPI
  distinct only where `USE_MPI` changes the module or its dependencies; ownership
  enforced by the File API contract; consumers declared through `planck_consumer`;
  `CMAKE_OSX_ARCHITECTURES` pinned (#221).
- **A2:** one geometry transition; keys only on caches that outlive their
  configuration; results published per geometry; no deep copies as the transition
  mechanism.
- **A3:** pure moves before algorithm changes; the SCF owns convergence and the
  evaluator owns corrections and dispersion; DFT first; no execution framework
  ([DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md#the-rules-the-split-followed)).
- **A4:** factories and checked access return `std::expected`; constructors and
  vector accessors throw; hot accessors unchanged and `noexcept`.
- **B3:** evaluated target and CTest boundaries plus linked oracles replace source
  lists; workflow routing is tested through controlled runners and molecular
  cases; source text remains only for named static policies, each proven by a
  mutation.
- **B4:** immutable source archives shared, extraction and compilation private per
  build; build-tree licenses and caches in a configured runtime directory,
  installed resources executable-relative. Boys cache-age policy unchanged.
- **B5:** early jobs on every PR; required checks name the early jobs, both
  licensed builds and Licensed validation; admins exempt; PRs need not be up to
  date; a fork PR is validated by pushing its branch here; rank-4 compilation and
  PySCF checks manual opt-in.
- **B6:** spatial RCC mandatory, UCC opt-in, dressing undressed or derived; legacy
  caches migrate, defective values fail early, historical output only through the
  named reproduction API.

**Open.**

- Which compiler/platform and MPI configurations run continuously versus
  periodically, and which slow suites justify their CI cost (B5).
- Merging the RKS and UKS SCF loops, and sharing convergence logic with the HF SCF,
  after A3: an algorithm change with its own scope.
- Offline Boys cache-age handling within the authorization constraints (B7).
- Result schema versioning, the non-finite policy, and the `checks` →
  `json_checks` migration (B8).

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
