# What do the evaluated build contracts check?

`tests/check_build_contracts.py` reads CMake's evaluated File API codemodel and
CTest's JSON inventory, never the text of `CMakeLists.txt`. It checks that
numerical oracles stay registered and detached from the DFT workflow driver, that
scientific implementations have exactly one library owner per compile policy,
and that targets do not reach external builds they should not. Positive
implementation requirements come from linking and running the native oracles,
not from source-file lists.

## Contract families

| Contract family | Introduced by |
| --- | --- |
| Oracle registration, binding, and driver isolation (11 oracles) | B3, `20dc3de5`, [#198](https://github.com/HemanthHaridas/planck-refactored/pull/198) |
| Lookup ownership | A1, `f45ff49f`, #199 |
| External-build isolation and no root link settings | A1, `6b02b9e6`, #200 |
| Policy ownership: basis | A1, `b30039cb`, #201 |
| Policy ownership: integral engines, ECP, Rys roots | A1, `404a7a97`, #201 |
| Policy ownership: symmetry, symmetry integral | A1, `2ed5691c`, #202 |
| Policy ownership: RI ERI | A1, `1d95963e`, #203 |
| Policy ownership: AO→MO transforms (claims its sources, not `post_hf/`) | A1, `56583c10`, #207 |
| Policy ownership: solvation, gradient | A1, `a29be28d`, #208 |
| Policy ownership: io (policy-free; forbids libxc) | A1, `37125de3`, #209 |
| Policy ownership: SCF solvers, SCF operators (claimed by path), SCF | A1, `2472cc00`, #213 |
| Policy ownership: populations, ESP (forbids SCF libraries), polarizability, bsse | A1, `5b5f1fd5`, #214 |
| Policy ownership: MP2 T2 storage, MP2 | A1, `14fdd131`, #215 |
| DFT/post-HF boundary (`check_dft_boundary`) | A1, `1024ba31`, #215 |
| Policy ownership: DFT support, DFT XC, DFT core, DFT workflow (each claims its sources; only the workflow may reach D3/D4) | A1, `8b66322f`, #218 |
| Policy ownership: opt/freq (claimed by path) | A1, `99136bd4`, `a1/cc-libraries` (locally qualified) |
| Policy ownership: CC core (below `planck_cc_generated`), CC blocks (each claims its sources) | A1, `289c482b`, `a1/cc-libraries` (locally qualified) |
| Executable sources (`check_executable_sources`) | A1, `e75dd376`, #221 |

The strict Python selection holds 303 tests; 125 of them are build-contract
fixtures (three executable sources, eight B3 graph/binding, four lookup, six external-dependency, ten basis,
seven integral, six symmetry, six RI ERI, seven transforms, eight
solvation/gradient, six io, ten SCF, nine population/bsse, seven MP2, seven DFT
boundary, nine DFT ownership, seven CC, five opt/freq). Which of these are merged and hosted-qualified is in `vault/Status/`.

## What is checked

| Contract | Rule | Fixtures |
| --- | --- | --- |
| Oracle boundaries | Each of eleven named oracles is an executable with exactly one enabled same-name CTest and no compiled `src/dft/driver.cpp` in its transitive build graph. In built mode the CTest command must resolve to that executable. | 8 CMake fixtures (helpers, formatting, renames, static/object extraction accepted; missing links, misrouting, disabled registration, direct/transitive driver, wrong metadata rejected) |
| Lookup ownership | Every lookup source has exactly one owner, `planck_elements` or `planck_boys_loader`; no scientific MPI/OpenMP/libxc/CC variants and no Eigen policy on them. | 4 |
| External-build isolation | Small lookup/CC targets, `planck_cc_generated`, and `planck_rys_roots` reach no libmsym, libxc, libecpint, or D3/D4 build. A directory-property guard rejects root `LINK_LIBRARIES`. | 6 (Eigen with/without BLAS, imported headers/archives created at build time, optional dispersion, global link and hidden scientific dependency rejected) |
| DFT/post-HF boundary (`check_dft_boundary`) | `planck-dft` (required), `planck-udh-validation` and `planck-ri-cphf-matrix` (when configured) compile no source under `post_hf/casscf`, `post_hf/ci` or `post_hf/cc`, nor `post_hf/fci.cpp` or `post_hf/fciqmc_driver.cpp`, anywhere in their build dependency graph, and reach no `planck_cc_generated`. Shares the graph walk (`reachable`, `compiled_sources`) with the oracle rule. [POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md) | 7 (MP2 and transforms in `post_hf/` and an unchecked `hartree-fock` accepted, absent test targets skipped; missing `planck-dft`, direct CC source, CASSCF via a library, FCI in a test target, `planck_cc_generated` rejected) |
| Executable sources (`check_executable_sources`) | An executable compiles no `src/` source of its own except the 23 that stay with the front ends (`EXECUTABLE_SOURCES`: the entry points and HF driver, the CC drivers, CASSCF/CI/FCI/FCIQMC); every other implementation source needs a library owner. `tests/` sources are free. | 3 (listed and test sources accepted; an unlisted new source and a library source copied into a test rejected) |
| Policy ownership (`check_policy_ownership`) | For basis, integral engines, ECP, Rys roots, symmetry, symmetry integral, RI ERI, transforms, solvation, gradient, io, the SCF solvers, operators and loops, populations, ESP, polarizability, bsse, MP2 T2 storage and MP2: one owner per source per active policy; no unexpected, omitted, or executable-owned sources; correct library policy and definitions (`USE_MPI` only on MPI-distinct libraries); consumers compile with their library's policy; no mixed variants through intermediate libraries; no forbidden external builds. A module claims its whole directory, so any other compiled source there is rejected, except a `partial_directory` module (transforms, SCF operators, MP2), which claims only its listed sources, by path from its directory. | 10 basis, 7 integral, 6 symmetry, 6 RI ERI, 7 transforms, 8 solvation/gradient, 6 io, 10 SCF, 9 population/bsse, 7 MP2; each builds and runs serial consumers with OpenMP on and off |

[BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md#policies)
describes the policies and why each module is shaped as it is. Thread-flag
recognition covers the CMake spellings for GCC/Clang, Intel, and MSVC; OpenMP
policies in fixtures are metadata tests, and real OpenMP behaviour is covered by
the native and molecular gates.

### Modes

- **Configured-only** (`--configured-only`, used by the unlicensed native runner
  before it builds its 13 lightweight targets): every structural rule, with
  unbuilt oracles allowed. CTest may omit an unbuilt executable's command, so
  binding is checked only when available. Structural coverage, not numerical.
- **Built binding** (the `planck-build-contracts` CTest): additionally requires all
  eleven oracle artifacts and their exact CTest bindings. The licensed matrix runs
  it with the eleven numerical CTests, which remain required separately.

### Limits

- The graph is CMake's build dependency graph, not a reconstructed link line.
  Excluding the driver from the whole graph is deliberately stricter than direct
  exclusion. Static/object extraction cannot evade it. Opaque imported archives
  are not inspected.
- The forbidden driver path is an explicit source policy; moving or renaming the
  workflow driver in A3 must update it.
- The checker assumes configuration reflects current sources (reconfigure after
  changing CMake) and cannot prove a binary is up to date.
- Policy checks guard ownership and variants; they do not prove that a future C++
  change stays variant-independent.
- Absent File API replies, wrong source/build/configuration, and missing or
  disabled registrations fail explicitly; built mode never counts an absent
  executable as coverage.

## Why these contracts replaced text assertions (B3)

Ten UDH Python modules split `CMakeLists.txt` at literal `add_executable(...)`
markers and asserted that implementation filenames appeared before a closing
parenthesis; DH O4/O5 tests checked their oracle filenames anywhere in the file.
Helper functions, `target_sources`, or library extraction could fail a correct
build, while an unused matching string could pass. The native oracles already
call the implementations and compare numerical results, so their linking and
execution are the positive requirement; the missing contract was registration and
isolation from the workflow driver. That migration was A1's test prerequisite.

## Removed assertion to replacement coverage

All paths in the first column are under `tests/`. Native names below have the
`planck-` prefix; each is both a target and its numerical CTest name. Every row also
receives the common graph, registration, and executable-binding checks above.

| Python module | Removed positive source-list requirement | Existing linked numerical oracle |
| --- | --- | --- |
| `test_udh_pt2_stationary_contract.py` | Stationary test and `udh_pt2_gradient` implementation | `udh-pt2-stationary` |
| `test_udh_ks_response_contract.py` | Response test, `udh_ks_response`, `analytic_hessian`, `xc_grid`, and `ks_matrix` | `udh-ks-response` |
| `test_udh_pt2_orbital_contract.py` | Orbital test, `udh_pt2_orbital`, `udh_pt2_gradient`, and `udh_ks_response` | `udh-pt2-orbital` |
| `test_udh_zvector_contract.py` | Z-vector test, `udh_zvector`, `udh_pt2_orbital`, `udh_ks_response`, and `dh_pt2_gradient` | `udh-zvector` |
| `test_udh_relaxed_density_contract.py` | Relaxed-density test, `udh_relaxed_density`, `udh_zvector`, and `dh_pt2_gradient` | `udh-relaxed-density` |
| `test_udh_overlap_density_contract.py` | Overlap test and `udh_overlap_density` | `udh-overlap-density` |
| `test_udh_two_particle_density_contract.py` | Two-particle test and `udh_two_particle_density` | `udh-two-particle-density` |
| `test_udh_xc_ii_lda_contract.py` | LDA test, `udh_xc_ii`, and `ks_matrix` | `udh-xc-ii-lda` |
| `test_udh_xc_ii_gga_contract.py` | GGA test, `udh_xc_ii_gga`, and `ks_matrix` | `udh-xc-ii-gga` |
| `test_udh_stationary_transfer_contract.py` | Transfer test, `udh_ks_response`, `udh_zvector`, `udh_two_particle_density`, and `udh_overlap_density` | `udh-stationary-transfer` |
| `test_dh_o4_contractions.py` | `tests/dh_o4_contractions.cpp` occurs somewhere in CMake | `dh-pt2-amplitude-density` calls the O4 oracle |
| `test_dh_o5_backtransform.py` | `tests/dh_o5_backtransform.cpp` occurs somewhere in CMake | `dh-pt2-amplitude-density` calls the O5 oracle |

B3 slice 2 later removed these modules' remaining source-text assertions
(section "DH and UDH source policies").

The eight UDH modules from orbital through stationary-transfer also asserted that
`dft/driver.cpp` was absent from the direct target text. Those assertions are
replaced by transitive graph checks; the same exclusion now covers all eleven
oracles. Linking and executing an oracle preserves its dependency on the called
primitive without insisting on which translation unit or library owns it.

Other C++ text assertions are retained, including DH main-to-oracle calls,
independent-reference policies, driver non-enablement checks, and the U9 warning
that its synthetic transfer fixture is not molecular acceptance. These are not
claimed as migrated behavioral coverage. `test_ucc_eri_symmetry.py` does not scrape
CMake and is unchanged. The driver callback, correction and restoration checks
moved to behaviour in B3 slice 1 (next section).

## Workflow routing by behaviour (B3 slice 1, 2026-12-14)

`test_dh_workflow_audit.py`'s six `WorkflowRoutingTests` read `dft/driver.cpp`,
`freq/hessian.cpp`, `opt/geomopt.cpp`, `scf/working_state.cpp` and `types.h` for
call names and their order. Each became a requirement with a test that runs code;
the module keeps its four tests of the audit's own oracle.

| Removed assertion | Requirement | Replacement |
| --- | --- | --- |
| Frequency and optimization call `run_analytic_gradient_current_geometry`, never `compute_analytic_ks_gradient` | DH frequencies and optimizations use the DH gradient | `water_rks_b2plyp_geomoptfreq_sto3g` (new, `core`) and `ho2_uks_b2plyp_v4_geomoptfreq_sto3g` |
| Prepare → SCF → PT2 correction → DH gradient → publish, in that order; one `build_dh_gradient_driver_contract` call | Each gradient uses the PT2 result of its own geometry | `water_rks_b2plyp_geomoptfreq_sto3g` and the DH gradient cases |
| Frequencies restore the geometry before publishing; `compute_hessian` restores both densities before each displacement and rebuilds the reference before the vibrational analysis | No state leaks from the displacements | `planck-workflow-seams` (controlled runner on a quadratic potential: Hessian to 9e-15, densities at every call, last call at the reference, coordinates and published state, failures in a displacement and in the rebuild) |
| `set_max_cycles_auto` once, only in `initialize`; never in `prepare_current_geometry` or `working_state.cpp` | A geometry move keeps the user's SCF cycle limit | `planck-working-state-rebuild` (every `move_to_geometry` keeps a user value; `initialize` resolves only 0) |
| The DH scope names Gradient, GeomOpt, Frequency and GeomOptFrequency and refuses solvent, range separation and UHF on this branch | Unsupported DH workflows are refused by name | `water_rks_wb2plyp_gradient_rejected_sto3g`, `water_rks_b2plyp_pcm_gradient_rejected_sto3g`, `water_rks_b2plyp_tddft_rejected_sto3g` (new, `core`), and the existing spherical, frozen-core and RI refusals; UHF goes to the UKS path, covered by its own cases |
| The internal-coordinate fallback returns `run_geomopt(calc, gradient_runner)` | The fallback keeps the caller's gradient | `planck-workflow-seams` (one atom, a counting runner) |

The RKS case was qualified with `tests/dh_workflow_audit.py` before it was pinned:
callback Hessian against 18 independent gradients 4.1e-10, energy finite
difference against the gradient at the optimum 1.2e-9 Ha/Bohr.

Disposable mutations, each built and run, then reverted; every one failed its
test:

| Mutation | Caught by |
| --- | --- |
| `compute_hessian` skips the density restore | `planck-workflow-seams` |
| `compute_hessian` skips the reference rebuild | `planck-workflow-seams` |
| The IC fallback calls `run_geomopt(calc)` | `planck-workflow-seams` |
| `move_to_geometry` calls `set_max_cycles_auto` | `planck-working-state-rebuild` |
| DFT frequencies run with the PT2 flag off (KS gradient) | `water_rks_b2plyp_geomoptfreq_sto3g` |
| DFT optimization runs with the PT2 flag off | `water_rks_b2plyp_geomoptfreq_sto3g` |
| The RKS gradient keeps the first geometry's PT2 result | `water_rks_b2plyp_geomoptfreq_sto3g` |

None of the replacements names a function, file or call order, so renaming,
reformatting or extracting the drivers (A3) leaves them intact.

## DH and UDH source policies (B3 slice 2, 2026-12-14)

Nineteen Python modules read the double-hybrid gradient sources for formulas,
call counts, error strings and test-file contents: about 400 assertions. Each
went to one of four places:

- **(A) A formula or call in production:** the C++ oracle that evaluates it
  against an independent reference. Deleted; the mutations below show the
  oracle fails when such a formula changes.
- **(B) The oracle's own contents** (fixture lists, steps, ledger names): the
  oracle runs them. Deleted, except that each reference must not call the
  builder it checks, which no run can observe: kept as a policy.
- **(C) "Not called from `dft/driver.cpp`":** stale since the UKS DH gradient
  moved to `udh_driver.cpp` and was promoted. Deleted.
- **(D) Properties that hold by absence:** kept, named, in
  `test_dh_static_policies.py` (CTest `planck-dh-static-policies`).

| Module (removed unless noted) | Where its requirements went |
| --- | --- |
| `test_udh_pt2_stationary_contract.py` (U1) | A: `udh-pt2-stationary`; B: independence policy; grid requirement: `ho2_uks_b2plyp_default_grid_gradient_rejected_sto3g` |
| `test_udh_ks_response_contract.py` (U2) | A: `udh-ks-response`; grid requirement: the same refusal; PT2 options: the RKS frozen-core and RI refusals (one check serves both references) |
| `test_udh_pt2_orbital_contract.py` (U3) | A: `udh-pt2-orbital`; no full MO transform: policy; B: independence policy; C |
| `test_udh_zvector_contract.py` (U4) | A: `udh-zvector`; no dense Jacobian: policy; B: independence policy; C |
| `test_udh_relaxed_density_contract.py` (U5) | A: `udh-relaxed-density`; B: independence policy; C |
| `test_udh_overlap_density_contract.py` (U6) | A and its injected failure: `udh-overlap-density`; B: independence policy; C |
| `test_udh_two_particle_density_contract.py` (U7) | A: `udh-two-particle-density`; no dense tensor: policy; B: independence policy; C |
| `test_udh_xc_ii_lda_contract.py` (U8a) | A and its bad inputs: `udh-xc-ii-lda`; B: independence policy; C |
| `test_udh_xc_ii_gga_contract.py` (U8b) | A and its bad inputs: `udh-xc-ii-gga`; B: independence policy; C |
| `test_udh_stationary_transfer_contract.py` (U9) | B only: `udh-stationary-transfer` runs it; independence policy |
| `test_dh_o2_workspace.py` | A: `dh-pt2-amplitude-density` and the DH gradient cases; factorized Gamma: policy |
| `test_dh_o3_zvector.py` | A: `dh-pt2-amplitude-density` (`|z_gmres − z_dense| < 1e-11`); no dense solve and no environment switch: policies |
| `test_dh_o4_contractions.py`, `test_dh_o5_backtransform.py` | A: the O4 and O5 oracles inside `dh-pt2-amplitude-density`; that its `main` runs the grid-sigma, O4, O5 and Z-vector gates, and no dense Eq. 47 tensor: policies |
| `test_dh_grid_sigma_hoist.py` | |∇ρ|² once per grid: policy (`tests/dh_grid_sigma.cpp` measures it); its operation-count test checked only Python arithmetic |
| `test_g4_fixed_xc_ledger_contract.py` (never in CI) | test-only options absent from production: policy; the rest named the audit's own options |
| `test_udh_molecular_audit.py` (kept, trimmed) | its runner math stays; the six `U10WiringTests` (driver text: builders, SCF handoff, DIIS, SOSCF): `h2o2_cation_uks_b2plyp_v4_gradient_sto3g`, now in `core`, and `ho2_uks_b2plyp_v4_geomoptfreq_sto3g`; solvent: `ho2_uks_b2plyp_pcm_gradient_rejected_sto3g` |
| `test_udh_angular_grid.py` (kept, trimmed, now in CI) | its input-rewriting and rotation tests stay; the two driver/grid-source tests were stale (one failed: the driver now resolves the grid spec in one place) and the DFT grid is gated against PySCF |

Disposable mutations, each built and run against its oracle, then reverted;
every one failed:

| Mutation | Caught by |
| --- | --- |
| U1 stationary scalar: α Fock term × 1.0001 | `udh-pt2-stationary` |
| U2 response: β exchange from the α channel | `udh-ks-response` |
| U3 virtual projector factor 2 → 2.1 | `udh-pt2-orbital` |
| U4 symmetrized trial × 1.01 on the transpose | `udh-zvector` |
| U5 symmetric adapter 0.5 → 0.4 | `udh-relaxed-density` |
| U6 occupied–virtual gauge × 0.9 | `udh-overlap-density` |
| U7 opposite-spin factor 2 → 1.9 | `udh-two-particle-density` |
| U8a LDA integrand: β kernel on the α difference | `udh-xc-ii-lda` |
| U8b GGA chain-rule cross term × 0.9 | `udh-xc-ii-gga` |
| U8b AO shape guard disabled | `udh-xc-ii-gga` |
| O5 diagonal pair weight inverted | `dh-pt2-amplitude-density` |
| O4 Eq. 37 tile orientation swapped | `dh-pt2-amplitude-density` |

Coverage this added: two UKS DH refusals (`core`), the UKS DH gradient case in
`core`, and `test_udh_angular_grid.py` in the strict selection. Not shown by a
mutation: the U4 preconditioner's orbital-energy gaps, which change the GMRES
path but not the converged answer, so no test should fail on them.

## Blast radius of the B3 migration

Changes affect CMake test metadata, twelve Python contract modules, the unlicensed
runner, and CI query initialization. Production source ownership, dependencies,
compiler options, numerical code, reference values, tolerances, supported methods,
and resource/license policy are unchanged. Some numerical oracles require licensed
Boys initialization, so they are not added to the early unlicensed runtime subset.

The strict Python group now includes O4 and U9 source-policy modules as well as
small build-contract fixtures. It needs CMake and a working C++ compiler; fixtures
compile trivial programs sequentially with one build job, without Planck libraries,
Eigen, license data, or network access. CI's Ubuntu runner provides that compiler.

The migration risk is losing an implicit dependency while removing text checks.
The retained native oracle calls, full-build requirement, unchanged numerical
CTest gates, and negative link tests address that risk. This milestone does not
claim to solve arbitrary stale binaries, opaque imported libraries, or all
source-layout sensitivity in the remaining tests.

## Configuration and local commands

CMake 3.27+ uses `cmake_file_api(QUERY)` to request a reply during the initial
configure. For supported CMake 3.24–3.26, pre-create the query as CI does:

```sh
mkdir -p build/.cmake/api/v1/query/client-planck-contracts
touch build/.cmake/api/v1/query/client-planck-contracts/codemodel-v2
cmake -S . -B build
```

Alternatively, configure a fresh older-CMake build twice: the first invocation
creates the query, and the second produces the reply. Existing configured builds
need reconfiguration to register this milestone's new CTest.

```sh
python tests/check_build_contracts.py --build-dir build --config Release --configured-only
python tests/run_unlicensed_checks.py python
# After building the eleven oracles (normally part of the full build):
ctest --test-dir build -C Release --output-on-failure -R '^planck-build-contracts$'
```

For multi-configuration generators, select the built configuration explicitly.
The check does not start another build. Run the eleven numerical CTests too; the
binding-only command above is not the full scientific gate.

## B3 qualification evidence (2026-12-05)

Evidence from macOS; hosted Linux and CMake 3.24 execution remain unqualified.
The legacy on-disk query protocol is exercised by the fixture suite. No full
production rebuild was needed: eleven existing binaries and their compile/link
command files (33 SHA-256 hashes) matched the pre-change baseline after configure.

- Eight fixture tests exercise actual CMake configure/link/CTest behavior. Helpers,
  formatting, and renamed files/functions behind static and object libraries pass.
  Missing implementation links fail the linker; missing/disabled registrations,
  misrouting to another successful executable, direct/transitive driver sources,
  missing metadata, and wrong configuration/source identity fail the checker.
  Unbuilt oracles pass only configured mode. Both client-owned and shared reply
  formats are covered. Temporary mutations are confined to disposable fixtures.
- A runner test confirms that graph-check failure stops the native path before
  starting a build. Strict selection still rejects skips and expected failures.
- All 23 affected CTests passed, including all eleven numerical oracles, retained
  contract CTests, and the built-binding check. Existing scientific
  references and tolerances were retained.

- All 182 strict Python tests passed without skips or expected failures, including
  the eight build-contract fixtures and runner failure-path check (23.36 s).
- The serial runner passed configured graph checks, incremental target builds,
  and all thirteen runtime tests without a runtime license (122.69 s test time).
- OpenMP configured graph checks, incremental builds, and all thirteen runtime
  tests passed (128.13 s); a separate runtime-only rerun passed the same exact
  subset with the previously retained runtime license temporarily moved aside
  (see the archived log for timing). The original license was restored afterward.
- Actionlint 1.7.12 passed with ShellCheck disabled; documentation links and
  `git diff --check` passed. These are local results, not a new hosted CI run.

Build/test jobs ran sequentially. Logs are retained locally under
`build/b3-validation/`.

## Not done

- **Other C++ source-text checks outside the DH code,** if any remain, and
  `test_ucc_eri_symmetry.py`, which the scope leaves unchanged. B3's two slices
  (workflow routing; DH and UDH source policies) are done (above).
- **A module entry for each further A1 library,** through `POLICY_MODULES`.
  Modules in a partly owned directory set `partial_directory`; once a directory
  is fully owned, its modules should claim it again.
- **Hosted qualification** of the contracts after #202, and on real CMake 3.24
  rather than the fixture's legacy-query path.
