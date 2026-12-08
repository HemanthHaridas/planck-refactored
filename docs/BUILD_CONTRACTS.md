# Evaluated build contracts before target consolidation

B3 CMake-contract milestone, implemented locally on 2026-12-05. The remaining
B3 workflow/source-policy migration is separate. A1's first slice,
[lookup-library ownership](BUILD_SHARED_OBJECTS_SCOPE.md), is implemented and
locally qualified as of 2026-12-07; the rest of A1 remains open.
External-dependency isolation is implemented and locally qualified in `6b02b9e6`,
published as draft [PR #200](https://github.com/HemanthHaridas/planck-refactored/pull/200)
on top of lookup [PR #199](https://github.com/HemanthHaridas/planck-refactored/pull/199). Its
full build, 192 strict Python tests, both native subsets, and all 102 CTests at
one/four threads passed, as did all 297 core cases at both thread counts, eleven
generated-CC cases, and two MPI smoke cases. See the linked scope for evidence
and coverage limits; hosted qualification remains separate.
The basis-ownership slice is committed on `codex/basis-libraries` and locally
qualified: its 98-target build, 202 strict Python tests including ten dedicated
fixtures, both native subsets, 102 CTests and 297 core cases at one/four threads,
eleven generated-CC cases, and two MPI cases passed. Results are in the same scope.
Integral ownership is committed on top of it and locally qualified with the same
gate set (209 strict Python tests); its policy checks are described below.

## Problem and how it was found

Ten UDH Python modules split `CMakeLists.txt` at literal `add_executable(...)`
markers, then asserted that implementation filenames appeared before a particular
closing parenthesis. DH O4/O5 tests checked their oracle filenames anywhere in
that file. These assertions encoded formatting and ownership rather than the
link requirement: helper functions, `target_sources`, or extraction into a
library could fail a correct build, while an unused matching string could pass.
This was identified by inspecting the contract tests while preparing A1.

The existing native oracles already call the implementation and compare numerical
results. Their compilation/linking and execution provide the positive requirement.
The missing structural contract was whether those executable targets remained
registered as the intended tests and isolated from the DFT workflow driver.

## Solution and scope

[check_build_contracts.py](../tests/check_build_contracts.py) reads CMake's evaluated
File API codemodel and CTest's JSON inventory. For each of eleven named oracles it
requires an executable target, exactly one enabled same-name CTest, and no compiled
`src/dft/driver.cpp` in its transitive build dependency graph. Once built, the
CTest command must resolve to that target's executable artifact. Target and test
names are the stable interface; there is no positive implementation filename list.

The graph is CMake's **build dependency graph**, not a reconstructed linker command.
Excluding the driver from that whole graph is intentionally stricter than excluding
it only from direct compilation. Static/object library extraction does not evade
the check. Imported opaque libraries are not inspected internally. The forbidden
driver path is an explicit source policy: moving/renaming that workflow source
requires updating this boundary policy during A3. This is not a semantic detector
of every possible implementation of a workflow driver.

Two gates have different guarantees:

- **Configured-only:** the unlicensed native runner checks all eleven graph
  boundaries and registrations before building its existing thirteen lightweight
  targets. Unbuilt numerical oracles are allowed. CTest may omit the command for
  an unbuilt executable, so executable binding is checked only when available.
  This is structural coverage, not numerical coverage.
- **Built binding:** the `planck-build-contracts` CTest requires all eleven oracle
  artifacts and their exact CTest bindings. The licensed matrix already builds all
  targets and runs all non-regression CTests, so it includes this gate and the
  eleven numerical tests. The checker does not build or execute the oracles itself;
  numerical CTests remain required separately.

An absent File API reply, wrong source/build/configuration, missing or disabled
registration, wrong executable binding, or forbidden dependency fails explicitly.
Full mode never counts an absent executable as coverage. Like other build tools,
the checker assumes configuration reflects the current sources; reconfigure after
changing CMake. CTest metadata alone cannot prove that an old binary is up to date.

## A1 lookup ownership guard

Both CLI modes additionally check the first A1 library boundary: every compiled
lookup implementation must have exactly one expected static-library owner,
`planck_elements` or `planck_boys_loader`. Omitted sources, duplicate compilation,
and scientific MPI/OpenMP/libxc/CC variants on those libraries fail. The current
dependency slice also rejects Eigen compile policy on lookup libraries. These are
module ownership policies; they do not reinstate per-executable source lists.
Four CMake fixtures exercise the valid boundary and those failure cases. The
lookup milestone passed 186 strict Python checks; the B3 qualification counts below
remain the historical evidence for that earlier milestone. Six dependency-interface
fixtures brought that slice's selection to 192; that strict gate passed on 2026-12-07.
Both 13-test unlicensed native subsets and the full 102-test CTest suite at
one/four threads also passed. The 297 core cases at both thread counts, eleven
generated-CC cases, and two MPI smoke cases completed local qualification.

## A1 external-dependency isolation

Both CLI modes also check that small lookup/CC targets do not acquire transitive
build dependencies on libmsym, libxc, libecpint, or D3/D4. The generated CC library,
when configured, obeys the same boundary. This is a negative module-dependency
policy, not a per-executable implementation list. Prebuilt opaque archives are
outside that build-graph check. A separate evaluated CMake directory-property
guard rejects root `LINK_LIBRARIES` settings, including prebuilt-library leakage.

The new fixture project builds consumers of the real dependency-interface module:
Eigen with/without BLAS, unrelated targets, imported headers/archives created only
at build time, and optional dispersion. Mutations exercise a global link and a
scientific build dependency hidden behind an interface library. This supplements
the full native link and numerical gates; it does not replace them.

## A1 basis ownership and compile policies

Both CLI modes now require each basis implementation to have one static-library
owner per active compile policy: serial, OpenMP loops, or compiler OpenMP with
serial loops. They reject omitted sources, executable-owned duplicate copies,
unexpected implementation files, and mixed policies reached through intermediate
libraries. Executable compile groups must agree with the selected library's
threading policy. Basis libraries cannot acquire MPI/libxc/CC definitions or
unrelated Boys, generated-CC, ECP, symmetry, XC, or dispersion build dependencies.

The library module selects only policies requested by consumers; disabling OpenMP
maps requests to the serial library. Ten CMake fixture tests configure the actual
module and exercise missing/duplicate ownership, wrong consumer/library policy,
transitive mixed variants, and unrelated definitions/dependencies. Serial fixtures
also build and execute consumers, including transitive element-library linkage.
The compiler-flag fixture covers the spellings used by CMake for GCC/Clang,
Intel, and MSVC. OpenMP fixture policies are metadata tests; actual OpenMP behavior is covered by
the separate native and molecular gates. These fixtures bring the strict Python
selection to 202 tests.

The checker uses evaluated build dependencies, with the same opaque-archive
limits as the existing contracts. Its thread-flag recognition covers GCC/Clang,
Intel, and MSVC flag spellings; local runtime qualification remains macOS/GCC 15.
It is a policy guard, not proof that future C++ changes remain variant-independent.
The initial migration separately compared 65 old command variants and all 18
actual library commands by preprocessed output and preserved every non-basis
command. See [the basis scope](BUILD_SHARED_OBJECTS_SCOPE.md#basis-implementation-ownership--completed).

## A1 integral, ECP, and Rys-roots ownership

The basis check is generalized into `check_policy_ownership`, one mechanism over
four modules: basis, integral (OS, HGP, Rys, screening, shell pairs), ECP, and Rys
roots. Each module names its sources, its libraries and their policies, whether
`USE_MPI` is a distinct policy for it, and the external builds it may not reach.
`check_basis_ownership` remains as the basis-only entry used by its fixtures, and
the basis error messages are unchanged.

Only the engines treat MPI as distinct: `USE_MPI` is allowed only on
`planck_integrals_mpi`, and an MPI consumer linked to any other engine library
fails. Basis and ECP serve MPI consumers from their OpenMP libraries. libecpint is
allowed only below the ECP libraries and the Boys loader only below the engines.
`planck_rys_roots` is one policy-free copy whose consumers are not policy-checked,
and it joins the isolated targets. Seven fixtures in
`test_integral_build_ownership.py` configure the real module, build and run serial
consumers with OpenMP on and off, and exercise the rejections. The strict Python
selection grows to 209.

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

The eight UDH modules from orbital through stationary-transfer also asserted that
`dft/driver.cpp` was absent from the direct target text. Those assertions are
replaced by transitive graph checks; the same exclusion now covers all eleven
oracles. Linking and executing an oracle preserves its dependency on the called
primitive without insisting on which translation unit or library owns it.

Other C++ text assertions are retained, including DH main-to-oracle calls,
independent-reference policies, driver non-enablement checks, and the U9 warning
that its synthetic transfer fixture is not molecular acceptance. These are not
claimed as migrated behavioral coverage. `test_ucc_eri_symmetry.py` does not scrape
CMake and is unchanged. Driver callback/correction/restoration mutation checks
remain part of the later B3 gate before A3.

## Blast radius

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

## Local qualification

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
