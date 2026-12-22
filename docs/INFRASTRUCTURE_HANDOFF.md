# Infrastructure audit: where the work stands and what comes next

Handoff, 2026-12-21. This file follows the work left in [the audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md): what has landed, what the last merge changed, and the order of what remains. The design, measurements and ruled-out routes live in each item's answer doc; the status of record lives in `vault/Status/`. Delete this file once the work below is done or recorded there.

## Where things stand

The build and state work is finished. A1 gave every source one owning library per compile policy (#199–#221, #224; [BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)). A2 put calculation state behind one geometry transition and keyed caches, with peak memory unchanged (#211, #212, #220, #226; [CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md)). B3 made the build contracts and the workflow routing and DH/UDH source policies behavioural (#225, #227; [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md)), and B5 added the licensed-validation gate and MPI smoke to CI (#223; [CI.md](CI.md)). #222 fixed the RI cache test.

A3 took services out of the two drivers in the order set by [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md), and all of it is merged; the last step, R, the namespaces, is #252. S0–S8 (#228–#231, #233, #234, #236, #238) took `dft/driver.cpp` from 6,055 to 413 lines; H1–H4 (#247, #248) took `hf_driver.cpp` from 1,983 to 1,209.

The first slices of B1 and B2 are merged (#249). B1 gives orbital rotations one packed layout, `RotationBlock`. B2 decides workflow, reference and method from one table before the SCF ([CAPABILITIES.md](CAPABILITIES.md)). Its inventory found that CASSCF and RASSCF gradients, optimizations and frequencies had silently used the Hartree-Fock gradient; they are refused now. **CASSCF and RASSCF geometries and frequencies from versions before #249 are Hartree-Fock ones.**

The state-specific CASSCF gradient that replaces part of that refusal is #250 ([scope](CASSCF_GRADIENTS_SCOPE.md), step 1).

Between S5 and S6 the `paper` branch landed (#235, merged 2026-12-17 as `832bf3c3`): 27 commits of performance work across SCF, integrals, DFT, MP2, CC and CI (`docs/OPTIMIZATION_INVESTIGATIONS.md`), `<S^2>` for CASSCF and FCI roots, and four C++ and two PySCF validation targets. It was audited twice, once before qualification and once after the merge, because nine commits landed after the first qualification. The next section is what those audits found.

## What the `paper` audits found

**The first audit** (2026-12-16, at `da6e3379`) found that the branch had seen targeted tests and the smoke suite only. That is how a sign error in the direct CI sigma build (investigation 12, `6a062b19`) got through: only `o2_fci_rohf_sto3g` in `core` reaches the direct path, which handles spaces over 500 determinants, and with the sign reverted it gives -147.9333456435 against -147.7441885782. Every other `core` FCI/CASSCF case is a dense space and passes the mutant. The error was a gap in what ran, not in what `core` covers, so no case was added; `da6e3379` fixed the sign. The branch was then qualified in full on `8724fd7b`: all three binaries freshly built; 105 CTests, of which only `planck-regression-extended` fails, on the known `water_rccsdt_sto3g` and `ch4_rccsdt_sto3g` routing defect; strict Python 247/247; `core` 305/305 at one and four threads; all 26 MPI cases; the 423-case extended suite with only the two RCCSDT failures. No regression reference moved.

The same audit fixed what it found along the way. The three new XC-II grid loops in [dh_pt2_gradient.cpp](../src/dft/dh_pt2_gradient.cpp) summed per-thread partials, so the RKS double-hybrid gradient moved with the thread count by up to 1.2e-16 Ha/Bohr; `d365e0b7` sums 256-point blocks in block order at no cost (4.28 s against 4.51 s at four threads), and `planck-dft-xc-gradient-threads` (`2d2b0a9d`) fails the old loops at 1/2/3/4/8 threads. The four validation targets sat behind a Python check, leaving `planck-boys-validation` outside every contract; `872c04cd` moved them under `BUILD_TESTING` and into the isolation contract (`planck-cc-residual-validation` still compiles eight executable-owned CC/CI/CASSCF sources, accepted until the CC drivers get a library). The incremental Fock's final full-build check appeared three times in [scf.cpp](../src/scf/scf.cpp); `1feea60a` made `IncrementalFock::begin_final_verify` its one trigger, leaving the rebuild bodies per loop. The new `<S^2>` fields lived on `Calculator`, where a geometry move does not clear them; `a21237d4` moved them into `Calculator::Results` and gated the JSON on `have_cas_spin_s2`. A value-keyed `thread_local` cache in the Becke derivative ([dft_gradient.cpp](../src/dft/dft_gradient.cpp)) turned out correct, and `52502671` now checks it at two geometries in turn (without its coordinate key the second misses by 0.077). Open Work's claim that the hand-written `tensor_backend.cpp` has no OpenMP was corrected.

**The second audit** (2026-12-17) read the nine commits after qualification, `8724fd7b..d6219ba4`: the ERI kernels (`fused_fock.h`, `hgp_block_eri.h`, `low_l_eri.h`), shell-pair prototypes, the Q1 slab GEMM and shared-bra variant of `transform_eri`, RMP2/UMP2, a CASSCF race, the `tensor_backend` triples, and CI's `OPENBLAS_NUM_THREADS=1`. None touched `dft/driver.cpp` or the A3 files, so S6–S8 stand as scoped, and hosted CI on the merged head is green, `core` included. Two changes that looked suspicious are correct: the dense fused Fock now places exchange transposed (`O[b,d]` for `O[d,b]`), which is safe because every dense output is symmetrized before it returns, and the six new parallel loops in `tensor_backend.cpp` each write only their own elements. Three were not:

- **R10, fixed** (`e8e90012`). The RMP2 and UMP2 pair loops summed with `omp reduction`, so the MP2 energy depended on the thread count in its last bits. Each pair now stores its partial and the partials are summed in pair order. On benzene cc-pVDZ at four threads the energies are unchanged at every printed digit and the wall time is within run-to-run noise (RMP2 median 6.48 → 6.56 s, spread 6.44–6.91; UMP2 6.64 → 6.66 s): the change adds one array of 231 pair partials to a loop of two million iterations.
- **R12, fixed** (`ba648ca6`). The shell-pair prototypes of `0381a8eb` left two copies of the primitive-pair loop and its 1e-24 cutoff in [types.h](../src/base/types.h), and pairs built on the spot rounded `coeff_product` differently from the prototype-built list. The two-view constructor now delegates to the prototype, so there is one loop, and that loop multiplies the coefficients left to right and applies the component norms one at a time, as before `0381a8eb`, so every pair rounds as it did then. The first version of the fix rounded the products as `(cA NA)(cB NB)·(cnA cnB)`; that alone moved two ShortRange components of `planck-rys-box-invariance` to 1.58e-13 relative, over its 1e-13 bar.
- **R11, fixed (#243), the gate back at `atol 0`.** `water_casscf44_c1_ccpvdz_threads4` differed from one thread in the tenth decimal on some hosted Linux runs only (run 50026783708: -76.0781256221 against -76.0781256216). Cause: a large Eigen product called from serial code goes to OpenBLAS, and the OpenMP OpenBLAS threads it by `omp_get_max_threads()` without reading `OPENBLAS_NUM_THREADS` (`num_cpu_avail` in 0.3.26), so the CI pin did nothing. Above MNK 262144 the call takes the threaded driver at four threads and the serial one at one, which round differently on some runner CPUs; that is why identical code passed on some runs. macOS Accelerate does not follow `OMP_NUM_THREADS`, so it never reproduced. A `DYLD_INSERT_LIBRARIES` shim around `dgemm_`/`dgemv_` (logging calls made outside an OpenMP region above the threading threshold) on a Homebrew-OpenBLAS build found two sites in this case: `transform_eri`'s GEMMs from `paper`, now run inside Planck's own loops over fixed blocks, and the Krylov Gram matrix `Vᵀ HV` in `solve_orbital_action_system` (CI-relaxed CASSCF response), whose full rebuild crosses the threshold past ~45 subspace vectors; its subspace algebra now runs under `SerialBlasScope` (`omp_set_num_threads(1)` around the BLAS calls only, never the Hessian action). The first fix alone (`c7ab5e6e`) still failed in PR #243. Results equal the old one-thread values; water aug-cc-pVTZ CAS(4,4) 11.76–11.77 s against 11.76–11.80 s on `devel`, same 15 macro-iterations and energy. A variant that rewrote the subspace algebra with `lazyProduct` changed the rounding and took 17 macro-iterations (+9 %), so it was dropped. Open: at nb ≥ 65 every nb³ product (C^T M C) in serial code is still threaded by OpenBLAS on Linux, so thread-count identity there depends on OpenBLAS; no gate covers it.

## In flight, 2026-12-22

- **Merged 2026-12-21:** #253 (B2 slice 2) and #254 (counterpoise step 1, with the docs whose work
  had landed rewritten as answers).
- **Merged 2026-12-22:** #256 (counterpoise steps 2 and 3) and #255 (transition-state search,
  [scope](IRC_SCOPE.md) step 1). A log-gate baseline must be configured with `build/`'s
  `PLANCK_CC_*` options: with the defaults, RCCSDT routes differently and eleven CC cases differ for
  that reason alone. Build it in its own worktree (`git worktree add --detach ../<dir> <commit>`) so
  `build/` stays at HEAD.
- **#258, NaN frequencies in `vinyl_alcohol_13shift_b3lyp_tsopt_321g` (open; fixes CI).** Linux CI
  failed this case on some runs (#255's first run, `devel` run 51028849769, #257 run 51029230173):
  every frequency of the final check was NaN. The cause is `vibrational_analysis`
  (`src/freq/hessian.cpp`), not the Hessian: it took the vibrational subspace from an SVD of the
  projector I − Q_tr Q_trᵀ, whose singular values are exactly 1 and 0, and Eigen 3.4's `BDCSVD`
  returned NaN singular vectors for some geometries. Which geometries fail depends on their last bits
  (the same TS from the log's 8-decimal Ångström values does not), so only some runs' converged
  transition states hit it; macOS fails too at the CI geometry. The Hessian and all 42 displaced
  gradients were finite. The fix takes the subspace from a Householder QR and orthonormalises the
  T+R vectors with `JacobiSVD`; `planck-workflow-seams` pins the CI geometry to the last bit (it fails
  before, passes after), and a non-finite displaced gradient now stops the semi-numerical Hessian by
  name. How it was found: the runner change (`12ab4649`) named the case, the `regression-failures-cc3`
  artifact (`ca6e7293`) gave the full log, the log's TS geometry reproduced locally, and a temporary
  dump of `vibrational_analysis`'s input gave the exact bits.
- **#257, the analytic UHF Hessian** (`hessian/uhf`, [scope](ANALYTIC_UHF_KS_HESSIAN_SCOPE.md) steps
  1.1–1.6): open. Its CI failed only on the case above (357/358 core cases). It needs #258 first.
- **`hessian/rks`** (pushed, no PR): the RKS Hessian, steps 2.1–2.4 (LDA, GGA, global hybrids, IR),
  every element equal to PySCF `hessian.RKS`, on top of #257. Left: step 2.5 (refusals before the
  SCF, the grid check, then `hessian auto`). Its worktree is `../planck-cp-base`.
- **Merge order:**
  1. #258, when its CI is green.
  2. #257: `gh pr update-branch 257` (merges `devel`, so it gets the fix), CI, merge.
  3. `hessian/rks`: rebase onto `devel`, open its PR (based on `devel`; a PR based on `hessian/uhf`
     would be closed when that branch is deleted).
- **Not applied yet:** the 18 answers still named `_SCOPE`, `_HANDOFF` or `_PLAN` renamed, with their
  228 references. A rehearsal in a copy left no old name outside `vault/Status/History`, changed only
  comments and help text in code, and passed strict Python. After applying it: build and smoke.
  `build/cp-1/resume/rename_docs.py` does it (a dry run without `--apply`). Both PRs it waited on are merged.
- **The licensed Boys core blob** is served by a Cloudflare Worker (`../planck-boys-core/worker/`)
  that proxies the private repo's releases with a fine-grained GitHub PAT. On 2026-12-22 the PAT had
  expired: every fetch returned 404 (`GitHub returned 401` in the body), and every licensed run
  failed once its 7-day blob cache aged out. Renewed the same day; renew it before its next expiry.

## What comes next

**1. The rest of B1 and B2.** B1: separate restricted and unrestricted CC references; the generator emits the type's name, so its emitters and tests move too. B2: slice 2, the functional-dependent DFT rules and the parser's rules, is merged (#253). **Post-HF counterpoise energies from `hartree-fock` before it are Hartree-Fock ones.**

Two things A3 left in the reports: `log_esp_report_dft` and both `log_multipole_report`s still compute what they print, though a report should compute nothing. And the log gate does not compare the `.uvvis.dat` files, only the peak table built from the same spectrum.

H1's gate exposed an older bug, fixed in #247: `assign_mo_symmetry_linear` multiplied the spherical overlap by Cartesian-sized rotation matrices and read out of bounds. The MO symmetry labels of linear molecules in a spherical basis depended on the heap's contents; energies did not. Labels printed by earlier versions for such molecules are unreliable.

**After A3, three algorithm-level changes become possible**, each with its own scope and numerical gates: the `WorkingState` grouping (A2 2c, about 300 references, sooner if a third reused cache appears; the Becke cache is one cache in one function and does not count), immutable configuration ([CALCULATION_STATE_OWNERSHIP.md (CALCULATION_STATE_OWNERSHIP.md#ruled-out)), and merging the RKS/UKS SCF loops with shared HF convergence, which also takes in the per-loop final-check bodies left by `1feea60a`.

**Some work fits in any gap.** B8, structured results from `Calculator::Results`, inherits the older `_cas_*` fields on `Calculator` (the checkpoint reads them) and the non-finite policy of `num` in `results_json.h`. B7 is runtime provisioning. The A4 follow-up is public tensor fields and raw-pointer view lifetimes. B5's leftover is exercising a real fork PR, which needs a second GitHub account. The frame belongs in `DensityProvenance` once a caller reuses a density across a reorientation; none does today. The duplicate archives #224 recorded as left over (libxc and libmsym linked by hand, `basis` and `ecp` named beside a module that brings them) are fixed in #237, which adds `check_link_archives` to the build contracts.

## Working in this repository

`devel` is protected (since 2026-12-14): the required checks are Python contracts and generator oracles, Generated UCC compiler checks, Unlicensed C++ with OpenMP on and off, both licensed builds and Licensed validation; admins are exempt and PRs need not be up to date ([CI.md](CI.md#required-checks-and-fork-pull-requests)). A PR whose last run predates a required check must run again (`gh pr update-branch <n>`). Never base a PR on a branch that is deleted on merge: GitHub closes it instead of retargeting it, as happened to S4's first PR (#232). Merged branches and their worktrees are deleted. `docs/ccgen-optimization-notes` (#206) is outside this work, and `main` is kept.

The host has 8 GB, so run one build or gate chain at a time, with `-j4`. Run long chains under `caffeinate -i` with the machine plugged in: on battery it slept through part of B1's gate, which also makes wall times look like regressions. A run during host sleep can time out CTests at four threads (`planck-hessian-terms` and `planck-rys-box-invariance` did once); rerun alone before calling it a regression. MPI gates and `/usr/bin/time -l` need an unsandboxed shell, and the smoke cases must run one `--case` at a time with stdin from `/dev/null`, or `mpirun` reads the loop's remaining input and the loop stops after one case. The strict Python selection needs `opt_einsum`, which the conda and PySCF environments lack: install `python[test]` in a venv (`pip install -e './python[test]'`). A full `ctest` without `-E '^planck-regression-'` also runs the extended suite (about 21 minutes) and reports the four known `rccsdt` routing failures; CI excludes it.

`HF=1 tests/log_gate.py` selects every `hartree-fock` case; the default selection skips single points and refusals. `dihydrogen_rmp2_ccpvdz` always differs in it, at roundoff and in degenerate natural orbitals: one binary does not reproduce it from run to run either. Any other difference needs an explanation.

Binaries refuse to run outside their configured build directory or an install's `bin`, so keep "before" binaries for the log gate in a `build/<config>/` directory, or record the baseline before rebuilding. Thread-identity checks compare the 17-digit `--json` output, because the 8-decimal `Atom N:` lines hide differences at 1e-16. For mutation gates, apply one edit, rebuild only the target, run its test and restore with `git checkout`; check first that the anchor string is unique (one that matched inside a longer expression failed to compile and was misread as a miss), and afterwards `touch` every mutated file and rebuild before the final gates, because a restore in the same second as the mutated object leaves make thinking the object is current (it once failed `planck-udh-stationary-transfer` on clean source).
