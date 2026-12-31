---
name: Open Work
description: Canonical summary of known gaps, risks, and follow-up work in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, open-work, canonical, roadmap]
---

# Open Work

Rewritten 2026-12-31. This file lists only what is still open. What is done is in
`vault/Status/Completion.md`; measurements and ruled-out routes are in the doc
each item names. When an item closes, delete it here and record it there.

Section numbers and item numbers (2, 7, 8, 12, 13) are stable, because docs and
tests cite them. Numbers not listed below are closed. Tags rank importance for
routine work (single points, geometries, frequencies and interaction energies in
standard spherical basis sets): **necessary** (broken or misleading without it),
**expected** (has a workaround), **nice to have**.

## Where to start

| Order | Chain | Next step | Waits on |
|---|---|---|---|
| 1 | §4 Analytic Hessians (item 12) | UHF, then ROHF, analytic Raman | nothing; scoped |
| 2 | §13 The `optimization` port | finish the last two steps on `perf/optimization-port` | nothing |
| 3 | §6 CASSCF gradients | state-averaged gradient | nothing |
| 4 | §5 Tight DFT grid (item 13) | design V5 | its qualification runs need ≥ 12 GB |
| 5 | §7 PCM response | the PCM term of the orbital Hessian | nothing; not scoped |

§9 (SCF robustness) is the only **necessary** item. It is not in the table because
it cannot be reproduced on the 8 GB laptop.

**In review:** #303, visualizer parsing fixes.

**Waiting on hardware**

| Item | Needs |
|---|---|
| 2. SCF robustness (§9) | more than 8 GB |
| 13. Large-aromatic grid data (§5) | ≥ 12 GB |
| 7. Frequency scaling (§4) and double-hybrid MPI scaling (§2) | cluster time |
| FCIQMC walker scan (§13) | off the laptop |

**Waiting on a decision**

- `mp2_level_shift`: wire it in, or delete it (§12).
- `ccN` keywords: refuse them, or keep them (§3).
- RASSCF gradient: optimize the RAS rotations, or add their response (§6).
- `mp2_use_ri` on an ROHF Hartree-Fock gradient: keep refusing it? (§11)
- A smooth wPBEh for HSE06: is it ever needed? (§12)
- Thread-count identity on Linux: serial BLAS, or a gate that accepts it (§11).

**Waiting upstream:** a PySCF release with a macOS arm64 wheel, and a working
pyscf-dispersion wheel for macOS (§12).

## 1. ROHF — nice to have

- **Gates:** an ECP radical and an MPI case for the analytic ROHF Hessian. Both
  paths are shared with UHF, but neither is tested for ROHF.
- **ROHF PCM** is refused. It needs PCM validated in the ROHF SCF, then the PCM
  response term (§7).
- **Separate designs:** a spin-polarized inactive core in ROHF CASSCF/RASSCF, and
  ROHF in full-symmetry direct SCF.

Analytic ROHF Raman is in §4. ROHF-CC gradients are out of scope, and a
spin-adapted ROHF response is not recommended
(`docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md` Q3).

## 2. Double hybrids (item 8) — expected

- **MPI scaling** of the gradients (cluster). Results match serial; the speedup is
  not measured (`docs/DH_GRADIENT_PARALLEL_SCOPE.md`).
- **Automatic grid choice** for UKS gradients, which need the V4 grid at 135
  radial shells today. It waits on the tight grid (§5 step 5).
- **Wider UKS fixtures.** The gradient is qualified on small radicals only (CH3,
  HO2, H2O2⁺), up to cc-pVDZ.
- **Memory:** conventional gradients hold the nb⁴ AO tensor, and UKS holds full T2
  arrays. RI avoids the first.
- **Response throughput** (O8, `docs/DH_IMPLEMENTATION.md` §9).
- Nice to have: range-separated double-hybrid gradients, solvent, SCS/DOS,
  meta-GGA double hybrids, double-hybrid TDDFT.

## 3. Coupled cluster and ccgen

### Speed, in order

The residual's own pairwise steps are 62 % / 77 % / 97 % of a CCSD / CCSDT /
CCSDTQ evaluation, so the residual items lead.

1. **CCSD(T)** (`docs/CCSD_T_SIZE_SCOPE.md`; water dimer / cc-pVTZ ~33 s): one
   large product per contraction outside the GEMM helper's OpenMP loops, so BLAS
   threads it. The isolated products gain 6–12×, the loops 1.8×.
2. **Fold the RCC quadruples by block symmetry.** Only the `aab` triples are folded
   today; UCC folds every block. A static count gives 8.3× fewer quadruples terms
   and 4.8× less residual loop volume (o = 10, v = 50). First measure that each
   sector's T residual has the symmetry (done for triples only); then add a value
   gate like `UCCOrbitFoldTests`, and check that every seed and restart path keeps
   it.
3. **Merge rank-4 `t2` reads.** The "Y no larger than A" guard in `factorize.py`
   rejected 6,115 merges at CCSDTQ (counted before `54da0a50`). Replace it with a
   memory bound (`docs/CCGEN_INTERMEDIATE_MEMORY_LOCALITY.md`), with a value gate.
4. **Re-measure:** the ladder against PySCF, with rank 4 on its own
   (`docs/CCGEN_GENERATED_CC_COST.md`), and the cost of a Λ iteration, which was
   2.7–3× a T iteration before shared sub-builders.
5. **MPI** (`docs/CC_MPI_SCOPE.md`): the CCSD residual (M1); split memory (M2) only
   once a node saturates.
6. **Free each intermediate after its last reader.** Peak memory is the sum of all
   footprints today.
7. **R2c:** combine the four dependent `W_t2v_oovv` builders (≤ 1.06×).

Recursive operator definitions were measured on 2026-12-27 and are not worth doing:
at most 2.4 % of an evaluation, and about 0 at CCSDTQ.

### Methods

- **The CC gradient,** in order: a density gate at rank ≥ 3
  (`docs/CC_LAMBDA_SCOPE.md`), then the 2-RDM (`docs/CC_TWO_RDM_SCOPE.md`).
- **ESP and charges from the CC density** need no new theory.
- **Higher (T)-type corrections** (`docs/CCSDT_Q_SCOPE.md`): the non-Λ projections
  generate already; their gates need CFOUR or MRCC values.
- **κ-response engine** (`docs/KAPPA_RESPONSE_ENGINE_SCOPE.md`): not started. K0, an
  algebraic oracle for `OrbitalHessian`, stands alone.
- **`ccN` keywords** (`docs/CC_APPROXIMATE_MODELS_SCOPE.md`): `cc3` runs full CCSDT,
  which misleads anyone expecting CC3. If they are refused, four inputs migrate:
  `be_rccsdtq_sto3g`, `h6_rccsdtq_lambda_sto3g` and two under `investigation/`.
- **RCCSDT routing.** `water_rccsdt_sto3g` and `ch4_rccsdt_sto3g` fail: they expect
  the hand-written solver's log text. Decide which solver `ccsdt` routes to, then
  fix the route or the cases. The generated residual plateaus near 1.7e-10.

### ccgen housekeeping

- **Retire `PLANCK_CC_INCLUDE_INTERMEDIATES`.** The generator ignores it. Refuse it
  at configure time and delete `apply_cse`, which only tests call.
- **UCC gates** (`docs/CCGEN_UCC_ORBIT_FOLD.md`): amplitude antisymmetry,
  `wick`-engine coverage, spin-resolved `tensor_symmetries`, a
  dressed-against-undressed timing, and the order-576 symmetrize pass on a larger
  system.
- **Factorizer tie-break,** so output does not depend on term order
  (`docs/CCGEN_RED_TESTS.md`).
- **Parallel generation differs from serial.** Serial is correct, and the parallel
  test is an `expectedFailure`.
- **Hand-written tensor DIIS is fragile.** Review the small Be rank-4 reference
  offset before changing its pin.

## 4. Analytic Hessians and frequencies (items 12 and 7) — expected

Analytic Hessians cover RHF, UHF, ROHF, RKS and UKS with IR, and RHF Raman. Anything
else uses the semi-numerical Hessian, which is correct but slower. Left
(`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`):

1. **UHF, then ROHF, Raman** (`docs/OPEN_SHELL_ANALYTIC_RAMAN_SCOPE.md`).
2. **KS Raman:** the third derivative of E_xc and the nuclear derivative of f_xc.
3. **RI-JK for UHF and KS.** The fitted Hessian is RHF only.
4. **Meta-GGAs:** the second derivative of τ, on `grid ultrafine` only until §5
   closes.

Also open: an ECP-radical gate, and the KS speedup over the semi-numerical Hessian,
which has not been measured.

**7. Frequency scaling** (cluster; `docs/FREQUENCY_CLOSURE_SCOPE.md` piece D):
semi-numerical and analytic on one and two nodes, a 30–40-atom C1 molecule both
ways, and the analytic path's memory. Runbook: `tests/benchmarks/CLUSTER_RUNBOOK.md`.

## 5. The tight DFT grid (item 13) — expected

Meta-GGA gradients run only on `grid ultrafine`, about twice the default cost. The
default grid failed the orientation audit (benzene M06-L 4.9e-5 Ha/Bohr against a
3e-5 limit). `ultrafine` passes with a 3× margin, so a larger aromatic could fail it
too. Scopes: `docs/META_GGA_SCOPE.md` step 5, `docs/DFT_DEFAULT_GRID_SCOPE.md`.

1. Run anthracene and the other large aromatics (≥ 12 GB).
2. Design V5, a τ-aware pruning rule, and qualify it with a blind holdout
   (`docs/DFT_GRID_CONVERGENCE.md`). The design can start before step 1.
3. Rerun `tests/dft_grid_orientation_audit.py`.
4. Choose the tight grid, V5 or `pyscf-nwchem-2.13@ultrafine`; give it a
   user-facing name and relax `validate_qualified_meta_gga_grid` for it.
5. Re-qualify the UKS double-hybrid gradient on it, then choose it automatically
   (§2).

**Other meta-GGA gaps:** VV10 in the response kernels (TDDFT, SOSCF, stability,
polarizability, Raman), refused by name; no case runs PCM with a meta-GGA;
Laplacian-dependent functionals stay refused until someone wants one.

## 6. CASSCF

**Gradients beyond a single state** (`docs/CASSCF_GRADIENTS_SCOPE.md`), in order:
state-averaged (the CI-relaxed response in the shared GMRES, gated on PySCF
`sacasscf`), RASSCF (needs the decision above), RI-CASSCF.

- **An OpenMP hang seen once** (2026-10-28, `water_cas44_631g`, libgomp on macOS)
  and never reproduced. If it recurs, capture `sample <pid>`.
- **Any optimizer change** must rerun the PySCF gates and both
  `water_casscf_sa2_sto3g_sad_guess{,_uphill}` cases (`extended`), and keep the
  plateau exit.
- Speed stopped at 1.3× behind PySCF on water cc-pVTZ C2v, which was accepted.

## 7. Solvation

**The PCM term of the orbital Hessian** is the root. PCM stability, SOSCF,
polarizability, TDDFT, Raman and ROHF PCM (§1) all wait on it. It enters the singlet
channels only.

Independent of it (`docs/PCM_GEOMETRY.md`): PCM with imaginary-mode following,
transition states and the IRC, and RI-JK gradients under PCM, all refused today;
tolerance-linked pair screening; a cheaper φ_el contraction.

## 8. Spectroscopy, TDDFT and dispersion

- **Matrix-free TDDFT** (`docs/RYDBERG_ORBITALS_SCOPE.md`), then diffuse-basis
  cases. TDDFT is dense today: a range-separated functional needs two nb⁴ tensors,
  28 GB for benzene / aug-cc-pVDZ. No regression case uses a diffuse basis.
- **IR for MP2 and double hybrids** needs their relaxed dipole.
- **Resonance Raman** needs a damped (complex-ω) response.
- Nice to have: HF-D3 and modified D3 damping (`docs/DISPERSION_D3.md`).

## 9. SCF robustness (item 2) — necessary

RKS on 32 waters hits `max_cycles`, at 4.8 GB. First reproduce it on the current
build, on a larger machine. Then, depending on what that shows: SAD, SOSCF stall,
level shift, EDIIS+DIIS (`docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`).

## 10. BSSE and workflows — nice to have

- **Counterpoise:** more than two fragments, gradients and geometry optimization,
  and under PCM (refused today).
- **Imaginary-mode following** in `planck-dft` (refused by name).
- An incremental KS J/K build, as Hartree-Fock has.
- Symmetry-unique storage of the conventional ERI tensor.
- **Reaction paths:** a rotation-invariant sign rule and spherical test cases
  (`docs/IRC_SCOPE.md`, "Not done").

## 11. Build, infrastructure and tests

**Tests and CI**
- **`planck-regression-extended` outgrew its 1500 s CTest limit.** Its 514 cases
  took about 50 minutes of case time in two parallel shards (2026-12-31), and a
  timeout discards every result. Shard it, or raise the limit; have the runner
  print each result as it finishes.
- **Thread-count identity on Linux at nb ≥ 65.** OpenBLAS threads large products
  called from serial code and may round differently
  (`docs/INFRASTRUCTURE_HANDOFF.md`, R11). No gate covers it.
- **B8, the results record** (`docs/RESULTS_SCHEMA.md`): 295 checks still read the
  log. Some need only moving (the remaining correlated energies, IRC and saddle
  values, the CC dipole). Others need new check forms (FCIQMC error bars,
  orderings, cross-case comparisons). Stability eigenvalues and convergence
  diagnostics stay on the log.
- **B5:** try a real fork PR (needs a second GitHub account); macOS or another
  compiler in CI. The Callgraph Profiling workflow is disabled.
- **Full symmetry:** D∞h, C∞v and Kh do not use the full-group ERI reduction, and
  the spherical test ladder stops at NH3 and CH4.
- **The log gate ignores `.uvvis.dat` files.**
- **A published benchmark against PySCF** (`docs/PYSCF_BENCHMARK_SCOPE.md`): not
  started.

**Design** (`docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md`)
- Three pieces, each needing its own scope and gates: the `WorkingState` grouping,
  immutable configuration, and one KS SCF loop with shared HF convergence.
- **B7:** runtime provisioning.
- **A4:** public tensor fields and raw-pointer view lifetimes still rely on the
  caller.

**Docs**
- **Names.** 48 docs are still called `_SCOPE`, `_HANDOFF` or `_PLAN`, many of them
  for finished work. `build/cp-1/resume/rename_docs.py` renames 18 of them; it is
  untracked and predates the newer docs, so rehearse it again.
- **`docs/INFRASTRUCTURE_HANDOFF.md` is out of date** (its "in flight" list is from
  2026-12-23). Keep the R11 record and retire the rest.

## 12. Correctness decisions and external dependencies

- **`mp2_level_shift` does nothing for MP2.** It is parsed, and only the
  double-hybrid gradient checks look at it, to refuse it.
- **HSE06 energy finite differences are unreliable.** libxc's wPBEh jumps by 5.15e-4
  at s = 1. The analytic gradient is right (`docs/WPBEH_S_SCALING_SCOPE.md`).
- **PySCF's DFT gradient is wrong on ECP and ghost atoms** before 2.15.1, and 2.15.1,
  the newest release, has no macOS arm64 wheel (pyscf/pyscf#3659, open). At the next
  release, compare the references without the patch, drop
  `patch_pyscf_grid_response_radii`, and pin the version
  (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`).
- **pyscf-dispersion has no arm64 macOS wheel** (pyscf/dispersion#14, open). Once it
  does, the D3 references can drop their hand-built library.
- **libxc stays at 7.1.2,** the version PySCF runs. Revisit when PySCF moves
  (`docs/LIBXC_MIGRATION_SCOPE.md`).

## 13. Performance (non-CC)

None of these affects correctness. Take one up only with a current profile.

- **The `optimization` port.** Seven changes (#239–#246) were merged into an old branch
  and never reached `devel`. Two are superseded (by #272 and #302). The rest are being
  ported on `perf/optimization-port`; the plan and measurements are in
  `docs/OPTIMIZATION_BRANCH_PORT_SCOPE.md` on that branch. Ported there:
  range-separated hybrids on the block kernels (benzene HSE06 / 6-31G\* gradient
  109 → 11 s), incremental Davidson products (FCI 2–3×), J and K in one pass for hybrid
  KS (up to 1.5×), RI-K and the CC contraction helper. Left: measure the UKS
  double-hybrid response, cut the memory CC setup needs (the water dimer CCSD(T) run
  peaks at 3.75 GB, not the 1.43 GB of its iterations), and run the full suite. Then
  delete `optimization`.
- **DFT:** point sorting and shell prescreening in the AO screening
  (`docs/DFT_DEFAULT_GRID_SCOPE.md`); the double-hybrid XC-II blocks on their kept
  AOs (`docs/DFT_DENSE_AO_RETIREMENT.md`).
- **SCF and ERI:** rerun the Planck-against-PySCF tables (`docs/SCF_VS_PYSCF.md`);
  G0, R1b, C5 and F3, each behind its stated threshold
  (`docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`); redundant primitives in the `-RIFIT`
  files; shell-pair granularity B-4, C, then E
  (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`).
- **RI** (`docs/RI_KERNEL_PERFORMANCE.md`): keep the unpacked `B_Q` between Fock
  builds (~8 %), use its sparsity on extended systems, screen the 3c integrals
  (K2), and split the memory over ranks (`docs/RI_MPI_SCOPE.md` M2).
- **Gradients** (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`): block density screening,
  a stored-ERI UMP2 response, and bra-shell batches in place of MP2's nb⁴ pair
  density.
- **LAPACK `dsyevd`** for large matrices (`docs/ERI_FOCK_BLAS_SCOPE.md` B3), once a
  run at nb ≳ 1000 shows diagonalization in the phase timer.
- **FCI F2:** `occupied_orbitals` returns a vector (0.1–0.2 %).
- **FCIQMC** (`docs/FCIQMC_SCALING_INVESTIGATION.md`): the Cr₂ CAS(12,18)
  projections sit 0.165–0.231 Eh above the variational bound. Next is the walker
  scan on CAS(12,13)
  (`tests/inputs/exploratory/fciqmc/cr2_cas12_13_walkers_*.hfinp`). Open side
  questions: a −4 mEh offset on CAS(12,10), and a shift error bar 2–6× the seed
  spread. The probabilistic-spawning option has no effect and can go.

## 14. Maintenance

- **Reports should only print.** `log_esp_report_dft` and both
  `log_multipole_report`s still compute.
- **Deduplicate** the full-group AO transform (`group_operations.cpp`,
  `mo_symmetry.cpp`).
- **Audit** reversed-shell-pair reconstruction in the explicit-engine and screened
  gradient fallbacks.
- **One rule for reruns at the same geometry.** The semi-numerical Hessian uses
  `Results::keep_properties_from`; the final symmetry SCF moves the whole `Results`
  out and back. Check on the way that the symmetry SCF does not leave the
  optimizer's gradient in the old frame beside reoriented coordinates (unverified).
- **Record the frame in the density provenance** once a caller reuses a density
  across a reorientation. None does today.
- **CASSCF log labels** should name the chosen step uniquely (cosmetic).
- **Two records to reconcile, not redo:** the Auto-table refit (`45ef3cef`) and the
  Boys v1.2.1 re-pin checklist.
