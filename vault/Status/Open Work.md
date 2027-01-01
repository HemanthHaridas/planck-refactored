---
name: Open Work
description: Canonical summary of known gaps, risks, and follow-up work in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, open-work, canonical, roadmap]
---

# Open Work

Rewritten 2027-01-01. This file lists only what is still open. What is done is in
`vault/Status/Completion.md`; measurements and ruled-out routes are in the doc
each item names. When an item closes, delete it here and record it there.

Each section is one piece of work: its items share code, a gate or a machine, and it
has one closing condition. Tags rank importance for routine work (single points,
geometries, frequencies and interaction energies in standard spherical basis sets):
**necessary** (broken or misleading without it), **expected** (has a workaround),
**nice to have**.

Item numbers (2, 7, 8, 12, 13) are stable, because docs and tests cite them. Older
docs also cite section numbers; the table at the end maps those to the letters.

## Overview

| | Section | Tag | Closes when | Waits on |
|---|---|---|---|---|
| A | SCF convergence (item 2) | necessary | 32 waters converge with RKS | more than 8 GB |
| B | Quick decisions and clean-up | expected | the list is empty | four decisions |
| C | Test suite and CI | expected | the full suite runs in CTest, and only stability and convergence checks read the log | one decision |
| D | Analytic Hessians and Raman (item 12) | expected | no HF or KS frequency run needs the semi-numerical Hessian, PCM and VV10 aside | nothing; scoped |
| E | Tight DFT grid (item 13) | expected | meta-GGA and UKS double-hybrid gradients choose their own grid | ≥ 12 GB for its data |
| F | PCM response | expected | PCM is refused nowhere HF and KS run | nothing; not scoped |
| G | CASSCF gradients | expected | SA, RASSCF and RI-CASSCF gradients match PySCF or FD | one decision |
| H | TDDFT and response kernels | expected | TDDFT runs benzene / aug-cc-pVDZ on the laptop | nothing |
| I | Double hybrids (item 8) | expected | cost and memory no longer limit them before the SCF does | nothing |
| J | Coupled cluster: speed | expected | CCSD is within an agreed factor of PySCF, on one node and several | nothing |
| K | Coupled cluster: densities and gradients | nice to have | a CC gradient matches FD | nothing |
| L | Cluster session (item 7) | expected | the three scaling measurements are recorded | cluster time |
| M | SCF, RI and gradient performance | nice to have | current PySCF tables exist and no item beats its threshold | a fresh profile |
| N | Full point-group symmetry | nice to have | every group and reference that can use it does | nothing |
| O | Geometry workflows and counterpoise | nice to have | both binaries run the same workflows | nothing |
| P | Internal design | nice to have | each piece is scoped and built, or declined | its own scope each |
| Q | Waiting upstream | – | the releases exist | others |

**Suggested order:** B and C first: they are small, and C makes every later gate
cheaper. Then D, which is scoped. A goes first as soon as a larger machine is
available; the same session can collect E's data.

**Links between sections**
- E's grid is what lets D's meta-GGA Hessian and I's UKS gradients leave `ultrafine` / V4.
- F's orbital-Hessian term is needed by PCM Raman (D's machinery) and PCM TDDFT (H's).
- L measures what D and I build. None of them waits for it.

## A. SCF convergence (item 2) — necessary

RKS on 32 waters hits `max_cycles`, at 4.8 GB
(`docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`).

1. Reproduce it on the current build, on a larger machine.
2. Then, depending on what that shows: SAD, SOSCF stall, level shift, EDIIS+DIIS.

## B. Quick decisions and clean-up — expected

Small, independent pieces for one or two sittings. Nothing here needs a design.

**Decide, then do**
- `mp2_level_shift` does nothing for MP2. It is parsed, and only the double-hybrid
  gradient checks look at it, to refuse it. Wire it in, or delete it.
- `ccN` keywords: `cc3` runs full CCSDT, which misleads anyone expecting CC3. Refuse
  them, or keep them. If refused, four inputs migrate: `be_rccsdtq_sto3g`,
  `h6_rccsdtq_lambda_sto3g` and two under `investigation/`
  (`docs/CC_APPROXIMATE_MODELS_SCOPE.md`).
- RCCSDT routing: `water_rccsdt_sto3g` and `ch4_rccsdt_sto3g` fail because they expect
  the hand-written solver's log text. Decide which solver `ccsdt` routes to, then fix
  the route or the cases. The generated residual plateaus near 1.7e-10.
- `mp2_use_ri` on an ROHF Hartree-Fock gradient: keep refusing it?

**Delete or retire**
- The `optimization` branch. Everything worth porting is ported
  (`docs/OPTIMIZATION_BRANCH_PORT_SCOPE.md`).
- `PLANCK_CC_INCLUDE_INTERMEDIATES`: the generator ignores it. Refuse it at configure
  time and delete `apply_cse`, which only tests call.
- The FCIQMC probabilistic-spawning option, which has no effect.

**Code**
- Reports should only print. `log_esp_report_dft` and both `log_multipole_report`s
  still compute.
- One rule for reruns at the same geometry. The semi-numerical Hessian uses
  `Results::keep_properties_from`; the final symmetry SCF moves the whole `Results`
  out and back. Check on the way that the symmetry SCF does not leave the optimizer's
  gradient in the old frame beside reoriented coordinates (unverified).
- Record the frame in the density provenance, once a caller reuses a density across a
  reorientation. None does today.
- Audit reversed-shell-pair reconstruction in the explicit-engine and screened gradient
  fallbacks.
- FCI F2: `occupied_orbitals` returns a vector (0.1–0.2 %).
- CASSCF log labels should name the chosen step uniquely (cosmetic).

**Docs**
- 48 docs are still called `_SCOPE`, `_HANDOFF` or `_PLAN`, many of them for finished
  work. `build/cp-1/resume/rename_docs.py` renames 18 of them; it is untracked and
  predates the newer docs, so rehearse it again.
- `docs/INFRASTRUCTURE_HANDOFF.md` is out of date (its "in flight" list is from
  2026-12-23). Keep the R11 record and retire the rest.
- Reconcile two records, without redoing the work: the Auto-table refit (`45ef3cef`)
  and the Boys v1.2.1 re-pin checklist.

## C. Test suite and CI — expected

- **The extended suite outgrew CTest.** `planck-regression-extended` has a 1500 s limit
  and its cases need about 50 minutes; a timeout discards every result. Shard it, and
  have the runner print each result as it finishes.
- **B8, the results record** (`docs/RESULTS_SCHEMA.md`): 295 checks still read the log.
  Some need only moving (the remaining correlated energies, IRC and saddle values, the
  CC dipole). Others need new check forms (FCIQMC error bars, orderings, cross-case
  comparisons). Stability eigenvalues and convergence diagnostics stay on the log.
- **Thread-count identity on Linux at nb ≥ 65.** OpenBLAS threads large products called
  from serial code and may round differently (`docs/INFRASTRUCTURE_HANDOFF.md`, R11).
  No gate covers it. Decide: serial BLAS, or a gate that accepts it.
- **The log gate ignores `.uvvis.dat` files.**
- **B5:** try a real fork PR (needs a second GitHub account); macOS or another compiler
  in CI. The Callgraph Profiling workflow is disabled.

## D. Analytic Hessians and Raman (item 12) — expected

Analytic Hessians cover RHF, UHF, ROHF, RKS and UKS with IR, and RHF Raman. Anything
else uses the semi-numerical Hessian, which is correct but slower. All of this is in
`src/freq/analytic_hessian.cpp` and is gated the same way, against PySCF or the
semi-numerical route (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`).

1. **UHF, then ROHF, Raman:** one Lagrangian derivative for both
   (`docs/OPEN_SHELL_ANALYTIC_RAMAN_SCOPE.md`).
2. **Missing gates:** an ECP radical for UHF and ROHF, and an MPI case for ROHF. The
   code is shared with UHF, but neither is tested.
3. **KS Raman:** the third derivative of E_xc and the nuclear derivative of f_xc.
4. **RI-JK for UHF and KS.** The fitted Hessian is RHF only.
5. **Meta-GGAs:** the second derivative of τ, on `grid ultrafine` only until E closes.
6. **Measure** the KS speedup over the semi-numerical Hessian.

## E. Tight DFT grid (item 13) — expected

Meta-GGA gradients run only on `grid ultrafine`, about twice the default cost. The
default grid failed the orientation audit (benzene M06-L 4.9e-5 Ha/Bohr against a 3e-5
limit). `ultrafine` passes with a 3× margin, so a larger aromatic could fail it too.
Scopes: `docs/META_GGA_SCOPE.md` step 5, `docs/DFT_DEFAULT_GRID_SCOPE.md`.

1. Run anthracene and the other large aromatics (≥ 12 GB).
2. Design V5, a τ-aware pruning rule, and qualify it with a blind holdout
   (`docs/DFT_GRID_CONVERGENCE.md`). The design can start before step 1.
3. Rerun `tests/dft_grid_orientation_audit.py`.
4. Choose the tight grid, V5 or `pyscf-nwchem-2.13@ultrafine`; give it a user-facing
   name and relax `validate_qualified_meta_gga_grid` for it.
5. Re-qualify the UKS double-hybrid gradient on it, on wider fixtures than today's small
   radicals (CH3, HO2, H2O2⁺, up to cc-pVDZ), then choose it automatically. Today those
   gradients need the V4 grid at 135 radial shells.
6. Point sorting and shell prescreening in the AO screening, which cut the cost of
   whichever grid wins.

## F. PCM response — expected

**First: the PCM term of the orbital Hessian.** It enters the singlet channels only, and
it has no scope yet. These wait on it: PCM stability, SOSCF, polarizability, TDDFT and
Raman.

**Independent of it** (`docs/PCM_GEOMETRY.md`), all refused today unless noted:
- ROHF with PCM: validate it in the ROHF SCF first.
- Imaginary-mode following, transition states and the IRC.
- RI-JK gradients, and counterpoise.
- A test of PCM with a meta-GGA: it runs, but no case covers it.
- Cost: tolerance-linked pair screening, and a cheaper φ_el contraction.

## G. CASSCF gradients — expected

`docs/CASSCF_GRADIENTS_SCOPE.md`, in this order:

1. **State-averaged:** the CI-relaxed response in the shared GMRES, gated on PySCF
   `sacasscf`.
2. **RASSCF.** Decide first: optimize the RAS rotations, or add their response.
3. **RI-CASSCF.**

Any optimizer change must rerun the PySCF gates and both
`water_casscf_sa2_sto3g_sad_guess{,_uphill}` cases (`extended`), and keep the plateau
exit. Watch for an OpenMP hang seen once (2026-10-28, `water_cas44_631g`, libgomp on
macOS) and never reproduced; if it recurs, capture `sample <pid>`.

## H. TDDFT and response kernels — expected

1. **Matrix-free TDDFT** (`docs/RYDBERG_ORBITALS_SCOPE.md`). It is dense today: a
   range-separated functional needs two nb⁴ tensors, 28 GB for benzene / aug-cc-pVDZ.
2. **Diffuse-basis cases.** No regression case uses a diffuse basis.
3. **VV10 in the response kernels:** TDDFT, SOSCF, stability, polarizability and Raman
   refuse it by name.
4. Nice to have: resonance Raman, which needs a damped (complex-ω) response.

## I. Double hybrids (item 8) — expected

`docs/DH_IMPLEMENTATION.md`. Their grid is in E and their MPI scaling in L.

1. **The XC-II blocks on their kept AOs** (`docs/DFT_DENSE_AO_RETIREMENT.md`). This is
   the largest cost of a UKS gradient: 59 % of ethyl / 6-31G\*.
2. **Memory:** conventional gradients hold the nb⁴ AO tensor, and UKS holds full T2
   arrays. RI avoids the first.
3. **Response throughput** (O8, §9 of that doc).
4. **IR for MP2 and double hybrids** needs their relaxed dipole.
5. Nice to have: range-separated double-hybrid gradients, solvent, SCS/DOS, meta-GGA
   double hybrids, double-hybrid TDDFT.

## J. Coupled cluster: speed — expected

The residual's own pairwise steps are 62 % / 77 % / 97 % of a CCSD / CCSDT / CCSDTQ
evaluation, so the residual items lead. Re-measure first, so that each step has a
current baseline.

1. **Re-measure:** the ladder against PySCF, with rank 4 on its own
   (`docs/CCGEN_GENERATED_CC_COST.md`), and the cost of a Λ iteration, which was 2.7–3×
   a T iteration before shared sub-builders.
2. **CCSD(T)** (`docs/CCSD_T_SIZE_SCOPE.md`): one large product per contraction outside
   the GEMM helper's OpenMP loops, so BLAS threads it. The isolated products gain 6–12×,
   the loops 1.8×. Settle C's thread-identity question first.
3. **Fold the RCC quadruples by block symmetry.** Only the `aab` triples are folded
   today; UCC folds every block. A static count gives 8.3× fewer quadruples terms and
   4.8× less residual loop volume (o = 10, v = 50). First measure that each sector's T
   residual has the symmetry (done for triples only); then add a value gate like
   `UCCOrbitFoldTests`, and check that every seed and restart path keeps it.
4. **Merge rank-4 `t2` reads.** The "Y no larger than A" guard in `factorize.py`
   rejected 6,115 merges at CCSDTQ (counted before `54da0a50`). Replace it with a memory
   bound (`docs/CCGEN_INTERMEDIATE_MEMORY_LOCALITY.md`), with a value gate.
5. **Free each intermediate after its last reader.** Peak memory is the sum of all
   footprints today.
6. **MPI** (`docs/CC_MPI_SCOPE.md`): the CCSD residual (M1); split memory (M2) only once
   a node saturates.
7. **R2c:** combine the four dependent `W_t2v_oovv` builders (≤ 1.06×).

Recursive operator definitions were measured on 2026-12-27 and are not worth doing.

**Generator correctness,** best done beside the steps above because they edit the same code:
- **UCC gates** (`docs/CCGEN_UCC_ORBIT_FOLD.md`): amplitude antisymmetry, `wick`-engine
  coverage, spin-resolved `tensor_symmetries`, a dressed-against-undressed timing, and
  the order-576 symmetrize pass on a larger system.
- **Factorizer tie-break,** so output does not depend on term order
  (`docs/CCGEN_RED_TESTS.md`).
- **Parallel generation differs from serial.** Serial is correct, and the parallel test
  is an `expectedFailure`.
- **Hand-written tensor DIIS is fragile.** Review the small Be rank-4 reference offset
  before changing its pin.

## K. Coupled cluster: densities and gradients — nice to have

1. **A density gate at rank ≥ 3** (`docs/CC_LAMBDA_SCOPE.md`).
2. **ESP and charges from the CC density.** No new theory.
3. **The 2-RDM, then the CC gradient** (`docs/CC_TWO_RDM_SCOPE.md`).

Separate research lines, which do not hold this section open:
- **Higher (T)-type corrections** (`docs/CCSDT_Q_SCOPE.md`): the non-Λ projections
  generate already; their gates need CFOUR or MRCC values.
- **κ-response engine** (`docs/KAPPA_RESPONSE_ENGINE_SCOPE.md`): not started. K0, an
  algebraic oracle for `OrbitalHessian`, stands alone and would also check D and F.

## L. Cluster session (item 7) — expected

Runbook: `tests/benchmarks/CLUSTER_RUNBOOK.md`.

- **Item 7, frequencies** (`docs/FREQUENCY_CLOSURE_SCOPE.md` piece D): semi-numerical and
  analytic on one and two nodes, a 30–40-atom C1 molecule both ways, and the analytic
  path's memory.
- **Double-hybrid gradients:** MPI scaling (`docs/DH_GRADIENT_PARALLEL_SCOPE.md`).
  Results match serial; the speedup is not measured.
- **FCIQMC walker scan** on CAS(12,13)
  (`tests/inputs/exploratory/fciqmc/cr2_cas12_13_walkers_*.hfinp`;
  `docs/FCIQMC_SCALING_INVESTIGATION.md`). The Cr₂ CAS(12,18) projections sit
  0.165–0.231 Eh above the variational bound. Open side questions: a −4 mEh offset on
  CAS(12,10), and a shift error bar 2–6× the seed spread.

If the nodes have the memory, run A's step 1 and E's step 1 in the same session.

## M. SCF, RI and gradient performance — nice to have

None of these affects correctness. Start with the measurement, then take only what it
supports.

1. **Measure:** rerun the Planck-against-PySCF tables (`docs/SCF_VS_PYSCF.md`), and
   publish a benchmark from them (`docs/PYSCF_BENCHMARK_SCOPE.md`, not started).
2. **SCF and ERI:** an incremental KS J/K build, as Hartree-Fock has; G0, R1b, C5 and F3,
   each behind its stated threshold (`docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`); shell-pair
   granularity B-4, C, then E (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`).
3. **RI** (`docs/RI_KERNEL_PERFORMANCE.md`): keep the unpacked `B_Q` between Fock builds
   (~8 %), use its sparsity on extended systems, screen the 3c integrals (K2), drop
   redundant primitives in the `-RIFIT` files, and split the memory over ranks
   (`docs/RI_MPI_SCOPE.md` M2).
4. **Gradients** (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`): block density screening, a
   stored-ERI UMP2 response, and bra-shell batches in place of MP2's nb⁴ pair density.
5. **LAPACK `dsyevd`** for large matrices (`docs/ERI_FOCK_BLAS_SCOPE.md` B3), once a run
   at nb ≳ 1000 shows diagonalization in the phase timer.

## N. Full point-group symmetry — nice to have

- D∞h, C∞v and Kh detect the group but do not use the full-group ERI reduction.
- ROHF in full-symmetry direct SCF (needs a design).
- Symmetry-unique storage of the conventional ERI tensor.
- One copy of the full-group AO transform (`group_operations.cpp`, `mo_symmetry.cpp`).
- Tests: the spherical ladder stops at NH3 and CH4.

## O. Geometry workflows and counterpoise — nice to have

- Imaginary-mode following in `planck-dft` (refused by name).
- Reaction paths: a rotation-invariant sign rule and spherical test cases
  (`docs/IRC_SCOPE.md`, "Not done").
- Counterpoise with more than two fragments, and counterpoise gradients and geometry
  optimization. Under PCM: see F.
- HF-D3 and modified D3 damping (`docs/DISPERSION_D3.md`).

## P. Internal design — nice to have

Each needs its own scope and gates (`docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md`), and
each can be declined.

- The `WorkingState` grouping, and immutable configuration.
- One KS SCF loop, with convergence shared with HF. Worth doing before A's fixes if they
  would otherwise be written twice.
- **B7:** runtime provisioning.
- **A4:** public tensor fields and raw-pointer view lifetimes still rely on the caller.
- A spin-polarized inactive core in ROHF CASSCF/RASSCF.

## Q. Waiting upstream

- **PySCF's DFT gradient is wrong on ECP and ghost atoms** before 2.15.1, and 2.15.1,
  the newest release, has no macOS arm64 wheel (pyscf/pyscf#3659, open). At the next
  release, compare the references without the patch, drop
  `patch_pyscf_grid_response_radii`, and pin the version
  (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`).
- **pyscf-dispersion has no arm64 macOS wheel** (pyscf/dispersion#14, open). Once it
  does, the D3 references can drop their hand-built library.
- **libxc stays at 7.1.2,** the version PySCF runs. Revisit when PySCF moves
  (`docs/LIBXC_MIGRATION_SCOPE.md`).
- **HSE06 energy finite differences are unreliable.** libxc's wPBEh jumps by 5.15e-4 at
  s = 1; the analytic gradient is right (`docs/WPBEH_S_SCALING_SCOPE.md`). A smooth wPBEh
  of our own is worth it only if someone needs those differences.

## Not planned

ROHF-CC gradients; a spin-adapted ROHF response
(`docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md` Q3); Laplacian-dependent functionals,
until someone wants one; more CASSCF energy speed (1.3× behind PySCF on water cc-pVTZ
C2v, accepted).

## Old section numbers

| Was | Now | Was | Now |
|---|---|---|---|
| §1 ROHF | D, F, N, P | §8 Spectroscopy, TDDFT, dispersion | H, I, O |
| §2 Double hybrids | I, E, L | §9 SCF robustness | A |
| §3 Coupled cluster | J, K, B | §10 BSSE and workflows | O, F, M, N |
| §4 Hessians, frequencies | D, L | §11 Build, tests, docs | C, B, N, P, M |
| §5 Tight grid | E, H, F | §12 Decisions, external | B, Q |
| §6 CASSCF | G | §13 Performance | M, L, E, I, B |
| §7 Solvation | F | §14 Maintenance | B, N |
