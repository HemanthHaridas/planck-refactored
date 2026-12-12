---
name: Completion Status
description: Canonical summary of what is implemented and validated in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, completion, validated, canonical]
---

# Completion Status

Last updated: 2026-12-08

What Planck can do today and how each piece is validated. What remains is in
`vault/Status/Open Work.md`. How each piece landed (the dated log, with its
measurements, lessons and ruled-out routes) is archived in
[the completion log](History/Completion%20log%20through%202026-11-29.md).
Each subsystem's answer doc in `docs/` holds its design and evidence.

## At a glance

| Area | Status |
|---|---|
| SCF | RHF, UHF, ROHF; DIIS, SOSCF (not ROHF), level shift; stability analysis and following (not ROHF); SAD and H_core guesses; checkpoint restart and cross-basis projection |
| Integrals | OS, HGP, Rys and Auto engines, direct and conventional; full point-group ERI reduction; ECPs through libecpint; deterministic at any thread count |
| Basis | Cartesian and spherical through L = 6; Pople, Dunning, def2 with ECPs |
| RI | RI-JK (HF and DFT) and RI-MP2: energies, gradients, geomopt, frequencies, SOSCF and stability, range-separated included |
| MP2 | RMP2/UMP2 energies, gradients, geomopt and frequencies, Cartesian and spherical; ROMP2 energies; no frozen-core gradients |
| Coupled cluster | RCCSD … RCCSDTQ, arbitrary-order RCC/UCC (generated), CCSD(T) and UCCSD(T), Λ-CC and unrelaxed 1-RDM; no ROHF CC |
| Multireference | FCI, CASSCF, SA-CASSCF, RASSCF from RHF or ROHF; FCIQMC (validated through N2/STO-3G) |
| Gradients | analytic for HF, MP2, RI-MP2, KS, PCM, ECP, global double hybrids; semi-numerical frequencies; IC-BFGS and L-BFGS geomopt |
| DFT | LDA, GGA, global and range-separated hybrids, double hybrids; meta-GGAs (energies, gradients, geomopt, frequencies, TDDFT, SOSCF, stability, polarizability); VV10 (energies, gradients); D3 and D4; TDDFT |
| Solvation | C-PCM (SWIG) energies, gradients, geomopt and frequencies for HF and KS |
| BSSE | ghost atoms and two-fragment counterpoise for HF and KS |
| Parallel | OpenMP throughout; MPI for direct SCF, conventional ERI builds and RI; Eigen products on BLAS |
| CI | Licensed Linux rank-3/rank-4 gate; early unlicensed Python, compiler, and serial/OpenMP jobs; all green on hosted Ubuntu since the 2026-12-09 merge; fork PRs and required checks not yet qualified |

## How things are validated

- **PySCF gates.** Most features are pinned against PySCF (2.12–2.15) on the
  same basis, read from Planck's own GBS files, to every printed digit or to
  a stated tolerance. References and their scripts live in `tests/pyscf/`.
- **FD gates** where no external reference exists (double-hybrid gradients,
  RI-MP2 gradients): Planck's gradient against Planck's own energy finite
  differences.
- **Regression suite** (`tests/run_regressions.py`, `tests/regression_cases.json`):
  `core` 254 cases, plus `smoke` and `extended`. The four
  `{h2,lih,water,ch4}_rccsdt_sto3g` cases fail on routing, a known defect.
- **Unit tests** (`ctest`, `planck-*`): run with live asserts in every build
  type.
- **Refusals.** Unsupported combinations exit with a message naming the
  feature, and many are gated as `*_rejected` cases.

## SCF

- **RHF, UHF and ROHF** with DIIS (`src/scf/scf.cpp`). The DIIS solve drops
  the oldest vector only on genuine breakdown (`solve_diis_coefficients`,
  `planck-diis-conditioning`). Convergence requires ΔE, ΔP and the DIIS
  error; converged orbitals come from the true Fock, not the extrapolated one.
- **ROHF orbital energies** are the canonical per-spin Fock diagonals, equal to
  PySCF `Cᵀ Fα C`.
- **Guesses:** H_core (default) and SAD. SAD scales the raw atomic density to
  the electron count and works with full point-group symmetry. Both binaries
  warn when an open-shell run starts from H_core without a stability check.
- **Checkpoint restart** (`guess read|density|full`), same-basis and
  cross-basis (Löwdin projection), Cartesian and spherical, with ECP cores
  checked (`SCF::project_checkpoint_density`, checkpoint v9).
- **SOSCF** for RHF, UHF, RKS and UKS (`docs/SOSCF.md`, `SOSCF_UHF.md`,
  `SOSCF_DFT.md`): augmented Hessian on the CASSCF CIAH solver, as a window
  that hands back to DIIS or runs to convergence. HF uses the matrix-free
  orbital Hessian (`Correlation::OrbitalHessian`); KS uses an analytic f_xc
  Hessian product (LDA, GGA, all global and range-separated hybrids). PCM and
  SAO fall back to DIIS with a warning.
- **Stability analysis and following** (`docs/KS_STABILITY.md`): RHF
  (internal, complex, RHF→UHF triplet), UHF (spin-conserving internal),
  RKS (RKS→RKS, RKS→UKS) and UKS, Cartesian and spherical. Eigenvalues match
  PySCF; follows reach PySCF's broken-symmetry or ground-state solutions.
- **Symmetry:** point-group detection, MO irrep labels, SAO-blocked
  diagonalization.
- **Properties:** Mulliken, Löwdin, Mayer bond orders (open shell with the
  correct factor of 2), dipole, quadrupole, ESP and fitted charges
  (Cartesian and spherical).
- **Finite electric field** (`electric_field` in `%begin_geom`, a.u.):
  single-point energies in both binaries, symmetry off. RHF, UHF, RKS and
  UKS are gated (−dE/dF against the analytic dipole, `docs/IR_RAMAN_SPECTRA.md`
  step 1). Post-HF methods read the same H_core but are not gated in a
  field. No field gradients.
- **Static polarizability** (`polarizability .true.`): RHF and UHF by
  CPHF on the SCF's own orbital Hessian, RKS and UKS by CPKS on the
  spin-conserving KS (A + B) (LDA, GGA, global and range-separated
  hybrids), Cartesian and spherical. Equal to `pyscf-properties` to every
  printed digit (KS on the same grid) and to dipole finite differences.
  Not ROHF, PCM or double hybrids.
- **IR and Raman** (`docs/IR_RAMAN_SPECTRA.md`): IR intensities on every HF and
  KS frequency run; Raman activities and depolarization ratios with
  `raman .true.`; α(ω) from the (A + B)/(A − B) response pair and Stokes
  cross-sections with `laser_wavelength`. RHF, UHF, RKS, UKS (hybrids,
  range-separated, RI-JK), Cartesian and spherical, symmetry and MPI.
  Equal to the same analysis from PySCF quantities to ≤ 5e-5 km/mol and
  ≤ 1.4e-5 Å⁴/amu; α(ω) to `pyscf-properties` to 1e-8.

## Integrals

- **Engines** (`src/integrals/`): Obara–Saika, Head-Gordon–Pople, Rys and
  Auto. Auto chains closed forms (L ≤ 3), a 2D Rys block kernel and the HGP
  block kernel per shell-quartet class. HGP handles Coulomb, long-range and
  short-range kernels natively everywhere, gated OS↔HGP on SCF energies,
  gradients and geomopt.
- **Fock builds:** a fused direct loop that digests whole blocks, with
  incremental builds and density-weighted screening that switches off for the
  SCF tail. Memory-direct J and K for KS.
- **Determinism:** the fused Fock loop, FCI sigma build, DFT grid phases and
  RDM reductions sum in fixed order and give identical results at any thread
  count.
- **Full point-group ERI reduction** for direct RHF/UHF, Cartesian and
  spherical (D3h and Oh in practice; D∞h, C∞v and Kh detect the group without
  the reduction). Gated through Td, Oh and D3h against PySCF.
- **Rys roots and weights**: Chebyshev fits plus asymptote, n ≤ 13
  (`planck-rys-roots`).
- **Boys function**: out-of-tree licensed core v1.2.1, max relative error
  1.45e-13 against mpmath (orders 0–59).
- **Basis reading** drops redundant primitives of Dunning general
  contractions (as PySCF does) and matches file names case-insensitively.
- **ECP integrals** (`docs/DEF2_ECP.md`): libecpint v1.1.0, one shared engine
  across threads; H_core is always V_ne + U_ECP (`_compute_potential`).
- **Point-charge integrals** (V_ne, PCM, ESP) are built per shell pair with
  batched Boys calls.

## Basis sets

- **Spherical harmonics** in every SCF, post-HF, DFT, gradient, frequency and
  property path. Spherical gradients lift working-basis matrices to Cartesian
  at the derivative skin (`to_cartesian`, `to_working`). The f/g/h transforms
  are harmonic-pure (`tests/spherical_transform.cpp`) and match PySCF on
  cc-pVTZ/QZ/5Z; cc-pV6Z (i shells) matches by hand.
- **def2 with ECPs** (Rb onward): SCF, MP2, CC, CASSCF, DFT, TDDFT,
  gradients, geomopt and frequencies, checkpoint and FCIDUMP. Gated on HI,
  AgCl, PdCO, AuH·H2O, ZnCl2 to ≤ 1e-9 Eh. Electron counts everywhere use
  `total_nuclear_charge()` (Z − n_core, ghosts excluded).

## Resolution of the identity (`docs/RI_JK_ROUTINE.md`)

- **RI-JK** for RHF, UHF, ROHF, RKS and UKS (pure, global and range-separated
  hybrids), Cartesian and spherical, with JKFIT and RIFIT auxiliary sets; the
  auxiliary basis follows `basis_type`. Equal to PySCF density fitting to
  every printed digit.
- **RI-JK derivatives:** HF and KS gradients, geomopt and frequencies,
  Cartesian and spherical, range-separated functionals included (each
  exchange term differentiated in its own attenuated fit; step 18). The RHF
  analytic Hessian under RI-JK: `docs/RI_JK_HESSIAN.md`.
- **RI-JK SOSCF and stability** use the fitted operator, attenuated fits
  included.
- **RI kernels** (`docs/RI_KERNEL_PERFORMANCE.md`): the 3c/2c integrals and
  derivatives run on the HGP block kernels (erf/erfc included); the RI-JK
  assembly, metric solves and spherical transforms are threaded and
  thread-count invariant. Benzene RI-JK gradient 7.79 → 0.77 s.
- **RI-MP2** energies, gradients, geomopt and frequencies, Cartesian and
  spherical. The pair density stays factored (no nao⁴ object); the
  CPHF uses the SCF's own operator. FD-gated at 3e-7 Ha/Bohr.
- **Under MPI** the 3c build, fitted factors, RI-J/K, RI-MP2 and RI gradients
  split across ranks (`docs/RI_MPI_SCOPE.md`).

## MP2

- RMP2 and UMP2 energies, conventional and direct, Cartesian and spherical,
  frozen core.
- Analytic RMP2 and UMP2 gradients, geomopt and frequencies, Cartesian and
  spherical (`docs/SPHERICAL_MP2_GRADIENT_SCOPE.md`). Frozen-core gradients
  are refused by name.
- **ROMP2** (semicanonical ROHF-MP2, Knowles et al. 1991;
  `docs/ROHF_CORRELATION_SCOPE.md`): either MP2 keyword on an ROHF
  reference. UMP2 doubles on the semicanonical orbitals plus the singles
  from their f_ov, Cartesian and spherical, frozen core. Equal to PySCF
  `mp.RMP2` on ROHF (`romp2.ROMP2`) to every printed digit on OH and water⁺
  6-31G\*. Single points only; the gradient is scope step 2b.

## Coupled cluster

- **Hand-written:** RCCSD, UCCSD, RCCSDT, UCCSDT, RCCSDTQ, in determinant and
  tensor backends (`rccsdt_backend` keyword). RCCSD matches PySCF to every
  printed digit.
- **Generated (ccgen):** arbitrary-order RCC (`cc2`…`cc6`), the default
  route for rank 3 and 4, and arbitrary-order UCC (`ucc2`…`ucc6`, behind
  `-DPLANCK_CC_UCC=ON`). `ucc4` equals FCI on open-shell B/STO-3G. Kernels
  are threaded, compiled in shards, read amplitudes through fixed-rank views,
  and lower large contractions to GEMMs.
- **CCSD(T) and UCCSD(T)** (`docs/CCSD_T_SCOPE.md`, `CCSD_T_SIZE_SCOPE.md`):
  generated CCSD plus a batched (T), equal to PySCF on water, H2O2, OH and
  water⁺, Cartesian and spherical. Water dimer / cc-pVTZ in ~37 s, 1.43 GB.
- **Λ-CC and the unrelaxed 1-RDM** (`docs/CC_LAMBDA_SCOPE.md`): any rank,
  RCC and UCC (`cc_lambda`, `cc_density`), with the CC dipole and natural
  orbitals. Equal to PySCF `make_rdm1`.
- **Amplitude checkpoint** (`.ccamp` v4, `docs/CC_AMPLITUDE_CHECKPOINT.md`):
  RCC and UCC write and restart, including cross-rank restart and λ;
  amplitudes are rotated onto the current orbitals.
- Every CC reference is canonical (f_ov = 0).

## Multireference

- **FCI** over the full MO space (RHF or ROHF reference), threaded sigma
  build, and **FCIDUMP** export.
- **CASSCF, SA-CASSCF, RASSCF** from RHF or ROHF references
  (`docs/CASSCF_PERFORMANCE.md`): exact CI-relaxed orbital Hessian solved
  matrix-free, trust region, shared-κ state-averaged solve. Open-shell
  references need all unpaired electrons in the active space. Faster than
  PySCF on water CAS(4,4) up to cc-pVTZ C1, 1.3× behind at cc-pVTZ C2v. Gate
  table below.
- **FCIQMC** (`correlation fciqmc`, `docs/FCIQMC_*.md`): initiator FCIQMC
  with shift and projected estimators, blocked error bars, reference
  re-anchoring and sign-instability warnings. Validated on H2 and N2/STO-3G
  within 0.5 σ of FCI; thread-count invariant.

## Gradients, geometry optimization and frequencies

- **Analytic gradients:** RHF, UHF, ROHF (with W = Pa·Fa·Pa + Pb·Fb·Pb),
  RMP2, UMP2, RI-MP2, RKS, UKS, PCM, ECP terms, D3, D4, global double hybrids
  (RKS and UKS), meta-GGAs (on `grid ultrafine`). Cartesian and spherical except double hybrids.
- **Geometry optimization:** IC-BFGS and Cartesian L-BFGS, constraints,
  `geomopt_grad_tol`.
- **Frequencies:** semi-numerical Hessian from analytic gradients, with
  warm-started displaced SCFs, displacing only symmetry-unique atoms (the
  rest from the point-group operations) and split across MPI ranks;
  geomopt+frequency; imaginary-mode following
  (HF binary only, not under PCM).
- **Analytic RHF Hessian** (`hessian analytic`, `docs/ANALYTIC_HESSIAN.md`):
  explicit 1e and ERI terms (ERI on a second-derivative block kernel), derivative
  Fock matrices, 3N CPHF in one block solve, assembled as PySCF's `hess_elec`.
  Every element equals PySCF `hessian.RHF` to ≤ 7.8e-10 Ha/Bohr² (water, C1 H2O2
  6-31G*, Cartesian; spherical H2O2 5.3e-10; CH3I / def2-SVP with the I ECP
  1.6e-10). Closed-shell RHF, Cartesian or spherical, with ECPs; the response
  is solved for the symmetry-unique atoms only (CH4/Td: 6 of 15 columns) and
  the integral passes split over MPI ranks (frequencies equal to serial at
  atol 0). 6.7× faster than semi-numerical on 18-atom C1 cyclohexane / 6-31G,
  6.3× at equal ranks (2 × 4 threads), so it is the default (`hessian auto`;
  UHF, ROHF, KS, correlated and PCM fall back to the semi-numerical
  Hessian). IR intensities and Raman activities from analytic dipole and
  polarizability derivatives (2n+1, no second-order solve;
  `docs/ANALYTIC_PROPERTY_DERIVATIVES.md`): equal to the semi-numerical
  values within its step error; ∂μ/∂x by the nuclear and field routes
  agrees to ≤ 9e-10.
- **Analytic Raman at a laser wavelength** (`docs/ANALYTIC_DYNAMIC_RAMAN.md`):
  ∂α(ω)/∂x as the derivative of the response Lagrangian of α(ω) along U^x,
  one formula for ω ≥ 0 that replaced the static V_vo derivation (equal at
  ω = 0 to its 3.4e-10 noise). The new term is K^x of the antisymmetric
  response densities, through both derivative Fock builds on
  `FockChannel`s. At 532 nm, activities equal the semi-numerical run within
  its step error (≤ 8.2e-4 Å⁴/amu) on water (pinned to pyscf-properties),
  C1 H2O2 and RI-JK H2O2. Each dynamic-α GMRES iteration applies
  (A + B) and (A − B) in one integral pass per kernel
  (`OrbitalHessian::apply_pair`, `build_uks_orbital_hessian_pair_op`;
  `docs/FREQUENCY_CLOSURE_SCOPE.md` piece E), HF and KS.
- **Analytic RHF Hessian under RI-JK** (`docs/RI_JK_HESSIAN.md`): fitted
  twins of the explicit ERI Hessian (frozen-fit term on 3c/2c second
  derivatives, plus the fit response) and of the derivative Fock, on the
  ip1 block pass. The CPHF, IR and Raman carry over. Every element equals
  PySCF `df.hessian.rhf` (water 2.4e-10; C1 H2O2 3.2e-9, PySCF's own
  translational-invariance error), spherical 6-31G* / def2-universal-JKFIT.
  Symmetry, MPI and `hessian auto` included; orbital L ≤ 5, aux L ≤ 10.
- One per-geometry routine (`Opt::run_scf_gradient`) serves the optimizer and
  the Hessian; `rebuild_basis_dependent_state` rebuilds the working basis at
  every geometry.

## DFT (`planck-dft`)

- **RKS and UKS** with LDA, GGA, global hybrids, range-separated (erf)
  hybrids and any libxc functional by name or id. Yukawa/Gaussian screened
  exchange is refused by name.
- **Meta-GGA single points** (`docs/META_GGA_SCOPE.md` step 1, 2026-12-04):
  τ-dependent meta-GGAs, pure, hybrid, range-separated and combined
  (r2SCAN, TPSS, M06-L, M06-2X, M11, r2SCAN0, TPSSh). RKS and UKS,
  Cartesian and spherical, symmetry and MPI. Equal to PySCF to ≤ 4.8e-11 Eh,
  the PBE control's floor, on the unpruned 150 × 590 grid and on the default
  `pyscf-nwchem-2.13@fine` policy.
- **Meta-GGA gradients, geomopt and frequencies** (`docs/META_GGA_SCOPE.md`
  step 2, 2026-12-04): the τ term from the AO second derivatives, with no
  CPHF.
  - RKS and UKS, Cartesian and spherical. Gradients equal PySCF to
    ≤ 3.8e-10 and energy FD to ≤ 1.4e-9 Ha/Bohr; geomopt and frequencies
    are gated against PySCF.
  - Admitted on `grid ultrafine` only. The default grid failed the gradient
    orientation audit (benzene M06-L 4.9e-5 Ha/Bohr).
- **Meta-GGA response** (`docs/META_GGA_SCOPE.md` step 3, 2026-12-04): the
  τ couplings in the polarized XC kernel. TDDFT (Casida and TDA, RKS
  singlet/triplet, UKS), SOSCF, KS stability and the static and dynamic
  polarizability, all equal to PySCF to every printed digit.
  Laplacian-dependent functionals and meta-GGA double hybrids are refused by
  name.
- **VV10 nonlocal correlation** (`docs/META_GGA_SCOPE.md` step 4,
  2026-12-04): ωB97M-V, B97M-V, ωB97X-V. RKS and UKS single points,
  analytic gradients, geomopt and frequencies, Cartesian and spherical,
  `planck-mpi`. VV10 runs on its own grid (PySCF's `nlcgrids` default).
  Energies equal to PySCF to every printed digit, gradients to ≤ 1.5e-9
  Ha/Bohr. The response workflows refuse VV10 by name.
- **Grids** (`docs/DFT_GRID_CONVERGENCE.md`, `DFT_DEFAULT_GRID_SCOPE.md`):
  Treutler–Ahlrichs radial (PySCF level table), Lebedev angular, Becke
  partition (threaded), versioned pruning policies (`legacy`,
  `pyscf-nwchem-2.13`, `g4-3-v4`). The default is `pyscf-nwchem-2.13@fine`
  (switched from `legacy@normal` 2026-11-29). It is PySCF's level-5 grid
  point for point, so every DFT pin on the default policy is a PySCF value
  (`tests/pyscf/default_grid_references.py`).
- **AO screening per 128-point block** cuts the AO arrays to what each block
  needs (water12: 27 % kept).
- **D3 dispersion** (`docs/DISPERSION_D3.md`): BJ and zero damping, with
  ATM, through simple-dftd3; energies, gradients and every geometry workflow.
- **D4 dispersion** (`docs/DISPERSION_D4.md`, 2026-12-04): `dispersion d4`
  through dftd4 v4.3.1, EEQ charges for the molecule's total charge, ATM on;
  same call sites as D3, so energies, gradients and every geometry workflow.
  D4 term equal to the dftd4 program to all 14 printed digits (neutral,
  cation, r2SCAN), gradient within 7.2e-11 Ha/Bohr.
- **TDDFT** (`docs/RS_TDDFT.md`): Casida and TDA, RKS singlet/triplet and
  UKS spin-conserving, with global and range-separated exact exchange and an
  analytic f_xc kernel. Cartesian and spherical; PySCF within 4e-4 eV per
  root.
- **Double hybrids** (`docs/DOUBLE_HYBRID_GRADIENTS.md`,
  `DH_IMPLEMENTATION.md`): single points (RKS, UKS, Cartesian and
  spherical; range-separated DH single points only). Analytic gradients,
  geomopt and frequencies for global DH, RKS and UKS, all-electron and
  Cartesian, on one streamed matrix-free path. UKS DH gradients need the V4
  grid at 135 radial shells.
- **Spherical KS:** every workflow above except DH gradients.
- **Workflows:** single point, gradient, geomopt, frequency, geomopt+freq,
  checkpoint restart, symmetry with SAO blocking (frames synchronized before
  the grid is built).

## Solvation (`docs/PCM_GEOMETRY.md`, `docs/PCM_GATING.md`)

- C-PCM with a SWIG cavity (Lebedev points, smooth switching, Gaussian
  charges; f(ε) = (ε−1)/ε), as in PySCF.
- RHF, UHF, RKS, UKS; Cartesian and spherical; energies, analytic gradients,
  geomopt and frequencies. Equal to PySCF to ≤ 1e-9 Eh and ≤ 0.9 cm⁻¹.
- Not with ROHF, TDDFT, double-hybrid gradients, counterpoise or
  imaginary-mode following.

## BSSE / counterpoise (`docs/DFT_COUNTERPOISE.md`)

- Ghost atoms in several input syntaxes; symmetry is turned off when ghosts
  are present.
- Two-fragment Boys–Bernardi counterpoise with per-fragment charge and
  multiplicity, one driver for HF and KS. Ghost grids use the element's Z.
  Equal to PySCF on He2, water dimer, and with D3.

## Parallel and output

- **OpenMP** in ERI builds, transforms, the grid and XC phases, CC kernels,
  FCI and FCIQMC.
- **BLAS** for Eigen's matrix products (`PLANCK_EIGEN_BLAS`, default on,
  2026-12-04; `docs/ERI_FOCK_BLAS_SCOPE.md` B1): RI-JK SCF 1.6× and CCSD
  iterations 1.4× on Accelerate, energies equal to every printed digit.
- **MPI** (`planck-mpi`, `docs/HPC_MPI.md`): direct SCF, conventional ERI
  builds for every engine, RI, (T) and Hessian displacements; gated by `*_mpi_smoke` cases at 2
  and 3 ranks.
- **Results JSON** (`--json`) reports electronic, dispersion and solvation
  energies separately.

## Build, tests and CI

- **External dependency ownership** (second A1 slice, locally qualified
  2026-12-07; `6b02b9e6`, merged in [#200](https://github.com/HemanthHaridas/planck-refactored/pull/200) on 2026-12-09,
  [design and evidence](../../docs/BUILD_SHARED_OBJECTS_SCOPE.md)): explicit
  Eigen, symmetry, XC, ECP, and dispersion requirements replace directory-wide
  links and repeated raw archive setup. ECP include consumers fall from 92 to 42,
  dispersion consumers from 92 to four, and Fortran-runtime executable links from
  91 to four. All 95 primary targets built; 192 strict Python tests, both 13-test
  unlicensed native subsets, 102 CTests and 297 core cases at one/four threads,
  eleven generated-CC cases, and two MPI smoke cases passed. A sandbox-blocked
  Boys cache fetch was resolved through normal provisioning before the successful
  licensed reruns; numerical sources, references, and tolerances are unchanged.
  Hosted qualification and scientific source consolidation remain open. Basis
  ownership is the next slice, recorded below.

- **DFT/post-HF boundary steps 1, 2a and 2b** (A1, locally qualified
  2026-12-10; #204, #205 and `a1/transforms-library`, stacked on #203,
  [design and evidence](../../docs/POSTHF_DFT_BOUNDARY_SCOPE.md)): SCF's
  augmented-Hessian solver and orbital rotation moved from CASSCF to `scf/`
  (`planck-dft` defines no CASSCF symbol, `POSTHF_DFT_SRC` 15 → 11 files); the
  multipole integrals joined the integrals libraries and the MP2 gradient
  wrappers moved to MP2, leaving one module cycle (`scf` ↔ `orbital_hessian`);
  `post_hf/integrals.cpp` is owned by `planck_transforms_*` (12 compiles → 4).
  Each step: every SOSCF/CASSCF/RASSCF/FCI log identical to the baseline,
  102 CTests and 297 core cases at one/four threads, MPI; 2a and 2b also the
  MP2 gradient cases, 2b the generated-CC cases. Strict Python 232.

- **RI ERI implementation ownership** (sixth A1 slice, locally qualified
  2026-12-09; `1d95963e`, [#203](https://github.com/HemanthHaridas/planck-refactored/pull/203), hosted PR run green, not yet merged,
  [design and evidence](../../docs/BUILD_SHARED_OBJECTS_SCOPE.md)):
  `post_hf/ri/ri_eri.cpp` is owned by `planck_ri_eri_{serial,openmp,openmp_runtime,mpi}`.
  `USE_MPI` changes its source and compiler OpenMP its object, so all four
  policies stay distinct; each links the basis library of its own policy. 21
  compile actions become 4 (clean replay 378.58 → 76.26 s); handwritten
  production compilation falls from 569 to 552. The full build, 221 strict
  Python tests (225 after merging `devel`), both native subsets, 102 CTests and 297 core cases at one/four
  threads, eleven generated-CC cases, and two MPI cases passed.

- **Symmetry implementation ownership** (fifth A1 slice, locally qualified
  2026-12-09; `2ed5691c`, merged in [#202](https://github.com/HemanthHaridas/planck-refactored/pull/202),
  [design and evidence](../../docs/BUILD_SHARED_OBJECTS_SCOPE.md)): detection,
  vibrational symmetry, ERI-orbit tables and Fock symmetrization are one
  policy-free library; group operations, MO symmetry and the symmetry-adapted
  Fock builds follow their consumer's engines in four policies, MPI included.
  libmsym is included through `planck_msym`, no longer from a stale
  `src/external` copy. 76 compile actions become 24; handwritten production
  compilation falls from 621 to 569. The full build, 215 strict Python tests,
  both native subsets, 102 CTests and 297 core cases at one/four threads, eleven
  generated-CC cases, and two MPI cases passed.

- **Integral implementation ownership** (fourth A1 slice, locally qualified
  2026-12-08; merged in [#201](https://github.com/HemanthHaridas/planck-refactored/pull/201) on 2026-12-09,
  [design and evidence](../../docs/BUILD_SHARED_OBJECTS_SCOPE.md#integral-implementation-ownership--completed)):
  the OS/HGP/Rys engines, screening and shell pairs are one archive in four
  policies (`USE_MPI` changes their ERI builds), ECP has three with libecpint
  private, Rys roots one copy. 379 compile actions become 24; handwritten
  production compilation falls from 976 to 621. The full build, 209 strict
  Python tests, both native subsets, 102 CTests and 297 core cases at one/four
  threads, eleven generated-CC cases, and two MPI cases passed.

- **Basis implementation ownership** (third A1 slice, locally qualified
  2026-12-08; merged in [#201](https://github.com/HemanthHaridas/planck-refactored/pull/201) on 2026-12-09,
  [design and evidence](../../docs/BUILD_SHARED_OBJECTS_SCOPE.md#basis-implementation-ownership--completed)):
  six basis sources are owned by static libraries in three threading policies
  (serial, OpenMP loops, compiler OpenMP with serial loops); 306 compile actions
  become 18 and all handwritten production compilation falls from 1,264 to 976.
  All 65 old command variants matched by preprocessing. The 98-target build,
  202 strict Python tests, both native subsets, 102 CTests and 297 core cases at
  one/four threads, eleven generated-CC cases, and two MPI cases passed.

- **Lookup implementation ownership** (first A1 slice, locally qualified
  2026-12-07; `f45ff49f`, merged in [#199](https://github.com/HemanthHaridas/planck-refactored/pull/199) on 2026-12-09,
  [design and evidence](../../docs/BUILD_SHARED_OBJECTS_SCOPE.md)): two static
  libraries own eight lookup implementations; 459 compile actions become eight
  without changing scientific target flags. Four evaluated ownership fixtures
  reject omitted/duplicate sources and scientific compile variants. Qualification
  passed 186 strict Python checks, 48 preprocessing comparisons, the full enabled
  build, 102 CTests and 297 core regressions at each of one/four threads, both
  thirteen-test unlicensed serial/OpenMP gates, eleven selected generated-CC cases,
  and two serial-versus-two-rank MPI cases. The four-thread CTest gate completed
  in two segments after interruption. The separately qualified external-dependency
  slice is recorded above; scientific source ownership remains open. Hosted CI is
  not qualified by these results.

- **Evaluated CMake contracts before target consolidation** (B3 milestone,
  2026-12-05, [mapping and evidence](../../docs/BUILD_CONTRACTS.md)): twelve
  modules' CMake-text assertions now use eleven evaluated target boundaries,
  executable/CTest bindings, and existing linked numerical oracles. Helpers and
  static/object library extraction pass; missing links, wrong test routing, and
  direct/transitive driver dependencies fail. Local gates passed 182 strict
  Python checks, 23 affected CTests, and both thirteen-test serial/OpenMP runners.
  At that milestone, production binaries and compile/link commands were unchanged.
  A1's first lookup-ownership slice is now locally qualified; driver/workflow
  source-policy migration remains open under B3.

- **Supported generator configurations** (B6, 2026-12-05,
  [contract and evidence](../../docs/CC_GENERATOR_MODES.md)): spatial RCC is
  mandatory; normal build/API/CLI paths reject recognized dressing and unadapted
  RCC before generation. Valid old caches migrate, historical tests use an
  explicit reproduction API, and four obsolete regression gates are removed.
  Local qualification passed 165 strict Python and 16 compiler checks, the
  affected 248-test selection (four documented historical expected failures),
  CMake migration/generation, and eleven molecular cases without skips.
  All 106 generated files and native compile/link commands matched the baseline.

- **CC tensor checked boundaries** (2026-12-05,
  [contract and local evidence](../../docs/CC_TENSOR_VALIDATION.md)): explicit
  constructor/factory errors, checked reads/writes and view binding, and storage
  validation at amplitude/residual and generated-kernel boundaries. Shared dummy
  fallback references are removed; unchecked hot accessors are unchanged. Five
  focused CTests and nine molecular CC regressions passed locally. Alternating
  before/after rank-3/rank-4 residual timings showed no material regression on the
  selected fixtures. This is local validation, not a claim of a new CI run or
  complete encapsulation of public tensor storage.
- **Build isolation and resource discovery** (2026-12-05,
  [contract and evidence](../../docs/BUILD_ISOLATION.md)): generated headers and
  mutable dependency trees belong to each build, with a shared pinned source
  archive cache and explicit offline mode. Uninstalled binaries use a configured
  runtime directory; installed resources follow the real executable after relocation.
  Local qualification passed both 13-test serial/OpenMP gates, all five dependency
  builds offline, six licensed HF/DFT regressions, the Boys-vector CTest, and full
  installation plus relocated HF/DFT checks. Original source headers/cache archives
  stayed unchanged. CMake 3.24+ is required; existing builds must provision the new
  runtime location. Hosted Linux, Windows, and MPI are not qualified by these runs.
- Pinned dependencies (Eigen, libmsym, libxc, libecpint, simple-dftd3,
  dftd4) built by CMake; OpenSSL and BLAS/LAPACK are required system
  libraries (Accelerate on macOS, OpenBLAS in CI). Tests read basis sets
  from the source tree.
- **Early unlicensed CI** (2026-12-05, [coverage and evidence](../../docs/CI.md)):
  independent Python/generator, generated-UCC compiler, and serial/OpenMP C++
  subsets are configured for fork PRs without secrets. The strict runner rejects
  skips, expected failures, missing prerequisites, and incomplete native reports.
  Local macOS qualification passed 150 Python tests, 16 compiler checks, three
  optional extended checks, and 11 native tests in each variant with no license.
  Actionlint passed. Hosted Ubuntu ran them for the first time on the merged
  `devel` (run 48341943202, `4e328744`, 2026-12-09) and every job passed; fork
  execution is unverified and `devel` has no branch protection.
- **Licensed CI** (`docs/CI.md`): both `PLANCK_CC_MAXORDER` jobs build every
  target on Linux and run unit tests; the rank-3 job also runs the core suite.
  Regression suites are excluded from CTest to avoid duplicate execution.
  Run 48341943202 (`4e328744`, 2026-12-09, the merged remediation stack) passed
  both jobs in about 98 min end to end.

## Deliberately not pursued

- **Dressed spin-adapted ccgen kernels**: retired; dressing and spin
  adaptation do not compose (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`).
  Its seven tests are `expectedFailure`; an unexpected pass means the
  composition was fixed.
- **Hand-written RCCSDT `.ccamp` participation**: declined; `ccsdt_gen`
  covers it.
- **PySCF's analytic MP2 and DH gradients as references**: not valid
  references here (pre-2.15 MP2 CPHF termination; DH response), so energy FD
  is used instead.

## CASSCF PySCF gate table

10 of 11 pass; one is re-pinned. The water SA-2 hcore reference,
−74.7751378, is a saddle of the SA-2 energy (one negative CI-relaxed Hessian
eigenvalue). With the exact Hessian Planck descends to the minimum,
−74.7877865251 (after the 2026-11-01 Bohr-constant fix), which is also
PySCF's own SAD-start answer. See
`tests/benchmarks/casscf/pyscf_reference/pyscf_reference_energies.md`.

PySCF 2.12.1 with `mol.cart = True`; tolerance 1e-5 Eh.

| Case | Active space | Basis | PySCF / Eh | Planck / Eh | Delta / Eh | Status |
|---|---|---|---|---|---|---|
| h2_cas22_sto3g | CAS(2e,2o) | STO-3G | -1.1372838345 | -1.1372838351 | 6.0e-10 | PASS |
| lih_cas22_sto3g | CAS(2e,2o) | STO-3G | -7.8811184639 | -7.8811184797 | 1.6e-08 | PASS |
| water_cas44_sto3g | CAS(4e,4o) | STO-3G | -74.9760171635 | -74.9760171760 | 1.2e-08 | PASS |
| water_cas44_631g | CAS(4e,4o) | 6-31G | -75.9998609866 | -75.9998609785 | 8.1e-09 | PASS |
| water_cas44_ccpvdz | CAS(4e,4o) | cc-pVDZ | -76.0440109036 | -76.0440109052 | 1.6e-09 | PASS |
| water_cas44_b1 | CAS(4e,4o) | STO-3G | -74.5856164513 | -74.5856163677 | 8.4e-08 | PASS |
| ethylene_casscf_321g | CAS(2e,2o) | 3-21G | -77.5145223959 | -77.5145223872 | 8.7e-09 | PASS |
| ethylene_casscf_321g_nroot2 | CAS(2e,2o) | 3-21G | -77.5145223959 | -77.5145223872 | 8.7e-09 | PASS |
| ethylene_casscf_ccpvdz | CAS(2e,2o) | cc-pVDZ | -77.9524856209 | -77.9524855977 | 2.3e-08 | PASS |
| water_cas44_sto3g_sa2 | CAS(4e,4o) SA-2 | STO-3G | -74.7751378317 | -74.7877864783 | 1.26e-02 | RE-PINNED (PySCF value is a saddle) |
| ethylene_cas44_sto3g_sa2 | CAS(4e,4o) SA-2 | STO-3G | -77.0034974774 | -77.0034974301 | 4.7e-08 | PASS |

Also gated:
- ROHF CASSCF: `o2_casscf_rohf_sto3g` (triplet O2 CAS(8,6), Δ ~9e-9 Eh) and
  `oh_casscf_rohf_sto3g` (doublet OH CAS(5,4), Δ ~7e-9 Eh, pinned to the
  minimum −74.3867176233), against PySCF 2.13.0 with `mol.cart = True`.
- The water SA-2 SAD-start cases: the uphill-enabled one reaches PySCF's
  SAD-start basin within 3.6e-8 Eh (it is the only case expected to exit
  through the plateau branch); the monotone one is kept because it exercises
  a different optimizer policy.
