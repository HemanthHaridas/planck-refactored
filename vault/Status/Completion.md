---
name: Completion Status
description: Canonical summary of what is implemented and validated in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, completion, validated, canonical]
---

# Completion Status

Last updated: 2026-12-22

What Planck can do today and how each piece is validated. What remains is in
`vault/Status/Open Work.md`. How each piece landed (the dated log, with its
measurements, lessons and ruled-out routes) is archived in
[the completion log](History/Completion%20log%20through%202026-11-29.md).
Each subsystem's answer doc in `docs/` holds its design and evidence.

## At a glance

| Area | Status |
|---|---|
| SCF | RHF, UHF, ROHF; DIIS, SOSCF, level shift; stability analysis and following; SAD and H_core guesses; checkpoint restart and cross-basis projection |
| Integrals | OS, HGP, Rys and Auto engines, direct and conventional; full point-group ERI reduction; ECPs through libecpint; deterministic at any thread count |
| Basis | Cartesian and spherical through L = 6; Pople, Dunning, def2 with ECPs |
| RI | RI-JK (HF and DFT) and RI-MP2: energies, gradients, geomopt, frequencies, SOSCF and stability, range-separated included |
| MP2 | RMP2/UMP2 energies, gradients, geomopt and frequencies, Cartesian and spherical, frozen core included; ROMP2 energies and gradients |
| Coupled cluster | RCCSD … RCCSDTQ, arbitrary-order RCC/UCC (generated), CCSD(T) and UCCSD(T), Λ-CC and unrelaxed 1-RDM; ROHF-CC on generated UCC, ROHF-CCSD(T) included |
| Multireference | FCI, CASSCF, SA-CASSCF, RASSCF energies from RHF or ROHF; gradients for single-state CASSCF only; FCIQMC (validated through N2/STO-3G) |
| Gradients | analytic for HF, MP2, RI-MP2, single-state CASSCF, KS, PCM, ECP, global double hybrids; semi-numerical frequencies; IC-BFGS and L-BFGS geomopt |
| DFT | LDA, GGA, global and range-separated hybrids, double hybrids; meta-GGAs (energies, gradients, geomopt, frequencies, TDDFT, SOSCF, stability, polarizability); VV10 (energies, gradients); D3 and D4; TDDFT |
| Solvation | C-PCM (SWIG) energies, gradients, geomopt and frequencies for HF and KS |
| BSSE | ghost atoms and two-fragment counterpoise for HF, post-HF and KS, frozen core per fragment |
| Parallel | OpenMP throughout; MPI for direct SCF, conventional ERI builds and RI; Eigen products on BLAS |
| CI | Licensed Linux rank-3/rank-4 gate with MPI smoke cases; early unlicensed Python, compiler, and serial/OpenMP jobs; `devel` protected by required checks since 2026-12-14; a real fork PR not yet exercised |

## How things are validated

- **PySCF gates.** Most features are pinned against PySCF (2.12–2.15) on the
  same basis, read from Planck's own GBS files, to every printed digit or to
  a stated tolerance. References and their scripts live in `tests/pyscf/`.
- **FD gates** where no external reference exists (double-hybrid gradients,
  RI-MP2 gradients): Planck's gradient against Planck's own energy finite
  differences.
- **Regression suite** (`tests/run_regressions.py`, `tests/regression_cases.json`):
  `core` 333 cases, plus `smoke` and `extended`.
  The water and CH4 RCCSDT cases check energies, not which solver ran (2027-01-01).
  `--shard i/n` splits a run into parts that share no files, and each result prints as
  its case finishes; CTest runs `extended` as four shards. Energies, orderings,
  gradients, error bars and cross-case comparisons are checked on the results JSON.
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
- **SOSCF** for RHF, UHF, ROHF, RKS and UKS (`docs/SOSCF.md`, `SOSCF_UHF.md`,
  `SOSCF_DFT.md`): augmented Hessian on the CASSCF CIAH solver, as a window
  that hands back to DIIS or runs to convergence. HF uses the matrix-free
  orbital Hessian (`Correlation::OrbitalHessian`; ROHF its three-block
  `rohf`, 2026-12-28), with one window and step solve for the three HF
  loops, whose CIAH exits are relative to |g| (pure SOSCF converges water /
  6-31G in 13 iterations, ~15× per iteration to |g| 1e-12); KS uses an analytic f_xc Hessian product (LDA, GGA, all global and
  range-separated hybrids). PCM and SAO fall back to DIIS with a warning.
- **Stability analysis and following** (`docs/KS_STABILITY.md`): RHF
  (internal, complex, RHF→UHF triplet), UHF (spin-conserving internal),
  RKS (RKS→RKS, RKS→UKS), UKS, and ROHF (internal, on the ROHF orbital
  Hessian; 2026-12-27), Cartesian and spherical. Eigenvalues match PySCF;
  follows reach PySCF's broken-symmetry or ground-state solutions. The HF
  driver re-analyzes after each follow and follows again while unstable (up
  to four), since one follow can land on another saddle (NO2 ROHF). Each
  follow tries both directions of the mode and keeps the lower energy, so the
  result does not depend on the eigenvector's arbitrary sign (2026-12-31).
- **Symmetry:** point-group detection, MO irrep labels, SAO-blocked
  diagonalization. Labels of linear molecules in a spherical basis were
  unreliable before 2026-12-18 (an out-of-bounds read, fixed in #247); energies
  were not affected.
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
  ROHF (static 2026-12-28) on `OrbitalHessian::rohf`: α = ½ bᵀ A⁻¹ b
  with the field gradient b_pq = 2(n_q − n_p) D_pq; PySCF has no ROHF
  polarizability, so it is gated against a five-point finite field of
  PySCF's ROHF dipole (≤ 3.1e-7 a.u., the reference's own noise; C1
  water⁺, Cartesian 6-31G and spherical 6-31G\*), and against Hettema and
  Wormer's published S(−2) on NH, OH⁺ and N (their basis rebuilt,
  `basis-sets/hettema-wormer-1990`). Dynamic ROHF α (2026-12-28,
  `docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part B): the ROHF (A − B) along
  imaginary common-orbital rotations and the metric M = n_p − n_q, the
  common-orbital (half-open-shell TDCHF) response of Hettema and Wormer
  (J. Chem. Phys. 93, 3389, 1990). Equal to every printed digit to an
  independent orbital-space prototype, to a determinant-space single-CSF
  MCSCF response (water⁺, through 532 nm, above the first pole), and in the
  closed-shell limit to `pyscf-properties` RHF; the prototype reproduces the
  paper's S(−4), S(−6) to ≤ 1.4e-4 relative
  (`docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md` Q2). Not PCM or double
  hybrids.
- **IR and Raman** (`docs/IR_RAMAN_SPECTRA.md`): IR intensities on every HF and
  KS frequency run; Raman activities and depolarization ratios with
  `raman .true.`; α(ω) from the (A + B)/(A − B) response pair and Stokes
  cross-sections with `laser_wavelength`. RHF, UHF, RKS, UKS (hybrids,
  range-separated, RI-JK), Cartesian and spherical, symmetry and MPI.
  Equal to the same analysis from PySCF quantities to ≤ 5e-5 km/mol and
  ≤ 1.4e-5 Å⁴/amu; α(ω) to `pyscf-properties` to 1e-8. ROHF Raman, static
  and dynamic (2026-12-28, `docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part A),
  semi-numerical: equal to the PySCF route with the prototype's ROHF α
  (water⁺ static and 1064 nm, OH) to ≤ 8.4e-5 km/mol and 2e-6 Å⁴/amu, and
  a singlet ROHF equals the RHF run to every printed digit.

## Integrals

- **Engines** (`src/integrals/`): Obara–Saika, Head-Gordon–Pople, Rys and
  Auto. Auto chains closed forms (L ≤ 3), a 2D Rys block kernel and the HGP
  block kernel per shell-quartet class. HGP handles Coulomb, long-range and
  short-range kernels natively everywhere, gated OS↔HGP on SCF energies,
  gradients and geomopt.
  Since 2026-12-31 Auto runs erf/erfc quartets on the HGP block kernels, energies
  and gradients (`docs/OPTIMIZATION_BRANCH_PORT.md`): benzene HSE06 / 6-31G\*
  energy 58 → 7.5 s, gradient 109 → 11 s at four threads. Gated os↔auto on C1
  molecules with d shells.
- **Conventional ERI tensor** (2026-12-30): the full `nb⁴` build
  (`RysQuad::_compute_2e_auto`, and `_compute_2e_spherical` under `engine
  auto`) runs every quartet the Auto block chain accepts through it, as the
  fused Fock loop does: closed forms to L = 3, the Rys2D block, the HGP block.
  It had used the older per-quartet hoisted HGP/Rys kernels, about 8× the
  cost of one direct pass. Water tetramer / cc-pVDZ (nb 100, 4 threads):
  build ~0.7 → ~0.1 s, conventional SCF 1.29 → 0.50 s against direct's
  0.86 s. Auto against OS 2.2e-16 (`planck-compute-2e`).
- **Fock builds:** a fused direct loop that digests whole blocks, with
  incremental builds and density-weighted screening that switches off for the
  SCF tail. Memory-direct J and K for KS, in one pass for hybrids
  (2026-12-31; benzene B3LYP / cc-pVDZ 10.1 → 6.6 s).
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
  spherical (`docs/SPHERICAL_MP2_GRADIENTS.md`).
- **Frozen-core MP2 gradients** (`docs/FROZEN_CORE_MP2_GRADIENT.md`,
  2026-12-23): RMP2, UMP2 and RI-MP2 with `mp2_frozen` (a core count, or an
  orbital list with virtuals), Cartesian and spherical, so geomopt and
  frequencies too. The frozen–active blocks of the relaxed density,
  D_fi = I_fi / (ε_f − ε_i), as PySCF's grad/mp2.py. Equal to PySCF 2.15
  `MP2(frozen=…).Gradients()` to ≤ 3.4e-9 Ha/Bohr; RI-MP2 to five-point FD
  of its own energy within 3e-8. Without the blocks, 3–6e-5 off. The
  all-electron gradients are bitwise unchanged.
- **ROMP2** (semicanonical ROHF-MP2, Knowles et al. 1991;
  `docs/ROHF_CORRELATION_SCOPE.md`): either MP2 keyword on an ROHF
  reference. UMP2 doubles on the semicanonical orbitals plus the singles
  from their f_ov, Cartesian and spherical, frozen core. Equal to PySCF
  `mp.RMP2` on ROHF (`romp2.ROMP2`) to every printed digit on OH and water⁺
  6-31G\*.
- **ROMP2 analytic gradient** (2026-12-24, `docs/ROHF_CORRELATION_SCOPE.md`):
  the ROMP2 orbital Lagrangian from the full semicanonical spin Focks
  (doubles, singles, Z-vector and HF as Σ_σ tr(F_σ Γ_σ)), solved on a new
  ROHF orbital Hessian over the three ROHF blocks (`OrbitalHessian::rohf`,
  `solve_rohf_cphf`), assembled on the UMP2 gradient's pair-density and
  derivative-integral halves. All-electron, Cartesian and spherical. Equal
  to fourth-order FD of PySCF ROMP2 energies to every printed digit (C1
  water⁺ and CH3, 6-31G\*); the same builder on UHF equals the UMP2
  gradient to 1.5e-11. Geomopt and frequencies through
  `Opt::run_scf_gradient`, equal to PySCF (geomeTRIC E_opt to every printed
  digit; frequencies to 0.01 cm⁻¹, both on the FD of PySCF ROMP2 energies).
  Frozen core (2026-12-28, `docs/ROMP2_FROZEN_CORE_GRADIENT.md`), virtuals
  included: per-spin frozen–active blocks in the semicanonical basis from the
  full Lagrangian, so the active-only singles are included. Equal to FD of
  PySCF frozen-core ROMP2 energies to ≤ 8.7e-9 Ha/Bohr (OH, C1 water⁺
  Cartesian and spherical, CH3 with a frozen virtual). The UMP2 recipe
  (pair-density blocks only) misses by up to 6e-6.

## Coupled cluster

- **Hand-written:** RCCSD, UCCSD, RCCSDT, UCCSDT, RCCSDTQ, in determinant and
  tensor backends (`rccsdt_backend` keyword). RCCSD matches PySCF to every
  printed digit.
- **Generated (ccgen):** arbitrary-order RCC (`ccsd_gen` … `ccsdtqph`), the default
  route for rank 3 and 4, and arbitrary-order UCC (`uccsd_gen` … `uccsdtqph`, behind
  `-DPLANCK_CC_UCC=ON`). `ucc4` equals FCI on open-shell B/STO-3G. Kernels
  are threaded, compiled in shards, read amplitudes through fixed-rank views,
  and lower large contractions to GEMMs.
- **CCSD(T) and UCCSD(T)** (`docs/CCSD_T.md`, `CCSD_T_SIZE.md`):
  generated CCSD plus a batched (T), equal to PySCF on water, H2O2, OH and
  water⁺, Cartesian and spherical. Water dimer / cc-pVTZ in ~17 s, peak 1.90 GB while
  the integral blocks are built and 1.43 GB in the iterations. The energy is the same
  at 1 and 4 threads (gated).
- **Λ-CC and the unrelaxed 1-RDM** (`docs/CC_LAMBDA.md`): any rank,
  RCC and UCC (`cc_lambda`, `cc_density`), with the CC dipole and natural
  orbitals. Equal to PySCF `make_rdm1`.
- **Amplitude checkpoint** (`.ccamp` v4, `docs/CC_AMPLITUDE_CHECKPOINT.md`):
  RCC and UCC write and restart, including cross-rank restart and λ;
  amplitudes are rotated onto the current orbitals.
- **ROHF-CCSD, determinant space** (2026-12-30,
  `docs/ROHF_CORRELATION_SCOPE.md` step 3): `uccsd` on an ROHF reference,
  on the exact-H determinant solver with f_ov ≠ 0 as is. Equal to PySCF
  `cc.UCCSD(rohf_mf)` to every printed digit (OH, NH2 / STO-3G). Up to 16
  spin orbitals.
- **ROHF on generated UCC** (2026-12-30, `docs/ROHF_CC_GENERATED_SCOPE.md`
  step 1): the derived UCC kernels keep the f_ov terms, so `uccsd_gen`,
  ranks 2–6, Λ and the unrelaxed 1-RDM take ROHF. Equal to PySCF
  `cc.UCCSD(rohf)` (OH, water⁺, CH3 / 6-31G*), to FCI at full rank (Li
  `ucc3`, triplet Be `ucc4`) and to PySCF `make_rdm1`, every printed digit.
- **ROHF-CCSD(T)** (2026-12-30, same doc, steps 2 and 3): on semicanonical
  orbitals, with the f_ov term of V. Equal to PySCF UCCSD(T) on those
  orbitals (OH, water⁺, CH3 / 6-31G*) and to Psi4 `ccenergy` (OH), every
  printed digit of E(T).
- `cc2`…`cc6` and `ucc2`…`ucc6` are refused, with the full-CC keyword in the message: in
  the literature those names are approximate models, which Planck does not have (2027-01-01).
- RCC references are canonical (f_ov = 0); the RCC kernels drop the f_ov
  terms.

## Multireference

- **FCI** over the full MO space (RHF or ROHF reference), threaded sigma
  build, a Davidson solver that applies H only to new vectors (2026-12-31, 2.3–3.2×),
  and **FCIDUMP** export.
- **CASSCF, SA-CASSCF, RASSCF** from RHF or ROHF references
  (`docs/CASSCF_PERFORMANCE.md`): exact CI-relaxed orbital Hessian solved
  matrix-free, trust region, shared-κ state-averaged solve. Open-shell
  references need all unpaired electrons in the active space. Faster than
  PySCF on water CAS(4,4) up to cc-pVTZ C1, 1.3× behind at cc-pVTZ C2v. Gate
  table below. **Gradients**
  (`docs/CASSCF_GRADIENTS_SCOPE.md`, #250): one state with exact
  integrals, Cartesian or spherical, with ECPs; equal to PySCF to
  2.4e-9 Ha/Bohr on every component of six cases. Optimizations, frequencies
  and imaginary-mode following stay on one CASSCF solution or stop, and run
  without symmetry; Hessians agree with PySCF to 7.9e-7 Ha/Bohr². State-averaged,
  RASSCF and RI-CASSCF derivatives are refused.
  **Before #249 every CASSCF and RASSCF derivative was silently the
  Hartree-Fock one**, so geometries and frequencies from earlier versions are
  wrong.
- **FCIQMC** (`correlation fciqmc`, `docs/FCIQMC_*.md`): initiator FCIQMC
  with shift and projected estimators, blocked error bars, reference
  re-anchoring and sign-instability warnings. Validated on H2 and N2/STO-3G
  within 0.5 σ of FCI; thread-count invariant.

## Gradients, geometry optimization and frequencies

- **Analytic gradients:** RHF, UHF, ROHF (with W = Pa·Fa·Pa + Pb·Fb·Pb),
  RMP2, UMP2, RI-MP2, state-specific CASSCF (exact integrals), RKS, UKS, PCM, ECP terms, D3, D4, global double hybrids
  (RKS and UKS), meta-GGAs (on `grid ultrafine`). Cartesian and spherical.
- **Geometry optimization:** IC-BFGS and Cartesian L-BFGS, constraints,
  `geomopt_grad_tol`.
  In `hartree-fock` results JSON written before 2027-01-01, the gradient of an optimization
  whose final symmetry step turned the molecule is in the old frame, beside reoriented
  coordinates. Energies and geometries were right.
- **Transition-state search** (`calculation tsopt`, `docs/IRC_SCOPE.md` step 1,
  #255): P-RFO with Bofill updates from a starting Hessian, then a frequency
  check that must find one imaginary mode, in both binaries. Equal to PySCF +
  geomeTRIC on HCN ↔ HNC and the C1 vinyl-alcohol 1,3-H shift (HF and B3LYP).
  PCM and constraints are refused.
- **The IRC** (`calculation irc` and `tsirc`, `docs/IRC_SCOPE.md` step 2,
  2026-12-23): Gonzalez–Schlegel (GS2) in mass-weighted Cartesians, both
  binaries, from the input saddle or from `tsopt`'s result with its frequency
  Hessian. Each point is the energy minimum on a hypersphere about a pivot
  half a step down the path, on a Bofill-updated quadratic model. Each
  direction ends at a turn-back, max|g| or a rise, and its end is minimized.
  The TS and both minima equal PySCF + geomeTRIC 1.1 to ≤ 4.5e-8 Eh (HCN ↔
  HNC, the C1 vinyl alcohol shift, HF and B3LYP). E(s) agrees to within
  geomeTRIC's own step error, and Planck's s vs s/2 is 2.8e-6 Eh. The path is
  in the results JSON. Saddle check and sign rule shared with `tsopt`.
- **Frequencies:** semi-numerical Hessian from analytic gradients, with
  warm-started displaced SCFs, displacing only symmetry-unique atoms (the
  rest from the point-group operations) and split across MPI ranks;
  geomopt+frequency; imaginary-mode following
  (HF binary only, not under PCM).
  The vibrational subspace is the complement of the rigid-body vectors from a
  Householder QR (#258): Eigen's `BDCSVD` of the degenerate T+R projector gave
  NaN modes at some geometries (the intermittent Linux NaN of the B3LYP TS
  case), and a non-finite displaced gradient now stops the Hessian by name.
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
  Raman outside RHF, correlated methods and PCM fall back to the
  semi-numerical Hessian). IR intensities and Raman activities from analytic dipole and
  polarizability derivatives (2n+1, no second-order solve;
  `docs/ANALYTIC_PROPERTY_DERIVATIVES.md`): equal to the semi-numerical
  values within its step error; ∂μ/∂x by the nuclear and field routes
  agrees to ≤ 9e-10.
- **Analytic UHF Hessian** (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md` steps
  1.1–1.6, 2026-12-22): the RHF route with every term per spin (occupation
  f = 1 against RHF's 2): the explicit ERI Hessian on the UHF Γ, the
  derivative Fock as two channels of one pass, the CPHF for both spins and
  every coordinate in one block solve, and IR from the spin-resolved field
  and nuclear responses. Every element equals PySCF `hessian.UHF` to
  ≤ 3.4e-10 Ha/Bohr² (OH, C1 water cation spherical, closed-shell water);
  IR intensities to ≤ 1.5e-4 km/mol against PySCF's analytic Hessian with
  five-point dipole derivatives. Symmetry-unique columns and the spherical
  basis included; `hessian auto` takes it. UHF Raman and UHF with RI-JK are
  refused by name. The RHF Hessian, IR and Raman are bitwise unchanged.
- **Analytic ROHF Hessian** (`docs/ROHF_ANALYTIC_HESSIAN.md`, 2026-12-28):
  the derivative of the ROHF gradient, with no orbital energies (ROHF
  orbitals do not diagonalize their spin Focks). The UHF explicit terms take
  the ROHF W = Σσ Pσ Fσ Pσ, and the response κ^y is solved on
  `OrbitalHessian::rohf` (A κ = −½ b) for all columns in one block solve; IR
  by the nuclear route. PySCF has no ROHF Hessian: every element equals
  five-point differences of PySCF's analytic ROHF gradient within their own
  noise (≤ 1.6e-7 Ha/Bohr²; OH, C1 water⁺ Cartesian and spherical, C1 CH3),
  and a singlet run equals the RHF Hessian to 7.8e-11. Symmetry-unique
  columns (C2v water⁺ equal to symmetry off to 2e-10 cm⁻¹); `hessian auto`
  takes it, so OH's stretch went 4597.73 → 4597.66 cm⁻¹, PySCF's value.
  The analytic ROHF Hessian has no Raman (ROHF Raman runs on the
  semi-numerical Hessian, see IR and Raman); RI-JK and PCM are refused; ECPs
  and MPI share the UHF code but are not gated for ROHF.
- **Analytic RKS Hessian** (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md` steps
  2.1–2.5, 2026-12-23): LDA, GGA and global hybrids on the RHF route, with
  the XC second derivatives at fixed density (AO third derivatives for GGA),
  the XC derivative Fock V_xc^x, f_xc in the CPKS and in the assembly, and IR
  from the KS field response. Grid-weight derivatives are left out, as in
  PySCF: on the default grid that costs ≤ 0.1 cm⁻¹, so the Hessian is
  admitted only on `fine` or `ultrafine` with the default policy. Every
  element equals PySCF `hessian.RKS` on the same grid to ≤ 7.2e-10
  Ha/Bohr² (SVWN, PBE, B3LYP, Cartesian and spherical); IR to ≤ 7e-6
  km/mol. `hessian auto` takes it for frequencies and the TS starting
  Hessian. Refused before the SCF: coarser grids, meta-GGA, VV10,
  double hybrids, PCM, RI-JK and Raman. Memory and threading (2026-12-24):
  the XC terms are evaluated per screened AO block, never on whole-grid AO
  derivative arrays, and the RKS f_xc acts on all trial densities in one
  threaded pass; ethanol B3LYP / spherical 6-31G* went from 10.6 GB and
  swapping to 28 s and 2.2 GB at four threads, equal to PySCF to 1.2e-9
  Ha/Bohr². Range-separated (erf) hybrids
  (2026-12-23, RKS and UKS): the erfc exchange in the response, the
  derivative Fock and the explicit ERI Hessian, on the second-derivative
  block kernel's erf/erfc passes. CAM-B3LYP and HJS-PBE equal PySCF to
  ≤ 2.8e-9 Ha/Bohr², IR to 2e-6 km/mol. HSE06 is unpinned: libxc's wPBEh
  (Planck's pin against PySCF's 7.1.2) moves it by 4.8e-7. D3/D4 add their
  Hessian block (item 12a, 2026-12-23): central differences of the analytic
  dispersion gradient, no SCF, equal to pyscf-dispersion 1.7.0's analytical
  D3 Hessian to 2.8e-12 Eh/Bohr²; water PBE-D3(BJ) equals PySCF plus that
  block to 1.2e-10.
- **Analytic UKS Hessian** (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md` step 3,
  2026-12-23): the RKS route per spin, with one XC-terms function for both
  references (`ks_xc_nuclear_terms`, one density or α and β) and one response
  builder for RHF, UHF, RKS and UKS. Same functionals and grid rule as RKS.
  Every element equals PySCF `hessian.UKS` on the same grid to ≤ 1.7e-9
  Ha/Bohr² (SVWN, PBE, B3LYP on the C1 water cation, Cartesian and
  spherical); IR to ≤ 1.6e-6 km/mol. `hessian auto` takes it.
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
  hybrids and any libxc functional by name or id. Yukawa screened exchange is
  refused by name.
- **libxc 7.1.2** (`docs/LIBXC_MIGRATION_SCOPE.md` step 1, 2026-12-24), the
  version PySCF 2.15 runs, in place of an unreleased 2023 commit. The double
  hybrids, which no libxc release defines, are Planck's own: weighted libxc
  terms plus the exact-exchange and PT2 fractions, with the old IDs and names.
  Every value moved by at most 2.9e-10 Eh (HSE06); B2PLYP RKS and UKS energies
  on the default grid equal PySCF's to every printed digit, and the analytic
  HSE06 Hessian equals PySCF's to 4.7e-10 Ha/Bohr² (6.3e-7 on the old pin),
  so it is pinned (`water_rks_hse06_analytic_hessian_631g`).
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
- **Grids** (`docs/DFT_GRID_CONVERGENCE.md`, `DFT_DEFAULT_GRID.md`):
  Treutler–Ahlrichs radial (PySCF level table), Lebedev angular, Becke
  partition (threaded), versioned pruning policies (`legacy`,
  `pyscf-nwchem-2.13`, `g4-3-v4`). The default is `pyscf-nwchem-2.13@fine`
  (switched from `legacy@normal` 2026-11-29). It is PySCF's level-5 grid
  point for point, so every DFT pin on the default policy is a PySCF value
  (`tests/pyscf/default_grid_references.py`).
- **AO screening per 128-point block** cuts the AO arrays to what each block
  needs (water12: 27 % kept).
- **No whole-grid dense AO arrays** (`docs/DFT_DENSE_AO_RETIREMENT.md`,
  2026-12-29): the f_xc kernels share the screened blocks instead of copying
  dense arrays, and the DH XC-II term runs one block at a time with that
  block's AO Hessian. H2O2 B2PLYP / cc-pVDZ gradient 805–1103 → 402 MB peak,
  the B3LYP floor, at equal time and identical printed results.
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
  root. Matrix-free since 2027-01-01 (`docs/TDDFT_MATRIX_FREE_SCOPE.md`): no
  nb⁴ tensor and no A or B, equal to the old dense route to 4.2e-13 Ha on
  every TDDFT input. Water / aug-cc-pVTZ CAM-B3LYP, 4 roots: 7 s at four
  threads. Benzene / aug-cc-pVDZ, 10 roots: 134 s, 2.3 GB (not yet checked
  against PySCF). RI-JK included. Seven cases pinned to PySCF, five in a diffuse basis. An unstable reference prints a warning. The same work made
  batched Fock builds fast for antisymmetric densities and for many densities
  at once, which every block response solve uses.
- **Double hybrids** (`docs/DOUBLE_HYBRID_GRADIENTS.md`,
  `DH_IMPLEMENTATION.md`): single points (RKS, UKS, Cartesian and
  spherical; range-separated DH single points only). Analytic gradients,
  geomopt and frequencies for global DH, RKS and UKS, all-electron or
  frozen-core (`mp2_frozen`, frozen virtuals too; 2026-12-23: amplitudes
  embedded in the full KS frame plus the frozen–active blocks, FD-gated to
  ≤ 8.2e-10 Ha/Bohr), Cartesian and spherical (2026-12-23: MOs and densities lifted to Cartesian
  AOs at the gradient boundary; FD-gated to ≤ 8.2e-10 Ha/Bohr on C1 H2O2 and
  CH3 / 6-31G\*), on one streamed matrix-free path. UKS DH gradients need the
  V4 grid at 135 radial shells. **RI PT2** (`mp2_use_ri`, 2026-12-29,
  `docs/RI_DH_GRADIENT.md` steps 1–5): energies equal PySCF DF-MP2 to
  1.6e-11 Eh; gradients, RKS and UKS, Cartesian, spherical and frozen core,
  equal the energy FD to ≤ 3.8e-9 Ha/Bohr, with no four-centre AO tensor and
  no Eq. 47 four-centre pass. The conventional Eq. 47 term runs on the shared
  gradient loop (2026-12-31; spherical H2O2 6-31G\* 31.4 → 1.8 s at four threads).
  **RI-JK in the KS reference** (`scf_ri_jk`, step 6): the response and the
  separable Eq. 46 term on the fitted J/K, through an exact working-basis
  mapping in a spherical basis; energy equal to PySCF `density_fit` + DF-MP2
  to 1.6e-11 Eh, gradients to the energy FD ≤ 4.5e-9 Ha/Bohr. With both, a
  DH gradient evaluates no four-centre integral (`docs/RI_DH_GRADIENT.md`).
- **Spherical KS:** every workflow above.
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
- **Post-HF counterpoise in `hartree-fock`** (`docs/HF_COUNTERPOISE_SCOPE.md`,
  #254, #256): each fragment runs the driver's own single point, so MP2, UMP2,
  CC, CCSD(T) and FCI, Cartesian and spherical. Frozen core per fragment
  (`frozen a b`, also for double hybrids), and BSSE and the interactions split
  into SCF and correlation parts in the report and JSON. Equal to PySCF to
  2e-9 Eh (1e-8 for CCSD(T)). **Post-HF counterpoise energies from versions
  before #254 are Hartree-Fock ones.**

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

- **Build ownership** (A1, [answer](../../docs/BUILD_SHARED_OBJECTS.md)): each
  implementation file is owned by one static library per compile policy its
  consumers use, checked by the evaluated build contract; external requirements
  are target usage requirements, not directory-wide links. Handwritten production
  compilation is down from 1,715 to 332 configured actions for 120 files on
  `devel`, and to 282 with `a1/cc-libraries`.
  - Merged and green on hosted Ubuntu (`devel` run 48341943202, `4e328744`,
    2026-12-09): lookup (#199, 459 → 8), external dependencies (#200; Fortran
    runtime links 91 → 4 executables), basis and integrals with ECP and Rys roots
    (#201, 306 → 18 and 379 → 24), symmetry (#202, 76 → 24).
  - Merged 2026-12-12 (`429c8e6f`; green on hosted Ubuntu in the `devel` push
    48952606143): RI ERI (#203, 21 → 4; hosted PR run green) and the
    DFT/post-HF boundary (#204–#215; [answer](../../docs/POSTHF_DFT_BOUNDARY.md)): SCF's solvers out of
    CASSCF, so `planck-dft` defines no CASSCF symbol; the multipole integrals,
    transforms (12 → 4), PCM and gradient primitives (12 → 6) and io (15 → 3) in
    libraries; the MP2 gradient wrappers and the Fock builders moved so that the
    module graph has no cycle; the SCF loops, their operators and solvers in
    three libraries (53 → 27); populations, ESP, polarizability and bsse in four
    (34 → 12); MP2 and the CPHF solvers in two (42 → 22). `POSTHF_DFT_SRC` is
    deleted: `check_dft_boundary` forbids the DFT targets any CASSCF, CI or CC
    source and `planck_cc_generated` in their build graph.
  - Merged 2026-12-12 (#218, `dee63d49`; green on hosted Ubuntu in the `devel`
    push 48991747043): the DFT sources (171 → 46) in four layers. `planck_dft_support` is one copy; `planck_dft_xc_*` (grid,
    XC kernel and gradient) calls no engine, so MPI folds into OpenMP;
    `planck_dft_core_*` builds J/K and follows the engines; `planck_dft_workflow_*`
    holds the drivers and dispersion, and alone reaches D3/D4.
  - Merged 2026-12-13 (#219, `ca003c2d`): the CC core in one
    policy-free library and the CC integral caches in three (61 → 19), and
    geometry optimization with both Hessians in three (20 → 12); 282 configured
    actions in all. The CC drivers and CASSCF/CI stay with the executables.
  - Merged 2026-12-13 (#221, `227e9d52`): every implementation source
    is owned by a library or listed as staying with the executables, checked by
    `check_executable_sources`; the header-only globs are gone; the macOS
    architecture is pinned; the GMRES and Lebedev headers moved from `dft/` to
    `base/`. All 997 compile commands identical before and after.
  - Merged 2026-12-14 (#224, `a1ed5800`): one consumer helper,
    `planck_consumer(<target> <policy> <modules...>)`, in place of 311
    `planck_link_*` calls, the consumer OpenMP blocks and the `SRC_DIR`
    includes; compile lines unchanged, link lines without duplicate archives.
    A1 is complete.
  - Each slice passed, sequentially on one build: the full build and contracts,
    the strict Python selection, both unlicensed native subsets (library slices),
    102 CTests (101 plus the PySCF equivalence run by hand on the CC slice) and
    297 core cases at one and four threads, eleven generated-CC cases and the
    MPI smoke cases; the boundary steps also the 77
    SOSCF/CASSCF/RASSCF/FCI logs, identical to their baseline, and the MP2
    gradient cases.
- **Calculation-state ownership** (A2,
  [answer](../../docs/CALCULATION_STATE_OWNERSHIP.md)): merged 2026-12-13
  (#211, #212, #220), locally qualified before merge; green on hosted Linux with
  #222. Peak memory unchanged against the pre-transition binaries (#226: water
  dimer aug-cc-pVDZ optimization, conventional 489.0 → 487.7 MB, RI 101.30 →
  101.29 MB, identical energies).
  - One geometry transition, `SCF::move_to_geometry`, for optimization, the
    semi-numerical Hessian, the DFT displaced-geometry paths and the Final
    Symmetry SCF. It drops the SAO basis and group operations, `_eri` and the
    published results; a density carries over only when its provenance (basis,
    size, electrons, multiplicity, reference) matches.
  - `_eri` and the RI caches carry a `CacheKey` and rebuild when it changes.
  - Published results live in `Calculator::Results`, cleared by the transition.
  - Fixed on the way: the Final Symmetry SCF kept the setup's group operations
    after a change of point group and stopped at iteration 1 (CH4 C3v → Td); and
    the RI-JK refusal of full symmetry never fired, so a direct RI-JK SCF built an
    unused exact skeleton ERI.
  - Gates: the 161 gradient, optimization and frequency cases (322 runs) against
    the pre-transition baseline, identical apart from the expected symmetry log
    lines and four imaginary-mode-following JSON files; 102 CTests and 297 core
    cases at one and four threads; MPI smoke.
- **Driver services** (A3, [scope](../../docs/DRIVER_SERVICES.md)): merged
  2026-12-14 to 2026-12-19 (#228–#231, #233, #234, #236, #238, #247, #248, and the
  namespaces in #252). `dft/driver.cpp` went from 6,055 to 413 lines and
  `hf_driver.cpp` from 1,983 to 1,209: the KS potential, prepared system, KS SCF,
  evaluator, response, capabilities and reporting, and on the HF side the
  capabilities, post-HF dispatch and reporting, are separate files.
  - Gate for every step: identical logs and results JSON before and after
    (`tests/log_gate.py`; `HF=1` for every HF case), core at one and four
    threads, CTests, strict Python and MPI.
- **Method support** (B2 slice 1, #249, [answer](../../docs/CAPABILITIES.md)):
  `hartree-fock` decides workflow, reference and method from one table before
  the SCF. Of 1,359 probed inputs, none fails after the SCF any more (173 did).
- **Rotation layout** (B1 slice 1, #249): `RotationBlock` is the one packing of
  an orbital rotation; a wrong shape gives NaN in a Release build.
- **Evaluated build contracts** (B3, #198,
  [answer](../../docs/BUILD_CONTRACTS.md)): CMake's File API graph and CTest
  inventory replace text assertions on `CMakeLists.txt`: eleven oracles stay
  registered and detached from the DFT driver, every owned source has one owner
  per policy, and targets reach only the external builds they may. The workflow
  routing (#225) and double-hybrid source policies (#227) are behavioural tests.
- **Supported generator configurations** (B6, #197,
  [answer](../../docs/CC_GENERATOR_MODES.md)): spatial RCC is mandatory; dressing
  and unadapted RCC are rejected before generation; old caches migrate; historical
  output only through an explicit reproduction API. All 106 generated files
  matched the baseline.
- **CC tensor checked boundaries** (A4, #193,
  [answer](../../docs/CC_TENSOR_VALIDATION.md)): `std::expected` factories,
  checked access and view binding, storage validation at solver boundaries;
  unchecked hot accessors unchanged, with no material slowdown on the selected
  rank-3/4 fixtures.
- **Build isolation and resource discovery** (B4, #196,
  [answer](../../docs/BUILD_ISOLATION.md)): generated headers and dependency trees
  belong to each build, pinned source archives may be shared, and installed
  resources are found relative to the executable. CMake 3.24+ is required.
- Pinned dependencies (Eigen, libmsym, libxc, libecpint, simple-dftd3, dftd4)
  are built by CMake; OpenSSL and BLAS/LAPACK are required system libraries
  (Accelerate on macOS, OpenBLAS in CI). Tests read basis sets from the source
  tree.
- **CI** ([answer](../../docs/CI.md)): early unlicensed jobs (Python and
  generator checks, the generated-UCC compiler checks, serial and OpenMP native
  subsets with GCC and Clang) behind a strict runner that rejects skips (B5, #194), and two licensed
  Linux builds (`PLANCK_CC_MAXORDER` 3 and 4) that build every target and run the
  unit tests, the rank-3 job also the core suite and five MPI smoke cases
  against OpenMPI. `devel` requires all six plus "Licensed validation", which
  fails a fork PR's skipped licensed matrix (B5, 2026-12-14). A real fork PR has
  not been exercised, which is accepted; the Clang jobs are not required checks.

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
