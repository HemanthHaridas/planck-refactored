---
name: Open Work
description: Canonical summary of known gaps, risks, and follow-up work in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, open-work, canonical, roadmap]
---

# Open Work

Last rewritten: 2026-11-29; priorities updated 2026-12-04. This is the canonical list of what remains; what
is done lives in `vault/Status/Completion.md`. Each item names its scope or
answer doc, which holds the measurements and the ruled-out routes. Superseded
plans are in
[the historical archive](History/Open%20Work%20investigations%20through%202026-11-06.md),
which is not a work queue.

This rewrite moved to Completion: CCSD(T) at size, the Λ-CC solver and
unrelaxed 1-RDM, λ in the `.ccamp` and the CC dipole and natural orbitals,
the generated-RCCSDT speedup, the FCIQMC review fixes, and range-separated
RI-JK single points. Since then (2026-11-30): range-separated RI-JK
derivatives (item 10) and the RI kernel work (`docs/RI_KERNEL_PERFORMANCE.md`).

## Priority for a final product

A ranking for a general-purpose program used for routine work: single
points, geometries, frequencies and interaction energies with standard
spherical basis sets. A narrower target reorders it. Numbers are stable
(other docs cite them); closed items keep their line.

**Necessary.** Without these the product is broken or misleading.

1. **CCSD(T): closed 2026-11-29.** ROHF-(T) is item 6; speed work is in §5.
2. **SCF robustness on medium systems.** 32-water RKS hits `max_cycles`
   (4.8 GB; it runs and iterates). Next: step 1, reproduce on the current
   build. `docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`.
3. **Meta-GGA.** r2SCAN, ωB97M-V, M06-2X and TPSSh are rejected
   (`xc_grid.cpp`). Step 1 is τ and V^τ in the SCF, with every non-SCF
   workflow refusing meta-GGA by name: the KS gradient picks its terms by
   `vsigma.cols()` and would otherwise drop the τ term silently. Then
   gradients, the response kernel, VV10. `docs/META_GGA_SCOPE.md`.
4. **Default DFT grid qualified for gradients: closed 2026-11-29.** The
   default is `pyscf-nwchem-2.13@fine` (gradient orientation noise ≤ 3.1e-6
   Ha/Bohr, ≥ 9× under the default tier; legacy was 4–13e-4), and every
   DFT pin on it is a PySCF value. Answer: `docs/DFT_DEFAULT_GRID_SCOPE.md`.
   Left: a user-facing name for the tight preset
   (`pyscf-nwchem-2.13@ultrafine`), then DH auto-select, which first needs
   the UKS DH gradient re-qualified on that preset.
5. **CI running green: closed 2026-11-29.** Run 46226099698 (`847b23c6`):
   both jobs build, 93/93 unit tests, core 186/186. Answer:
   `docs/CI.md`. Callgraph Profiling (`callgraph.yml`) is still
   disabled.

**Expected, with a workaround.**

6. **ROHF correlation:** ROHF-MP2 and its analytic gradient, ROHF-CC and
   ROHF-(T). ROMP2 energies landed 2026-11-29 (steps 1–2). The ROMP2
   gradient needs a new ROHF orbital Hessian / Z-vector over the three ROHF
   blocks (the same operator ROHF stability, SOSCF and polarizability
   need); PySCF has no ROMP2 gradient, so its gate is energy FD.
   ROHF-CCSD needs f_ov ≠ 0, which the generated kernels assume away.
   `docs/ROHF_CORRELATION_SCOPE.md`.
7. **Cheaper frequencies.** Code done; only cluster measurements are left. The semi-numerical Hessian has
   symmetry-unique displacements and MPI across displacements
   (`docs/FREQUENCY_COST.md`). The analytic RHF Hessian
   (`docs/ANALYTIC_HESSIAN.md`) is the default since 2026-12-02
   (`hessian auto`; everything it cannot do falls back to finite
   differences). It has every element equal to PySCF to ≤ 7.8e-10,
   Cartesian and spherical, with ECPs, symmetry and MPI. It is 6.7× faster on
   one node and 6.3× at equal ranks (C1 cyclohexane / 6-31G). It gives IR
   and static Raman from analytic property derivatives
   (`docs/ANALYTIC_PROPERTY_DERIVATIVES.md`). What closes it is scoped in
   `docs/FREQUENCY_CLOSURE_SCOPE.md`:
   - A. imaginary-mode following through `hessian auto`: done 2026-12-02
     (`Freq::compute_selected_hessian`);
   - B. the RI-JK analytic Hessian, with IR and Raman: done 2026-12-02
     (`docs/RI_JK_HESSIAN.md`; every element equal to PySCF
     `df.hessian.rhf`);
   - C. analytic Raman at a laser wavelength (dynamic α): done 2026-12-02
     (`docs/ANALYTIC_DYNAMIC_RAMAN.md`; activities equal the
     semi-numerical run within its step error, ≤ 8.2e-4 Å⁴/amu);
   - E. one pass for (A + B) and (A − B) in the dynamic response: done
     2026-12-04 (`OrbitalHessian::apply_pair`,
     `build_uks_orbital_hessian_pair_op`; every dynamic-α digit unchanged);
   - D. the multi-node, 30–40-atom and memory measurements: open, waits
     for cluster time.

   The UHF and KS analytic Hessians are item 12 (moved out 2026-12-02), so
   item 7 closes with A–D.
8. **Double-hybrid gradient extensions:** spherical (first), frozen-core
   PT2, RI-DH (O9). `docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`.
9. **D4 dispersion.** Three steps mirroring D3; the risks are the dftd4 /
   mctc-lib build next to simple-dftd3 and a PySCF reference on macOS arm64.
   `docs/DISPERSION_D4_SCOPE.md`.
10. **Range-separated RI-JK beyond single points: closed 2026-11-30.**
    Gradients, geomopt, SOSCF and stability through the attenuated fits.
    Answer: `docs/RI_JK_ROUTINE.md` step 18.
11. **IR and Raman spectra: closed 2026-11-30.** IR on every HF/KS
    frequency run, Raman with `raman`, α(ω) and Stokes cross-sections with
    `laser_wavelength`. Answer: `docs/IR_RAMAN_SPECTRA.md`.
12. **Analytic UHF and KS Hessians** (moved out of item 7, 2026-12-02).
    UHF, ROHF, RKS and UKS frequencies run on the semi-numerical Hessian,
    which is the workaround. KS frequencies are most of the routine
    frequency runs, and the RHF analytic Hessian was 4–12× faster at
    equal accuracy. In order:
    - **UHF:** the RHF route with spin-resolved pieces. The UHF
      `OrbitalHessian` already batches. Needed: the UHF derivative Fock
      G^x[Pα, Pβ] (two channels of the multi-density derivative pass), the
      spin-blocked CPHF and the UHF assembly. PySCF `hessian.UHF` is the
      reference.
    - **RKS, then UKS:** the XC second derivatives on the grid (explicit
      term), the XC derivative Fock (V_xc^x), the analytic f_xc kernel in the
      response (exists: `UKSXCKernel::apply_batch`), and the grid-weight
      derivatives. PySCF `hessian.RKS`/`UKS` on the same grid is the
      reference.
    - Range-separated exchange, IR and Raman follow each.

    ROHF needs the ROHF orbital Hessian of item 6 first. Not scoped yet.

**Nice to have.** Imaginary-mode following in `planck-dft` and under PCM;
HF-D3 and modified D3 damping; counterpoise gradients and N-body
counterpoise; ROHF stability, SOSCF and PCM; a spin-polarized inactive core
in ROHF CASSCF; range-separated, solvent, SCS/DOS, meta-GGA and TDDFT
double-hybrid variants; the incremental KS J/K build; `TensorOptimized`
RCCSDT; conventional symmetry-unique ERI storage; further post-HF ghost-atom
checks; RI under MPI step M2 (`docs/RI_MPI_SCOPE.md`).

### Closing order

The priority above is importance; this is the order the open items can
close, by their dependency chains (re-ranked 2026-12-02; closed items leave
the table; re-ranked 2026-12-04, item 7 to the end with the other
hardware-blocked items). Item numbers stay as above.

| Order | Item | Blocked by | Chain |
|---|---|---|---|
| 1 | 3. Meta-GGA | nothing | τ in the SCF with other workflows refusing → gradients → response kernel → VV10 |
| 2 | 9. D4 | dftd4 / mctc-lib build | build → energies → gradients; reference from a hand-built library on macOS, as for D3 |
| 3 | 12. Analytic UHF and KS Hessians | nothing | scope → UHF → RKS → UKS, each with IR (the RHF property route carries over) |
| 4 | 6. ROHF correlation | nothing | ROHF orbital Hessian → ROMP2 gradient (ROMP2 energies done); and in parallel: does determinant-space CC take f_ov ≠ 0? (sets the size) → generated ROHF-CCSD (ccgen leaves canonical-only) → ROHF-(T) |
| 5 | 8. DH gradient extensions | frozen-core MP2 gradients (§2) | spherical → cc-pVDZ UKS FD qualification → frozen-core PT2 → RI-DH |
| 6 | 4, leftovers | a ≥ 12 GB machine | anthracene run → name the tight preset (or open V5) → re-qualify the UKS DH gradient on it, with item 8's qualification → DH auto-select |
| 7 | 2. SCF robustness | a cluster (4.8 GB step 1) | reproduce → SAD, SOSCF stall, level shift, then EDIIS+DIIS by outcome |
| 8 | 7. Cheaper frequencies (finish) | D: cluster time | the multi-node, 30–40-atom and memory measurements (`docs/FREQUENCY_CLOSURE_SCOPE.md`) |

Why this order:

- **Meta-GGA is first**, ahead of D4 and ROHF correlation. It is the only
  open "Necessary" item that needs no hardware, and it carries the
  functionals routine work now uses (r2SCAN, ωB97M-V).
- **D4 follows meta-GGA.** r2SCAN-D4 needs both, and D3 is the workaround
  until then.
- **Analytic UHF and KS Hessians (item 12) come before ROHF correlation**:
  KS frequencies are the bulk of routine frequency runs, and the RHF
  Hessian's response machinery, block solve and property route carry over.
  They follow meta-GGA and D4, which change which functionals users can
  run at all.
- **ROHF correlation and the DH extensions are narrower.** Each serves a
  smaller set of runs and has a working alternative (UHF-based methods,
  Cartesian DH gradients).
- **Orders 6–8 wait on hardware, not code.** Run them whenever cluster or
  large-memory time exists, alongside the code item in progress. Item 2 is
  late only because it is blocked; it remains the top open "Necessary"
  item. Item 7's code is done (A–C and E); only the cluster measurements
  (D) are left, so it closes as soon as cluster time exists.

## 1. Correctness decisions and external dependencies

- **HSE06 energy finite differences are unreliable by construction.** libxc's
  wPBEh `s_scaling_2` jumps by 5.15e-4 at s = 1; the analytic gradient is
  right (≤ 1.2e-10 against PySCF). Henderson et al. (2009) eq. 9 is the smooth
  replacement (libxc's unused `s_scaling_3`, Gaussian's `HSEH1PBE`). Decide
  whether a smooth variant is ever needed (`docs/WPBEH_S_SCALING_SCOPE.md`;
  the research question is `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`).
- **PySCF's DFT gradient is wrong on ECP and ghost atoms** (Bragg radii by
  Z − n_core). Fixed upstream by pyscf/pyscf#3598, released in v2.15.1
  (2026-11-17). R6: drop `patch_pyscf_grid_response_radii` and pin the
  version (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`). Blocked on this Mac:
  v2.15.1 has no macOS arm64 wheel (pyscf/pyscf#3659; its publish job used
  the retired `macos-14` runner, fixed by #3655 after the tag) and its sdist
  does not build (#3656). Wait for the next release, then compare the
  unpatched references against the 2.15.0-patched ones.
- **pyscf-dispersion has no macOS wheel since 1.0.0** (1.0.0's universal2
  wheel carries an x86_64-only library), so Planck's D3 references need a
  hand-built simple-dftd3. Upstream issue pyscf/dispersion#11; fix proposed
  in a PR there (deployment target, pinned gfortran, `macos-15`).
- **`mp2_level_shift` is parsed but nothing reads it.** Wire it or delete
  the keyword.

## 2. Capability gaps

### Spectroscopy

- **Spectroscopy beyond item 11** (`docs/IR_RAMAN_SPECTRA.md`): IR for
  correlated gradients (MP2, double hybrids) needs their relaxed dipole;
  resonance Raman needs damped (complex-ω) response; ROHF and PCM Raman
  wait on their orbital-response operators.

### DFT

- **Rydberg states / diffuse bases** (`docs/RYDBERG_ORBITALS_SCOPE.md`). No
  regression case uses a diffuse basis. The wall is dense TDDFT (two nb⁴
  tensors for range-separated functionals; benzene aug-cc-pVDZ needs 28 GB);
  matrix-free TDDFT can reuse the KS stability (A+B) operators.
- **PCM leftovers** (`docs/PCM_GEOMETRY.md`): imaginary-mode following under
  PCM; tolerance-linked pair screening and a cheaper φ_el contraction.
- **Double hybrids** (`docs/DH_IMPLEMENTATION.md` §9): UKS DH gradients are
  qualified only on STO-3G/6-31G fixtures; O8 response throughput (paired
  J/K, blocked XC action); not covered: range-separated DH gradients,
  solvent, SCS/DOS, meta-GGA, DH TDDFT (spherical, frozen-core and RI are
  item 8).
- **D3 follow-ups** (`docs/DISPERSION_D3.md`): HF-D3, modified damping. The
  references need a hand-built shared simple-dftd3 until pyscf-dispersion
  loads on macOS arm64.
- **Not implemented:** `ImaginaryFollow` in `planck-dft`.

### HF and post-HF

- **CCSD(T) speed** (`docs/CCSD_T_SIZE_SCOPE.md`). Water dimer / cc-pVTZ
  takes ~37 s, CCSD 2.7× PySCF per iteration. Open, in order: R3c (Accelerate
  behind the GEMM helper, 2.5–4× on the GEMMs; needs the B1 build decision),
  R2c (shared builder combinations), R4 (re-measure).
- **Higher (T)-type corrections** (`docs/CCSDT_Q_SCOPE.md`): CCSD[T],
  CCSDT(Q), CCSDTQ(P) and the Λ variants. The non-Λ projections generate
  today; their gates need a CFOUR or MRCC value.
- **Λ-CC** (`docs/CC_LAMBDA_SCOPE.md`):
  - the CC 2-RDM: kernels and gates first, storage when the CC gradient
    needs it (`docs/CC_TWO_RDM_SCOPE.md`);
  - a rank ≥ 3 end-to-end density gate (numpy reference, or FCI where CCSDTQ
    is exact);
  - ESP and charges from the CC density (unrelaxed; the ESP code takes any
    AO density);
  - Λ iterations cost 2.7–3× a T iteration; the lever is building each
    merge's sub-builders once (63 of 170 calls repeat in Λ-CCSD).
- **CC model names** (`docs/CC_APPROXIMATE_MODELS_SCOPE.md`): `ccN` means
  rank N, so `cc3` runs full CCSDT. Left: migrate seven inputs and refuse
  `ccN` (a user decision). CC2/CC3/CCn proper wait for an excited-state CC
  scope.
- **Generated RCCSDT** (`docs/CCGEN_GENERATED_CC_COST.md`): re-run the
  ladder's hand-written timings (it now takes more iterations); its residual
  plateaus near 1.7e-10; decide the default `ccsdt` routing of a dressed
  build.
- **ROHF** beyond item 6: stability, PCM and SOSCF need orbital-response
  machinery for the effective Roothaan Fock; ROHF CASSCF/RASSCF take only a
  closed inactive core; ROHF is outside full-symmetry direct SCF.
- **κ-response engine** (`docs/KAPPA_RESPONSE_ENGINE_SCOPE.md`): ccgen
  deriving orbital response and emitting it onto AO kernels. Not started.
  K0 (an algebraic oracle for `OrbitalHessian`) stands alone; K3 onward
  waits for the analytic RHF Hessian's kernels, and pays only with
  orbital-relaxed MP2/CC gradients as consumers.
- **Frozen-core MP2 gradients** are refused by name: the builders lack the
  frozen–active relaxation blocks (PySCF `grad/mp2.py` L124–132).
- **BSSE:** N-body counterpoise, counterpoise gradients and geomopt,
  counterpoise under PCM (refused), post-HF ghost-reference checks.

## 3. Build and test

- **The libxc pin sits on an API upstream withdrew.** Planck pins
  `4bd0e1e3` (Feb 2023); its multi-term hybrid API and every double-hybrid
  definition were removed upstream and return only in libxc 8.0.0. A bump to
  7.1.2 (PySCF ≥ 2.14's) needs: the hybrid API port in
  `src/dft/base/wrapper.h`, Planck-side double-hybrid definitions (re-gate
  the 39 B2PLYP inputs), `-DMAXORDER=3`, and dropping `ENABLE_XHOST`.
  Measured values move only at roundoff, except HSE06 (1.5–2.7e-10 Eh, the
  `EGscut` fix). Avoid 7.1.0.
- **Every executable recompiles the shared sources**
  (`docs/BUILD_SHARED_OBJECTS_SCOPE.md`): 860 compile jobs for 82 files, and
  hand-written per-test source lists break silently (once more on
  2026-11-29: `planck-cc-arbitrary-solver`). No longer a CI disk problem; it
  is build time and the source-list hazard. Plan: one static `planck_core`
  plus a small `planck_dft`.

## 4. Verification gaps

- **A published head-to-head benchmark against PySCF**
  (`docs/PYSCF_BENCHMARK_SCOPE.md`): Baker's 30-molecule optimization set
  (energies, optimization steps, frequencies) and S66 (energies, SCF
  iterations, time per iteration, memory). Both codes run on the same
  machine under one condition table. Not started.

- **Full symmetry:** D∞h, C∞v and Kh do not use the full-group ERI
  reduction; the spherical full-symmetry ladder should grow beyond NH3/CH4.
- **CASSCF optimizer changes** must rerun the PySCF gates and both SA-2 SAD
  policies (`water_casscf_sa2_sto3g_sad_guess{,_uphill}`, tagged `extended`:
  run with `--suite all --case <id>`). Preserve the plateau exit
  (`sa_g ≤ max(1e-6, tol_mcscf_grad)`).
- **Records to reconcile, not redo blindly:** the Auto-table refit
  (`45ef3cef`) and the Boys v1.2.1 re-pin checklist.

## 5. Performance

None of these blocks correctness. Take each up only with a current profile.

- **DFT:** AO screening stage 2 (port the dense consumers, spatial
  sorting, shell prescreening; `docs/DFT_DEFAULT_GRID_SCOPE.md`); a joint
  J+K pass (J and K are ~41 % of a naphthalene B3LYP gradient run).
- **SCF and ERI kernels** (`docs/ERI_KERNEL_VS_LIBCINT.md`,
  `docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`, `docs/SCF_VS_PYSCF.md`): rerun the
  Planck-vs-PySCF tables; route the conventional Auto hoist through Rys2D;
  G0, R1b, C5, F3 behind their stated thresholds; redundant primitives in
  the `-RIFIT` files.
- **Shell-pair granularity** (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`): B-4,
  Phase C, derivative block fallbacks, Phase E last.
- **RI-JK and BLAS** (`docs/ERI_FOCK_BLAS_SCOPE.md`): the unpacked `B_Q`
  rebuilt every Fock build (~8 %); B1 optional `USE_BLAS`; B3 deferred.
- **Gradients** (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`): block density
  screening, stored-ERI UMP2 response.
- **RI kernels** (`docs/RI_KERNEL_PERFORMANCE.md`): the 3c/2c kernels are
  done (K1-K4, 2026-11-30); what is left is RI-K exploiting B_Q sparsity on
  extended systems, its own scope, and the deferred 3c screening (K2).
- **Post-HF MPI** (`docs/HPC_MPI.md`, `docs/CC_MPI_SCOPE.md`): CC M0 ((T)
  across ranks), M1 (split the CCSD residual), M2 (split memory, only when a
  node saturates); RI M2 (`docs/RI_MPI_SCOPE.md`); the hand-written
  `tensor_backend.cpp` has no OpenMP.
- **CASSCF** (`docs/CASSCF_PERFORMANCE.md`): stopped at 1.3× behind PySCF at
  water cc-pVTZ C2v, accepted; resume only with a new target.
- **FCI F2:** `occupied_orbitals` still returns a vector (~0.1–0.2 %).
- **FCIQMC** (`docs/FCIQMC_SCALING_INVESTIGATION.md`): on the fixed code
  Cr₂ CAS(12,18) projections still sit above the variational bound
  (+0.165–0.231 Eh). Next: the walker scan (25k/100k/400k) on exact
  CAS(12,13), −2064.746875 Eh, off-laptop
  (`tests/inputs/exploratory/fciqmc/cr2_cas12_13_walkers_*.hfinp`). Side
  questions: a −4 mEh mean offset on CAS(12,10) and a shift error bar 2–6×
  the seed spread. The opt-in probabilistic spawning now has no effect and
  can be removed.
- **ccgen generated kernels** (`docs/CCGEN_GENERATED_CC_COST.md`): re-profile
  the production configuration; measure rank 4 on its own (threaded rank 4 is
  slower on Be/STO-3G).

## 6. ccgen

- UCC: `wick`-engine coverage and a durable amplitude-antisymmetry gate; a
  dressed-vs-undressed UCC timing; the order-576 symmetrize pass on a larger
  system; spin-resolved `tensor_symmetries` entries
  (`docs/CCGEN_UNRESTRICTED_CC.md`, `docs/CCGEN_UCC_ORBIT_FOLD.md`).
- Hand-written tensor-solver DIIS fragility; review the small Be rank-4
  reference offset before changing its pin.
- Factorizer: a canonical tie-break for order invariance
  (`docs/CCGEN_RED_TESTS.md`).
- Parallel generation differs from serial (`_wickaccel` not spawn-safe; the
  raw merge is partition-local). Serial is correct;
  `test_parallel_generation_matches_serial` is `expectedFailure`.
- The dressed spin-adapted route is retired; an unexpected pass of its seven
  `expectedFailure` tests means the composition was fixed
  (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`).

## 7. CASSCF

- An unreproduced OpenMP hang (once, 2026-10-28, `water_cas44_631g`, libgomp
  on macOS). If it recurs, capture `sample <pid>`.
- Transcript labels should name the selected candidate uniquely (cosmetic).
  Keep the SA-2 single-pair escape probes.

## 8. Maintenance

- A shared `SpatialQuartetLayout` for the OS, HGP and Rys scratch,
  bitwise-gated across all three engines.
- Deduplicate the full-group AO-transform code (`group_operations.cpp`,
  `mo_symmetry.cpp`).
- Audit reversed-shell-pair reconstruction in the explicit-engine and
  screened gradient fallbacks.
- A geometry-derived working-state object, only for a concrete invalidation
  defect.
