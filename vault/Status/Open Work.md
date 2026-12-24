---
name: Open Work
description: Canonical summary of known gaps, risks, and follow-up work in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, open-work, canonical, roadmap]
---

# Open Work

Rewritten 2026-12-23, after the analytic UHF, RKS and UKS Hessians (item 12). This
is the canonical list of what remains; what is done is in
`vault/Status/Completion.md`. Each item names its scope or answer doc, which
holds the measurements and the ruled-out routes. Superseded plans are in
[the historical archive](History/Open%20Work%20investigations%20through%202026-11-06.md),
which is not a work queue. Branch state and how to run the gates are in
[the handoff](../../docs/INFRASTRUCTURE_HANDOFF.md).

## Priority for a final product

A ranking for a general-purpose program used for routine work: single
points, geometries, frequencies and interaction energies with standard
spherical basis sets. A narrower target reorders it. Item numbers are stable
because other docs cite them, so a closed item keeps a one-line stub.

**Closed:**
- 1. CCSD(T), 2026-11-29.
- 3. Meta-GGA, 2026-12-04 (`docs/META_GGA_SCOPE.md` steps 1–4). Its grid
  requirement is item 13; its leftovers are under §2 DFT.
- 4. The default DFT grid, qualified for gradients, 2026-11-29
  (`docs/DFT_DEFAULT_GRID_SCOPE.md`). Its leftovers are in item 13.
- 5. CI green, 2026-11-29 (`docs/CI.md`).
- 9. D4 dispersion, 2026-12-04 (`docs/DISPERSION_D4.md`).
- 10. Range-separated RI-JK derivatives, 2026-11-30 (`docs/RI_JK_ROUTINE.md`
  step 18).
- 11. IR and Raman spectra, 2026-11-30 (`docs/IR_RAMAN_SPECTRA.md`).
- 14. Reaction paths, 2026-12-23 (`docs/IRC_SCOPE.md`): `tsopt` (#255), and the
  GS2 IRC with `irc` and `tsirc`. Its leftovers (a rotation-invariant sign
  rule, spherical fixtures) are in that doc's "Not done".

### Necessary

Without these the product is broken or misleading.

2. **SCF robustness on medium systems.** 32-water RKS hits `max_cycles`. It
   runs and iterates, at 4.8 GB. Step 1 is to reproduce it on the current
   build, which needs a machine larger than the 8 GB Mac. Scope:
   `docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`.

### Expected, with a workaround

4a. **Default-grid leftovers:** folded into item 13.
6. **ROHF correlation:** the ROMP2 gradient, ROHF-CC and ROHF-(T). ROMP2
   energies are done. Scope: `docs/ROHF_CORRELATION_SCOPE.md`.
   - **ROMP2 gradient.** It needs a new ROHF orbital Hessian / Z-vector over
     the three ROHF blocks. The ROHF analytic Hessian, ROHF stability, SOSCF
     and polarizability need the same operator. PySCF has no ROMP2 gradient,
     so the gate is an energy FD.
   - **ROHF-CCSD** needs f_ov ≠ 0, which the generated kernels assume is
     zero.
7. **Cheaper frequencies: only the cluster measurements are left**
   (`docs/FREQUENCY_CLOSURE_SCOPE.md` piece D): semi-numerical and analytic
   MPI scaling on one and two nodes, a 30–40-atom C1 molecule run both
   ways, and the analytic path's memory. Runbook:
   `tests/benchmarks/CLUSTER_RUNBOOK.md`.
8. **Double-hybrid gradient extensions,** in order: frozen-core PT2, then
   RI-DH (O9). The spherical step is done (2026-12-23). Frozen-core PT2 can now reuse the frozen-core MP2
   gradient's frozen–active blocks (`relaxed_dm1`,
   `docs/FROZEN_CORE_MP2_GRADIENT.md`). Both RKS and UKS DH gradients refuse
   `mp2_frozen` today. Scope:
   `docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`.
12. **Analytic Hessians beyond RHF: what is left after UHF, RKS and UKS.**
    The UHF (#257), RKS (#260) and UKS (`hessian/uks`) Hessians run under
    `hessian auto` with IR, for LDA, GGA and global hybrids on the default
    grid or finer. Every element equals PySCF. Everything else takes the
    semi-numerical Hessian, which is the workaround. Answer:
    `docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`. Left, most-used first:
    - **12a. Dispersion (D3, D4) with KS.** B3LYP-D3-type runs fall back to
      the semi-numerical Hessian today, and they are routine. The dispersion
      energy depends only on the nuclei, so its Hessian is an additive block
      with no orbital response: central differences of the analytic
      dispersion gradient (`DFT::Dispersion::compute`), 6N calls with no SCF.
      Gates: the block against FD of the dispersion energy, and the analytic
      KS+D3 Hessian against the semi-numerical one within its step error.
    - **12b. Range-separated exchange** for RKS and UKS: the long-range kernel
      in every ERI pass. The second-derivative block kernel
      (`hgp_deriv2_block_eri.h`) is Coulomb-only (`covers()` refuses erf), so
      it needs the erf scaling first, mirroring the HGP first-derivative VRR
      (the screened `inv_2_delta` gotcha). Then the long-range derivative Fock
      and long-range K in every response, gated against PySCF `hessian.RKS` /
      `UKS`.
    - **Meta-GGAs:** τ's second derivative, on `grid ultrafine` as their
      gradients are.
    - **KS Raman:** ∂α/∂x needs the third functional derivative of E_xc and
      the nuclear derivative of f_xc.
    - **UHF Raman,** and **RI-JK for UHF and KS**. The fitted ERI Hessian twin
      is RHF only.
    - **ROHF,** after item 6's ROHF orbital Hessian.
    - **Gates not in the suite:** KS with symmetry on, and an ECP radical.
      KS under MPI is gated by `water_rks_pbe_analytic_hessian_mpi_smoke` and
      `h2o_cation_uks_pbe_analytic_hessian_mpi_smoke` (on `irc/gs2`).
    - **The KS speedup over the semi-numerical Hessian is not measured.**
      f_xc dominates every response iteration, and the RKS f_xc runs one
      grid pass per density (UKS batches them all).
13. **The tight grid: a τ-aware pruning rule ("V5") and the tight preset,
    with 4a folded in.** Scopes: `docs/META_GGA_SCOPE.md` step 5 and
    `docs/DFT_DEFAULT_GRID_SCOPE.md`. One item, because the same
    large-aromatic qualification data (anthracene) decides both. The
    workarounds today:
    - Meta-GGA gradients, geomopt and frequencies run only on `grid
      ultrafine` (`validate_qualified_meta_gga_grid`), about 2× the default.
      The default grid failed the orientation audit (benzene M06-L 4.9e-5
      Ha/Bohr against the 3e-5 tier). `@ultrafine` passes with only 3×
      margin (benzene M06-L 9.8e-6), so larger aromatics may need V5 for
      correctness, not just cost.
    - The tight preset (`pyscf-nwchem-2.13@ultrafine`) has no user-facing
      name. Double-hybrid auto-select waits on the UKS DH gradient being
      re-qualified on it.

    In order:
    1. Run anthracene and the other large-aromatic fixtures on a ≥ 12 GB
       machine. Both decisions need that reference-grid data. V5's design
       (step 2) can start before it.
    2. Design V5 and qualify it under `docs/DFT_GRID_CONVERGENCE.md`: XC
       energy, D:V_XC and D:f_XC:D against a large reference grid, with a
       blind holdout. Fixtures: Minnesota functionals, open shells and
       aromatics (the cases that failed), alongside the GGA fixtures.
    3. Rerun the gradient orientation audit
       (`tests/dft_grid_orientation_audit.py`) against the
       `docs/DFT_DEFAULT_GRID_SCOPE.md` tiers.
    4. Choose the tight grid: V5 if it passes at lower cost, otherwise name
       `pyscf-nwchem-2.13@ultrafine`. Relax `validate_qualified_meta_gga_grid`
       for it and re-pin the meta-GGA gradient gates.
    5. Re-qualify the UKS DH gradient on that grid (re-run the FD on
       `ch3_radical_uks_b2plyp_v4_gradient_spherical_ccpvdz`), then DH
       auto-select.

### Nice to have

- Imaginary-mode following in `planck-dft` and under PCM.
- HF-D3 and modified D3 damping.
- Counterpoise gradients, N-body counterpoise, and counterpoise under PCM.
- ROHF stability, SOSCF and PCM.
- A spin-polarized inactive core in ROHF CASSCF.
- Double-hybrid variants: range-separated, solvent, SCS/DOS, meta-GGA, TDDFT.
- The incremental KS J/K build.
- `TensorOptimized` RCCSDT.
- Conventional symmetry-unique ERI storage.
- Further post-HF ghost-atom checks.
- RI under MPI, step M2 (`docs/RI_MPI_SCOPE.md`).

### Closing order

The priority above ranks importance. This is the order the open items can
close in, following their dependency chains (re-derived 2026-12-23).

**In review:** #260 (RKS Hessian), then the `hessian/uks` PR, which waits on
#260 (handoff).

**Dependency edges** (A → B: B cannot close before A):

- ROHF orbital Hessian (item 6) → ROMP2 gradient, the ROHF analytic Hessian
  (item 12), and ROHF stability, SOSCF and polarizability.
- Frozen-core MP2 gradient (done) → frozen-core DH PT2 (item 8) and a
  frozen-core ROMP2 gradient.
- B1, the CC references (§3) → ROHF-CCSD (item 6). A semicanonical reference
  with f_ov ≠ 0 is a third kind of reference. Add it to explicit RCC/UCC
  types, not to the overloaded `CanonicalRHFCCReference`.
- Item 13 step 5 → DH auto-select. (Item 8's cc-pVDZ UKS FD qualification, which it
  waited on, is done.)
- Item 13 (the tight grid) → meta-GGA analytic Hessians on anything but
  `grid ultrafine`.

**Code-blocked chains, in order:**

| Order | Item | Blocked by | Chain |
|---|---|---|---|
| 1 | 12a. Hessians: dispersion | nothing | the D3/D4 Hessian block from central differences of the analytic dispersion gradient → lift the refusal → gates (FD of the dispersion energy; analytic KS+D3 against semi-numerical) |
| 3 | 12b. Hessians: range-separated exchange | nothing | erf in the second-derivative block kernel (gated against FD of the erf first derivatives) → long-range derivative Fock and response K → PySCF gates (RKS, UKS) → the KS symmetry and ECP gates → measure the KS speedup |
| 4 | 8. DH gradient extensions | nothing (the frozen-core MP2 gradient is in) | frozen-core PT2 (spherical and the cc-pVDZ UKS qualification are done) → RI-DH |
| 5 | 6. ROHF correlation, MP2 side | nothing | ROHF orbital Hessian with its own gates (action against FD of the ROHF orbital gradient) → ROMP2 gradient (FD of PySCF ROMP2 energies, C1 fixture) → geomopt and frequencies → the ROHF analytic Hessian, ROHF stability, SOSCF and polarizability |
| 6 | B1, the CC references (§3) | nothing | explicit RCC/UCC reference types, results unchanged |
| 7 | 6. ROHF correlation, CC side | order 6; the determinant-space check is free now | does `solve_determinant_cc` accept f_ov ≠ 0? (decides the size) → ccgen with `canonical_fock=False` → tensor ROHF-CCSD → ROHF-(T) |
| 8 | CASSCF gradients, steps 3–5 (§2) | step 4 waits on a decision | state-averaged (the CI-relaxed SA Hessian in the shared GMRES; PySCF `sacasscf` gates) → RASSCF (**decide**: optimize the RAS1/2/3 rotations, or add their response) → RI-CASSCF |
| 9 | 12. Hessians: KS Raman, UHF Raman, RI-JK | nothing | each on the RHF property and fitted routes |
| 10 | 13. The tight grid (V5 + 4a) | anthracene runs need ≥ 12 GB; step 5 waits on order 4 | V5 design (startable now) + anthracene runs → qualify → orientation audit → choose V5 or name `@ultrafine` → re-qualify the UKS DH gradient → DH auto-select |

**Blocked on hardware** (run whenever the machine exists, alongside the code
above):

| Item | Needs | Chain |
|---|---|---|
| 2. SCF robustness | a machine larger than the 8 GB Mac | reproduce on the current build → SAD, SOSCF stall, level shift, then EDIIS+DIIS, depending on what the reproduction shows |
| 7. Cheaper frequencies (D) | cluster time | the multi-node, 30–40-atom and memory measurements |
| 13, step 1 | ≥ 12 GB | the anthracene and large-aromatic reference-grid runs |
| FCIQMC walker scan (§5) | off the laptop | Cr₂ CAS(12,13) at 25k/100k/400k walkers |

**Blocked upstream:** R6, waiting on a PySCF release with a macOS arm64 wheel
(→ drop `patch_pyscf_grid_response_radii`); pyscf-dispersion's macOS wheel
(→ easier HF-D3 and modified-damping references).

**Waiting on a decision, not on code:**
- a smooth wPBEh variant (§1);
- `mp2_level_shift` wired in or deleted (§1);
- refusing `ccN` and migrating the seven inputs (§2);
- the RASSCF gradient route (order 7);
- the libxc bump to 7.1.2 (§3).

Why this order:

- **Item 12a, the dispersion Hessian, first.** It is the smallest item on the
  list (an additive nuclear block, no orbital response, no SCF), and it moves
  the most common fallback, D3/D4-corrected KS frequencies, onto the analytic
  Hessian.
- **Item 12b, range-separated exchange, after the frozen-core MP2 gradient.**
  It needs a new erf second-derivative kernel before anything else, which
  makes it the larger of the two.
- **Item 8 before item 6.** Its frozen-core PT2 step is startable now, and
  production DH geometries are frozen-core. Item 6's MP2 side can run in parallel. Its CC side waits on
  B1, because adding the f_ov reference before the RCC/UCC split would mean a
  second rewrite.
- **CASSCF steps 3–5 are narrower** (excited-state geometries). The
  state-specific gradient covers ground states.
- **Raman and RI-JK for the open-shell and KS Hessians come late.** Raman
  runs are rarer than frequency runs, and the semi-numerical Hessian covers
  them correctly.
- **Item 13 sits late for its hardware, not for its importance.** Its
  workarounds are correct today, and V5's design needs no hardware. It moves
  ahead if a larger aromatic fails the ultrafine tier.

## 1. Correctness decisions and external dependencies

- **HSE06 energy finite differences are unreliable by construction.**
  libxc's wPBEh `s_scaling_2` jumps by 5.15e-4 at s = 1. The analytic
  gradient is right (≤ 1.2e-10 against PySCF). Henderson et al. (2009) eq. 9
  is the smooth replacement (libxc's unused `s_scaling_3`; Gaussian's
  `HSEH1PBE`). Open decision: is a smooth variant ever needed? Docs:
  `docs/WPBEH_S_SCALING_SCOPE.md`, `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`.
- **PySCF's DFT gradient is wrong on ECP and ghost atoms.** It sets Bragg
  radii by Z − n_core. Fixed upstream in v2.15.1 (pyscf/pyscf#3598), which
  has no macOS arm64 wheel (pyscf/pyscf#3659) and whose sdist does not build
  (#3656). Next (R6): at the next release, compare the unpatched references
  against the 2.15.0-patched ones, then drop `patch_pyscf_grid_response_radii`
  and pin the version (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`).
- **pyscf-dispersion has no working macOS wheel on PyPI since 1.0.0.** Its
  universal2 wheel carries an x86_64-only library. The fix is
  pyscf/dispersion#14 (deployment target, gfortran pinned to GCC 15, the
  arm64 job on `macos-15`), open for issue #11. Its fork run built the arm64
  1.7.0 wheel, which the analytic D3 Hessian gate uses; how to fetch and
  install it is in `tests/pyscf/d3_hessian_references.py`. Once #14 is
  released, the D3 references (`d3_references.py`) can drop the hand-built
  library and move to it.
- **`mp2_level_shift` is parsed but applied nowhere.** The only code that
  reads it is the double-hybrid gradient guard, which refuses a non-zero
  value. Either wire it into the MP2 denominators or delete the keyword.

## 2. Capability gaps

### Spectroscopy

- IR for correlated gradients (MP2, double hybrids) needs their relaxed
  dipole.
- Resonance Raman needs damped (complex-ω) response.
- ROHF Raman and PCM Raman wait on their orbital-response operators.
- Analytic Raman outside RHF is item 12. The semi-numerical route covers UHF
  and KS Raman today.

### DFT

- **Rydberg states and diffuse bases** (`docs/RYDBERG_ORBITALS_SCOPE.md`).
  No regression case uses a diffuse basis. The wall is dense TDDFT:
  range-separated functionals need two nb⁴ tensors, so benzene aug-cc-pVDZ
  needs 28 GB. Matrix-free TDDFT can reuse the KS stability (A + B)
  operators.
- **The PCM term of the orbital Hessian** (`docs/CAPABILITIES.md`).
  Stability analysis, SOSCF (which falls back to DIIS under PCM),
  polarizability and TDDFT all need it. It enters the singlet channels only.
- **PCM leftovers** (`docs/PCM_GEOMETRY.md`): imaginary-mode following under
  PCM, tolerance-linked pair screening, a cheaper φ_el contraction.
- **Double hybrids** (`docs/DH_IMPLEMENTATION.md` §9): UKS DH gradients are
  qualified only on STO-3G/6-31G fixtures. O8: response throughput (paired
  J/K, blocked XC action). Not covered: range-separated DH gradients,
  solvent, SCS/DOS, meta-GGA, DH TDDFT. Frozen-core and RI are item 8
  (spherical is done).
- **D3 follow-ups** (`docs/DISPERSION_D3.md`): HF-D3 and modified damping.
  Their references need a hand-built shared simple-dftd3 until
  pyscf-dispersion loads on macOS arm64.
- **`ImaginaryFollow` in `planck-dft`** is refused by name.
- **Meta-GGA leftovers** (`docs/META_GGA_SCOPE.md`; the grid rule is item
  13):
  - VV10 in the response kernels (TDDFT, SOSCF, stability, polarizability,
    Raman) needs the VV10 second derivative. Those workflows refuse VV10 by
    name today.
  - Laplacian-dependent functionals (BR89, TB09) stay refused until one is
    wanted.
  - PCM and D3 with a meta-GGA run, but no case covers them.

### HF and post-HF

- **CCSD(T) speed** (`docs/CCSD_T_SIZE_SCOPE.md`). Water dimer / cc-pVTZ
  takes ~33 s. Open, in order:
  1. One large product per contraction outside the GEMM helper's OpenMP
     loops, so BLAS threads it (the isolated products gain 6–12×, the loops
     1.8×).
  2. R2c: shared builder combinations.
  3. R4: re-measure against PySCF.
- **Higher (T)-type corrections** (`docs/CCSDT_Q_SCOPE.md`): CCSD[T],
  CCSDT(Q), CCSDTQ(P) and their Λ variants. The non-Λ projections already
  generate; their gates need a CFOUR or MRCC value.
- **Λ-CC** (`docs/CC_LAMBDA_SCOPE.md`):
  - the CC 2-RDM: kernels and gates first, storage once the CC gradient
    needs it (`docs/CC_TWO_RDM_SCOPE.md`);
  - an end-to-end density gate at rank ≥ 3, against a numpy reference or
    against FCI where CCSDTQ is exact;
  - ESP and charges from the CC density (unrelaxed; the ESP code accepts any
    AO density);
  - speed: a Λ iteration costs 2.7–3× a T iteration. The lever is building
    each merge's sub-builders once; 63 of 170 calls repeat in Λ-CCSD.
- **CC model names** (`docs/CC_APPROXIMATE_MODELS_SCOPE.md`). `ccN` means
  rank N, so `cc3` runs full CCSDT. Left: migrate seven inputs and refuse
  `ccN` (your decision). CC2, CC3 and CCn proper wait for an excited-state CC
  scope.
- **Generated RCCSDT** (`docs/CCGEN_GENERATED_CC_COST.md`): re-run the
  hand-written timings in the ladder (the generated solver now takes more
  iterations); its residual plateaus near 1.7e-10; decide whether `ccsdt`
  routes to a dressed build by default. The four
  `{h2,lih,water,ch4}_rccsdt_sto3g` cases fail on routing, a known defect.
- **ROHF beyond item 6:** stability, PCM and SOSCF need orbital-response
  machinery for the effective Roothaan Fock; ROHF CASSCF/RASSCF accept only a
  closed inactive core; ROHF is outside full-symmetry direct SCF.
- **κ-response engine** (`docs/KAPPA_RESPONSE_ENGINE_SCOPE.md`): ccgen
  deriving the orbital response and emitting it onto AO kernels. Not
  started. K0, an algebraic oracle for `OrbitalHessian`, stands alone. K3
  onward pays off only once orbital-relaxed MP2/CC gradients consume it.
- **CASSCF gradients** (`docs/CASSCF_GRADIENTS_SCOPE.md`): the
  state-specific gradient, optimizations and frequencies are merged (#250,
  #251). State-averaged, RASSCF and RI-CASSCF gradients follow (closing order
  7).
- **BSSE:** N-body counterpoise, counterpoise gradients and geomopt, and
  counterpoise under PCM (refused today).

## 3. Build and test

- **Infrastructure/design remediation**
  ([scope](../../docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md)). A1, A2 and A3
  are complete; B1 and B2 have their first slices merged. Open:
  - **B1**: separate restricted and unrestricted CC references (slice 1,
    orbital rotations, merged in #249). The generator emits the type's name,
    so its emitters and tests move too.
  - **B2** ([answer](../../docs/CAPABILITIES.md)): slices 1 and 2 merged
    (#249, #253). The spherical, RI-MP2 and RI-JK checks of `hartree-fock`
    could become columns of `METHOD_SUPPORT`.
  - **After A3:** the `WorkingState` grouping (A2 2c, about 300 references),
    immutable configuration, and merging the RKS/UKS SCF loops with shared
    HF convergence (which also takes in the per-loop final-check bodies).
    Each needs its own scope and numerical gates.
  - **B5:** exercise a real fork PR (needs a second GitHub account) and any
    macOS or alternate-compiler runs. **B7:** runtime provisioning. **B8:**
    structured results from `Calculator::Results`. It inherits the older
    `_cas_*` fields on `Calculator`, which the checkpoint reads, and the
    non-finite policy of `num` in `results_json.h`.
  - **A4 follow-up:** public tensor fields and raw-pointer view lifetimes
    still require caller discipline.
- **Doc renames.** 18 answers are still named `_SCOPE`, `_HANDOFF` or
  `_PLAN`, with 228 references. `build/cp-1/resume/rename_docs.py` does the
  rename; a rehearsal passed. Build and smoke after applying it.
- **The libxc pin uses an API that upstream removed.** Planck pins
  `4bd0e1e3` (Feb 2023). Its multi-term hybrid API and every double-hybrid
  definition were removed upstream and return only in libxc 8.0.0. A bump
  to 7.1.2 (what PySCF ≥ 2.14 uses) needs:
  - the hybrid API ported in `src/dft/base/wrapper.h`;
  - Planck-side double-hybrid definitions, then re-gating the 39 B2PLYP
    inputs;
  - `-DMAXORDER=3`;
  - dropping `ENABLE_XHOST`.

  Measured values move only at roundoff, except HSE06 (1.5–2.7e-10 Eh,
  from the `EGscut` fix). Avoid 7.1.0.
- **Callgraph Profiling** (`.github/workflows/callgraph.yml`) is still
  disabled.

## 4. Verification gaps

- **A published head-to-head benchmark against PySCF**
  (`docs/PYSCF_BENCHMARK_SCOPE.md`). Not started. Baker's 30-molecule
  optimization set (energies, optimization steps, frequencies) and S66
  (energies, SCF iterations, time per iteration, memory), both codes on the
  same machine under one condition table.
- **Full symmetry:** D∞h, C∞v and Kh do not use the full-group ERI
  reduction. The spherical full-symmetry test ladder should grow beyond
  NH3/CH4.
- **Any CASSCF optimizer change** must rerun the PySCF gates and both SA-2
  SAD policies (`water_casscf_sa2_sto3g_sad_guess{,_uphill}`, tagged
  `extended`: run them with `--suite all --case <id>`). It must keep the
  plateau exit (`sa_g ≤ max(1e-6, tol_mcscf_grad)`).
- **Thread-count identity on Linux at nb ≥ 65.** Every nb³ product (Cᵀ M C)
  called from serial code is threaded by the OpenMP OpenBLAS at
  `OMP_NUM_THREADS` (it ignores `OPENBLAS_NUM_THREADS`), whose threaded and
  serial drivers can round differently on x86 (R11). No gate covers a system
  that large. Decide between serial BLAS outside Planck's loops (cost:
  threaded BLAS for large products) and a gate that accepts it.
- **The log gate does not compare `.uvvis.dat` files,** only the peak table
  built from the same spectrum.
- **Records to reconcile, not redo blindly:** the Auto-table refit
  (`45ef3cef`) and the Boys v1.2.1 re-pin checklist.

## 5. Performance

None of these blocks correctness. Take each up only with a current profile.

- **DFT:**
  - AO screening stage 2: port the dense consumers, spatial sorting, shell
    prescreening (`docs/DFT_DEFAULT_GRID_SCOPE.md`).
  - A joint J+K pass. J and K are ~41 % of a naphthalene B3LYP gradient run.
  - The RKS f_xc in the analytic Hessian runs one grid pass per density;
    `UKSXCKernel::apply_batch` is the batched shape (item 12).
- **SCF and ERI kernels** (`docs/ERI_KERNEL_VS_LIBCINT.md`,
  `docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`, `docs/SCF_VS_PYSCF.md`): rerun the
  Planck-vs-PySCF tables; route the conventional Auto hoist through Rys2D;
  G0, R1b, C5 and F3, each behind its stated threshold; the redundant
  primitives in the `-RIFIT` files.
- **Shell-pair granularity** (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`):
  B-4, Phase C, derivative block fallbacks, then Phase E last.
- **RI-JK and BLAS** (`docs/ERI_FOCK_BLAS_SCOPE.md`): the unpacked `B_Q` is
  rebuilt every Fock build (~8 %). B3, LAPACK `dsyevd` for large
  diagonalizations with an n ≈ 200 cutoff, waits until a run at nb ≳ 1000
  shows diagonalization in the phase timer.
- **Gradients** (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`): block density
  screening, and a stored-ERI UMP2 response.
- **RI** (`docs/RI_KERNEL_PERFORMANCE.md`): RI-K exploiting B_Q sparsity on
  extended systems (its own scope), and the deferred 3c screening (K2). The
  RI-JK Fock build runs one fitted J/K per channel, with no shared pass.
- **Post-HF MPI** (`docs/HPC_MPI.md`, `docs/CC_MPI_SCOPE.md`): CC M0, (T)
  across ranks; CC M1, split the CCSD residual; CC M2, split memory, only
  once a node saturates; RI M2 (`docs/RI_MPI_SCOPE.md`). The hand-written
  `tensor_backend.cpp` threads only the dressed triples residual.
- **CASSCF** (`docs/CASSCF_PERFORMANCE.md`): stopped at 1.3× behind PySCF on
  water cc-pVTZ C2v, which was accepted. Resume only with a new target.
- **FCI F2:** `occupied_orbitals` still returns a vector (~0.1–0.2 %).
- **FCIQMC** (`docs/FCIQMC_SCALING_INVESTIGATION.md`). The Cr₂ CAS(12,18)
  projections still sit above the variational bound, by 0.165–0.231 Eh.
  - Next: the walker scan (25k/100k/400k) on exact CAS(12,13), −2064.746875
    Eh, off the laptop
    (`tests/inputs/exploratory/fciqmc/cr2_cas12_13_walkers_*.hfinp`).
  - Side questions: a −4 mEh mean offset on CAS(12,10), and a shift error
    bar 2–6× the seed spread.
  - The opt-in probabilistic spawning no longer has any effect and can be
    removed.
- **ccgen generated kernels** (`docs/CCGEN_GENERATED_CC_COST.md`):
  re-profile the production configuration, and measure rank 4 on its own
  (threaded rank 4 is slower on Be/STO-3G).

## 6. ccgen

- **RCC quadruples are not folded by their block symmetry** (found
  2026-12-10). The RCC T emit folds only the `aab` triples
  (`AAB_TRIPLES_GROUP`); UCC folds every block, quadruples included
  (`docs/CCGEN_UCC_ORBIT_FOLD.md`). Folding the two RCC CCSDTQ sectors by
  `block_symmetry_group` (order 32 for `aabb`, 36 for `aaab`) before
  factorizing, as triples are, measured on the production route: quadruples
  terms 11,001 → 1,331 (8.3×), residual loop volume 3.1e16 → 6.4e15 (4.8×) at
  o = 10, v = 50, for a 4.2e12 symmetrizer pass; builders unchanged (269). The
  fold is exact only if each sector's T residual has that symmetry, measured
  for triples (4e-15) but not for quadruples. Needed: a value gate like
  `UCCOrbitFoldTests` for the RCC quadruples sectors, and the amplitude
  symmetry kept by every RCC seed and restart path. Fewer terms also shrink the
  rank-4 TUs and their shard counts.
- **Sum-level CSE for every operand, not only `t2` and `v`** (found
  2026-12-10). A DAG shares products; it cannot express
  A·B₁ + A·B₂ → A·(B₁ + B₂). `merge_operand_reads` (R2/R2b) does that for
  `t2` and `v` only. Generalized to any operand read with the same spelling
  against partners with the same index set, on the production residuals after
  every current pass (upper bound: the partner sums' cost and memory are not
  counted), at o = 10, v = 50:

  | | Residual contractions | Residual volume saved | Main shared operands |
  | --- | --- | ---: | --- |
  | CCSD | 72 → 26 | 5.7 % | `t1` |
  | CCSDT | 298 → 103 | 48.4 % | `t1`, `t3` |
  | CCSDTQ | 11,333 → 858 | 68.5 % | `t2`, `t3`, `t1` |
  | CCSDTQ, quadruples folded first | 1,663 → 365 | 57.9 % | `t2`, `t1`, `t3` |

  At rank 4 much of it overlaps the quadruples fold above: the largest
  unmerged group is 56 terms reading `t2(c,d,k,n)` against one builder with
  permuted indices and alternating signs. Fold, then merge: about 3.1e16 →
  2.7e15 residual volume. CSE's old objections do not apply here: the index
  mislabelling claim was retracted (`aa7cb613`), and the compile-time blow-up
  came from extracting ~1,544 builders, where merging shrinks the code.
  Order: spin-adapt → folds → factorize → DAG → sum-merge. Each pass needs the
  numeric gate CSE never got (rewritten residual against unrewritten).
  - **Why R2 leaves rank-4 `t2` groups alone.** Not a defect: `analyse`
    rejects a term whose partner has more indices than the operand
    (`len(set(rest_idx)) > len(a.indices)`, "Y no larger than A", written
    against the rank-2 outer product `t1·t2`, which would make Y o⁴v⁴). The
    guard rejects 0 `t2` terms at CCSD, 3 at CCSDT and 6,350 at CCSDTQ (227
    groups, 6,115 merges); the largest Y those groups need is 2.5e9 elements
    (~19 GiB). A memory bound is still needed, but against the target
    residual block (already resident) or the M1/M2 budgets of the memory
    regime (see the DAG entry), with one Y built and freed per group, not
    against the size of A.
- **Retire `PLANCK_CC_INCLUDE_INTERMEDIATES`.** Mandatory spin adaptation
  (B6) makes it inert: CMake passes `--include-intermediates` and the
  generator drops it silently (this build has it `ON`). `apply_cse` has no
  caller outside tests. Refuse the option at configure time, as B6 did for
  the other retired modes, and delete the dead CSE code once the sum-merge
  above replaces it.
- **No contraction DAG in code generation** (found 2026-12-10, not scoped).
  The emit is a forest of per-term trees with one level of sharing:
  - `factorize.best_contraction_tree` picks each residual term's binary tree on
    its own; every strictly-internal node becomes a named operator, and equal
    nodes across terms share one name (`_manifold_operators_impl`, plus
    `merge_plan` for transposes).
  - `node_to_term` defines an operator over all of its subtree's leaves, never
    over other operators. `factored_builder_steps` re-derives each builder's
    tree with private scratch (`X1`, `X2`, …) and does not look up whether a
    scratch node is already an operator, so a sub-contraction shared by two
    builders, or one that is itself an operator, is computed again in each.
  - Order is list position, checked after the fact
    (`validate_intermediate_specs`, use-before-def); nothing builds a
    dependency graph or sorts it.

  Three open items are symptoms of this: Λ-CCSD's 63 repeated sub-builder
  calls of 170 (`docs/CC_LAMBDA_SCOPE.md`, the T emit too), R2c's linearly
  dependent builder combinations (`docs/CCSD_T_SIZE_SCOPE.md`), and nested
  operators rebuilt inside other builders (unmeasured). One hash-consed node
  table over every manifold's trees, topologically sorted, with each node
  built once and freed after its last use, would address all three.

  It has to sit inside ccgen's existing memory regime
  (`docs/CCGEN_INTERMEDIATE_MEMORY_LOCALITY.md`), whose one named open
  follow-on, cross-operator scratch and tile sharing, is this DAG. That regime
  is M1 (`max_operator_bytes`, inline any operator over a footprint cap), M2
  (`select_best_of_both`, joint FLOP/memory selection under a total budget),
  M3.0 (factored builder bodies) and M3.2 (stride-ordered loops). It sizes
  each operator on its own and has no lifetimes; the DAG adds them, so peak
  memory becomes the maximum live set along the topological order rather than
  a sum of footprints. Production runs only M3: `_print_cpp_planck` calls
  `factorize_equations` without `max_operator_bytes` or
  `memory_budget_bytes`, CMake has no knob for either, and the
  `--intermediate-*-memory-budget-mb` CLI flags reach only the CSE route,
  which mandatory spin adaptation forces off.

  Measured 2026-12-10, T residuals of the production RCC emit (derived
  dressing, spin-adapted), every builder's tree keyed with `node_key`;
  loop-volume proxy at o = 10, v = 50, each residual term as one nest:

  | | Builders | Builder steps, forest → DAG | Builder volume saved | Whole-evaluation proxy saved |
  | --- | ---: | --- | ---: | ---: |
  | CCSD | 57 | 56 → 33 | 19.5 % | 7.3 % |
  | CCSDT | 129 | 137 → 78 | 38.9 % | 4.5 % |
  | CCSDTQ | 269 | 346 → 217 | 23.2 % | 0.4 % |

  Every repeated node is a builder recomputed inside another builder's tree
  (13 / 32 / 53 nodes). The DAG pays at ranks 2–3; at rank 4 the 11,337
  residual contractions (3.1e16 against 5.8e14 for all builders) dominate.
  Static count only: matching keys can differ by a permutation (permuted reads
  needed), and a shared node stays live until its last reader, which M2's
  footprint-sum budget cannot see. Next: Λ, where the 63-of-170
  repeat was timed. Coordinate with the CCSD(T) speed items in §2 (R2c),
  which touch the same emitter.
- **UCC** (`docs/CCGEN_UNRESTRICTED_CC.md`, `docs/CCGEN_UCC_ORBIT_FOLD.md`):
  `wick`-engine coverage and a durable amplitude-antisymmetry gate; a
  dressed-vs-undressed UCC timing; the order-576 symmetrize pass on a larger
  system; spin-resolved `tensor_symmetries` entries.
- **Hand-written tensor-solver DIIS is fragile.** Review the small Be rank-4
  reference offset before changing its pin.
- **Factorizer:** a canonical tie-break, so results don't depend on term
  order (`docs/CCGEN_RED_TESTS.md`).
- **Parallel generation differs from serial.** `_wickaccel` is not
  spawn-safe, and the raw merge is partition-local. Serial is correct;
  `test_parallel_generation_matches_serial` is marked `expectedFailure`.
- **The dressed spin-adapted route is retired.** If one of its seven
  `expectedFailure` tests passes unexpectedly, the composition was fixed
  (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`).

## 7. CASSCF

- **An unreproduced OpenMP hang** (once, 2026-10-28, `water_cas44_631g`,
  libgomp on macOS). If it recurs, capture `sample <pid>`.
- **Transcript labels** should name the selected candidate uniquely
  (cosmetic). Keep the SA-2 single-pair escape probes.

## 8. Maintenance

- **Reports compute what they print:** `log_esp_report_dft` and both
  `log_multipole_report`s, though a report should compute nothing (left by
  A3).
- A shared `SpatialQuartetLayout` for the OS, HGP and Rys scratch,
  bitwise-gated across all three engines.
- Deduplicate the full-group AO-transform code (`group_operations.cpp`,
  `mo_symmetry.cpp`).
- Audit reversed-shell-pair reconstruction in the explicit-engine and
  screened gradient fallbacks.
- Recording the frame in the density provenance (A2 stage 4), once a caller
  reuses a density across a reorientation; none does today.
