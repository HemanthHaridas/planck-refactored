---
name: Open Work
description: Canonical summary of known gaps, risks, and follow-up work in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, open-work, canonical, roadmap]
---

# Open Work

Closing order re-derived 2026-12-21 from the dependency chains. Infrastructure (§3)
updated 2026-12-18. Last rewritten: 2026-12-04, when meta-GGA (item 3) closed and its
τ-aware pruning rule became item 13. This is the canonical list of what remains. What
is done lives in `vault/Status/Completion.md`. Each item names its scope or
answer doc, which holds the measurements and the ruled-out routes. Superseded
plans are in
[the historical archive](History/Open%20Work%20investigations%20through%202026-11-06.md),
which is not a work queue.

## Priority for a final product

A ranking for a general-purpose program used for routine work: single
points, geometries, frequencies and interaction energies with standard
spherical basis sets. A narrower target reorders it. Item numbers are stable
because other docs cite them, so a closed item keeps a one-line stub.

**Closed:**
- 1. CCSD(T), 2026-11-29.
- 3. Meta-GGA, 2026-12-04 (`docs/META_GGA_SCOPE.md` steps 1–4): energies;
  gradients, geomopt and frequencies on `grid ultrafine`; the response
  kernel; VV10 energies and gradients. Its grid requirement is item 13; its
  leftovers are under §2 DFT.
- 4. The default DFT grid, qualified for gradients, 2026-11-29
  (`docs/DFT_DEFAULT_GRID_SCOPE.md`). Its leftovers are in item 13.
- 5. CI green, 2026-11-29 (`docs/CI.md`).
- 9. D4 dispersion, 2026-12-04 (`docs/DISPERSION_D4.md`): dftd4 v4.3.1 on
  simple-dftd3's mctc-lib; BLAS and LAPACK became Planck requirements.
- 10. Range-separated RI-JK derivatives, 2026-11-30 (`docs/RI_JK_ROUTINE.md`
  step 18).
- 11. IR and Raman spectra, 2026-11-30 (`docs/IR_RAMAN_SPECTRA.md`).

### Necessary

Without these the product is broken or misleading.

2. **SCF robustness on medium systems.** 32-water RKS hits `max_cycles`; it
   runs and iterates, at 4.8 GB. Step 1 is to reproduce it on the current
   build. It waits for a larger machine (decided 2026-12-21: not on the
   8 GB Mac). Scope: `docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`.
14. **Reaction paths: IRC and transition-state optimization.** The last
    workflow missing from the capabilities, with no workaround: Planck has
    no saddle-point search and no path following (`ImaginaryFollow` only
    steps off a saddle toward a minimum). Step 1 is P-RFO TS optimization
    with Bofill updates, which the IRC reuses; it is on `ts/tsopt` and passed
    its full gate 2026-12-21. Step 2 is the
    Gonzalez–Schlegel IRC in mass-weighted Cartesians, from `tsopt`'s result
    (`tsirc`) or a given TS. Both binaries, on the existing gradient runners,
    Hessians and endpoint optimizer. Gated against
    PySCF + geomeTRIC 1.1 (endpoints, E(s) at common arc length, the TS
    frequency). Scope: `docs/IRC_SCOPE.md`.

### Expected, with a workaround

4a. **Default-grid leftovers:** folded into item 13 (2026-12-04), which
   needs the same anthracene qualification data.
6. **ROHF correlation:** the ROMP2 gradient, ROHF-CC and ROHF-(T).
   ROMP2 energies are done (2026-11-29). Scope:
   `docs/ROHF_CORRELATION_SCOPE.md`.
   - **ROMP2 gradient.** It needs a new ROHF orbital Hessian / Z-vector
     over the three ROHF blocks. ROHF stability, SOSCF and polarizability
     need the same operator. PySCF has no ROMP2 gradient, so the gate is an
     energy FD.
   - **ROHF-CCSD** needs f_ov ≠ 0, which the generated kernels assume is
     zero.
7. **Cheaper frequencies: only the cluster measurements are left.**
   - Done (`docs/FREQUENCY_CLOSURE_SCOPE.md`): A, imaginary-mode following
     under `hessian auto`; B, the RI-JK analytic Hessian; C, analytic Raman
     at a laser wavelength; E, the dynamic response in one integral pass.
   - **D, open, needs cluster time:** semi-numerical and analytic MPI scaling
     on one and two nodes, a 30–40-atom C1 molecule run both ways, and the
     analytic path's memory. Runbook: `tests/benchmarks/CLUSTER_RUNBOOK.md`.
8. **Double-hybrid gradient extensions,** in order: spherical, frozen-core
   PT2, then RI-DH (O9). Frozen-core PT2 waits on frozen-core MP2 gradients
   (§2). The scope's step-2 correctness check is settled: both RKS and UKS DH
   gradients refuse `mp2_frozen` (`validate_dh_gradient_pt2_options`).
   Scope: `docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`.
12. **Analytic UHF and KS Hessians.** Not scoped yet. Today UHF, ROHF, RKS
    and UKS frequencies run on the semi-numerical Hessian, which is the
    workaround. KS runs are most routine frequency runs, and the RHF
    analytic Hessian was 4–12× faster at equal accuracy. In order:
    - **UHF.** The RHF route with spin-resolved pieces; the UHF
      `OrbitalHessian` already batches. Needed: the UHF derivative Fock
      G^x[Pα, Pβ] (two channels of the multi-density derivative pass), the
      spin-blocked CPHF and the UHF assembly. Reference: PySCF
      `hessian.UHF`.
    - **RKS, then UKS.** Needed: the XC second derivatives on the grid, the
      XC derivative Fock V_xc^x, and the grid-weight derivatives. The
      analytic f_xc kernel for the response already exists
      (`UKSXCKernel::apply_batch`). Reference: PySCF `hessian.RKS` / `UKS`
      on the same grid.
    - Range-separated exchange, IR and Raman follow each of these.
    - ROHF needs item 6's ROHF orbital Hessian first.
13. **The tight grid: a τ-aware pruning rule ("V5") and the tight preset,
    with 4a folded in.** Scopes: `docs/META_GGA_SCOPE.md` step 5 and
    `docs/DFT_DEFAULT_GRID_SCOPE.md` (the default-grid leftovers). One item,
    because the same large-aromatic qualification data (anthracene) decides
    both. The workarounds today:
    - Meta-GGA gradients, geomopt and frequencies run only on `grid
      ultrafine` (`validate_qualified_meta_gga_grid`), about 2× the default.
      The default grid failed the orientation audit (benzene M06-L 4.9e-5
      Ha/Bohr against the 3e-5 tier), and `@ultrafine` passes with only 3×
      margin (benzene M06-L 9.8e-6), so larger aromatics may need V5 for
      correctness, not just cost.
    - The tight preset (`pyscf-nwchem-2.13@ultrafine`) has no user-facing
      name, and double-hybrid auto-select waits on the UKS DH gradient being
      re-qualified on it.

    In order:
    1. Run anthracene (and the other large-aromatic fixtures) on a ≥ 12 GB
       machine: the reference-grid data both decisions need. V5's design
       (step 2) can start before it.
    2. Design V5 and qualify it under `docs/DFT_GRID_CONVERGENCE.md`: XC
       energy, D:V_XC and D:f_XC:D against a large reference grid, with a
       blind holdout. Fixtures: Minnesota functionals, open shells and
       aromatics (the cases that failed), alongside the GGA fixtures the
       default grid was qualified on. The f_XC term uses the meta-GGA
       response kernel (item 3).
    3. Rerun the gradient orientation audit
       (`tests/dft_grid_orientation_audit.py`, GGA and `meta_gga` fixtures)
       against the `docs/DFT_DEFAULT_GRID_SCOPE.md` tiers.
    4. Choose the tight grid: V5 if it passes at lower cost, otherwise name
       `pyscf-nwchem-2.13@ultrafine`. Relax `validate_qualified_meta_gga_grid`
       for it and re-pin the meta-GGA gradient gates.
    5. Re-qualify the UKS DH gradient on that grid, together with item 8's
       cc-pVDZ FD qualification, then DH auto-select.

### Nice to have

- Imaginary-mode following in `planck-dft` and under PCM.
- HF-D3 and modified D3 damping.
- Counterpoise gradients and N-body counterpoise.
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
close in, following their dependency chains (re-derived 2026-12-21). It
covers the §2 and §3 items that block a priority item or are in flight, not
only the numbered ones. Between 2026-12-04 and 2026-12-21 no numbered item
moved; the work went to A3, B1/B2, CASSCF gradients and counterpoise.

**Dependency edges** (A → B: B cannot close before A):

- ROHF orbital Hessian (item 6, step 2b) → ROMP2 gradient, the ROHF analytic
  Hessian (item 12), and ROHF stability, SOSCF and polarizability (nice to
  have).
- Frozen-core MP2 gradient (§2) → frozen-core DH PT2 (item 8, step 2) and a
  frozen-core ROMP2 gradient.
- B1, the CC references (§3) → ROHF-CCSD (item 6, step 3). A semicanonical
  reference with f_ov ≠ 0 is a third kind of reference. Add it to explicit
  RCC/UCC types, not to the overloaded `CanonicalRHFCCReference`.
- Spherical DH gradient (item 8, step 1) → the cc-pVDZ UKS FD qualification →
  item 13 step 5 (re-qualifying the UKS DH gradient on the tight grid) → DH
  auto-select.
- Counterpoise step 1 (#254, merged) → steps 2 and 3 (#256).
- Spherical MP2 gradients (done) → item 8 step 1. Nothing else blocks it.

**Code-blocked chains, in order:**

| Order | Item | Blocked by | Chain |
|---|---|---|---|
| 1 | In review: counterpoise steps 2 and 3 | #256; full gate passed 2026-12-22 | merge (`docs/HF_COUNTERPOISE_SCOPE.md`: a `frozen a b` line per fragment in both binaries; SCF and correlation parts in the report and JSON) |
| 1b | 14. IRC and TS optimization | step 1 is #255; its B3LYP TS case gets a NaN Hessian at the final frequency check on Linux CI only (macOS passes), under investigation | step 0 (`tsopt`/`irc`/`tsirc`, the shared saddle check, the mode sign rule) → step 1 (P-RFO `tsopt` with Bofill updates, both binaries) → step 2 (GS2 IRC reusing the Bofill update; `tsirc` at one Hessian) |
| 2 | 12. Analytic UHF and KS Hessians | nothing (ROHF waits on order 5) | scope → UHF → RKS → UKS, each with IR and Raman (the RHF property route carries over) → range-separated exchange |
| 3 | Frozen-core MP2 gradient (§2) | nothing | frozen–active relaxation block in `build_rmp2_lagrangian` and the UMP2 builder, PySCF `MP2(frozen=…).Gradients()` gate (PySCF ≥ 2.15) |
| 4 | 8. DH gradient extensions | step 2 on order 3 | spherical (startable now) → cc-pVDZ UKS FD qualification → frozen-core PT2 → RI-DH |
| 5 | 6. ROHF correlation, MP2 side | nothing | ROHF orbital Hessian with its own gates (action against FD of the ROHF orbital gradient; the second derivative) → ROMP2 gradient (FD of PySCF ROMP2 energies, C1 fixture) → geomopt and frequencies. Then: ROHF analytic Hessian (item 12), ROHF stability, SOSCF and polarizability |
| 6 | B1, the CC references (§3) | nothing | explicit RCC/UCC reference types, results unchanged |
| 7 | 6. ROHF correlation, CC side | order 6; the determinant-space check is free now | does `solve_determinant_cc` accept f_ov ≠ 0? (decides the size) → ccgen with `canonical_fock=False` → tensor ROHF-CCSD → ROHF-(T) (same generator change) |
| 8 | CASSCF gradients, steps 3–5 (§2) | step 4 waits on a decision | state-averaged (expose the CI-relaxed SA Hessian to the shared GMRES; PySCF `sacasscf` gates) → RASSCF (**decide**: optimize the RAS1/2/3 rotations, or add their response) → RI-CASSCF |
| 9 | 13. The tight grid (V5 + 4a) | anthracene runs need ≥ 12 GB; step 5 waits on order 4's cc-pVDZ qualification | V5 design (startable now) + anthracene runs → qualify (energy, D:V_XC, D:f_XC:D, holdout) → orientation audit → choose V5 or name `@ultrafine`, relax the `grid ultrafine` gate and re-pin → re-qualify the UKS DH gradient → DH auto-select |

**Blocked on hardware** (run whenever the machine exists, alongside the code
above):

| Item | Needs | Chain |
|---|---|---|
| 2. SCF robustness | a machine larger than the 8 GB Mac (decided 2026-12-21) | reproduce on the current build → SAD, SOSCF stall, level shift, then EDIIS+DIIS, depending on what the reproduction shows |
| 7. Cheaper frequencies (D) | cluster time | the multi-node, 30–40-atom and memory measurements (`tests/benchmarks/CLUSTER_RUNBOOK.md`) |
| 13, step 1 | ≥ 12 GB | the anthracene and large-aromatic reference-grid runs |
| FCIQMC walker scan (§5) | off the laptop | Cr₂ CAS(12,13) at 25k/100k/400k walkers |

**Blocked upstream:** R6, waiting on a PySCF release with a macOS arm64
wheel (→ drop `patch_pyscf_grid_response_radii`); pyscf-dispersion's macOS
wheel (→ easier HF-D3 and modified-damping references, §2 DFT).

**Waiting on a decision, not on code:** a smooth wPBEh variant (§1);
`mp2_level_shift` wired in or deleted (§1); refusing `ccN` and migrating the
seven inputs (§2); the RASSCF route (order 8); the libxc bump to 7.1.2 (§3).

Why this order:

- **Order 1 first** because it is done but for review. Step 1 changed
  `Driver::run`, and it is in `devel` now (#254), so later branches start
  from it.
- **Item 14 right after.** It is the last workflow missing outright, it
  needs nothing else, and step 1 is one module on existing machinery.
- **Item 12 next.** It is the most-used gap: KS runs are most frequency
  runs, and the RHF Hessian's response machinery, block solve and property
  route carry over. Its UHF, RKS and UKS parts need nothing else.
- **The frozen-core MP2 gradient moves up from §2.** It is small, PySCF can
  gate it, and it unblocks item 8 step 2 and a frozen-core ROMP2 gradient.
  Production DH and MP2 geometries are frozen-core.
- **Item 8 before item 6.** Its spherical step is startable now and feeds item
  13's last step. Item 6's MP2 side (order 5) can run in parallel. Its CC
  side waits on B1, because adding the f_ov reference before the RCC/UCC
  split would mean a second rewrite.
- **CASSCF steps 3–5 are narrower** (excited-state geometries). The
  state-specific gradient covers ground states.
- **Item 13 sits late for its hardware, not for its importance.** Its
  workarounds (`grid ultrafine`, an unnamed tight preset) are correct today.
  V5's design needs no hardware. It moves ahead if a larger aromatic fails
  the ultrafine tier.
- **Item 2 is the only open "Necessary" item,** and it waits for a machine
  larger than the 8 GB Mac.

## 1. Correctness decisions and external dependencies

- **HSE06 energy finite differences are unreliable by construction.**
  libxc's wPBEh `s_scaling_2` jumps by 5.15e-4 at s = 1. The analytic
  gradient is right (≤ 1.2e-10 against PySCF).
  - Henderson et al. (2009) eq. 9 is the smooth replacement (libxc's unused
    `s_scaling_3`; Gaussian's `HSEH1PBE`).
  - Open decision: is a smooth variant ever needed?
  - Docs: `docs/WPBEH_S_SCALING_SCOPE.md`, and for the research question
    `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`.
- **PySCF's DFT gradient is wrong on ECP and ghost atoms.** It sets Bragg
  radii by Z − n_core.
  - Fixed upstream by pyscf/pyscf#3598, released in v2.15.1 (2026-11-17).
  - R6: drop `patch_pyscf_grid_response_radii` and pin the version
    (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`).
  - Blocked on this Mac. v2.15.1 has no macOS arm64 wheel: pyscf/pyscf#3659,
    because its publish job used the retired `macos-14` runner (fixed by
    #3655, after the tag). Its sdist does not build either (#3656).
  - Next: wait for the next release, then compare the unpatched references
    against the 2.15.0-patched ones.
- **pyscf-dispersion has no working macOS wheel since 1.0.0.** Its
  universal2 wheel carries an x86_64-only library, so Planck's D3
  references need a hand-built simple-dftd3. Upstream issue
  pyscf/dispersion#11; a fix is proposed in a PR there (deployment target,
  pinned gfortran, `macos-15`).
- **`mp2_level_shift` is parsed but applied nowhere.** The only code that
  reads it is the double-hybrid gradient guard, which refuses a non-zero
  value. Either wire it into the MP2 denominators or delete the keyword.

## 2. Capability gaps

### Spectroscopy

- **Beyond item 11** (`docs/IR_RAMAN_SPECTRA.md`):
  - IR for correlated gradients (MP2, double hybrids) needs their relaxed
    dipole.
  - Resonance Raman needs damped (complex-ω) response.
  - ROHF Raman and PCM Raman wait on their orbital-response operators.

### DFT

- **Rydberg states and diffuse bases** (`docs/RYDBERG_ORBITALS_SCOPE.md`).
  No regression case uses a diffuse basis.
  - The wall is dense TDDFT: range-separated functionals need two nb⁴
    tensors, so benzene aug-cc-pVDZ needs 28 GB.
  - Matrix-free TDDFT can reuse the KS stability (A + B) operators.
- **PCM leftovers** (`docs/PCM_GEOMETRY.md`): imaginary-mode following under
  PCM; tolerance-linked pair screening; a cheaper φ_el contraction.
- **Double hybrids** (`docs/DH_IMPLEMENTATION.md` §9):
  - UKS DH gradients are qualified only on STO-3G/6-31G fixtures.
  - O8: response throughput (paired J/K, blocked XC action).
  - Not covered: range-separated DH gradients, solvent, SCS/DOS, meta-GGA,
    DH TDDFT. Spherical, frozen-core and RI are item 8.
- **D3 follow-ups** (`docs/DISPERSION_D3.md`): HF-D3 and modified damping.
  Their references need a hand-built shared simple-dftd3 until
  pyscf-dispersion loads on macOS arm64.
- **`ImaginaryFollow` in `planck-dft`** is refused by name.
- **Meta-GGA leftovers** (`docs/META_GGA_SCOPE.md`; the grid rule is item
  13):
  - VV10 in the response kernels (TDDFT, SOSCF, stability, polarizability,
    Raman) needs the VV10 second derivative; those workflows refuse VV10
    by name today.
  - Laplacian-dependent functionals (BR89, TB09) stay refused until one is
    wanted.
  - PCM and D3 with a meta-GGA run but no case covers them.

### HF and post-HF

- **CCSD(T) speed** (`docs/CCSD_T_SIZE_SCOPE.md`). Water dimer / cc-pVTZ
  takes ~33 s since B1 sent the GEMM helper's products to BLAS (R3c, done
  2026-12-04: CCSD iteration 0.82 → 0.59 s). Open, in order:
  1. One large product per contraction outside the helper's OpenMP loops,
     so BLAS threads it (the isolated products gain 6–12×, the loops 1.8×).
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
  rank N, so `cc3` runs full CCSDT.
  - Left: migrate seven inputs and refuse `ccN`. That is your decision.
  - CC2, CC3 and CCn proper wait for an excited-state CC scope.
- **Generated RCCSDT** (`docs/CCGEN_GENERATED_CC_COST.md`):
  - re-run the hand-written timings in the ladder (the generated solver now
    takes more iterations);
  - its residual plateaus near 1.7e-10;
  - decide whether `ccsdt` routes to a dressed build by default.
- **ROHF beyond item 6:**
  - stability, PCM and SOSCF need orbital-response machinery for the
    effective Roothaan Fock;
  - ROHF CASSCF/RASSCF accept only a closed inactive core;
  - ROHF is outside full-symmetry direct SCF.
- **κ-response engine** (`docs/KAPPA_RESPONSE_ENGINE_SCOPE.md`): ccgen
  deriving the orbital response and emitting it onto AO kernels. Not
  started.
  - K0, an algebraic oracle for `OrbitalHessian`, stands alone.
  - K3 onward waits for the analytic RHF Hessian's kernels, and pays off
    only once orbital-relaxed MP2/CC gradients consume it.
- **CASSCF gradients** (`docs/CASSCF_GRADIENTS_SCOPE.md`). Step 1, the
  state-specific gradient, is #250. Step 2, optimizations and frequencies that
  stay on one CASSCF solution or stop, is #251, pinned against PySCF.
  State-averaged, RASSCF and RI-CASSCF gradients follow.
- **Frozen-core MP2 gradients** are refused by name: the builders lack the
  frozen–active relaxation blocks (PySCF `grad/mp2.py` L124–132). Item 8's
  frozen-core PT2 waits on this.
- **BSSE:** N-body counterpoise, counterpoise gradients and geomopt,
  counterpoise under PCM (refused today).
  - Post-HF and spherical counterpoise in `hartree-fock`: step 1 of the
    [scope](../../docs/HF_COUNTERPOISE_SCOPE.md) is #254 (merged).
    Steps 2 (frozen core per fragment) and 3 (SCF and correlation parts in
    the report and JSON) are on `bsse/frozen-and-report` and passed their full
    gate on 2026-12-22; the PR is not open yet.

## 3. Build and test

- **Infrastructure/design remediation**
  ([scope](../../docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md): order of work, each
  finding's evidence and gates). Delivered milestones are in Completion. Open, in
  order:
  - A1 (build ownership) and A2 (state ownership) are complete on `devel`
    (#224, #226 merged 2026-12-14); A2's `WorkingState` grouping and density
    frame can follow A3 now. B5's required checks are on: `devel` is protected.
  - **B1**: separate restricted and unrestricted CC references. Slice 1, orbital
    rotations, is merged (#249).
  - **B2** ([findings](../../docs/CAPABILITIES.md)): slice 1, methods, is merged
    (#249). Slice 2, the functionals and the parser's rules, is merged (#253). It refuses stability analysis and TDDFT with PCM
    until the orbital Hessian has a solvent term.
  - Branch state and how to run the gates:
    [the handoff](../../docs/INFRASTRUCTURE_HANDOFF.md).
  - B5 left: exercise a real fork PR (needs a second GitHub account) and any
    macOS or alternate-compiler runs; B7 provisioning; B8 structured results.
  - A4 follow-up: public tensor fields and raw-pointer view lifetimes still
    require caller discipline; checked APIs do not make invalid unchecked access
    safe.
- **The libxc pin uses an API that upstream removed.** Planck pins `4bd0e1e3`
  (Feb 2023). Its multi-term hybrid API and every double-hybrid definition
  were removed upstream and only return in libxc 8.0.0.
  - A bump to 7.1.2 (what PySCF ≥ 2.14 uses) needs:
    - the hybrid API ported in `src/dft/base/wrapper.h`;
    - Planck-side double-hybrid definitions, then re-gating the 39 B2PLYP
      inputs;
    - `-DMAXORDER=3`;
    - dropping `ENABLE_XHOST`.
  - Measured values move only at roundoff, except HSE06 (1.5–2.7e-10 Eh,
    from the `EGscut` fix).
  - Avoid 7.1.0.
- **Callgraph Profiling** (`.github/workflows/callgraph.yml`) is still
  disabled.

## 4. Verification gaps

- **A published head-to-head benchmark against PySCF**
  (`docs/PYSCF_BENCHMARK_SCOPE.md`). Not started.
  - Baker's 30-molecule optimization set: energies, optimization steps,
    frequencies.
  - S66: energies, SCF iterations, time per iteration, memory.
  - Both codes on the same machine, under one condition table.
- **Full symmetry:** D∞h, C∞v and Kh do not use the full-group ERI
  reduction. The spherical full-symmetry test ladder should grow beyond
  NH3/CH4.
- **Any CASSCF optimizer change** must rerun:
  - the PySCF gates;
  - both SA-2 SAD policies (`water_casscf_sa2_sto3g_sad_guess{,_uphill}`).
    They are tagged `extended`, so run them with
    `--suite all --case <id>`.

  It must also keep the plateau exit (`sa_g ≤ max(1e-6, tol_mcscf_grad)`).
- **Thread-count identity on Linux at nb ≥ 65.** Every nb³ product
  (Cᵀ M C) called from serial code is threaded by the OpenMP OpenBLAS at
  `OMP_NUM_THREADS` (it ignores `OPENBLAS_NUM_THREADS`), whose threaded and
  serial drivers can round differently on x86 (R11). No gate covers a system
  that large. Decide between serial BLAS outside Planck's loops (cost:
  threaded BLAS for large products) and a gate that accepts it.
- **Records to reconcile, not redo blindly:** the Auto-table refit
  (`45ef3cef`) and the Boys v1.2.1 re-pin checklist.

## 5. Performance

None of these blocks correctness. Take each up only with a current profile.

- **DFT:**
  - AO screening stage 2: port the dense consumers, spatial sorting, shell
    prescreening (`docs/DFT_DEFAULT_GRID_SCOPE.md`).
  - A joint J+K pass. J and K are ~41 % of a naphthalene B3LYP gradient run.
- **SCF and ERI kernels** (`docs/ERI_KERNEL_VS_LIBCINT.md`,
  `docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`, `docs/SCF_VS_PYSCF.md`):
  - rerun the Planck-vs-PySCF tables;
  - route the conventional Auto hoist through Rys2D;
  - G0, R1b, C5 and F3, each behind its stated threshold;
  - the redundant primitives in the `-RIFIT` files.
- **Shell-pair granularity** (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`):
  B-4, Phase C, derivative block fallbacks, then Phase E last.
- **RI-JK and BLAS** (`docs/ERI_FOCK_BLAS_SCOPE.md`):
  - the unpacked `B_Q` is rebuilt every Fock build (~8 %);
  - B3: LAPACK `dsyevd` for large diagonalizations, with an n ≈ 200 cutoff;
    deferred until a run at nb ≳ 1000 shows diagonalization in the phase
    timer. (B1, Eigen products through BLAS, landed 2026-12-04.)
- **Gradients** (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`): block density
  screening, and a stored-ERI UMP2 response.
- **RI** (`docs/RI_KERNEL_PERFORMANCE.md`): RI-K exploiting B_Q sparsity on
  extended systems (its own scope), and the deferred 3c screening (K2). The
  RI-JK Fock build runs one fitted J/K per channel, with no shared pass.
- **Post-HF MPI** (`docs/HPC_MPI.md`, `docs/CC_MPI_SCOPE.md`):
  - CC M0: (T) across ranks;
  - CC M1: split the CCSD residual;
  - CC M2: split memory, only once a node saturates;
  - RI M2 (`docs/RI_MPI_SCOPE.md`);
  - the hand-written `tensor_backend.cpp` threads only the dressed triples
    residual (`paper`, 2026-12-16).
- **CASSCF** (`docs/CASSCF_PERFORMANCE.md`): stopped at 1.3× behind PySCF on
  water cc-pVTZ C2v, which was accepted. Resume only with a new target.
- **FCI F2:** `occupied_orbitals` still returns a vector (~0.1–0.2 %).
- **FCIQMC** (`docs/FCIQMC_SCALING_INVESTIGATION.md`). On the fixed code the
  Cr₂ CAS(12,18) projections still sit above the variational bound, by
  0.165–0.231 Eh.
  - Next: the walker scan (25k/100k/400k) on exact CAS(12,13), −2064.746875
    Eh. Run it off the laptop
    (`tests/inputs/exploratory/fciqmc/cr2_cas12_13_walkers_*.hfinp`).
  - Side questions: a −4 mEh mean offset on CAS(12,10), and a shift error
    bar 2–6× the seed spread.
  - The opt-in probabilistic spawning no longer has any effect and can be
    removed.
- **ccgen generated kernels** (`docs/CCGEN_GENERATED_CC_COST.md`):
  re-profile the production configuration, and measure rank 4 on its own
  (threaded rank 4 is slower on Be/STO-3G).

## 6. ccgen

- **UCC** (`docs/CCGEN_UNRESTRICTED_CC.md`, `docs/CCGEN_UCC_ORBIT_FOLD.md`):
  - `wick`-engine coverage and a durable amplitude-antisymmetry gate;
  - a dressed-vs-undressed UCC timing;
  - the order-576 symmetrize pass on a larger system;
  - spin-resolved `tensor_symmetries` entries.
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

- A shared `SpatialQuartetLayout` for the OS, HGP and Rys scratch,
  bitwise-gated across all three engines.
- Deduplicate the full-group AO-transform code (`group_operations.cpp`,
  `mo_symmetry.cpp`).
- Audit reversed-shell-pair reconstruction in the explicit-engine and
  screened gradient fallbacks.
- Grouping the geometry-derived working state behind accessors (A2 2c, with A3)
  and recording the frame in the density provenance (A2 stage 4).
