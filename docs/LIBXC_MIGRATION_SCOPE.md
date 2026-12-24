# libxc migration: off the unreleased pin, onto released 7.x

**Question.** How does Planck move from its libxc pin, `4bd0e1e3`
(5.0.0-799, Feb 2023, a master-branch commit that was never released), to a
released libxc, and which release?

**Answer.** Planck runs **libxc 7.1.2** (`f1eb21e8`), the version PySCF 2.15
runs (step 1, done 2026-12-24). The double hybrids, which no libxc release
defines, are Planck's own: a functional is a list of weighted libxc terms plus
its exact-exchange and PT2 fractions (`src/dft/base/wrapper.h`). Every value
moved by at most 2.9e-10 Eh. 7.2.2 was measured (step 2) and gains nothing
measurable, so Planck stays on 7.1.2 with PySCF.

## What changed upstream

- **Releases.** Tags on gitlab.com/libxc/libxc run to **7.2.2**
  (2026-12-23, `8e13dca2`). Before it: 7.2.1 (2026-12-13, `f5607cc4`), 7.2.0
  (2026-12-08), 7.1.2 (`f1eb21e8`). There is no 8.0.0, and `devel` equals
  7.2.2. The 7.2.2 changelog says 7.3 will be CMake-only and **keep the 7.x
  programming interface**. The multi-term hybrid API is not coming back.
- **PySCF.** The reference venv (PySCF 2.15.0) runs libxc **7.1.2**.
- **Avoid 7.1.0** (wPBEh constants, `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`)
  **and 7.2.0**. 7.2.0 broke the LDA-correlation spin interpolation at ζ = 0
  and ±1/2 (SVWN triplet TDDFT, PBE and SCAN correlation potentials) and the
  derivatives of the scaled erfc (HSE, LC-ωPBE). Both were fixed in 7.2.1.

## What the pin had that 7.x does not

| Pin | Used in Planck for | 7.x |
|---|---|---|
| `xc_hyb_type()`, `XC_HYB_SEMILOCAL/HYBRID/CAM/CAMY/CAMG/DOUBLE_HYBRID/MIXTURE` | `is_hybrid`, `is_global_hybrid`, `is_range_separated`, `is_double_hybrid` | gone |
| `hyb_number_terms`, `hyb_type[]`, `hyb_coeff[]`, `hyb_omega[]`, `XC_HYB_FOCK/PT2/ERF_SR/YUKAWA_SR/GAUSSIAN_SR` | the exact-exchange and PT2 fractions | gone: one `cam_omega, cam_alpha, cam_beta` triple, plus the flags `XC_FLAGS_HYB_CAM` / `CAMY` |
| B2PLYP (713), B2GPPLYP (721), ωB2PLYP (722), ωB2GPPLYP (723), PBE0-DH (725), PBE0-2 (726), PBE-QIDH (727), LS1DH-PBE (728) | every double-hybrid input | gone, the IDs not even in `xc_funcs_removed.h` |
| family `GGA` for a hybrid GGA | the grid layer's dispatch | `XC_FAMILY_HYB_GGA` / `HYB_MGGA` / `HYB_LDA` |
| `xc.h` includes the functional IDs | `XC_GGA_X_WPBEH` and the table | `xc_funcs.h` must be included |
| `-DDISABLE_KXC=OFF` | f⁽³⁾ for the DH gradient and the KS Hessians | `-DMAXORDER=3` (default 2) |
| `ENABLE_XHOST` (on by default, `-march=native`) | turned off for portability | gone; 7.x never adds `-march` |

Unchanged: `xc_hyb_exx_coef` and `xc_hyb_cam_coef` (both read the triple and
are safe on any functional), `xc_nlc_coef`, the `xc_{lda,gga,mgga}_*`
evaluators (now with `const` inputs), the thresholds, the ext-params calls and
the info getters. The build is still one static `libxc.a`.

## How Planck does it

Every caller goes through `DFT::XC::Functional::create(id, spin)` and the
eight `evaluate_{lda,gga,mgga}_{exc_vxc,fxc,kxc}` methods. A functional is
rebuilt in the other spin mode from its `id()`. So the port lives inside that
class, and no caller learns which libxc it runs on.

- **A `Functional` is a list of (libxc id, weight) terms plus (ω, α, β) and a
  PT2 fraction.**
  - A libxc functional is one term of weight 1. It is evaluated straight into
    the output arrays, as before.
  - A Planck functional evaluates each term into scratch and forms Σ wₜ outₜ.
    Every libxc output is linear in the weight, so this is exact at every
    derivative order.
  - Its flags combine those of the terms: a derivative exists only if every
    term has it, Laplacian or VV10 if any term needs it. They are read
    through `flags()`, and the thresholds through `dens_threshold()` and its
    siblings (the largest over the terms). No caller reads the raw
    `xc_func_type` any more.
- **The table** (`planck_functionals`) holds the eight double hybrids. Each
  keeps the pin's ID, name and description, so inputs, checkpoints and logs
  are unchanged. The coefficients are those of the pin's
  `hyb_gga_xc_b2plyp.c` and `hyb_gga_xc_pbe_dh.c`:
  - B2PLYP: 0.47 B88 + 0.73 LYP, α = 0.53, PT2 0.27.
  - B2GPPLYP: 0.35 B88 + 0.64 LYP, α = 0.65, PT2 0.36.
  - ωB2PLYP: 0.47 ITYH(ω = 0.30) + 0.73 LYP, α = 1, β = −0.47, PT2 0.27.
  - ωB2GPPLYP: 0.35 ITYH(ω = 0.27) + 0.64 LYP, α = 1, β = −0.35, PT2 0.36.
  - The PBE-DH family: (1 − aₓ) PBE_X + (1 − c) PBE_C, α = aₓ, PT2 c.

  ITYH's own default ω is 0.2, so each row sets its ω as the term's
  `_omega` ext param. `functional_id` and `functional_name` check the table
  before libxc.
- **Hybrid classification from the triple.**
  - Range-separated: `XC_FLAGS_HYB_CAM`, `CAMY`, `LC` or `LCY` (for a table
    row, ω and β non-zero).
  - Global hybrid: a hybrid that is neither range-separated nor double.
  - Double hybrid: PT2 ≠ 0.
  - Yukawa: `CAMY` / `LCY`, refused by name as before. libxc 7 has no
    Gaussian-attenuated hybrid.

  α is the full-range Fock fraction and β the short-range-only one, the
  convention the pin's term table had. HSE06, CAM-B3LYP, ωB97, ωB97X-V and
  their range-separated workflows confirm it.
- **The family** is stored as the semilocal one (`HYB_GGA` → `GGA`). The grid
  layer dispatches on it, and hybridness is carried by the triple.
- **The same definition as PySCF's.** PySCF defines B2PLYP as
  `0.53*HF + 0.47*B88, 0.73*LYP` + 0.27 MP2 on libxc 7.1.2, so double-hybrid
  energies now have an external reference on the default grid.

**Ruled out: double hybrids from libxc's Python generator, or as a libxc
patch.**
- **The generator.** libxc 7.x's SymPy pipeline (`python/`,
  `scripts/sympy2c/compile.py`) generates single semilocal kernels with their
  derivatives. Mixtures are hand-written C: 7.2.2's B3LYP is `xc_mix_init`
  over existing IDs plus `xc_hyb_init_hybrid`. A double hybrid's semilocal
  part is such a mixture of kernels that already exist (B88, LYP, PBE,
  ITYH), so there is nothing new to generate.
- **What 7.x lacks is the PT2 fraction**, and `xc_func_type` has no field for
  it. Planck holds it in any design.
- **The patch.** Restoring `hyb_gga_xc_b2plyp.c` with the 7.x calls would
  give back an ID for the semilocal and exact-exchange part. It would also be
  a local patch to rebase at every upstream release, and the PT2 table would
  still be needed. The weighted terms need neither.
- The generator is the right tool for a new semilocal formula, such as the
  smooth wPBEh of `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`.

## Step 1: 7.1.2, done 2026-12-24

**Before and after.** Every `planck-dft` case was run on the old pin and on
7.1.2. 158 cases were compared; the 24 RI-JK cases needed a setup the
comparison script lacked, and all of them pass their pins. Largest changes:

| Quantity | Largest | Where |
|---|---|---|
| total energy | 2.9e-10 Eh | HSE06, every one of the largest (libxc's wPBEh `EGscut` fix) |
| gradient | 2.4e-11 Ha/Bohr | single gradients; two D3/D4 water-dimer optimizations end 1–3e-9 apart (the optimizer amplifies roundoff) |
| dipole | 9.3e-9 au | apart from `hi_cation_uks_pbe_def2svp_ecp_stability` (3.6e-7): its hole sits in a degenerate π pair, so its density is not unique (see its input), and its energy moved 1.8e-10 |

**Gates.**
- All 205 non-MPI `planck-dft` cases pass at their pins. Only one pin moved:
  the printed energy of `water_cation_uks_hse06_stability_ccpvtz`, by 1e-10 Eh
  in the last digit (HSE06).
- The double-hybrid cases pass unchanged at their pins (1e-8), the frozen-core
  RKS and UKS gradients included. So the table reproduces the pin's
  definitions.
- Two new PySCF gates on the default grid, B2PLYP / spherical 6-31G\*:
  `water_rks_b2plyp_energy_spherical_631gd` (−76.3333495363 Eh) and
  `ch3_radical_uks_b2plyp_energy_spherical_631gd` (−39.7642323375 Eh). Planck
  equals PySCF to every printed digit on both. Before, the only PySCF
  double-hybrid energy was H2/STO-3G at 1e-6.
- The analytic HSE06 Hessian now equals PySCF's to 4.7e-10 Ha/Bohr² (C1 water
  / 6-31G); on the old pin its wPBEh left 6.3e-7. It is pinned as
  `water_rks_hse06_analytic_hessian_631g`, which fails on the old pin. Its IR
  intensities are pinned to Planck's analytic values: PySCF's five-point
  dipole derivatives of HSE06 scatter by 1.4e-3 km/mol with the step and do
  not converge.
- All 109 CTests (the suite wrappers aside) and the `core` suite, 386/386, at
  one and at four threads, the MPI smoke cases on the 7.1.2 `planck-mpi`
  included.

## Step 2: 7.1.2 → 7.2.2, measured and declined (2026-12-24)

7.2.2 is a pin change with no code change: the port builds and runs on it
unmodified. Its changelog moves VWN, wPBEh, the TPSS/SCAN/M06 meta-GGAs and
ωB97M-V, sets the default density threshold to 1e-15, moves the
Fermi-hole-curvature enforcement onto τ, and makes correlation derivatives up
to 2.5× faster. Measured on Planck against 7.1.2:

- **Values.** Over 160 `planck-dft` cases: energies within 1.5e-10 Eh (r2SCAN
  1.3e-11, HSE06 9.5e-11, M06-L/M06-2X/TPSS ≤ 1.1e-13), gradients within
  2.7e-11 Ha/Bohr (two D3/D4 optimizations 1.6e-10 and 6.8e-10). No PySCF gate
  would need widening.
- **Meta-GGA with an ECP**, the case the τ < τ_W fix aims at: r2SCAN on HI /
  def2-SVP, `grid ultrafine`, moves 9.6e-12 Eh and 2.6e-13 Ha/Bohr.
- **Speed.** Medians of three alternating runs at four threads, 7.1.2 / 7.2.2:
  RKS B3LYP analytic Hessian (H2O2) 10.89 / 10.68 s; UKS PBE analytic Hessian
  (H2O2⁺) 11.77 / 11.74 s; B3LYP TDDFT, 8 states (ethanol) 76.1 / 77.4 s;
  r2SCAN gradient on `ultrafine` (ethanol) 6.58 / 6.86 s. All within the ±4 %
  run-to-run noise. libxc is too small a part of these runs for its faster
  derivatives to show.

**Decision: stay on 7.1.2**, the version PySCF runs, so the PySCF gates keep
comparing like with like. Revisit when PySCF moves to 7.2.x or libxc 7.3 is
released; either is a pin change.

## Build notes

- Archives are keyed by commit (`cmake/PlanckDependencySources.cmake`) and
  extracted per build, so a trial build directory on another pin leaves the
  others alone.
- Checkpoints and the results JSON store the functional ID. Keeping the pin's
  double-hybrid IDs keeps old checkpoints readable.
- `uses_wpbeh_exchange` reads libxc's `func_aux[i]->info->number`, still
  present in 7.x. HSE06 and the LC-ωPBE workflows pass.

## Not in scope

- libxc 7.3: the same API, so a later version bump only.
- Laplacian functionals, the VV10 kernels, new double-hybrid variants (SCS/DOS,
  meta-GGA). Each stays where Open Work has it.
