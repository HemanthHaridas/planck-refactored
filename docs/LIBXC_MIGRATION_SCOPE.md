# libxc migration: off the unreleased pin, onto released 7.x

**Question.** How does Planck move from its libxc pin, `4bd0e1e3`
(5.0.0-799, Feb 2023, a master-branch commit that was never released), to a
released libxc, and which release?

Status: scoped 2026-12-24, not started. Open Work §3.

## What changed upstream

- **Releases.** Tags on gitlab.com/libxc/libxc run to **7.2.2**
  (2026-12-23, `8e13dca2`). Before it: 7.2.1 (2026-12-13, `f5607cc4`), 7.2.0
  (2026-12-08), 7.1.2 (`f1eb21e8`). There is no 8.0.0, and `devel` equals
  7.2.2. The 7.2.2 changelog says 7.3 will be CMake-only and **keep the 7.x
  programming interface**. So the earlier Open Work note that the removed API
  "returns in libxc 8.0.0" has nothing behind it, and the migration must not
  wait for it.
- **PySCF.** The reference venv (PySCF 2.15.0) runs libxc **7.1.2**.
- **Avoid 7.1.0** (wPBEh constants, per `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`)
  **and 7.2.0**. 7.2.0 broke the LDA-correlation spin interpolation at ζ = 0
  and ±1/2 (SVWN triplet TDDFT, PBE and SCAN correlation potentials) and the
  derivatives of the scaled erfc (HSE, LC-ωPBE). Both were fixed in 7.2.1.

## What Planck uses that 7.x does not have

Read from the 7.1.2, 7.2.2 and `devel` headers against `src/dft/base/wrapper.h`:

| Pin API | Used in Planck for | 7.x |
|---|---|---|
| `xc_hyb_type()`, `XC_HYB_SEMILOCAL/HYBRID/CAM/CAMY/CAMG/DOUBLE_HYBRID/MIXTURE` | `is_hybrid`, `is_global_hybrid`, `is_range_separated`, `is_double_hybrid` | gone |
| `func_.hyb_number_terms`, `hyb_type[]`, `hyb_coeff[]`, `hyb_omega[]`, `XC_HYB_FOCK/PT2/ERF_SR/YUKAWA_SR/GAUSSIAN_SR` | `cam_coefficients`, `fock_exchange_coefficient`, `perturbative_correlation_coefficient`, `has_non_erf_short_range_exchange` | gone: one `cam_omega, cam_alpha, cam_beta` triple plus `XC_FLAGS_HYB_CAM` / `XC_FLAGS_HYB_CAMY` |
| Double-hybrid functionals: B2PLYP (713), B2GPPLYP (721), ωB2PLYP (722), ωB2GPPLYP, PBE0-DH (725), PBE0-2, PBE-QIDH (727), LS1DH-PBE | every DH input | gone, IDs not even in `xc_funcs_removed.h` |
| `-DDISABLE_KXC=OFF` | f⁽³⁾ for the DH gradient, KS Hessians | deprecated alias of `-DMAXORDER=3` (default 2) |
| `-DENABLE_XHOST=OFF` | portability (`libxc_march_native_sigill`) | option gone; drop the argument |

Unchanged: `xc_hyb_exx_coef`, `xc_hyb_cam_coef`, `xc_nlc_coef`,
`xc_num_aux_funcs`, the `xc_{lda,gga,mgga}_*` evaluators, the thresholds, the
ext-params calls and the info/reference getters. The build is still one
static `libxc.a`. The components the double hybrids are built from all exist
in 7.2.2: `GGA_X_B88`, `GGA_C_LYP`, `GGA_X_PBE`, `GGA_C_PBE` and `GGA_X_ITYH`
(529, the short-range B88 in ωB2PLYP).

What depends on the pin:
- 17 regression cases use a double hybrid (12 tagged `double_hybrid`, 11
  of them `core`; counted on `devel` 2026-12-24), 52 inputs in all (`b2plyp`, `hyb_gga_xc_b2plyp`,
  `hyb_gga_xc_wb2plyp`).
- 199 `planck-dft` cases read libxc values.

## Design: one functional type, defined by its terms

Every caller goes through `DFT::LibXC::Functional` and its eight
`evaluate_{lda,gga,mgga}_{exc_vxc,fxc,kxc}` methods. The port stays inside
that class. No caller learns which libxc version is underneath.

- **A `Functional` is a list of (libxc id, weight) terms plus three
  exact-exchange numbers (α, β, ω) and a PT2 coefficient.** A libxc 7
  functional is one term of weight 1, with its exchange numbers from
  `xc_hyb_cam_coef` and the flags. A Planck double hybrid is a row of a table
  in the wrapper. The `evaluate_*` methods sum the weighted outputs of each
  term. Every output is linear in the weight, so this is exact at every
  derivative order. One mechanism for both, not a DH special case
  (`no_spaghetti_fix_the_mechanism`).
- **The table** reproduces the pin's `hyb_gga_xc_b2plyp.c` and
  `hyb_gga_xc_pbe_dh.c` exactly:
  - B2PLYP: 0.47 B88 + 0.73 LYP, α = 0.53, PT2 0.27.
  - B2GPPLYP: α = 0.65, PT2 0.36.
  - ωB2PLYP and ωB2GPPLYP: (1 − aₓ) ITYH(ω) + (1 − c) LYP, with the
    exact-exchange terms 1 × full and (aₓ − 1) × short-range.
  - The PBE-DH family.

  Only the rows the inputs use are required (B2PLYP, ωB2PLYP). Add the others
  only if they come without extra work. Names and IDs: keep the pin's numbers
  (713, 722, …) as Planck-side IDs, so inputs and checkpoints keep working.
  They are free in 7.x, and libxc's list generator refuses to reuse a removed
  ID. The resolver (`wrapper.h:862`) checks the table before
  `xc_functional_get_number`.
- **Hybrid classification without `xc_hyb_type`.**
  - Global hybrid: `cam_alpha > 0`, β = 0.
  - Range-separated: `XC_FLAGS_HYB_CAM`.
  - Yukawa: `XC_FLAGS_HYB_CAMY`, refused by name as today.
  - Gaussian: no 7.x functional, so the refusal becomes unreachable. Keep the
    check and its message.
  - Double hybrid: PT2 coefficient ≠ 0.

  Check the 7.x CAM sign convention (β is the short-range-only fraction)
  against the pin's term table on HSE06, CAM-B3LYP, ωB97, ωB97X-V and ωB97M-V
  before using it.
- **PySCF already does it this way.** PySCF defines B2PLYP as
  `0.53*HF + 0.47*B88, 0.73*LYP` with MP2 0.27 on top of libxc 7.1.2. So DH
  single-point energies get an external reference they do not have today.

**Ruled out: double hybrids from libxc's Python generator, or as a libxc
patch.**
- **The generator.** libxc 7.x's SymPy pipeline (`python/`,
  `scripts/sympy2c/compile.py`) generates single semilocal kernels with their
  derivatives. Mixtures are hand-written C: 7.2.2's B3LYP is `xc_mix_init`
  over existing IDs plus `xc_hyb_init_hybrid`. A double hybrid's semilocal
  part is such a mixture of kernels that already exist (B88, LYP, PBE,
  ITYH), so there is nothing new to generate.
- **What 7.x lacks is the PT2 coefficient**, and `xc_func_type` has no field
  for it. Planck must hold it in any design.
- **The patch.** Restoring `hyb_gga_xc_b2plyp.c` with the 7.x calls would
  give back an ID for the semilocal and exact-exchange part. It would also be
  a local patch to rebase at every upstream release, and the PT2 table would
  still be needed. The weighted terms need neither.
- The generator is the right tool for a new semilocal formula, such as the
  smooth wPBEh of `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`.

## Steps

Each step changes one variable (`benchmark_ladder_design`).

1. **API port at 7.1.2** (`f1eb21e8`), the version PySCF runs.
   - Pin, `-DMAXORDER=3`, drop `ENABLE_XHOST`.
   - The terms table and classification above.
   - `tests/dft_kxc_selfcheck.cpp`, `dft_fxc_selfcheck.cpp` and
     `dft_gga_polarized_fxc_ordering.cpp` ported to the new API.

   Gates:
   - Every PySCF-pinned DFT case stays at its current tolerance.
   - The DH cases are re-gated at their current pins. B2PLYP's components
     and coefficients are identical, so expect roundoff only. Any larger
     change is a defect in the table.
   - The earlier 7.1.2 trial measured roundoff moves everywhere except HSE06
     (1.5–2.7e-10 Eh, the `EGscut` fix). Re-pin HSE06 only, citing it.
   - A new DH single-point PySCF gate (water B2PLYP / 6-31G\*).
   - The log gate (`tests/log_gate.py`) over all `planck-dft` cases, before
     and after.
2. **Version bump 7.1.2 → 7.2.2**, no code change. 7.2.x changed values that
   Planck pins:
   - the default density threshold is now 1e-15 for every functional;
   - FMA contraction is off by default;
   - VWN (B3LYP, SVWN) loses less precision at high density;
   - wPBEh (HSE06, LC-ωPBE) loses less at large ω;
   - TPSS, r2SCAN, rSCAN and the M06 family are fixed at the iso-orbital
     limit τ = τ_W and at large τ, which is hit in one-orbital regions (H2,
     H, the density tail);
   - B97M-V and ωB97M-V lose less in the density tail;
   - Fermi-hole-curvature enforcement moved onto τ;
   - correlation derivatives are up to 2.5× faster.

   Measure:
   - Every `planck-dft` case, 7.2.2 against 7.1.2.
   - Pointwise libxc output on the regression grids for the 20-odd
     functionals Planck pins (PBE, B3LYP, B2PLYP, HSE06, r2SCAN, M06-L,
     M06-2X, TPSS, CAM-B3LYP, CAMY-B3LYP, ωB97, ωB97X-V, ωB97M-V, SVWN), so
     each energy move is attributed to a changelog item. A move with no item
     behind it is a defect, here or upstream.

   **Decision for you at this step:** PySCF stays on 7.1.2, so every PySCF
   DFT gate whose functional moved can no longer equal PySCF to every
   printed digit. Either
   - (a) keep PySCF as the reference and widen those gates to the measured
     7.1.2→7.2.2 shift, recording it per functional; or
   - (b) stop at 7.1.2 until PySCF moves (the PySCF sdist does not build
     here, so a hand-built PySCF on 7.2.2 is not an option).

   (a) gains real fixes (VWN, wPBEh, meta-GGAs) and speed; (b) keeps the
   tightest gates. Step 1 is worth doing either way.
3. **Cleanup.**
   - Delete the `hyb_type[]` code paths.
   - Update the libxc paragraph in the `CMakeLists.txt` pin comment,
     `vault/Status/Completion.md` (DFT) and Open Work §3.
   - Reconsider `docs/WPBEH_*`: 7.2.1 documents the s = 1 and s = 15 seams
     as intended (libxc #655). The smooth-variant decision in §1 does not
     change.

## Costs and risks

- **libxc build time.** 7.2.x generates 46.6 MB of C. At `MAXORDER=3`,
  measure the cold build of the external project. It runs once per pinned
  archive, but CI pays it every run without a cache.
- **Build isolation.** Archives are keyed by commit
  (`cmake/PlanckDependencySources.cmake`) and extracted per build, so a trial
  build directory on the new pin does not touch `build/`. Use a fresh
  directory with g++-15 and `-DCMAKE_INSTALL_PREFIX=<repo>`
  (`shared_external_projects_compiler`, `new_build_dir_install_prefix`).
- **Checkpoints and results JSON** store the functional ID. Keeping the pin's
  DH IDs keeps old checkpoints readable.
- **libxc's 7.x mixtures** (`func_aux`, `mix_coef`) are internal, and the
  wrapper does not read them except in `uses_wpbeh_exchange`. That function
  reads `func_aux[i]->info->number`, which still exists in 7.x. Gate it on
  HSE06 and LC-ωPBE.

## Not in scope

- libxc 7.3: the same API, so it is a later version bump only.
- Laplacian functionals, the VV10 kernels, new DH variants (SCS/DOS, meta-GGA
  DH). Each stays where Open Work has it.
