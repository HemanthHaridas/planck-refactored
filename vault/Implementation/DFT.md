---
name: DFT
description: Kohn-Sham DFT and TDDFT implementation — grid, libxc, PCM, KS matrix, `planck-dft`
type: implementation
priority: medium
include_in_claude: true
tags: [dft, ks-dft, tddft, rks, uks, libxc, grid, pcm]
---

# Kohn-Sham DFT (`planck-dft` binary)

## Entry Point

`DFT::Driver::run` in `src/dft/driver.cpp`. Handles:
- SinglePoint
- Gradient
- GeomOpt
- Frequency
- GeomOptFrequency
- TDDFT / linear response

`ImaginaryFollow` is parsed at the input level but currently returns an explicit unimplemented diagnostic in the DFT driver.

## Grid Construction

Three-level partitioning:
1. **Radial**: Treutler-Ahlrichs scheme (`src/dft/base/radial.h`)
2. **Angular**: Lebedev quadrature (`src/dft/base/angular.h`)
3. **Partitioning**: Becke fuzzy-cell scheme (`src/dft/base/grid.h`)

Grid quality levels (`DFTGridQuality`). Radial counts come from PySCF's
`gen_grid._default_rad` period × level table (`RAD_GRIDS` in `radial.h`;
presets map to PySCF levels 1/3/5/7). The old ORCA-style row formula gave
only 44 radial points for a second-row atom where ~75 are needed, and the grid
did not converge. Angular sizes are the five-region pruning schedule's
largest (valence) region:

| Level | Radial pts (H / 2nd row) | Max angular pts |
|-------|--------------------------|-----------------|
| Coarse | 30 / 40 | 110 |
| Normal | 50 / 75 | 302 |
| Fine | 70 / 105 | 434 |
| UltraFine | 90 / 135 | 590 |

`grid_radial_points` / `grid_angular_points` override the counts, and
`grid_policy` selects a versioned pruning schedule (`GridPruningPolicy`).
The default is `pyscf-nwchem-2.13@fine` (PySCF level 5, `_default_ang` +
`nwchem_prune`, the same grid as PySCF point for point); it replaced
`legacy@normal` on 2026-11-29 (`docs/DFT_DEFAULT_GRID.md`). The angular
column above is the `legacy` schedule. `g4-3-v4` is a qualified opt-in policy, and it is
mandatory (with `grid_radial_points 135` and no angular override) for UKS
double-hybrid gradients. See `docs/DFT_GRID_CONVERGENCE.md`.

## AO Evaluation

`src/dft/ao_grid.h` — AO values and gradients on the grid, stored per
128-point block (`ScreenedAOGrid`, `kAOBlock`) with only the AOs whose value
or gradient exceeds `kAOScreenTolerance` (1e-12) somewhere in the block, in
one contiguous buffer. Density, XC matrix and XC nuclear gradient read these
blocks through `AOBlockView`; a screened block gathers P(s, s) and scatters
its result back to its kept AOs. On a 3 Å water chain 27 % of the entries
are kept, on naphthalene 83 %. No production path holds whole-grid dense AO
arrays (`docs/DFT_DENSE_AO_RETIREMENT.md`, 2026-12-29): the f_xc kernels
(SOSCF, stability, polarizability, TDDFT, the analytic KS Hessian, the DH
responses) share `PreparedSystem::ao_blocks_shared()` and gather/scatter per
block, and the DH XC-II term visits one block at a time as dense arrays over
its points, with that block's AO Hessian (`sum_dense_ao_blocks`). A new grid
consumer takes the screened blocks; `to_dense` and `as_blocks` are for tests.

## Density and XC

`src/dft/xc_grid.cpp` / `xc_grid.h`:
- Computes electron density ρ (and ∇ρ for GGA) on grid from P and AO values
- Calls libxc via `src/dft/base/wrapper.h` to get εxc and vxc
- Integrates vxc × AO products to form the XC contribution to KS matrix

## KS Matrix

`src/dft/ks_matrix.cpp` / `ks_matrix.h`:
- Assembles full KS Fock: F = H_core + J + V_xc
- J built from ERI the same way as HF (shared integral code)
- V_xc from grid integration
- Symmetry + SAO blocking supported

### J / K build: memory-direct, and why it does not jitter

The KS Coulomb and exact-exchange matrices are built memory-direct through the
same fused Fock loop HF uses: `_compute_2e_j_direct` and `_compute_2e_k_direct`
/ `_compute_2e_k_uhf_direct` (`src/integrals/base.h`, accumulators in
`src/integrals/fock_accumulate.h`). No `nb⁴` ERI tensor is materialized for
the SCF; the old `build_coulomb_from_eri` / `build_exchange_from_eri` dense
contractions were deleted (2026-07-20). On 8 water/6-31g/B3LYP this cut peak
RSS from 1360 to 427 MB at an identical energy. TDDFT needs no
tensor either since 2027-01-01.

DFT needs J and K separately, with **unscaled** K: each call site applies its
own prefactor (`-0.5 × c` for RKS, `-c` for UKS), and the ½ must never be
folded into the shared accumulator or RKS hybrids get half their exact
exchange. Architecture and MPI distribution: `docs/HPC_MPI.md`.

None of this is the kind of change that caused the historical DFT jitter (see
DFT XC Reduction Determinism). That jitter came from a **cross-thread
reduction** summed in non-deterministic completion order; the fused loop sums
in fixed order, and MPI reductions sum in fixed rank order.

The grid layer is threaded too (`0453c80d`): the density contraction in
`xc_grid.cpp` and the libxc `exc_vxc` evaluation split grid points into
disjoint slabs with no cross-thread reduction, bitwise-identical across
1/2/3/4/6/8 threads. AO-on-grid evaluation (`src/dft/ao_grid.h`) is threaded
over disjoint blocks; grid construction remains serial. Any future
reduction there must use fixed order.

## PCM Solvation

`planck-dft` can add a self-consistent C-PCM reaction field to RKS/UKS calculations. The DFT driver builds a reusable `PCMState` once, then adds the reaction potential and solvation energy during each SCF iteration.

The cavity is SWIG (Lange-Herbert: Lebedev points, a smooth switching
function, Gaussian surface charges) with f(ε) = (ε−1)/ε, the same scheme as
PySCF's default C-PCM. See `docs/PCM_GEOMETRY.md`.

Key pieces:
- setup: `HartreeFock::Solvation::build_pcm_state`
- per-iteration reaction field: `HartreeFock::Solvation::evaluate_pcm_reaction_field`
- implementation: `src/solvation/pcm.{h,cpp}`

`compute_analytic_ks_gradient` adds the C-PCM geometry response through `HartreeFock::Gradient::pcm_gradient` (grad_nuc + grad_qv + grad_solver), and `prepare_current_geometry` rebuilds the cavity at every geometry, so PCM gradients, geometry optimization and frequencies work for RKS/UKS (`docs/PCM_GEOMETRY.md`). PCM is not wired through TDDFT or the double-hybrid gradients.

## Supported Functionals

**Exchange**: Slater (LDA), B88 (GGA), PW91, PBE, B3LYP, PBE0, HSE06, custom libxc names/IDs
**Correlation**: VWN5 (LDA), LYP (GGA), P86, PW91, PBE, B2PLYP-style combined XC entries, custom libxc names/IDs

Support is split by workflow:
- LDA/GGA/global-hybrid: single points, gradients, geomopt, frequencies, geomopt+freq, TDDFT
- Range-separated hybrids (erf): the same set, including TDDFT
- RKS global double hybrids: single points, analytic gradients, geomopt, frequencies (FD of analytic gradients), geomopt+freq
- UKS global double hybrids: single points, analytic gradients, geomopt, frequencies (FD of analytic gradients), geomopt+freq (UMP2 conventional or RI, no solvent, qualified V4 grid)
- Double-hybrid gradients, RKS and UKS, take RI PT2 (`mp2_use_ri`) with an exact KS reference: the Eq. 40 sectors and the Eq. 47 pair term on fitted integrals and, with `scf_ri_jk`, the response and the separable Eq. 46 term on the fitted J/K (`docs/RI_DH_GRADIENT.md`)
- Range-separated double hybrids: single-point energies only
- τ-dependent meta-GGAs (pure, hybrid, range-separated, combined `hyb_mgga_xc`): RKS/UKS single points, TDDFT, SOSCF, stability and polarizability (the τ couplings in `prepare_uks_xc_kernel`), and analytic gradients, geomopt and frequencies on `grid ultrafine` only (`validate_qualified_meta_gga_grid`; the default grid failed the gradient orientation audit). See docs/META_GGA_SCOPE.md. τ is evaluated in `evaluate_density_channel` only when a functional needs it, V^τ is added in `assemble_xc_matrix`, and ∂τ/∂R enters `xc_nuclear_gradient`. Meta-GGA double hybrids and Laplacian-dependent functionals are refused by name.
- VV10 functionals (ωB97M-V, B97M-V, ωB97X-V): RKS/UKS single points, analytic gradients, geomopt and frequencies. VV10 runs on its own grid (`pyscf-nwchem-2.13@normal` = PySCF's `nlcgrids`), built in `build_prepared_grids`; `evaluate_vv10` / `add_vv10` give its energy and potential, and `compute_vv10_coordinate_gradient` plus the XC nuclear gradient on the VV10 grid give its gradient. TDDFT, SOSCF, stability and polarizability refuse VV10 (`validate_vv10_support`). See docs/META_GGA_SCOPE.md step 4.
- Yukawa/Gaussian screened-exchange functionals: rejected by name in every workflow (only the erf kernel is implemented)

## Hybrid / Range-Separated / Double-Hybrid XC

`src/dft/base/wrapper.h` exposes `hybrid_type()`, `is_hybrid()`, `is_global_hybrid()`, and `exact_exchange_coefficient()` from libxc. When a global hybrid is selected:

1. `XCExchangeFunctional::B3LYP` / `PBE0` are named aliases; combined exchange-correlation libxc IDs are used without double-counting the correlation slot (`src/dft/driver.cpp`).
2. The KS build assembles an AO exchange matrix `K` from the ERI tensor (both RKS and UKS) in `src/dft/driver.cpp` (scaled by `exact_exchange_coefficient`).
3. The scaled exact-exchange contribution is added to the KS potential via `build_ks_matrix` (see `src/dft/ks_matrix.h` — `exact_exchange_alpha` / `exact_exchange_beta` / `exact_exchange_energy` parameters).
4. The matching exchange energy is included in the reported DFT total energy.

Regression cases: `h2_dft_b3lyp_sto3g` and `h_dft_uks_b3lyp_sto3g`.

The same wrapper layer also exposes `is_range_separated()`, `is_double_hybrid()`, `fock_exchange_coefficient()` / `short_range_exchange_coefficient()` (the SCF, SOSCF, and TDDFT all read exact exchange from these), and `perturbative_correlation_coefficient()`. Double hybrids run the KS SCF, then a non-self-consistent RMP2/UMP2 on the KS orbitals scaled by the PT2 coefficient. Workflows outside the support list above are rejected explicitly.

## Double-Hybrid Analytic Gradients

The restricted path (`src/dft/dh_pt2_gradient.{h,cpp}`) follows the Neese–Schwabe–Grimme (2007) stationary Lagrangian. It uses a matrix-free GMRES Z-vector (`solve_dh_zvector`) and direct derivative-integral contractions, Eq. 47 by bra-shell batch through the shared gradient loop (`contract_dh_eq47_direct`). Only the five MO-ERI sectors the RHS needs are formed. Analytic-vs-energy-FD error is ≤1.7e-8 Ha/Bohr on water and C1 H2O2 (B2PLYP/STO-3G). The unrestricted path (`src/dft/udh_*.cpp`, `build_udh_gradient_correction`) shares the restricted path's pair-density and derivative contraction, matrix-free GMRES Z-vector solver and Eq. 40 MO-integral sectors, built once per spin pair (`contract_dh_eq47_direct`, `build_dh_eq33_direct_non_xc_gradient`, `solve_packed_zvector`, `build_dh_eq40_mo_eri_blocks_direct`). Its UMP2 amplitudes are still resident arrays (`docs/UDH_GRADIENT_ONE_ARCHITECTURE.md`). Worst FD error on the three hard open-shell B2PLYP cases is 4.3e-9 Ha/Bohr on the V4 grid. User-facing scope: `docs/DOUBLE_HYBRID_GRADIENTS.md`. Architecture and remaining scalability work: `docs/DH_IMPLEMENTATION.md`. Teaching derivation: §15 of `docs/PLANCK_TEACHING_GUIDE.md`.

## TDDFT / Linear Response

`src/dft/tddft.cpp`, matrix-free: `response_eigensolver.cpp` iterates on the
(A + B) and (A − B) products of `ks_orbital_hessian.cpp`, which stability and
the polarizability share (`docs/TDDFT_MATRIX_FREE_SCOPE.md`). It has:
- full Casida and TDA solvers,
- global-hybrid and erf range-separated exact exchange (`c_fr K + c_sr K[erf, ω]`, `docs/RS_TDDFT.md`),
- RKS singlet/triplet support,
- UKS spin-conserving response,
- transition dipoles, oscillator strengths, and per-root reporting,
- Gaussian-broadened UV-Vis spectrum output.

Relevant input knobs live in `%begin_dft`:
- `lr_nstates` / `tddft_nstates` / `nroots`
- `root`
- `lr_method` / `tddft_method`
- `lr_spin` / `tddft_spin`

## Checkpoint / Restart

Same checkpoint system as HF — saves MO coefficients and energies. Cross-basis Löwdin projection works for warm-start across different basis sets.

## Key Files

- `src/dft/driver.cpp` + `driver.h` — entry
- `src/dft/base/grid.h`, `radial.h`, `angular.h` — grid
- `src/dft/base/wrapper.h` — libxc C API wrapper
- `src/dft/ao_grid.h` — AO-on-grid evaluation
- `src/dft/xc_grid.cpp` + `xc_grid.h` — density + XC
- `src/dft/ks_matrix.cpp` + `ks_matrix.h` — KS potential matrix
- `src/solvation/pcm.cpp` + `pcm.h` — shared PCM implementation used by HF and DFT
- `src/dft/main.cpp` — binary entry point
