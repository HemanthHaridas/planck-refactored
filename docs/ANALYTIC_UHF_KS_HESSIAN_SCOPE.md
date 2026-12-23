# What do analytic UHF, RKS and UKS Hessians need beyond the RHF one?

Scope, 2026-12-22, for Open Work item 12. The RHF Hessian and the machinery it built are
answered in [ANALYTIC_HESSIAN.md](ANALYTIC_HESSIAN.md); its IR and Raman route in
[ANALYTIC_PROPERTY_DERIVATIVES.md](ANALYTIC_PROPERTY_DERIVATIVES.md). This document expires when
the steps land: rewrite it then as the answer to its question.

## Short answer

**UHF needs almost no new integral code.** Every integral pass the RHF Hessian uses already takes
general densities, except one: the explicit ERI Hessian, which hard-codes the RHF two-particle
density. The rest of the UHF work is the spin-resolved right-hand sides of the CPHF and the
assembly, which is PySCF's `hessian/uhf.py` `hess_elec`, the RHF one with each term split by spin.

**KS adds the exchange-correlation terms**: the XC second derivatives at fixed density, the XC part
of the derivative Fock, and f_xc in the response (which exists). One decision comes first: whether
the Hessian includes the grid-weight derivatives. PySCF's CPU KS Hessian does not and refuses to
(`NotImplementedError: CPU RKS Hessian grid response is not implemented`), so with them no element
can be gated against PySCF.

## What exists, and what each workflow reuses

| Piece | Where | UHF | RKS | UKS |
|---|---|---|---|---|
| S^x, h^x, explicit 1e Hessian (Σ P h^{xy} − Σ W S^{xy}) | `_compute_1e_first_derivatives`, `_compute_1e_hessian` | as is, with P = Pα + Pβ and the UHF W | as is | as is |
| ECP first and second derivatives | `ECP::_compute_ecp_{first_derivatives,hessian}` | as is | as is | as is |
| V_nn Hessian | `nuclear_repulsion_hessian` | as is | as is | as is |
| Explicit ERI Hessian | `_compute_eri_hessian` | **Γ as a parameter** (below) | Γ with the exact-exchange scale (exists: `exchange_scale`) | the UHF Γ, scaled |
| Derivative Fock G^x | `_compute_derivative_fock(channels)` | two channels `{Pt, 1, Pσ, −1}`, one pass | `{P, 1, P, −½c}` (exists) | two channels, `−c` |
| Response operator | `OrbitalHessian::uhf` (stacked [α \| β]), `gmres_batch` | as is | `build_uks_orbital_hessian_batch_op` (RKS as its closed-shell case) | as is |
| Batched G(dP) for the oo term and e1 | `SCF::fock_batch` | two channels per column | as RHF, plus f_xc | per spin, plus f_xc |
| Symmetry-unique columns, MPI | `symmetry_orbits`, `fill_symmetry_images`, `Mpi::Stripe` | the covariance argument holds per spin | same | same |
| Spherical, ECP skins | `to_working`, `to_cartesian` | as is | as is | as is |
| IR from analytic dipole derivatives | `property_derivatives` (2n+1) | needs the UHF field response, which polarizability has | needs the CPKS field response, which exists | same |
| XC second derivatives, XC derivative Fock | — | — | **new** | **new** |

## Steps

### 1. UHF

1. **Γ as a parameter of the explicit ERI Hessian.** `_compute_eri_hessian` builds
   Γ = 2 P_pq P_rs − c P_pr P_qs inline. The gradient's 2e term already takes Γ as a functor
   (`accumulate_block_eri_gradient`, `src/gradient/two_electron_gradient.h`), and the UHF gradient's
   is Γ = 2 Pt_pq Pt_rs − 2 Pα_pr Pα_qs − 2 Pβ_pr Pβ_qs (`src/gradient/gradient.cpp`). Give the
   Hessian the same functor form with the RHF Γ as its existing wrapper, so there is one traversal
   and the RHF path computes the same numbers. The second-derivative block kernel contracts Γ
   after the integrals, so it is unchanged.
   **Done 2026-12-22:** `eri_hessian_from_gamma` is the one traversal; the RHF overload is bitwise
   unchanged (`HESSIAN_TERMS_QUICK` checksum at 1 and 4 threads), and `planck-hessian-terms` checks
   the UHF overload against FD of the UHF 2e gradient (3.8e-11) and the RHF form at Pα = Pβ = P/2
   (exact). A wrong exchange factor fails both at 0.16 and 0.38 relative.
2. **The UHF derivative Fock:** `G^x_σ = J^x[Pt] − K^x[Pσ]`, two channels of the existing general
   `_compute_derivative_fock`, one integral pass. F^x_σ = h^x + G^x_σ.
   **Done 2026-12-22,** with no production code: `derivative_fock(calc, …, channels)` already takes
   the channels (and has the RI-JK twin), and the assembly calls it. `planck-hessian-terms` checks the
   two channels against FD of `_compute_2e_fock_uhf_direct` per spin at random Pα, Pβ (6.8e-12) and
   their translational invariance; the α channel with Pβ's exchange density fails at 0.79.
3. **The CPHF**, per spin, all coordinates in one `gmres_batch` on `OrbitalHessian::uhf`:

       (e_a − e_i) U^σ_ai + [G_σ(dP_U)]_ai
           = −(F^x_σ,ai − e_i S^x_ai) + [C_vσᵀ (J[D_α + D_β] − K[D_σ]) C_oσ]_ai,
       D_τ = C_oτ S^x_oo,τ C_oτᵀ,

   with U^σ_oo = −½ S^x_oo,σ. This is the RHF equation with the factor 2 of the oo-response term
   gone (each spin's density carries occupation 1): J sees both spins' oo response, K only its own.
   PySCF: `hessian/uhf.py` `solve_mo1`, `scf/ucphf.solve`.
   **Done 2026-12-22:** `solve_uhf_nuclear_response` (`src/freq/analytic_hessian.cpp`), reached
   from `solve_nuclear_response` on a UHF reference; β in `NuclearResponse::F1b`/`Ub`. The response
   admits UHF (`response_refusal`) while `analytic_hessian_refusal` still refuses it until step 1.4.
   `planck-uhf-nuclear-response`: dPσ/dx from the response equals five-point FD of converged UHF
   densities on C1 water⁺ / 6-31G, all 9 coordinates (1.8e-8 relative), and closed-shell water as UHF
   gives the RHF dP/dx (7.4e-14). K of both spins' oo density fails both (0.66, 0.32). 18 batched
   actions for 9 coordinates and both spins.
4. **The assembly**, as PySCF's `hessian/uhf.py` `hess_elec`, with D1^y_σ = C_σ U^y_σ C_oσᵀ:

       Σ_σ [ 2 Σ F^x_σ ∘ D1^y_σ − 2 Σ S^x ∘ (C_σ U^y_σ ε_oσ C_oσᵀ) − Σ S^x_oo,σ ∘ e1^y_σ ],

   the RHF assembly's 4, 4 and 2 halved per spin. e1^y_σ as RHF with G_σ.
   **Done 2026-12-22:** `analytic_rhf_hessian` assembles both, one spin loop with occupation f (RHF
   one channel, f = 2; UHF two, f = 1), so the RHF Hessian is bitwise unchanged (Cartesian,
   spherical, ECP and RI-JK cases at one thread). Every element equals PySCF `hessian.UHF`:
   `oh_uhf_analytic_hessian_631gd` 3.3e-10, `h2o_cation_uhf_analytic_hessian_spherical_631gd` (C1)
   3.0e-10, closed-shell water as UHF 3.4e-10 Ha/Bohr². With symmetry on
   (`h2o_cation_uhf_analytic_hessian_631gd_symm`, 6 of 9 columns) the frequencies equal symmetry
   off to 1.2e-10 cm⁻¹, and the analytic frequencies equal the semi-numerical ones to 0.09 cm⁻¹.
   K of both spins' dP in the response's G fails both pinned cases (6.3e-2, 8.2e-2).
5. **Driver and refusals.** **Done with steps 4 and 6:** `hessian analytic` and `hessian auto` run
   UHF. UHF with Raman (`hessian auto` takes the semi-numerical Hessian for it) and UHF with RI-JK
   (no fitted UHF ERI Hessian) are refused by name
   (`water_uhf_raman_analytic_hessian_rejected`, the former `water_uhf_analytic_hessian_rejected`).
   ROHF stays refused (item 6's ROHF orbital Hessian comes first).
6. **IR.** The dipole derivatives from the UHF field response, the RHF 2n+1 route spin-summed.
   Raman follows once IR is gated.
   **Done 2026-12-22:** `property_derivatives` runs per spin with occupation f, the field CPHF
   stacked on `OrbitalHessian::uhf`. Its two routes, field and nuclear response, agree to ≤ 2.6e-10
   a.u. on the three UHF cases. Against PySCF's analytic UHF Hessian with five-point dipole
   derivatives (h = 1e-3 Bohr) through the same analysis, the intensities agree to 3e-5–1.5e-4
   km/mol (≤ 7e-7 relative), pinned at 1e-3; the semi-numerical run is up to 0.097 km/mol off,
   its step error. K of both spins' field density fails every pin (OH 16.54 → 22.02) and the route
   check (6.6e-2). Every RHF IR and Raman results JSON (19 cases) is bitwise unchanged.
   `oh_uhf_analytic_hessian_631gd` runs under `hessian auto`.

### 2. RKS, then 3. UKS

Each adds, on top of its HF counterpart with the exact exchange scaled:

- **XC second derivatives at fixed density**, Σ P V_xc^{xy}: the AO second derivatives on the grid
  (and third, for GGA), as PySCF's `_get_vxc_deriv2`. Meta-GGAs need τ's second derivative; scope
  them after GGA and global hybrids, on `grid ultrafine` as their gradients are.
- **The XC part of the derivative Fock**, V_xc^x: the AO first derivatives and the f_xc response to
  ρ^x at fixed P, PySCF's `_get_vxc_deriv1`.
- **f_xc in the CPKS and in the assembly's G(dP)**: `UKSXCKernel::apply_batch`, which exists.
- **Range-separated exchange** after the global hybrids, on the long-range kernel of every ERI pass.
- **Not**: VV10 (its second derivative is a step of META_GGA_SCOPE), double hybrids (second-order
  response, ruled out in ANALYTIC_HESSIAN.md), PCM (cavity second derivatives).

With the grid-weight derivatives left out (below), the grid is fixed in space: its points and
weights do not move with the atoms, only the basis functions do. That is PySCF's definition, and
it gives every XC term a clean oracle: finite differences with the basis moved and the grid held.

The RKS sub-steps, each gated before the next:

1. **2.1 LDA terms at fixed density, grid fixed.** The explicit XC Hessian
   Σ_xy = ∫ v_xc ρ^{xy} + ∫ f_xc ρ^x ρ^y (ρ^x, ρ^{xy} the density's derivatives with P held and the
   basis moved; AO second derivatives, which `AOGridHessian` gives) and the XC derivative Fock
   V_xc^x = ∫ v_xc ∂_x(φ_μ φ_ν) + ∫ f_xc ρ^x φ_μ φ_ν. Oracles: the explicit term against FD of the
   fixed-grid XC gradient ∫ v_xc ρ^x, V_xc^x against FD of the V_xc matrix, both with the grid held.
   **Done 2026-12-22:** `DFT::rks_xc_nuclear_terms` (`src/dft/analytic_hessian.cpp`).
   `planck-ks-hessian-terms` (C1 water / 6-31G, SVWN, P = 2CCᵀ): the explicit term against FD of the
   fixed-grid gradient Σ w v_ρ ρ^x (ρ^x from the gradient code's `drho_channel`) 1.4e-9 relative,
   V_xc^x against FD of `assemble_xc_matrix` 3.1e-12. The cross-atom ρ^{xy} term at factor 1 fails
   the first (87), V_xc^x without its f_ρρ term the second (2.6). The cross-atom and same-atom
   ρ^{xy} terms are each ~11 against a total of ~0.13: they largely cancel.
2. **2.2 RKS CPKS, assembly and driver, LDA.** The response on the KS orbital Hessian
   (`build_uks_orbital_hessian_batch_op` at α = β), F^x = h^x + G^x[P] (exchange scaled) + V_xc^x,
   and the RHF assembly with f_xc in G(dP); `hessian analytic` in `planck-dft`. Gated element by
   element against PySCF `hessian.RKS` (SVWN) on the same grid, Cartesian and spherical, C1.
   **Done 2026-12-22.** The RHF assembly takes a `KSHessianTerms` (`src/freq/analytic_hessian.h`):
   the explicit XC Hessian, V_xc^x, c and an f_xc batch callback, so `opt_freq` needs no grid.
   Every response build becomes J − ½cK + f_xc (`closed_shell_response`), the CPKS runs on
   `ks_orbital_hessian` with `OrbitalHessian::rhf`'s layout, and the RHF path is untouched when no
   terms are passed (19 RHF results bitwise). `DFT::Driver::compute_analytic_ks_hessian` builds the
   terms on Cartesian AOs, as the KS potential does, and `hessian analytic` takes it in
   `planck-dft` (`hessian auto` from 2.5, IR from 2.4). Every element
   equals PySCF `hessian.RKS`: `water_rks_svwn_analytic_hessian_631g` 4.1e-10,
   `..._spherical_631gd` 4.2e-10 Ha/Bohr². Without f_xc both fail (2.4e-2, 1.9e-2). Refusals so far
   (after the SCF): UKS, GGA (`water_rks_pbe_analytic_hessian_rejected`), meta-GGA, VV10,
   range-separated, double hybrids, PCM, RI-JK, dispersion, Raman.
3. **2.3 GGA and global hybrids.** AO third derivatives on the grid, the GGA terms of 2.1, and the
   exact exchange scaled in the ERI Hessian and derivative Fock. PBE and B3LYP gated as 2.2.
   **Done 2026-12-22.** `evaluate_ao_third_derivatives_on_grid` (`src/dft/ao_grid.h`) from the
   1-D recurrence g_l' = l g_{l-1} − 2α g_{l+1} of a separable Cartesian Gaussian; it equals FD of
   the AO Hessian along shifted points (3.7e-7 at h = 2.5e-4 Bohr, converging as h⁴: the O 1s
   primitives, α ≈ 5500, make FD of AO derivatives slow). `rks_xc_nuclear_terms` takes it for
   GGA: the explicit term gains 2v_σ(∇ρ^x·∇ρ^y + ∇ρ·∇ρ^{xy}) and the f_ρσ, f_σσ terms, V_xc^x the
   AO motion of 2v_σ ∇ρ·∇(φφ) and its density response. `planck-ks-hessian-terms` (PBE): the
   explicit term against FD of the fixed-grid gradient (∇ρ^x from `dg_axis_spin`) 2.6e-8, V_xc^x
   3.2e-10, both converging as h⁴. Every element equals PySCF `hessian.RKS`:
   `water_rks_pbe_analytic_hessian_631g` 2.3e-10, `water_rks_b3lyp_analytic_hessian_spherical_631gd`
   7.2e-10 Ha/Bohr². Dropping ∇ρ^x·∇ρ^y, the GGA response in V_xc^x, or using c = 1 in the KS ERI
   Hessian each fails its check. The GGA refusal case became `water_rks_pbe_d3_analytic_hessian_rejected`.
4. **2.4 IR**, the field response with f_xc, as UHF's step 1.6.
   **Done 2026-12-22.** `property_derivatives` solves the three field responses on the KS operator
   and builds their Fock with J − ½cK + f_xc; F^x already carries V_xc^x, whose trace with P^k is
   the field derivative of ∫ v_xc ρ^x. The field and nuclear routes agree to 1.0–2.2e-10 a.u.
   Against PySCF's analytic RKS Hessian with five-point dipole derivatives on the reference grid
   held fixed (its SCF at conv_tol_grad 1e-11: at 1e-9 the reference drifted 1/h, 7e-4 km/mol),
   the intensities agree to ≤ 7e-6 km/mol (SVWN, PBE, B3LYP), pinned at 1e-3. An HF field Fock
   build (no f_xc) fails every pin. KS Raman is refused.
5. **2.5 Refusals, then `hessian auto`.** Refused by name: grids coarser than the default (the
   measurement below), meta-GGAs, range-separated exchange (until its own step), VV10, double
   hybrids, PCM, RI-JK, and dispersion corrections until their second derivatives are in.
   **Done 2026-12-23.** `analytic_ks_hessian_refusal` (`src/dft/ks_evaluator.cpp`) reads only the
   input and the functionals, so `planck-dft` asks it before the SCF and refuses `hessian analytic`
   there, as `hartree-fock` does. Its grid rule admits `pyscf-nwchem-2.13` at `fine` or `ultrafine`
   with no radial or angular override; `normal`, the other policies and the overrides are
   unmeasured and refused. One selector, `compute_selected_ks_hessian` (`src/dft/driver.cpp`), as
   HF's `compute_selected_hessian`, serves the frequency run and the transition-state starting
   Hessian. It takes the analytic Hessian for `hessian auto` unless the refusal names a reason, and
   logs the reason. Two cases switched: `water_rks_b3lyp_geomoptfreq_spherical_631gd`, and
   `vinyl_alcohol_13shift_b3lyp_tsopt_321g` at its start and its final check. Both still pass
   their pins. `water_rks_pbe_analytic_hessian_631g` now runs under `hessian auto`. Cases:
   `water_rks_svwn_coarse_analytic_hessian_rejected` (refused, no SCF run),
   `water_rks_svwn_coarse_hessian_auto_seminumerical`, and the D3 refusal, which is now checked to
   stop before the SCF. RKS Raman, range-separated, meta-GGA, VV10, double hybrids, PCM, RI-JK
   and dispersion stay semi-numerical under `auto` (UKS until step 3).

The UKS step, as RKS per spin, done 2026-12-23:

1. **3.1 Polarized XC terms.** One function, `DFT::ks_xc_nuclear_terms`
   (`src/dft/analytic_hessian.cpp`), replaces the RKS one. It takes one density (RKS, unpolarized
   functionals) or two (UKS, polarized), and per point builds:
   - the first derivatives a_s = w v_ρs;
   - M_st = w ∂²(Σ_c v_σc σ_c)/∂∇ρ_s∂∇ρ_t, with b_s = w ∂E/∂∇ρ_s = Σ_t M_st ∇ρ_t;
   - the kernel F over the variables (ρ_s, σ_c), in libxc's polarized order.

   The ρ^{xy} and AO-motion terms are the RKS ones per channel with (a_s, b_s, P_s). The
   second-order terms are Σ_ij Q_iᵀ F_ij Q_j + Σ_st ∇ρ_s^xᵀ M_st ∇ρ_t^y, and W = F Q is also the
   density response of V_xc^x. RKS is ns = 1, so its pins hold.
   `planck-ks-hessian-terms` (random Pα, Pβ of different rank, C1 water / 6-31G) compares the
   explicit term against FD of the fixed-grid gradient Σ_s [v_ρs ρ_s^x + ∂E/∂∇ρ_s·∇ρ_s^x]
   (SVWN 6.8e-11, PBE 4.3e-8 relative) and V_xc^x per spin against FD of `assemble_xc_matrix`
   (9.6e-12, 7.3e-9). The PBE errors grow 15.5× and 16× when h doubles, which is h⁴. Without
   the σ_αβ weight in M, both PBE checks fail (5.0, 0.36).
2. **3.2 UKS response, assembly and driver.** In `src/freq/analytic_hessian.cpp`, one `response`
   builds every response for RHF, UHF, RKS and UKS: J − ½cK[D], or per spin J[Dα + Dβ] − cK[Dσ],
   plus f_xc. It serves the oo block, the CPKS action (`ks_orbital_hessian` on `SpinBlocks`),
   G(dP) in the assembly and the field Fock. Without KS terms it builds the HF paths' channels
   in their order. The RHF Hessians equal a pre-change binary bitwise. The UHF HF path is
   unchanged by construction, and its three pins hold. The UHF derivative Fock and ERI Hessian
   take c, and F^x gains V_xc^x per spin. `compute_analytic_ks_hessian` passes α and β with
   `UKSXCKernel::apply_batch`, all perturbations in one grid pass. Every element equals PySCF
   `hessian.UKS` on the same grid. The three C1 water-cation cases:
   - `h2o_cation_uks_svwn_analytic_hessian_631gd`: 2.7e-10;
   - `h2o_cation_uks_pbe_analytic_hessian_631gd` (under `hessian auto`): 2.6e-10;
   - `h2o_cation_uks_b3lyp_analytic_hessian_spherical_631gd`: 1.7e-9 Ha/Bohr².

   The two failure checks: without f_xc in the UKS responses, PBE is off by 6.1e-2; with c = 1 in
   F^x, B3LYP is off by 1.56. An OH/SVWN fixture was dropped: its degenerate π pair kept PySCF's
   SCF from converging at 1e-13.
3. **3.3 IR.** It needed no new code: the field responses run on the same UKS operator. The field
   and nuclear routes to ∂μ/∂x agree to 0.7–1.5e-10 a.u. The intensities equal PySCF's analytic
   UKS Hessian with five-point dipole derivatives on the fixed grid to ≤ 1.6e-6 km/mol, pinned at
   1e-3. `analytic_hessian_references.py --ir` builds that reference and reproduces the RKS
   pins to 1e-6.
4. **3.4 Refusals and `hessian auto`.** `analytic_ks_hessian_refusal` admits UKS with the RKS
   rules. No existing UKS frequency case switched under `auto`: all of them use PCM, Raman, a
   double hybrid or a meta-GGA. Not covered: UKS with symmetry on (no RKS case covers it either)
   and KS Raman.

## Decision before step 2: grid-weight derivatives

Planck's KS gradient includes the Becke weight derivatives, so its semi-numerical Hessian does too.
An analytic KS Hessian can:

- **(a) leave them out, as PySCF does.** Every element is gated against PySCF `hessian.RKS` /
  `hessian.UKS` on the same grid. The Hessian is then not the derivative of Planck's own gradient:
  it differs from the semi-numerical one by the grid-response error, which falls with the grid
  (`docs/DFT_DEFAULT_GRID_SCOPE.md` S4 measured the gradient's).
- **(b) include them.** It is the exact second derivative of Planck's energy, but its weight terms
  have no external reference: they are gated only against energy or gradient finite differences.

(a) is the one that can be proven element by element and is what the RHF route did; (b) can follow
as an option if a frequency on a coarse grid needs it. **Decided 2026-12-22: (a)**, on the
measurement below.

**Measured, 2026-12-22.** B3LYP / Cartesian 6-31G\*, at Planck's own `geomoptfreq` geometries
(`geomopt_grad_tol 1.5e-5`), PySCF 2.15.0 on the same grid. A is PySCF's analytic Hessian (no weight
terms); FDw and FD0 are central differences of its analytic gradients with and without grid
response, at Planck's step of 0.005 Bohr. All Hessians share one harmonic analysis with Planck's
masses.

| Case | Grid | FDw − FD0 (the weight terms) | FD0 − A (step error) | A − FDw (what (a) gives up) |
|---|---|---|---|---|
| water | default (`fine`, PySCF level 5) | 0.014–0.020 cm⁻¹ | 0.03–0.06 | ≤ 0.05 |
| H2O2 | default | ≤ 0.08 (torsion; others ≤ 0.04) | ≤ 0.21 (torsion) | ≤ 0.29 (torsion; others ≤ 0.04) |
| water | `coarse` (level 1) | 0.4–0.6 | 0.2–0.4 | ≤ 0.37 |
| H2O2 | `coarse` | ≤ 4.3 | ≤ 18.5 | **19** (938 against 957 cm⁻¹) |

On the default grid, leaving the weight terms out costs at most about 0.1 cm⁻¹, less than the step
error the semi-numerical Hessian already carries, so (a) is the more accurate of the two there. On
`coarse` an analytic Hessian without them is unusable. So: (a), admitted on the default grid and
finer, and refused (or, under `hessian auto`, the semi-numerical one) on coarser grids; `normal` is
unmeasured. The same runs check Planck's KS gradient grid response: its semi-numerical Hessian equals
PySCF's FDw to ≤ 8.3e-8 Ha/Bohr² per element, frequencies to 0.001 cm⁻¹.

## Gates

For every step, against PySCF 2.15.0 on Planck's GBS files with CODATA 2018 Bohr
(`tests/pyscf/analytic_hessian_references.py`, extended), every element pinned at 5e-9 Ha/Bohr²:

| Case | What it covers |
|---|---|
| OH / Cartesian 6-31G\* (doublet) | UHF, the smallest open shell |
| water cation / spherical 6-31G\*, C2v, symmetry on | UHF spherical, symmetry-unique columns |
| a C1 open-shell molecule (CH2OH / 6-31G\*) | UHF with every component independent (a C2v fixture fits too much by symmetry) |
| an ECP radical (e.g. HI⁺ / def2-SVP) | UHF with ECPs |
| the same molecules, RKS/UKS B3LYP and PBE on one grid | KS (after the grid decision) |
| two and three MPI ranks against serial | frequencies at atol 0 |

Each analytic Hessian also agrees with the semi-numerical one within its step error. For each new
term, `planck-hessian-terms` gains a finite-difference check that fails a deliberate error: the UHF
ERI Hessian against FD of the UHF 2e gradient at fixed Pα and Pβ, and the UHF derivative Fock
against FD of J − K per spin. Each UHF fixture's SCF is stability-checked first: an open-shell FD or
reference miss has come from a saddle reference before.

## Cost

The RHF measurement carries over: the CPHF's integral passes cost about one Fock build per iteration
for all columns, so UHF costs about twice RHF's response (two spin channels per pass) and gains the
same 4–12× over its semi-numerical Hessian. For KS, the f_xc kernel was the cost of every response
iteration (2.08 s of one RKS B3LYP α on the unpruned grid, against 0.04 s of J and K), so the KS gain
depends on `apply_batch` and must be measured, not assumed.

## Not in this scope

ROHF (needs item 6's ROHF orbital Hessian), MP2 and CC (second-order response), PCM, double hybrids,
VV10.
